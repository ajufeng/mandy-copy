//! Streaming vehicle spawner for the F4 trainer menu (`game_actions`).
//!
//! Resolves a 64-bit `model_key` (with 32-bit `joaat` fallback) to its model ID, streams the
//! model's assets on the title's thread (`RequestObject` / `HaveAssetsLoaded`),
//! and spawns the vehicle unlocked in front of the player via `RequestVehicle`.
//!
//! Every 1.0.2.1 RVA is gated on [`crate::warp::supported_build`] and
//! bounds-checked against the mapped image size.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::player::mem;
use crate::warp;

/// 1.0.2.1 RVAs (live-verified on the Series X/S retail executable).
const G_LOCAL_PLAYER_PED: usize = warp::G_LOCAL_PLAYER_PED;
const G_MODEL_ARRAY: usize = 0x076D_5C98;
const G_MODEL_STRIDE: usize = 0x076D_5CA0;
const G_MODEL_COUNT: usize = 0x076D_5CA8;
const G_MODEL_BITSET: usize = 0x076D_5CC0;
const MODEL_HASH: usize = 0x118;
const MODEL_TYPE: usize = 0x99;
/// `CVehicleModelInfo::m_vehicleType` (`0`=Car, `1`=Plane, `2`=Trailer, `3`=Quadbike, `5`=Heli, `7`=Bike, `9`=Boat).
const MODEL_VEH_TYPE: usize = 0x1DC;

const FN_GET_BASE_MODEL_FROM_HASH: usize = 0x000B_F810;
const FN_IS_VEHICLE_MODEL: usize = 0x0040_D840;
const FN_GET_STREAMING_ENGINE: usize = 0x04D9_EDA0;
const FN_GET_MODEL_STR_INDEX: usize = 0x04F4_3730;
const FN_REQUEST_OBJECT: usize = 0x0013_6980;
const FN_HAVE_ASSETS_LOADED: usize = 0x0057_7310;
const FN_VEH_PARAMS_CTOR: usize = 0x0528_5AB0;
const FN_REQUEST_VEHICLE: usize = 0x0079_20B0;
const FN_VEH_PARAMS_CLEANUP_A: usize = 0x0528_58A0;
const FN_VEH_PARAMS_CLEANUP_B: usize = 0x04D9_C130;
const FN_VEH_PARAMS_CLEANUP_C: usize = 0x0522_4170;

const MIN_IMAGE_SIZE: usize = G_LOCAL_PLAYER_PED + 8;
/// How far above the probed ground a spawned vehicle's origin is set (metres): a short settle onto its wheels.
const SPAWN_ABOVE_GROUND: f32 = 0.8;
/// Cap on `count * stride` when scanning `G_MODEL_ARRAY` to prevent OOM on corrupt reads.
const MAX_MODEL_ARRAY_BYTES: usize = 64 * 1024 * 1024;

#[repr(C)]
struct VehCallback {
    words: [u64; 4],
}

#[repr(C, align(16))]
struct VehParamsBuf {
    bytes: [u8; 0x740],
}

#[derive(Clone, Debug)]
struct PendingSpawn {
    label: &'static str,
    model_id: u32,
    ticks: u32,
    requested: bool,
}

static PENDING: OnceLock<Mutex<Option<PendingSpawn>>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
fn pending() -> &'static Mutex<Option<PendingSpawn>> {
    PENDING.get_or_init(|| Mutex::new(None))
}

fn read_u8(addr: usize) -> Option<u8> {
    mem::read_vec(addr, 1).map(|b| b[0])
}

fn read_u32(addr: usize) -> Option<u32> {
    let b = mem::read_vec(addr, 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f32(addr: usize) -> Option<f32> {
    let b = mem::read_vec(addr, 4)?;
    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Whether a vehicle spawn is waiting for streaming assets (lock-free, safe from `frame_hook`).
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Resolves `hash` to a vehicle model ID and queues streaming + creation.
/// Must run on the title's thread.
pub unsafe fn start(base: usize, size: usize, label: &'static str, hash: u64) -> Result<String, String> {
    if size < MIN_IMAGE_SIZE {
        return Err("unsupported executable image size".to_owned());
    }
    if active() {
        return Err("a vehicle spawn is already in progress".to_owned());
    }

    // SAFETY: verified model-hash resolver and vehicle-type predicate on the title's thread (lock not held).
    let get_from_hash: unsafe extern "win64" fn(u64, *mut u32, u8) -> *const u8 =
        unsafe { std::mem::transmute(base + FN_GET_BASE_MODEL_FROM_HASH) };
    let is_vehicle: unsafe extern "win64" fn(u32) -> u8 =
        unsafe { std::mem::transmute(base + FN_IS_VEHICLE_MODEL) };

    let mut model_id: u32 = 0x3F_FFFF;
    let info = unsafe { get_from_hash(hash, &mut model_id, 0) };
    let mut model_id = model_id & 0x3F_FFFF;
    let mut found = !info.is_null() && model_id != 0x3F_FFFF;
    if !found && let Some(id) = u32::try_from(hash).ok().and_then(|h| model_info_for_hash(base, h)) {
        model_id = id;
        found = true;
    }
    if !found {
        return Err(format!("vehicle model {label} ({hash:#x}) not found"));
    }
    if unsafe { is_vehicle(model_id) } == 0 {
        return Err(format!("{label} ({hash:#x}) is not a vehicle"));
    }

    let mut guard = pending().lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return Err("a vehicle spawn is already in progress".to_owned());
    }
    *guard = Some(PendingSpawn {
        label,
        model_id,
        ticks: 0,
        requested: false,
    });
    ACTIVE.store(true, Ordering::Release);
    Ok(format!("queued {label} (model {model_id:#x})"))
}

fn model_info_for_hash(base: usize, hash: u32) -> Option<u32> {
    let array = mem::read_u64(base + G_MODEL_ARRAY)? as usize;
    let stride = read_u32(base + G_MODEL_STRIDE)? as usize;
    let count = read_u32(base + G_MODEL_COUNT)? as usize;
    let bitset = mem::read_u64(base + G_MODEL_BITSET)? as usize;
    let total_bytes = count.checked_mul(stride)?;
    if array < 0x1_0000
        || bitset < 0x1_0000
        || stride < 8
        || stride > 0x1000
        || count == 0
        || total_bytes > MAX_MODEL_ARRAY_BYTES
    {
        return None;
    }
    let bitset_bytes = mem::read_vec(bitset, count.div_ceil(8))?;
    let pointers = mem::read_vec(array, total_bytes)?;
    for index in 0..count {
        if bitset_bytes[index >> 3] & (1u8 << (index & 7)) == 0 {
            continue;
        }
        let off = index * stride;
        let ptr = u64::from_le_bytes(pointers[off..off + 8].try_into().ok()?) as usize;
        if ptr < 0x1_0000 {
            continue;
        }
        let Some(entry_hash) = read_u32(ptr + MODEL_HASH) else {
            continue;
        };
        if entry_hash != hash {
            continue;
        }
        let Some(model_type) = read_u8(ptr + MODEL_TYPE) else {
            continue;
        };
        if (model_type & 7) == 5 {
            return Some(index as u32);
        }
    }
    None
}

/// Advances a pending vehicle spawn on the title's thread.
/// Returns a log line when the spawn requests assets, finishes, or times out.
pub unsafe fn tick(base: usize, size: usize) -> Option<String> {
    if !active() || size < MIN_IMAGE_SIZE {
        return None;
    }
    let spawn = {
        let guard = pending().lock().unwrap_or_else(|e| e.into_inner());
        match guard.clone() {
            Some(s) => s,
            None => {
                ACTIVE.store(false, Ordering::Release);
                return None;
            }
        }
    };

    // SAFETY: verified `HaveAssetsLoaded` helper on the title's thread (lock not held).
    let have_loaded: unsafe extern "win64" fn(u32) -> u8 =
        unsafe { std::mem::transmute(base + FN_HAVE_ASSETS_LOADED) };

    if unsafe { have_loaded(spawn.model_id) } == 0 {
        if !spawn.requested {
            let get_stream_index: unsafe extern "win64" fn(u32, *mut u32) =
                unsafe { std::mem::transmute(base + FN_GET_MODEL_STR_INDEX) };
            let get_engine: unsafe extern "win64" fn() -> *mut u8 =
                unsafe { std::mem::transmute(base + FN_GET_STREAMING_ENGINE) };
            let request_object: unsafe extern "win64" fn(*mut u8, u32, u32, u32, u16) =
                unsafe { std::mem::transmute(base + FN_REQUEST_OBJECT) };

            let mut stream_index: u32 = 0x0FFF_FFFF;
            unsafe { get_stream_index(spawn.model_id, &mut stream_index) };
            if stream_index == 0x0FFF_FFFF {
                *pending().lock().unwrap_or_else(|e| e.into_inner()) = None;
                ACTIVE.store(false, Ordering::Release);
                return Some(format!("spawn {}: bad streaming index", spawn.label));
            }
            let engine = unsafe { get_engine() };
            if engine.is_null() {
                *pending().lock().unwrap_or_else(|e| e.into_inner()) = None;
                ACTIVE.store(false, Ordering::Release);
                return Some("spawn: streaming engine is null".to_owned());
            }
            unsafe { request_object(engine, stream_index, 0x1E, 0, 1) };
            *pending().lock().unwrap_or_else(|e| e.into_inner()) = Some(PendingSpawn {
                ticks: 1,
                requested: true,
                ..spawn
            });
            return Some(format!("spawn: streaming {} (index {stream_index:#x})", spawn.label));
        }
        if spawn.ticks > 240 {
            *pending().lock().unwrap_or_else(|e| e.into_inner()) = None;
            ACTIVE.store(false, Ordering::Release);
            return Some(format!("spawn: timed out loading {}", spawn.label));
        }
        *pending().lock().unwrap_or_else(|e| e.into_inner()) = Some(PendingSpawn {
            ticks: spawn.ticks + 1,
            ..spawn
        });
        return None;
    }

    let result = unsafe { create_vehicle(base, size, &spawn) };
    *pending().lock().unwrap_or_else(|e| e.into_inner()) = None;
    ACTIVE.store(false, Ordering::Release);
    Some(result)
}

unsafe fn create_vehicle(base: usize, size: usize, spawn: &PendingSpawn) -> String {
    let Some(ped) = mem::read_u64(base + G_LOCAL_PLAYER_PED).map(|v| v as usize) else {
        return "spawn: player global unreadable".to_owned();
    };
    if ped < 0x1_0000 {
        return "spawn: player is not in the world".to_owned();
    }
    let Some([px, py, pz]) = warp::entity_position(ped) else {
        return "spawn: player position unreadable".to_owned();
    };

    let fx = read_f32(ped + 0x50).unwrap_or(0.0);
    let fy = read_f32(ped + 0x54).unwrap_or(1.0);
    let len = (fx * fx + fy * fy).sqrt();
    let (dfx, dfy) = if len.is_finite() && len > 0.001 {
        (fx / len, fy / len)
    } else {
        (0.0, 1.0)
    };
    let (drx, dry) = (dfy, -dfx);

    let world_x = px + dfx * 6.5;
    let world_y = py + dfy * 6.5;
    // The ground under the spot, as the title finds it, when it is near the player's height (not a roof or a
    // bridge far above or below); the vehicle's origin set a little above it so it settles on its wheels.
    // Otherwise just above the player's own height, as before.
    // SAFETY: on the title's thread (tick's contract).
    let world_z = match unsafe { warp::ground_z(base, size, world_x, world_y) } {
        Some(ground) if ground > pz - 4.0 && ground < pz + 2.0 => ground + SPAWN_ABOVE_GROUND,
        _ => pz + 0.35,
    };
    if !(world_x.is_finite() && world_y.is_finite() && world_z.is_finite()) {
        return "spawn: computed coordinates are not finite".to_owned();
    }

    let ctor: unsafe extern "win64" fn(*mut u8) =
        unsafe { std::mem::transmute(base + FN_VEH_PARAMS_CTOR) };
    let request_vehicle: unsafe extern "win64" fn(
        *mut VehCallback,
        *mut VehCallback,
        *mut u8,
        *mut VehCallback,
    ) -> i32 = unsafe { std::mem::transmute(base + FN_REQUEST_VEHICLE) };
    let cleanup_a: unsafe extern "win64" fn(*mut u8) =
        unsafe { std::mem::transmute(base + FN_VEH_PARAMS_CLEANUP_A) };
    let cleanup_b: unsafe extern "win64" fn(*mut u8) =
        unsafe { std::mem::transmute(base + FN_VEH_PARAMS_CLEANUP_B) };
    let cleanup_c: unsafe extern "win64" fn(*mut u8) =
        unsafe { std::mem::transmute(base + FN_VEH_PARAMS_CLEANUP_C) };

    let mut params = VehParamsBuf { bytes: [0u8; 0x740] };
    let p = params.bytes.as_mut_ptr();
    unsafe {
        ctor(p);
        *(p.add(0x54) as *mut u32) = 1; // CARLOCK_UNLOCKED
        *(p.add(0x630) as *mut u32) = spawn.model_id;
        *(p.add(0x634) as *mut u32) = 0x0A; // PopType: mission/tool
        *(p.add(0x638) as *mut u32) = 4; // OwnedBy
        let matrix: [f32; 16] = [
            drx, dry, 0.0, 0.0, dfx, dfy, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, world_x, world_y, world_z, 0.0,
        ];
        std::ptr::copy_nonoverlapping(matrix.as_ptr().cast::<u8>(), p.add(0x650), 64);
        *p.add(0x00) = 1;
        *p.add(0x270) = 1;
        *p.add(0x277) = 1;
        *p.add(0x691) = 1;
        *p.add(0x693) = 1;
        *p.add(0x694) = 1;
        *p.add(0x696) = 1;
        *p.add(0x6C5) = 1;
        *p.add(0x6E0) = 0x16;
        *(p.add(0x730) as *mut u16) = 0x10;
    }

    let mut ok = VehCallback { words: [0; 4] };
    let mut fail = VehCallback { words: [0; 4] };
    let mut post = VehCallback { words: [0; 4] };
    let request_id = unsafe { request_vehicle(&mut ok, &mut fail, p, &mut post) };

    unsafe {
        *(p.add(0x350) as *mut u64) = 0x16;
        cleanup_a(p.add(0x280));
        *(p.add(0x158) as *mut u64) = 0x10;
        *(p.add(0x144) as *mut u32) = 0;
        let ptr_b = *(p.add(0x148) as *const *mut u8);
        if !ptr_b.is_null() {
            cleanup_b(ptr_b);
        }
        *(p.add(0x140) as *mut u32) = 0;
        *(p.add(0x148) as *mut u64) = 0;
        let ptr_c = *(p.add(0x130) as *const *mut u8);
        if !ptr_c.is_null() {
            cleanup_c(ptr_c);
        }
    }

    if request_id >= 0 {
        format!(
            "spawned {} at ({world_x:.1}, {world_y:.1}, {world_z:.1}) request={request_id}",
            spawn.label
        )
    } else {
        format!("failed to spawn {} (request={request_id})", spawn.label)
    }
}

static CLASSIFY_DONE: AtomicBool = AtomicBool::new(false);

/// Whether the `common.rpf` model list is still waiting for one-time runtime type classification.
pub fn classify_pending() -> bool {
    !CLASSIFY_DONE.load(Ordering::Relaxed) && leonida_menu::vehicles::from_common_rpf()
}

/// Runs once on the title's thread after the player enters the world: resolves each model name
/// carved from `common.rpf` via `FN_GET_BASE_MODEL_FROM_HASH`, reads `CVehicleModelInfo + 0x1dc`
/// (`m_vehicleType`), and replaces the A-Z list with Cars / Bikes & Quads / Water / Air / Trailers.
pub unsafe fn classify_once(base: usize, size: usize) -> Option<String> {
    if !classify_pending() || size < MIN_IMAGE_SIZE {
        return None;
    }
    let ped = mem::read_u64(base + G_LOCAL_PLAYER_PED).map(|v| v as usize)?;
    if ped < 0x1_0000 {
        return None;
    }
    CLASSIFY_DONE.store(true, Ordering::Release);

    let get_from_hash: unsafe extern "win64" fn(u64, *mut u32, u8) -> *const u8 =
        unsafe { std::mem::transmute(base + FN_GET_BASE_MODEL_FROM_HASH) };
    let is_vehicle: unsafe extern "win64" fn(u32) -> u8 =
        unsafe { std::mem::transmute(base + FN_IS_VEHICLE_MODEL) };

    let names = leonida_menu::vehicles::all_model_names();
    let mut typed: Vec<(String, u32)> = Vec::with_capacity(names.len());
    for name in names {
        let key = crate::game_actions::model_key(name);
        let mut id: u32 = 0x3F_FFFF;
        let ptr = unsafe { get_from_hash(key, &mut id, 0) } as usize;
        let id = id & 0x3F_FFFF;
        if ptr < 0x1_0000 || id == 0x3F_FFFF || unsafe { is_vehicle(id) } == 0 {
            continue;
        }
        let Some(vtype) = read_u32(ptr + MODEL_VEH_TYPE) else {
            continue;
        };
        typed.push((name.to_owned(), vtype));
    }

    let groups = leonida_menu::vehicles::group_by_vehicle_type(&typed);
    let n_groups = groups.len();
    let n_models = typed.len();
    if n_groups > 0 {
        leonida_menu::vehicles::set_classified(groups);
        Some(format!("vehicles: classified {n_models} models into {n_groups} groups"))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_small_image_size() {
        // SAFETY: rejected before any memory dereference.
        assert!(unsafe { start(0x1000, 0x1000, "test_vehicle", 0x1234_5678) }.is_err());
    }
}
