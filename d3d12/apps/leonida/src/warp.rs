//! Sky-Cam teleport and waypoint lookup for the F4 trainer menu (`game_actions`).
//!
//! Moves the local player (or their current vehicle) using the title's own
//! `StartLongSwitch` camera swoop, `FindGroundZ` world probe, and
//! `CEntity::SetPosition` vtable call on the title's thread.
//!
//! Every 1.0.2.1 RVA is gated on [`supported_build`] and bounds-checked against
//! the mapped image size so non-1.0.2.1 builds fall back cleanly.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use leonida_loader::game_actions::{Site, Sites};

use crate::player::mem;

/// 1.0.2.1 RVAs (live-verified on the Series X/S retail executable).
pub const G_LOCAL_PLAYER_PED: usize = 0x0AB5_6E38;
const G_WAYPOINT_MGR: usize = 0x074F_C268;
const FN_FIND_LOCAL_PLAYER_VEH: usize = 0x0511_0770;
const FN_FIND_GROUND_Z: usize = 0x04A9_9AA0;
const FN_START_LONG_SWITCH: usize = 0x0265_B230;
const FN_IS_SWITCH_ACTIVE: usize = 0x051E_D070;
const G_SWITCH_STATE: usize = 0x076D_4A40;

const MIN_IMAGE_SIZE: usize = G_LOCAL_PLAYER_PED + 8;

const ENTITY_VTABLE_SET_POSITION: usize = 0x178;
const ENTITY_FORWARD_AT: usize = 0x50;
const ENTITY_SECTOR_POS: usize = 0x70;
const ENTITY_SECTOR_X: usize = 0x7C;
const ENTITY_SECTOR_Y: usize = 0x7E;

/// Switch state where the camera has finished gliding and begins zooming in.
const ZOOM_IN_STATE: u32 = 4;
const SWITCH_TYPE_MEDIUM_SWOOP: u32 = 2;
const SWITCH_FLAGS_AUTO: u32 = 0x180;

/// Delay (s) before moving the entity during a Medium-swoop switch.
const TELEPORT_DELAY_SECS: f32 = 5.5;
/// Hard timeout (s) for a warp so a stuck switch or failed SetPosition never locks `ACTIVE`.
const WARP_TIMEOUT_SECS: f32 = 10.0;

/// Default Vice City landing spot (overridable with `LEONIDA_VICE_CITY=x,y,z`).
pub const DEFAULT_VICE_CITY: [f32; 3] = [-403.4, 337.3, 9.0];

/// Lock-free flag polled by `game_actions::work_waits` each frame.
static ACTIVE: AtomicBool = AtomicBool::new(false);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AlignedVec4([f32; 4]);

#[derive(Debug, Clone)]
struct Warp {
    start: [f32; 3],
    target: [f32; 3],
    started: Instant,
    teleported: bool,
    landed_at: Option<Instant>,
}

static WARP: OnceLock<Mutex<Option<Warp>>> = OnceLock::new();
/// Cached saved position: `None` = not yet loaded from disk, `Some(val)` = loaded/set.
static SAVED_POS: OnceLock<Mutex<Option<Option<[f32; 3]>>>> = OnceLock::new();

fn state() -> &'static Mutex<Option<Warp>> {
    WARP.get_or_init(|| Mutex::new(None))
}

fn saved_slot() -> &'static Mutex<Option<Option<[f32; 3]>>> {
    SAVED_POS.get_or_init(|| Mutex::new(None))
}

/// Returns `true` only when the pattern-scanned `Site::PlayerPed` matches the
/// verified 1.0.2.1 executable and `image_size` covers all 1.0.2.1 RVAs used here.
pub fn supported_build(sites: &Sites, image_size: usize) -> bool {
    sites.get(Site::PlayerPed) == Some(G_LOCAL_PLAYER_PED) && image_size >= MIN_IMAGE_SIZE
}

fn read_u8(addr: usize) -> Option<u8> {
    mem::read_vec(addr, 1).map(|b| b[0])
}

fn read_u16(addr: usize) -> Option<u16> {
    let b = mem::read_vec(addr, 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32(addr: usize) -> Option<u32> {
    let b = mem::read_vec(addr, 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f32(addr: usize) -> Option<f32> {
    let b = mem::read_vec(addr, 4)?;
    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn in_image(addr: usize, base: usize, size: usize) -> bool {
    addr >= base && addr < base.saturating_add(size)
}

/// Whether a Sky-Cam warp is currently advancing (lock-free, safe from `frame_hook`).
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

fn saved_file() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(base).join("Leonida").join("saved_position.txt"))
}

/// Writes `pos` to `path` with LF line endings.
pub fn save_position_to(path: &Path, pos: [f32; 3]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, format!("{:.2},{:.2},{:.2}\n", pos[0], pos[1], pos[2]))
}

/// Reads a saved position from `path`.
pub fn load_position_from(path: &Path) -> Option<[f32; 3]> {
    let text = std::fs::read_to_string(path).ok()?;
    parse_coords(text.trim())
}

/// Remembers a world position for the F4 `Save position` / `Saved position` items,
/// persisting it to `%LOCALAPPDATA%\Leonida\saved_position.txt` so it survives restarts.
///
/// Always updates the in-memory cache for the current session; returns `Err` when the
/// disk write fails so callers can inform the user that the position is session-only.
pub fn save_position(pos: [f32; 3]) -> Result<(), String> {
    *saved_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(Some(pos));
    let Some(path) = saved_file() else {
        return Err("LOCALAPPDATA is not set".to_owned());
    };
    save_position_to(&path, pos).map_err(|e| e.to_string())
}

/// Returns the last saved world position (loaded from disk at most once, then cached).
pub fn saved_position() -> Option<[f32; 3]> {
    let mut guard = saved_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cached) = *guard {
        return cached;
    }
    let loaded = saved_file().and_then(|p| load_position_from(&p));
    *guard = Some(loaded);
    loaded
}

/// Returns `LEONIDA_VICE_CITY=x,y,z` if set to three finite floats, else [`DEFAULT_VICE_CITY`].
pub fn vice_city_coords() -> [f32; 3] {
    std::env::var("LEONIDA_VICE_CITY")
        .ok()
        .and_then(|text| parse_coords(&text))
        .unwrap_or(DEFAULT_VICE_CITY)
}

/// Parses `"x,y,z"` into three finite floats.
pub fn parse_coords(text: &str) -> Option<[f32; 3]> {
    let mut parts = text.split(',');
    let x: f32 = parts.next()?.trim().parse().ok()?;
    let y: f32 = parts.next()?.trim().parse().ok()?;
    let z: f32 = parts.next()?.trim().parse().ok()?;
    (parts.next().is_none() && x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
}

/// Returns the player's current vehicle entity if driving, otherwise the player ped.
/// Must run on the title's thread.
unsafe fn player_entity(base: usize, size: usize) -> Option<usize> {
    if size < MIN_IMAGE_SIZE {
        return None;
    }
    let ped = mem::read_u64(base + G_LOCAL_PLAYER_PED)? as usize;
    if ped < 0x1_0000 {
        return None;
    }
    // SAFETY: verified `FindLocalPlayerVehicle` helper on the title's thread.
    let find: unsafe extern "win64" fn() -> usize =
        unsafe { std::mem::transmute(base + FN_FIND_LOCAL_PLAYER_VEH) };
    let vehicle = unsafe { find() };
    Some(if vehicle >= 0x1_0000 { vehicle } else { ped })
}

/// Reads an entity's world position from its sector-local position and sector indices.
pub fn entity_position(entity: usize) -> Option<[f32; 3]> {
    let lx = read_f32(entity + ENTITY_SECTOR_POS)?;
    let ly = read_f32(entity + ENTITY_SECTOR_POS + 4)?;
    let lz = read_f32(entity + ENTITY_SECTOR_POS + 8)?;
    let sx = read_u16(entity + ENTITY_SECTOR_X)? as i16;
    let sy = read_u16(entity + ENTITY_SECTOR_Y)? as i16;
    let pos = [lx + f32::from(sx) * 32.0, ly + f32::from(sy) * 32.0, lz];
    pos.iter().all(|v| v.is_finite()).then_some(pos)
}

/// Calls `CEntity::SetPosition` through the entity's vtable (`+0x178`).
/// Must run on the title's thread.
unsafe fn set_position(base: usize, size: usize, entity: usize, pos: [f32; 3]) -> bool {
    if !pos.iter().all(|v| v.is_finite()) {
        return false;
    }
    let Some(vtable) = mem::read_u64(entity).map(|v| v as usize) else {
        return false;
    };
    if !in_image(vtable, base, size) {
        return false;
    }
    let Some(func_addr) = mem::read_u64(vtable + ENTITY_VTABLE_SET_POSITION).map(|v| v as usize) else {
        return false;
    };
    if !in_image(func_addr, base, size) {
        return false;
    }
    // SAFETY: verified `CEntity::SetPosition` vtable slot inside the title image; world/physics/warp flags set.
    let function: unsafe extern "win64" fn(usize, *const AlignedVec4, u8, u8, u8) =
        unsafe { std::mem::transmute(func_addr) };
    let vec = AlignedVec4([pos[0], pos[1], pos[2], 0.0]);
    unsafe { function(entity, &vec, 1, 1, 1) };
    true
}

/// Probes ground Z at `(x, y)` via the title's WorldProbe helper.
/// Must run on the title's thread.
pub(crate) unsafe fn ground_z(base: usize, size: usize, x: f32, y: f32) -> Option<f32> {
    if size < MIN_IMAGE_SIZE {
        return None;
    }
    // SAFETY: verified `FindGroundZ` helper on the title's thread.
    let find: unsafe extern "win64" fn(*const AlignedVec4, u32, *mut f32) -> i32 =
        unsafe { std::mem::transmute(base + FN_FIND_GROUND_Z) };
    for start_z in [200.0f32, 600.0, 60.0] {
        let start = AlignedVec4([x, y, start_z, 0.0]);
        let mut result = 0.0f32;
        if unsafe { find(&start, 0, &mut result) } != 0
            && result.is_finite()
            && (-200.0..1500.0).contains(&result)
        {
            return Some(result);
        }
    }
    None
}

/// Reads the map waypoint XY from `g_WaypointMgr` (blip position provider vtable `+0x28`,
/// falling back to the manager's `+0x14`/`+0x18` fields). Must run on the title's thread.
pub unsafe fn waypoint(base: usize, size: usize) -> Option<(f32, f32)> {
    if size < MIN_IMAGE_SIZE {
        return None;
    }
    let manager = mem::read_u64(base + G_WAYPOINT_MGR)? as usize;
    if manager < 0x1_0000 {
        return None;
    }
    let blip = mem::read_u64(manager + 0x08)? as usize;
    let is_active = read_u8(manager + 0x2E).unwrap_or(0);
    if blip >= 0x1_0000 {
        let provider = mem::read_u64(blip + 0xB0)? as usize;
        if provider >= 0x1_0000 {
            let vtable = mem::read_u64(provider)? as usize;
            if in_image(vtable, base, size) {
                let get_pos = mem::read_u64(vtable + 0x28)? as usize;
                if in_image(get_pos, base, size) {
                    // SAFETY: verified position-provider vtable slot inside the title image.
                    let function: unsafe extern "win64" fn(usize, *mut AlignedVec4) -> u8 =
                        unsafe { std::mem::transmute(get_pos) };
                    let mut out = AlignedVec4([0.0; 4]);
                    let ok = unsafe { function(provider, &mut out) };
                    if ok != 0
                        && out.0[0].is_finite()
                        && out.0[1].is_finite()
                        && (out.0[0].abs() > 0.01 || out.0[1].abs() > 0.01)
                    {
                        return Some((out.0[0], out.0[1]));
                    }
                }
            }
        }
    }
    if blip < 0x1_0000 && is_active == 0 {
        return None;
    }
    let x = read_f32(manager + 0x14)?;
    let y = read_f32(manager + 0x18)?;
    if x.is_finite() && y.is_finite() && (x.abs() > 0.01 || y.abs() > 0.01) {
        Some((x, y))
    } else {
        None
    }
}

/// Starts a Sky-Cam warp to `(x, y)` (and optional saved `z`, otherwise probes ground Z).
/// Must run on the title's thread.
pub unsafe fn start_sky_cam(base: usize, size: usize, x: f32, y: f32, z: Option<f32>) -> Result<String, String> {
    if size < MIN_IMAGE_SIZE {
        return Err("unsupported executable image size".to_owned());
    }
    if !x.is_finite() || !y.is_finite() {
        return Err("target coordinates are not finite".to_owned());
    }
    if active() {
        return Err("a warp is already running".to_owned());
    }
    let entity = unsafe { player_entity(base, size) }.ok_or_else(|| "player is not in the world".to_owned())?;
    let start = entity_position(entity).ok_or_else(|| "player position is unreadable".to_owned())?;
    let target_z = match z {
        Some(v) if v.is_finite() => v,
        _ => unsafe { ground_z(base, size, x, y) }.unwrap_or(start[2].max(8.0)),
    };

    // SAFETY: verified `StartLongSwitch` helper on the title's thread (lock not held during title call).
    let start_switch: unsafe extern "win64" fn(
        *const AlignedVec4,
        *const AlignedVec4,
        f32,
        u32,
        u8,
        u32,
    ) = unsafe { std::mem::transmute(base + FN_START_LONG_SWITCH) };
    let start_vec = AlignedVec4([start[0], start[1], start[2], 0.0]);
    let end_vec = AlignedVec4([x, y, target_z + 1.5, 0.0]);
    unsafe {
        start_switch(
            &start_vec,
            &end_vec,
            0.0,
            SWITCH_TYPE_MEDIUM_SWOOP,
            0,
            SWITCH_FLAGS_AUTO,
        );
    }

    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(Warp {
        start,
        target: [x, y, target_z],
        started: Instant::now(),
        teleported: false,
        landed_at: None,
    });
    ACTIVE.store(true, Ordering::Release);
    Ok(format!("warp started to ({x:.1}, {y:.1}, {:.1})", target_z + 1.0))
}

/// Moves the player (or their vehicle) forward by `distance` metres immediately via `CEntity::SetPosition`.
/// Must run on the title's thread.
pub unsafe fn step_forward(base: usize, size: usize, distance: f32) -> Result<String, String> {
    if size < MIN_IMAGE_SIZE {
        return Err("unsupported executable image size".to_owned());
    }
    if !distance.is_finite() {
        return Err("step distance is not finite".to_owned());
    }
    let entity = unsafe { player_entity(base, size) }.ok_or_else(|| "player is not in the world".to_owned())?;
    let here = entity_position(entity).ok_or_else(|| "player position is unreadable".to_owned())?;
    let fx = read_f32(entity + ENTITY_FORWARD_AT).ok_or_else(|| "player heading is unreadable".to_owned())?;
    let fy = read_f32(entity + ENTITY_FORWARD_AT + 4).ok_or_else(|| "player heading is unreadable".to_owned())?;
    let len = (fx * fx + fy * fy).sqrt();
    if !(len.is_finite() && len > 1.0e-3) {
        return Err("player heading is invalid".to_owned());
    }
    let to = [
        here[0] + (fx / len) * distance,
        here[1] + (fy / len) * distance,
        here[2] + 0.25,
    ];
    if !to.iter().all(|v| v.is_finite()) {
        return Err("computed target coordinates are not finite".to_owned());
    }
    if unsafe { set_position(base, size, entity, to) } {
        Ok(format!(
            "stepped forward {distance:.0} m to ({:.1}, {:.1}, {:.1})",
            to[0], to[1], to[2]
        ))
    } else {
        Err("SetPosition vtable call failed".to_owned())
    }
}

/// Advances an active Sky-Cam warp on the title's thread.
/// Returns a log line when a state transition happens.
pub unsafe fn tick(base: usize, size: usize) -> Option<String> {
    if !active() || size < MIN_IMAGE_SIZE {
        return None;
    }
    let mut warp = {
        let guard = state().lock().unwrap_or_else(|e| e.into_inner());
        match guard.clone() {
            Some(w) => w,
            None => {
                ACTIVE.store(false, Ordering::Release);
                return None;
            }
        }
    };

    if let Some(landed) = warp.landed_at {
        if landed.elapsed().as_secs_f32() >= 2.0 {
            *state().lock().unwrap_or_else(|e| e.into_inner()) = None;
            ACTIVE.store(false, Ordering::Release);
        }
        return None;
    }

    let elapsed = warp.started.elapsed().as_secs_f32();
    let current_state = read_u32(base + G_SWITCH_STATE).unwrap_or(0);
    // SAFETY: verified `IsActive` helper on the title's thread (lock not held).
    let is_active_fn: unsafe extern "win64" fn() -> u8 =
        unsafe { std::mem::transmute(base + FN_IS_SWITCH_ACTIVE) };
    let switch_running = unsafe { is_active_fn() != 0 };

    let Some(entity) = (unsafe { player_entity(base, size) }) else {
        *state().lock().unwrap_or_else(|e| e.into_inner()) = None;
        ACTIVE.store(false, Ordering::Release);
        return Some("warp cancelled: player entity disappeared".to_owned());
    };

    let land = [warp.target[0], warp.target[1], warp.target[2] + 1.0];
    let mut message = None;

    if !warp.teleported {
        if elapsed >= TELEPORT_DELAY_SECS || current_state >= ZOOM_IN_STATE {
            if unsafe { set_position(base, size, entity, land) } {
                warp.teleported = true;
                message = Some(format!(
                    "warp moved entity at {elapsed:.2}s (state {current_state:#x}) to ({:.1}, {:.1}, {:.1})",
                    land[0], land[1], land[2]
                ));
            } else {
                *state().lock().unwrap_or_else(|e| e.into_inner()) = None;
                ACTIVE.store(false, Ordering::Release);
                return Some("warp cancelled: SetPosition failed".to_owned());
            }
        } else if let Some(cur) = entity_position(entity) {
            let drift = (cur[0] - warp.start[0]).abs()
                + (cur[1] - warp.start[1]).abs()
                + (cur[2] - warp.start[2]).abs();
            if drift > 0.1 {
                let _ = unsafe { set_position(base, size, entity, warp.start) };
            }
        }
    }

    if elapsed >= WARP_TIMEOUT_SECS && !warp.teleported {
        *state().lock().unwrap_or_else(|e| e.into_inner()) = None;
        ACTIVE.store(false, Ordering::Release);
        return Some(format!("warp timed out after {elapsed:.2}s"));
    }

    if warp.teleported && (!switch_running || elapsed >= WARP_TIMEOUT_SECS) {
        let _ = unsafe { set_position(base, size, entity, land) };
        warp.landed_at = Some(Instant::now());
        message = Some(format!(
            "warp landed at ({:.1}, {:.1}, {:.1}) after {elapsed:.2}s",
            land[0], land[1], land[2]
        ));
    }

    *state().lock().unwrap_or_else(|e| e.into_inner()) = Some(warp);
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_invalid_coords() {
        assert_eq!(parse_coords("10.5, -20.0, 3.25"), Some([10.5, -20.0, 3.25]));
        assert_eq!(parse_coords("1,2"), None);
        assert_eq!(parse_coords("1,2,3,4"), None);
        assert_eq!(parse_coords("nan,0,0"), None);
        assert_eq!(parse_coords("inf,0,0"), None);
    }

    #[test]
    fn save_and_load_position_uses_isolated_temp_file() {
        let path = std::env::temp_dir().join(format!(
            "leonida_warp_test_{}.txt",
            std::process::id()
        ));
        let pos = [100.25, -200.5, 15.75];
        save_position_to(&path, pos).unwrap();
        let raw = std::fs::read(&path).unwrap();
        assert!(!raw.contains(&b'\r'), "must write LF line endings");
        assert_eq!(load_position_from(&path), Some(pos));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_position_to_reports_write_failure_on_readonly_file() {
        let path = std::env::temp_dir().join(format!(
            "leonida_warp_ro_test_{}.txt",
            std::process::id()
        ));
        // Clean up any stale read-only file from a previous interrupted run.
        if let Ok(meta) = std::fs::metadata(&path) {
            let mut perms = meta.permissions();
            perms.set_readonly(false);
            let _ = std::fs::set_permissions(&path, perms);
        }
        save_position_to(&path, [1.0, 2.0, 3.0]).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&path, perms).unwrap();

        let err = save_position_to(&path, [4.0, 5.0, 6.0]).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(load_position_from(&path), Some([1.0, 2.0, 3.0]));

        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(&path, perms);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_non_finite_inputs_and_small_images() {
        // SAFETY: rejected before any memory dereference.
        assert!(unsafe { start_sky_cam(0x1000, 0x1000, f32::NAN, 0.0, None) }.is_err());
        assert!(unsafe { start_sky_cam(0x1000, MIN_IMAGE_SIZE, f32::INFINITY, 0.0, None) }.is_err());
        assert!(unsafe { step_forward(0x1000, MIN_IMAGE_SIZE, f32::NAN) }.is_err());
        assert!(unsafe { step_forward(0x1000, 0x1000, 10.0) }.is_err());
    }
}
