//! Agility 1.620+ native asynchronous buffer copies in the submission upload prelude.
use super::*;
use std::collections::HashSet;
use std::ffi::c_void;
use windows::core::{GUID, Interface};

// The pinned windows crate ends at List10. These are the public ABI from
// Microsoft.Direct3D.D3D12 1.621.0, build/native/include/d3d12.h.
const ASYNC_COMMANDS: D3D12_FEATURE = D3D12_FEATURE(63);
const NATIVE: i32 = 2;
const LIST12_IID: GUID = GUID::from_u128(0x9524ea5e_c1b0_4fe5_a203_a75abc5d8e3a);

#[repr(C)]
struct List12Prefix {
    base: ID3D12GraphicsCommandList10_Vtbl,
    // List11 adds WaitBarrier and SignalBarrier, in that order.
    wait_barrier: *const c_void,
    signal_barrier: *const c_void,
    copy_buffer_regions: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *const u64, *const *mut c_void, *const u64, *const u64),
}
const _: () = assert!(std::mem::offset_of!(List12Prefix, copy_buffer_regions) == 88 * size_of::<*mut c_void>());

fn native(device: &ID3D12Device) -> bool {
    // D3D12_FEATURE_DATA_ASYNC_COMMANDS contains one 32-bit enum, Impl.
    // A fallback implementation (1) loops over the legacy calls.
    let mut implementation = 0i32;
    let mut barriers = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: both writable destinations match the feature and its byte count.
    unsafe {
        device.CheckFeatureSupport(ASYNC_COMMANDS, (&raw mut implementation).cast(), size_of_val(&implementation) as u32).is_ok()
            && implementation == NATIVE
            && device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut barriers).cast(), size_of_val(&barriers) as u32).is_ok()
            && barriers.EnhancedBarriersSupported.as_bool()
    }
}

pub(super) fn enabled(host: &Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = std::env::var_os("LEONIDA_BATCH_UPLOAD_REGIONS").is_none_or(|v| v != "0") && native(&host.device);
        tracing::info!(enabled, "native batched upload regions");
        enabled
    })
}

type Run = (usize, u64, usize);

/// Each independent buffer contributes at most one region. In particular,
/// distinct byte ranges of the same buffer never share an unordered batch.
fn heads<'a, K>(
    groups: impl Iterator<Item = (K, &'a [Run])> + Clone,
) -> impl Iterator<Item = (K, Run)> + Clone {
    groups.filter_map(|(dest, runs)| runs.first().map(|&run| (dest, run)))
}

pub(super) fn legacy_runs(runs: &[Run], batched: bool) -> &[Run] {
    if batched { runs.get(1..).unwrap_or_default() } else { runs }
}

fn batch_size<K: Eq + std::hash::Hash>(
    source: K,
    firsts: impl Iterator<Item = (K, Run)> + Clone,
) -> Option<u32> {
    // For small uploads the extra barrier and packing cost would buy only
    // one or two fewer copy commands. A single heavily fragmented buffer
    // keeps its original path without allocating batch storage.
    let count = u32::try_from(firsts.clone().count()).ok()?;
    if count < 4 {
        return None;
    }
    let mut seen = HashSet::with_capacity(count as usize);
    for (dest, (offset, at, size)) in firsts {
        if dest == source || !seen.insert(dest) || size == 0
            || offset.checked_add(size).is_none() || at.checked_add(size as u64).is_none()
        {
            return None;
        }
    }
    Some(count)
}

/// Records and flushes the first range for every nonempty group, or returns
/// false with the list untouched. The caller records the remaining copies in order.
/// The upload and all destinations are independently allocated buffers, alive
/// through execution. Ranges are in bounds. Destinations are in COMMON at the
/// start of a fresh direct ExecuteCommandLists, with no preceding accesses.
pub(super) unsafe fn record<'a>(
    list: &ID3D12GraphicsCommandList,
    source: &ID3D12Resource,
    groups: impl Iterator<Item = (&'a ID3D12Resource, &'a [Run])> + Clone,
) -> bool {
    let firsts = heads(groups.map(|(dest, runs)| (dest.as_raw(), runs)));
    let Some(count) = batch_size(source.as_raw(), firsts.clone()) else {
        return false;
    };

    let mut raw = std::ptr::null_mut();
    // SAFETY: QueryInterface returns an owned List12 pointer. List7 is one
    // of its base interfaces and owns/releases that reference. Keep the exact
    // returned pointer for CopyBufferRegions.
    if unsafe { list.query(&LIST12_IID, &mut raw) }.is_err() || raw.is_null() {
        return false;
    }
    let inherited = unsafe { ID3D12GraphicsCommandList7::from_raw(raw) };
    let vtable = unsafe { &**raw.cast::<*const List12Prefix>() };
    let mut dests = Vec::with_capacity(count as usize);
    let mut to = Vec::with_capacity(count as usize);
    let sources = vec![source.as_raw(); count as usize];
    let mut from = Vec::with_capacity(count as usize);
    let mut sizes = Vec::with_capacity(count as usize);
    for (dest, (offset, at, size)) in firsts {
        dests.push(dest);
        to.push(offset as u64);
        from.push(at);
        sizes.push(size as u64);
    }
    // Finish and flush the async writes before the legacy scatter/hash
    // transitions. Buffers have no layout and can now enter legacy use as
    // COMMON (Enhanced Barriers spec, Interop with legacy ResourceBarrier).
    let flush = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COPY,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    let barrier = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &flush },
    };
    // SAFETY: native capability is required by both callers; all arrays
    // have count entries and their backing storage lives through the call.
    unsafe {
        (vtable.copy_buffer_regions)(raw, count, dests.as_ptr(), to.as_ptr(), sources.as_ptr(), from.as_ptr(), sizes.as_ptr());
        inherited.Barrier(&[barrier]);
    }
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!(regions = count, "recorded native batched upload regions"));
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_regions_require_independent_destination_buffers() {
        let runs = [(2, 8, 8), (5, 0, 3), (16, 7, 1)];
        let groups = [(1, &runs[..]), (2, &runs[..1]), (3, &runs[..1]), (4, &runs[..1]), (5, &[][..])];
        let firsts = heads(groups.into_iter());
        assert_eq!(batch_size(0, firsts.clone()), Some(4));
        assert!(firsts.clone().all(|(_, run)| run == runs[0]));
        assert_eq!(legacy_runs(&runs, true), &runs[1..]);
        assert_eq!(legacy_runs(&runs, false), &runs);
        assert!(legacy_runs(&[], true).is_empty());
        assert_eq!(batch_size(0, heads([(1, &runs[..])].into_iter())), None);
        assert_eq!(batch_size(1, firsts.clone()), None, "source is also a destination");
        assert_eq!(batch_size(0, firsts.clone().chain([(2, runs[0])])), None, "duplicate destination group");
        for bad in [(1, 0, 0), (usize::MAX, 0, 1), (0, u64::MAX, 1)] {
            assert_eq!(batch_size(0, firsts.clone().chain([(6, bad)])), None);
        }
    }

    #[test]
    #[ignore = "requires an app-local 621 runtime and a native async-commands driver"]
    fn native_upload_regions_preserve_bytes_across_legacy_copies() {
        let _factory = {
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::core::PCSTR;

            let directory = std::env::var("LEONIDA_TEST_AGILITY_621_DIR").expect("explicit Agility 1.621 DLL directory");
            let directory = std::ffi::CString::new(format!("{directory}\\")).unwrap();
            // SAFETY: the directory string is live and the test runs alone before device creation.
            unsafe {
                let mut config: Option<ID3D12SDKConfiguration1> = None;
                D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).unwrap();
                let factory: ID3D12DeviceFactory = config.unwrap()
                    .CreateDeviceFactory(621, PCSTR(directory.as_ptr().cast())).unwrap();
                factory.ApplyToGlobalState().unwrap();
                factory
            }
        };
        let host = host().expect("D3D12 device");
        assert!(native(&host.device), "driver must expose native Async Commands and enhanced barriers");
        let (upload, mapped) = host.upload_buffer(64).unwrap();
        let a = host.uav_buffer(16).unwrap();
        let b = host.uav_buffer(16).unwrap();
        let c = host.uav_buffer(16).unwrap();
        let d = host.uav_buffer(16).unwrap();
        let back = host.read_back_buffer(64).unwrap();
        let cmd = host.new_list().unwrap();
        let mut result = [0u8; 64];
        // SAFETY: all resources and their ranges are live throughout synchronous execution.
        unsafe {
            for i in 0..64 {
                mapped.add(i).write(i as u8 + 1);
            }
            let groups = [
                (&a, &[(0, 16, 16), (8, 32, 8), (4, 48, 4)][..]),
                (&b, &[(0, 0, 16)][..]),
                (&c, &[(0, 32, 16)][..]),
                (&d, &[(0, 48, 16)][..]),
            ];
            assert!(record(&cmd.list, &upload, groups.into_iter()), "native List12 batch was not issued");
            for (dest, runs) in groups {
                for &(to, from, size) in legacy_runs(runs, true) {
                    cmd.list.CopyBufferRegion(dest, to as u64, &upload, from, size as u64);
                }
            }
            cmd.list.ResourceBarrier(&[
                transition(&a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&c, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&d, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            cmd.list.CopyBufferRegion(&back, 0, &a, 0, 16);
            cmd.list.CopyBufferRegion(&back, 16, &b, 0, 16);
            cmd.list.CopyBufferRegion(&back, 32, &c, 0, 16);
            cmd.list.CopyBufferRegion(&back, 48, &d, 0, 16);
        }
        cmd.defer_read_back(back, result.as_mut_ptr(), [64, 1, 64]);
        cmd.close();
        host.execute_sync_internal(&cmd);
        assert_eq!(&result[..16], &[17, 18, 19, 20, 49, 50, 51, 52, 33, 34, 35, 36, 37, 38, 39, 40]);
        assert_eq!(&result[16..32], &(1u8..=16).collect::<Vec<_>>());
        assert_eq!(&result[32..], &(33u8..=64).collect::<Vec<_>>());
    }
}
