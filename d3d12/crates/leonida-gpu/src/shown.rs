//! Leonida (diagnostics): what the swap chain really shows, frames made by frame generation too.
//!
//! With `LEONIDA_CAPTURE=<folder>` and `LEONIDA_CAPTURE_SHOWN=1`, every buffer the native swap
//! chain presents while a file named `rec` is in the folder is saved as `shown-<n>.png` (half
//! size), and `shown-times.txt` gets a line `<n> <our presents so far> <microseconds since 1970>`
//! for it.
//!
//! Why: the capture at our present ([`crate::capture`]) saves the frames the title renders. With
//! DLSS Frame Generation ([`crate::fg`]) the screen also shows a frame made between each two of
//! them, which Streamline presents on the native swap chain behind its proxy, from a thread of its
//! own: the frames where its ghosting, smears and flashes would be seen were never saved.
//!
//! How: the native swap chain's `Present` and `Present1` (slots 8 and 22 of its table) are
//! replaced by functions of ours. Right before the real call, the buffer about to be shown is
//! copied into a read-back buffer by a list of ours on the queue the swap chain presents on
//! (its `GetDevice`, or the queue the presenter made it with), so the copy runs after whatever the
//! presenter queued for that buffer and before the present itself. A thread of ours waits for the
//! copy and writes the file. Eight copies may be in the air; a present that finds none free is not
//! saved (counted in the log).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{HRESULT, Interface};

/// Copies that may be in the air at once.
const SLOTS: usize = 8;
/// `Present`'s slot in a swap chain's table (`IDXGISwapChain`).
const PRESENT: usize = 8;
/// `Present1`'s slot (`IDXGISwapChain1`).
const PRESENT1: usize = 22;

/// The read-back buffer a slot copies into, and the footprint it was made for.
struct Readback {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    size: u64,
}

struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    readback: Option<Readback>,
    busy: bool,
}

struct Hook {
    /// The queue the presenter made the swap chain with (Streamline's native swap chain gives none
    /// through `GetDevice`).
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    sent: AtomicU64,
    slots: Mutex<Vec<Slot>>,
    jobs: Mutex<std::sync::mpsc::Sender<Job>>,
}

// SAFETY: Direct3D 12 objects are free-threaded; the slots are behind their lock.
unsafe impl Send for Hook {}
unsafe impl Sync for Hook {}

/// A copy sent to the card: its slot, the fence value it signals, the present's number, our
/// presents so far.
struct Job {
    slot: usize,
    value: u64,
    n: u64,
    ours: u64,
    us: u128,
}

static HOOK: OnceLock<Hook> = OnceLock::new();
/// Presents of the native swap chain so far; those saved; those not saved for want of a slot.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether this capture is asked for: a capture folder and `LEONIDA_CAPTURE_SHOWN=1`.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::capture::folder().is_some() && std::env::var_os("LEONIDA_CAPTURE_SHOWN").is_some_and(|v| v == "1")
    })
}

/// The method tables patched: (table, the `Present` it held, the `Present1` it held or 0).
static TABLES: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// The `Present` and `Present1` the table of `this` held before ours.
fn originals(this: *mut core::ffi::c_void) -> Option<(usize, usize)> {
    // SAFETY: `this` is a live COM object whose present is being called: its first word is its table.
    let table = unsafe { *(this as *const usize) };
    let tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    tables.iter().find(|t| t.0 == table).or_else(|| tables.first()).map(|t| (t.1, t.2))
}

/// After the presenter's swap chain is made: hooks the native swap chain's presents (the one
/// behind Streamline's proxy when frame generation started, else `swap_chain` itself).
pub(crate) fn install(swap_chain: &IDXGISwapChain3, device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if !wanted() || HOOK.get().is_some() {
        return;
    }
    let native: IDXGISwapChain = match crate::fg::native_swap_chain(swap_chain) {
        Some(native) => native,
        None => match swap_chain.cast() {
            Ok(own) => own,
            Err(_) => return,
        },
    };
    let Some(hook) = make_hook(device, queue) else {
        tracing::warn!("shown frames: no fence or lists; not captured (LEONIDA_CAPTURE_SHOWN)");
        return;
    };
    if HOOK.set(hook).is_err() {
        return;
    }
    // Every interface the swap chain gives, as the presenter may hold any of them: each distinct
    // table gets ours, `Present1` only in tables of IDXGISwapChain1 or later (slot 22 is past the
    // end of a table of IDXGISwapChain alone).
    let mut held: Vec<windows::core::IUnknown> = Vec::new();
    let mut tables: Vec<(usize, bool)> = Vec::new();
    let mut note = |raw: *mut core::ffi::c_void, has1: bool| {
        // SAFETY: a live interface pointer: its first word is its table.
        let table = unsafe { *(raw as *const usize) };
        match tables.iter_mut().find(|t| t.0 == table) {
            Some(t) => t.1 |= has1,
            None => tables.push((table, has1)),
        }
    };
    note(native.as_raw(), false);
    macro_rules! also {
        ($i:ty) => {
            if let Ok(x) = native.cast::<$i>() {
                note(x.as_raw(), true);
                if let Ok(u) = x.cast::<windows::core::IUnknown>() {
                    held.push(u);
                }
            }
        };
    }
    also!(IDXGISwapChain1);
    also!(IDXGISwapChain2);
    also!(IDXGISwapChain3);
    also!(IDXGISwapChain4);
    let mut patched = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    for &(table, has1) in &tables {
        let table = table as *mut usize;
        let mut kept = [0usize; 2];
        for (k, (slot, ours)) in [(PRESENT, present as *const () as usize), (PRESENT1, present1 as *const () as usize)].into_iter().enumerate() {
            if slot == PRESENT1 && !has1 {
                continue;
            }
            // SAFETY: the slot lies in the table (Present1 only in tables of IDXGISwapChain1 or later);
            // made writable for the exchange and put back after.
            unsafe {
                let at = table.add(slot);
                let mut was = 0u32;
                if windows_sys::Win32::System::Memory::VirtualProtect(
                    at as *const core::ffi::c_void,
                    size_of::<usize>(),
                    windows_sys::Win32::System::Memory::PAGE_READWRITE,
                    &mut was,
                ) == 0
                {
                    tracing::warn!(slot, "shown frames: a table of the swap chain could not be written");
                    continue;
                }
                kept[k] = at.read();
                at.write(ours);
                let mut back = was;
                let _ = windows_sys::Win32::System::Memory::VirtualProtect(at as *const core::ffi::c_void, size_of::<usize>(), was, &mut back);
            }
        }
        patched.push((table as usize, kept[0], kept[1]));
    }
    let behind_proxy = native.as_raw() != swap_chain.as_raw();
    tracing::info!(
        behind_proxy,
        tables = patched.len(),
        "shown frames: every buffer the swap chain presents is saved as shown-<n>.png while recording (LEONIDA_CAPTURE_SHOWN)"
    );
    drop(patched);
    // The native swap chain stays alive with the presenter's; ours are not kept.
    drop(held);
    drop(native);
}
fn make_hook(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Option<Hook> {
    // SAFETY: plain object creation.
    unsafe {
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            list.Close().ok()?;
            slots.push(Slot { allocator, list, readback: None, busy: false });
        }
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let device = device.clone();
        std::thread::Builder::new()
            .name("leonida-shown".into())
            .spawn(move || saver(receive, device))
            .ok()?;
        Some(Hook { queue: queue.clone(), fence, sent: AtomicU64::new(0), slots: Mutex::new(slots), jobs: Mutex::new(send) })
    }
}

type PresentFn = unsafe extern "system" fn(*mut core::ffi::c_void, u32, u32) -> HRESULT;
type Present1Fn =
    unsafe extern "system" fn(*mut core::ffi::c_void, u32, u32, *const DXGI_PRESENT_PARAMETERS) -> HRESULT;

unsafe extern "system" fn present(this: *mut core::ffi::c_void, sync: u32, flags: u32) -> HRESULT {
    copy_shown(this, flags);
    let Some((original, _)) = originals(this) else { return HRESULT(0x8000_4005_u32 as i32) };
    // SAFETY: the function the table held before ours, called as it would have been.
    unsafe {
        let original: PresentFn = std::mem::transmute(original);
        original(this, sync, flags)
    }
}

unsafe extern "system" fn present1(
    this: *mut core::ffi::c_void,
    sync: u32,
    flags: u32,
    params: *const DXGI_PRESENT_PARAMETERS,
) -> HRESULT {
    copy_shown(this, flags);
    let Some((_, original)) = originals(this).filter(|o| o.1 != 0) else { return HRESULT(0x8000_4005_u32 as i32) };
    // SAFETY: as [`present`].
    unsafe {
        let original: Present1Fn = std::mem::transmute(original);
        original(this, sync, flags, params)
    }
}

/// Said once per reason: why a present's buffer was not copied.
fn missed(why: &'static str) {
    static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&why) {
        said.push(why);
        tracing::warn!(why, "shown frames: a present's buffer not copied");
    }
}

/// Whether a file named `rec` is in the capture folder, looked at no more than every 50 ms.
fn recording() -> bool {
    static AT: Mutex<Option<(std::time::Instant, bool)>> = Mutex::new(None);
    let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((when, on)) = *at
        && when.elapsed() < std::time::Duration::from_millis(50)
    {
        return on;
    }
    let on = std::env::var_os("LEONIDA_CAPTURE_ALL").is_some_and(|v| v == "1")
        || crate::capture::folder().is_some_and(|f| f.join("rec").exists());
    *at = Some((std::time::Instant::now(), on));
    on
}

/// In the hooked present of swap chain `this`: the buffer about to be shown, copied out.
fn copy_shown(this: *mut core::ffi::c_void, flags: u32) {
    // DXGI_PRESENT_TEST shows nothing.
    if flags & DXGI_PRESENT_TEST.0 != 0 || this.is_null() {
        return;
    }
    let n = COUNTS[0].fetch_add(1, Relaxed) + 1;
    if n == 1 {
        // SAFETY: a live COM object: its first word is its table.
        let table = unsafe { *(this as *const usize) };
        tracing::info!(table = format_args!("{table:#x}"), flags, "shown frames: the swap chain's first present came through ours");
    }
    let Some(hook) = HOOK.get() else { return };
    if !recording() {
        return;
    }
    // SAFETY: `this` is the live swap chain whose present is being called; borrowed, not released.
    let Some(chain) = (unsafe { IDXGISwapChain::from_raw_borrowed(&this) }) else { return };
    let Ok(chain) = chain.cast::<IDXGISwapChain3>() else {
        missed("not an IDXGISwapChain3");
        return;
    };
    // SAFETY: plain queries of a live swap chain; `GetDevice` of a Direct3D 12 swap chain is the
    // queue it presents on.
    let (buffer, queue) = unsafe {
        let index = chain.GetCurrentBackBufferIndex();
        let Ok(buffer) = chain.GetBuffer::<ID3D12Resource>(index) else {
            missed("GetBuffer failed");
            return;
        };
        // The queue it presents on, where it says; else the one the presenter made it with.
        let queue = chain.GetDevice::<ID3D12CommandQueue>().unwrap_or_else(|_| hook.queue.clone());
        (buffer, queue)
    };
    // SAFETY: plain queries of live objects.
    let (desc, device) = unsafe {
        let desc = buffer.GetDesc();
        let mut device: Option<ID3D12Device> = None;
        if buffer.GetDevice(&mut device).is_err() {
            missed("the buffer gave no device");
            return;
        }
        let Some(device) = device else { return };
        (desc, device)
    };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    // SAFETY: a live texture's description; outputs for its one subresource.
    unsafe { device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total)) };
    let mut slots = hook.slots.lock().unwrap_or_else(|e| e.into_inner());
    let Some(index) = slots.iter().position(|s| !s.busy) else {
        COUNTS[2].fetch_add(1, Relaxed);
        return;
    };
    let slot = &mut slots[index];
    if slot.readback.as_ref().is_none_or(|r| r.size < total) {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        let ok = unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rdesc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
        };
        let Some(made) = made.filter(|_| ok.is_ok()) else {
            missed("no read-back buffer");
            return;
        };
        slot.readback = Some(Readback { buffer: made, footprint, size: total });
    }
    let Some(readback) = slot.readback.as_mut() else { return };
    readback.footprint = footprint;
    // SAFETY: an allocator of ours whose last list has run (the slot is free only after its fence);
    // the copy names live resources; the buffer is in the present state at a present.
    unsafe {
        if slot.allocator.Reset().is_err() || slot.list.Reset(&slot.allocator, None).is_err() {
            missed("the list could not be reset");
            return;
        }
        let barrier = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&buffer),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        slot.list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback.buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        slot.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        slot.list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT)]);
        if slot.list.Close().is_err() {
            return;
        }
        let list: ID3D12CommandList = match slot.list.cast() {
            Ok(l) => l,
            Err(_) => return,
        };
        queue.ExecuteCommandLists(&[Some(list)]);
        let value = hook.sent.fetch_add(1, Relaxed) + 1;
        if queue.Signal(&hook.fence, value).is_err() {
            missed("the queue's signal failed");
            return;
        }
        slot.busy = true;
        let us = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros());
        let job = Job { slot: index, value, n, ours: crate::queue::presented(), us };
        let _ = hook.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(job);
    }
}

struct EventHandle(HANDLE);

impl Drop for EventHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: event handle created by `CreateEventW`; closed once on drop.
            let _ = unsafe { CloseHandle(self.0) };
            self.0 = HANDLE::default();
        }
    }
}

/// The thread that waits for each copy, takes its bytes out and frees its slot; the file is
/// written by a thread of its own, as the capture at our present does.
fn saver(jobs: std::sync::mpsc::Receiver<Job>, _device: ID3D12Device) {
    // SAFETY: a plain auto-reset event of ours.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else { return };
    let event = EventHandle(event);
    while let Ok(job) = jobs.recv() {
        let Some(hook) = HOOK.get() else { return };
        // SAFETY: our fence and event.
        unsafe {
            if hook.fence.GetCompletedValue() < job.value && hook.fence.SetEventOnCompletion(job.value, event.0).is_ok() {
                WaitForSingleObject(event.0, INFINITE);
            }
        }
        let taken = {
            let mut slots = hook.slots.lock().unwrap_or_else(|e| e.into_inner());
            let slot = &mut slots[job.slot];
            let taken = slot.readback.as_ref().and_then(|r| take_bytes(r));
            slot.busy = false;
            taken
        };
        let Some((rows, width, height, pitch, bgra)) = taken else { continue };
        COUNTS[1].fetch_add(1, Relaxed);
        let (n, ours, us) = (job.n, job.ours, job.us);
        std::thread::spawn(move || {
            crate::capture::save_named(&format!("shown-{n}"), width, height, pitch, bgra, &rows);
            note_time(n, ours, us);
        });
        let shown = COUNTS[0].load(Relaxed);
        if shown.is_power_of_two() && shown >= 64 {
            tracing::info!(
                presents = shown,
                saved = COUNTS[1].load(Relaxed),
                no_slot = COUNTS[2].load(Relaxed),
                "shown frames: presents of the swap chain, saved, not saved for want of a free copy"
            );
        }
    }
}

/// The bytes of a finished copy: rows, width, height, row pitch, whether blue comes first.
fn take_bytes(r: &Readback) -> Option<(Vec<u8>, u32, u32, usize, bool)> {
    let f = r.footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(format = other.0, "shown frames: not 8-bit color; not saved");
            }
            return None;
        }
    };
    let len = f.RowPitch as usize * f.Height as usize;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (its fence was reached); the mapping spans the footprint's rows.
    unsafe {
        r.buffer.Map(0, None, Some(&mut data)).ok()?;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len).to_vec();
        r.buffer.Unmap(0, None);
        Some((rows, f.Width, f.Height, f.RowPitch as usize, bgra))
    }
}

/// A line of `shown-times.txt` for present `n`, made at time `us`.
fn note_time(n: u64, ours: u64, us: u128) {
    let Some(folder) = crate::capture::folder() else { return };
    use std::io::Write as _;
    if let Ok(mut file) = std::fs::OpenOptions::new().append(true).create(true).open(folder.join("shown-times.txt")) {
        let _ = writeln!(file, "{n} {ours} {us}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_handle_drop_closes_event_handle() {
        const CHILD_ENV: &str = "SHOWN_EVENT_DROP_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            // SAFETY: creates a plain unnamed auto-reset event owned by this guard.
            let raw = unsafe { CreateEventW(None, false, false, None) }.unwrap();
            let guard = EventHandle(raw);
            let mut flags = 0u32;
            // SAFETY: valid handle open in this isolated child process.
            let open_before = unsafe { windows_sys::Win32::Foundation::GetHandleInformation(raw.0, &mut flags) };
            assert_ne!(open_before, 0, "event handle should be open before drop");
            drop(guard);
            // SAFETY: isolated `--exact` subprocess; verify Drop closed `raw`.
            let open_after = unsafe { windows_sys::Win32::Foundation::GetHandleInformation(raw.0, &mut flags) };
            assert_eq!(open_after, 0, "EventHandle::drop should close the event handle");
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "shown::tests::event_handle_drop_closes_event_handle",
                "--nocapture",
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "shown event handle drop check failed (status={:?}, stdout={stdout})",
            out.status
        );
    }
}
