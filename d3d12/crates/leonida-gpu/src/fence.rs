//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

/// Sets an event handle the title gave (the frame events' handles too).
pub(crate) fn set_event_handle(event: usize) {
    set_event(event);
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        // A null event means "block until reached", as on a PC.
        // `LEONIDA_FENCE_BLOCK=0` gives back what was before: fail at once
        // (or after 250 ms when submissions are `late`).
        drop(waiters);
        return without_event(this, value, crate::toggled!("LEONIDA_FENCE_BLOCK"));
    }
    waiters.push((value, event as usize));
    S_OK
}
/// A wait for `value` with no event: [`block`] (`blocking`), or what was
/// before it (`LEONIDA_FENCE_BLOCK=0`).
fn without_event(this: This, value: u64, blocking: bool) -> HRESULT {
    if blocking {
        return block(this, value);
    }
    #[cfg(windows)]
    let fence = fence(this);
    // With submissions sent to the card and not waited for
    // (`crate::host::late`) the signal may be behind them: they are
    // settled, which sets it.
    #[cfg(windows)]
    if crate::host::late() {
        crate::queue::before_sync();
        crate::host::settle_for_fence();
        if fence.value.load(Ordering::Acquire) >= value {
            return S_OK;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
        loop {
            let current = fence.value.load(Ordering::Acquire);
            if current >= value {
                return S_OK;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let ms = (deadline - now).as_millis().min(10) as u32;
            // SAFETY: wait on the atomic u64 until woken by WakeByAddressAll or timeout.
            unsafe {
                windows_sys::Win32::System::Threading::WaitOnAddress(
                    (&raw const fence.value).cast(),
                    (&raw const current).cast(),
                    size_of::<u64>(),
                    ms.max(1),
                );
            }
            crate::queue::release_held(false);
        }
        if fence.value.load(Ordering::Acquire) >= value {
            return S_OK;
        }
        tracing::warn!(value, "blocking fence wait timed out");
        return E_NOTIMPL;
    }
    // shortcut: a null event means "block until reached"; nothing can
    // reach it while no GPU work runs, so fail instead of hanging.
    tracing::warn!(value, "blocking fence wait not implemented");
    E_NOTIMPL
}
/// How long a blocking wait may see nothing move (the fence's value, the card's
/// finished submissions) before it lets the title go on.
const STALL: std::time::Duration = std::time::Duration::from_secs(10);
/// `DXGI_ERROR_DEVICE_REMOVED`.
const DEVICE_REMOVED: HRESULT = 0x887A_0005_u32 as i32;

/// A blocking wait for `value` with no event: held queues are let go and
/// what is in the air settled, then it waits for the value, as a PC's wait
/// does (no time-out: one that gave up would let a title that ignores the
/// code go on as if the GPU were done). It ends early only when the device
/// is removed (`DXGI_ERROR_DEVICE_REMOVED`) or when nothing has moved for
/// [`STALL`] (`S_OK`, logged, as the gates of the queues are let go).
fn block(this: This, value: u64) -> HRESULT {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            value,
            completed = completed(this),
            "fence: a wait with no event blocks until the value (LEONIDA_FENCE_BLOCK=0: not implemented)"
        );
    }
    #[cfg(windows)]
    {
        crate::queue::before_sync();
        if crate::host::late() {
            crate::host::settle_for_fence();
        }
        crate::queue::release_held(false);
    }
    let fence = fence(this);
    block_until(
        fence,
        value,
        STALL,
        || {
            #[cfg(windows)]
            {
                crate::host::finished_submission()
            }
            #[cfg(not(windows))]
            {
                0
            }
        },
        |current| {
            #[cfg(windows)]
            {
                // SAFETY: wait on the atomic u64 until woken by WakeByAddressAll or timeout.
                unsafe {
                    windows_sys::Win32::System::Threading::WaitOnAddress(
                        (&raw const fence.value).cast(),
                        (&raw const current).cast(),
                        size_of::<u64>(),
                        10,
                    );
                }
                crate::queue::release_held(false);
                if let Some(why) = crate::descriptor::host::device_removed() {
                    tracing::warn!(
                        value,
                        why,
                        "fence: the device was removed during a blocking wait"
                    );
                    return Some(DEVICE_REMOVED);
                }
            }
            #[cfg(not(windows))]
            {
                let _ = current;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            None
        },
    )
}

/// Calls `step` (which waits a little, and may end the wait with a code)
/// until the fence is at `value`; `moved` is a counter of other progress:
/// when neither it nor the value changes for `stall`, the wait ends with `S_OK`.
fn block_until(
    fence: &Fence,
    value: u64,
    stall: std::time::Duration,
    moved: impl Fn() -> u64,
    mut step: impl FnMut(u64) -> Option<HRESULT>,
) -> HRESULT {
    let mut seen = (fence.value.load(Ordering::Acquire), moved());
    let mut since = std::time::Instant::now();
    loop {
        let current = fence.value.load(Ordering::Acquire);
        if current >= value {
            return S_OK;
        }
        let now = (current, moved());
        if now != seen {
            seen = now;
            since = std::time::Instant::now();
        } else if since.elapsed() >= stall {
            tracing::warn!(
                value,
                current,
                "fence: nothing moved during a blocking wait: it is let go"
            );
            return S_OK;
        }
        if let Some(hr) = step(current) {
            return hr;
        }
    }
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
    drop(waiters);
    #[cfg(windows)]
    // SAFETY: wake any guest thread polling/blocking via WaitOnAddress on the fence's GPU VA.
    unsafe {
        windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const fence.value).cast());
    }
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    address(this)
}
/// [`gpu_address`] for our own callers.
pub(crate) fn address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn a_wait_with_no_event_blocks_until_the_value() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let at = f as usize;
        // Already there: no wait.
        assert_eq!(block(f, 1), S_OK);
        // The value comes from another thread while the wait is on.
        let began = std::time::Instant::now();
        let setter = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(80));
            set(at as This, 7);
        });
        assert_eq!(block(f, 7), S_OK);
        assert!(
            began.elapsed() >= std::time::Duration::from_millis(60),
            "it did not wait"
        );
        setter.join().unwrap();
        assert_eq!(completed(f), 7);
        // Through the method (`LEONIDA_FENCE_BLOCK` unset: on): the value is there.
        assert_eq!(set_event_on_completion(f, 7, std::ptr::null_mut()), S_OK);
        // `LEONIDA_FENCE_BLOCK=0`: what was before, a refusal at once.
        assert_eq!(without_event(f, 9, false), E_NOTIMPL);
        // Nothing moves: let go after the stall time, with S_OK.
        let (fence_ref, quiet) = (fence(f), std::time::Duration::from_millis(60));
        assert_eq!(
            block_until(
                fence_ref,
                99,
                quiet,
                || 0,
                |_| {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    None
                }
            ),
            S_OK
        );
        assert_eq!(completed(f), 7);
        // Other progress (a counter) keeps it waiting, a removed device ends it.
        let n = std::sync::atomic::AtomicU64::new(0);
        let mut steps = 0;
        let hr = block_until(
            fence_ref,
            99,
            quiet,
            || n.load(Ordering::Relaxed),
            |_| {
                steps += 1;
                n.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
                (steps == 30).then_some(DEVICE_REMOVED)
            },
        );
        assert_eq!((hr, steps), (DEVICE_REMOVED, 30));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
