//! Redirects a checked call site to a Win64 callback before the original target.

use anyhow::{Context, Result, bail, ensure};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The saved Win64 volatile registers and return address.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers.
pub type Before = unsafe extern "C" fn(*mut Regs);
/// Whether `code` (5 bytes at address `site`) is `call target`.
fn is_call_to(code: &[u8], site: usize, target: usize) -> bool {
    code.len() >= 5
        && code[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]])))
            as usize
            == target
}

/// Preserves Win64 volatile registers and flags across the callback.
fn before_thunk(before: usize, resume: usize) -> Vec<u8> {
    let mut c = vec![
        0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
    ];
    c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]); // sub rsp, 0x88
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x7F, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu [rsp+..], xmmN
    }
    c.extend([0x48, 0x8D, 0x8C, 0x24, 0x88, 0, 0, 0]); // lea rcx, [rsp+0x88]: the saved registers
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x6F, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu xmmN, [rsp+..]
    }
    c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend([
        0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D,
    ]);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    c.extend((resume as u64).to_le_bytes());
    c
}

/// Our code on a fresh page near `near_to`, made executable.
fn place(near_to: usize, code: &[u8]) -> Result<usize> {
    if code.len() > 4096 {
        bail!("hook thunk too large");
    }
    let page = crate::tls::near(near_to, 0)?;
    // SAFETY: a fresh writable page of ours, 4096 bytes.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
    let mut old = 0;
    // SAFETY: our page.
    if unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(hook thunk) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: this region is our new executable thunk page.
    ensure!(
        unsafe { FlushInstructionCache(GetCurrentProcess(), page as _, code.len()) } != 0,
        "could not flush the callback instruction cache"
    );
    Ok(page as usize)
}

/// Writes `bytes` over the code at `at`.
///
/// # Safety
/// `at..at + bytes.len()` is mapped code no thread is running.
unsafe fn write_code(at: usize, bytes: &[u8]) -> Result<()> {
    let mut old = 0;
    // SAFETY: the caller's range.
    if unsafe { VirtualProtect(at as _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        bail!(
            "VirtualProtect(code) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: writable now; see the caller's promise.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        ensure!(
            VirtualProtect(at as _, bytes.len(), old, &mut old) != 0,
            "could not restore the title code protection"
        );
        ensure!(
            FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len()) != 0,
            "could not flush the title instruction cache"
        );
    }
    Ok(())
}

fn rel32(from_end: usize, to: usize) -> Result<[u8; 4]> {
    let rel = to as i64 - from_end as i64;
    match i32::try_from(rel) {
        Ok(r) => Ok(r.to_le_bytes()),
        Err(_) => bail!("hook thunk out of rel32 reach"),
    }
}

/// Redirects the `call target` at `site` to a thunk that runs `before`,
/// then `target`. Refuses (and changes nothing) unless the 5 bytes there
/// are that call.
///
/// # Safety
/// `site` is mapped title code that no thread runs yet.
pub unsafe fn redirect_call(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(site as *const u8, 5) };
    if !is_call_to(found, site, target) {
        bail!("call site {site:#x} does not target {target:#x}");
    }
    let thunk = place(site, &before_thunk(before as usize, target))?;
    let mut call = vec![0xE8];
    call.extend(rel32(site + 5, thunk)?);
    // SAFETY: the caller's promise.
    unsafe { write_code(site, &call) }
}

/// # Safety
/// The mapped site must be readable executable code that has yet to run.
pub unsafe fn patch_checked<const N: usize>(
    at: usize,
    fingerprint: u64,
    replacement: [u8; N],
) -> Result<()> {
    // SAFETY: the title image remains mapped and has yet to run.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, N) };
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });
    ensure!(hash == fingerprint, "unexpected title code at {at:#x}");
    unsafe { write_code(at, &replacement) }.context("patching a validated title code site")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_redirect_changes_one_argument_and_runs_the_original_target() {
        unsafe extern "C" fn before(regs: *mut Regs) {
            // SAFETY: the live thunk supplies its saved register block.
            unsafe { (*regs).r8 += 2 };
        }
        extern "system" fn target(a: u64, b: u64, c: u64, d: u64) -> u64 {
            1000 * a + 100 * b + 10 * c + d
        }

        let target = target as *const () as usize;
        let page = crate::tls::near(target, 0).unwrap();
        let base = page as usize;
        let save_stack = [0x48, 0x83, 0xec, 0x28];
        let mut code = save_stack.to_vec();
        let call = base + code.len();
        code.push(0xe8);
        code.extend(rel32(call + 5, target).unwrap());
        code.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
        // SAFETY: this test owns the fresh page and calls a Win64 stub.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            let mut old = 0;
            assert_ne!(
                VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old),
                0
            );
            let invoke: extern "system" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(page);
            assert!(redirect_call(call, target + 1, before).is_err());
            assert_eq!(invoke(1, 2, 3, 4), 1234);
            redirect_call(call, target, before).unwrap();
            assert_eq!(invoke(1, 2, 3, 4), 1254);
        }
    }
}
