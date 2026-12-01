//! EXE static TLS index-0 redirection for PE32+ executables mapped via `LoadLibraryExW`.
//!
//! An x86-64 executable compiled for TLS slot 0 emits `mov r64, gs:[0x58]` followed by `[r64]`
//! directly without reading `_tls_index`. When mapped via `LoadLibraryExW` as a DLL inside
//! `leonida-vk.exe`, Windows assigns a non-zero TLS index (`index > 0`).
//!
//! This module rewrites every `mov r64, gs:[0x58]` site in executable sections into a near
//! (`rel32`) call to a register-preserving thunk (`mov r, gs:[0x58]; lea r, [r + index*8]; ret`)
//! and zeroes `_tls_index`, keeping cross-thread native Windows static TLS 100% intact across
//! every native `CreateThread` worker.

/// Length in bytes of `mov r64, gs:[0x58]` (`65 [48|4C] 8B ModRM 25 58 00 00 00`).
pub const GS58_LOAD_LEN: usize = 9;
/// Byte stride per register thunk (16 registers x 32 bytes = 512 bytes, inside one 4 KiB page).
pub const TLS_THUNK_STRIDE: usize = 32;

/// Rewrites every 9-byte `mov r64, gs:[0x58]` instruction (`reg != rsp`) in `code` (mapped at
/// `code_va`) into `call rel32 (thunks_va + reg * 32); nop4` (`0F 1F 40 00`).
///
/// Returns the number of patched load sites, or `None` if `thunks_va` is outside signed 32-bit
/// `rel32` reach of any matched site.
pub fn patch_gs58_loads(code: &mut [u8], code_va: usize, thunks_va: usize) -> Option<usize> {
    let mut patched = 0usize;
    let mut i = 0usize;
    while i + GS58_LOAD_LEN <= code.len() {
        let c = &code[i..i + GS58_LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if (rex & 0x04) != 0 { 8 } else { 0 };
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && (c[3] & 0xC7) == 0x04
            && c[4..] == [0x25, 0x58, 0x00, 0x00, 0x00]
            && reg != 4
        {
            let target = thunks_va.checked_add(reg * TLS_THUNK_STRIDE)? as i128;
            let next_rip = code_va.checked_add(i + 5)? as i128;
            let rel = i32::try_from(target - next_rip).ok()?;
            code[i] = 0xE8;
            code[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
            code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
            patched += 1;
            i += GS58_LOAD_LEN;
        } else {
            i += 1;
        }
    }
    Some(patched)
}

/// Encodes one register-preserving TLS redirect thunk into `buf`:
/// `mov r, gs:[0x58]; lea r, [r + index*8]; ret` (leaves CPU flags untouched).
pub fn encode_tls_thunk(reg: u8, tls_index: u32) -> Vec<u8> {
    debug_assert!(reg < 16);
    let r = reg >> 3;
    let low = reg & 7;
    let disp = tls_index.wrapping_mul(8).to_le_bytes();
    let mut code = Vec::with_capacity(20);
    // `mov r64, gs:[0x58]`
    code.extend_from_slice(&[
        0x65,
        0x48 | (r << 2),
        0x8B,
        (low << 3) | 4,
        0x25,
        0x58,
        0x00,
        0x00,
        0x00,
    ]);
    // `lea r64, [r64 + disp32]`
    code.extend_from_slice(&[0x48 | (r << 2) | r, 0x8D, 0x80 | (low << 3) | low]);
    if low == 4 {
        // SIB byte required for `[rsp/r12 + disp32]`.
        code.push(0x24);
    }
    code.extend_from_slice(&disp);
    // `ret`
    code.push(0xC3);
    code
}

#[cfg(windows)]
mod win_impl {
    use std::ffi::c_void;

    use vk_linux_loader::{DIR_TLS, IMAGE_SCN_MEM_EXECUTE, PeImage};
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::{TLS_THUNK_STRIDE, encode_tls_thunk, patch_gs58_loads};
    use crate::error::WinLoaderError;
    use crate::prepare::TLS64_ADDRESS_OF_INDEX_OFFSET;

    /// RAII handle owning the near 4 KiB executable TLS thunk page allocated for a redirected EXE.
    #[derive(Debug)]
    pub struct TlsThunkBlock {
        base: *mut u8,
    }

    // SAFETY: The thunk page is immutable `PAGE_EXECUTE_READ` memory released once on drop.
    unsafe impl Send for TlsThunkBlock {}
    // SAFETY: See `Send` invariant above.
    unsafe impl Sync for TlsThunkBlock {}

    impl TlsThunkBlock {
        /// Base virtual address of the 16-register TLS thunk table.
        #[inline]
        pub fn base_addr(&self) -> usize {
            self.base as usize
        }
    }

    impl Drop for TlsThunkBlock {
        fn drop(&mut self) {
            if !self.base.is_null() {
                // SAFETY: `self.base` was allocated with `VirtualAlloc(MEM_RESERVE | MEM_COMMIT)`
                // and is only dropped after `FreeLibrary` unmaps the guest image.
                unsafe {
                    let _ = VirtualFree(self.base.cast::<c_void>(), 0, MEM_RELEASE);
                }
                self.base = std::ptr::null_mut();
            }
        }
    }

    /// Outcome of [`redirect_exe_static_tls`].
    #[derive(Debug)]
    pub struct TlsRedirectResult {
        /// Original OS-assigned TLS index (`> 0`) redirected to slot 0 semantics.
        pub assigned_index: u32,
        /// Live virtual address of `_tls_index` inside the mapped image (restored to
        /// `assigned_index` right before `FreeLibrary` so OS TLS slot teardown frees the right
        /// slot instead of slot 0).
        pub index_slot_va: usize,
        /// Number of `mov r64, gs:[0x58]` sites rewritten in executable sections.
        pub patched_sites: usize,
        /// RAII handle owning the near executable thunk page.
        pub thunk_block: TlsThunkBlock,
    }

    /// Maximum OS TLS index whose `index * 8` byte offset fits in a non-negative x86-64 `disp32`
    /// (`lea r64, [r64 + disp32]` sign-extends 32-bit displacements).
    const MAX_REDIRECTABLE_TLS_INDEX: u32 = (i32::MAX as u32) / 8;

    /// Redirects static TLS slot-0 loads for an executable mapped at `base` when the OS assigned
    /// `_tls_index != 0`.
    ///
    /// # Safety
    /// `base` must be the live `LoadLibraryExW` mapping described by `image`, and no guest code
    /// inside the image may be executing yet.
    pub unsafe fn redirect_exe_static_tls(
        base: usize,
        image: &PeImage,
    ) -> Result<Option<TlsRedirectResult>, WinLoaderError> {
        if image.tls.is_none() {
            return Ok(None);
        }
        let tls_dir = image.data_directories[DIR_TLS];
        if !tls_dir.is_present() {
            return Ok(None);
        }
        let img_len = image.size_of_image as usize;
        let img_end = base
            .checked_add(img_len)
            .ok_or_else(|| WinLoaderError::TlsRedirect("mapped image end VA overflow".into()))?;
        let index_ptr_va = base
            .checked_add(tls_dir.rva as usize)
            .and_then(|v| v.checked_add(TLS64_ADDRESS_OF_INDEX_OFFSET))
            .filter(|&va| va.checked_add(std::mem::size_of::<usize>()).is_some_and(|e| e <= img_end))
            .ok_or_else(|| WinLoaderError::TlsRedirect("TLS AddressOfIndex field outside image".into()))?;
        // SAFETY: `index_ptr_va..index_ptr_va + size_of::<usize>()` was just verified inside
        // `[base, base + size_of_image)`.
        let index_at_addr = unsafe { (index_ptr_va as *const usize).read_unaligned() };
        if index_at_addr == 0 {
            return Ok(None);
        }
        // Validate that the live relocated `AddressOfIndex` pointer lies strictly inside the
        // mapped image before reading or writing it (guards against missing/malicious DIR64 relocs).
        if index_at_addr < base
            || index_at_addr
                .checked_add(std::mem::size_of::<u32>())
                .is_none_or(|end| end > img_end)
        {
            return Err(WinLoaderError::TlsRedirect(format!(
                "relocated TLS AddressOfIndex {index_at_addr:#x} lies outside mapped image [{base:#x}, {img_end:#x})"
            )));
        }
        let index_at = index_at_addr as *mut u32;
        // SAFETY: `[index_at, index_at + 4)` was just verified strictly inside `[base, img_end)`.
        let assigned_index = unsafe { index_at.read_unaligned() };
        if assigned_index == 0 {
            return Ok(None);
        }
        if assigned_index > MAX_REDIRECTABLE_TLS_INDEX {
            return Err(WinLoaderError::TlsRedirect(format!(
                "OS TLS index {assigned_index} exceeds signed disp32 limit ({MAX_REDIRECTABLE_TLS_INDEX})"
            )));
        }

        let page = allocate_near_page(base, img_len)?;
        let thunk_block = emit_thunk_page(page, assigned_index)?;
        let thunks_va = thunk_block.base_addr();

        let mut patched_sites = 0usize;
        for sec in image
            .sections
            .iter()
            .filter(|s| (s.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0)
        {
            let sec_len = sec.mapped_size() as usize;
            if sec_len == 0 {
                continue;
            }
            let sec_start = base
                .checked_add(sec.virtual_address as usize)
                .ok_or_else(|| WinLoaderError::TlsRedirect("executable section VA overflow".into()))?;
            let sec_end = sec_start
                .checked_add(sec_len)
                .filter(|&end| end <= img_end)
                .ok_or_else(|| {
                    WinLoaderError::TlsRedirect("executable section exceeds mapped image".into())
                })?;
            let _ = sec_end;
            let mut old_prot = 0u32;
            // SAFETY: `[sec_start, sec_start + sec_len)` is verified inside `[base, img_end)`.
            if unsafe {
                VirtualProtect(
                    sec_start as *const c_void,
                    sec_len,
                    PAGE_EXECUTE_READWRITE,
                    &mut old_prot,
                )
            } == 0
            {
                // SAFETY: `GetLastError` is valid immediately after failed `VirtualProtect`.
                let code = unsafe { GetLastError() };
                return Err(WinLoaderError::VirtualProtect {
                    context: "TLS redirect code section",
                    code,
                });
            }
            // SAFETY: Section is writable and no guest code is executing yet.
            let code_slice = unsafe { std::slice::from_raw_parts_mut(sec_start as *mut u8, sec_len) };
            let count = patch_gs58_loads(code_slice, sec_start, thunks_va);
            let mut ignored = 0u32;
            // SAFETY: Restoring original protection and flushing I-cache for our own patched code.
            unsafe {
                let _ = VirtualProtect(sec_start as *const c_void, sec_len, old_prot, &mut ignored);
                let _ = FlushInstructionCache(
                    GetCurrentProcess(),
                    sec_start as *const c_void,
                    sec_len,
                );
            }
            let count = count.ok_or_else(|| {
                WinLoaderError::TlsRedirect("TLS thunk page exceeded rel32 reach".into())
            })?;
            patched_sites += count;
        }

        // Zero `_tls_index` so CRT helpers that read `_tls_index` index into `&array[assigned_index]`.
        let mut old_idx_prot = 0u32;
        // SAFETY: `[index_at, index_at + 4)` was verified inside `[base, img_end)`.
        let idx_prot_ok = unsafe {
            VirtualProtect(index_at.cast::<c_void>(), 4, PAGE_READWRITE, &mut old_idx_prot) != 0
        };
        if !idx_prot_ok {
            // SAFETY: `GetLastError` is valid after failed `VirtualProtect`.
            let code = unsafe { GetLastError() };
            return Err(WinLoaderError::VirtualProtect {
                context: "zeroing _tls_index",
                code,
            });
        }
        // SAFETY: `_tls_index` is now writable.
        unsafe { index_at.write_unaligned(0) };
        let mut ignored = 0u32;
        // SAFETY: Restoring original protection on `_tls_index`.
        unsafe {
            let _ = VirtualProtect(index_at.cast::<c_void>(), 4, old_idx_prot, &mut ignored);
        }

        tracing::info!(
            assigned_index,
            patched_sites,
            thunks_va = format_args!("{thunks_va:#x}"),
            "redirected EXE static TLS index 0"
        );
        Ok(Some(TlsRedirectResult {
            assigned_index,
            index_slot_va: index_at_addr,
            patched_sites,
            thunk_block,
        }))
    }

    /// Restores `_tls_index` at `index_slot_va` back to `assigned_index` immediately before
    /// `FreeLibrary` so Windows/Wine's `LdrUnloadDll` releases the module's real TLS slot rather
    /// than slot 0.
    ///
    /// # Safety
    /// `index_slot_va` must still lie inside the mapped module before `FreeLibrary` is called.
    pub unsafe fn restore_exe_tls_index(index_slot_va: usize, assigned_index: u32) {
        if index_slot_va == 0 || assigned_index == 0 {
            return;
        }
        let ptr = index_slot_va as *mut u32;
        let mut old_prot = 0u32;
        // SAFETY: `ptr` points to the 4-byte `_tls_index` slot inside the still-mapped image.
        if unsafe { VirtualProtect(ptr.cast::<c_void>(), 4, PAGE_READWRITE, &mut old_prot) } != 0 {
            // SAFETY: Slot is writable.
            unsafe { ptr.write_unaligned(assigned_index) };
            let mut ignored = 0u32;
            // SAFETY: Restoring original protection.
            unsafe {
                let _ = VirtualProtect(ptr.cast::<c_void>(), 4, old_prot, &mut ignored);
            }
        }
    }

    fn emit_thunk_page(page: *mut u8, tls_index: u32) -> Result<TlsThunkBlock, WinLoaderError> {
        // Fill unused bytes with `int3` (`0xCC`) so stray jumps trap deterministically.
        // SAFETY: `page` is a fresh 4096-byte `PAGE_READWRITE` allocation.
        unsafe {
            std::ptr::write_bytes(page, 0xCC, 4096);
        }
        for reg in 0..16u8 {
            let bytes = encode_tls_thunk(reg, tls_index);
            debug_assert!(bytes.len() <= TLS_THUNK_STRIDE);
            // SAFETY: `reg * 32 + bytes.len() <= 512 < 4096`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    page.add(usize::from(reg) * TLS_THUNK_STRIDE),
                    bytes.len(),
                );
            }
        }
        let mut old_prot = 0u32;
        // SAFETY: Transitioning our private thunk page from RW to RX (strict W^X).
        if unsafe {
            VirtualProtect(page.cast::<c_void>(), 4096, PAGE_EXECUTE_READ, &mut old_prot)
        } == 0
        {
            // SAFETY: `GetLastError` is valid after failed `VirtualProtect`.
            let code = unsafe { GetLastError() };
            // SAFETY: Freeing our failed page allocation.
            unsafe {
                let _ = VirtualFree(page.cast::<c_void>(), 0, MEM_RELEASE);
            }
            return Err(WinLoaderError::VirtualProtect {
                context: "sealing TLS thunk page RX",
                code,
            });
        }
        // SAFETY: Flushing instruction cache for newly sealed executable thunk page.
        unsafe {
            let _ = FlushInstructionCache(GetCurrentProcess(), page.cast::<c_void>(), 4096);
        }
        Ok(TlsThunkBlock { base: page })
    }

    fn allocate_near_page(base: usize, image_size: usize) -> Result<*mut u8, WinLoaderError> {
        const GRANULE: usize = 0x1_0000;
        if image_size >= (1usize << 30) {
            return Err(WinLoaderError::TlsRedirect(
                "image exceeds 1 GiB rel32 TLS thunk reach".into(),
            ));
        }
        let above = base
            .saturating_add(image_size)
            .next_multiple_of(GRANULE);
        for k in 0..(1usize << 14) {
            let delta = (k + 1) * GRANULE;
            for hint in [base.checked_sub(delta), above.checked_add(k * GRANULE)] {
                let Some(hint) = hint else { continue };
                if hint < GRANULE {
                    continue;
                }
                // SAFETY: Requesting a fresh private 4 KiB allocation at a free hint address.
                let ptr = unsafe {
                    VirtualAlloc(
                        hint as *const c_void,
                        4096,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    )
                };
                if !ptr.is_null() {
                    let got = ptr as usize;
                    let dist_start = (got as i128 - base as i128).abs();
                    let dist_end = (got as i128 - (base + image_size) as i128).abs();
                    if dist_start < (i32::MAX as i128 - 0x1000)
                        && dist_end < (i32::MAX as i128 - 0x1000)
                    {
                        return Ok(ptr.cast::<u8>());
                    }
                    // Out of rel32 reach; release and continue searching.
                    // SAFETY: `ptr` was just returned by `VirtualAlloc`.
                    unsafe {
                        let _ = VirtualFree(ptr, 0, MEM_RELEASE);
                    }
                }
            }
        }
        Err(WinLoaderError::TlsRedirect(
            "could not allocate executable TLS thunk page within rel32 reach".into(),
        ))
    }
}

#[cfg(windows)]
pub use win_impl::{TlsRedirectResult, TlsThunkBlock, redirect_exe_static_tls, restore_exe_tls_index};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_gs58_loads_rewrites_rax_r8_r12_and_skips_rsp() {
        let mut code = Vec::new();
        // `mov rax, gs:[0x58]` (reg 0)
        code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0]);
        // `mov rsp, gs:[0x58]` (reg 4 — must be skipped!)
        code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x24, 0x25, 0x58, 0, 0, 0]);
        // `mov r8, gs:[0x58]` (reg 8)
        code.extend_from_slice(&[0x65, 0x4C, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0]);
        // `mov r12, gs:[0x58]` (reg 12)
        code.extend_from_slice(&[0x65, 0x4C, 0x8B, 0x24, 0x25, 0x58, 0, 0, 0]);

        let code_va = 0x1_4000_1000usize;
        let thunks_va = 0x1_4001_0000usize;
        let patched = patch_gs58_loads(&mut code, code_va, thunks_va).unwrap();
        assert_eq!(patched, 3);
        assert_eq!(code[0], 0xE8);
        assert_eq!(&code[5..9], &[0x0F, 0x1F, 0x40, 0x00]);
        // rsp load untouched
        assert_eq!(code[9], 0x65);
        // r8 & r12 patched
        assert_eq!(code[18], 0xE8);
        assert_eq!(code[27], 0xE8);
    }

    #[test]
    fn encode_tls_thunk_includes_sib_for_r12() {
        let rax = encode_tls_thunk(0, 3);
        assert_eq!(rax.last(), Some(&0xC3));
        let r12 = encode_tls_thunk(12, 3);
        assert_eq!(r12.len(), rax.len() + 1, "r12 requires SIB byte 0x24");
        assert_eq!(r12[12], 0x24);
        assert_eq!(r12.last(), Some(&0xC3));
    }
}
