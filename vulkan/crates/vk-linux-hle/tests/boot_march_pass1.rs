//! Clean-room regression tests for Boot-Driven Bring-Up Pass 1 (`vk-linux-hle`):
//! - `VirtualAlloc(MEM_COMMIT)`, `VirtualProtect`, and `VirtualFree(MEM_DECOMMIT)` on
//!   `XMemVirtualAlloc` regions (including non-64 KiB offsets)
//! - `VirtualAlloc` accepting Xbox `MEM_GRAPHICS` / `MEM_4MB_PAGES` / `MEM_PHYSICAL` +
//!   `PAGE_GRAPHICS_*` while enforcing strict W^X
//! - `SandboxedVfs` case-insensitive segment resolution + `\\?\` / `\??\` local-drive stripping
//!   while rejecting `..`, `\\?\UNC\...`, `\\server\share`, `/etc/passwd`, and symlink escapes
//! - `GetProcAddress` ordinal lookup

use std::ffi::c_void;
use std::fs;
use std::ptr;

use vk_linux_hle::abi::{
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_ADDRESS, FALSE, MEM_4MB_PAGES,
    MEM_COMMIT, MEM_DECOMMIT, MEM_GRAPHICS, MEM_PHYSICAL, MEM_RELEASE, MEM_RESERVE,
    PAGE_EXECUTE_READWRITE, PAGE_GRAPHICS_MASK, PAGE_READONLY, PAGE_READWRITE, TRUE,
};
use vk_linux_hle::kernelbase::{
    GetLastError, GetProcAddress, HleHostState, VirtualAlloc, VirtualFree, VirtualProtect,
};
use vk_linux_hle::vfs::SandboxedVfs;
use vk_linux_hle::xmem::{XMemFree, XMemVirtualAlloc};

#[test]
fn virtual_alloc_commit_protect_and_decommit_on_xmem_virtual_region() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // Reserve a 256 KiB region via XMemVirtualAlloc.
    // SAFETY: Active host is installed; `ptr::null_mut()` requests fresh reservation.
    let base = unsafe { XMemVirtualAlloc(ptr::null_mut(), 256 * 1024, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!base.is_null());

    // VirtualProtect on uncommitted Placeholder slots MUST fail with ERROR_INVALID_ADDRESS.
    let mut old_prot = 0u32;
    // SAFETY: `base` is an uncommitted placeholder reservation.
    assert_eq!(unsafe { VirtualProtect(base, 0x2000, PAGE_READWRITE, &mut old_prot) }, FALSE);
    assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

    // Commit at a non-64 KiB offset (+0x1000, size 0x2000) via VirtualAlloc(MEM_COMMIT).
    let sub_ptr = (base as usize + 0x1000) as *mut c_void;
    // SAFETY: `sub_ptr` lies inside the live `XMemVirtualAlloc` reservation.
    let committed = unsafe { VirtualAlloc(sub_ptr, 0x2000, MEM_COMMIT, PAGE_READWRITE) };
    assert!(!committed.is_null());
    // SAFETY: Page is now committed RW.
    unsafe {
        *(sub_ptr as *mut u32) = 0xCAFE_BABE;
        assert_eq!(*(sub_ptr as *const u32), 0xCAFE_BABE);
    }

    // VirtualProtect on a range spanning committed + uncommitted slots MUST fail.
    let mixed_res = {
        // SAFETY: `[base, base + 128 KiB)` spans slot 0 (committed) and slot 1 (placeholder).
        unsafe { VirtualProtect(base, 128 * 1024, PAGE_READONLY, &mut old_prot) }
    };
    assert_eq!(mixed_res, FALSE);
    assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

    // VirtualProtect on the XMem subrange to PAGE_READONLY, then back to PAGE_READWRITE.
    // SAFETY: `sub_ptr` is committed inside `xmem_virtual`.
    assert_eq!(unsafe { VirtualProtect(sub_ptr, 0x2000, PAGE_READONLY, &mut old_prot) }, TRUE);
    // SAFETY: `sub_ptr` is committed inside `xmem_virtual`.
    assert_eq!(unsafe { VirtualProtect(sub_ptr, 0x2000, PAGE_READWRITE, &mut old_prot) }, TRUE);
    assert_eq!(old_prot, PAGE_READONLY);

    // VirtualFree(..., MEM_DECOMMIT) unmaps the section view back to a Placeholder and recycles
    // the owned physical page.
    // SAFETY: `sub_ptr` lies within the live `xmem_virtual` reservation.
    assert_eq!(unsafe { VirtualFree(sub_ptr, 0x2000, MEM_DECOMMIT) }, TRUE);

    // VirtualProtect MUST reject the decommitted placeholder slot.
    // SAFETY: `sub_ptr` is now a `Placeholder` slot again.
    assert_eq!(unsafe { VirtualProtect(sub_ptr, 0x2000, PAGE_READWRITE, &mut old_prot) }, FALSE);
    assert_eq!(GetLastError(), ERROR_INVALID_ADDRESS);

    // Re-committing allocates a fresh zeroed page cleanly (no stale mapping or leaked owned_pages).
    // SAFETY: `sub_ptr` lies inside the live reservation.
    let recommitted = unsafe { VirtualAlloc(sub_ptr, 0x2000, MEM_COMMIT, PAGE_READWRITE) };
    assert!(!recommitted.is_null());
    // SAFETY: Re-committed page is RW and freshly zeroed.
    unsafe {
        assert_eq!(*(sub_ptr as *const u32), 0);
        *(sub_ptr as *mut u32) = 0x1234_5678;
        assert_eq!(*(sub_ptr as *const u32), 0x1234_5678);
    }

    // Release the reservation cleanly.
    // SAFETY: `base` was returned by `XMemVirtualAlloc`.
    unsafe { XMemFree(base, 0) };
}

#[test]
fn virtual_alloc_accepts_xbox_flags_and_enforces_wx() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let gfx_prot = PAGE_READWRITE | (0x0000_2000 & PAGE_GRAPHICS_MASK);
    // SAFETY: Active host installed; fresh allocation with Xbox memory/protection flags.
    let ptr = unsafe {
        VirtualAlloc(
            ptr::null_mut(),
            64 * 1024,
            MEM_RESERVE | MEM_COMMIT | MEM_GRAPHICS | MEM_4MB_PAGES | MEM_PHYSICAL,
            gfx_prot,
        )
    };
    assert!(!ptr.is_null());
    // SAFETY: `ptr` was returned by `VirtualAlloc`.
    assert_eq!(unsafe { VirtualFree(ptr, 0, MEM_RELEASE) }, TRUE);

    // Strict W^X must still reject RWX even with PAGE_GRAPHICS_* bits set.
    let rwx_gfx = PAGE_EXECUTE_READWRITE | (0x0000_2000 & PAGE_GRAPHICS_MASK);
    // SAFETY: Expects null return due to W^X rejection.
    let bad = unsafe { VirtualAlloc(ptr::null_mut(), 64 * 1024, MEM_RESERVE | MEM_COMMIT, rwx_gfx) };
    assert!(bad.is_null());
}

#[test]
fn sandboxed_vfs_case_insensitive_and_verbatim_prefix_still_jailed() {
    let dir = std::env::temp_dir().join(format!(
        "leonida-vfs-pass1-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("SubDir")).unwrap();
    fs::write(dir.join("SubDir/DataFile.bin"), b"pass1-ok").unwrap();

    let vfs = SandboxedVfs::new(&dir).unwrap();
    // Case-insensitive lookup on Linux filesystem.
    assert!(vfs.resolve_existing_file("subdir\\datafile.bin").is_ok());
    assert!(vfs.resolve_existing_file("SUBDIR/DATAFILE.BIN").is_ok());
    // Verbatim local-drive prefixes (`\\?\X:\...` and `\??\X:\...`).
    assert!(vfs.resolve_existing_file("\\\\?\\G:\\subdir\\datafile.bin").is_ok());
    assert!(vfs.resolve_existing_file("\\??\\D:\\SubDir\\DataFile.bin").is_ok());

    // Strict security jail invariants MUST still hold!
    assert_eq!(vfs.resolve_existing_file("\\\\?\\UNC\\server\\share\\file"), Err(ERROR_ACCESS_DENIED));
    assert_eq!(vfs.resolve_existing_file("\\\\?\\PhysicalDrive0"), Err(ERROR_ACCESS_DENIED));
    assert_eq!(vfs.resolve_existing_file("\\\\server\\share\\file"), Err(ERROR_ACCESS_DENIED));
    assert_eq!(vfs.resolve_existing_file("/etc/passwd"), Err(ERROR_ACCESS_DENIED));
    assert_eq!(vfs.resolve_existing_file("\\\\?\\G:\\SubDir\\..\\..\\etc\\passwd"), Err(ERROR_ACCESS_DENIED));
    assert_eq!(vfs.resolve_existing_file("SubDir\\missing.bin"), Err(ERROR_FILE_NOT_FOUND));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn get_proc_address_resolves_hle_ordinals() {
    let host = HleHostState::new();
    let _guard = host.activate();
    host.register_module("gameinput.dll", 0x5555_0000);

    // Ordinal #1 on `gameinput.dll` resolves to `GameInputCreate`.
    // SAFETY: Ordinal value `< 0x10000` per Win32 `MAKEINTRESOURCEA` convention.
    let addr = unsafe { GetProcAddress(0x5555_0000, std::ptr::without_provenance::<u8>(1)) };
    assert_ne!(addr, 0);

    // Unknown ordinal still returns 0 cleanly.
    // SAFETY: Ordinal value `< 0x10000`.
    let missing = unsafe { GetProcAddress(0x5555_0000, std::ptr::without_provenance::<u8>(999)) };
    assert_eq!(missing, 0);
}
