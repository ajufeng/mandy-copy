//! Integration test for renderer port #2 (`port_descriptors::import`): verifies
//! that `RtlCopyMemory`/`CopyMemory`, `RtlMoveMemory`/`MoveMemory`, `memcpy_s`,
//! and `memmove_s` are wrapped when `LEONIDA_PORT_DESCRIPTORS=1`, preserve copy
//! semantics, and reject re-wrapping their own wrapper addresses.
#![cfg(windows)]

unsafe extern "system-unwind" fn fake_rtl_copy(to: *mut u8, from: *const u8, n: usize) {
    // SAFETY: test-owned non-overlapping buffers.
    unsafe { std::ptr::copy(from, to, n) };
}

unsafe extern "system-unwind" fn fake_copy_s(
    to: *mut u8,
    dst_max: usize,
    from: *const u8,
    n: usize,
) -> i32 {
    if to.is_null() || from.is_null() || n > dst_max {
        return 22;
    }
    // SAFETY: test-owned buffers, bounds checked above.
    unsafe { std::ptr::copy(from, to, n) };
    0
}

#[test]
fn port_descriptors_import_wraps_rtl_and_safe_memory_copies() {
    const CHILD: &str = "PORT_DESCRIPTORS_IMPORT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "port_descriptors_import_wraps_rtl_and_safe_memory_copies",
            ])
            .env(CHILD, "1")
            .env("LEONIDA_PORT_DESCRIPTORS", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let rtl_real = fake_rtl_copy as *const () as usize;
    let safe_real = fake_copy_s as *const () as usize;

    for sym in ["RtlCopyMemory", "CopyMemory", "RtlMoveMemory", "MoveMemory"] {
        let wrapped = leonida_gpu::port_descriptors::import(sym, rtl_real);
        assert_ne!(wrapped, rtl_real, "{sym} must be wrapped under port 2");
        assert_eq!(
            leonida_gpu::port_descriptors::import(sym, wrapped),
            wrapped,
            "re-wrapping {sym} must not recurse"
        );
        assert_eq!(
            leonida_gpu::port_descriptors::import(sym, 0xdead_beef),
            wrapped,
            "subsequent import must not overwrite bound target for {sym}"
        );
        let src = [0xAAu8, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        let mut dst = [0u8; 8];
        // SAFETY: `wrapped` is our 3-arg void-returning wrapper for `sym`.
        unsafe {
            let f: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) =
                std::mem::transmute(wrapped);
            f(dst.as_mut_ptr(), src.as_ptr(), src.len());
        }
        assert_eq!(dst, src);
    }

    for sym in ["memcpy_s", "memmove_s"] {
        let wrapped = leonida_gpu::port_descriptors::import(sym, safe_real);
        assert_ne!(wrapped, safe_real, "{sym} must be wrapped under port 2");
        assert_eq!(
            leonida_gpu::port_descriptors::import(sym, wrapped),
            wrapped,
            "re-wrapping {sym} must not recurse"
        );
        assert_eq!(
            leonida_gpu::port_descriptors::import(sym, 0xdead_beef),
            wrapped,
            "subsequent import must not overwrite bound target for {sym}"
        );
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 8];
        // SAFETY: `wrapped` is our 4-arg `errno_t`-returning wrapper for `sym`.
        let err = unsafe {
            let f: unsafe extern "system-unwind" fn(*mut u8, usize, *const u8, usize) -> i32 =
                std::mem::transmute(wrapped);
            f(dst.as_mut_ptr(), dst.len(), src.as_ptr(), src.len())
        };
        assert_eq!(err, 0);
        assert_eq!(dst, src);
    }
}
