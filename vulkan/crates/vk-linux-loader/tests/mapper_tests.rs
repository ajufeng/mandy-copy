//! Integration tests for [`vk_linux_loader::MappedPeModule`], W^X enforcement,
//! [`UnresolvedImportPolicy::LogAndStub`], and live module metadata tracking.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use vk_linux_loader::{
    GuestTeb, ImportResolver, LoadError, MapOptions, MappedPeModule, SyntheticPeBuilder,
    UnresolvedImportPolicy, lookup_live_module_metadata,
};

struct EmptyResolver;

impl ImportResolver for EmptyResolver {
    fn resolve_by_name(&self, _dll: &str, _name: &str) -> Option<usize> {
        None
    }

    fn resolve_by_ordinal(&self, _dll: &str, _ordinal: u16) -> Option<usize> {
        None
    }
}

#[test]
fn rejects_rwx_section_by_default() {
    let built = SyntheticPeBuilder::new().with_rwx_text(true).build();
    let err = MappedPeModule::load(&built.bytes, &EmptyResolver, MapOptions::default())
        .err()
        .expect("RWX section must be rejected under default W^X policy");
    assert!(matches!(err, LoadError::RwxSectionRejected { .. }));
}

#[test]
fn returns_structured_unresolved_import_error_and_supports_log_and_stub() {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("missing.dll", "MissingProc");
    let built = b.build();

    let err = MappedPeModule::load(&built.bytes, &EmptyResolver, MapOptions::default())
        .err()
        .expect("missing import must error under default policy");
    assert!(matches!(
        err,
        LoadError::UnresolvedImport { ref dll, ref symbol }
        if dll == "missing.dll" && symbol == "MissingProc"
    ));

    let module = MappedPeModule::load(
        &built.bytes,
        &EmptyResolver,
        MapOptions {
            unresolved_import_policy: UnresolvedImportPolicy::LogAndStub,
            ..MapOptions::default()
        },
    )
    .expect("LogAndStub must bind unresolved imports to safe stub thunks");
    assert_eq!(
        module.unresolved_imports(),
        &[("missing.dll".to_string(), "MissingProc".to_string())]
    );
    let base = module.mapped_base();
    assert!(lookup_live_module_metadata(base).is_some());
    drop(module);
    assert!(lookup_live_module_metadata(base).is_none());
}

#[test]
fn rejects_non_executable_entry_point_and_tls_callback() {
    let mut b = SyntheticPeBuilder::new();
    b.add_rodata("not_code", 8, &[0xC3; 8]);
    let plan = b.plan_layout();
    b.set_tls(&[1, 2, 3, 4], &[plan.rodata_rvas["not_code"]]);
    let mut built = b.build();
    let opt_off = 0x80 + 4 + 20;
    built.bytes[opt_off + 0x10..opt_off + 0x14]
        .copy_from_slice(&plan.rodata_rvas["not_code"].to_le_bytes());

    let module =
        MappedPeModule::load(&built.bytes, &EmptyResolver, MapOptions::default()).expect("load");
    let mut teb = GuestTeb::new_boxed();
    assert!(matches!(
        // SAFETY: Testing rejection before any jump occurs.
        unsafe { module.call_entry_point(&mut teb, 1) },
        Err(LoadError::InvalidEntryPoint(_))
    ));
    assert!(matches!(
        // SAFETY: Testing pre-validation rejection before any TLS callback executes.
        unsafe { module.call_tls_callbacks(&mut teb, 1) },
        Err(LoadError::InvalidEntryPoint(_))
    ));
}

#[test]
fn executes_minimal_win64_pe_reading_gs_teb_self_ptr() {
    let code = vec![
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x0F, 0x95, 0xC0,
        0x0F, 0xB6, 0xC0, 0xC3,
    ];
    let mut b = SyntheticPeBuilder::new();
    b.set_text(code, 0);
    let built = b.build();
    let module = MappedPeModule::load(
        &built.bytes,
        &EmptyResolver,
        MapOptions {
            force_relocate: true,
            ..MapOptions::default()
        },
    )
    .expect("load must succeed");
    assert!(module.is_relocated());

    let mut teb = GuestTeb::new_boxed();
    // SAFETY: Trusted hand-assembled 19-byte Win64 test stub.
    let rc = unsafe { module.call_entry_point(&mut teb, 1) }
        .expect("entry point must execute natively");
    assert_eq!(rc, 1);
}
