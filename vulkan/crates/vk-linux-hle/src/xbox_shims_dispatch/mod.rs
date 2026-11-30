//! Extension dispatch seam for Xbox hardware shims (`xg_xs`, `acphal`, `xapu`, `chad`, `xcrdapi`,
//! `d3d12_xs`, and extended `xmem` exports), keeping Wave 7C isolated from `resolver.rs`.

/// Resolves an extended Xbox hardware shim export by normalized DLL name (lowercase, no `.dll`)
/// and exact symbol name.
pub(crate) fn resolve_xbox_ext(_norm_dll: &str, _name: &str) -> Option<usize> {
    None
}
