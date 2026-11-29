//! Guest Virtual Address (VA) layout constants, decoupled generational frame
//! identifiers (§3.10 Quirk #4), and `low32` truncated T# key canonicalization
//! (§3.10 Quirk #5).

/// Page granularity for unified physical frames and sparse bindings (64 KiB).
pub const PAGE_SIZE: u64 = 65_536;
/// `PAGE_SIZE` as `usize`.
pub const PAGE_SIZE_USIZE: usize = 65_536;
/// Shift for converting byte VA to 64 KiB VPN (`va >> PAGE_SHIFT`).
pub const PAGE_SHIFT: u32 = 16;

/// Piece granularity for incremental piece hashing / diffing (256 bytes).
pub const PIECE_SIZE: usize = 256;
/// Number of 256-byte pieces per 64 KiB page.
pub const PIECES_PER_PAGE: usize = PAGE_SIZE_USIZE / PIECE_SIZE;

/// Supported guest virtual address width (47-bit user VA space).
pub const VA_BITS: u32 = 47;
/// Exclusive upper bound on valid guest VAs (`1 << 47` = 128 TiB).
pub const MAX_GUEST_VA: u64 = 1u64 << VA_BITS;

/// `[0, 4 GiB)`: 32-bit descriptor-table aliases, runtime shader-visible heaps,
/// and `< 4 GiB` `xmem` requests.
pub const VA_LOW32_START: u64 = 0;
/// Exclusive end of the 32-bit low VA region (`4 GiB`).
pub const VA_LOW32_END: u64 = 4 * 1024 * 1024 * 1024;

/// `[4 GiB, 5 GiB)`: synthetic runtime-assigned committed texture keys
/// `(1 << 32) | low32` (256 B apart, `< 2^22` addresses, disjoint from PE & `xmem`).
pub const VA_SYNTHETIC_TEX_START: u64 = VA_LOW32_END;
/// Exclusive end of synthetic committed texture keys (`5 GiB`).
pub const VA_SYNTHETIC_TEX_END: u64 = 5 * 1024 * 1024 * 1024;

/// `[5 GiB, 8 GiB)`: title PE image (`0x1_4000_0000`) and loaded title/host DLLs.
pub const VA_PE_IMAGE_START: u64 = VA_SYNTHETIC_TEX_END;
/// Exclusive end of the PE/DLL VA window (`8 GiB`).
pub const VA_PE_IMAGE_END: u64 = 8 * 1024 * 1024 * 1024;

/// `[8 GiB, min(aperture, 2^40))`: `xmem` physical-page & GPU-visible reservations
/// (kept strictly `< 2^40` so BLAS 256 B-unit addresses fit in 40 bits).
pub const VA_XMEM_START: u64 = VA_PE_IMAGE_END;
/// Hard upper limit on `xmem` GPU reservations (`1 TiB = 2^40`).
pub const VA_XMEM_MAX_END: u64 = 1u64 << 40;

/// Minimum alignment of synthetic committed texture keys (256 bytes).
pub const SYNTHETIC_TEX_KEY_ALIGN: u32 = 256;

/// Sentinel physical frame identifier representing an unmapped leaf.
pub const INVALID_FRAME: u32 = u32::MAX;

/// Number of Level 6 protection stripes (`protect_stripes[64]`).
pub const NUM_PROTECT_STRIPES: usize = 64;

/// Computes the Level 6 stripe index (`0..64`) for any guest VA.
#[inline]
pub const fn va_stripe_index(va: u64) -> usize {
    ((va >> PAGE_SHIFT) as usize) & (NUM_PROTECT_STRIPES - 1)
}

/// Aligns `va` down to its containing 64 KiB page boundary.
#[inline]
pub const fn align_down_page(va: u64) -> u64 {
    va & !(PAGE_SIZE - 1)
}

/// Computes the effective exclusive end of the `xmem` GPU reservation region for a
/// given arena aperture (`min(aperture_bytes, 2^40)`).
#[inline]
pub const fn xmem_va_end(aperture_bytes: u64) -> u64 {
    if aperture_bytes < VA_XMEM_MAX_END {
        aperture_bytes
    } else {
        VA_XMEM_MAX_END
    }
}

/// Non-overlapping regions of the guest virtual address map (§3.1, §3.10 #5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuestVaRegion {
    /// `[0, 4 GiB)` 32-bit tables, shader-visible heaps, and `< 4 GiB` xmem.
    Low32,
    /// `[4 GiB, 5 GiB)` synthetic runtime committed texture keys.
    SyntheticTextureKey,
    /// `[5 GiB, 8 GiB)` title PE image and DLLs.
    PeAndDlls,
    /// `[8 GiB, min(aperture, 2^40))` `xmem` physical-page & GPU reservations.
    XmemGpu,
    /// Address is `>= min(aperture, 2^40)` and `< 2^47` (outside GPU aperture).
    OutsideAperture,
    /// Address is `>= 2^47` (invalid 47-bit guest VA).
    OutOfBounds,
}

/// Classifies `va` against the non-overlapping guest VA layout for a given `aperture_bytes`.
#[inline]
pub const fn classify_guest_va(va: u64, aperture_bytes: u64) -> GuestVaRegion {
    if va >= MAX_GUEST_VA {
        return GuestVaRegion::OutOfBounds;
    }
    if va < VA_LOW32_END {
        GuestVaRegion::Low32
    } else if va < VA_SYNTHETIC_TEX_END {
        GuestVaRegion::SyntheticTextureKey
    } else if va < VA_PE_IMAGE_END {
        GuestVaRegion::PeAndDlls
    } else if va < xmem_va_end(aperture_bytes) {
        GuestVaRegion::XmemGpu
    } else {
        GuestVaRegion::OutsideAperture
    }
}

// ============================================================================
// Decoupled Generational Frame & Resource Identifiers (§3.10 Quirk #4)
// ============================================================================

/// Internal 64 KiB physical frame slot index, strictly decoupled from guest physical
/// page numbers so guest page-number reuse cannot cause ABA races (§3.10 Quirk #4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PhysFrameId(pub u32);

impl PhysFrameId {
    /// Sentinel unmapped frame ID.
    pub const INVALID: Self = Self(INVALID_FRAME);

    /// Returns `true` if this ID represents a mapped frame slot.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != INVALID_FRAME
    }

    /// Returns the slot index as `usize`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Decoupled generational identity `(PhysFrameId, frame_gen)` for a physical frame.
/// Recycling a physical slot always increments `frame_gen`, invalidating stale
/// readbacks, `WriteValue` mirrors, and `dependent_textures` (§3.10 Quirk #4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameHandle {
    /// Internal physical frame slot index.
    pub id: PhysFrameId,
    /// Monotonic generation for this physical slot.
    pub frame_gen: u32,
}

impl FrameHandle {
    /// Creates a new `FrameHandle`.
    #[inline]
    pub const fn new(id: PhysFrameId, frame_gen: u32) -> Self {
        Self { id, frame_gen }
    }
}

/// Guest-visible physical page number (recyclable integer handed out by `xmem`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct GuestPageNumber(pub u32);

/// Opaque texture identifier for zero-polling invalidation push (`FrameMeta::dependent_textures`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct TextureId(pub u64);

/// Physical sparse backing unit + 64 KiB slot index inside that 32 MiB unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackingSlot {
    /// Backing allocation unit index (`0..65536`, each unit typically 32 MiB).
    pub unit_id: u16,
    /// 64 KiB slot index inside the unit (`0..512` for 32 MiB units).
    pub slot_in_unit: u16,
}

/// Lease held across asynchronous GPU readbacks or `WriteValue` mirrors to guarantee
/// a late completion never writes into a remapped or reused allocation (§3.3, §3.10 #4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MappingLease {
    /// Guest virtual address of the 64 KiB page.
    pub va: u64,
    /// Expected internal physical frame ID.
    pub frame_id: PhysFrameId,
    /// Expected monotonic physical frame generation.
    pub frame_gen: u32,
    /// Expected 24-bit per-VA `VaRadixTable` mapping generation.
    pub mapping_gen: u32,
}

// ============================================================================
// Quirk #5: 32-bit Truncated T# Key Canonicalization & Shape Guard
// ============================================================================

/// Builds a synthetic committed texture key `(1 << 32) | low32` in `[4 GiB, 5 GiB)`.
/// Returns `None` if `low32 == 0` or not 256-byte aligned.
#[inline]
pub const fn make_synthetic_texture_key(low32: u32) -> Option<u64> {
    if low32 == 0 || (low32 & (SYNTHETIC_TEX_KEY_ALIGN - 1)) != 0 {
        return None;
    }
    Some(VA_SYNTHETIC_TEX_START | (low32 as u64))
}

/// Canonicalizes a potentially truncated 32-bit T# address back into the
/// `[4 GiB, 5 GiB)` synthetic key space (`(1 << 32) | low32`), per §3.10 Quirk #5.
///
/// Matches addresses where `mid (bits 32..40) == 0`, `low (bits 0..32) != 0`, and
/// `high (bits 40..64)` is one of `{0x00, 0x7f, 0x10, xmem_base >> 40}`.
#[inline]
pub const fn canonicalize_truncated_tsharp_va(addr: u64, xmem_base: u64) -> Option<u64> {
    let low = (addr & 0xFFFF_FFFF) as u32;
    let mid = ((addr >> 32) & 0xFF) as u8;
    let high = addr >> 40;
    let xmem_high = xmem_base >> 40;

    if mid == 0
        && low != 0
        && (high == 0 || high == 0x7f || high == 0x10 || (xmem_high != 0 && high == xmem_high))
    {
        Some(VA_SYNTHETIC_TEX_START | (low as u64))
    } else {
        None
    }
}

/// Shape descriptor used to gate `low32` truncated T# key fallback (§3.10 Quirk #5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureShape {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Sample count (1 for non-MSAA).
    pub samples: u8,
    /// Mip level count.
    pub mip_levels: u8,
    /// Array slice count.
    pub array_layers: u16,
}

/// Resolves a T# address against an exact lookup function first, falling back to
/// `low32` canonicalization strictly gated on exact [`TextureShape`] equality.
pub fn resolve_tsharp_key<F>(
    addr: u64,
    other_view_addr: Option<u64>,
    expected_shape: TextureShape,
    xmem_base: u64,
    mut lookup: F,
) -> Option<(u64, TextureId)>
where
    F: FnMut(u64) -> Option<(TextureId, TextureShape)>,
{
    if let Some((id, _)) = lookup(addr) {
        return Some((addr, id));
    }
    if let Some(alt) = other_view_addr
        && let Some((id, _)) = lookup(alt)
    {
        return Some((alt, id));
    }
    let canon = canonicalize_truncated_tsharp_va(addr, xmem_base)?;
    let (id, shape) = lookup(canon)?;
    if shape == expected_shape {
        Some((canon, id))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_regions_are_strictly_non_overlapping() {
        const {
            assert!(VA_LOW32_START < VA_LOW32_END);
            assert!(VA_LOW32_END == VA_SYNTHETIC_TEX_START);
            assert!(VA_SYNTHETIC_TEX_START < VA_SYNTHETIC_TEX_END);
            assert!(VA_SYNTHETIC_TEX_END == VA_PE_IMAGE_START);
            assert!(VA_PE_IMAGE_START < VA_PE_IMAGE_END);
            assert!(VA_PE_IMAGE_END == VA_XMEM_START);
            assert!(VA_XMEM_START < VA_XMEM_MAX_END);
            assert!(VA_XMEM_MAX_END < MAX_GUEST_VA);
        }

        let aperture_512g = 512u64 << 30;
        assert_eq!(classify_guest_va(0x1000_0000, aperture_512g), GuestVaRegion::Low32);
        assert_eq!(
            classify_guest_va(VA_SYNTHETIC_TEX_START + 0x200, aperture_512g),
            GuestVaRegion::SyntheticTextureKey
        );
        assert_eq!(
            classify_guest_va(VA_PE_IMAGE_START, aperture_512g),
            GuestVaRegion::PeAndDlls
        );
        assert_eq!(
            classify_guest_va(VA_XMEM_START, aperture_512g),
            GuestVaRegion::XmemGpu
        );
        assert_eq!(
            classify_guest_va(aperture_512g, aperture_512g),
            GuestVaRegion::OutsideAperture
        );
        assert_eq!(
            classify_guest_va(MAX_GUEST_VA, aperture_512g),
            GuestVaRegion::OutOfBounds
        );
    }

    #[test]
    fn quirk5_truncated_tsharp_canonicalization_and_shape_guard() {
        let low = 0x0012_3400u32;
        let synth = make_synthetic_texture_key(low).unwrap();
        assert_eq!(synth, 0x1_0012_3400);
        assert!(make_synthetic_texture_key(0).is_none());
        assert!(make_synthetic_texture_key(0x123).is_none());

        let xmem_base = 0x0000_2300_0000_0000u64;
        // All four documented upper-byte patterns canonicalize to `(1 << 32) | low`.
        for high in [0x00u64, 0x7fu64, 0x10u64, xmem_base >> 40] {
            let truncated = (high << 40) | (low as u64);
            assert_eq!(canonicalize_truncated_tsharp_va(truncated, xmem_base), Some(synth));
        }
        // Non-zero mid byte does NOT canonicalize.
        assert_eq!(
            canonicalize_truncated_tsharp_va((0x7fu64 << 40) | (0x02u64 << 32) | (low as u64), xmem_base),
            None
        );

        let shape_a = TextureShape {
            width: 1024,
            height: 1024,
            samples: 1,
            mip_levels: 11,
            array_layers: 1,
        };
        let shape_b = TextureShape {
            width: 512,
            ..shape_a
        };

        let tex = TextureId(42);
        let lookup = |k: u64| if k == synth { Some((tex, shape_a)) } else { None };

        // Exact shape match succeeds via canonicalization.
        let truncated_7f = (0x7fu64 << 40) | (low as u64);
        assert_eq!(
            resolve_tsharp_key(truncated_7f, None, shape_a, xmem_base, lookup),
            Some((synth, tex))
        );
        // Mismatched shape is rejected.
        assert_eq!(
            resolve_tsharp_key(truncated_7f, None, shape_b, xmem_base, lookup),
            None
        );
    }
}
