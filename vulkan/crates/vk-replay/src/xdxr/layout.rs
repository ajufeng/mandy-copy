//! XDXR BVH4 byte layout & geometry/instance descriptors.

pub const XDXR_MAX_BLAS_ADDRESS: u64 = 1u64 << 40;
/// Required byte alignment of XDXR acceleration structures (`256` bytes).
pub const XDXR_AS_ALIGNMENT: u64 = 256;
/// Fixed XDXR header size in bytes (`64`).
pub const XDXR_HEADER_BYTES: u32 = 64;
/// Fixed XDXR 64-byte node/leaf addressing unit.
pub const XDXR_UNIT_BYTES: u32 = 64;
/// BOX32 internal node size (`128` bytes).
pub const XDXR_BOX32_BYTES: u32 = 128;
/// BOX16 internal node size (`64` bytes; layout appends a trailing 64 B zero guard).
pub const XDXR_BOX16_BYTES: u32 = 64;

/// Exact byte layout and scratch sizing of an XDXR BVH4 BLAS or TLAS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XdxrLayout {
    pub is_tlas: bool,
    pub box16: bool,
    /// `128` for BOX32, `64` for BOX16.
    pub node_size: u32,
    /// Triangle count (BLAS) or instance count (TLAS).
    pub elements: u32,
    /// `64` for triangle leaf, `128` for TLAS instance record.
    pub element_size: u32,
    /// Maximum internal box nodes a build of `elements` can produce.
    pub nodes: u32,
    /// Byte offset of parent table (`64`).
    pub parents_off: u32,
    /// Byte offset of element (leaf/instance) array.
    pub elements_off: u32,
    /// Byte offset of internal BOX32/BOX16 node array.
    pub nodes_off: u32,
    /// Total destination acceleration structure byte size (multiple of 64; includes trailing 64 B
    /// zero guard for BOX16).
    pub size: u32,
    /// Number of 64-byte units covered by the parent table (from `elements_off` to `size`).
    pub parent_entries: u32,
    /// Number of Morton sort keys (`== elements`).
    pub sort_size: u32,
    /// Exact scratch buffer bytes required by `xdxr_build.comp`.
    pub scratch: u64,
}

impl XdxrLayout {
    pub const RADIX_TILE: u32 = 256;
    pub const RADIX_BINS: u32 = 16;
    pub const RADIX_PASSES: u32 = 8;
    pub const SMALL_SORT_MAX: u32 = 1024;

    /// Computes the exact XDXR BVH4 layout for `(count, is_tlas, box16)`.
    ///
    /// Returns `None` if `count` would overflow the 29-bit 64-byte unit index / 32-bit offsets.
    pub const fn compute(count: u32, is_tlas: bool, box16: bool) -> Option<Self> {
        let node_size: u32 = if box16 { XDXR_BOX16_BYTES } else { XDXR_BOX32_BYTES };
        let element_size: u32 = if is_tlas { 128 } else { 64 };
        let nodes: u32 = if count <= 1 {
            1
        } else {
            ((3u64 * (count as u64) - 2) / 4) as u32
        };
        // BOX16 adds a 64-byte trailing zero guard so 112-byte BOX32 speculative reads never
        // overrun the acceleration structure end.
        let pad: u64 = if box16 { 64 } else { 0 };
        let body_bytes = (count as u64) * (element_size as u64)
            + (nodes as u64) * (node_size as u64)
            + pad;
        let body_units = body_bytes / 64;
        let parent_bytes = (4 * body_units).div_ceil(64) * 64;
        let e_off = (XDXR_HEADER_BYTES as u64) + parent_bytes;
        let n_off = e_off + (count as u64) * (element_size as u64);
        let end = n_off + (nodes as u64) * (node_size as u64) + pad;

        if end > ((1u64 << 32) - 64) || (end >> 6) >= (1u64 << 29) {
            return None;
        }

        let tiles: u64 = if count == 0 {
            0
        } else {
            1 + ((count - 1) / Self::RADIX_TILE) as u64
        };
        let inner: u64 = if count > 1 { (count - 1) as u64 } else { 0 };
        let kept_tiles: u64 = if inner == 0 {
            0
        } else {
            1 + ((inner - 1) / (Self::RADIX_TILE as u64))
        };

        let scratch = 64
            + 16 * (count as u64)
            + 8 * (Self::RADIX_BINS as u64) * tiles
            + 24 * (count as u64)
            + 32 * (nodes as u64)
            + 20 * inner
            + 8 * kept_tiles
            + 4 * (count as u64);

        Some(Self {
            is_tlas,
            box16,
            node_size,
            elements: count,
            element_size,
            nodes,
            parents_off: XDXR_HEADER_BYTES,
            elements_off: e_off as u32,
            nodes_off: n_off as u32,
            size: end as u32,
            parent_entries: body_units as u32,
            sort_size: count,
            scratch,
        })
    }

    #[inline]
    pub const fn tiles(self) -> u32 {
        if self.sort_size == 0 {
            0
        } else {
            1 + (self.sort_size - 1) / Self::RADIX_TILE
        }
    }

    #[inline]
    pub const fn inner(self) -> u32 {
        self.elements.saturating_sub(1)
    }

    #[inline]
    pub const fn kept_tiles(self) -> u32 {
        let n = self.inner();
        if n == 0 {
            0
        } else {
            1 + (n - 1) / Self::RADIX_TILE
        }
    }

    /// Validates that a BLAS virtual address fits the 32-bit 256-byte-unit INSTANCE encoding
    /// (`va % 256 == 0 && va < 2^40`).
    #[inline]
    pub const fn is_valid_blas_va(va: u64) -> bool {
        va.is_multiple_of(XDXR_AS_ALIGNMENT) && va < XDXR_MAX_BLAS_ADDRESS
    }
}

/// One triangle geometry input for [`super::XdxrBuilder::record_blas`].
#[derive(Clone, Copy, Debug)]
pub struct XdxrTriangles {
    pub vertices_bda: u64,
    pub vertex_stride: u32,
    pub xy_only: bool,
    pub indices_bda: u64,
    /// `0` = non-indexed, `1` = `u16`, `2` = `u32`.
    pub index_type: u32,
    pub triangle_count: u32,
    pub transform_bda: u64,
    pub flags: u32,
    pub vertex_count: u32,
}

impl Default for XdxrTriangles {
    fn default() -> Self {
        Self {
            vertices_bda: 0,
            vertex_stride: 12,
            xy_only: false,
            indices_bda: 0,
            index_type: 0,
            triangle_count: 0,
            transform_bda: 0,
            flags: 1, // OPAQUE
            vertex_count: u32::MAX,
        }
    }
}

/// Optional BLAS VA translation table for [`super::XdxrBuilder::record_tlas`].
#[derive(Clone, Copy, Debug, Default)]
pub struct XdxrBlasTable {
    pub translate: bool,
    pub address_bda: u64,
    pub count: u32,
    pub bound: u64,
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xdxr_layout_exact_sizes_box32_and_box16_zero_guard() {
        let b32 = XdxrLayout::compute(8, false, false).expect("valid BLAS BOX32");
        assert_eq!(b32.parents_off, 64);
        assert_eq!(b32.element_size, 64);
        assert_eq!(b32.node_size, 128);
        assert_eq!(b32.nodes, 5); // (3*8 - 2)/4 = 5
        assert_eq!(b32.size % 64, 0);
        assert!(b32.scratch > 0);

        let b16 = XdxrLayout::compute(8, false, true).expect("valid BLAS BOX16");
        assert_eq!(b16.node_size, 64);
        // Trailing 64 B zero guard included past `nodes_off + nodes * 64`.
        assert_eq!(b16.size, b16.nodes_off + b16.nodes * 64 + 64);

        let tlas = XdxrLayout::compute(4, true, false).expect("valid TLAS BOX32");
        assert_eq!(tlas.element_size, 128);
        assert_eq!(tlas.nodes, 2); // (3*4 - 2)/4 = 2

        assert!(XdxrLayout::is_valid_blas_va(0x1000));
        assert!(!XdxrLayout::is_valid_blas_va(0x1004));
        assert!(!XdxrLayout::is_valid_blas_va(1u64 << 40));
    }
}
