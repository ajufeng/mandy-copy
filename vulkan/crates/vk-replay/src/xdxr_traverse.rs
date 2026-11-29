//! Pure-Rust XDXR BVH4 ray-traversal engine and structural validator (plan §3.6 #1).
//!
//! Independently decodes the Xbox Series XDXR binary format (header, parent table, BOX32 128 B
//! nodes, BOX16 64 B IEEE-754 half-float nodes + trailing zero guard, TRI0/TRI1 triangle leaves,
//! and 128 B TLAS INSTANCE records with inverse 3×4 transforms) to validate GPU-built BVH4
//! structures via **actual ray-traversal hit/miss tests** (not solely byte equality).

use rustc_hash::FxHashSet;

use crate::xdxr::XDXR_UNIT_BYTES;

const TRI0: u32 = 0;
const TRI1: u32 = 1;
const TRI3: u32 = 3;
const BOX16: u32 = 4;
const BOX32: u32 = 5;
const INSTANCE: u32 = 6;
const INVALID_PTR: u32 = 0xFFFF_FFFF;
const INST_FLAGS_MASK: u32 = 0xC000_0000;

/// Sparse virtual address space holding one or more GPU-built BVH4 buffers for CPU ray traversal.
#[derive(Default)]
pub struct XdxrTraversalMemory {
    regions: Vec<(u64, Vec<u8>)>,
}

impl XdxrTraversalMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Places `bytes` at `va` (matching the 256-byte aligned BLAS/TLAS address).
    pub fn place(&mut self, va: u64, bytes: Vec<u8>) {
        self.regions.push((va, bytes));
    }

    fn read_slice(&self, va: u64, len: usize) -> Result<&[u8], String> {
        for (base, data) in &self.regions {
            if va >= *base {
                let off = (va - *base) as usize;
                if off.checked_add(len).is_some_and(|end| end <= data.len()) {
                    return Ok(&data[off..off + len]);
                }
            }
        }
        Err(format!("read of {len} bytes at 0x{va:016x} outside mapped BVH regions"))
    }

    fn u32_at(&self, va: u64) -> Result<u32, String> {
        let b = self.read_slice(va, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32_at(&self, va: u64) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32_at(va)?))
    }

    fn vec3_at(&self, va: u64) -> Result<[f32; 3], String> {
        Ok([self.f32_at(va)?, self.f32_at(va + 4)?, self.f32_at(va + 8)?])
    }
}

/// Ray definition for XDXR BVH4 traversal.
#[derive(Clone, Copy, Debug)]
pub struct XdxrRay {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub tmax: f32,
}

/// Closest hit produced by [`trace_blas`] or [`trace_tlas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XdxrHit {
    pub t: f32,
    pub instance_index: u32,
    pub geometry_index: u32,
    pub primitive_index: u32,
    pub barycentrics: [f32; 2],
    pub front_face: bool,
}

#[inline]
fn ptr_offset(p: u32) -> u64 {
    u64::from(p >> 3) * u64::from(XDXR_UNIT_BYTES)
}

#[inline]
fn ptr_type(p: u32) -> u32 {
    p & 7
}

/// Decodes an IEEE 754 binary16 bit pattern to `f32`, clamping infinities to `+-f32::MAX`
/// (matching the XDXR hardware BOX16 decoder).
pub fn decode_f16_clamped(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    let val = if exp == 0 {
        if mant == 0 {
            0.0f32
        } else {
            (mant as f32) * 2.0f32.powi(-24)
        }
    } else if exp == 0x1F {
        if mant == 0 {
            f32::MAX
        } else {
            return f32::NAN;
        }
    } else {
        (1.0f32 + (mant as f32) / 1024.0) * 2.0f32.powi(i32::from(exp) - 15)
    };
    if sign != 0 { -val } else { val }
}

fn decode_box16(w0: u32, w1: u32, w2: u32) -> ([f32; 3], [f32; 3]) {
    let lo = [
        decode_f16_clamped((w0 & 0xFFFF) as u16),
        decode_f16_clamped((w0 >> 16) as u16),
        decode_f16_clamped((w1 & 0xFFFF) as u16),
    ];
    let hi = [
        decode_f16_clamped((w1 >> 16) as u16),
        decode_f16_clamped((w2 & 0xFFFF) as u16),
        decode_f16_clamped((w2 >> 16) as u16),
    ];
    (lo, hi)
}

fn inv_dir(d: [f32; 3]) -> [f32; 3] {
    [
        if d[0] != 0.0 { 1.0 / d[0] } else { f32::MAX.copysign(d[0]) },
        if d[1] != 0.0 { 1.0 / d[1] } else { f32::MAX.copysign(d[1]) },
        if d[2] != 0.0 { 1.0 / d[2] } else { f32::MAX.copysign(d[2]) },
    ]
}

fn box_test(extent: f32, org: [f32; 3], d: [f32; 3], inv: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    if !(lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2]) {
        return f32::INFINITY;
    }
    let mut tnear = 0.0f32;
    let mut tfar = extent;
    for c in 0..3 {
        if d[c] == 0.0 {
            if org[c] < lo[c] || org[c] > hi[c] {
                return f32::INFINITY;
            }
        } else {
            let t1 = (lo[c] - org[c]) * inv[c];
            let t2 = (hi[c] - org[c]) * inv[c];
            tnear = tnear.max(t1.min(t2));
            tfar = tfar.min(t1.max(t2));
            if tfar < tnear {
                return f32::INFINITY;
            }
        }
    }
    tnear
}

fn tie_miss(ay: f64, by: f64, cy: f64, winding: bool) -> bool {
    if by == 0.0 && cy == 0.0 {
        return ay > 0.0;
    }
    let below = by < 0.0 || (by == 0.0 && cy > 0.0);
    below != winding
}

/// Water-tight triangle intersection matching XDXR `TestXboxBvh4Leaf`.
fn triangle_test(
    verts: [[f32; 3]; 3],
    org: [f32; 3],
    d: [f32; 3],
    remap: u32,
) -> Option<(f32, [f32; 2], bool)> {
    let mag = [d[0].abs(), d[1].abs(), d[2].abs()];
    let max_m = mag[0].max(mag[1]).max(mag[2]);
    let perm = if mag[0] == max_m {
        [1, 2, 0]
    } else if mag[1] == max_m {
        [2, 0, 1]
    } else {
        [0, 1, 2]
    };
    let sw = |p: [f64; 3]| [p[perm[0]], p[perm[1]], p[perm[2]]];
    let dd = sw([f64::from(d[0]), f64::from(d[1]), f64::from(d[2])]);
    let mut rel = [[0.0f64; 3]; 3];
    for k in 0..3 {
        let p = [
            f64::from(verts[k][0]) - f64::from(org[0]),
            f64::from(verts[k][1]) - f64::from(org[1]),
            f64::from(verts[k][2]) - f64::from(org[2]),
        ];
        let s = sw(p);
        rel[k] = [
            s[0] * dd[2] - dd[0] * s[2],
            s[1] * dd[2] - dd[1] * s[2],
            s[2],
        ];
    }
    let (a, b, c) = (rel[0], rel[1], rel[2]);
    let u = c[0] * b[1] - c[1] * b[0];
    let v = a[0] * c[1] - a[1] * c[0];
    let w = b[0] * a[1] - b[1] * a[0];
    let t_num = u * a[2] + v * b[2] + w * c[2];
    let t_den = (u + v + w) * dd[2];
    let mut missed = (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0);
    missed |= t_den == 0.0 || t_num.is_nan();
    missed |= t_num * 1.0f64.copysign(t_den) <= 0.0;
    let winding = t_den > 0.0;
    if u == 0.0 {
        missed |= tie_miss(a[1], b[1], c[1], winding);
    }
    if v == 0.0 {
        missed |= tie_miss(b[1], c[1], a[1], winding);
    }
    if w == 0.0 {
        missed |= tie_miss(c[1], a[1], b[1], winding);
    }
    if missed {
        return None;
    }
    let e = [u, v, w];
    let pick = |sel: u32| if sel < 3 { e[sel as usize] } else { u };
    let i_num = pick(remap & 3) * dd[2];
    let j_num = pick((remap >> 2) & 3) * dd[2];
    Some((
        (t_num / t_den) as f32,
        [(i_num / t_den) as f32, (j_num / t_den) as f32],
        winding,
    ))
}

fn intersect_box_node(
    mem: &XdxrTraversalMemory,
    bvh_va: u64,
    node_ptr: u32,
    org: [f32; 3],
    d: [f32; 3],
    inv: [f32; 3],
    extent: f32,
) -> Result<[u32; 4], String> {
    let va = bvh_va + ptr_offset(node_ptr);
    let kind = ptr_type(node_ptr);
    let mut kids = [
        mem.u32_at(va)?,
        mem.u32_at(va + 4)?,
        mem.u32_at(va + 8)?,
        mem.u32_at(va + 12)?,
    ];
    let mut dist = [f32::INFINITY; 4];
    for i in 0..4 {
        let (lo, hi) = if kind == BOX16 {
            let o = va + 16 + 12 * (i as u64);
            decode_box16(mem.u32_at(o)?, mem.u32_at(o + 4)?, mem.u32_at(o + 8)?)
        } else {
            let o = va + 16 + 24 * (i as u64);
            (mem.vec3_at(o)?, mem.vec3_at(o + 12)?)
        };
        dist[i] = box_test(extent, org, d, inv, lo, hi);
        if !dist[i].is_finite() || dist[i] > extent {
            kids[i] = INVALID_PTR;
        }
    }
    for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        if dist[a] > dist[b] {
            dist.swap(a, b);
            kids.swap(a, b);
        }
    }
    Ok(kids)
}

/// Traces `ray` against a bottom-level XDXR BVH4 at `blas_va`.
pub fn trace_blas(
    mem: &XdxrTraversalMemory,
    blas_va: u64,
    ray: XdxrRay,
) -> Result<Option<XdxrHit>, String> {
    let mut hit = None;
    trace_blas_into(mem, blas_va, ray.origin, ray.dir, ray.tmax, 0, &mut hit)?;
    Ok(hit)
}

fn trace_blas_into(
    mem: &XdxrTraversalMemory,
    blas_va: u64,
    org: [f32; 3],
    d: [f32; 3],
    tmax: f32,
    instance_index: u32,
    best: &mut Option<XdxrHit>,
) -> Result<(), String> {
    let inv = inv_dir(d);
    let root = mem.u32_at(blas_va + 48)?;
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();

    while let Some(p) = stack.pop() {
        if p == INVALID_PTR {
            continue;
        }
        if !visited.insert(p) {
            return Err(format!("cycle detected in BLAS at node 0x{p:08x}"));
        }
        let kind = ptr_type(p);
        let extent = best.map(|h| h.t).unwrap_or(tmax);
        if kind <= TRI3 {
            let leaf = blas_va + ptr_offset(p);
            let slots: [u64; 3] = match kind {
                TRI0 => [0, 1, 2],
                TRI1 => [1, 3, 2],
                2 => [2, 3, 4],
                _ => [2, 4, 0],
            };
            let verts = [
                mem.vec3_at(leaf + 12 * slots[0])?,
                mem.vec3_at(leaf + 12 * slots[1])?,
                mem.vec3_at(leaf + 12 * slots[2])?,
            ];
            let remap = (mem.u32_at(leaf + 60)? >> (8 * kind)) & 0xFF;
            if let Some((t, bary, front_face)) = triangle_test(verts, org, d, remap)
                && t <= extent
            {
                let gif = mem.u32_at(leaf + 48)?;
                let prim0 = mem.u32_at(leaf + 52)?;
                let prim1 = mem.u32_at(leaf + 56)?;
                let primitive_index = if kind == TRI1 { prim1 } else { prim0 };
                *best = Some(XdxrHit {
                    t,
                    instance_index,
                    geometry_index: gif >> 8,
                    primitive_index,
                    barycentrics: bary,
                    front_face,
                });
            }
        } else if kind == BOX16 || kind == BOX32 {
            let kids = intersect_box_node(mem, blas_va, p, org, d, inv, extent)?;
            for &k in kids.iter().rev() {
                if k != INVALID_PTR {
                    stack.push(k);
                }
            }
        }
    }
    Ok(())
}

/// Traces `ray` against a top-level XDXR BVH4 at `tlas_va` (descending into every hit INSTANCE's
/// BLAS using the stored inverse 3×4 affine transform).
pub fn trace_tlas(
    mem: &XdxrTraversalMemory,
    tlas_va: u64,
    ray: XdxrRay,
    instance_mask: u8,
) -> Result<Option<XdxrHit>, String> {
    let inv = inv_dir(ray.dir);
    let root = mem.u32_at(tlas_va + 48)?;
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();
    let mut best: Option<XdxrHit> = None;

    while let Some(p) = stack.pop() {
        if p == INVALID_PTR {
            continue;
        }
        if !visited.insert(p) {
            return Err(format!("cycle detected in TLAS at node 0x{p:08x}"));
        }
        let kind = ptr_type(p);
        let extent = best.map(|h| h.t).unwrap_or(ray.tmax);
        if kind == INSTANCE {
            let inst_va = tlas_va + ptr_offset(p);
            let id_mask = mem.u32_at(inst_va + 48)?;
            let mask = ((id_mask >> 24) & 0xFF) as u8;
            if (mask & instance_mask) == 0 {
                continue;
            }
            let internal_root = mem.u32_at(inst_va + 56)?;
            if (internal_root & !INST_FLAGS_MASK) == (INVALID_PTR & !INST_FLAGS_MASK) {
                continue;
            }
            let blas_va = u64::from(mem.u32_at(inst_va + 60)?) << 8;
            if blas_va == 0 {
                continue;
            }
            let mut inv_m = [[0.0f32; 4]; 3];
            for (r, row) in inv_m.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell = mem.f32_at(inst_va + 64 + 4 * ((r * 4 + c) as u64))?;
                }
            }
            let o = ray.origin;
            let d = ray.dir;
            let local_org = [
                inv_m[0][0] * o[0] + inv_m[0][1] * o[1] + inv_m[0][2] * o[2] + inv_m[0][3],
                inv_m[1][0] * o[0] + inv_m[1][1] * o[1] + inv_m[1][2] * o[2] + inv_m[1][3],
                inv_m[2][0] * o[0] + inv_m[2][1] * o[1] + inv_m[2][2] * o[2] + inv_m[2][3],
            ];
            let local_dir = [
                inv_m[0][0] * d[0] + inv_m[0][1] * d[1] + inv_m[0][2] * d[2],
                inv_m[1][0] * d[0] + inv_m[1][1] * d[1] + inv_m[1][2] * d[2],
                inv_m[2][0] * d[0] + inv_m[2][1] * d[1] + inv_m[2][2] * d[2],
            ];
            let inst_idx = mem.u32_at(inst_va + 112)?;
            trace_blas_into(mem, blas_va, local_org, local_dir, ray.tmax, inst_idx, &mut best)?;
        } else if kind == BOX16 || kind == BOX32 {
            let kids = intersect_box_node(mem, tlas_va, p, ray.origin, ray.dir, inv, extent)?;
            for &k in kids.iter().rev() {
                if k != INVALID_PTR {
                    stack.push(k);
                }
            }
        }
    }
    Ok(best)
}
