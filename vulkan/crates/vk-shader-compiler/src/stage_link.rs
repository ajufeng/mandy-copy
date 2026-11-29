//! Cross-stage graphics I/O location linking (`StageLinkMap`) for VS/MS/GS -> PS pipelines.
//!
//! Prefers canonical DXBC semantic-keyed locations (`OSG1`/`PSG1` -> `ISG1` matched by
//! `(SEMANTIC_NAME, SEMANTIC_INDEX)`) with deterministic FSSM `(usage, row)` fallback when DXBC
//! signatures are absent. Relocates colliding unmapped hardware slots descending from
//! [`F16_HALF_TOP`] (`29`), and reserves non-colliding descending locations for `--f16-interp-fallback`
//! decoded half inputs and `--bary-fallback` smooth barycentrics.

use rustc_hash::{FxHashMap, FxHashSet};
use vk_rdna_decode::{ProgramHeader, SignatureElement};

/// Top Vulkan `Location` reserved for descending `--f16-interp-fallback` / `--bary-fallback`
/// / relocated unmapped attributes (fits inside Vulkan's guaranteed minimum `maxFragmentInputComponents`).
pub const F16_HALF_TOP: u32 = 29;

/// Per-attribute / per-param linked location and interpolation metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageLinkEntry {
    pub location: u32,
    pub flat: bool,
    pub per_primitive: bool,
    pub fp16: bool,
    pub pack2: bool,
}

/// Complete producer (VS/MS/GS) <-> consumer (PS) Vulkan `Location` map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageLinkMap {
    /// PS hardware `attr` index (`0..32`) -> linked Vulkan `Location` + interpolation flags.
    pub ps_attr_to_loc: FxHashMap<u8, StageLinkEntry>,
    /// Producer (VS/MS/GS) hardware `param` index (`0..32`) -> linked Vulkan `Location` + flags.
    pub producer_param_to_loc: FxHashMap<u8, StageLinkEntry>,
    /// Decoded f16 half locations for `--f16-interp-fallback`: `(attr, half in 0..=1)` -> `Location`.
    pub f16_half_locs: FxHashMap<(u8, u8), u32>,
    /// Pinned smooth `vec3` barycentric `Location` when `--bary-fallback` is active.
    pub bary_fallback_loc: Option<u32>,
}

impl StageLinkMap {
    /// Resolves the Vulkan `Location` for a PS hardware attribute `attr` (defaulting to `attr`).
    #[inline]
    pub fn ps_location(&self, attr: u8) -> u32 {
        self.ps_attr_to_loc
            .get(&attr)
            .map_or(u32::from(attr), |e| e.location)
    }

    /// Resolves full metadata for a PS hardware attribute `attr`, if linked.
    #[inline]
    pub fn ps_entry(&self, attr: u8) -> Option<StageLinkEntry> {
        self.ps_attr_to_loc.get(&attr).copied()
    }

    /// Resolves the Vulkan `Location` for a producer (VS/MS/GS) hardware `param` (defaulting to `param`).
    #[inline]
    pub fn producer_location(&self, param: u8) -> u32 {
        self.producer_param_to_loc
            .get(&param)
            .map_or(u32::from(param), |e| e.location)
    }

    /// Resolves full metadata for a producer hardware `param`, if linked.
    #[inline]
    pub fn producer_entry(&self, param: u8) -> Option<StageLinkEntry> {
        self.producer_param_to_loc.get(&param).copied()
    }

    /// Resolves the descending `--f16-interp-fallback` `Location` for `(attr, half)`.
    pub fn f16_half_location(&self, attr: u8, half: u8) -> u32 {
        if let Some(&loc) = self.f16_half_locs.get(&(attr, half & 1)) {
            return loc;
        }
        F16_HALF_TOP
            .saturating_sub(2 * u32::from(attr))
            .saturating_sub(1)
            .saturating_add(u32::from(half & 1))
    }

    /// Packs `--f16-interp-fallback` decoded half locations for `f16_attrs` avoiding `occupied`.
    pub fn assign_f16_half_locations(&mut self, f16_attrs: &[u8], top: u32) {
        let mut occupied: FxHashSet<u32> = self
            .ps_attr_to_loc
            .values()
            .map(|e| e.location)
            .chain(self.producer_param_to_loc.values().map(|e| e.location))
            .collect();
        if let Some(bl) = self.bary_fallback_loc {
            occupied.insert(bl);
        }
        for &loc in self.f16_half_locs.values() {
            occupied.insert(loc);
        }

        let mut sorted: Vec<u8> = f16_attrs.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        let mut cursor = top;
        for attr in sorted {
            for half in 0..2u8 {
                if self.f16_half_locs.contains_key(&(attr, half)) {
                    continue;
                }
                while occupied.contains(&cursor) && cursor > 0 {
                    cursor -= 1;
                }
                self.f16_half_locs.insert((attr, half), cursor);
                occupied.insert(cursor);
                cursor = cursor.saturating_sub(1);
            }
        }
    }
}

fn is_user_semantic(el: &SignatureElement) -> bool {
    el.system_value == 0 && !el.semantic.to_ascii_uppercase().starts_with("SV_")
}

fn semantic_key(el: &SignatureElement) -> (String, u32) {
    (el.semantic.to_ascii_uppercase(), el.semantic_index)
}

/// Computes a deterministic [`StageLinkMap`] linking a producer (`VS`/`MS`/`GS`) and consumer (`PS`).
///
/// 1. **Canonical DXBC semantic linking:** matches producer `OSG1` (+ `PSG1` per-primitive) and
///    consumer `ISG1` by `(SEMANTIC_NAME, SEMANTIC_INDEX)`, assigning canonical Vulkan locations
///    `0, 1, 2, ...` in consumer `ISG1` register order.
/// 2. **FSSM row-fallback linking:** when DXBC signatures are absent or incomplete, pairs
///    `consumer.ps_inputs` with `producer.producer_outputs` by `(usage, row)`.
/// 3. **Collision-free relocation:** any unmapped producer param or PS attr colliding with an
///    assigned location is relocated descending from `F16_HALF_TOP` (`29`).
pub fn compute_stage_link_map(
    producer: Option<&ProgramHeader<'_>>,
    consumer: Option<&ProgramHeader<'_>>,
    bary_fallback: bool,
    f16_interp_fallback: bool,
) -> StageLinkMap {
    let mut map = StageLinkMap::default();
    let mut occupied: FxHashSet<u32> = FxHashSet::default();

    let mut top_cursor = F16_HALF_TOP;
    if bary_fallback {
        map.bary_fallback_loc = Some(top_cursor);
        occupied.insert(top_cursor);
        top_cursor = top_cursor.saturating_sub(1);
    }

    let mut next_loc = 0u32;
    let alloc_canonical = |next_loc: &mut u32, occupied: &mut FxHashSet<u32>| -> u32 {
        while occupied.contains(next_loc) {
            *next_loc += 1;
        }
        let loc = *next_loc;
        occupied.insert(loc);
        *next_loc += 1;
        loc
    };

    // Index FSSM tables by row for quick hardware slot lookup.
    let mut ps_by_row: FxHashMap<u8, (u8, bool, bool, bool)> = FxHashMap::default();
    if let Some(ps) = consumer {
        for rec in &ps.ps_inputs {
            ps_by_row.insert(
                rec.row,
                (rec.attr, rec.is_flat(), rec.is_fp16(), rec.is_pack2()),
            );
        }
    }
    let mut prod_by_row: FxHashMap<(bool, u8), (u8, bool, bool)> = FxHashMap::default();
    if let Some(prod) = producer {
        for rec in &prod.producer_outputs {
            prod_by_row.insert(
                (rec.is_per_primitive(), rec.row),
                (rec.param_index(), rec.is_fp16(), rec.is_pack2()),
            );
        }
    }

    // ---- Pass 1: Canonical DXBC semantic-keyed linking ----
    if let (Some(prod), Some(ps)) = (producer, consumer)
        && (!prod.osg1.is_empty() || !prod.psg1.is_empty())
        && !ps.isg1.is_empty()
    {
        let mut prod_sem: FxHashMap<(String, u32), (u32, bool)> = FxHashMap::default();
        for el in &prod.osg1 {
            if is_user_semantic(el) {
                prod_sem.insert(semantic_key(el), (el.register, false));
            }
        }
        for el in &prod.psg1 {
            if is_user_semantic(el) {
                prod_sem.insert(semantic_key(el), (el.register, true));
            }
        }

        let mut ps_elems: Vec<&SignatureElement> =
            ps.isg1.iter().filter(|e| is_user_semantic(e)).collect();
        ps_elems.sort_by_key(|e| (e.register, e.semantic_index));

        for ps_el in ps_elems {
            let key = semantic_key(ps_el);
            let Some(&(prod_reg, is_per_prim)) = prod_sem.get(&key) else {
                continue;
            };
            let loc = alloc_canonical(&mut next_loc, &mut occupied);

            let (ps_attr, flat, ps_fp16, ps_pack2) = ps_by_row
                .get(&(ps_el.register as u8))
                .copied()
                .unwrap_or((ps_el.register as u8, is_per_prim, false, false));
            let (prod_param, pr_fp16, pr_pack2) = prod_by_row
                .get(&(is_per_prim, prod_reg as u8))
                .copied()
                .unwrap_or((prod_reg as u8, ps_fp16, ps_pack2));

            let entry = StageLinkEntry {
                location: loc,
                flat: flat || is_per_prim,
                per_primitive: is_per_prim,
                fp16: ps_fp16 || pr_fp16,
                pack2: ps_pack2 || pr_pack2,
            };
            map.ps_attr_to_loc.insert(ps_attr, entry);
            map.producer_param_to_loc.insert(prod_param, entry);
        }
    }

    // ---- Pass 2: Pairwise FSSM (usage, row) fallback ----
    if let (Some(prod), Some(ps)) = (producer, consumer) {
        for ps_rec in &ps.ps_inputs {
            if map.ps_attr_to_loc.contains_key(&ps_rec.attr) {
                continue;
            }
            if let Some(prod_rec) = prod
                .producer_outputs
                .iter()
                .find(|p| p.usage == ps_rec.usage && p.row == ps_rec.row)
            {
                let p_idx = prod_rec.param_index();
                let loc = if let Some(existing) = map.producer_param_to_loc.get(&p_idx) {
                    existing.location
                } else {
                    alloc_canonical(&mut next_loc, &mut occupied)
                };
                let entry = StageLinkEntry {
                    location: loc,
                    flat: ps_rec.is_flat() || prod_rec.is_per_primitive(),
                    per_primitive: prod_rec.is_per_primitive(),
                    fp16: ps_rec.is_fp16() || prod_rec.is_fp16(),
                    pack2: ps_rec.is_pack2() || prod_rec.is_pack2(),
                };
                map.ps_attr_to_loc.insert(ps_rec.attr, entry);
                map.producer_param_to_loc.insert(p_idx, entry);
            }
        }
    }

    // ---- Pass 3: Relocate unmapped PS attrs / producer params avoiding collisions ----
    let alloc_reloc = |desired: u32, top_cursor: &mut u32, occupied: &mut FxHashSet<u32>| -> u32 {
        if !occupied.contains(&desired) {
            occupied.insert(desired);
            return desired;
        }
        while occupied.contains(top_cursor) && *top_cursor > 0 {
            *top_cursor -= 1;
        }
        let loc = *top_cursor;
        occupied.insert(loc);
        *top_cursor = top_cursor.saturating_sub(1);
        loc
    };

    if let Some(ps) = consumer {
        for rec in &ps.ps_inputs {
            map.ps_attr_to_loc.entry(rec.attr).or_insert_with(|| {
                let loc = alloc_reloc(u32::from(rec.attr), &mut top_cursor, &mut occupied);
                StageLinkEntry {
                    location: loc,
                    flat: rec.is_flat(),
                    per_primitive: false,
                    fp16: rec.is_fp16(),
                    pack2: rec.is_pack2(),
                }
            });
        }
    }
    if let Some(prod) = producer {
        for rec in &prod.producer_outputs {
            let p_idx = rec.param_index();
            map.producer_param_to_loc.entry(p_idx).or_insert_with(|| {
                let loc = alloc_reloc(u32::from(p_idx), &mut top_cursor, &mut occupied);
                StageLinkEntry {
                    location: loc,
                    flat: rec.is_per_primitive(),
                    per_primitive: rec.is_per_primitive(),
                    fp16: rec.is_fp16(),
                    pack2: rec.is_pack2(),
                }
            });
        }
    }

    // ---- Pass 4: Pack `--f16-interp-fallback` half locations ----
    if f16_interp_fallback {
        let f16_attrs: Vec<u8> = map
            .ps_attr_to_loc
            .iter()
            .filter(|(_, e)| e.fp16 || e.pack2)
            .map(|(&attr, _)| attr)
            .collect();
        if !f16_attrs.is_empty() {
            map.assign_f16_half_locations(&f16_attrs, top_cursor);
        }
    }

    map
}
