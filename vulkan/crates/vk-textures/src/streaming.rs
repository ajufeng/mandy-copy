//! Round 9 `pending_stream` & `dword 6` T# bindless slot refill engine (plan §3.4 & §3.10 #5).
//!
//! Guarantees:
//! - Never permanently binds `dword 6 == 0` when a T# targets a `pending_stream` texture or a
//!   top-only view (`last_mip < lowest_resident_mip`); retains the slot in `texture_waiting`
//!   under its canonical key.
//! - Retains partially-resident slots clamped solely by `lowest_resident_mip` in
//!   `texture_waiting` so they automatically upgrade to finer-mip bindless views when finer
//!   mips stream in.
//! - On [`StreamManager::publish_streamed_texture`], checks exact `guest_va`, `other_view_va`,
//!   and Quirk #5 canonical keys (`canonicalize_truncated_tsharp_va`), strictly gating
//!   truncated slots on exact [`TextureShape`] equality.
//! - Never scans uncached WC-BAR VRAM for textures with monotonic `in_known_heap == true`.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_backend::{EffectiveMinLod, compute_effective_min_lod};
use vk_memory::{TextureId, TextureShape, canonicalize_truncated_tsharp_va};

use crate::error::TextureError;
use crate::format::tsharp_index_word;
use crate::registry::{TextureEntry, TextureRegistry};

/// A console-heap T# slot waiting for a texture (or finer mips of it) to stream in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaitingTsharpSlot {
    /// Guest VA of the 32-byte T# descriptor slot in the filtered descriptor table alias.
    pub slot_va: u64,
    /// Canonical texture key (`guest_va` or `(1 << 32) | low32`).
    pub canonical_key: u64,
    /// `true` if this waiting slot was registered via Quirk #5 truncated 32-bit T#
    /// canonicalization and therefore MUST match `expected_shape` strictly on publish.
    pub via_truncated_canonicalization: bool,
    /// First mip of the T# view (`BASE_LEVEL`).
    pub view_first_mip: u32,
    /// Number of mips in the T# view (`LAST_LEVEL - BASE_LEVEL + 1`).
    pub view_mip_count: u32,
    /// T# absolute `MIN_LOD` clamp (`4.8` fixed float).
    pub tsharp_min_lod: f32,
    /// Expected shape for Quirk #5 truncated-T# matching.
    pub expected_shape: TextureShape,
    /// Descriptor kind bitmask encoded into dword 6 (`sampled_kind | (storage_kind << 8)`).
    pub descriptor_kind: u32,
}

/// Patch returned by [`StreamManager::publish_streamed_texture`] to rewrite a waiting T#'s
/// `dword 6` with a live non-zero bindless index word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TsharpDword6Patch {
    /// Guest VA of the T# slot in the filtered descriptor heap alias.
    pub slot_va: u64,
    /// Encoded `dword 6` word (`0xA` tag | kind bits | non-zero 16-bit bindless index).
    pub new_dword6: u32,
    /// Non-zero bindless array index embedded in `new_dword6`.
    pub bindless_index: u32,
}

/// Decision produced when evaluating a T# slot against the current residency state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TsharpBindDecision {
    /// Texture has accessible resident mips; bind `dword6` immediately.
    Bound {
        /// Encoded non-zero `dword 6` word.
        dword6: u32,
        /// Non-zero bindless index.
        bindless_index: u32,
        /// VUID-06456-safe effective absolute `minLod` for the view.
        effective_min_lod: EffectiveMinLod,
    },
    /// Texture is absent, `pending_stream`, or all view mips are finer than
    /// `lowest_resident_mip`: emit temporary fallback `dword6 == 0` AND retain the slot in
    /// `texture_waiting` so it refills automatically on publish.
    Waiting {
        /// Always `0` (temporary fallback slot 0 — NEVER marked permanently bound).
        fallback_dword6: u32,
        /// Canonical key under which the slot was registered in `texture_waiting`.
        canonical_key: u64,
    },
}

/// Request descriptor for evaluating a single T# slot in [`StreamManager::evaluate_tsharp_slot`].
#[derive(Clone, Copy, Debug)]
pub struct TsharpSlotRequest {
    /// Guest VA of the T# slot in the filtered table alias.
    pub slot_va: u64,
    /// Raw T# image address (`((word1[7:0] << 32) | word0) << 8`).
    pub raw_addr: u64,
    /// Optional dual-view alias VA.
    pub other_view_addr: Option<u64>,
    /// T# view first mip (`BASE_LEVEL`).
    pub view_first_mip: u32,
    /// T# view mip count (`LAST_LEVEL - BASE_LEVEL + 1`).
    pub view_mip_count: u32,
    /// T# absolute `MIN_LOD` clamp.
    pub tsharp_min_lod: f32,
    /// Expected texture shape for Quirk #5 truncated-T# matching.
    pub expected_shape: TextureShape,
    /// Descriptor kind bits for `dword 6`.
    pub descriptor_kind: u32,
}

/// Returns `true` when `lowest_resident_mip` is still strictly coarser than the finest mip
/// requested by `(view_first_mip, tsharp_min_lod)` — meaning the slot should remain tracked
/// in `texture_waiting` so it automatically upgrades when finer mips arrive.
#[inline]
fn needs_finer_mip_upgrade(
    view_first_mip: u32,
    tsharp_min_lod: f32,
    lowest_resident_mip: u32,
) -> bool {
    lowest_resident_mip > view_first_mip && (lowest_resident_mip as f32) > tsharp_min_lod
}

/// Tracks waiting T# slots per canonical texture key and emits live `dword 6` refill patches
/// as streamed mips arrive (Round 9 `pending_stream` contract).
#[derive(Default)]
pub struct StreamManager {
    /// `canonical_key -> waiting slots` (supports multiple descriptor heap slots referencing
    /// the same pending or partially-resident texture).
    texture_waiting: FxHashMap<u64, Vec<WaitingTsharpSlot>>,
    /// Reverse lookup `slot_va -> canonical_key` so re-evaluating or cancelling a slot is O(1).
    slot_to_key: FxHashMap<u64, u64>,
}

impl StreamManager {
    /// Creates an empty [`StreamManager`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns total waiting T# slots currently tracked across all canonical keys.
    #[inline]
    pub fn waiting_slot_count(&self) -> usize {
        self.slot_to_key.len()
    }

    /// Returns waiting slots registered under `canonical_key`.
    #[inline]
    pub fn waiting_slots_for_key(&self, canonical_key: u64) -> &[WaitingTsharpSlot] {
        self.texture_waiting
            .get(&canonical_key)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Enforces the zero WC-BAR scan invariant: returns `false` whenever `entry` is
    /// monotonically marked `in_known_heap`.
    #[inline]
    pub const fn should_scan_wc_bar_vram(entry: &TextureEntry) -> bool {
        entry.may_scan_vram_for_tsharp()
    }

    /// Evaluates a T# slot against `registry`.
    ///
    /// - If the texture is absent, `pending_stream`, or `effective_min_lod` is `PendingEmpty`
    ///   (e.g. a top-only view with `last_mip < lowest_resident_mip`), retains the slot in
    ///   `texture_waiting` under its canonical key and returns [`TsharpBindDecision::Waiting`]
    ///   with `fallback_dword6 == 0`.
    /// - If the texture binds with a coarse residency clamp (`lowest_resident_mip` coarser than
    ///   both `view_first_mip` and `tsharp_min_lod`), returns [`TsharpBindDecision::Bound`] AND
    ///   keeps the slot registered in `texture_waiting` so it upgrades automatically as finer
    ///   mips arrive.
    pub fn evaluate_tsharp_slot<F>(
        &mut self,
        registry: &TextureRegistry,
        req: TsharpSlotRequest,
        mut resolve_bindless_index: F,
    ) -> Result<TsharpBindDecision, TextureError>
    where
        F: FnMut(TextureId, EffectiveMinLod) -> Option<u32>,
    {
        let resolved =
            registry.resolve_tsharp_key(req.raw_addr, req.other_view_addr, req.expected_shape);
        let (canonical_key, via_truncated) = match resolved {
            Some(r) => (r.canonical_key, r.via_truncated_canonicalization),
            None => registry.canonical_waiting_key_with_flag(req.raw_addr),
        };

        let Some(resolved) = resolved else {
            self.record_waiting(canonical_key, via_truncated, req);
            return Ok(TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key,
            });
        };
        let Some(entry) = registry.get(resolved.texture_id) else {
            self.record_waiting(canonical_key, via_truncated, req);
            return Ok(TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key,
            });
        };

        if entry.pending_stream {
            self.record_waiting(canonical_key, via_truncated, req);
            return Ok(TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key,
            });
        }

        let eff = compute_effective_min_lod(
            req.view_first_mip,
            req.view_mip_count,
            req.tsharp_min_lod,
            entry.lowest_resident_mip,
        )?;
        if eff == EffectiveMinLod::PendingEmpty {
            self.record_waiting(canonical_key, via_truncated, req);
            return Ok(TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key,
            });
        }

        let Some(bindless_index) = resolve_bindless_index(entry.id, eff) else {
            self.record_waiting(canonical_key, via_truncated, req);
            return Ok(TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key,
            });
        };
        let dword6 = tsharp_index_word(bindless_index, req.descriptor_kind);
        if dword6 == 0 {
            self.record_waiting(canonical_key, via_truncated, req);
            return Ok(TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key,
            });
        }

        if needs_finer_mip_upgrade(req.view_first_mip, req.tsharp_min_lod, entry.lowest_resident_mip)
        {
            self.record_waiting(canonical_key, via_truncated, req);
        } else {
            self.cancel_waiting_slot(req.slot_va);
        }
        Ok(TsharpBindDecision::Bound {
            dword6,
            bindless_index,
            effective_min_lod: eff,
        })
    }

    /// Publishes newly uploaded mips for `tex_id` (clearing `pending_stream` once resident mips
    /// exist) and refills/upgrades every waiting T# slot whose mip range is now accessible.
    ///
    /// - Checks `guest_va`, `other_view_va`, and their Quirk #5 canonical `(1 << 32) | low32`
    ///   keys so pre-arrival `xmem` T# slots are never stranded.
    /// - Strictly gates `via_truncated_canonicalization` slots on exact [`TextureShape`] equality
    ///   (never bypassing the shape guard for synthetic committed textures).
    /// - Retains slots whose view is still clamped coarser than `max(view_first_mip, tsharp_min_lod)`
    ///   so they automatically upgrade again when finer mips stream in!
    pub fn publish_streamed_texture<F>(
        &mut self,
        registry: &mut TextureRegistry,
        tex_id: TextureId,
        newly_uploaded_mip_mask: u32,
        mut resolve_bindless_index: F,
    ) -> Result<Vec<TsharpDword6Patch>, TextureError>
    where
        F: FnMut(TextureId, &WaitingTsharpSlot, EffectiveMinLod) -> Option<u32>,
    {
        let Some(lowest_resident_mip) = registry.mark_mips_uploaded(tex_id, newly_uploaded_mip_mask)
        else {
            return Ok(Vec::new());
        };
        let Some(entry) = registry.get(tex_id) else {
            return Ok(Vec::new());
        };
        if entry.pending_stream {
            return Ok(Vec::new());
        }
        let guest_va = entry.guest_va;
        let other_va = entry.other_view_va;
        let entry_shape = entry.shape;
        let xmem_base = registry.xmem_base();

        let mut keys: SmallVec<[u64; 4]> = SmallVec::new();
        let mut push_key = |k: u64| {
            if !keys.contains(&k) {
                keys.push(k);
            }
        };
        push_key(guest_va);
        if let Some(canon) = canonicalize_truncated_tsharp_va(guest_va, xmem_base) {
            push_key(canon);
        }
        if let Some(alt) = other_va {
            push_key(alt);
            if let Some(canon) = canonicalize_truncated_tsharp_va(alt, xmem_base) {
                push_key(canon);
            }
        }

        let mut patches = Vec::new();
        for key in keys {
            let Some(mut slots) = self.texture_waiting.remove(&key) else {
                continue;
            };
            let mut still_waiting = Vec::new();
            for slot in slots.drain(..) {
                // Strictly gate truncated-T# waiting slots on exact TextureShape equality!
                if slot.via_truncated_canonicalization && slot.expected_shape != entry_shape {
                    still_waiting.push(slot);
                    continue;
                }
                let eff = compute_effective_min_lod(
                    slot.view_first_mip,
                    slot.view_mip_count,
                    slot.tsharp_min_lod,
                    lowest_resident_mip,
                )?;
                if eff == EffectiveMinLod::PendingEmpty {
                    still_waiting.push(slot);
                    continue;
                }
                if let Some(bindless_index) = resolve_bindless_index(tex_id, &slot, eff) {
                    let new_dword6 = tsharp_index_word(bindless_index, slot.descriptor_kind);
                    if new_dword6 != 0 {
                        patches.push(TsharpDword6Patch {
                            slot_va: slot.slot_va,
                            new_dword6,
                            bindless_index,
                        });
                        if needs_finer_mip_upgrade(
                            slot.view_first_mip,
                            slot.tsharp_min_lod,
                            lowest_resident_mip,
                        ) {
                            still_waiting.push(slot);
                        } else {
                            self.slot_to_key.remove(&slot.slot_va);
                        }
                        continue;
                    }
                }
                still_waiting.push(slot);
            }
            if !still_waiting.is_empty() {
                self.texture_waiting.insert(key, still_waiting);
            }
        }
        Ok(patches)
    }

    /// Removes a specific descriptor slot from `texture_waiting` (e.g. when overwritten by title).
    pub fn cancel_waiting_slot(&mut self, slot_va: u64) -> bool {
        let Some(key) = self.slot_to_key.remove(&slot_va) else {
            return false;
        };
        if let Some(list) = self.texture_waiting.get_mut(&key) {
            list.retain(|s| s.slot_va != slot_va);
            if list.is_empty() {
                self.texture_waiting.remove(&key);
            }
        }
        true
    }

    fn record_waiting(
        &mut self,
        canonical_key: u64,
        via_truncated_canonicalization: bool,
        req: TsharpSlotRequest,
    ) {
        self.cancel_waiting_slot(req.slot_va);
        let waiting = WaitingTsharpSlot {
            slot_va: req.slot_va,
            canonical_key,
            via_truncated_canonicalization,
            view_first_mip: req.view_first_mip,
            view_mip_count: req.view_mip_count,
            tsharp_min_lod: req.tsharp_min_lod,
            expected_shape: req.expected_shape,
            descriptor_kind: req.descriptor_kind,
        };
        self.slot_to_key.insert(req.slot_va, canonical_key);
        self.texture_waiting
            .entry(canonical_key)
            .or_default()
            .push(waiting);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::tsharp_index_of;
    use crate::registry::{TextureOwnership, TextureRegistration};
    use vk_cmd_ir::ResourceId;
    use vk_memory::make_synthetic_texture_key;

    fn shape_7mip() -> TextureShape {
        TextureShape {
            width: 64,
            height: 64,
            samples: 1,
            mip_levels: 7,
            array_layers: 1,
        }
    }

    fn reg_pending(va: u64, other: Option<u64>, shape: TextureShape) -> TextureRegistration {
        TextureRegistration {
            resource_id: ResourceId(1),
            guest_va: va,
            other_view_va: other,
            active_span: (va, va + 65536),
            gpu_owned_span: None,
            in_known_heap: true,
            dxgi_format: 28,
            shape,
            total_mips: u32::from(shape.mip_levels),
            initial_uploaded_mip_mask: 0,
            pending_stream: true,
            ownership: TextureOwnership::TitleCpu,
            allow_depth_stencil: false,
            allow_render_target: false,
            allow_uav: false,
            is_live_gpu_target: false,
        }
    }

    #[test]
    fn round9_pending_stream_coarse_to_fine_upgrade_and_top_only_refill() {
        let xmem_base = 0x0000_2300_0000_0000u64;
        let mut reg = TextureRegistry::new(xmem_base);
        let mut stream = StreamManager::new();
        let synth_va = make_synthetic_texture_key(0x0004_0000).unwrap();
        let truncated_7f = (0x7fu64 << 40) | 0x0004_0000;

        let (tex_id, _) = reg.register(reg_pending(synth_va, None, shape_7mip()));
        assert!(!StreamManager::should_scan_wc_bar_vram(
            reg.get(tex_id).unwrap()
        ));

        // Slot A: full chain view (mips 0..=6) via truncated 0x7f address -> Waiting (dword6=0).
        let dec_a = stream
            .evaluate_tsharp_slot(
                &reg,
                TsharpSlotRequest {
                    slot_va: 0x1000,
                    raw_addr: truncated_7f,
                    other_view_addr: None,
                    view_first_mip: 0,
                    view_mip_count: 7,
                    tsharp_min_lod: 0.0,
                    expected_shape: shape_7mip(),
                    descriptor_kind: 1,
                },
                |_, _| Some(42),
            )
            .unwrap();
        assert_eq!(
            dec_a,
            TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key: synth_va,
            }
        );

        // Slot B: top-only view (mips 0..=1) -> Waiting (dword6=0).
        let dec_b = stream
            .evaluate_tsharp_slot(
                &reg,
                TsharpSlotRequest {
                    slot_va: 0x1020,
                    raw_addr: synth_va,
                    other_view_addr: None,
                    view_first_mip: 0,
                    view_mip_count: 2,
                    tsharp_min_lod: 0.0,
                    expected_shape: shape_7mip(),
                    descriptor_kind: 1,
                },
                |_, _| Some(43),
            )
            .unwrap();
        assert!(matches!(dec_b, TsharpBindDecision::Waiting { .. }));
        assert_eq!(stream.waiting_slot_count(), 2);

        // Coarse mips 3..=6 arrive: Slot A binds clamped at 3.0 AND stays in texture_waiting for
        // finer-mip upgrade! Slot B stays waiting because mips 0..=1 are not resident yet.
        let patches1 = stream
            .publish_streamed_texture(&mut reg, tex_id, 0b111_1000, |_, slot, eff| {
                assert_eq!(slot.slot_va, 0x1000);
                assert_eq!(eff, EffectiveMinLod::Clamped(3.0));
                Some(42)
            })
            .unwrap();
        assert_eq!(patches1.len(), 1);
        assert_eq!(patches1[0].slot_va, 0x1000);
        assert_eq!(patches1[0].bindless_index, 42);
        let mut fake_tsharp = [0u32; 8];
        fake_tsharp[3] = 9 << 28;
        fake_tsharp[6] = patches1[0].new_dword6;
        assert_eq!(tsharp_index_of(&fake_tsharp), 42);
        // BOTH Slot A (awaiting finer upgrade) and Slot B remain in texture_waiting!
        assert_eq!(stream.waiting_slot_count(), 2);

        // Fine mips 0..=2 arrive: Slot A upgrades to Unclamped (slot 44), Slot B binds (slot 43)!
        let patches2 = stream
            .publish_streamed_texture(&mut reg, tex_id, 0b000_0111, |_, slot, eff| {
                assert_eq!(eff, EffectiveMinLod::Unclamped);
                if slot.slot_va == 0x1000 {
                    Some(44)
                } else {
                    Some(43)
                }
            })
            .unwrap();
        assert_eq!(patches2.len(), 2);
        assert!(patches2.iter().any(|p| p.slot_va == 0x1000 && p.bindless_index == 44));
        assert!(patches2.iter().any(|p| p.slot_va == 0x1020 && p.bindless_index == 43));
        assert_eq!(stream.waiting_slot_count(), 0);
    }

    #[test]
    fn quirk5_shape_guard_blocks_mismatched_truncated_slot_and_refills_prearrival_xmem() {
        let xmem_base = 0x0000_2300_0000_0000u64;
        let mut reg = TextureRegistry::new(xmem_base);
        let mut stream = StreamManager::new();
        let synth_va = make_synthetic_texture_key(0x0009_0000).unwrap();
        let truncated_7f = (0x7fu64 << 40) | 0x0009_0000;
        let right_shape = shape_7mip();
        let wrong_shape = TextureShape {
            width: 32,
            ..right_shape
        };

        // Register synthetic texture at `synth_va` (guest_va == synth_va).
        let (tex_id, _) = reg.register(reg_pending(synth_va, None, right_shape));

        // Mismatched-shape truncated T# arrives -> must stay Waiting even after publish!
        let dec = stream
            .evaluate_tsharp_slot(
                &reg,
                TsharpSlotRequest {
                    slot_va: 0x3000,
                    raw_addr: truncated_7f,
                    other_view_addr: None,
                    view_first_mip: 0,
                    view_mip_count: 7,
                    tsharp_min_lod: 0.0,
                    expected_shape: wrong_shape,
                    descriptor_kind: 1,
                },
                |_, _| panic!("mismatched shape must not bind"),
            )
            .unwrap();
        assert!(matches!(dec, TsharpBindDecision::Waiting { .. }));

        let patches = stream
            .publish_streamed_texture(&mut reg, tex_id, 0b111_1111, |_, _, _| {
                panic!("mismatched truncated slot must NOT bind on publish")
            })
            .unwrap();
        assert!(patches.is_empty());
        assert_eq!(stream.waiting_slot_count(), 1);

        // Pre-arrival real xmem VA (`high == xmem_base >> 40, mid == 0, low != 0`) arrives BEFORE
        // the texture is registered in `TextureRegistry`, then registers and publishes!
        let xmem_tex_va = xmem_base | 0x0012_0000;
        let dec_xmem = stream
            .evaluate_tsharp_slot(
                &reg,
                TsharpSlotRequest {
                    slot_va: 0x4000,
                    raw_addr: xmem_tex_va,
                    other_view_addr: None,
                    view_first_mip: 0,
                    view_mip_count: 7,
                    tsharp_min_lod: 0.0,
                    expected_shape: right_shape,
                    descriptor_kind: 1,
                },
                |_, _| Some(99),
            )
            .unwrap();
        assert!(matches!(dec_xmem, TsharpBindDecision::Waiting { .. }));

        let (xmem_tex_id, _) = reg.register(reg_pending(xmem_tex_va, None, right_shape));
        let xmem_patches = stream
            .publish_streamed_texture(&mut reg, xmem_tex_id, 0b111_1111, |_, slot, _| {
                assert_eq!(slot.slot_va, 0x4000);
                Some(99)
            })
            .unwrap();
        assert_eq!(xmem_patches.len(), 1);
        assert_eq!(xmem_patches[0].slot_va, 0x4000);
        assert_eq!(xmem_patches[0].bindless_index, 99);
    }
}
