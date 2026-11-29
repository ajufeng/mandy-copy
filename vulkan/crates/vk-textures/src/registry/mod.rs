//! Zero-polling Title Texture Watch, PlacementIndex, truncated 32-bit T# canonicalization,
//! safe stale-GPU eviction, and partial GPU-write mip tracking (plan §3.4 & §3.10 #5–#7).

mod entry;

pub use entry::{
    GpuWriteMipOutcome, ResolvedTexture, SlotChange, TextureEntry, TextureOwnership,
    TextureRegistration, compute_lowest_resident_mip, full_mip_mask,
};

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use vk_cmd_ir::ResourceId;
use vk_memory::{
    AddressSpace, FrameHandle, PhysFrameId, TextureId, TextureShape,
    canonicalize_truncated_tsharp_va,
};

/// Zero-polling texture registry & `PlacementIndex` (§3.4, §3.10 #5–#7).
pub struct TextureRegistry {
    xmem_base: u64,
    next_texture_id: u64,
    entries: FxHashMap<TextureId, TextureEntry>,
    /// Live GPU placements indexed by canonical VA (and `other_view_va`) — checked before CPU textures.
    gpu_by_va: FxHashMap<u64, TextureId>,
    /// CPU-backed title textures indexed by canonical VA (and `other_view_va`).
    cpu_by_va: FxHashMap<u64, TextureId>,
    /// Reverse index from 64 KiB `PhysFrameId` -> dependent `TextureId`s for O(dependents) invalidation.
    frame_dependents: FxHashMap<PhysFrameId, SmallVec<[TextureId; 4]>>,
    /// Set of textures invalidated by recent frame mutations, drained before submission.
    dirty_textures: FxHashSet<TextureId>,
}

impl TextureRegistry {
    /// Creates an empty [`TextureRegistry`] with the guest `xmem_base` used for Quirk #5
    /// truncated-T# high-byte canonicalization (`xmem_base >> 40`).
    pub fn new(xmem_base: u64) -> Self {
        Self {
            xmem_base,
            next_texture_id: 1,
            entries: FxHashMap::default(),
            gpu_by_va: FxHashMap::default(),
            cpu_by_va: FxHashMap::default(),
            frame_dependents: FxHashMap::default(),
            dirty_textures: FxHashSet::default(),
        }
    }

    /// Returns the configured guest `xmem_base`.
    #[inline]
    pub const fn xmem_base(&self) -> u64 {
        self.xmem_base
    }

    /// Returns an immutable reference to a [`TextureEntry`].
    #[inline]
    pub fn get(&self, id: TextureId) -> Option<&TextureEntry> {
        self.entries.get(&id)
    }

    /// Returns a mutable reference to a [`TextureEntry`].
    #[inline]
    pub fn get_mut(&mut self, id: TextureId) -> Option<&mut TextureEntry> {
        self.entries.get_mut(&id)
    }

    /// Returns total registered entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no textures are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Registers a CPU title texture or GPU-owned placement, returning `(TextureId, SlotChanges)`.
    pub fn register(&mut self, reg: TextureRegistration) -> (TextureId, SmallVec<[SlotChange; 2]>) {
        let id = TextureId(self.next_texture_id);
        self.next_texture_id = self.next_texture_id.wrapping_add(1).max(1);

        let valid_mask = reg.initial_uploaded_mip_mask & full_mip_mask(reg.total_mips);
        let lowest = compute_lowest_resident_mip(reg.total_mips, valid_mask);

        // Monotonically inherit `in_known_heap` if any existing entry at `guest_va` or
        // `other_view_va` is already known-heap.
        let va_known = |va: u64| -> bool {
            self.cpu_by_va
                .get(&va)
                .and_then(|old| self.entries.get(old))
                .is_some_and(TextureEntry::in_known_heap)
                || self
                    .gpu_by_va
                    .get(&va)
                    .and_then(|old| self.entries.get(old))
                    .is_some_and(TextureEntry::in_known_heap)
        };
        let prev_known =
            va_known(reg.guest_va) || reg.other_view_va.is_some_and(va_known);

        // Cleanly remove any entry being displaced in the same ownership map so old entries
        // never leak in `entries`, `frame_dependents`, `dirty_textures`, or old `other_view_va`.
        let mut displaced: SmallVec<[TextureId; 2]> = SmallVec::new();
        {
            let same_map = match reg.ownership {
                TextureOwnership::GpuOwned => &self.gpu_by_va,
                TextureOwnership::TitleCpu => &self.cpu_by_va,
            };
            if let Some(&old) = same_map.get(&reg.guest_va) {
                displaced.push(old);
            }
            if let Some(alt) = reg.other_view_va
                && let Some(&old) = same_map.get(&alt)
                && !displaced.contains(&old)
            {
                displaced.push(old);
            }
        }
        for old_id in displaced {
            self.remove_entry_internal(old_id);
        }

        let entry = TextureEntry {
            id,
            resource_id: reg.resource_id,
            guest_va: reg.guest_va,
            other_view_va: reg.other_view_va,
            active_span: reg.active_span,
            gpu_owned_span: reg.gpu_owned_span,
            in_known_heap: reg.in_known_heap || prev_known,
            dxgi_format: reg.dxgi_format,
            shape: reg.shape,
            total_mips: reg.total_mips,
            lowest_resident_mip: lowest,
            uploaded_mip_mask: valid_mask,
            gpu_written_mip_mask: 0,
            pending_stream: reg.pending_stream,
            ownership: reg.ownership,
            allow_depth_stencil: reg.allow_depth_stencil,
            allow_render_target: reg.allow_render_target,
            allow_uav: reg.allow_uav,
            is_live_gpu_target: reg.is_live_gpu_target,
            suspended_by: None,
            watched_frames: SmallVec::new(),
        };

        let mut changes = SmallVec::new();
        match reg.ownership {
            TextureOwnership::GpuOwned => {
                if let Some(&cpu_id) = self.cpu_by_va.get(&reg.guest_va)
                    && let Some(cpu_entry) = self.entries.get_mut(&cpu_id)
                {
                    cpu_entry.suspended_by = Some(id);
                }
                self.gpu_by_va.insert(reg.guest_va, id);
                if let Some(alt) = reg.other_view_va {
                    self.gpu_by_va.insert(alt, id);
                }
                changes.push(SlotChange::TextureReplaced {
                    guest_va: reg.guest_va,
                    new_id: id,
                });
            }
            TextureOwnership::TitleCpu => {
                self.cpu_by_va.insert(reg.guest_va, id);
                if let Some(alt) = reg.other_view_va {
                    self.cpu_by_va.insert(alt, id);
                }
                if !self.gpu_by_va.contains_key(&reg.guest_va) {
                    changes.push(SlotChange::TextureReplaced {
                        guest_va: reg.guest_va,
                        new_id: id,
                    });
                }
            }
        }

        self.entries.insert(id, entry);
        (id, changes)
    }

    /// Attaches 64 KiB physical frame handles to `tex_id` for zero-polling invalidation push.
    pub fn attach_frames(&mut self, tex_id: TextureId, frames: &[FrameHandle]) {
        let Some(entry) = self.entries.get_mut(&tex_id) else {
            return;
        };
        for &handle in frames {
            if !handle.id.is_valid() {
                continue;
            }
            if !entry.watched_frames.contains(&handle) {
                entry.watched_frames.push(handle);
            }
            let deps = self.frame_dependents.entry(handle.id).or_default();
            if !deps.contains(&tex_id) {
                deps.push(tex_id);
            }
        }
    }

    /// Attaches 64 KiB frames both in this registry and in `vk_memory::AddressSpace::FrameMeta`.
    pub fn attach_frames_with_address_space(
        &mut self,
        address_space: &AddressSpace,
        tex_id: TextureId,
        frames: &[FrameHandle],
    ) {
        self.attach_frames(tex_id, frames);
        for &handle in frames {
            if handle.id.is_valid() {
                let _ = address_space.attach_dependent_texture(handle, tex_id);
            }
        }
    }

    /// Detaches all watched frames from `tex_id`.
    pub fn detach_frames(&mut self, tex_id: TextureId) {
        let Some(entry) = self.entries.get_mut(&tex_id) else {
            return;
        };
        let frames = std::mem::take(&mut entry.watched_frames);
        for fh in frames {
            if let Some(deps) = self.frame_dependents.get_mut(&fh.id) {
                deps.retain(|id| *id != tex_id);
                if deps.is_empty() {
                    self.frame_dependents.remove(&fh.id);
                }
            }
        }
    }

    /// Zero-polling invalidation hook called when `vk-memory` reports mutated 64 KiB frames.
    ///
    /// Marks all dependent textures dirty in O(dependents) with zero OS memory polling and
    /// returns the deduplicated list of affected [`TextureId`]s.
    pub fn on_frames_mutated(&mut self, frames: &[PhysFrameId]) -> Vec<TextureId> {
        let mut affected = Vec::new();
        let mut seen = FxHashSet::default();
        for &fid in frames {
            let Some(deps) = self.frame_dependents.get(&fid) else {
                continue;
            };
            for &tex_id in deps {
                if seen.insert(tex_id) {
                    self.dirty_textures.insert(tex_id);
                    affected.push(tex_id);
                }
            }
        }
        affected
    }

    /// Drains all textures marked dirty by [`Self::on_frames_mutated`].
    pub fn drain_dirty_textures(&mut self) -> Vec<TextureId> {
        self.dirty_textures.drain().collect()
    }

    /// Returns `true` if `tex_id` is currently marked dirty.
    #[inline]
    pub fn is_dirty(&self, tex_id: TextureId) -> bool {
        self.dirty_textures.contains(&tex_id)
    }

    /// Resolves a T# address against live `gpu_placements` first, then CPU `title_textures`,
    /// falling back to truncated 32-bit T# canonicalization (`(1 << 32) | low32`) strictly
    /// gated on exact [`TextureShape`] equality (plan §3.10 #5 & #6).
    pub fn resolve_tsharp_key(
        &self,
        addr: u64,
        other_view_addr: Option<u64>,
        expected_shape: TextureShape,
    ) -> Option<ResolvedTexture> {
        if let Some(id) = self.lookup_exact_va(addr) {
            return Some(ResolvedTexture {
                canonical_key: addr,
                texture_id: id,
                via_truncated_canonicalization: false,
            });
        }
        if let Some(alt) = other_view_addr
            && let Some(id) = self.lookup_exact_va(alt)
        {
            return Some(ResolvedTexture {
                canonical_key: alt,
                texture_id: id,
                via_truncated_canonicalization: false,
            });
        }
        let canon = canonicalize_truncated_tsharp_va(addr, self.xmem_base)?;
        let id = self.lookup_exact_va(canon)?;
        let entry = self.entries.get(&id)?;
        if entry.shape == expected_shape {
            Some(ResolvedTexture {
                canonical_key: canon,
                texture_id: id,
                via_truncated_canonicalization: true,
            })
        } else {
            None
        }
    }

    /// Computes the canonical waiting key and whether truncated-T# canonicalization was applied.
    ///
    /// Returns `(canonical_key, via_truncated_canonicalization)` so `StreamManager` can gate
    /// shape checks strictly on truncated slots while preserving exact-VA / `other_view_va` slots.
    #[inline]
    pub fn canonical_waiting_key_with_flag(&self, addr: u64) -> (u64, bool) {
        if self.lookup_exact_va(addr).is_some() {
            return (addr, false);
        }
        match canonicalize_truncated_tsharp_va(addr, self.xmem_base) {
            Some(canon) => (canon, true),
            None => (addr, false),
        }
    }

    /// Computes the canonical waiting key under which an unresolved T# slot should register
    /// in `texture_waiting` so future texture arrivals automatically refill it (§3.10 #5).
    #[inline]
    pub fn canonical_waiting_key(&self, addr: u64) -> u64 {
        self.canonical_waiting_key_with_flag(addr).0
    }

    #[inline]
    fn lookup_exact_va(&self, va: u64) -> Option<TextureId> {
        if let Some(&gpu_id) = self.gpu_by_va.get(&va) {
            return Some(gpu_id);
        }
        self.cpu_by_va.get(&va).copied()
    }

    /// Evicts stale **incompatible** `gpu_owned` entries overlapping `base_va`/`incoming_span`
    /// while NEVER evicting live GPU render/copy targets, `ALLOW_DEPTH_STENCIL` resources,
    /// or compatible same-extent mip-subset RT/UAVs.
    pub fn evict_incompatible_gpu_owned_at_base(
        &mut self,
        base_va: u64,
        incoming_span: (u64, u64),
        incoming_shape: TextureShape,
    ) -> Vec<TextureId> {
        let mut to_evict = Vec::new();
        for (&id, entry) in &self.entries {
            if entry.ownership != TextureOwnership::GpuOwned {
                continue;
            }
            let overlaps = entry.guest_va == base_va
                || entry.other_view_va == Some(base_va)
                || entry
                    .gpu_owned_span
                    .is_some_and(|(s, e)| spans_overlap((s, e), incoming_span));
            if overlaps && entry.is_evictable_gpu_owned(incoming_shape) {
                to_evict.push(id);
            }
        }
        for &id in &to_evict {
            self.remove_entry_internal(id);
        }
        to_evict
    }

    /// Marks a subset of mips as GPU-written (e.g. partial `CopyTextureRegion`), preserving
    /// unwritten CPU-resident mips rather than leaving them zero.
    pub fn mark_title_texture_gpu_written(
        &mut self,
        tex_id: TextureId,
        written_mip_mask: u32,
    ) -> Option<GpuWriteMipOutcome> {
        let entry = self.entries.get_mut(&tex_id)?;
        let all_mips = full_mip_mask(entry.total_mips);
        let clamped = written_mip_mask & all_mips;
        entry.gpu_written_mip_mask |= clamped;
        entry.uploaded_mip_mask |= clamped;
        entry.lowest_resident_mip =
            compute_lowest_resident_mip(entry.total_mips, entry.uploaded_mip_mask);
        if entry.lowest_resident_mip < entry.total_mips {
            entry.pending_stream = false;
        }
        let unwritten_cpu_mip_mask = all_mips & !entry.uploaded_mip_mask;
        Some(GpuWriteMipOutcome {
            lowest_resident_mip: entry.lowest_resident_mip,
            uploaded_mip_mask: entry.uploaded_mip_mask,
            unwritten_cpu_mip_mask,
        })
    }

    /// Marks additional CPU-uploaded mips on `tex_id` without overwriting GPU-written mips.
    pub fn mark_mips_uploaded(&mut self, tex_id: TextureId, uploaded_mask: u32) -> Option<u32> {
        let entry = self.entries.get_mut(&tex_id)?;
        let all_mips = full_mip_mask(entry.total_mips);
        entry.uploaded_mip_mask |= uploaded_mask & all_mips;
        entry.lowest_resident_mip =
            compute_lowest_resident_mip(entry.total_mips, entry.uploaded_mip_mask);
        if entry.lowest_resident_mip < entry.total_mips {
            entry.pending_stream = false;
        }
        Some(entry.lowest_resident_mip)
    }

    /// Releases a resource at `guest_va` verified by its monotonic `resource_id` (§3.10 #7),
    /// restoring any underlying suspended CPU title texture (§3.10 #6).
    pub fn release_resource(&mut self, guest_va: u64, resource_id: ResourceId) -> Option<SlotChange> {
        let target_id = self
            .gpu_by_va
            .get(&guest_va)
            .copied()
            .filter(|id| self.entries.get(id).is_some_and(|e| e.resource_id == resource_id))
            .or_else(|| {
                self.cpu_by_va.get(&guest_va).copied().filter(|id| {
                    self.entries
                        .get(id)
                        .is_some_and(|e| e.resource_id == resource_id)
                })
            })?;

        let removed = self.remove_entry_internal(target_id)?;
        match removed.ownership {
            TextureOwnership::GpuOwned => {
                if let Some(&cpu_id) = self.cpu_by_va.get(&removed.guest_va) {
                    return Some(SlotChange::CpuTextureRestored {
                        guest_va: removed.guest_va,
                        restored_id: cpu_id,
                    });
                }
                Some(SlotChange::TextureRemoved {
                    guest_va: removed.guest_va,
                    removed_id: target_id,
                })
            }
            TextureOwnership::TitleCpu => {
                // If a live GPU placement still owns `guest_va`, releasing the suspended CPU
                // texture causes no visible descriptor slot change.
                if self.gpu_by_va.contains_key(&removed.guest_va) {
                    None
                } else {
                    Some(SlotChange::TextureRemoved {
                        guest_va: removed.guest_va,
                        removed_id: target_id,
                    })
                }
            }
        }
    }

    fn remove_entry_internal(&mut self, id: TextureId) -> Option<TextureEntry> {
        self.detach_frames(id);
        self.dirty_textures.remove(&id);
        let entry = self.entries.remove(&id)?;
        let map = match entry.ownership {
            TextureOwnership::GpuOwned => &mut self.gpu_by_va,
            TextureOwnership::TitleCpu => &mut self.cpu_by_va,
        };
        if map.get(&entry.guest_va) == Some(&id) {
            map.remove(&entry.guest_va);
        }
        if let Some(alt) = entry.other_view_va
            && map.get(&alt) == Some(&id)
        {
            map.remove(&alt);
        }
        // Clear any `suspended_by` pointer referencing this removed GPU entry (whether removed
        // by release, eviction, or displacement).
        if entry.ownership == TextureOwnership::GpuOwned {
            for va in std::iter::once(entry.guest_va).chain(entry.other_view_va) {
                if let Some(&cpu_id) = self.cpu_by_va.get(&va)
                    && let Some(cpu_entry) = self.entries.get_mut(&cpu_id)
                    && cpu_entry.suspended_by == Some(id)
                {
                    cpu_entry.suspended_by = None;
                }
            }
        }
        Some(entry)
    }
}

#[inline]
const fn spans_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_memory::make_synthetic_texture_key;

    fn sample_shape(w: u32, h: u32, mips: u8) -> TextureShape {
        TextureShape {
            width: w,
            height: h,
            samples: 1,
            mip_levels: mips,
            array_layers: 1,
        }
    }

    fn reg_cpu(res_id: u64, va: u64, shape: TextureShape, known_heap: bool) -> TextureRegistration {
        TextureRegistration {
            resource_id: ResourceId(res_id),
            guest_va: va,
            other_view_va: None,
            active_span: (va, va + 65536),
            gpu_owned_span: None,
            in_known_heap: known_heap,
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
    fn zero_polling_frame_invalidation_and_monotonic_known_heap() {
        let mut reg = TextureRegistry::new(0x0000_2300_0000_0000);
        let (id, _) = reg.register(reg_cpu(1, 0x2000_0000, sample_shape(128, 128, 8), false));
        assert!(reg.get(id).unwrap().may_scan_vram_for_tsharp());
        reg.get_mut(id).unwrap().mark_in_known_heap();
        assert!(!reg.get(id).unwrap().may_scan_vram_for_tsharp());

        let (id2, _) = reg.register(reg_cpu(2, 0x2000_0000, sample_shape(128, 128, 8), false));
        assert!(reg.get(id2).unwrap().in_known_heap());
        assert!(!reg.get(id2).unwrap().may_scan_vram_for_tsharp());

        let f10 = FrameHandle::new(PhysFrameId(10), 1);
        let f11 = FrameHandle::new(PhysFrameId(11), 1);
        reg.attach_frames(id2, &[f10, f11]);

        let hit = reg.on_frames_mutated(&[PhysFrameId(10), PhysFrameId(11), PhysFrameId(99)]);
        assert_eq!(hit, vec![id2]);
        assert!(reg.is_dirty(id2));
        assert_eq!(reg.drain_dirty_textures(), vec![id2]);
        assert!(!reg.is_dirty(id2));
    }

    #[test]
    fn quirk5_truncated_tsharp_canonicalization_gated_on_exact_shape() {
        let xmem_base = 0x0000_2300_0000_0000u64;
        let mut reg = TextureRegistry::new(xmem_base);
        let synth = make_synthetic_texture_key(0x0012_3400).unwrap();
        let shape = sample_shape(512, 512, 10);
        let (id, _) = reg.register(reg_cpu(1, synth, shape, true));

        for high in [0x00u64, 0x7fu64, 0x10u64, xmem_base >> 40] {
            let truncated = (high << 40) | 0x0012_3400;
            let resolved = reg.resolve_tsharp_key(truncated, None, shape).unwrap();
            assert_eq!(resolved.canonical_key, synth);
            assert_eq!(resolved.texture_id, id);
            assert!(resolved.via_truncated_canonicalization);
            assert!(reg
                .resolve_tsharp_key(truncated, None, sample_shape(256, 512, 10))
                .is_none());
        }
    }

    #[test]
    fn quirk6_and_7_rt_over_cpu_eviction_and_out_of_order_release() {
        let mut reg = TextureRegistry::new(0x0000_2000_0000_0000);
        let va = 0x8_0000_0000u64;
        let shape = sample_shape(256, 256, 5);
        let (cpu_id, _) = reg.register(reg_cpu(10, va, shape, true));

        let mut rt_reg = reg_cpu(20, va, shape, true);
        rt_reg.ownership = TextureOwnership::GpuOwned;
        rt_reg.gpu_owned_span = Some((va, va + 262_144));
        rt_reg.allow_render_target = true;
        rt_reg.is_live_gpu_target = true;
        let (rt_id, _) = reg.register(rt_reg);

        assert_eq!(reg.get(cpu_id).unwrap().suspended_by, Some(rt_id));
        assert_eq!(
            reg.resolve_tsharp_key(va, None, shape).unwrap().texture_id,
            rt_id
        );
        assert!(
            reg.evict_incompatible_gpu_owned_at_base(va, (va, va + 65536), sample_shape(64, 64, 1))
                .is_empty()
        );
        assert!(reg.release_resource(va, ResourceId(999)).is_none());
        assert_eq!(
            reg.release_resource(va, ResourceId(20)),
            Some(SlotChange::CpuTextureRestored {
                guest_va: va,
                restored_id: cpu_id
            })
        );
        assert_eq!(reg.get(cpu_id).unwrap().suspended_by, None);

        let mut stale_gpu = reg_cpu(30, va, sample_shape(1024, 1024, 1), false);
        stale_gpu.ownership = TextureOwnership::GpuOwned;
        stale_gpu.gpu_owned_span = Some((va, va + 65536));
        stale_gpu.is_live_gpu_target = false;
        let (stale_id, _) = reg.register(stale_gpu);
        assert_eq!(
            reg.evict_incompatible_gpu_owned_at_base(va, (va, va + 65536), sample_shape(64, 64, 1)),
            vec![stale_id]
        );
    }

    #[test]
    fn partial_gpu_copy_preserves_unwritten_cpu_mips() {
        let mut reg = TextureRegistry::new(0);
        let (id, _) = reg.register(reg_cpu(1, 0x1_0001_0000, sample_shape(64, 64, 7), true));
        let out = reg.mark_title_texture_gpu_written(id, 0b000_0011).unwrap();
        assert_eq!(out.uploaded_mip_mask, 0b000_0011);
        assert_eq!(out.lowest_resident_mip, 7);
        assert_eq!(out.unwritten_cpu_mip_mask, 0b111_1100);

        let lowest = reg.mark_mips_uploaded(id, out.unwritten_cpu_mip_mask).unwrap();
        assert_eq!(lowest, 0);
        assert!(!reg.get(id).unwrap().pending_stream);
    }

    #[test]
    fn displacement_cleans_old_entry_and_eviction_clears_suspended_by() {
        let mut reg = TextureRegistry::new(0);
        let va = 0x8_0010_0000u64;
        let alt = 0x9_0010_0000u64;
        let shape = sample_shape(128, 128, 4);

        let mut first = reg_cpu(1, va, shape, false);
        first.other_view_va = Some(alt);
        let (id1, _) = reg.register(first);
        reg.get_mut(id1).unwrap().mark_in_known_heap();
        reg.attach_frames(id1, &[FrameHandle::new(PhysFrameId(5), 1)]);
        assert_eq!(reg.len(), 1);

        // Displacing via `other_view_va` inherits monotonic `in_known_heap` and removes `id1` cleanly.
        let mut second = reg_cpu(2, 0x8_0020_0000, shape, false);
        second.other_view_va = Some(alt);
        let (id2, _) = reg.register(second);
        assert_eq!(reg.len(), 1);
        assert!(reg.get(id1).is_none());
        assert!(reg.get(id2).unwrap().in_known_heap());
        assert!(reg.on_frames_mutated(&[PhysFrameId(5)]).is_empty());

        // Stale GPU placement over `id2` sets `suspended_by`; evicting it MUST clear `suspended_by`!
        let mut stale_gpu = reg_cpu(3, 0x8_0020_0000, sample_shape(512, 512, 1), false);
        stale_gpu.ownership = TextureOwnership::GpuOwned;
        stale_gpu.gpu_owned_span = Some((0x8_0020_0000, 0x8_0021_0000));
        stale_gpu.is_live_gpu_target = false;
        let (gpu_id, _) = reg.register(stale_gpu);
        assert_eq!(reg.get(id2).unwrap().suspended_by, Some(gpu_id));
        assert_eq!(
            reg.evict_incompatible_gpu_owned_at_base(
                0x8_0020_0000,
                (0x8_0020_0000, 0x8_0021_0000),
                shape
            ),
            vec![gpu_id]
        );
        assert_eq!(reg.get(id2).unwrap().suspended_by, None);

        // Releasing a suspended TitleCpu while a live GPU target owns the VA emits None.
        let mut live_gpu = reg_cpu(4, 0x8_0020_0000, shape, false);
        live_gpu.ownership = TextureOwnership::GpuOwned;
        live_gpu.is_live_gpu_target = true;
        let _ = reg.register(live_gpu);
        assert!(reg.release_resource(0x8_0020_0000, ResourceId(2)).is_none());
    }
}
