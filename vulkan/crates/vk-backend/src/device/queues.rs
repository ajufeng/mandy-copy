//! Logical queue discovery, role ownership, and shared Level 1 `VkQueue` execution locks.

use std::collections::BTreeMap;
use std::sync::Arc;

use ash::vk;
use vk_cmd_ir::CommandListType;
use vk_memory::{LEVEL_SWAPCHAIN, LeveledLock};

use crate::error::BackendError;

/// Logical queue roles managed by `vk-backend` and `vk-scheduler`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QueueRole {
    /// Primary graphics + compute + transfer queue.
    Direct = 0,
    /// Async compute queue (dedicated compute-only family when available).
    AsyncCompute = 1,
    /// Async copy / DMA queue (dedicated transfer-only family when available).
    AsyncCopy = 2,
    /// Sparse memory binding queue (`VK_QUEUE_SPARSE_BINDING_BIT`).
    SparseBind = 3,
    /// Swapchain presentation queue (prefers 2nd graphics queue for lock-free `PresentWorker`).
    Present = 4,
}

impl QueueRole {
    /// Maps a [`vk_cmd_ir::CommandListType`] to its executing [`QueueRole`].
    #[inline]
    pub const fn from_command_list_type(ty: CommandListType) -> Self {
        match ty {
            CommandListType::Direct | CommandListType::Bundle => Self::Direct,
            CommandListType::Compute => Self::AsyncCompute,
            CommandListType::Copy => Self::AsyncCopy,
        }
    }
}

/// Planned logical queue assignment for one [`QueueRole`] (pure data, testable without Vulkan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueSlotPlan {
    /// Queue family index.
    pub family_index: u32,
    /// Queue index within `family_index`.
    pub queue_index: u32,
    /// `true` iff no other [`QueueRole`] shares `(family_index, queue_index)`.
    pub dedicated: bool,
    /// `true` iff this family supports `VK_QUEUE_SPARSE_BINDING_BIT`.
    pub supports_sparse: bool,
    /// Family `VkQueueFlags`.
    pub queue_flags: vk::QueueFlags,
    /// Family `timestampValidBits`.
    pub timestamp_valid_bits: u32,
}

/// Complete planned queue topology across all 5 logical roles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueuePlan {
    /// Direct graphics + compute + transfer queue.
    pub direct: QueueSlotPlan,
    /// Async compute queue.
    pub async_compute: QueueSlotPlan,
    /// Async copy / transfer queue.
    pub async_copy: QueueSlotPlan,
    /// Sparse memory binding queue.
    pub sparse_bind: QueueSlotPlan,
    /// Present queue.
    pub present: QueueSlotPlan,
    /// Unique `(family_index, requested_queue_count)` entries for `VkDeviceQueueCreateInfo`.
    pub family_requests: Vec<(u32, u32)>,
}

impl QueuePlan {
    /// Discovers optimal queue assignments from `vkGetPhysicalDeviceQueueFamilyProperties`
    /// with clean fallback sharing when hardware exposes fewer distinct families/queues.
    pub fn discover(families: &[vk::QueueFamilyProperties]) -> Result<Self, BackendError> {
        let mut direct_fam: Option<u32> = None;
        let mut compute_only_fam: Option<u32> = None;
        let mut transfer_only_fam: Option<u32> = None;
        let mut sparse_only_fam: Option<u32> = None;

        for (idx, fam) in families.iter().enumerate() {
            if fam.queue_count == 0 {
                continue;
            }
            let i = idx as u32;
            let f = fam.queue_flags;
            let has_gfx = f.contains(vk::QueueFlags::GRAPHICS);
            let has_comp = f.contains(vk::QueueFlags::COMPUTE);
            let has_xfer = f.contains(vk::QueueFlags::TRANSFER);
            let has_sparse = f.contains(vk::QueueFlags::SPARSE_BINDING);

            if has_gfx && has_comp {
                // Prefer a graphics+compute family that also supports SPARSE_BINDING.
                let better = match direct_fam {
                    None => true,
                    Some(prev) => {
                        !families[prev as usize]
                            .queue_flags
                            .contains(vk::QueueFlags::SPARSE_BINDING)
                            && has_sparse
                    }
                };
                if better {
                    direct_fam = Some(i);
                }
            } else if !has_gfx && has_comp && compute_only_fam.is_none() {
                compute_only_fam = Some(i);
            } else if !has_gfx && !has_comp && has_xfer && transfer_only_fam.is_none() {
                transfer_only_fam = Some(i);
            } else if !has_gfx && !has_comp && !has_xfer && has_sparse && sparse_only_fam.is_none() {
                sparse_only_fam = Some(i);
            }
        }

        let direct_idx = direct_fam.ok_or_else(|| {
            BackendError::QueueSetup("no graphics+compute queue family available".into())
        })?;

        // Track next unused queue index per family so dedicated queues are allocated cleanly.
        let mut allocated: BTreeMap<u32, u32> = BTreeMap::new();
        fn alloc_in(
            allocated: &mut BTreeMap<u32, u32>,
            families: &[vk::QueueFamilyProperties],
            fam: u32,
        ) -> u32 {
            let max_q = families[fam as usize].queue_count;
            let cur = allocated.entry(fam).or_insert(0);
            if *cur < max_q {
                let q = *cur;
                *cur += 1;
                q
            } else {
                0
            }
        }

        let direct_q = (direct_idx, alloc_in(&mut allocated, families, direct_idx));

        // Present prefers a 2nd queue on the Direct family (plan §3.8 lock-free PresentWorker).
        let present_q = if families[direct_idx as usize].queue_count >= 2 {
            (direct_idx, alloc_in(&mut allocated, families, direct_idx))
        } else {
            direct_q
        };

        // AsyncCompute prefers dedicated compute-only family, then spare queue on Direct family.
        let compute_q = if let Some(cf) = compute_only_fam {
            (cf, alloc_in(&mut allocated, families, cf))
        } else if *allocated.get(&direct_idx).unwrap_or(&0)
            < families[direct_idx as usize].queue_count
        {
            (direct_idx, alloc_in(&mut allocated, families, direct_idx))
        } else {
            direct_q
        };

        // AsyncCopy prefers dedicated transfer-only family, then compute-only spare, else Direct.
        let copy_q = if let Some(tf) = transfer_only_fam {
            (tf, alloc_in(&mut allocated, families, tf))
        } else if let Some(cf) = compute_only_fam
            && *allocated.get(&cf).unwrap_or(&0) < families[cf as usize].queue_count
        {
            (cf, alloc_in(&mut allocated, families, cf))
        } else {
            direct_q
        };

        // SparseBind requires SPARSE_BINDING bit. Prefer dedicated sparse-only family, then a
        // dedicated 2nd queue on transfer-only family (if `queue_count >= 2`), then sharing
        // transfer-only or Direct, else any sparse-capable family.
        let sparse_q = if let Some(sf) = sparse_only_fam {
            (sf, alloc_in(&mut allocated, families, sf))
        } else if let Some(tf) = transfer_only_fam
            && families[tf as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING)
        {
            if *allocated.get(&tf).unwrap_or(&0) < families[tf as usize].queue_count {
                (tf, alloc_in(&mut allocated, families, tf))
            } else {
                copy_q
            }
        } else if families[direct_idx as usize]
            .queue_flags
            .contains(vk::QueueFlags::SPARSE_BINDING)
        {
            direct_q
        } else if let Some((idx, _)) = families
            .iter()
            .enumerate()
            .find(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
        {
            let f = idx as u32;
            (f, alloc_in(&mut allocated, families, f))
        } else {
            return Err(BackendError::QueueSetup(
                "no queue family supports VK_QUEUE_SPARSE_BINDING_BIT".into(),
            ));
        };

        let all_pairs = [direct_q, compute_q, copy_q, sparse_q, present_q];
        let count_uses = |pair: (u32, u32)| all_pairs.iter().filter(|&&p| p == pair).count();

        let make_slot = |pair: (u32, u32)| {
            let props = families[pair.0 as usize];
            QueueSlotPlan {
                family_index: pair.0,
                queue_index: pair.1,
                dedicated: count_uses(pair) == 1,
                supports_sparse: props.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING),
                queue_flags: props.queue_flags,
                timestamp_valid_bits: props.timestamp_valid_bits,
            }
        };

        let family_requests = allocated.into_iter().collect();
        Ok(Self {
            direct: make_slot(direct_q),
            async_compute: make_slot(compute_q),
            async_copy: make_slot(copy_q),
            sparse_bind: make_slot(sparse_q),
            present: make_slot(present_q),
            family_requests,
        })
    }
}

/// Owned metadata + Level 1 host execution lock for a logical [`vk::Queue`].
///
/// Any two [`QueueHandle`]s sharing the same underlying `(family_index, queue_index)`
/// automatically share the SAME Level 1 `LeveledLock` (`LEVEL_SWAPCHAIN`), guaranteeing
/// spec-compliant host synchronization across `vkQueueSubmit2` / `vkQueueBindSparse` /
/// `vkQueuePresentKHR` (plan §1.5 & §3.8).
#[derive(Clone)]
pub struct QueueHandle {
    /// Assigned logical role.
    pub role: QueueRole,
    /// Queue family index.
    pub family_index: u32,
    /// Queue index within `family_index`.
    pub queue_index: u32,
    /// Raw Vulkan queue handle.
    pub queue: vk::Queue,
    /// `true` iff no other logical role shares this `(family_index, queue_index)`.
    pub dedicated: bool,
    /// `true` iff this queue's family supports `VK_QUEUE_SPARSE_BINDING_BIT`.
    pub supports_sparse: bool,
    /// Queue family flags.
    pub queue_flags: vk::QueueFlags,
    /// `timestampValidBits` for GPU timestamp queries.
    pub timestamp_valid_bits: u32,
    pub(super) exec_lock: Arc<LeveledLock<LEVEL_SWAPCHAIN, ()>>,
}

impl std::fmt::Debug for QueueHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueueHandle")
            .field("role", &self.role)
            .field("family_index", &self.family_index)
            .field("queue_index", &self.queue_index)
            .field("dedicated", &self.dedicated)
            .field("supports_sparse", &self.supports_sparse)
            .finish()
    }
}

impl QueueHandle {
    /// Executes a Vulkan queue submission/bind/present closure while holding the unified
    /// Level 1 host execution lock for this underlying `VkQueue`.
    #[inline]
    pub fn with_exec_lock<R>(&self, f: impl FnOnce(vk::Queue) -> R) -> R {
        let _guard = self.exec_lock.lock();
        f(self.queue)
    }

    /// Returns `true` if `other` aliases the exact same underlying `VkQueue`.
    #[inline]
    pub fn shares_vk_queue_with(&self, other: &Self) -> bool {
        self.family_index == other.family_index && self.queue_index == other.queue_index
    }
}

/// Collection of all 5 logical queue handles for a [`crate::VulkanDevice`].
#[derive(Clone, Debug)]
pub struct DeviceQueues {
    /// Primary graphics + compute + transfer queue.
    pub direct: QueueHandle,
    /// Async compute queue.
    pub async_compute: QueueHandle,
    /// Async copy queue.
    pub async_copy: QueueHandle,
    /// Sparse memory binding queue.
    pub sparse_bind: QueueHandle,
    /// Presentation queue.
    pub present: QueueHandle,
}

impl DeviceQueues {
    /// Looks up a queue handle by [`QueueRole`].
    #[inline]
    pub fn by_role(&self, role: QueueRole) -> &QueueHandle {
        match role {
            QueueRole::Direct => &self.direct,
            QueueRole::AsyncCompute => &self.async_compute,
            QueueRole::AsyncCopy => &self.async_copy,
            QueueRole::SparseBind => &self.sparse_bind,
            QueueRole::Present => &self.present,
        }
    }

    /// Returns deduplicated unique queue family indices owned by this device.
    pub fn unique_family_indices(&self) -> Vec<u32> {
        let mut fams = vec![
            self.direct.family_index,
            self.async_compute.family_index,
            self.async_copy.family_index,
            self.sparse_bind.family_index,
            self.present.family_index,
        ];
        fams.sort_unstable();
        fams.dedup();
        fams
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fam(flags: vk::QueueFlags, count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties::default()
            .queue_flags(flags)
            .queue_count(count)
            .timestamp_valid_bits(64)
    }

    #[test]
    fn queue_plan_discovers_dedicated_compute_copy_and_present_queues() {
        let families = [
            fam(
                vk::QueueFlags::GRAPHICS
                    | vk::QueueFlags::COMPUTE
                    | vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING,
                2,
            ),
            fam(
                vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING,
                4,
            ),
            fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 2),
        ];

        let plan = QueuePlan::discover(&families).expect("should plan queues");
        assert_eq!((plan.direct.family_index, plan.direct.queue_index), (0, 0));
        assert_eq!((plan.present.family_index, plan.present.queue_index), (0, 1));
        assert_eq!(
            (plan.async_compute.family_index, plan.async_compute.queue_index),
            (1, 0)
        );
        assert_eq!(
            (plan.async_copy.family_index, plan.async_copy.queue_index),
            (2, 0)
        );
        assert_eq!(
            (plan.sparse_bind.family_index, plan.sparse_bind.queue_index),
            (2, 1)
        );
        assert!(plan.direct.dedicated);
        assert!(plan.present.dedicated);
        assert!(plan.async_compute.dedicated);
        // Family 2 has 2 queues: AsyncCopy gets (2, 0) and SparseBind gets dedicated (2, 1).
        assert!(plan.async_copy.dedicated);
        assert!(plan.sparse_bind.dedicated);
        assert_eq!(plan.family_requests, vec![(0, 2), (1, 1), (2, 2)]);
    }

    #[test]
    fn queue_plan_falls_back_cleanly_on_single_queue_family() {
        let families = [fam(
            vk::QueueFlags::GRAPHICS
                | vk::QueueFlags::COMPUTE
                | vk::QueueFlags::TRANSFER
                | vk::QueueFlags::SPARSE_BINDING,
            1,
        )];
        let plan = QueuePlan::discover(&families).expect("single queue fallback");
        for slot in [
            plan.direct,
            plan.async_compute,
            plan.async_copy,
            plan.sparse_bind,
            plan.present,
        ] {
            assert_eq!((slot.family_index, slot.queue_index), (0, 0));
            assert!(!slot.dedicated);
            assert!(slot.supports_sparse);
        }
        assert_eq!(plan.family_requests, vec![(0, 1)]);
    }

    #[test]
    fn queue_plan_rejects_missing_sparse_binding() {
        let families = [fam(
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            1,
        )];
        assert!(QueuePlan::discover(&families).is_err());
    }

    #[test]
    fn queue_role_maps_command_list_type() {
        assert_eq!(
            QueueRole::from_command_list_type(CommandListType::Direct),
            QueueRole::Direct
        );
        assert_eq!(
            QueueRole::from_command_list_type(CommandListType::Bundle),
            QueueRole::Direct
        );
        assert_eq!(
            QueueRole::from_command_list_type(CommandListType::Compute),
            QueueRole::AsyncCompute
        );
        assert_eq!(
            QueueRole::from_command_list_type(CommandListType::Copy),
            QueueRole::AsyncCopy
        );
    }
}
