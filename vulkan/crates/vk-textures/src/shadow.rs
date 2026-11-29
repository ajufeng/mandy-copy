//! Per-subresource bidirectional `D16_UNORM` <-> `R16_UNORM`/`R16_UINT` shadow aliasing
//! and `VK_KHR_maintenance7` read-only DSV + concurrent bindless SRV policy (plan §3.4).

use ash::vk;
use rustc_hash::FxHashMap;
use vk_backend::DeviceCapabilities;

use crate::error::TextureError;

/// Subresource coordinate `(mip, layer)` for per-subresource shadow coherence tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubresourceKey {
    /// Mip level index (`0..mip_levels`).
    pub mip: u32,
    /// Array layer index (`0..array_layers`).
    pub layer: u32,
}

/// Coherence state of one `(mip, layer)` subresource between a `D16_UNORM` depth image
/// and its `R16_UNORM`/`R16_UINT` color shadow alias (plan §3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShadowCoherence {
    /// Depth image holds newer writes; color shadow requires sync before color read/sample.
    DepthCurrent,
    /// Color shadow holds newer writes; depth image requires sync before depth test/read.
    ColorCurrent,
    /// Both depth and color images contain identical bit patterns for this subresource.
    BothSynced,
}

/// Direction of a shadow synchronization transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShadowSyncDirection {
    /// Copy `D16_UNORM` depth aspect -> `R16_UNORM`/`R16_UINT` color aspect.
    DepthToColor,
    /// Copy `R16_UNORM`/`R16_UINT` color aspect -> `D16_UNORM` depth aspect.
    ColorToDepth,
}

/// Transfer mechanism separating single-sample bit-preserving buffer copies from MSAA resolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShadowTransferKind {
    /// Single-sample bit-preserving `CopyImageToBuffer -> barrier -> CopyBufferToImage`.
    BitPreservingStaging,
    /// Multisample resolve / custom compute resolve (kept strictly separate from raw copies).
    MsaaResolve,
}

/// Planned shadow synchronization operation for a single `(mip, layer)` subresource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShadowSyncPlan {
    /// Transfer direction (`DepthToColor` or `ColorToDepth`).
    pub direction: ShadowSyncDirection,
    /// Target mip level.
    pub mip: u32,
    /// Target array layer.
    pub layer: u32,
    /// Bit-preserving staging copy vs MSAA resolve.
    pub transfer_kind: ShadowTransferKind,
}

/// Tracks [`ShadowCoherence`] strictly at **per-subresource `(mip, layer)` granularity**
/// (never image-wide) so partial mip or array-layer writes never clobber sibling updates.
#[derive(Clone, Debug)]
pub struct D16R16ShadowTracker {
    mip_levels: u32,
    array_layers: u32,
    sample_count: u32,
    states: FxHashMap<SubresourceKey, ShadowCoherence>,
}

impl D16R16ShadowTracker {
    /// Creates a new per-subresource coherence tracker with all subresources initially `BothSynced`.
    pub fn new(mip_levels: u32, array_layers: u32, sample_count: u32) -> Result<Self, TextureError> {
        if mip_levels == 0 || array_layers == 0 || !sample_count.is_power_of_two() {
            return Err(TextureError::ShadowMismatch(format!(
                "invalid shadow tracker dimensions: mips={mip_levels}, layers={array_layers}, samples={sample_count}"
            )));
        }
        Ok(Self {
            mip_levels,
            array_layers,
            sample_count,
            states: FxHashMap::default(),
        })
    }

    fn validate_subresource(&self, mip: u32, layer: u32) -> Result<SubresourceKey, TextureError> {
        if mip >= self.mip_levels || layer >= self.array_layers {
            return Err(TextureError::InvalidSubresource(format!(
                "subresource (mip={mip}, layer={layer}) outside ({}, {})",
                self.mip_levels, self.array_layers
            )));
        }
        Ok(SubresourceKey { mip, layer })
    }

    #[inline]
    fn transfer_kind(&self) -> ShadowTransferKind {
        if self.sample_count > 1 {
            ShadowTransferKind::MsaaResolve
        } else {
            ShadowTransferKind::BitPreservingStaging
        }
    }

    /// Returns the current coherence state of `(mip, layer)` (`BothSynced` if untouched).
    #[inline]
    pub fn coherence(&self, mip: u32, layer: u32) -> ShadowCoherence {
        self.states
            .get(&SubresourceKey { mip, layer })
            .copied()
            .unwrap_or(ShadowCoherence::BothSynced)
    }

    /// Marks ONLY `(mip, layer)` as `DepthCurrent` (sibling mips and layers are untouched).
    pub fn mark_depth_written(&mut self, mip: u32, layer: u32) -> Result<(), TextureError> {
        let key = self.validate_subresource(mip, layer)?;
        self.states.insert(key, ShadowCoherence::DepthCurrent);
        Ok(())
    }

    /// Marks ONLY `(mip, layer)` as `ColorCurrent` (sibling mips and layers are untouched).
    pub fn mark_color_written(&mut self, mip: u32, layer: u32) -> Result<(), TextureError> {
        let key = self.validate_subresource(mip, layer)?;
        self.states.insert(key, ShadowCoherence::ColorCurrent);
        Ok(())
    }

    /// Plans a sync before reading the color (`R16_UNORM`/`R16_UINT`) view of `(mip, layer)`.
    /// Returns `None` if already `ColorCurrent` or `BothSynced`.
    pub fn plan_sync_for_color_read(
        &self,
        mip: u32,
        layer: u32,
    ) -> Result<Option<ShadowSyncPlan>, TextureError> {
        let _ = self.validate_subresource(mip, layer)?;
        if self.coherence(mip, layer) == ShadowCoherence::DepthCurrent {
            Ok(Some(ShadowSyncPlan {
                direction: ShadowSyncDirection::DepthToColor,
                mip,
                layer,
                transfer_kind: self.transfer_kind(),
            }))
        } else {
            Ok(None)
        }
    }

    /// Plans a sync before reading/testing the depth (`D16_UNORM`) view of `(mip, layer)`.
    /// Returns `None` if already `DepthCurrent` or `BothSynced`.
    pub fn plan_sync_for_depth_read(
        &self,
        mip: u32,
        layer: u32,
    ) -> Result<Option<ShadowSyncPlan>, TextureError> {
        let _ = self.validate_subresource(mip, layer)?;
        if self.coherence(mip, layer) == ShadowCoherence::ColorCurrent {
            Ok(Some(ShadowSyncPlan {
                direction: ShadowSyncDirection::ColorToDepth,
                mip,
                layer,
                transfer_kind: self.transfer_kind(),
            }))
        } else {
            Ok(None)
        }
    }

    /// Marks ONLY `(mip, layer)` as `BothSynced` after a shadow copy completes.
    pub fn mark_synced(&mut self, mip: u32, layer: u32) -> Result<(), TextureError> {
        let key = self.validate_subresource(mip, layer)?;
        self.states.insert(key, ShadowCoherence::BothSynced);
        Ok(())
    }
}

/// Parameters for recording a bit-preserving `D16_UNORM` <-> `R16_UNORM`/`R16_UINT` copy
/// via an intermediate staging buffer (`CopyImageToBuffer -> barrier -> CopyBufferToImage`).
#[derive(Clone, Copy, Debug)]
pub struct D16R16BitPreservingCopy {
    /// Source `VkImage` (`D16_UNORM` for `DepthToColor`, `R16_*` for `ColorToDepth`).
    pub src_image: vk::Image,
    /// Current layout of `src_image`'s subresource before the copy.
    pub src_old_layout: vk::ImageLayout,
    /// Layout to restore `src_image`'s subresource to after the copy.
    pub src_final_layout: vk::ImageLayout,
    /// Destination `VkImage` (`R16_*` for `DepthToColor`, `D16_UNORM` for `ColorToDepth`).
    pub dst_image: vk::Image,
    /// Current layout of `dst_image`'s subresource before the copy.
    pub dst_old_layout: vk::ImageLayout,
    /// Layout to transition `dst_image`'s subresource to after the copy.
    pub dst_final_layout: vk::ImageLayout,
    /// Intermediate `VkBuffer` (`TRANSFER_SRC | TRANSFER_DST`, size `>= extent.width * extent.height * 2`).
    pub staging_buffer: vk::Buffer,
    /// Byte offset inside `staging_buffer` (must be aligned to `4`).
    pub staging_offset: u64,
    /// Subresource mip extent `(width, height, 1)`.
    pub mip_extent: vk::Extent3D,
    /// Subresource mip level.
    pub mip_level: u32,
    /// Subresource array layer.
    pub array_layer: u32,
    /// Sync direction determining source & destination aspects.
    pub direction: ShadowSyncDirection,
    /// Sample count (must be `1`; MSAA resolves are strictly rejected here).
    pub sample_count: u32,
}

/// Records a bit-preserving single-sample `D16_UNORM` <-> `R16_UNORM`/`R16_UINT` transfer
/// with exact Vulkan 1.3 `synchronization2` barriers.
///
/// # Safety
/// - `cmd` must be in the recording state outside any render pass, created from `raw`.
/// - `copy.src_image`, `copy.dst_image`, and `copy.staging_buffer` must be valid, bound
///   Vulkan handles with matching extents and sufficient staging capacity (`w * h * 2` bytes).
pub unsafe fn record_d16_r16_bit_preserving_sync(
    raw: &ash::Device,
    cmd: vk::CommandBuffer,
    copy: &D16R16BitPreservingCopy,
) -> Result<(), TextureError> {
    if copy.sample_count != 1 {
        return Err(TextureError::ShadowMismatch(format!(
            "bit-preserving staging sync requires sample_count == 1 (got {}); use MSAA resolve path",
            copy.sample_count
        )));
    }
    if copy.mip_extent.width == 0 || copy.mip_extent.height == 0 || copy.mip_extent.depth != 1 {
        return Err(TextureError::ShadowMismatch(format!(
            "invalid 2D mip extent for D16/R16 shadow copy: {:?}",
            copy.mip_extent
        )));
    }
    if !copy.staging_offset.is_multiple_of(4) {
        return Err(TextureError::ShadowMismatch(format!(
            "D16/R16 staging_offset {} must be 4-byte aligned (VUID-00183)",
            copy.staging_offset
        )));
    }

    let (src_aspect, dst_aspect) = match copy.direction {
        ShadowSyncDirection::DepthToColor => {
            (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::COLOR)
        }
        ShadowSyncDirection::ColorToDepth => {
            (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH)
        }
    };

    let src_range = vk::ImageSubresourceRange::default()
        .aspect_mask(src_aspect)
        .base_mip_level(copy.mip_level)
        .level_count(1)
        .base_array_layer(copy.array_layer)
        .layer_count(1);
    let dst_range = vk::ImageSubresourceRange::default()
        .aspect_mask(dst_aspect)
        .base_mip_level(copy.mip_level)
        .level_count(1)
        .base_array_layer(copy.array_layer)
        .layer_count(1);

    let (src_stage, src_access) = pre_transfer_src_sync(copy.src_old_layout);
    let (dst_stage, dst_access) = pre_transfer_dst_sync(copy.dst_old_layout);

    // 1. Transition src -> TRANSFER_SRC_OPTIMAL, dst -> TRANSFER_DST_OPTIMAL.
    let pre_barriers = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(copy.src_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(copy.src_image)
            .subresource_range(src_range),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(dst_stage)
            .src_access_mask(dst_access)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(copy.dst_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(copy.dst_image)
            .subresource_range(dst_range),
    ];
    let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
    // SAFETY: Caller guarantees `cmd` is recording and handles are valid.
    unsafe {
        raw.cmd_pipeline_barrier2(cmd, &pre_dep);
    }

    // 2. CopyImageToBuffer (bit-exact 16-bit elements).
    let src_region = [vk::BufferImageCopy::default()
        .buffer_offset(copy.staging_offset)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(src_aspect)
                .mip_level(copy.mip_level)
                .base_array_layer(copy.array_layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(copy.mip_extent)];
    // SAFETY: Subresource & staging buffer validated by caller; image is in TRANSFER_SRC_OPTIMAL.
    unsafe {
        raw.cmd_copy_image_to_buffer(
            cmd,
            copy.src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            copy.staging_buffer,
            &src_region,
        );
    }

    // 3. Staging buffer barrier: COPY / TRANSFER_WRITE -> COPY / TRANSFER_READ.
    let byte_size = u64::from(copy.mip_extent.width) * u64::from(copy.mip_extent.height) * 2;
    let buf_barriers = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .buffer(copy.staging_buffer)
        .offset(copy.staging_offset)
        .size(byte_size)];
    let mid_dep = vk::DependencyInfo::default().buffer_memory_barriers(&buf_barriers);
    // SAFETY: `cmd` is recording and `staging_buffer` covers `[offset, offset + byte_size)`.
    unsafe {
        raw.cmd_pipeline_barrier2(cmd, &mid_dep);
    }

    // 4. CopyBufferToImage (bit-exact 16-bit elements into target aspect).
    let dst_region = [vk::BufferImageCopy::default()
        .buffer_offset(copy.staging_offset)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(dst_aspect)
                .mip_level(copy.mip_level)
                .base_array_layer(copy.array_layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(copy.mip_extent)];
    // SAFETY: Staging buffer data is visible to COPY reads; `dst_image` is in TRANSFER_DST_OPTIMAL.
    unsafe {
        raw.cmd_copy_buffer_to_image(
            cmd,
            copy.staging_buffer,
            copy.dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &dst_region,
        );
    }

    // 5. Transition both images to their final layouts.
    let (src_post_stage, src_post_access) = post_transfer_sync(copy.src_final_layout);
    let (dst_post_stage, dst_post_access) = post_transfer_sync(copy.dst_final_layout);
    let post_barriers = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(src_post_stage)
            .dst_access_mask(src_post_access)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(copy.src_final_layout)
            .image(copy.src_image)
            .subresource_range(src_range),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(dst_post_stage)
            .dst_access_mask(dst_post_access)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(copy.dst_final_layout)
            .image(copy.dst_image)
            .subresource_range(dst_range),
    ];
    let post_dep = vk::DependencyInfo::default().image_memory_barriers(&post_barriers);
    // SAFETY: `cmd` is recording and handles are valid.
    unsafe {
        raw.cmd_pipeline_barrier2(cmd, &post_dep);
    }
    Ok(())
}

// ============================================================================
// VK_KHR_maintenance7 Read-Only DSV + Concurrent Bindless SRV Policy
// ============================================================================

/// Read-only depth/stencil attachment + concurrent bindless SRV safety policy (plan §3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadOnlyDsvPolicy {
    /// Keep the read-only aspect in `VK_IMAGE_LAYOUT_GENERAL` (`loadOp = LOAD, storeOp = NONE`)
    /// matching `GENERAL` bindless SRV descriptors in-place.
    GeneralLayoutInPlace {
        /// Attachment layout (`VK_IMAGE_LAYOUT_GENERAL`).
        attachment_layout: vk::ImageLayout,
        /// Matching descriptor layout (`VK_IMAGE_LAYOUT_GENERAL`).
        descriptor_layout: vk::ImageLayout,
        /// Required attachment load op (`LOAD`).
        load_op: vk::AttachmentLoadOp,
        /// Required attachment store op (`NONE`).
        store_op: vk::AttachmentStoreOp,
    },
    /// Transition the read-only aspect to `DEPTH_READ_ONLY_OPTIMAL` or
    /// `STENCIL_READ_ONLY_OPTIMAL` and bind a descriptor whose `imageLayout` matches it.
    DedicatedReadOnlyLayout {
        /// Attachment layout (`DEPTH_READ_ONLY_OPTIMAL` or `STENCIL_READ_ONLY_OPTIMAL`).
        attachment_layout: vk::ImageLayout,
        /// Matching descriptor layout.
        descriptor_layout: vk::ImageLayout,
        /// Required attachment load op (`LOAD`).
        load_op: vk::AttachmentLoadOp,
        /// Required attachment store op (`NONE`).
        store_op: vk::AttachmentStoreOp,
    },
    /// Device lacks `separateDepthStencilAttachmentAccess`: isolate the read-only aspect via a
    /// dedicated sampled copy before the draw to avoid implicit sibling read-modify-write hazards.
    IsolatedSampledCopy,
}

/// Selects the spec-safe read-only DSV + concurrent bindless SRV policy strictly from
/// `caps.separate_depth_stencil_attachment_access` (`VK_KHR_maintenance7`, plan §3.4).
///
/// Note: `separate_depth_stencil_layouts` alone is intentionally NOT sufficient.
#[inline]
pub const fn select_read_only_dsv_policy(
    caps: &DeviceCapabilities,
    read_only_aspect: vk::ImageAspectFlags,
    prefer_general_bindless: bool,
) -> ReadOnlyDsvPolicy {
    select_read_only_dsv_policy_from_flag(
        caps.separate_depth_stencil_attachment_access,
        read_only_aspect,
        prefer_general_bindless,
    )
}

/// Pure capability-flag implementation of [`select_read_only_dsv_policy`].
#[inline]
pub const fn select_read_only_dsv_policy_from_flag(
    separate_depth_stencil_attachment_access: bool,
    read_only_aspect: vk::ImageAspectFlags,
    prefer_general_bindless: bool,
) -> ReadOnlyDsvPolicy {
    if !separate_depth_stencil_attachment_access {
        return ReadOnlyDsvPolicy::IsolatedSampledCopy;
    }
    if prefer_general_bindless {
        return ReadOnlyDsvPolicy::GeneralLayoutInPlace {
            attachment_layout: vk::ImageLayout::GENERAL,
            descriptor_layout: vk::ImageLayout::GENERAL,
            load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::NONE,
        };
    }
    let ro_layout = if read_only_aspect.as_raw() == vk::ImageAspectFlags::STENCIL.as_raw() {
        vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
    } else if read_only_aspect.as_raw() == vk::ImageAspectFlags::DEPTH.as_raw() {
        vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    };
    ReadOnlyDsvPolicy::DedicatedReadOnlyLayout {
        attachment_layout: ro_layout,
        descriptor_layout: ro_layout,
        load_op: vk::AttachmentLoadOp::LOAD,
        store_op: vk::AttachmentStoreOp::NONE,
    }
}

pub(crate) fn pre_transfer_src_sync(
    layout: vk::ImageLayout,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_READ,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ,
        ),
    }
}

pub(crate) fn pre_transfer_dst_sync(
    layout: vk::ImageLayout,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        vk::ImageLayout::UNDEFINED => (
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_READ,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

pub(crate) fn post_transfer_sync(
    layout: vk::ImageLayout,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::SHADER_READ,
        ),
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        | vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
        | vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_subresource_coherence_never_clobbers_siblings() {
        let mut tracker = D16R16ShadowTracker::new(4, 3, 1).unwrap();
        // Write (mip=0, layer=0) via depth, and (mip=0, layer=1) via color.
        tracker.mark_depth_written(0, 0).unwrap();
        tracker.mark_color_written(0, 1).unwrap();

        assert_eq!(tracker.coherence(0, 0), ShadowCoherence::DepthCurrent);
        assert_eq!(tracker.coherence(0, 1), ShadowCoherence::ColorCurrent);
        assert_eq!(tracker.coherence(1, 0), ShadowCoherence::BothSynced);

        // Reading color at (0, 0) needs DepthToColor; reading depth at (0, 1) needs ColorToDepth.
        let p0 = tracker.plan_sync_for_color_read(0, 0).unwrap().unwrap();
        assert_eq!(p0.direction, ShadowSyncDirection::DepthToColor);
        assert_eq!(p0.transfer_kind, ShadowTransferKind::BitPreservingStaging);
        assert!(tracker.plan_sync_for_color_read(0, 1).unwrap().is_none());

        let p1 = tracker.plan_sync_for_depth_read(0, 1).unwrap().unwrap();
        assert_eq!(p1.direction, ShadowSyncDirection::ColorToDepth);
        assert_eq!(p1.transfer_kind, ShadowTransferKind::BitPreservingStaging);

        // Syncing (0, 0) must leave (0, 1) untouched as ColorCurrent!
        tracker.mark_synced(0, 0).unwrap();
        assert_eq!(tracker.coherence(0, 0), ShadowCoherence::BothSynced);
        assert_eq!(tracker.coherence(0, 1), ShadowCoherence::ColorCurrent);
    }

    #[test]
    fn msaa_tracker_uses_msaa_resolve_transfer_kind() {
        let mut msaa = D16R16ShadowTracker::new(1, 1, 4).unwrap();
        msaa.mark_depth_written(0, 0).unwrap();
        let plan = msaa.plan_sync_for_color_read(0, 0).unwrap().unwrap();
        assert_eq!(plan.transfer_kind, ShadowTransferKind::MsaaResolve);
    }

    #[test]
    fn maintenance7_read_only_dsv_policy_selection() {
        // Without separateDepthStencilAttachmentAccess -> ALWAYS IsolatedSampledCopy.
        assert_eq!(
            select_read_only_dsv_policy_from_flag(false, vk::ImageAspectFlags::DEPTH, true),
            ReadOnlyDsvPolicy::IsolatedSampledCopy
        );
        assert_eq!(
            select_read_only_dsv_policy_from_flag(false, vk::ImageAspectFlags::STENCIL, false),
            ReadOnlyDsvPolicy::IsolatedSampledCopy
        );

        // With separateDepthStencilAttachmentAccess -> GeneralLayoutInPlace or DedicatedReadOnlyLayout.
        assert_eq!(
            select_read_only_dsv_policy_from_flag(true, vk::ImageAspectFlags::DEPTH, true),
            ReadOnlyDsvPolicy::GeneralLayoutInPlace {
                attachment_layout: vk::ImageLayout::GENERAL,
                descriptor_layout: vk::ImageLayout::GENERAL,
                load_op: vk::AttachmentLoadOp::LOAD,
                store_op: vk::AttachmentStoreOp::NONE,
            }
        );
        assert_eq!(
            select_read_only_dsv_policy_from_flag(true, vk::ImageAspectFlags::DEPTH, false),
            ReadOnlyDsvPolicy::DedicatedReadOnlyLayout {
                attachment_layout: vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
                descriptor_layout: vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
                load_op: vk::AttachmentLoadOp::LOAD,
                store_op: vk::AttachmentStoreOp::NONE,
            }
        );
        assert_eq!(
            select_read_only_dsv_policy_from_flag(true, vk::ImageAspectFlags::STENCIL, false),
            ReadOnlyDsvPolicy::DedicatedReadOnlyLayout {
                attachment_layout: vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL,
                descriptor_layout: vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL,
                load_op: vk::AttachmentLoadOp::LOAD,
                store_op: vk::AttachmentStoreOp::NONE,
            }
        );
    }
}
