//! Index-0 fallback `VkImage` / `VkImageView` / `VkSampler` initialization for Bindless Set 0
//! (`bindings 0..=29`) matching `vk-shader-compiler/src/abi_bindless.rs`.
//!
//! - Sampled bindings (`0, 3, 5, 6, 20..=25`): 1×1 zero-cleared optimal images transitioned to
//!   `SHADER_READ_ONLY_OPTIMAL` so any miss deterministically reads `(0, 0, 0, 0)`.
//! - Storage bindings (`4, 7, 8..=19, 26..=28, 29`): `VK_NULL_HANDLE` descriptors when
//!   `VK_EXT_robustness2::nullDescriptor` is enabled (so null UAV writes/atomics are discarded and
//!   reads return zero without polluting shared fallback images), or dedicated 1×1 zero-cleared
//!   images in `GENERAL` layout when `nullDescriptor` is absent.
//! - Sampler binding (`1`): linear clamp-to-edge fallback `VkSampler` at index 0.

use std::sync::Arc;

use ash::vk;
use vk_backend::{
    BINDING_SAMPLER, BINDING_STORAGE_2D_R32UI, BINDING_STORAGE_2D_R64UI, BINDING_STORAGE_3D_R32UI,
    BindlessConfig, ComponentClass, ImageDimension, VulkanDevice, sampled_binding, storage_binding,
};
use vk_memory::select_memory_type;
use vk_replay::{SubAllocation, VulkanSubAllocator};

use crate::error::BridgeError;

struct FallbackImage {
    image: vk::Image,
    _alloc: SubAllocation,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    final_layout: vk::ImageLayout,
    clear_via_rendering: bool,
    clear_view: vk::ImageView,
}

/// Owns all Set 0 index-0 fallback GPU images, image views, and the fallback sampler.
pub(crate) struct BindlessFallbacks {
    device: Arc<VulkanDevice>,
    views: Vec<vk::ImageView>,
    images: Vec<FallbackImage>,
    sampler: Option<vk::Sampler>,
    destroyed: bool,
}

impl BindlessFallbacks {
    /// Allocates 1×1 zero fallback images + views + sampler, transitions & clears the images on
    /// `device.queues().direct`, and writes index 0 of every enabled Set 0 image/sampler binding.
    pub(crate) fn create_and_bind(
        device: Arc<VulkanDevice>,
        suballoc: &Arc<VulkanSubAllocator>,
        set0: vk::DescriptorSet,
        config: &BindlessConfig,
    ) -> Result<Self, BridgeError> {
        let mut this = Self {
            device: Arc::clone(&device),
            views: Vec::new(),
            images: Vec::new(),
            sampler: None,
            destroyed: false,
        };

        let mut writes: Vec<(u32, vk::DescriptorType, vk::DescriptorImageInfo)> = Vec::new();

        // 1. Sampler fallback slot 0 (`BINDING_SAMPLER`).
        if config.binding_enabled(BINDING_SAMPLER) {
            let sci = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .min_lod(0.0)
                .max_lod(vk::LOD_CLAMP_NONE);
            // SAFETY: `device` is valid and `sci` uses baseline Vulkan 1.0 sampler parameters.
            if let Ok(s) = unsafe { device.raw().create_sampler(&sci, None) } {
                this.sampler = Some(s);
                writes.push((
                    BINDING_SAMPLER,
                    vk::DescriptorType::SAMPLER,
                    vk::DescriptorImageInfo::default().sampler(s),
                ));
            }
        }

        // 2. Single-sample sampled fallbacks: one 1×1 RGBA8 image per image type (2D, 1D, 3D).
        let img_2d = this.alloc_image(
            suballoc,
            vk::ImageType::TYPE_2D,
            vk::Format::R8G8B8A8_UNORM,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            false,
        )?;
        let img_1d = this.alloc_image(
            suballoc,
            vk::ImageType::TYPE_1D,
            vk::Format::R8G8B8A8_UNORM,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            false,
        )?;
        let img_3d = this.alloc_image(
            suballoc,
            vk::ImageType::TYPE_3D,
            vk::Format::R8G8B8A8_UNORM,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            false,
        )?;

        for &(binding, img, vtype) in &[
            (0u32, img_2d, vk::ImageViewType::TYPE_2D),
            (3u32, img_2d, vk::ImageViewType::TYPE_2D_ARRAY),
            (5u32, img_1d, vk::ImageViewType::TYPE_1D),
            (6u32, img_3d, vk::ImageViewType::TYPE_3D),
        ] {
            if config.binding_enabled(binding) {
                let view = this.create_view(img, vtype, vk::Format::R8G8B8A8_UNORM)?;
                writes.push((
                    binding,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                ));
            }
        }

        // 3. MSAA sampled fallbacks (`bindings 20..=22` = 2DMs, `23..=25` = 2DMsArray by class).
        const CLASS_FORMATS: [vk::Format; 3] = [
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
        ];
        for (cls_idx, (cls, fmt)) in [
            (ComponentClass::Float, CLASS_FORMATS[0]),
            (ComponentClass::Uint, CLASS_FORMATS[1]),
            (ComponentClass::Sint, CLASS_FORMATS[2]),
        ]
        .into_iter()
        .enumerate()
        {
            let b_2d = sampled_binding(ImageDimension::Dim2dMs, cls).unwrap_or(20);
            let b_arr = sampled_binding(ImageDimension::Dim2dMsArray, cls).unwrap_or(23);
            let need_2d = config.binding_enabled(b_2d);
            let need_arr = config.binding_enabled(b_arr);
            if !need_2d && !need_arr {
                continue;
            }
            let samples = config.ms_samples[cls_idx];
            if samples == vk::SampleCountFlags::TYPE_1 {
                if config.null_descriptor {
                    for (b, need) in [(b_2d, need_2d), (b_arr, need_arr)] {
                        if need {
                            writes.push((
                                b,
                                vk::DescriptorType::SAMPLED_IMAGE,
                                vk::DescriptorImageInfo::default()
                                    .image_view(vk::ImageView::null())
                                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                            ));
                        }
                    }
                }
                continue;
            }
            // Check whether COLOR_ATTACHMENT is supported for dynamic-rendering zero clear.
            // SAFETY: `device.physical_device()` belongs to `device.instance()`.
            let supports_att = unsafe {
                device
                    .instance()
                    .raw()
                    .get_physical_device_image_format_properties(
                        device.physical_device(),
                        fmt,
                        vk::ImageType::TYPE_2D,
                        vk::ImageTiling::OPTIMAL,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                        vk::ImageCreateFlags::empty(),
                    )
                    .map(|p| p.sample_counts.contains(samples))
                    .unwrap_or(false)
            };
            let usage = if supports_att {
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                vk::ImageUsageFlags::SAMPLED
            };
            let ms_img = this.alloc_image(
                suballoc,
                vk::ImageType::TYPE_2D,
                fmt,
                samples,
                usage,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                supports_att,
            )?;
            if need_2d {
                let v = this.create_view(ms_img, vk::ImageViewType::TYPE_2D, fmt)?;
                writes.push((
                    b_2d,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorImageInfo::default()
                        .image_view(v)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                ));
            }
            if need_arr {
                let v = this.create_view(ms_img, vk::ImageViewType::TYPE_2D_ARRAY, fmt)?;
                writes.push((
                    b_arr,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::DescriptorImageInfo::default()
                        .image_view(v)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                ));
            }
        }

        // 4. Storage image fallbacks (`4, 7, 8..=19, 26..=28, 29`):
        //    use `VK_NULL_HANDLE` when `null_descriptor` is enabled, or dedicated 1×1 `GENERAL`
        //    images otherwise.
        let mut storage_bindings: Vec<(u32, vk::ImageType, vk::ImageViewType, vk::Format)> =
            Vec::new();
        for (dim, itype, vtype) in [
            (
                ImageDimension::Dim2d,
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D,
            ),
            (
                ImageDimension::Dim2dArray,
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D_ARRAY,
            ),
            (
                ImageDimension::Dim3d,
                vk::ImageType::TYPE_3D,
                vk::ImageViewType::TYPE_3D,
            ),
            (
                ImageDimension::Dim1d,
                vk::ImageType::TYPE_1D,
                vk::ImageViewType::TYPE_1D,
            ),
            (
                ImageDimension::Dim1dArray,
                vk::ImageType::TYPE_1D,
                vk::ImageViewType::TYPE_1D_ARRAY,
            ),
        ] {
            for (cls_idx, cls) in [
                ComponentClass::Float,
                ComponentClass::Uint,
                ComponentClass::Sint,
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(b) = storage_binding(dim, cls)
                    && config.binding_enabled(b)
                {
                    storage_bindings.push((b, itype, vtype, CLASS_FORMATS[cls_idx]));
                }
            }
        }
        if config.binding_enabled(BINDING_STORAGE_2D_R32UI) {
            storage_bindings.push((
                BINDING_STORAGE_2D_R32UI,
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D,
                vk::Format::R32_UINT,
            ));
        }
        if config.binding_enabled(BINDING_STORAGE_3D_R32UI) {
            storage_bindings.push((
                BINDING_STORAGE_3D_R32UI,
                vk::ImageType::TYPE_3D,
                vk::ImageViewType::TYPE_3D,
                vk::Format::R32_UINT,
            ));
        }
        if config.binding_enabled(BINDING_STORAGE_2D_R64UI) {
            storage_bindings.push((
                BINDING_STORAGE_2D_R64UI,
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D,
                vk::Format::R64_UINT,
            ));
        }

        for (binding, itype, vtype, fmt) in storage_bindings {
            let view = if config.null_descriptor {
                vk::ImageView::null()
            } else {
                let img = this.alloc_image(
                    suballoc,
                    itype,
                    fmt,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageLayout::GENERAL,
                    false,
                )?;
                this.create_view(img, vtype, fmt)?
            };
            writes.push((
                binding,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL),
            ));
        }

        // 5. Zero-clear and transition all allocated fallback images on the Direct queue before
        //    updating Set 0 descriptors.
        this.initialize_images_on_gpu()?;

        // 6. Write slot 0 (or all elements if `!partially_bound`) of each fallback binding.
        if !writes.is_empty() {
            let mut img_infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(writes.len());
            for &(_, _, info) in &writes {
                img_infos.push(info);
            }
            if config.partially_bound {
                let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = writes
                    .iter()
                    .enumerate()
                    .map(|(i, &(binding, desc_type, _))| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set0)
                            .dst_binding(binding)
                            .dst_array_element(0)
                            .descriptor_type(desc_type)
                            .image_info(std::slice::from_ref(&img_infos[i]))
                    })
                    .collect();
                // SAFETY: `set0` is live and all fallback views/samplers remain alive until
                // `BindlessFallbacks::destroy` after GPU idle.
                unsafe { device.raw().update_descriptor_sets(&vk_writes, &[]) };
            } else {
                for &(binding, desc_type, info) in &writes {
                    let count = config.counts[binding as usize] as usize;
                    if count == 0 {
                        continue;
                    }
                    let repeated = vec![info; count];
                    let w = [vk::WriteDescriptorSet::default()
                        .dst_set(set0)
                        .dst_binding(binding)
                        .dst_array_element(0)
                        .descriptor_type(desc_type)
                        .image_info(&repeated)];
                    // SAFETY: `count == config.counts[binding]` fits strictly within `set0`.
                    unsafe { device.raw().update_descriptor_sets(&w, &[]) };
                }
            }
        }

        Ok(this)
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_image(
        &mut self,
        suballoc: &Arc<VulkanSubAllocator>,
        image_type: vk::ImageType,
        format: vk::Format,
        samples: vk::SampleCountFlags,
        usage: vk::ImageUsageFlags,
        final_layout: vk::ImageLayout,
        clear_via_rendering: bool,
    ) -> Result<vk::Image, BridgeError> {
        let raw = self.device.raw();
        let ci = vk::ImageCreateInfo::default()
            .image_type(image_type)
            .format(format)
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `ci` is a valid 1×1 optimal image description for `self.device`.
        let image = unsafe {
            raw.create_image(&ci, None)
                .map_err(|r| BridgeError::InvalidArgument(format!("fallback vkCreateImage: {r:?}")))?
        };
        // SAFETY: `image` was created from `self.device`.
        let reqs = unsafe { raw.get_image_memory_requirements(image) };
        let mem_type = select_memory_type(
            self.device.vulkan_memory_facts(),
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            reqs.size,
        )
        .ok_or_else(|| {
            // SAFETY: Clean up `image` before returning error.
            unsafe { raw.destroy_image(image, None) };
            BridgeError::InvalidArgument("no DEVICE_LOCAL memory type for fallback image".into())
        })?;
        let alloc = match suballoc.allocate(reqs.size, reqs.alignment, mem_type, false, false, true)
        {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up `image` on sub-allocation failure.
                unsafe { raw.destroy_image(image, None) };
                return Err(BridgeError::Replay(err));
            }
        };
        // SAFETY: `alloc` satisfies `image`'s memory type, size, and alignment.
        if let Err(r) = unsafe { raw.bind_image_memory(image, alloc.memory(), alloc.offset()) } {
            // SAFETY: Clean up `image` before `alloc` drops.
            unsafe { raw.destroy_image(image, None) };
            return Err(BridgeError::InvalidArgument(format!(
                "fallback vkBindImageMemory: {r:?}"
            )));
        }
        let clear_view = if clear_via_rendering {
            let vci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: `image` is bound with `COLOR_ATTACHMENT` usage.
            unsafe { raw.create_image_view(&vci, None) }.unwrap_or(vk::ImageView::null())
        } else {
            vk::ImageView::null()
        };
        self.images.push(FallbackImage {
            image,
            _alloc: alloc,
            format,
            samples,
            final_layout,
            clear_via_rendering,
            clear_view,
        });
        Ok(image)
    }

    fn create_view(
        &mut self,
        image: vk::Image,
        view_type: vk::ImageViewType,
        format: vk::Format,
    ) -> Result<vk::ImageView, BridgeError> {
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is a live bound 1×1 color image owned by `self`.
        let view = unsafe {
            self.device
                .raw()
                .create_image_view(&vci, None)
                .map_err(|r| {
                    BridgeError::InvalidArgument(format!("fallback vkCreateImageView: {r:?}"))
                })?
        };
        self.views.push(view);
        Ok(view)
    }

    fn initialize_images_on_gpu(&self) -> Result<(), BridgeError> {
        if self.images.is_empty() {
            return Ok(());
        }
        let raw = self.device.raw();
        let direct_q = &self.device.queues().direct;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(direct_q.family_index);
        // SAFETY: `direct_q.family_index` is valid for `self.device`.
        let pool = unsafe {
            raw.create_command_pool(&pool_ci, None)
                .map_err(|r| BridgeError::InvalidArgument(format!("fallback pool: {r:?}")))?
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was just created above.
        let cmd = match unsafe { raw.allocate_command_buffers(&alloc_ci) } {
            Ok(v) => v[0],
            Err(r) => {
                // SAFETY: Clean up `pool` before returning.
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(BridgeError::InvalidArgument(format!("fallback cmd: {r:?}")));
            }
        };
        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: `self.device` is valid.
        let fence = match unsafe { raw.create_fence(&fence_ci, None) } {
            Ok(f) => f,
            Err(r) => {
                // SAFETY: Clean up `pool` before returning.
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(BridgeError::InvalidArgument(format!("fallback fence: {r:?}")));
            }
        };

        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let subrange = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let record_res = (|| -> Result<(), vk::Result> {
            // SAFETY: `cmd` is freshly allocated on `direct_q.family_index`.
            unsafe { raw.begin_command_buffer(cmd, &begin_ci)? };
            for img in &self.images {
                if img.samples == vk::SampleCountFlags::TYPE_1 {
                    let pre = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(img.image)
                        .subresource_range(subrange)];
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&pre);
                    // SAFETY: `cmd` is recording outside a render pass; `img.image` is 1x sampled.
                    unsafe {
                        raw.cmd_pipeline_barrier2(cmd, &dep);
                        let clear_val = match img.format {
                            vk::Format::R32_UINT | vk::Format::R64_UINT => {
                                vk::ClearColorValue { uint32: [0; 4] }
                            }
                            vk::Format::R32_SINT => vk::ClearColorValue { int32: [0; 4] },
                            _ => vk::ClearColorValue { float32: [0.0; 4] },
                        };
                        raw.cmd_clear_color_image(
                            cmd,
                            img.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_val,
                            &[subrange],
                        );
                    }
                    let post = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_SAMPLED_READ
                                | vk::AccessFlags2::SHADER_STORAGE_READ
                                | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        )
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(img.final_layout)
                        .image(img.image)
                        .subresource_range(subrange)];
                    let dep2 = vk::DependencyInfo::default().image_memory_barriers(&post);
                    // SAFETY: Transitioning cleared image into its target shader layout.
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep2) };
                } else if img.clear_via_rendering && img.clear_view != vk::ImageView::null() {
                    let pre = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .image(img.image)
                        .subresource_range(subrange)];
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&pre);
                    let clear_val = vk::ClearValue {
                        color: match img.format {
                            vk::Format::R32_UINT => vk::ClearColorValue { uint32: [0; 4] },
                            vk::Format::R32_SINT => vk::ClearColorValue { int32: [0; 4] },
                            _ => vk::ClearColorValue { float32: [0.0; 4] },
                        },
                    };
                    let color_att = [vk::RenderingAttachmentInfo::default()
                        .image_view(img.clear_view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(clear_val)];
                    let ri = vk::RenderingInfo::default()
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: 1,
                                height: 1,
                            },
                        })
                        .layer_count(1)
                        .color_attachments(&color_att);
                    let post = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(img.final_layout)
                        .image(img.image)
                        .subresource_range(subrange)];
                    let dep2 = vk::DependencyInfo::default().image_memory_barriers(&post);
                    // SAFETY: Dynamic rendering is Vulkan 1.3 core and `img.clear_view` is 1×1.
                    unsafe {
                        raw.cmd_pipeline_barrier2(cmd, &dep);
                        raw.cmd_begin_rendering(cmd, &ri);
                        raw.cmd_end_rendering(cmd);
                        raw.cmd_pipeline_barrier2(cmd, &dep2);
                    }
                } else {
                    let barrier = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(img.final_layout)
                        .image(img.image)
                        .subresource_range(subrange)];
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
                    // SAFETY: `cmd` is recording outside any render pass.
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
                }
            }
            // SAFETY: All dynamic rendering passes are closed.
            unsafe { raw.end_command_buffer(cmd) }
        })();

        let submit_res = record_res.and_then(|()| {
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
            direct_q.with_exec_lock(|vk_q| {
                // SAFETY: `cmd` is executable on `direct_q` and `fence` is unsignaled.
                unsafe { raw.queue_submit2(vk_q, &submit, fence) }
            })
        });
        if submit_res.is_ok() {
            // SAFETY: `fence` was just submitted on `direct_q`.
            let _ = unsafe { raw.wait_for_fences(&[fence], true, u64::MAX) };
        }
        // SAFETY: Fence wait completed (or submit failed before execution); clean up temporaries.
        unsafe {
            raw.destroy_fence(fence, None);
            raw.destroy_command_pool(pool, None);
        }
        submit_res.map_err(|r| BridgeError::InvalidArgument(format!("fallback init submit: {r:?}")))
    }

    /// Destroys all fallback `VkSampler`, `VkImageView`, and `VkImage` handles cleanly.
    pub(crate) fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        let raw = self.device.raw();
        // SAFETY: Caller has waited for GPU idle before tearing down descriptor fallbacks.
        unsafe {
            if let Some(s) = self.sampler.take() {
                raw.destroy_sampler(s, None);
            }
            for v in self.views.drain(..) {
                if v != vk::ImageView::null() {
                    raw.destroy_image_view(v, None);
                }
            }
            for img in self.images.drain(..) {
                if img.clear_view != vk::ImageView::null() {
                    raw.destroy_image_view(img.clear_view, None);
                }
                if img.image != vk::Image::null() {
                    raw.destroy_image(img.image, None);
                }
            }
        }
    }
}

impl Drop for BindlessFallbacks {
    fn drop(&mut self) {
        self.destroy();
    }
}
