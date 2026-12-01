//! Shared test harness for live Vulkan 1.3/1.4 VVL + SyncVal tests in `vk-replay`.
//!
//! ALWAYS pins to Raphael iGPU (`1002:164e!`) via `DeviceSelection::PciId` when available
//! (NEVER touching RX 7900 XTX `1002:744c`).

#![allow(dead_code)]

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{
    BindlessConfig, DeviceConfig, DeviceSelection, InstanceConfig, PipelineLayoutMode,
    QueueRole, QuirkOverrides, SurfaceMode, UnifiedPipelineLayout, ValidationMode, VulkanDevice,
    VulkanInstance,
};
use vk_memory::select_memory_type;
use vk_pipelines::{
    SampleMaskSource, VertexInputDesc, dynamic_states_for_caps, patch_fragment_sample_mask,
};
use vk_replay::{
    OwnedBdaBuffer, ReplayBufferBinding, ReplayImageBinding, ReplayImageView, ReplayPipelineEntry,
};
use vk_scheduler::{QueueScheduler, SchedulerConfig, SubmitWork};

/// Fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers).
#[rustfmt::skip]
pub const TEST_FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047,
    0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000016, 0x00000001, 0x0000000b, 0x00000001,
    0x00050048, 0x00000016, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a,
    0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006, 0x0000000d, 0xbf800000, 0x0005002c, 0x00000007,
    0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012, 0x0000000e, 0x00000010, 0x00000011, 0x00040017,
    0x00000013, 0x00000006, 0x00000004, 0x0004002b, 0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e,
    0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003, 0x00000016, 0x0004003b, 0x00000017, 0x00000018,
    0x00000003, 0x00040015, 0x00000019, 0x00000020, 0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e, 0x00000003, 0x00040020, 0x00000020, 0x00000007,
    0x00000007, 0x0004002b, 0x00000006, 0x00000023, 0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003,
    0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000007,
    0x0003003e, 0x0000000c, 0x00000012, 0x0004003d, 0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022, 0x00000021, 0x00050051, 0x00000006, 0x00000025,
    0x00000022, 0x00000000, 0x00050051, 0x00000006, 0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e, 0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

/// Vertex-buffer vec4 pass-through vertex shader (location 0 -> gl_Position, SPIR-V 1.5).
#[rustfmt::skip]
pub const TEST_VB_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000015, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000011, 0x00030047,
    0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001,
    0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000011,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
    0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b,
    0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000,
    0x00040020, 0x00000010, 0x00000001, 0x00000007, 0x0004003b, 0x00000010, 0x00000011, 0x00000001, 0x00040020, 0x00000013, 0x00000003, 0x00000007,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x00000012, 0x00000011, 0x00050041,
    0x00000013, 0x00000014, 0x0000000d, 0x0000000f, 0x0003003e, 0x00000014, 0x00000012, 0x000100fd, 0x00010038,
];

/// Push-constant `vec4 color` fragment shader (offset 0..16, SPIR-V 1.5, patchable for OMSetSampleMaskX).
#[rustfmt::skip]
pub const TEST_COLOR_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a, 0x00000000,
    0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0003001e, 0x0000000a,
    0x00000007, 0x00040020, 0x0000000b, 0x00000009, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009, 0x00000007, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011,
    0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
];

pub struct LiveTestEnv {
    pub instance: Arc<VulkanInstance>,
    pub device: Arc<VulkanDevice>,
    pub scheduler: QueueScheduler,
}

impl LiveTestEnv {
    pub fn try_create() -> Option<Self> {
        let inst_cfg = InstanceConfig {
            app_name: "vk-replay-vvl-test".to_owned(),
            api_version: vk::make_api_version(0, 1, 4, 0),
            surface_mode: SurfaceMode::Headless,
            validation: ValidationMode::Enabled,
            synchronization_validation: true,
            request_swapchain_colorspace: false,
        };
        let instance = match VulkanInstance::new(&inst_cfg) {
            Ok(i) => Arc::new(i),
            Err(err) => {
                eprintln!("SKIP: VulkanInstance::new unavailable: {err}");
                return None;
            }
        };
        let devs = match instance.enumerate_physical_devices() {
            Ok(d) if !d.is_empty() => d,
            _ => {
                eprintln!("SKIP: no Vulkan physical devices available");
                return None;
            }
        };
        let _ = devs;

        // Explicitly pin Raphael iGPU (1002:164e) if present; never select RX 7900 XTX (1002:744c).
        let dev_cfg = DeviceConfig {
            selection: DeviceSelection::PciId {
                vendor_id: 0x1002,
                device_id: 0x164e,
            },
            allow_bring_up_tier: true,
            quirk_overrides: QuirkOverrides::default(),
            ..DeviceConfig::default()
        };
        let device = match VulkanDevice::new(Arc::clone(&instance), &dev_cfg) {
            Ok(d) => Arc::new(d),
            Err(_) => {
                // Fall back to Auto only if it is NOT 1002:744c.
                let fallback_cfg = DeviceConfig {
                    selection: DeviceSelection::Auto,
                    allow_bring_up_tier: true,
                    ..DeviceConfig::default()
                };
                match VulkanDevice::new(Arc::clone(&instance), &fallback_cfg) {
                    Ok(d) if !(d.caps().identity.vendor_id == 0x1002 && d.caps().identity.device_id == 0x744c) => {
                        Arc::new(d)
                    }
                    _ => {
                        eprintln!("SKIP: no non-7900XTX Vulkan 1.3+ adapter available");
                        return None;
                    }
                }
            }
        };

        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("QueueScheduler::spawn must succeed");
        Some(Self {
            instance,
            device,
            scheduler,
        })
    }

    pub fn assert_zero_vvl_errors(&self, context: &str) {
        let count = self.instance.validation_error_count();
        assert_eq!(
            count,
            0,
            "expected 0 VVL/SyncVal errors during {context}, got {count}: {:?}",
            self.instance.validation_errors()
        );
    }

    pub fn submit_and_wait(&self, cmd: vk::CommandBuffer) {
        let handle = self.scheduler.handle();
        let work = SubmitWork::from_command_buffer(cmd);
        // SAFETY: `cmd` is closed and valid until `wait_ticket` completes.
        let receipt = unsafe { handle.submit(QueueRole::Direct, work) }.expect("submit");
        let outcome = receipt.wait().expect("dispatch outcome");
        handle
            .wait_ticket(outcome.ticket, Duration::from_secs(10))
            .expect("wait_ticket");
    }
}

pub struct TestCmdBuffer {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
}

impl TestCmdBuffer {
    pub fn begin(device: Arc<VulkanDevice>) -> Self {
        let raw = device.raw();
        let family = device.queues().by_role(QueueRole::Direct).family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: Valid direct queue family on `device`.
        let pool = unsafe { raw.create_command_pool(&pool_ci, None) }.expect("create_command_pool");
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` is live.
        let cmd = unsafe { raw.allocate_command_buffers(&alloc_ci) }.expect("alloc_cb")[0];
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is freshly allocated.
        unsafe { raw.begin_command_buffer(cmd, &begin_ci) }.expect("begin_cb");
        Self { device, pool, cmd }
    }

    pub fn end(&self) {
        // SAFETY: `self.cmd` is recording.
        unsafe { self.device.raw().end_command_buffer(self.cmd) }.expect("end_cb");
    }
}

impl Drop for TestCmdBuffer {
    fn drop(&mut self) {
        // SAFETY: Command buffer is no longer in-flight when dropped after `wait_ticket`.
        unsafe { self.device.raw().destroy_command_pool(self.pool, None) };
    }
}

pub struct TestImage {
    device: Arc<VulkanDevice>,
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub dxgi_format: u32,
    pub aspects: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub samples: vk::SampleCountFlags,
}

impl TestImage {
    pub fn new_color(
        device: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        mip_levels: u32,
        samples: vk::SampleCountFlags,
    ) -> Self {
        let raw = device.raw();
        let format = vk::Format::R8G8B8A8_UNORM;
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid 2D RGBA8 image create info.
        let image = unsafe { raw.create_image(&img_ci, None) }.expect("create_image");
        // SAFETY: `image` is live.
        let reqs = unsafe { raw.get_image_memory_requirements(image) };
        let mt = select_memory_type(
            device.vulkan_memory_facts(),
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            reqs.size,
        )
        .expect("device local image memory type");
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mt);
        // SAFETY: `mt` satisfies image requirements.
        let memory = unsafe { raw.allocate_memory(&alloc, None) }.expect("alloc image mem");
        // SAFETY: Offset 0 is aligned.
        unsafe { raw.bind_image_memory(image, memory, 0) }.expect("bind image mem");

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        // SAFETY: `image` is bound to `memory`.
        let view = unsafe { raw.create_image_view(&view_ci, None) }.expect("create_image_view");
        Self {
            device,
            image,
            memory,
            view,
            format,
            dxgi_format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            aspects: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mip_levels,
            samples,
        }
    }

    pub fn new_depth_stencil(device: Arc<VulkanDevice>, width: u32, height: u32) -> Self {
        let raw = device.raw();
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid 2D D32S8 image create info.
        let image = unsafe { raw.create_image(&img_ci, None) }.expect("create_ds_image");
        // SAFETY: `image` is live.
        let reqs = unsafe { raw.get_image_memory_requirements(image) };
        let mt = select_memory_type(
            device.vulkan_memory_facts(),
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            reqs.size,
        )
        .expect("device local ds image memory type");
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mt);
        // SAFETY: `mt` satisfies image requirements.
        let memory = unsafe { raw.allocate_memory(&alloc, None) }.expect("alloc ds mem");
        // SAFETY: Offset 0 is aligned.
        unsafe { raw.bind_image_memory(image, memory, 0) }.expect("bind ds mem");

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspects)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        // SAFETY: `image` is bound to `memory`.
        let view = unsafe { raw.create_image_view(&view_ci, None) }.expect("create_ds_view");
        Self {
            device,
            image,
            memory,
            view,
            format,
            dxgi_format: 20, // DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            aspects,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mip_levels: 1,
            samples: vk::SampleCountFlags::TYPE_1,
        }
    }

    pub fn binding(&self) -> ReplayImageBinding {
        ReplayImageBinding {
            image: self.image,
            format: self.format,
            dxgi_format: self.dxgi_format,
            aspects: self.aspects,
            extent: self.extent,
            mip_levels: self.mip_levels,
            array_layers: 1,
            samples: self.samples,
            is_volume: false,
            simultaneous_access: false,
            sampled_in_general: false,
            presentable: false,
        }
    }

    pub fn view_binding(&self, resource: vk_cmd_ir::ResourceId) -> ReplayImageView {
        ReplayImageView {
            resource,
            view: self.view,
            image: self.image,
            format: self.format,
            aspects: self.aspects,
            extent: vk::Extent2D {
                width: self.extent.width,
                height: self.extent.height,
            },
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        }
    }
}

impl Drop for TestImage {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Image/view/memory belong to `self.device` and are idle on drop.
        unsafe {
            raw.destroy_image_view(self.view, None);
            raw.destroy_image(self.image, None);
            raw.free_memory(self.memory, None);
        }
    }
}

pub fn make_host_bda_buffer(
    device: Arc<VulkanDevice>,
    size: u64,
    guest_va: u64,
) -> (OwnedBdaBuffer, ReplayBufferBinding) {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER;
    let buf = OwnedBdaBuffer::new(
        device,
        size,
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        true,
    )
    .expect("OwnedBdaBuffer::new");
    let binding = ReplayBufferBinding {
        buffer: buf.raw(),
        offset: 0,
        size: buf.size(),
        device_address: buf.device_address(),
        guest_va: vk_cmd_ir::GpuVa(guest_va),
    };
    (buf, binding)
}

pub struct TestGraphicsBundle {
    device: Arc<VulkanDevice>,
    pub unified_layout: UnifiedPipelineLayout,
    pub base: vk::Pipeline,
    pub masked: vk::Pipeline,
    pub dynamic_vertex_stride: bool,
}

impl TestGraphicsBundle {
    pub fn build(
        device: Arc<VulkanDevice>,
        mode: PipelineLayoutMode,
        vs_spirv: &[u32],
        vertex_input: VertexInputDesc,
    ) -> Self {
        Self::build_with_options(device, mode, vs_spirv, vertex_input, false, false, false)
    }

    pub fn build_with_options(
        device: Arc<VulkanDevice>,
        mode: PipelineLayoutMode,
        vs_spirv: &[u32],
        vertex_input: VertexInputDesc,
        dynamic_vertex_stride: bool,
        attachmentless: bool,
        with_depth_stencil: bool,
    ) -> Self {
        let bindless = BindlessConfig::from_capabilities(device.caps());
        let unified_layout =
            UnifiedPipelineLayout::new(Arc::clone(&device), bindless, mode).expect("layout");
        let masked_source = SampleMaskSource::from_layout_tier(unified_layout.tier());
        let patched_fs =
            patch_fragment_sample_mask(TEST_COLOR_FS_SPIRV, masked_source).expect("patch mask");

        let base = Self::build_one(
            &device,
            unified_layout.pipeline_layout(),
            vs_spirv,
            TEST_COLOR_FS_SPIRV,
            &vertex_input,
            dynamic_vertex_stride,
            attachmentless,
            with_depth_stencil,
        );
        let masked = Self::build_one(
            &device,
            unified_layout.pipeline_layout(),
            vs_spirv,
            &patched_fs,
            &vertex_input,
            dynamic_vertex_stride,
            attachmentless,
            with_depth_stencil,
        );

        Self {
            device,
            unified_layout,
            base,
            masked,
            dynamic_vertex_stride,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_one(
        device: &VulkanDevice,
        layout: vk::PipelineLayout,
        vs_spirv: &[u32],
        fs_spirv: &[u32],
        vertex_input: &VertexInputDesc,
        dynamic_vertex_stride: bool,
        attachmentless: bool,
        with_depth_stencil: bool,
    ) -> vk::Pipeline {
        let raw = device.raw();
        let vs_ci = vk::ShaderModuleCreateInfo::default().code(vs_spirv);
        let fs_ci = vk::ShaderModuleCreateInfo::default().code(fs_spirv);
        // SAFETY: Validated SPIR-V 1.5 modules.
        let vs_mod = unsafe { raw.create_shader_module(&vs_ci, None) }.expect("vs module");
        // SAFETY: Validated SPIR-V 1.5 modules.
        let fs_mod = unsafe { raw.create_shader_module(&fs_ci, None) }.expect("fs module");

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_mod)
                .name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_input.bindings)
            .vertex_attribute_descriptions(&vertex_input.attributes);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = if device.caps().extended_dynamic_state {
            vk::PipelineViewportStateCreateInfo::default()
        } else {
            vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1)
        };
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = if attachmentless {
            vk::PipelineColorBlendStateCreateInfo::default()
        } else {
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att)
        };
        let dyn_states_all = dynamic_states_for_caps(device.caps(), false, false);
        let mut dyn_states: Vec<vk::DynamicState> = dyn_states_all
            .into_iter()
            .filter(|s| {
                matches!(
                    *s,
                    vk::DynamicState::VIEWPORT
                        | vk::DynamicState::SCISSOR
                        | vk::DynamicState::VIEWPORT_WITH_COUNT
                        | vk::DynamicState::SCISSOR_WITH_COUNT
                        | vk::DynamicState::PRIMITIVE_TOPOLOGY
                        | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                        | vk::DynamicState::BLEND_CONSTANTS
                        | vk::DynamicState::STENCIL_REFERENCE
                        | vk::DynamicState::DEPTH_BOUNDS
                )
            })
            .collect();
        if dynamic_vertex_stride && device.caps().extended_dynamic_state {
            dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let color_fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering = if attachmentless {
            vk::PipelineRenderingCreateInfo::default()
        } else if with_depth_stencil {
            vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_fmts)
                .depth_attachment_format(vk::Format::D32_SFLOAT_S8_UINT)
                .stencil_attachment_format(vk::Format::D32_SFLOAT_S8_UINT)
        } else {
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts)
        };
        let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_ci)
            .layout(layout)
            .push_next(&mut rendering)];

        // SAFETY: All pipeline create info structs and shader modules are valid.
        let pipe = unsafe { raw.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) }
            .expect("create_graphics_pipelines")[0];
        // SAFETY: Shader modules are no longer needed after pipeline creation.
        unsafe {
            raw.destroy_shader_module(vs_mod, None);
            raw.destroy_shader_module(fs_mod, None);
        }
        pipe
    }

    pub fn entry(&self) -> ReplayPipelineEntry {
        ReplayPipelineEntry {
            base: self.base,
            masked_twin: Some(self.masked),
            rect_list_gs: None,
            sample_mask_failed: false,
            is_mesh: false,
            dynamic_vertex_stride: self.dynamic_vertex_stride,
            primitive_restart_enable: false,
            inline_vb_table: false,
            vertex_binding_mask: 0,
            code_base: 0,
            layout: self.unified_layout.pipeline_layout(),
            push_constant_stages: self.unified_layout.push_constant_stages(),
            push_constant_bytes: self.unified_layout.push_constant_bytes(),
        }
    }
}

impl Drop for TestGraphicsBundle {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Both pipelines belong to `self.device` and are idle on drop.
        unsafe {
            raw.destroy_pipeline(self.base, None);
            raw.destroy_pipeline(self.masked, None);
        }
    }
}
