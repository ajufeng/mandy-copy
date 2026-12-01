//! Clean Vulkan 1.3.289+ (`VK_KHR_maintenance7/8/10`, `VK_KHR_shader_fma`,
//! `VK_KHR_surface_maintenance1`, `VK_KHR_swapchain_maintenance1`) and Vulkan 1.4
//! (`VkPhysicalDeviceVulkan14Features`) `#[repr(C)]` FFI structures not yet present in
//! `ash 0.38.0+1.3.281`.
//!
//! Layouts and `sType` values match Khronos `vulkan_core.h` (Vulkan 1.4.363) byte-for-byte.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;

use ash::vk;

/// Extension name string for `VK_KHR_maintenance7`.
pub const KHR_MAINTENANCE7_NAME: &CStr = c"VK_KHR_maintenance7";
/// Extension name string for `VK_KHR_maintenance8`.
pub const KHR_MAINTENANCE8_NAME: &CStr = c"VK_KHR_maintenance8";
/// Extension name string for `VK_KHR_maintenance10`.
pub const KHR_MAINTENANCE10_NAME: &CStr = c"VK_KHR_maintenance10";
/// Extension name string for `VK_KHR_shader_fma`.
pub const KHR_SHADER_FMA_NAME: &CStr = c"VK_KHR_shader_fma";
/// Extension name string for `VK_KHR_pipeline_binary`.
pub const KHR_PIPELINE_BINARY_NAME: &CStr = c"VK_KHR_pipeline_binary";
/// Extension name string for `VK_KHR_surface_maintenance1`.
pub const KHR_SURFACE_MAINTENANCE1_NAME: &CStr = c"VK_KHR_surface_maintenance1";
/// Extension name string for `VK_KHR_swapchain_maintenance1`.
pub const KHR_SWAPCHAIN_MAINTENANCE1_NAME: &CStr = c"VK_KHR_swapchain_maintenance1";

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR`.
const STYPE_MAINTENANCE7_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_562_000);
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR`.
const STYPE_MAINTENANCE7_PROPERTIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_562_001);
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR`.
const STYPE_MAINTENANCE8_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_574_000);
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR`.
const STYPE_SHADER_FMA_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_579_000);
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR`.
const STYPE_MAINTENANCE10_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_630_000);
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR`.
const STYPE_PIPELINE_BINARY_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_000);
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES`.
const STYPE_VULKAN_1_4_FEATURES: vk::StructureType = vk::StructureType::from_raw(55);

/// `VkPhysicalDeviceMaintenance7FeaturesKHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceMaintenance7FeaturesKHR<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub maintenance7: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceMaintenance7FeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE7_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance7: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

impl PhysicalDeviceMaintenance7FeaturesKHR<'_> {
    #[inline]
    pub fn maintenance7(mut self, value: bool) -> Self {
        self.maintenance7 = if value { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDeviceMaintenance7FeaturesKHR<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_MAINTENANCE7_FEATURES_KHR;
}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance7FeaturesKHR` extending `Features2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance7FeaturesKHR<'_> {}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance7FeaturesKHR` extending `DeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance7FeaturesKHR<'_> {}

/// `VkPhysicalDeviceMaintenance7PropertiesKHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceMaintenance7PropertiesKHR<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub robust_fragment_shading_rate_attachment_access: vk::Bool32,
    pub separate_depth_stencil_attachment_access: vk::Bool32,
    pub max_descriptor_set_total_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_total_storage_buffers_dynamic: u32,
    pub max_descriptor_set_total_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_total_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_total_storage_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_total_buffers_dynamic: u32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceMaintenance7PropertiesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE7_PROPERTIES_KHR,
            p_next: std::ptr::null_mut(),
            robust_fragment_shading_rate_attachment_access: vk::FALSE,
            separate_depth_stencil_attachment_access: vk::FALSE,
            max_descriptor_set_total_uniform_buffers_dynamic: 0,
            max_descriptor_set_total_storage_buffers_dynamic: 0,
            max_descriptor_set_total_buffers_dynamic: 0,
            max_descriptor_set_update_after_bind_total_uniform_buffers_dynamic: 0,
            max_descriptor_set_update_after_bind_total_storage_buffers_dynamic: 0,
            max_descriptor_set_update_after_bind_total_buffers_dynamic: 0,
            _marker: PhantomData,
        }
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDeviceMaintenance7PropertiesKHR<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_MAINTENANCE7_PROPERTIES_KHR;
}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance7PropertiesKHR` extending `Properties2`.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for PhysicalDeviceMaintenance7PropertiesKHR<'_> {}

/// `VkPhysicalDeviceVulkan14Features` (Vulkan 1.4 core).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceVulkan14Features<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub global_priority_query: vk::Bool32,
    pub shader_subgroup_rotate: vk::Bool32,
    pub shader_subgroup_rotate_clustered: vk::Bool32,
    pub shader_float_controls2: vk::Bool32,
    pub shader_expect_assume: vk::Bool32,
    pub rectangular_lines: vk::Bool32,
    pub bresenham_lines: vk::Bool32,
    pub smooth_lines: vk::Bool32,
    pub stippled_rectangular_lines: vk::Bool32,
    pub stippled_bresenham_lines: vk::Bool32,
    pub stippled_smooth_lines: vk::Bool32,
    pub vertex_attribute_instance_rate_divisor: vk::Bool32,
    pub vertex_attribute_instance_rate_zero_divisor: vk::Bool32,
    pub index_type_uint8: vk::Bool32,
    pub dynamic_rendering_local_read: vk::Bool32,
    pub maintenance5: vk::Bool32,
    pub maintenance6: vk::Bool32,
    pub pipeline_protected_access: vk::Bool32,
    pub pipeline_robustness: vk::Bool32,
    pub host_image_copy: vk::Bool32,
    pub push_descriptor: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceVulkan14Features<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_VULKAN_1_4_FEATURES,
            p_next: std::ptr::null_mut(),
            global_priority_query: vk::FALSE,
            shader_subgroup_rotate: vk::FALSE,
            shader_subgroup_rotate_clustered: vk::FALSE,
            shader_float_controls2: vk::FALSE,
            shader_expect_assume: vk::FALSE,
            rectangular_lines: vk::FALSE,
            bresenham_lines: vk::FALSE,
            smooth_lines: vk::FALSE,
            stippled_rectangular_lines: vk::FALSE,
            stippled_bresenham_lines: vk::FALSE,
            stippled_smooth_lines: vk::FALSE,
            vertex_attribute_instance_rate_divisor: vk::FALSE,
            vertex_attribute_instance_rate_zero_divisor: vk::FALSE,
            index_type_uint8: vk::FALSE,
            dynamic_rendering_local_read: vk::FALSE,
            maintenance5: vk::FALSE,
            maintenance6: vk::FALSE,
            pipeline_protected_access: vk::FALSE,
            pipeline_robustness: vk::FALSE,
            host_image_copy: vk::FALSE,
            push_descriptor: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

impl PhysicalDeviceVulkan14Features<'_> {
    #[inline]
    pub fn host_image_copy(mut self, value: bool) -> Self {
        self.host_image_copy = if value { vk::TRUE } else { vk::FALSE };
        self
    }

    #[inline]
    pub fn maintenance5(mut self, value: bool) -> Self {
        self.maintenance5 = if value { vk::TRUE } else { vk::FALSE };
        self
    }

    #[inline]
    pub fn vertex_attribute_instance_rate_divisor(mut self, value: bool) -> Self {
        self.vertex_attribute_instance_rate_divisor = if value { vk::TRUE } else { vk::FALSE };
        self
    }

    #[inline]
    pub fn vertex_attribute_instance_rate_zero_divisor(mut self, value: bool) -> Self {
        self.vertex_attribute_instance_rate_zero_divisor = if value { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDeviceVulkan14Features<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_VULKAN_1_4_FEATURES;
}
// SAFETY: Khronos spec defines `VkPhysicalDeviceVulkan14Features` extending `Features2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceVulkan14Features<'_> {}
// SAFETY: Khronos spec defines `VkPhysicalDeviceVulkan14Features` extending `DeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceVulkan14Features<'_> {}

/// `VkPhysicalDevicePipelineBinaryFeaturesKHR` (`VK_KHR_pipeline_binary`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDevicePipelineBinaryFeaturesKHR<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline_binaries: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDevicePipelineBinaryFeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_PIPELINE_BINARY_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            pipeline_binaries: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

impl PhysicalDevicePipelineBinaryFeaturesKHR<'_> {
    #[inline]
    pub fn pipeline_binaries(mut self, value: bool) -> Self {
        self.pipeline_binaries = if value { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDevicePipelineBinaryFeaturesKHR<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_PIPELINE_BINARY_FEATURES_KHR;
}
// SAFETY: Khronos spec defines `VkPhysicalDevicePipelineBinaryFeaturesKHR` extending `Features2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDevicePipelineBinaryFeaturesKHR<'_> {}
// SAFETY: Khronos spec defines `VkPhysicalDevicePipelineBinaryFeaturesKHR` extending `DeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDevicePipelineBinaryFeaturesKHR<'_> {}

/// `VkPhysicalDeviceShaderFmaFeaturesKHR` (`VK_KHR_shader_fma`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceShaderFmaFeaturesKHR<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_fma_float16: vk::Bool32,
    pub shader_fma_float32: vk::Bool32,
    pub shader_fma_float64: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceShaderFmaFeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_SHADER_FMA_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            shader_fma_float16: vk::FALSE,
            shader_fma_float32: vk::FALSE,
            shader_fma_float64: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

impl PhysicalDeviceShaderFmaFeaturesKHR<'_> {
    #[inline]
    pub fn shader_fma_float32(mut self, value: bool) -> Self {
        self.shader_fma_float32 = if value { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDeviceShaderFmaFeaturesKHR<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_SHADER_FMA_FEATURES_KHR;
}
// SAFETY: Khronos spec defines `VkPhysicalDeviceShaderFmaFeaturesKHR` extending `Features2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceShaderFmaFeaturesKHR<'_> {}
// SAFETY: Khronos spec defines `VkPhysicalDeviceShaderFmaFeaturesKHR` extending `DeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceShaderFmaFeaturesKHR<'_> {}

/// `VkPhysicalDeviceMaintenance8FeaturesKHR` (`VK_KHR_maintenance8`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceMaintenance8FeaturesKHR<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub maintenance8: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceMaintenance8FeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE8_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

impl PhysicalDeviceMaintenance8FeaturesKHR<'_> {
    #[inline]
    pub fn maintenance8(mut self, value: bool) -> Self {
        self.maintenance8 = if value { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDeviceMaintenance8FeaturesKHR<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_MAINTENANCE8_FEATURES_KHR;
}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance8FeaturesKHR` extending `Features2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance8FeaturesKHR<'_> {}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance8FeaturesKHR` extending `DeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance8FeaturesKHR<'_> {}

/// `VkPhysicalDeviceMaintenance10FeaturesKHR` (`VK_KHR_maintenance10`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceMaintenance10FeaturesKHR<'a> {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub maintenance10: vk::Bool32,
    pub _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceMaintenance10FeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: STYPE_MAINTENANCE10_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            maintenance10: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

impl PhysicalDeviceMaintenance10FeaturesKHR<'_> {
    #[inline]
    pub fn maintenance10(mut self, value: bool) -> Self {
        self.maintenance10 = if value { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `#[repr(C)]` struct begins with `(s_type, p_next)` matching Khronos `vulkan_core.h`.
unsafe impl vk::TaggedStructure for PhysicalDeviceMaintenance10FeaturesKHR<'_> {
    const STRUCTURE_TYPE: vk::StructureType = STYPE_MAINTENANCE10_FEATURES_KHR;
}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance10FeaturesKHR` extending `Features2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance10FeaturesKHR<'_> {}
// SAFETY: Khronos spec defines `VkPhysicalDeviceMaintenance10FeaturesKHR` extending `DeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance10FeaturesKHR<'_> {}
