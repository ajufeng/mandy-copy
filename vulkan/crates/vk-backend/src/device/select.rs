//! Physical device selection, ranking, and BLAKE3 pipeline-cache identity hashing.

use std::ffi::{CStr, c_char};

use ash::vk;

use crate::caps::vk_ext::{KHR_MAINTENANCE7_NAME, KHR_PIPELINE_BINARY_NAME};
use crate::caps::{DeviceCapabilities, DeviceTier};
use crate::device::DeviceSelection;
use crate::error::BackendError;
use crate::quirks::DriverQuirks;

/// Collects the deduplicated list of optional device extensions enabled for `caps`.
pub(crate) fn collect_device_extensions(
    caps: &DeviceCapabilities,
    enable_swapchain: bool,
    enable_mesh_ext: bool,
    enable_device_fault: bool,
    enable_ext_maintenance5_for_binary: bool,
    enable_ext_host_image_copy: bool,
) -> (Vec<*const c_char>, Vec<String>) {
    let mut ptrs: Vec<*const c_char> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut push = |cstr: &'static CStr| {
        if let Ok(s) = cstr.to_str()
            && !names.iter().any(|existing| existing == s)
        {
            ptrs.push(cstr.as_ptr());
            names.push(s.to_owned());
        }
    };
    if enable_swapchain {
        push(ash::khr::swapchain::NAME);
    }
    if enable_mesh_ext {
        push(ash::ext::mesh_shader::NAME);
    }
    if caps.image_view_min_lod {
        push(vk::EXT_IMAGE_VIEW_MIN_LOD_NAME);
    }
    if caps.shader_image_atomic_int64 {
        push(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
    }
    if caps.barycentric {
        push(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
    }
    if enable_device_fault {
        push(vk::EXT_DEVICE_FAULT_NAME);
    }
    if caps.memory_budget {
        push(vk::EXT_MEMORY_BUDGET_NAME);
    }
    if caps.ext_external_memory_host {
        push(vk::EXT_EXTERNAL_MEMORY_HOST_NAME);
    }
    if caps.null_descriptor {
        push(vk::EXT_ROBUSTNESS2_NAME);
    }
    if caps.conditional_rendering {
        push(vk::EXT_CONDITIONAL_RENDERING_NAME);
    }
    if caps.dynamic_rendering_unused_attachments {
        push(vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME);
    }
    if caps.graphics_pipeline_library {
        push(vk::KHR_PIPELINE_LIBRARY_NAME);
        push(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);
    }
    if caps.vertex_input_dynamic_state {
        push(vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME);
    }
    if caps.shader_object {
        push(vk::EXT_SHADER_OBJECT_NAME);
    }
    if enable_ext_maintenance5_for_binary || (caps.maintenance5 && !caps.maintenance5_via_vulkan14)
    {
        push(vk::KHR_MAINTENANCE5_NAME);
    }
    if caps.pipeline_binary {
        push(KHR_PIPELINE_BINARY_NAME);
    }
    if caps.custom_border_color {
        push(vk::EXT_CUSTOM_BORDER_COLOR_NAME);
    }
    if caps.vertex_attribute_divisor && !caps.vertex_attribute_divisor_via_vulkan14 {
        if caps.vertex_attribute_divisor_khr {
            push(vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        } else {
            push(vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        }
    }
    if caps.fragment_shader_pixel_interlock {
        push(vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
    }
    if caps.conservative_rasterization {
        push(vk::EXT_CONSERVATIVE_RASTERIZATION_NAME);
    }
    if caps.image_sliced_view_of_3d {
        push(vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME);
    }
    if caps.memory_priority {
        push(vk::EXT_MEMORY_PRIORITY_NAME);
    }
    if caps.pageable_device_local_memory {
        push(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME);
    }
    if caps.eds3_depth_clip_enable {
        push(vk::EXT_DEPTH_CLIP_ENABLE_NAME);
    }
    if caps.extended_dynamic_state3 {
        push(ash::ext::extended_dynamic_state3::NAME);
    }
    if enable_ext_host_image_copy {
        push(ash::ext::host_image_copy::NAME);
    }
    if caps.maintenance7 {
        push(KHR_MAINTENANCE7_NAME);
    }
    (ptrs, names)
}

/// Pure BLAKE3-256 pipeline/shader cache identity digest helper used by
/// [`crate::device::VulkanDevice::cache_identity_hash`].
pub fn compute_cache_identity_hash(
    caps: &DeviceCapabilities,
    quirks: DriverQuirks,
    enabled_extensions: &[String],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"leonida-vk-cache-identity-v1\0");
    h.update(&caps.identity.vendor_id.to_le_bytes());
    h.update(&caps.identity.device_id.to_le_bytes());
    h.update(&caps.identity.driver_id.as_raw().to_le_bytes());
    h.update(&caps.identity.driver_version.to_le_bytes());
    h.update(&caps.identity.pipeline_cache_uuid);
    h.update(&[u8::from(caps.device_fault)]);
    h.update(&caps.subgroup_size.to_le_bytes());
    h.update(&[u8::from(caps.denorm_flush_to_zero_f32)]);
    h.update(&caps.max_push_constants_size.to_le_bytes());
    h.update(&[u8::from(caps.mesh_shader)]);
    h.update(&[u8::from(caps.barycentric)]);
    h.update(&[u8::from(caps.graphics_pipeline_library_fast_linking)]);
    h.update(&[u8::from(caps.pipeline_binary)]);
    h.update(&caps.feature_extension_mask().to_le_bytes());
    h.update(&quirks.to_bitmask().to_le_bytes());

    let mut sorted_exts: Vec<&str> = enabled_extensions.iter().map(String::as_str).collect();
    sorted_exts.sort_unstable();
    h.update(&(sorted_exts.len() as u32).to_le_bytes());
    for ext in sorted_exts {
        h.update(&(ext.len() as u32).to_le_bytes());
        h.update(ext.as_bytes());
    }

    *h.finalize().as_bytes()
}

pub(super) fn select_physical_device(
    candidates: Vec<(usize, vk::PhysicalDevice, DeviceCapabilities)>,
    selection: &DeviceSelection,
    allow_bring_up_tier: bool,
) -> Result<(vk::PhysicalDevice, DeviceCapabilities), BackendError> {
    let eligible = |caps: &DeviceCapabilities| match caps.tier {
        DeviceTier::PlayableHardware => true,
        DeviceTier::HeadlessBringUp => allow_bring_up_tier,
        DeviceTier::Unsupported => false,
    };

    let filtered: Vec<_> = match selection {
        DeviceSelection::Auto => candidates
            .into_iter()
            .filter(|(_, _, c)| eligible(c))
            .collect(),
        DeviceSelection::Index(wanted) => candidates
            .into_iter()
            .filter(|(idx, _, c)| *idx == *wanted && eligible(c))
            .collect(),
        DeviceSelection::PciId {
            vendor_id,
            device_id,
        } => candidates
            .into_iter()
            .filter(|(_, _, c)| {
                c.identity.vendor_id == *vendor_id
                    && c.identity.device_id == *device_id
                    && eligible(c)
            })
            .collect(),
        DeviceSelection::NameSubstring(needle) => {
            let low = needle.to_ascii_lowercase();
            candidates
                .into_iter()
                .filter(|(_, _, c)| {
                    c.identity.device_name.to_ascii_lowercase().contains(&low) && eligible(c)
                })
                .collect()
        }
    };

    let best = filtered
        .into_iter()
        .max_by_key(|(_, _, c)| device_rank(c))
        .ok_or_else(|| {
            BackendError::NoSuitableDevice(format!(
                "no Vulkan 1.3+ adapter matched selection {selection:?} (allow_bring_up_tier={allow_bring_up_tier})"
            ))
        })?;

    Ok((best.1, best.2))
}

fn device_rank(caps: &DeviceCapabilities) -> (u8, u8, u64) {
    let tier_rank = match caps.tier {
        DeviceTier::PlayableHardware => 2,
        DeviceTier::HeadlessBringUp => 1,
        DeviceTier::Unsupported => 0,
    };
    let type_rank = match caps.identity.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 1,
        _ => 0,
    };
    (tier_rank, type_rank, caps.total_device_local_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{DeviceConfig, ENV_DEVICE_FAULT};

    #[test]
    fn device_selection_parsing() {
        assert_eq!(DeviceSelection::parse("auto"), DeviceSelection::Auto);
        assert_eq!(DeviceSelection::parse("2"), DeviceSelection::Index(2));
        assert_eq!(
            DeviceSelection::parse("1234:5678!"),
            DeviceSelection::PciId {
                vendor_id: 0x1234,
                device_id: 0x5678,
            }
        );
        assert_eq!(
            DeviceSelection::parse("llvmpipe"),
            DeviceSelection::NameSubstring("llvmpipe".into())
        );
    }

    #[test]
    fn device_config_default_disables_device_fault_when_env_unset() {
        if std::env::var_os(ENV_DEVICE_FAULT).is_none() {
            assert!(!DeviceConfig::default().enable_device_fault);
        }
    }
}
