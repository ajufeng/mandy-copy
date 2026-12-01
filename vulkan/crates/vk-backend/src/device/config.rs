//! Physical-device selection policy, logical device configuration, and diagnostic report types.

use ash::vk;

use crate::caps::DEFAULT_TARGET_APERTURE_BYTES;
use crate::device::timestamps::CalibratedTimestampsDevice;
use crate::quirks::QuirkOverrides;

/// Environment variable overriding physical device selection:
/// accepts an integer index (`0`), PCI ID (`VVVV:DDDD`), or case-insensitive name substring.
pub const ENV_VK_DEVICE: &str = "LEONIDA_VK_DEVICE";

/// Environment variable opting into `VK_EXT_device_fault` (`1`/`true`/`on`, default `false`).
///
/// Kept default-OFF because enabling `VK_EXT_device_fault` can alter driver pipeline cache keys
/// (`docs/d3d12_vulkan.md:2815-2818`).
pub const ENV_DEVICE_FAULT: &str = "LEONIDA_DEVICE_FAULT";

fn env_flag_enabled(var: &str) -> bool {
    std::env::var(var)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Physical device selection rule.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DeviceSelection {
    /// Prefer highest tier (`PlayableHardware` > `HeadlessBringUp`) and
    /// `DISCRETE_GPU` > `INTEGRATED_GPU` > `VIRTUAL_GPU` > `CPU`.
    #[default]
    Auto,
    /// Select physical device by enumeration index.
    Index(usize),
    /// Select physical device matching `(vendor_id, device_id)`.
    PciId { vendor_id: u32, device_id: u32 },
    /// Select first physical device whose `deviceName` contains the substring (case-insensitive).
    NameSubstring(String),
}

impl DeviceSelection {
    /// Parses a selection string (index, `VVVV:DDDD` hex PCI ID, or device-name substring).
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Self::Auto;
        }
        if let Ok(idx) = trimmed.parse::<usize>() {
            return Self::Index(idx);
        }
        if let Some((v, d)) = trimmed.split_once(':') {
            let v_hex = v.trim_start_matches("0x").trim_start_matches("0X");
            let d_hex = d
                .trim_end_matches('!')
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            if let (Ok(vendor_id), Ok(device_id)) =
                (u32::from_str_radix(v_hex, 16), u32::from_str_radix(d_hex, 16))
            {
                return Self::PciId {
                    vendor_id,
                    device_id,
                };
            }
        }
        Self::NameSubstring(trimmed.to_owned())
    }

    /// Reads [`DeviceSelection`] from `LEONIDA_VK_DEVICE` (defaults to `Auto`).
    pub fn from_env() -> Self {
        std::env::var(ENV_VK_DEVICE)
            .ok()
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// Configuration for [`crate::VulkanDevice::new`].
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    /// Physical device selection rule.
    pub selection: DeviceSelection,
    /// Allow `DeviceTier::HeadlessBringUp` adapters (e.g., Lavapipe or non-ReBAR CI GPUs).
    pub allow_bring_up_tier: bool,
    /// Explicit overrides for [`crate::DriverQuirks`].
    pub quirk_overrides: QuirkOverrides,
    /// Request `VK_KHR_swapchain` when available (automatically enabled if surface != Headless).
    pub enable_swapchain: bool,
    /// Request `bufferDeviceAddressCaptureReplay` when supported by hardware.
    pub enable_capture_replay: bool,
    /// Opt-in to `VK_EXT_device_fault` when supported by hardware (default `false`, or
    /// `LEONIDA_DEVICE_FAULT=1`). Kept default-OFF because enabling `VK_EXT_device_fault`
    /// changes driver pipeline cache keys.
    pub enable_device_fault: bool,
    /// Target guest VA aperture in bytes for [`vk_memory::ArenaCapabilities`].
    pub target_aperture_bytes: u64,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            selection: DeviceSelection::from_env(),
            allow_bring_up_tier: true,
            quirk_overrides: QuirkOverrides::from_env(),
            enable_swapchain: false,
            enable_capture_replay: true,
            enable_device_fault: env_flag_enabled(ENV_DEVICE_FAULT),
            target_aperture_bytes: DEFAULT_TARGET_APERTURE_BYTES,
        }
    }
}

/// Optional device-level extension function loaders loaded on `VulkanDevice` creation.
///
/// Note: Vulkan 1.2/1.3 core entry points (`timelineSemaphore`, `synchronization2`,
/// `dynamicRendering`) live directly on `ash::Device` (`VulkanDevice::raw()`).
pub struct DeviceExtensions {
    /// `VK_KHR_swapchain` loader (when swapchain is enabled).
    pub swapchain: Option<ash::khr::swapchain::Device>,
    /// `VK_EXT_mesh_shader` loader (when `mesh_shader` is enabled).
    pub mesh_shader: Option<ash::ext::mesh_shader::Device>,
    /// `VK_EXT_extended_dynamic_state3` loader (when enabled).
    pub extended_dynamic_state3: Option<ash::ext::extended_dynamic_state3::Device>,
    /// `VK_EXT_host_image_copy` loader (when enabled via extension).
    pub host_image_copy: Option<ash::ext::host_image_copy::Device>,
    /// `VK_KHR_maintenance5` loader (when enabled via extension; exposes `vkCmdBindIndexBuffer2KHR`).
    pub maintenance5: Option<ash::khr::maintenance5::Device>,
    /// `VK_EXT_debug_utils` device loader (object naming & queue/command markers when enabled on instance).
    pub debug_utils: Option<ash::ext::debug_utils::Device>,
    /// `VK_KHR_calibrated_timestamps` / `VK_EXT_calibrated_timestamps` loader when enabled.
    pub calibrated_timestamps: Option<CalibratedTimestampsDevice>,
    /// Selected host `VkTimeDomainKHR` paired with `DEVICE` for calibrated timestamp queries.
    pub calibrated_host_time_domain: Option<vk::TimeDomainKHR>,
    /// `vkGetDeviceFaultInfoEXT` function pointer (when `VK_EXT_device_fault` is enabled).
    pub get_device_fault_info: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
}

/// Per-heap budget and usage snapshot from `VK_EXT_memory_budget`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    /// Per-heap `(budget_bytes, usage_bytes)` indexed by Vulkan heap index.
    pub heaps: Vec<(u64, u64)>,
}

/// Fault diagnostics retrieved via `VK_EXT_device_fault` after `VK_ERROR_DEVICE_LOST`.
#[derive(Clone, Debug)]
pub struct DeviceFaultReport {
    /// Driver-supplied human-readable fault description.
    pub description: String,
    /// Faulting GPU address records.
    pub address_infos: Vec<vk::DeviceFaultAddressInfoEXT>,
    /// Vendor-specific fault records.
    pub vendor_infos: Vec<vk::DeviceFaultVendorInfoEXT>,
}
