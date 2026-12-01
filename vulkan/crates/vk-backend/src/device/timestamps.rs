//! Calibrated GPU/CPU timestamp queries (`VK_KHR_calibrated_timestamps` with
//! mutually-exclusive `VK_EXT_calibrated_timestamps` fallback).

use ash::vk;

use crate::error::{BackendError, VkResultExt};

/// Loaded `VK_KHR_calibrated_timestamps` or `VK_EXT_calibrated_timestamps` device table.
pub enum CalibratedTimestampsDevice {
    /// Preferred `VK_KHR_calibrated_timestamps` device loader.
    Khr(ash::khr::calibrated_timestamps::Device),
    /// Fallback `VK_EXT_calibrated_timestamps` device loader.
    Ext(ash::ext::calibrated_timestamps::Device),
}

/// Paired GPU + host timestamp sample returned by [`crate::VulkanDevice::query_calibrated_timestamps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibratedTimestampSample {
    /// Raw GPU timestamp counter (`VK_TIME_DOMAIN_DEVICE_KHR`).
    pub gpu_timestamp: u64,
    /// Host timestamp counter in `host_domain` units (nanoseconds for `CLOCK_MONOTONIC*`,
    /// native QPC ticks for `QUERY_PERFORMANCE_COUNTER`).
    pub host_timestamp: u64,
    /// Host `VkTimeDomainKHR` paired with `VK_TIME_DOMAIN_DEVICE_KHR`.
    pub host_domain: vk::TimeDomainKHR,
    /// Maximum deviation between the two sampled timestamps in nanoseconds.
    pub max_deviation_ns: u64,
}

/// Selects the preferred calibrateable host `VkTimeDomainKHR` paired with `DEVICE`.
///
/// Returns `None` if `VK_TIME_DOMAIN_DEVICE_KHR` is absent or no known host clock domain is
/// advertised. On Windows prefers `QUERY_PERFORMANCE_COUNTER`; on Unix/Linux prefers
/// `CLOCK_MONOTONIC` (matching `vk-linux-hle`'s 1 GHz `QueryPerformanceCounter` clock).
pub fn select_calibrated_host_time_domain(
    domains: &[vk::TimeDomainKHR],
) -> Option<vk::TimeDomainKHR> {
    if !domains.contains(&vk::TimeDomainKHR::DEVICE) {
        return None;
    }
    #[cfg(windows)]
    let preferred = [
        vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER,
        vk::TimeDomainKHR::CLOCK_MONOTONIC,
        vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
    ];
    #[cfg(not(windows))]
    let preferred = [
        vk::TimeDomainKHR::CLOCK_MONOTONIC,
        vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
        vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER,
    ];
    preferred.into_iter().find(|d| domains.contains(d))
}

/// Loads the calibrated-timestamps device table and discovers the calibrateable host time domain.
///
/// # Safety
/// `physical_device` and `device` must be valid Vulkan handles with the matching calibrated
/// timestamps extension (`KHR` when `use_khr`, `EXT` otherwise) enabled on `device`.
pub(super) unsafe fn load_calibrated_timestamps(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    use_khr: bool,
) -> Option<(CalibratedTimestampsDevice, vk::TimeDomainKHR)> {
    let domains = if use_khr {
        let inst_loader = ash::khr::calibrated_timestamps::Instance::new(entry, instance);
        // SAFETY: `physical_device` is valid and `VK_KHR_calibrated_timestamps` is supported.
        unsafe { inst_loader.get_physical_device_calibrateable_time_domains(physical_device) }
            .ok()?
    } else {
        let inst_loader = ash::ext::calibrated_timestamps::Instance::new(entry, instance);
        // SAFETY: `physical_device` is valid and `VK_EXT_calibrated_timestamps` is supported.
        unsafe { inst_loader.get_physical_device_calibrateable_time_domains(physical_device) }
            .ok()?
    };

    let host_domain = select_calibrated_host_time_domain(&domains)?;
    let loader = if use_khr {
        CalibratedTimestampsDevice::Khr(ash::khr::calibrated_timestamps::Device::new(
            instance, device,
        ))
    } else {
        CalibratedTimestampsDevice::Ext(ash::ext::calibrated_timestamps::Device::new(
            instance, device,
        ))
    };
    Some((loader, host_domain))
}

/// Executes `vkGetCalibratedTimestampsKHR` or `vkGetCalibratedTimestampsEXT` for
/// `[DEVICE, host_domain]`.
pub(super) fn query_calibrated_pair(
    loader: &CalibratedTimestampsDevice,
    host_domain: vk::TimeDomainKHR,
) -> Result<CalibratedTimestampSample, BackendError> {
    let infos = [
        vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
        vk::CalibratedTimestampInfoKHR::default().time_domain(host_domain),
    ];
    let (timestamps, max_deviation_ns) = match loader {
        CalibratedTimestampsDevice::Khr(khr) => {
            // SAFETY: `VK_KHR_calibrated_timestamps` is enabled on this device and both domains
            // were enumerated by `vkGetPhysicalDeviceCalibrateableTimeDomainsKHR`.
            unsafe {
                khr.get_calibrated_timestamps(&infos)
                    .vk_ctx("vkGetCalibratedTimestampsKHR")?
            }
        }
        CalibratedTimestampsDevice::Ext(ext) => {
            // SAFETY: `VK_EXT_calibrated_timestamps` is enabled on this device and both domains
            // were enumerated by `vkGetPhysicalDeviceCalibrateableTimeDomainsEXT`.
            unsafe {
                ext.get_calibrated_timestamps(&infos)
                    .vk_ctx("vkGetCalibratedTimestampsEXT")?
            }
        }
    };
    if timestamps.len() < 2 {
        return Err(BackendError::UnsupportedCapability(
            "vkGetCalibratedTimestamps returned fewer than 2 timestamps".into(),
        ));
    }
    Ok(CalibratedTimestampSample {
        gpu_timestamp: timestamps[0],
        host_timestamp: timestamps[1],
        host_domain,
        max_deviation_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_selector_requires_device_and_picks_host_domain() {
        assert_eq!(
            select_calibrated_host_time_domain(&[vk::TimeDomainKHR::CLOCK_MONOTONIC]),
            None
        );
        assert_eq!(
            select_calibrated_host_time_domain(&[vk::TimeDomainKHR::DEVICE]),
            None
        );
        let picked = select_calibrated_host_time_domain(&[
            vk::TimeDomainKHR::DEVICE,
            vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
            vk::TimeDomainKHR::CLOCK_MONOTONIC,
            vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER,
        ]);
        #[cfg(windows)]
        assert_eq!(picked, Some(vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER));
        #[cfg(not(windows))]
        assert_eq!(picked, Some(vk::TimeDomainKHR::CLOCK_MONOTONIC));
    }
}
