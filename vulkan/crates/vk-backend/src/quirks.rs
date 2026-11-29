//! Edge-only driver quirks table (`DriverQuirks`, plan §2.2.1 & §3.5).
//!
//! Hardware and driver differences NEVER leak into shared command-IR, scheduler,
//! replay, or memory code as vendor checks. Instead, `DriverQuirks` is derived
//! ONCE at `VkDevice` creation solely from `(vk::DriverId, driver_info, capabilities,
//! overrides)` and exposes explicit named booleans.

use ash::vk;

/// Environment variable overriding `DriverQuirks::sparse_unbind_zero_page`
/// (`auto` | `1` | `0`).
pub const ENV_SPARSE_UNBIND_ZERO_PAGE: &str = "LEONIDA_SPARSE_UNBIND_ZERO_PAGE";

/// Environment variable forcing `DriverQuirks::require_descriptor_pool_host_reset`
/// (`auto` | `1` | `0`).
pub const ENV_REQUIRE_DESCRIPTOR_POOL_HOST_RESET: &str =
    "LEONIDA_VK_REQUIRE_DESCRIPTOR_POOL_HOST_RESET";

/// Tri-state override for a boolean driver quirk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuirkOverride {
    /// Use automatic driver-ID + capability detection.
    #[default]
    Auto,
    /// Force the quirk on (if hardware capabilities permit).
    ForceOn,
    /// Force the quirk off.
    ForceOff,
}

impl QuirkOverride {
    /// Parses an environment-variable value (`auto`, `1`/`true`/`on`, `0`/`false`/`off`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "1" | "true" | "yes" | "on" => Some(Self::ForceOn),
            "0" | "false" | "no" | "off" => Some(Self::ForceOff),
            _ => None,
        }
    }

    /// Reads an override from an environment variable, falling back to `Auto`.
    pub fn from_env(var: &str) -> Self {
        std::env::var(var)
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// Explicit test/CLI overrides for [`DriverQuirks`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuirkOverrides {
    /// Override for [`DriverQuirks::sparse_unbind_zero_page`].
    pub sparse_unbind_zero_page: QuirkOverride,
    /// Override for [`DriverQuirks::require_descriptor_pool_host_reset`].
    pub require_descriptor_pool_host_reset: QuirkOverride,
    /// Override for [`DriverQuirks::skip_scheduler_compile_probe`].
    pub skip_scheduler_compile_probe: QuirkOverride,
}

impl QuirkOverrides {
    /// Populates overrides from process environment variables.
    pub fn from_env() -> Self {
        Self {
            sparse_unbind_zero_page: QuirkOverride::from_env(ENV_SPARSE_UNBIND_ZERO_PAGE),
            require_descriptor_pool_host_reset: QuirkOverride::from_env(
                ENV_REQUIRE_DESCRIPTOR_POOL_HOST_RESET,
            ),
            skip_scheduler_compile_probe: QuirkOverride::Auto,
        }
    }
}

/// Named edge-only driver workaround flags derived once at device initialization.
///
/// Zero vendor IDs are exposed or queried outside `quirks.rs` / capability probing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DriverQuirks {
    /// Rebind released sparse virtual ranges to a shared 64 KiB zero-filled
    /// `VkDeviceMemory` instead of `VK_NULL_HANDLE` (plan §3.5: AMD proprietary
    /// Windows cross-queue sparse unbind quirk).
    ///
    /// Only active when `sparse_residency_aliased` is supported by the device.
    pub sparse_unbind_zero_page: bool,

    /// Require explicit host synchronization / pool reset instead of assuming
    /// free-list reuse is driver-free when recycling bindless descriptor pools.
    pub require_descriptor_pool_host_reset: bool,

    /// Never issue `FAIL_ON_PIPELINE_COMPILE_REQUIRED` probes on the scheduler
    /// thread (plan §2.2.1: avoids multi-second stalls on drivers whose probe
    /// path still runs compilation).
    pub skip_scheduler_compile_probe: bool,

    /// Driver compiler safely optimizes `NonWritable` SMEM loads without
    /// miscompiling aliased BDA accesses (plan §2.2.1).
    pub nonwritable_smem_safe: bool,

    /// Driver is a software Vulkan rasterizer (`llvmpipe` / SwiftShader),
    /// eligible only for headless bring-up testing.
    pub is_software_driver: bool,
}

impl DriverQuirks {
    /// Derives [`DriverQuirks`] strictly from Vulkan `driverID`, `driverInfo`,
    /// probed `sparse_residency_aliased` support, and explicit overrides.
    pub fn from_driver(
        driver_id: vk::DriverId,
        driver_info: &str,
        sparse_residency_aliased: bool,
        overrides: QuirkOverrides,
    ) -> Self {
        let _ = driver_info; // Retained for future conformance/version-scoped edge rules.

        let auto_zero_page =
            driver_id == vk::DriverId::AMD_PROPRIETARY && sparse_residency_aliased;
        let sparse_unbind_zero_page = match overrides.sparse_unbind_zero_page {
            QuirkOverride::Auto => auto_zero_page,
            QuirkOverride::ForceOn => sparse_residency_aliased,
            QuirkOverride::ForceOff => false,
        };

        let auto_pool_reset = driver_id == vk::DriverId::AMD_PROPRIETARY
            || driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS;
        let require_descriptor_pool_host_reset = match overrides.require_descriptor_pool_host_reset {
            QuirkOverride::Auto => auto_pool_reset,
            QuirkOverride::ForceOn => true,
            QuirkOverride::ForceOff => false,
        };

        let auto_skip_probe = driver_id == vk::DriverId::NVIDIA_PROPRIETARY;
        let skip_scheduler_compile_probe = match overrides.skip_scheduler_compile_probe {
            QuirkOverride::Auto => auto_skip_probe,
            QuirkOverride::ForceOn => true,
            QuirkOverride::ForceOff => false,
        };

        let nonwritable_smem_safe = driver_id == vk::DriverId::MESA_RADV;
        let is_software_driver = driver_id == vk::DriverId::MESA_LLVMPIPE
            || driver_id == vk::DriverId::GOOGLE_SWIFTSHADER;

        Self {
            sparse_unbind_zero_page,
            require_descriptor_pool_host_reset,
            skip_scheduler_compile_probe,
            nonwritable_smem_safe,
            is_software_driver,
        }
    }

    /// Returns a deterministic bitmask encoding all quirk flags (suitable for
    /// pipeline/shader cache identity hashing).
    #[inline]
    pub const fn to_bitmask(self) -> u64 {
        let mut bits = 0u64;
        if self.sparse_unbind_zero_page {
            bits |= 1 << 0;
        }
        if self.require_descriptor_pool_host_reset {
            bits |= 1 << 1;
        }
        if self.skip_scheduler_compile_probe {
            bits |= 1 << 2;
        }
        if self.nonwritable_smem_safe {
            bits |= 1 << 3;
        }
        if self.is_software_driver {
            bits |= 1 << 4;
        }
        bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_proprietary_enables_zero_page_only_with_aliased_residency() {
        let q_aliased = DriverQuirks::from_driver(
            vk::DriverId::AMD_PROPRIETARY,
            "26.11.2",
            true,
            QuirkOverrides::default(),
        );
        assert!(q_aliased.sparse_unbind_zero_page);
        assert!(q_aliased.require_descriptor_pool_host_reset);
        assert!(!q_aliased.nonwritable_smem_safe);

        let q_no_alias = DriverQuirks::from_driver(
            vk::DriverId::AMD_PROPRIETARY,
            "26.11.2",
            false,
            QuirkOverrides::default(),
        );
        assert!(!q_no_alias.sparse_unbind_zero_page);
    }

    #[test]
    fn radv_and_nvidia_defaults_match_plan() {
        let radv = DriverQuirks::from_driver(
            vk::DriverId::MESA_RADV,
            "Mesa 25.0",
            true,
            QuirkOverrides::default(),
        );
        assert!(!radv.sparse_unbind_zero_page);
        assert!(radv.nonwritable_smem_safe);
        assert!(!radv.skip_scheduler_compile_probe);
        assert!(!radv.is_software_driver);

        let nv = DriverQuirks::from_driver(
            vk::DriverId::NVIDIA_PROPRIETARY,
            "570.0",
            true,
            QuirkOverrides::default(),
        );
        assert!(!nv.sparse_unbind_zero_page);
        assert!(nv.skip_scheduler_compile_probe);
        assert!(!nv.nonwritable_smem_safe);

        let lava = DriverQuirks::from_driver(
            vk::DriverId::MESA_LLVMPIPE,
            "LLVM 23",
            true,
            QuirkOverrides::default(),
        );
        assert!(lava.is_software_driver);
        assert!(!lava.sparse_unbind_zero_page);
    }

    #[test]
    fn overrides_force_zero_page_on_and_off_respecting_aliasing() {
        let forced_on = DriverQuirks::from_driver(
            vk::DriverId::MESA_RADV,
            "Mesa",
            true,
            QuirkOverrides {
                sparse_unbind_zero_page: QuirkOverride::ForceOn,
                ..QuirkOverrides::default()
            },
        );
        assert!(forced_on.sparse_unbind_zero_page);

        // Even ForceOn must not activate zero-page aliasing if device lacks sparseResidencyAliased.
        let forced_on_no_alias = DriverQuirks::from_driver(
            vk::DriverId::MESA_RADV,
            "Mesa",
            false,
            QuirkOverrides {
                sparse_unbind_zero_page: QuirkOverride::ForceOn,
                ..QuirkOverrides::default()
            },
        );
        assert!(!forced_on_no_alias.sparse_unbind_zero_page);

        let forced_off = DriverQuirks::from_driver(
            vk::DriverId::AMD_PROPRIETARY,
            "26.11.2",
            true,
            QuirkOverrides {
                sparse_unbind_zero_page: QuirkOverride::ForceOff,
                ..QuirkOverrides::default()
            },
        );
        assert!(!forced_off.sparse_unbind_zero_page);
    }

    #[test]
    fn parse_override_values() {
        assert_eq!(QuirkOverride::parse("auto"), Some(QuirkOverride::Auto));
        assert_eq!(QuirkOverride::parse("1"), Some(QuirkOverride::ForceOn));
        assert_eq!(QuirkOverride::parse("TRUE"), Some(QuirkOverride::ForceOn));
        assert_eq!(QuirkOverride::parse("0"), Some(QuirkOverride::ForceOff));
        assert_eq!(QuirkOverride::parse("off"), Some(QuirkOverride::ForceOff));
        assert_eq!(QuirkOverride::parse("maybe"), None);
    }
}
