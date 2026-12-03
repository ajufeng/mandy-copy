//! Native UAVs for the depth plane of single-sampled D16 and D32 textures.

use std::mem::size_of_val;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::BOOL;

use super::Host;

#[cfg(test)]
mod tests {
    #[test]
    fn direct_depth_and_alias_scans_require_explicit_opt_in() {
        use super::{DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32_TYPELESS, Support};
        use std::ffi::OsStr;

        for (setting, direct, defer) in [(None, false, true), (Some("0"), false, false),
                (Some("1"), true, true), (Some("other"), false, true)] {
            for (d16, d32) in [(false, false), (true, false), (false, true), (true, true)] {
                let caps = Support::from_setting(setting.map(OsStr::new), d16, d32);
                for (format, hardware) in [(DXGI_FORMAT_D16_UNORM, d16), (DXGI_FORMAT_R16_TYPELESS, d16),
                        (DXGI_FORMAT_D32_FLOAT, d32), (DXGI_FORMAT_R32_TYPELESS, d32)] {
                    assert_eq!(caps.direct_format(format.0 as u32), direct && hardware);
                    assert_eq!(caps.family_available(format.0 as u32), defer && hardware);
                }
                assert_eq!(caps.needs_alias_scan(), direct && (d16 || d32));
            }
        }
    }

    #[test]
    fn deferred_array_twin_writes_follow_submission_and_replay_order() {
        use crate::host::States;
        use std::sync::{
            Arc,
            atomic::{AtomicU32, Ordering::Relaxed},
        };
        let dirty = Arc::new(AtomicU32::new(0));
        let mut early = States::default();
        early.wrote_before_twin(&dirty);
        assert_eq!(dirty.load(Relaxed), 0);
        early.publish_early_writes();
        assert_eq!(dirty.load(Relaxed), 2);
        // An ordinary list must not refresh a twin that holds newer UAV data.
        dirty.store(1, Relaxed);
        States::default().publish_early_writes();
        assert_eq!(dirty.load(Relaxed), 1);
        early.publish_early_writes();
        assert_eq!(dirty.load(Relaxed), 2);
        // A recorded clear before materialization on the same list is consumed inline.
        assert!(early.take_early_write(&dirty));
        assert!(!early.take_early_write(&dirty));
        dirty.store(0, Relaxed);
        early.publish_early_writes();
        assert_eq!(dirty.load(Relaxed), 0);
    }
}

// Agility 1.621 d3d12.h. windows 0.62.2 predates this feature query.
const UAV_OF_DEPTH_STENCIL: D3D12_FEATURE = D3D12_FEATURE(81);

#[repr(C)]
#[derive(Default)]
struct UavOfDepthStencil {
    supported: BOOL,
    d32s8_interleaved: BOOL,
}

pub(crate) struct Support {
    d16: bool,
    d32: bool,
    direct: bool,
}

impl Support {
    fn from_setting(setting: Option<&std::ffi::OsStr>, d16: bool, d32: bool) -> Self {
        let enabled = setting.is_none_or(|v| v != "0");
        Self { d16: enabled && d16, d32: enabled && d32, direct: setting.is_some_and(|v| v == "1") }
    }

    /// Eligible typeless arrays may defer allocating their shared companion even with direct UAVs off.
    pub(crate) fn family_available(&self, format: u32) -> bool {
        match DXGI_FORMAT(format as i32) {
            DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => self.d16,
            DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => self.d32,
            _ => false,
        }
    }

    fn direct_format(&self, format: u32) -> bool {
        self.direct && self.family_available(format)
    }

    pub(crate) fn needs_alias_scan(&self) -> bool {
        self.direct_format(DXGI_FORMAT_D16_UNORM.0 as u32) || self.direct_format(DXGI_FORMAT_D32_FLOAT.0 as u32)
    }
}

fn supports_typed_uav(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: the format query receives its typed structure and exact size.
    let result = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    result.is_ok()
        && support.Support1.contains(
            D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        )
        && support
            .Support2
            .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
}

impl Host {
    /// The native UAV must support both loads and stores through the typed depth-plane view.
    pub(crate) fn supports_native_depth_uav(&self, format: u32) -> bool {
        self.native_depth_uav_support().direct_format(format)
    }

    pub(crate) fn native_depth_uav_support(&self) -> &Support {
        self.native_depth_uav.get_or_init(|| {
            let mut data = UavOfDepthStencil::default();
            // SAFETY: this matches D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL (two Win32 BOOLs).
            let result = unsafe {
                self.device.CheckFeatureSupport(
                    UAV_OF_DEPTH_STENCIL,
                    (&raw mut data).cast(),
                    size_of_val(&data) as u32,
                )
            };
            let supported = result.is_ok() && data.supported.as_bool();
            // Both typed and typeless singles may have a shader-computed integer alias which
            // the draw cannot enumerate. Only explicitly request the direct backing for comparison.
            // LEONIDA_NATIVE_DEPTH_UAV=1 enables direct single-slice views, unset keeps shared companions, and 0 also disables array companion deferral.
            let setting = std::env::var_os("LEONIDA_NATIVE_DEPTH_UAV");
            let d16 = supported && supports_typed_uav(&self.device, DXGI_FORMAT_R16_UNORM);
            let d32 = supported && supports_typed_uav(&self.device, DXGI_FORMAT_R32_FLOAT);
            let caps = Support::from_setting(setting.as_deref(), d16, d32);
            tracing::info!(supported, d16, d32, direct = caps.direct,
                arrays_may_defer = caps.d16 || caps.d32, "native depth UAV support");
            caps
        })
    }
}
