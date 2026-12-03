//! Native UAVs for the depth plane of single-sampled D16 and D32 textures.

use std::mem::size_of_val;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::BOOL;

use super::{Host, HostList, States, transition};
use crate::resource::HostTexture;
use std::sync::Arc;

/// A view may use UINT_MAX to mean the remaining slices. A malformed window covers none.
pub(super) fn slice_window(layers: u32, first: u32, count: u32) -> Option<std::ops::Range<usize>> {
    let available = layers.checked_sub(first)?;
    let count = if count == u32::MAX { available } else { count };
    (count != 0 && count <= available).then(|| first as usize..(first + count) as usize)
}

fn move_slices(states: &mut [u32], first: u32, wanted: u32, mut change: impl FnMut(u32, u32)) {
    for (offset, state) in states.iter_mut().enumerate() {
        if *state != wanted {
            change(first + offset as u32, *state);
            *state = wanted;
        }
    }
}

pub(super) fn slice_barriers(
    resource: &ID3D12Resource,
    states: &mut [u32],
    first: u32,
    wanted: u32,
    out: &mut Vec<D3D12_RESOURCE_BARRIER>,
) {
    move_slices(states, first, wanted, |subresource, before| {
        let mut b = transition(
            resource,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(wanted as i32),
        );
        // SAFETY: transition() populated the transition member; its borrowed resource stays live.
        unsafe {
            (*b.Anonymous.Transition).Subresource = subresource;
        }
        out.push(b);
    });
}

impl HostList {
    /// Collect ordered transitions for a single-mip depth array, if this is one. The prelude
    /// arranges a known initial state for independently recorded lists and repeated submissions.
    pub(crate) fn depth_slice_barriers(
        &self,
        resource: crate::object::This,
        first: u32,
        count: u32,
        wanted: u32,
    ) -> Option<Vec<D3D12_RESOURCE_BARRIER>> {
        let copy = crate::resource::host_copy(resource)?;
        let layers = u32::from(copy.native_depth_layers);
        if layers <= 1 {
            return None;
        }
        let mut barriers = Vec::new();
        let Some(window) = slice_window(layers, first, count) else {
            return Some(barriers);
        };
        let key = Arc::as_ptr(&copy) as usize;
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let initial = (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
            .0 as u32;
        let (_, baseline, _) = states
            .textures
            .entry(key)
            .or_insert_with(|| (initial, initial, copy.clone()));
        let baseline = *baseline;
        let per_slice = states
            .arrays
            .entry(key)
            .or_insert_with(|| vec![baseline; layers as usize].into_boxed_slice());
        let wanted = super::legal_for(copy.flags(), wanted);
        slice_barriers(
            &copy.texture,
            &mut per_slice[window],
            first,
            wanted,
            &mut barriers,
        );
        if !barriers.is_empty() {
            self.changed_something();
        }
        Some(barriers)
    }

    /// Rejoin sliced state before a legacy whole-resource operation (including twin copies).
    /// Keep one real transition for the caller when any slice changed; alias-copy callers use it.
    pub(super) fn unify_depth_slices(
        &self,
        states: &mut States,
        copy: &Arc<HostTexture>,
        wanted: u32,
    ) {
        let key = Arc::as_ptr(copy) as usize;
        let Some(mut slices) = states.arrays.remove(&key) else {
            return;
        };
        let uniform = slices
            .iter()
            .copied()
            .find(|&s| s != wanted)
            .unwrap_or(wanted);
        let mut barriers = Vec::new();
        slice_barriers(&copy.texture, &mut slices, 0, uniform, &mut barriers);
        if !barriers.is_empty() {
            // SAFETY: the list is open and the state entry holds this texture.
            unsafe {
                self.list.ResourceBarrier(&barriers);
            }
            self.changed_something();
        }
        states.textures.get_mut(&key).unwrap().1 = uniform;
    }
}

#[cfg(test)]
mod tests {
    use super::{move_slices, slice_window};

    #[test]
    fn deferred_array_twin_writes_follow_submission_and_replay_order() {
        use super::States;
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

    #[test]
    fn native_depth_array_moves_only_selected_slices_and_rejoins_for_submission() {
        let mut states = [0xc0; 4];
        let mut changes = Vec::new();
        let range = slice_window(4, 1, 2).unwrap();
        move_slices(&mut states[range], 1, 8, |slice, old| {
            changes.push((slice, old))
        });
        assert_eq!(changes, [(1, 0xc0), (2, 0xc0)]);
        assert_eq!(states, [0xc0, 8, 8, 0xc0]);
        let range = slice_window(4, 2, u32::MAX).unwrap();
        changes.clear();
        move_slices(&mut states[range], 2, 0x10, |slice, old| {
            changes.push((slice, old))
        });
        assert_eq!(changes, [(2, 8), (3, 0xc0)]);
        changes.clear();
        move_slices(&mut states, 0, 0xc0, |slice, old| {
            changes.push((slice, old))
        });
        assert_eq!(changes, [(1, 8), (2, 0x10), (3, 0x10)]);
        assert_eq!(states, [0xc0; 4]);
        assert_eq!(slice_window(4, 3, 2), None);
        assert_eq!(slice_window(4, u32::MAX, 1), None);
        assert_eq!(slice_window(4, 4, u32::MAX), None);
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

pub(super) struct Support {
    d16: bool,
    d32: bool,
    typeless: bool,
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
        let caps = self.native_depth_uav.get_or_init(|| {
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
            let setting = std::env::var_os("LEONIDA_NATIVE_DEPTH_UAV");
            let enabled = setting.as_deref().is_none_or(|value| value != "0");
            // A typeless guest can index multiple differently typed UAVs from the same
            // shader. Keep its existing shared backing unless explicitly testing the title.
            let typeless = setting.as_deref().is_some_and(|value| value == "1");
            let d16 = supported && supports_typed_uav(&self.device, DXGI_FORMAT_R16_UNORM);
            let d32 = supported && supports_typed_uav(&self.device, DXGI_FORMAT_R32_FLOAT);
            tracing::info!(
                enabled,
                supported,
                d16,
                d32,
                typeless,
                "native depth UAV support"
            );
            Support {
                d16: enabled && d16,
                d32: enabled && d32,
                typeless,
            }
        });
        match DXGI_FORMAT(format as i32) {
            DXGI_FORMAT_D16_UNORM => caps.d16,
            DXGI_FORMAT_D32_FLOAT => caps.d32,
            DXGI_FORMAT_R16_TYPELESS => caps.typeless && caps.d16,
            DXGI_FORMAT_R32_TYPELESS => caps.typeless && caps.d32,
            _ => false,
        }
    }
}
