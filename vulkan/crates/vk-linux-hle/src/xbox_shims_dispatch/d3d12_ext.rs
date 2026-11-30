//! Extended Xbox `d3d12_xs.dll` exports:
//! - `D3D12ConfigureVirtualMemoryX` (validates & records Xbox virtual memory configuration)
//! - `D3D12SerializeVersionedRootSignature` (serializes v1.0 / v1.1 / v1.2 root signatures into
//!   a valid DXBC-wrapped `RTS0` container backed by an `extern "win64"` `ID3DBlob` COM object)

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, RawVtable, S_OK,
    VtableSlot, com_add_ref, com_query_interface, com_release,
};

use crate::abi::{checked_ref, checked_slice, hle_ffi_guard};
use crate::host_state::{HleHostState, with_active_host};

/// `ID3D10Blob` / `ID3DBlob` COM interface GUID (`{8BA5FB08-5195-40E2-AC58-0D989C3A0102}`).
pub const IID_ID3D10_BLOB: Guid = Guid {
    data1: 0x8BA5_FB08,
    data2: 0x5195,
    data3: 0x40E2,
    data4: [0xAC, 0x58, 0x0D, 0x98, 0x9C, 0x3A, 0x01, 0x02],
};

/// D3D12 root signature version constants.
pub const D3D_ROOT_SIGNATURE_VERSION_1_0: u32 = 1;
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: u32 = 2;
pub const D3D_ROOT_SIGNATURE_VERSION_1_2: u32 = 3;

/// High byte of Xbox root-signature flags stripped when serializing standard `RTS0` blobs.
const XBOX_ROOT_SIGNATURE_FLAG_HIGH_BYTE: u32 = 0xFF00_0000;

/// Maximum top-level parameter / sampler count accepted in a single root signature descriptor.
const MAX_ROOT_SIGNATURE_ENTRIES: usize = 256;
/// Maximum descriptor ranges accepted in one root descriptor table.
const MAX_DESCRIPTOR_TABLE_RANGES: usize = 4096;

/// Win64 ABI layout of `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` (48 bytes).
///
/// Versions 1.0, 1.1, and 1.2 share the exact same outer 40-byte descriptor body on x86-64.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12VersionedRootSignatureDesc {
    /// `1` = v1.0, `2` = v1.1, `3` = v1.2.
    pub version: u32,
    pub _pad0: u32,
    pub num_parameters: u32,
    pub _pad1: u32,
    pub p_parameters: *const c_void,
    pub num_static_samplers: u32,
    pub _pad2: u32,
    pub p_static_samplers: *const c_void,
    pub flags: u32,
    pub _pad3: u32,
}

impl Default for D3d12VersionedRootSignatureDesc {
    fn default() -> Self {
        Self {
            version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            _pad0: 0,
            num_parameters: 0,
            _pad1: 0,
            p_parameters: ptr::null(),
            num_static_samplers: 0,
            _pad2: 0,
            p_static_samplers: ptr::null(),
            flags: 0,
            _pad3: 0,
        }
    }
}

/// Win64 ABI layout of `D3D12_ROOT_PARAMETER` / `D3D12_ROOT_PARAMETER1` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12RootParameterRaw {
    /// `0` = descriptor table, `1` = 32-bit constants, `2` = CBV, `3` = SRV, `4` = UAV.
    pub parameter_type: u32,
    pub _pad0: u32,
    /// Union payload (`[u64; 2]`):
    /// - Table: `payload[0] as u32` = `num_descriptor_ranges`, `payload[1]` = `p_descriptor_ranges`
    /// - Constants: `w0 = shader_register`, `w1 = register_space`, `w2 = num_32bit_values`
    /// - Descriptor: `w0 = shader_register`, `w1 = register_space`, `w2 = flags` (v1.1+)
    pub payload: [u64; 2],
    pub shader_visibility: u32,
    pub _pad1: u32,
}

/// Win64 ABI layout of `D3D12_DESCRIPTOR_RANGE` (v1.0, 20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12DescriptorRangeV10 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// Win64 ABI layout of `D3D12_DESCRIPTOR_RANGE1` (v1.1/v1.2, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12DescriptorRangeV11 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// Win64 ABI layout of `D3D12_STATIC_SAMPLER_DESC` (v1.0/v1.1, 52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12StaticSamplerDesc {
    pub words: [u32; 13],
}

/// Win64 ABI layout of `D3D12_STATIC_SAMPLER_DESC1` (v1.2, 56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12StaticSamplerDesc1 {
    pub words: [u32; 14],
}

const _: () = {
    assert!(size_of::<D3d12VersionedRootSignatureDesc>() == 48);
    assert!(offset_of!(D3d12VersionedRootSignatureDesc, num_parameters) == 8);
    assert!(offset_of!(D3d12VersionedRootSignatureDesc, p_parameters) == 16);
    assert!(offset_of!(D3d12VersionedRootSignatureDesc, num_static_samplers) == 24);
    assert!(offset_of!(D3d12VersionedRootSignatureDesc, p_static_samplers) == 32);
    assert!(offset_of!(D3d12VersionedRootSignatureDesc, flags) == 40);
    assert!(size_of::<D3d12RootParameterRaw>() == 32);
    assert!(size_of::<D3d12DescriptorRangeV10>() == 20);
    assert!(size_of::<D3d12DescriptorRangeV11>() == 24);
    assert!(size_of::<D3d12StaticSamplerDesc>() == 52);
    assert!(size_of::<D3d12StaticSamplerDesc1>() == 56);
};

// ============================================================================
// ID3DBlob COM Object
// ============================================================================

/// Vtable type for `ID3DBlob` / `ID3D10Blob` (5 slots).
pub type D3dBlobVtable = RawVtable<5>;
/// COM object type for `ID3DBlob`.
pub type D3dBlobObject = ComObject<D3dBlobVtable, D3dBlobInner>;

/// Payload of a serialized [`D3dBlobObject`].
pub struct D3dBlobInner {
    bytes: Vec<u8>,
}

impl ComClass for D3dBlobInner {
    const NAME: &'static str = "ID3DBlob";
    const IIDS: &'static [Guid] = &[IID_ID3D10_BLOB];
}

unsafe extern "win64" fn blob_get_buffer_pointer(this: *mut D3dBlobObject) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return ptr::null_mut();
        };
        obj.inner.bytes.as_ptr() as *mut c_void
    })
}

unsafe extern "win64" fn blob_get_buffer_size(this: *mut D3dBlobObject) -> usize {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner.bytes.len()
    })
}

/// Static `extern "win64"` vtable for [`D3dBlobObject`].
pub static D3D_BLOB_VTABLE: D3dBlobVtable = RawVtable([
    com_query_interface::<D3dBlobVtable, D3dBlobInner> as VtableSlot,
    com_add_ref::<D3dBlobVtable, D3dBlobInner> as VtableSlot,
    com_release::<D3dBlobVtable, D3dBlobInner> as VtableSlot,
    blob_get_buffer_pointer as VtableSlot,
    blob_get_buffer_size as VtableSlot,
]);

fn create_blob_com(bytes: Vec<u8>) -> *mut c_void {
    let obj = ComObject::new_boxed(&D3D_BLOB_VTABLE, D3dBlobInner { bytes });
    Box::into_raw(obj).cast::<c_void>()
}

fn write_error_blob(pp_error_blob: *mut *mut c_void, msg: &str) {
    if !pp_error_blob.is_null() && pp_error_blob.is_aligned() {
        let mut bytes = msg.as_bytes().to_vec();
        bytes.push(0);
        // SAFETY: `pp_error_blob` verified non-null and aligned.
        unsafe { pp_error_blob.write(create_blob_com(bytes)) };
    }
}

// ============================================================================
// DXBC Container Checksum & RTS0 Serializer
// ============================================================================

fn md5_block(state: &mut [u32; 4], m: &[u32; 16]) {
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    const R: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];

    let [mut a, mut b, mut c, mut d] = *state;
    for (i, &ki) in K.iter().enumerate() {
        let (f, g) = if i < 16 {
            ((b & c) | (!b & d), i)
        } else if i < 32 {
            ((d & b) | (!d & c), (5 * i + 1) % 16)
        } else if i < 48 {
            (b ^ c ^ d, (3 * i + 5) % 16)
        } else {
            (c ^ (b | !d), (7 * i) % 16)
        };
        let t = d;
        d = c;
        c = b;
        let rot = R[(i / 16) * 4 + (i % 4)];
        b = b.wrapping_add(a.wrapping_add(f).wrapping_add(ki).wrapping_add(m[g]).rotate_left(rot));
        a = t;
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

/// Computes the 16-byte DXBC container MD5 checksum over `blob[20..]`.
pub fn compute_dxbc_checksum(blob: &[u8]) -> [u32; 4] {
    if blob.len() < 20 || blob.len() - 20 > 0x1FFF_FFFF {
        return [0; 4];
    }
    let data = &blob[20..];
    let n = data.len() as u32;
    let bits = n.wrapping_mul(8);
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let mut m = [0u32; 16];

    let full = (data.len() / 64) * 64;
    let (full_chunks, _) = data[..full].as_chunks::<64>();
    for chunk in full_chunks {
        let (words, _) = chunk.as_chunks::<4>();
        for (dst, &w) in m.iter_mut().zip(words) {
            *dst = u32::from_le_bytes(w);
        }
        md5_block(&mut state, &m);
    }

    let left = data.len() - full;
    let mut block = [0u8; 64];
    if left >= 56 {
        block[..left].copy_from_slice(&data[full..]);
        block[left] = 0x80;
        let (words, _) = block.as_chunks::<4>();
        for (dst, &w) in m.iter_mut().zip(words) {
            *dst = u32::from_le_bytes(w);
        }
        md5_block(&mut state, &m);
        m.fill(0);
    } else {
        block[4..4 + left].copy_from_slice(&data[full..]);
        block[4 + left] = 0x80;
        let (words, _) = block.as_chunks::<4>();
        for (dst, &w) in m.iter_mut().zip(words) {
            *dst = u32::from_le_bytes(w);
        }
    }
    m[0] = bits;
    m[15] = (bits >> 2) | 1;
    md5_block(&mut state, &m);
    state
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Serializes `desc` into a binary `RTS0` payload wrapped inside a checksummed DXBC container.
///
/// # Safety
/// Pointer fields inside `desc` must point to readable arrays of the lengths declared in `desc`.
unsafe fn serialize_rts0_dxbc(desc: &D3d12VersionedRootSignatureDesc) -> Result<Vec<u8>, &'static str> {
    if !matches!(
        desc.version,
        D3D_ROOT_SIGNATURE_VERSION_1_0
            | D3D_ROOT_SIGNATURE_VERSION_1_1
            | D3D_ROOT_SIGNATURE_VERSION_1_2
    ) {
        return Err("unsupported root signature version");
    }
    let num_params = desc.num_parameters as usize;
    let num_samplers = desc.num_static_samplers as usize;
    if num_params > MAX_ROOT_SIGNATURE_ENTRIES || num_samplers > MAX_ROOT_SIGNATURE_ENTRIES {
        return Err("root signature parameter or static sampler count exceeds limit");
    }
    // SAFETY: Caller supplies readable parameter array when `num_params > 0`.
    let Some(params) =
        (unsafe { checked_slice(desc.p_parameters.cast::<D3d12RootParameterRaw>(), num_params) })
    else {
        return Err("invalid root parameter array pointer");
    };

    let mut rts0 = Vec::with_capacity(64 + num_params * 32 + num_samplers * 56);
    let cleaned_flags = desc.flags & !XBOX_ROOT_SIGNATURE_FLAG_HIGH_BYTE;
    // RTS0 header (24 bytes): version, num_params, params_offset, num_samplers, samplers_offset, flags.
    push_u32(&mut rts0, desc.version);
    push_u32(&mut rts0, desc.num_parameters);
    let params_offset_pos = rts0.len();
    push_u32(&mut rts0, 24);
    push_u32(&mut rts0, desc.num_static_samplers);
    let samplers_offset_pos = rts0.len();
    push_u32(&mut rts0, 0);
    push_u32(&mut rts0, cleaned_flags);

    // Parameter header table: 3 u32s per parameter `(param_type, shader_visibility, payload_offset)`.
    let param_table_start = rts0.len();
    rts0[params_offset_pos..params_offset_pos + 4]
        .copy_from_slice(&(param_table_start as u32).to_le_bytes());
    rts0.resize(param_table_start + num_params * 12, 0);

    for (idx, p) in params.iter().enumerate() {
        let payload_off = rts0.len() as u32;
        let hdr = param_table_start + idx * 12;
        rts0[hdr..hdr + 4].copy_from_slice(&p.parameter_type.to_le_bytes());
        rts0[hdr + 4..hdr + 8].copy_from_slice(&p.shader_visibility.to_le_bytes());
        rts0[hdr + 8..hdr + 12].copy_from_slice(&payload_off.to_le_bytes());

        match p.parameter_type {
            // D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE (0)
            0 => {
                let num_ranges = (p.payload[0] & 0xFFFF_FFFF) as usize;
                let ranges_ptr = p.payload[1] as usize;
                if num_ranges > MAX_DESCRIPTOR_TABLE_RANGES {
                    return Err("descriptor table range count exceeds limit");
                }
                push_u32(&mut rts0, num_ranges as u32);
                let ranges_off = (rts0.len() + 4) as u32;
                push_u32(&mut rts0, ranges_off);
                if desc.version == D3D_ROOT_SIGNATURE_VERSION_1_0 {
                    // SAFETY: Caller supplies readable v1.0 descriptor range array.
                    let Some(ranges) = (unsafe {
                        checked_slice(ranges_ptr as *const D3d12DescriptorRangeV10, num_ranges)
                    }) else {
                        return Err("invalid descriptor table ranges pointer");
                    };
                    for r in ranges {
                        push_u32(&mut rts0, r.range_type);
                        push_u32(&mut rts0, r.num_descriptors);
                        push_u32(&mut rts0, r.base_shader_register);
                        push_u32(&mut rts0, r.register_space);
                        push_u32(&mut rts0, r.offset_in_descriptors_from_table_start);
                    }
                } else {
                    // SAFETY: Caller supplies readable v1.1/v1.2 descriptor range array.
                    let Some(ranges) = (unsafe {
                        checked_slice(ranges_ptr as *const D3d12DescriptorRangeV11, num_ranges)
                    }) else {
                        return Err("invalid descriptor table ranges pointer");
                    };
                    for r in ranges {
                        push_u32(&mut rts0, r.range_type);
                        push_u32(&mut rts0, r.num_descriptors);
                        push_u32(&mut rts0, r.base_shader_register);
                        push_u32(&mut rts0, r.register_space);
                        push_u32(&mut rts0, r.flags);
                        push_u32(&mut rts0, r.offset_in_descriptors_from_table_start);
                    }
                }
            }
            // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS (1)
            1 => {
                let shader_reg = (p.payload[0] & 0xFFFF_FFFF) as u32;
                let reg_space = (p.payload[0] >> 32) as u32;
                let num_values = (p.payload[1] & 0xFFFF_FFFF) as u32;
                push_u32(&mut rts0, shader_reg);
                push_u32(&mut rts0, reg_space);
                push_u32(&mut rts0, num_values);
            }
            // D3D12_ROOT_PARAMETER_TYPE_CBV (2) / SRV (3) / UAV (4)
            2..=4 => {
                let shader_reg = (p.payload[0] & 0xFFFF_FFFF) as u32;
                let reg_space = (p.payload[0] >> 32) as u32;
                push_u32(&mut rts0, shader_reg);
                push_u32(&mut rts0, reg_space);
                if desc.version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
                    let flags = (p.payload[1] & 0xFFFF_FFFF) as u32;
                    push_u32(&mut rts0, flags);
                }
            }
            _ => return Err("unknown root parameter type"),
        }
    }

    let samplers_off = rts0.len() as u32;
    rts0[samplers_offset_pos..samplers_offset_pos + 4].copy_from_slice(&samplers_off.to_le_bytes());

    if num_samplers > 0 {
        if desc.version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
            // SAFETY: Caller supplies readable v1.2 static sampler array.
            let Some(samplers) = (unsafe {
                checked_slice(
                    desc.p_static_samplers.cast::<D3d12StaticSamplerDesc1>(),
                    num_samplers,
                )
            }) else {
                return Err("invalid v1.2 static sampler array pointer");
            };
            for s in samplers {
                for &w in &s.words {
                    push_u32(&mut rts0, w);
                }
            }
        } else {
            // SAFETY: Caller supplies readable v1.0/v1.1 static sampler array.
            let Some(samplers) = (unsafe {
                checked_slice(
                    desc.p_static_samplers.cast::<D3d12StaticSamplerDesc>(),
                    num_samplers,
                )
            }) else {
                return Err("invalid static sampler array pointer");
            };
            for s in samplers {
                for &w in &s.words {
                    push_u32(&mut rts0, w);
                }
            }
        }
    }

    // Wrap RTS0 chunk in a standard DXBC container:
    // +0x00: "DXBC" (4)
    // +0x04: checksum (16)
    // +0x14: version = 1 (4)
    // +0x18: total_size (4)
    // +0x1C: chunk_count = 1 (4)
    // +0x20: chunk_offset[0] = 36 (4)
    // +0x24: "RTS0" (4), rts0_len (4), rts0 payload
    let total_size = 36 + 8 + rts0.len();
    let mut dxbc = Vec::with_capacity(total_size);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    push_u32(&mut dxbc, 1);
    push_u32(&mut dxbc, total_size as u32);
    push_u32(&mut dxbc, 1);
    push_u32(&mut dxbc, 36);
    dxbc.extend_from_slice(b"RTS0");
    push_u32(&mut dxbc, rts0.len() as u32);
    dxbc.extend_from_slice(&rts0);

    let hash = compute_dxbc_checksum(&dxbc);
    for (i, w) in hash.iter().enumerate() {
        dxbc[4 + i * 4..8 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    Ok(dxbc)
}

// ============================================================================
// Recorded D3D12ConfigureVirtualMemoryX Metadata
// ============================================================================

/// Snapshot of the 32-byte Xbox virtual memory configuration block passed to
/// [`D3D12ConfigureVirtualMemoryX`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XboxVirtualMemoryConfig {
    /// Raw 8 x 32-bit words read from the caller's parameter block.
    pub raw_words: [u32; 8],
}

struct HostVmConfigEntry {
    owner: Option<Weak<HleHostState>>,
    config: XboxVirtualMemoryConfig,
}

fn vm_config_registry() -> &'static Mutex<FxHashMap<usize, HostVmConfigEntry>> {
    static REG: OnceLock<Mutex<FxHashMap<usize, HostVmConfigEntry>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(FxHashMap::default()))
}

fn current_host_key() -> (usize, Option<Weak<HleHostState>>) {
    with_active_host((0usize, None), |host| {
        (Arc::as_ptr(host) as usize, Some(Arc::downgrade(host)))
    })
}

/// Drops any recorded `D3D12ConfigureVirtualMemoryX` entries whose owning [`HleHostState`] has
/// already been dropped, returning the number of reclaimed entries.
#[cfg(test)]
pub fn prune_dead_vm_config_hosts() -> usize {
    let mut reg = vm_config_registry().lock();
    let before = reg.len();
    reg.retain(|_, e| e.owner.as_ref().is_none_or(|w| w.strong_count() > 0));
    before - reg.len()
}

/// Returns the most recent configuration recorded by [`D3D12ConfigureVirtualMemoryX`] for the
/// currently active [`HleHostState`], if any.
pub fn last_virtual_memory_config() -> Option<XboxVirtualMemoryConfig> {
    let (host_key, _) = current_host_key();
    let mut reg = vm_config_registry().lock();
    reg.retain(|_, e| e.owner.as_ref().is_none_or(|w| w.strong_count() > 0));
    reg.get(&host_key).map(|e| e.config)
}

// ============================================================================
// Exported `extern "win64"` Functions
// ============================================================================

pub use super::d3d12_ext_root::{
    D3D12CreateRootSignatureDeserializer, D3D12SerializeRootSignature, D3d12RootSignatureDesc,
    IID_ID3D12_DEVICE_DATA, IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
};

/// Default user-space lowest VA reported by `D3D12ConfigureVirtualMemoryX` (`+0x10`).
pub const XBOX_VM_LOWEST_VA: u64 = 0x0000_0000_0001_0000;
/// Default user-space highest VA reported by `D3D12ConfigureVirtualMemoryX` (`+0x18`).
pub const XBOX_VM_HIGHEST_VA: u64 = 0x0000_7FFF_FFFE_FFFF;

/// `d3d12_xs!D3D12ConfigureVirtualMemoryX` (`extern "win64"`).
///
/// Validates `p_params` cleanly, populates output graphics VA bounds (`+0x10` lowest, `+0x18`
/// highest), records the 32-byte Xbox VA configuration metadata per active [`HleHostState`] when
/// non-null, and returns `S_OK`.
///
/// # Safety
/// When non-null, `p_params` must point to at least 32 writable bytes (`[u32; 8]`).
pub unsafe extern "win64" fn D3D12ConfigureVirtualMemoryX(p_params: *mut c_void) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if p_params.is_null() {
            return S_OK;
        }
        let words_ptr = p_params.cast::<[u32; 8]>();
        if !words_ptr.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Verified non-null and 4-byte aligned; caller provides writable 32-byte block.
        let mut raw_words = unsafe { *words_ptr };
        let low = XBOX_VM_LOWEST_VA.to_le_bytes();
        let high = XBOX_VM_HIGHEST_VA.to_le_bytes();
        raw_words[4] = u32::from_le_bytes([low[0], low[1], low[2], low[3]]);
        raw_words[5] = u32::from_le_bytes([low[4], low[5], low[6], low[7]]);
        raw_words[6] = u32::from_le_bytes([high[0], high[1], high[2], high[3]]);
        raw_words[7] = u32::from_le_bytes([high[4], high[5], high[6], high[7]]);
        // SAFETY: `words_ptr` is non-null, 4-byte aligned, and writable per contract.
        unsafe { words_ptr.write(raw_words) };

        let (host_key, owner) = current_host_key();
        let mut reg = vm_config_registry().lock();
        reg.retain(|_, e| e.owner.as_ref().is_none_or(|w| w.strong_count() > 0));
        reg.insert(
            host_key,
            HostVmConfigEntry {
                owner,
                config: XboxVirtualMemoryConfig { raw_words },
            },
        );
        tracing::debug!(
            word0 = format_args!("{:#x}", raw_words[0]),
            count = raw_words[1],
            lowest = format_args!("{XBOX_VM_LOWEST_VA:#x}"),
            highest = format_args!("{XBOX_VM_HIGHEST_VA:#x}"),
            "D3D12ConfigureVirtualMemoryX configured Xbox VA bounds"
        );
        S_OK
    })
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature` (`extern "win64"`).
///
/// Serializes a versioned D3D12 root signature (v1.0 / v1.1 / v1.2, clearing Xbox high flag
/// bits) into a checksummed DXBC `RTS0` container wrapped in an `ID3DBlob` COM object.
///
/// # Safety
/// `p_root_signature_desc`, `pp_blob`, and optional `pp_error_blob` must obey the Win64 COM
/// pointer contracts when non-null.
pub unsafe extern "win64" fn D3D12SerializeVersionedRootSignature(
    p_root_signature_desc: *const D3d12VersionedRootSignatureDesc,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !pp_error_blob.is_null() && pp_error_blob.is_aligned() {
            // SAFETY: Validated non-null and aligned.
            unsafe { pp_error_blob.write(ptr::null_mut()) };
        }
        if pp_blob.is_null() {
            return E_POINTER;
        }
        if !pp_blob.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned.
        unsafe { pp_blob.write(ptr::null_mut()) };

        // SAFETY: Validated non-null and aligned.
        let Some(desc) = (unsafe { checked_ref(p_root_signature_desc) }) else {
            write_error_blob(pp_error_blob, "null or misaligned root signature descriptor");
            return E_INVALIDARG;
        };

        // SAFETY: Caller guarantees valid pointer arrays referenced by `desc`.
        match unsafe { serialize_rts0_dxbc(desc) } {
            Ok(bytes) => {
                // SAFETY: `pp_blob` verified non-null and aligned above.
                unsafe { pp_blob.write(create_blob_com(bytes)) };
                S_OK
            }
            Err(reason) => {
                tracing::warn!(
                    reason,
                    version = desc.version,
                    num_params = desc.num_parameters,
                    num_samplers = desc.num_static_samplers,
                    flags = format_args!("{:#x}", desc.flags),
                    "D3D12SerializeVersionedRootSignature failed"
                );
                write_error_blob(pp_error_blob, reason);
                E_INVALIDARG
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_host_eviction_reclaims_vm_config() {
        {
            let host = HleHostState::new();
            let _guard = host.activate();
            let mut words = [1u32; 8];
            assert_eq!(
                // SAFETY: Valid 32-byte aligned config block.
                unsafe { D3D12ConfigureVirtualMemoryX(words.as_mut_ptr().cast()) },
                S_OK
            );
            assert!(last_virtual_memory_config().is_some());
        }
        assert!(prune_dead_vm_config_hosts() >= 1);
    }
}
