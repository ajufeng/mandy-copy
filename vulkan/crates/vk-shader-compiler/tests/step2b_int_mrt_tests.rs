//! Clean-room unit regression tests for PSO-driven Fragment integer MRT masks
//! (`SpecializationKey::uint_mrt_mask` / `sint_mrt_mask`) ensuring raw native RDNA2 PS blobs
//! (without DXBC `OSG1`) emit matching `OpTypeVector %u32 4` / `OpTypeVector %i32 4` fragment
//! outputs instead of `FLOAT` (fixing `VK_FORMAT_R32G32_UINT` numeric type mismatch warnings).

use vk_shader_compiler::compile_bytes;
use vk_spv_ir::{ShaderStage, TargetCaps, WaveSize};

/// Encodes minimal raw native RDNA2 Fragment shader (no DXBC/OSG1 header):
///   v_mov_b32 v0, 17
///   v_mov_b32 v1, 42
///   exp mrt0 v0, v1, off, off done vm
///   s_endpgm
fn raw_ps_r32g32_export_bytes() -> Vec<u8> {
    let words: [u32; 5] = [
        0x7E00_0291, // v_mov_b32 v0, 17 (inline int 0x80 + 17 = 0x91)
        0x7E02_02AA, // v_mov_b32 v1, 42 (inline int 0x80 + 42 = 0xAA)
        0xF800_1803, // exp mrt0 v0, v1, off, off done vm (en=0x3, target=0, done=1, vm=1)
        0x0000_0100, // vsrc0=v0, vsrc1=v1
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Encodes compressed 2x16-bit packed integer `exp mrt0 v0, v1, off, off compr done vm`
/// using runtime root SGPRs (`s0`, `s1`) so constant folding cannot elide the 16-bit unpack shifts
/// (`decode_exp` maps `vsrcs[0] = w1[7:0]` -> R/G and `vsrcs[1] = w1[15:8]` -> B/A when `compr=1`).
fn raw_ps_compressed_int_export_bytes() -> Vec<u8> {
    let words: [u32; 5] = [
        0x7E00_0200, // v_mov_b32 v0, s0 (runtime SGPR 0)
        0x7E02_0201, // v_mov_b32 v1, s1 (runtime SGPR 1)
        0xF800_1C0F, // exp mrt0 v0, v1, off, off compr done vm (en=0xF, compr=1, done=1, vm=1)
        0x0000_0100, // vsrc0=v0 (bits 7:0), vsrc1=v1 (bits 15:8)
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn spirv_contains_opcode(spirv: &[u32], target_op: u16) -> bool {
    let mut i = 5usize;
    while i < spirv.len() {
        let word = spirv[i];
        let wc = (word >> 16) as usize;
        let op = (word & 0xFFFF) as u16;
        if wc == 0 || i + wc > spirv.len() {
            break;
        }
        if op == target_op {
            return true;
        }
        i += wc;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputElemKind {
    Float32,
    Uint32,
    Sint32,
}

/// Inspects a compiled SPIR-V binary and returns the scalar element type of the `StorageClass::Output`
/// variable decorated with `Location == target_loc`.
fn inspect_output_location_elem_type(spirv: &[u32], target_loc: u32) -> Option<OutputElemKind> {
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const DECO_LOCATION: u32 = 30;
    const STORAGE_OUTPUT: u32 = 3;

    let mut scalar_kinds = std::collections::HashMap::<u32, OutputElemKind>::new();
    let mut vec_elem = std::collections::HashMap::<u32, u32>::new();
    let mut ptr_pointee = std::collections::HashMap::<u32, u32>::new();
    let mut output_vars = std::collections::HashMap::<u32, u32>::new();
    let mut locations = std::collections::HashMap::<u32, u32>::new();

    let mut i = 5usize;
    while i < spirv.len() {
        let word = spirv[i];
        let wc = (word >> 16) as usize;
        let op = (word & 0xFFFF) as u16;
        if wc == 0 || i + wc > spirv.len() {
            break;
        }
        match op {
            OP_TYPE_INT if wc >= 4 => {
                let id = spirv[i + 1];
                let width = spirv[i + 2];
                let signedness = spirv[i + 3];
                if width == 32 {
                    scalar_kinds.insert(
                        id,
                        if signedness == 0 {
                            OutputElemKind::Uint32
                        } else {
                            OutputElemKind::Sint32
                        },
                    );
                }
            }
            OP_TYPE_FLOAT if wc >= 3 => {
                let id = spirv[i + 1];
                let width = spirv[i + 2];
                if width == 32 {
                    scalar_kinds.insert(id, OutputElemKind::Float32);
                }
            }
            OP_TYPE_VECTOR if wc >= 4 => {
                vec_elem.insert(spirv[i + 1], spirv[i + 2]);
            }
            OP_TYPE_POINTER if wc >= 4 => {
                ptr_pointee.insert(spirv[i + 1], spirv[i + 3]);
            }
            OP_VARIABLE if wc >= 4 && spirv[i + 3] == STORAGE_OUTPUT => {
                output_vars.insert(spirv[i + 2], spirv[i + 1]);
            }
            OP_DECORATE if wc >= 4 && spirv[i + 2] == DECO_LOCATION => {
                locations.insert(spirv[i + 1], spirv[i + 3]);
            }
            _ => {}
        }
        i += wc;
    }

    for (&var_id, &ptr_ty) in &output_vars {
        if locations.get(&var_id) == Some(&target_loc) {
            let pointee = *ptr_pointee.get(&ptr_ty)?;
            let elem_ty = *vec_elem.get(&pointee).unwrap_or(&pointee);
            return scalar_kinds.get(&elem_ty).copied();
        }
    }
    None
}

#[test]
fn raw_ps_emits_float_uint_or_sint_output_matching_specialization_masks() {
    let caps = TargetCaps::default();
    let raw_ps = raw_ps_r32g32_export_bytes();

    // 1. Default masks (0, 0) -> FLOAT output at Location 0.
    let key_float = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let spv_float = compile_bytes(&raw_ps, &caps, None, Some(&key_float))
        .expect("compile float PS");
    assert_eq!(
        inspect_output_location_elem_type(&spv_float.spirv, 0),
        Some(OutputElemKind::Float32)
    );

    // 2. uint_mrt_mask = 1 << 0 (e.g. VK_FORMAT_R32G32_UINT) -> UINT output at Location 0.
    let mut key_uint = key_float.clone();
    key_uint.uint_mrt_mask = 1 << 0;
    let spv_uint = compile_bytes(&raw_ps, &caps, None, Some(&key_uint))
        .expect("compile UINT PS");
    assert_eq!(
        inspect_output_location_elem_type(&spv_uint.spirv, 0),
        Some(OutputElemKind::Uint32)
    );

    // 3. sint_mrt_mask = 1 << 0 (e.g. VK_FORMAT_R32G32_SINT) -> SINT output at Location 0.
    let mut key_sint = key_float.clone();
    key_sint.sint_mrt_mask = 1 << 0;
    let spv_sint = compile_bytes(&raw_ps, &caps, None, Some(&key_sint))
        .expect("compile SINT PS");
    assert_eq!(
        inspect_output_location_elem_type(&spv_sint.spirv, 0),
        Some(OutputElemKind::Sint32)
    );

    // 4. All three specialization digests must be strictly distinct (no cache aliasing!).
    assert_ne!(key_float.digest(), key_uint.digest());
    assert_ne!(key_float.digest(), key_sint.digest());
    assert_ne!(key_uint.digest(), key_sint.digest());

    // 5. Overlapping uint_mrt_mask and sint_mrt_mask must be rejected by SpecializationKey::validate.
    let mut key_bad = key_float.clone();
    key_bad.uint_mrt_mask = 0x1;
    key_bad.sint_mrt_mask = 0x1;
    assert!(key_bad.validate(&caps).is_err());

    // 6. Compressed integer MRT export (`compr`) compiles cleanly for both UINT and SINT
    //    and unpacks packed 2x16-bit halves (`OpShiftRightLogical` for UINT, `OpShiftRightArithmetic` for SINT).
    const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
    const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    let raw_compr = raw_ps_compressed_int_export_bytes();
    let spv_compr_u = compile_bytes(&raw_compr, &caps, None, Some(&key_uint))
        .expect("compile compressed UINT PS");
    assert_eq!(
        inspect_output_location_elem_type(&spv_compr_u.spirv, 0),
        Some(OutputElemKind::Uint32)
    );
    assert!(
        spirv_contains_opcode(&spv_compr_u.spirv, OP_SHIFT_RIGHT_LOGICAL),
        "compressed UINT export must unpack high 16-bit lane via OpShiftRightLogical"
    );
    let spv_compr_i = compile_bytes(&raw_compr, &caps, None, Some(&key_sint))
        .expect("compile compressed SINT PS");
    assert_eq!(
        inspect_output_location_elem_type(&spv_compr_i.spirv, 0),
        Some(OutputElemKind::Sint32)
    );
    assert!(
        spirv_contains_opcode(&spv_compr_i.spirv, OP_SHIFT_RIGHT_ARITHMETIC),
        "compressed SINT export must sign-extend 16-bit lanes via OpShiftRightArithmetic"
    );
}
