//! Clean-room unit tests for DXBC `RTS0` Xbox console root-signature SGPR layout (`s8` / `s4`).

use vk_d3d12x::root_sig_layout::{
    CONSOLE_COMPUTE_ROOT_BASE_SGPR, CONSOLE_GRAPHICS_ROOT_BASE_SGPR, RootSigLayout,
    resolve_param_sgpr_offset,
};

fn build_synthetic_dxbc_rts0(params: &[(u32, u32)]) -> Vec<u8> {
    // Minimal RTS0 v1.0 header: version(1), num_params, params_off(24), num_samplers(0),
    // samplers_off(0), flags(0).
    let mut rts0 = Vec::new();
    let num_params = params.len() as u32;
    let params_off = 24u32;
    rts0.extend_from_slice(&1u32.to_le_bytes());
    rts0.extend_from_slice(&num_params.to_le_bytes());
    rts0.extend_from_slice(&params_off.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes());

    let mut data_off = params_off + num_params * 12;
    let mut payloads = Vec::new();
    for &(ptype, num_consts) in params {
        rts0.extend_from_slice(&ptype.to_le_bytes());
        rts0.extend_from_slice(&0u32.to_le_bytes()); // shader_visibility = ALL
        rts0.extend_from_slice(&data_off.to_le_bytes());
        if ptype == 1 {
            // 32-bit constants payload: shader_reg, reg_space, num_32bit_values
            payloads.extend_from_slice(&0u32.to_le_bytes());
            payloads.extend_from_slice(&0u32.to_le_bytes());
            payloads.extend_from_slice(&num_consts.to_le_bytes());
            data_off += 12;
        } else {
            payloads.extend_from_slice(&0u32.to_le_bytes());
            payloads.extend_from_slice(&0u32.to_le_bytes());
            data_off += 8;
        }
    }
    rts0.extend_from_slice(&payloads);

    // Wrap in minimal DXBC container with 1 chunk (`RTS0`).
    let mut dxbc = Vec::new();
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]); // digest
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // version
    let chunk_off = 36u32;
    let total_size = chunk_off + 8 + rts0.len() as u32;
    dxbc.extend_from_slice(&total_size.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // chunk_count = 1
    dxbc.extend_from_slice(&chunk_off.to_le_bytes());
    dxbc.extend_from_slice(b"RTS0");
    dxbc.extend_from_slice(&(rts0.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&rts0);
    dxbc
}

#[test]
fn console_rts0_packs_tables_constants_and_descriptors_from_s8_and_s4() {
    // Param 0: DescriptorTable (1 dw)
    // Param 1: 32BitConstants (3 dw)
    // Param 2: RootCBV (2 dw)
    // Param 3: DescriptorTable (1 dw)
    let blob = build_synthetic_dxbc_rts0(&[(0, 0), (1, 3), (2, 0), (0, 0)]);
    let layout = RootSigLayout::parse(&blob).expect("synthetic RTS0 must parse");

    assert_eq!(layout.param_dwords, vec![1, 3, 2, 1]);
    assert_eq!(layout.gfx_offsets, vec![8, 9, 12, 14]);
    assert_eq!(layout.cmp_offsets, vec![4, 5, 8, 10]);

    // Console mode resolves Graphics from s8 and Compute from s4.
    assert_eq!(
        resolve_param_sgpr_offset(true, false, Some(&layout), 0, 4),
        CONSOLE_GRAPHICS_ROOT_BASE_SGPR
    );
    assert_eq!(
        resolve_param_sgpr_offset(true, false, Some(&layout), 2, 4),
        12
    );
    assert_eq!(
        resolve_param_sgpr_offset(true, true, Some(&layout), 0, 4),
        CONSOLE_COMPUTE_ROOT_BASE_SGPR
    );
    assert_eq!(
        resolve_param_sgpr_offset(true, true, Some(&layout), 3, 4),
        10
    );

    // PC/unit-test mode preserves fixed s0 stride-4 layout.
    assert_eq!(
        resolve_param_sgpr_offset(false, false, Some(&layout), 0, 4),
        0
    );
    assert_eq!(
        resolve_param_sgpr_offset(false, false, Some(&layout), 2, 4),
        8
    );
}
