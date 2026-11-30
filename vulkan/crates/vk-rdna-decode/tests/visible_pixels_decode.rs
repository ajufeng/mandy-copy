//! Clean-room unit tests for FSPX/FSSM prologue stripping and Xbox PSO Blob B decoding.

use vk_rdna_decode::{
    WaveSize, decode_blob_b, inspect_native_shader, strip_native_rdna2_prologue,
};

#[test]
fn strip_native_prologue_handles_24b_and_36b_variants() {
    // 24-byte 2-record VOP3 `0x180` hash-carrier prologue (`0x03FE0000` / `0x03FF0000`).
    let mut blob24 = Vec::new();
    for w in [
        0xD580_0000u32,
        0x03FE_0000u32,
        0x1111_2222u32,
        0xD580_0001u32,
        0x03FF_0000u32,
        0x3333_4444u32,
        0xBF81_0000u32, // actual body: s_endpgm
    ] {
        blob24.extend_from_slice(&w.to_le_bytes());
    }
    let stripped24 = strip_native_rdna2_prologue(&blob24);
    assert_eq!(stripped24.len(), 4);
    assert_eq!(stripped24, &0xBF81_0000u32.to_le_bytes());

    // 36-byte 3-record VOP3 `0x180` hash-carrier prologue.
    let mut blob36 = Vec::new();
    for w in [
        0xD580_0000u32,
        0x03FE_0100u32,
        0xAAAA_BBBBu32,
        0xD580_0001u32,
        0x03FE_0100u32,
        0xCCCC_DDDDu32,
        0xD580_0002u32,
        0x03FE_0100u32,
        0xEEEE_FFFFu32,
        0xBF80_0001u32, // body word 0
        0xBF81_0000u32, // body word 1
    ] {
        blob36.extend_from_slice(&w.to_le_bytes());
    }
    let stripped36 = strip_native_rdna2_prologue(&blob36);
    assert_eq!(stripped36.len(), 8);
    assert_eq!(&stripped36[0..4], &0xBF80_0001u32.to_le_bytes());

    // Plain RDNA2 without prologue passes through untouched.
    let plain = 0xBF81_0000u32.to_le_bytes();
    assert_eq!(strip_native_rdna2_prologue(&plain), &plain);
}

#[test]
fn decode_blob_b_parses_formats_topology_and_input_elements() {
    let mut blob = vec![0u8; 0x50];
    blob[0x10] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    blob[0x11] = 10; // DXGI_FORMAT_R16G16B16A16_FLOAT
    blob[0x1C..0x20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    blob[0x24] = 40; // DXGI_FORMAT_D32_FLOAT
    blob[0x25] = 2; // rt_count
    blob[0x26] = 3; // triangle topology type
    blob[0x28] = 4; // sample_count
    blob[0x4C..0x50].copy_from_slice(&1u32.to_le_bytes()); // 1 input element

    let sem = b"POSITION\0";
    blob.extend_from_slice(&(sem.len() as u32).to_le_bytes());
    blob.extend_from_slice(sem);
    blob.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
    blob.extend_from_slice(&6u32.to_le_bytes()); // DXGI_FORMAT_R32G32B32_FLOAT
    blob.extend_from_slice(&0u32.to_le_bytes()); // input_slot
    blob.extend_from_slice(&0u32.to_le_bytes()); // aligned_byte_offset
    blob.extend_from_slice(&0u32.to_le_bytes()); // classification
    blob.extend_from_slice(&0u32.to_le_bytes()); // step_rate

    let st = decode_blob_b(&blob).expect("valid Blob B must decode");
    assert_eq!(st.rt_count, 2);
    assert_eq!(st.rtv_formats[0], 28);
    assert_eq!(st.rtv_formats[1], 10);
    assert_eq!(st.dsv_format, 40);
    assert_eq!(st.topology_type, 3);
    assert_eq!(st.sample_count, 4);
    assert_eq!(st.elements.len(), 1);
    assert_eq!(st.elements[0].name, "POSITION");
    assert_eq!(st.elements[0].dxgi_format, 6);

    // Truncated header rejected cleanly.
    assert!(decode_blob_b(&blob[..0x20]).is_none());
}

#[test]
fn inspect_native_shader_detects_wave64_and_swappc() {
    // Plain Wave32 `s_endpgm`: Wave32, no swappc.
    let w32 = 0xBF81_0000u32.to_le_bytes();
    assert_eq!(inspect_native_shader(&w32), (WaveSize::Wave32, false));

    // `s_and_saveexec_b64 s[0:1], s[2:3]` (SOP1 `0xBE80_2402` -> Wave64 marker) + `s_endpgm`.
    let mut w64 = Vec::new();
    for w in [0xBE80_2402u32, 0xBF81_0000u32] {
        w64.extend_from_slice(&w.to_le_bytes());
    }
    assert_eq!(inspect_native_shader(&w64), (WaveSize::Wave64, false));

    // `s_swappc_b64 s[0:1], s[2:3]` (SOP1 opcode 0x21 -> `0xBE80_2102`) + `s_endpgm`.
    let mut swappc = Vec::new();
    for w in [0xBE80_2102u32, 0xBF81_0000u32] {
        swappc.extend_from_slice(&w.to_le_bytes());
    }
    assert_eq!(inspect_native_shader(&swappc), (WaveSize::Wave32, true));
}
