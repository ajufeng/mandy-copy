//! Clean-room unit & regression tests for [`vk_present::frame_dump`] PNG encoding and
//! BGRA/RGBA captured-frame file output.

use ash::vk;
use vk_present::{
    CapturedFrame, SurfaceColorSpace, SurfaceExtent, encode_rgba8_png, write_captured_frame_png,
};

#[test]
fn encode_rgba8_png_produces_valid_png_chunks_and_dimensions() {
    let width = 3u32;
    let height = 2u32;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            rgba.extend_from_slice(&[(x * 80) as u8, (y * 120) as u8, 200, 255]);
        }
    }

    let png = encode_rgba8_png(width, height, &rgba).expect("PNG encoding must succeed");
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");

    // IHDR chunk starts at offset 8: length (4) + "IHDR" (4) + 13 payload bytes + CRC (4).
    assert_eq!(u32::from_be_bytes([png[8], png[9], png[10], png[11]]), 13);
    assert_eq!(&png[12..16], b"IHDR");
    assert_eq!(
        u32::from_be_bytes([png[16], png[17], png[18], png[19]]),
        width
    );
    assert_eq!(
        u32::from_be_bytes([png[20], png[21], png[22], png[23]]),
        height
    );
    assert_eq!(png[24], 8); // 8-bit depth
    assert_eq!(png[25], 6); // RGBA color type

    // Must terminate with zero-length IEND chunk.
    let end = png.len();
    assert_eq!(&png[end - 12..end - 4], b"\x00\x00\x00\x00IEND");
}

#[test]
fn encode_rgba8_png_rejects_zero_or_mismatched_buffers() {
    assert!(encode_rgba8_png(0, 4, &[]).is_err());
    assert!(encode_rgba8_png(4, 0, &[]).is_err());
    assert!(encode_rgba8_png(2, 2, &[0u8; 12]).is_err());
}

#[test]
fn write_captured_frame_png_swizzles_bgra_to_rgba_and_handles_multi_block_deflate() {
    // 200x100 RGBA = 80,100 filtered bytes -> spans two 65,535-byte stored DEFLATE blocks.
    let width = 200u32;
    let height = 100u32;
    let mut bgra = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..(width * height) {
        bgra.extend_from_slice(&[0x11, 0x22, 0x33, 0xFF]); // B=0x11, G=0x22, R=0x33, A=0xFF
    }
    let frame = CapturedFrame {
        frame_index: 42,
        extent: SurfaceExtent { width, height },
        format: vk::Format::B8G8R8A8_UNORM,
        color_space: SurfaceColorSpace::SdrSrgb,
        pixels: bgra,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "leonida_vk_frame_dump_test_{}",
        std::process::id()
    ));
    let out_path = tmp_dir.join("frame_000042.png");
    write_captured_frame_png(&frame, &out_path).expect("write PNG must succeed");

    let bytes = std::fs::read(&out_path).expect("PNG must exist on disk");
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");

    // Locate IDAT payload: IHDR ends at byte 8 + 4 + 4 + 13 + 4 = 33.
    assert_eq!(&bytes[37..41], b"IDAT");
    // Zlib header (2 bytes) + first stored DEFLATE block header (5 bytes) + filter byte (1 byte)
    // => first pixel RGBA begins at offset 41 + 2 + 5 + 1 = 49.
    assert_eq!(&bytes[49..53], &[0x33, 0x22, 0x11, 0xFF]);

    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_dir(&tmp_dir);
}

#[test]
fn write_captured_frame_png_rejects_unsupported_non_8bit_formats() {
    let frame = CapturedFrame {
        frame_index: 7,
        extent: SurfaceExtent { width: 4, height: 4 },
        format: vk::Format::R16G16B16A16_SFLOAT,
        color_space: SurfaceColorSpace::SdrSrgb,
        pixels: vec![0u8; 4 * 4 * 8],
    };
    let out_path = std::env::temp_dir().join(format!(
        "leonida_vk_frame_dump_unsupported_{}.png",
        std::process::id()
    ));
    let err = write_captured_frame_png(&frame, &out_path)
        .expect_err("non-8-bit formats must be rejected explicitly");
    assert!(err.contains("unsupported captured frame format"));
    assert!(!out_path.exists());
}
