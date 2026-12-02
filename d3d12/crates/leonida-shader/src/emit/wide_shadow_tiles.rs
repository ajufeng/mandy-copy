//! Widens the screen-space shadow tile lists of Series X retail 1.0.2.1.

use crate::ShaderError;
use crate::native::{HwStage, NativeProgram};

#[derive(Clone, Copy)]
enum LayoutEdit {
    Write,
    ReadScalar,
    ReadVector,
}

use LayoutEdit::{ReadScalar, ReadVector, Write};

// The 16-bit tile coordinate comes before the 16 bits of shadow flags.
// A 9/7 X/Y split covers an 8192x2048 scene at 16 pixels per tile.
const SHADERS: &[(u128, LayoutEdit, usize)] = &[
    (0x4cd054fb6dd4c0171b9b10f1e5126d0e, Write, 0x1068),
    (0xbf669653117574b9a814f1d5bf88c9fc, Write, 0x1058),
    (0xc143868fdbb12d366ee2e01f76e4593d, ReadScalar, 0x00c8),
    (0x66c26c6cbf8787eef15c5926f0bd6f91, ReadScalar, 0x00c8),
    (0x5e9fcef8720eceee9ccd9aa1ee0b1a8a, ReadScalar, 0x00d0),
    (0x1ed7e377d2f4696247fc0ae25b9d0cbc, ReadScalar, 0x00d0),
    (0xc50e8d3d5edda2655e8d0b8a6ea28049, ReadScalar, 0x00c8),
    (0x80fc24c85c813dec7ee633d1ce451293, ReadScalar, 0x00d0),
    (0x83a4b028c7b76fed8d4f68b9717ba901, ReadScalar, 0x00c8),
    (0xf7781f7ec21aba9cc2d6a76f79ed98a7, ReadScalar, 0x00c8),
    (0x7396cccca7eecbbba3e84e1a6ca79e65, ReadScalar, 0x00c8),
    (0x39d2983b3f1a41e093907e218a8d1177, ReadScalar, 0x00cc),
    (0x4940669946a742e3391d724f421fcbc7, ReadScalar, 0x00cc),
    (0x96145550a0c67e48d3e75f0b06011f7e, ReadScalar, 0x00d4),
    (0xf61b48e9df3a10ae2d4fc15fab3c3067, ReadScalar, 0x00d0),
    (0x77510107217bb5ff15b06a510ed1ea3c, ReadScalar, 0x00cc),
    (0xe387b84fdc0cf22389a6f89195b72176, ReadScalar, 0x00d4),
    (0x68bf77351adc9d64acb745b22d0be9d3, ReadScalar, 0x00cc),
    (0xd25017ba71c7e190bd130a18ea278f93, ReadScalar, 0x00cc),
    (0x9055bac81c0a41bb9c01369c52a78e2d, ReadScalar, 0x00cc),
    (0x7b523821b80616110b9c4fb87f30359e, ReadScalar, 0x00cc),
    (0xb869670766fae914b3f6dc75388a9da9, ReadVector, 0x00f0),
    (0x0bd2422c36a7f49aeb5431e75809be59, ReadScalar, 0x00cc),
    (0x61817dce4fa7f8fa8e16633c4f3b605c, ReadVector, 0x00f0),
    (0x7e9f4d75149c5673624656daa620e24b, ReadScalar, 0x00ec),
    (0xb0e8dc468c126be7fb590f9351e1eeea, ReadScalar, 0x00ec),
    (0xa62d11a6bef57571a1ab8e73e10c470b, ReadScalar, 0x00f8),
    (0x2b0e7e48c95b73f6783a261cb172ba92, ReadScalar, 0x00f0),
    (0x9dd5b69273710bd8f0f65c96d3b9e886, ReadScalar, 0x00e0),
    (0x307c85a98da880f25de6f5210506df05, ReadScalar, 0x00ec),
    (0x89db99696fc99a870da2b1c2491463d5, ReadScalar, 0x00ec),
    (0x9ee0d6f8fd87f7de5b7823ff4eac8989, ReadScalar, 0x00f8),
    (0xbb600289cbf42b0a5e98cd9cbeb14044, ReadScalar, 0x00f0),
    (0xe31db7cdb04110ddc674fd0ced8e18ae, ReadScalar, 0x00e0),
];

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn enable() {
    ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn on() -> bool {
    ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) fn rewrite(digest: [u8; 16], native: &mut NativeProgram) -> Result<(), ShaderError> {
    let digest = u128::from_be_bytes(digest);
    let Some(&(_, edit, offset)) = SHADERS.iter().find(|&&(known, _, _)| known == digest) else {
        return Ok(());
    };
    let words: &[(usize, u32, u32)] = match edit {
        // Shift Y by nine when writing the tile list.
        Write => &[(0, 0x3404_0488, 0x3404_0489)],
        // The scalar BFE literals encode width in bits 16..23 and start in bits 0..5.
        ReadScalar => &[
            (4, 0x0008_0000, 0x0009_0000),
            (12, 0x0008_0008, 0x0007_0009),
        ],
        // The vector BFE has separate inline start and width operands.
        ReadVector => &[
            (4, 0x0221_0100, 0x0225_0100),
            (12, 0x0221_1100, 0x021d_1300),
        ],
    };
    if native.stage != HwStage::Cs
        || !words.iter().all(|&(at, before, _)| {
            native.code.get(offset + at..offset + at + 4) == Some(&before.to_le_bytes())
        })
    {
        return Err(ShaderError::Malformed(
            "wide shadow tile patch did not match the compute program",
        ));
    }
    for &(at, _, after) in words {
        native.code[offset + at..offset + at + 4].copy_from_slice(&after.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(digest: u128, words: &[u32]) -> (NativeProgram, usize) {
        let &(_, _, offset) = SHADERS.iter().find(|entry| entry.0 == digest).unwrap();
        let mut code = vec![0; offset];
        code.extend(words.iter().flat_map(|word| word.to_le_bytes()));
        (
            NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 32,
                layout: Vec::new(),
                used: Vec::new(),
                io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                    rsrc2: 0,
                    threads: [16, 16, 1],
                }),
                code,
            },
            offset,
        )
    }

    fn word(native: &NativeProgram, offset: usize) -> u32 {
        u32::from_le_bytes(native.code[offset..offset + 4].try_into().unwrap())
    }

    fn inline_constant(operand: u32) -> u32 {
        (operand & 0x1ff) - 0x80
    }

    #[test]
    fn shadow_lists_address_the_full_ultrawide_scene() {
        let writers: &[u128] = &[
            0x4cd054fb6dd4c0171b9b10f1e5126d0e,
            0xbf669653117574b9a814f1d5bf88c9fc,
        ];
        let scalar = 0xc143868fdbb12d366ee2e01f76e4593d_u128;
        let vector = 0xb869670766fae914b3f6dc75388a9da9_u128;
        let (mut raster, r) = program(
            scalar,
            &[0x9388_ff07, 0x0008_0000, 0x938a_ff07, 0x0008_0008],
        );
        let (mut rt, t) = program(
            vector,
            &[0xd548_0003, 0x0221_0100, 0xd548_0007, 0x0221_1100],
        );
        rewrite(scalar.to_be_bytes(), &mut raster).unwrap();
        rewrite(vector.to_be_bytes(), &mut rt).unwrap();
        let scalar_field = |at| {
            let literal = word(&raster, r + at);
            (literal & 31, literal >> 16 & 0x7f)
        };
        let vector_field = |at| {
            let operands = word(&rt, t + at);
            (
                inline_constant(operands >> 9),
                inline_constant(operands >> 18),
            )
        };
        let extract = |packed, (start, width)| (packed >> start) & ((1_u32 << width) - 1);
        for &writer in writers {
            let (mut native, w) = program(writer, &[0x3404_0488, 0x3406_0690]);
            rewrite(writer.to_be_bytes(), &mut native).unwrap();
            let shift = inline_constant(word(&native, w));
            let flag_shift = inline_constant(word(&native, w + 4));
            for (x, y) in [(0, 0), (255, 89), (256, 89), (319, 89), (511, 127)] {
                let flags = 0xa55a_u32;
                let packed = flags << flag_shift | y << shift | x;
                assert_eq!(
                    (
                        extract(packed, scalar_field(4)),
                        extract(packed, scalar_field(12))
                    ),
                    (x, y)
                );
                assert_eq!(
                    (
                        extract(packed, vector_field(4)),
                        extract(packed, vector_field(12))
                    ),
                    (x, y)
                );
                assert_eq!(packed >> 16, flags);
            }
        }
    }

    #[test]
    fn a_changed_reader_is_refused_without_a_partial_rewrite() {
        let digest = 0xc143868fdbb12d366ee2e01f76e4593d_u128;
        let (mut native, r) = program(
            digest,
            &[0x9388_ff07, 0x0008_0000, 0x938a_ff07, 0x0008_0009],
        );
        assert!(rewrite(digest.to_be_bytes(), &mut native).is_err());
        assert_eq!(word(&native, r + 4), 0x0008_0000);
        assert_eq!(word(&native, r + 12), 0x0008_0009);
    }

    #[test]
    fn only_a_listed_shader_requires_the_expected_compute_stage() {
        let digest = 0xc143868fdbb12d366ee2e01f76e4593d_u128;
        let (mut native, _) = program(
            digest,
            &[0x9388_ff07, 0x0008_0000, 0x938a_ff07, 0x0008_0008],
        );
        native.stage = HwStage::Vs;
        let stock = native.code.clone();
        rewrite([0; 16], &mut native).unwrap();
        assert_eq!(native.code, stock);
        assert!(rewrite(digest.to_be_bytes(), &mut native).is_err());
        assert_eq!(native.code, stock);
    }
}
