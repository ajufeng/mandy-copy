//! A NaN check over a derived float and an independent raw float. Each thread stores
//! the original first input word or the independently selected marker at its own address.

use super::*;
use crate::emit::{TranslationForms, with_translation_forms};
use crate::emit::valu_tests::vop3_mod;

const SHAPE: [u32; 3] = [32, 1, 1];
const MARKER: u32 = 17;

fn adapter(host: &Host) -> String {
    use windows::Win32::Graphics::Dxgi::*;
    // SAFETY: only queries the adapter of this already-created test device.
    unsafe {
        let luid = host.device.GetAdapterLuid();
        let desc = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(luid))
            .and_then(|a| a.GetDesc1()).expect("test adapter description");
        let name = String::from_utf16_lossy(&desc.Description);
        format!("{} {:08x}:{:08x}", name.trim_end_matches(char::from(0)), luid.HighPart, luid.LowPart)
    }
}

#[derive(Debug, Clone, Copy)]
enum Producer { Saturate, MaxOne, MinOne, Signed, Unsigned, TwoUnknown }

fn program_pair(producer: Producer) -> [HostShader; 2] {
    let src = vgpr(4) as u16;
    let other = vgpr(5) as u16;
    let out = vgpr(7) as u16;
    let mut body = vec![
        0x7E00_0200 | 4 << 17 | 2, // v4 = s2
        0x7E00_0200 | 5 << 17 | 3, // v5 = s3
    ];
    match producer {
        Producer::Saturate => body.extend(vop3_mod(0x110, 7, src, src, 0, 0, 0, 0, true)),
        Producer::MaxOne | Producer::MinOne => {
            let op = if matches!(producer, Producer::MaxOne) { 0x110 } else { 0x10F };
            body.extend(vop3_mod(op, 7, src, 242, 0, 0, 0, 0, false)); // inline +1
        }
        Producer::Signed | Producer::Unsigned => {
            let op = if matches!(producer, Producer::Signed) { 5 } else { 6 };
            body.push(0x7E00_0000 | 7 << 17 | op << 9 | u32::from(src));
        }
        Producer::TwoUnknown => body.extend(vop3_mod(0x110, 7, src, other, 0, 0, 0, 0, false)),
    }
    // v_cmp_u_f32 s22, v7, v5; v_cndmask_b32 v2, v4, 17, s22.
    let compared = if matches!(producer, Producer::TwoUnknown) { 0x80 } else { other };
    body.extend(vop3_mod(0x008, 22, out, compared, 0x80, 0, 0, 0, false));
    body.extend(vop3_mod(0x101, 2, src, inline(MARKER) as u16, 22, 0, 0, 0, false));
    let native = program(SHAPE, 0, &body);
    [false, true].map(|known_non_nan| {
        let bits = lower::TEST_RDNA.replace(Some(crate::emit::rdna::ALL));
        let exact = lower::TEST_NAN_EXACT.replace(Some(true));
        let shader = with_translation_forms(TranslationForms { known_non_nan, ..Default::default() }, || {
            translate(&native, 0).expect("translate generated compute program")
        });
        lower::TEST_RDNA.set(bits);
        lower::TEST_NAN_EXACT.set(exact);
        shader
    })
}

#[test]
fn known_non_nan_changes_only_proven_classifications() {
    for producer in [Producer::Saturate, Producer::MaxOne, Producer::MinOne, Producer::Signed, Producer::Unsigned] {
        let [original, variant] = program_pair(producer);
        assert_ne!(original.dxil, variant.dxil, "{producer:?} still emits its NaN check");
    }
    let [original, variant] = program_pair(Producer::TwoUnknown);
    assert_eq!(original.dxil, variant.dxil, "two arbitrary inputs may both be NaN");
}

#[test]
fn known_non_nan_preserves_every_output_word() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let grid = [3, 2, 1];
    let cases = [
        [0, 1], [0x8000_0000, 0], [1, 0x8000_0001], [0x7F80_0000, 0xFF80_0000],
        [0x7F80_0042, 0], [0xFFC1_2345, 0x8000_0000], [0, 0xFF80_0099], [0x7FC1_0033, 0x7FA5_4321],
    ];
    for warp in [false, true] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(reason) => {
                eprintln!("skipping unavailable compute device (warp={warp}): {reason}");
                continue;
            }
        };
        eprintln!("NaN classification output equivalence warp={warp} adapter={}", adapter(&host));
        for producer in [Producer::Saturate, Producer::MinOne, Producer::MaxOne, Producer::Signed,
            Producer::Unsigned, Producer::TwoUnknown] {
            let shaders = program_pair(producer);
            for words in cases {
                let nan = f32::from_bits(words[1]).is_nan()
                    && (!matches!(producer, Producer::TwoUnknown) || f32::from_bits(words[0]).is_nan());
                let value = if nan { MARKER } else { words[0] };
                let mut want = expected(SHAPE, grid, 0, false);
                for r in want.chunks_exact_mut(4) { r[2] = value; }
                for shader in &shaders {
                    assert!(run_constants(&host, shader, grid, 0, words) == want, "{producer:?}, {words:x?}, warp={warp}");
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a quiet hardware device for paired GPU timestamps"]
fn known_non_nan_gpu_times() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).expect("SM 6.6 hardware device");
    eprintln!("NaN classification GPU timing adapter={}", adapter(&host));
    let shaders = program_pair(Producer::MaxOne);
    let grid = [1024, 1, 1];
    let mut want = expected(SHAPE, grid, 0, false);
    let words = [0x7F82_0042, 0x8000_0000];
    for r in want.chunks_exact_mut(4) { r[2] = words[0]; }
    for round in 0..9 {
        let mut us = [0.0; 2];
        for index in [round % 2, 1 - round % 2] {
            crate::emit::host::TIME_REPEATS.set(Some((48, 0.0)));
            let out = run_constants(&host, &shaders[index], grid, 0, words);
            let (_, time) = crate::emit::host::TIME_REPEATS.take().unwrap();
            assert!(out == want);
            us[index] = time;
        }
        eprintln!("NaN predicate round={round} original_us={:.3} candidate_us={:.3}", us[0], us[1]);
    }
}
