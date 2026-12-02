//! The split and the paired form of one console wave64 program, each from its own entry point,
//! against a 64-lane reference of what the console's wave stores.

use super::*;

/// One form of a program: its name, what its entry point gives, and the threads its host
/// group is to have.
pub(super) type Form = (
    &'static str,
    Result<(HostShader, Option<u32>), crate::ShaderError>,
    u32,
);

/// `native` in the paired form and, when `split`, in the split form (a console wave in two host
/// waves of 32 lanes, which exchange what the wave shares), each asked for by name: `emit`'s
/// ladder of forms picks one of them itself, which is no control. The paired form comes first,
/// so that a caller stopping at the first form that goes wrong never leaves it unjudged for a
/// fault of the split form.
pub(super) fn forms(native: &NativeProgram, split: bool) -> Vec<Form> {
    let StageIo::Cs(cs) = native.io else {
        unreachable!()
    };
    let threads = cs.threads.iter().product::<u32>();
    let p = crate::spill::build(native).expect("build");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut forms = vec![(
        "paired",
        crate::emit::paired(&c, native, &p, false),
        threads / 2,
    )];
    if split {
        let shader = if threads == 64 {
            // (one console wave: the branches around what its halves exchange go wave-wide)
            crate::emit::widen(&c, native, &p, false, false)
        } else {
            (|| {
                let st = structure::structure(&p)?;
                let io = io::raise(&p, native)?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
                crate::emit::emit_program(&c, native, &p, &st, &io, &res)
            })()
        };
        forms.push(("split", shader, threads));
    }
    lower::TEST_HOST_WAVE.set(was);
    forms
}

/// Both [`forms`] of `native` must come out for 32-lane waves, the split one in a host group
/// of the console's threads and the paired one in half as many, pass `dxil.dll` when it is
/// there, and store what `expected` gives for each case's root constants `s0`, `s1` on every
/// device that runs 32-lane waves (none: a line, as elsewhere).
pub(super) fn differential(
    native: &NativeProgram,
    cases: &[[u32; 2]],
    expected: impl Fn([u32; 2]) -> Vec<u32>,
) {
    let forms = forms(native, true);
    let wants: Vec<Vec<u32>> = cases.iter().map(|&case| expected(case)).collect();
    let dwords = wants[0].len() as u32;
    let mut validator =
        validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let hosts = wave32_hosts();
    if hosts.is_empty() {
        eprintln!("no device with 32-lane waves; translated and validated only");
    }
    for (form, result, group) in forms {
        let (shader, wave) = result.unwrap_or_else(|e| panic!("the {form} form: {e}"));
        assert_eq!(wave, Some(32), "the {form} form's waves");
        assert_eq!(host_threads(&shader), group, "the {form} form's host group");
        if let Some(v) = &mut validator {
            v.validate(&mut shader.dxil.clone())
                .unwrap_or_else(|e| panic!("the {form} form: DXIL validation failed: {e:?}"));
        }
        for (device, host) in &hosts {
            let outs = match on_host_each(device, host, &shader, cases, dwords, [1, 1, 1]) {
                Ok(outs) => outs,
                Err(e) if *device == "hardware" => {
                    panic!("the hardware device does not take the {form} form: {e}")
                }
                Err(_) => continue,
            };
            for ((case, got), want) in cases.iter().zip(&outs).zip(&wants) {
                if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
                    panic!(
                        "the {form} form on {device}, s0 {:#x}, s1 {:#x}: dword {at} is {:#x}, \
                         the console's {:#x}",
                        case[0], case[1], got[at], want[at]
                    );
                }
            }
            eprintln!(
                "ran on {device}: the {form} form stores the console wave's {dwords} dwords in \
                 each of {} cases",
                cases.len()
            );
        }
    }
}

/// The threads of `shader`'s host group (`PSV0`'s runtime info, version 2).
pub(super) fn host_threads(shader: &HostShader) -> u32 {
    let dxil = dxbc::Container::parse(&shader.dxil).expect("container");
    let psv = dxil.part(dxbc::FourCC::PSV0).expect("PSV0").data;
    [40, 44, 48]
        .iter()
        .map(|&at| dxbc::u32_at(psv, at).expect("thread counts"))
        .product()
}
