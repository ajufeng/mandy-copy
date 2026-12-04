//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
pub(super) fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
pub(super) fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        mesh_compute: false,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        half_views: lowered.half_views,
        mesh_out: None,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        mesh_compute: false,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        half_views: Vec::new(),
        mesh_out: None,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `LEONIDA_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    whole_uav(shader, constants, 1).map(|out| out[0])
}

/// As [`on_the_card`], and gives the first `dwords` dwords of the UAV.
pub(super) fn whole_uav(shader: &HostShader, constants: [u32; 2], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0].clone())
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (issue #1243); the waves now take
/// their threads from a group counter. With `LEONIDA_THREAD_TICKET=0` (the old rounding) the
/// count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        let was = lower::TEST_THREAD_TICKET.replace(Some(ticket));
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        lower::TEST_THREAD_TICKET.set(was);
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

/// Lowers `body` as a console program of one 64-lane wave (or 32 when `wave64` is not set)
/// for a host of 32-lane waves, validates it and runs it there; each lane stores v3 to dword
/// v0 of the raw UAV. None where the host device does not run it.
fn permuted(body: &[u32], wave64: bool) -> Option<Vec<u32>> {
    let lanes = if wave64 { 64 } else { 32 };
    let mut words = body.to_vec();
    words.extend_from_slice(&[
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8002_0306, // buffer_store_dword v3, v6, s[8:11], 0 offen
    ]);
    let native = native_of(&words, wave64, lanes);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // The same program for a host of 64-lane waves lowers too.
    let wide = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower for 64-lane waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = wide.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed (64-lane waves)");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]))],
                views: &[View::RawUav(lanes)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][..lanes as usize].to_vec())
}

/// A wave64 `ds_bpermute_b32` permutes lanes 0..31 and 32..63 apart (RDNA 2 ISA, section
/// 10.4.4; upstream 0665a0e8, #573): v1 = ((lane & 31) << 2) + 0x103 with offset 12 drops the
/// high and sub-dword address bits and wraps inside each half (lanes 29..31 read 0..2, lanes
/// 61..63 read 32..34, lane 32 reads lane 35, not lane 3). Run in host waves of 32, the
/// program needs no exchange between them.
#[test]
fn a_wave64_backward_permute_stays_within_each_32_lane_half() {
    let body = [
        0x4A04_00FF,
        0x0000_4000, // v_add_nc_u32 v2, 0x4000, v0
        0x3602_009F, // v_and_b32 v1, 31, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x4A02_02FF,
        0x0000_0103, // v_add_nc_u32 v1, 0x103, v1
        0xDACC_000C,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
    ];
    let Some(got) = permuted(&body, true) else { return };
    let want: Vec<u32> = (0..64).map(|l| 0x4000 + ((l & !31) | ((l + 3) & 31))).collect();
    assert_eq!(got, want);
    eprintln!("ran on the hardware device: each half permuted on its own");
}

/// EXEC is per half too: with lanes 0..39 active, lanes 32..39 read upper-half lanes 40..47,
/// which are inactive, and get 0 although lower-half lanes 8..15 are active. Lanes 40..63
/// keep their v3.
#[test]
fn a_wave64_backward_permute_reads_exec_within_each_half() {
    let body = [
        0x4A04_00FF,
        0x0000_5000, // v_add_nc_u32 v2, 0x5000, v0
        0x4A06_00FF,
        0xCAFE_0000, // v_add_nc_u32 v3, 0xcafe0000, v0
        0x4A02_0088, // v_add_nc_u32 v1, 8, v0
        0x3602_029F, // v_and_b32 v1, 31, v1
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0xDACC_0000,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
    ];
    let Some(got) = permuted(&body, true) else { return };
    let want: Vec<u32> = (0..64)
        .map(|l| match l {
            0..32 => 0x5000 + ((l + 8) & 31),
            32..40 => 0,
            _ => 0xCAFE_0000 + l,
        })
        .collect();
    assert_eq!(got, want);
    eprintln!("ran on the hardware device: inactive lanes of the same half read 0");
}

/// A wave32 backward permute names lanes by bits 6:2 of the address: the high bits (0x100)
/// and sub-dword bits (+3) are dropped.
#[test]
fn a_wave32_backward_permute_drops_the_high_and_sub_dword_address_bits() {
    let body = [
        0x4A04_00FF,
        0x0000_3000, // v_add_nc_u32 v2, 0x3000, v0
        0x4A02_0088, // v_add_nc_u32 v1, 8, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x4A02_02FF,
        0x0000_0103, // v_add_nc_u32 v1, 0x103, v1
        0xDACC_0000,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2
    ];
    let Some(got) = permuted(&body, false) else { return };
    let want: Vec<u32> = (0..32).map(|l| 0x3000 + ((l + 8) & 31)).collect();
    assert_eq!(got, want);
}

/// One console wave of 64 threads with 512 bytes of LDS. The threads clear
/// the flag, then the threads below s0 raise it and read it back inside
/// their branch. Every thread stores the final flag plus one at its own
/// UAV offset. `second` adds another write in the branch after the read.
fn flag_program(second: Option<u32>) -> NativeProgram {
    let mut body = vec![
        0x7E12_0280, // v_mov_b32 v9, 0
    ];
    body.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 9)); // ds_write_b32 v9, v9
    let mut branch = vec![0x7E04_0281]; // v_mov_b32 v2, 1
    branch.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 2)); // ds_write_b32 v9, v2
    // (a scalar exit from the branch makes it blocks of their own, which only its lanes run)
    let mut rest = ds(DS_READ_B32, 3, 9, 0).to_vec(); // ds_read_b32 v3, v9
    if let Some(k) = second {
        rest.push(0x7E0C_02FF); // v_mov_b32 v6, lit
        rest.push(k);
        rest.extend_from_slice(&ds(DS_WRITE_B32, 0, 9, 6)); // ds_write_b32 v9, v6
    }
    branch.extend_from_slice(&[
        0xBF07_8001,                       // s_cmp_lg_u32 s1, 0
        0xBF85_0000 | rest.len() as u32, // s_cbranch_scc1 past the rest
    ]);
    branch.extend_from_slice(&rest);
    body.extend_from_slice(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | branch.len() as u32, // s_cbranch_execz past the branch
    ]);
    body.extend_from_slice(&branch);
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    body.extend_from_slice(&ds(DS_READ_B32, 5, 9, 0)); // ds_read_b32 v5, v9
    body.extend_from_slice(&[
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 1, // buffer_store_dword v5, v1, s[8:11], 0 offen
    ]);
    let mut native = native(&body);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// DS `op vdst, addr, data0` at offset 0.
const fn ds(op: u8, vdst: u8, addr: u8, data0: u8) -> [u32; 2] {
    [0x36 << 26 | (op as u32) << 18, (vdst as u32) << 24 | (data0 as u32) << 8 | addr as u32]
}

const DS_WRITE_B32: u8 = 0x0D;
const DS_READ_B32: u8 = 0x36;

/// The wave size `native` lowers to on a host of 32-lane waves.
fn flag_wave(native: &NativeProgram) -> Option<u32> {
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        mesh_compute: false,
    });
    lower::TEST_HOST_WAVE.set(was);
    lowered.expect("lower").wave_size
}

#[test]
fn a_branch_that_only_raises_an_lds_flag_runs_in_waves_of_32() {
    // a read that misses the other host wave's write changes nothing the branch leaves behind
    assert_eq!(flag_wave(&flag_program(None)), Some(32));
    // after the read the branch writes the flag again, with the same constant
    assert_eq!(flag_wave(&flag_program(Some(1))), Some(32));
}

#[test]
fn a_branch_that_writes_lds_two_different_values_keeps_64_lanes() {
    // a second value after the read: what the flag ends up holding depends on what was read
    assert_eq!(flag_wave(&flag_program(Some(2))), Some(64));
}

#[test]
fn both_host_waves_observe_the_lds_flag_after_the_join() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let native = flag_program(Some(1));
    let p = crate::spill::build(&native).expect("build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut validator) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        validator.validate(&mut dxil).expect("validate the split wave shader");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware adapter, skipping flag dispatches");
        return;
    };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output points at a feature structure of the specified size.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }
    .expect("query host wave sizes");
    if !waves.WaveOps.as_bool() || waves.WaveLaneCountMax != 32 {
        eprintln!("not a 32-lane host, skipping flag dispatches");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("create the split wave pipeline");
    for active in [0, 1, 31, 32, 33, 63, 64] {
        // Exercise both sides of the branch's scalar skip.
        for skip in [0, 1] {
            let mut ud = vec![0; shader.user_data_dwords() as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = [active, skip][d as usize];
                }
            }
            let out = host
                .dispatch(&root, &pso, &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                })
                .expect("dispatch the split wave pipeline");
            assert_eq!(out[0], [1 + u32::from(active != 0); 64], "{active} active lanes, skip {skip}");
        }
    }
    eprintln!("all 14 flag dispatches passed on a 32-lane hardware adapter");
}

/// The prefix of wave totals the console's structure builder computes: each console
/// wave of a 256-thread group writes its total (10 + its index) to LDS, then, under
/// `if (id >> 6 != 0)`, loops over the totals of the waves before it with lanes leaving at their
/// own wave's index, reading the running sum's first lane (`v_readfirstlane`) every iteration.
/// (The total is read from the wave's last lane first, as the builder's scan does: a read
/// across the two host waves, which makes them exchange.)
/// The condition and the sum are the same in every lane of a console wave, so each host wave
/// takes its own first lane; before, the read was refused ("a first-lane read where not every
/// lane runs"), which kept the builder off on 32-lane GPUs. Every thread stores the sum of the
/// waves before its own: 0, 10, 10 + 11, 10 + 11 + 12.
fn wave_prefix_program(lane_dependent: bool) -> NativeProgram {
    let lds_address = if lane_dependent {
        0x3410_0082 // v_lshlrev_b32 v8, 2, v0
    } else {
        0x7E10_0210 // v_mov_b32 v8, s16
    };
    let words = [
        0x2C0E_0086, // v_lshrrev_b32 v7, 6, v0             (the console wave's index)
        0x3410_0E82, // v_lshlrev_b32 v8, 2, v7
        0x4A12_0E8A, // v_add_nc_u32 v9, 10, v7
        0xD760_0013,
        0x0201_7F09, // v_readlane_b32 s19, v9, 63   (the wave's last lane: the other host wave)
        0x7E12_0213, // v_mov_b32 v9, s19
        0xD834_0000,
        0x0000_0908, // ds_write_b32 v8, v9
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7E10_0280, // v_mov_b32 v8, 0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0x7DAA_0E80, // v_cmpx_ne_u32 0, v7
        0xBF88_0011, // s_cbranch_execz END
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0xBE92_0380, // s_mov_b32 s18, 0
        0xBE91_0380, // s_mov_b32 s17, 0
        0xBF82_0002, // s_branch BODY
        0x87FE_0614, // LOOPTOP: s_and_b64 exec, s[20:21], s[6:7]
        0x7E22_0508, // v_readfirstlane_b32 s17, v8
        0x8F10_8212, // BODY: s_lshl_b32 s16, s18, 2
        0x8112_8112, // s_add_i32 s18, s18, 1
        lds_address, // LDS address for the next subtotal
        0xD8D8_0000,
        0x0800_0008, // ds_read_b32 v8, v8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A10_1011, // v_add_nc_u32 v8, s17, v8
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7DA4_0E12, // v_cmpx_eq_u32 s18, v7
        0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
        0xBF85_FFF3, // s_cbranch_scc1 LOOPTOP
        0xBEFE_0400, // END: s_mov_b64 exec, s[0:1]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0801, // buffer_store_dword v8, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 2 << 15; // 1 KiB covers the lane-varying address as well.
    }
    native
}

#[test]
fn a_first_lane_read_of_a_wave_alike_sum_under_a_wave_alike_loop() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let native = wave_prefix_program(false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_readfirstlane_b32")
    );
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
        eprintln!("DXIL validator accepted the wave32 prefix shader");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: the output has the layout and size required by OPTIONS1.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(),
            size_of_val(&waves) as u32,
        )
    }.expect("query wave capabilities");
    if !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32) {
        eprintln!("the device does not support wave32; hardware dispatch skipped");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("wave32 prefix pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(256)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    let expected = |t: u32| (0..(t >> 6)).map(|w| 10 + w).sum::<u32>();
    let got: Vec<u32> = (0..256).map(|t| out[0][t]).collect();
    for t in 0..256u32 {
        assert_eq!(got[t as usize], expected(t), "thread {t}: {got:?}");
    }
    eprintln!("ran on the hardware device: every console wave got the sum of the waves before it");
}

#[test]
fn a_lane_dependent_prefix_cannot_take_its_own_first_lane() {
    let native = wave_prefix_program(true);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let Err(error) = lowered(&native, &p, &HashSet::new()) else {
        panic!("the two host waves may read different subtotals");
    };
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
}

/// A console wave64 program that crosses halves (`v_mbcnt`) in an 8 x 8 group, run as two host
/// waves of 32: thread (x, y) stores 1 at dword 8y + x. Every dword must be written once: the
/// two host waves take different halves of the console wave from the group counter
/// (`wave_base`), whichever way the host fills its waves from the 8 x 8 group. Not from a
/// fork: the halves path's counterpart of the 32 x 2 test above.
#[test]
fn the_console_threads_of_an_8_by_8_wave64_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0283, // v_lshlrev_b32 v4, 3, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [8, 8, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    let missing: Vec<usize> = (0..64).filter(|&i| out[0][i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    eprintln!("ran on the hardware device: 64 of 64 console threads of the 8 x 8 group, each once");
}

/// A spilled 64-thread wave64 compute program in a partial final group
/// (`partial`, `USER_DISPATCH_THREADS_X`), as the structure builder's Box
/// rehydration kernels are: it reads `s_bcnt1_i32_b64(exec)` on entry,
/// takes a whole-wave OR of `1 << (lane >> 1)` (which crosses the 32-lane
/// halves), and stores `(count, or)` at `uav[lane * 2..+2]` for every lane.
///
/// On a host of 32-lane waves it must run as two host waves (waves of 32,
/// so the pipeline is made: NVIDIA refuses `WaveSize(64)`), and both must
/// stay alive for the barriers of the halves' exchange while the lanes past
/// the limit count for nothing and store nothing (adapted from
/// fxceless/victory-fork#646's test).
#[test]
fn partial_dispatch_with_a_cross_half_wave_op_runs_in_32_lane_waves() {
    let mut words = vec![
        // Read descriptor-table offset (user_data 16) from spilled table s[0:1] + 0.
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25, // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0 (lane * 8 bytes)
        0x7E04_0206, // v_mov_b32 v2, s6 (popcnt(exec))
        0x7E06_0207, // v_mov_b32 v3, s7 (wave OR)
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 2 << 8 | 1, // buffer_store_dwordx2 v[2:3], v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(
        &lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            mesh_compute: false,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.unwrap_or_else(|e| panic!("lower: {e}"));
    // NVIDIA (32 lanes) refuses WaveSize(64): the program must not keep the console's.
    assert_eq!(lowered.wave_size, Some(32), "the partial program kept 64-lane waves");
    let limit = *lowered
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("USER_DISPATCH_THREADS_X");
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: lowered.half_views,
        mesh_out: None,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).unwrap_or_else(|e| panic!("DXIL validation: {e}"));
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let (root, pso) = host.compute_pipeline(&shader).expect("the host makes the 32-lane pipeline");
    for (count, active, expected_or) in [(45u32, 45usize, 0x007F_FFFFu32), (1, 1, 1), (33, 33, 0x1_FFFF), (0, 64, u32::MAX)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        ud[limit.index as usize] = count;
        let out = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(128)],
                samplers: &[],
                groups: [1, 1, 1],
            })
            .unwrap_or_else(|e| panic!("dispatch (count {count}): {e}"));
        for lane in 0..64 {
            let got = (out[0][lane * 2], out[0][lane * 2 + 1]);
            let want = if lane < active { (active as u32, expected_or) } else { (0, 0) };
            assert_eq!(got, want, "count {count}, lane {lane}");
        }
    }
    eprintln!("ran on the hardware device: partial counts 45, 1, 33, 0 exact in 32-lane waves");
}

/// A wave64 program of 128 threads (two console waves) that leaves early when no lane of its
/// wave is below s0, as the console's compiler does when the end of the program is too far for
/// a branch: `s_cbranch_execnz` over a far jump to the end. `extra` are words that go into the
/// far jump's block before it, and `work_at_end` puts an instruction between the jump's target
/// and the end of the program. Then the gate: every thread stores 1, or 2 when some lane of its
/// console wave that is still running has the thread number s1 (the lanes that fail a test).
fn far_early_out(extra: &[u32], work_at_end: bool) -> NativeProgram {
    let gate = [
        0x7D84_0001, // v_cmp_eq_u32 vcc, s1, v0
        0xBE90_106A, // s_bcnt1_i32_b64 s16, vcc
        0xBF06_8010, // s_cmp_eq_u32 s16, 0
        0x8511_8281, // s_cselect_b32 s17, 1, 2
        0x7E02_0211, // v_mov_b32 v1, s17
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 1 << 8 | 2, // buffer_store_dword v1, v2, s[8:11], 0 offen
    ];
    let jump = [
        0xBE8E_1F00, // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + gate.len() as u32), // s_add_u32 s14, s14, the way to the end
        0x820F_800F, // s_addc_u32 s15, s15, 0
        0xBE80_200E, // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | (extra.len() + jump.len()) as u32, // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(extra);
    words.extend_from_slice(&jump);
    words.extend_from_slice(&gate);
    if work_at_end {
        words.push(0x7E06_0281); // v_mov_b32 v3, 1
    }
    native_of(&words, true, 128)
}

fn branches_named(p: &ir::Program, name: &str) -> usize {
    p.blocks.iter().filter(|b| b.insts.last().is_some_and(|i| i.name() == name)).count()
}

/// What the gate of [`far_early_out`] stores in each of 128 threads.
fn gate_expected(below: u32, failing: u32) -> Vec<u32> {
    (0..128u32)
        .map(|t| {
            let some_fail = failing < below && failing / 64 == t / 64;
            match (t < below, some_fail) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            }
        })
        .collect()
}

#[test]
fn a_far_early_out_is_left_out_and_the_gate_counts_the_lanes_of_both_halves() {
    let native = far_early_out(&[], false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1);
    lower::take_needs();
    let kept = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&kept, Err(ShaderError::Unsupported { what, .. }) if what.ends_with("where not every lane runs")),
        "{:?}",
        kept.err()
    );
    for (name, form) in [("early-outs", ir::without_early_outs(&p)), ("skips", ir::without_skips(&p, false))] {
        let form = form.unwrap_or_else(|| panic!("without {name}: the far early-out stays"));
        assert_eq!(branches_named(&form, "s_cbranch_execnz"), 0, "without {name}");
    }
    let form = ir::without_early_outs(&p).expect("left out");
    let shader = lowered(&native, &form, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (threads below s0 are in bounds; the one thread s1 fails the test) A failing thread of the
    // upper half gives 2 to the lower half's threads as well, and a failing thread out of
    // bounds counts for nothing
    for (below, failing) in [(128u32, 40u32), (128, 100), (128, 63), (40, 50), (40, 10), (33, 32), (1, 0), (0, 5)] {
        let Some(got) = whole_uav(&shader, [below, failing], 128) else { return };
        assert_eq!(got, gate_expected(below, failing), "{below} threads in bounds, thread {failing} fails");
    }
    eprintln!("ran on the hardware device: the gate's count over both halves of each console wave");
}

#[test]
fn a_far_jump_that_does_work_is_not_an_early_out() {
    // work in the jump's block, and work between the jump's target and the end
    for (name, native) in [
        ("work in the jump", far_early_out(&[0xBE94_0385], false)), // s_mov_b32 s20, 5
        ("work at the target", far_early_out(&[], true)),
    ] {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1, "{name}");
        assert!(ir::without_early_outs(&p).is_none(), "{name}");
        assert!(ir::without_skips(&p, false).is_none(), "{name}");
        assert!(ir::without_skips(&p, true).is_none(), "{name}");
    }
}

/// `if (t < s0) { park s[20:21]; if (s1 == 0) {..} else {..}; take it back }` and a read of
/// s[20:21] after the join, as the console's compiler leaves a parked scalar across an inner
/// branch. `then` is the inner branch's first arm; the second one leaves the parked scalar alone.
fn parked_across_an_inner_branch(then: u32) -> ir::Program {
    let body = [
        0xBE96_0414, // s_mov_b64 s[22:23], s[20:21]
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 to the second arm
        then,
        0xBF82_0001, // s_branch to the join
        0xBE98_0382, // s_mov_b32 s24, 2
        0xBE94_0416, // s_mov_b64 s[20:21], s[22:23]
    ];
    let mut words = vec![
        0xBE94_0406, // s_mov_b64 s[20:21], s[6:7]
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    words.extend_from_slice(&body);
    words.extend_from_slice(&[
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_0214, // v_mov_b32 v1, s20
    ]);
    let native = native(&words);
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

#[test]
fn a_skip_whose_parked_scalars_pass_an_inner_branch_unchanged_is_left_out() {
    let p = parked_across_an_inner_branch(0xBE96_0314); // s_mov_b32 s22, s20
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    // (s22 comes back through a phi of the inner join whose two arguments are copies of one
    // value: only `deep` follows it)
    assert!(ir::without_skips(&p, false).is_none());
    let deep = ir::without_skips(&p, true).expect("left out");
    assert_eq!(branches_named(&deep, "s_cbranch_execz"), 0);
}

#[test]
fn a_skip_whose_parked_scalar_an_inner_branch_changes_is_kept() {
    let p = parked_across_an_inner_branch(0xBE96_0387); // s_mov_b32 s22, 7
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(ir::without_skips(&p, false).is_none());
    assert!(ir::without_skips(&p, true).is_none());
}

/// `v_writelane_b32 vN, sX, K`.
fn writelane(n: u32, x: u32, lane: u32) -> Vec<u32> {
    vec![0xD761_0000 | n, (128 + lane) << 9 | x]
}

/// `v_readlane_b32 sX, vN, K`.
fn readlane(x: u32, n: u32, lane: u32) -> Vec<u32> {
    vec![0xD760_0000 | x, (128 + lane) << 9 | (256 + n)]
}

fn parked(words: &[Vec<u32>]) -> ir::Program {
    let native = native(&words.concat());
    ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build")
}

fn instructions<'a>(p: &'a ir::Program, name: &str) -> Vec<&'a ir::Inst> {
    p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == name).collect()
}

fn regs<T>(of: &[(ir::Reg, T)]) -> Vec<ir::Reg> {
    of.iter().map(|r| r.0).collect()
}

#[test]
fn a_pair_parked_in_lanes_that_hold_other_scalars_elsewhere_moves_as_a_pair() {
    // s[20:21] goes into lanes 4 and 5 of v10 and comes back into s[22:23]; later lane 4
    // holds s30 for a while: no lane of the two is the pair's alone
    let p = parked(&[
        writelane(10, 20, 4),
        writelane(10, 21, 5),
        vec![0x7E04_0281], // v_mov_b32 v2, 1
        readlane(22, 10, 4),
        readlane(23, 10, 5),
        writelane(10, 30, 4),
        readlane(31, 10, 4),
    ]);
    let wide = instructions(&p, "s_mov_b64");
    let [save, restore] = wide[..] else { panic!("one pair save and one pair restore: {} moves", wide.len()) };
    assert_eq!(regs(&save.reads), [ir::Reg::S(20), ir::Reg::S(21)]);
    assert_eq!(regs(&restore.writes), [ir::Reg::S(22), ir::Reg::S(23)]);
    assert_eq!(regs(&restore.reads), regs(&save.writes));
    // the single scalar has its own lane register, not the pair's
    let narrow = instructions(&p, "s_mov_b32");
    let lone_save = narrow.iter().find(|i| regs(&i.reads) == [ir::Reg::S(30)]).expect("the save of s30");
    let lone_restore = narrow.iter().find(|i| regs(&i.writes) == [ir::Reg::S(31)]).expect("the restore into s31");
    assert_eq!(regs(&lone_restore.reads), regs(&lone_save.writes));
    assert!(regs(&lone_save.writes).iter().all(|r| !regs(&save.writes).contains(r)));
}

#[test]
fn a_parked_pair_another_save_or_restore_shares_stays_two_scalars() {
    let cases = [
        (
            "a lone restore of the lane",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
                readlane(24, 10, 4),
            ],
        ),
        (
            "another save of the lane on one path to the restore",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                vec![0xBF06_8001, 0xBF85_0002], // s_cmp_eq_u32 s1, 0 and s_cbranch_scc1 over the save
                writelane(10, 30, 4),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
            ],
        ),
    ];
    for (name, words) in cases {
        let p = parked(&words);
        assert!(instructions(&p, "s_mov_b64").is_empty(), "{name}");
        assert!(!instructions(&p, "s_mov_b32").is_empty(), "{name}");
    }
}

/// The 32 x 2 test of the group counter for other group shapes (8 x 8 is what a tile pass
/// has): thread (x, y) of a w x h group stores 1 at dword w y + x and every dword must be
/// written. The count the old rounding writes is printed for each shape, not
/// checked: it depends on how the card fills its waves. Not from a fork.
#[test]
fn the_console_threads_of_groups_of_other_shapes_are_each_given_once() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false);
    // (the last four are the one-row groups the title's programs of this kind have)
    let shapes = [(8u32, 8u32), (16, 4), (4, 16), (2, 32), (64, 2), (16, 16), (32, 32), (64, 1), (128, 1), (160, 1), (256, 1)];
    for (w, h) in shapes {
        let words = [
            0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
            0x0001_007E,
            0x3408_0280 | w.trailing_zeros(), // v_lshlrev_b32 v4, log2(w), v1
            0x4A08_0104, // v_add_nc_u32 v4, v4, v0
            0x3408_0882, // v_lshlrev_b32 v4, 2, v4
            0x7E0A_0281, // v_mov_b32 v5, 1
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
        ];
        let mut native = native_of(&words, false, 64);
        native.io = StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
            threads: [w, h, 1],
        });
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let lower_with = |ticket: bool| {
            let was = lower::TEST_THREAD_TICKET.replace(Some(ticket));
            let shader = lowered_on(&native, &p, &HashSet::new(), 32);
            lower::TEST_THREAD_TICKET.set(was);
            shader.expect("lower")
        };
        let (shader, old) = (lower_with(true), lower_with(false));
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = &host else {
            eprintln!("no SM 6.6 hardware device; {w} x {h} not run");
            continue;
        };
        let threads = (w * h) as usize;
        let run = |shader: &HostShader| -> Option<Vec<u32>> {
            let (root, pso) = match host.compute_pipeline(shader) {
                Ok(x) => x,
                Err(e) => {
                    eprintln!("the hardware device does not take this program: {e}; not run");
                    return None;
                }
            };
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(threads as u32)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            Some(out[0][..threads].to_vec())
        };
        let Some(got) = run(&shader) else { continue };
        let missing: Vec<usize> = (0..threads).filter(|&i| got[i] != 1).collect();
        assert!(missing.is_empty(), "{w} x {h}: dwords not written once: {missing:?}");
        let before = run(&old).map(|d| d.iter().filter(|&&d| d == 1).count());
        eprintln!("{w} x {h} on the hardware device: all {threads} console threads once; the old rounding: {before:?}");
    }
}

/// Two wave ORs one after the other in a console wave of two host waves: each is an exchange of
/// the halves that no thread runs twice, so each has LDS dwords of its own and one group
/// barrier (after the stores); with the shared pair the second would also need one after the
/// loads, so that the next store does not overtake a slow reader. Same values both ways.
#[test]
fn exchanges_that_run_once_meet_once() {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0xBE94_0307, // s_mov_b32 s20, s7
        0x7E0E_0300, // v_mov_b32 v7, v0
    ]);
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x7E02_0214, // v_mov_b32 v1, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0x38 << 26 | 0x1C << 18 | 4,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0 offset:4
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let lower_with = |sites: u32| {
        let was = lower::TEST_EXCHANGE_SITES.replace(Some(sites));
        lower::TEST_GROUP_SYNCS.set(0);
        let shader = lowered(&native, &p, &HashSet::new());
        let syncs = lower::TEST_GROUP_SYNCS.get();
        lower::TEST_EXCHANGE_SITES.set(was);
        (syncs, shader.expect("lower"))
    };
    let (shared_syncs, shared) = lower_with(0);
    let (own_syncs, own) = lower_with(24);
    assert!(
        own_syncs + 2 <= shared_syncs,
        "group barriers: {own_syncs} with dwords of their own, {shared_syncs} with the shared pair"
    );
    eprintln!("group barriers: {own_syncs} with dwords of their own, {shared_syncs} with the shared pair");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = own.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    for (name, shader) in [("shared pair", &shared), ("own dwords", &own)] {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(2)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        // the second OR is over the thread numbers 0..63, the first over the bits 1 << (t >> 1)
        assert_eq!(out[0][..2], [63, u32::MAX], "{name}");
    }
}

/// A first-lane read of a value loaded from a shader resource view at an address that no lane
/// differs in (the load names no vector address) is the same in every lane, so the halves of
/// the console wave need not meet for it; the same read of a value from a view the program
/// writes (a UAV) still does.
#[test]
fn a_first_lane_read_of_a_uniform_srv_load_needs_no_exchange() {
    let build = |srv: bool| {
        let words = [
            0x3D << 26 | 0x02 << 18 | 12 << 6 | 2,
            125 << 25 | 0x10, // s_load_dwordx4 s[12:15], s[4:5], 0x10
            0xD765_0001,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0 (a lane read: the console wave is two host waves)
            0xD766_0001,
            0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
            0x38 << 26 | 0x0C << 18 | 4,
            0x80 << 24 | 3 << 16 | 8 << 8, // buffer_load_dword v8, off, s[12:15], 0 offset:4
            0x7E0E_0508, // v_readfirstlane_b32 s7, v8
            0x7E00_0207, // v_mov_b32 v0, s7
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        ];
        let mut native = native(&words);
        // the descriptor at table byte 16 is the loaded view: a read-only one, or a second UAV
        native.used.push(UsedResource {
            kind: if srv { ResourceType::Srv } else { ResourceType::Uav },
            root: RootType::Table,
            table_offset_dwords: 4,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        });
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let lower_with = |on: bool| {
            let was = lower::TEST_UNIFORM_LOADS.replace(Some(on));
            lower::TEST_GROUP_SYNCS.set(0);
            let shader = lowered(&native, &p, &HashSet::new());
            let syncs = lower::TEST_GROUP_SYNCS.get();
            lower::TEST_UNIFORM_LOADS.set(was);
            (syncs, shader.expect("lower"))
        };
        (lower_with(true), lower_with(false))
    };
    let ((srv_on, shader), (srv_off, _)) = build(true);
    assert!(srv_on < srv_off, "group barriers: {srv_on} with the rule, {srv_off} without it");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let ((uav_on, _), (uav_off, _)) = build(false);
    assert_eq!(uav_on, uav_off, "a view the program may write is not one value in every lane");
    eprintln!("group barriers: {srv_on} against {srv_off} for a view only read; {uav_on} either way for a UAV");
}

/// A console wave64 program of one wave (64 threads) whose lanes leave a loop one by one (lane
/// t after (t >> 4) + 1 rounds: `v_cmpx_gt_u32` and `s_cbranch_execnz` back), with a read of
/// lane 63 behind the loop.
fn loop_left_lane_by_lane() -> NativeProgram {
    native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's dword of the UAV
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x4A04_0B02, // loop: v_add_nc_u32 v2, v2, v5
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFFC, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0201_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ])
}

/// `LEONIDA_LOOPS_WAVE` (`emit`'s `loops_wave`): with `0`, [`loop_left_lane_by_lane`] translates
/// as it did; unset or with `1` the branch that closes its loop is taken by each host wave
/// together ([`structure::structure_wide_host`]), so that a host wave's lanes are still one wave
/// where the lane read stands. Lowered and validated only: what a card makes of either form is not
/// tried here. (After trustno1-coder/VIctory-NVIDIA 64d4931, GPL-3.0, which has no test of it.)
#[test]
fn a_loop_the_lanes_leave_one_by_one_is_left_by_each_host_wave_together_when_asked() {
    let native = loop_left_lane_by_lane();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let back = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    let st = structure::structure(&p).expect("structure");
    // the back edge is per lane, and the console takes it while some lane has rounds left
    assert_eq!(st.wave_any[back], Some(true));
    let loops = lower::loop_branches(&p, &st);
    assert_eq!(loops, HashSet::from([back]));
    assert!(st.host_wide.is_empty());
    // taken by each host wave: the wave's, but not the console wave's (the loop's blocks are
    // not ones every lane of the console wave runs), and no longer a branch to ask for
    let host = structure::structure_wide_host(&p, &HashSet::new(), &loops).expect("structure");
    assert_eq!((&host.wide, &host.host_wide), (&loops, &loops));
    assert!(lower::loop_branches(&p, &host).is_empty());
    // (one the whole console wave takes is not also the host wave's)
    let console = structure::structure_wide_host(&p, &loops, &loops).expect("structure");
    assert!(console.host_wide.is_empty() && console.wide == loops);
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let translate = |mode: u8| {
        let was_mode = super::TEST_LOOPS_WAVE.replace(Some(mode));
        let taken = super::TEST_LOOPS_TAKEN.get();
        lower::take_needs();
        let r = super::emit(&c, &native, &p, &st, &io, &res).map(|s| s.dxil);
        super::TEST_LOOPS_WAVE.set(was_mode);
        (r, super::TEST_LOOPS_TAKEN.get() - taken)
    };
    let (off, off_taken) = translate(0);
    let (on, on_taken) = translate(1);
    let (again, _) = translate(0);
    lower::TEST_HOST_WAVE.set(was);
    assert_eq!(off_taken, 0, "0: no loop is touched");
    let off = off.expect("the program as it translated before");
    assert_eq!(again.expect("again"), off, "the switch off gives the same bytes again");
    let on = on.expect("the program with its loop left by each host wave together");
    assert!(on_taken >= 1, "the loop's branch is taken by each host wave together");
    assert_ne!(on, off);
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => {
            for dxil in [&off, &on] {
                let mut copy = dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            eprintln!("both forms validated by dxil.dll; neither run on a card");
        }
        Err(_) => eprintln!("no dxil.dll: neither form validated"),
    }
}

/// A 1-D wave64 group (`[128, 1, 1]`) on a 32-lane host needs no entry ticket
/// barrier or LDS atomic: each host wave already has a consecutive run of flat
/// thread IDs, and every console thread 0..127 writes its own slot.
#[test]
fn one_d_wave64_group_skips_entry_ticket_barrier_and_keeps_thread_ids() {
    // v_mbcnt_lo_u32_b32 v3, exec_lo, 0 (triggers console_lanes on a 32-lane host)
    // v_add_nc_u32 v5, 1, v0
    // v_lshlrev_b32 v4, 2, v0
    // buffer_store_dword v5, v4, s[8:11], 0 offen
    let words = [
        0xD765_0003,
        0x0001_007E,
        0x4A0A_0081, // v_add_nc_u32 v5, 1, v0
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 128);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1, // 5 user SGPRs, thread id x in v0
        threads: [128, 1, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    lower::TEST_GROUP_SYNCS.set(0);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower 1D halves");
    let halves_syncs = lower::TEST_GROUP_SYNCS.get();
    lower::TEST_GROUP_SYNCS.set(0);
    let (paired_shader, _) = super::paired(&c, &native, &p, false).expect("lower 1D paired");
    let paired_syncs = lower::TEST_GROUP_SYNCS.get();
    lower::TEST_HOST_WAVE.set(was);

    assert_eq!(
        halves_syncs, 1,
        "1-D halves lowering should emit only the v_mbcnt exchange barrier (no entry ticket barrier)"
    );
    assert_eq!(
        paired_syncs, 0,
        "1-D paired lowering should emit zero group barriers (no entry ticket barrier)"
    );

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        for s in [&shader, &paired_shader] {
            let mut copy = s.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let want: Vec<u32> = (1..=128).collect();
    for (label, s) in [("halves", &shader), ("paired", &paired_shader)] {
        let Ok((root, pso)) = host.compute_pipeline(s) else {
            continue;
        };
        let ud = vec![0u32; s.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch");
        assert_eq!(out[0], want, "{label}: every 1-D console thread 0..127 must write its own slot");
    }
}

// ---- one-thread LDS regions taken whole before the split form (`LEONIDA_LDS_EXACT_FIRST`) ----

/// DS `op` with its data and address VGPRs (`vdst` for a read) and its two offset bytes.
const fn ds2(op: u32, vdst: u32, addr: u32, data0: u32, data1: u32, offset0: u32, offset1: u32) -> [u32; 2] {
    [0x36 << 26 | op << 18 | offset1 << 8 | offset0, vdst << 24 | data1 << 16 | data0 << 8 | addr]
}

/// `buffer_store_dword v<data>, v<addr>, s[8:11], 0 offen offset:<offset>`.
const fn store_at(data: u32, addr: u32, offset: u32) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18 | 1 << 12 | offset, 0x80 << 24 | 2 << 16 | data << 8 | addr]
}

const OP_DS_WRITE_B32: u32 = 0x0D;
const OP_DS_WRITE2_B32: u32 = 0x0E;
const OP_DS_READ_B32: u32 = 0x36;
const WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
const S_BARRIER: u32 = 0xBF8A_0000;
const MBCNT_LO_V10: [u32; 2] = [0xD765_000A, 0x0001_00C1]; // v_mbcnt_lo_u32_b32 v10, -1, 0
const CMP_TID_0: u32 = 0x7D84_0080; // v_cmp_eq_u32 vcc, 0, v0
const CMP_TID_S1: u32 = 0x7D84_0001; // v_cmp_eq_u32 vcc, s1, v0: thread s1
const SAVE_EXEC_VCC: u32 = 0xBE8C_246A; // s_and_saveexec_b64 s[12:13], vcc
const RESTORE_EXEC: u32 = 0xBEFE_040C; // s_mov_b64 exec, s[12:13]
const GUARD_NE_S1: u32 = 0x7DAA_0001; // v_cmpx_ne_u32 exec, s1, v0: the lanes but thread s1

/// `cmp` (a VOPC into vcc) and `s_and_saveexec` around `region`, skipped (`s_cbranch_execz`) when
/// no lane is left for it, EXEC restored after it: with [`CMP_TID_S1`], a region thread s1 alone runs.
fn thread_region(cmp: u32, region: &[u32]) -> Vec<u32> {
    let mut w = vec![cmp, SAVE_EXEC_VCC, 0xBF88_0000 | region.len() as u32];
    w.extend_from_slice(region);
    w.push(RESTORE_EXEC);
    w
}

/// A scalar loop of thread 0 (s16 from `first` while below `last`): `before` (which leaves v4 to
/// be read), then `add` (instructions on v4), v4's first lane read into s17
/// (`v_readfirstlane_b32`), s17 stored at LDS dword s16. `guard`: EXEC narrowed to the lanes but
/// thread s1 before the first-lane read.
fn first_lane_loop(first: u32, last: u32, before: &[u32], add: &[u32], guard: bool) -> Vec<u32> {
    let mut body = vec![
        0x8F12_8210, // s_lshl_b32 s18, s16, 2: this round's byte address
        0x7E06_0212, // v_mov_b32 v3, s18
    ];
    body.extend_from_slice(before);
    body.push(WAITCNT_LGKM0);
    body.extend_from_slice(add);
    if guard {
        body.push(GUARD_NE_S1);
    }
    body.extend([
        0x7E22_0504, // v_readfirstlane_b32 s17, v4
        0x7E0A_0211, // v_mov_b32 v5, s17
    ]);
    body.extend(ds2(OP_DS_WRITE_B32, 0, 3, 5, 0, 0, 0)); // ds_write_b32 v3, v5
    body.extend([
        0x8110_8110,                     // s_add_i32 s16, s16, 1
        0xBF0A_0010 | (128 + last) << 8, // s_cmp_lt_u32 s16, last
    ]);
    let back = body.len() as u32 + 1;
    body.push(0xBF85_0000 | (back.wrapping_neg() & 0xFFFF)); // s_cbranch_scc1 back to the top
    let mut w = vec![0xBE90_0380 | (128 + first)]; // s_mov_b32 s16, first
    w.extend(body);
    w
}

/// Two console waves by default (`threads`), 512 bytes of LDS, the shape of the title's
/// one-thread clear-and-scan programs. The lanes past s0 leave first (`v_cmpx_gt_u32`,
/// `s_cbranch_execz` to the end). Every thread t stores t + 1 at LDS dword t and reads
/// `v_mbcnt_lo` of all lanes (a read across the halves: the two host waves exchange); after
/// `s_barrier`, thread s1 alone clears dwords 16..16 + 2 * `pairs` with `ds_write2_b32` at a
/// constant address, then runs the inclusive prefix of dwords 0..15 through a scalar loop that
/// reads each running sum's first lane; after another `s_barrier` thread t stores LDS dword
/// t & 31 at out[t] and its `v_mbcnt_lo` at out[128 + t]. `guard`: see [`first_lane_loop`].
fn clear_and_scan(pairs: u32, guard: bool, threads: [u32; 3]) -> NativeProgram {
    let mut region = vec![
        0x7E10_0280, // v_mov_b32 v8, 0
        0x7E0E_02C0, // v_mov_b32 v7, 64: dword 16
    ];
    for k in 0..pairs {
        region.extend(ds2(OP_DS_WRITE2_B32, 0, 7, 8, 8, 2 * k, 2 * k + 1)); // ds_write2_b32 v7, v8, v8
    }
    region.push(0xBE91_0380); // s_mov_b32 s17, 0: the running sum
    let read = ds2(OP_DS_READ_B32, 4, 3, 0, 0, 0, 0); // ds_read_b32 v4, v3
    region.extend(first_lane_loop(0, 16, &read, &[0x4A08_0811], guard)); // v_add_nc_u32 v4, s17, v4
    let mut rest: Vec<u32> = Vec::new();
    rest.extend(MBCNT_LO_V10);
    rest.extend([
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_0081, // v_add_nc_u32 v2, 1, v0
    ]);
    rest.extend(ds2(OP_DS_WRITE_B32, 0, 1, 2, 0, 0, 0)); // ds_write_b32 v1, v2
    rest.extend([WAITCNT_LGKM0, S_BARRIER]);
    rest.extend(thread_region(CMP_TID_S1, &region));
    rest.extend([
        WAITCNT_LGKM0,
        S_BARRIER,
        0x360C_009F, // v_and_b32 v6, 31, v0
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
    ]);
    rest.extend(ds2(OP_DS_READ_B32, 7, 6, 0, 0, 0, 0)); // ds_read_b32 v7, v6
    rest.push(WAITCNT_LGKM0);
    rest.extend(store_at(7, 1, 0));
    rest.extend(store_at(10, 1, 512));
    let mut body = vec![
        0x7DA8_0000,                     // v_cmpx_gt_u32 exec, s0, v0: the lanes past s0 leave
        0xBF88_0000 | rest.len() as u32, // s_cbranch_execz to the end
    ];
    body.extend(rest);
    let mut native = native_of(&body, true, threads.iter().product());
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | u32::from(threads[1] > 1) << 11 | 1 << 15, // 5 user SGPRs, ids, 512 B of LDS
        threads,
    });
    native
}

/// What the console stores for [`clear_and_scan`] with s0 = `keep` (32 or more) and s1 = `who`:
/// 256 dwords. (A thread that left early runs no region: the dwords keep t + 1.)
fn clear_and_scan_expected([keep, who]: [u32; 2]) -> Vec<u32> {
    let mut out = vec![0u32; 256];
    for t in 0..keep.min(128) {
        let i = t & 31;
        out[t as usize] = match i {
            _ if who >= keep.min(128) => i + 1,
            0..=15 => (i + 1) * (i + 2) / 2,
            16..=23 => 0,
            _ => i + 1,
        };
        out[128 + t as usize] = (t % 64).min(32);
    }
    out
}

/// One console wave (64 threads), 512 bytes of LDS, no barrier: the shape of the title's
/// one-thread allocators. Thread s1 alone stores s0 at LDS dword 0, then for i in 1..8 the first
/// lane of dword i - 1 plus i plus the lane's thread id (s1: it is the one lane) at dword i; then
/// thread t stores dword t & 7 at out[t] and its `v_mbcnt_lo` at out[64 + t]. `guard`: see
/// [`first_lane_loop`].
fn one_wave_scan(guard: bool) -> NativeProgram {
    let mut region = vec![
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E0A_0200, // v_mov_b32 v5, s0
    ];
    region.extend(ds2(OP_DS_WRITE_B32, 0, 3, 5, 0, 0, 0)); // ds_write_b32 v3, v5
    let mut before = vec![
        0x8113_C412, // s_add_i32 s19, s18, -4: the dword before
        0x7E12_0213, // v_mov_b32 v9, s19
    ];
    before.extend(ds2(OP_DS_READ_B32, 4, 9, 0, 0, 0, 0)); // ds_read_b32 v4, v9
    let add = [
        0x4A08_0810, // v_add_nc_u32 v4, s16, v4
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
    ];
    region.extend(first_lane_loop(1, 8, &before, &add, guard));
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.push(0x3402_0082); // v_lshlrev_b32 v1, 2, v0
    body.extend(thread_region(CMP_TID_S1, &region));
    body.extend([
        0x360C_0087, // v_and_b32 v6, 7, v0
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
    ]);
    body.extend(ds2(OP_DS_READ_B32, 7, 6, 0, 0, 0, 0)); // ds_read_b32 v7, v6
    body.push(WAITCNT_LGKM0);
    body.extend(store_at(7, 1, 0));
    body.extend(store_at(10, 1, 256));
    let mut native = native_of(&body, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// What the console stores for [`one_wave_scan`] with s0 = `start` and s1 = `who` (below 64):
/// 128 dwords.
fn one_wave_scan_expected([start, who]: [u32; 2]) -> Vec<u32> {
    let mut out = vec![0u32; 128];
    for t in 0..64u32 {
        let j = t & 7;
        out[t as usize] = start.wrapping_add(j * (j + 1) / 2 + j * who);
        out[64 + t as usize] = t.min(32);
    }
    out
}

/// `native` as it is, lowered for a host of 32-lane waves as [`super::emit`] tries it before it
/// keeps the split form without skips (the one-thread LDS regions, `first` as
/// `LEONIDA_LDS_EXACT_FIRST`): the wave size it lowers to.
fn exact_wave(native: &NativeProgram, first: bool) -> Result<Option<u32>, ShaderError> {
    lowered_wave(native, first, true)
}

/// `native` as it is, lowered for a host of 32-lane waves with the lane-branch LDS regions taken
/// (`LEONIDA_LDS_EXACT_FIRST` as `first`): in the attempt before the split form without skips
/// when `early` ([`super::lds_exact::with_exact_first`]), else as the last forms `emit` tries
/// ([`super::lds_exact::with_exact`]). The wave size it lowers to.
fn lowered_wave(native: &NativeProgram, first: bool, early: bool) -> Result<Option<u32>, ShaderError> {
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let was_exact = super::lds_exact::TEST_EXACT.replace(Some(true));
    let was_first = super::lds_exact::TEST_EXACT_FIRST.replace(Some(first));
    let run = || {
        lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            mesh_compute: false,
        })
    };
    let lowered = if early {
        super::lds_exact::with_exact_first(run)
    } else {
        super::lds_exact::with_exact(run)
    };
    super::lds_exact::TEST_EXACT_FIRST.set(was_first);
    super::lds_exact::TEST_EXACT.set(was_exact);
    lower::TEST_HOST_WAVE.set(was);
    lowered.map(|l| l.wave_size)
}

/// `native` translated by [`super::emit`] for a host of 32-lane waves with
/// `LEONIDA_LDS_EXACT_FIRST` as `first`, validated when `dxil.dll` is there: the shader and its
/// group barriers, and how many times the forms before the split form without skips were tried
/// with the one-thread regions.
fn chain_result(native: &NativeProgram, first: bool) -> (Result<(HostShader, u32), ShaderError>, u32) {
    let p = crate::spill::build(native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let was_exact = super::lds_exact::TEST_EXACT.replace(Some(true));
    let was_first = super::lds_exact::TEST_EXACT_FIRST.replace(Some(first));
    let was_census = super::bitcode::census::TEST_CENSUS.replace(true);
    let tried = super::lds_exact::TEST_FIRST_TRIED.get();
    lower::take_needs();
    let shader = super::emit(&c, native, &p, &st, &io, &res);
    let tried = super::lds_exact::TEST_FIRST_TRIED.get() - tried;
    let census = shader.as_ref().ok().and_then(|s| super::bitcode::census::take(&s.dxil));
    super::bitcode::census::TEST_CENSUS.set(was_census);
    super::lds_exact::TEST_EXACT_FIRST.set(was_first);
    super::lds_exact::TEST_EXACT.set(was_exact);
    lower::TEST_HOST_WAVE.set(was);
    let k = super::bitcode::census::KINDS.iter().position(|k| *k == "barrier").expect("barrier");
    let shader = shader.map(|shader| {
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        (shader, census.expect("census of the shader kept").counts[k])
    });
    (shader, tried)
}

/// [`chain_result`] of a program that translates.
fn chain(native: &NativeProgram, first: bool) -> (HostShader, u32) {
    chain_result(native, first).0.expect("emit")
}

#[test]
fn a_first_lane_read_where_one_thread_runs_is_that_threads_own() {
    // Thread s1 alone runs the loop: the console wave's first lane is that thread, and no lane of
    // the other host wave is there to ask.
    assert_eq!(exact_wave(&one_wave_scan(false), true).map_err(|e| e.to_string()), Ok(Some(32)));
    // `=0`: refused as before
    let error = exact_wave(&one_wave_scan(false), false).expect_err("the switch off refuses the read");
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
}

#[test]
fn a_first_lane_read_under_a_guard_of_its_own_still_asks_the_other_half() {
    // EXEC narrowed again inside the region: with no lane left the console reads lane 0.
    let error = exact_wave(&one_wave_scan(true), true).expect_err("the guard keeps the exchange");
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
}

/// A group of 32 x 2 threads (one console wave), 512 bytes of LDS: `v_mbcnt_lo` (the halves
/// exchange), then the threads of column 0, (0, 0) and (0, 1), one in each host wave, store the
/// first lane of their row number (0 on the console) at LDS dword 32y + x in a region of their own
/// (it writes LDS and reads none); every thread stores its dword at out[32y + x] and its
/// `v_mbcnt_lo` at out[64 + 32y + x].
fn first_lane_of_column() -> NativeProgram {
    let mut region = vec![
        0x7E22_0501, // v_readfirstlane_b32 s17, v1
        0x7E0A_0211, // v_mov_b32 v5, s17
    ];
    region.extend(ds2(OP_DS_WRITE_B32, 0, 9, 5, 0, 0, 0)); // ds_write_b32 v9, v5
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.extend([
        0x3410_0285, // v_lshlrev_b32 v8, 5, v1
        0x4A10_0108, // v_add_nc_u32 v8, v8, v0: 32y + x
        0x3412_1082, // v_lshlrev_b32 v9, 2, v8
    ]);
    body.extend(thread_region(CMP_TID_0, &region));
    body.extend(ds2(OP_DS_READ_B32, 7, 9, 0, 0, 0, 0)); // ds_read_b32 v7, v9
    body.push(WAITCNT_LGKM0);
    body.extend(store_at(7, 9, 0));
    body.extend(store_at(10, 9, 256));
    let mut native = native_of(&body, true, 64);
    native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 11 | 1 << 15, threads: [32, 2, 1] });
    native
}

#[test]
fn a_first_lane_read_in_a_two_dimensional_group_is_not_taken_as_one_threads() {
    // `v_cmp_eq(v0, 0)` is a column of the group there, not one thread: two threads in two host
    // waves of one console wave.
    let error = exact_wave(&first_lane_of_column(), true).expect_err("two threads keep the exchange");
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
    // and the region of a column of the clear-and-scan in a 64 x 2 group, which reads and writes
    // LDS, is not taken either
    assert_eq!(exact_wave(&clear_and_scan(2, false, [64, 2, 1]), true).map_err(|e| e.to_string()), Ok(Some(64)));
}

#[test]
fn a_one_thread_region_costs_no_group_barrier_per_access() {
    let (_, two) = chain(&clear_and_scan(2, false, [128, 1, 1]), true);
    let (_, six) = chain(&clear_and_scan(6, false, [128, 1, 1]), true);
    // The region's accesses and first-lane reads add no barrier, however many.
    assert_eq!(two, six, "group barriers with 2 and with 6 pairs of stores in the region");
    // The two `s_barrier`s, the barrier before each of the two accesses every thread makes, and
    // the halves meeting on the region's way in and way out (`lds_meetings`): its writes reach
    // the code after it, and what came before reaches it.
    assert_eq!(two, 6, "group barriers with the region taken whole");
    // `=0`: the split form as before, a barrier before each of the region's accesses
    let (_, two_off) = chain(&clear_and_scan(2, false, [128, 1, 1]), false);
    let (_, six_off) = chain(&clear_and_scan(6, false, [128, 1, 1]), false);
    assert_eq!(six_off - two_off, 4, "the split form: one barrier per store");
    eprintln!("group barriers: {two} with the switch, {two_off} and {six_off} without");
}

/// One console wave (64 threads), 512 bytes of LDS: `v_mbcnt_lo` (the halves exchange), then the
/// lanes `cmp` picks (a VOPC into vcc) read LDS dword `from`, add 1 and write dword 0 in a region
/// of their own; then every thread stores dword 0 at out[t] and its `v_mbcnt_lo` at out[64 + t].
/// `rewrite`: v0 is `v0 >> 6` before the compare (no longer the thread id).
fn add_one_region(cmp: u32, from: u32, rewrite: bool) -> NativeProgram {
    let mut region = ds2(OP_DS_READ_B32, 4, 3, 0, 0, 4 * from, 0).to_vec(); // ds_read_b32 v4, v3 offset:4·from
    region.extend([WAITCNT_LGKM0, 0x4A08_0881]); // v_add_nc_u32 v4, 1, v4
    region.extend(ds2(OP_DS_WRITE_B32, 0, 3, 4, 0, 0, 0)); // ds_write_b32 v3, v4
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.extend([
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E06_0280, // v_mov_b32 v3, 0
    ]);
    if rewrite {
        body.push(0x2C00_0086); // v_lshrrev_b32 v0, 6, v0
    }
    body.extend(thread_region(cmp, &region));
    body.extend(ds2(OP_DS_READ_B32, 7, 3, 0, 0, 0, 0)); // ds_read_b32 v7, v3
    body.push(WAITCNT_LGKM0);
    body.extend(store_at(7, 1, 0));
    body.extend(store_at(10, 1, 256));
    let mut native = native_of(&body, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// One console wave (64 threads), 512 bytes of LDS: `v_mbcnt_lo` (the halves exchange), then
/// threads 31 and 32, one in each host wave, store the first lane of their thread ids (31 on the
/// console) at LDS dword t in a region of their own (it writes LDS and reads none); every thread
/// stores dword t at out[t] and its `v_mbcnt_lo` at out[64 + t].
fn first_lane_of_two() -> NativeProgram {
    let mut region = vec![
        0x7E22_0500, // v_readfirstlane_b32 s17, v0
        0x7E0A_0211, // v_mov_b32 v5, s17
    ];
    region.extend(ds2(OP_DS_WRITE_B32, 0, 1, 5, 0, 0, 0)); // ds_write_b32 v1, v5
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.extend([
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_00FF, // v_add_nc_u32 v2, lit, v0
        0xFFFF_FFE1, // -31
    ]);
    body.extend(thread_region(0x7D88_0482, &region)); // v_cmp_gt_u32 vcc, 2, v2: threads 31 and 32
    body.extend(ds2(OP_DS_READ_B32, 7, 1, 0, 0, 0, 0)); // ds_read_b32 v7, v1
    body.push(WAITCNT_LGKM0);
    body.extend(store_at(7, 1, 0));
    body.extend(store_at(10, 1, 256));
    let mut native = native_of(&body, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// One console wave (64 threads): `v_mbcnt_lo` (the halves exchange), then in a region of the
/// threads below s0 a loop that each round lets the lane whose number is s5 leave
/// (`v_cmp_eq_u32 vcc, s5, v0`, `s_andn2_b64 exec, exec, vcc`, s5 + 1, `s_cbranch_execnz`); after
/// it EXEC is the region's again and every thread stores the first lane of the thread ids (0 on
/// the console) at out[t]. The loop's exit is taken by one lane a round, but by every lane of the
/// region in all.
fn first_lane_after_a_loop() -> NativeProgram {
    let mut region = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D84_0005, // loop: v_cmp_eq_u32 vcc, s5, v0
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0x8005_8105, // s_add_u32 s5, s5, 1
        0xBF89_FFFC, // s_cbranch_execnz loop
        0x88FE_067E, // s_or_b64 exec, exec, s[6:7]
        0x7E22_0500, // v_readfirstlane_b32 s17, v0
        0x7E0C_0211, // v_mov_b32 v6, s17
    ];
    region.extend(store_at(6, 1, 0));
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.push(0x3402_0082); // v_lshlrev_b32 v1, 2, v0
    body.extend(thread_region(0x7D88_0000, &region)); // v_cmp_gt_u32 vcc, s0, v0
    body.extend(store_at(10, 1, 256));
    native_of(&body, true, 64)
}

/// One console wave (64 threads), 512 bytes of LDS: `v_mbcnt_lo` (the halves exchange); thread 0
/// adds 1 to LDS dword t in a region of its own and reads the result's first lane into s5 (0
/// before); after the region, the whole wave skips a store to LDS when s5 is 0 (the console's
/// s5 is thread 0's value in every lane), then every thread stores its dword at out[t].
fn first_lane_read_after_its_region() -> NativeProgram {
    let mut region = ds2(OP_DS_READ_B32, 3, 1, 0, 0, 0, 0).to_vec(); // ds_read_b32 v3, v1
    region.extend([WAITCNT_LGKM0, 0x4A06_0681]); // v_add_nc_u32 v3, 1, v3
    region.extend(ds2(OP_DS_WRITE_B32, 0, 1, 3, 0, 0, 0)); // ds_write_b32 v1, v3
    region.push(0x7E0A_0503); // v_readfirstlane_b32 s5, v3
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.extend([
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0287, // v_mov_b32 v2, 7
        0xBE85_0380, // s_mov_b32 s5, 0
    ]);
    body.extend(thread_region(CMP_TID_0, &region));
    let write = ds2(OP_DS_WRITE_B32, 0, 1, 2, 0, 0, 0); // ds_write_b32 v1, v2
    body.extend([0xBF06_8005, 0xBF85_0000 | write.len() as u32]); // s_cmp_eq_u32 s5, 0; s_cbranch_scc1 past the store
    body.extend(write);
    body.extend(ds2(OP_DS_READ_B32, 7, 1, 0, 0, 0, 0)); // ds_read_b32 v7, v1
    body.push(WAITCNT_LGKM0);
    body.extend(store_at(7, 1, 0));
    let mut native = native_of(&body, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

#[test]
fn a_program_with_no_one_thread_region_keeps_its_form() {
    let two_threads = 0x7D88_0082; // v_cmp_gt_u32 vcc, 2, v0
    let mut wrong = Vec::new();
    for (name, native) in [
        ("a column of a 64 x 2 group: two threads, one in each console wave", clear_and_scan(2, false, [64, 2, 1])),
        ("thread s1's first-lane read under a guard of its own", clear_and_scan(2, true, [128, 1, 1])),
        ("two threads reading and writing one dword", add_one_region(two_threads, 0, false)),
        ("two threads reading one dword and writing another", add_one_region(two_threads, 1, false)),
        ("v0 == 0 after v0 was rewritten: 64 threads", add_one_region(CMP_TID_0, 0, true)),
        ("a first-lane read of two threads in two host waves", first_lane_of_two()),
        ("a first-lane read after a loop each lane leaves on its own round", first_lane_after_a_loop()),
    ] {
        let (on, tried) = chain_result(&native, true);
        let (off, _) = chain_result(&native, false);
        let (on, off) = (on.expect(name).0, off.expect(name).0);
        if tried == 0 {
            wrong.push(format!("{name}: not a program the split form without skips takes"));
        }
        if on.dxil != off.dxil {
            wrong.push(format!("{name}: the switch changed it"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_first_lane_read_whose_value_leaves_its_region_is_not_taken_as_one_threads() {
    // The forms after the split form are as before: thread 0's first-lane read seen by the whole
    // console wave after the region is no one thread's.
    let native = first_lane_read_after_its_region();
    let (on, tried) = chain_result(&native, true);
    // The premise the one-thread rule leans on: the join after the region merges the s5 the
    // region made, so the form without skips keeps that skip (`ir::without_skips`) and, with no
    // early-out either, takes nothing; the attempt before it is never made. A form without skips
    // that dropped such a skip, or an attempt made without it, shows here.
    assert_eq!(tried, 0, "a program whose first lane leaves its region reached the attempt before the split form");
    let on = on.map(|(s, _)| s.dxil).map_err(|e| e.to_string());
    let off = chain_result(&native, false).0.map(|(s, _)| s.dxil).map_err(|e| e.to_string());
    assert!(on == off, "the switch changed a program whose first lane leaves its region");
}

#[test]
fn a_first_lane_read_whose_scalar_is_read_past_its_region_keeps_the_exchange_in_the_attempt() {
    // The same program lowered straight in the attempt, as if the split form had taken it: the
    // one-thread rule is checked where it is used, not only through the form without skips. s5
    // reaches the code after the region through the join, where the console wave's other lanes
    // see thread 0's value and the other host wave would see its own 0.
    let error = exact_wave(&first_lane_read_after_its_region(), true).expect_err("the read keeps the exchange");
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
}

#[test]
fn a_first_lane_read_where_one_thread_runs_is_refused_in_the_last_forms() {
    // The rule is the attempt's only (`lds_exact::early`): the last forms `emit` tries, with the
    // lane-branch regions taken but not as the attempt before the split form, keep the exchange.
    let error = lowered_wave(&one_wave_scan(false), true, false).expect_err("the last forms refuse the read");
    assert!(error.to_string().contains("a first-lane read where not every lane runs"), "{error}");
    // and the attempt itself takes it
    assert_eq!(lowered_wave(&one_wave_scan(false), true, true).map_err(|e| e.to_string()), Ok(Some(32)));
}

#[test]
fn a_panic_inside_the_lds_regions_leaves_them_off_on_its_thread() {
    // The pipeline workers catch a translation's panic and go on with the next shader on the same
    // thread: neither the regions nor the attempt's first-lane rule may stay on after it.
    let was_exact = super::lds_exact::TEST_EXACT.replace(Some(true));
    let was_first = super::lds_exact::TEST_EXACT_FIRST.replace(Some(true));
    let first = std::panic::catch_unwind(|| super::lds_exact::with_exact_first::<()>(|| panic!("a translation that panics (expected)")));
    let after_first = (super::lds_exact::on(), super::lds_exact::with_exact(super::lds_exact::early));
    let last = std::panic::catch_unwind(|| super::lds_exact::with_exact::<()>(|| panic!("a translation that panics (expected)")));
    let after_last = super::lds_exact::on();
    super::lds_exact::TEST_EXACT_FIRST.set(was_first);
    super::lds_exact::TEST_EXACT.set(was_exact);
    assert!(first.is_err() && last.is_err(), "the closures panic");
    assert_eq!(after_first, (false, false), "(regions on, attempt's rule on) after a panic in the attempt");
    assert!(!after_last, "the regions stayed on after a panic in the last forms");
}

/// One console wave (64 threads), 512 bytes of LDS: `v_mbcnt_lo` (the halves exchange); every
/// thread t stores t + 1 at LDS dword t and sets v6 to 0; thread s1 alone reads its dword, adds s0,
/// and takes the first lane of that into s17 and on into v6, the value leaving its region in a
/// vector register (no scalar it makes is read past it); every thread stores v6 at out[t] and its
/// `v_mbcnt_lo` at out[64 + t].
fn first_lane_into_a_vector() -> NativeProgram {
    let mut region = ds2(OP_DS_READ_B32, 4, 1, 0, 0, 0, 0).to_vec(); // ds_read_b32 v4, v1
    region.extend([
        WAITCNT_LGKM0,
        0x4A08_0800, // v_add_nc_u32 v4, s0, v4
        0x7E22_0504, // v_readfirstlane_b32 s17, v4
        0x7E0C_0211, // v_mov_b32 v6, s17
    ]);
    let mut body: Vec<u32> = Vec::new();
    body.extend(MBCNT_LO_V10);
    body.extend([
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A04_0081, // v_add_nc_u32 v2, 1, v0
        0x7E0C_0280, // v_mov_b32 v6, 0
    ]);
    body.extend(ds2(OP_DS_WRITE_B32, 0, 1, 2, 0, 0, 0)); // ds_write_b32 v1, v2
    body.push(WAITCNT_LGKM0);
    body.extend(thread_region(CMP_TID_S1, &region));
    body.extend(store_at(6, 1, 0));
    body.extend(store_at(10, 1, 256));
    let mut native = native_of(&body, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// What the console stores for [`first_lane_into_a_vector`] with s0 = `add` and s1 = `who`: 128
/// dwords.
fn first_lane_into_a_vector_expected([add, who]: [u32; 2]) -> Vec<u32> {
    let mut out = vec![0u32; 128];
    for t in 0..64u32 {
        out[t as usize] = if t == who { (t + 1).wrapping_add(add) } else { 0 };
        out[64 + t as usize] = t.min(32);
    }
    out
}

#[test]
fn a_first_lane_value_that_leaves_its_region_in_a_vector_register_reaches_the_attempt() {
    // No scalar the region makes is read past it, so the form without skips takes the program and
    // the attempt before it keeps the one-thread region (the card checks its bytes below, in
    // `one_thread_regions_store_the_consoles_bytes_and_every_group_ends`).
    let native = first_lane_into_a_vector();
    let (on, tried) = chain_result(&native, true);
    let on = on.expect("emit").0;
    let (off, _) = chain(&native, false);
    assert!(tried > 0, "not a program the split form without skips takes");
    assert!(on.dxil != off.dxil, "the attempt did not keep the one-thread region");
}

/// `shader` dispatched once (one group) with root constants s0, s1 = `constants` on WARP or on
/// the card, in a thread of its own: why not, without that device or one that takes waves of 32;
/// a panic with the thread's reason if it failed, or if it has not come back after `LIMIT` (a
/// group stuck at a barrier on WARP: the card's own timeout removes the device after about 2 s,
/// which comes back as a failed dispatch).
fn dispatched_within(shader: &HostShader, constants: [u32; 2], dwords: u32, warp: bool) -> Result<Vec<u32>, String> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1};
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(60);
    let shader = shader.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        let out = (|| {
            let host = Host::new(warp).map_err(|e| format!("no device: {e}"))?;
            let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            // SAFETY: the output points at a feature structure of the size given.
            unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut waves).cast(),
                    size_of_val(&waves) as u32,
                )
            }
            .map_err(|e| format!("no wave sizes: {e}"))?;
            if !waves.WaveOps.as_bool() || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32) {
                return Err(format!("waves of {}..{} lanes", waves.WaveLaneCountMin, waves.WaveLaneCountMax));
            }
            let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                    ud[u.index as usize] = constants[d as usize];
                }
            }
            let out = host
                .dispatch(&root, &pso, &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(dwords)],
                    samplers: &[],
                    groups: [1, 1, 1],
                })
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            Ok(out[0].clone())
        })();
        let _ = tx.send(out);
    });
    match rx.recv_timeout(LIMIT) {
        Ok(out) => out,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("no answer after {LIMIT:?}: a group did not end"),
        // (the thread panicked: its reason)
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => match thread.join() {
            Err(why) => std::panic::resume_unwind(why),
            Ok(()) => panic!("the dispatch thread ended without an answer"),
        },
    }
}

#[test]
fn one_thread_regions_store_the_consoles_bytes_and_every_group_ends() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    type Expected = fn([u32; 2]) -> Vec<u32>;
    // (s0, s1): the lanes kept and the thread that runs the region, in either host wave and
    // either console wave, or one that left early
    let cases: Vec<(&str, NativeProgram, Vec<[u32; 2]>, u32, Expected)> = vec![
        (
            "clear and scan",
            clear_and_scan(4, false, [128, 1, 1]),
            vec![[128, 0], [128, 40], [128, 127], [100, 64], [100, 100], [32, 31]],
            256,
            clear_and_scan_expected,
        ),
        (
            "one-wave scan",
            one_wave_scan(false),
            vec![[0, 0], [7, 31], [7, 32], [0xFFFF_FFF0, 63]],
            128,
            one_wave_scan_expected,
        ),
        (
            "first lane into a vector",
            first_lane_into_a_vector(),
            vec![[0, 0], [5, 31], [5, 32], [0xFFFF_FFF0, 63], [9, 64]],
            128,
            first_lane_into_a_vector_expected,
        ),
    ];
    let mut ran = Vec::new();
    for (name, native, constants, dwords, expected) in cases {
        let (on, _) = chain(&native, true);
        let (off, _) = chain(&native, false);
        assert!(on.dxil != off.dxil, "{name}: the switch changes the form");
        'devices: for warp in [true, false] {
            let device = if warp { "WARP" } else { "the card" };
            for &k in &constants {
                for (form, shader) in [("exact regions", &on), ("split form", &off)] {
                    // (three times: an order the halves leave to chance would show as a difference)
                    for _ in 0..3 {
                        let got = match dispatched_within(shader, k, dwords, warp) {
                            Ok(got) => got,
                            Err(why) => {
                                eprintln!("{device}: {why}; {name} not run there");
                                continue 'devices;
                            }
                        };
                        assert_eq!(got, expected(k), "{name}, {form}, (s0, s1) = {k:?} on {device}");
                    }
                    ran.push(format!("{name}/{form}/{k:?}/{device}"));
                }
            }
        }
    }
    eprintln!("{} cases stored the console's bytes three times each: {ran:?}", ran.len());
}
