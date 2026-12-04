//! Raw twins that begin before their view (`shader.rs` `VIEW_BIAS_MASK`): a hand-written compute
//! program that reads a table's buffer as raw bytes (a vector load, a scalar load) and writes and
//! adds to another (a store, an atomic), all through the raw twins of their slots, lowered with
//! twins on, run on the host GPU and WARP with twins that begin 0, 4, 8 and 12 bytes early and the
//! bias in the slots' words of the table of strides: every access lands on the view's own dwords.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};

/// The program: s[8:11] the table's raw SRV, s[12:15] its raw UAV; each of four lanes copies the
/// dword at 4 * lane, lane 0's scalar load of the dword at 4 goes to 16, and each lane adds 5 to
/// the dword at 32 + 4 * lane.
const PROGRAM: &[u32] = &[
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0202,
    0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the SRV)
    0xF408_0302,
    0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
    0x3408_0082, // v_lshlrev_b32 v4, 2, v0
    0xE030_1000,
    0x8002_0104, // buffer_load_dword v1, v4, s[8:11], 0 offen
    0xE070_1000,
    0x8003_0104, // buffer_store_dword v1, v4, s[12:15], 0 offen
    0xF420_0404,
    0xFA00_0004, // s_buffer_load_dword s16, s[8:11], 0x4
    0x7E04_0210, // v_mov_b32 v2, s16
    0x38 << 26 | 0x1C << 18 | 16,
    0x80 << 24 | 3 << 16 | 2 << 8, // buffer_store_dword v2, off, s[12:15], 0 offset:16
    0x7E06_0285, // v_mov_b32 v3, 5
    0xE0C8_1020,
    0x8003_0304, // buffer_atomic_add v3, v4, s[12:15], 0 offen offset:32
    0xBF81_0000, // s_endpgm
];

/// Where the twins start in the test's heap: the SRV's (slot 0) is 2, the UAV's (1) 3.
const TWINS: u32 = 2;

fn lowered() -> lower::Lowered {
    let table = |kind, at| crate::UsedResource {
        kind,
        root: crate::RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 6,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(crate::ResourceType::Srv, 0), table(crate::ResourceType::Uav, 8)],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [4, 1, 1] }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    super::shader::RAW_VIEWS_HERE.set(Some(TWINS));
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let l = lower::lower(&lower::Parts {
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
    super::shader::RAW_VIEWS_HERE.set(None);
    l.unwrap()
}

/// The program reads each twin's bias from the table of strides that leaves the heap alone
/// (`SLOT_TABLE_STRIDES`), not the one that has the host sweep it.
#[test]
fn twins_read_their_bias_from_the_table_of_strides() {
    let l = lowered();
    assert_eq!(l.root_srvs, [super::SLOT_TABLE_STRIDES], "the bias's table alone");
    assert!(l.root_cbvs.is_empty() && l.root_uavs.is_empty());
}

#[test]
fn accesses_through_twins_begin_where_the_view_does() {
    let l = lowered();
    let mut dxil = l.dxil.clone();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil).unwrap();
    }
    let cs = HostShader {
        ray_queries: Default::default(),
        stage: super::HwStage::Cs,
        dxil,
        user_data: l.user_data.clone(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs.clone(),
        root_srvs: l.root_srvs.clone(),
        root_uavs: l.root_uavs.clone(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        mesh_out: None,
    };
    let data: Vec<u32> = (0..32u32).map(|i| 0x5100_0000 | (i * 0x0101)).collect();
    let title: Vec<u32> = vec![0xdead_beef; 32];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (backend, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&cs).unwrap_or_else(|e| panic!("{backend}: {e}"));
        for (source_bias, target_bias) in [(0u32, 0u32), (4, 8), (8, 12), (12, 4), (4, 4)] {
            // The twins begin `bias` bytes before the views; the title's slots (which the program
            // must not read) hold other bytes.
            let strides = vec![
                1 | source_bias << super::VIEW_BIAS_SHIFT,
                1 | target_bias << super::VIEW_BIAS_SHIFT,
            ];
            let views = [
                View::Buffer { data: &title, stride: Stride::Raw },
                View::RawUav(32),
                View::Buffer { data: &data, stride: Stride::Raw },
                View::RawUav(32),
            ];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5])), (1, Root::View { srv: true, data: strides })],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{backend}: {e}"));
            let (s, t) = ((source_bias / 4) as usize, (target_bias / 4) as usize);
            let mut want = vec![0u32; 32];
            for lane in 0..4 {
                want[t + lane] = data[s + lane];
                want[t + 8 + lane] = 5;
            }
            want[t + 4] = data[s + 1];
            let label = format!("{backend}, twins {source_bias} and {target_bias} bytes early");
            assert_eq!(out.len(), 2, "{label}: two UAVs");
            assert_eq!(out[0], vec![0; 32], "{label}: the title's UAV is not written");
            assert_eq!(out[1], want, "{label}");
            eprintln!("{label}: right");
        }
        ran += 1;
    }
    if ran == 0 {
        eprintln!("no D3D12 device; the dispatch is skipped");
    }
}

fn mubuf(op: u32, vdata: u32, vaddr: u32, srsrc: u32, idxen: bool, offen: bool, offset: u32) -> [u32; 2] {
    [
        0x38 << 26 | op << 18 | u32::from(idxen) << 13 | u32::from(offen) << 12 | (offset & 0xFFF),
        0x80 << 24 | (srsrc >> 2) << 16 | vdata << 8 | vaddr,
    ]
}

fn v_mov_lit(vdst: u32, literal: u32) -> [u32; 2] {
    [0x7E00_02FF | (vdst << 17), literal]
}

/// 32-bit sentinel (`u32::MAX` / `-1`) and negative (`x - 4` at `x = 0`) offsets must stay out of
/// bounds when biased: wrapping `0xFFFF_FFF8 + 8` or `0xFFFF_FFFC + 8` modulo `2^32` would land in
/// the 16-byte prefix before the view and read or corrupt the preceding suballocation.
#[test]
fn sentinel_and_wrapped_offsets_stay_out_of_bounds_on_biased_twins() {
    let mut code = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (structured SRV, stride 8)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (raw SRV, stride 4)
        0xF408_0402,
        0xFA00_0040, // s_load_dwordx4 s[16:19], s[4:5], 0x40 (raw UAV, stride 4)
    ];
    // Control: element 0 of structured SRV (stride 8) -> dwords 0 and 1 at UAV +0 and +4.
    code.extend_from_slice(&v_mov_lit(1, 0));
    code.extend_from_slice(&mubuf(0x0C, 2, 1, 8, true, false, 0));
    code.extend_from_slice(&mubuf(0x0C, 3, 1, 8, true, false, 4));
    code.extend_from_slice(&mubuf(0x1C, 2, 0, 16, false, false, 0));
    code.extend_from_slice(&mubuf(0x1C, 3, 0, 16, false, false, 4));

    // Sentinel element = 0xFFFF_FFFF (-1) on structured SRV (stride 8):
    // (-1 * 8 + 0) = 0xFFFF_FFF8 and (-1 * 8 + 4) = 0xFFFF_FFFC must both read 0, never twin[0..3].
    code.extend_from_slice(&v_mov_lit(1, u32::MAX));
    code.extend_from_slice(&mubuf(0x0C, 2, 1, 8, true, false, 0));
    code.extend_from_slice(&mubuf(0x0C, 3, 1, 8, true, false, 4));
    code.extend_from_slice(&mubuf(0x1C, 2, 0, 16, false, false, 8));
    code.extend_from_slice(&mubuf(0x1C, 3, 0, 16, false, false, 12));

    // Raw neighbor lookbehind `x - 4` at `x = 0` (`0xFFFF_FFFC`) and multi-dword `dwordx4` at
    // `0xFFFF_FFF0` must read 0 for every component.
    code.extend_from_slice(&v_mov_lit(1, 0xFFFF_FFFC));
    code.extend_from_slice(&mubuf(0x0C, 2, 1, 12, false, true, 0));
    code.extend_from_slice(&mubuf(0x1C, 2, 0, 16, false, false, 16));
    code.extend_from_slice(&v_mov_lit(1, 0xFFFF_FFF0));
    code.extend_from_slice(&mubuf(0x0E, 4, 1, 12, false, true, 0)); // buffer_load_dwordx4 v[4:7]
    for k in 0..4u32 {
        code.extend_from_slice(&mubuf(0x1C, 4 + k, 0, 16, false, false, 20 + 4 * k));
    }
    // Straddling sub-dword load `buffer_load_ushort` at `0xFFFF_FFFF` (`within = 3`,
    // `aligned = 0xFFFF_FFFC`, `next` clamped instead of wrapping to `0`) must also read 0.
    code.extend_from_slice(&v_mov_lit(1, u32::MAX));
    code.extend_from_slice(&mubuf(0x0A, 2, 1, 12, false, true, 0));
    code.extend_from_slice(&mubuf(0x1C, 2, 0, 16, false, false, 40));

    // Scalar load at soffset = 0xFFFF_FFFC (-4): s_mov_b32 s20, -4; s_buffer_load_dword s21, s[12:15], s20
    code.extend_from_slice(&[
        0xBE94_03FF,
        0xFFFF_FFFC,
        0xF420_0546,
        0x14 << 25,
    ]);
    code.push(0x7E04_0215); // v_mov_b32 v2, s21
    code.extend_from_slice(&mubuf(0x1C, 2, 0, 16, false, false, 36));

    // Out-of-bounds UAV store (`0xFFFF_FFF8`) and UAV atomic add (`0xFFFF_FFFC`) must drop, never
    // writing into the pre-view bytes `[0..target_bias)` of the target twin.
    code.extend_from_slice(&v_mov_lit(2, 0xBAD0_CAFE));
    code.extend_from_slice(&v_mov_lit(1, 0xFFFF_FFF8));
    code.extend_from_slice(&mubuf(0x1C, 2, 1, 16, false, true, 0));
    code.extend_from_slice(&v_mov_lit(2, 7));
    code.extend_from_slice(&v_mov_lit(1, 0xFFFF_FFFC));
    code.extend_from_slice(&mubuf(0x32, 2, 1, 16, false, true, 0));
    code.push(0xBF81_0000); // s_endpgm

    let entry = |kind, at, stride| crate::UsedResource {
        kind,
        root: crate::RootType::Table,
        table_offset_dwords: at,
        lower_bound: at / 8,
        stride,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            entry(crate::ResourceType::Srv, 0, 8),
            entry(crate::ResourceType::Srv, 8, 4),
            entry(crate::ResourceType::Uav, 16, 4),
        ],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    // `RAW_VIEWS` is a power-of-two bit (`index | first`), so 4 slots + 4 twins.
    const LOCAL_TWINS: u32 = 4;
    super::shader::RAW_VIEWS_HERE.set(Some(LOCAL_TWINS));
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let l = lower::lower(&lower::Parts {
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
    super::shader::RAW_VIEWS_HERE.set(None);
    let l = l.unwrap();
    let mut dxil = l.dxil.clone();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil).unwrap();
    }
    let cs = HostShader {
        ray_queries: Default::default(),
        stage: super::HwStage::Cs,
        dxil,
        user_data: l.user_data.clone(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs.clone(),
        root_srvs: l.root_srvs.clone(),
        root_uavs: l.root_uavs.clone(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        mesh_out: None,
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (backend, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&cs).unwrap_or_else(|e| panic!("{backend}: {e}"));
        for (source_bias, target_bias) in [(0u32, 0u32), (4, 8), (8, 12), (12, 8)] {
            let s = (source_bias / 4) as usize;
            let t = (target_bias / 4) as usize;
            // Fill the pre-view prefix `[0..s]` with non-zero poison floats/ints (`0x7f7f_7f7f`)
            // and the view's own dwords `[s..]` with known payload.
            let mut src_words = vec![0x7f7f_7f7fu32; 32];
            for (offset, slot) in src_words.iter_mut().skip(s).enumerate() {
                *slot = 0x6200_0000 | (offset as u32 * 0x0101);
            }
            let title_dummy = vec![0xdead_beefu32; 32];
            let strides = vec![
                8 | source_bias << super::VIEW_BIAS_SHIFT,
                4 | source_bias << super::VIEW_BIAS_SHIFT,
                4 | target_bias << super::VIEW_BIAS_SHIFT,
                0,
            ];
            let views = [
                View::Buffer { data: &title_dummy, stride: Stride::Raw },
                View::Buffer { data: &title_dummy, stride: Stride::Raw },
                View::RawUav(32),
                View::Buffer { data: &title_dummy, stride: Stride::Raw },
                View::Buffer { data: &src_words, stride: Stride::Raw },
                View::Buffer { data: &src_words, stride: Stride::Raw },
                View::RawUav(32),
                View::Buffer { data: &title_dummy, stride: Stride::Raw },
            ];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5])), (1, Root::View { srv: true, data: strides })],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{backend}: {e}"));
            let mut want = vec![0u32; 32];
            want[t] = src_words[s];
            want[t + 1] = src_words[s + 1];
            // Slots t + 2 .. t + 9 are all OOB reads and must be 0; pre-view `[0..t]` must stay 0.
            let label = format!("{backend}, source_bias={source_bias}, target_bias={target_bias}");
            assert_eq!(out[1], want, "{label}: wrapped OOB accesses touched pre-view twin bytes");
        }
    }
}

/// A program picking structured buffers from `ResourceHeap` (`SLOT_STRIDES`) alongside biased raw
/// twins (`SLOT_TABLE_STRIDES`) validates cleanly and keeps `element = u32::MAX` out of bounds.
#[test]
fn resource_heap_structured_twins_validate_and_guard_wrapped_elements() {
    let mut code = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5 (slot 0 * 32)
        0x8F07_8501, // s_lshl_b32 s7, s1, 5 (slot 1 * 32)
        0xF408_0202,
        0x06 << 25,  // s_load_dwordx4 s[8:11], s[4:5], s6
        0xF408_0302,
        0x07 << 25,  // s_load_dwordx4 s[12:15], s[4:5], s7
    ];
    // Read element `lane` (v0) at offset 4, and sentinel element `-1` at offset 4.
    code.extend_from_slice(&mubuf(0x0C, 2, 0, 8, true, false, 4));
    code.extend_from_slice(&v_mov_lit(1, u32::MAX));
    code.extend_from_slice(&mubuf(0x0C, 3, 1, 8, true, false, 4));
    code.push(0x3408_0083); // v_lshlrev_b32 v4, 3, v0 (8 bytes per lane)
    code.extend_from_slice(&mubuf(0x1C, 2, 4, 12, false, true, 0));
    code.extend_from_slice(&mubuf(0x1C, 3, 4, 12, false, true, 4));
    code.push(0xBF81_0000); // s_endpgm

    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 6,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 4, user_data: 4, slot: 1 },
        ],
        used: Vec::new(),
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [2, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    super::shader::RAW_VIEWS_HERE.set(Some(TWINS));
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let l = lower::lower(&lower::Parts {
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
    super::shader::RAW_VIEWS_HERE.set(None);
    let l = l.unwrap();
    assert!(
        l.root_srvs.contains(&super::SLOT_STRIDES)
            && l.root_srvs.contains(&super::SLOT_TABLE_STRIDES),
        "ResourceHeap structured twin program declares both stride SRVs: {:?}",
        l.root_srvs
    );
    let mut dxil = l.dxil.clone();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil).unwrap();
    }
    let cs = HostShader {
        ray_queries: Default::default(),
        stage: super::HwStage::Cs,
        dxil,
        user_data: l.user_data.clone(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs.clone(),
        root_srvs: l.root_srvs.clone(),
        root_uavs: l.root_uavs.clone(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        mesh_out: None,
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (backend, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(&cs).unwrap_or_else(|e| panic!("{backend}: {e}"));
        for bias in [8u32, 12] {
            let s = (bias / 4) as usize;
            let mut src_words = vec![0x7f80_0001u32; 24];
            for k in s..24 {
                src_words[k] = 0x3300_0000 + (k - s) as u32;
            }
            let dummy = vec![0xdead_beefu32; 24];
            let strides = vec![8 | bias << super::VIEW_BIAS_SHIFT, 1];
            let views = [
                View::Buffer { data: &dummy, stride: Stride::Raw },
                View::RawUav(16),
                View::Buffer { data: &src_words, stride: Stride::Raw },
                View::RawUav(16),
            ];
            // User data: s0 = 0 (slot 0), s1 = 1 (slot 1), heap base = 0.
            let mut user = vec![0u32; cs.user_data_dwords() as usize];
            for u in &cs.user_data {
                if u.root == crate::RootType::Constants && u.dword == 1 {
                    user[u.index as usize] = 1;
                }
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(user)),
                            (1, Root::View { srv: true, data: strides.clone() }),
                            (2, Root::View { srv: true, data: strides }),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{backend}: {e}"));
            let mut want = vec![0u32; 16];
            want[0] = src_words[s + 1]; // lane 0: element 0, +4 bytes
            want[1] = 0;                // lane 0: element -1, +4 bytes -> OOB 0
            want[2] = src_words[s + 3]; // lane 1: element 1, +4 bytes (stride 8 -> +12 bytes)
            want[3] = 0;                // lane 1: element -1, +4 bytes -> OOB 0
            assert_eq!(out[1], want, "{backend}, bias={bias}");
        }
    }
}
