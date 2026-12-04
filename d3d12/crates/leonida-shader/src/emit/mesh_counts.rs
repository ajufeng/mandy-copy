//! A mesh program's own output counts (`LEONIDA_MESH_COUNTS=1`; off by default).
//!
//! The console program asks for its group's vertices and primitives with one lane's allocation
//! request (`s_sendmsg` GS_ALLOC_REQ, M0 = primitives << 12 | vertices). DXIL's
//! `SetMeshOutputCounts` is one call of the whole group, before every output write, which a
//! request in one lane's branch is not; so the translation tells the host the declared maxima
//! and culls every primitive slot first (`Lower::mesh_prologue`), and the host's primitive stage
//! takes every slot of every group (the heaviest of the title's mesh programs declare 128
//! vertices and 128 primitives, and ask for a meshlet's).
//!
//! With the switch the counts are the request's: [`plan`] finds a block that every thread of
//! the group runs once, that comes before every export and the request, and from whose values
//! the request's M0 follows by scalar arithmetic alone. The lowering makes M0 there (the
//! instructions between are lowered there once more), the group's first thread – the console's
//! first lane of its first wave, the one that sends the request – gives its value to the group
//! through one group-shared dword and a group barrier, and the counts are that value's. A
//! program without such a block keeps the maxima.
//!
//! Exact where the console's counts are within the declared maxima, which the hardware needs
//! too. It costs the group one barrier and one group-shared dword; what it saves is the host's
//! work on the primitive slots past the request's count. Part of the translation: the shader
//! cache keys on the switch (`translation_fingerprint` lists every `LEONIDA_*` switch the
//! translator reads).

use std::collections::{HashMap, HashSet};

use crate::gfx10::Fields;
use crate::ir::{self, EXEC, Exit, M0, Program, Reg, Value};

/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;
/// Scalar instructions lowered a second time, at the most.
const MAX_CHAIN: usize = 32;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether mesh programs get their own counts (`LEONIDA_MESH_COUNTS=1`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LEONIDA_MESH_COUNTS").is_ok_and(|v| v.trim() == "1"))
}

/// Runs `f` with [`on`] as `value` on this thread (tests).
#[cfg(test)]
pub(super) fn with_on<T>(value: bool, f: impl FnOnce() -> T) -> T {
    let was = TEST_ON.replace(Some(value));
    let r = f();
    TEST_ON.set(was);
    r
}

/// Where and how the counts are set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Plan {
    /// The IR block, and the instruction before which the counts are set (the block's length:
    /// at its end).
    pub at: (usize, usize),
    /// The scalar instructions after `at` that make M0 for the request, in program order.
    pub chain: Vec<(usize, usize)>,
    /// M0 at the request.
    pub m0: Value,
}

/// The place for the counts of `p`, whose blocks `all` says every lane runs and `cyclic` which
/// a thread can run more than once; or why there is none. The place is the deepest block that
/// dominates the request where
/// - every lane runs it, no loop comes before it and every way from the entry passes it (the
///   whole group meets at its barrier, once);
/// - it dominates every export, and none in it comes before the place;
/// - M0 at the request is made from values there by scalar arithmetic between it and the
///   request (no join of paths, no lane mask).
pub(super) fn plan(p: &Program, all: &[bool], cyclic: &[bool]) -> Result<Plan, &'static str> {
    let n = p.blocks.len();
    let mut requests = Vec::new();
    let mut exports = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            match inst.fields {
                Fields::Sopp { imm } if inst.name() == "s_sendmsg" && imm & 0xF == GS_ALLOC_REQ => {
                    requests.push((b, i));
                }
                Fields::Exp { .. } => exports.push((b, i)),
                _ => {}
            }
        }
    }
    let [(rb, ri)] = requests[..] else {
        return Err("not one allocation request");
    };
    let m0 = p.blocks[rb].insts[ri]
        .read(Reg::S(M0))
        .ok_or("an allocation request without M0")?;
    if all.len() != n || cyclic.len() != n {
        return Err("block facts of another program");
    }
    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        index[b] = k;
    }
    let idom = ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if idom[b] == b || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };
    // Where each value is made: (block, instruction), a phi at the block's start as `None`.
    let mut defs: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            defs.insert(phi.value, (b, None));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (b, Some(i)));
            }
        }
    }
    let try_at = |c: usize, k: usize| -> Result<Vec<(usize, usize)>, &'static str> {
        if !all[c] {
            return Err("no block every lane runs before the request");
        }
        // the blocks a thread passes on its way to `c`: none of them on a loop (a thread cut out
        // of one at the iteration limit would never come to the barrier)
        let mut before = vec![false; n];
        let mut work = vec![c];
        before[c] = true;
        while let Some(b) = work.pop() {
            for &q in &p.blocks[b].preds {
                if !before[q] {
                    before[q] = true;
                    work.push(q);
                }
            }
        }
        if (0..n).any(|b| before[b] && cyclic[b]) {
            return Err("a loop before the counts");
        }
        // every way from the entry passes `c`: what is reached without it holds no end
        let mut seen = vec![false; n];
        let mut work = vec![0usize];
        seen[0] = true;
        while let Some(b) = work.pop() {
            if b == c {
                continue;
            }
            if matches!(p.blocks[b].exit, Exit::End | Exit::Indirect) {
                return Err("a way through the program around the counts");
            }
            for s in p.blocks[b].exit.successors() {
                if !seen[s] {
                    seen[s] = true;
                    work.push(s);
                }
            }
        }
        if !seen[c] && c != 0 {
            return Err("a way through the program around the counts");
        }
        if exports.iter().any(|&(eb, ei)| !dominates(c, eb) || (eb == c && ei < k)) {
            return Err("an export the counts would not come before");
        }
        // M0's making, from what is there at `c`
        let ready = |v: Value| match defs.get(&v) {
            None => true,
            Some(&(db, None)) => dominates(db, c),
            Some(&(db, Some(di))) => if db == c { di < k } else { dominates(db, c) },
        };
        let mut chain = Vec::new();
        let mut visited = HashSet::new();
        let mut work = vec![m0];
        while let Some(v) = work.pop() {
            if !visited.insert(v) || ready(v) {
                continue;
            }
            let Some(&(db, Some(di))) = defs.get(&v) else {
                return Err("M0 from a join of paths");
            };
            if !dominates(c, db) {
                return Err("M0 made away from the counts");
            }
            let inst = &p.blocks[db].insts[di];
            if !matches!(inst.fields, Fields::Sop { .. }) {
                return Err("M0 made by other than scalar arithmetic");
            }
            if inst.read(Reg::S(EXEC)).is_some() || inst.write(Reg::S(EXEC)).is_some() {
                return Err("M0 made from the lane mask");
            }
            chain.push((db, di));
            if chain.len() > MAX_CHAIN {
                return Err("M0 made by a long chain");
            }
            work.extend(inst.reads.iter().map(|&(_, r)| r));
        }
        chain.sort_by_key(|&(b, i)| (index[b], i));
        chain.dedup();
        Ok(chain)
    };
    let (mut c, mut k) = (rb, ri);
    loop {
        let why = match try_at(c, k) {
            Ok(chain) => return Ok(Plan { at: (c, k), chain, m0 }),
            Err(why) => why,
        };
        if idom[c] == c || idom[c] == usize::MAX {
            return Err(why);
        }
        c = idom[c];
        k = p.blocks[c].insts.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Words of a wave64 mesh program of one console wave, up to the exports: lane 0 alone asks
    /// for `verts` vertices and `prims` primitives (M0 made in its branch, as the title's
    /// programs do). v1 holds the lane.
    fn request_words(verts: u32, prims: u32) -> Vec<u32> {
        assert!(verts <= 64 && prims <= 64);
        let mut w = Vec::new();
        w.extend([
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
            0x0002_02C1,
            0xBE80_03FF, // s_mov_b32 s0, verts
            verts,
            0xBE81_03FF, // s_mov_b32 s1, prims
            prims,
            0xBE84_047E, // s_mov_b64 s[4:5], exec
            0x7DA4_0280, // v_cmpx_eq_u32 exec, 0, v1
            0xBF88_0004, // s_cbranch_execz +4 (to s_mov_b64 exec)
            0x8F01_8C01, // s_lshl_b32 s1, s1, 12
            0x8800_0001, // s_or_b32 s0, s1, s0
            0xBEFC_0300, // s_mov_b32 m0, s0
            0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
            0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        ]);
        w
    }

    fn plan_of(words: &[u32]) -> Result<Plan, &'static str> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 16).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let all = super::super::lower::all_lane_blocks(&st).expect("no indirect exit");
        let cyclic = super::super::lower::in_cycle(&p);
        plan(&p, &all, &cyclic)
    }

    const EXPORTS: [u32; 5] = [
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xBF81_0000, // s_endpgm
    ];

    /// The request in lane 0's branch: the counts go at the end of the block before it, and the
    /// three scalar instructions in the branch that make M0 are lowered there again.
    #[test]
    fn counts_go_before_the_branch_with_m0_made_again() {
        let mut words = request_words(3, 1);
        words.extend(EXPORTS);
        let plan = plan_of(&words).unwrap();
        assert_eq!(plan.chain.len(), 3, "{plan:?}");
        assert!(plan.chain.iter().all(|&(b, _)| b != plan.at.0), "{plan:?}");
        // the place is a block's end, before the lane branch
        assert!(plan.at.1 > 0);
    }

    /// A program with two requests, or none, keeps the maxima.
    #[test]
    fn not_one_request_keeps_the_maxima() {
        let mut words = request_words(3, 1);
        words.extend([0xBF90_0009]); // a second s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        words.extend(EXPORTS);
        assert_eq!(plan_of(&words), Err("not one allocation request"));
        assert_eq!(plan_of(&EXPORTS), Err("not one allocation request"));
    }

    /// M0 made from a lane's own value (`v_readfirstlane` in the branch, a vector
    /// instruction) is not made again before the branch.
    #[test]
    fn m0_from_vector_code_in_the_branch_keeps_the_maxima() {
        let mut words = request_words(3, 1);
        // s_mov_b32 m0, s0 becomes v_readfirstlane_b32 m0, v1 (bits: VOP1 op 2, vdst=m0)
        let at = words.iter().position(|&w| w == 0xBEFC_0300).unwrap();
        words[at] = 0x7EF8_0501;
        words.extend(EXPORTS);
        assert_eq!(plan_of(&words), Err("M0 made by other than scalar arithmetic"));
    }

    /// The switch is one the shader cache keys on: the build script lists every `LEONIDA_*`
    /// switch the translator's sources name, and `translation_fingerprint` takes their values.
    #[test]
    fn the_shader_cache_keys_on_the_switch() {
        assert!(env!("LEONIDA_SHADER_SWITCHES").split(',').any(|s| s == "LEONIDA_MESH_COUNTS"));
    }

    /// The (vertex index 1, vertex index 2) fields of a primitive export: triangle (0, 1, 2).
    const TRIANGLE: u32 = 1 << 10 | 2 << 20;

    /// The test program translated: every lane of a 64-lane group exports vertex `lane` at
    /// (lane & 1 ? 3 : -1, lane & 2 ? 3 : -1) and primitive (0, 1, 2) as its own, which covers
    /// the target; lane 0 asks for 3 vertices and `prims` primitives first. On the console only
    /// the first `prims` primitive slots are drawn.
    fn mesh(prims: u32, own: bool) -> crate::emit::HostShader {
        use crate::dxbc::{Container, FourCC};
        use crate::emit::container::{self, SigElement};
        use crate::native::{HwStage, MeshIo, NativeProgram, StageIo};
        let mut words = request_words(3, prims);
        words.extend([
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04FF, // v_mul_f32 v4, 4.0, v2
            4.0f32.to_bits(),
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06FF, // v_mul_f32 v5, 2.0, v3
            2.0f32.to_bits(),
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
        ]);
        words.extend(EXPORTS);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: true,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 64,
                max_vertices: 64,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let osg1 = container::signature(&[position], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        with_on(own, || crate::emit::emit(&c, &native, &p, &st, &io, &res)).unwrap()
    }

    /// With the switch the module differs (a group-shared dword, a barrier, counts that are
    /// With `LEONIDA_MESH_AMPLIFY` a mesh shader declares the payload of the host's amplification
    /// stage in its entry's mesh state and in `PSV0` (`MSInfo.PayloadSizeInBytes`, at 8 of the
    /// runtime info), and dxil.dll, where there is one, takes it though nothing reads it.
    #[test]
    #[cfg(windows)]
    fn the_amplification_payload_validates() {
        use crate::dxbc::{Container, FourCC};
        use crate::emit::shader::{MESH_PAYLOAD_BYTES, MESH_PAYLOAD_HERE};
        let made = |on: bool| {
            MESH_PAYLOAD_HERE.set(Some(on));
            let shader = mesh(1, false);
            MESH_PAYLOAD_HERE.set(None);
            shader
        };
        let (plain, carried) = (made(false), made(true));
        assert_ne!(plain.dxil, carried.dxil);
        let payload = |dxil: &[u8]| {
            let c = Container::parse(dxil).unwrap();
            let psv = c.part(FourCC::PSV0).expect("PSV0").data;
            // The runtime info's size, then the info.
            u32::from_le_bytes(psv[4 + 8..4 + 12].try_into().unwrap())
        };
        assert_eq!((payload(&plain.dxil), payload(&carried.dxil)), (0, MESH_PAYLOAD_BYTES));
        let validator =
            super::super::validator::Validator::load(super::super::validator::Validator::default_path().as_deref()).ok();
        match validator {
            Some(mut v) => v.validate(&mut carried.dxil.clone()).unwrap_or_else(|e| panic!("with the payload: {e}")),
            None => eprintln!("no dxil.dll: emitted, not validated"),
        }
    }

    /// Translated as compute (`D3D12-MESH-COMPUTE-FALLBACK`) the switch changes nothing: the
    /// counts plan's `setMeshOutputCounts` and `emitIndices` are mesh-only operations a `cs_6_6`
    /// module may not hold, and the compute prologue (the header's instance count) must stay.
    /// dxil.dll, where there is one, takes the module.
    #[test]
    fn as_compute_the_program_keeps_the_maxima() {
        super::super::lower::TEST_MESH_COMPUTE.set(Some(true));
        let made = [0, 1, 3].map(|prims| (prims, mesh(prims, true), mesh(prims, false)));
        super::super::lower::TEST_MESH_COMPUTE.set(None);
        #[cfg(windows)]
        let mut validator = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        )
        .ok();
        for (prims, own, maxima) in made {
            assert!(own.mesh_out.is_some(), "{prims} primitives: not compute");
            assert!(
                own.dxil == maxima.dxil,
                "{prims} primitives: the counts switch changed the compute module"
            );
            #[cfg(windows)]
            if let Some(v) = validator.as_mut() {
                v.validate(&mut own.dxil.clone())
                    .unwrap_or_else(|e| panic!("{prims} primitives: {e}"));
            }
        }
    }

    /// With the switch the module differs (a group-shared dword, a barrier, counts that are
    /// no constants), and dxil.dll, where there is one, takes both: `SetMeshOutputCounts`
    /// dominates every output write.
    #[test]
    #[cfg(windows)]
    fn own_counts_validate() {
        let mut validator = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        )
        .ok();
        for prims in [0, 1, 3] {
            let (own, maxima) = (mesh(prims, true), mesh(prims, false));
            assert_ne!(own.dxil, maxima.dxil, "{prims} primitives");
            if let Some(v) = validator.as_mut() {
                for (shader, form) in [(&own, "own counts"), (&maxima, "maxima")] {
                    v.validate(&mut shader.dxil.clone())
                        .unwrap_or_else(|e| panic!("{prims} primitives, {form}: {e}"));
                }
            }
        }
        if validator.is_none() {
            eprintln!("no dxil.dll: emitted, not validated");
        }
    }

    /// On WARP (the reference rasteriser; the card is left alone): with the switch a group
    /// that asks for no primitive draws nothing, as on the console, and one
    /// that asks for one or three draws the triangle; with the declared maxima every lane's
    /// primitive is drawn whatever the request says.
    #[test]
    #[cfg(windows)]
    fn own_counts_draw_what_the_request_asks() {
        use super::super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(host) = Host::new(true) else {
            eprintln!("no SM 6.6 WARP device; skipped");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        // SAFETY: the query writes the structure of the given size.
        let queried = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            eprintln!("no mesh shaders on WARP; skipped");
            return;
        }
        let ps = super::super::tests::constant_color();
        let lit = |ms: &crate::emit::HostShader| {
            let root = host.root_signature_for(&[(ms, D3D12_SHADER_VISIBILITY_MESH)]).unwrap();
            let pso = host
                .mesh_pipeline_with(&root, &ms.dxil, &ps)
                .unwrap_or_else(|e| panic!("mesh pipeline: {e}"));
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: vec![(0, Root::Constants(vec![0]))],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                        vertex_count: 0,
                        instances: 0,
                    },
                )
                .unwrap_or_else(|e| panic!("draw: {e}"));
            texels.iter().filter(|t| t[3] != 0.0).count()
        };
        for (prims, own, want) in [(0, true, 0), (1, true, 256), (3, true, 256), (0, false, 256)] {
            let n = lit(&mesh(prims, own));
            assert_eq!(n, want, "{prims} primitives asked for, own counts {own}");
        }
        eprintln!("WARP: the mesh program drew the primitives its request asked for");
    }
}
