//! The ray-tracing node test end to end: a synthetic compute program that
//! runs `image_bvh64_intersect_ray` (or the 32-bit form) once per thread,
//! lowered to DXIL, validated by `dxil.dll` when present, run on the host
//! GPU and WARP, and compared dword for dword with the CPU reference
//! ([`crate::bvh`]).
//!
//! The nodes are in a raw buffer. Two ways to name it are run: the
//! buffer's descriptor from the program's table (a resource of the host,
//! [`crate::resource::BvhNodes::Resource`]), and the title's way, a
//! descriptor of numbers over title memory with the structure's address in
//! the node pointer or in the descriptor. These tests have no host that
//! keeps copies of title memory and their directory, so for the second
//! they put a stand-in under the node reader
//! (`lower::intersect::TEST_MEMORY`); without it the same program reads
//! through the directory, which is only checked to lower and validate.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::lower::intersect::TEST_MEMORY;
use super::{HostShader, lower, validator};
use crate::bvh::{self, Ray, tests as nodes};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::resource::BvhNodes;
use crate::{ShaderError, io, ir, resource, structure};

/// Threads of one group, each with its own record.
const THREADS: u32 = 32;
/// Bytes of a thread's record: the node pointer (two dwords), the ray's
/// extent, origin, direction and inverse direction, and whether the
/// thread runs the instruction.
const RECORD: u32 = 64;
/// Where the nodes start in the buffer.
const NODES: u32 = THREADS * RECORD;
/// What the result registers hold before the instruction.
const BEFORE: [u32; 4] = [1, 2, 3, 4];

/// How the program names the nodes' memory.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Descriptor {
    /// The buffer's descriptor from the table.
    Table,
    /// Numbers, as the title builds it: dwords 0 and 1 (the base address
    /// in 256-byte units and the box sorting bit); the size and the rest of
    /// the flags as the title sets them.
    Numbers(u32, u32),
}

/// The descriptor the title builds for the 64-bit form: the whole address
/// space, sorted boxes, barycentrics returned.
pub(super) const WHOLE: Descriptor = Descriptor::Numbers(0, bvh::BOX_SORT);

/// The program: per thread, the record's twelve operand dwords in v1-v12,
/// the instruction's result in v13-v16 (under a lane mask of the threads
/// whose record says so), stored to the UAV at 16 bytes a thread.
pub(super) fn program(wide: bool, descriptor: Descriptor) -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        // v_mov_b32 v13+k, 1+k
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k));
    }
    let rsrc = match descriptor {
        Descriptor::Table => 8,
        Descriptor::Numbers(word0, word1) => {
            // s_mov_b32 s24, word0
            w.extend([0xBE98_03FF, word0]);
            if word1 == bvh::BOX_SORT {
                // As the title makes it.
                w.push(0xBE99_0B81); // s_brev_b32 s25, 1
            } else {
                w.extend([0xBE99_03FF, word1]); // s_mov_b32 s25, word1
            }
            w.extend([
                0xBE9A_03C1, // s_mov_b32 s26, -1
                0xBE9B_03FF,
                0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            ]);
            24
        }
    };
    w.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
    ]);
    let first = 0x0000_0D01 | (rsrc >> 2) << 16;
    if wide {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF19C_9F07, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    } else {
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF198_9F07, first, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
    }
    w.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

pub(super) fn native(words: &[u32]) -> NativeProgram {
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 22,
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
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers the program; the DXIL is validated when the validator is there.
fn build(
    wide: bool,
    descriptor: Descriptor,
) -> Result<(HostShader, resource::Resources), ShaderError> {
    build_compute_shader(&native(&program(wide, descriptor)))
}

/// `native`, a compute program, translated (the tests' own way: no container).
pub(super) fn build_compute_shader(
    native: &NativeProgram,
) -> Result<(HostShader, resource::Resources), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native).expect("io::raise");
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
    })?;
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
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Ok((shader, res))
}

/// One thread's test: a node (by its index in the node list), the kind its
/// pointer carries, and the ray; `None` leaves the thread masked out.
type Case = Option<(usize, u32, Ray)>;

/// The scene: node dwords (a 32-bit box node takes 32, the others 16) and
/// where each node starts, in dwords from the first node.
struct Scene {
    words: Vec<u32>,
    starts: Vec<usize>,
}

impl Scene {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            starts: Vec::new(),
        }
    }

    /// Adds a node of `dwords` (16 or 32) and returns its index.
    fn add(&mut self, node: [u32; 28], dwords: usize) -> usize {
        self.starts.push(self.words.len());
        let mut padded = [0u32; 32];
        padded[..28].copy_from_slice(&node);
        // Bytes the instruction must not read as part of the node: what
        // follows a 64-byte node, and a box node's last 16 bytes.
        for w in padded.iter_mut().skip(if dwords == 16 { 16 } else { 28 }) {
            *w = 0x7fc0_dead;
        }
        self.words.extend(&padded[..dwords]);
        self.starts.len() - 1
    }

    /// The pointer of node `n` with `kind`, counted from the first node.
    fn pointer(&self, n: usize, kind: u32) -> u32 {
        (4 * self.starts[n] as u32) >> 3 | kind
    }

    /// What the instruction reads of node `n`.
    fn node(&self, n: usize) -> [u32; 28] {
        std::array::from_fn(|k| self.words.get(self.starts[n] + k).copied().unwrap_or(0))
    }
}

/// A small generator of repeatable numbers.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// A float in -1..1 in steps of 1/4096 (exactly representable).
    fn unit(&mut self) -> f32 {
        (self.next() % 8193) as f32 / 4096.0 - 1.0
    }

    fn vector(&mut self, scale: f32) -> [f32; 3] {
        [
            self.unit() * scale,
            self.unit() * scale,
            self.unit() * scale,
        ]
    }
}

/// The scene and batches of cases over it.
fn scene() -> (Scene, Vec<Vec<Case>>) {
    let mut s = Scene::new();
    let mut g = Numbers(0x5eed);
    const UNIT: [f32; 6] = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    let moved =
        |b: [f32; 6], by: [f32; 3]| -> [f32; 6] { std::array::from_fn(|k| b[k] + by[k % 3]) };
    let off = [f32::NAN; 6];
    let mut box_nodes = Vec::new();
    // The boxes of the reference's own tests, in both widths.
    let lined = [
        moved(UNIT, [30.0, 0.0, 0.0]),
        moved(UNIT, [10.0, 0.0, 0.0]),
        moved(UNIT, [10.0, 5.0, 0.0]),
        moved(UNIT, [20.0, 0.0, 0.0]),
    ];
    let ids = [0x105, 0x20c, 0x304, 0x400];
    box_nodes.push((s.add(nodes::box32(ids, lined), 32), 5));
    box_nodes.push((s.add(nodes::box16(ids, lined), 16), 4));
    // Boxes around the origin, one switched off, one child missing.
    let around = [
        UNIT,
        moved(UNIT, [0.5, 0.5, 0.5]),
        off,
        [-4.0, -0.25, -0.25, 4.0, 0.25, 0.25],
    ];
    let ids2 = [8, bvh::NONE, 24, 0x1fff_fffc];
    box_nodes.push((s.add(nodes::box32(ids2, around), 32), 5));
    box_nodes.push((s.add(nodes::box16(ids2, around), 16), 4));
    // A child that is not there with inverted infinite bounds (the title's
    // builder leaves such slots): every ray "enters" it at minus infinity.
    let mut empty = lined;
    empty[1] = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let ids3 = [0x105, bvh::NONE, 0x304, 0x400];
    box_nodes.push((s.add(nodes::box32(ids3, empty), 32), 5));
    // Random boxes.
    for n in 0..6 {
        let boxes: [[f32; 6]; 4] = std::array::from_fn(|_| {
            let (c, h) = (g.vector(8.0), g.vector(2.0).map(f32::abs));
            std::array::from_fn(|k| c[k % 3] + if k < 3 { -h[k] } else { h[k - 3] })
        });
        let ids: [u32; 4] = std::array::from_fn(|k| 0x1000 * (n + 1) + 8 * k as u32 + 5);
        if n % 2 == 0 {
            box_nodes.push((s.add(nodes::box32(ids, boxes), 32), 5));
        } else {
            box_nodes.push((s.add(nodes::box16(ids, boxes), 16), 4));
        }
    }
    // Triangles: one of the reference's tests, a pair as the title's
    // builder stores it, all four triangles of a full node with turned
    // ids, random ones.
    let mut triangle_nodes = Vec::new();
    let front = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];
    triangle_nodes.push((s.add(nodes::triangles(&front, 9), 16), 0));
    let pair = s.add(
        nodes::triangles(
            &[front[0], front[1], front[2], [2.0, 2.0, 5.0]],
            9 | 0x80 | 6 << 8,
        ),
        16,
    );
    triangle_nodes.extend([(pair, 0), (pair, 1)]);
    let five = [
        [-3.0, -1.0, 6.0],
        [-1.0, 2.0, 6.5],
        [1.0, -1.0, 6.0],
        [3.0, 2.0, 6.5],
        [5.0, -1.0, 7.0],
    ];
    // I and J per triangle: (1, 2), (2, 0), (0, 1), (1, 2).
    let full = s.add(nodes::triangles(&five, 9 | 2 << 8 | 4 << 16 | 9 << 24), 16);
    triangle_nodes.extend((0..4).map(|k| (full, k)));
    for _ in 0..5 {
        let c = g.vector(6.0);
        let v: [[f32; 3]; 3] = std::array::from_fn(|_| {
            let d = g.vector(3.0);
            [c[0] + d[0], c[1] + d[1], c[2] + d[2]]
        });
        triangle_nodes.push((s.add(nodes::triangles(&v, 9), 16), 0));
    }
    let mut cases: Vec<Case> = Vec::new();
    // Rays of the reference's tests against the lined-up boxes.
    for &(n, kind) in &box_nodes[..2] {
        for (origin, direction, extent) in [
            ([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
            ([0.0; 3], [1.0, 0.0, 0.0], 19.5),
            ([0.0; 3], [1.0, 0.0, 0.0], 19.0),
            ([0.0; 3], [-1.0, 0.0, 0.0], 1000.0),
            ([40.0, 0.0, 0.0], [-2.0, 0.0, 0.0], 1000.0),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            ([0.0, 0.5, 0.25], [1.0, -0.0, 0.0], 1000.0),
            ([0.0; 3], [0.0; 3], 1000.0),
        ] {
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Random rays at every box node, half of them aimed at a box.
    for &(n, kind) in &box_nodes {
        let words = s.node(n);
        let boxes = if kind == 5 {
            bvh::boxes32(&words)
        } else {
            bvh::boxes16(&words)
        };
        for k in 0..12 {
            let origin = g.vector(12.0);
            let direction = if k % 2 == 0 {
                let b = boxes[(k / 2) % 4];
                if b[0].is_nan() {
                    g.vector(1.0)
                } else {
                    std::array::from_fn(|a| (b[a] + b[3 + a]) / 2.0 - origin[a] + g.unit() / 2.0)
                }
            } else {
                g.vector(1.0)
            };
            let extent = if k % 3 == 0 { 6.0 } else { 100.0 };
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Rays at every triangle: aimed inside, at an edge, at a vertex, past
    // it, from both sides, along each axis.
    for &(n, kind) in &triangle_nodes {
        let p = bvh::triangle_vertices(&s.node(n), kind);
        let at = |w: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|a| w[0] * p[0][a] + w[1] * p[1][a] + w[2] * p[2][a])
        };
        for (k, w) in [
            [0.5, 0.25, 0.25],
            [0.125, 0.75, 0.125],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [1.0, 0.0, 0.0],
            [0.75, 0.75, -0.5],
            [-0.25, 0.5, 0.75],
            [0.25, 0.25, 0.5],
        ]
        .into_iter()
        .enumerate()
        {
            let target = at(w);
            let origin = if k % 2 == 0 { [0.0; 3] } else { g.vector(16.0) };
            let mut direction: [f32; 3] = std::array::from_fn(|a| target[a] - origin[a]);
            if k == 7 {
                // The triangle lies behind.
                direction = direction.map(|d| -d);
            }
            cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
        }
        for axis in 0..3 {
            for sign in [1.0f32, -1.0] {
                let target = at([0.25, 0.5, 0.25]);
                let mut origin = target;
                origin[axis] -= 8.0 * sign;
                let mut direction = [0.0; 3];
                direction[axis] = sign;
                cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
            }
        }
    }
    // Kinds the instruction does not read, and threads masked out.
    let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
    cases.extend([
        Some((triangle_nodes[0].0, 6, ray)),
        Some((triangle_nodes[0].0, 7, ray)),
        None,
        Some((
            box_nodes[0].0,
            5,
            Ray::new([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
        )),
        None,
    ]);
    let batches = cases
        .chunks(THREADS as usize)
        .map(<[Case]>::to_vec)
        .collect();
    (s, batches)
}

/// The buffer for one batch: the threads' records, then the nodes. Node
/// pointers count from `base` before the first node, in bytes.
fn buffer(scene: &Scene, batch: &[Case], base: u64) -> Vec<u32> {
    let mut data = vec![0u32; (NODES / 4) as usize];
    for (t, case) in batch.iter().enumerate() {
        let Some((n, kind, ray)) = case else { continue };
        let r = &mut data[t * (RECORD / 4) as usize..][..13];
        let pointer = (base >> 3) + u64::from(scene.pointer(*n, *kind));
        (r[0], r[1]) = (pointer as u32, (pointer >> 32) as u32);
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
        r[12] = 1;
    }
    data.extend(&scene.words);
    data
}

fn expected(scene: &Scene, case: &Case, sort: bool) -> [u32; 4] {
    match case {
        Some((n, kind, ray)) => bvh::intersect(&scene.node(*n), *kind, ray, sort),
        None => BEFORE,
    }
}

/// Sets the tests' title memory for this thread until dropped.
struct Memory;

impl Memory {
    fn at(base: u64) -> Self {
        // Heap slot 0: the buffer of records and nodes.
        TEST_MEMORY.set(Some((0, base)));
        Self
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        TEST_MEMORY.set(None);
    }
}

/// Runs every batch on the hardware adapter and WARP and compares with
/// the reference. `pointers` is what node pointers count from, in bytes
/// before the first node.
fn run(wide: bool, descriptor: Descriptor, pointers: u64, sort: bool) {
    let (shader, res) = build(wide, descriptor).expect("the program lowers");
    assert_eq!(res.bvh.len(), 1);
    let (scene, batches) = scene();
    // The reference must see a bit of everything, or the comparison
    // proves little.
    let all: Vec<&Case> = batches.iter().flatten().collect();
    let results: Vec<[u32; 4]> = all.iter().map(|c| expected(&scene, c, sort)).collect();
    let boxes = |hits: usize| {
        all.iter()
            .zip(&results)
            .filter(|(c, r)| {
                matches!(c, Some((_, 4 | 5, _)))
                    && r.iter().filter(|&&x| x != bvh::NONE).count() == hits
            })
            .count()
    };
    let triangles = |hit: bool| {
        all.iter()
            .zip(&results)
            .filter(|(c, r)| {
                matches!(c, Some((_, 0..=3, _))) && (r[0] != f32::INFINITY.to_bits()) == hit
            })
            .count()
    };
    assert!(
        boxes(0) > 5 && boxes(1) > 5 && boxes(2) > 5 && boxes(3) > 0,
        "box cases"
    );
    assert!(
        triangles(true) > 30 && triangles(false) > 30,
        "triangle cases"
    );
    // Sorting must matter to some case, or the unsorted run proves nothing.
    assert!(
        all.iter()
            .any(|c| expected(&scene, c, true) != expected(&scene, c, false)),
        "no case tells sorted from unsorted"
    );
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (b, batch) in batches.iter().enumerate() {
            let data = buffer(&scene, batch, pointers);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5]))],
                        views: &[
                            View::Buffer {
                                data: &data,
                                stride: Stride::Raw,
                            },
                            View::RawUav(4 * THREADS),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for t in 0..THREADS as usize {
                let case = batch.get(t).copied().flatten();
                let want = match batch.get(t) {
                    Some(c) => expected(&scene, c, sort),
                    // A thread past the batch: its record is zeros, so it
                    // is masked out.
                    None => BEFORE,
                };
                let got = &out[0][4 * t..4 * t + 4];
                assert_eq!(
                    got,
                    want,
                    "{label}, batch {b} thread {t}: {case:x?}\n got {:x?} = {:?}\nwant {:x?} = {:?}",
                    got,
                    got.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(),
                    want,
                    want.map(f32::from_bits),
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

#[test]
fn the_64_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card() {
    // Pointers count from the buffer's start.
    run(true, Descriptor::Table, u64::from(NODES), true);
    assert_eq!(
        build(true, Descriptor::Table).unwrap().1.bvh[0].1,
        BvhNodes::Resource
    );
}

#[test]
fn the_32_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card() {
    run(false, Descriptor::Table, u64::from(NODES), true);
}

/// Where the tests' title memory puts the buffer: past 4 GiB, on 256 bytes.
const BASE: u64 = 0x12_3456_7800;

#[test]
fn the_64_bit_node_test_over_title_memory_matches_the_reference_on_the_card() {
    // The title's way: one descriptor for all of memory, the structure's
    // address folded into a 64-bit pointer.
    let _memory = Memory::at(BASE);
    run(true, WHOLE, BASE + u64::from(NODES), true);
}

#[test]
fn the_32_bit_node_test_over_title_memory_matches_the_reference_on_the_card() {
    // The title's other way: the structure's address in the descriptor
    // (in 256-byte units, 40 bits), a 32-bit pointer from there. Here with
    // an address past 2^40 bytes, and without box sorting.
    let base = 0x312_3456_7800u64;
    let structure = base + u64::from(NODES);
    let _memory = Memory::at(base);
    let descriptor = Descriptor::Numbers((structure >> 8) as u32, (structure >> 40) as u32);
    run(false, descriptor, 0, false);
    // And sorted.
    let descriptor = Descriptor::Numbers(
        (structure >> 8) as u32,
        (structure >> 40) as u32 | bvh::BOX_SORT,
    );
    run(false, descriptor, 0, true);
}

#[test]
fn a_descriptor_of_numbers_is_title_memory_read_through_the_directory() {
    for wide in [true, false] {
        let native = native(&program(wide, WHOLE));
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
        // The flags the title sets: sorted boxes, barycentrics, a
        // ray-tracing structure. No resource is taken for it: the buffer
        // loads' and the store's descriptors are all there is.
        assert_eq!(res.bvh.len(), 1);
        assert_eq!(
            res.bvh[0].1,
            BvhNodes::Memory {
                word1: 0x8000_0000,
                word3: 0x8900_03ff
            }
        );
        assert_eq!(res.descriptors.len(), 5);
        // Without the tests' stand-in the nodes are read as the title's
        // programs will read them: through the host's directory of title
        // memory. The program lowers and validates, and asks the host for
        // the directory and for the list of pages it found no copy of.
        let (shader, _) = build(wide, WHOLE).expect("lowers through the directory");
        assert!(shader.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(shader.root_uavs.contains(&super::SLOT_FAULTS));
    }
}

#[test]
fn a_structure_that_returns_triangle_ids_is_refused_by_name() {
    // Triangle return mode 0 (bit 24 of dword 3 clear): the last two
    // result dwords would be a triangle id and a hit status.
    let mut words = program(true, WHOLE);
    let flags = words.iter().position(|&w| w == 0x8900_03FF).unwrap();
    words[flags] = 0x8800_03FF;
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    let io = io::raise(&p, &native).expect("io::raise");
    let r = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    match r {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a ray-tracing structure that returns triangle ids");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PickedAddress {
    HeapDwordx4,
    HeapDwordx8,
    HeapBranchPhiDwordx8,
    HeapSplitOffset4,
    HeapLoopSplitOffset4,
    TableDwordx4,
    HeapGlobalDwordx4,
}

fn picked_address_program(kind: PickedAddress) -> NativeProgram {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k)); // v_mov_b32 v13+k, 1+k
    }
    match kind {
        PickedAddress::HeapDwordx4 | PickedAddress::HeapDwordx8 | PickedAddress::TableDwordx4 => {
            w.push(0x8F12_8500); // s_lshl_b32 s18, s0, 5
            let load = match kind {
                PickedAddress::HeapDwordx4 => 0xF408_0703,  // s_load_dwordx4 s[28:31], s[6:7], s18
                PickedAddress::HeapDwordx8 => 0xF40C_0703,  // s_load_dwordx8 s[28:35], s[6:7], s18
                PickedAddress::TableDwordx4 => 0xF408_0702, // s_load_dwordx4 s[28:31], s[4:5], s18
                _ => unreachable!(),
            };
            w.extend([
                load,
                0x2400_0000,
                0x871D_FF1D,
                0x0000_FFFF, // s_and_b32 s29, s29, 0xffff
                0x901E_831C, // s_lshr_b32 s30, s28, 3
                0x8F1F_9D1D, // s_lshl_b32 s31, s29, 29
                0x881E_1F1E, // s_or_b32 s30, s30, s31
                0x901F_831D, // s_lshr_b32 s31, s29, 3
                0x4A02_021E, // v_add_nc_u32 v1, s30, v1
                0x7E04_021F, // v_mov_b32 v2, s31
            ]);
        }
        PickedAddress::HeapBranchPhiDwordx8 => {
            // `s29` is masked inside the branch while `s28` flows directly into
            // the merge block's `b.phis` before shifting/combining after join.
            w.extend([
                0x8F12_8500, // s_lshl_b32 s18, s0, 5
                0xBF06_8000, // s_cmp_eq_u32 s0, 0
                0xBF85_0005, // s_cbranch_scc1 +5 -> alt
                0xF40C_0703,
                0x2400_0000, // s_load_dwordx8 s[28:35], s[6:7], s18
                0x871D_FF1D,
                0x0000_FFFF, // s_and_b32 s29, s29, 0xffff
                0xBF82_0002, // s_branch +2 -> join
                0xBE9C_0380, // alt: s_mov_b32 s28, 0
                0xBE9D_0380, //      s_mov_b32 s29, 0
                0x901E_831C, // join: s_lshr_b32 s30, s28, 3
                0x8F1F_9D1D, //       s_lshl_b32 s31, s29, 29
                0x881E_1F1E, //       s_or_b32 s30, s30, s31
                0x901F_831D, //       s_lshr_b32 s31, s29, 3
                0x4A02_021E, //       v_add_nc_u32 v1, s30, v1
                0x7E04_021F, //       v_mov_b32 v2, s31
            ]);
        }
        PickedAddress::HeapSplitOffset4 => {
            // Loads `lo` (`s28`) at `+0` and `hi` (`s29`) via `((s0 << 5) | 4) | 4`.
            w.extend([
                0x8F12_8500, // s_lshl_b32 s18, s0, 5
                0x8813_8412, // s_or_b32 s19, s18, 4
                0x8813_8413, // s_or_b32 s19, s19, 4 (overlapping OR bit stays +4)
                0xF400_0703,
                0x2400_0000, // s_load_dword s28, s[6:7], s18
                0xF400_0743,
                0x2600_0000, // s_load_dword s29, s[6:7], s19
                0x871D_FF1D,
                0x0000_FFFF, // s_and_b32 s29, s29, 0xffff
                0x901E_831C, // s_lshr_b32 s30, s28, 3
                0x8F1F_9D1D, // s_lshl_b32 s31, s29, 29
                0x881E_1F1E, // s_or_b32 s30, s30, s31
                0x901F_831D, // s_lshr_b32 s31, s29, 3
                0x4A02_021E, // v_add_nc_u32 v1, s30, v1
                0x7E04_021F, // v_mov_b32 v2, s31
            ]);
        }
        PickedAddress::HeapLoopSplitOffset4 => {
            // Loads `lo` (`s28`) at `+0` and `hi` (`s29`) through a loop-carried
            // `+4` phi (`phi((s0 << 5) | 4, phi + 32)`).
            w.extend([
                0x8F12_8500, // s_lshl_b32 s18, s0, 5
                0xF400_0703,
                0x2400_0000, // s_load_dword s28, s[6:7], s18
                0x8813_8412, // s_or_b32 s19, s18, 4
                0xF400_0743,
                0x2600_0000, // loop: s_load_dword s29, s[6:7], s19
                0x8013_A013, //       s_add_u32 s19, s19, 32
                0xBF06_FF00,
                0x0000_0063, //       s_cmp_eq_u32 s0, 99
                0xBF85_FFFA, //       s_cbranch_scc1 -6 -> loop
                0x871D_FF1D,
                0x0000_FFFF, // s_and_b32 s29, s29, 0xffff
                0x901E_831C, // s_lshr_b32 s30, s28, 3
                0x8F1F_9D1D, // s_lshl_b32 s31, s29, 29
                0x881E_1F1E, // s_or_b32 s30, s30, s31
                0x901F_831D, // s_lshr_b32 s31, s29, 3
                0x4A02_021E, // v_add_nc_u32 v1, s30, v1
                0x7E04_021F, // v_mov_b32 v2, s31
            ]);
        }
        PickedAddress::HeapGlobalDwordx4 => {
            w.extend([
                0x362C_0081, // v_and_b32 v22, 1, v0
                0x4A2C_2C00, // v_add_nc_u32 v22, s0, v22
                0x342C_2C85, // v_lshlrev_b32 v22, 5, v22
                0xDC38_8000,
                0x1206_0016, // global_load_dwordx4 v[18:21], v22, s[6:7]
                0x3626_26FF,
                0x0000_FFFF, // v_and_b32 v19, 0xffff, v19
                0x2C2C_2483, // v_lshrrev_b32 v22, 3, v18
                0x342E_269D, // v_lshlrev_b32 v23, 29, v19
                0x382C_2F16, // v_or_b32 v22, v22, v23
                0x4A02_0316, // v_add_nc_u32 v1, v22, v1
                0x2C04_2683, // v_lshrrev_b32 v2, 3, v19
            ]);
        }
    }
    w.extend([
        0xBE98_0380, // s_mov_b32 s24, 0
        0xBE99_0B81, // s_brev_b32 s25, 1 (BOX_SORT)
        0xBE9A_03C1, // s_mov_b32 s26, -1
        0xBE9B_03FF,
        0x8900_03FF, // s_mov_b32 s27, 0x890003ff
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
        0xF19C_9F07,
        0x0000_0D01 | (24 >> 2) << 16,
        0x0504_0302,
        0x0908_0706,
        0x000C_0B0A, // image_bvh64_intersect_ray v[13:16], [v1..v12], s[24:27]
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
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
            RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            },
        ],
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [THREADS, 1, 1],
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_structure_address_picked_by_computed_index_translates_and_runs_on_the_card() {
    const BASE_41BIT: u64 = 0x312_3400_0000;
    const PICKED_SLOT: u32 = 19;
    const TABLE_BASE_SLOT: u32 = 8;
    const ALL_KINDS: [PickedAddress; 7] = [
        PickedAddress::HeapDwordx4,
        PickedAddress::HeapDwordx8,
        PickedAddress::HeapBranchPhiDwordx8,
        PickedAddress::HeapSplitOffset4,
        PickedAddress::HeapLoopSplitOffset4,
        PickedAddress::TableDwordx4,
        PickedAddress::HeapGlobalDwordx4,
    ];
    let structure = BASE_41BIT + u64::from(NODES);

    for kind in ALL_KINDS {
        // Without the stand-in: lowers through both `SLOT_ADDRESSES` and `SLOT_MEMORY`,
        // and does not request the full bindless `SLOT_STRIDES` buffer sweep.
        let (full, _) = build_compute_shader(&picked_address_program(kind))
            .expect("computed-index structure address lowers");
        assert!(full.root_srvs.contains(&super::SLOT_ADDRESSES));
        assert!(full.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(!full.root_srvs.contains(&super::SLOT_STRIDES));
        if kind == PickedAddress::TableDwordx4 {
            assert!(
                full.user_data
                    .iter()
                    .any(|u| u.root == RootType::Other(super::USER_TABLE_BASE) && u.slot == 1),
                "TableDwordx4 must lower table base via USER_TABLE_BASE"
            );
        }
    }

    // Negative checks:
    // 1)Loop-carried `(s0 << 5) | 8` (`phi + 32`, dword 2) is refused.
    let mut bad_loop_plus8 = picked_address_program(PickedAddress::HeapLoopSplitOffset4);
    let or4_pat = 0x8813_8412u32.to_le_bytes();
    let pos = bad_loop_plus8
        .code
        .chunks_exact(4)
        .position(|c| c == or4_pat)
        .expect("s_or_b32 s19, s18, 4 present");
    bad_loop_plus8.code[4 * pos..4 * pos + 4].copy_from_slice(&0x8813_8812u32.to_le_bytes());
    match build_compute_shader(&bad_loop_plus8) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a descriptor read only as data");
        }
        other => panic!("expected refusal on loop +8 offset, got {:?}", other.map(|_| ())),
    }

    // 2) Non-32-stride loop (`phi((s0 << 5) | 4, phi + 4)`) is refused.
    let mut bad_loop_stride4 = picked_address_program(PickedAddress::HeapLoopSplitOffset4);
    let add32_pat = 0x8013_A013u32.to_le_bytes();
    let apos = bad_loop_stride4
        .code
        .chunks_exact(4)
        .position(|c| c == add32_pat)
        .expect("s_add_u32 s19, s19, 32 present");
    bad_loop_stride4.code[4 * apos..4 * apos + 4].copy_from_slice(&0x8013_8413u32.to_le_bytes());
    match build_compute_shader(&bad_loop_stride4) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a descriptor read only as data");
        }
        other => panic!("expected refusal on phi + 4 loop stride, got {:?}", other.map(|_| ())),
    }

    // 3) Unaligned `v0 << 2` per-lane `global_load_dwordx4` is refused.
    let mut bad_unaligned_global = picked_address_program(PickedAddress::HeapGlobalDwordx4);
    let g_prefix: Vec<u8> = [0x362C_0081u32, 0x4A2C_2C00, 0x342C_2C85]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let upos = bad_unaligned_global
        .code
        .windows(g_prefix.len())
        .position(|w| w == g_prefix)
        .expect("HeapGlobalDwordx4 prefix present");
    let unaligned_seq: Vec<u8> = [
        0x342C_0082u32, // v_lshlrev_b32 v22, 2, v0 (4-byte stride, not 32-byte)
        0xBF80_0000,
        0xBF80_0000,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    bad_unaligned_global.code[upos..upos + unaligned_seq.len()].copy_from_slice(&unaligned_seq);
    assert!(
        build_compute_shader(&bad_unaligned_global).is_err(),
        "unaligned v0 << 2 global_load must be refused"
    );

    // Fixed-offset `Table` `global_load_dwordx4` (`a.dynamic.is_none()`) lowers via
    // `USER_VIEW_ADDRESS` rather than `SLOT_ADDRESSES`.
    let mut fixed_global = picked_address_program(PickedAddress::HeapGlobalDwordx4);
    fixed_global.used.push(UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    });
    let pat_global = [
        0x362C_0081u32,
        0x4A2C_2C00,
        0x342C_2C85,
        0xDC38_8000,
        0x1206_0016,
    ];
    let pat_bytes: Vec<u8> = pat_global.iter().flat_map(|w| w.to_le_bytes()).collect();
    let gpos = fixed_global
        .code
        .windows(pat_bytes.len())
        .position(|w| w == pat_bytes)
        .expect("HeapGlobalDwordx4 sequence present");
    let fixed_seq: [u32; 5] = [
        0x7E2C_0280, // v_mov_b32 v22, 0
        0xBF80_0000, // s_nop 0
        0xBF80_0000, // s_nop 0
        0xDC38_8040,
        0x1204_0016, // global_load_dwordx4 v[18:21], v22, s[4:5] offset:64
    ];
    let fixed_bytes: Vec<u8> = fixed_seq.iter().flat_map(|w| w.to_le_bytes()).collect();
    fixed_global.code[gpos..gpos + fixed_bytes.len()].copy_from_slice(&fixed_bytes);
    let (fixed_shader, _) = build_compute_shader(&fixed_global).expect("fixed-offset global_load lowers");
    assert!(!fixed_shader.root_srvs.contains(&super::SLOT_ADDRESSES));
    assert!(fixed_shader.user_data.iter().any(|u| {
        u.root == RootType::Other(super::USER_VIEW_ADDRESS) && u.slot == 1 && u.dword == 16
    }));

    let _memory = Memory::at(BASE_41BIT);
    let (scene, batches) = scene();
    let scene_bytes = (scene.words.len() as u64 * 4).next_multiple_of(256);
    let pad_words = (scene_bytes as usize / 4) - scene.words.len() + 64; // +256-byte zero gap
    let alt_nodes_offset = u64::from(NODES) + (scene.words.len() + pad_words) as u64 * 4;
    let structure_even = structure - 256;
    let structure_odd = BASE_41BIT + alt_nodes_offset;

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        for kind in ALL_KINDS {
            let (shader, _) = build_compute_shader(&picked_address_program(kind))
                .expect("lowers with TEST_MEMORY");
            assert_eq!(shader.root_srvs, vec![super::SLOT_ADDRESSES]);
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{label} {kind:?}: compute_pipeline failed: {e}"));
            let mut user = vec![0u32; shader.user_data_dwords().max(6) as usize];
            for u in &shader.user_data {
                if u.root == RootType::Constants && u.slot == 0 && u.dword == 0 {
                    user[u.index as usize] = PICKED_SLOT;
                } else if u.root == RootType::Other(super::USER_TABLE_BASE) && u.slot == 1 {
                    // Decoupled from `RootType::Table` (which stays 0 so `Host` binds
                    // the ray SRV at slot 0 and output UAV at slot 1).
                    user[u.index as usize] = TABLE_BASE_SLOT * 32;
                }
            }
            let mut address_table = vec![0u32; 64 * 2];
            match kind {
                PickedAddress::TableDwordx4 => {
                    // Slot 19 is deliberately left 0; only `TABLE_BASE_SLOT + 19` is populated.
                    let s = (TABLE_BASE_SLOT + PICKED_SLOT) as usize;
                    address_table[2 * s] = structure as u32;
                    address_table[2 * s + 1] = ((structure >> 32) as u32) | 0xABCD_0000;
                }
                PickedAddress::HeapGlobalDwordx4 => {
                    // Distinct 42-bit structure addresses per lane parity.
                    let s0 = PICKED_SLOT as usize;
                    let s1 = s0 + 1;
                    address_table[2 * s0] = structure_even as u32;
                    address_table[2 * s0 + 1] = ((structure_even >> 32) as u32) | 0xABCD_0000;
                    address_table[2 * s1] = structure_odd as u32;
                    address_table[2 * s1 + 1] = ((structure_odd >> 32) as u32) | 0xDEAD_0000;
                }
                _ => {
                    let s = PICKED_SLOT as usize;
                    address_table[2 * s] = structure as u32;
                    address_table[2 * s + 1] = ((structure >> 32) as u32) | 0xABCD_0000;
                }
            }
            for (b, batch) in batches.iter().enumerate() {
                let mut data = buffer(&scene, batch, 0);
                if kind == PickedAddress::HeapGlobalDwordx4 {
                    data.extend(std::iter::repeat_n(0u32, pad_words));
                    data.extend(&scene.words);
                    for (t, case) in batch.iter().enumerate() {
                        if t % 2 == 0 && case.is_some() {
                            // Even threads use `structure_even = structure - 256` (+32 8-byte units).
                            let r = &mut data[t * (RECORD / 4) as usize..][..2];
                            let p = (u64::from(r[0]) | u64::from(r[1]) << 32) + (256 >> 3);
                            (r[0], r[1]) = (p as u32, (p >> 32) as u32);
                        }
                    }
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (0, Root::Constants(user.clone())),
                                (
                                    1,
                                    Root::View {
                                        srv: true,
                                        data: address_table.clone(),
                                    },
                                ),
                            ],
                            views: &[
                                View::Buffer {
                                    data: &data,
                                    stride: Stride::Raw,
                                },
                                View::RawUav(4 * THREADS),
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label} {kind:?}: dispatch failed: {e}"));
                for t in 0..THREADS as usize {
                    let want = match batch.get(t) {
                        Some(c) => expected(&scene, c, true),
                        None => BEFORE,
                    };
                    let got = &out[0][4 * t..4 * t + 4];
                    assert_eq!(got, want, "{label} {kind:?} batch {b} thread {t}");
                }
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}
