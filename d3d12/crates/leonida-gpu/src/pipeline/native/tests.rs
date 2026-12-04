//! Native pipeline descriptions written by hand: the blocks have the shapes
//! `docs/fspx.md` measures, with made-up contents. Nothing here needs a GPU
//! or the game.

use super::*;
use crate::object::{E_NOTIMPL, S_OK, slot};


fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// State block B of 188 bytes: two render targets (formats 28 and 10), a
/// depth format 40, topology 3, sample mask `0xffff_ffff`, one sample, and the
/// elements POSITION (R32G32B32_FLOAT, 6) and COLOR (R8G8B8A8_UNORM, 28).
fn state_b() -> Vec<u8> {
    let mut b = vec![0u8; 0x50];
    b[0x10] = 28;
    b[0x11] = 10;
    put32(&mut b, 0x1c, 0xffff_ffff);
    b[0x24] = 40;
    b[0x25] = 2;
    b[0x26] = 3;
    b[0x28] = 1;
    put32(&mut b, 0x4c, 2);
    for (name, index, format, offset, class) in [("POSITION", 0, 6, 0, 0), ("COLOR", 1, 28, 12, 1)] {
        let at = b.len();
        b.resize(at + 4 + name.len() + 1 + 24, 0);
        put32(&mut b, at, name.len() as u32 + 1);
        b[at + 4..at + 4 + name.len()].copy_from_slice(name.as_bytes());
        let e = at + 4 + name.len() + 1;
        put32(&mut b, e, index);
        put32(&mut b, e + 4, format);
        put32(&mut b, e + 8, 0);
        put32(&mut b, e + 12, offset);
        put32(&mut b, e + 16, class);
        put32(&mut b, e + 20, 0);
    }
    b
}

/// State block A of 388 bytes (a vertex pipeline): alpha blending on target
/// 0, culling of back faces, clockwise front faces, depth test LESS with
/// writes, no stencil.
fn state_a() -> Vec<u8> {
    let mut a = vec![0u8; 388];
    put32(&mut a, 0, STATE_A_TAG);
    put32(&mut a, 0x78, 0xff); // CB_SHADER_MASK
    put32(&mut a, 0x7c, 0x10); // CB_COLOR_CONTROL: MODE 1 (normal)
    put32(&mut a, 0xcc, 0xff); // CB_TARGET_MASK
    // Enabled; colour SRC_ALPHA, ADD, ONE_MINUS_SRC_ALPHA; no separate alpha.
    put32(&mut a, 0xd0, 1 << 30 | 4 | 5 << 8);
    put32(&mut a, 0x9c, 1 << 19); // DX clip space, both z clips on
    put32(&mut a, 0xa0, 2 | 4); // CULL_BACK, FACE clockwise
    put32(&mut a, 0xb8, 1 << 1 | 1 << 2 | 1 << 4); // Z_ENABLE, Z_WRITE, ZFUNC 1 (LESS)
    a
}

fn records(digest: Digest) -> Vec<u8> {
    let mut r = vec![0u8; 8];
    put32(&mut r, 4, 0x43);
    r.extend_from_slice(&digest);
    r.extend_from_slice(&[0; 12]);
    r
}

/// The 264 bytes: pixel at +0x28, vertex at +0x48, as the title fills them.
fn graphics_description(a: &[u8], b: &[u8], ps: &[u8], vs: &[u8], code: &[u8]) -> Vec<u8> {
    let mut d = vec![0u8; GRAPHICS_SIZE];
    put64(&mut d, 0x00, 0x1234_5678);
    put64(&mut d, 0x08, a.as_ptr() as u64);
    put64(&mut d, 0x10, a.len() as u64);
    put64(&mut d, 0x18, b.as_ptr() as u64);
    put64(&mut d, 0x20, b.len() as u64);
    for (at, records) in [(0x28, ps), (0x48, vs)] {
        put64(&mut d, at, code.as_ptr() as u64);
        put64(&mut d, at + 8, code.len() as u64);
        put64(&mut d, at + 0x10, records.as_ptr() as u64);
        put64(&mut d, at + 0x18, records.len() as u64);
    }
    d
}

const VS_DIGEST: Digest = [0x11; 16];
const PS_DIGEST: Digest = [0x22; 16];

fn catalog_text() -> String {
    format!(
        "# native_pso_hashes 1\n{}\tvs\tdxbc/vs.dxbc\n{}\tps\tdxbc/ps.dxbc\n",
        VS_DIGEST.map(|b| format!("{b:02x}")).concat(),
        PS_DIGEST.map(|b| format!("{b:02x}")).concat(),
    )
}

#[test]
fn a_graphics_description_decodes_to_the_host_state() {
    let (a, b) = (state_a(), state_b());
    let (ps, vs, code) = (records(PS_DIGEST), records(VS_DIGEST), [0u8; 16]);
    let raw = graphics_description(&a, &b, &ps, &vs, &code);
    let desc = GraphicsDesc::parse(&raw).expect("264 bytes");
    assert_eq!(desc.root, 0x1234_5678);
    assert_eq!(desc.state_a, Pair { ptr: a.as_ptr() as u64, size: 388 });
    assert_eq!(desc.state_b.size, b.len() as u64);
    assert_eq!(desc.stages[0].records.size, ps.len() as u64);
    assert_eq!(desc.stages[1].code.size, 16);
    assert_eq!(desc.stages[2], StageBlock::default());

    let f = decode_state(Some(&a), &b).expect("decodes");
    assert_eq!(f.b.rtv_formats, [28, 10, 0, 0, 0, 0, 0, 0]);
    assert_eq!((f.b.rt_count, f.b.dsv_format, f.b.topology, f.b.sample_count), (2, 40, 3, 1));
    assert_eq!(f.b.sample_mask, 0xffff_ffff);
    assert_eq!(
        f.b.elements,
        [
            Element { name: "POSITION".into(), semantic_index: 0, format: 6, slot: 0, offset: 0, class: 0, step_rate: 0 },
            Element { name: "COLOR".into(), semantic_index: 1, format: 28, slot: 0, offset: 12, class: 1, step_rate: 0 },
        ]
    );
    // SRC_ALPHA (5), INV_SRC_ALPHA (6), ADD (1), alpha as colour; all four
    // components of target 0 written; target 1 untouched.
    let t = f.blend[0];
    assert_eq!(
        (t.enable, t.src, t.dst, t.op, t.src_alpha, t.dst_alpha, t.op_alpha, t.write_mask),
        (true, 5, 6, 1, 5, 6, 1, 0xf)
    );
    assert_eq!(f.blend[1], TargetBlend { write_mask: 0xf, ..TargetBlend::default() });
    let d = f.depth_raster;
    assert_eq!((d.cull, d.front_ccw, d.depth_clip), (3, false, true));
    assert_eq!((d.depth_enable, d.depth_write, d.depth_func, d.stencil_enable), (true, true, 2, false));
}

#[test]
fn without_block_a_the_defaults_stay() {
    let f = decode_state(None, &state_b()).expect("decodes");
    assert_eq!(f.blend, [TargetBlend::default(); 8]);
    assert_eq!(f.depth_raster, DepthRaster::default());
    // And no depth target takes depth and stencil away, as on the console.
    let mut b = state_b();
    b[0x24] = 0;
    let f = decode_state(None, &b).expect("decodes");
    assert!(!f.depth_raster.depth_enable && !f.depth_raster.stencil_enable);
}

#[test]
fn a_depth_bias_and_a_two_sided_stencil_decode() {
    let mut a = state_a();
    put32(&mut a, 0xa0, 2 | 1 << 11); // culling, bias on
    put32(&mut a, 0xac, 0.5f32.to_bits());
    put32(&mut a, 0xb0, 32.0f32.to_bits()); // 16 x slope
    put32(&mut a, 0xb4, 12.0f32.to_bits());
    // STENCIL_ENABLE, Z test LESS, BACKFACE_ENABLE, front func ALWAYS (7), back NEVER (0).
    put32(&mut a, 0xb8, 1 | 1 << 1 | 1 << 4 | 1 << 7 | 7 << 8);
    // Front: fail KEEP, pass REPLACE_TEST (3), depth fail ZERO (1); back: all KEEP.
    put32(&mut a, 0xbc, 3 << 4 | 1 << 8);
    put32(&mut a, 0xc0, 0x00ff_0f00 | 1 << 24);
    put32(&mut a, 0xc4, 0x00ff_0f00 | 1 << 24);
    let d = decode_depth_raster(&a).expect("decodes");
    assert_eq!((d.depth_bias, d.depth_bias_clamp, d.slope_scaled_depth_bias), (12, 0.5, 2.0));
    assert_eq!((d.read_mask, d.write_mask), (0x0f, 0xff));
    assert_eq!(d.front, StencilFace { fail: 1, depth_fail: 2, pass: 3, func: 8 });
    assert_eq!(d.back, StencilFace { fail: 1, depth_fail: 1, pass: 1, func: 1 });
    // Different masks on the two faces are not one D3D12 state.
    put32(&mut a, 0xc4, 0x0000_0000);
    assert!(decode_depth_raster(&a).is_err());
}

#[test]
fn a_mesh_pipelines_block_a_is_read_84_bytes_further() {
    let mut a = vec![0u8; 464];
    put32(&mut a, 0, STATE_A_TAG | 0x18);
    put32(&mut a, 0x78 + 84, 1);
    put32(&mut a, 0x7c + 84, 0x10);
    put32(&mut a, 0xcc + 84, 1);
    put32(&mut a, 0x9c + 84, 1 << 19);
    put32(&mut a, 0xa0 + 84, 1); // CULL_FRONT
    assert_eq!(decode_depth_raster(&a).expect("decodes").cull, 2);
    assert!(decode_blend(&a, 1, &[28; 8]).is_ok());
}

#[test]
fn incoherent_descriptions_are_refused() {
    let b = state_b();
    // Block B: too short, too many targets, a topology past patch, an element list that runs out.
    assert!(decode_state_b(&b[..0x4f]).is_err());
    let mut bad = b.clone();
    bad[0x25] = 9;
    assert!(decode_state_b(&bad).is_err());
    let mut bad = b.clone();
    bad[0x26] = 5;
    assert!(decode_state_b(&bad).is_err());
    assert!(decode_state_b(&b[..b.len() - 8]).is_err());
    let mut bad = b.clone();
    put32(&mut bad, 0x4c, 3);
    assert!(decode_state_b(&bad).is_err());
    // A name that is not terminated, an element class past 1.
    let mut bad = b.clone();
    bad[0x54 + 8] = b'X';
    assert!(decode_state_b(&bad).is_err());
    let mut bad = b.clone();
    put32(&mut bad, 0x54 + 9 + 16, 2);
    assert!(decode_state_b(&bad).is_err());
    // Block A: a size that is not measured, a tag that is not there, a blend factor with no D3D12 name
    // (BOTH_SRC_ALPHA, 11), and a polygon mode.
    let a = state_a();
    assert!(decode_state(Some(&a[..384]), &b).is_err());
    let mut bad = a.clone();
    put32(&mut bad, 0, 0x1234);
    assert!(decode_state(Some(&bad), &b).is_err());
    let mut bad = a.clone();
    put32(&mut bad, 0xd0, 1 << 30 | 11);
    assert_eq!(decode_state(Some(&bad), &b), Err("a render target's blend state has no D3D12 equivalent"));
    let mut bad = a.clone();
    put32(&mut bad, 0xa0, 1 << 3);
    assert!(decode_state(Some(&bad), &b).is_err());
    // A stencil op that D3D12 has no name for (ONES, 2).
    let mut bad = a.clone();
    put32(&mut bad, 0xb8, 1 | 1 << 1);
    put32(&mut bad, 0xbc, 2);
    assert!(decode_state(Some(&bad), &b).is_err());
    // The description: shorter than 0x108 bytes, a pointer and size that disagree.
    assert!(GraphicsDesc::parse(&[0; 0x107]).is_none());
    assert!(ComputeDesc::parse(&[0; 0x47]).is_none());
    assert!(Pair { ptr: 0, size: 8 }.present().is_err());
    assert!(Pair { ptr: 8, size: PAIR_LIMIT + 1 }.present().is_err());
    assert_eq!(Pair { ptr: 8, size: 0 }.present(), Ok(false));
}

#[test]
fn stages_are_found_by_the_digest_their_records_hold() {
    let catalog = parse_catalog(&catalog_text()).expect("parses");
    let (a, b) = (state_a(), state_b());
    let (ps, vs, code) = (records(PS_DIGEST), records(VS_DIGEST), [0u8; 16]);
    let mut desc = GraphicsDesc::parse(&graphics_description(&a, &b, &ps, &vs, &code)).expect("264 bytes");
    let found = resolve_stages(&desc, &catalog).expect("both stages");
    assert_eq!(found.iter().map(|(k, e)| (*k, e.stage.as_str())).collect::<Vec<_>>(), [(0, "ps"), (1, "vs")]);
    // A digest the catalog lacks, code without records, a second pixel stage, no vertex stage.
    let unknown = records([0x33; 16]);
    desc.stages[1].records = Pair { ptr: unknown.as_ptr() as u64, size: unknown.len() as u64 };
    assert!(resolve_stages(&desc, &catalog).unwrap_err().contains("no container"));
    desc.stages[1].records = Pair::default();
    assert!(resolve_stages(&desc, &catalog).unwrap_err().contains("without records"));
    desc.stages[1].records = desc.stages[0].records;
    assert!(resolve_stages(&desc, &catalog).unwrap_err().contains("two ps"));
    desc.stages[1] = StageBlock::default();
    assert!(resolve_stages(&desc, &catalog).unwrap_err().contains("one vertex or mesh"));
}

#[test]
fn the_catalog_is_read_with_care() {
    let ok = parse_catalog(&catalog_text()).expect("parses");
    assert_eq!(ok.len(), 2);
    assert_eq!(ok[&VS_DIGEST], Entry { stage: "vs".into(), path: "dxbc/vs.dxbc".into() });
    for bad in [
        "# something else\n",
        "# native_pso_hashes 1\nzz\tvs\ta\n",
        "# native_pso_hashes 1\n11111111111111111111111111111111\tvs\n",
        "# native_pso_hashes 1\n11111111111111111111111111111111\tzz\ta\n",
        "# native_pso_hashes 1\n11111111111111111111111111111111\tvs\t../../a\n",
        "# native_pso_hashes 1\n11111111111111111111111111111111\tvs\t/a\n",
        "# native_pso_hashes 1\n11111111111111111111111111111111\tvs\tC:/a\n",
        "# native_pso_hashes 1\n11111111111111111111111111111111\tvs\ta\n11111111111111111111111111111111\tvs\tb\n",
    ] {
        assert!(parse_catalog(bad).is_err(), "{bad:?}");
    }
    // The same line twice is the same container.
    assert!(parse_catalog("# native_pso_hashes 1\n11111111111111111111111111111111\tvs\ta\n11111111111111111111111111111111\tvs\ta\n").is_ok());
}

#[test]
fn a_path_to_a_sibling_folder_is_inside_the_work_folder() {
    // What native_pso_hashes.py writes: the carved folder is a sibling of spirv.
    let line = "# native_pso_hashes 1
11111111111111111111111111111111	vs	../dxbc/a.dxbc
";
    assert_eq!(parse_catalog(line).expect("accepted")[&[0x11; 16]].path, "../dxbc/a.dxbc");
    assert!(path_stays_in_work_folder("../dxbc/a.dxbc"));
    assert!(path_stays_in_work_folder("dxbc/a.dxbc"));
    for bad in ["../../a", "../../../x", "../a/../../b", "/a", "../C:/a", "..\\a", "../", "./a", ""] {
        assert!(!path_stays_in_work_folder(bad), "{bad:?}");
    }
}

#[test]
fn record_digests_follow_the_0x43_word() {
    let mut r = records(PS_DIGEST);
    // A register number that reads 0x43 too: its 16 bytes are a candidate, the catalog decides.
    r.extend_from_slice(&0x43u32.to_le_bytes());
    r.extend_from_slice(&[0x44; 16]);
    assert_eq!(record_digests(&r), [PS_DIGEST, [0x44; 16]]);
    assert!(record_digests(&[0; 8]).is_empty());
}

/// A compute description: dispatch state (28 bytes, thread group 8 x 8 x 1),
/// kind 1 (20 bytes), the program (36 bytes, 9 dwords) and the records
/// (the 0x18-byte header and the `0x43` record).
struct Compute {
    state: Vec<u8>,
    blob: Vec<u8>,
    code: Vec<u8>,
    meta: Vec<u8>,
}

impl Compute {
    fn new() -> Compute {
        let mut state = vec![0u8; 28];
        for (i, n) in [8u16, 8, 1].into_iter().enumerate() {
            state[0x0c + 2 * i..0x0e + 2 * i].copy_from_slice(&n.to_le_bytes());
        }
        let mut meta = vec![0u8; 0x18 + 32];
        put32(&mut meta, 0, 0x403);
        put32(&mut meta, 8, 9);
        put32(&mut meta, 0x18, 0x43);
        Compute { state, blob: vec![7; 20], code: vec![0xaa; 36], meta }
    }

    fn description(&self) -> Vec<u8> {
        let mut d = vec![0u8; COMPUTE_SIZE];
        put64(&mut d, 0x00, 0x1234_5678);
        for (at, part) in [(0x08, &self.state), (0x18, &self.blob), (0x28, &self.code), (0x38, &self.meta)] {
            put64(&mut d, at, part.as_ptr() as u64);
            put64(&mut d, at + 8, part.len() as u64);
        }
        d
    }
}

#[test]
fn a_compute_description_becomes_an_fspx_payload_in_a_container() {
    let c = Compute::new();
    let payload = fspx_payload(&[(0, &c.state), (1, &c.blob), (6, &c.code), (7, &c.meta)]).expect("complete");
    assert_eq!(&payload[..4], b"FSPX");
    assert_eq!(u32_at(&payload, 8), 4);
    assert_eq!(u32_at(&payload, 12) as usize, payload.len());
    // Kind 6 is the third entry: its bytes at the offset the directory gives, 16-aligned.
    let (offset, size) = (u32_at(&payload, 16 + 32 + 4) as usize, u32_at(&payload, 16 + 32 + 8) as usize);
    assert_eq!((u32_at(&payload, 16 + 32), offset % 16, size), (6, 0, 36));
    assert_eq!(&payload[offset..offset + size], &c.code[..]);
    // The translator reads what was built: 8 x 8 x 1 threads, the code.
    let program = leonida_shader::native_programs(&payload).expect("reads");
    assert_eq!(program.len(), 1);
    assert_eq!(program[0].code, c.code);
    let container = accc_container(&payload);
    let parsed = leonida_shader::Container::parse(&container).expect("a container");
    assert_eq!(parsed.part(leonida_shader::FourCC::ACCC).expect("its part").data, &payload[..]);
    // Without the dispatch state, the program or the records there is no pipeline.
    for lacking in [0, 6, 7] {
        let parts: Vec<(u32, &[u8])> = [(0, &c.state), (1, &c.blob), (6, &c.code), (7, &c.meta)]
            .into_iter()
            .filter(|(k, _)| *k != lacking)
            .map(|(k, v)| (k, &v[..]))
            .collect();
        assert!(fspx_payload(&parts).is_err());
    }
}

#[test]
fn a_native_compute_pipeline_is_made() {
    let c = Compute::new();
    let desc = c.description();
    let mut p = std::ptr::null();
    assert_eq!(compute_from(&desc, &super::super::PIPELINE_IIDS[0], &mut p), S_OK);
    assert!(!p.is_null());
    let shaders = &super::super::pipeline(p).shaders;
    assert_eq!(shaders.len(), 1);
    assert_eq!(shaders[0].stage, "compute");
    let parsed = leonida_shader::Container::parse(&shaders[0].container).expect("a container");
    assert!(parsed.part(leonida_shader::FourCC::ACCC).is_some());
    // The same description twice shares the container.
    let mut q = std::ptr::null();
    assert_eq!(compute_from(&desc, &super::super::PIPELINE_IIDS[0], &mut q), S_OK);
    assert!(Arc::ptr_eq(&super::super::pipeline(q).shaders[0], &shaders[0]));
}

#[test]
fn an_incoherent_compute_description_is_refused_with_out_null() {
    let c = Compute::new();
    let mut desc = c.description();
    // Records with a size and no pointer.
    put64(&mut desc, 0x38, 0);
    let mut p = 1usize as This;
    assert_eq!(compute_from(&desc, &super::super::PIPELINE_IIDS[0], &mut p), E_INVALIDARG);
    assert!(p.is_null());
    // Dispatch state absent.
    let mut desc = c.description();
    put64(&mut desc, 0x10, 0);
    let mut p = 1usize as This;
    assert_eq!(compute_from(&desc, &super::super::PIPELINE_IIDS[0], &mut p), E_INVALIDARG);
    assert!(p.is_null());
    // Records that do not agree with the program (the translator's check).
    let mut bad = Compute::new();
    put32(&mut bad.meta, 8, 10);
    let mut p = 1usize as This;
    assert_eq!(compute_from(&bad.description(), &super::super::PIPELINE_IIDS[0], &mut p), E_INVALIDARG);
    assert!(p.is_null());
}

/// A catalog in a folder of its own, kept for the process.
fn folder(files: &[(&str, &[u8])]) -> &'static Catalog {
    let dir = std::env::temp_dir().join(format!("leonida_native_pipelines_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("dxbc")).expect("a folder");
    for (name, bytes) in files {
        std::fs::write(dir.join(name), bytes).expect("a file");
    }
    std::fs::write(dir.join("native_hashes.txt"), catalog_text()).expect("a file");
    Box::leak(Box::new(Catalog::open(&dir).expect("opens")))
}

#[test]
fn a_native_graphics_pipeline_is_made_from_the_catalog() {
    let (vs_bytes, ps_bytes) = (b"vertex container".as_slice(), b"pixel container".as_slice());
    let catalog = folder(&[("dxbc/vs.dxbc", vs_bytes), ("dxbc/ps.dxbc", ps_bytes)]);
    let (a, b) = (state_a(), state_b());
    let (ps, vs, code) = (records(PS_DIGEST), records(VS_DIGEST), [0u8; 16]);
    let desc = graphics_description(&a, &b, &ps, &vs, &code);
    let mut p = std::ptr::null();
    assert_eq!(graphics_from(&desc, &super::super::PIPELINE_IIDS[0], &mut p, || Ok(catalog)), S_OK);
    let shaders = &super::super::pipeline(p).shaders;
    // Vertex first, then pixel, whatever the blocks' order.
    assert_eq!(
        shaders.iter().map(|s| (s.stage, s.container.clone())).collect::<Vec<_>>(),
        [("vertex", vs_bytes.to_vec()), ("pixel", ps_bytes.to_vec())]
    );
    // Without the folder the pipeline is refused and out is null.
    let mut q = 1usize as This;
    assert_eq!(
        graphics_from(&desc, &super::super::PIPELINE_IIDS[0], &mut q, || Err("no catalog")),
        E_INVALIDARG
    );
    assert!(q.is_null());
    // A container the catalog names and the folder lacks.
    let missing = folder(&[]);
    std::fs::remove_file(missing.folder.join("dxbc/ps.dxbc")).expect("removed");
    missing.loaded.lock().expect("lock").clear();
    let mut r = 1usize as This;
    assert_eq!(graphics_from(&desc, &super::super::PIPELINE_IIDS[0], &mut r, || Ok(missing)), E_INVALIDARG);
    assert!(r.is_null());
}

#[cfg(windows)]
#[test]
fn the_host_state_is_the_decoded_one() {
    use windows::Win32::Graphics::Direct3D12::*;
    let f = decode_state(Some(&state_a()), &state_b()).expect("decodes");
    let g = graphics_state(&f);
    let rt = g.blend.RenderTarget[0];
    assert!(rt.BlendEnable.as_bool());
    assert_eq!((rt.SrcBlend, rt.DestBlend, rt.BlendOp), (D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD));
    // Target 1 does not blend, target 0 does: independent blending.
    assert!(g.blend.IndependentBlendEnable.as_bool());
    assert_eq!(g.rasterizer.CullMode, D3D12_CULL_MODE_BACK);
    assert!(!g.rasterizer.FrontCounterClockwise.as_bool());
    assert_eq!(g.depth.DepthFunc, D3D12_COMPARISON_FUNC_LESS);
    assert_eq!(g.topology, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    assert_eq!(g.targets.NumRenderTargets, 2);
    assert_eq!((g.targets.RTFormats[0].0, g.targets.RTFormats[1].0), (28, 10));
    assert_eq!(g.depth_format.0, 40);
    assert_eq!(g.inputs.len(), 2);
    assert_eq!(g.inputs[1].InputSlotClass, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA);
    assert_eq!(g.inputs[0].Format.0, 6);
    // SAFETY: the name points into `names`.
    assert_eq!(unsafe { g.inputs[0].SemanticName.to_string() }.expect("text"), "POSITION");
    // Two targets that agree do not.
    let mut f = decode_state(Some(&state_a()), &state_b()).expect("decodes");
    f.blend[1] = f.blend[0];
    assert!(!graphics_state(&f).blend.IndependentBlendEnable.as_bool());
    f.blend[1].write_mask = 3;
    assert!(graphics_state(&f).blend.IndependentBlendEnable.as_bool());
}

/// The device's table holds the native methods, which are off unless
/// `LEONIDA_NATIVE_PIPELINES` says so.
#[test]
fn the_device_table_holds_the_native_methods() {
    let device = crate::device::device();
    assert_eq!(slot::<*const ()>(device, 0x218), create_compute as *const ());
    assert_eq!(slot::<*const ()>(device, 0x1c8), create_graphics as *const ());
}

/// Title pointers are read protected: a wrong word is a refusal, not a fault.
#[test]
fn a_wild_pointer_is_a_refusal_not_a_fault() {
    let mut desc = vec![0u8; COMPUTE_SIZE];
    put64(&mut desc, 0x08, 0x10);
    put64(&mut desc, 0x10, 28);
    let mut p = 1usize as This;
    assert_eq!(compute_from(&desc, &super::super::PIPELINE_IIDS[0], &mut p), E_INVALIDARG);
    assert!(p.is_null());
    // The description itself.
    let mut p = 1usize as This;
    assert_eq!(create_compute_if(true, std::ptr::null(), 0x10 as *const u8, &super::super::PIPELINE_IIDS[0], &mut p), E_INVALIDARG);
    assert!(p.is_null());
    let mut p = 1usize as This;
    assert_eq!(create_graphics_if(true, std::ptr::null(), 0x10 as *const u8, &super::super::PIPELINE_IIDS[0], &mut p), E_INVALIDARG);
    assert!(p.is_null());
}

#[test]
fn a_sample_mask_of_zero_is_refused() {
    let mut b = state_b();
    put32(&mut b, 0x1c, 0);
    assert!(decode_state(None, &b).is_err());
}

#[test]
fn the_switch_off_gives_back_the_old_answer() {
    let c = Compute::new();
    let desc = c.description();
    for slot_is_compute in [true, false] {
        let mut p = 1usize as This;
        let hr = if slot_is_compute {
            create_compute_if(false, std::ptr::null(), desc.as_ptr(), &super::super::PIPELINE_IIDS[0], &mut p)
        } else {
            create_graphics_if(false, std::ptr::null(), desc.as_ptr(), &super::super::PIPELINE_IIDS[0], &mut p)
        };
        assert_eq!(hr, E_NOTIMPL);
        assert!(p.is_null());
    }
}
