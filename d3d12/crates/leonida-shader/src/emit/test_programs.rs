//! Programs for checks of the host side without the title (tests here and
//! the `host` feature's users, the runtime's tests): a mesh program whose
//! triangle covers a part of the target as asked, a constant-colour pixel
//! shader and a position pass-through vertex shader. None needs a device.

use super::HostShader;
use super::container::SigElement;
use crate::dxbc::{Container, FourCC};

/// A pixel shader writing the constant colour `rgba` to target 0.
pub fn color_ps(rgba: [f32; 4]) -> HostShader {
    use super::bitcode::{Attr, Term};
    let mut s = super::shader::Shader::new(true);
    s.outputs.push(SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    });
    let b = s.entry;
    for (c, v) in rgba.into_iter().enumerate() {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c as u8), s.m.f32(v.to_bits())];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    plain(crate::native::HwStage::Ps, s.finish())
}

/// A vertex shader passing its float4 `POSITION` through as `SV_Position`.
pub fn position_vs() -> HostShader {
    use super::bitcode::{Attr, Term};
    let mut s = super::shader::Shader::new(false);
    let element = |name: &str, kind: u8, interp: u8| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    s.inputs = vec![element("POSITION", 0, 0)];
    s.outputs = vec![element("SV_Position", 3, 4)];
    for col in 0..4 {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        let v = s.op(s.entry, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), v];
        s.op(s.entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(s.entry, Term::Ret);
    plain(crate::native::HwStage::Vs, s.finish())
}

fn plain(stage: crate::native::HwStage, dxil: Vec<u8>) -> HostShader {
    HostShader {
        stage,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        ray_queries: Default::default(),
        mesh_out: None,
    }
}

/// Triangle (0, 1, 2) as a primitive export: each corner's 9-bit index in
/// its 10-bit field ([`triangle_mesh_program`]).
pub const MESH_TRIANGLE: u32 = 1 << 10 | 2 << 20;
/// The edge flags of the three corners (bits 9, 19 and 29).
pub const MESH_EDGE_FLAGS: u32 = 1 << 9 | 1 << 19 | 1 << 29;
/// The culling bit of a primitive export.
pub const MESH_CULL: u32 = 1 << 31;

/// A one-wave (32-lane) console mesh program, translated: its lanes all
/// export primitive `prim` and, as vertex `lane`, the position
/// (lane & 1 ? reach - 1 : -1, lane & 2 ? reach - 1 : -1, 0.5, 1), so
/// triangle (0, 1, 2) has its far corners at `reach` - 1 (with `reach` 4
/// it covers the whole target). Translated as a mesh program or as compute
/// as the translator is set ([`super::set_host_mesh_shaders`]).
pub fn triangle_mesh_program(prim: u32, reach: f32) -> Result<HostShader, crate::ShaderError> {
    use crate::native::{HwStage, MeshIo, NativeProgram, StageIo};
    // (the second corner's y comes out as 2 x its lane bit: half of it)
    let [x, y] = [reach.to_bits(), (reach / 2.0).to_bits()];
    let words = [
        0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04FF, // v_mul_f32 v4, reach, v2
        x,
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06FF, // v_mul_f32 v5, reach / 2, v3
        y,
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7E12_02FF, // v_mov_b32 v9, prim
        prim,
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 10,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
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
    let osg1 = super::container::signature(&[position], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes)?;
    let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = crate::structure::structure(&p)?;
    let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = crate::io::raise(&p, &native)?;
    super::emit(&c, &native, &p, &st, &io, &res)
}
