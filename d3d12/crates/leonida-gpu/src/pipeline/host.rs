//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`leonida_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use leonida_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// `LEONIDA_STATIC_SAMPLERS_LINEAR`: immediate samplers of the title's shaders
/// filter linearly in minification, magnification and mips (anisotropic ones
/// keep their filter; the reduction and comparison bits stay, so a point
/// comparison becomes a linear one).
/// - unset, empty or `0`: none; every sampler filters as the title's code says.
/// - `1`: those of every program (the launcher's setting until 2026-11-27).
/// - a list (`PS_Composite,6318f669e4f17d65`): those of the programs whose
///   container holds one of the names, or whose hash is one of the 16 digits
///   (`scripts/play-nvidia.ps1` sets `PS_Composite`).
///
/// What it was for: the posterized picture of the merged renderer. The tonemap
/// (`PS_CompositeNMB`) reads 33^3 identity grading tables at a log-encoded
/// colour; read unfiltered they give 33 levels over 14.4 stops, about five
/// flat bands per doubling of brightness (run s1 with `1`: 28,000-32,000
/// colours in a sky region where runs p3, p4 and c1 without it had 700 to
/// 1,400). The tonemap's own 3D lookups decode to linear samplers; what read
/// them unfiltered was the NVIDIA driver, which restores a pipeline stored in
/// the pipeline library with the places its static samplers had in the run
/// that stored it (trustno1-coder/VIctory-NVIDIA 7fa0e95, reproduced there;
/// Spaghetih/victory-sley-fork 63714f3 found the same: any change of the
/// composite's root signature, or a new library, took the bands away). Such
/// pipelines are in the library by the places of their samplers since, or
/// not at all ([`super::places`]), so the setting is kept for the
/// composite's programs alone, as a second guard.
///
/// Why not every program: the title point-samples on purpose. Counted over the
/// 26,503 programs of a work folder's disassembly (2026-11-27), 21,876 sample
/// instructions (gathers not counted: a gather takes no filter) in 1,468
/// program names use a point immediate sampler. Among them the depth-aware
/// upsamples: `CS_ApplyCombinedDeferred`, which puts the 960x540 ray-marched
/// fog on the 2560x1440 picture, reads the four low-resolution texels around a
/// pixel one by one (depth, then two colours), half a step to each side of
/// the pixel's place, and keeps those whose depth is within a quarter of the
/// pixel's; `CS_TAA2_Resolve` has ten such taps, and
/// `PS_FogComposite*`, `PS_BlitTransparent*Bilateral*`,
/// `PS_GaussianDepthAware*` more. Filtered linearly each of those taps is a
/// mix of the four texels, the depths across a silhouette as well: the fog of
/// what lies behind goes on the edge of what stands in front (expected cause
/// of the light rim around trees, wires and signs in fog; not yet confirmed in
/// a run).
#[derive(Debug, PartialEq, Eq)]
enum LinearScope {
    None,
    All,
    /// Program names (anywhere in the container) and 16-digit shader hashes.
    Named(Vec<String>),
}

impl LinearScope {
    fn parse(set: &str) -> LinearScope {
        match set.trim() {
            "" | "0" => LinearScope::None,
            "1" => LinearScope::All,
            names => LinearScope::Named(
                names.split(',').map(str::trim).filter(|n| !n.is_empty()).map(str::to_owned).collect(),
            ),
        }
    }

    /// Whether the immediate samplers of the program with `hash` and
    /// `container` are made linear.
    fn takes(&self, hash: &str, container: &[u8]) -> bool {
        match self {
            LinearScope::None => false,
            LinearScope::All => true,
            LinearScope::Named(names) => names.iter().any(|name| {
                name.eq_ignore_ascii_case(hash)
                    || container.windows(name.len()).any(|w| w == name.as_bytes())
            }),
        }
    }
}

/// `filter` (a `D3D12_FILTER`) with linear minification, magnification and
/// mips, unless it is anisotropic.
fn linear_filter(filter: u32) -> u32 {
    if filter & 0x7f != 0x54 && filter & 0x7f != 0x55 {
        filter & 0x180 | 0x15
    } else {
        filter
    }
}

/// The filter of an immediate sampler of `shader` ([`LinearScope`]).
fn static_filter(shader: &Shader, filter: u32) -> u32 {
    static SCOPE: std::sync::OnceLock<LinearScope> = std::sync::OnceLock::new();
    let scope = SCOPE.get_or_init(|| {
        let scope = LinearScope::parse(&std::env::var("LEONIDA_STATIC_SAMPLERS_LINEAR").unwrap_or_default());
        if scope != LinearScope::None {
            tracing::info!(?scope, "LEONIDA_STATIC_SAMPLERS_LINEAR: immediate samplers made linear");
        }
        scope
    });
    if scope.takes(&shader.hash, &shader.container) { linear_filter(filter) } else { filter }
}

fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

/// LOCAL (fxceless a35c557393, `VICTORY_TARGET_VARIANTS`): the formats of
/// what a draw draws into, as the host has them: the eight render targets
/// (0 where there is none), then depth (0 for none).
pub(crate) type TargetFormats = [u32; 9];

/// Whether a draw into views of the formats `bound` cannot go to the host
/// with a pipeline that declares `declared`: a render target slot for which
/// the pipeline declares a format has a view of another format bound. On
/// the console the view's format rules (fxceless run 289: a full-screen
/// zoom and blur declaring R10G10B10A2_UNORM drawn into R11G11B10_FLOAT);
/// on the host that draw is an invalid call, undefined without the debug
/// layer. Empty slots, views in undeclared slots and depth do not count.
pub(crate) fn formats_differ(declared: &TargetFormats, bound: &TargetFormats) -> bool {
    declared[..8].iter().zip(&bound[..8]).any(|(&d, &b)| d != 0 && b != 0 && b != d)
}

/// The formats a pipeline for a draw into `bound` declares: the title's,
/// but the declared render target slots with a view bound take its format.
pub(crate) fn formats_for(declared: &TargetFormats, bound: &TargetFormats) -> TargetFormats {
    let mut formats = *declared;
    for i in 0..8 {
        if declared[i] != 0 && bound[i] != 0 {
            formats[i] = bound[i];
        }
    }
    formats
}

impl GraphicsState {
    /// The formats the state declares ([`TargetFormats`]).
    pub(crate) fn formats(&self) -> TargetFormats {
        let mut formats = [0; 9];
        let n = (self.targets.NumRenderTargets as usize).min(8);
        for (to, from) in formats.iter_mut().zip(&self.targets.RTFormats[..n]) {
            *to = from.0 as u32;
        }
        formats[8] = self.depth_format.0 as u32;
        formats
    }

    /// The same state for a draw into views of the formats `bound` (from
    /// [`formats_for`]): those render target formats, everything else the
    /// title's (blending on integer targets goes off when the host pipeline
    /// is made, [`host_blend`]). Its description differs, so it has a name
    /// of its own in the library.
    pub(crate) fn with_formats(&self, bound: &TargetFormats) -> GraphicsState {
        let names = self.names.clone();
        let inputs: Vec<D3D12_INPUT_ELEMENT_DESC> = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                ..*e
            })
            .collect();
        let mut targets = self.targets;
        let n = (targets.NumRenderTargets as usize).min(8);
        for (to, &from) in targets.RTFormats[..n].iter_mut().zip(bound) {
            *to = DXGI_FORMAT(from as i32);
        }
        GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            depth_bounds: self.depth_bounds,
            inputs,
            names,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets,
            depth_format: self.depth_format,
            samples: self.samples,
        }
    }
}

/// The same state, its input elements naming its own copies of the names (for the pipeline of a
/// draw under the console's sample mask, `super::host_pipeline_masked`).
impl Clone for GraphicsState {
    fn clone(&self) -> Self {
        self.with_formats(&self.formats())
    }
}

impl GraphicsState {
    /// Whether the draws are a pass over the screen: no vertex input, no
    /// depth or stencil, a target. Such passes fill tables once; their shaders
    /// are few. (After Belobug/VIctory-Belobug-AMD 18e57db8.)
    pub(crate) fn screen_pass(&self) -> bool {
        self.inputs.is_empty()
            && (self.depth_format == DXGI_FORMAT_UNKNOWN
                || !self.depth.DepthEnable.as_bool()
                    && !self.depth.StencilEnable.as_bool()
                    && !self.depth_bounds)
            && self.targets.NumRenderTargets > 0
            && self.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            if !self.depth.DepthEnable.as_bool() && self.depth_format != DXGI_FORMAT_UNKNOWN {
                " depth-bounds-always"
            } else {
                " depth-bounds"
            }
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        effective_depth_bounds_desc(
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: d.DepthEnable,
                DepthWriteMask: d.DepthWriteMask,
                DepthFunc: d.DepthFunc,
                StencilEnable: d.StencilEnable,
                StencilReadMask: d.StencilReadMask,
                StencilWriteMask: d.StencilWriteMask,
                FrontFace: d.FrontFace,
                BackFace: d.BackFace,
                DepthBoundsTestEnable: self.depth_bounds.into(),
            },
            self.depth_format,
        )
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `LEONIDA_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_ROOT_SRV_DIRECT").is_none())
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Which of `root_srvs` the shader reads from the bytes its raw view
    /// begins early by ([`biased_root_srvs`]): a bit for each of the first
    /// 64. Worked out with the pipeline; a draw asked it of the shader's
    /// user data for every root SRV it binds (`crate::draw::State::bind`).
    pub(crate) root_srvs_biased: u64,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `LEONIDA_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }

    /// Whether the shader adds the bytes the raw view of `root_srvs[at]`
    /// begins early by (`leonida_shader::emit::USER_VIEW_BIAS`).
    pub(crate) fn root_srv_biased(&self, at: usize) -> bool {
        match at {
            0..64 => self.root_srvs_biased >> at & 1 != 0,
            // (A root signature has no room for so many; asked as before.)
            _ => self.root_srvs.get(at).is_some_and(|&(slot, _)| biases(&self.translated().host.user_data, slot)),
        }
    }
}

/// Whether a shader with `user_data` adds the bytes the raw view of the root
/// SRV in the title's root parameter `slot` begins early by.
fn biases(user_data: &[leonida_shader::emit::UserData], slot: u8) -> bool {
    let bias = leonida_shader::RootType::Other(leonida_shader::emit::USER_VIEW_BIAS);
    user_data.iter().any(|u| u.slot == slot && u.root == bias)
}

/// [`Stage::root_srvs_biased`] for a shader with `user_data`: a bit for each
/// of the first 64 `root_srvs` (title root parameter, ours) it [`biases`].
fn biased_root_srvs(root_srvs: &[(u8, u32)], user_data: &[leonida_shader::emit::UserData]) -> u64 {
    root_srvs
        .iter()
        .take(64)
        .enumerate()
        .filter(|&(_, &(slot, _))| biases(user_data, slot))
        .fold(0, |mask, (at, _)| mask | 1 << at)
}

/// `D3D12-MESH-COMPUTE-FALLBACK`: how a mesh pipeline runs on a host
/// without mesh shaders. The mesh program runs as compute (`cs`), writing
/// its groups' outputs to a buffer bound as its root UAV `out_param`; the
/// pipeline it belongs to then draws them as a triangle list with the
/// pass-through vertex shader, reading the buffer as its root SRV
/// `in_param`. `layout` is where each group's outputs lie.
pub(crate) struct MeshCompute {
    pub(crate) cs: HostPipeline,
    pub(crate) out_param: u32,
    pub(crate) in_param: u32,
    pub(crate) layout: leonida_shader::emit::MeshOut,
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`leonida_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// Leonida: a mesh pipeline made again with the amplification stage in front of its mesh stage,
    /// and the root parameter of the record that stage reads (`crate::indirect::amplify`).
    pub(crate) amplify: Option<(ID3D12PipelineState, u32)>,
    /// A mesh pipeline drawn without mesh shaders ([`MeshCompute`]).
    pub(crate) mesh_compute: Option<Box<MeshCompute>>,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        // Whether mesh programs run as compute is known once the host device
        // is made (`crate::host::create`): made first, so a pipeline made
        // before it does not take (and keep) the mesh path on a host
        // without mesh shaders.
        if mesh.is_some() {
            host()?;
        }
        if mesh.is_some() && leonida_shader::emit::mesh_as_compute() {
            return Self::mesh_compute(shaders, g);
        }
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        let host = host()?;

        let aniso_point_mip_supported = crate::sampler::aniso_point_mip(&host.device);

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility) in &stages {
            let t = &shader.translated()?.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_srvs_biased: 0,
                root_uavs: Vec::new(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address and its fault notes.
                    let ours = if uav {
                        slot == leonida_shader::emit::SLOT_FAULTS || slot == leonida_shader::emit::SLOT_MESH_OUT
                    } else {
                        slot == leonida_shader::emit::SLOT_STRIDES
                            || slot == leonida_shader::emit::SLOT_TABLE_STRIDES
                            || slot == leonida_shader::emit::SLOT_MEMORY
                            // (a hardware ray tracing structure, `LEONIDA_HW_RT`)
                            || (leonida_shader::emit::SLOT_TLAS_BASE..=leonida_shader::emit::SLOT_TLAS_MAX)
                                .contains(&slot)
                            || slot == leonida_shader::emit::SLOT_MESH_IN
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded_root_srvs() {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            stage.root_srvs_biased = biased_root_srvs(&stage.root_srvs, &t.user_data);
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(static_filter(shader, s.filter_for_host(aniso_point_mip_supported)) as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        // On NVIDIA a pipeline with static samplers is in the library by the
        // places of its samplers, or not at all ([`super::places`]); asked
        // before the root signature gives a sampler new to this run a place.
        let library = super::places::library_use(host, &samplers);
        // Leonida: the root view the amplification stage in front of a mesh pipeline reads its
        // record through (`crate::indirect::amplify`), if the stage is made and there is room.
        let amplify_root = (mesh.is_some()
            && crate::indirect::amplify::dxil().is_some()
            && root_dwords(&params) + 2 <= 64)
            .then(|| {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: 0,
                            RegisterSpace: crate::indirect::amplify::SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_AMPLIFICATION,
                });
                params.len() as u32 - 1
            });
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                library.name(&name).as_deref(),
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    {
                    let names: Vec<_> =
                        stages.iter().filter_map(|(s, _)| crate::pipeline::program_name(&s.container)).collect();
                    tracing::warn!(error = %e, ?shaders, ?names, "host pipeline refused");
                }
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                amplify: None,
                mesh_compute: None,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = g.describe();
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let name = super::library::name(
                "mesh triangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(
                &host.device,
                &root,
                MeshStages { amplify: None, ms: code(0), ps: code(1) },
                g,
                depth_bounds,
                library.name(&name).as_deref(),
            ) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            // Leonida: the same with the amplification stage, for indirect executions of one
            // record (`crate::indirect::amplify`).
            let amplify = amplify_root.zip(crate::indirect::amplify::dxil()).and_then(|(at, stage)| {
                let stage = D3D12_SHADER_BYTECODE { pShaderBytecode: stage.as_ptr().cast(), BytecodeLength: stage.len() };
                let name = super::library::name(
                    "mesh triangles amplified",
                    &root_blob,
                    &[&code_bytes(&stage), &code_bytes(&code(0)), &code_bytes(&code(1))],
                    &state,
                );
                match mesh_pipeline(
                    &host.device,
                    &root,
                    MeshStages { amplify: Some(stage), ms: code(0), ps: code(1) },
                    g,
                    depth_bounds,
                    library.name(&name).as_deref(),
                ) {
                    Ok(amplified) => {
                        crate::host::name(&amplified, || format!("{shaders:?} amplified"));
                        Some((amplified, at))
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, ?shaders, "host mesh pipeline with the amplification stage refused: its executions are clamped");
                        host.log_messages();
                        None
                    }
                }
            });
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                amplify,
                mesh_compute: None,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|(s, _)| s.translated());
            let vs = &stages[0].0.translated()?.host.dxil;
            match leonida_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            let library_name = library.name(name);
            let library_name = library_name.as_deref();
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), library_name);
            }
            super::library::pipeline(
                library_name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                {
                    let names: Vec<_> =
                        stages.iter().filter_map(|(s, _)| crate::pipeline::program_name(&s.container)).collect();
                    tracing::warn!(error = %e, ?shaders, ?names, "host pipeline refused");
                }
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            mesh_compute: None,
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
            amplify: None,
        })
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
pub(super) struct Sub<T>(pub(super) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, pub(super) T);

pub(super) fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: Option<&str>,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// Normalizes host `DEPTH_STENCIL1` state for pipelines with `DepthBoundsTestEnable`.
///
/// When a depth buffer is bound (`dsv_format != DXGI_FORMAT_UNKNOWN`) and
/// `DepthBoundsTestEnable` is enabled with `DepthEnable` off, WARP (and drivers
/// that gate early-Z DSV fetches on `DepthEnable || StencilEnable`) bypass the
/// depth-stencil stage completely and pass fragments outside `[min, max]`.
/// Enabling `DepthEnable` with `COMPARISON_FUNC_ALWAYS` and
/// `DEPTH_WRITE_MASK_ZERO` is a no-op on depth comparison and writes (including
/// on read-only DSVs) while keeping the depth-bounds test active.
fn effective_depth_bounds_desc(
    mut depth: D3D12_DEPTH_STENCIL_DESC1,
    dsv_format: DXGI_FORMAT,
) -> D3D12_DEPTH_STENCIL_DESC1 {
    if depth.DepthBoundsTestEnable.as_bool()
        && !depth.DepthEnable.as_bool()
        && dsv_format != DXGI_FORMAT_UNKNOWN
    {
        depth.DepthEnable = true.into();
        depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    }
    depth
}

impl HostPipeline {
    /// A mesh pipeline on a host without mesh shaders
    /// (`D3D12-MESH-COMPUTE-FALLBACK`): the mesh program as a compute
    /// pipeline, and a graphics pipeline of the pass-through vertex shader
    /// and the title's pixel shader with the title's state, drawing
    /// triangle lists with no vertex input. The graphics one is returned,
    /// as a mesh pipeline (the draw path takes it for mesh dispatches),
    /// carrying the compute one.
    fn mesh_compute(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        let ms = shaders.iter().find(|s| s.stage == "mesh")?;
        let ps = shaders.iter().find(|s| s.stage == "pixel");
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let Some((cs, vs, layout)) = ms.mesh_fallback(ps.map(|p| &**p)) else {
            return refuse("a mesh program that does not run as compute", shaders);
        };
        let compute = HostPipeline::new(&[cs], None)?;
        let out_param = compute
            .stages
            .first()?
            .root_uavs
            .iter()
            .find(|r| r.0 == leonida_shader::emit::SLOT_MESH_OUT)?
            .1;
        // The title's state, drawing triangles from no vertex input.
        let mut state = g.with_formats(&g.formats());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        state.inputs.clear();
        state.names.clear();
        let mut stages = vec![vs];
        stages.extend(ps.cloned());
        let mut graphics = HostPipeline::new(&stages, Some(&state))?;
        let in_param = graphics
            .stages
            .first()?
            .root_srvs
            .iter()
            .find(|r| r.0 == leonida_shader::emit::SLOT_MESH_IN)?
            .1;
        tracing::info!(?shaders, "host mesh pipeline as compute and a triangle list (no mesh shaders)");
        graphics.mesh = true;
        graphics.mesh_compute = Some(Box::new(MeshCompute {
            cs: compute,
            out_param,
            in_param,
            layout,
        }));
        Some(graphics)
    }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: Option<&str>,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let depth = effective_depth_bounds_desc(depth, d.DSVFormat);
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
struct MeshStages {
    amplify: Option<D3D12_SHADER_BYTECODE>,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
}

fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    stages: MeshStages,
    g: &GraphicsState,
    depth_bounds: bool,
    name: Option<&str>,
) -> windows::core::Result<ID3D12PipelineState> {
    let MeshStages { amplify, ms, ps } = stages;
    use windows::core::Interface;
    /// `A`: the amplification stage's subobject, or nothing (`()`, no bytes in the stream).
    #[repr(C)]
    struct Stream<A, D> {
        root: Sub<*mut std::ffi::c_void>,
        amplify: A,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    #[allow(clippy::too_many_arguments)]
    fn build<A, D>(
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        amplify: A,
        ms: D3D12_SHADER_BYTECODE,
        ps: D3D12_SHADER_BYTECODE,
        g: &GraphicsState,
        depth: Sub<D>,
        name: Option<&str>,
    ) -> windows::core::Result<ID3D12PipelineState> {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            amplify,
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    }
    let amplify = amplify.map(|code| Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, code));
    match (amplify, depth_bounds) {
        (Some(a), true) => build(device, root, a, ms, ps, g, Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()), name),
        (Some(a), false) => build(device, root, a, ms, ps, g, Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth), name),
        (None, true) => build(device, root, (), ms, ps, g, Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()), name),
        (None, false) => build(device, root, (), ms, ps, g, Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth), name),
    }
}

/// Leonida: the root parameters' dwords, of the 64 a root signature holds: a table one, a root
/// view two, constants one each.
fn root_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params
        .iter()
        .map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
            // SAFETY: the union member this type names.
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe { p.Anonymous.Constants.Num32BitValues },
            _ => 2,
        })
        .sum()
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

pub(super) fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        // One object for every pipeline with this very layout: the list
        // sets a root signature only when the object changes, and a set
        // drops every root argument of its side, which the state cache then
        // sets again. Per-pipeline objects made each pipeline change one.
        // `LEONIDA_ROOT_DEDUPE=0`: one object per pipeline, as before.
        if !crate::toggled!("LEONIDA_ROOT_DEDUPE") {
            return Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()));
        }
        static MADE: std::sync::Mutex<Option<std::collections::HashMap<(usize, Vec<u8>), ID3D12RootSignature>>> =
            std::sync::Mutex::new(None);
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let made = made.get_or_insert_with(Default::default);
        let key = (windows::core::Interface::as_raw(device) as usize, bytes.to_vec());
        if let Some(root) = made.get(&key) {
            return Ok((root.clone(), key.1));
        }
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        made.insert(key.clone(), root.clone());
        Ok((root, key.1))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// The root SRVs a shader reads with a bias are known with the pipeline
    /// as a draw found them: by a user-data word of that kind for the title's
    /// root parameter, whatever else names the parameter and whatever dword
    /// the word is; a bit for each by its place among the stage's root SRVs.
    #[test]
    fn the_root_srvs_read_with_a_bias_are_those_a_draw_found() {
        use leonida_shader::RootType;
        use leonida_shader::emit::{USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS, UserData};
        let word = |index: u32, slot: u8, root: RootType| UserData { index, slot, root, dword: 0 };
        let user_data = [
            word(0, 3, RootType::Constants),
            word(1, 5, RootType::Other(USER_VIEW_BIAS)),
            // Another word of the host's for a root view: not a bias.
            word(2, 7, RootType::Other(USER_ROOT_ADDRESS)),
            word(3, 7, RootType::Other(USER_ROOT_ADDRESS + 1)),
            // A bias, and a table of the same parameter number.
            word(4, 9, RootType::Table),
            word(5, 9, RootType::Other(USER_VIEW_BIAS)),
            // A view's address taken through a table: not a root view's bias.
            word(6, 2, RootType::Other(USER_VIEW_ADDRESS)),
        ];
        // (Title root parameter, ours), in the order the stage binds them.
        let root_srvs = [(2u8, 10u32), (5, 11), (7, 12), (9, 13), (3, 14)];
        let mask = biased_root_srvs(&root_srvs, &user_data);
        assert_eq!(mask, 0b01010);
        // As the scan a draw did for each of them.
        for (at, &(slot, _)) in root_srvs.iter().enumerate() {
            let scanned = user_data.iter().any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS));
            assert_eq!(mask >> at & 1 != 0, scanned, "root SRV {at}");
            assert_eq!(biases(&user_data, slot), scanned);
        }
        assert_eq!(biased_root_srvs(&root_srvs, &[]), 0);
        assert_eq!(biased_root_srvs(&[], &user_data), 0);
        // Past 64 root SRVs the mask says nothing (the stage asks as before).
        let many: Vec<(u8, u32)> = (0..70).map(|n| (5u8, n)).collect();
        assert_eq!(biased_root_srvs(&many, &user_data), u64::MAX);
    }

    /// `LEONIDA_STATIC_SAMPLERS_LINEAR`: what each value takes, and what a
    /// program outside it keeps.
    #[test]
    fn linear_static_samplers_only_for_the_programs_named() {
        // Containers as the title's hold their names: bytes around a name
        // (the byte before it is the name's length, which may be a letter).
        let composite = b"\x01\x02 PS_CompositeNMB_00000001_Wrapped\0rest";
        let fog = b"\x01\x02JCS_ApplyCombinedDeferred_00000002_Wrapped\0rest";
        let fog_composite = b"\x01\x02)PS_FogCompositeTemporal_00000003_Wrapped\0";
        let hash = "6318f669e4f17d65";

        assert_eq!(LinearScope::parse(""), LinearScope::None);
        assert_eq!(LinearScope::parse(" 0 "), LinearScope::None);
        assert_eq!(LinearScope::parse("1"), LinearScope::All);
        let named = LinearScope::parse(" PS_Composite , ,6318F669E4F17D65");
        assert_eq!(
            named,
            LinearScope::Named(vec!["PS_Composite".to_owned(), "6318F669E4F17D65".to_owned()])
        );

        for container in [&composite[..], &fog[..], &fog_composite[..]] {
            assert!(!LinearScope::None.takes(hash, container));
            assert!(LinearScope::All.takes("0000000000000000", container));
        }
        let by_name = LinearScope::parse("PS_Composite");
        assert!(by_name.takes("0000000000000000", composite));
        // The fog's programs keep their point taps: neither the apply pass nor
        // one whose name only ends alike.
        assert!(!by_name.takes("0000000000000000", fog));
        assert!(!by_name.takes("0000000000000000", fog_composite));
        // By hash, whatever the container says, in either case of the digits.
        assert!(named.takes(hash, fog));
        assert!(!LinearScope::parse("6318f669e4f17d66").takes(hash, fog));
        // A name longer than the container is not found (no panic).
        assert!(!LinearScope::parse("PS_Composite").takes("0", b"PS_"));
    }

    #[test]
    fn a_linear_static_sampler_keeps_comparison_reduction_and_anisotropy() {
        // Point and mixed filters become MIN_MAG_MIP_LINEAR (0x15).
        for filter in [0x00, 0x01, 0x04, 0x10, 0x14, 0x15] {
            assert_eq!(linear_filter(filter), 0x15);
            // Comparison (0x80), minimum (0x100) and maximum (0x180) stay.
            for reduction in [0x80, 0x100, 0x180] {
                assert_eq!(linear_filter(filter | reduction), 0x15 | reduction);
            }
        }
        // Anisotropic filters stay as they are, with point mips or linear.
        for filter in [0x54, 0x55, 0xd4, 0xd5, 0x154, 0x1d5] {
            assert_eq!(linear_filter(filter), filter);
        }
    }

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The PC `dxc.exe` (`LEONIDA_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("LEONIDA_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => leonida_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, MeshStages { amplify: None, ms: code(&ms), ps: code(&ps) }, &g, false, Some(&name)).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, MeshStages { amplify: None, ms: code(&ms), ps: code(&ps) }, &g, false, Some(&name)).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() || !device_supports_depth_bounds_sm60(&host.device) {
            eprintln!("no host SM 6.0 depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_0");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_0");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), Some(&name))
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), Some(&name))
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let (rtv_heap, dsv_heap, rtv, dsv) = {
            // SAFETY: dedicated per-test 1-slot CPU descriptor heaps isolate RTV/DSV handles
            // from concurrent `Host::rtv` / `Host::dsv` ring wraparound during parallel test runs.
            unsafe {
                let rtv_heap: ID3D12DescriptorHeap = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                        NumDescriptors: 1,
                        ..Default::default()
                    })
                    .unwrap();
                let dsv_heap: ID3D12DescriptorHeap = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                        NumDescriptors: 1,
                        ..Default::default()
                    })
                    .unwrap();
                let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                let dsv = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                host.device.CreateRenderTargetView(&color, None, rtv);
                host.device.CreateDepthStencilView(&depth, None, dsv);
                (rtv_heap, dsv_heap, rtv, dsv)
            }
        };
        let _keep_heaps = (&rtv_heap, &dsv_heap);

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            // Clear targets before the command-list cut so `State::replay` on the
            // continuation list sets `OMSetDepthBounds` without an intervening clear.
            // SAFETY: open command list and live CPU descriptor handles.
            unsafe {
                first_list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                first_list
                    .list
                    .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
            }
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&first_list, &list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }

    #[test]
    fn depth_bounds_without_depth_test_enables_noop_always_depth_only_with_dsv() {
        let mut g = GraphicsState {
            depth_bounds: true,
            depth_format: DXGI_FORMAT_D32_FLOAT,
            ..GraphicsState::default()
        };
        g.depth.DepthEnable = false.into();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        assert!(!g.screen_pass());

        let d1 = g.depth1();
        assert!(d1.DepthEnable.as_bool());
        assert_eq!(d1.DepthWriteMask, D3D12_DEPTH_WRITE_MASK_ZERO);
        assert_eq!(d1.DepthFunc, D3D12_COMPARISON_FUNC_ALWAYS);
        assert!(d1.DepthBoundsTestEnable.as_bool());
        assert!(g.describe().contains("depth-bounds"));

        // Without a DSV format, DepthEnable stays false so D3D12 validation is happy.
        g.depth_format = DXGI_FORMAT_UNKNOWN;
        let d_unknown = g.depth1();
        assert!(!d_unknown.DepthEnable.as_bool());
        assert!(d_unknown.DepthBoundsTestEnable.as_bool());

        // When DepthEnable is already true, the caller's comparison and write mask stay intact.
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.depth.DepthEnable = true.into();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        let d_explicit = g.depth1();
        assert!(d_explicit.DepthEnable.as_bool());
        assert_eq!(d_explicit.DepthWriteMask, D3D12_DEPTH_WRITE_MASK_ALL);
        assert_eq!(d_explicit.DepthFunc, D3D12_COMPARISON_FUNC_GREATER_EQUAL);
    }

    fn device_supports_depth_bounds_sm60(device: &ID3D12Device) -> bool {
        let mut opts2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_0,
        };
        // SAFETY: queries `D3D12_FEATURE_D3D12_OPTIONS2` and `D3D12_FEATURE_SHADER_MODEL`.
        let ok = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS2,
                    (&raw mut opts2).cast(),
                    size_of_val(&opts2) as u32,
                )
                .is_ok()
                && device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_SHADER_MODEL,
                        (&raw mut model).cast(),
                        size_of_val(&model) as u32,
                    )
                    .is_ok()
        };
        ok && opts2.DepthBoundsTestSupported.as_bool()
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_0.0
    }

    #[test]
    fn depth_bounds_without_depth_test_filters_on_warp_and_in_parallel() {
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::Interface;

        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_0");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_0");

        let run_parallel_depth_bounds_check = |device: &ID3D12Device, label: &'static str| {
            let Ok((root, _)) = root_signature(device, &[], &[], false) else {
                eprintln!("{label}: root signature unavailable; skipped");
                return;
            };
            let mut g = GraphicsState::default();
            #[repr(C, align(8))]
            struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
            let sub = Sub21(
                21,
                D3D12_DEPTH_STENCIL_DESC1 {
                    DepthEnable: false.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    DepthBoundsTestEnable: true.into(),
                    ..Default::default()
                },
            );
            // SAFETY: `sub` is a complete subobject 21.
            unsafe { g.read(21, (&raw const sub).cast()) };
            g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
            g.targets.NumRenderTargets = 1;
            g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            g.depth_format = DXGI_FORMAT_D32_FLOAT;

            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer, never released by the descriptor.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: code(&vs),
                PS: code(&ps),
                BlendState: g.blend,
                SampleMask: g.sample_mask,
                RasterizerState: g.rasterizer,
                DepthStencilState: g.depth,
                IBStripCutValue: g.strip_cut,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: g.targets.RTFormats,
                DSVFormat: g.depth_format,
                SampleDesc: g.samples,
                ..Default::default()
            };
            let pso = graphics_depth_bounds_pipeline(device, &root, &desc, g.depth1(), None)
                .expect("depth-bounds PSO made");

            // SAFETY: creates a direct command queue for isolated parallel submissions.
            let queue: ID3D12CommandQueue = unsafe {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
            }
            .unwrap();

            std::thread::scope(|s| {
                for worker in 0..4usize {
                    let (device, queue, root, pso) = (&device, &queue, &root, &pso);
                    s.spawn(move || {
                        // SAFETY: per-thread D3D12 resources, heaps, allocator, command list, fence, and event.
                        unsafe {
                            let rtv_heap: ID3D12DescriptorHeap = device
                                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                                    NumDescriptors: 1,
                                    ..Default::default()
                                })
                                .unwrap();
                            let dsv_heap: ID3D12DescriptorHeap = device
                                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                                    NumDescriptors: 2,
                                    ..Default::default()
                                })
                                .unwrap();
                            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                            let dsv_rw = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                            let dsv_ro = D3D12_CPU_DESCRIPTOR_HANDLE {
                                ptr: dsv_rw.ptr
                                    + device.GetDescriptorHandleIncrementSize(
                                        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                                    ) as usize,
                            };

                            let default_heap = D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                ..Default::default()
                            };
                            let color_desc = D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                Width: 4,
                                Height: 4,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: 1,
                                    Quality: 0,
                                },
                                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                                ..Default::default()
                            };
                            let mut color: Option<ID3D12Resource> = None;
                            device
                                .CreateCommittedResource(
                                    &default_heap,
                                    D3D12_HEAP_FLAG_NONE,
                                    &color_desc,
                                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                                    Some(&D3D12_CLEAR_VALUE {
                                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                        Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
                                    }),
                                    &mut color,
                                )
                                .unwrap();
                            let color = color.unwrap();

                            let depth_desc = D3D12_RESOURCE_DESC {
                                Format: DXGI_FORMAT_D32_FLOAT,
                                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                                ..color_desc
                            };
                            let mut depth: Option<ID3D12Resource> = None;
                            device
                                .CreateCommittedResource(
                                    &default_heap,
                                    D3D12_HEAP_FLAG_NONE,
                                    &depth_desc,
                                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                    Some(&D3D12_CLEAR_VALUE {
                                        Format: DXGI_FORMAT_D32_FLOAT,
                                        Anonymous: D3D12_CLEAR_VALUE_0 {
                                            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                                                Depth: 0.5,
                                                Stencil: 0,
                                            },
                                        },
                                    }),
                                    &mut depth,
                                )
                                .unwrap();
                            let depth = depth.unwrap();

                            device.CreateRenderTargetView(&color, None, rtv);
                            device.CreateDepthStencilView(&depth, None, dsv_rw);
                            let ro_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                                Format: DXGI_FORMAT_D32_FLOAT,
                                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                                Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                                ..Default::default()
                            };
                            device.CreateDepthStencilView(&depth, Some(&ro_desc), dsv_ro);

                            let mut readback: Option<ID3D12Resource> = None;
                            device
                                .CreateCommittedResource(
                                    &D3D12_HEAP_PROPERTIES {
                                        Type: D3D12_HEAP_TYPE_READBACK,
                                        ..Default::default()
                                    },
                                    D3D12_HEAP_FLAG_NONE,
                                    &D3D12_RESOURCE_DESC {
                                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                        Width: 1024,
                                        Height: 1,
                                        DepthOrArraySize: 1,
                                        MipLevels: 1,
                                        SampleDesc: DXGI_SAMPLE_DESC {
                                            Count: 1,
                                            Quality: 0,
                                        },
                                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                        ..Default::default()
                                    },
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    None,
                                    &mut readback,
                                )
                                .unwrap();
                            let readback = readback.unwrap();

                            let alloc: ID3D12CommandAllocator = device
                                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                                .unwrap();
                            let list: ID3D12GraphicsCommandList = device
                                .CreateCommandList(
                                    0,
                                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                                    &alloc,
                                    None,
                                )
                                .unwrap();
                            list.Close().unwrap();
                            let list1: ID3D12GraphicsCommandList1 = list.cast().unwrap();
                            let fence: ID3D12Fence =
                                device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                            let event = CreateEventW(None, false, false, None).unwrap();
                            let mut fence_val = 0u64;

                            let cases = [
                                (0.6f32, 1.0f32, false, 0u8),
                                (0.0f32, 0.4f32, true, 0u8),
                                (0.4f32, 0.6f32, false, 255u8),
                                (0.5f32, 0.5f32, true, 255u8),
                            ];

                            for iter in 0..8usize {
                                let (lo, hi, read_only, expected) =
                                    cases[(worker + iter) % cases.len()];
                                alloc.Reset().unwrap();
                                list.Reset(&alloc, None).unwrap();
                                list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                                list.ClearDepthStencilView(
                                    dsv_rw,
                                    D3D12_CLEAR_FLAG_DEPTH,
                                    0.5,
                                    0,
                                    None,
                                );
                                if read_only {
                                    list.ResourceBarrier(&[crate::host::transition(
                                        &depth,
                                        D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                        D3D12_RESOURCE_STATE_DEPTH_READ,
                                    )]);
                                }
                                let active_dsv = if read_only { dsv_ro } else { dsv_rw };
                                list1.OMSetDepthBounds(lo, hi);
                                list.OMSetRenderTargets(1, Some(&rtv), false, Some(&active_dsv));
                                list.RSSetViewports(&[D3D12_VIEWPORT {
                                    TopLeftX: 0.0,
                                    TopLeftY: 0.0,
                                    Width: 4.0,
                                    Height: 4.0,
                                    MinDepth: 0.0,
                                    MaxDepth: 1.0,
                                }]);
                                list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                                    left: 0,
                                    top: 0,
                                    right: 4,
                                    bottom: 4,
                                }]);
                                list.SetGraphicsRootSignature(root);
                                list.SetPipelineState(pso);
                                list.IASetPrimitiveTopology(
                                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                                );
                                list.DrawInstanced(3, 1, 0, 0);
                                if read_only {
                                    list.ResourceBarrier(&[crate::host::transition(
                                        &depth,
                                        D3D12_RESOURCE_STATE_DEPTH_READ,
                                        D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                    )]);
                                }
                                list.ResourceBarrier(&[crate::host::transition(
                                    &color,
                                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                                )]);
                                let dst = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&readback),
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                            Offset: 0,
                                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                                Width: 4,
                                                Height: 4,
                                                Depth: 1,
                                                RowPitch: 256,
                                            },
                                        },
                                    },
                                };
                                let src = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&color),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        SubresourceIndex: 0,
                                    },
                                };
                                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                                list.ResourceBarrier(&[crate::host::transition(
                                    &color,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                                )]);
                                list.Close().unwrap();

                                queue
                                    .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                                fence_val += 1;
                                queue.Signal(&fence, fence_val).unwrap();
                                fence.SetEventOnCompletion(fence_val, event).unwrap();
                                WaitForSingleObject(event, INFINITE);

                                let mut ptr = std::ptr::null_mut();
                                readback.Map(0, None, Some(&mut ptr)).unwrap();
                                let pixel = *ptr.cast::<u8>();
                                readback.Unmap(0, None);
                                assert_eq!(
                                    pixel, expected,
                                    "{label} worker {worker} iter {iter} bounds [{lo}, {hi}] read_only={read_only}"
                                );
                            }
                            let _ = windows::Win32::Foundation::CloseHandle(event);
                        }
                    });
                }
            });
        };

        let mut tested_luid = None;
        if let Ok(warp_adapter) = crate::host::warp_adapter() {
            let mut warp_dev: Option<ID3D12Device> = None;
            // SAFETY: creates a standalone WARP device for software depth-bounds verification.
            if unsafe {
                D3D12CreateDevice(
                    &warp_adapter,
                    windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                    &mut warp_dev,
                )
            }
            .is_ok()
                && let Some(warp_dev) = warp_dev
                && device_supports_depth_bounds_sm60(&warp_dev)
            {
                // SAFETY: `GetAdapterLuid` is a plain query on a live device.
                let luid = unsafe { warp_dev.GetAdapterLuid() };
                tested_luid = Some((luid.HighPart, luid.LowPart));
                run_parallel_depth_bounds_check(&warp_dev, "warp");
            } else {
                eprintln!("WARP adapter lacks SM 6.0 depth-bounds support; skipped WARP pass");
            }
        } else {
            eprintln!("no WARP adapter; skipped WARP pass");
        }
        if let Some(host) = host()
            && device_supports_depth_bounds_sm60(&host.device)
        {
            // SAFETY: `GetAdapterLuid` is a plain query on a live device.
            let luid = unsafe { host.device.GetAdapterLuid() };
            if tested_luid != Some((luid.HighPart, luid.LowPart)) {
                run_parallel_depth_bounds_check(&host.device, "host");
            }
        }
    }

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }
}
