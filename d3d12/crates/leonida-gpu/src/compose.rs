//! Two presented planes as one image: the console's display puts the second
//! (the interface) over the first (the scene), each scaled to the screen.
//! The game presents so on Series S.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::Host;

pub(crate) fn center_series_x_ui() -> bool {
    crate::world_marker::canvas_size().0 > 3840
}

/// Where a plane is shown: its source rectangle (pixels of its texture,
/// left, top, right, bottom; `None`: all of it) and its place on the screen
/// (fractions of it, the same order; `None`: all of it), as
/// `pSrcViewRects` and `pDestPlacementBase` give them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Placement {
    pub source: Option<[i32; 4]>,
    pub dest: Option<[f32; 4]>,
}

impl Placement {
    pub const WHOLE: Placement = Placement {
        source: None,
        dest: None,
    };

    /// The texture shown whole over the whole screen.
    pub(crate) fn is_whole(&self, width: u64, height: u32) -> bool {
        self.uv(width, height) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    }

    pub(crate) fn center_startup_ui(self, output: (u64, u32)) -> Self {
        Self {
            dest: Self::WHOLE.center_legacy_ui((3840, 2160), output).dest,
            ..self
        }
    }

    /// Keep the legacy interface canvas proportional when spanning a wider output.
    pub(crate) fn center_legacy_ui(self, canvas: (u64, u32), output: (u64, u32)) -> Self {
        let (width, height) = output;
        let (canvas_width, canvas_height) = canvas;
        if canvas_height == 0
            || canvas_width * 9 != u64::from(canvas_height) * 16
            || height == 0
            || width * 9 <= u64::from(height) * 16
            || !self.is_whole(canvas_width, canvas_height)
        {
            return self;
        }
        let band = (u64::from(height) * 16 + 4) / 9;
        let left = (width - band) / 2;
        let dest = [
            left as f32 / width as f32,
            0.0,
            (left + band) as f32 / width as f32,
            1.0,
        ];
        Self {
            dest: Some(dest),
            ..self
        }
    }

    /// The shader's constants: the source as texture coordinates, then the
    /// place on the screen.
    pub(crate) fn uv(&self, width: u64, height: u32) -> [f32; 8] {
        let [w, h] = [width as f32, height as f32];
        let source = self.source.map_or([0.0, 0.0, 1.0, 1.0], |[l, t, r, b]| {
            [l as f32 / w, t as f32 / h, r as f32 / w, b as f32 / h]
        });
        let dest = self.dest.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        [
            source[0], source[1], source[2], source[3], dest[0], dest[1], dest[2], dest[3],
        ]
    }
}

/// Root constants: scene and HUD placements, optional layer bits and shadow lift.
const CONSTANTS: u32 = 17;
const VIEWS: u32 = 5;
static HUD: std::sync::OnceLock<fn() -> HudState> = std::sync::OnceLock::new();
static LOADING: std::sync::OnceLock<fn() -> bool> = std::sync::OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudState {
    Gameplay,
    Pause,
    OtherMenu,
    Startup,
}

pub fn set_gameplay_hud_probe(probe: fn() -> HudState) {
    let _ = HUD.set(probe);
}

pub fn set_loading_ui_probe(probe: fn() -> bool) {
    let _ = LOADING.set(probe);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameUi {
    Game,
    Pause,
    Menu,
    Startup,
    Loading,
    Video,
}

static MOVIE_UNTIL: AtomicU64 = AtomicU64::new(0);
static STARTUP: AtomicBool = AtomicBool::new(true);

pub(crate) fn note_movie_upload() {
    if crate::world_marker::enabled() {
        let until = crate::queue::presented().saturating_add(4);
        MOVIE_UNTIL.fetch_max(until, Ordering::Relaxed);
    }
}

pub(crate) fn movie_active(frame: u64) -> bool {
    frame <= MOVIE_UNTIL.load(Ordering::Relaxed)
}

impl FrameUi {
    pub(crate) fn capture(video: bool) -> Self {
        if !center_series_x_ui() {
            return Self::Menu;
        }
        let hud = HUD.get().map_or(HudState::OtherMenu, |probe| probe());
        let startup = hud == HudState::Startup;
        let ui = Self::classify(video && startup, Self::loading(), startup, || hud);
        STARTUP.store(ui == Self::Startup, Ordering::Relaxed);
        ui
    }

    pub(crate) fn startup() -> bool {
        STARTUP.load(Ordering::Relaxed)
    }

    fn loading() -> bool {
        LOADING.get().is_some_and(|probe| probe())
    }

    fn classify(video: bool, loading: bool, startup: bool, hud: impl FnOnce() -> HudState) -> Self {
        if video {
            Self::Video
        } else if loading {
            Self::Loading
        } else if startup {
            Self::Startup
        } else {
            match hud() {
                HudState::Gameplay => Self::Game,
                HudState::Pause => Self::Pause,
                HudState::OtherMenu => Self::Menu,
                HudState::Startup => Self::Startup,
            }
        }
    }

    pub(crate) fn centers_wide_overlay(self) -> bool {
        matches!(self, Self::Startup | Self::Video)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum HudLayout {
    Whole,
    ToEdges,
    FromEdges([f32; 2]),
}

impl HudLayout {
    pub(crate) fn for_present(
        centered: bool,
        wide: bool,
        ui: FrameUi,
        edges: bool,
        output: (u64, u32),
    ) -> Self {
        if !(centered || wide) || !(ui == FrameUi::Game || (wide && ui == FrameUi::Pause)) {
            return Self::Whole;
        }
        match (wide, edges) {
            (true, false) => Placement::WHOLE
                .center_legacy_ui((3840, 2160), output)
                .dest
                .map_or(Self::Whole, |[left, _, right, _]| {
                    Self::FromEdges([left, right])
                }),
            (false, true) => Self::ToEdges,
            _ => Self::Whole,
        }
    }

    pub(crate) fn uses_split(self) -> bool {
        !matches!(self, Self::Whole)
    }
}

const COLOR: &str = r#"
float3 at(float2 uv) { return scene.SampleLevel(smooth_, uv, 0).rgb; }
float3 sharpened(float2 uv, float3 g, float4 bounds) {
    if (SHARPEN <= 0.0) return g;
    float w, h;
    scene.GetDimensions(w, h);
    float2 t = 1.0 / float2(w, h);
    float3 l = at(clamp(uv - float2(t.x, 0), bounds.xy, bounds.zw));
    float3 r = at(clamp(uv + float2(t.x, 0), bounds.xy, bounds.zw));
    float3 u = at(clamp(uv - float2(0, t.y), bounds.xy, bounds.zw));
    float3 d = at(clamp(uv + float2(0, t.y), bounds.xy, bounds.zw));
    float3 lo = min(g, min(min(l, r), min(u, d)));
    float3 hi = max(g, max(max(l, r), max(u, d)));
    float3 amp = sqrt(saturate(min(lo, 1.0 - hi) / max(hi, 1e-4)));
    float3 k = -amp * lerp(0.125, 0.2, saturate(SHARPEN));
    float3 c = (g + (l + r + u + d) * k) / (1.0 + 4.0 * k);
    return clamp(c, lo, hi);
}
// The bit test preserves NaN handling under compiler optimizations.
float clean1(float x) {
#if CLEAN
    return (asuint(x) & 0x7FFFFFFFu) > 0x7F800000u ? 1.0 : saturate(x);
#else
    return saturate(x);
#endif
}
float3 clean(float3 x) {
    return float3(clean1(x.r), clean1(x.g), clean1(x.b));
}
"#;

const STOCK_SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=2), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> scene : register(t0);
Texture2D<float4> over : register(t1);
SamplerState smooth_ : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
/* COLOR */
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float3 s = sharpened(v.uv, at(v.uv), float4(0, 0, 1, 1));
    float4 o = over.SampleLevel(smooth_, v.uv, 0);
    return float4(clean(o.rgb + s * (1 - clean1(o.a))), 1);
}
"#;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=17, b0), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> scene : register(t0);
Texture2D<float4> over : register(t1);
Texture2D<float4> markers : register(t2);
Buffer<uint> splits : register(t3);
RWBuffer<uint> found_splits : register(u0);
SamplerState smooth_ : register(s0);
cbuffer Planes : register(b0) {
    float4 scene_source; float4 scene_place;
    float4 over_source; float4 over_place;
    uint layers;
};
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
// A plane at screen position `uv`: its source rectangle stretched over its
// place, nothing (zero) outside that place.
/* COLOR */
float4 plane(Texture2D<float4> t, float4 source, float4 place, float2 uv, bool sharpen_scene) {
    float2 f = (uv - place.xy) / (place.zw - place.xy);
    if (any(f < 0) || any(f > 1)) return 0;
    float2 sample_uv = lerp(source.xy, source.zw, f);
    float4 bounds = source;
    if (any(source.xy != 0) || any(source.zw != 1)) {
        // The sampler clamps at the texture edge. When a crop is enlarged,
        // clamp at its outer texel centres so the filter stays inside it.
        uint width, height;
        t.GetDimensions(width, height);
        float2 half_texel = 0.5 / float2(width, height);
        bounds = float4(source.xy + half_texel, source.zw - half_texel);
        sample_uv = clamp(sample_uv, bounds.xy, bounds.zw);
    }
    float4 color = t.SampleLevel(smooth_, sample_uv, 0);
    if (sharpen_scene) color.rgb = sharpened(sample_uv, color.rgb, bounds);
    return color;
}
groupshared uint covered[16];
groupshared bool preserve_panel;
groupshared float4 background;

void inspect_edges(uint width, uint height) {
    background = 0;
    preserve_panel = false;
    if ((layers & 8) == 0 || height < 5)
        return;

    float4 corner = over.Load(int3(0, 0, 0));
    bool uniform_fade = corner.a > 0 && corner.a < 1;
    bool left_panel = true;
    bool right_panel = true;
    [unroll]
    for (uint band = 0; band < 5; ++band) {
        uint y = (height - 1) * (2 * band + 1) / 10;
        float4 left = over.Load(int3(0, y, 0));
        float4 right = over.Load(int3(width - 1, y, 0));
        uniform_fade = uniform_fade && all(left == corner) && all(right == corner);
        left_panel = left_panel && left.a != 0;
        right_panel = right_panel && right.a != 0;
    }
    if (uniform_fade)
        background = corner;
    else
        preserve_panel = left_panel || right_panel;
}

bool clear_column_pixel(uint x, uint y) {
    float4 pixel = over.Load(int3(x, y, 0));
    return background.a == 0 ? pixel.a == 0 : all(pixel == background);
}

uint seam(uint i, uint width) {
    const float candidates[8] = { 0.25, 0.28, 0.22, 0.31, 0.19, 0.35, 0.15, 0.10 };
    float span = (layers & 8) != 0 ? over_place.z - over_place.x : 1.0;
    uint x = clamp((uint)round(candidates[i % 8] * span * width), 1u, width - 1);
    return i < 8 ? x : width - x;
}

// Adjacent background columns protect bilinear samples on both sides of a cut.
[RootSignature(RS)]
[numthreads(16, 8, 1)]
void find_splits(uint3 id : SV_GroupThreadID, uint index : SV_GroupIndex) {
    uint width, height;
    over.GetDimensions(width, height);
    if (width < 4) {
        if (index == 0) { found_splits[0] = 0; found_splits[1] = width; found_splits[2] = 0; }
        return;
    }
    uint x = seam(id.x, width);
    if (id.y == 0) covered[id.x] = 0;
    if (index == 0) inspect_edges(width, height);
    GroupMemoryBarrierWithGroupSync();
    if (index == 0) found_splits[2] = background.a != 0 ? 1 : 0;
    if (preserve_panel) {
        if (index == 0) { found_splits[0] = 0; found_splits[1] = width; }
        return;
    }
    for (uint y = id.y; y < height; y += 8) {
        if (!clear_column_pixel(x - 1, y) || !clear_column_pixel(x, y)) {
            InterlockedOr(covered[id.x], 1);
            break;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (index < 2) {
        uint cut = index == 0 ? 0 : width;
        for (uint i = index * 8; i < (index + 1) * 8; ++i) {
            if (covered[i] == 0) { cut = seam(i, width); break; }
        }
        found_splits[index] = cut;
    }
}

float4 edge_hud(float2 uv) {
    uint width, height;
    over.GetDimensions(width, height);
    float2 cut = float2(splits[0], splits[1]) / width;
    float span = over_place.z - over_place.x;
    float x = (uv.x - over_place.x) / span;
    if (uv.x < cut.x * span) {
        x = uv.x / span;
    } else if (uv.x > 1 - (1 - cut.y) * span) {
        x = 1 + (uv.x - 1) / span;
    } else if (x < cut.x || x > cut.y) {
        return 0;
    }
    return over.SampleLevel(smooth_, float2(x, uv.y), 0);
}

float4 center_hud(float2 uv) {
    uint width, height;
    over.GetDimensions(width, height);
    uint2 split = uint2(splits[0], splits[1]);
    if (split.x == 0 && split.y == width)
        return over.SampleLevel(smooth_, uv, 0);

    float2 cut = float2(split) / width;
    float4 fade = splits[2] != 0 ? over.Load(int3(0, 0, 0)) : 0;
    float fade_transmission = 1 - fade.a;
    float4 hud = fade;
    if (uv.x >= cut.x && uv.x <= cut.y)
        hud = over.SampleLevel(smooth_, uv, 0);
    float left = uv.x - over_place.x;
    if (left >= 0 && left < cut.x) {
        float4 group = over.SampleLevel(smooth_, float2(left, uv.y), 0);
        // Both samples already contain the fade. Blend only the underlying HUD contribution.
        hud = group + (hud - fade) * ((1 - saturate(group.a)) / fade_transmission);
    }
    float right = uv.x + 1 - over_place.z;
    if (right > cut.y && right <= 1) {
        float4 group = over.SampleLevel(smooth_, float2(right, uv.y), 0);
        hud = group + (hud - fade) * ((1 - saturate(group.a)) / fade_transmission);
    }
    return hud;
}

[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float4 s = plane(scene, scene_source, scene_place, v.uv, true);
    if ((layers & 2) != 0) {
        float4 m = markers.SampleLevel(smooth_, v.uv, 0);
        s.rgb = m.rgb + s.rgb * (1 - saturate(m.a));
    }
    float4 o = 0;
    if ((layers & 8) != 0) o = center_hud(v.uv);
    else if ((layers & 4) != 0) o = edge_hud(v.uv);
    else if ((layers & 1) != 0) o = plane(over, over_source, over_place, v.uv, false);
    return float4(clean(o.rgb + s.rgb * (1 - clean1(o.a))), 1);
}
"#;

fn clean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_COMPOSE_NAN").is_none_or(|v| v != "0"))
}

/// [`SOURCE`] with its two settings in front.
fn source(shader: &str, sharpen: f32, clean: bool) -> String {
    let body = shader.replace("/* COLOR */", COLOR);
    format!(
        "#define SHARPEN {sharpen:.3}\n#define CLEAN {}\n{body}",
        u8::from(clean)
    )
}

/// Leonida: how much the scene is sharpened before the interface goes over it (`LEONIDA_SHARPEN`, 0 to 1;
/// default 0.6; 0: off). The title renders 1280x720 on Series S and DLSS takes it to 1920x1080; the DLSS
/// release the launcher fetches ignores its own sharpness setting, so without this nothing sharpens the picture.
fn sharpen() -> f32 {
    static SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("LEONIDA_SHARPEN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map_or(0.6, |v| v.clamp(0.0, 1.0))
    })
}

pub(crate) struct Composer {
    wide: bool,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: Vec<Slot>,
    edges: std::sync::OnceLock<Option<ID3D12PipelineState>>,
    step: u32,
}

struct Slot {
    views: ID3D12DescriptorHeap,
    splits: std::sync::OnceLock<Option<ID3D12Resource>>,
}

fn edge_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
) -> windows::core::Result<ID3D12PipelineState> {
    let blob = compile(SOURCE, s!("find_splits"), s!("cs_5_1"))?;
    // SAFETY: the root and compiled shader are alive through pipeline creation.
    unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: blob.GetBufferPointer(),
                BytecodeLength: blob.GetBufferSize(),
            },
            ..Default::default()
        })
    }
}

const EDGE_DATA_LEN: u32 = 3;

fn edge_buffer(device: &ID3D12Device) -> windows::core::Result<ID3D12Resource> {
    let mut buffer = None;
    // SAFETY: the default-heap buffer holds two split coordinates and the fade flag.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(EDGE_DATA_LEN) * size_of::<u32>() as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut buffer,
        )?;
    }
    buffer.ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
}

fn edge_views(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    step: u32,
    splits: Option<&ID3D12Resource>,
) {
    // SAFETY: the caller owns the idle descriptor heap slot.
    unsafe {
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + i * step as usize,
        };
        device.CreateShaderResourceView(
            splits,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        NumElements: EDGE_DATA_LEN,
                        ..Default::default()
                    },
                },
            }),
            at(3),
        );
        device.CreateUnorderedAccessView(
            splits,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: EDGE_DATA_LEN,
                        ..Default::default()
                    },
                },
            }),
            at(4),
        );
    }
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Composer {}
// SAFETY: as above.
unsafe impl Sync for Composer {}

fn compile(shader: &str, entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    compile_source(&source(shader, sharpen(), clean()), entry, target)
}

fn compile_source(source: &str, entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; the out pointer is
    // ours.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("compose"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        ).inspect_err(|_| {
            if let Some(errors) = &errors {
                let bytes = std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize());
                tracing::warn!(message = %String::from_utf8_lossy(bytes), "display composer compilation failed");
            }
        })?;
    }
    code.ok_or_else(windows::core::Error::empty)
}

impl Composer {
    pub(crate) fn new(host: &Host, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        Self::for_device(&host.device, format, center_series_x_ui())
    }

    fn for_device(
        device: &ID3D12Device,
        format: DXGI_FORMAT,
        wide: bool,
    ) -> windows::core::Result<Self> {
        let source = if wide { SOURCE } else { STOCK_SOURCE };
        // The bundled D3DCompiler rejects the wide pixel shader's ps_5_1 bytecode.
        let pixel_target = if wide { s!("ps_5_0") } else { s!("ps_5_1") };
        let (vs, ps) = (
            compile(source, s!("vs"), s!("vs_5_1"))?,
            compile(source, s!("ps"), pixel_target)?,
        );
        // SAFETY: the blobs' own bytes, alive through the calls.
        unsafe {
            let bytes = |b: &ID3DBlob| {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs))?;
            let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.GetBufferPointer(),
                BytecodeLength: b.GetBufferSize(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            let pso = device.CreateGraphicsPipelineState(&desc)?;
            Ok(Composer {
                wide,
                root,
                pso,
                views: Vec::new(),
                edges: std::sync::OnceLock::new(),
                step: device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            })
        }
    }

    /// The completion fence protects each slot's descriptors from in-flight presents.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        host: &Host,
        slot: usize,
        list: &ID3D12GraphicsCommandList,
        base: (&ID3D12Resource, DXGI_FORMAT, Placement),
        overlay: Option<(&ID3D12Resource, DXGI_FORMAT, Placement)>,
        markers: Option<&ID3D12Resource>,
        hud_layout: HudLayout,
        back: &ID3D12Resource,
        ((left, top), (width, height)): ((u32, u32), (u32, u32)),
    ) -> windows::core::Result<()> {
        let mut constants = [0u32; CONSTANTS as usize];
        let planes = [
            Some(base),
            overlay,
            markers.map(|r| (r, DXGI_FORMAT_R8G8B8A8_UNORM, Placement::WHOLE)),
        ];
        if self.wide {
            for (i, plane) in planes[..2].iter().enumerate() {
                let Some((resource, _, placement)) = plane else {
                    continue;
                };
                // SAFETY: a live resource.
                let desc = unsafe { resource.GetDesc() };
                for (k, v) in placement
                    .uv(desc.Width, desc.Height)
                    .into_iter()
                    .enumerate()
                {
                    constants[i * 8 + k] = v.to_bits();
                }
            }
            constants[16] = u32::from(overlay.is_some()) | (u32::from(markers.is_some()) << 1);
        }
        let plane_count = if self.wide { 3 } else { 2 };
        while self.views.len() <= slot {
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: if self.wide { VIEWS } else { 2 },
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })?
            };
            if self.wide {
                edge_views(&host.device, &heap, self.step, None);
            }
            self.views.push(Slot {
                views: heap,
                splits: std::sync::OnceLock::new(),
            });
        }
        let slot = &self.views[slot];
        let views = &slot.views;
        let edges = if self.wide && hud_layout.uses_split() && overlay.is_some() {
            let pipeline = self.edges.get_or_init(|| edge_pipeline(&host.device, &self.root)
                .inspect_err(|error| tracing::warn!(%error, "could not prepare screen-edge HUD placement")).ok());
            let splits = slot.splits.get_or_init(|| {
                let buffer = edge_buffer(&host.device)
                    .inspect_err(
                        |error| tracing::warn!(%error, "could not allocate the HUD split buffer"),
                    )
                    .ok()?;
                edge_views(&host.device, views, self.step, Some(&buffer));
                Some(buffer)
            });
            pipeline.as_ref().zip(splits.as_ref())
        } else {
            None
        };
        // SAFETY: an open list; the views are made in slots no frame in flight
        // reads; live textures.
        unsafe {
            let (cpu, gpu) = (
                views.GetCPUDescriptorHandleForHeapStart(),
                views.GetGPUDescriptorHandleForHeapStart(),
            );
            for (i, plane) in planes[..plane_count].iter().enumerate() {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + (i * self.step as usize),
                };
                // Inactive layers bind null so all slots in the table are valid.
                let (resource, format) =
                    plane.map_or((None, DXGI_FORMAT_R8G8B8A8_UNORM), |(r, f, _)| (Some(r), f));
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                host.device
                    .CreateShaderResourceView(resource, Some(&desc), at);
            }
            let rtv = host.rtv(Some(back), None);
            list.SetDescriptorHeaps(&[Some(views.clone())]);
            if let Some((pipeline, splits)) = edges {
                if let HudLayout::FromEdges([left, right]) = hud_layout {
                    constants[12] = left.to_bits();
                    constants[14] = right.to_bits();
                    constants[16] |= 8;
                } else {
                    constants[16] |= 4;
                }
                list.SetComputeRootSignature(&self.root);
                list.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, gpu);
                list.SetPipelineState(pipeline);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[crate::host::transition(
                    splits,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
            }
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            if self.wide {
                list.SetGraphicsRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
            }
            list.SetGraphicsRootDescriptorTable(u32::from(self.wide), gpu);
            list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: left as f32,
                TopLeftY: top as f32,
                Width: width as f32,
                Height: height as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: left as i32,
                top: top as i32,
                right: (left + width) as i32,
                bottom: (top + height) as i32,
            }]);
            list.DrawInstanced(3, 1, 0, 0);
            if let Some((_, splits)) = edges {
                list.ResourceBarrier(&[crate::host::transition(
                    splits,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
        }
        Ok(())
    }
}

/// Select a legal float-sampled view of a display plane, preserving a typed
/// resource's format. Typeless resources use the corresponding display type.
pub(crate) fn view(d: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.DepthOrArraySize != 1
        || d.SampleDesc.Count != 1
        || d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    match d.Format.0 {
        9 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        23 => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        27 => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        90 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        10 | 11 | 13 | 24 | 26 | 28 | 29 | 31 | 67 | 87 | 91 => Some(d.Format),
        _ => None,
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;

    fn texture(host: &Host, width: u64, height: u32) -> ID3D12Resource {
        let mut resource = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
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
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut resource,
                )
                .unwrap()
        };
        resource.unwrap()
    }

    #[test]
    fn centers_edge_hud_without_moving_the_middle_on_gpu() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping display-plane readback: no D3D12 device");
            return;
        };
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut compositor = Composer::for_device(&host.device, format, true).unwrap();
        let base = texture(host, 16, 8);
        let overlay = texture(host, 16, 8);
        let output = texture(host, 16, 8);
        let list = host.new_list().unwrap();
        let cmds = &list.list;
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        // SAFETY: all resources and their views remain live through readback.
        unsafe {
            cmds.ClearRenderTargetView(host.rtv(Some(&base), None), &[0., 0., 0., 1.], None);
            let overlay_rtv = host.rtv(Some(&overlay), None);
            cmds.ClearRenderTargetView(overlay_rtv, &[0.; 4], None);
            for (x, color) in [
                (0, [1., 0., 0., 1.]),
                (7, [0., 0., 1., 1.]),
                (15, [0., 1., 0., 1.]),
            ] {
                let rect = windows::Win32::Foundation::RECT {
                    left: x,
                    right: x + 1,
                    top: 0,
                    bottom: 1,
                };
                cmds.ClearRenderTargetView(overlay_rtv, &color, Some(&[rect]));
            }
            cmds.ResourceBarrier(&[
                crate::host::transition(&base, target, read),
                crate::host::transition(
                    &overlay,
                    target,
                    read | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
            ]);
            compositor
                .record(
                    host,
                    0,
                    cmds,
                    (&base, format, Placement::WHOLE),
                    Some((&overlay, format, Placement::WHOLE)),
                    None,
                    HudLayout::FromEdges([0.25, 0.75]),
                    &output,
                    ((0, 0), (16, 8)),
                )
                .unwrap();
            cmds.ResourceBarrier(&[crate::host::transition(
                &output,
                target,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (buffer, footprint) =
                crate::capture::read_back(&host.device, cmds, &output).unwrap();
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut mapped)).unwrap();
            let row =
                std::slice::from_raw_parts(mapped.cast::<u8>().add(footprint.Offset as usize), 64)
                    .to_vec();
            buffer.Unmap(0, None);
            for (x, expected) in [
                (0, [0, 0, 0, 255]),
                (4, [255, 0, 0, 255]),
                (7, [0, 0, 255, 255]),
                (11, [0, 255, 0, 255]),
                (15, [0, 0, 0, 255]),
            ] {
                assert_eq!(&row[x * 4..x * 4 + 4], &expected, "pixel {x} in {row:?}");
            }
        }
    }

    #[test]
    fn composes_scaled_premultiplied_plane_on_gpu() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipping display-plane readback: no D3D12 device");
            return;
        };
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut compositor = Composer::new(host, format).unwrap();
        let list = host.new_list().unwrap();
        // A half-red base at one resolution. The overlay at output resolution
        // contains transparent, half-opaque green and fully opaque blue pixels.
        let base = texture(host, 1, 1);
        let overlay = texture(host, 3, 1);
        let output = texture(host, 3, 1);
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let cmds = &list.list;
        unsafe {
            cmds.ClearRenderTargetView(host.rtv(Some(&base), None), &[0.5, 0.0, 0.0, 1.0], None);
            let overlay_rtv = host.rtv(Some(&overlay), None);
            let colors = [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.5],
                [0.0, 0.0, 1.0, 1.0],
            ];
            for (i, color) in colors.iter().enumerate() {
                let rect = windows::Win32::Foundation::RECT {
                    left: i as i32,
                    right: i as i32 + 1,
                    top: 0,
                    bottom: 1,
                };
                cmds.ClearRenderTargetView(overlay_rtv, color, Some(&[rect]));
            }
            cmds.ResourceBarrier(&[
                crate::host::transition(&base, target, read),
                crate::host::transition(&overlay, target, read),
            ]);
            compositor
                .record(
                    host,
                    0,
                    cmds,
                    (&base, format, Placement::WHOLE),
                    Some((&overlay, format, Placement::WHOLE)),
                    None,
                    HudLayout::Whole,
                    &output,
                    ((0, 0), (3, 1)),
                )
                .unwrap();
            cmds.ResourceBarrier(&[crate::host::transition(
                &output,
                target,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (buffer, footprint) =
                crate::capture::read_back(&host.device, cmds, &output).unwrap();
            list.close();
            host.execute(&[&list]);
            host.device.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut mapped)).unwrap();
            let start = mapped.cast::<u8>().add(footprint.Offset as usize);
            let pixels: [u8; 12] = std::slice::from_raw_parts(start, 12).try_into().unwrap();
            buffer.Unmap(0, None);
            for (actual, expected) in pixels
                .iter()
                .zip([128, 0, 0, 255, 64, 128, 0, 255, 0, 0, 255, 255])
            {
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "unexpected composite {pixels:?}"
                );
            }
            eprintln!("D3D12 display-plane readback RGBA: {pixels:?}");
        }
    }
}

#[cfg(test)]
mod placement_tests {
    use super::{FrameUi, HudLayout, HudState, Placement};

    #[test]
    fn placements_are_texture_coordinates_and_screen_fractions() {
        assert!(Placement::WHOLE.is_whole(1920, 1080));
        // A source rectangle that is the whole texture is whole too.
        let all = Placement {
            source: Some([0, 0, 1920, 1080]),
            dest: Some([0.0, 0.0, 1.0, 1.0]),
        };
        assert!(all.is_whole(1920, 1080));
        // A dynamic resolution's 1280x720 of a 1920x1080 texture.
        let part = Placement {
            source: Some([0, 0, 1280, 720]),
            dest: None,
        };
        assert!(!part.is_whole(1920, 1080));
        let uv = part.uv(1920, 1080);
        assert!(
            (uv[2] - 2.0 / 3.0).abs() < 1e-6 && (uv[3] - 2.0 / 3.0).abs() < 1e-6,
            "{uv:?}"
        );
        assert_eq!(&uv[4..], &[0.0, 0.0, 1.0, 1.0]);
        let placed = Placement {
            source: None,
            dest: Some([0.25, 0.0, 0.75, 1.0]),
        };
        assert_eq!(placed.uv(8, 8), [0.0, 0.0, 1.0, 1.0, 0.25, 0.0, 0.75, 1.0]);
    }

    #[test]
    fn startup_overlays_use_the_entire_16_by_9_picture_on_ultrawide() {
        for (width, output_width) in [(5160, 3440), (7680, 5120)] {
            let source = [0, 0, width, 2160];
            let layer = Placement {
                source: Some(source),
                dest: None,
            }
            .center_startup_ui((output_width, 1440));
            let [left, top, right, bottom] = layer.dest.unwrap();
            assert_eq!(layer.source, Some(source));
            assert!(((right - left) * output_width as f32 - 2560.0).abs() < 0.001);
            assert_eq!((top, bottom), (0.0, 1.0));
        }
    }

    #[test]
    fn startup_and_reload_keep_the_loading_movies_own_viewport() {
        for startup in [false, true] {
            let loading = FrameUi::classify(false, true, startup, || unreachable!());
            assert_eq!(loading, FrameUi::Loading);
            assert!(!loading.centers_wide_overlay());
        }
        assert!(FrameUi::classify(false, false, true, || unreachable!()).centers_wide_overlay());
        assert!(FrameUi::classify(true, true, false, || unreachable!()).centers_wide_overlay());
    }

    #[test]
    fn a_queued_present_uses_the_captured_gameplay_state() {
        let output = (5120, 1440);
        let hud = std::cell::Cell::new(HudState::OtherMenu);
        let menu = FrameUi::classify(false, false, false, || hud.get());
        hud.set(HudState::Gameplay);
        let gameplay = FrameUi::classify(false, false, false, || hud.get());
        hud.set(HudState::Pause);
        let pause = FrameUi::classify(false, false, false, || hud.get());
        assert!(!HudLayout::for_present(false, true, menu, false, output).uses_split());
        assert!(matches!(
            HudLayout::for_present(false, true, gameplay, false, output),
            HudLayout::FromEdges(_)
        ));
        assert!(matches!(
            HudLayout::for_present(false, true, pause, false, output),
            HudLayout::FromEdges(_)
        ));
        assert!(!HudLayout::for_present(false, true, pause, true, output).uses_split());
        assert!(!HudLayout::for_present(true, false, pause, true, output).uses_split());
    }

    #[test]
    fn legacy_ui_preserves_its_aspect_on_wide_outputs() {
        let ui = Placement {
            source: Some([0, 0, 3840, 2160]),
            dest: Some([0.0, 0.0, 1.0, 1.0]),
        };
        let canvas = (3840, 2160);
        for (output, band) in [
            ((5120, 1440), [0.25, 0.0, 0.75, 1.0]),
            ((3840, 1080), [0.25, 0.0, 0.75, 1.0]),
            ((3440, 1440), [440.0 / 3440.0, 0.0, 3000.0 / 3440.0, 1.0]),
        ] {
            let placed = ui.center_legacy_ui(canvas, output);
            assert_eq!(placed.dest, Some(band));
            assert_eq!(placed.source, ui.source);
        }
        assert_eq!(ui.center_legacy_ui(canvas, (2560, 1440)), ui);
        assert_eq!(
            Placement::WHOLE.center_legacy_ui((5120, 1440), (5120, 1440)),
            Placement::WHOLE
        );
        let positioned = Placement {
            dest: Some([0.25, 0.0, 0.75, 1.0]),
            ..ui
        };
        assert_eq!(
            positioned.center_legacy_ui(canvas, (5120, 1440)),
            positioned
        );
    }
}

/// No card needed: the compiler alone.
#[cfg(test)]
mod source_tests {
    use super::*;

    /// The pixel program compiles with the NaN-safe clamp and without it, sharpened or not, and the two clamps
    /// are different code (the bit test is not folded away).
    #[test]
    fn the_composer_compiles_with_and_without_the_nan_clamp() {
        let bytes = |source: &str| {
            let blob = compile_source(source, s!("ps"), s!("ps_5_1"))
                .expect("the composer's pixel program compiles");
            // SAFETY: the blob's own bytes, copied while it lives.
            unsafe {
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                )
                .to_vec()
            }
        };
        for sharpen in [0.0, 0.6] {
            let (with, without) = (
                bytes(&source(STOCK_SOURCE, sharpen, true)),
                bytes(&source(STOCK_SOURCE, sharpen, false)),
            );
            assert_ne!(
                with, without,
                "the clamp changed nothing at sharpen {sharpen}"
            );
        }
        compile_source(&source(STOCK_SOURCE, 0.6, true), s!("vs"), s!("vs_5_1"))
            .expect("the vertex program compiles");
        assert!(
            source(STOCK_SOURCE, 0.25, true)
                .starts_with("#define SHARPEN 0.250\n#define CLEAN 1\n")
        );
        assert!(source(STOCK_SOURCE, 0.0, false).contains("#define CLEAN 0\n"));
    }
}
