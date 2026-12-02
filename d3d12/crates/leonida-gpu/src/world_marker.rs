//! Sends depth-occluded world indicators to a layer with display coordinates.

use std::sync::{
    Mutex,
    atomic::{AtomicU32, Ordering},
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
use windows::core::{GUID, IUnknown, Interface};

use crate::host::{Host, HostList};
use crate::pipeline::host::HostPipeline;

const LAYER: GUID = GUID::from_u128(0x9dc9c22f_565d_462f_ae00_604bb7bc8078);
const LEGACY_CANVAS: (i32, i32) = (3840, 2160);
static SCALE: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static CANVAS_WIDTH: AtomicU32 = AtomicU32::new(LEGACY_CANVAS.0 as u32);

// Scaleform DepthStencilOccluded pixel shaders in the Series X retail archive.
const OCCLUDED: &[&str] = &[
    "02a551986643d643",
    "0325cbdca3616333",
    "0a1799fb7d5da783",
    "0c1ed8d60b672368",
    "1579833b3d76cfb1",
    "22a3172d91443114",
    "28d4900c27d2de27",
    "2d9141a07a8f723a",
    "31d22c188183d6ca",
    "330b995018b05057",
    "39c15d2acf2d7bf1",
    "3ae2b1fe4945806d",
    "3e6dbba2c681838e",
    "4dd579164f78d9cb",
    "50b8012397f92085",
    "50f8b89c712e6aaa",
    "5280f1691027080a",
    "574c51af38ebc30f",
    "5df75167fc24daee",
    "5e5baa656e633353",
    "60f856f099347bf4",
    "637a823c9b9d7491",
    "675560db98e61347",
    "6e74c21c8f9156b8",
    "70de2bb0a5f7c443",
    "76d50eb2f6799aca",
    "7e5e4dd7cf82c937",
    "823fbfe25f32d01b",
    "8c708b3de86ea044",
    "91cbe89832eb575b",
    "97cb076e6ab60f6b",
    "9ac8c3ec84112320",
    "9b41ddf32d55a240",
    "9b889b7e5c40f0d3",
    "9d1d08c117ad0330",
    "a38a40eda87f3473",
    "ab3256599c8c7b7a",
    "ae0edc50abb259a9",
    "aee9e38b668df166",
    "b6d73bedf7bf7f0c",
    "bcb46c80dba24918",
    "bf7d126b2e0ae095",
    "c1f20fa939968895",
    "c4332f96c61df29d",
    "c45bafda4202205a",
    "c82fca24156f21bb",
    "c944dea8b658e62f",
    "c9f676d7c03fdba0",
    "ce80143ca1b0fea3",
    "d0e20608fa65e943",
    "d490f7b83d98034f",
    "d536eebf10f8404a",
    "d8b5a069aeb6f34a",
    "d93768376f4eefaf",
    "defe36ec41cc5f3b",
    "dfcb7f2adc8c76b6",
    "e2dd1c1d58b90f97",
    "e41a34f8d487806a",
    "eefbfdb9a7a38da0",
    "f5a8464359fd0297",
    "fbe513516e50cbe5",
    "fde6e72388b080ba",
    "fe0c1af484195ea0",
    "ff8feae806a74299",
];

/// Sets the display size that the retail title renders for.
pub fn set_world_marker_output((width, height): (u32, u32), layout: (u32, u32)) {
    let scale = if width > 0 && height > 0 {
        (16.0 * height as f32 / (9.0 * width as f32)).min(1.0)
    } else {
        1.0
    };
    SCALE.store(scale.to_bits(), Ordering::Relaxed);
    if layout.1 == LEGACY_CANVAS.1 as u32 && (3840..=7680).contains(&layout.0) {
        CANVAS_WIDTH.store(layout.0, Ordering::Relaxed);
    }
}

pub(crate) fn canvas_size() -> (i32, i32) {
    (CANVAS_WIDTH.load(Ordering::Relaxed) as i32, LEGACY_CANVAS.1)
}

pub(crate) fn enabled() -> bool {
    scale() < 1.0 && crate::compose::center_series_x_ui()
}

fn scale() -> f32 {
    f32::from_bits(SCALE.load(Ordering::Relaxed))
}

pub(crate) fn draws_marker(pipeline: &HostPipeline) -> bool {
    pipeline
        .stages
        .iter()
        .any(|stage| OCCLUDED.binary_search(&stage.shader.hash.as_str()).is_ok())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptBatch {
    Marker,
    Glyphs,
    Shape,
}

impl PromptBatch {
    pub(crate) fn binding(pipeline: &HostPipeline) -> Option<(Self, u64, u32)> {
        let mut vertex = "";
        let mut pixel = "";
        for stage in &pipeline.stages {
            let hash = stage.shader.hash.as_str();
            match hash {
                "223f27deecba7ecc" | "d166c341988178de" | "571fe570756bc393" => vertex = hash,
                "91cbe89832eb575b" | "e370f602fa0db9b2" | "02c6cf86ca283ce1" => pixel = hash,
                _ => {}
            }
        }
        match (vertex, pixel) {
            ("223f27deecba7ecc", "91cbe89832eb575b") => Some((Self::Marker, 96, 96)),
            ("d166c341988178de", "e370f602fa0db9b2") => Some((Self::Glyphs, 0, 1536)),
            ("571fe570756bc393", "02c6cf86ca283ce1") => Some((Self::Shape, 0, 64)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ProjectedPrompt {
    Marker([f32; 2]),
    Caption { marker_x: f32, button: [f32; 2] },
}

impl ProjectedPrompt {
    pub(crate) fn advance(
        previous: Option<Self>,
        batch: PromptBatch,
        origin: [f32; 2],
        canvas: (i32, i32),
    ) -> Option<(Self, Option<f32>)> {
        if !origin.iter().all(|value| value.is_finite()) {
            return None;
        }
        if batch == PromptBatch::Marker {
            return Some((Self::Marker(origin), None));
        }
        let half_width = canvas.0 as f32 / 2.0;
        let half_height = canvas.1 as f32 / 2.0;
        let (marker_x, button) = match previous? {
            Self::Marker(marker) if batch == PromptBatch::Glyphs => {
                // The 2D button starts at a fixed canvas offset from the coloured world sprite.
                let dx = (marker[0] - origin[0]) * half_width;
                let dy = (origin[1] - marker[1]) * half_height;
                if (dx - 76.17).abs() > 0.25 || (dy - 1.12).abs() > 0.25 {
                    return None;
                }
                (marker[0], origin)
            }
            // The glyphs and inline shapes share a baseline with the button.
            Self::Caption { marker_x, button }
                if origin[0] >= button[0]
                    && ((origin[1] - button[1]) * half_height).abs() <= 1.0 =>
            {
                (marker_x, button)
            }
            _ => return None,
        };
        Some((Self::Caption { marker_x, button }, Some(marker_x)))
    }
}

pub(crate) fn anchor_constant<'a>(
    mut shaders: impl Iterator<Item = &'a str> + Clone,
) -> Option<(u64, u32, Option<(u64, bool)>)> {
    let pixel = shaders.clone().find(|hash| {
        matches!(
            *hash,
            "1579833b3d76cfb1" | "ab3256599c8c7b7a" | "91cbe89832eb575b"
        )
    });
    // VBatchVertexCxformEAlpha stores the same x transform in its first 64-byte entry.
    shaders.find_map(|hash| match hash {
        "223f27deecba7ecc" => Some((
            24 * 4,
            96,
            (pixel == Some("91cbe89832eb575b")).then_some((32 * 4, false)),
        )),
        "67e814f3c3be6dac" => Some((8 * 4, 96, None)),
        "ea212fca1f658aef" if pixel == Some("1579833b3d76cfb1") => {
            Some((16 * 4, 1536, Some((24 * 4, true))))
        }
        "e2974aa5215d4a7f" if pixel == Some("ab3256599c8c7b7a") => {
            Some((16 * 4, 64, Some((24 * 4, true))))
        }
        _ => None,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct LabelAnchor {
    depth: [u8; 32],
    pub(crate) x: f32,
}

impl LabelAnchor {
    pub(crate) fn for_batch(previous: Option<Self>, depth: [u8; 32], x: f32) -> Self {
        Self::matching(previous, &depth).unwrap_or(Self { depth, x })
    }

    pub(crate) fn matching(previous: Option<Self>, depth: &[u8; 32]) -> Option<Self> {
        // Depth, fade and scene stamp identify consecutive batches of the same label.
        previous.filter(|label| label.depth[..12] == depth[..12])
    }
}

pub(crate) fn fit_sprite(
    viewport: D3D12_VIEWPORT,
    anchor: f32,
    canvas_width: i32,
) -> Option<D3D12_VIEWPORT> {
    fit_sprite_for_display(viewport, anchor, canvas_width, scale())
}

fn fit_sprite_for_display(
    viewport: D3D12_VIEWPORT,
    anchor: f32,
    canvas_width: i32,
    display_scale: f32,
) -> Option<D3D12_VIEWPORT> {
    let canvas_scale = canvas_width as f32 / LEGACY_CANVAS.0 as f32;
    fit_at(viewport, anchor, (display_scale * canvas_scale).min(1.0))
}

pub(crate) fn fit_startup_prompt(
    viewport: D3D12_VIEWPORT,
    origin: [f32; 2],
) -> Option<D3D12_VIEWPORT> {
    // The title's button groups are anchored near the bottom-right in clip space.
    if viewport.Width <= LEGACY_CANVAS.0 as f32
        || !(0.5..=1.0).contains(&origin[0])
        || !(-1.0..=-0.75).contains(&origin[1])
    {
        return None;
    }
    fit_at(viewport, 1.0, viewport.Width / LEGACY_CANVAS.0 as f32)
}

fn fit_at(viewport: D3D12_VIEWPORT, anchor: f32, scale: f32) -> Option<D3D12_VIEWPORT> {
    let width = viewport.Width * scale;
    let x = (anchor + 1.0) * 0.5;
    let left = viewport.TopLeftX + x * (viewport.Width - width);
    // D3D12 viewport bounds still apply to sprites anchored outside the picture.
    (left >= D3D12_VIEWPORT_BOUNDS_MIN as f32 && left + width <= D3D12_VIEWPORT_BOUNDS_MAX as f32)
        .then_some(D3D12_VIEWPORT {
            TopLeftX: left,
            Width: width,
            ..viewport
        })
}

fn canvas(desc: &D3D12_RESOURCE_DESC) -> bool {
    let (width, height) = canvas_size();
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && (desc.Width, desc.Height) == (width as u64, height as u32)
        && desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM
        && desc.MipLevels == 1
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
}

pub(crate) fn layer(overlay: &ID3D12Resource) -> Option<ID3D12Resource> {
    let mut pointer = std::ptr::null_mut::<std::ffi::c_void>();
    let mut size = size_of_val(&pointer) as u32;
    // SAFETY: this key holds an AddRef'd IUnknown and the buffer has pointer size.
    unsafe {
        overlay
            .GetPrivateData(
                &LAYER,
                &mut size,
                Some(std::ptr::from_mut(&mut pointer).cast()),
            )
            .ok()?;
        (!pointer.is_null())
            .then(|| IUnknown::from_raw(pointer))?
            .cast()
            .ok()
    }
}

pub(crate) fn target(
    host: &Host,
    list: &HostList,
    overlay: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: an open command list and a live render target.
    unsafe {
        let mut desc = overlay.GetDesc();
        if !canvas(&desc) {
            return None;
        }
        if let Some(layer) = layer(overlay) {
            return Some(layer);
        }
        static CREATE: Mutex<()> = Mutex::new(());
        let _create = CREATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(layer) = layer(overlay) {
            return Some(layer);
        }
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let mut markers: Option<ID3D12Resource> = None;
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
                &mut markers,
            )
            .inspect_err(
                |error| tracing::warn!(%error, "could not allocate the world marker layer"),
            )
            .ok()?;
        let markers = markers?;
        overlay.SetPrivateDataInterface(&LAYER, &markers).ok()?;
        list.keep(&markers);
        list.list
            .ClearRenderTargetView(host.rtv(Some(&markers), None), &[0.0; 4], None);
        tracing::info!("drawing depth-occluded world indicators at display coordinates");
        Some(markers)
    }
}

pub(crate) fn clear(
    host: &Host,
    list: &HostList,
    overlay: &ID3D12Resource,
    rects: Option<&[windows::Win32::Foundation::RECT]>,
) {
    // SAFETY: an open command list and a live render target.
    unsafe {
        if enabled()
            && canvas(&overlay.GetDesc())
            && let Some(markers) = layer(overlay)
        {
            list.keep(&markers);
            list.list
                .ClearRenderTargetView(host.rtv(Some(&markers), None), &[0.0; 4], rects);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_prompt_keeps_its_width_and_right_inset_after_composition() {
        let right_inset = 80.0;
        let glyph_width = 36.0;
        for width in [5160.0, 7680.0] {
            let viewport = D3D12_VIEWPORT {
                Width: width,
                Height: 2160.0,
                ..Default::default()
            };
            let right = 1.0 - 2.0 * right_inset / width;
            let left = right - 2.0 * glyph_width / width;
            let fitted = fit_startup_prompt(viewport, [left, -0.9]).unwrap();
            let composed_x =
                |clip| (fitted.TopLeftX + (clip + 1.0) * 0.5 * fitted.Width) * 3840.0 / width;
            assert!((3840.0_f32 - composed_x(right) - right_inset).abs() < 0.002);
            assert!((composed_x(right) - composed_x(left) - glyph_width).abs() < 0.002);
            assert_eq!(fitted.Height, viewport.Height);
            assert!(fit_startup_prompt(viewport, [0.0, 0.0]).is_none());
        }
        let native = D3D12_VIEWPORT {
            Width: 3840.0,
            Height: 2160.0,
            ..Default::default()
        };
        assert!(fit_startup_prompt(native, [0.8, -0.9]).is_none());
    }

    #[test]
    fn fit_sprite_preserves_width_on_a_proportional_canvas() {
        for (output_width, output_height, canvas_width) in [
            (3440.0, 1440.0, 5160),
            (3840.0, 1080.0, 7680),
            (5120.0, 1440.0, 7680),
        ] {
            let viewport = D3D12_VIEWPORT {
                Width: canvas_width as f32,
                Height: 2160.0,
                MaxDepth: 1.0,
                ..Default::default()
            };
            let display_scale = 16.0 * output_height / (9.0 * output_width);
            for anchor in [-0.8, 0.8] {
                let fitted =
                    fit_sprite_for_display(viewport, anchor, canvas_width, display_scale).unwrap();
                let fraction = (anchor + 1.0) * 0.5;
                let anchor_x = fitted.TopLeftX + fraction * fitted.Width;
                assert!((fitted.Width - viewport.Width).abs() < 0.001);
                assert!((anchor_x - fraction * viewport.Width).abs() < 0.001);
                assert_eq!(fitted.Height, viewport.Height);
            }
        }
    }

    #[test]
    fn narrow_a_sprite_around_its_own_anchor() {
        let original = D3D12_VIEWPORT {
            Width: 3840.0,
            Height: 2160.0,
            MaxDepth: 1.0,
            ..Default::default()
        };
        let pixel =
            |viewport: D3D12_VIEWPORT, x| viewport.TopLeftX + (x + 1.0) * 0.5 * viewport.Width;
        for x in [-0.875, 0.0, 0.625, 0.875] {
            let fit = fit_at(original, x, 0.5).unwrap();
            assert_eq!(fit.Width, 1920.0);
            assert_eq!(fit.Height, original.Height);
            assert_eq!(pixel(fit, x), pixel(original, x));
            assert_eq!(pixel(fit, x + 0.125) - pixel(fit, x), 120.0);
        }
    }

    #[test]
    fn a_flat_world_caption_keeps_its_button_and_glyphs_with_the_marker() {
        let viewport = D3D12_VIEWPORT {
            Width: 3840.0,
            Height: 2160.0,
            ..Default::default()
        };
        let canvas_x =
            |viewport: D3D12_VIEWPORT, x| viewport.TopLeftX + (x + 1.0) * 0.5 * viewport.Width;
        for x in [-0.65, 0.0, 0.65] {
            let marker = [x, 0.2];
            let (pending, unmodified) =
                ProjectedPrompt::advance(None, PromptBatch::Marker, marker, LEGACY_CANVAS).unwrap();
            assert_eq!(unmodified, None);
            let button = [x - 76.17 / 1920.0, marker[1] + 1.12 / 1080.0];
            let (caption, anchor) =
                ProjectedPrompt::advance(Some(pending), PromptBatch::Glyphs, button, LEGACY_CANVAS)
                    .unwrap();
            let text = [button[0] + 0.08, button[1] - 0.0004];
            let (_, text_anchor) =
                ProjectedPrompt::advance(Some(caption), PromptBatch::Shape, text, LEGACY_CANVAS)
                    .unwrap();
            let fitted = fit_at(viewport, anchor.unwrap(), 0.5).unwrap();
            let fitted_text = fit_at(viewport, text_anchor.unwrap(), 0.5).unwrap();
            let centred = D3D12_VIEWPORT {
                TopLeftX: 960.0,
                Width: 1920.0,
                ..viewport
            };
            assert!(
                (canvas_x(fitted, button[0]) - canvas_x(viewport, x) + 76.17 * 0.5).abs() < 0.001
            );
            assert!(
                (canvas_x(fitted_text, text[0]) - canvas_x(fitted, button[0]) - 76.8).abs() < 0.001
            );
            assert!(
                (canvas_x(fitted, button[0]) - canvas_x(centred, button[0]) - 960.0 * x).abs()
                    < 0.001
            );
            assert!(
                ProjectedPrompt::advance(
                    Some(caption),
                    PromptBatch::Glyphs,
                    [0.88, 0.92],
                    LEGACY_CANVAS
                )
                .is_none()
            );
            assert!(
                ProjectedPrompt::advance(
                    Some(pending),
                    PromptBatch::Glyphs,
                    [x, marker[1]],
                    LEGACY_CANVAS
                )
                .is_none()
            );
            assert!(
                ProjectedPrompt::advance(None, PromptBatch::Glyphs, button, LEGACY_CANVAS)
                    .is_none()
            );
        }
    }

    #[test]
    fn a_batched_world_prompt_uses_the_vertex_transform_table() {
        assert_eq!(
            anchor_constant(["ea212fca1f658aef", "1579833b3d76cfb1"].into_iter()),
            Some((64, 1536, Some((96, true)))),
        );
        assert_eq!(
            anchor_constant(["ea212fca1f658aef", "e370f602fa0db9b2"].into_iter()),
            None
        );
    }

    #[test]
    fn overlapping_outline_and_text_use_the_same_label_anchor() {
        assert_eq!(
            anchor_constant(["e2974aa5215d4a7f", "ab3256599c8c7b7a"].into_iter()),
            Some((64, 64, Some((96, true)))),
        );
        let depth = [0x36; 32];
        let cap = LabelAnchor::for_batch(None, depth, -0.37);
        let outline = LabelAnchor::for_batch(Some(cap), depth, -0.29);
        let mut text_depth = depth;
        text_depth[12..].fill(0x52);
        let text = LabelAnchor::for_batch(Some(outline), text_depth, -0.32);
        assert_eq!([cap.x, outline.x, text.x], [-0.37; 3]);
        let next = LabelAnchor::for_batch(Some(text), [0x73; 32], 0.45);
        assert_eq!(next.x, 0.45);
    }

    #[test]
    fn label_icons_share_the_caption_anchor_and_standalone_icons_do_not() {
        assert_eq!(
            anchor_constant(["223f27deecba7ecc", "91cbe89832eb575b"].into_iter()),
            Some((96, 96, Some((128, false)))),
        );
        let depth = [0x36; 32];
        let cap = LabelAnchor::for_batch(None, depth, -0.37);
        assert_eq!(
            LabelAnchor::matching(Some(cap), &depth).map(|a| a.x),
            Some(-0.37)
        );
        assert!(LabelAnchor::matching(Some(cap), &[0x11; 32]).is_none());
        assert!(LabelAnchor::matching(None, &depth).is_none());
    }
}
