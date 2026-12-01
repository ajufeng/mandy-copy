//! 1-2 plane HDR10/SDR composer (`PresentComposer`), aspect-ratio scaling, linear-light
//! alpha blending, transfer-function selection, and headless offscreen readback helpers.


use ash::vk;

use crate::error::PresentError;

use crate::surface::{SurfaceColorSpace, SurfaceExtent};

/// Push-constant flag: nearest-neighbor sampling instead of bilinear filtering.
pub const COMPOSE_FLAG_POINT: u32 = 1 << 0;
/// Push-constant flag: input `VkImageView` has an `_SRGB` format (undo hardware decode).
pub const COMPOSE_FLAG_SRGB_VIEW: u32 = 1 << 1;
/// Push-constant flag: input plane carries HDR10 ST.2084 (PQ) Rec.2020 values.
pub const COMPOSE_FLAG_HDR10_INPUT: u32 = 1 << 2;
/// Push-constant flag: plane 1 alpha is straight (non-premultiplied).
pub const COMPOSE_FLAG_STRAIGHT_ALPHA: u32 = 1 << 3;
/// Push-constant flag: treat plane as fully opaque (`alpha = 1.0`).
pub const COMPOSE_FLAG_OPAQUE: u32 = 1 << 4;
/// Push-constant flag: input plane is already linear light (skip EOTF decode).
pub const COMPOSE_FLAG_LINEAR_INPUT: u32 = 1 << 5;
/// Push-constant flag: input SDR plane uses pure gamma 2.2 instead of piecewise sRGB.
pub const COMPOSE_FLAG_GAMMA22_INPUT: u32 = 1 << 6;
/// Bit 31 of [`ComposePushConstants::fps_overlay`] enabling the top-left GPU FPS counter HUD.
pub const FPS_OVERLAY_ENABLE_BIT: u32 = 1 << 31;

/// Packs an optional FPS value into [`ComposePushConstants::fps_overlay`]
/// (`0` when disabled; `FPS_OVERLAY_ENABLE_BIT | fps_tenths.clamp(0, 9999)` when enabled).
#[inline]
pub fn encode_fps_overlay(fps: Option<f32>) -> u32 {
    let Some(v) = fps else {
        return 0;
    };
    let tenths = if v.is_finite() && v > 0.0 {
        (v * 10.0).round().clamp(0.0, 9999.0) as u32
    } else {
        0
    };
    FPS_OVERLAY_ENABLE_BIT | tenths
}

/// Output transfer function applied by [`crate::PresentComposer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TransferFunction {
    /// Piecewise sRGB Rec.709 encoding (`VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`).
    #[default]
    SdrSrgb = 0,
    /// Pure power 2.2 SDR Rec.709 encoding.
    SdrGamma22 = 1,
    /// HDR10 ST.2084 (PQ) Rec.2020 encoding (`VK_COLOR_SPACE_HDR10_ST2084_EXT`).
    Hdr10St2084 = 2,
    /// Linear-light passthrough with no non-linear OETF encoding.
    LinearPassThrough = 3,
}

impl TransferFunction {
    /// Maps a [`SurfaceColorSpace`] to its matching [`TransferFunction`].
    #[inline]
    pub const fn from_surface_color_space(cs: SurfaceColorSpace) -> Self {
        match cs {
            SurfaceColorSpace::SdrSrgb => Self::SdrSrgb,
            SurfaceColorSpace::Hdr10St2084 => Self::Hdr10St2084,
            SurfaceColorSpace::ExtendedLinear => Self::LinearPassThrough,
        }
    }
}

/// How an input plane is scaled into the output target rectangle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ScalingMode {
    /// Stretch source rectangle to fill the entire output extent.
    Stretch,
    /// Preserve source aspect ratio inside output extent (letterbox / pillarbox with black bars).
    #[default]
    PreserveAspectFit,
    /// Preserve source aspect ratio filling the entire output extent (center crop).
    PreserveAspectFill,
    /// Explicit normalized destination rectangle `[left, top, right, bottom]` in `0.0..=1.0`.
    NormalizedRect([f32; 4]),
}

/// Integer texel sub-rectangle (`left`/`top` inclusive, `right`/`bottom` exclusive).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexelRect {
    /// Left texel coordinate (inclusive).
    pub left: u32,
    /// Top texel coordinate (inclusive).
    pub top: u32,
    /// Right texel coordinate (exclusive).
    pub right: u32,
    /// Bottom texel coordinate (exclusive).
    pub bottom: u32,
}

impl TexelRect {
    /// Constructs a full-image rectangle `[0, 0, width, height)`.
    #[inline]
    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            left: 0,
            top: 0,
            right: width,
            bottom: height,
        }
    }

    /// Returns rectangle width in texels.
    #[inline]
    pub const fn width(self) -> u32 {
        self.right.saturating_sub(self.left)
    }

    /// Returns rectangle height in texels.
    #[inline]
    pub const fn height(self) -> u32 {
        self.bottom.saturating_sub(self.top)
    }
}

/// Description of one input color plane for [`crate::PresentComposer`].
#[derive(Clone, Copy, Debug)]
pub struct PlaneDesc {
    /// Underlying Vulkan image handle (used for layout transitions if needed).
    pub image: vk::Image,
    /// 2D color `VkImageView` bound to the compose shader.
    pub view: vk::ImageView,
    /// Image pixel format.
    pub format: vk::Format,
    /// Full image dimensions in texels.
    pub extent: SurfaceExtent,
    /// Current Vulkan image layout on entry to `record_compose`.
    pub layout: vk::ImageLayout,
    /// Optional source sub-rectangle (defaults to full `extent`).
    pub source_rect: Option<TexelRect>,
    /// Output placement / aspect-ratio scaling mode.
    pub scaling: ScalingMode,
    /// Use nearest-neighbor filtering instead of bilinear filtering.
    pub point_filter: bool,
    /// Input encoding of this plane (`SdrSrgb`, `Hdr10St2084`, `LinearPassThrough`, etc.).
    pub input_transfer: TransferFunction,
    /// For plane 1: `true` for straight alpha, `false` for premultiplied alpha.
    pub straight_alpha: bool,
}

/// Complete 1-2 plane composition parameters.
#[derive(Clone, Copy, Debug)]
pub struct ComposeParams {
    /// Primary plane (e.g. 1080p game backbuffer).
    pub plane0: PlaneDesc,
    /// Optional overlay plane (e.g. 4K UI/HUD overlay alpha-blended over plane 0).
    pub plane1: Option<PlaneDesc>,
    /// Output transfer function matching the target swapchain/display color space.
    pub output_transfer: TransferFunction,
    /// SDR reference white in nits (default `203.0`, ITU-R BT.2408).
    pub sdr_white_nits: f32,
    /// HDR10 content peak luminance in nits for HDR->SDR shoulder tone mapping (default `1000.0`).
    pub hdr_peak_nits: f32,
    /// Optional live FPS value rendered as a crisp top-left in-frame GPU overlay (`None` = disabled).
    pub fps_overlay: Option<f32>,
}

impl ComposeParams {
    /// Convenience constructor for a single-plane compose pass.
    pub fn single_plane(plane0: PlaneDesc, output_transfer: TransferFunction) -> Self {
        Self {
            plane0,
            plane1: None,
            output_transfer,
            sdr_white_nits: 203.0,
            hdr_peak_nits: 1000.0,
            fps_overlay: None,
        }
    }

    /// Convenience constructor for a 2-plane (game + UI overlay) compose pass.
    pub fn two_plane(
        plane0: PlaneDesc,
        plane1: PlaneDesc,
        output_transfer: TransferFunction,
    ) -> Self {
        Self {
            plane0,
            plane1: Some(plane1),
            output_transfer,
            sdr_white_nits: 203.0,
            hdr_peak_nits: 1000.0,
            fps_overlay: None,
        }
    }

    /// Enables or disables the top-left in-frame GPU FPS overlay with `fps` (`None` disables).
    #[inline]
    pub const fn with_fps_overlay(mut self, fps: Option<f32>) -> Self {
        self.fps_overlay = fps;
        self
    }

    /// Applies the `_SRGB` swapchain double-gamma guard ([`effective_output_transfer`]) so a
    /// downstream hardware `vkCmdBlitImage` into an `_SRGB` swapchain image performs the single
    /// linear-to-sRGB encode cleanly.
    #[inline]
    pub const fn with_target_format(mut self, target_format: vk::Format) -> Self {
        self.output_transfer = effective_output_transfer(self.output_transfer, target_format);
        self
    }
}

/// 112-byte push constant block matching `compose_spv.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ComposePushConstants {
    /// Plane 0 destination rectangle in output pixels `[left, top, right, bottom]`.
    pub dest0: [f32; 4],
    /// Plane 1 destination rectangle in output pixels `[left, top, right, bottom]`.
    pub dest1: [f32; 4],
    /// Plane 0 source rectangle in texels `[left, top, right, bottom]`.
    pub src0: [f32; 4],
    /// Plane 1 source rectangle in texels `[left, top, right, bottom]`.
    pub src1: [f32; 4],
    /// Plane 0 bitflags (`COMPOSE_FLAG_*`).
    pub flags0: u32,
    /// Plane 1 bitflags (`COMPOSE_FLAG_*`).
    pub flags1: u32,
    /// Active plane count (`1` or `2`).
    pub plane_count: u32,
    /// Output [`TransferFunction`] discriminant (`0..=3`).
    pub output_transfer: u32,
    /// Reference SDR white level in nits.
    pub sdr_white_nits: f32,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Non-zero when SDR inputs use pure 2.2 gamma instead of piecewise sRGB.
    pub sdr_input_gamma22: u32,
    /// HDR10 peak luminance in nits.
    pub hdr_peak_nits: f32,
    /// Packed top-left GPU FPS overlay word (`0` = disabled, bit 31 = enabled, bits 0..30 = tenths).
    pub fps_overlay: u32,
    /// Alignment padding.
    pub pad: [u32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<ComposePushConstants>() == 112);
};

/// Computes the pixel-space destination rectangle `[left, top, right, bottom]` for a plane
/// given its source dimensions, [`ScalingMode`], and output target dimensions.
pub fn compute_dest_rect(
    src_w: u32,
    src_h: u32,
    dst_extent: SurfaceExtent,
    scaling: ScalingMode,
) -> Result<[f32; 4], PresentError> {
    if src_w == 0 || src_h == 0 || dst_extent.is_minimized() {
        return Err(PresentError::InvalidArgument(
            "source and destination extents must be non-zero".into(),
        ));
    }
    let dw = dst_extent.width as f32;
    let dh = dst_extent.height as f32;
    match scaling {
        ScalingMode::Stretch => Ok([0.0, 0.0, dw, dh]),
        ScalingMode::PreserveAspectFit => {
            let src_aspect = src_w as f32 / src_h as f32;
            let dst_aspect = dw / dh;
            if (src_aspect - dst_aspect).abs() < 1e-5 {
                Ok([0.0, 0.0, dw, dh])
            } else if src_aspect > dst_aspect {
                // Letterbox top & bottom.
                let scaled_h = dw / src_aspect;
                let y0 = 0.5 * (dh - scaled_h);
                Ok([0.0, y0, dw, y0 + scaled_h])
            } else {
                // Pillarbox left & right.
                let scaled_w = dh * src_aspect;
                let x0 = 0.5 * (dw - scaled_w);
                Ok([x0, 0.0, x0 + scaled_w, dh])
            }
        }
        ScalingMode::PreserveAspectFill => {
            let src_aspect = src_w as f32 / src_h as f32;
            let dst_aspect = dw / dh;
            if src_aspect > dst_aspect {
                let scaled_w = dh * src_aspect;
                let x0 = 0.5 * (dw - scaled_w);
                Ok([x0, 0.0, x0 + scaled_w, dh])
            } else {
                let scaled_h = dw / src_aspect;
                let y0 = 0.5 * (dh - scaled_h);
                Ok([0.0, y0, dw, y0 + scaled_h])
            }
        }
        ScalingMode::NormalizedRect(r) => {
            if !(r[0] >= 0.0 && r[0] < r[2] && r[2] <= 1.0 && r[1] >= 0.0 && r[1] < r[3] && r[3] <= 1.0)
            {
                return Err(PresentError::InvalidArgument(format!(
                    "normalized destination rect out of range: {r:?}"
                )));
            }
            Ok([r[0] * dw, r[1] * dh, r[2] * dw, r[3] * dh])
        }
    }
}

/// Returns `true` if `format` is an sRGB Vulkan color format decoded by hardware texture fetches.
#[inline]
pub const fn is_srgb_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8_SRGB
            | vk::Format::R8G8_SRGB
            | vk::Format::R8G8B8_SRGB
            | vk::Format::B8G8R8_SRGB
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
    )
}

/// Resolves the effective [`TransferFunction`] that [`crate::PresentComposer`] should write into
/// its linear `RGBA16F` compose target before `vkCmdBlitImage` copies to `target_format`.
///
/// When a WSI swapchain (or headless target) uses an `_SRGB` format (such as `B8G8R8A8_SRGB` or
/// `R8G8B8A8_SRGB`), hardware `vkCmdBlitImage` automatically applies the linear-to-sRGB OETF.
/// Switching SDR software encoding to [`TransferFunction::LinearPassThrough`] prevents double-gamma
/// distortion while leaving `_UNORM` and HDR10 ST.2084 targets unchanged.
#[inline]
pub const fn effective_output_transfer(
    requested: TransferFunction,
    target_format: vk::Format,
) -> TransferFunction {
    if is_srgb_format(target_format)
        && matches!(
            requested,
            TransferFunction::SdrSrgb | TransferFunction::SdrGamma22
        )
    {
        TransferFunction::LinearPassThrough
    } else {
        requested
    }
}

/// CPU reference piecewise sRGB encode (for Layer 1 & GPU readback verification).
pub fn srgb_encode_f32(lin: f32) -> f32 {
    let c = lin.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// CPU reference piecewise sRGB decode (for Layer 1 & GPU readback verification).
pub fn srgb_decode_f32(enc: f32) -> f32 {
    let e = enc.max(0.0);
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// CPU reference ST.2084 PQ encode (`nits -> [0, 1]`).
pub fn nits_to_pq_f32(nits: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.843_75;
    const C1: f32 = 0.835_937_5;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.687_5;
    let y = (nits / 10_000.0).clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * y) / (1.0 + C3 * y)).powf(M2)
}

/// Builds validated [`ComposePushConstants`] for `params` targeting `dst_extent`.
pub fn build_compose_push_constants(
    params: &ComposeParams,
    dst_extent: SurfaceExtent,
) -> Result<ComposePushConstants, PresentError> {
    if !params.sdr_white_nits.is_finite() || params.sdr_white_nits <= 0.0 {
        return Err(PresentError::InvalidArgument(
            "sdr_white_nits must be finite and > 0".into(),
        ));
    }
    if !params.hdr_peak_nits.is_finite() || params.hdr_peak_nits <= 0.0 {
        return Err(PresentError::InvalidArgument(
            "hdr_peak_nits must be finite and > 0".into(),
        ));
    }

    let validate_plane = |plane: &PlaneDesc, opaque: bool| -> Result<([f32; 4], [f32; 4], u32), PresentError> {
        if plane.view == vk::ImageView::null() || plane.extent.is_minimized() {
            return Err(PresentError::InvalidArgument(
                "plane view must be non-null and extent non-zero".into(),
            ));
        }
        let rect = plane
            .source_rect
            .unwrap_or_else(|| TexelRect::full(plane.extent.width, plane.extent.height));
        if rect.left >= rect.right
            || rect.top >= rect.bottom
            || rect.right > plane.extent.width
            || rect.bottom > plane.extent.height
        {
            return Err(PresentError::InvalidArgument(format!(
                "source rect {rect:?} out of bounds for {:?}",
                plane.extent
            )));
        }
        let dest = compute_dest_rect(rect.width(), rect.height(), dst_extent, plane.scaling)?;
        let src = [
            rect.left as f32,
            rect.top as f32,
            rect.right as f32,
            rect.bottom as f32,
        ];
        let mut flags = 0u32;
        if plane.point_filter {
            flags |= COMPOSE_FLAG_POINT;
        }
        if is_srgb_format(plane.format) {
            flags |= COMPOSE_FLAG_SRGB_VIEW;
        }
        match plane.input_transfer {
            TransferFunction::Hdr10St2084 => flags |= COMPOSE_FLAG_HDR10_INPUT,
            TransferFunction::LinearPassThrough => flags |= COMPOSE_FLAG_LINEAR_INPUT,
            TransferFunction::SdrGamma22 => flags |= COMPOSE_FLAG_GAMMA22_INPUT,
            TransferFunction::SdrSrgb => {}
        }
        if plane.straight_alpha {
            flags |= COMPOSE_FLAG_STRAIGHT_ALPHA;
        }
        if opaque {
            flags |= COMPOSE_FLAG_OPAQUE;
        }
        Ok((dest, src, flags))
    };

    let (dest0, src0, flags0) = validate_plane(&params.plane0, true)?;
    let (dest1, src1, flags1, plane_count) = match params.plane1 {
        Some(ref p1) => {
            let (d, s, f) = validate_plane(p1, false)?;
            (d, s, f, 2u32)
        }
        None => ([0.0; 4], [0.0; 4], 0u32, 1u32),
    };
    let sdr_input_gamma22 = 0u32;

    Ok(ComposePushConstants {
        dest0,
        dest1,
        src0,
        src1,
        flags0,
        flags1,
        plane_count,
        output_transfer: params.output_transfer as u32,
        sdr_white_nits: params.sdr_white_nits,
        width: dst_extent.width,
        height: dst_extent.height,
        sdr_input_gamma22,
        hdr_peak_nits: params.hdr_peak_nits,
        fps_overlay: encode_fps_overlay(params.fps_overlay),
        pad: [0; 2],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn aspect_fit_letterboxes_and_pillarboxes_accurately() {
        // 16:9 content inside 4:3 target -> letterbox top/bottom.
        let r = compute_dest_rect(1920, 1080, SurfaceExtent::new(1600, 1200), ScalingMode::PreserveAspectFit)
            .expect("letterbox");
        assert!((r[0] - 0.0).abs() < 1e-3);
        assert!((r[2] - 1600.0).abs() < 1e-3);
        assert!((r[1] - 150.0).abs() < 1e-3);
        assert!((r[3] - 1050.0).abs() < 1e-3);

        // 4:3 content inside 16:9 target -> pillarbox left/right.
        let p = compute_dest_rect(800, 600, SurfaceExtent::new(1920, 1080), ScalingMode::PreserveAspectFit)
            .expect("pillarbox");
        assert!((p[0] - 240.0).abs() < 1e-3);
        assert!((p[2] - 1680.0).abs() < 1e-3);
        assert!((p[1] - 0.0).abs() < 1e-3);
        assert!((p[3] - 1080.0).abs() < 1e-3);
    }

    #[test]
    fn srgb_and_pq_reference_curves_roundtrip() {
        for &v in &[0.0f32, 0.002, 0.18, 0.5, 1.0] {
            let enc = srgb_encode_f32(v);
            let dec = srgb_decode_f32(enc);
            assert!((dec - v).abs() < 1e-4, "sRGB roundtrip failed for {v}");
        }
        // 203 nits reference white is ~0.5807 in ST.2084 PQ.
        let pq_203 = nits_to_pq_f32(203.0);
        assert!((pq_203 - 0.5807).abs() < 0.002, "pq(203 nits)={pq_203}");
        assert!((nits_to_pq_f32(10_000.0) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn per_plane_gamma22_flag_does_not_bleed_across_planes() {
        let dummy_view = vk::ImageView::from_raw(1);
        let plane0 = PlaneDesc {
            image: vk::Image::null(),
            view: dummy_view,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: SurfaceExtent::new(64, 64),
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            source_rect: None,
            scaling: ScalingMode::Stretch,
            point_filter: true,
            input_transfer: TransferFunction::SdrSrgb,
            straight_alpha: false,
        };
        let mut plane1 = plane0;
        plane1.input_transfer = TransferFunction::SdrGamma22;
        let params = ComposeParams::two_plane(plane0, plane1, TransferFunction::SdrSrgb);
        let pc = build_compose_push_constants(&params, SurfaceExtent::new(64, 64)).unwrap();
        assert_eq!(pc.flags0 & COMPOSE_FLAG_GAMMA22_INPUT, 0);
        assert_ne!(pc.flags1 & COMPOSE_FLAG_GAMMA22_INPUT, 0);
    }

    #[test]
    fn encode_fps_overlay_packs_tenths_clamps_and_handles_disabled_or_non_finite() {
        assert_eq!(encode_fps_overlay(None), 0);
        assert_eq!(encode_fps_overlay(Some(0.0)), FPS_OVERLAY_ENABLE_BIT);
        assert_eq!(encode_fps_overlay(Some(60.0)), FPS_OVERLAY_ENABLE_BIT | 600);
        assert_eq!(
            encode_fps_overlay(Some(59.96)),
            FPS_OVERLAY_ENABLE_BIT | 600
        );
        assert_eq!(
            encode_fps_overlay(Some(1234.5)),
            FPS_OVERLAY_ENABLE_BIT | 9999
        );
        assert_eq!(encode_fps_overlay(Some(-5.0)), FPS_OVERLAY_ENABLE_BIT);
        assert_eq!(encode_fps_overlay(Some(f32::NAN)), FPS_OVERLAY_ENABLE_BIT);
        assert_eq!(
            encode_fps_overlay(Some(f32::INFINITY)),
            FPS_OVERLAY_ENABLE_BIT
        );
    }
}
