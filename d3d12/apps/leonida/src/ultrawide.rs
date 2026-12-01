use anyhow::{Context, Result, bail};
use leonida_gpu::aspect::{self, NATIVE_ASPECT_ENV, NativeAspect};
use leonida_loader::PreparedImage;

use crate::heap_budget;

pub(super) struct Profile {
    output: (u32, u32),
    scene: (u32, u32),
    wide_hud: bool,
}

impl Profile {
    pub(super) fn requested() -> Result<Option<Self>> {
        let output = if let Some(value) = std::env::var_os("LEONIDA_NATIVE_ULTRAWIDE") {
            let value = value
                .to_str()
                .context("LEONIDA_NATIVE_ULTRAWIDE must name an output preset")?;
            parse_output(value)?
        } else if let Some(value) = std::env::var_os(NATIVE_ASPECT_ENV) {
            output_for(value.to_str().context("invalid Series X aspect ratio")?)?
        } else {
            None
        };
        let Some(output) = output else {
            return Ok(None);
        };
        Ok(Some(Self {
            output,
            scene: maximum_scene(output, leonida_loader::render_scale_cap()),
            wide_hud: aspect::hud_position() != "off",
        }))
    }

    pub(super) fn configure_shaders(&self) {
        if self.scene.0 > 4096 {
            leonida_shader::emit::enable_wide_shadow_tiles();
        }
    }

    pub(super) fn prepare(
        &self,
        image: &mut PreparedImage,
        execute: bool,
    ) -> Result<Option<(u32, u32)>> {
        let layout = leonida_loader::prepare_native_output(image, self.output, self.wide_hud)?;
        let budgets = heap_budget::Budgets::requested(heap_budget::ultrawide_preset(
            self.output,
            self.scene,
        ))?;
        if execute && let Some(available) = heap_budget::available_commit() {
            budgets.check_available_commit(available)?;
        }
        if let Some(bytes) = budgets.rt_bytes {
            heap_budget::prepare_rt_heap(image, bytes)?;
        }
        if let Some(units) = budgets.scene_units {
            heap_budget::prepare_scene_pool(image, units)?;
        }
        Ok(layout)
    }

    pub(super) fn output(&self) -> (u32, u32) {
        self.output
    }
}

pub(super) fn output_for(value: &str) -> Result<Option<(u32, u32)>> {
    let aspect = NativeAspect::parse(value)
        .with_context(|| format!("{NATIVE_ASPECT_ENV} wants auto, 16:9, 21:9, or 32:9"))?;
    Ok(aspect.output())
}

fn parse_output(value: &str) -> Result<Option<(u32, u32)>> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "0" => Ok(None),
        "3440x1440" => Ok(Some((3440, 1440))),
        "3840x1080" => Ok(Some((3840, 1080))),
        "5120x1440" => Ok(Some((5120, 1440))),
        _ => bail!("LEONIDA_NATIVE_ULTRAWIDE wants off, 3440x1440, 3840x1080, or 5120x1440"),
    }
}

fn maximum_scene((width, height): (u32, u32), scale: f32) -> (u32, u32) {
    let scaled = |size| (size as f32 * scale).ceil() as u32;
    (scaled(width), scaled(height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_ultrawide_only_accepts_supported_series_x_presets() {
        assert_eq!(parse_output("off").unwrap(), None);
        assert_eq!(parse_output("3440x1440").unwrap(), Some((3440, 1440)));
        assert_eq!(parse_output("3840X1080").unwrap(), Some((3840, 1080)));
        assert_eq!(parse_output("5120x1440").unwrap(), Some((5120, 1440)));
        assert!(parse_output("7680x2160").is_err());
    }

    #[test]
    fn native_ultrawide_memory_and_shadows_follow_the_maximum_scene() {
        let output = (5120, 1440);
        let native = maximum_scene(output, 1.0);
        let quality = maximum_scene(output, 2.0 / 3.0);
        assert_eq!(native, output);
        assert_eq!(quality, (3414, 960));
        assert!(native.0 > 4096);
        assert!(quality.0 <= 4096);
        assert!(heap_budget::ultrawide_preset(output, native).is_some());
        assert!(heap_budget::ultrawide_preset(output, quality).is_none());
    }
}
