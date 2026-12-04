//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
    /// Word 0, the flags.
    flags: u32,
}

/// What of the console's sampler words the host description follows
/// (`LEONIDA_CONSOLE_SAMPLER_WORDS=0` gives back the old description: the
/// address modes 6 to 8 fall back to `CLAMP` and the flag word is not read;
/// `LEONIDA_CONSOLE_SAMPLER_COMPARE_ALL=1` makes never and always comparison
/// samplers too, which stays off until a run shows these functions on
/// samplers that are compared against). Both off is the old description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Words {
    /// The address modes 6 to 8 and the LOD bias after the clamp (flag bit 4).
    follow: bool,
    /// A sampler whose function is never or always is a comparison sampler.
    compare_all: bool,
}

/// Flag bit 4: the LOD bias is added after the LOD is clamped to the
/// minimum and maximum, not before.
const BIAS_AFTER_CLAMP: u32 = 1 << 4;
/// Flag bits that change the image and have no host equivalent: texel
/// coordinates (0), the two coordinate truncations (1, 2) and no cube
/// wrapping at the edges (5). They are logged, once per value.
const UNMATCHED_FLAGS: u32 = 1 | 1 << 1 | 1 << 2 | 1 << 5;

impl Fields {
    /// `aniso_point_mip`: the host filters anisotropically with point mips
    /// ([`aniso_point_mip`]).
    fn host(&self, aniso_point_mip: bool, words: Words) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers (unless `compare_all`).
        const NEVER: u32 = 1;
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        const ALWAYS: u32 = 8;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare)
            || (words.compare_all && matches!(self.compare, NEVER | ALWAYS));
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            // Anisotropic with point mips where the host has it, as for
            // static samplers (`leonida_shader::emit::StaticSampler`);
            // else with linear mips, the nearest.
            0x54 | u32::from(self.mip == 2 || !aniso_point_mip)
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let min_lod = finite_lod(self.min_lod, 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if self.mip == 0 {
            min_lod
        } else {
            finite_lod(self.max_lod, min_lod).max(min_lod)
        };
        let bias = if self.bias.is_nan() {
            0.0
        } else {
            self.bias
                .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
        };
        // clamp(x, a, b) + c = clamp(x + c, a + c, b + c): the bias added
        // after the clamp is the host's bias with both bounds moved by it.
        let (min_lod, max_lod) = if words.follow && self.flags & BIAS_AFTER_CLAMP != 0 {
            (
                finite_lod(min_lod + bias, min_lod),
                finite_lod(max_lod + bias, max_lod),
            )
        } else {
            (min_lod, max_lod)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0], words.follow),
            AddressV: address_mode(self.address[1], words.follow),
            AddressW: address_mode(self.address[2], words.follow),
            MipLODBias: bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                D3D12_COMPARISON_FUNC(self.compare as i32)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border,
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }
}

/// Whether the host GPU filters anisotropically with point mips
/// (`D3D12_OPTIONS19`, optional): asked once. Older runtimes do not know
/// the query, which means no.
pub(crate) fn aniso_point_mip(device: &ID3D12Device) -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool()
    })
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
/// With `follow`, the modes only the console has take the nearest host
/// mode: 6 (half border) the border, 7 (mirror once, then border) and 8
/// (mirror once, then half border) mirror once. The host has no border
/// that starts half a texel out, nor one after a mirror: these are the
/// closest, not equal (the difference is the filtered edge texel).
fn address_mode(mode: u32, follow: bool) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        6 if follow => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        7 | 8 if follow => D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Says, once per value, what of a description the host does not follow:
/// the address modes 6 to 8 and the flag bits it cannot match.
fn report(words: &[u32; 27]) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static MODES: AtomicU32 = AtomicU32::new(0);
    static FLAGS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
    for (axis, &mode) in words[6..9].iter().enumerate() {
        if (6..=8).contains(&mode) && MODES.fetch_or(1 << mode, Ordering::Relaxed) & (1 << mode) == 0 {
            tracing::info!(mode, axis, "console sampler address mode with no host equivalent, nearest host mode used");
        }
    }
    let flags = words[0] & (UNMATCHED_FLAGS | BIAS_AFTER_CLAMP);
    if flags != 0 {
        let mut seen = FLAGS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !seen.contains(&flags) {
            seen.push(flags);
            tracing::info!(flags = format_args!("{flags:#x}"), "console sampler flags the host cannot match (bit 4 is emulated)");
        }
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
/// `aniso_point_mip`: as [`aniso_point_mip`] says.
pub(crate) fn console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let follow = crate::toggled!("LEONIDA_CONSOLE_SAMPLER_WORDS");
    let compare_all = crate::asked!("LEONIDA_CONSOLE_SAMPLER_COMPARE_ALL");
    if follow {
        report(words);
    }
    console_with(words, aniso_point_mip, Words { follow, compare_all })
}

fn console_with(words: &[u32; 27], aniso_point_mip: bool, quirks: Words) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        flags: words[0],
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host(aniso_point_mip, quirks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w, true).Filter.0, 0x85);
        assert_eq!(
            console(&w, true).ComparisonFunc,
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        );
        w[16] = 1;
        assert_eq!(console(&w, true).Filter.0, 0x5);
    }

    /// Anisotropic samplers keep their mip filter: point mips where the
    /// host has anisotropic point-mip filtering (as static samplers do),
    /// linear mips where it has not; comparison and min/max reduction
    /// stay.
    #[test]
    fn anisotropic_samplers_keep_point_mips_where_the_host_can() {
        let mut w = [0u32; 27];
        w[1] = 3; // anisotropic bilinear magnification
        w[2] = 3; // and minification
        w[13] = 8;
        for (mip, supported, filter) in [
            (1, true, 0x54),
            (1, false, 0x55),
            (2, true, 0x55),
            (2, false, 0x55),
            (0, true, 0x54),
        ] {
            w[3] = mip;
            let d = console(&w, supported);
            assert_eq!(
                d.Filter.0, filter,
                "mip filter {mip}, point-mip support {supported}"
            );
            assert_eq!(d.MaxAnisotropy, 8);
        }
        w[3] = 1;
        w[16] = 4; // less or equal: a comparison sampler
        assert_eq!(console(&w, true).Filter.0, 0xd4);
        assert_eq!(console(&w, false).Filter.0, 0xd5);
        w[16] = 0;
        w[5] = 2; // maximum reduction
        assert_eq!(console(&w, true).Filter.0, 0x1d4);
        assert_eq!(console(&w, false).Filter.0, 0x1d5);
        w[5] = 1; // minimum reduction
        assert_eq!(console(&w, true).Filter.0, 0x154);
        assert_eq!(console(&w, false).Filter.0, 0x155);
    }

    /// The host takes the anisotropic samplers it says it can filter: a
    /// point-mip one where it has the feature, made in a sampler heap of
    /// ours, leaves the device as it was. It says which it made (a run
    /// without a device says it was skipped).
    #[test]
    fn the_host_takes_its_anisotropic_samplers() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        let supported = aniso_point_mip(&host.device);
        let mut w = [0u32; 27];
        (w[1], w[2], w[3], w[13]) = (3, 3, 1, 16);
        let desc = console(&w, supported);
        assert_eq!(desc.Filter.0, if supported { 0x54 } else { 0x55 });
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: plain creation; the slot is the heap's first.
        unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&heap_desc).unwrap();
            host.device
                .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
            assert!(
                host.device.GetDeviceRemovedReason().is_ok(),
                "point-mip support {supported}"
            );
        }
        eprintln!("made an anisotropic sampler, filter {:#x}", desc.Filter.0);
    }

    #[test]
    fn mip_none_clamps_to_min_lod_and_inverted_lod_range_clamps() {
        let mut w = [0u32; 27];
        w[3] = 0; // mip none
        w[9] = 3.0f32.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (3.0, 3.0));

        w[9] = f32::NAN.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0));

        w[9] = f32::INFINITY.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX));

        w[3] = 2; // linear mips
        w[9] = 4.0f32.to_bits();
        w[10] = 1.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (4.0, 4.0));

        w[9] = f32::NAN.to_bits();
        w[10] = f32::INFINITY.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, D3D12_FLOAT32_MAX));

        w[9] = 2.5f32.to_bits();
        w[10] = f32::NAN.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (2.5, 2.5));

        w[9] = f32::NEG_INFINITY.to_bits();
        w[10] = f32::NEG_INFINITY.to_bits();
        let d = console(&w, true);
        assert_eq!(
            (d.MinLOD, d.MaxLOD),
            (-D3D12_FLOAT32_MAX, -D3D12_FLOAT32_MAX)
        );
    }

    #[test]
    fn bias_address_and_comparison_stay_in_host_bounds() {
        let mut w = [0u32; 27];
        w[6..9].copy_from_slice(&[0, 9, 3]);
        w[11] = 24.0f32.to_bits();
        w[16] = 99;
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = (-24.0f32).to_bits();
        w[5] = 1; // minimum reduction
        w[16] = 4; // less-or-equal, ignored when reduction != 1
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = f32::NAN.to_bits();
        w[5] = 0; // plain mode, reduction == 1 from compare == 4
        w[6..9].copy_from_slice(&[1, 4, 5]);
        w[16] = 4;
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, 0.0);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    }

    impl Words {
        const OFF: Self = Self { follow: false, compare_all: false };
    }
    const ON: Words = Words { follow: true, compare_all: false };
    const ALL: Words = Words { follow: true, compare_all: true };

    /// The three address modes only the console has take the nearest host
    /// mode; switched off they are `CLAMP` as before.
    #[test]
    fn console_only_address_modes_take_the_nearest_host_mode() {
        let mut w = [0u32; 27];
        w[6..9].copy_from_slice(&[6, 7, 8]);
        let d = console_with(&w, true, ON);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
        let d = console_with(&w, true, Words::OFF);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        // Values past 8 stay clamped, the shared 1..=5 stay as they were.
        w[6..9].copy_from_slice(&[9, 0, 5]);
        let d = console_with(&w, true, ON);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
    }

    /// Flag bit 4 adds the bias after the LOD clamp: the host's bias stays
    /// and both bounds move by it. The other bits change nothing here.
    #[test]
    fn flag_bit_four_moves_the_lod_bounds_by_the_bias() {
        let mut w = [0u32; 27];
        w[3] = 2; // linear mips
        w[9] = 1.0f32.to_bits();
        w[10] = 6.0f32.to_bits();
        w[11] = 0.5f32.to_bits();
        let plain = console_with(&w, true, ON);
        assert_eq!((plain.MinLOD, plain.MaxLOD, plain.MipLODBias), (1.0, 6.0, 0.5));
        w[0] = BIAS_AFTER_CLAMP;
        let d = console_with(&w, true, ON);
        assert_eq!((d.MinLOD, d.MaxLOD, d.MipLODBias), (1.5, 6.5, 0.5));
        // Off: the flag word is not read.
        let d = console_with(&w, true, Words::OFF);
        assert_eq!((d.MinLOD, d.MaxLOD), (1.0, 6.0));
        // Without a mip filter the one LOD moves too.
        w[3] = 0;
        let d = console_with(&w, true, ON);
        assert_eq!((d.MinLOD, d.MaxLOD), (1.5, 1.5));
        // A negative bias moves them down.
        w[3] = 2;
        w[11] = (-2.0f32).to_bits();
        let d = console_with(&w, true, ON);
        assert_eq!((d.MinLOD, d.MaxLOD, d.MipLODBias), (-1.0, 4.0, -2.0));
        // Bits the host cannot match leave the description as it is.
        w[0] = UNMATCHED_FLAGS | 1 << 3 | 1 << 8 | 1 << 9;
        let d = console_with(&w, true, ON);
        assert_eq!((d.MinLOD, d.MaxLOD), (1.0, 6.0));
        for bit in [0, 1, 2, 5] {
            w[0] = 1 << bit;
            assert_eq!(
                format!("{:?}", console_with(&w, true, ON)),
                format!("{:?}", console_with(&w, true, Words::OFF)),
                "bit {bit} is only logged"
            );
        }
    }

    /// Never (1) and always (8) make comparison samplers only when asked
    /// for; the tests in between always did.
    #[test]
    fn never_and_always_compare_only_when_asked_for() {
        let mut w = [0u32; 27];
        for (func, host) in [
            (1, D3D12_COMPARISON_FUNC_NEVER),
            (8, D3D12_COMPARISON_FUNC_ALWAYS),
        ] {
            w[16] = func;
            let plain = console_with(&w, true, ON);
            assert_eq!(plain.Filter.0, 0x0, "function {func} is a plain sampler");
            assert_eq!(plain.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
            let d = console_with(&w, true, ALL);
            assert_eq!(d.Filter.0, 0x80, "function {func}");
            assert_eq!(d.ComparisonFunc, host);
        }
        w[16] = 0;
        assert_eq!(console_with(&w, true, ALL).Filter.0, 0x0, "0 is no function");
        w[16] = 9;
        assert_eq!(console_with(&w, true, ALL).Filter.0, 0x0);
        w[16] = 4;
        assert_eq!(console_with(&w, true, ON).Filter.0, 0x80);
    }
}
