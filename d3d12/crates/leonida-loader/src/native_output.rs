use anyhow::{Context, Result, ensure};

use crate::PreparedImage;

pub const NATIVE_OUTPUT_RETAIL_HASH: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The shared video-settings copy used at startup and for later settings changes.
const SETTINGS_COPY: usize = 0x01d7_0b98;
const STOCK_SETTINGS_COPY: &str =
    "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";
const SETTINGS_COPY_LEN: usize = 11;
/// Free padding within the image executable section.
const SETTINGS_CAVE: usize = 0x055f_f285;
const SETTINGS_CAVE_LEN: usize = 59;

/// Writes separate layout and output sizes into each video settings copy.
fn settings_cave_bytes(
    output: (u32, u32),
    layout: (u32, u32),
    stock_copy: &[u8; SETTINGS_COPY_LEN],
) -> Result<Vec<u8>> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&stock_copy[..8]);
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]);
    cave.extend_from_slice(&[0x48, 0xb8]);
    cave.extend_from_slice(&pair(layout.0, layout.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]);
    cave.extend_from_slice(&[0x48, 0xb8]);
    cave.extend_from_slice(&pair(output.0, output.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]);
    cave.extend_from_slice(&stock_copy[8..]);
    let back = SETTINGS_COPY as i64 + SETTINGS_COPY_LEN as i64
        - (SETTINGS_CAVE as i64 + cave.len() as i64 + 5);
    cave.push(0xe9);
    cave.extend_from_slice(&i32::try_from(back)?.to_le_bytes());
    ensure!(
        cave.len() <= SETTINGS_CAVE_LEN,
        "settings cave code too long"
    );
    Ok(cave)
}

/// `jmp cave` and NOPs over the copy's last store.
fn settings_copy_bytes() -> Result<[u8; SETTINGS_COPY_LEN]> {
    let mut site = [0x90; SETTINGS_COPY_LEN];
    site[0] = 0xe9;
    let to = SETTINGS_CAVE as i64 - (SETTINGS_COPY as i64 + 5);
    site[1..5].copy_from_slice(&i32::try_from(to)?.to_le_bytes());
    Ok(site)
}

/// Prepares the display before mapping so its whole patch is validated first.
pub fn prepare_native_output(
    image: &mut PreparedImage,
    output: (u32, u32),
    wide_hud: bool,
) -> Result<Option<(u32, u32)>> {
    ensure!(
        image.original_hash.to_hex().as_str() == NATIVE_OUTPUT_RETAIL_HASH,
        "native ultrawide requires the Series X 1.0.2.1 retail executable"
    );
    let (width, height) = output;
    ensure!(
        matches!(output, (3440, 1440) | (3840, 1080) | (5120, 1440)),
        "unknown native ultrawide output {width}x{height}"
    );
    let layout = wide_hud.then(|| ((width * 2160 + height / 2) / height, 2160));
    let mut patches = super::hooks::output_patches(width, height);
    if let Some(layout) = layout {
        super::hooks::use_legacy_ui(&mut patches, output, layout);
        let copy: [u8; SETTINGS_COPY_LEN] =
            field(image, SETTINGS_COPY, SETTINGS_COPY_LEN)?.try_into()?;
        ensure!(
            blake3::hash(&copy).to_hex().as_str() == STOCK_SETTINGS_COPY,
            "unexpected video-settings copy"
        );
        let mut cave = vec![0xcc; SETTINGS_CAVE_LEN];
        let code = settings_cave_bytes(output, layout, &copy)?;
        cave[..code.len()].copy_from_slice(&code);
        patches.extend([
            super::hooks::OwnedPatch {
                what: "wide UI layout",
                rva: SETTINGS_CAVE,
                expect: vec![0xcc; SETTINGS_CAVE_LEN],
                new: cave,
            },
            super::hooks::OwnedPatch {
                what: "video-settings copy",
                rva: SETTINGS_COPY,
                expect: copy.to_vec(),
                new: settings_copy_bytes()?.to_vec(),
            },
        ]);
    }
    let mut writes = Vec::with_capacity(patches.len());
    for patch in patches {
        let at = offset(image, patch.rva)?;
        ensure!(
            image.bytes.get(at..at + patch.expect.len()) == Some(patch.expect.as_slice()),
            "unexpected bytes for {}",
            patch.what
        );
        writes.push((at, patch.new));
    }
    for (at, bytes) in writes {
        image.bytes[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    image.native_output_patched = true;
    Ok(layout)
}

fn offset(image: &PreparedImage, rva: usize) -> Result<usize> {
    image
        .info
        .rva_to_file_offset(rva as u32)
        .map(|at| at as usize)
        .context("native display field missing")
}

fn field(image: &PreparedImage, rva: usize, len: usize) -> Result<&[u8]> {
    let at = offset(image, rva)?;
    image
        .bytes
        .get(at..at + len)
        .context("incomplete native display field")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_output_patches_each_retail_profile() {
        let Some(dir) = std::env::var_os("LEONIDA_GAME_DIR") else {
            return;
        };
        let bytes =
            std::fs::read(std::path::Path::new(&dir).join("game_scarlett_master.exe")).unwrap();
        for (output, layout) in [
            ((3440, 1440), (5160, 2160)),
            ((3840, 1080), (7680, 2160)),
            ((5120, 1440), (7680, 2160)),
        ] {
            for wide_hud in [false, true] {
                let mut image = crate::prepare(&bytes).unwrap();
                let expected_layout = wide_hud.then_some(layout);
                assert_eq!(
                    prepare_native_output(&mut image, output, wide_hud).unwrap(),
                    expected_layout
                );
                let mode = crate::hooks::output_patches(output.0, output.1).remove(0);
                assert_eq!(field(&image, mode.rva, mode.new.len()).unwrap(), mode.new);
                assert_eq!(
                    field(&image, SETTINGS_COPY, 1).unwrap()[0] == 0xe9,
                    wide_hud
                );
                assert!(prepare_native_output(&mut image, output, wide_hud).is_err());
            }
        }
    }
}
