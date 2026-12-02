//! Runtime vehicle catalogue loader for the F4 `Spawn vehicle` pages.
//!
//! Keeps the repository clean-room (no game model names or tables in source):
//! 1. If the player supplies a tab-separated vehicle list at
//!    `%LOCALAPPDATA%\Leonida\vehicles.tsv` (or `LEONIDA_VEHICLES_FILE`),
//!    Leonida loads it and builds categorized `Model` / `Spawn` submenus.
//! 2. Otherwise, if the game directory was provided via [`set_game_dir`],
//!    Leonida reads unencrypted zlib XML streams (`CVehiclePerformanceMaps` and
//!    `CVehicleDistantLightData`) from `<game_dir>\common.rpf` at startup — no
//!    decryption, no keys, and zero game names in the repository — and buckets
//!    the discovered model names alphabetically so the spawner works out of the
//!    box for every player.
//! 3. When neither is available, `groups()` is empty and the `Spawn vehicle`
//!    page still offers the generic spawns.
//!
//! Supported TSV formats (blank lines, `#` comments, and header rows skipped):
//! - `group\tcategory\tdisplay_name\tmodel_name`
//! - `model_name\tdisplay_name` (placed under `Custom` -> `Vehicles`)
//! - `model_name` (placed under `Custom` -> `Vehicles`)

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use crate::model::Id;

/// One kind of vehicle: a page with a model choice and a spawn action.
pub struct Category {
    /// The item that opens its page.
    pub page: Id,
    /// The page's title.
    pub label: &'static str,
    /// The model choice's item.
    pub choice: Id,
    /// The spawn action's item.
    pub spawn: Id,
    /// What the choice shows, in the order of `models`.
    pub names: &'static [&'static str],
    /// The model names (their `model_key` spawns them).
    pub models: &'static [&'static str],
}

/// A page of categories.
pub struct Group {
    /// The item that opens its page.
    pub page: Id,
    pub label: &'static str,
    pub help: &'static str,
    pub categories: &'static [Category],
}

/// Parsed, owned representation before one-time interning (also used by unit tests).
#[derive(Debug, PartialEq, Eq)]
pub struct ParsedCategory {
    pub label: String,
    pub names: Vec<String>,
    pub models: Vec<String>,
}

/// Parsed group of categories.
#[derive(Debug, PartialEq, Eq)]
pub struct ParsedGroup {
    pub label: String,
    pub categories: Vec<ParsedCategory>,
}

/// Default path for the user-supplied vehicle list outside the repository.
pub fn default_list_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("LEONIDA_VEHICLES_FILE")
        && !path.is_empty()
    {
        return Some(PathBuf::from(path));
    }
    std::env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("Leonida").join("vehicles.tsv"))
}

/// Parses a user-supplied TSV vehicle list into ordered groups and categories.
pub fn parse_tsv(text: &str) -> Vec<ParsedGroup> {
    let mut groups: Vec<ParsedGroup> = Vec::new();
    let mut seen_models: HashSet<String> = HashSet::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').map(str::trim).collect();
        let (group_label, cat_label, display_name, model_name) = match cols.as_slice() {
            [g, c, d, m, ..] if !g.is_empty() && !c.is_empty() && !m.is_empty() => {
                if g.eq_ignore_ascii_case("group") && m.eq_ignore_ascii_case("model_name") {
                    continue;
                }
                (*g, *c, if d.is_empty() { *m } else { *d }, *m)
            }
            [m, d] if !m.is_empty() => {
                if m.eq_ignore_ascii_case("model") || m.eq_ignore_ascii_case("model_name") {
                    continue;
                }
                ("Custom", "Vehicles", if d.is_empty() { *m } else { *d }, *m)
            }
            [m] if !m.is_empty() => {
                if m.eq_ignore_ascii_case("model") || m.eq_ignore_ascii_case("model_name") {
                    continue;
                }
                ("Custom", "Vehicles", *m, *m)
            }
            _ => continue,
        };

        let key = model_name.to_ascii_lowercase();
        if !seen_models.insert(key) {
            continue;
        }

        let group = if let Some(existing) = groups.iter_mut().find(|g| g.label == group_label) {
            existing
        } else {
            groups.push(ParsedGroup {
                label: group_label.to_owned(),
                categories: Vec::new(),
            });
            groups.last_mut().unwrap()
        };

        let cat = if let Some(existing) = group.categories.iter_mut().find(|c| c.label == cat_label) {
            existing
        } else {
            group.categories.push(ParsedCategory {
                label: cat_label.to_owned(),
                names: Vec::new(),
                models: Vec::new(),
            });
            group.categories.last_mut().unwrap()
        };

        cat.names.push(display_name.to_owned());
        cat.models.push(model_name.to_owned());
    }

    groups
}

fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn intern_groups(parsed: Vec<ParsedGroup>, help: &'static str) -> &'static [Group] {
    let mut out_groups = Vec::with_capacity(parsed.len());
    let mut cat_idx = 0usize;
    for (g_idx, pg) in parsed.into_iter().enumerate() {
        let mut out_cats = Vec::with_capacity(pg.categories.len());
        for pc in pg.categories {
            let names: Vec<&'static str> = pc.names.into_iter().map(leak_str).collect();
            let models: Vec<&'static str> = pc.models.into_iter().map(leak_str).collect();
            out_cats.push(Category {
                page: leak_str(format!("go.vehicles.c.{cat_idx}")),
                label: leak_str(pc.label),
                choice: leak_str(format!("spawn.c.{cat_idx}")),
                spawn: leak_str(format!("spawn.v.{cat_idx}")),
                names: Box::leak(names.into_boxed_slice()),
                models: Box::leak(models.into_boxed_slice()),
            });
            cat_idx += 1;
        }
        out_groups.push(Group {
            page: leak_str(format!("go.vehicles.g.{g_idx}")),
            label: leak_str(pg.label),
            help,
            categories: Box::leak(out_cats.into_boxed_slice()),
        });
    }
    Box::leak(out_groups.into_boxed_slice())
}

static GAME_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Records the player's local game directory (containing `common.rpf`) before the menu is built.
pub fn set_game_dir(dir: PathBuf) {
    let _ = GAME_DIR.set(dir);
}

fn inflate_one_stream(input: &[u8], out: &mut Vec<u8>) -> Option<usize> {
    const MAX_OUT: usize = 256 * 1024;
    out.clear();
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    loop {
        if out_pos == out.len() {
            if out.len() >= MAX_OUT {
                return None;
            }
            out.resize((out.len() + 65536).min(MAX_OUT), 0);
        }
        let status = state
            .decompress(
                &input[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return (next_in > 0 && next_out > 0).then_some(next_in);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
        }
    }
}

fn extract_attr_values(xml: &str, prefix: &str, suffix: char, out: &mut Vec<String>) {
    let mut rest = xml;
    while let Some(pos) = rest.find(prefix) {
        rest = &rest[pos + prefix.len()..];
        let Some(end) = rest.find(suffix) else { break };
        let val = rest[..end].trim();
        if !val.is_empty() && val.len() <= 64 && val.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            out.push(val.to_ascii_lowercase());
        }
        rest = &rest[end + 1..];
    }
}

fn bucket_label(model: &str) -> &'static str {
    match model.bytes().next().map(|b| b.to_ascii_uppercase()) {
        Some(b'A'..=b'D') | Some(b'0'..=b'9') => "0-9 / A-D",
        Some(b'E'..=b'H') => "E-H",
        Some(b'I'..=b'M') => "I-M",
        Some(b'N'..=b'R') => "N-R",
        _ => "S-Z",
    }
}

/// Carves unencrypted zlib XML streams (`CVehiclePerformanceMaps` and `CVehicleDistantLightData`)
/// from a `common.rpf` buffer and groups discovered vehicle model names alphabetically.
pub fn scan_common_rpf(bytes: &[u8]) -> Vec<ParsedGroup> {
    const MAX_XML_BYTES: usize = 16 * 1024 * 1024;
    const PERF_START: &[u8] = b"<CVehiclePerformanceMaps>";
    const PERF_END: &[u8] = b"</CVehiclePerformanceMaps>";
    const DIST_START: &[u8] = b"<CVehicleDistantLightData>";
    const DIST_END: &[u8] = b"</CVehicleDistantLightData>";

    let mut perf_xml = Vec::new();
    let mut dist_xml = Vec::new();
    let mut in_perf = false;
    let mut in_dist = false;
    let mut chunk = Vec::with_capacity(65536);

    let mut i = 0usize;
    while i + 2 < bytes.len() {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if b0 == 0x78
            && matches!(b1, 0x01 | 0x5E | 0x9C | 0xDA)
            && ((u16::from(b0) << 8) | u16::from(b1)).is_multiple_of(31)
            && let Some(consumed) = inflate_one_stream(&bytes[i..], &mut chunk)
        {
            if !in_perf && perf_xml.is_empty() && chunk.windows(PERF_START.len()).any(|w| w == PERF_START) {
                in_perf = true;
            }
            if in_perf {
                let tail_start = perf_xml.len().saturating_sub(PERF_END.len());
                let room = MAX_XML_BYTES.saturating_sub(perf_xml.len());
                perf_xml.extend_from_slice(&chunk[..chunk.len().min(room)]);
                if perf_xml.len() >= MAX_XML_BYTES
                    || perf_xml[tail_start..].windows(PERF_END.len()).any(|w| w == PERF_END)
                {
                    in_perf = false;
                }
            }
            if !in_dist && dist_xml.is_empty() && chunk.windows(DIST_START.len()).any(|w| w == DIST_START) {
                in_dist = true;
            }
            if in_dist {
                let tail_start = dist_xml.len().saturating_sub(DIST_END.len());
                let room = MAX_XML_BYTES.saturating_sub(dist_xml.len());
                dist_xml.extend_from_slice(&chunk[..chunk.len().min(room)]);
                if dist_xml.len() >= MAX_XML_BYTES
                    || dist_xml[tail_start..].windows(DIST_END.len()).any(|w| w == DIST_END)
                {
                    in_dist = false;
                }
            }
            i += consumed;
            continue;
        }
        i += 1;
    }

    let mut models = Vec::new();
    if !perf_xml.is_empty() {
        let text = String::from_utf8_lossy(&perf_xml);
        extract_attr_values(&text, "<Item key=\"", '"', &mut models);
    }
    if !dist_xml.is_empty() {
        let text = String::from_utf8_lossy(&dist_xml);
        extract_attr_values(&text, "<vehicleModelName>", '<', &mut models);
    }
    models.sort_unstable();
    models.dedup();
    if models.is_empty() {
        return Vec::new();
    }

    let mut categories: Vec<ParsedCategory> = Vec::new();
    for model in models {
        let label = bucket_label(&model);
        let cat = if let Some(existing) = categories.iter_mut().find(|c| c.label == label) {
            existing
        } else {
            categories.push(ParsedCategory {
                label: label.to_owned(),
                names: Vec::new(),
                models: Vec::new(),
            });
            categories.last_mut().unwrap()
        };
        cat.names.push(model.clone());
        cat.models.push(model);
    }

    vec![ParsedGroup {
        label: "Vehicles (A-Z)".to_owned(),
        categories,
    }]
}

static LOADED: OnceLock<RwLock<&'static [Group]>> = OnceLock::new();
static FROM_COMMON_RPF: OnceLock<bool> = OnceLock::new();
static GENERATION: AtomicU64 = AtomicU64::new(0);

const HELP_TSV: &str = "Models loaded from your local vehicles.tsv.";
const HELP_RUNTIME: &str = "Vehicles discovered from your game at runtime.";

fn store() -> &'static RwLock<&'static [Group]> {
    LOADED.get_or_init(|| {
        if let Some(path) = default_list_path()
            && let Ok(text) = std::fs::read_to_string(path)
        {
            let parsed = parse_tsv(&text);
            if !parsed.is_empty() {
                let _ = FROM_COMMON_RPF.set(false);
                return RwLock::new(intern_groups(parsed, HELP_TSV));
            }
        }
        if let Some(dir) = GAME_DIR.get()
            && let Ok(bytes) = std::fs::read(dir.join("common.rpf"))
        {
            let parsed = scan_common_rpf(&bytes);
            if !parsed.is_empty() {
                let _ = FROM_COMMON_RPF.set(true);
                return RwLock::new(intern_groups(parsed, HELP_RUNTIME));
            }
        }
        let _ = FROM_COMMON_RPF.set(false);
        RwLock::new(&[])
    })
}

/// Incremented whenever the runtime classifier replaces the `common.rpf` A-Z list with typed categories.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Whether the current vehicle list came from `common.rpf` (eligible for live runtime type classification).
pub fn from_common_rpf() -> bool {
    let _ = store();
    FROM_COMMON_RPF.get().copied().unwrap_or(false)
}

/// All currently loaded model names (used by the runtime classifier).
pub fn all_model_names() -> Vec<&'static str> {
    groups()
        .iter()
        .flat_map(|g| g.categories.iter().flat_map(|c| c.models.iter().copied()))
        .collect()
}

/// Groups a list of `(model_name, vehicle_type)` pairs (from `CVehicleModelInfo + 0x1dc`) into
/// clean trainer groups: Cars (A-Z buckets), Bikes & Quads, Water, Air, and Trailers & Other.
pub fn group_by_vehicle_type(entries: &[(String, u32)]) -> Vec<ParsedGroup> {
    let mut cars: Vec<String> = Vec::new();
    let mut motorcycles: Vec<String> = Vec::new();
    let mut bicycles: Vec<String> = Vec::new();
    let mut quadbikes: Vec<String> = Vec::new();
    let mut boats: Vec<String> = Vec::new();
    let mut submarines: Vec<String> = Vec::new();
    let mut helicopters: Vec<String> = Vec::new();
    let mut planes: Vec<String> = Vec::new();
    let mut blimps: Vec<String> = Vec::new();
    let mut trailers: Vec<String> = Vec::new();
    let mut other: Vec<String> = Vec::new();

    for (model, vtype) in entries {
        match *vtype {
            0 => cars.push(model.clone()),
            1 => planes.push(model.clone()),
            2 => trailers.push(model.clone()),
            3 => quadbikes.push(model.clone()),
            5 => helicopters.push(model.clone()),
            6 => blimps.push(model.clone()),
            7 => motorcycles.push(model.clone()),
            8 => bicycles.push(model.clone()),
            9 => boats.push(model.clone()),
            11 => submarines.push(model.clone()),
            _ => other.push(model.clone()),
        }
    }

    let mut groups = Vec::new();
    let make_cat = |label: &str, mut models: Vec<String>| -> Option<ParsedCategory> {
        if models.is_empty() {
            return None;
        }
        models.sort_unstable();
        models.dedup();
        Some(ParsedCategory {
            label: label.to_owned(),
            names: models.clone(),
            models,
        })
    };

    if !cars.is_empty() {
        cars.sort_unstable();
        cars.dedup();
        let mut car_cats: Vec<ParsedCategory> = Vec::new();
        for model in cars {
            let label = bucket_label(&model);
            let cat = if let Some(existing) = car_cats.iter_mut().find(|c| c.label == label) {
                existing
            } else {
                car_cats.push(ParsedCategory {
                    label: label.to_owned(),
                    names: Vec::new(),
                    models: Vec::new(),
                });
                car_cats.last_mut().unwrap()
            };
            cat.names.push(model.clone());
            cat.models.push(model);
        }
        groups.push(ParsedGroup {
            label: "Cars".to_owned(),
            categories: car_cats,
        });
    }

    let bikes_cats: Vec<ParsedCategory> = [
        make_cat("Motorcycles", motorcycles),
        make_cat("Bicycles", bicycles),
        make_cat("Quadbikes", quadbikes),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !bikes_cats.is_empty() {
        groups.push(ParsedGroup {
            label: "Bikes & Quads".to_owned(),
            categories: bikes_cats,
        });
    }

    let water_cats: Vec<ParsedCategory> = [
        make_cat("Boats", boats),
        make_cat("Submarines", submarines),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !water_cats.is_empty() {
        groups.push(ParsedGroup {
            label: "Water".to_owned(),
            categories: water_cats,
        });
    }

    let air_cats: Vec<ParsedCategory> = [
        make_cat("Helicopters", helicopters),
        make_cat("Planes", planes),
        make_cat("Blimps", blimps),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !air_cats.is_empty() {
        groups.push(ParsedGroup {
            label: "Air".to_owned(),
            categories: air_cats,
        });
    }

    let misc_cats: Vec<ParsedCategory> = [
        make_cat("Trailers", trailers),
        make_cat("Other", other),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !misc_cats.is_empty() {
        groups.push(ParsedGroup {
            label: "Trailers & Other".to_owned(),
            categories: misc_cats,
        });
    }

    groups
}

/// Replaces the loaded vehicle groups with runtime-classified categories and notifies the menu.
pub fn set_classified(parsed: Vec<ParsedGroup>) {
    if parsed.is_empty() {
        return;
    }
    let interned = intern_groups(parsed, HELP_RUNTIME);
    if let Ok(mut guard) = store().write() {
        *guard = interned;
        GENERATION.fetch_add(1, Ordering::Release);
    }
}

/// The vehicle groups loaded from the user's local `vehicles.tsv`, `<game_dir>\common.rpf`,
/// or runtime-classified categories.
pub fn groups() -> &'static [Group] {
    store().read().map(|g| *g).unwrap_or(&[])
}

/// How many categories were loaded in total.
pub fn category_count() -> usize {
    groups().iter().map(|g| g.categories.len()).sum()
}

/// The loaded categories in order, each with its place among all of them.
pub fn categories() -> impl Iterator<Item = (usize, &'static Category)> {
    groups().iter().flat_map(|g| g.categories.iter()).enumerate()
}

/// The category whose choice or spawn item `id` is, with its place among all of them.
pub fn category(id: &str) -> Option<(usize, &'static Category)> {
    categories().find(|(_, c)| c.choice == id || c.spawn == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_four_column_tsv_and_deduplicates_models() {
        let sample = "\
# comment line
group\tcategory\tdisplay_name\tmodel_name
Group A\tFast\tAlpha GT\talpha_gt
Group A\tFast\tBeta RS\tbeta_rs
Group A\tFast\tDuplicate\tALPHA_GT
Group B\tUtility\tCargo Van\tcargo_van
";
        let groups = parse_tsv(sample);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].label, "Group A");
        assert_eq!(groups[0].categories.len(), 1);
        assert_eq!(groups[0].categories[0].label, "Fast");
        assert_eq!(groups[0].categories[0].names, vec!["Alpha GT", "Beta RS"]);
        assert_eq!(groups[0].categories[0].models, vec!["alpha_gt", "beta_rs"]);
        assert_eq!(groups[1].label, "Group B");
        assert_eq!(groups[1].categories[0].models, vec!["cargo_van"]);
    }

    #[test]
    fn parses_one_and_two_column_lists_into_custom_group() {
        let sample = "\
model\tdisplay
alpha_one\tAlpha One
beta_two
";
        let groups = parse_tsv(sample);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].label, "Custom");
        assert_eq!(groups[0].categories[0].label, "Vehicles");
        assert_eq!(groups[0].categories[0].names, vec!["Alpha One", "beta_two"]);
        assert_eq!(groups[0].categories[0].models, vec!["alpha_one", "beta_two"]);
    }

    #[test]
    fn scans_synthetic_common_rpf_zlib_xml_streams() {
        let xml_a = b"<CVehiclePerformanceMaps><Map><Item key=\"Alpha_GT\" /><Item key=\"zephyr_x\" /></Map></CVehiclePerformanceMaps>";
        let xml_b = b"<CVehicleDistantLightData><Item><vehicleModelName>alpha_gt</vehicleModelName><vehicleModelName>cargo_van</vehicleModelName></Item></CVehicleDistantLightData>";
        let mut blob = vec![0u8; 32];
        for payload in [xml_a.as_slice(), xml_b.as_slice()] {
            let mut packed = vec![0u8; zlib_rs::compress_bound(payload.len())];
            let (slice, rc) = zlib_rs::compress_slice(&mut packed, payload, zlib_rs::DeflateConfig::new(6));
            assert_eq!(rc, zlib_rs::ReturnCode::Ok);
            blob.extend_from_slice(slice);
            blob.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        }
        let groups = scan_common_rpf(&blob);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].label, "Vehicles (A-Z)");
        let all: Vec<&str> = groups[0]
            .categories
            .iter()
            .flat_map(|c| c.models.iter().map(String::as_str))
            .collect();
        assert_eq!(all, vec!["alpha_gt", "cargo_van", "zephyr_x"]);
    }

    #[test]
    fn groups_discovered_models_by_runtime_vehicle_type() {
        let entries = vec![
            ("alpha_car".to_owned(), 0),
            ("beta_bike".to_owned(), 7),
            ("gamma_heli".to_owned(), 5),
            ("delta_boat".to_owned(), 9),
        ];
        let groups = group_by_vehicle_type(&entries);
        let labels: Vec<&str> = groups.iter().map(|g| g.label.as_str()).collect();
        assert_eq!(labels, vec!["Cars", "Bikes & Quads", "Water", "Air"]);
        assert_eq!(groups[0].categories[0].models, vec!["alpha_car"]);
        assert_eq!(groups[1].categories[0].label, "Motorcycles");
        assert_eq!(groups[2].categories[0].label, "Boats");
        assert_eq!(groups[3].categories[0].label, "Helicopters");
    }
}
