//! The title's script natives, found by the shape of their handlers in its code (`docs/mod-menu.md`, "Game
//! actions"): no addresses, and no table of the title's (it builds its own at run time, from nothing a scan of the
//! file can follow).
//!
//! A native is a handler that takes one call context: its arguments as 8-byte slots, a pointer its results are
//! written through, and the count of arguments. Every handler begins by checking that count
//! (`cmp dword [rcx + 10h], 0`) and jumps on a negative one (`js`) to an error block that stores the native's own
//! 64-bit hash where the result goes (`mov rax, [r]`; `mov r2, imm64`; `mov [rax], r2`). So the hash names the
//! handler: [`scan`] reads it from each one and keeps the start of the function it lies in (from the image's
//! unwind table, at most [`MOST_BEFORE`] bytes before the check). A hash found at two handlers names neither.
//!
//! The shape and the call context are kylepelham/El1xr's findings (`modmenu/natives.rs`, GPL-3.0); the hashes
//! callers name are those of modpapi/scripthook-vi's native database (CC BY 4.0). Checked against the 1.0.2.1
//! executable: the handler with SET_ENTITY_INVINCIBLE's hash is the one El1xr's trainer calls for it.
#![cfg_attr(not(windows), allow(dead_code))]

/// `cmp dword [rcx + 10h], 0`: a handler's check of its argument count.
const COUNT_CHECK: [u8; 4] = [0x83, 0x79, 0x10, 0x00];

/// How far into its function a handler's count check may lie.
pub const MOST_BEFORE: u32 = 0x20;

/// The natives a scan found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Natives {
    /// (hash, offset of the handler in the image), sorted by hash.
    list: Vec<(u64, u32)>,
    /// Hashes found at more than one handler (left out).
    pub repeated: usize,
    /// Handler shapes no function of the unwind table holds near enough (left out).
    pub unplaced: usize,
}

impl Natives {
    /// The handler of the native with `hash`, as an offset in the image.
    pub fn find(&self, hash: u64) -> Option<u32> {
        self.list.binary_search_by_key(&hash, |e| e.0).ok().map(|i| self.list[i].1)
    }

    /// How many natives were found.
    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}

/// The hash an error block at the start of `block` stores: `mov rax, [r]` (r not rsp or rbp, no displacement),
/// `mov r2, imm64`, `mov [rax], r2`.
fn error_hash(block: &[u8]) -> Option<u64> {
    let b = block.get(..16)?;
    let load = b[..2] == [0x48, 0x8B] && b[2] & 0xF8 == 0 && !matches!(b[2], 4 | 5);
    let movabs = b[3] == 0x48 && (0xB8..=0xBF).contains(&b[4]);
    let store = b[13..15] == [0x48, 0x89] && b[15] & 0xC7 == 0 && b[15] >> 3 == b[4] - 0xB8;
    (load && movabs && store).then(|| u64::from_le_bytes(b[5..13].try_into().unwrap()))
}

/// Where the `js` in the ten bytes after a count check at `at` (an offset in `code`) jumps to, if one is there.
fn error_target(code: &[u8], at: usize) -> Option<usize> {
    let tail = code.get(at + 4..at + 14)?;
    for k in 0..tail.len() {
        if tail[k] == 0x78 {
            let rel = *tail.get(k + 1)? as i8;
            return (at + 4 + k + 2).checked_add_signed(rel as isize);
        }
        if tail[k] == 0x0F && tail.get(k + 1) == Some(&0x88) {
            let rel = i32::from_le_bytes(tail.get(k + 2..k + 6)?.try_into().ok()?);
            return (at + 4 + k + 6).checked_add_signed(rel as isize);
        }
    }
    None
}

/// The functions of an unwind table (`.pdata`: begin, end and unwind data, 12 bytes each) as (begin, end) RVAs,
/// sorted by begin; entries that are not functions left out.
pub fn functions_of(pdata: &[u8]) -> Vec<(u32, u32)> {
    let mut functions: Vec<(u32, u32)> = pdata
        .chunks_exact(12)
        .map(|e| (u32::from_le_bytes(e[..4].try_into().unwrap()), u32::from_le_bytes(e[4..8].try_into().unwrap())))
        .filter(|&(begin, end)| begin < end)
        .collect();
    functions.sort_unstable();
    functions
}

/// The start of the function of `functions` that holds `rva`.
fn function_start(functions: &[(u32, u32)], rva: u32) -> Option<u32> {
    let i = functions.partition_point(|f| f.0 <= rva).checked_sub(1)?;
    let (begin, end) = functions[i];
    (rva < end).then_some(begin)
}

/// The natives of an image whose executable sections are `code` (offset in the image, bytes) and whose unwind
/// table gives `functions` ([`functions_of`]).
pub fn scan(code: &[(usize, &[u8])], functions: &[(u32, u32)]) -> Natives {
    let mut found: Vec<(u64, u32)> = Vec::new();
    let mut unplaced = 0;
    for &(start, bytes) in code {
        let mut from = 0;
        while let Some(k) = bytes.get(from..).and_then(|rest| rest.windows(4).position(|w| w == COUNT_CHECK)) {
            let at = from + k;
            from = at + 1;
            let Some(hash) = error_target(bytes, at).and_then(|t| bytes.get(t..)).and_then(error_hash) else {
                continue;
            };
            let Ok(rva) = u32::try_from(start + at) else { continue };
            match function_start(functions, rva).filter(|&begin| rva - begin <= MOST_BEFORE) {
                Some(begin) => found.push((hash, begin)),
                None => unplaced += 1,
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    let mut natives = Natives { unplaced, ..Natives::default() };
    for group in found.chunk_by(|a, b| a.0 == b.0) {
        match group {
            [one] => natives.list.push(*one),
            _ => natives.repeated += 1,
        }
    }
    natives
}

/// The natives of the image mapped at `base`, from its code and its `.pdata` section. Reads the image and
/// changes nothing.
///
/// # Safety
/// `base` is the mapped image `info` describes, and nothing writes its code meanwhile.
pub unsafe fn find(base: usize, info: &leonida_pe::ImageInfo) -> Natives {
    let fits = |s: &&leonida_pe::SectionInfo| u64::from(s.rva) + u64::from(s.virtual_size) <= u64::from(info.size_of_image);
    // SAFETY: sections of the mapped image, readable, which nothing writes now.
    let bytes = |s: &leonida_pe::SectionInfo| unsafe {
        std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize)
    };
    let code: Vec<(usize, &[u8])> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & crate::vipatch::SCN_MEM_EXECUTE != 0)
        .filter(fits)
        .map(|s| (s.rva as usize, bytes(s)))
        .collect();
    let functions = info.sections.iter().filter(fits).find(|s| s.name == ".pdata").map(|s| functions_of(bytes(s)));
    scan(&code, &functions.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A handler as the title's are: a prologue, the count check, `mov rsi, rcx`, the `js` (near or far) to its
    /// error block right after a `ret`, which stores `hash`.
    fn handler(hash: u64, far: bool) -> Vec<u8> {
        let mut code = vec![0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
        code.extend(COUNT_CHECK);
        code.extend([0x48, 0x89, 0xCE]);
        // The error block lies after the jump and one `ret`.
        if far {
            code.extend([0x0F, 0x88]);
            code.extend(1i32.to_le_bytes());
        } else {
            code.extend([0x78, 0x01]);
        }
        code.push(0xC3);
        code.extend([0x48, 0x8B, 0x06, 0x48, 0xB9]);
        code.extend(hash.to_le_bytes());
        code.extend([0x48, 0x89, 0x08, 0xC3]);
        code
    }

    /// `handlers` laid one after another at 64-byte steps from offset 0x1000, and the unwind table naming each.
    fn image(handlers: &[Vec<u8>]) -> (Vec<u8>, Vec<(u32, u32)>) {
        let mut code = Vec::new();
        let mut functions = Vec::new();
        for h in handlers {
            let begin = 0x1000 + code.len() as u32;
            functions.push((begin, begin + h.len() as u32));
            code.extend(h);
            code.resize(code.len().next_multiple_of(64), 0xCC);
        }
        (code, functions)
    }

    #[test]
    fn a_native_is_named_by_the_hash_its_error_block_stores() {
        let (code, functions) = image(&[handler(0x1111, false), handler(0x2222, true), handler(0x3333, false)]);
        let natives = scan(&[(0x1000, &code)], &functions);
        assert_eq!(natives.len(), 3);
        assert_eq!(natives.find(0x1111), Some(0x1000));
        assert_eq!(natives.find(0x2222), Some(0x1040));
        assert_eq!(natives.find(0x3333), Some(0x1080));
        assert_eq!(natives.find(0x4444), None);
        assert_eq!((natives.repeated, natives.unplaced), (0, 0));
    }

    #[test]
    fn a_hash_at_two_handlers_and_a_handler_outside_the_unwind_table_name_nothing() {
        let (code, mut functions) = image(&[handler(0x1111, false), handler(0x1111, false), handler(0x3333, false)]);
        functions.pop();
        let natives = scan(&[(0x1000, &code)], &functions);
        assert!(natives.is_empty());
        assert_eq!((natives.repeated, natives.unplaced), (1, 1));
    }

    #[test]
    fn only_the_error_block_s_own_shape_counts() {
        // The store from another register than the hash was put in; a load through rsp; the check too deep
        // into its function.
        let mut other = handler(0x1111, false);
        let at = other.len() - 4;
        other[at + 2] = 0x10;
        let mut rsp = handler(0x2222, false);
        let load = rsp.iter().rposition(|&b| b == 0x8B).unwrap();
        rsp[load + 1] = 0x04;
        let mut deep = vec![0x90; MOST_BEFORE as usize + 1];
        deep.extend(handler(0x3333, false));
        let (code, functions) = image(&[other, rsp, deep]);
        let natives = scan(&[(0x1000, &code)], &functions);
        assert!(natives.is_empty(), "{natives:?}");
        assert_eq!(natives.unplaced, 1);
    }

    #[test]
    fn the_unwind_table_reads_as_sorted_functions() {
        let mut pdata = Vec::new();
        for (begin, end) in [(0x3000u32, 0x3010u32), (0x1000, 0x1040), (0x2000, 0x2000)] {
            pdata.extend(begin.to_le_bytes());
            pdata.extend(end.to_le_bytes());
            pdata.extend(0u32.to_le_bytes());
        }
        assert_eq!(functions_of(&pdata), [(0x1000, 0x1040), (0x3000, 0x3010)]);
        assert_eq!(function_start(&functions_of(&pdata), 0x103F), Some(0x1000));
        assert_eq!(function_start(&functions_of(&pdata), 0x1040), None);
    }

    /// With `LEONIDA_GAME_DIR` set to the folder of the Xbox package: the natives of `game_scarlett_master.exe`,
    /// thousands, among them the two the trainer's god mode calls.
    #[test]
    fn the_retail_executable_s_natives_are_found() {
        let Some(dir) = std::env::var_os("LEONIDA_GAME_DIR") else {
            eprintln!("SKIP: LEONIDA_GAME_DIR is not set");
            return;
        };
        let path = std::path::Path::new(&dir).join("game_scarlett_master.exe");
        let Ok(data) = std::fs::read(&path) else {
            eprintln!("SKIP: {} is not there", path.display());
            return;
        };
        let info = leonida_pe::ImageInfo::parse(&data).expect("a PE image");
        let bytes = |s: &leonida_pe::SectionInfo| {
            let len = s.file_size.min(s.virtual_size) as usize;
            &data[s.file_offset as usize..s.file_offset as usize + len]
        };
        let code: Vec<(usize, &[u8])> = info
            .sections
            .iter()
            .filter(|s| s.characteristics & crate::vipatch::SCN_MEM_EXECUTE != 0)
            .map(|s| (s.rva as usize, bytes(s)))
            .collect();
        let pdata = info.sections.iter().find(|s| s.name == ".pdata").map(bytes).expect("an unwind table");
        let natives = scan(&code, &functions_of(pdata));
        assert!(natives.len() > 6000, "{} natives", natives.len());
        // PLAYER_PED_ID and SET_ENTITY_INVINCIBLE (modpapi/scripthook-vi's native database).
        for hash in [0x6471_F11F_F69D_8A77, 0x3BD9_0347_5A3C_78C9] {
            assert!(natives.find(hash).is_some(), "{hash:#x}");
        }
    }
}
