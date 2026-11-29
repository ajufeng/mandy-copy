//! The import call trace (`LEONIDA_CALL_TRACE=<path>`): a file of every call the title makes through its import
//! address tables, in the format both runtimes write so their traces can be compared (`tools/call_trace_diff.py`).
//!
//! With the switch unset nothing happens: [`wrap`] returns the address it was given and no code is generated.
//! With it set, each import of the main image and the title's DLLs gets a 24-byte thunk that loads its
//! [`Site`] into `r10` and jumps to one of two stubs of a common block (bytes in [`BLOB`], assembled from the
//! `global_asm!` source in the harness that tested them: 20 integer arguments, float arguments, a struct return,
//! the last error and a panic unwinding through both stubs):
//!
//! - the entry stub records an `E` line, restores the argument registers and jumps to the target, so no frame is
//!   left between the title and the callee (setjmp, the exit and unwind functions, printf);
//! - the wrap stub records a `C` line, copies 16 stack-argument qwords, calls the target and records the `R` line.
//!
//! There is no shadow stack and no TLS: a longjmp or an exception past a wrap frame leaves a `C` without an `R`.
//! The record functions call only host APIs directly, keep the last error and have no destructor-bearing
//! thread-locals (the title's own thread-exit registration must not be taken).
//!
//! Format (UTF-8, LF, TAB-separated; the file is memory-mapped, so it may end in NULs and a partial last line):
//!
//! ```text
//! # leonida-call-trace 1 stack=leonida-hle rules=<16 hex>
//! # title-bound <dll>
//! # truncated
//! <seq> <tid> T <start> <created>
//! <seq> <tid> C <module>!<function> <caller> <bind>
//! <seq> <tid> R <call-seq> <ret>
//! <seq> <tid> E <module>!<function> <caller> <bind>
//! ```
//!
//! The rules (what is skipped, entry-only, and how a return value is classified) are
//! `tools/call_trace_rules.def`, parsed here and hashed into the header (FNV-1a 64 over each rule in file order:
//! macro name, NUL, then each argument and a NUL). Raw return values and buffers are never written.

use std::cell::{Cell, UnsafeCell};
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use windows_sys::Wdk::System::Threading::NtQueryInformationThread;
use windows_sys::Win32::Foundation::{
    CloseHandle, FILETIME, GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
    SetLastError,
};
use windows_sys::Win32::Storage::FileSystem::{
    CREATE_NEW, CreateFileW, DELETE, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_DELETE_ON_CLOSE,
    FILE_SHARE_READ,
};
use windows_sys::Win32::System::Diagnostics::Debug::{FlushInstructionCache, RtlAddFunctionTable};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
    MapViewOfFile, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
    PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, GetThreadTimes,
};

/// The switch naming the file; unset or empty: no trace.
pub const ENV_PATH: &str = "LEONIDA_CALL_TRACE";
/// Size cap of the file in MiB (default 4096); at the cap `# truncated` is written and tracing stops.
pub const ENV_MAX_MB: &str = "LEONIDA_CALL_TRACE_MAX_MB";
const DEFAULT_MAX_MB: u64 = 4096;

/// The shared rules, read by both runtimes.
const RULES: &str = include_str!("../../../../tools/call_trace_rules.def");

/// Who provides the import: the `bind` field of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bind {
    /// A shim of the C++ runtime (never used by this stack).
    Shim,
    /// Our implementation of the console API.
    Hle,
    /// The host's own implementation.
    Host,
    /// The stub of an import nobody implements; traced at entry only.
    Unimpl,
}

impl Bind {
    fn text(self) -> &'static str {
        match self {
            Bind::Shim => "shim",
            Bind::Hle => "hle",
            Bind::Host => "host",
            Bind::Unimpl => "unimpl",
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Rules

/// One parsed rule: the macro name and its string arguments, in file order.
type Rule = (String, Vec<String>);

/// Parses the rules text: one `CT_NAME("a"[, "b"])` per line, `//` comments and blank lines ignored.
pub fn parse_rules(text: &str) -> Result<Vec<Rule>> {
    let mut rules = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let at = |what: &str| format!("rules line {}: {what}: {line}", n + 1);
        let open = line.find('(').with_context(|| at("no '('"))?;
        let name = line[..open].trim();
        if !name.starts_with("CT_") || name[3..].is_empty() || !name.bytes().all(is_macro_char) {
            bail!(at("not a CT_ macro name"));
        }
        let mut rest = line[open + 1..]
            .strip_suffix(')')
            .with_context(|| at("no closing ')'"))?
            .trim();
        let mut args = Vec::new();
        loop {
            let Some(body) = rest.strip_prefix('"') else {
                bail!(at("argument is not a string literal"));
            };
            let end = body
                .find('"')
                .with_context(|| at("unterminated string literal"))?;
            if body[..end].contains('\\') {
                bail!(at("escapes are not supported"));
            }
            args.push(body[..end].to_owned());
            rest = body[end + 1..].trim_start();
            if rest.is_empty() {
                break;
            }
            let Some(next) = rest.strip_prefix(',') else {
                bail!(at("expected ',' between arguments"));
            };
            rest = next.trim_start();
        }
        match arity(name) {
            None => bail!(at("unknown rule")),
            Some(n) if n != args.len() => {
                bail!(at(&format!(
                    "{name} takes {n} argument(s), not {}",
                    args.len()
                )))
            }
            Some(_) => {}
        }
        rules.push((name.to_owned(), args));
    }
    Ok(rules)
}

/// How many string arguments a rule macro takes; `None` for a macro this build does not know.
fn arity(name: &str) -> Option<usize> {
    match name {
        "CT_SKIP" | "CT_SKIP_HAS" | "CT_SKIP_MODULE" | "CT_ENTRY" | "CT_ENTRY_HAS" | "CT_VOID"
        | "CT_BOOL" | "CT_U32" | "CT_HR" | "CT_NOT_HR" => Some(1),
        "CT_HR_MOD" => Some(2),
        _ => None,
    }
}

fn is_macro_char(b: u8) -> bool {
    b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'
}

/// FNV-1a 64 over each rule in file order: macro name, NUL, then each argument followed by a NUL.
pub fn hash_rules(rules: &[Rule]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (name, args) in rules {
        feed(name.as_bytes());
        feed(&[0]);
        for arg in args {
            feed(arg.as_bytes());
            feed(&[0]);
        }
    }
    h
}

/// The hash of the committed rules file, as written in the header of every trace.
pub fn rules_hash() -> u64 {
    rules().hash
}

/// How a return value is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// `p:0`, `p:1` or `p:-1`.
    Ptr,
    /// `-`.
    Void,
    /// `b:0|1` (AL).
    Bool,
    /// `u:0x%08x`.
    U32,
    /// `hr:0x%08x`.
    Hr,
}

/// What the rules say about one import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Bound as without the trace: no thunk, no record.
    Skip,
    /// An `E` record by a jump, no frame.
    Entry,
    /// A `C` record, the call, an `R` record with the return value in this class.
    Wrap(Class),
}

#[derive(Default)]
struct Rules {
    skip: HashSet<String>,
    skip_has: Vec<String>,
    skip_module: Vec<String>,
    entry: HashSet<String>,
    entry_has: Vec<String>,
    void: HashSet<String>,
    boolean: HashSet<String>,
    u32: HashSet<String>,
    hr: HashSet<String>,
    hr_mod: Vec<(String, String)>,
    not_hr: HashSet<String>,
    hash: u64,
}

/// The committed rules, parsed once; an error is a rules file this build cannot use (reported by [`open`]).
fn rules_result() -> &'static Result<Rules, String> {
    static PARSED: OnceLock<Result<Rules, String>> = OnceLock::new();
    PARSED.get_or_init(|| build_rules(RULES).map_err(|e| format!("{e:#}")))
}

fn rules() -> &'static Rules {
    // Only reached once `open` has accepted the file.
    rules_result()
        .as_ref()
        .unwrap_or_else(|e| panic!("tools/call_trace_rules.def: {e}"))
}

fn build_rules(text: &str) -> Result<Rules> {
    let parsed = parse_rules(text)?;
    let mut r = Rules {
        hash: hash_rules(&parsed),
        ..Rules::default()
    };
    for (name, args) in parsed {
        let one = args.first().cloned().unwrap_or_default();
        match name.as_str() {
            "CT_SKIP" => drop(r.skip.insert(one)),
            "CT_SKIP_HAS" => r.skip_has.push(one),
            "CT_SKIP_MODULE" => r.skip_module.push(one),
            "CT_ENTRY" => drop(r.entry.insert(one)),
            "CT_ENTRY_HAS" => r.entry_has.push(one),
            "CT_VOID" => drop(r.void.insert(one)),
            "CT_BOOL" => drop(r.boolean.insert(one)),
            "CT_U32" => drop(r.u32.insert(one)),
            "CT_HR" => drop(r.hr.insert(one)),
            "CT_HR_MOD" => r.hr_mod.push((one, args[1].clone())),
            "CT_NOT_HR" => drop(r.not_hr.insert(one)),
            other => bail!("unknown rule {other}"),
        }
    }
    Ok(r)
}

/// Applies the rules to an import: `module` is the lower-case DLL name, `function` the import name or `#ordinal`.
/// Order of precedence: skip, then entry, then the class (void, bool, u32, hr, not-hr, hr-by-module, else pointer).
pub fn classify(module: &str, function: &str) -> Decision {
    let r = rules();
    if r.skip.contains(function)
        || r.skip_has.iter().any(|t| function.contains(t.as_str()))
        || r.skip_module.iter().any(|p| module.starts_with(p.as_str()))
    {
        return Decision::Skip;
    }
    if r.entry.contains(function) || r.entry_has.iter().any(|t| function.contains(t.as_str())) {
        return Decision::Entry;
    }
    let class = if r.void.contains(function) {
        Class::Void
    } else if r.boolean.contains(function) {
        Class::Bool
    } else if r.u32.contains(function) {
        Class::U32
    } else if r.hr.contains(function) {
        Class::Hr
    } else if r.not_hr.contains(function) {
        Class::Ptr
    } else if r
        .hr_mod
        .iter()
        .any(|(m, p)| module == m && function.starts_with(p.as_str()))
    {
        Class::Hr
    } else {
        Class::Ptr
    };
    Decision::Wrap(class)
}

// ---------------------------------------------------------------------------------------------------------
// The common stub

/// The common stub: entry stub 0x000..0x082, wrap stub 0x090..0x19a, `enter` pointer at 0x1a0, `leave` pointer at
/// 0x1a8, UNWIND_INFO at 0x1b0 and 0x1b8, RUNTIME_FUNCTION[2] at 0x1c0 (relative to the blob start).
/// One byte differs from the assembled source: the entry function's EndAddress (0x1c4) is 0x7F, not 0x82, so the
/// final `jmp [r10]` (0x7F) is outside any unwind range, where the unwinder's leaf rule reads the return address
/// at RSP (it does not recognise that jump as an epilogue). The instruction bytes are untouched.
#[rustfmt::skip]
const BLOB: [u8; 0x1d8] = [
    0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89, 0x54, 0x24,
    0x28, 0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38, 0x0F, 0x29, 0x44, 0x24, 0x40,
    0x0F, 0x29, 0x4C, 0x24, 0x50, 0x0F, 0x29, 0x54, 0x24, 0x60, 0x0F, 0x29, 0x5C, 0x24, 0x70, 0x4C,
    0x89, 0x94, 0x24, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xD1, 0x48, 0x8B, 0x94, 0x24, 0x98, 0x00,
    0x00, 0x00, 0xFF, 0x15, 0x58, 0x01, 0x00, 0x00, 0x4C, 0x8B, 0x94, 0x24, 0x80, 0x00, 0x00, 0x00,
    0x48, 0x8B, 0x4C, 0x24, 0x20, 0x48, 0x8B, 0x54, 0x24, 0x28, 0x4C, 0x8B, 0x44, 0x24, 0x30, 0x4C,
    0x8B, 0x4C, 0x24, 0x38, 0x0F, 0x28, 0x44, 0x24, 0x40, 0x0F, 0x28, 0x4C, 0x24, 0x50, 0x0F, 0x28,
    0x54, 0x24, 0x60, 0x0F, 0x28, 0x5C, 0x24, 0x70, 0x48, 0x81, 0xC4, 0x98, 0x00, 0x00, 0x00, 0x41,
    0xFF, 0x22, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    0x48, 0x81, 0xEC, 0x38, 0x01, 0x00, 0x00, 0x48, 0x89, 0x8C, 0x24, 0xA0, 0x00, 0x00, 0x00, 0x48,
    0x89, 0x94, 0x24, 0xA8, 0x00, 0x00, 0x00, 0x4C, 0x89, 0x84, 0x24, 0xB0, 0x00, 0x00, 0x00, 0x4C,
    0x89, 0x8C, 0x24, 0xB8, 0x00, 0x00, 0x00, 0x0F, 0x29, 0x84, 0x24, 0xC0, 0x00, 0x00, 0x00, 0x0F,
    0x29, 0x8C, 0x24, 0xD0, 0x00, 0x00, 0x00, 0x0F, 0x29, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, 0x0F,
    0x29, 0x9C, 0x24, 0xF0, 0x00, 0x00, 0x00, 0x4C, 0x89, 0x94, 0x24, 0x00, 0x01, 0x00, 0x00, 0x4C,
    0x89, 0xD1, 0x48, 0x8B, 0x94, 0x24, 0x38, 0x01, 0x00, 0x00, 0xFF, 0x15, 0xB0, 0x00, 0x00, 0x00,
    0x48, 0x89, 0x84, 0x24, 0x08, 0x01, 0x00, 0x00, 0x31, 0xC0, 0x4C, 0x8B, 0x9C, 0xC4, 0x60, 0x01,
    0x00, 0x00, 0x4C, 0x89, 0x5C, 0xC4, 0x20, 0xFF, 0xC0, 0x83, 0xF8, 0x10, 0x72, 0xEC, 0x4C, 0x8B,
    0x94, 0x24, 0x00, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x8C, 0x24, 0xA0, 0x00, 0x00, 0x00, 0x48, 0x8B,
    0x94, 0x24, 0xA8, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0x84, 0x24, 0xB0, 0x00, 0x00, 0x00, 0x4C, 0x8B,
    0x8C, 0x24, 0xB8, 0x00, 0x00, 0x00, 0x0F, 0x28, 0x84, 0x24, 0xC0, 0x00, 0x00, 0x00, 0x0F, 0x28,
    0x8C, 0x24, 0xD0, 0x00, 0x00, 0x00, 0x0F, 0x28, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, 0x0F, 0x28,
    0x9C, 0x24, 0xF0, 0x00, 0x00, 0x00, 0x41, 0xFF, 0x12, 0x48, 0x89, 0x84, 0x24, 0x10, 0x01, 0x00,
    0x00, 0x0F, 0x29, 0x84, 0x24, 0x20, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x8C, 0x24, 0x00, 0x01, 0x00,
    0x00, 0x48, 0x8B, 0x94, 0x24, 0x08, 0x01, 0x00, 0x00, 0x49, 0x89, 0xC0, 0xFF, 0x15, 0x26, 0x00,
    0x00, 0x00, 0x48, 0x8B, 0x84, 0x24, 0x10, 0x01, 0x00, 0x00, 0x0F, 0x28, 0x84, 0x24, 0x20, 0x01,
    0x00, 0x00, 0x48, 0x81, 0xC4, 0x38, 0x01, 0x00, 0x00, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x07, 0x02, 0x00, 0x07, 0x01, 0x13, 0x00, 0x01, 0x07, 0x02, 0x00, 0x07, 0x01, 0x27, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x7F, 0x00, 0x00, 0x00, 0xB0, 0x01, 0x00, 0x00, 0x90, 0x00, 0x00, 0x00,
    0x9A, 0x01, 0x00, 0x00, 0xB8, 0x01, 0x00, 0x00,
];
const WRAP_AT: usize = 0x090;
const ENTER_AT: usize = 0x1a0;
const LEAVE_AT: usize = 0x1a8;
const RUNTIME_FUNCTIONS_AT: usize = 0x1c0;

/// What one wrapped import knows. Leaked: lives as long as the process. `target` must stay at offset 0: the
/// entry stub ends in `jmp [r10]` and the wrap stub in `call [r10]`.
#[repr(C)]
struct Site {
    target: usize,
    wrap: bool,
    class: Class,
    bind: Bind,
    /// `module!function`, at most [`NAME_MAX`] bytes.
    name: Box<str>,
}

const NAME_MAX: usize = 160;

/// The common block (its address), installed when the trace is opened.
static COMMON: AtomicUsize = AtomicUsize::new(0);

fn install_common() -> Result<usize> {
    // SAFETY: fresh anonymous allocation.
    let page = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    } as *mut u8;
    if page.is_null() {
        bail!(
            "VirtualAlloc for the call trace stub failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: the page is 4096 bytes, writable, and the blob is smaller; the slots are 8-aligned qwords.
    unsafe {
        std::ptr::copy_nonoverlapping(BLOB.as_ptr(), page, BLOB.len());
        let enter: extern "system" fn(&Site, usize) -> u64 = enter;
        let leave: extern "system" fn(&Site, u64, u64) = leave;
        (page.add(ENTER_AT) as *mut u64).write(enter as *const () as u64);
        (page.add(LEAVE_AT) as *mut u64).write(leave as *const () as u64);
        // Unwinding (exceptions, panics, stack walks other than RtlCaptureStackBackTrace) crosses both stubs.
        if !RtlAddFunctionTable(
            page.add(RUNTIME_FUNCTIONS_AT) as *const _,
            2,
            page as usize as u64,
        ) {
            bail!("RtlAddFunctionTable for the call trace stub failed");
        }
        let mut old = 0;
        if VirtualProtect(page as *const c_void, 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            bail!(
                "VirtualProtect for the call trace stub failed: {}",
                std::io::Error::last_os_error()
            );
        }
        FlushInstructionCache(GetCurrentProcess(), page as *const c_void, 4096);
    }
    Ok(page as usize)
}

// ---------------------------------------------------------------------------------------------------------
// Thunks: 24 bytes each, written into RW blocks and sealed RX by [`seal`].

const THUNK_SIZE: usize = 24;
const BLOCK_SIZE: usize = 64 * 1024;

struct Pending {
    base: *mut u8,
    used: usize,
}
// SAFETY: the block is private memory only the holder of the mutex touches.
unsafe impl Send for Pending {}

static PENDING: Mutex<Pending> = Mutex::new(Pending {
    base: std::ptr::null_mut(),
    used: 0,
});
static BLOCKS: AtomicUsize = AtomicUsize::new(0);

/// How many thunk blocks were allocated (zero with the trace off).
pub fn thunk_blocks() -> usize {
    BLOCKS.load(Ordering::Relaxed)
}

fn emit_thunk(site: &'static Site, stub: usize) -> Option<usize> {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if p.base.is_null() || p.used + THUNK_SIZE > BLOCK_SIZE {
        // A full block is sealed on the way (nothing writes into it again); `seal` reports a failure.
        if !seal_locked(&mut p) {
            SEAL_FAILED.store(true, Ordering::Relaxed);
        }
        // SAFETY: fresh anonymous allocation.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                BLOCK_SIZE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        if base.is_null() {
            return None;
        }
        BLOCKS.fetch_add(1, Ordering::Relaxed);
        p.base = base;
        p.used = 0;
    }
    let mut code = [0xCC_u8; THUNK_SIZE]; // int3 padding
    code[0..2].copy_from_slice(&[0x49, 0xBA]); // mov r10, imm64
    code[2..10].copy_from_slice(&(site as *const Site as u64).to_le_bytes());
    code[10..12].copy_from_slice(&[0x48, 0xB8]); // mov rax, imm64
    code[12..20].copy_from_slice(&(stub as u64).to_le_bytes());
    code[20..22].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
    // SAFETY: `used + THUNK_SIZE <= BLOCK_SIZE` and the block is still writable.
    let at = unsafe {
        let at = p.base.add(p.used);
        std::ptr::copy_nonoverlapping(code.as_ptr(), at, THUNK_SIZE);
        at
    };
    p.used += THUNK_SIZE;
    Some(at as usize)
}

/// Set when a block could not be made executable on the way (a full block is sealed by [`emit_thunk`]).
static SEAL_FAILED: AtomicBool = AtomicBool::new(false);

fn seal_locked(p: &mut Pending) -> bool {
    if p.base.is_null() {
        return true;
    }
    let mut old = 0;
    // SAFETY: `base..base+BLOCK_SIZE` is the allocation made in `emit_thunk`; it is leaked on purpose, as title
    // code may hold the thunk addresses for the life of the process.
    let ok = unsafe {
        let ok = VirtualProtect(
            p.base as *const c_void,
            BLOCK_SIZE,
            PAGE_EXECUTE_READ,
            &mut old,
        ) != 0;
        FlushInstructionCache(GetCurrentProcess(), p.base as *const c_void, BLOCK_SIZE);
        ok
    };
    p.base = std::ptr::null_mut();
    p.used = 0;
    ok
}

/// Makes the thunks emitted since the last call executable. Call it after the wraps of one bind, before the
/// addresses are written into the import tables, and fail the bind on an error: the thunks are in memory that
/// cannot run. It seals whatever is pending even if the size cap has stopped the recording meanwhile (thunks made
/// after the cap record nothing). Nothing to do when no thunk was made, so with the trace off.
pub fn seal() -> Result<()> {
    let sealed = seal_locked(&mut PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    if !sealed || SEAL_FAILED.swap(false, Ordering::Relaxed) {
        bail!(
            "VirtualProtect for the call trace thunks failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------
// Modules (caller and thread start)

const MAX_MODULES: usize = 64;
const MODULE_NAME_MAX: usize = 47;

struct ModuleEntry {
    ready: AtomicBool,
    base: UnsafeCell<usize>,
    size: UnsafeCell<usize>,
    len: UnsafeCell<u8>,
    name: UnsafeCell<[u8; MODULE_NAME_MAX]>,
}
// SAFETY: the fields are written once before `ready` is set (release) and read only after it is seen (acquire).
unsafe impl Sync for ModuleEntry {}

impl ModuleEntry {
    const fn empty() -> ModuleEntry {
        ModuleEntry {
            ready: AtomicBool::new(false),
            base: UnsafeCell::new(0),
            size: UnsafeCell::new(0),
            len: UnsafeCell::new(0),
            name: UnsafeCell::new([0; MODULE_NAME_MAX]),
        }
    }
}

static MODULES: [ModuleEntry; MAX_MODULES] = [const { ModuleEntry::empty() }; MAX_MODULES];
static NEXT_MODULE: AtomicUsize = AtomicUsize::new(0);

/// Registers a title module (`"game"` for the main image, the lower-case DLL name for the title's DLLs) so that
/// callers and thread starts inside it are written as `name+0x<rva>`. Lock-free; at most 64 modules.
pub fn add_module(name: &str, base: usize, size: usize) {
    // Nothing with the trace off: no slot, no allocation.
    if COMMON.load(Ordering::Acquire) == 0 {
        return;
    }
    let i = NEXT_MODULE.fetch_add(1, Ordering::Relaxed);
    if i >= MAX_MODULES {
        return;
    }
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let n = bytes.len().min(MODULE_NAME_MAX);
    let e = &MODULES[i];
    // SAFETY: slot `i` was handed out to this call alone and is not readable before `ready` is set.
    unsafe {
        *e.base.get() = base;
        *e.size.get() = size;
        *e.len.get() = n as u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), e.name.get().cast::<u8>(), n);
    }
    e.ready.store(true, Ordering::Release);
}

/// The module holding `addr`, and the offset in it.
fn find_module(addr: usize) -> Option<(&'static [u8], usize)> {
    let count = NEXT_MODULE.load(Ordering::Relaxed).min(MAX_MODULES);
    for e in &MODULES[..count] {
        if !e.ready.load(Ordering::Acquire) {
            continue;
        }
        // SAFETY: published by `add_module` before `ready` (acquire above); never written again.
        let (base, size, len, name) =
            unsafe { (*e.base.get(), *e.size.get(), *e.len.get(), &*e.name.get()) };
        if addr >= base && addr - base < size {
            return Some((&name[..len as usize], addr - base));
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------------------
// Formatting into a stack buffer

const LINE_MAX: usize = 320;

struct Buf {
    b: [u8; LINE_MAX],
    n: usize,
}

impl Buf {
    const fn new() -> Self {
        Buf {
            b: [0; LINE_MAX],
            n: 0,
        }
    }
    fn bytes(&self) -> &[u8] {
        &self.b[..self.n]
    }
    fn s(&mut self, s: &[u8]) {
        let n = s.len().min(LINE_MAX - self.n);
        self.b[self.n..self.n + n].copy_from_slice(&s[..n]);
        self.n += n;
    }
    fn c(&mut self, c: u8) {
        self.s(&[c]);
    }
    fn dec(&mut self, mut v: u64) {
        let mut t = [0u8; 20];
        let mut i = t.len();
        loop {
            i -= 1;
            t[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        self.s(&t[i..]);
    }
    /// Lower-case hex, no leading zeros (`0x0` for zero), prefixed `0x`.
    fn hex(&mut self, v: u64) {
        self.s(b"0x");
        let digits = (16 - v.leading_zeros() as usize / 4).max(1);
        for k in (0..digits).rev() {
            self.c(b"0123456789abcdef"[((v >> (k * 4)) & 0xf) as usize]);
        }
    }
    /// `0x` and exactly 8 lower-case hex digits.
    fn hex8(&mut self, v: u32) {
        self.s(b"0x");
        for k in (0..8).rev() {
            self.c(b"0123456789abcdef"[((v >> (k * 4)) & 0xf) as usize]);
        }
    }
    fn hex16(&mut self, v: u64) {
        for k in (0..16).rev() {
            self.c(b"0123456789abcdef"[((v >> (k * 4)) & 0xf) as usize]);
        }
    }
    /// `<module>+0x<offset>` of a title module, else `?`.
    fn address(&mut self, addr: usize) {
        match find_module(addr) {
            Some((name, off)) => {
                self.s(name);
                self.c(b'+');
                self.hex(off as u64);
            }
            None => self.c(b'?'),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// The writer

const VIEW: u64 = 4 << 20;
/// Room kept below the cap for the `# truncated` line.
const RESERVE: u64 = 64;

struct Writer {
    file: HANDLE,
    view: *mut u8,
    view_index: u64,
    pos: usize,
    total: u64,
    cap: u64,
    seq: u64,
    title_bound: Vec<String>,
    /// The drop count the last `# dropped` line said.
    dropped_written: u64,
}
// SAFETY: the raw view pointer and the file handle are used under the mutex only.
unsafe impl Send for Writer {}

impl Writer {
    fn create(path: &Path, cap: u64, delete_on_close: bool) -> Result<Writer> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let (access, flags) = if delete_on_close {
            (
                GENERIC_READ | GENERIC_WRITE | DELETE,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE,
            )
        } else {
            (GENERIC_READ | GENERIC_WRITE, FILE_ATTRIBUTE_NORMAL)
        };
        // SAFETY: NUL-terminated path; no other pointers.
        let file = unsafe {
            CreateFileW(
                wide.as_ptr(),
                access,
                FILE_SHARE_READ,
                std::ptr::null(),
                CREATE_NEW,
                flags,
                std::ptr::null_mut(),
            )
        };
        if file == INVALID_HANDLE_VALUE {
            bail!(
                "cannot create {} (it must not exist yet): {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
        let mut w = Writer {
            file,
            view: std::ptr::null_mut(),
            view_index: 0,
            pos: 0,
            total: 0,
            cap,
            seq: 0,
            title_bound: Vec::new(),
            dropped_written: 0,
        };
        w.view = w.map(0)?;
        Ok(w)
    }

    /// Maps view `index` (extending the file to its end).
    fn map(&self, index: u64) -> Result<*mut u8> {
        let end = (index + 1) * VIEW;
        let offset = index * VIEW;
        // SAFETY: a mapping of our own file handle; the handle is closed once the view holds it.
        unsafe {
            let mapping = CreateFileMappingW(
                self.file,
                std::ptr::null(),
                PAGE_READWRITE,
                (end >> 32) as u32,
                end as u32,
                std::ptr::null(),
            );
            if mapping.is_null() {
                bail!("CreateFileMapping: {}", std::io::Error::last_os_error());
            }
            let view = MapViewOfFile(
                mapping,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                VIEW as usize,
            );
            CloseHandle(mapping);
            if view.Value.is_null() {
                bail!("MapViewOfFile: {}", std::io::Error::last_os_error());
            }
            Ok(view.Value as *mut u8)
        }
    }

    /// Copies into the views, moving on to the next one at a boundary.
    fn copy(&mut self, mut bytes: &[u8]) -> bool {
        while !bytes.is_empty() {
            if self.pos as u64 == VIEW {
                let Ok(next) = self.map(self.view_index + 1) else {
                    return false;
                };
                // SAFETY: the previous view is fully written and not used again.
                unsafe {
                    UnmapViewOfFile(
                        windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                            Value: self.view as *mut c_void,
                        },
                    )
                };
                self.view = next;
                self.view_index += 1;
                self.pos = 0;
            }
            let n = bytes.len().min(VIEW as usize - self.pos);
            // SAFETY: `pos + n <= VIEW`, the size of the mapped view.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.view.add(self.pos), n) };
            self.pos += n;
            self.total += n as u64;
            bytes = &bytes[n..];
        }
        true
    }

    /// Appends one line unless the cap is near; at the cap writes `# truncated` and says to stop.
    fn line(&mut self, bytes: &[u8]) -> bool {
        if self.total + bytes.len() as u64 + RESERVE > self.cap {
            self.copy(b"# truncated\n");
            ACTIVE.store(false, Ordering::Release);
            return false;
        }
        if !self.copy(bytes) {
            ACTIVE.store(false, Ordering::Release);
            return false;
        }
        true
    }
}

impl Writer {
    /// Says how many records were dropped for want of the lock, if that changed since the last time.
    fn note_drops(&mut self) {
        let dropped = DROPPED.load(Ordering::Relaxed);
        if dropped == self.dropped_written {
            return;
        }
        let mut b = Buf::new();
        b.s(b"# dropped ");
        b.dec(dropped);
        b.c(b'\n');
        if self.line(b.bytes()) {
            self.dropped_written = dropped;
        }
    }
}

/// Records given up on because the writer lock was not free within [`LOCK_WAIT_MS`] (a thread suspended inside a
/// record function by the title, for instance).
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// How long a record waits for the lock, in milliseconds (a static only so that the tests, whose threads share one
/// busy trace on a loaded machine, can lengthen it).
static LOCK_WAIT_MS: AtomicU64 = AtomicU64::new(10);

/// The writer, waiting at most [`LOCK_WAIT_MS`] for it: a title may suspend a thread that holds the lock, and
/// suspending (SuspendThread, GetThreadContext) goes through wrapped imports itself. `None` counts a drop.
fn lock_bounded() -> Option<MutexGuard<'static, Option<Writer>>> {
    let mut since: Option<Instant> = None;
    loop {
        match WRITER.try_lock() {
            Ok(guard) => return Some(guard),
            Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => {}
        }
        let wait = Duration::from_millis(LOCK_WAIT_MS.load(Ordering::Relaxed));
        if since.get_or_insert_with(Instant::now).elapsed() >= wait {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        std::thread::yield_now();
    }
}

/// Whether records are still being written (false at the cap or on a write failure).
static ACTIVE: AtomicBool = AtomicBool::new(false);
static WRITER: Mutex<Option<Writer>> = Mutex::new(None);

/// Whether a trace is open and recording.
pub fn enabled() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Opens the trace named by `LEONIDA_CALL_TRACE` (`Ok(false)`: switch unset). The file must not exist; an
/// existing file, or one that cannot be created, is an error and the caller must not start the title.
/// `LEONIDA_CALL_TRACE_MAX_MB` sets the size cap (default 4096).
pub fn open_from_env() -> Result<bool> {
    let Some(path) = std::env::var_os(ENV_PATH).filter(|p| !p.is_empty()) else {
        return Ok(false);
    };
    let mb = std::env::var(ENV_MAX_MB)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(DEFAULT_MAX_MB);
    // A value too large for a byte count is clamped: no cap in effect.
    open(Path::new(&path), mb.saturating_mul(1 << 20), false)?;
    Ok(true)
}

/// Creates the trace file at `path` (which must not exist), writes its header and starts recording.
pub fn open(path: &Path, cap_bytes: u64, delete_on_close: bool) -> Result<()> {
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        bail!("the call trace is already open");
    }
    // Parsed before the file exists: a broken rules file must not leave a trace behind.
    let hash = match rules_result() {
        Ok(r) => r.hash,
        Err(e) => bail!("the call trace rules (tools/call_trace_rules.def) are unusable: {e}"),
    };
    let common = install_common()?;
    let mut w = Writer::create(path, cap_bytes, delete_on_close)?;
    let mut b = Buf::new();
    b.s(b"# leonida-call-trace 1 stack=leonida-hle rules=");
    b.hex16(hash);
    b.c(b'\n');
    if !w.copy(b.bytes()) {
        bail!("cannot write the call trace header");
    }
    COMMON.store(common, Ordering::Release);
    *guard = Some(w);
    ACTIVE.store(true, Ordering::Release);
    Ok(())
}

/// Notes that imports of `dll` go to a title module (untraced): one `# title-bound <dll>` line per DLL.
pub fn note_title_bound(dll: &str) {
    if !enabled() {
        return;
    }
    let lower = dll.to_ascii_lowercase();
    let Some(mut guard) = lock_bounded() else {
        return;
    };
    let Some(w) = guard.as_mut() else { return };
    if !enabled() || w.title_bound.contains(&lower) {
        return;
    }
    let mut b = Buf::new();
    b.s(b"# title-bound ");
    b.s(&lower.as_bytes()[..lower.len().min(120)]);
    b.c(b'\n');
    w.line(b.bytes());
    w.title_bound.push(lower);
}

// ---------------------------------------------------------------------------------------------------------
// Threads

thread_local! {
    // Plain data on purpose: a destructor would register a thread-exit callback with the shared C runtime.
    static RECORDED: Cell<bool> = const { Cell::new(false) };
    static MAIN: Cell<bool> = const { Cell::new(false) };
}

/// Marks the calling thread as the title's main thread: its `T` line says `start=main`. First thing the thread does.
pub fn mark_main_thread() {
    MAIN.with(|m| m.set(true));
}

/// `start` of the calling thread: `main`, or the module and offset of its Win32 start address, or `?`.
fn thread_start(b: &mut Buf) {
    if MAIN.with(Cell::get) {
        b.s(b"main");
        return;
    }
    let mut start: usize = 0;
    // SAFETY: class 9 (ThreadQuerySetWin32StartAddress) writes one pointer-sized value.
    let status = unsafe {
        NtQueryInformationThread(
            GetCurrentThread(),
            9,
            &mut start as *mut usize as *mut c_void,
            std::mem::size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status == 0 && start != 0 {
        b.address(start);
    } else {
        b.c(b'?');
    }
}

fn thread_created() -> u64 {
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: the current thread's pseudo-handle and four valid out-pointers.
    unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime)
}

// ---------------------------------------------------------------------------------------------------------
// Records

fn record_call(site: &Site, ret: usize) -> u64 {
    if !enabled() {
        return 0;
    }
    let tid = u64::from(unsafe { GetCurrentThreadId() });
    let mut caller = Buf::new();
    caller.address(ret);
    // The thread's first traced call writes its `T` line first (start and creation time found outside the lock).
    // The flag is set once the line is written: a record dropped for want of the lock leaves it for the next try.
    let first = if RECORDED.with(Cell::get) {
        None
    } else {
        let mut start = Buf::new();
        thread_start(&mut start);
        Some((start, thread_created()))
    };
    let Some(mut guard) = lock_bounded() else {
        return 0;
    };
    let Some(w) = guard.as_mut() else { return 0 };
    if !enabled() {
        return 0;
    }
    w.note_drops();
    if let Some((start, created)) = first {
        let mut b = Buf::new();
        b.dec(w.seq + 1);
        b.c(b'\t');
        b.dec(tid);
        b.s(b"\tT\t");
        b.s(start.bytes());
        b.c(b'\t');
        b.dec(created);
        b.c(b'\n');
        if !w.line(b.bytes()) {
            return 0;
        }
        w.seq += 1;
        RECORDED.with(|r| r.set(true));
    }
    let seq = w.seq + 1;
    let mut b = Buf::new();
    b.dec(seq);
    b.c(b'\t');
    b.dec(tid);
    b.s(if site.wrap { b"\tC\t" } else { b"\tE\t" });
    b.s(site.name.as_bytes());
    b.c(b'\t');
    b.s(caller.bytes());
    b.c(b'\t');
    b.s(site.bind.text().as_bytes());
    b.c(b'\n');
    if !w.line(b.bytes()) {
        return 0;
    }
    w.seq = seq;
    seq
}

fn record_return(site: &Site, call_seq: u64, rax: u64) {
    let tid = u64::from(unsafe { GetCurrentThreadId() });
    let mut ret = Buf::new();
    match site.class {
        Class::Void => ret.c(b'-'),
        Class::Bool => ret.s(if rax & 0xff == 0 { b"b:0" } else { b"b:1" }),
        Class::U32 => {
            ret.s(b"u:");
            ret.hex8(rax as u32);
        }
        Class::Hr => {
            ret.s(b"hr:");
            ret.hex8(rax as u32);
        }
        Class::Ptr => {
            if rax == 0 {
                ret.s(b"p:0");
            } else if rax == u64::MAX || rax == 0xFFFF_FFFF {
                ret.s(b"p:-1");
            } else {
                ret.s(b"p:1");
            }
        }
    }
    let Some(mut guard) = lock_bounded() else {
        return;
    };
    let Some(w) = guard.as_mut() else { return };
    if !enabled() {
        return;
    }
    w.note_drops();
    let seq = w.seq + 1;
    let mut b = Buf::new();
    b.dec(seq);
    b.c(b'\t');
    b.dec(tid);
    b.s(b"\tR\t");
    b.dec(call_seq);
    b.c(b'\t');
    b.s(ret.bytes());
    b.c(b'\n');
    if w.line(b.bytes()) {
        w.seq = seq;
    }
}

/// Called by the stubs with the site in `r10` and the title's return address. Keeps the last error. The return
/// value (the sequence number, 0 for not recorded) is what the wrap stub hands to [`leave`].
extern "system" fn enter(site: &Site, ret: usize) -> u64 {
    // SAFETY: plain Win32 calls without preconditions.
    let error = unsafe { GetLastError() };
    let seq = record_call(site, ret);
    // SAFETY: as above.
    unsafe { SetLastError(error) };
    seq
}

/// Called by the wrap stub after the target returned.
extern "system" fn leave(site: &Site, seq: u64, rax: u64) {
    if seq == 0 {
        return;
    }
    // SAFETY: plain Win32 calls without preconditions.
    let error = unsafe { GetLastError() };
    record_return(site, seq, rax);
    // SAFETY: as above.
    unsafe { SetLastError(error) };
}

// ---------------------------------------------------------------------------------------------------------
// wrap

/// Whether `address` is on a committed executable page (not a data import).
fn is_code(address: usize) -> bool {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own address space into a valid struct.
    let got = unsafe {
        VirtualQuery(
            address as *const c_void,
            &mut info,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    got != 0
        && info.State == MEM_COMMIT
        && info.Protect
            & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
            != 0
}

/// The address to put in the import table for `module!function` bound to `target`: `target` itself with the trace
/// off, for skipped imports and for data imports; otherwise a thunk that records the call. `module` is the
/// import descriptor's DLL name; `function` the import name or `#ordinal`. Imports bound to an `Unimpl` stub are
/// traced at entry only. Call [`seal`] before the returned addresses can be called.
pub fn wrap(target: usize, module: &str, function: &str, bind: Bind) -> usize {
    // Installed, not merely recording: after the size cap a thunk is still made (and sealed) so that a bind in
    // progress gets addresses it can call; the record functions check `enabled`.
    let common = COMMON.load(Ordering::Acquire);
    if common == 0 {
        return target;
    }
    let module = module.to_ascii_lowercase();
    let (wrap, class) = if bind == Bind::Unimpl {
        // The stub is code, though its block is not sealed yet.
        (false, Class::Ptr)
    } else {
        match classify(&module, function) {
            Decision::Skip => return target,
            Decision::Entry => (false, Class::Ptr),
            Decision::Wrap(class) => (true, class),
        }
    };
    if bind != Bind::Unimpl && !is_code(target) {
        return target;
    }
    let mut name = format!("{module}!{function}");
    if name.len() > NAME_MAX {
        let mut end = NAME_MAX;
        while !name.is_char_boundary(end) {
            end -= 1;
        }
        name.truncate(end);
    }
    let site: &'static Site = Box::leak(Box::new(Site {
        target,
        wrap,
        class,
        bind,
        name: name.into_boxed_str(),
    }));
    let stub = if wrap { common + WRAP_AT } else { common };
    emit_thunk(site, stub).unwrap_or(target)
}

#[cfg(test)]
mod tests;
