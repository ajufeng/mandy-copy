//! Tests of the import call trace. No game data: every target is a function written here.
//!
//! One process-wide trace in a temporary file serves most tests (each filters the lines by the names of its own
//! sites); the cases that need a process of their own (switch unset, existing file, a killed process, the size cap)
//! run a child of this test binary, as `thunks.rs` does for its trap.

use std::arch::global_asm;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};

use super::*;
use windows_sys::Win32::System::Diagnostics::Debug::{
    RtlCaptureStackBackTrace, RtlLookupFunctionEntry,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::TerminateProcess;

/// FNV-1a 64 of `tools/call_trace_rules.def` (205 rules): the C++ side must compute the same.
const RULES_HASH: u64 = 0x873c_d3bb_78a7_0bc5;
const RULES_COUNT: usize = 205;

// ---------------------------------------------------------------------------------------------------------
// The blob against its assembler source (the `global_asm!` block of the harness that tested the bytes)

global_asm!(
    r#"
.section .rdata,"dr"
.globl ct_blob
.globl ct_blob_end
ct_blob:
    sub rsp, 0x98
    mov [rsp+0x20], rcx
    mov [rsp+0x28], rdx
    mov [rsp+0x30], r8
    mov [rsp+0x38], r9
    movaps [rsp+0x40], xmm0
    movaps [rsp+0x50], xmm1
    movaps [rsp+0x60], xmm2
    movaps [rsp+0x70], xmm3
    mov [rsp+0x80], r10
    mov rcx, r10
    mov rdx, [rsp+0x98]
    call qword ptr [rip + ct_ptr_enter]
    mov r10, [rsp+0x80]
    mov rcx, [rsp+0x20]
    mov rdx, [rsp+0x28]
    mov r8, [rsp+0x30]
    mov r9, [rsp+0x38]
    movaps xmm0, [rsp+0x40]
    movaps xmm1, [rsp+0x50]
    movaps xmm2, [rsp+0x60]
    movaps xmm3, [rsp+0x70]
    add rsp, 0x98
    jmp qword ptr [r10]
ct_entry_end:
    .balign 16, 0xCC
ct_wrap:
    sub rsp, 0x138
    mov [rsp+0xA0], rcx
    mov [rsp+0xA8], rdx
    mov [rsp+0xB0], r8
    mov [rsp+0xB8], r9
    movaps [rsp+0xC0], xmm0
    movaps [rsp+0xD0], xmm1
    movaps [rsp+0xE0], xmm2
    movaps [rsp+0xF0], xmm3
    mov [rsp+0x100], r10
    mov rcx, r10
    mov rdx, [rsp+0x138]
    call qword ptr [rip + ct_ptr_enter]
    mov [rsp+0x108], rax
    xor eax, eax
2:
    mov r11, [rsp+rax*8+0x160]
    mov [rsp+rax*8+0x20], r11
    inc eax
    cmp eax, 16
    jb 2b
    mov r10, [rsp+0x100]
    mov rcx, [rsp+0xA0]
    mov rdx, [rsp+0xA8]
    mov r8, [rsp+0xB0]
    mov r9, [rsp+0xB8]
    movaps xmm0, [rsp+0xC0]
    movaps xmm1, [rsp+0xD0]
    movaps xmm2, [rsp+0xE0]
    movaps xmm3, [rsp+0xF0]
    call qword ptr [r10]
ct_wrap_ret:
    mov [rsp+0x110], rax
    movaps [rsp+0x120], xmm0
    mov rcx, [rsp+0x100]
    mov rdx, [rsp+0x108]
    mov r8, rax
    call qword ptr [rip + ct_ptr_leave]
    mov rax, [rsp+0x110]
    movaps xmm0, [rsp+0x120]
    add rsp, 0x138
    ret
ct_wrap_end:
    .balign 8, 0xCC
ct_ptr_enter: .quad 0
ct_ptr_leave: .quad 0
ct_unwind_entry: .byte 1, 7, 2, 0, 7, 1, 0x13, 0
ct_unwind_wrap:  .byte 1, 7, 2, 0, 7, 1, 0x27, 0
ct_rf:
    .long 0, ct_entry_end - ct_blob, ct_unwind_entry - ct_blob
    .long ct_wrap - ct_blob, ct_wrap_end - ct_blob, ct_unwind_wrap - ct_blob
ct_blob_end:
.text
"#
);

unsafe extern "C" {
    static ct_blob: u8;
    static ct_blob_end: u8;
}

#[test]
fn the_blob_is_its_assembler_source() {
    // SAFETY: the two symbols delimit the read-only data the block above assembled.
    let assembled = unsafe {
        let start = &ct_blob as *const u8;
        std::slice::from_raw_parts(
            start,
            (&ct_blob_end as *const u8).offset_from(start) as usize,
        )
    };
    assert_eq!(assembled.len(), BLOB.len());
    // The one byte that differs: the entry function's EndAddress (0x1c4), 0x7F in the blob, 0x82 assembled.
    let mut expected = assembled.to_vec();
    assert_eq!(expected[RUNTIME_FUNCTIONS_AT + 4], 0x82);
    expected[RUNTIME_FUNCTIONS_AT + 4] = 0x7F;
    assert_eq!(expected, &BLOB[..]);
    assert_eq!(BLOB.len(), 0x1d8);
}

#[test]
fn the_blob_has_the_documented_offsets() {
    // The jump to the target ends the entry stub, the call to it is the wrap stub's, whose return address is 0x159.
    assert_eq!(&BLOB[0x7f..0x82], &[0x41, 0xFF, 0x22]);
    assert_eq!(&BLOB[0x156..0x159], &[0x41, 0xFF, 0x12]);
    // The two pointer slots are empty in the blob and the function table (relative to the blob) is filled.
    assert!(BLOB[ENTER_AT..LEAVE_AT + 8].iter().all(|&b| b == 0));
    let table: Vec<u32> = BLOB[RUNTIME_FUNCTIONS_AT..]
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(table, [0, 0x7f, 0x1b0, 0x90, 0x19a, 0x1b8]);
    assert_eq!(WRAP_AT, 0x90);
    // The stubs read the site's target at offset 0.
    assert_eq!(std::mem::offset_of!(Site, target), 0);
}

// ---------------------------------------------------------------------------------------------------------
// Rules

#[test]
fn the_rules_hash_is_the_agreed_constant() {
    let rules = parse_rules(RULES).unwrap();
    assert_eq!(rules.len(), RULES_COUNT);
    assert_eq!(
        hash_rules(&rules),
        RULES_HASH,
        "got {:016x}",
        hash_rules(&rules)
    );
    assert_eq!(rules_hash(), RULES_HASH);
    // Macro name, NUL, each argument and a NUL (computed outside this crate for the sample).
    let sample = parse_rules("// c\n\nCT_SKIP(\"a\")\n  CT_HR_MOD( \"m\" , \"p\" )\n").unwrap();
    assert_eq!(sample.len(), 2);
    assert_eq!(hash_rules(&sample), 0xa0d0_2896_c340_0acb);
}

#[test]
fn malformed_rules_are_refused() {
    for bad in [
        "CT_SKIP(a)",
        "CT_SKIP(\"a\"",
        "skip(\"a\")",
        "CT_SKIP \"a\"",
        "CT_SKIP(\"a\" \"b\")",
        "CT_SKIP(\"a\\n\")",
        "CT_HR_MOD(\"a\",)",
        "CT_()",
        // Argument counts are checked per macro, and a macro of another build is refused at open.
        "CT_HR_MOD(\"a\")",
        "CT_SKIP(\"a\", \"b\")",
        "CT_SKIP()",
        "CT_UNKNOWN(\"a\")",
    ] {
        assert!(parse_rules(bad).is_err(), "{bad}");
    }
}

#[test]
fn the_ten_probes_classify_as_on_the_other_stack() {
    use Class::*;
    use Decision::*;
    // The other stack's test asserts the same table.
    let probes: [(&str, &str, Decision); 10] = [
        ("kernel32.dll", "EnterCriticalSection", Skip),
        ("api-ms-win-crt-string-l1-1-0.dll", "strcpy", Skip),
        ("ucrtbase.dll", "_setjmp", Entry),
        ("ucrtbase.dll", "snprintf", Entry),
        ("kernel32.dll", "ExitProcess", Entry),
        ("kernel32.dll", "WaitForSingleObject", Wrap(Void)),
        ("xgameruntime.dll", "XTaskQueueDispatch", Wrap(Bool)),
        ("xgameruntime.dll", "XUserAddAsync", Wrap(Hr)),
        ("xgameruntime.dll", "XUserCompare", Wrap(Ptr)),
        ("d3d12.dll", "D3D12CreateDevice", Wrap(Hr)),
    ];
    for (module, function, want) in probes {
        assert_eq!(classify(module, function), want, "{module}!{function}");
    }
    // Precedence: skip, then entry, then the class; an ordinal has no name to match.
    assert_eq!(classify("kernel32.dll", "CreateFileW"), Wrap(Ptr));
    assert_eq!(classify("kernel32.dll", "#12"), Wrap(Ptr));
    assert_eq!(
        classify("D3D12.dll", "D3D12CreateDevice"),
        Wrap(Ptr),
        "modules are matched lower-case"
    );
}

// ---------------------------------------------------------------------------------------------------------
// The trace file

#[derive(Debug, Clone)]
struct Rec {
    seq: u64,
    tid: u64,
    kind: char,
    /// The fields after the kind.
    f: Vec<String>,
}

fn is_dec(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_hex_after(s: &str, prefix: &str, digits: Option<usize>) -> bool {
    s.strip_prefix(prefix).is_some_and(|h| {
        !h.is_empty()
            && digits.is_none_or(|n| h.len() == n)
            && h.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// `main`, `?`, or `<lower-case name>+0x<hex>`.
fn is_address(s: &str, allow_main: bool) -> bool {
    if s == "?" || (allow_main && s == "main") {
        return true;
    }
    s.split_once('+').is_some_and(|(name, off)| {
        !name.is_empty()
            && !name.bytes().any(|b| b.is_ascii_uppercase() || b == b'\t')
            && is_hex_after(off, "0x", None)
    })
}

fn is_ret(s: &str) -> bool {
    matches!(s, "-" | "b:0" | "b:1" | "p:0" | "p:1" | "p:-1")
        || is_hex_after(s, "hr:0x", Some(8))
        || is_hex_after(s, "u:0x", Some(8))
}

/// The format of one non-comment line, as a regular expression would say it; `None` if it does not match.
fn parse_line(line: &str) -> Option<Rec> {
    let p: Vec<&str> = line.split('\t').collect();
    if p.len() < 5 || !is_dec(p[0]) || !is_dec(p[1]) || p[2].len() != 1 {
        return None;
    }
    let ok = match p[2] {
        "T" => p.len() == 5 && is_address(p[3], true) && is_dec(p[4]),
        "C" | "E" => {
            p.len() == 6
                && p[3]
                    .split_once('!')
                    .is_some_and(|(m, f)| !m.is_empty() && !f.is_empty())
                && is_address(p[4], false)
                && ["shim", "hle", "host", "unimpl"].contains(&p[5])
        }
        "R" => p.len() == 5 && is_dec(p[3]) && is_ret(p[4]),
        _ => false,
    };
    ok.then(|| Rec {
        seq: p[0].parse().unwrap(),
        tid: p[1].parse().unwrap(),
        kind: p[2].chars().next().unwrap(),
        f: p[3..].iter().map(|s| s.to_string()).collect(),
    })
}

fn is_comment(line: &str) -> bool {
    let l = line.strip_prefix("# ").unwrap_or("\0");
    l == "truncated"
        || l.strip_prefix("title-bound ")
            .is_some_and(|d| !d.is_empty() && !d.contains(' '))
        || l.strip_prefix("dropped ").is_some_and(is_dec)
        || l.strip_prefix("leonida-call-trace 1 stack=leonida-hle rules=")
            .is_some_and(|h| is_hex_after(h, "", Some(16)))
        || l.strip_prefix("leonida-call-trace 1 stack=gta6rt rules=")
            .is_some()
}

/// The complete lines of a trace file: cut at the first NUL (the unwritten end; a read of a file that is being
/// written can also show a gap of NULs mid-file when it copies a page before its last line is written and the next
/// page after, and everything before the first NUL is whole), a partial last line dropped.
fn file_lines(path: &std::path::Path) -> Vec<String> {
    let mut bytes = std::fs::read(path).unwrap();
    if let Some(end) = bytes.iter().position(|&b| b == 0) {
        bytes.truncate(end);
    }
    if bytes.last().is_some_and(|&b| b != b'\n') {
        let cut = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        bytes.truncate(cut);
    }
    String::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn records_of(lines: &[String]) -> Vec<Rec> {
    lines
        .iter()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            parse_line(l).unwrap_or_else(|| panic!("a line that does not match the format: {l:?}"))
        })
        .collect()
}

/// A call and, if it returned, its return record.
#[derive(Debug)]
struct Call {
    c: Rec,
    r: Option<Rec>,
}

/// The `C` and `E` records whose name starts with `prefix`, with their `R` records joined by call-seq.
fn calls_in(recs: &[Rec], prefix: &str) -> Vec<Call> {
    let returns: HashMap<u64, &Rec> = recs
        .iter()
        .filter(|r| r.kind == 'R')
        .map(|r| (r.f[0].parse().unwrap(), r))
        .collect();
    recs.iter()
        .filter(|r| (r.kind == 'C' || r.kind == 'E') && r.f[0].starts_with(prefix))
        .map(|c| Call {
            c: c.clone(),
            r: returns.get(&c.seq).map(|r| (*r).clone()),
        })
        .collect()
}

fn exe_range() -> (usize, usize) {
    // SAFETY: the base of our own image: its DOS header points at the NT headers, whose SizeOfImage is at +0x50.
    unsafe {
        let base = GetModuleHandleW(std::ptr::null()) as usize;
        let nt = base + (*((base + 0x3c) as *const u32)) as usize;
        (base, *((nt + 0x50) as *const u32) as usize)
    }
}

fn trace_path() -> &'static std::path::Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("leonida_ct_{}_{nanos}.trace", std::process::id()))
    })
}

/// Opens the process-wide trace (deleted when the process ends) and makes the test binary the title's `game`.
fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // Not the production 10 ms: these tests share one trace and must not lose a record to a slow machine.
        LOCK_WAIT_MS.store(10_000, Ordering::Relaxed);
        open(trace_path(), 4096 << 20, true).unwrap();
        let (base, size) = exe_range();
        add_module("game", base, size);
    });
}

/// The process-wide trace as it is now. Not read with the writer's lock held: a record waits only 10 ms for it.
fn global_lines() -> Vec<String> {
    file_lines(trace_path())
}

/// The highest seq written so far: a test counts only the lines after the one it saw before its run, because
/// Windows reuses thread ids quickly and an earlier thread may have had the same one.
fn max_seq() -> u64 {
    records().last().map_or(0, |r| r.seq)
}

/// The `T` lines of a thread after `since`, found by what identifies it: id and creation time.
fn t_lines(recs: &[Rec], since: u64, tid: u64, created: u64) -> Vec<&Rec> {
    recs.iter()
        .filter(|r| r.kind == 'T' && r.seq > since && r.tid == tid && r.f[1] == created.to_string())
        .collect()
}

fn records() -> Vec<Rec> {
    records_of(&global_lines())
}

fn thunk(target: usize, module: &str, function: &str) -> usize {
    init();
    let at = wrap(target, module, function, Bind::Hle);
    seal().unwrap();
    assert_ne!(at, target, "{module}!{function} was not wrapped");
    at
}

// ---------------------------------------------------------------------------------------------------------
// Targets

#[inline(never)]
extern "system" fn ints(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
    i: u64,
    j: u64,
    k: u64,
    l: u64,
    m: u64,
    n: u64,
    o: u64,
    p: u64,
    q: u64,
    r: u64,
    s: u64,
    t: u64,
) -> u64 {
    unsafe { SetLastError(1234) };
    a + 2 * b
        + 3 * c
        + 4 * d
        + 5 * e
        + 6 * f
        + 7 * g
        + 8 * h
        + 9 * i
        + 10 * j
        + 11 * k
        + 12 * l
        + 13 * m
        + 14 * n
        + 15 * o
        + 16 * p
        + 17 * q
        + 18 * r
        + 19 * s
        + 20 * t
}
type Ints = extern "system" fn(
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
) -> u64;

#[inline(never)]
extern "system" fn floats(a: f64, b: f32, c: f64, d: f64, e: f64, f: f32) -> f64 {
    a + b as f64 * 2.0 + c * 3.0 + d * 4.0 + e * 5.0 + f as f64 * 6.0
}
type Floats = extern "system" fn(f64, f32, f64, f64, f64, f32) -> f64;

#[repr(C)]
#[derive(Debug, PartialEq)]
struct Big {
    a: u64,
    b: u64,
    c: u64,
}
#[inline(never)]
extern "system" fn big(x: u64, y: u64) -> Big {
    Big {
        a: x,
        b: y,
        c: x ^ y,
    }
}
type BigFn = extern "system" fn(u64, u64) -> Big;

#[inline(never)]
extern "system" fn last_error() -> u64 {
    u64::from(unsafe { GetLastError() })
}

#[inline(never)]
extern "system-unwind" fn thrower(x: u64) -> u64 {
    if x == 7 {
        panic!("through the stub")
    }
    x
}

/// The return address this function is called from, as the unwinder sees it (the entry stub leaves no frame).
#[inline(never)]
extern "system" fn caller_seen() -> usize {
    let mut frames = [std::ptr::null_mut::<c_void>(); 1];
    // SAFETY: one frame into a one-element array.
    unsafe { RtlCaptureStackBackTrace(1, 1, frames.as_mut_ptr(), std::ptr::null_mut()) };
    frames[0] as usize
}

static RETURNS: AtomicU64 = AtomicU64::new(0);
#[inline(never)]
extern "system" fn returns() -> u64 {
    RETURNS.load(Ordering::SeqCst)
}

/// Not `returns`: the class test sets `RETURNS` while this one runs.
#[inline(never)]
extern "system" fn five() -> u64 {
    5
}

static INNER: AtomicUsize = AtomicUsize::new(0);
#[inline(never)]
extern "system" fn outer(x: u64) -> u64 {
    // SAFETY: the address of a thunk for `returns`.
    let inner: extern "system" fn() -> u64 =
        unsafe { std::mem::transmute(INNER.load(Ordering::SeqCst)) };
    inner() + x
}

#[inline(never)]
extern "system" fn bump(x: u64) -> u64 {
    x + 1
}

fn addr<F>(f: F) -> usize
where
    F: Copy,
{
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
    // SAFETY: a function pointer, same size as usize.
    unsafe { std::mem::transmute_copy(&f) }
}

fn game(address: usize) -> String {
    let mut b = Buf::new();
    b.address(address);
    String::from_utf8(b.bytes().to_vec()).unwrap()
}

// ---------------------------------------------------------------------------------------------------------
// The common stub

/// Both stubs against 20 integer arguments, float arguments and a struct return; the last error both ways.
#[test]
fn arguments_returns_and_last_error_pass_through_both_stubs() {
    init();
    // The wrap stub, and the entry stub (a name the rules mark entry-only).
    for (module, function, wrapped) in [
        ("ct_args.dll", "plain", true),
        ("ct_args.dll", "setjmp", false),
    ] {
        let name = format!("{module}!{function}");
        let f: Ints = unsafe { std::mem::transmute(thunk(addr(ints as Ints), module, function)) };
        let want = ints(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        );
        unsafe { SetLastError(0) };
        let got = f(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        );
        let after = unsafe { GetLastError() };
        assert_eq!(got, want, "{name}");
        assert_eq!(
            after, 1234,
            "{name}: the target's last error is the caller's"
        );

        let f: Floats = unsafe {
            std::mem::transmute(thunk(
                addr(floats as Floats),
                module,
                &format!("{function}_f"),
            ))
        };
        assert_eq!(
            f(1.5, 2.5, 3.5, 4.5, 5.5, 6.5),
            floats(1.5, 2.5, 3.5, 4.5, 5.5, 6.5),
            "{name}"
        );

        let f: BigFn = unsafe {
            std::mem::transmute(thunk(
                addr(big as BigFn),
                module,
                &format!("{function}_big"),
            ))
        };
        assert_eq!(f(5, 9), Big { a: 5, b: 9, c: 12 }, "{name}");

        // The caller's last error reaches the target untouched by the record.
        let f: extern "system" fn() -> u64 = unsafe {
            std::mem::transmute(thunk(
                addr(last_error as extern "system" fn() -> u64),
                module,
                &format!("{function}_e"),
            ))
        };
        unsafe { SetLastError(4321) };
        assert_eq!(f(), 4321, "{name}");

        let recs = records();
        let seen = calls_in(&recs, &format!("{module}!{function}"));
        let seen: Vec<&Call> = seen.iter().filter(|c| c.c.f[0] == name).collect();
        assert_eq!(seen.len(), 1, "{name}");
        let call = seen[0];
        assert_eq!(call.c.kind, if wrapped { 'C' } else { 'E' });
        assert_eq!(
            call.r.is_some(),
            wrapped,
            "entry-only calls have no R record"
        );
        assert!(call.c.f[1].starts_with("game+0x"), "{:?}", call.c.f);
        assert_eq!(call.c.f[2], "hle");
        if let Some(r) = &call.r {
            assert_eq!(r.f, [call.c.seq.to_string(), "p:1".to_string()]);
            assert_eq!(r.tid, call.c.tid);
            assert!(r.seq > call.c.seq);
        }
    }
}

/// The entry stub leaves no frame: the callee sees the title's return address, and the line names it.
#[test]
fn the_entry_stub_leaves_the_real_return_address() {
    init();
    let f: extern "system" fn() -> usize = unsafe {
        std::mem::transmute(thunk(
            addr(caller_seen as extern "system" fn() -> usize),
            "ct_entry.dll",
            "ExitThread",
        ))
    };
    #[inline(never)]
    fn call_site(f: extern "system" fn() -> usize) -> usize {
        std::hint::black_box(f())
    }
    let seen = call_site(f);
    let (base, size) = exe_range();
    assert!(
        seen > base && seen - base < size,
        "{seen:#x} is in the test binary"
    );
    let recs = records();
    let calls = calls_in(&recs, "ct_entry.dll!ExitThread");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].c.kind, 'E');
    assert_eq!(
        calls[0].c.f[1],
        game(seen),
        "the line's caller is the callee's return address"
    );
    // And it is inside `call_site`, which made the call.
    let here = call_site as *const () as usize;
    assert!(seen > here && seen - here < 0x200, "{seen:#x} vs {here:#x}");
}

#[test]
fn a_wrap_line_names_its_caller() {
    init();
    let f: extern "system" fn(u64) -> u64 = unsafe {
        std::mem::transmute(thunk(
            addr(bump as extern "system" fn(u64) -> u64),
            "ct_caller.dll",
            "bump",
        ))
    };
    #[inline(never)]
    fn call_site(f: extern "system" fn(u64) -> u64) -> u64 {
        std::hint::black_box(f(1))
    }
    assert_eq!(call_site(f), 2);
    let recs = records();
    let calls = calls_in(&recs, "ct_caller.dll!bump");
    assert_eq!(calls.len(), 1);
    let caller = &calls[0].c.f[1];
    let rva = usize::from_str_radix(caller.strip_prefix("game+0x").unwrap(), 16).unwrap();
    let (base, _) = exe_range();
    let here = call_site as *const () as usize - base;
    assert!(rva > here && rva - here < 0x200, "{caller} vs {here:#x}");
}

/// A panic through both stubs: the wrap stub's call has no R record, later calls are recorded normally.
#[test]
fn a_panic_through_the_stubs_leaves_a_call_without_a_return() {
    init();
    for (function, wrapped) in [("unwind", true), ("RaiseException", false)] {
        let f: extern "system-unwind" fn(u64) -> u64 = unsafe {
            std::mem::transmute(thunk(
                addr(thrower as extern "system-unwind" fn(u64) -> u64),
                "ct_panic.dll",
                function,
            ))
        };
        let result = std::panic::catch_unwind(|| f(7));
        assert!(result.is_err());
        assert_eq!(f(3), 3);
        let recs = records();
        let calls = calls_in(&recs, &format!("ct_panic.dll!{function}"));
        assert_eq!(calls.len(), 2, "{function}");
        assert!(calls[0].r.is_none(), "the call that unwound has no R");
        assert_eq!(
            calls[1].r.is_some(),
            wrapped,
            "{function}: the next call is recorded as usual"
        );
    }
}

#[test]
fn nested_calls_nest() {
    init();
    let inner = thunk(
        addr(five as extern "system" fn() -> u64),
        "ct_nest.dll",
        "inner",
    );
    INNER.store(inner, Ordering::SeqCst);
    let outer_f: extern "system" fn(u64) -> u64 = unsafe {
        std::mem::transmute(thunk(
            addr(outer as extern "system" fn(u64) -> u64),
            "ct_nest.dll",
            "outer",
        ))
    };
    assert_eq!(outer_f(2), 7);
    let recs = records();
    let tid = u64::from(unsafe { GetCurrentThreadId() });
    let mine: Vec<&Rec> = recs
        .iter()
        .filter(|r| {
            r.tid == tid
                && r.f
                    .first()
                    .is_some_and(|f| f.starts_with("ct_nest.dll!") || r.kind == 'R')
        })
        .collect();
    let order: Vec<(char, String)> = mine.iter().map(|r| (r.kind, r.f[0].clone())).collect();
    let outer_seq = mine
        .iter()
        .find(|r| r.f[0] == "ct_nest.dll!outer")
        .unwrap()
        .seq;
    let inner_seq = mine
        .iter()
        .find(|r| r.f[0] == "ct_nest.dll!inner")
        .unwrap()
        .seq;
    assert!(inner_seq > outer_seq);
    // C outer, C inner, R inner, R outer: the two R records name their own call.
    let mut kinds = Vec::new();
    for r in recs.iter().filter(|r| r.tid == tid && r.seq >= outer_seq) {
        match r.kind {
            'C' if r.f[0].starts_with("ct_nest.dll!") => kinds.push(format!("C {}", r.f[0])),
            'R' if r.f[0] == inner_seq.to_string() => kinds.push("R inner".to_string()),
            'R' if r.f[0] == outer_seq.to_string() => {
                kinds.push("R outer".to_string());
                break;
            }
            _ => {}
        }
    }
    assert_eq!(
        kinds,
        [
            "C ct_nest.dll!outer",
            "C ct_nest.dll!inner",
            "R inner",
            "R outer"
        ],
        "{order:?}"
    );
}

// ---------------------------------------------------------------------------------------------------------
// What is wrapped

#[test]
fn skipped_and_data_imports_are_returned_unchanged() {
    init();
    let f = addr(bump as extern "system" fn(u64) -> u64);
    assert_eq!(
        wrap(f, "kernel32.dll", "EnterCriticalSection", Bind::Host),
        f,
        "CT_SKIP"
    );
    assert_eq!(
        wrap(f, "kernel32.dll", "my_chkstk_helper", Bind::Host),
        f,
        "CT_SKIP_HAS"
    );
    assert_eq!(
        wrap(f, "API-MS-WIN-CRT-STRING-L1-1-0.DLL", "strcpy", Bind::Host),
        f,
        "CT_SKIP_MODULE"
    );
    static DATA: [u64; 4] = [1, 2, 3, 4];
    let data = DATA.as_ptr() as usize;
    assert_eq!(
        wrap(data, "ct_data.dll", "SomeDataExport", Bind::Host),
        data,
        "not on an executable page"
    );
    assert_eq!(wrap(0, "ct_data.dll", "Null", Bind::Hle), 0);
}

#[test]
fn return_values_are_classified_and_never_written_raw() {
    init();
    let f = addr(returns as extern "system" fn() -> u64);
    let want: [(&str, &str, u64, &str); 17] = [
        ("ct_class.dll", "Ptr", 0, "p:0"),
        ("ct_class.dll", "Ptr", 0xdead_beef_0000_1000, "p:1"),
        ("ct_class.dll", "Ptr", 1, "p:1"),
        ("ct_class.dll", "Ptr", u64::MAX, "p:-1"),
        ("ct_class.dll", "Ptr", 0xFFFF_FFFF, "p:-1"),
        ("ct_class.dll", "Ptr", 0x1_FFFF_FFFF, "p:1"),
        ("ct_class.dll", "Ptr", 0xFFFF_FFFF_0000_0000, "p:1"),
        ("ct_class.dll", "Ptr", 0x7ff6_1234_5678_9abc, "p:1"),
        (
            "xgameruntime.dll",
            "XGameRuntimeInitialize",
            0xdead_beef_8007_000e,
            "hr:0x8007000e",
        ),
        (
            "xgameruntime.dll",
            "XUserAddAsync",
            0x1_0000_0000,
            "hr:0x00000000",
        ),
        (
            "xgameruntime.dll",
            "XTaskQueueDispatch",
            0xdead_beef_ffff_ff00,
            "b:0",
        ),
        (
            "xgameruntime.dll",
            "XTaskQueueDispatch",
            0xdead_beef_ffff_ff01,
            "b:1",
        ),
        ("xgameruntime.dll", "XUserIsStoreUser", 0x100, "b:0"),
        ("kernel32.dll", "WaitForSingleObject", 0x102, "-"),
        ("kernel32.dll", "WaitForMultipleObjects", u64::MAX, "-"),
        ("xgameruntime.dll", "XUserCompare", 0x8000_4005, "p:1"),
        (
            "d3d12.dll",
            "D3D12CreateDevice",
            0x887a_0005,
            "hr:0x887a0005",
        ),
    ];
    for (module, function, value, _) in want {
        let at = thunk(f, module, function);
        RETURNS.store(value, Ordering::SeqCst);
        let g: extern "system" fn() -> u64 = unsafe { std::mem::transmute(at) };
        assert_eq!(g(), value, "the caller gets the raw value");
    }
    // One read of the file: this thread's calls, in order, per site name.
    let recs = records();
    let tid = u64::from(unsafe { GetCurrentThreadId() });
    let mut seen: HashMap<String, usize> = HashMap::new();
    for (module, function, value, text) in want {
        let name = format!("{module}!{function}");
        let nth = seen.entry(name.clone()).or_insert(0);
        let call = recs
            .iter()
            .filter(|r| r.kind == 'C' && r.tid == tid && r.f[0] == name)
            .nth(*nth)
            .unwrap();
        *nth += 1;
        let ret = recs
            .iter()
            .find(|r| r.kind == 'R' && r.f[0] == call.seq.to_string())
            .unwrap();
        assert_eq!(ret.f[1], text, "{name} returning {value:#x}");
    }
    // A u32 class (no rule uses it yet) writes the low 32 bits and nothing of the high half.
    let site: &'static Site = Box::leak(Box::new(Site {
        target: f,
        wrap: true,
        class: Class::U32,
        bind: Bind::Host,
        name: "ct_class.dll!U32".into(),
    }));
    let at = emit_thunk(site, COMMON.load(Ordering::SeqCst) + WRAP_AT).unwrap();
    seal().unwrap();
    RETURNS.store(0xabcd_ef01_2345_6789, Ordering::SeqCst);
    let g: extern "system" fn() -> u64 = unsafe { std::mem::transmute(at) };
    g();
    let recs = records();
    let calls = calls_in(&recs, "ct_class.dll!U32");
    assert_eq!(calls[0].r.as_ref().unwrap().f[1], "u:0x23456789");
}

#[test]
fn an_unimplemented_import_is_traced_at_entry_with_bind_unimpl() {
    init();
    // A stub in an unsealed block is code all the same.
    let target = addr(bump as extern "system" fn(u64) -> u64);
    let at = wrap(target, "ct_unimpl.dll", "Missing", Bind::Unimpl);
    seal().unwrap();
    assert_ne!(at, target);
    // SAFETY: a thunk to the entry stub, which jumps on to `bump`.
    let g: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(at) };
    assert_eq!(g(4), 5);
    let recs = records();
    let calls = calls_in(&recs, "ct_unimpl.dll!Missing");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].c.kind, 'E');
    assert_eq!(calls[0].c.f[2], "unimpl");
    assert!(calls[0].r.is_none());
}

// ---------------------------------------------------------------------------------------------------------
// The file

#[test]
fn the_header_and_title_bound_lines() {
    init();
    note_title_bound("CT_Title.DLL");
    note_title_bound("ct_title.dll");
    let lines = global_lines();
    assert_eq!(
        lines[0],
        format!("# leonida-call-trace 1 stack=leonida-hle rules={RULES_HASH:016x}")
    );
    assert_eq!(
        lines
            .iter()
            .filter(|l| *l == "# title-bound ct_title.dll")
            .count(),
        1
    );
    assert!(
        lines
            .iter()
            .filter(|l| l.starts_with('#'))
            .all(|l| is_comment(l))
    );
}

#[test]
fn the_main_thread_and_other_threads_have_a_t_line() {
    init();
    let f = thunk(
        addr(bump as extern "system" fn(u64) -> u64),
        "ct_thread.dll",
        "bump",
    );
    let run = move |main: bool| {
        std::thread::spawn(move || {
            if main {
                mark_main_thread();
            }
            // SAFETY: a thunk of `bump`.
            let g: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(f) };
            g(1);
            g(2);
            (u64::from(unsafe { GetCurrentThreadId() }), thread_created())
        })
        .join()
        .unwrap()
    };
    // One run after the other: the second thread may well have the first one's id.
    let before_main = max_seq();
    let main_thread = run(true);
    let before_other = max_seq();
    let other_thread = run(false);
    let recs = records();
    for ((tid, created), since, start) in [
        (main_thread, before_main, Some("main")),
        (other_thread, before_other, None),
    ] {
        let ts = t_lines(&recs, since, tid, created);
        assert_eq!(ts.len(), 1, "one T line for the thread");
        match start {
            Some(s) => assert_eq!(ts[0].f[0], s),
            // A Rust thread starts in the test binary's image, which is `game` here.
            None => assert!(is_address(&ts[0].f[0], false)),
        }
        let first = recs
            .iter()
            .find(|r| {
                r.seq > since
                    && r.tid == tid
                    && r.f.first().is_some_and(|f| f.starts_with("ct_thread.dll"))
            })
            .unwrap();
        assert!(
            ts[0].seq < first.seq,
            "T comes before the thread's first call"
        );
    }
}

/// Four threads cross a view boundary: seq strictly increasing in file order, one T per thread, all lines valid.
#[test]
fn four_threads_across_a_view_boundary() {
    init();
    let f = thunk(
        addr(bump as extern "system" fn(u64) -> u64),
        "ct_mt.dll",
        "bump",
    );
    const CALLS: u64 = 16_000;
    let before = max_seq();
    let threads: Vec<(u64, u64)> = (0..4)
        .map(|_| {
            std::thread::spawn(move || {
                // SAFETY: a thunk of `bump`.
                let g: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(f) };
                for i in 0..CALLS {
                    assert_eq!(g(i), i + 1);
                }
                (u64::from(unsafe { GetCurrentThreadId() }), thread_created())
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect();
    assert!(
        WRITER.lock().unwrap().as_ref().unwrap().view_index >= 1,
        "the calls above are more than one view of lines"
    );
    let lines = global_lines();
    assert!(
        lines
            .iter()
            .filter(|l| l.starts_with('#'))
            .all(|l| is_comment(l))
    );
    let recs = records_of(&lines);
    assert!(
        recs.windows(2).all(|w| w[0].seq < w[1].seq),
        "seq strictly increasing in file order"
    );
    assert_eq!(recs[0].seq, 1);
    for (tid, created) in threads {
        assert_eq!(t_lines(&recs, before, tid, created).len(), 1);
    }
    let calls = calls_in(&recs, "ct_mt.dll!bump");
    assert_eq!(calls.len() as u64, 4 * CALLS);
    assert!(calls.iter().all(|c| c.c.seq > before));
    assert!(
        calls
            .iter()
            .all(|c| c.r.as_ref().is_some_and(|r| r.tid == c.c.tid))
    );
}

// ---------------------------------------------------------------------------------------------------------
// Children: a process of their own

fn child(
    name: &str,
    envs: &[(&str, &std::path::Path)],
    max_mb: Option<&str>,
) -> std::process::Output {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--exact",
        &format!("call_trace::tests::child_{name}"),
        "--nocapture",
    ])
    .env("LEONIDA_CT_CHILD", name)
    .env_remove(ENV_PATH)
    .env_remove(ENV_MAX_MB);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    if let Some(mb) = max_mb {
        cmd.env(ENV_MAX_MB, mb);
    }
    cmd.output().unwrap()
}

fn in_child(name: &str) -> bool {
    std::env::var("LEONIDA_CT_CHILD").is_ok_and(|v| v == name)
}

fn ran(out: &std::process::Output, name: &str) -> String {
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        text.contains(&format!("child_{name}-reached-the-end")),
        "child {name}: {text} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    text
}

#[test]
fn child_off() {
    if !in_child("off") {
        return;
    }
    assert!(!open_from_env().unwrap(), "unset: no trace");
    let f = addr(bump as extern "system" fn(u64) -> u64);
    assert_eq!(wrap(f, "kernel32.dll", "CreateFileW", Bind::Hle), f);
    assert_eq!(wrap(f, "ct.dll", "Missing", Bind::Unimpl), f);
    note_title_bound("ct.dll");
    seal().unwrap();
    assert!(!enabled());
    assert_eq!(thunk_blocks(), 0, "no thunk block with the switch unset");
    assert_eq!(COMMON.load(Ordering::SeqCst), 0, "no stub installed");
    println!("child_off-reached-the-end");
}

#[test]
fn child_refuse() {
    if !in_child("refuse") {
        return;
    }
    let path = PathBuf::from(std::env::var_os(ENV_PATH).unwrap());
    let error = open_from_env().unwrap_err().to_string();
    assert!(error.contains("cannot create"), "{error}");
    assert!(!error.contains('\n'), "one line");
    assert!(!enabled());
    let f = addr(bump as extern "system" fn(u64) -> u64);
    assert_eq!(wrap(f, "kernel32.dll", "CreateFileW", Bind::Hle), f);
    assert_eq!(std::fs::read(&path).unwrap(), b"keep me");
    println!("child_refuse-reached-the-end");
}

#[test]
fn the_switch_unset_changes_nothing_and_an_existing_file_is_refused() {
    let off = child("off", &[], None);
    ran(&off, "off");
    assert!(off.status.success());

    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("existing.trace");
    std::fs::write(&existing, b"keep me").unwrap();
    let refused = child("refuse", &[(ENV_PATH, &existing)], None);
    ran(&refused, "refuse");
    assert!(refused.status.success());
    assert_eq!(
        std::fs::read(&existing).unwrap(),
        b"keep me",
        "the existing file is untouched"
    );
}

#[inline(never)]
extern "system" fn die(_x: u64) -> u64 {
    // SAFETY: ends the (child) process.
    unsafe { TerminateProcess(GetCurrentProcess(), 77) };
    0
}

#[test]
fn child_kill() {
    if !in_child("kill") {
        return;
    }
    assert!(open_from_env().unwrap());
    let (base, size) = exe_range();
    add_module("game", base, size);
    let good: extern "system" fn(u64) -> u64 = unsafe {
        std::mem::transmute(wrap(
            addr(bump as extern "system" fn(u64) -> u64),
            "ct_kill.dll",
            "good",
            Bind::Hle,
        ))
    };
    let bad: extern "system" fn(u64) -> u64 = unsafe {
        std::mem::transmute(wrap(
            addr(die as extern "system" fn(u64) -> u64),
            "ct_kill.dll",
            "die",
            Bind::Hle,
        ))
    };
    seal().unwrap();
    for i in 0..3 {
        good(i);
    }
    bad(1);
    unreachable!("the target ended the process");
}

/// A process that dies inside a wrapped target leaves every earlier line and the open call.
#[test]
fn a_killed_process_leaves_its_lines_and_the_open_call() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kill.trace");
    let out = child("kill", &[(ENV_PATH, &path)], None);
    assert_eq!(
        out.status.code(),
        Some(77),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let lines = file_lines(&path);
    assert!(lines[0].starts_with("# leonida-call-trace 1 stack=leonida-hle rules="));
    assert!(
        lines
            .iter()
            .filter(|l| l.starts_with('#'))
            .all(|l| is_comment(l))
    );
    let recs = records_of(&lines);
    let good = calls_in(&recs, "ct_kill.dll!good");
    assert_eq!(good.len(), 3);
    assert!(good.iter().all(|c| c.r.is_some()));
    let bad = calls_in(&recs, "ct_kill.dll!die");
    assert_eq!(bad.len(), 1);
    assert!(
        bad[0].r.is_none(),
        "the call that ended the process is open"
    );
    assert_eq!(recs.iter().filter(|r| r.kind == 'T').count(), 1);
    assert_eq!(
        recs.last().unwrap().seq,
        bad[0].c.seq,
        "nothing after the open call"
    );
}

/// The cap hits between `wrap` and `seal` (a late bind while title threads run): the thunks must still be sealed
/// and callable, and record nothing.
#[test]
fn child_seal() {
    if !in_child("seal") {
        return;
    }
    assert!(open_from_env().unwrap());
    let (base, size) = exe_range();
    add_module("game", base, size);
    let bump_fn = addr(bump as extern "system" fn(u64) -> u64);
    let call = |at: usize, x: u64| {
        // SAFETY: a thunk of `bump`.
        let g: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(at) };
        g(x)
    };
    let driver = wrap(bump_fn, "ct_seal.dll", "driver", Bind::Hle);
    seal().unwrap();
    // Made before the cap, not sealed yet.
    let early = wrap(bump_fn, "ct_seal.dll", "early", Bind::Hle);
    assert_ne!(early, bump_fn);
    let mut i = 0;
    while enabled() {
        assert_eq!(call(driver, i), i + 1);
        i += 1;
        assert!(i < 200_000, "1 MiB is filled long before");
    }
    assert!(!enabled(), "the cap stopped the recording");
    // Made after it.
    let late = wrap(bump_fn, "ct_seal.dll", "late", Bind::Hle);
    assert_ne!(late, bump_fn, "installed: thunks are still made");
    seal().unwrap();
    assert_eq!(call(early, 10), 11);
    assert_eq!(call(late, 20), 21);
    let writes = records_of(&file_lines(&PathBuf::from(
        std::env::var_os(ENV_PATH).unwrap(),
    )));
    assert!(calls_in(&writes, "ct_seal.dll!early").is_empty());
    assert!(calls_in(&writes, "ct_seal.dll!late").is_empty());
    println!("child_seal-reached-the-end");
}

#[test]
fn a_cap_between_wrap_and_seal_leaves_callable_thunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seal.trace");
    let out = child("seal", &[(ENV_PATH, &path)], Some("1"));
    ran(&out, "seal");
    assert!(out.status.success());
    let lines = file_lines(&path);
    assert_eq!(lines.iter().filter(|l| *l == "# truncated").count(), 1);
}

#[test]
fn an_unusable_rules_text_is_an_error() {
    assert!(build_rules("CT_HR_MOD(\"a\")").is_err());
    assert!(build_rules("CT_NOPE(\"a\")").is_err());
    assert!(build_rules(RULES).is_ok());
}

/// The unwinder does not take the entry stub's final `jmp [r10]` for an epilogue: the function range ends before
/// it, so a walk of a thread stopped there uses the leaf rule (the return address is at RSP).
#[test]
fn the_entry_stub_s_unwind_range_ends_before_its_jump() {
    init();
    let stub = COMMON.load(Ordering::SeqCst);
    let lookup = |at: usize| {
        let mut image = 0u64;
        // SAFETY: a lookup of an address of ours; no history table.
        unsafe { RtlLookupFunctionEntry(at as u64, &mut image, std::ptr::null_mut()) }
    };
    assert!(
        lookup(stub + 0x7F).is_null(),
        "the jump is outside the range"
    );
    let entry = lookup(stub + 0x7E);
    assert!(
        !entry.is_null(),
        "the instruction before it is the entry function"
    );
    // SAFETY: a non-null entry points at the table written by `install_common`.
    let (begin, end) = unsafe { ((*entry).BeginAddress, (*entry).EndAddress) };
    assert_eq!((begin, end), (0, 0x7F));
    // The wrap stub is unchanged.
    assert!(!lookup(stub + WRAP_AT).is_null());
}

/// A thread of the title may be suspended inside a record function with the writer lock held. In a process of its
/// own, the lock is held from the test: the record of another thread is given up within a few milliseconds, and
/// the next record that gets the lock says so.
#[test]
fn child_drop() {
    if !in_child("drop") {
        return;
    }
    assert!(open_from_env().unwrap());
    let (base, size) = exe_range();
    add_module("game", base, size);
    let f = wrap(
        addr(bump as extern "system" fn(u64) -> u64),
        "ct_drop.dll",
        "bump",
        Bind::Hle,
    );
    seal().unwrap();
    let call = move |x: u64| {
        // SAFETY: a thunk of `bump`.
        let g: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(f) };
        g(x)
    };
    let held = WRITER.lock().unwrap();
    let started = Instant::now();
    let other = std::thread::spawn(move || call(5)).join().unwrap();
    let waited = started.elapsed();
    assert_eq!(other, 6, "the call itself goes on");
    assert!(
        waited < Duration::from_millis(500),
        "gave up after {waited:?}"
    );
    assert!(
        waited >= Duration::from_millis(5),
        "tried for a while: {waited:?}"
    );
    assert_eq!(DROPPED.load(Ordering::SeqCst), 1);
    drop(held);
    assert_eq!(call(7), 8);
    println!("child_drop-reached-the-end");
}

#[test]
fn a_held_writer_lock_costs_a_record_not_a_hang() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("drop.trace");
    let out = child("drop", &[(ENV_PATH, &path)], None);
    ran(&out, "drop");
    let lines = file_lines(&path);
    assert!(
        lines
            .iter()
            .filter(|l| l.starts_with('#'))
            .all(|l| is_comment(l))
    );
    let dropped = lines
        .iter()
        .position(|l| l == "# dropped 1")
        .expect("the drop is reported");
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("# dropped")).count(),
        1
    );
    let recs = records_of(&lines);
    let calls = calls_in(&recs, "ct_drop.dll!bump");
    assert_eq!(
        calls.len(),
        1,
        "the dropped call has no record, the later one does"
    );
    // The report comes before the record that took the lock.
    let first_record = lines.iter().position(|l| !l.starts_with('#')).unwrap();
    assert!(dropped < first_record);
    assert!(calls[0].r.is_some());
    // That thread had no T line yet (its first record was dropped): the line comes with the next one.
    assert_eq!(recs.iter().filter(|r| r.kind == 'T').count(), 1);
}

#[test]
fn child_cap() {
    if !in_child("cap") {
        return;
    }
    assert!(open_from_env().unwrap());
    let (base, size) = exe_range();
    add_module("game", base, size);
    let f: extern "system" fn(u64) -> u64 = unsafe {
        std::mem::transmute(wrap(
            addr(bump as extern "system" fn(u64) -> u64),
            "ct_cap.dll",
            "bump",
            Bind::Hle,
        ))
    };
    seal().unwrap();
    let mut stopped_at = None;
    for i in 0..60_000u64 {
        assert_eq!(f(i), i + 1, "calls go on after the cap");
        if stopped_at.is_none() && !enabled() {
            stopped_at = Some(i);
        }
    }
    assert!(stopped_at.is_some(), "1 MiB is filled by 60 000 calls");
    println!("child_cap-reached-the-end");
}

#[test]
fn the_size_cap_writes_truncated_once_and_stops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cap.trace");
    let out = child("cap", &[(ENV_PATH, &path)], Some("1"));
    ran(&out, "cap");
    let mut bytes = std::fs::read(&path).unwrap();
    while bytes.last() == Some(&0) {
        bytes.pop();
    }
    assert!(bytes.len() <= 1 << 20, "{} bytes", bytes.len());
    assert!(bytes.ends_with(b"# truncated\n"));
    let lines = file_lines(&path);
    assert_eq!(lines.iter().filter(|l| *l == "# truncated").count(), 1);
    assert_eq!(lines.last().unwrap(), "# truncated");
    let recs = records_of(&lines);
    assert!(recs.len() > 1000 && recs.windows(2).all(|w| w[0].seq < w[1].seq));
}
