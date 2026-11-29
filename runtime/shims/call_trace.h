// Import call trace: LEONIDA_CALL_TRACE=<path> writes one line per call the title makes through its import tables.
// The format and the rules are the ones leonida-hle writes, so the two traces can be compared.
//
// What is traced: every import slot of the main image and the title's DLLs, by import identity, whatever it binds to,
// except the CT_SKIP rules (tools/call_trace_rules.def, included below), data imports (a target that is not on a
// committed executable page) and imports bound to a title module (named once as `# title-bound <dll>`).
//
// Each traced import gets a 24-byte thunk (`mov r10, site; mov rax, stub; jmp rax`) and a Site. Two common stubs
// share one page (the bytes are in kBlob, with their offsets): the entry stub records the call and jumps to the
// target, so the target sees the real return address (setjmp, noreturn calls, variadics); the wrap stub keeps a frame,
// copies 16 stack-argument qwords, calls the target and records the return. Both are registered with
// RtlAddFunctionTable, so exceptions and stack walks pass through them. There is no shadow stack and no TLS: a
// longjmp or an exception past a wrap frame leaves a C line without its R.
//
// File: UTF-8, LF, TAB-separated, created new (an existing file is refused) and written through 4 MiB mapped views, so
// it survives the process dying, may end in NUL bytes and may end in a partial line.
//   # leonida-call-trace 1 stack=gta6rt rules=<16 hex>
//   # title-bound <dll>
//   # truncated
//   # dropped <count>                                    records given up on (writer lock held for 10 ms), cumulative
//   <seq> <tid> T <start> <created>                      a thread's first traced call
//   <seq> <tid> C <module>!<function> <caller> <bind>    call entered
//   <seq> <tid> R <call-seq> <ret>                       that call returned
//   <seq> <tid> E <module>!<function> <caller> <bind>    entry-only call, no R follows
// The file never holds a buffer, a string read from the title (apart from the import names of its own tables) or a raw
// return value: <ret> is a class (hr, u, b, p:0, p:1, p:-1) or `-`. It names no game data.
//
// With the switch unset nothing here runs: wrap() returns its target and no page, thunk or file is made.
// Everything shared lives in constant-initialised inline variables and plain-data thread_locals (no destructor, no
// block-scope static): this code runs on title threads under the loader, where a thread-exit registration with the
// shared C runtime makes the title abort.
#pragma once

#include <windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "call_trace_caller.h"

namespace rt::call_trace {

enum class Bind : uint8_t { Shim, Hle, Host, Unimpl };
enum class OpenResult { Off, On, Failed };

namespace detail {

// ---- rules -------------------------------------------------------------------------------------------------------

enum class Rk : uint8_t { Skip, SkipHas, SkipModule, Entry, EntryHas, Void, Bool, U32, Hr, HrMod, NotHr };
struct Rule {
    Rk kind;
    const char* macro;  // as written in the file, hashed with its arguments
    const char* a;
    const char* b;  // CT_HR_MOD's prefix, else null
};

#define CT_SKIP(n) {Rk::Skip, "CT_SKIP", n, nullptr},
#define CT_SKIP_HAS(n) {Rk::SkipHas, "CT_SKIP_HAS", n, nullptr},
#define CT_SKIP_MODULE(n) {Rk::SkipModule, "CT_SKIP_MODULE", n, nullptr},
#define CT_ENTRY(n) {Rk::Entry, "CT_ENTRY", n, nullptr},
#define CT_ENTRY_HAS(n) {Rk::EntryHas, "CT_ENTRY_HAS", n, nullptr},
#define CT_VOID(n) {Rk::Void, "CT_VOID", n, nullptr},
#define CT_BOOL(n) {Rk::Bool, "CT_BOOL", n, nullptr},
#define CT_U32(n) {Rk::U32, "CT_U32", n, nullptr},
#define CT_HR(n) {Rk::Hr, "CT_HR", n, nullptr},
#define CT_HR_MOD(m, p) {Rk::HrMod, "CT_HR_MOD", m, p},
#define CT_NOT_HR(n) {Rk::NotHr, "CT_NOT_HR", n, nullptr},
inline constexpr Rule kRules[] = {
#include "../../tools/call_trace_rules.def"
};
#undef CT_SKIP
#undef CT_SKIP_HAS
#undef CT_SKIP_MODULE
#undef CT_ENTRY
#undef CT_ENTRY_HAS
#undef CT_VOID
#undef CT_BOOL
#undef CT_U32
#undef CT_HR
#undef CT_HR_MOD
#undef CT_NOT_HR

constexpr bool same(const char* a, const char* b) {
    while (*a && *a == *b) ++a, ++b;
    return *a == *b;
}
constexpr bool starts(const char* s, const char* prefix) {
    while (*prefix && *s == *prefix) ++s, ++prefix;
    return *prefix == 0;
}
constexpr bool contains(const char* s, const char* part) {
    if (!*part) return true;
    for (; *s; ++s)
        if (starts(s, part)) return true;
    return false;
}

// FNV-1a 64 over each rule in file order: the macro name, a NUL, each argument, a NUL.
constexpr uint64_t rules_hash() {
    uint64_t h = 0xcbf29ce484222325ull;
    auto feed = [&h](const char* s) {
        for (; *s; ++s) h = (h ^ static_cast<unsigned char>(*s)) * 0x100000001b3ull;
        h = (h ^ 0u) * 0x100000001b3ull;
    };
    for (const Rule& r : kRules) {
        feed(r.macro);
        feed(r.a);
        if (r.b) feed(r.b);
    }
    return h;
}

enum Cls : uint8_t { kClsP, kClsHr, kClsU32, kClsBool, kClsVoid };
enum Action : uint8_t { kSkip, kEntry, kWrap };
struct Decision {
    Action action;
    Cls cls;
};

// Order of precedence: SKIP, then ENTRY, then the class: VOID, BOOL, U32, HR, NOT_HR, HR_MOD, else the default.
// `module` is the lower-case DLL name of the import descriptor.
constexpr Decision decide(const char* module, const char* fn) {
    for (const Rule& r : kRules) {
        if ((r.kind == Rk::Skip && same(fn, r.a)) || (r.kind == Rk::SkipHas && contains(fn, r.a)) ||
            (r.kind == Rk::SkipModule && starts(module, r.a)))
            return {kSkip, kClsP};
    }
    for (const Rule& r : kRules) {
        if ((r.kind == Rk::Entry && same(fn, r.a)) || (r.kind == Rk::EntryHas && contains(fn, r.a)))
            return {kEntry, kClsP};
    }
    auto named = [&](Rk k) {
        for (const Rule& r : kRules)
            if (r.kind == k && same(fn, r.a)) return true;
        return false;
    };
    if (named(Rk::Void)) return {kWrap, kClsVoid};
    if (named(Rk::Bool)) return {kWrap, kClsBool};
    if (named(Rk::U32)) return {kWrap, kClsU32};
    if (named(Rk::Hr)) return {kWrap, kClsHr};
    if (named(Rk::NotHr)) return {kWrap, kClsP};
    for (const Rule& r : kRules)
        if (r.kind == Rk::HrMod && same(module, r.a) && starts(fn, r.b)) return {kWrap, kClsHr};
    return {kWrap, kClsP};
}

// ---- the common stub: the bytes the Rust harness exercised (20 integer arguments, float arguments, a struct return,
// the last error and a panic unwinding through both stubs), copied as they are with one change: the entry stub's
// RUNTIME_FUNCTION (byte 0x1c4) ends at 0x7F, not 0x82. The unwinder does not take `jmp [r10]` (41 FF 22, at 0x7F) for
// an epilogue, so a walk of a thread stopped there would read a frame that is already gone; outside the function it
// is a leaf and the return address is at [rsp], which is where it is after the `add rsp, 0x98` before it. ----------

constexpr size_t kBlobSize = 0x1d8;
constexpr size_t kWrapOffset = 0x090;     // wrap stub; the entry stub is at 0
constexpr size_t kWrapRetOffset = 0x159;  // return address of the wrap stub's call to the target
constexpr size_t kEnterSlot = 0x1a0;      // pointer slots, written before the page becomes executable
constexpr size_t kLeaveSlot = 0x1a8;
constexpr size_t kFunctionTable = 0x1c0;  // RUNTIME_FUNCTION[2] relative to the blob start; UNWIND_INFO at 0x1b0 and 0x1b8
inline constexpr uint8_t kBlob[kBlobSize] = {
    /* 000 */ 0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89, 0x54, 0x24,
    /* 010 */ 0x28, 0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38, 0x0F, 0x29, 0x44, 0x24, 0x40,
    /* 020 */ 0x0F, 0x29, 0x4C, 0x24, 0x50, 0x0F, 0x29, 0x54, 0x24, 0x60, 0x0F, 0x29, 0x5C, 0x24, 0x70, 0x4C,
    /* 030 */ 0x89, 0x94, 0x24, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xD1, 0x48, 0x8B, 0x94, 0x24, 0x98, 0x00,
    /* 040 */ 0x00, 0x00, 0xFF, 0x15, 0x58, 0x01, 0x00, 0x00, 0x4C, 0x8B, 0x94, 0x24, 0x80, 0x00, 0x00, 0x00,
    /* 050 */ 0x48, 0x8B, 0x4C, 0x24, 0x20, 0x48, 0x8B, 0x54, 0x24, 0x28, 0x4C, 0x8B, 0x44, 0x24, 0x30, 0x4C,
    /* 060 */ 0x8B, 0x4C, 0x24, 0x38, 0x0F, 0x28, 0x44, 0x24, 0x40, 0x0F, 0x28, 0x4C, 0x24, 0x50, 0x0F, 0x28,
    /* 070 */ 0x54, 0x24, 0x60, 0x0F, 0x28, 0x5C, 0x24, 0x70, 0x48, 0x81, 0xC4, 0x98, 0x00, 0x00, 0x00, 0x41,
    /* 080 */ 0xFF, 0x22, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    /* 090 */ 0x48, 0x81, 0xEC, 0x38, 0x01, 0x00, 0x00, 0x48, 0x89, 0x8C, 0x24, 0xA0, 0x00, 0x00, 0x00, 0x48,
    /* 0a0 */ 0x89, 0x94, 0x24, 0xA8, 0x00, 0x00, 0x00, 0x4C, 0x89, 0x84, 0x24, 0xB0, 0x00, 0x00, 0x00, 0x4C,
    /* 0b0 */ 0x89, 0x8C, 0x24, 0xB8, 0x00, 0x00, 0x00, 0x0F, 0x29, 0x84, 0x24, 0xC0, 0x00, 0x00, 0x00, 0x0F,
    /* 0c0 */ 0x29, 0x8C, 0x24, 0xD0, 0x00, 0x00, 0x00, 0x0F, 0x29, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, 0x0F,
    /* 0d0 */ 0x29, 0x9C, 0x24, 0xF0, 0x00, 0x00, 0x00, 0x4C, 0x89, 0x94, 0x24, 0x00, 0x01, 0x00, 0x00, 0x4C,
    /* 0e0 */ 0x89, 0xD1, 0x48, 0x8B, 0x94, 0x24, 0x38, 0x01, 0x00, 0x00, 0xFF, 0x15, 0xB0, 0x00, 0x00, 0x00,
    /* 0f0 */ 0x48, 0x89, 0x84, 0x24, 0x08, 0x01, 0x00, 0x00, 0x31, 0xC0, 0x4C, 0x8B, 0x9C, 0xC4, 0x60, 0x01,
    /* 100 */ 0x00, 0x00, 0x4C, 0x89, 0x5C, 0xC4, 0x20, 0xFF, 0xC0, 0x83, 0xF8, 0x10, 0x72, 0xEC, 0x4C, 0x8B,
    /* 110 */ 0x94, 0x24, 0x00, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x8C, 0x24, 0xA0, 0x00, 0x00, 0x00, 0x48, 0x8B,
    /* 120 */ 0x94, 0x24, 0xA8, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0x84, 0x24, 0xB0, 0x00, 0x00, 0x00, 0x4C, 0x8B,
    /* 130 */ 0x8C, 0x24, 0xB8, 0x00, 0x00, 0x00, 0x0F, 0x28, 0x84, 0x24, 0xC0, 0x00, 0x00, 0x00, 0x0F, 0x28,
    /* 140 */ 0x8C, 0x24, 0xD0, 0x00, 0x00, 0x00, 0x0F, 0x28, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, 0x0F, 0x28,
    /* 150 */ 0x9C, 0x24, 0xF0, 0x00, 0x00, 0x00, 0x41, 0xFF, 0x12, 0x48, 0x89, 0x84, 0x24, 0x10, 0x01, 0x00,
    /* 160 */ 0x00, 0x0F, 0x29, 0x84, 0x24, 0x20, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x8C, 0x24, 0x00, 0x01, 0x00,
    /* 170 */ 0x00, 0x48, 0x8B, 0x94, 0x24, 0x08, 0x01, 0x00, 0x00, 0x49, 0x89, 0xC0, 0xFF, 0x15, 0x26, 0x00,
    /* 180 */ 0x00, 0x00, 0x48, 0x8B, 0x84, 0x24, 0x10, 0x01, 0x00, 0x00, 0x0F, 0x28, 0x84, 0x24, 0x20, 0x01,
    /* 190 */ 0x00, 0x00, 0x48, 0x81, 0xC4, 0x38, 0x01, 0x00, 0x00, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    /* 1a0 */ 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    /* 1b0 */ 0x01, 0x07, 0x02, 0x00, 0x07, 0x01, 0x13, 0x00, 0x01, 0x07, 0x02, 0x00, 0x07, 0x01, 0x27, 0x00,
    /* 1c0 */ 0x00, 0x00, 0x00, 0x00, 0x7F, 0x00, 0x00, 0x00, 0xB0, 0x01, 0x00, 0x00, 0x90, 0x00, 0x00, 0x00,
    /* 1d0 */ 0x9A, 0x01, 0x00, 0x00, 0xB8, 0x01, 0x00, 0x00,
};

// What a thunk's r10 points at; the stubs know only the target at offset 0.
struct Site {
    void* target;           // 0
    const char* bind;       // 8: "shim", "hle", "host" or "unimpl"
    uint8_t wrap;           // 16: 1 = C/R, 0 = E
    uint8_t cls;            // 17
    uint8_t name_len;       // 18
    uint8_t bind_len;       // 19
    char name[172];         // 20: "module!function", printable ASCII only
};
static_assert(sizeof(Site) == 192);
static_assert(offsetof(Site, target) == 0);

// ---- state -------------------------------------------------------------------------------------------------------

inline constexpr size_t kViewBytes = size_t{4} << 20;
inline constexpr size_t kPoolBytes = size_t{64} << 10;
inline constexpr uint32_t kModules = 64;
inline constexpr uint64_t kDefaultCapMiB = 4096;
inline constexpr size_t kPremapRoom = 352;  // a line is at most 320 bytes; the marker 12

struct ModEntry {
    std::atomic<uintptr_t> base;  // written last, with release: non-zero means the entry is complete
    uint32_t size;
    uint8_t len;
    char name[31];
};
struct Pool {
    uint8_t* base;
    size_t used;
};

inline std::atomic<bool> g_on{false};  // recording; false once the cap is reached
inline SRWLOCK g_lock = SRWLOCK_INIT;  // seq, formatting and the copy into the file
inline SRWLOCK g_wrap_lock = SRWLOCK_INIT;  // pools
inline uint64_t g_seq = 0;
inline HANDLE g_file = nullptr;
inline HANDLE g_map = nullptr;
inline uint8_t* g_view = nullptr;
inline uint64_t g_view_off = 0;  // file offset of g_view
inline uint64_t g_pos = 0;       // file offset of the next byte
inline HANDLE g_next_map = nullptr;   // the view after g_view, mapped before it is needed
inline uint8_t* g_next_view = nullptr;
inline std::atomic<uint64_t> g_dropped{0};  // records given up on because the writer lock stayed taken
inline uint64_t g_dropped_said = 0;         // under g_lock: the count the last `# dropped` line carried
inline uint64_t g_cap = 0;
inline uint8_t* g_stub = nullptr;
inline ModEntry g_mods[kModules] = {};
inline std::atomic<uint32_t> g_nmods{0};
inline Pool g_thunks = {};  // RWX
inline Pool g_sites = {};   // RW
inline char g_bound[kModules][32] = {};
inline uint32_t g_nbound = 0;  // under g_lock
inline LONG(NTAPI* g_nt_query_thread)(HANDLE, ULONG, PVOID, ULONG, PULONG) = nullptr;
inline thread_local bool t_seen = false;  // plain data on purpose: no destructor
inline thread_local bool t_main = false;

inline char lower_char(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c; }
inline char printable(char c) { return (static_cast<unsigned char>(c) >= 0x21 && static_cast<unsigned char>(c) <= 0x7e) ? c : '?'; }

// A line is built here, then copied under the lock.
struct Line {
    char b[320];
    size_t n = 0;
    void c(char ch) {
        if (n < sizeof b) b[n++] = ch;
    }
    void s(const char* p, size_t len) {
        if (len > sizeof b - n) len = sizeof b - n;
        std::memcpy(b + n, p, len);
        n += len;
    }
    void sz(const char* p) { s(p, std::strlen(p)); }
    void dec(uint64_t v) {
        char t[20];
        size_t k = 0;
        do {
            t[k++] = static_cast<char>('0' + v % 10);
            v /= 10;
        } while (v);
        while (k && n < sizeof b) b[n++] = t[--k];
    }
    void digits(uint64_t v, unsigned count) {
        for (unsigned i = count; i-- && n < sizeof b;) b[n++] = "0123456789abcdef"[(v >> (4 * i)) & 15];
    }
    void hex(uint64_t v) {
        unsigned count = 1;
        while (count < 16 && (v >> (4 * count))) ++count;
        digits(v, count);
    }
    // `module+0xRVA` of a title module, else `?`.
    void addr(uintptr_t a) {
        const uint32_t count = g_nmods.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < count && i < kModules; ++i) {
            const ModEntry& m = g_mods[i];
            const uintptr_t base = m.base.load(std::memory_order_acquire);
            if (base && a >= base && a - base < m.size) {
                s(m.name, m.len);
                s("+0x", 3);
                hex(a - base);
                return;
            }
        }
        c('?');
    }
};

// ---- writer (under g_lock) ---------------------------------------------------------------------------------------

inline bool map_pair(uint64_t off, HANDLE* map, uint8_t** view) {
    const uint64_t end = off + kViewBytes;  // creating the mapping extends the file
    HANDLE m = CreateFileMappingW(g_file, nullptr, PAGE_READWRITE, static_cast<DWORD>(end >> 32),
                                  static_cast<DWORD>(end), nullptr);
    if (!m) return false;
    auto* v = static_cast<uint8_t*>(
        MapViewOfFile(m, FILE_MAP_WRITE, static_cast<DWORD>(off >> 32), static_cast<DWORD>(off), kViewBytes));
    if (!v) {
        CloseHandle(m);
        return false;
    }
    *map = m;
    *view = v;
    return true;
}

inline bool map_view(uint64_t off) {
    if (g_view) UnmapViewOfFile(g_view);
    g_view = nullptr;
    if (g_map) CloseHandle(g_map);
    g_map = nullptr;
    if (!map_pair(off, &g_map, &g_view)) return false;
    g_view_off = off;
    return true;
}

// A line that crosses the end of a view is split; the next view is normally mapped long before (see put).
inline void append(const char* p, size_t n) {
    while (n) {
        size_t room = kViewBytes - static_cast<size_t>(g_pos - g_view_off);
        if (!room) {
            if (!g_next_view && !map_pair(g_view_off + kViewBytes, &g_next_map, &g_next_view)) {
                g_on.store(false, std::memory_order_release);
                return;
            }
            UnmapViewOfFile(g_view);
            CloseHandle(g_map);
            g_view = g_next_view;
            g_map = g_next_map;
            g_next_view = nullptr;
            g_next_map = nullptr;
            g_view_off += kViewBytes;
            room = kViewBytes;
        }
        const size_t k = n < room ? n : room;
        std::memcpy(g_view + (g_pos - g_view_off), p, k);
        g_pos += k;
        p += k;
        n -= k;
    }
}

// True when the line was written. At the cap `# truncated` is written instead and recording stops. The next view is
// mapped while the current one still has room for a line (and the marker), so when that mapping fails the file can
// still end in `# truncated`.
inline bool put(const char* p, size_t n) {
    if (!g_on.load(std::memory_order_relaxed)) return false;
    if (g_pos + n + 16 > g_cap) {
        append("# truncated\n", 12);
        g_on.store(false, std::memory_order_release);
        return false;
    }
    const size_t room = kViewBytes - static_cast<size_t>(g_pos - g_view_off);
    if (room < kPremapRoom && !g_next_view && g_view_off + kViewBytes < g_cap &&
        !map_pair(g_view_off + kViewBytes, &g_next_map, &g_next_view)) {
        if (room >= 12) append("# truncated\n", 12);  // true here: the previous record saw kPremapRoom and left 32
        g_on.store(false, std::memory_order_release);
        return false;
    }
    append(p, n);
    return g_on.load(std::memory_order_relaxed);
}

// The writer lock, taken with a bound: a title that suspends one of its threads inside enter or leave (SuspendThread,
// GetThreadContext) would otherwise wait for a lock that thread holds. After 10 ms the record is dropped and counted;
// the next record that gets the lock says so (`# dropped <cumulative count>`).
inline bool lock_writer() {
    if (TryAcquireSRWLockExclusive(&g_lock)) return true;
    LARGE_INTEGER freq{}, start{}, now{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&start);
    const LONGLONG limit = freq.QuadPart / 100;
    for (;;) {
        SwitchToThread();
        if (TryAcquireSRWLockExclusive(&g_lock)) return true;
        QueryPerformanceCounter(&now);
        if (now.QuadPart - start.QuadPart >= limit) {
            g_dropped.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
}

inline void unlock_writer() { ReleaseSRWLockExclusive(&g_lock); }

// Under the lock, before the next record.
inline void say_dropped() {
    const uint64_t d = g_dropped.load(std::memory_order_relaxed);
    if (d == g_dropped_said) return;
    Line l;
    l.sz("# dropped ");
    l.dec(d);
    l.c('\n');
    if (put(l.b, l.n)) g_dropped_said = d;
}

// ---- the two functions the stubs call: host APIs only, last error saved and restored ---------------------------

struct ThreadInfo {
    char start[56];
    size_t start_len;
    uint64_t created;
};

inline void thread_info(ThreadInfo& ti) {
    Line l;
    if (t_main) {
        l.sz("main");
    } else {
        uintptr_t start = 0;
        if (g_nt_query_thread) {
            ULONG got = 0;  // class 9: ThreadQuerySetWin32StartAddress
            if (g_nt_query_thread(GetCurrentThread(), 9, &start, sizeof start, &got) < 0) start = 0;
        }
        if (start) l.addr(start);
        else l.c('?');
    }
    ti.start_len = l.n < sizeof ti.start ? l.n : sizeof ti.start;
    std::memcpy(ti.start, l.b, ti.start_len);
    FILETIME created{}, exit_time{}, kernel{}, user{};
    ti.created = GetThreadTimes(GetCurrentThread(), &created, &exit_time, &kernel, &user)
                     ? (static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime
                     : 0;
}

// Returns the call's seq, 0 when it was not recorded (also when the writer lock could not be had: see lock_writer).
inline uint64_t __stdcall enter(const Site* s, void* ret) {
    if (!g_on.load(std::memory_order_relaxed)) return 0;
    const DWORD error = GetLastError();
    const DWORD tid = GetCurrentThreadId();
    ThreadInfo ti{};
    const bool first = !t_seen;
    if (first) thread_info(ti);
    uint64_t seq = 0;
    if (lock_writer()) {
        say_dropped();
        if (first && g_on.load(std::memory_order_relaxed)) {
            Line l;
            l.dec(++g_seq);
            l.c('\t');
            l.dec(tid);
            l.s("\tT\t", 3);
            l.s(ti.start, ti.start_len);
            l.c('\t');
            l.dec(ti.created);
            l.c('\n');
            if (put(l.b, l.n)) t_seen = true;  // a dropped record leaves the T line for the thread's next call
        }
        if (g_on.load(std::memory_order_relaxed)) {
            Line l;
            const uint64_t n = ++g_seq;
            l.dec(n);
            l.c('\t');
            l.dec(tid);
            l.s(s->wrap ? "\tC\t" : "\tE\t", 3);
            l.s(s->name, s->name_len);
            l.c('\t');
            l.addr(reinterpret_cast<uintptr_t>(ret));
            l.c('\t');
            l.s(s->bind, s->bind_len);
            l.c('\n');
            if (put(l.b, l.n)) seq = n;
        }
        unlock_writer();
    }
    SetLastError(error);
    return seq;
}

inline void __stdcall leave(const Site* s, uint64_t seq, uint64_t rax) {
    if (!seq) return;
    const DWORD error = GetLastError();
    const DWORD tid = GetCurrentThreadId();
    Line r;  // the ret field, from the class only: raw rax is never written
    switch (s->cls) {
        case kClsHr: r.sz("hr:0x"); r.digits(static_cast<uint32_t>(rax), 8); break;
        case kClsU32: r.sz("u:0x"); r.digits(static_cast<uint32_t>(rax), 8); break;
        case kClsBool: r.sz((rax & 0xff) ? "b:1" : "b:0"); break;
        case kClsVoid: r.c('-'); break;
        default:
            if (rax == 0) r.sz("p:0");
            else if (rax == ~0ull || rax == 0xffffffffull) r.sz("p:-1");
            else r.sz("p:1");
    }
    if (lock_writer()) {
        say_dropped();
        if (g_on.load(std::memory_order_relaxed)) {
            Line l;
            l.dec(++g_seq);
            l.c('\t');
            l.dec(tid);
            l.s("\tR\t", 3);
            l.dec(seq);
            l.c('\t');
            l.s(r.b, r.n);
            l.c('\n');
            put(l.b, l.n);
        }
        unlock_writer();
    }
    SetLastError(error);
}

// ---- setup -------------------------------------------------------------------------------------------------------

inline uint8_t* pool_take(Pool& pool, size_t size, DWORD protect) {
    if (!pool.base || pool.used + size > kPoolBytes) {
        pool.base = static_cast<uint8_t*>(VirtualAlloc(nullptr, kPoolBytes, MEM_RESERVE | MEM_COMMIT, protect));
        pool.used = 0;
        if (!pool.base) return nullptr;
    }
    uint8_t* p = pool.base + pool.used;
    pool.used += size;
    return p;
}

inline bool executable(const void* p) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(p, &mbi, sizeof mbi) || mbi.State != MEM_COMMIT) return false;
    return (mbi.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0;
}

inline uint8_t* make_stub() {
    auto* page = static_cast<uint8_t*>(VirtualAlloc(nullptr, 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!page) return nullptr;
    std::memcpy(page, kBlob, kBlobSize);
    const uint64_t e = reinterpret_cast<uint64_t>(&enter), l = reinterpret_cast<uint64_t>(&leave);
    std::memcpy(page + kEnterSlot, &e, 8);
    std::memcpy(page + kLeaveSlot, &l, 8);
    DWORD old = 0;
    auto* table = reinterpret_cast<PRUNTIME_FUNCTION>(page + kFunctionTable);
    if (!RtlAddFunctionTable(table, 2, reinterpret_cast<DWORD64>(page))) {
        VirtualFree(page, 0, MEM_RELEASE);
        return nullptr;
    }
    if (!VirtualProtect(page, 0x1000, PAGE_EXECUTE_READ, &old)) {
        RtlDeleteFunctionTable(table);  // before the memory goes: the table must not outlive the page
        VirtualFree(page, 0, MEM_RELEASE);
        return nullptr;
    }
    FlushInstructionCache(GetCurrentProcess(), page, 0x1000);
    return page;
}

inline void fail(const char* what, DWORD code = 0) {
    if (code) std::fprintf(stderr, "error: LEONIDA_CALL_TRACE: %s (error %lu)\n", what, code);
    else std::fprintf(stderr, "error: LEONIDA_CALL_TRACE: %s\n", what);
}

}  // namespace detail

// The file is created new and the switch refused when it exists or cannot be created: `Failed` (one line on stderr,
// the caller exits). Off when the variable is unset or empty. Call it once, before the first module is mapped.
inline OpenResult open_from_env() {
    using namespace detail;
    const DWORD chars = GetEnvironmentVariableW(L"LEONIDA_CALL_TRACE", nullptr, 0);
    if (chars <= 1) return OpenResult::Off;
    std::vector<wchar_t> path(chars);
    if (GetEnvironmentVariableW(L"LEONIDA_CALL_TRACE", path.data(), chars) + 1 != chars) return OpenResult::Off;
    if (g_on.load()) return OpenResult::On;

    uint64_t cap_mib = kDefaultCapMiB;
    char text[32] = {};
    const DWORD got = GetEnvironmentVariableA("LEONIDA_CALL_TRACE_MAX_MB", text, sizeof text);
    if (got) {
        uint64_t v = 0;
        bool ok = got < sizeof text;
        for (DWORD i = 0; ok && i < got; ++i) {
            if (text[i] < '0' || text[i] > '9') ok = false;
            else v = v * 10 + static_cast<uint64_t>(text[i] - '0');
        }
        if (!ok || v < 1 || v > (uint64_t{1} << 20)) {
            std::fprintf(stderr, "error: LEONIDA_CALL_TRACE_MAX_MB: expected a whole number of MiB from 1 to 1048576\n");
            return OpenResult::Failed;
        }
        cap_mib = v;
    }

    g_file = CreateFileW(path.data(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    if (g_file == INVALID_HANDLE_VALUE) {
        g_file = nullptr;
        const DWORD error = GetLastError();
        if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS)
            fail("the file already exists; the call trace only creates a new file");
        else
            fail("cannot create the file", error);
        return OpenResult::Failed;
    }
    auto undo = [&](const char* what, DWORD error) {
        fail(what, error);
        if (g_view) UnmapViewOfFile(g_view);
        if (g_map) CloseHandle(g_map);
        CloseHandle(g_file);
        DeleteFileW(path.data());  // the file this call created, still empty
        g_view = nullptr;
        g_map = nullptr;
        g_file = nullptr;
        g_pos = g_view_off = 0;
        return OpenResult::Failed;
    };
    g_pos = g_view_off = 0;
    if (!map_view(0)) return undo("cannot map the file", GetLastError());
    g_cap = cap_mib << 20;

    char head[96];
    const int hn = std::snprintf(head, sizeof head, "# leonida-call-trace 1 stack=gta6rt rules=%016llx\n",
                                 static_cast<unsigned long long>(rules_hash()));
    append(head, static_cast<size_t>(hn));

    g_stub = make_stub();
    if (!g_stub) return undo("cannot build the call stubs", GetLastError());
    if (HMODULE nt = GetModuleHandleW(L"ntdll.dll"))
        g_nt_query_thread = reinterpret_cast<decltype(g_nt_query_thread)>(
            reinterpret_cast<void*>(GetProcAddress(nt, "NtQueryInformationThread")));
    g_wrap_ret = g_stub + kWrapRetOffset;
    g_on.store(true, std::memory_order_release);
    return OpenResult::On;
}

inline bool enabled() noexcept { return detail::g_on.load(std::memory_order_acquire); }

// Records a title module (lower-case name) for the caller and start fields. Entries are never removed.
inline void add_module(const char* name, const void* base, uint32_t size) {
    using namespace detail;
    if (!enabled() || !base) return;
    const uint32_t i = g_nmods.fetch_add(1);
    if (i >= kModules) return;
    ModEntry& m = g_mods[i];
    size_t n = std::strlen(name);
    if (n > sizeof m.name) n = sizeof m.name;
    for (size_t k = 0; k < n; ++k) m.name[k] = printable(lower_char(name[k]));
    m.len = static_cast<uint8_t>(n);
    m.size = size;
    m.base.store(reinterpret_cast<uintptr_t>(base), std::memory_order_release);
}

// Renames the entry of the main image `game`. Before any title code runs.
inline void set_main_module(const void* base) {
    using namespace detail;
    if (!enabled()) return;
    const uint32_t count = g_nmods.load();
    for (uint32_t i = 0; i < count && i < kModules; ++i) {
        ModEntry& m = g_mods[i];
        if (m.base.load(std::memory_order_acquire) == reinterpret_cast<uintptr_t>(base)) {
            std::memcpy(m.name, "game", 4);
            m.len = 4;
            return;
        }
    }
}

// The calling thread is the title's main thread: its T line says `main` as the start.
inline void mark_main_thread() {
    if (detail::g_on.load(std::memory_order_relaxed)) detail::t_main = true;
}

// Imports of `dll` resolve to a title module and are not traced: said once per DLL.
inline void note_title_bound(const char* dll) {
    using namespace detail;
    if (!enabled()) return;
    char name[32] = {};
    size_t n = std::strlen(dll);
    if (n > sizeof name - 1) n = sizeof name - 1;
    for (size_t k = 0; k < n; ++k) name[k] = printable(lower_char(dll[k]));
    if (!lock_writer()) return;
    say_dropped();
    bool seen = false;
    for (uint32_t i = 0; i < g_nbound; ++i)
        if (std::strcmp(g_bound[i], name) == 0) seen = true;
    if (!seen && g_nbound < kModules && g_on.load(std::memory_order_relaxed)) {
        std::memcpy(g_bound[g_nbound++], name, n + 1);
        Line l;
        l.sz("# title-bound ");
        l.s(name, n);
        l.c('\n');
        put(l.b, l.n);
    }
    unlock_writer();
}

// The address to store in the import slot: `target` itself when the trace is off, the rules skip the import, or the
// target is data; else a thunk. `dll` is the import descriptor's name, `sym` the import name or `#ordinal`.
// Unimplemented thunks are entry-only.
inline void* wrap(void* target, const char* dll, const char* sym, Bind bind) {
    using namespace detail;
    if (!target || !g_on.load(std::memory_order_acquire)) return target;
    char module[260];
    size_t mn = std::strlen(dll);
    if (mn > sizeof module - 1) mn = sizeof module - 1;
    for (size_t k = 0; k < mn; ++k) module[k] = lower_char(dll[k]);
    module[mn] = 0;
    const Decision d = decide(module, sym);
    if (d.action == kSkip || !executable(target)) return target;

    static constexpr const char* kBindNames[] = {"shim", "hle", "host", "unimpl"};
    const char* bind_name = kBindNames[static_cast<unsigned>(bind)];

    AcquireSRWLockExclusive(&g_wrap_lock);
    auto* site = reinterpret_cast<Site*>(pool_take(g_sites, sizeof(Site), PAGE_READWRITE));
    uint8_t* thunk = site ? pool_take(g_thunks, 24, PAGE_EXECUTE_READWRITE) : nullptr;
    if (thunk) {
        const bool entry_only = d.action == kEntry || bind == Bind::Unimpl;
        site->target = target;
        site->bind = bind_name;
        site->bind_len = static_cast<uint8_t>(std::strlen(bind_name));
        site->wrap = entry_only ? 0 : 1;
        site->cls = d.cls;
        size_t n = 0;
        auto put_name = [&](const char* s, size_t len) {
            for (size_t k = 0; k < len && n < sizeof site->name; ++k) site->name[n++] = printable(s[k]);
        };
        put_name(module, mn);
        put_name("!", 1);
        put_name(sym, std::strlen(sym));
        site->name_len = static_cast<uint8_t>(n);
        const uint64_t site_address = reinterpret_cast<uint64_t>(site);
        const uint64_t stub_address = reinterpret_cast<uint64_t>(g_stub + (entry_only ? 0 : kWrapOffset));
        uint8_t code[24];
        std::memset(code, 0xCC, sizeof code);
        code[0] = 0x49;  // mov r10, site
        code[1] = 0xBA;
        std::memcpy(code + 2, &site_address, 8);
        code[10] = 0x48;  // mov rax, stub
        code[11] = 0xB8;
        std::memcpy(code + 12, &stub_address, 8);
        code[20] = 0xFF;  // jmp rax
        code[21] = 0xE0;
        std::memcpy(thunk, code, sizeof code);
    }
    ReleaseSRWLockExclusive(&g_wrap_lock);
    return thunk ? thunk : target;
}

}  // namespace rt::call_trace
