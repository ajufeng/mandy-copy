//! Wave 7B integration tests: full ~345-symbol transitive closure resolution under strict
//! `UnresolvedImportPolicy::Error`, plus functional execution of UCRT stdio/printf/scanf/string/
//! math/time/locale/qsort/bsearch, Win32 Core FS/Sync/InitOnce/SList/Threadpool/Sys/Locale,
//! COM, ADVAPI32 ETW/Reg, NTUser message loop, Media Foundation, Crypt32/BCrypt, and strictly
//! offline `WS2_32` + `WINHTTP`.

use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use vk_linux_hle::abi::{
    CREATE_ALWAYS, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_SUCCESS, FALSE, GENERIC_READ,
    GENERIC_WRITE, INVALID_HANDLE_VALUE, OPEN_EXISTING, TRUE, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use vk_linux_hle::host_state::HleHostState;
use vk_linux_hle::kernelbase::{CloseHandle, ReadFile};
use vk_linux_hle::resolver::LinuxHleResolver;
use vk_linux_hle::win32_com_misc::{
    BCryptCloseAlgorithmProvider, BCryptOpenAlgorithmProvider, CertCloseStore,
    CertFindChainInStore, CertFreeCertificateChain, CertOpenSystemStoreW, CoCreateGuid,
    CoCreateInstance, CoInitializeEx, CoUninitialize, EventRegister, EventSetInformation,
    EventUnregister, EventWriteTransfer, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
    StringFromGUID2, Win32Guid,
};
use vk_linux_hle::win32_core_fs::{
    ByHandleFileInformation, CopyFile2, CreateDirectoryW, CreateFile2, CreateFileA,
    CreateHardLinkW, CreateSymbolicLinkW, DeleteFileW, FileTimeToSystemTime,
    GetFileInformationByHandle, MoveFileExW, RemoveDirectoryW, SetEndOfFile, SetFilePointer,
    SystemTimeToFileTime, SystemTimeWin32,
};
use vk_linux_hle::win32_core_locale::{
    CompareStringEx, GetCPInfo, GetUserDefaultLocaleName, LCMapStringEx, CpInfo,
};
use vk_linux_hle::win32_core_sys::{
    DecodePointer, EncodePointer, GetLogicalProcessorInformation, GetModuleHandleA, LoadLibraryA,
    SystemLogicalProcessorInfo,
};
use vk_linux_hle::win32_crt::{crt_free, crt_fwrite};
use vk_linux_hle::win32_crt_fmt::{
    crt_stdio_common_vsnprintf_s, crt_stdio_common_vsprintf, crt_stdio_common_vswprintf,
};
use vk_linux_hle::win32_crt_locale::{crt_getdays, crt_getmonths, crt_localeconv, crt_pctype_func};
use vk_linux_hle::win32_crt_math::{
    crt_dtest, crt_erff, crt_frexp, crt_itoa, crt_ldexp, crt_modf, crt_nextafterf, crt_remainderf,
    crt_strtod, crt_strtol,
};
use vk_linux_hle::win32_crt_runtime::{
    crt_bsearch, crt_qsort, crt_rand, crt_rand_s, crt_srand, crt_wchdir, crt_wgetcwd, crt_wstat64,
    CrtStat64,
};
use vk_linux_hle::win32_crt_scanf::{crt_stdio_common_vsscanf, crt_stdio_common_vswscanf};
use vk_linux_hle::win32_crt_stdio::{
    crt_close, crt_fclose, crt_fgetc, crt_fopen, crt_fread, crt_fseek, crt_fseeki64, crt_ftell,
    crt_ftelli64, crt_lseeki64, crt_open, crt_read, crt_ungetc, crt_write,
};
use vk_linux_hle::win32_crt_string::{crt_strcpy_s, crt_stricmp, crt_strtok_s, crt_wcstombs};
use vk_linux_hle::win32_crt_time::{
    CrtTm, crt_gmtime64_s, crt_mkgmtime64, crt_strftime, crt_ucrt_wcsftime,
};
use vk_linux_hle::win32_ext_state::Win32Msg;
use vk_linux_hle::win32_fs_crt::{FileTime, WriteFile};
use vk_linux_hle::win32_net_offline::{
    INVALID_SOCKET, SOCKET_ERROR, UrlComponentsW, WSACleanup, WSAGetLastError, WSAStartup,
    WinHttpCrackUrl, WsaData, WSAENETUNREACH, ws2_gethostname, ws2_htonl, ws2_htons, ws2_inet_addr,
    ws2_ntohl, ws2_socket,
};
use vk_linux_hle::win32_ntuser_mf::{
    CreateWindowExA, DefWindowProcA, DispatchMessageA, MFCreateSourceResolver, MFGetSystemTime,
    MFShutdown, MFStartup, PeekMessageA, RegisterClassExA, ShowWindow, TranslateMessage,
    WndClassExA, enqueue_ntuser_message,
};
use vk_linux_hle::win32_threadpool::{
    CloseThreadpoolTimer, CloseThreadpoolWork, CreateMutexA, CreateSemaphoreW,
    CreateThreadpoolTimer, CreateThreadpoolWork, InitOnceExecuteOnce, InitializeSListHead,
    InterlockedFlushSList, InterlockedPushEntrySList, ReleaseMutex, ReleaseSemaphore, SListEntry,
    SListHeader, SetThreadpoolTimer, SubmitThreadpoolWork, WaitForSingleObjectEx,
    WaitForThreadpoolTimerCallbacks, WaitForThreadpoolWorkCallbacks,
};
use vk_linux_loader::ImportResolver;

fn to_wide(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

#[test]
fn resolves_all_wave7b_symbols_and_ordinals_under_strict_policy() {
    let r = LinuxHleResolver::new();

    // 1. ALL 175 UCRT symbols
    let ucrt_symbols = [
        // Stdio & File Streams (43)
        "__p__commode",
        "__stdio_common_vfprintf",
        "__stdio_common_vfwprintf",
        "__stdio_common_vsnprintf_s",
        "__stdio_common_vsnwprintf_s",
        "__stdio_common_vsprintf",
        "__stdio_common_vsprintf_s",
        "__stdio_common_vsscanf",
        "__stdio_common_vswprintf",
        "__stdio_common_vswprintf_s",
        "__stdio_common_vswscanf",
        "_close",
        "_fseeki64",
        "_fsopen",
        "_ftelli64",
        "_get_stream_buffer_pointers",
        "_lock_file",
        "_lseeki64",
        "_open",
        "_read",
        "_set_fmode",
        "_unlock_file",
        "_wfopen",
        "_wfsopen",
        "_wopen",
        "_write",
        "fclose",
        "ferror",
        "fgetc",
        "fgetpos",
        "fgetwc",
        "fopen",
        "fputc",
        "fputs",
        "fputwc",
        "fread",
        "fseek",
        "fsetpos",
        "ftell",
        "rewind",
        "setvbuf",
        "ungetc",
        "ungetwc",
        // String / Wide-String / CType (39)
        "__strncnt",
        "_stricmp",
        "_strnicmp",
        "_wcsdup",
        "_wcsicoll",
        "_wcsnicmp",
        "isalnum",
        "isalpha",
        "isdigit",
        "islower",
        "isspace",
        "isupper",
        "iswalnum",
        "iswdigit",
        "iswspace",
        "iswxdigit",
        "isxdigit",
        "strcat",
        "strcat_s",
        "strcpy",
        "strcpy_s",
        "strcspn",
        "strerror",
        "strncat",
        "strncpy",
        "strncpy_s",
        "strpbrk",
        "strtok",
        "strtok_s",
        "tolower",
        "toupper",
        "wcscat_s",
        "wcscoll",
        "wcscpy_s",
        "wcsncpy",
        "wcsnlen",
        "wcstok_s",
        "wcstombs",
        "btowc",
        // Math (25)
        "__setusermatherr",
        "_dtest",
        "_fdsign",
        "_fdtest",
        "_isnan",
        "acosf",
        "asinf",
        "atan2f",
        "atanf",
        "cbrtf",
        "erff",
        "exp2",
        "exp2f",
        "frexp",
        "ldexp",
        "log10f",
        "log2",
        "log2f",
        "lroundf",
        "modf",
        "modff",
        "nextafterf",
        "nexttowardf",
        "remainderf",
        "sinhf",
        // Convert (15)
        "_itoa",
        "_strtoi64",
        "_strtoui64",
        "_wtoi",
        "atof",
        "atoi",
        "atol",
        "atoll",
        "strtod",
        "strtof",
        "strtol",
        "strtoll",
        "strtoul",
        "strtoull",
        "wcstoull",
        // Time & Locale (26)
        "_Getdays",
        "_Getmonths",
        "_Gettnames",
        "_Strftime",
        "_W_Getdays",
        "_W_Getmonths",
        "_W_Gettnames",
        "_Wcsftime",
        "___lc_codepage_func",
        "___lc_collate_cp_func",
        "___lc_locale_name_func",
        "___mb_cur_max_func",
        "__pctype_func",
        "_configthreadlocale",
        "_difftime64",
        "_ftime64",
        "_gmtime64",
        "_gmtime64_s",
        "_localtime64_s",
        "_lock_locales",
        "_mkgmtime64",
        "_mktime64",
        "_unlock_locales",
        "localeconv",
        "setlocale",
        "strftime",
        // Runtime / Filesystem / Utility / Threads (27)
        "_beginthreadex",
        "_callnewh",
        "_crt_at_quick_exit",
        "_endthreadex",
        "_get_errno",
        "_get_narrow_winmain_command_line",
        "_invalid_parameter_noinfo",
        "_invalid_parameter_noinfo_noreturn",
        "_invoke_watson",
        "_register_thread_local_exe_atexit_callback",
        "_set_errno",
        "_set_invalid_parameter_handler",
        "_set_new_handler",
        "_set_new_mode",
        "_wassert",
        "_wchdir",
        "_wgetcwd",
        "_wremove",
        "_wrename",
        "_wrmdir",
        "_wstat64",
        "bsearch",
        "qsort",
        "rand",
        "rand_s",
        "remove",
        "srand",
    ];
    assert_eq!(ucrt_symbols.len(), 175);
    for sym in ucrt_symbols {
        assert!(
            r.resolve_by_name("ucrtbase.dll", sym).is_some(),
            "missing ucrtbase export: {sym}"
        );
        assert!(
            r.resolve_by_name("api-ms-win-crt-runtime-l1-1-0.dll", sym).is_some(),
            "missing api-ms-win-crt export: {sym}"
        );
    }

    // 2. ALL 113 Win32 Core symbols
    let win32_core_symbols = [
        // Files / Dirs / Times (24)
        "CopyFile2",
        "CreateDirectoryW",
        "CreateFile2",
        "CreateFileA",
        "CreateHardLinkW",
        "CreateSymbolicLinkW",
        "DeleteFileW",
        "FileTimeToLocalFileTime",
        "FileTimeToSystemTime",
        "FindFirstFileExW",
        "FlushFileBuffers",
        "GetDiskFreeSpaceExW",
        "GetFileAttributesA",
        "GetFileInformationByHandle",
        "GetFileTime",
        "GetTempPathW",
        "LocalFileTimeToFileTime",
        "MoveFileExW",
        "RemoveDirectoryW",
        "SetEndOfFile",
        "SetFileAttributesW",
        "SetFilePointer",
        "SetFileTime",
        "SystemTimeToFileTime",
        // Sync / Threads / Process / Threadpool / SList (35)
        "CreateEventA",
        "CreateMutexA",
        "CreateSemaphoreExW",
        "CreateSemaphoreW",
        "ReleaseMutex",
        "ReleaseSemaphore",
        "WaitForSingleObjectEx",
        "InitOnceExecuteOnce",
        "InitializeSListHead",
        "InterlockedFlushSList",
        "InterlockedPushEntrySList",
        "GetCurrentProcess",
        "GetProcessId",
        "GetCurrentThreadStackLimits",
        "GetThreadPriority",
        "SetThreadPriority",
        "GetThreadGroupAffinity",
        "SetThreadGroupAffinity",
        "SetThreadAffinityMask",
        "SetThreadIdealProcessorEx",
        "OpenThread",
        "TerminateProcess",
        "SetProcessPriorityBoost",
        "IsProcessorFeaturePresent",
        "CallbackMayRunLong",
        "CloseThreadpoolTimer",
        "CloseThreadpoolWork",
        "CreateThreadpoolTimer",
        "CreateThreadpoolWork",
        "DisassociateCurrentThreadFromCallback",
        "FreeLibraryWhenCallbackReturns",
        "SetThreadpoolTimer",
        "SubmitThreadpoolWork",
        "WaitForThreadpoolTimerCallbacks",
        "WaitForThreadpoolWorkCallbacks",
        // Sysinfo / Time / Locale / Debug / Loader / SEH / Memory / Misc (47)
        "GetLocalTime",
        "GetLogicalProcessorInformation",
        "GetNativeSystemInfo",
        "GetSystemTime",
        "GetSystemTimeAsFileTime",
        "GetSystemTimePreciseAsFileTime",
        "GetTickCount64",
        "GetCPInfo",
        "GetDateFormatEx",
        "GetLocaleInfoEx",
        "GetStringTypeW",
        "GetTimeFormatEx",
        "GetUserDefaultGeoName",
        "GetUserDefaultLocaleName",
        "LCMapStringEx",
        "LocaleNameToLCID",
        "CompareStringEx",
        "FormatMessageA",
        "lstrcmpW",
        "DecodePointer",
        "EncodePointer",
        "DisableThreadLibraryCalls",
        "FreeLibrary",
        "GetModuleHandleA",
        "GetModuleHandleExW",
        "LoadLibraryA",
        "LoadLibraryExA",
        "LoadLibraryExW",
        "LoadLibraryW",
        "GlobalFree",
        "LocalFree",
        "VirtualQueryEx",
        "IsDebuggerPresent",
        "OutputDebugStringA",
        "OutputDebugStringW",
        "SetUnhandledExceptionFilter",
        "UnhandledExceptionFilter",
        "WerRegisterFile",
        "RtlCaptureStackBackTrace",
        "RtlPcToFileHeader",
        "RtlUnwind",
        "RegisterAppConstrainedChangeNotification",
        "RegisterAppStateChangeNotification",
        "UnregisterAppConstrainedChangeNotification",
        "UnregisterAppStateChangeNotification",
        "SetNamedPipeHandleState",
        "WaitNamedPipeW",
        // COM (7)
        "CoCreateGuid",
        "CoCreateInstance",
        "CoInitializeEx",
        "CoTaskMemFree",
        "CoUninitialize",
        "PropVariantClear",
        "StringFromGUID2",
    ];
    assert_eq!(win32_core_symbols.len(), 113);
    for sym in win32_core_symbols {
        assert!(
            r.resolve_by_name("kernelbase.dll", sym).is_some(),
            "missing kernelbase export: {sym}"
        );
    }

    // 3. WS2_32.dll (all 23 required ordinals + named)
    let ws2_ordinals: [u16; 23] = [
        1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 16, 17, 18, 19, 20, 21, 22, 23, 52, 57, 111, 115, 151,
    ];
    for ord in ws2_ordinals {
        assert!(
            r.resolve_by_ordinal("WS2_32.dll", ord).is_some(),
            "missing WS2_32 ordinal #{ord}"
        );
    }

    // 4. WINHTTP.dll (all 8 new)
    for sym in [
        "WinHttpAddRequestHeaders",
        "WinHttpCrackUrl",
        "WinHttpQueryDataAvailable",
        "WinHttpQueryOption",
        "WinHttpSetOption",
        "WinHttpSetStatusCallback",
        "WinHttpSetTimeouts",
        "WinHttpWriteData",
    ] {
        assert!(
            r.resolve_by_name("WINHTTP.dll", sym).is_some(),
            "missing WINHTTP export: {sym}"
        );
    }

    // 5. ADVAPI32.dll (8)
    for sym in [
        "EventRegister",
        "EventSetInformation",
        "EventUnregister",
        "EventWriteTransfer",
        "RegCloseKey",
        "RegOpenKeyExW",
        "RegOpenKeyW",
        "RegQueryValueExW",
    ] {
        assert!(
            r.resolve_by_name("ADVAPI32.dll", sym).is_some(),
            "missing ADVAPI32 export: {sym}"
        );
    }

    // 6. NTUser (7)
    for sym in [
        "RegisterClassExA",
        "CreateWindowExA",
        "ShowWindow",
        "PeekMessageA",
        "TranslateMessage",
        "DispatchMessageA",
        "DefWindowProcA",
    ] {
        assert!(
            r.resolve_by_name("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", sym)
                .is_some(),
            "missing NTUser export: {sym}"
        );
        assert!(r.resolve_by_name("user32.dll", sym).is_some());
    }

    // 7. MFPlat (6) + MFReadWrite (1)
    for sym in [
        "MFStartup",
        "MFShutdown",
        "MFGetSystemTime",
        "MFCreateAttributes",
        "MFCreateMediaType",
        "MFCreateSourceResolver",
    ] {
        assert!(
            r.resolve_by_name("MFPlat.DLL", sym).is_some(),
            "missing MFPlat export: {sym}"
        );
    }
    assert!(
        r.resolve_by_name("MFReadWrite.dll", "MFCreateSourceReaderFromMediaSource")
            .is_some()
    );

    // 8. Crypt32 (4) + BCrypt (2)
    for sym in [
        "CertOpenSystemStoreW",
        "CertFindChainInStore",
        "CertFreeCertificateChain",
        "CertCloseStore",
    ] {
        assert!(
            r.resolve_by_name("crypt32.dll", sym).is_some(),
            "missing crypt32 export: {sym}"
        );
    }
    for sym in ["BCryptOpenAlgorithmProvider", "BCryptCloseAlgorithmProvider"] {
        assert!(
            r.resolve_by_name("bcrypt.dll", sym).is_some(),
            "missing bcrypt export: {sym}"
        );
    }
}

#[test]
fn crt_stdio_vfs_streams_and_fds_work_and_enforce_jail() {
    let base = std::env::temp_dir().join(format!("leonida-w7b-stdio-{}", std::process::id()));
    let ro = base.join("ro");
    let ov = base.join("ov");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(ro.join("sub")).unwrap();
    fs::create_dir_all(&ov).unwrap();
    fs::write(ro.join("sub/hello.bin"), b"HelloLeonidaVFS!").unwrap();

    let host = HleHostState::with_vfs_root(&ro).unwrap();
    host.set_writable_overlay_root(&ov).unwrap();
    let _guard = host.activate();

    // Read-only stream: fopen + fseek + ftell + fread + ungetc + fgetc + fclose
    // SAFETY: Static NUL-terminated ASCII string literals.
    let fp = unsafe { crt_fopen(c"D:\\sub\\hello.bin".as_ptr().cast(), c"rb".as_ptr().cast()) };
    assert!(!fp.is_null());
    assert_eq!(crt_fseek(fp, 5, 0), 0);
    assert_eq!(crt_ftell(fp), 5);
    let mut buf = [0u8; 7];
    // SAFETY: Valid 7-byte writable stack buffer.
    assert_eq!(unsafe { crt_fread(buf.as_mut_ptr(), 1, 7, fp) }, 7);
    assert_eq!(&buf, b"Leonida");
    assert_eq!(crt_ungetc(i32::from(b'Z'), fp), i32::from(b'Z'));
    assert_eq!(crt_fgetc(fp), i32::from(b'Z'));
    assert_eq!(crt_fseeki64(fp, 0, 2), 0);
    assert_eq!(crt_ftelli64(fp), 16);
    assert_eq!(crt_fclose(fp), 0);

    // Writable overlay stream: fopen("wb") + fwrite + fclose + reopen + fread
    // SAFETY: Static NUL-terminated ASCII strings.
    let wfp = unsafe { crt_fopen(c"out.dat".as_ptr().cast(), c"wb".as_ptr().cast()) };
    assert!(!wfp.is_null());
    let payload = b"Wave7B-Overlay-Data";
    // SAFETY: Readable payload slice.
    assert_eq!(unsafe { crt_fwrite(payload.as_ptr(), 1, payload.len(), wfp) }, payload.len());
    assert_eq!(crt_fclose(wfp), 0);

    // Low-level POSIX fd: _open + _lseeki64 + _read + _close
    // SAFETY: Static NUL-terminated ASCII path.
    let fd = unsafe { crt_open(c"out.dat".as_ptr().cast(), 0, 0) };
    assert!(fd >= 3);
    assert_eq!(crt_lseeki64(fd, 7, 0), 7);
    let mut fd_buf = [0u8; 7];
    // SAFETY: Valid writable 7-byte buffer.
    assert_eq!(unsafe { crt_read(fd, fd_buf.as_mut_ptr(), 7) }, 7);
    assert_eq!(&fd_buf, b"Overlay");
    assert_eq!(crt_close(fd), 0);

    // Low-level write to stdout fd 1
    // SAFETY: Valid static byte slice.
    assert_eq!(unsafe { crt_write(1, b"fd1".as_ptr(), 3) }, 3);
    assert_eq!(host.captured_stdout(), b"fd1");

    // Path traversal rejected
    // SAFETY: Static NUL-terminated ASCII path.
    assert!(unsafe { crt_fopen(c"..\\..\\etc\\passwd".as_ptr().cast(), c"rb".as_ptr().cast()) }.is_null());

    // _wchdir / _wgetcwd / _wstat64
    let sub_w = to_wide("sub");
    // SAFETY: Valid NUL-terminated UTF-16LE buffer.
    assert_eq!(unsafe { crt_wchdir(sub_w.as_ptr()) }, 0);
    let mut cwd_buf = [0u16; 64];
    // SAFETY: Valid writable UTF-16LE buffer.
    assert!(!unsafe { crt_wgetcwd(cwd_buf.as_mut_ptr(), 64) }.is_null());
    let cwd_end = cwd_buf.iter().position(|&c| c == 0).unwrap();
    assert_eq!(String::from_utf16_lossy(&cwd_buf[..cwd_end]), "D:\\sub");

    let mut st = CrtStat64::default();
    let hello_w = to_wide("hello.bin");
    // SAFETY: Valid NUL-terminated UTF-16LE path and aligned `CrtStat64`.
    assert_eq!(unsafe { crt_wstat64(hello_w.as_ptr(), &mut st) }, 0);
    assert_eq!(st.st_size, 16);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn crt_printf_and_scanf_win64_va_list_round_trip() {
    let label = c"Leonida";
    let wide_lbl = to_wide("XBSX");
    let va_args: [u64; 7] = [
        (-42i32) as u32 as u64,
        0xCAFEu64,
        label.as_ptr() as usize as u64,
        wide_lbl.as_ptr() as usize as u64,
        3.25f64.to_bits(),
        u64::from(b'!'),
        1_000_000_000_007u64,
    ];
    let mut out = [0u8; 128];
    let fmt = c"n=%05d x=%#X s=%-8s w=%ls f=%.2f c=%c big=%llu %%";
    // SAFETY: Valid output buffer, NUL-terminated format, and 7-slot Win64 `va_list`.
    let n = unsafe {
        crt_stdio_common_vsprintf(
            0x2,
            out.as_mut_ptr(),
            out.len(),
            fmt.as_ptr().cast(),
            ptr::null_mut(),
            va_args.as_ptr().cast(),
        )
    };
    assert!(n > 0);
    let rendered = std::str::from_utf8(&out[..n as usize]).unwrap();
    assert_eq!(
        rendered,
        "n=-0042 x=0XCAFE s=Leonida  w=XBSX f=3.25 c=! big=1000000000007 %"
    );

    // Wide vswprintf
    let mut wout = [0u16; 64];
    let wfmt = to_wide("v=%d s=%ls");
    let wva: [u64; 2] = [77, wide_lbl.as_ptr() as usize as u64];
    // SAFETY: Valid aligned UTF-16LE output buffer, format, and `va_list`.
    let wn = unsafe {
        crt_stdio_common_vswprintf(
            0x2,
            wout.as_mut_ptr(),
            wout.len(),
            wfmt.as_ptr(),
            ptr::null_mut(),
            wva.as_ptr().cast(),
        )
    };
    assert_eq!(wn, 11);
    assert_eq!(String::from_utf16_lossy(&wout[..wn as usize]), "v=77 s=XBSX");

    // vsnprintf_s truncation
    let mut small = [0u8; 6];
    let s_va: [u64; 1] = [label.as_ptr() as usize as u64];
    // SAFETY: Valid 6-byte output buffer and `va_list`.
    let rc = unsafe {
        crt_stdio_common_vsnprintf_s(
            0x2,
            small.as_mut_ptr(),
            small.len(),
            usize::MAX,
            c"%s".as_ptr().cast(),
            ptr::null_mut(),
            s_va.as_ptr().cast(),
        )
    };
    assert_eq!(rc, -1);
    assert_eq!(&small[..6], b"Leoni\0");

    // Narrow vsscanf
    let mut a = 0i32;
    let mut hex = 0u32;
    let mut flt = 0.0f64;
    let mut word = [0u8; 32];
    let scan_va: [u64; 4] = [
        ptr::addr_of_mut!(a) as usize as u64,
        ptr::addr_of_mut!(hex) as usize as u64,
        ptr::addr_of_mut!(flt) as usize as u64,
        word.as_mut_ptr() as usize as u64,
    ];
    // SAFETY: Valid input, format, and writable destination pointers in `va_list`.
    let matched = unsafe {
        crt_stdio_common_vsscanf(
            0,
            c"-123 0x2A 6.5 hello".as_ptr().cast(),
            usize::MAX,
            c"%d %x %lf %s".as_ptr().cast(),
            ptr::null_mut(),
            scan_va.as_ptr().cast(),
        )
    };
    assert_eq!(matched, 4);
    assert_eq!(a, -123);
    assert_eq!(hex, 0x2A);
    assert!((flt - 6.5).abs() < 1e-9);
    assert_eq!(&word[..6], b"hello\0");

    // Wide vswscanf
    let mut wa = 0i32;
    let wscan_va: [u64; 1] = [ptr::addr_of_mut!(wa) as usize as u64];
    let win = to_wide("num=9876");
    let wscan_fmt = to_wide("num=%d");
    // SAFETY: Valid aligned UTF-16LE input/format and destination pointer.
    let wmatched = unsafe {
        crt_stdio_common_vswscanf(
            0,
            win.as_ptr(),
            usize::MAX,
            wscan_fmt.as_ptr(),
            ptr::null_mut(),
            wscan_va.as_ptr().cast(),
        )
    };
    assert_eq!(wmatched, 1);
    assert_eq!(wa, 9876);
}

extern "win64" fn cmp_i32(a: *const c_void, b: *const c_void) -> i32 {
    // SAFETY: Test passes aligned pointers to `i32` array elements.
    let (va, vb) = unsafe { (*(a.cast::<i32>()), *(b.cast::<i32>())) };
    va.cmp(&vb) as i32
}

#[test]
fn crt_string_math_convert_time_locale_qsort_bsearch_work() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // String & CType
    // SAFETY: Static NUL-terminated C strings.
    assert_eq!(unsafe { crt_stricmp(c"AbCd".as_ptr().cast(), c"aBcD".as_ptr().cast()) }, 0);
    let mut dst = [0u8; 16];
    // SAFETY: Valid 16-byte writable buffer and static C string.
    assert_eq!(unsafe { crt_strcpy_s(dst.as_mut_ptr(), dst.len(), c"a,b,c".as_ptr().cast()) }, 0);
    let mut ctx: *mut u8 = ptr::null_mut();
    // SAFETY: Mutable NUL-terminated buffer and aligned context pointer.
    let t1 = unsafe { crt_strtok_s(dst.as_mut_ptr(), c",".as_ptr().cast(), &mut ctx) };
    // SAFETY: Continuing tokenization with saved context pointer.
    let t2 = unsafe { crt_strtok_s(ptr::null_mut(), c",".as_ptr().cast(), &mut ctx) };
    assert!(!t1.is_null() && !t2.is_null());
    // SAFETY: Tokens are valid NUL-terminated substrings inside `dst`.
    assert_eq!(unsafe { *t1 }, b'a');
    // SAFETY: Tokens are valid NUL-terminated substrings inside `dst`.
    assert_eq!(unsafe { *t2 }, b'b');
    let mut mb = [0u8; 16];
    let wsrc = to_wide("GTA6");
    // SAFETY: Valid aligned wide string and 16-byte destination.
    assert_eq!(unsafe { crt_wcstombs(mb.as_mut_ptr(), wsrc.as_ptr(), mb.len()) }, 4);
    assert_eq!(&mb[..5], b"GTA6\0");

    // Math & Convert
    assert!((crt_erff(1.0) - 0.842_700_8).abs() < 1e-5);
    let mut exp = 0i32;
    // SAFETY: Valid aligned stack `i32`.
    let m = unsafe { crt_frexp(12.0, &mut exp) };
    assert_eq!(exp, 4);
    assert!((m - 0.75).abs() < 1e-12);
    assert!((crt_ldexp(0.75, 4) - 12.0).abs() < 1e-12);
    let mut ipart = 0.0f64;
    // SAFETY: Valid aligned stack `f64`.
    let frac = unsafe { crt_modf(-3.25, &mut ipart) };
    assert_eq!(ipart, -3.0);
    assert!((frac - (-0.25)).abs() < 1e-12);
    assert!(crt_nextafterf(1.0, 2.0) > 1.0);
    assert!((crt_remainderf(5.5, 2.0) - (-0.5)).abs() < 1e-6);
    let nan_v = f64::NAN;
    // SAFETY: Valid aligned stack `f64`.
    assert_eq!(unsafe { crt_dtest(&nan_v) }, 2);

    let mut endp: *const u8 = ptr::null();
    // SAFETY: Static C string and aligned `endp`.
    assert_eq!(unsafe { crt_strtol(c"  -0x10z".as_ptr().cast(), &mut endp, 0) }, -16);
    // SAFETY: `endp` points to `'z'` inside the static literal.
    assert_eq!(unsafe { *endp }, b'z');
    // SAFETY: Static C string and null `endp`.
    assert!((unsafe { crt_strtod(c"1.5e2".as_ptr().cast(), ptr::null_mut()) } - 150.0).abs() < 1e-9);
    let mut itoa_buf = [0u8; 32];
    // SAFETY: Valid 32-byte stack buffer.
    unsafe { crt_itoa(255, itoa_buf.as_mut_ptr(), 16) };
    assert_eq!(&itoa_buf[..3], b"ff\0");

    // qsort & bsearch
    let mut nums = [42i32, -5, 17, 0, 99, 17, -100, 3];
    // SAFETY: Valid aligned array and Win64 comparator.
    unsafe {
        crt_qsort(
            nums.as_mut_ptr().cast(),
            nums.len(),
            std::mem::size_of::<i32>(),
            cmp_i32 as *const c_void,
        );
    }
    assert_eq!(nums, [-100, -5, 0, 3, 17, 17, 42, 99]);
    let key = 42i32;
    // SAFETY: Sorted array and matching key/comparator.
    let found = unsafe {
        crt_bsearch(
            ptr::addr_of!(key).cast(),
            nums.as_ptr().cast(),
            nums.len(),
            std::mem::size_of::<i32>(),
            cmp_i32 as *const c_void,
        )
    };
    assert!(!found.is_null());
    // SAFETY: `found` points to an `i32` inside `nums`.
    assert_eq!(unsafe { *found.cast::<i32>() }, 42);

    // PRNG
    crt_srand(12345);
    let r1 = crt_rand();
    crt_srand(12345);
    assert_eq!(crt_rand(), r1);
    let mut secure = 0u32;
    // SAFETY: Valid aligned stack `u32`.
    assert_eq!(unsafe { crt_rand_s(&mut secure) }, 0);

    // Time & Locale
    let epoch: i64 = 1_704_067_200; // 2024-01-01 00:00:00 UTC
    let mut tm = CrtTm::default();
    // SAFETY: Valid aligned `CrtTm` and `i64`.
    assert_eq!(unsafe { crt_gmtime64_s(&mut tm, &epoch) }, 0);
    assert_eq!(tm.tm_year + 1900, 2024);
    assert_eq!(tm.tm_mon + 1, 1);
    assert_eq!(tm.tm_mday, 1);
    // SAFETY: Valid aligned `CrtTm`.
    assert_eq!(unsafe { crt_mkgmtime64(&mut tm) }, epoch);

    let mut tbuf = [0u8; 64];
    // SAFETY: Valid writable buffer, format, and `CrtTm`.
    let tlen = unsafe {
        crt_strftime(
            tbuf.as_mut_ptr(),
            tbuf.len(),
            c"%Y-%m-%d %H:%M:%S".as_ptr().cast(),
            &tm,
        )
    };
    assert_eq!(&tbuf[..tlen], b"2024-01-01 00:00:00");

    let mut wtbuf = [0u16; 64];
    let wtfmt = to_wide("%F");
    // SAFETY: Valid writable UTF-16 buffer, format, and `CrtTm`.
    let wtlen = unsafe {
        crt_ucrt_wcsftime(wtbuf.as_mut_ptr(), wtbuf.len(), wtfmt.as_ptr(), &tm, ptr::null())
    };
    assert_eq!(String::from_utf16_lossy(&wtbuf[..wtlen]), "2024-01-01");

    let pctype = crt_pctype_func();
    assert!(!pctype.is_null());
    // SAFETY: `pctype` points to static 256-entry table.
    assert_ne!(unsafe { *pctype.add(usize::from(b'A')) } & 0x0001, 0);
    assert!(!crt_localeconv().is_null());
    let days = crt_getdays();
    let months = crt_getmonths();
    assert!(!days.is_null() && !months.is_null());
    // SAFETY: Both were allocated via `crt_malloc`.
    unsafe {
        crt_free(days.cast());
        crt_free(months.cast());
    }
}

extern "win64" fn init_once_cb(
    _init_once: *mut usize,
    param: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    // SAFETY: Test passes pointer to `AtomicU32` counter.
    let counter = unsafe { &*(param.cast::<AtomicU32>()) };
    counter.fetch_add(1, Ordering::SeqCst);
    // SAFETY: `context` is valid writable `*mut *mut c_void` from `InitOnceExecuteOnce`.
    unsafe { *context = 0x1234_0000usize as *mut c_void };
    TRUE
}

extern "win64" fn tp_work_cb(_inst: *mut c_void, ctx: *mut c_void, _work: usize) {
    // SAFETY: Test passes pointer to `AtomicU32`.
    let counter = unsafe { &*(ctx.cast::<AtomicU32>()) };
    counter.fetch_add(1, Ordering::SeqCst);
}

extern "win64" fn tp_timer_cb(_inst: *mut c_void, ctx: *mut c_void, _timer: usize) {
    // SAFETY: Test passes pointer to `AtomicU32`.
    let counter = unsafe { &*(ctx.cast::<AtomicU32>()) };
    counter.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn win32_sync_init_once_slist_and_threadpool_work() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // InitOnceExecuteOnce executes exactly once and caches context
    let mut once_slot: usize = 0;
    let calls = AtomicU32::new(0);
    let mut ctx_out: *mut c_void = ptr::null_mut();
    for _ in 0..4 {
        // SAFETY: Valid stack `once_slot`, callback, counter, and output pointer.
        let ok = unsafe {
            InitOnceExecuteOnce(
                &mut once_slot,
                init_once_cb as *const c_void,
                ptr::addr_of!(calls).cast_mut().cast(),
                &mut ctx_out,
            )
        };
        assert_eq!(ok, TRUE);
        assert_eq!(ctx_out as usize, 0x1234_0000);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Semaphore + Mutex
    let sem = CreateSemaphoreW(ptr::null(), 1, 2, ptr::null());
    assert_ne!(sem, 0);
    assert_eq!(WaitForSingleObjectEx(sem, 50, FALSE), WAIT_OBJECT_0);
    assert_eq!(WaitForSingleObjectEx(sem, 5, FALSE), WAIT_TIMEOUT);
    let mut prev = -1i32;
    // SAFETY: Valid aligned stack `i32`.
    assert_eq!(unsafe { ReleaseSemaphore(sem, 2, &mut prev) }, TRUE);
    assert_eq!(prev, 0);
    assert_eq!(WaitForSingleObjectEx(sem, 50, FALSE), WAIT_OBJECT_0);
    assert_eq!(CloseHandle(sem), TRUE);

    let mtx = CreateMutexA(ptr::null(), TRUE, ptr::null());
    assert_ne!(mtx, 0);
    assert_eq!(ReleaseMutex(mtx), TRUE);
    assert_eq!(CloseHandle(mtx), TRUE);

    // SList push & flush
    let mut head = SListHeader::default();
    // SAFETY: Valid 16-byte aligned `SListHeader`.
    unsafe { InitializeSListHead(&mut head) };
    let mut e1 = SListEntry { next: ptr::null_mut() };
    let mut e2 = SListEntry { next: ptr::null_mut() };
    // SAFETY: Valid 16-byte aligned `SListHeader` and `SListEntry` nodes.
    unsafe {
        assert!(InterlockedPushEntrySList(&mut head, &mut e1).is_null());
        assert_eq!(InterlockedPushEntrySList(&mut head, &mut e2), &mut e1 as *mut SListEntry);
        let flushed = InterlockedFlushSList(&mut head);
        assert_eq!(flushed, &mut e2 as *mut SListEntry);
        assert_eq!((*flushed).next, &mut e1 as *mut SListEntry);
        assert!(InterlockedFlushSList(&mut head).is_null());
    }

    // Threadpool work
    let work_hits = AtomicU32::new(0);
    let work = CreateThreadpoolWork(
        tp_work_cb as *const c_void,
        ptr::addr_of!(work_hits).cast_mut().cast(),
        ptr::null(),
    );
    assert_ne!(work, 0);
    for _ in 0..5 {
        SubmitThreadpoolWork(work);
    }
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    assert_eq!(work_hits.load(Ordering::SeqCst), 5);
    CloseThreadpoolWork(work);

    // Threadpool timer (one-shot 5ms)
    let timer_hits = AtomicU32::new(0);
    let timer = CreateThreadpoolTimer(
        tp_timer_cb as *const c_void,
        ptr::addr_of!(timer_hits).cast_mut().cast(),
        ptr::null(),
    );
    assert_ne!(timer, 0);
    let due_5ms: i64 = -50_000; // 5ms relative in 100ns units
    // SAFETY: Valid aligned `i64` due time.
    unsafe { SetThreadpoolTimer(timer, &due_5ms, 0, 0) };
    let deadline = Instant::now() + Duration::from_secs(2);
    while timer_hits.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(timer_hits.load(Ordering::SeqCst) >= 1);
    WaitForThreadpoolTimerCallbacks(timer, TRUE);
    CloseThreadpoolTimer(timer);
}

#[test]
fn win32_core_fs_times_sys_locale_com_advapi_ntuser_mf_crypto_net_work() {
    let base = std::env::temp_dir().join(format!("leonida-w7b-corefs-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let host = HleHostState::with_vfs_root(&base).unwrap();
    host.set_writable_overlay_root(&base).unwrap();
    let _guard = host.activate();

    // Core FS: mkdir + CreateFileA + WriteFile + SetFilePointer + SetEndOfFile + CopyFile2 + MoveFileExW + DeleteFileW + rmdir
    let dir_w = to_wide("nested");
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    assert_eq!(unsafe { CreateDirectoryW(dir_w.as_ptr(), ptr::null()) }, TRUE);
    // SAFETY: Valid NUL-terminated ASCII path.
    let h = unsafe {
        CreateFileA(
            c"nested\\a.txt".as_ptr().cast(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            ptr::null(),
            CREATE_ALWAYS,
            0,
            0,
        )
    };
    assert_ne!(h, INVALID_HANDLE_VALUE);
    let mut written = 0u32;
    // SAFETY: Valid buffer and aligned `written`.
    assert_eq!(unsafe { WriteFile(h, b"0123456789".as_ptr(), 10, &mut written, ptr::null_mut()) }, TRUE);
    // SAFETY: Null high-part pointer.
    assert_eq!(unsafe { SetFilePointer(h, 5, ptr::null_mut(), 0) }, 5);
    assert_eq!(SetEndOfFile(h), TRUE);
    let mut info = ByHandleFileInformation::default();
    // SAFETY: Valid aligned `ByHandleFileInformation`.
    assert_eq!(unsafe { GetFileInformationByHandle(h, &mut info) }, TRUE);
    assert_eq!(info.n_file_size_low, 5);
    assert_eq!(CloseHandle(h), TRUE);

    let a_w = to_wide("nested\\a.txt");
    let b_w = to_wide("nested\\b.txt");
    let c_w = to_wide("nested\\c.txt");
    // SAFETY: Valid NUL-terminated UTF-16LE paths.
    assert_eq!(unsafe { CopyFile2(a_w.as_ptr(), b_w.as_ptr(), ptr::null()) }, 0);
    // SAFETY: Valid NUL-terminated UTF-16LE paths.
    assert_eq!(unsafe { MoveFileExW(b_w.as_ptr(), c_w.as_ptr(), 1) }, TRUE);
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    let hc = unsafe { CreateFile2(c_w.as_ptr(), GENERIC_READ, 0, OPEN_EXISTING, ptr::null()) };
    assert_ne!(hc, INVALID_HANDLE_VALUE);
    let mut rbuf = [0u8; 8];
    let mut rread = 0u32;
    // SAFETY: Valid buffer and aligned `rread`.
    assert_eq!(unsafe { ReadFile(hc, rbuf.as_mut_ptr(), 8, &mut rread, ptr::null_mut()) }, TRUE);
    assert_eq!(&rbuf[..rread as usize], b"01234");
    assert_eq!(CloseHandle(hc), TRUE);

    // Symlink / hardlink rejected with ERROR_ACCESS_DENIED
    assert_eq!(CreateHardLinkW(b_w.as_ptr(), a_w.as_ptr(), ptr::null()), FALSE);
    assert_eq!(host.last_error(), ERROR_ACCESS_DENIED);
    assert_eq!(CreateSymbolicLinkW(b_w.as_ptr(), a_w.as_ptr(), 0), 0);
    assert_eq!(host.last_error(), ERROR_ACCESS_DENIED);

    // SAFETY: Valid NUL-terminated UTF-16LE paths.
    assert_eq!(unsafe { DeleteFileW(a_w.as_ptr()) }, TRUE);
    // SAFETY: Valid NUL-terminated UTF-16LE paths.
    assert_eq!(unsafe { DeleteFileW(c_w.as_ptr()) }, TRUE);
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    assert_eq!(unsafe { RemoveDirectoryW(dir_w.as_ptr()) }, TRUE);

    // FileTime <-> SystemTime round-trip
    let st_in = SystemTimeWin32 {
        w_year: 2026,
        w_month: 11,
        w_day_of_week: 1,
        w_day: 30,
        w_hour: 10,
        w_minute: 22,
        w_second: 30,
        w_milliseconds: 500,
    };
    let mut ft = FileTime::default();
    let mut st_out = SystemTimeWin32::default();
    // SAFETY: Valid aligned `SystemTimeWin32` and `FileTime`.
    assert_eq!(unsafe { SystemTimeToFileTime(&st_in, &mut ft) }, TRUE);
    // SAFETY: Valid aligned `FileTime` and `SystemTimeWin32`.
    assert_eq!(unsafe { FileTimeToSystemTime(&ft, &mut st_out) }, TRUE);
    assert_eq!(st_out.w_year, 2026);
    assert_eq!(st_out.w_month, 11);
    assert_eq!(st_out.w_day, 30);
    assert_eq!(st_out.w_milliseconds, 500);

    // EncodePointer / DecodePointer & Sys/Locale
    let raw_ptr = 0x0000_1234_5678_9ABCusize as *mut c_void;
    let enc = EncodePointer(raw_ptr);
    assert_ne!(enc, raw_ptr);
    assert_eq!(DecodePointer(enc), raw_ptr);

    let mut lpi_len = 0u32;
    // SAFETY: Valid aligned `lpi_len`.
    assert_eq!(unsafe { GetLogicalProcessorInformation(ptr::null_mut(), &mut lpi_len) }, FALSE);
    assert!(lpi_len >= std::mem::size_of::<SystemLogicalProcessorInfo>() as u32);
    let mut lpi_buf = vec![
        SystemLogicalProcessorInfo::default();
        lpi_len as usize / std::mem::size_of::<SystemLogicalProcessorInfo>()
    ];
    // SAFETY: Valid aligned output buffer and length.
    assert_eq!(unsafe { GetLogicalProcessorInformation(lpi_buf.as_mut_ptr(), &mut lpi_len) }, TRUE);

    // SAFETY: Valid NUL-terminated ASCII module names.
    assert_ne!(unsafe { GetModuleHandleA(c"kernel32.dll".as_ptr().cast()) }, 0);
    // SAFETY: Valid NUL-terminated ASCII module names.
    assert_ne!(unsafe { LoadLibraryA(c"advapi32.dll".as_ptr().cast()) }, 0);

    let mut cpi = CpInfo::default();
    // SAFETY: Valid aligned `CpInfo`.
    assert_eq!(unsafe { GetCPInfo(65001, &mut cpi) }, TRUE);
    assert_eq!(cpi.max_char_size, 4);
    let mut loc_buf = [0u16; 32];
    // SAFETY: Valid writable UTF-16 buffer.
    let loc_n = unsafe { GetUserDefaultLocaleName(loc_buf.as_mut_ptr(), 32) };
    assert_eq!(String::from_utf16_lossy(&loc_buf[..(loc_n - 1) as usize]), "en-US");
    let w1 = to_wide("Hello");
    let w2 = to_wide("hello");
    // SAFETY: Valid aligned NUL-terminated UTF-16LE strings.
    assert_eq!(unsafe { CompareStringEx(ptr::null(), 1, w1.as_ptr(), -1, w2.as_ptr(), -1, ptr::null(), ptr::null(), 0) }, 2);
    let mut upper_out = [0u16; 16];
    // SAFETY: Valid aligned input/output UTF-16 buffers.
    let map_n = unsafe { LCMapStringEx(ptr::null(), 0x200, w2.as_ptr(), -1, upper_out.as_mut_ptr(), 16, ptr::null(), ptr::null(), 0) };
    assert_eq!(String::from_utf16_lossy(&upper_out[..(map_n - 1) as usize]), "HELLO");

    // COM: CoInitializeEx + CoCreateGuid + StringFromGUID2 + CoCreateInstance + CoUninitialize
    assert_eq!(CoInitializeEx(ptr::null_mut(), 0), 0);
    let mut guid = Win32Guid::default();
    // SAFETY: Valid aligned `Win32Guid`.
    assert_eq!(unsafe { CoCreateGuid(&mut guid) }, 0);
    assert_eq!(guid.data3 & 0xF000, 0x4000);
    let mut guid_str = [0u16; 40];
    // SAFETY: Valid aligned `Win32Guid` and 40-unit UTF-16 buffer.
    let gn = unsafe { StringFromGUID2(&guid, guid_str.as_mut_ptr(), 40) };
    assert_eq!(gn, 39);
    let gs = String::from_utf16_lossy(&guid_str[..38]);
    assert!(gs.starts_with('{') && gs.ends_with('}'));
    let mut obj_out: *mut c_void = ptr::dangling_mut();
    // SAFETY: Valid aligned output pointer.
    assert_ne!(unsafe { CoCreateInstance(&guid, ptr::null_mut(), 1, &guid, &mut obj_out) }, 0);
    assert!(obj_out.is_null());
    CoUninitialize();

    // ADVAPI32: ETW & Registry
    let mut etw_h = 0u64;
    // SAFETY: Valid aligned `etw_h`.
    assert_eq!(unsafe { EventRegister(&guid, ptr::null(), ptr::null_mut(), &mut etw_h) }, ERROR_SUCCESS);
    assert_ne!(etw_h, 0);
    assert_eq!(EventSetInformation(etw_h, 0, ptr::null(), 0), ERROR_SUCCESS);
    assert_eq!(EventWriteTransfer(etw_h, ptr::null(), ptr::null(), ptr::null(), 0, ptr::null()), ERROR_SUCCESS);
    assert_eq!(EventUnregister(etw_h), ERROR_SUCCESS);
    let mut hk = 1usize;
    let subkey = to_wide("SOFTWARE\\OfflineTest");
    // SAFETY: Valid NUL-terminated UTF-16LE key and aligned `hk`.
    assert_eq!(unsafe { RegOpenKeyExW(0x8000_0002, subkey.as_ptr(), 0, 0, &mut hk) }, ERROR_FILE_NOT_FOUND as i32);
    assert_eq!(hk, 0);
    // SAFETY: Valid NUL-terminated UTF-16LE value name with null optional out-pointers.
    assert_eq!(unsafe { RegQueryValueExW(0, subkey.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) }, ERROR_FILE_NOT_FOUND as i32);
    assert_eq!(RegCloseKey(0), ERROR_SUCCESS as i32);

    // NTUser window + message loop + WM_QUIT on close
    let wc = WndClassExA {
        cb_size: std::mem::size_of::<WndClassExA>() as u32,
        style: 0,
        lpfn_wnd_proc: DefWindowProcA as *const c_void,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: ptr::null(),
        lpsz_class_name: c"LeonidaClass".as_ptr().cast(),
        h_icon_sm: 0,
    };
    // SAFETY: Valid stack `WndClassExA`.
    assert_ne!(unsafe { RegisterClassExA(&wc) }, 0);
    // SAFETY: Valid static C strings.
    let hwnd = unsafe {
        CreateWindowExA(
            0,
            c"LeonidaClass".as_ptr().cast(),
            c"Leonida".as_ptr().cast(),
            0,
            0,
            0,
            1280,
            720,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    };
    assert_ne!(hwnd, 0);
    assert_eq!(ShowWindow(hwnd, 5), FALSE);
    assert_eq!(ShowWindow(hwnd, 5), TRUE);
    let mut msg = Win32Msg::default();
    // SAFETY: Valid aligned `Win32Msg`.
    assert_eq!(unsafe { PeekMessageA(&mut msg, hwnd, 0, 0, 1) }, FALSE);
    assert!(enqueue_ntuser_message(
        hwnd,
        Win32Msg {
            hwnd,
            message: 0x0010, // WM_CLOSE
            ..Win32Msg::default()
        }
    ));
    // SAFETY: Valid aligned `Win32Msg`.
    assert_eq!(unsafe { PeekMessageA(&mut msg, hwnd, 0, 0, 1) }, TRUE);
    assert_eq!(msg.message, 0x0010);
    assert_eq!(TranslateMessage(&msg), FALSE);
    // SAFETY: Valid aligned `Win32Msg`.
    let _ = unsafe { DispatchMessageA(&msg) };
    // DefWindowProcA marked closed -> next PeekMessageA synthesizes WM_QUIT (0x0012)
    // SAFETY: Valid aligned `Win32Msg`.
    assert_eq!(unsafe { PeekMessageA(&mut msg, hwnd, 0, 0, 1) }, TRUE);
    assert_eq!(msg.message, 0x0012);

    // Media Foundation offline local-only resolver
    assert_eq!(MFStartup(0x0002_0070, 0), 0);
    assert!(MFGetSystemTime() > 0);
    let mut mf_out: *mut c_void = ptr::null_mut();
    // SAFETY: Valid aligned output pointer.
    assert_eq!(unsafe { MFCreateSourceResolver(&mut mf_out) }, 0);
    assert!(!mf_out.is_null());
    // SAFETY: Release local `IMFSourceResolver` COM object via vtable slot 2 (`Release`).
    unsafe {
        let vtbl = *(mf_out as *const *const *const ());
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        assert_eq!(release(mf_out), 0);
    }
    assert_eq!(MFShutdown(), 0);

    // Crypt32 offline + BCryptOpenAlgorithmProvider/Close
    assert!(CertOpenSystemStoreW(0, to_wide("MY").as_ptr()).is_null());
    assert!(CertFindChainInStore(ptr::null_mut(), 0, 0, 0, ptr::null(), ptr::null()).is_null());
    CertFreeCertificateChain(ptr::null());
    assert_eq!(CertCloseStore(ptr::null_mut(), 0), TRUE);
    let mut alg_h: *mut c_void = ptr::null_mut();
    let rng_w = to_wide("RNG");
    // SAFETY: Valid aligned output handle and NUL-terminated UTF-16LE algorithm ID.
    assert_eq!(unsafe { BCryptOpenAlgorithmProvider(&mut alg_h, rng_w.as_ptr(), ptr::null(), 0) }, 0);
    assert!(!alg_h.is_null());
    assert_eq!(BCryptCloseAlgorithmProvider(alg_h, 0), 0);

    // WS2_32 strictly offline + WinHttpCrackUrl offline
    let mut wsa = WsaData {
        w_version: 0,
        w_high_version: 0,
        i_max_sockets: 0,
        i_max_udp_dg: 0,
        lp_vendor_info: ptr::null_mut(),
        sz_description: [0; 257],
        sz_system_status: [0; 129],
    };
    assert_eq!(WSAStartup(0x0202, ptr::addr_of_mut!(wsa).cast()), 0);
    assert_eq!(wsa.w_high_version, 0x0202);
    assert_eq!(ws2_htons(0x1234), 0x3412);
    assert_eq!(ws2_ntohl(ws2_htonl(0x0102_0304)), 0x0102_0304);
    // SAFETY: Static NUL-terminated ASCII IP string.
    assert_eq!(unsafe { ws2_inet_addr(c"127.0.0.1".as_ptr().cast()) }, u32::from_ne_bytes([127, 0, 0, 1]));
    let mut hname = [0u8; 32];
    // SAFETY: Valid 32-byte writable buffer.
    assert_eq!(unsafe { ws2_gethostname(hname.as_mut_ptr(), 32) }, 0);
    assert!(hname.starts_with(b"xbox-offline\0"));
    assert_eq!(ws2_socket(2, 1, 6), INVALID_SOCKET);
    assert_eq!(WSAGetLastError(), WSAENETUNREACH);
    assert_eq!(SOCKET_ERROR, -1);
    assert_eq!(WSACleanup(), 0);

    // WinHttpCrackUrl offline URL parsing (buffer copy mode)
    let url = to_wide("https://offline.local:8443/v1/status?mode=local");
    let mut scheme_b = [0u16; 16];
    let mut host_b = [0u16; 64];
    let mut path_b = [0u16; 64];
    let mut extra_b = [0u16; 64];
    let mut comp = UrlComponentsW {
        dw_struct_size: std::mem::size_of::<UrlComponentsW>() as u32,
        _pad0: 0,
        lpsz_scheme: scheme_b.as_mut_ptr(),
        dw_scheme_length: scheme_b.len() as u32,
        n_scheme: 0,
        lpsz_host_name: host_b.as_mut_ptr(),
        dw_host_name_length: host_b.len() as u32,
        n_port: 0,
        _pad1: 0,
        lpsz_user_name: ptr::null_mut(),
        dw_user_name_length: 0,
        _pad2: 0,
        lpsz_password: ptr::null_mut(),
        dw_password_length: 0,
        _pad3: 0,
        lpsz_url_path: path_b.as_mut_ptr(),
        dw_url_path_length: path_b.len() as u32,
        _pad4: 0,
        lpsz_extra_info: extra_b.as_mut_ptr(),
        dw_extra_info_length: extra_b.len() as u32,
        _pad5: 0,
    };
    // SAFETY: Valid aligned UTF-16LE URL and `UrlComponentsW` with valid component buffers.
    assert_eq!(unsafe { WinHttpCrackUrl(url.as_ptr(), 0, 0, &mut comp) }, TRUE);
    assert_eq!(comp.n_scheme, 2);
    assert_eq!(comp.n_port, 8443);
    assert_eq!(String::from_utf16_lossy(&scheme_b[..comp.dw_scheme_length as usize]), "https");
    assert_eq!(String::from_utf16_lossy(&host_b[..comp.dw_host_name_length as usize]), "offline.local");
    assert_eq!(String::from_utf16_lossy(&path_b[..comp.dw_url_path_length as usize]), "/v1/status");
    assert_eq!(String::from_utf16_lossy(&extra_b[..comp.dw_extra_info_length as usize]), "?mode=local");

    let _ = fs::remove_dir_all(&base);
}

// ---- Wave 7B Round 2 Adversarial Regressions -------------------------------

extern "win64" fn tp_gs_teb_cb(_inst: *mut c_void, ctx: *mut c_void, _work: usize) {
    // SAFETY: Test passes pointer to `AtomicU32` to record observed TEB self-pointer validity.
    let out = unsafe { &*(ctx.cast::<AtomicU32>()) };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let teb_self: u64;
        // SAFETY: Threadpool worker installs `ScopedGuestGs` pointing `GS:` at `GuestTeb` whose
        // self-pointer lives at `gs:[0x30]`.
        unsafe {
            core::arch::asm!("mov {}, gs:[0x30]", out(reg) teb_self, options(nostack, readonly));
        }
        if teb_self != 0 {
            out.fetch_add(1, Ordering::SeqCst);
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        out.fetch_add(1, Ordering::SeqCst);
    }
}

extern "win64" fn custom_atom_wndproc(
    _hwnd: usize,
    msg: u32,
    wparam: usize,
    _lparam: isize,
) -> isize {
    if msg == 0x0401 {
        (wparam + 7) as isize
    } else {
        0
    }
}

#[test]
fn round2_printf_scanf_and_stdio_hardening() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. `_CRT_INTERNAL_SCANF_SECURECRT` (0x0001): extra buffer-size slot after %s
    let mut word = [0u8; 8];
    let mut num = 0i32;
    let va_sec: [u64; 3] = [
        word.as_mut_ptr() as usize as u64,
        word.len() as u64,
        ptr::addr_of_mut!(num) as usize as u64,
    ];
    // SAFETY: Valid input, format, and secure `va_list` with buffer-size slot.
    let n = unsafe {
        crt_stdio_common_vsscanf(
            0x0001,
            c"hello 42".as_ptr().cast(),
            usize::MAX,
            c"%s %d".as_ptr().cast(),
            ptr::null_mut(),
            va_sec.as_ptr().cast(),
        )
    };
    assert_eq!(n, 2);
    assert_eq!(&word[..6], b"hello\0");
    assert_eq!(num, 42);

    // Secure scanf rejects buffer overflow cleanly
    let mut tiny = [0xAAu8; 4];
    let mut num2 = 99i32;
    let va_ovf: [u64; 3] = [
        tiny.as_mut_ptr() as usize as u64,
        tiny.len() as u64,
        ptr::addr_of_mut!(num2) as usize as u64,
    ];
    // SAFETY: Valid input, format, and secure `va_list`.
    let n_ovf = unsafe {
        crt_stdio_common_vsscanf(
            0x0001,
            c"toolongword 77".as_ptr().cast(),
            usize::MAX,
            c"%s %d".as_ptr().cast(),
            ptr::null_mut(),
            va_ovf.as_ptr().cast(),
        )
    };
    assert_eq!(n_ovf, 0);
    assert_eq!(tiny[0], 0);
    assert_eq!(num2, 99);

    // 2. Scanf i64::MIN without debug panic + %I32d / %Id + wide non-ASCII %c & %n
    let mut min_i64 = 0i64;
    let mut i32_v = 0i32;
    let mut isize_v = 0i64;
    let va_min: [u64; 3] = [
        ptr::addr_of_mut!(min_i64) as usize as u64,
        ptr::addr_of_mut!(i32_v) as usize as u64,
        ptr::addr_of_mut!(isize_v) as usize as u64,
    ];
    // SAFETY: Valid input, format, and writable destinations.
    let n_min = unsafe {
        crt_stdio_common_vsscanf(
            0,
            c"-9223372036854775808 123 456".as_ptr().cast(),
            usize::MAX,
            c"%lld %I32d %Id".as_ptr().cast(),
            ptr::null_mut(),
            va_min.as_ptr().cast(),
        )
    };
    assert_eq!(n_min, 3);
    assert_eq!(min_i64, i64::MIN);
    assert_eq!(i32_v, 123);
    assert_eq!(isize_v, 456);

    // Wide non-ASCII %c preserves exact UTF-16 code unit and %n reports UTF-16 unit count
    let wide_in = [0x03A9u16, b'X' as u16, 0]; // 'Ω', 'X'
    let wide_fmt = to_wide("%c%n");
    let mut ch_out = 0u16;
    let mut pos_out = 0i32;
    let va_wide: [u64; 2] = [
        ptr::addr_of_mut!(ch_out) as usize as u64,
        ptr::addr_of_mut!(pos_out) as usize as u64,
    ];
    // SAFETY: Valid aligned UTF-16LE input/format and writable destinations.
    let wn = unsafe {
        crt_stdio_common_vswscanf(
            0,
            wide_in.as_ptr(),
            usize::MAX,
            wide_fmt.as_ptr(),
            ptr::null_mut(),
            va_wide.as_ptr().cast(),
        )
    };
    assert_eq!(wn, 1);
    assert_eq!(ch_out, 0x03A9);
    assert_eq!(pos_out, 1);

    // 3. Printf `%n` disabled (never writes memory), legacy `_vsnprintf` returns -1 on truncation,
    //    `vsprintf_s` zeroes dst[0] on overflow and rejects null/0 buf
    let mut sentinel = 0x5555_5555i32;
    let va_n: [u64; 1] = [ptr::addr_of_mut!(sentinel) as usize as u64];
    let mut pbuf = [0u8; 32];
    // SAFETY: Valid output buffer and `va_list`.
    let pn = unsafe {
        crt_stdio_common_vsprintf(
            0x2,
            pbuf.as_mut_ptr(),
            pbuf.len(),
            c"abc%ndef".as_ptr().cast(),
            ptr::null_mut(),
            va_n.as_ptr().cast(),
        )
    };
    assert_eq!(pn, 6);
    assert_eq!(sentinel, 0x5555_5555);

    // Legacy vsnprintf (options = 0) returns -1 on truncation
    let mut small = [0u8; 4];
    let empty_va: [u64; 1] = [0];
    // SAFETY: Valid 4-byte buffer and format.
    let leg = unsafe {
        crt_stdio_common_vsprintf(
            0,
            small.as_mut_ptr(),
            small.len(),
            c"abcdef".as_ptr().cast(),
            ptr::null_mut(),
            empty_va.as_ptr().cast(),
        )
    };
    assert_eq!(leg, -1);
    assert_eq!(&small, b"abc\0");

    // vsprintf_s overflow zeroes dst[0] and returns -1; null buffer returns -1
    let mut sbuf = [b'X'; 4];
    // SAFETY: Valid 4-byte buffer and format.
    let sec_rc = unsafe {
        vk_linux_hle::win32_crt_printf::crt_stdio_common_vsprintf_s(
            0,
            sbuf.as_mut_ptr(),
            sbuf.len(),
            c"abcdef".as_ptr().cast(),
            ptr::null_mut(),
            empty_va.as_ptr().cast(),
        )
    };
    assert_eq!(sec_rc, -1);
    assert_eq!(sbuf[0], 0);
    assert_eq!(
        // SAFETY: Null buffer test for secure vsprintf_s.
        unsafe {
            vk_linux_hle::win32_crt_printf::crt_stdio_common_vsprintf_s(
                0,
                ptr::null_mut(),
                0,
                c"hi".as_ptr().cast(),
                ptr::null_mut(),
                empty_va.as_ptr().cast(),
            )
        },
        -1
    );

    // 4. Invalid/closed/stdin FILE* write must fail (return 0 / -1) and NOT pollute stdout
    let bad_fp = 0xDEAD_BEEFusize as *mut c_void;
    // SAFETY: Valid byte slice passed to invalid stream.
    assert_eq!(unsafe { crt_fwrite(b"nope".as_ptr(), 1, 4, bad_fp) }, 0);
    // SAFETY: Valid byte slice passed to null stream.
    assert_eq!(unsafe { crt_fwrite(b"nope".as_ptr(), 1, 4, ptr::null_mut()) }, 0);
    assert_eq!(
        // SAFETY: Valid byte slice passed to stdin stream (`__acrt_iob_func(0)`).
        unsafe {
            crt_fwrite(
                b"nope".as_ptr(),
                1,
                4,
                vk_linux_hle::win32_crt::crt_acrt_iob_func(0),
            )
        },
        0
    );
    assert_eq!(
        // SAFETY: Valid format passed to invalid stream.
        unsafe {
            vk_linux_hle::win32_crt_printf::crt_stdio_common_vfprintf(
                0,
                bad_fp,
                c"nope".as_ptr().cast(),
                ptr::null_mut(),
                empty_va.as_ptr().cast(),
            )
        },
        -1
    );
    assert!(host.captured_stdout().is_empty());
}

#[test]
fn round2_math_time_fs_locale_net_and_threadpool_teb_regressions() {
    let base = std::env::temp_dir().join(format!("leonida-w7b-r2-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let host = HleHostState::with_vfs_root(&base).unwrap();
    host.set_writable_overlay_root(&base).unwrap();
    let _guard = host.activate();

    // 1. strtoul("-2") wraps to 0xFFFF_FFFE with errno == 0; strtol("0xZZ") == 0 & endptr = "xZZ"
    vk_linux_hle::win32_crt_runtime::crt_set_errno_fn(0);
    assert_eq!(
        // SAFETY: Static C string literal.
        unsafe { vk_linux_hle::win32_crt_math::crt_strtoul(c"-2".as_ptr().cast(), ptr::null_mut(), 10) },
        0xFFFF_FFFE
    );
    let mut err_val = -1i32;
    // SAFETY: Valid aligned stack `i32`.
    assert_eq!(unsafe { vk_linux_hle::win32_crt_runtime::crt_get_errno(&mut err_val) }, 0);
    assert_eq!(err_val, 0);

    let mut endp: *const u8 = ptr::null();
    // SAFETY: Static C string literal and aligned `endp`.
    assert_eq!(unsafe { crt_strtol(c"0xZZ".as_ptr().cast(), &mut endp, 0) }, 0);
    // SAFETY: `endp` points inside the static literal.
    assert_eq!(unsafe { *endp }, b'x');
    assert_eq!(vk_linux_hle::win32_crt_math::crt_lroundf(1e20_f32), i32::MIN);

    // 2. _difftime64(i64::MAX, i64::MIN) does not overflow/panic; _gmtime64_s rejects > 3000-12-31
    let diff = vk_linux_hle::win32_crt_time::crt_difftime64(i64::MAX, i64::MIN);
    assert!(diff > 1.8e19);
    let mut tm = CrtTm::default();
    let too_big = i64::MAX;
    // SAFETY: Valid aligned `CrtTm` and `i64`.
    assert_ne!(unsafe { crt_gmtime64_s(&mut tm, &too_big) }, 0);
    // Non-ASCII UTF-8 preserved in _Wcsftime
    let epoch = 1_704_067_200i64;
    // SAFETY: Valid aligned `CrtTm` and `i64`.
    assert_eq!(unsafe { crt_gmtime64_s(&mut tm, &epoch) }, 0);
    let mut wbuf = [0u16; 64];
    let wfmt = to_wide("年%Y");
    // SAFETY: Valid writable UTF-16LE buffer and `CrtTm`.
    let wn = unsafe { crt_ucrt_wcsftime(wbuf.as_mut_ptr(), wbuf.len(), wfmt.as_ptr(), &tm, ptr::null()) };
    assert_eq!(String::from_utf16_lossy(&wbuf[..wn]), "年2024");

    // 3. _wrename(".") rejected; CreateDirectoryW on existing dir returns ERROR_ALREADY_EXISTS
    let dot_w = to_wide(".");
    let moved_w = to_wide("moved");
    // SAFETY: Valid NUL-terminated UTF-16LE strings.
    assert_eq!(unsafe { vk_linux_hle::win32_crt_runtime::crt_wrename(dot_w.as_ptr(), moved_w.as_ptr()) }, -1);

    let dir_w = to_wide("exists_dir");
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    assert_eq!(unsafe { CreateDirectoryW(dir_w.as_ptr(), ptr::null()) }, TRUE);
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    assert_eq!(unsafe { CreateDirectoryW(dir_w.as_ptr(), ptr::null()) }, FALSE);
    assert_eq!(host.last_error(), vk_linux_hle::abi::ERROR_ALREADY_EXISTS);

    // 4. OpenThread returns real closable handle; GetModuleHandleExW(FROM_ADDRESS, null) -> FALSE
    let tid = vk_linux_hle::kernelbase::GetCurrentThreadId();
    let th = vk_linux_hle::win32_threadpool::OpenThread(0x1FFFFF, FALSE, tid);
    assert_ne!(th, 0);
    assert_ne!(th, vk_linux_hle::abi::CURRENT_THREAD_PSEUDO_HANDLE);
    assert_eq!(CloseHandle(th), TRUE);

    let mut hmod = 1usize;
    assert_eq!(
        // SAFETY: Valid aligned `hmod`.
        unsafe { vk_linux_hle::win32_core_sys::GetModuleHandleExW(0x4, ptr::null(), &mut hmod) },
        FALSE
    );
    assert_eq!(hmod, 0);
    assert_eq!(host.last_error(), vk_linux_hle::abi::ERROR_MOD_NOT_FOUND);

    // 5. GetLocaleInfoEx LOCALE_IDIGITS (0x11) with 2-byte aligned buffer + LOCALE_RETURN_NUMBER
    let mut unaligned_pair = [0u16; 3];
    // SAFETY: `unaligned_pair[1..3]` is 2-byte aligned (not 4-byte aligned) with room for 2 u16s.
    let ln = unsafe {
        vk_linux_hle::win32_core_locale::GetLocaleInfoEx(
            ptr::null(),
            0x2000_0000 | 0x0000_0011,
            unaligned_pair.as_mut_ptr().add(1),
            2,
        )
    };
    assert_eq!(ln, 2);
    let val_u32 = u32::from(unaligned_pair[1]) | (u32::from(unaligned_pair[2]) << 16);
    assert_eq!(val_u32, 2);

    // 6. WinHttpCrackUrl undersized buffer returns FALSE + ERROR_INSUFFICIENT_BUFFER + needed len
    let url = to_wide("https://example.local/path");
    let mut small_host = [0u16; 4];
    let mut comp = UrlComponentsW {
        dw_struct_size: std::mem::size_of::<UrlComponentsW>() as u32,
        _pad0: 0,
        lpsz_scheme: ptr::null_mut(),
        dw_scheme_length: 0,
        n_scheme: 0,
        lpsz_host_name: small_host.as_mut_ptr(),
        dw_host_name_length: small_host.len() as u32,
        n_port: 0,
        _pad1: 0,
        lpsz_user_name: ptr::null_mut(),
        dw_user_name_length: 0,
        _pad2: 0,
        lpsz_password: ptr::null_mut(),
        dw_password_length: 0,
        _pad3: 0,
        lpsz_url_path: ptr::null_mut(),
        dw_url_path_length: 0,
        _pad4: 0,
        lpsz_extra_info: ptr::null_mut(),
        dw_extra_info_length: 0,
        _pad5: 0,
    };
    // SAFETY: Valid aligned URL and `UrlComponentsW`.
    assert_eq!(unsafe { WinHttpCrackUrl(url.as_ptr(), 0, 0, &mut comp) }, FALSE);
    assert_eq!(host.last_error(), vk_linux_hle::abi::ERROR_INSUFFICIENT_BUFFER);
    assert_eq!(comp.dw_host_name_length, "example.local".len() as u32 + 1);

    // 7. RegisterClassExA atom lookup in CreateWindowExA
    let wc = WndClassExA {
        cb_size: std::mem::size_of::<WndClassExA>() as u32,
        style: 0,
        lpfn_wnd_proc: custom_atom_wndproc as *const c_void,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: ptr::null(),
        lpsz_class_name: c"AtomTestClass".as_ptr().cast(),
        h_icon_sm: 0,
    };
    // SAFETY: Valid stack `WndClassExA`.
    let atom = unsafe { RegisterClassExA(&wc) };
    assert!(atom >= 0xC000);
    // SAFETY: Atom passed directly as `lp_class_name` per Win32 `MAKEINTATOM`.
    let atom_hwnd = unsafe {
        CreateWindowExA(
            0,
            atom as usize as *const u8,
            c"AtomWin".as_ptr().cast(),
            0,
            0,
            0,
            640,
            480,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    };
    assert_ne!(atom_hwnd, 0);
    let custom_msg = Win32Msg {
        hwnd: atom_hwnd,
        message: 0x0401,
        wparam: 35,
        ..Win32Msg::default()
    };
    // SAFETY: Valid stack `Win32Msg`.
    assert_eq!(unsafe { DispatchMessageA(&custom_msg) }, 42);

    // 8. Threadpool callback accesses `gs:[0x30]` (TEB) via `ScopedGuestGs` without SIGSEGV
    let teb_hits = AtomicU32::new(0);
    let work = CreateThreadpoolWork(
        tp_gs_teb_cb as *const c_void,
        ptr::addr_of!(teb_hits).cast_mut().cast(),
        ptr::null(),
    );
    assert_ne!(work, 0);
    SubmitThreadpoolWork(work);
    SubmitThreadpoolWork(work);
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    assert_eq!(teb_hits.load(Ordering::SeqCst), 2);
    CloseThreadpoolWork(work);

    // 9. Concurrent 8-thread InitOnceExecuteOnce runs callback strictly once
    let shared_once = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let shared_calls = std::sync::Arc::new(AtomicU32::new(0));
    let mut threads = Vec::new();
    for _ in 0..8 {
        let h = std::sync::Arc::clone(&host);
        let once_ref = std::sync::Arc::clone(&shared_once);
        let calls_ref = std::sync::Arc::clone(&shared_calls);
        threads.push(std::thread::spawn(move || {
            let _g = h.activate();
            let mut ctx_out: *mut c_void = ptr::null_mut();
            // SAFETY: `AtomicUsize::as_ptr()` is aligned and shared safely by `InitOnceExecuteOnce`.
            let ok = unsafe {
                InitOnceExecuteOnce(
                    once_ref.as_ptr(),
                    init_once_cb as *const c_void,
                    std::sync::Arc::as_ptr(&calls_ref).cast_mut().cast(),
                    &mut ctx_out,
                )
            };
            assert_eq!(ok, TRUE);
            assert_eq!(ctx_out as usize, 0x1234_0000);
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(shared_calls.load(Ordering::SeqCst), 1);

    let _ = fs::remove_dir_all(&base);
}
