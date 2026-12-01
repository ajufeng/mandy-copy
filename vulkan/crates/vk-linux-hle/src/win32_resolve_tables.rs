//! Wave 7B symbol dispatch tables for [`crate::resolver::LinuxHleResolver`].
//!
//! Keeps `resolver.rs` compact while providing 100% transitive closure for UCRT, Win32 Core,
//! COM, ADVAPI32, NTUser, Media Foundation, Crypt32/BCrypt, and offline WS2_32/WinHTTP exports.

use crate::win32_com_misc;
use crate::win32_core_fs;
use crate::win32_core_locale;
use crate::win32_core_sys;
use crate::win32_crt_fmt;
use crate::win32_crt_locale;
use crate::win32_crt_math;
use crate::win32_crt_runtime;
use crate::win32_crt_scanf;
use crate::win32_crt_stdio;
use crate::win32_crt_string;
use crate::win32_crt_time;
use crate::win32_net_offline;
use crate::win32_ntuser_mf;
use crate::win32_threadpool;

/// Resolves all 175 Wave 7B UCRT (`ucrtbase` / `api-ms-win-crt-*` / `vcruntime140`) symbols.
pub(crate) fn resolve_crt_wave7b(name: &str) -> Option<usize> {
    let addr = match name {
        // Stdio & File Streams (43)
        "__p__commode" => win32_crt_stdio::crt_p_commode as *const () as usize,
        "__stdio_common_vfprintf" => win32_crt_fmt::crt_stdio_common_vfprintf as *const () as usize,
        "__stdio_common_vfwprintf" => win32_crt_fmt::crt_stdio_common_vfwprintf as *const () as usize,
        "__stdio_common_vsnprintf_s" => {
            win32_crt_fmt::crt_stdio_common_vsnprintf_s as *const () as usize
        }
        "__stdio_common_vsnwprintf_s" => {
            win32_crt_fmt::crt_stdio_common_vsnwprintf_s as *const () as usize
        }
        "__stdio_common_vsprintf" => win32_crt_fmt::crt_stdio_common_vsprintf as *const () as usize,
        "__stdio_common_vsprintf_s" => {
            win32_crt_fmt::crt_stdio_common_vsprintf_s as *const () as usize
        }
        "__stdio_common_vsscanf" => win32_crt_scanf::crt_stdio_common_vsscanf as *const () as usize,
        "__stdio_common_vswprintf" => win32_crt_fmt::crt_stdio_common_vswprintf as *const () as usize,
        "__stdio_common_vswprintf_s" => {
            win32_crt_fmt::crt_stdio_common_vswprintf_s as *const () as usize
        }
        "__stdio_common_vswscanf" => {
            win32_crt_scanf::crt_stdio_common_vswscanf as *const () as usize
        }
        "_close" => win32_crt_stdio::crt_close as *const () as usize,
        "_fseeki64" => win32_crt_stdio::crt_fseeki64 as *const () as usize,
        "_fsopen" => win32_crt_stdio::crt_fsopen as *const () as usize,
        "_ftelli64" => win32_crt_stdio::crt_ftelli64 as *const () as usize,
        "_get_stream_buffer_pointers" => {
            win32_crt_stdio::crt_get_stream_buffer_pointers as *const () as usize
        }
        "_lock_file" => win32_crt_stdio::crt_lock_file as *const () as usize,
        "_lseeki64" => win32_crt_stdio::crt_lseeki64 as *const () as usize,
        "_open" => win32_crt_stdio::crt_open as *const () as usize,
        "_read" => win32_crt_stdio::crt_read as *const () as usize,
        "_set_fmode" => win32_crt_stdio::crt_set_fmode as *const () as usize,
        "_unlock_file" => win32_crt_stdio::crt_unlock_file as *const () as usize,
        "_wfopen" => win32_crt_stdio::crt_wfopen as *const () as usize,
        "_wfsopen" => win32_crt_stdio::crt_wfsopen as *const () as usize,
        "_wopen" => win32_crt_stdio::crt_wopen as *const () as usize,
        "_write" => win32_crt_stdio::crt_write as *const () as usize,
        "fclose" => win32_crt_stdio::crt_fclose as *const () as usize,
        "ferror" => win32_crt_stdio::crt_ferror as *const () as usize,
        "fgetc" => win32_crt_stdio::crt_fgetc as *const () as usize,
        "fgetpos" => win32_crt_stdio::crt_fgetpos as *const () as usize,
        "fgetwc" => win32_crt_stdio::crt_fgetwc as *const () as usize,
        "fopen" => win32_crt_stdio::crt_fopen as *const () as usize,
        "fputc" => win32_crt_stdio::crt_fputc as *const () as usize,
        "fputs" => win32_crt_stdio::crt_fputs as *const () as usize,
        "fputwc" => win32_crt_stdio::crt_fputwc as *const () as usize,
        "fread" => win32_crt_stdio::crt_fread as *const () as usize,
        "fseek" => win32_crt_stdio::crt_fseek as *const () as usize,
        "fsetpos" => win32_crt_stdio::crt_fsetpos as *const () as usize,
        "ftell" => win32_crt_stdio::crt_ftell as *const () as usize,
        "rewind" => win32_crt_stdio::crt_rewind as *const () as usize,
        "setvbuf" => win32_crt_stdio::crt_setvbuf as *const () as usize,
        "ungetc" => win32_crt_stdio::crt_ungetc as *const () as usize,
        "ungetwc" => win32_crt_stdio::crt_ungetwc as *const () as usize,

        // String / Wide-String / CType (39)
        "__strncnt" => win32_crt_string::crt_strncnt as *const () as usize,
        "_stricmp" => win32_crt_string::crt_stricmp as *const () as usize,
        "_strnicmp" => win32_crt_string::crt_strnicmp as *const () as usize,
        "_wcsdup" => win32_crt_string::crt_wcsdup as *const () as usize,
        "_wcsicoll" => win32_crt_string::crt_wcsicoll as *const () as usize,
        "_wcsnicmp" => win32_crt_string::crt_wcsnicmp as *const () as usize,
        "isalnum" => win32_crt_string::crt_isalnum as *const () as usize,
        "isalpha" => win32_crt_string::crt_isalpha as *const () as usize,
        "isdigit" => win32_crt_string::crt_isdigit as *const () as usize,
        "islower" => win32_crt_string::crt_islower as *const () as usize,
        "isspace" => win32_crt_string::crt_isspace as *const () as usize,
        "isupper" => win32_crt_string::crt_isupper as *const () as usize,
        "iswalnum" => win32_crt_string::crt_iswalnum as *const () as usize,
        "iswdigit" => win32_crt_string::crt_iswdigit as *const () as usize,
        "iswspace" => win32_crt_string::crt_iswspace as *const () as usize,
        "iswxdigit" => win32_crt_string::crt_iswxdigit as *const () as usize,
        "isxdigit" => win32_crt_string::crt_isxdigit as *const () as usize,
        "strcat" => win32_crt_string::crt_strcat as *const () as usize,
        "strcat_s" => win32_crt_string::crt_strcat_s as *const () as usize,
        "strcpy" => win32_crt_string::crt_strcpy as *const () as usize,
        "strcpy_s" => win32_crt_string::crt_strcpy_s as *const () as usize,
        "strcspn" => win32_crt_string::crt_strcspn as *const () as usize,
        "strerror" => win32_crt_string::crt_strerror as *const () as usize,
        "strncat" => win32_crt_string::crt_strncat as *const () as usize,
        "strncpy" => win32_crt_string::crt_strncpy as *const () as usize,
        "strncpy_s" => win32_crt_string::crt_strncpy_s as *const () as usize,
        "strpbrk" => win32_crt_string::crt_strpbrk as *const () as usize,
        "strtok" => win32_crt_string::crt_strtok as *const () as usize,
        "strtok_s" => win32_crt_string::crt_strtok_s as *const () as usize,
        "tolower" => win32_crt_string::crt_tolower as *const () as usize,
        "toupper" => win32_crt_string::crt_toupper as *const () as usize,
        "wcscat_s" => win32_crt_string::crt_wcscat_s as *const () as usize,
        "wcscoll" => win32_crt_string::crt_wcscoll as *const () as usize,
        "wcscpy_s" => win32_crt_string::crt_wcscpy_s as *const () as usize,
        "wcsncpy" => win32_crt_string::crt_wcsncpy as *const () as usize,
        "wcsnlen" => win32_crt_string::crt_wcsnlen as *const () as usize,
        "wcstok_s" => win32_crt_string::crt_wcstok_s as *const () as usize,
        "wcstombs" => win32_crt_string::crt_wcstombs as *const () as usize,
        "btowc" => win32_crt_string::crt_btowc as *const () as usize,

        // Math (25)
        "__setusermatherr" => win32_crt_math::crt_setusermatherr as *const () as usize,
        "_dtest" => win32_crt_math::crt_dtest as *const () as usize,
        "_fdsign" => win32_crt_math::crt_fdsign as *const () as usize,
        "_fdtest" => win32_crt_math::crt_fdtest as *const () as usize,
        "_isnan" => win32_crt_math::crt_isnan as *const () as usize,
        "acosf" => win32_crt_math::crt_acosf as *const () as usize,
        "asinf" => win32_crt_math::crt_asinf as *const () as usize,
        "atan2f" => win32_crt_math::crt_atan2f as *const () as usize,
        "atanf" => win32_crt_math::crt_atanf as *const () as usize,
        "cbrtf" => win32_crt_math::crt_cbrtf as *const () as usize,
        "erff" => win32_crt_math::crt_erff as *const () as usize,
        "exp2" => win32_crt_math::crt_exp2 as *const () as usize,
        "exp2f" => win32_crt_math::crt_exp2f as *const () as usize,
        "frexp" => win32_crt_math::crt_frexp as *const () as usize,
        "ldexp" => win32_crt_math::crt_ldexp as *const () as usize,
        "log10f" => win32_crt_math::crt_log10f as *const () as usize,
        "log2" => win32_crt_math::crt_log2 as *const () as usize,
        "log2f" => win32_crt_math::crt_log2f as *const () as usize,
        "lroundf" => win32_crt_math::crt_lroundf as *const () as usize,
        "modf" => win32_crt_math::crt_modf as *const () as usize,
        "modff" => win32_crt_math::crt_modff as *const () as usize,
        "nextafterf" => win32_crt_math::crt_nextafterf as *const () as usize,
        "nexttowardf" => win32_crt_math::crt_nexttowardf as *const () as usize,
        "remainderf" => win32_crt_math::crt_remainderf as *const () as usize,
        "sinhf" => win32_crt_math::crt_sinhf as *const () as usize,

        // Convert (15)
        "_itoa" => win32_crt_math::crt_itoa as *const () as usize,
        "_strtoi64" | "strtoll" => win32_crt_math::crt_strtoll as *const () as usize,
        "_strtoui64" | "strtoull" => win32_crt_math::crt_strtoull as *const () as usize,
        "_wtoi" => win32_crt_math::crt_wtoi as *const () as usize,
        "atof" => win32_crt_math::crt_atof as *const () as usize,
        "atoi" | "atol" => win32_crt_math::crt_atoi as *const () as usize,
        "atoll" => win32_crt_math::crt_atoll as *const () as usize,
        "strtod" => win32_crt_math::crt_strtod as *const () as usize,
        "strtof" => win32_crt_math::crt_strtof as *const () as usize,
        "strtol" => win32_crt_math::crt_strtol as *const () as usize,
        "strtoul" => win32_crt_math::crt_strtoul as *const () as usize,
        "wcstoull" => win32_crt_math::crt_wcstoull as *const () as usize,

        // Time & Locale (26)
        "_Getdays" => win32_crt_locale::crt_getdays as *const () as usize,
        "_Getmonths" => win32_crt_locale::crt_getmonths as *const () as usize,
        "_Gettnames" => win32_crt_locale::crt_gettnames as *const () as usize,
        "_Strftime" => win32_crt_time::crt_ucrt_strftime as *const () as usize,
        "_W_Getdays" => win32_crt_locale::crt_w_getdays as *const () as usize,
        "_W_Getmonths" => win32_crt_locale::crt_w_getmonths as *const () as usize,
        "_W_Gettnames" => win32_crt_locale::crt_w_gettnames as *const () as usize,
        "_Wcsftime" => win32_crt_time::crt_ucrt_wcsftime as *const () as usize,
        "___lc_codepage_func" => win32_crt_locale::crt_lc_codepage_func as *const () as usize,
        "___lc_collate_cp_func" => win32_crt_locale::crt_lc_collate_cp_func as *const () as usize,
        "___lc_locale_name_func" => win32_crt_locale::crt_lc_locale_name_func as *const () as usize,
        "___mb_cur_max_func" => win32_crt_locale::crt_mb_cur_max_func as *const () as usize,
        "__pctype_func" => win32_crt_locale::crt_pctype_func as *const () as usize,
        "_configthreadlocale" => win32_crt_locale::crt_configthreadlocale as *const () as usize,
        "_difftime64" => win32_crt_time::crt_difftime64 as *const () as usize,
        "_ftime64" => win32_crt_time::crt_ftime64 as *const () as usize,
        "_gmtime64" => win32_crt_time::crt_gmtime64 as *const () as usize,
        "_gmtime64_s" => win32_crt_time::crt_gmtime64_s as *const () as usize,
        "_localtime64_s" => win32_crt_time::crt_localtime64_s as *const () as usize,
        "_lock_locales" => win32_crt_locale::crt_lock_locales as *const () as usize,
        "_mkgmtime64" => win32_crt_time::crt_mkgmtime64 as *const () as usize,
        "_mktime64" => win32_crt_time::crt_mktime64 as *const () as usize,
        "_unlock_locales" => win32_crt_locale::crt_unlock_locales as *const () as usize,
        "localeconv" => win32_crt_locale::crt_localeconv as *const () as usize,
        "setlocale" => win32_crt_locale::crt_setlocale as *const () as usize,
        "strftime" => win32_crt_time::crt_strftime as *const () as usize,

        // Runtime / Filesystem / Utility / Threads (27)
        "_beginthreadex" => win32_crt_runtime::crt_beginthreadex as *const () as usize,
        "_callnewh" => win32_crt_runtime::crt_callnewh as *const () as usize,
        "_crt_at_quick_exit" => win32_crt_runtime::crt_at_quick_exit as *const () as usize,
        "_endthreadex" => win32_crt_runtime::crt_endthreadex as *const () as usize,
        "_get_errno" => win32_crt_runtime::crt_get_errno as *const () as usize,
        "_get_narrow_winmain_command_line" => {
            win32_crt_runtime::crt_get_narrow_winmain_command_line as *const () as usize
        }
        "_invalid_parameter_noinfo" => {
            win32_crt_runtime::crt_invalid_parameter_noinfo as *const () as usize
        }
        "_invalid_parameter_noinfo_noreturn" => {
            win32_crt_runtime::crt_invalid_parameter_noinfo_noreturn as *const () as usize
        }
        "_invoke_watson" => win32_crt_runtime::crt_invoke_watson as *const () as usize,
        "_register_thread_local_exe_atexit_callback" => {
            win32_crt_runtime::crt_register_tls_atexit as *const () as usize
        }
        "_set_errno" => win32_crt_runtime::crt_set_errno_fn as *const () as usize,
        "_set_invalid_parameter_handler" => {
            win32_crt_runtime::crt_set_invalid_parameter_handler as *const () as usize
        }
        "_set_new_handler" => win32_crt_runtime::crt_set_new_handler as *const () as usize,
        "_set_new_mode" => win32_crt_runtime::crt_set_new_mode as *const () as usize,
        "_wassert" => win32_crt_runtime::crt_wassert as *const () as usize,
        "_wchdir" => win32_crt_runtime::crt_wchdir as *const () as usize,
        "_wgetcwd" => win32_crt_runtime::crt_wgetcwd as *const () as usize,
        "_wremove" => win32_crt_runtime::crt_wremove as *const () as usize,
        "_wrename" => win32_crt_runtime::crt_wrename as *const () as usize,
        "_wrmdir" => win32_crt_runtime::crt_wrmdir as *const () as usize,
        "_wstat64" => win32_crt_runtime::crt_wstat64 as *const () as usize,
        "bsearch" => win32_crt_runtime::crt_bsearch as *const () as usize,
        "qsort" => win32_crt_runtime::crt_qsort as *const () as usize,
        "rand" => win32_crt_runtime::crt_rand as *const () as usize,
        "rand_s" => win32_crt_runtime::crt_rand_s as *const () as usize,
        "remove" => win32_crt_runtime::crt_remove as *const () as usize,
        "srand" => win32_crt_runtime::crt_srand as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves all 113 Wave 7B Win32 Core (`kernelbase` / `kernel32` / `api-ms-win-core-*`) symbols
/// (including COM/Registry/ETW api-set forwarders).
pub(crate) fn resolve_kernelbase_wave7b(name: &str) -> Option<usize> {
    let addr = match name {
        // Files / Dirs / Times (24)
        "CopyFile2" => win32_core_fs::CopyFile2 as *const () as usize,
        "CreateDirectoryW" => win32_core_fs::CreateDirectoryW as *const () as usize,
        "CreateFile2" => win32_core_fs::CreateFile2 as *const () as usize,
        "CreateFileA" => win32_core_fs::CreateFileA as *const () as usize,
        "CreateHardLinkW" => win32_core_fs::CreateHardLinkW as *const () as usize,
        "CreateSymbolicLinkW" => win32_core_fs::CreateSymbolicLinkW as *const () as usize,
        "DeleteFileW" => win32_core_fs::DeleteFileW as *const () as usize,
        "FileTimeToLocalFileTime" => win32_core_fs::FileTimeToLocalFileTime as *const () as usize,
        "FileTimeToSystemTime" => win32_core_fs::FileTimeToSystemTime as *const () as usize,
        "FindFirstFileExW" => win32_core_fs::FindFirstFileExW as *const () as usize,
        "FlushFileBuffers" => win32_core_fs::FlushFileBuffers as *const () as usize,
        "GetDiskFreeSpaceExW" => win32_core_fs::GetDiskFreeSpaceExW as *const () as usize,
        "GetFileAttributesA" => win32_core_fs::GetFileAttributesA as *const () as usize,
        "GetFileInformationByHandle" => {
            win32_core_fs::GetFileInformationByHandle as *const () as usize
        }
        "GetFileTime" => win32_core_fs::GetFileTime as *const () as usize,
        "GetTempPathW" => win32_core_fs::GetTempPathW as *const () as usize,
        "LocalFileTimeToFileTime" => win32_core_fs::LocalFileTimeToFileTime as *const () as usize,
        "MoveFileExW" => win32_core_fs::MoveFileExW as *const () as usize,
        "RemoveDirectoryW" => win32_core_fs::RemoveDirectoryW as *const () as usize,
        "SetEndOfFile" => win32_core_fs::SetEndOfFile as *const () as usize,
        "SetFileAttributesW" => win32_core_fs::SetFileAttributesW as *const () as usize,
        "SetFilePointer" => win32_core_fs::SetFilePointer as *const () as usize,
        "SetFileTime" => win32_core_fs::SetFileTime as *const () as usize,
        "SystemTimeToFileTime" => win32_core_fs::SystemTimeToFileTime as *const () as usize,

        // Sync / Threads / Process / Threadpool / SList (35)
        "CreateEventA" => win32_threadpool::CreateEventA as *const () as usize,
        "CreateMutexA" => win32_threadpool::CreateMutexA as *const () as usize,
        "CreateSemaphoreExW" => win32_threadpool::CreateSemaphoreExW as *const () as usize,
        "CreateSemaphoreW" => win32_threadpool::CreateSemaphoreW as *const () as usize,
        "ReleaseMutex" => win32_threadpool::ReleaseMutex as *const () as usize,
        "ReleaseSemaphore" => win32_threadpool::ReleaseSemaphore as *const () as usize,
        "WaitForSingleObjectEx" => win32_threadpool::WaitForSingleObjectEx as *const () as usize,
        "InitOnceExecuteOnce" => win32_threadpool::InitOnceExecuteOnce as *const () as usize,
        "InitializeSListHead" => win32_threadpool::InitializeSListHead as *const () as usize,
        "InterlockedFlushSList" => win32_threadpool::InterlockedFlushSList as *const () as usize,
        "InterlockedPushEntrySList" => {
            win32_threadpool::InterlockedPushEntrySList as *const () as usize
        }
        "GetCurrentProcess" => win32_threadpool::GetCurrentProcess as *const () as usize,
        "GetProcessId" => win32_threadpool::GetProcessId as *const () as usize,
        "GetCurrentThreadStackLimits" => {
            win32_threadpool::GetCurrentThreadStackLimits as *const () as usize
        }
        "GetThreadPriority" => win32_threadpool::GetThreadPriority as *const () as usize,
        "SetThreadPriority" => win32_threadpool::SetThreadPriority as *const () as usize,
        "GetThreadGroupAffinity" => win32_threadpool::GetThreadGroupAffinity as *const () as usize,
        "SetThreadGroupAffinity" => win32_threadpool::SetThreadGroupAffinity as *const () as usize,
        "SetThreadAffinityMask" => win32_threadpool::SetThreadAffinityMask as *const () as usize,
        "SetThreadIdealProcessorEx" => {
            win32_threadpool::SetThreadIdealProcessorEx as *const () as usize
        }
        "OpenThread" => win32_threadpool::OpenThread as *const () as usize,
        "TerminateProcess" => win32_threadpool::TerminateProcess as *const () as usize,
        "SetProcessPriorityBoost" => {
            win32_threadpool::SetProcessPriorityBoost as *const () as usize
        }
        "IsProcessorFeaturePresent" => {
            win32_threadpool::IsProcessorFeaturePresent as *const () as usize
        }
        "CallbackMayRunLong" => win32_threadpool::CallbackMayRunLong as *const () as usize,
        "CloseThreadpoolTimer" => win32_threadpool::CloseThreadpoolTimer as *const () as usize,
        "CloseThreadpoolWork" => win32_threadpool::CloseThreadpoolWork as *const () as usize,
        "CreateThreadpoolTimer" => win32_threadpool::CreateThreadpoolTimer as *const () as usize,
        "CreateThreadpoolWork" => win32_threadpool::CreateThreadpoolWork as *const () as usize,
        "DisassociateCurrentThreadFromCallback" => {
            win32_threadpool::DisassociateCurrentThreadFromCallback as *const () as usize
        }
        "FreeLibraryWhenCallbackReturns" => {
            win32_threadpool::FreeLibraryWhenCallbackReturns as *const () as usize
        }
        "SetThreadpoolTimer" => win32_threadpool::SetThreadpoolTimer as *const () as usize,
        "SubmitThreadpoolWork" => win32_threadpool::SubmitThreadpoolWork as *const () as usize,
        "WaitForThreadpoolTimerCallbacks" => {
            win32_threadpool::WaitForThreadpoolTimerCallbacks as *const () as usize
        }
        "WaitForThreadpoolWorkCallbacks" => {
            win32_threadpool::WaitForThreadpoolWorkCallbacks as *const () as usize
        }

        // Sysinfo / Time / Debug / Loader / SEH / Memory / Misc (37)
        "GetLocalTime" => win32_core_sys::GetLocalTime as *const () as usize,
        "GetLogicalProcessorInformation" => {
            win32_core_sys::GetLogicalProcessorInformation as *const () as usize
        }
        "GetNativeSystemInfo" => win32_core_sys::GetNativeSystemInfo as *const () as usize,
        "GetSystemTime" => win32_core_sys::GetSystemTime as *const () as usize,
        "GetSystemTimeAsFileTime" => win32_core_sys::GetSystemTimeAsFileTime as *const () as usize,
        "GetSystemTimePreciseAsFileTime" => {
            win32_core_sys::GetSystemTimePreciseAsFileTime as *const () as usize
        }
        "GetTickCount64" => win32_core_sys::GetTickCount64 as *const () as usize,
        "FormatMessageA" => win32_core_sys::FormatMessageA as *const () as usize,
        "lstrcmpW" => win32_core_sys::lstrcmpW as *const () as usize,
        "DecodePointer" => win32_core_sys::DecodePointer as *const () as usize,
        "EncodePointer" => win32_core_sys::EncodePointer as *const () as usize,
        "DisableThreadLibraryCalls" => {
            win32_core_sys::DisableThreadLibraryCalls as *const () as usize
        }
        "FreeLibrary" => win32_core_sys::FreeLibrary as *const () as usize,
        "GetModuleHandleA" => win32_core_sys::GetModuleHandleA as *const () as usize,
        "GetModuleHandleExW" => win32_core_sys::GetModuleHandleExW as *const () as usize,
        "LoadLibraryA" => win32_core_sys::LoadLibraryA as *const () as usize,
        "LoadLibraryExA" => win32_core_sys::LoadLibraryExA as *const () as usize,
        "LoadLibraryExW" => win32_core_sys::LoadLibraryExW as *const () as usize,
        "LoadLibraryW" => win32_core_sys::LoadLibraryW as *const () as usize,
        "GlobalFree" => win32_core_sys::GlobalFree as *const () as usize,
        "LocalFree" => win32_core_sys::LocalFree as *const () as usize,
        "VirtualQueryEx" => win32_core_sys::VirtualQueryEx as *const () as usize,
        "IsDebuggerPresent" => win32_core_sys::IsDebuggerPresent as *const () as usize,
        "OutputDebugStringA" => win32_core_sys::OutputDebugStringA as *const () as usize,
        "OutputDebugStringW" => win32_core_sys::OutputDebugStringW as *const () as usize,
        "SetUnhandledExceptionFilter" => {
            win32_core_sys::SetUnhandledExceptionFilter as *const () as usize
        }
        "UnhandledExceptionFilter" => win32_core_sys::UnhandledExceptionFilter as *const () as usize,
        "WerRegisterFile" => win32_core_sys::WerRegisterFile as *const () as usize,
        "RtlCaptureStackBackTrace" => win32_core_sys::RtlCaptureStackBackTrace as *const () as usize,
        "RtlPcToFileHeader" => win32_core_sys::RtlPcToFileHeader as *const () as usize,
        "RtlUnwind" => win32_core_sys::RtlUnwind as *const () as usize,
        "RegisterAppConstrainedChangeNotification" => {
            win32_core_sys::RegisterAppConstrainedChangeNotification as *const () as usize
        }
        "RegisterAppStateChangeNotification" => {
            win32_core_sys::RegisterAppStateChangeNotification as *const () as usize
        }
        "UnregisterAppConstrainedChangeNotification" => {
            win32_core_sys::UnregisterAppConstrainedChangeNotification as *const () as usize
        }
        "UnregisterAppStateChangeNotification" => {
            win32_core_sys::UnregisterAppStateChangeNotification as *const () as usize
        }
        "SetNamedPipeHandleState" => win32_core_sys::SetNamedPipeHandleState as *const () as usize,
        "WaitNamedPipeW" => win32_core_sys::WaitNamedPipeW as *const () as usize,

        // Locale / NLS (10)
        "GetCPInfo" => win32_core_locale::GetCPInfo as *const () as usize,
        "GetDateFormatEx" => win32_core_locale::GetDateFormatEx as *const () as usize,
        "GetLocaleInfoEx" => win32_core_locale::GetLocaleInfoEx as *const () as usize,
        "GetStringTypeW" => win32_core_locale::GetStringTypeW as *const () as usize,
        "GetTimeFormatEx" => win32_core_locale::GetTimeFormatEx as *const () as usize,
        "GetUserDefaultGeoName" => win32_core_locale::GetUserDefaultGeoName as *const () as usize,
        "GetUserDefaultLocaleName" => {
            win32_core_locale::GetUserDefaultLocaleName as *const () as usize
        }
        "LCMapStringEx" => win32_core_locale::LCMapStringEx as *const () as usize,
        "LocaleNameToLCID" => win32_core_locale::LocaleNameToLCID as *const () as usize,
        "CompareStringEx" => win32_core_locale::CompareStringEx as *const () as usize,

        _ => return resolve_com(name).or_else(|| resolve_advapi32(name)),
    };
    Some(addr)
}

/// Resolves Wave 7B `ntdll` additions (SEH, SList, ETW).
pub(crate) fn resolve_ntdll_wave7b(name: &str) -> Option<usize> {
    let addr = match name {
        "RtlCaptureStackBackTrace" => win32_core_sys::RtlCaptureStackBackTrace as *const () as usize,
        "RtlPcToFileHeader" => win32_core_sys::RtlPcToFileHeader as *const () as usize,
        "RtlUnwind" => win32_core_sys::RtlUnwind as *const () as usize,
        "RtlInitializeSListHead" | "InitializeSListHead" => {
            win32_threadpool::InitializeSListHead as *const () as usize
        }
        "RtlInterlockedPushEntrySList" | "InterlockedPushEntrySList" => {
            win32_threadpool::InterlockedPushEntrySList as *const () as usize
        }
        "RtlInterlockedFlushSList" | "InterlockedFlushSList" => {
            win32_threadpool::InterlockedFlushSList as *const () as usize
        }
        "EtwEventRegister" | "EventRegister" => win32_com_misc::EventRegister as *const () as usize,
        "EtwEventSetInformation" | "EventSetInformation" => {
            win32_com_misc::EventSetInformation as *const () as usize
        }
        "EtwEventUnregister" | "EventUnregister" => {
            win32_com_misc::EventUnregister as *const () as usize
        }
        "EtwEventWriteTransfer" | "EventWriteTransfer" => {
            win32_com_misc::EventWriteTransfer as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}

/// Resolves COM exports (`ole32` / `combase` / `api-ms-win-core-com-*`).
pub(crate) fn resolve_com(name: &str) -> Option<usize> {
    let addr = match name {
        "CoCreateGuid" => win32_com_misc::CoCreateGuid as *const () as usize,
        "CoCreateInstance" => win32_com_misc::CoCreateInstance as *const () as usize,
        "CoInitializeEx" => win32_com_misc::CoInitializeEx as *const () as usize,
        "CoTaskMemFree" => win32_com_misc::CoTaskMemFree as *const () as usize,
        "CoUninitialize" => win32_com_misc::CoUninitialize as *const () as usize,
        "PropVariantClear" => win32_com_misc::PropVariantClear as *const () as usize,
        "StringFromGUID2" => win32_com_misc::StringFromGUID2 as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves `ADVAPI32` (ETW + Registry) exports.
pub(crate) fn resolve_advapi32(name: &str) -> Option<usize> {
    let addr = match name {
        "EventRegister" => win32_com_misc::EventRegister as *const () as usize,
        "EventSetInformation" => win32_com_misc::EventSetInformation as *const () as usize,
        "EventUnregister" => win32_com_misc::EventUnregister as *const () as usize,
        "EventWriteTransfer" => win32_com_misc::EventWriteTransfer as *const () as usize,
        "RegCloseKey" => win32_com_misc::RegCloseKey as *const () as usize,
        "RegOpenKeyExW" => win32_com_misc::RegOpenKeyExW as *const () as usize,
        "RegOpenKeyW" => win32_com_misc::RegOpenKeyW as *const () as usize,
        "RegQueryValueExW" => win32_com_misc::RegQueryValueExW as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves `ext-ms-win-rtcore-ntuser-*` / `user32` exports.
pub(crate) fn resolve_ntuser(name: &str) -> Option<usize> {
    let addr = match name {
        "RegisterClassExA" => win32_ntuser_mf::RegisterClassExA as *const () as usize,
        "RegisterClassExW" => win32_ntuser_mf::RegisterClassExW as *const () as usize,
        "CreateWindowExA" => win32_ntuser_mf::CreateWindowExA as *const () as usize,
        "CreateWindowExW" => win32_ntuser_mf::CreateWindowExW as *const () as usize,
        "DestroyWindow" => win32_ntuser_mf::DestroyWindow as *const () as usize,
        "ShowWindow" => win32_ntuser_mf::ShowWindow as *const () as usize,
        "UpdateWindow" => win32_ntuser_mf::UpdateWindow as *const () as usize,
        "IsWindow" => win32_ntuser_mf::IsWindow as *const () as usize,
        "IsWindowVisible" => win32_ntuser_mf::IsWindowVisible as *const () as usize,
        "GetClientRect" => win32_ntuser_mf::GetClientRect as *const () as usize,
        "GetWindowRect" => win32_ntuser_mf::GetWindowRect as *const () as usize,
        "SetWindowPos" => win32_ntuser_mf::SetWindowPos as *const () as usize,
        "MoveWindow" => win32_ntuser_mf::MoveWindow as *const () as usize,
        "SetWindowTextA" => win32_ntuser_mf::SetWindowTextA as *const () as usize,
        "SetWindowTextW" => win32_ntuser_mf::SetWindowTextW as *const () as usize,
        "GetForegroundWindow" => win32_ntuser_mf::GetForegroundWindow as *const () as usize,
        "GetActiveWindow" => win32_ntuser_mf::GetActiveWindow as *const () as usize,
        "GetFocus" => win32_ntuser_mf::GetFocus as *const () as usize,
        "SetFocus" => win32_ntuser_mf::SetFocus as *const () as usize,
        "PeekMessageA" => win32_ntuser_mf::PeekMessageA as *const () as usize,
        "PeekMessageW" => win32_ntuser_mf::PeekMessageW as *const () as usize,
        "GetMessageA" | "GetMessageW" => win32_ntuser_mf::GetMessageW as *const () as usize,
        "TranslateMessage" => win32_ntuser_mf::TranslateMessage as *const () as usize,
        "DispatchMessageA" => win32_ntuser_mf::DispatchMessageA as *const () as usize,
        "DispatchMessageW" => win32_ntuser_mf::DispatchMessageW as *const () as usize,
        "DefWindowProcA" => win32_ntuser_mf::DefWindowProcA as *const () as usize,
        "DefWindowProcW" => win32_ntuser_mf::DefWindowProcW as *const () as usize,
        "SendMessageA" | "SendMessageW" => win32_ntuser_mf::SendMessageW as *const () as usize,
        "PostMessageA" | "PostMessageW" => win32_ntuser_mf::PostMessageW as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves `MFPlat.DLL` exports.
pub(crate) fn resolve_mfplat(name: &str) -> Option<usize> {
    let addr = match name {
        "MFStartup" => win32_ntuser_mf::MFStartup as *const () as usize,
        "MFShutdown" => win32_ntuser_mf::MFShutdown as *const () as usize,
        "MFGetSystemTime" => win32_ntuser_mf::MFGetSystemTime as *const () as usize,
        "MFCreateAttributes" => win32_ntuser_mf::MFCreateAttributes as *const () as usize,
        "MFCreateMediaType" => win32_ntuser_mf::MFCreateMediaType as *const () as usize,
        "MFCreateSourceResolver" => win32_ntuser_mf::MFCreateSourceResolver as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves `MFReadWrite.dll` exports.
pub(crate) fn resolve_mfreadwrite(name: &str) -> Option<usize> {
    match name {
        "MFCreateSourceReaderFromMediaSource" => {
            Some(win32_ntuser_mf::MFCreateSourceReaderFromMediaSource as *const () as usize)
        }
        _ => None,
    }
}

/// Resolves `crypt32.dll` offline exports.
pub(crate) fn resolve_crypt32(name: &str) -> Option<usize> {
    let addr = match name {
        "CertOpenSystemStoreW" => win32_com_misc::CertOpenSystemStoreW as *const () as usize,
        "CertFindChainInStore" => win32_com_misc::CertFindChainInStore as *const () as usize,
        "CertFreeCertificateChain" => win32_com_misc::CertFreeCertificateChain as *const () as usize,
        "CertCloseStore" => win32_com_misc::CertCloseStore as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves Wave 7B `bcrypt.dll` additions.
pub(crate) fn resolve_bcrypt_wave7b(name: &str) -> Option<usize> {
    let addr = match name {
        "BCryptOpenAlgorithmProvider" => {
            win32_com_misc::BCryptOpenAlgorithmProvider as *const () as usize
        }
        "BCryptCloseAlgorithmProvider" => {
            win32_com_misc::BCryptCloseAlgorithmProvider as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}

/// Resolves additional named `WS2_32.dll` offline exports.
pub(crate) fn resolve_ws2_32_wave7b(name: &str) -> Option<usize> {
    let addr = match name {
        "accept" => win32_net_offline::ws2_accept as *const () as usize,
        "bind" | "getsockname" | "listen" | "shutdown" => {
            win32_net_offline::ws2_socket_error as *const () as usize
        }
        "inet_addr" => win32_net_offline::ws2_inet_addr as *const () as usize,
        "inet_ntoa" => win32_net_offline::ws2_inet_ntoa as *const () as usize,
        "gethostbyname" => win32_net_offline::ws2_gethostbyname as *const () as usize,
        "gethostname" => win32_net_offline::ws2_gethostname as *const () as usize,
        "WSASetLastError" => win32_net_offline::WSASetLastError as *const () as usize,
        "__WSAFDIsSet" => win32_net_offline::ws2_fd_is_set as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

/// Resolves all 8 Wave 7B `WINHTTP.dll` offline exports.
pub(crate) fn resolve_winhttp_wave7b(name: &str) -> Option<usize> {
    let addr = match name {
        "WinHttpCrackUrl" => win32_net_offline::WinHttpCrackUrl as *const () as usize,
        "WinHttpSetStatusCallback" => {
            win32_net_offline::WinHttpSetStatusCallback as *const () as usize
        }
        "WinHttpAddRequestHeaders"
        | "WinHttpQueryDataAvailable"
        | "WinHttpQueryOption"
        | "WinHttpSetOption"
        | "WinHttpSetTimeouts"
        | "WinHttpWriteData" => win32_net_offline::winhttp_fail_offline as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
