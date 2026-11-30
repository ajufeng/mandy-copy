//! Xbox Series DirectStorage (`dstorage_xs`) ABI structures, option bitfields, HRESULT error
//! codes, and COM interface GUIDs with compile-time `size_of` / `offset_of!` assertions.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use vk_d3d12x::{Guid, HResult};

/// Minimum allowed DirectStorage queue capacity (`DSTORAGE_MIN_QUEUE_CAPACITY`).
pub const DSTORAGE_MIN_QUEUE_CAPACITY: u16 = 0x80;
/// Maximum allowed DirectStorage queue capacity (`DSTORAGE_MAX_QUEUE_CAPACITY`).
pub const DSTORAGE_MAX_QUEUE_CAPACITY: u16 = 0x2000;
/// Maximum ASCII name length in DirectStorage error records.
pub const DSTORAGE_REQUEST_MAX_NAME: usize = 64;
/// Maximum source + destination byte length per request (1 GiB).
pub const DSTORAGE_MAX_REQUEST_SIZE: u64 = 1u64 << 30;

/// Valid staging buffer sizes in bytes (`0`, or `16..=32 MiB` in `4 MiB` steps).
pub const DSTORAGE_VALID_STAGING_SIZES: [u32; 6] = [
    0,
    16u32 << 20,
    20u32 << 20,
    24u32 << 20,
    28u32 << 20,
    32u32 << 20,
];

/// DirectStorage source types (`DSTORAGE_REQUEST_SOURCE_TYPE`).
pub const DSTORAGE_REQUEST_SOURCE_FILE: u64 = 0;
pub const DSTORAGE_REQUEST_SOURCE_MEMORY: u64 = 1;

/// DirectStorage queue priorities (`DSTORAGE_PRIORITY`).
pub const DSTORAGE_PRIORITY_LOW: i8 = -1;
pub const DSTORAGE_PRIORITY_NORMAL: i8 = 0;
pub const DSTORAGE_PRIORITY_HIGH: i8 = 1;
pub const DSTORAGE_PRIORITY_REALTIME: i8 = 2;

/// Console BCPack compression modes (`DSTORAGE_BCPACK_MODE`).
pub const DSTORAGE_BCPACK_MODE_NONE: u64 = 0;
pub const DSTORAGE_BCPACK_MODE_BC1: u64 = 1;
pub const DSTORAGE_BCPACK_MODE_BC2: u64 = 2;
pub const DSTORAGE_BCPACK_MODE_BC3: u64 = 3;
pub const DSTORAGE_BCPACK_MODE_BC4: u64 = 4;
pub const DSTORAGE_BCPACK_MODE_BC5: u64 = 5;
pub const DSTORAGE_BCPACK_MODE_BC6H: u64 = 6;
pub const DSTORAGE_BCPACK_MODE_BC7: u64 = 7;

/// Console DirectStorage swizzle macro-unshuffle modes (`DSTORAGE_SWIZZLE_MODE`).
pub const DSTORAGE_SWIZZLE_MODE_NONE: u64 = 0;
pub const DSTORAGE_SWIZZLE_MODE_4K_4K_8K: u64 = 1;
pub const DSTORAGE_SWIZZLE_MODE_4K_4K_24K: u64 = 2;
pub const DSTORAGE_SWIZZLE_MODE_4K_12K_4K_4K_8K: u64 = 3;
pub const DSTORAGE_SWIZZLE_MODE_4K_12K_4K_12K: u64 = 4;

/// DirectStorage request option bit masks (`DSTORAGE_REQUEST_OPTIONS`).
pub const DSTORAGE_OPT_ZLIB: u64 = 1u64 << 0;
pub const DSTORAGE_OPT_BCPACK_SHIFT: u32 = 1;
pub const DSTORAGE_OPT_BCPACK_MASK: u64 = 0xFu64 << DSTORAGE_OPT_BCPACK_SHIFT;
pub const DSTORAGE_OPT_SWIZZLE_SHIFT: u32 = 5;
pub const DSTORAGE_OPT_SWIZZLE_MASK: u64 = 0xFFFFu64 << DSTORAGE_OPT_SWIZZLE_SHIFT;
pub const DSTORAGE_OPT_DEST_PAGES: u64 = 1u64 << 21;
pub const DSTORAGE_OPT_SOURCE_MEMORY: u64 = 1u64 << 22;
pub const DSTORAGE_OPT_SOURCE_PAGES: u64 = 1u64 << 23;
pub const DSTORAGE_OPT_RESERVED_MASK: u64 = !((1u64 << 24) - 1);

/// Alias matching the standard DirectStorage ZLIB compression flag (`bit 0`).
pub const DSTORAGE_COMPRESSION_FORMAT_ZLIB: u64 = DSTORAGE_OPT_ZLIB;

/// DirectStorage command types recorded in [`DStorageErrorRecord`].
pub const DSTORAGE_COMMAND_TYPE_NONE: i32 = -1;
pub const DSTORAGE_COMMAND_TYPE_REQUEST: i32 = 0;
pub const DSTORAGE_COMMAND_TYPE_STATUS: i32 = 1;
pub const DSTORAGE_COMMAND_TYPE_SIGNAL: i32 = 2;
pub const DSTORAGE_COMMAND_TYPE_EVENT: i32 = 3;

/// DirectStorage `FACILITY_GAME` error HRESULTs.
pub const E_DSTORAGE_INVALID_QUEUE_CAPACITY: HResult = 0x8924_0003u32 as i32;
pub const E_DSTORAGE_END_OF_FILE: HResult = 0x8924_0007u32 as i32;
pub const E_DSTORAGE_REQUEST_TOO_LARGE: HResult = 0x8924_0008u32 as i32;
pub const E_DSTORAGE_ACCESS_VIOLATION: HResult = 0x8924_0009u32 as i32;
pub const E_DSTORAGE_FILE_NOT_OPEN: HResult = 0x8924_000Bu32 as i32;
pub const E_DSTORAGE_RESERVED_FIELDS: HResult = 0x8924_000Cu32 as i32;
pub const E_DSTORAGE_INVALID_BCPACK_MODE: HResult = 0x8924_000Du32 as i32;
pub const E_DSTORAGE_INVALID_SWIZZLE_MODE: HResult = 0x8924_000Eu32 as i32;
pub const E_DSTORAGE_INVALID_DESTINATION_SIZE: HResult = 0x8924_000Fu32 as i32;
pub const E_DSTORAGE_QUEUE_CLOSED: HResult = 0x8924_0010u32 as i32;
pub const E_DSTORAGE_INVALID_QUEUE_PRIORITY: HResult = 0x8924_0013u32 as i32;
pub const E_DSTORAGE_INDEX_BOUND: HResult = 0x8924_0015u32 as i32;
pub const E_DSTORAGE_INVALID_FILE_HANDLE: HResult = 0x8924_0017u32 as i32;
pub const E_DSTORAGE_INVALID_FILE_OFFSET: HResult = 0x8924_001Au32 as i32;
pub const E_DSTORAGE_INVALID_SOURCE_TYPE: HResult = 0x8924_001Bu32 as i32;
pub const E_DSTORAGE_INVALID_INTERMEDIATE_SIZE: HResult = 0x8924_001Cu32 as i32;
pub const E_DSTORAGE_STAGING_BUFFER_LOCKED: HResult = 0x8924_001Fu32 as i32;
pub const E_DSTORAGE_INVALID_STAGING_BUFFER_SIZE: HResult = 0x8924_0020u32 as i32;
pub const E_DSTORAGE_INVALID_STATUS_ARRAY: HResult = 0x8924_0023u32 as i32;
pub const E_DSTORAGE_DECOMPRESSION_ERROR: HResult = 0x8924_0030u32 as i32;
pub const E_DSTORAGE_ZLIB_BAD_HEADER: HResult = 0x8924_0031u32 as i32;
pub const E_DSTORAGE_ZLIB_BAD_DATA: HResult = 0x8924_0032u32 as i32;
pub const E_DSTORAGE_ZLIB_PARITY_FAIL: HResult = 0x8924_0033u32 as i32;

/// Standard COM / Win32 HRESULTs used by DirectStorage.
pub const E_PENDING: HResult = 0x8000_000Au32 as i32;
pub const E_ACCESSDENIED: HResult = 0x8007_0005u32 as i32;
pub const HRESULT_ERROR_FILE_NOT_FOUND: HResult = 0x8007_0002u32 as i32;

/// Xbox Series console `IDStorageFactoryX` / `X1` / `X2` COM interface GUIDs.
pub const IID_IDSTORAGE_FACTORY_X: Guid = Guid {
    data1: 0xFB3B_54AC,
    data2: 0xBF82,
    data3: 0x463A,
    data4: [0xB7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4D],
};
pub const IID_IDSTORAGE_FACTORY_X1: Guid = Guid {
    data1: 0xC74C_2A5B,
    data2: 0x1E43,
    data3: 0x46A5,
    data4: [0xA2, 0x24, 0x91, 0x16, 0x35, 0x8E, 0x11, 0x18],
};
pub const IID_IDSTORAGE_FACTORY_X2: Guid = Guid {
    data1: 0x6295_9D11,
    data2: 0xD45F,
    data3: 0x4884,
    data4: [0xA0, 0xA3, 0xF7, 0x86, 0x2E, 0xA2, 0x43, 0xAE],
};
/// Xbox Series console `IDStorageQueueX` / `X1` / `X2` COM interface GUIDs.
pub const IID_IDSTORAGE_QUEUE_X: Guid = Guid {
    data1: 0xA3F6_649A,
    data2: 0x8C2C,
    data3: 0x4B3A,
    data4: [0x8B, 0x6E, 0x10, 0x18, 0x6A, 0x04, 0xB9, 0xBC],
};
pub const IID_IDSTORAGE_QUEUE_X1: Guid = Guid {
    data1: 0x3C02_CB0C,
    data2: 0xC050,
    data3: 0x4195,
    data4: [0x99, 0xA1, 0xA1, 0xCE, 0x94, 0xBA, 0x33, 0xC5],
};
pub const IID_IDSTORAGE_QUEUE_X2: Guid = Guid {
    data1: 0x3AF5_C948,
    data2: 0x6297,
    data3: 0x426C,
    data4: [0xBF, 0xFC, 0x8F, 0x18, 0x95, 0x9F, 0xB8, 0x7B],
};
/// Xbox Series console `IDStorageFileX` COM interface GUID.
pub const IID_IDSTORAGE_FILE_X: Guid = Guid {
    data1: 0x4370_4F9F,
    data2: 0x27C6,
    data3: 0x4A9F,
    data4: [0x88, 0x15, 0xD1, 0x65, 0x27, 0x89, 0x4D, 0xF4],
};
/// Xbox Series console `IDStorageStatusArrayX` COM interface GUID.
pub const IID_IDSTORAGE_STATUS_ARRAY_X: Guid = Guid {
    data1: 0xCD66_D752,
    data2: 0x2786,
    data3: 0x44F7,
    data4: [0x90, 0x70, 0xE2, 0xA6, 0xFD, 0xAD, 0x3F, 0x1B],
};
/// Compatible PC `IDStorageStatusArray` GUID (identical vtable layout).
pub const IID_IDSTORAGE_STATUS_ARRAY_PC: Guid = Guid {
    data1: 0x8239_7587,
    data2: 0x7CD5,
    data3: 0x453B,
    data4: [0xA0, 0x2E, 0x31, 0x37, 0x9B, 0xD6, 0x46, 0x56],
};

/// PC-only DirectStorage interface IDs whose vtables are incompatible with console `X` interfaces.
pub const PC_ONLY_DSTORAGE_IIDS: [Guid; 9] = [
    Guid { data1: 0x6924_EA0C, data2: 0xC3CD, data3: 0x4826, data4: [0xB1, 0x0A, 0xF6, 0x4F, 0x4E, 0xD9, 0x27, 0xC1] },
    Guid { data1: 0x5DE9_5E7B, data2: 0x955A, data3: 0x4868, data4: [0xA7, 0x3C, 0x24, 0x3B, 0x29, 0xF4, 0xB8, 0xDA] },
    Guid { data1: 0xCFDB_D83F, data2: 0x9E06, data3: 0x4FDA, data4: [0x8E, 0xA5, 0x69, 0x04, 0x21, 0x37, 0xF4, 0x9B] },
    Guid { data1: 0xDD2F_482C, data2: 0x5EFF, data3: 0x41E8, data4: [0x9C, 0x9E, 0xD2, 0x37, 0x4B, 0x27, 0x81, 0x28] },
    Guid { data1: 0xB1C9_D643, data2: 0x3A49, data3: 0x44A2, data4: [0xB4, 0x6F, 0x65, 0x36, 0x49, 0x47, 0x0D, 0x18] },
    Guid { data1: 0xDEB5_4C52, data2: 0xECA8, data3: 0x46B3, data4: [0x82, 0xA7, 0x03, 0x1B, 0x72, 0x26, 0x26, 0x53] },
    Guid { data1: 0x9717_9B2F, data2: 0x2C21, data3: 0x49CA, data4: [0x82, 0x91, 0x4E, 0x1B, 0xF4, 0xA1, 0x60, 0xDF] },
    Guid { data1: 0x0D47_C6C9, data2: 0xE61A, data3: 0x4706, data4: [0x93, 0xB4, 0x68, 0xBF, 0xE3, 0xF4, 0xAA, 0x4A] },
    Guid { data1: 0x84EF_5121, data2: 0x9B43, data3: 0x4D03, data4: [0xB5, 0xC1, 0xCC, 0x34, 0x60, 0x6B, 0x26, 0x2D] },
];

/// Returns `true` if `iid` is a refused PC-only DirectStorage interface ID.
#[inline]
pub fn is_pc_only_dstorage_iid(iid: &Guid) -> bool {
    PC_ONLY_DSTORAGE_IIDS.contains(iid)
}

/// Packed 64-bit `DSTORAGE_REQUEST_OPTIONS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DStorageRequestOptions {
    pub as_u64: u64,
}

impl DStorageRequestOptions {
    /// Constructs options for file or memory source with optional ZLIB and BCPack mode.
    #[inline]
    pub const fn new(source_memory: bool, zlib: bool, bcpack_mode: u64) -> Self {
        let mut v = (bcpack_mode & 0xF) << DSTORAGE_OPT_BCPACK_SHIFT;
        if zlib {
            v |= DSTORAGE_OPT_ZLIB;
        }
        if source_memory {
            v |= DSTORAGE_OPT_SOURCE_MEMORY;
        }
        Self { as_u64: v }
    }

    #[inline]
    pub const fn zlib(self) -> bool {
        (self.as_u64 & DSTORAGE_OPT_ZLIB) != 0
    }

    #[inline]
    pub const fn bcpack_mode(self) -> u64 {
        (self.as_u64 & DSTORAGE_OPT_BCPACK_MASK) >> DSTORAGE_OPT_BCPACK_SHIFT
    }

    #[inline]
    pub const fn source_type(self) -> u64 {
        if (self.as_u64 & DSTORAGE_OPT_SOURCE_MEMORY) != 0 {
            DSTORAGE_REQUEST_SOURCE_MEMORY
        } else {
            DSTORAGE_REQUEST_SOURCE_FILE
        }
    }

    #[inline]
    pub const fn dest_pages(self) -> bool {
        (self.as_u64 & DSTORAGE_OPT_DEST_PAGES) != 0
    }

    #[inline]
    pub const fn source_pages(self) -> bool {
        (self.as_u64 & DSTORAGE_OPT_SOURCE_PAGES) != 0
    }

    #[inline]
    pub const fn swizzle_mode(self) -> u64 {
        (self.as_u64 & DSTORAGE_OPT_SWIZZLE_MASK) >> DSTORAGE_OPT_SWIZZLE_SHIFT
    }

    /// Returns a copy with `DSTORAGE_OPT_DEST_PAGES` enabled.
    #[inline]
    pub const fn with_dest_pages(self) -> Self {
        Self {
            as_u64: self.as_u64 | DSTORAGE_OPT_DEST_PAGES,
        }
    }

    /// Returns a copy with `DSTORAGE_OPT_SOURCE_PAGES` enabled.
    #[inline]
    pub const fn with_source_pages(self) -> Self {
        Self {
            as_u64: self.as_u64 | DSTORAGE_OPT_SOURCE_PAGES,
        }
    }

    /// Returns a copy with the requested DirectStorage swizzle mode set.
    #[inline]
    pub const fn with_swizzle_mode(self, mode: u64) -> Self {
        Self {
            as_u64: (self.as_u64 & !DSTORAGE_OPT_SWIZZLE_MASK)
                | ((mode & 0xFFFF) << DSTORAGE_OPT_SWIZZLE_SHIFT),
        }
    }
}

/// Xbox Series `DSTORAGE_REQUEST` (exact 72-byte ABI layout).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageRequest {
    pub options: DStorageRequestOptions,
    pub destination: *mut c_void,
    pub destination_page_offset: u16,
    pub _pad0: [u8; 6],
    pub destination_size: u32,
    pub _pad1: u32,
    pub file_or_source: *const c_void,
    pub file_offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    pub cancellation_tag: u64,
    pub name: *const u8,
}

impl Default for DStorageRequest {
    fn default() -> Self {
        Self {
            options: DStorageRequestOptions::default(),
            destination: std::ptr::null_mut(),
            destination_page_offset: 0,
            _pad0: [0; 6],
            destination_size: 0,
            _pad1: 0,
            file_or_source: std::ptr::null(),
            file_offset: 0,
            source_size: 0,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        }
    }
}

/// Xbox Series `DSTORAGE_QUEUE_DESC` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageQueueDesc {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub _pad: [u8; 5],
    pub name: *const u8,
}

impl Default for DStorageQueueDesc {
    fn default() -> Self {
        Self {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
            priority: DSTORAGE_PRIORITY_NORMAL,
            _pad: [0; 5],
            name: std::ptr::null(),
        }
    }
}

/// Xbox Series `DSTORAGE_QUEUE_DESC1` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageQueueDesc1 {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub _pad: [u8; 5],
    pub name: *const u8,
    pub options: u64,
}

/// Xbox Series `DSTORAGE_QUEUE_INFO` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DStorageQueueInfo {
    pub desc: DStorageQueueDesc,
    pub empty_slot_count: u16,
    pub request_count_until_auto_submit: u16,
    pub _pad: u32,
}

/// Xbox Series `DSTORAGE_QUEUE_INFO1` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageQueueInfo1 {
    pub desc: DStorageQueueDesc1,
    pub empty_slot_count: u16,
    pub request_count_until_auto_submit: u16,
    pub _pad: u32,
}

/// Xbox Series `DSTORAGE_ERROR_RECORD` (656 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DStorageErrorRecord {
    pub failure_count: u32,
    pub _pad0: u32,
    pub first_hresult: HResult,
    pub first_command_type: i32,
    pub first_payload: [u8; 640],
}

impl Default for DStorageErrorRecord {
    fn default() -> Self {
        Self {
            failure_count: 0,
            _pad0: 0,
            first_hresult: 0,
            first_command_type: DSTORAGE_COMMAND_TYPE_NONE,
            first_payload: [0u8; 640],
        }
    }
}

/// Xbox Series `DSTORAGE_PRIORITY_STATS` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DStoragePriorityStats {
    pub current_queue_count: u32,
    pub max_queue_count: u32,
    pub cumulative_queue_count: u32,
    pub total_status_count: u32,
    pub total_fence_count: u32,
    pub pending_request_count: u32,
    pub total_request_count: u32,
    pub _pad: u32,
    pub total_request_source_byte_count: u64,
    pub total_request_destination_byte_count: u64,
}

/// Xbox Series `DSTORAGE_STATS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DStorageStats {
    pub low_priority: DStoragePriorityStats,
    pub normal_priority: DStoragePriorityStats,
    pub high_priority: DStoragePriorityStats,
    pub realtime_priority: DStoragePriorityStats,
    pub current_open_virtual_disk_count: u8,
    pub max_open_virtual_disk_count: u8,
    pub _pad0: u16,
    pub cumulative_open_virtual_disk_count: u32,
    pub pending_storage_request_count: u32,
    pub total_storage_request_count: u32,
    pub storage_retries: u32,
    pub storage_errors: u32,
    pub pending_decompression_request_count: u32,
    pub total_decompression_request_count: u32,
    pub decompression_errors: u32,
    pub staging_buffer_stall_count: u32,
    pub current_open_file_count: u32,
    pub max_open_file_count: u32,
    pub cumulative_open_file_count: u32,
    pub current_title_memory_usage_bytes: u32,
    pub max_title_memory_usage_bytes: u32,
    pub error_count: u32,
}

// Compile-time Xbox Series DirectStorage ABI layout verification.
const _: () = {
    assert!(size_of::<DStorageRequestOptions>() == 8);
    assert!(size_of::<DStorageRequest>() == 72);
    assert!(offset_of!(DStorageRequest, destination) == 8);
    assert!(offset_of!(DStorageRequest, destination_page_offset) == 16);
    assert!(offset_of!(DStorageRequest, destination_size) == 24);
    assert!(offset_of!(DStorageRequest, file_or_source) == 32);
    assert!(offset_of!(DStorageRequest, file_offset) == 40);
    assert!(offset_of!(DStorageRequest, source_size) == 48);
    assert!(offset_of!(DStorageRequest, intermediate_size) == 52);
    assert!(offset_of!(DStorageRequest, cancellation_tag) == 56);
    assert!(offset_of!(DStorageRequest, name) == 64);

    assert!(size_of::<DStorageQueueDesc>() == 24);
    assert!(offset_of!(DStorageQueueDesc, capacity) == 8);
    assert!(offset_of!(DStorageQueueDesc, priority) == 10);
    assert!(offset_of!(DStorageQueueDesc, name) == 16);

    assert!(size_of::<DStorageQueueDesc1>() == 32);
    assert!(offset_of!(DStorageQueueDesc1, options) == 24);

    assert!(size_of::<DStorageQueueInfo>() == 32);
    assert!(offset_of!(DStorageQueueInfo, empty_slot_count) == 24);

    assert!(size_of::<DStorageQueueInfo1>() == 40);
    assert!(offset_of!(DStorageQueueInfo1, empty_slot_count) == 32);

    assert!(size_of::<DStorageErrorRecord>() == 656);
    assert!(offset_of!(DStorageErrorRecord, first_hresult) == 8);
    assert!(offset_of!(DStoragePriorityStats, total_request_source_byte_count) == 32);
    assert!(size_of::<DStoragePriorityStats>() == 48);
};
