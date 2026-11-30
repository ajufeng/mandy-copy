//! Win64 ABI-accurate `PEB_LDR_DATA` and `LDR_DATA_TABLE_ENTRY` circular linked lists.
//!
//! Populated by [`crate::PeImageSet`] and linked into `PEB.Ldr` (`+0x18`) so guest Win64 code
//! walking `InLoadOrderModuleList`, `InMemoryOrderModuleList`, or
//! `InInitializationOrderModuleList` observes the main executable and every loaded sidecar DLL.

use core::mem::{offset_of, size_of};

/// Win64 `LIST_ENTRY` circular doubly-linked list node (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListEntry {
    /// Forward link (`Flink`) pointing to the next `LIST_ENTRY` (or sentinel list head).
    pub flink: u64,
    /// Backward link (`Blink`) pointing to the previous `LIST_ENTRY` (or sentinel list head).
    pub blink: u64,
}

/// Win64 `UNICODE_STRING` (`16` bytes, UTF-16LE buffer).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnicodeString {
    /// Byte length of the UTF-16LE string excluding the trailing NUL character.
    pub length: u16,
    /// Total allocated byte capacity of `buffer` including the trailing NUL character.
    pub maximum_length: u16,
    /// Alignment padding (`+0x04`).
    pub _pad0: u32,
    /// Linear pointer to NUL-terminated UTF-16LE code units (`+0x08`).
    pub buffer: u64,
}

/// Win64 `PEB_LDR_DATA` (`0x58` bytes) pointed to by `GuestPeb.ldr` (`PEB + 0x18`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PebLdrData {
    /// `+0x00`: `Length` (`sizeof(PEB_LDR_DATA) == 0x58`).
    pub length: u32,
    /// `+0x04`: `Initialized` (`1`).
    pub initialized: u8,
    /// `+0x05`: Alignment padding.
    pub _pad0: [u8; 3],
    /// `+0x08`: `SsHandle`.
    pub ss_handle: u64,
    /// `+0x10`: `InLoadOrderModuleList` sentinel head (main EXE first, then sidecar DLLs).
    pub in_load_order_module_list: ListEntry,
    /// `+0x20`: `InMemoryOrderModuleList` sentinel head (links at `entry + 0x10`).
    pub in_memory_order_module_list: ListEntry,
    /// `+0x30`: `InInitializationOrderModuleList` sentinel head (links at `entry + 0x20`).
    pub in_initialization_order_module_list: ListEntry,
    /// `+0x40`: `EntryInProgress`.
    pub entry_in_progress: u64,
    /// `+0x48`: `ShutdownInProgress`.
    pub shutdown_in_progress: u8,
    /// `+0x49`: Alignment padding.
    pub _pad1: [u8; 7],
    /// `+0x50`: `ShutdownThreadId`.
    pub shutdown_thread_id: u64,
}

/// Win64 `LDR_DATA_TABLE_ENTRY` (`0x88` bytes) describing one mapped module in `PEB.Ldr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LdrDataTableEntry {
    /// `+0x00`: `InLoadOrderLinks`.
    pub in_load_order_links: ListEntry,
    /// `+0x10`: `InMemoryOrderLinks`.
    pub in_memory_order_links: ListEntry,
    /// `+0x20`: `InInitializationOrderLinks`.
    pub in_initialization_order_links: ListEntry,
    /// `+0x30`: `DllBase` (mapped module base VA).
    pub dll_base: u64,
    /// `+0x38`: `EntryPoint` (mapped `DllMain` / EXE entry VA, or `0`).
    pub entry_point: u64,
    /// `+0x40`: `SizeOfImage` (virtual image size in bytes).
    pub size_of_image: u32,
    /// `+0x44`: Alignment padding.
    pub _pad0: u32,
    /// `+0x48`: `FullDllName` (UTF-16LE full module path).
    pub full_dll_name: UnicodeString,
    /// `+0x58`: `BaseDllName` (UTF-16LE file basename).
    pub base_dll_name: UnicodeString,
    /// `+0x68`: `Flags`.
    pub flags: u32,
    /// `+0x6C`: `LoadCount` (`0xFFFF` = statically pinned).
    pub load_count: u16,
    /// `+0x6E`: `TlsIndex`.
    pub tls_index: u16,
    /// `+0x70`: `HashLinks`.
    pub hash_links: ListEntry,
    /// `+0x80`: `TimeDateStamp`.
    pub time_date_stamp: u32,
    /// `+0x84`: Tail padding.
    pub _pad1: u32,
}

const _: () = {
    assert!(size_of::<ListEntry>() == 0x10);
    assert!(offset_of!(ListEntry, flink) == 0x00);
    assert!(offset_of!(ListEntry, blink) == 0x08);

    assert!(size_of::<UnicodeString>() == 0x10);
    assert!(offset_of!(UnicodeString, length) == 0x00);
    assert!(offset_of!(UnicodeString, maximum_length) == 0x02);
    assert!(offset_of!(UnicodeString, buffer) == 0x08);

    assert!(size_of::<PebLdrData>() == 0x58);
    assert!(offset_of!(PebLdrData, length) == 0x00);
    assert!(offset_of!(PebLdrData, initialized) == 0x04);
    assert!(offset_of!(PebLdrData, in_load_order_module_list) == 0x10);
    assert!(offset_of!(PebLdrData, in_memory_order_module_list) == 0x20);
    assert!(offset_of!(PebLdrData, in_initialization_order_module_list) == 0x30);

    assert!(size_of::<LdrDataTableEntry>() == 0x88);
    assert!(offset_of!(LdrDataTableEntry, in_load_order_links) == 0x00);
    assert!(offset_of!(LdrDataTableEntry, in_memory_order_links) == 0x10);
    assert!(offset_of!(LdrDataTableEntry, in_initialization_order_links) == 0x20);
    assert!(offset_of!(LdrDataTableEntry, dll_base) == 0x30);
    assert!(offset_of!(LdrDataTableEntry, entry_point) == 0x38);
    assert!(offset_of!(LdrDataTableEntry, size_of_image) == 0x40);
    assert!(offset_of!(LdrDataTableEntry, full_dll_name) == 0x48);
    assert!(offset_of!(LdrDataTableEntry, base_dll_name) == 0x58);
};

/// Descriptor passed to [`PebLdrTable::rebuild`] for one mapped module.
#[derive(Clone, Debug)]
pub(crate) struct LdrModuleSpec {
    pub dll_base: u64,
    pub entry_point: u64,
    pub size_of_image: u32,
    pub full_dll_name: String,
    pub base_dll_name: String,
    pub tls_index: u16,
}

/// Heap-pinned owner of [`PebLdrData`], all [`LdrDataTableEntry`] nodes, and their UTF-16LE
/// string buffers.
///
/// All pointers are stored via `Box::into_raw` so moving the owning [`crate::PeImageSet`] never
/// invalidates or retags raw guest pointers embedded in the circular doubly-linked lists.
pub(crate) struct PebLdrTable {
    ldr_data: *mut PebLdrData,
    entries: Vec<*mut LdrDataTableEntry>,
    string_buffers: Vec<*mut [u16]>,
}

// SAFETY: `PebLdrTable` exclusively owns its heap allocations, mutates them only via `&mut self`,
// and reclaims every allocation once in `Drop`.
unsafe impl Send for PebLdrTable {}
// SAFETY: Shared references only expose the stable `ldr_data` address; mutation requires `&mut self`.
unsafe impl Sync for PebLdrTable {}

fn alloc_utf16_string(s: &str, store: &mut Vec<*mut [u16]>) -> UnicodeString {
    let mut units: Vec<u16> = s.encode_utf16().collect();
    let max_units = (usize::from(u16::MAX) / 2).saturating_sub(1);
    if units.len() > max_units {
        units.truncate(max_units);
    }
    let byte_len = (units.len() * 2) as u16;
    units.push(0);
    let max_byte_len = (units.len() * 2) as u16;
    let raw = Box::into_raw(units.into_boxed_slice());
    let buf_addr = raw.cast::<u16>() as usize as u64;
    store.push(raw);
    UnicodeString {
        length: byte_len,
        maximum_length: max_byte_len,
        _pad0: 0,
        buffer: buf_addr,
    }
}

/// Links `node_addrs` into a circular doubly-linked list anchored at `head_ptr`.
///
/// # Safety
/// `head_ptr` and every address in `node_addrs` must point to distinct, live, aligned `ListEntry`
/// structs exclusively owned during this rebuild.
unsafe fn link_circular_list(head_ptr: *mut ListEntry, node_addrs: &[u64]) {
    let head_addr = head_ptr as usize as u64;
    if node_addrs.is_empty() {
        // SAFETY: `head_ptr` is exclusively owned here.
        unsafe {
            (*head_ptr).flink = head_addr;
            (*head_ptr).blink = head_addr;
        }
        return;
    }
    // SAFETY: `head_ptr` and all `node_addrs` point to exclusively owned live `ListEntry` fields.
    unsafe {
        (*head_ptr).flink = node_addrs[0];
        (*head_ptr).blink = node_addrs[node_addrs.len() - 1];
        for (i, &cur_addr) in node_addrs.iter().enumerate() {
            let prev = if i == 0 { head_addr } else { node_addrs[i - 1] };
            let next = if i + 1 == node_addrs.len() {
                head_addr
            } else {
                node_addrs[i + 1]
            };
            let cur = cur_addr as usize as *mut ListEntry;
            (*cur).flink = next;
            (*cur).blink = prev;
        }
    }
}

impl PebLdrTable {
    /// Creates an empty [`PebLdrTable`] with an initialized pinned [`PebLdrData`] sentinel.
    pub fn new() -> Self {
        let ldr_data = Box::into_raw(Box::new(PebLdrData {
            length: size_of::<PebLdrData>() as u32,
            initialized: 1,
            ..PebLdrData::default()
        }));
        // SAFETY: `ldr_data` is freshly allocated and exclusively owned here.
        unsafe {
            link_circular_list(&mut (*ldr_data).in_load_order_module_list, &[]);
            link_circular_list(&mut (*ldr_data).in_memory_order_module_list, &[]);
            link_circular_list(&mut (*ldr_data).in_initialization_order_module_list, &[]);
        }
        Self {
            ldr_data,
            entries: Vec::new(),
            string_buffers: Vec::new(),
        }
    }

    /// Returns the stable linear address of the pinned [`PebLdrData`] struct (`PEB.Ldr`).
    #[inline]
    pub fn peb_ldr_addr(&self) -> u64 {
        self.ldr_data as usize as u64
    }

    /// Rebuilds the `LDR_DATA_TABLE_ENTRY` nodes and all three circular linked lists in-place,
    /// preserving the stable [`Self::peb_ldr_addr`] pointer.
    ///
    /// - `load_order` specifies `InLoadOrderModuleList` and `InMemoryOrderModuleList` order
    ///   (typically main EXE first, followed by sidecar DLLs).
    /// - `init_order_indices` specifies indices into `load_order` for
    ///   `InInitializationOrderModuleList` (typically sidecars in topological init order, then main).
    pub fn rebuild(&mut self, load_order: &[LdrModuleSpec], init_order_indices: &[usize]) {
        self.clear_entries();

        let mut new_entries = Vec::with_capacity(load_order.len());
        let mut new_strings = Vec::with_capacity(load_order.len() * 2);

        for spec in load_order {
            let full_dll_name = alloc_utf16_string(&spec.full_dll_name, &mut new_strings);
            let base_dll_name = alloc_utf16_string(&spec.base_dll_name, &mut new_strings);
            let entry = Box::into_raw(Box::new(LdrDataTableEntry {
                dll_base: spec.dll_base,
                entry_point: spec.entry_point,
                size_of_image: spec.size_of_image,
                full_dll_name,
                base_dll_name,
                flags: 0x0000_0004, // LDRP_IMAGE_DLL / processed
                load_count: 0xFFFF,
                tls_index: spec.tls_index,
                ..LdrDataTableEntry::default()
            }));
            // Self-link `hash_links` as a valid empty circular node.
            // SAFETY: `entry` is freshly allocated and exclusively owned here.
            unsafe {
                let hash_ptr = &mut (*entry).hash_links as *mut ListEntry;
                link_circular_list(hash_ptr, &[]);
            }
            new_entries.push(entry);
        }

        let load_links: Vec<u64> = new_entries
            .iter()
            .map(|&p| (p as usize + offset_of!(LdrDataTableEntry, in_load_order_links)) as u64)
            .collect();
        let mem_links: Vec<u64> = new_entries
            .iter()
            .map(|&p| (p as usize + offset_of!(LdrDataTableEntry, in_memory_order_links)) as u64)
            .collect();
        let init_links: Vec<u64> = init_order_indices
            .iter()
            .filter_map(|&idx| new_entries.get(idx))
            .map(|&p| {
                (p as usize + offset_of!(LdrDataTableEntry, in_initialization_order_links)) as u64
            })
            .collect();

        // SAFETY: `self.ldr_data` and all `new_entries` are exclusively owned here.
        unsafe {
            link_circular_list(&mut (*self.ldr_data).in_load_order_module_list, &load_links);
            link_circular_list(&mut (*self.ldr_data).in_memory_order_module_list, &mem_links);
            link_circular_list(
                &mut (*self.ldr_data).in_initialization_order_module_list,
                &init_links,
            );
        }

        self.entries = new_entries;
        self.string_buffers = new_strings;
    }

    fn clear_entries(&mut self) {
        // SAFETY: Resetting heads to empty before freeing old nodes ensures no dangling links.
        unsafe {
            link_circular_list(&mut (*self.ldr_data).in_load_order_module_list, &[]);
            link_circular_list(&mut (*self.ldr_data).in_memory_order_module_list, &[]);
            link_circular_list(&mut (*self.ldr_data).in_initialization_order_module_list, &[]);
        }
        for ptr in self.entries.drain(..) {
            // SAFETY: Allocated via `Box::into_raw` in `rebuild`.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
        for ptr in self.string_buffers.drain(..) {
            // SAFETY: Allocated via `Box::into_raw` in `alloc_utf16_string`.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

impl Default for PebLdrTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PebLdrTable {
    fn drop(&mut self) {
        self.clear_entries();
        // SAFETY: `self.ldr_data` was allocated via `Box::into_raw` in `new` and is reclaimed once.
        unsafe {
            drop(Box::from_raw(self.ldr_data));
        }
    }
}
