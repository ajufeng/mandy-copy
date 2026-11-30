//! Handle table, Win32 TLS slot allocator, and module registry backing [`crate::host_state::HleHostState`].

use std::fs::File;
use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_os_pal::NtSyncObject;

use crate::abi::ERROR_SUCCESS;
use crate::threads::GuestThreadRecord;

/// Default synthetic `HMODULE` returned by `GetModuleHandleW(NULL)` when no explicit main
/// executable image has been registered yet.
pub const DEFAULT_MAIN_MODULE_HANDLE: usize = 0x0000_0001_4000_0000;

/// Callback used by `GetProcAddress` to resolve a `(module_name, proc_name)` pair.
pub type ProcLookupFn = Arc<dyn Fn(&str, &str) -> Option<usize> + Send + Sync>;

/// Kernel handle table entry owned by [`crate::host_state::HleHostState`].
pub enum HandleEntry {
    /// NT event backed by `vk-os-pal::NtSyncObject` (`/dev/ntsync` or in-process fallback).
    Event(Arc<NtSyncObject>),
    /// Read-only sandboxed VFS file handle.
    File(Arc<Mutex<File>>),
    /// Guest Win64 thread handle created by `CreateThread`.
    Thread(Arc<GuestThreadRecord>),
}

/// Handle table state.
pub struct HandleTable {
    next_handle: usize,
    entries: FxHashMap<usize, HandleEntry>,
}

impl HandleTable {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 0x1000,
            entries: FxHashMap::default(),
        }
    }

    pub fn insert(&mut self, entry: HandleEntry) -> usize {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(4);
        if self.next_handle == 0 || self.next_handle == usize::MAX {
            self.next_handle = 0x1000;
        }
        self.entries.insert(handle, entry);
        handle
    }

    pub fn get_event(&self, handle: usize) -> Option<Arc<NtSyncObject>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Event(ev)) => Some(Arc::clone(ev)),
            _ => None,
        }
    }

    pub fn get_waitable(&self, handle: usize) -> Option<Arc<NtSyncObject>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Event(ev)) => Some(Arc::clone(ev)),
            Some(HandleEntry::Thread(th)) => Some(Arc::clone(&th.done_event)),
            _ => None,
        }
    }

    pub fn get_thread(&self, handle: usize) -> Option<Arc<GuestThreadRecord>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Thread(th)) => Some(Arc::clone(th)),
            _ => None,
        }
    }

    pub fn get_file(&self, handle: usize) -> Option<Arc<Mutex<File>>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::File(f)) => Some(Arc::clone(f)),
            _ => None,
        }
    }

    pub fn remove(&mut self, handle: usize) -> Option<HandleEntry> {
        self.entries.remove(&handle)
    }
}

/// Per-host TLS index allocator and per-thread TLS values + Win32 `LastError`.
pub struct TlsState {
    allocated: Vec<bool>,
    values: FxHashMap<(u32, u32), usize>,
    last_errors: FxHashMap<u32, u32>,
}

impl TlsState {
    /// Maximum per-process Win32 TLS slot count (`64` inline TEB slots + `1024` expansion slots).
    pub const MAX_SLOTS: usize = 1088;

    pub(crate) fn new() -> Self {
        Self {
            allocated: vec![false; Self::MAX_SLOTS],
            values: FxHashMap::default(),
            last_errors: FxHashMap::default(),
        }
    }

    pub fn alloc(&mut self) -> Option<u32> {
        let idx = self.allocated.iter().position(|&used| !used)?;
        self.allocated[idx] = true;
        Some(idx as u32)
    }

    pub fn free(&mut self, idx: u32) -> bool {
        let Some(slot) = self.allocated.get_mut(idx as usize) else {
            return false;
        };
        if !*slot {
            return false;
        }
        *slot = false;
        self.values.retain(|&(_, s), _| s != idx);
        true
    }

    pub fn get(&self, tid: u32, idx: u32) -> Option<usize> {
        if !self.allocated.get(idx as usize).copied().unwrap_or(false) {
            return None;
        }
        Some(self.values.get(&(tid, idx)).copied().unwrap_or(0))
    }

    pub fn set(&mut self, tid: u32, idx: u32, val: usize) -> bool {
        if !self.allocated.get(idx as usize).copied().unwrap_or(false) {
            return false;
        }
        self.values.insert((tid, idx), val);
        true
    }

    pub fn last_error(&self, tid: u32) -> u32 {
        self.last_errors.get(&tid).copied().unwrap_or(ERROR_SUCCESS)
    }

    pub fn set_last_error(&mut self, tid: u32, err: u32) {
        self.last_errors.insert(tid, err);
    }
}

/// Synthetic loaded-module registry supporting `GetModuleHandleW` and `GetProcAddress`.
pub struct ModuleTable {
    by_name: FxHashMap<String, usize>,
    by_handle: FxHashMap<usize, String>,
    main_module_handle: usize,
    next_handle: usize,
    proc_lookup: Option<ProcLookupFn>,
}

impl ModuleTable {
    pub(crate) fn new() -> Self {
        let mut tbl = Self {
            by_name: FxHashMap::default(),
            by_handle: FxHashMap::default(),
            main_module_handle: DEFAULT_MAIN_MODULE_HANDLE,
            next_handle: 0x0000_7FF0_0001_0000,
            proc_lookup: None,
        };
        for name in [
            "kernelbase",
            "kernel32",
            "ntdll",
            "xmem",
            "d3d12_x",
            "d3d12_xs",
            "dstorage",
            "dstorage_xs",
            "xgameruntime",
            "xboxbvhbuilder",
        ] {
            tbl.register(name, None);
        }
        tbl
    }

    /// Registers `name` with either an explicit module base or a fresh synthetic handle.
    pub fn register(&mut self, name: &str, explicit_base: Option<usize>) -> usize {
        let norm = normalize_dll_name(name);
        match explicit_base {
            Some(base) => {
                if let Some(old_handle) = self.by_name.remove(&norm) {
                    self.by_handle.remove(&old_handle);
                }
                if let Some(old_name) = self.by_handle.remove(&base) {
                    self.by_name.remove(&old_name);
                }
                self.by_name.insert(norm.clone(), base);
                self.by_handle.insert(base, norm);
                base
            }
            None => {
                if let Some(&existing) = self.by_name.get(&norm) {
                    return existing;
                }
                let handle = self.next_handle;
                self.next_handle = self.next_handle.wrapping_add(0x1_0000);
                self.by_name.insert(norm.clone(), handle);
                self.by_handle.insert(handle, norm);
                handle
            }
        }
    }

    /// Registers the main guest executable module returned by `GetModuleHandleW(NULL)`.
    pub fn set_main_module(&mut self, name: &str, base: usize) -> usize {
        let handle = self.register(name, Some(base));
        self.main_module_handle = handle;
        handle
    }

    /// Returns the `HMODULE` for `GetModuleHandleW(NULL)`.
    #[inline]
    pub const fn main_module_handle(&self) -> usize {
        self.main_module_handle
    }

    pub fn lookup_handle(&self, name: &str) -> Option<usize> {
        let norm = normalize_dll_name(name);
        self.by_name.get(&norm).copied()
    }

    pub fn lookup_name(&self, handle: usize) -> Option<&str> {
        self.by_handle.get(&handle).map(String::as_str)
    }

    pub fn set_proc_lookup(&mut self, f: ProcLookupFn) {
        self.proc_lookup = Some(f);
    }

    pub fn resolve_proc(&self, handle: usize, proc_name: &str) -> Option<usize> {
        let mod_name = self.lookup_name(handle)?;
        let f = self.proc_lookup.as_ref()?;
        f(mod_name, proc_name)
    }
}

/// Normalizes a Win32 DLL name: strips directory prefixes, lowercases ASCII, strips `.dll`.
pub fn normalize_dll_name(raw: &str) -> String {
    let base = raw.rsplit(['\\', '/']).next().unwrap_or(raw);
    let lower = base.to_ascii_lowercase();
    lower.strip_suffix(".dll").unwrap_or(&lower).to_string()
}
