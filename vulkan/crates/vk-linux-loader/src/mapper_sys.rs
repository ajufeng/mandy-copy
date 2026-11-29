//! OS mapping helpers and thread-safe `.pdata` runtime-function registry for [`crate::mapper`].

use std::sync::Arc;

use parking_lot::RwLock;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::error::LoadError;
use crate::mapper::MappedPeModule;
use crate::pe::RuntimeFunction;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const PAGE_SIZE: usize = 4096;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const PERM_READ: u8 = 1;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const PERM_WRITE: u8 = 2;
pub(crate) const PERM_EXEC: u8 = 4;

/// Thread-safe registry of live mapped PE modules supporting `.pdata` exception lookup by guest RIP.
#[derive(Default)]
pub struct LoadedModuleTable {
    modules: RwLock<Vec<Arc<MappedPeModule>>>,
}

impl LoadedModuleTable {
    /// Creates an empty module registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a mapped PE module for `.pdata` unwind lookup.
    pub fn register(&self, module: Arc<MappedPeModule>) {
        self.modules.write().push(module);
    }

    /// Looks up the owning module base and [`RuntimeFunction`] covering absolute guest `rip`.
    pub fn lookup_runtime_function(&self, rip: usize) -> Option<(usize, RuntimeFunction)> {
        let guard = self.modules.read();
        for module in guard.iter() {
            if rip >= module.mapped_base()
                && rip < module.mapped_base().saturating_add(module.mapped_len())
            {
                let rva = u32::try_from(rip - module.mapped_base()).ok()?;
                if let Some(rf) = module
                    .exception_functions()
                    .iter()
                    .find(|f| rva >= f.begin_rva && rva < f.end_rva)
                {
                    return Some((module.mapped_base(), *rf));
                }
            }
        }
        None
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct RawMapping {
    pub(crate) base: usize,
    pub(crate) len: usize,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl RawMapping {
    pub(crate) fn allocate(
        len: usize,
        preferred_hint: Option<usize>,
        preferred_image_base: usize,
        force_relocate: bool,
    ) -> Result<Self, LoadError> {
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let anon = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

        if let Some(hint) = preferred_hint
            && hint != 0
            && hint.is_multiple_of(PAGE_SIZE)
            && (hint as u64) < (1u64 << 47)
        {
            // SAFETY: Non-clobbering `MAP_FIXED_NOREPLACE` anonymous private mapping.
            let p = unsafe {
                libc::mmap(
                    hint as *mut libc::c_void,
                    len,
                    rw,
                    anon | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p != libc::MAP_FAILED {
                let addr = p as usize;
                if addr == hint {
                    return Ok(Self { base: addr, len });
                }
                // SAFETY: Defensive unmap if kernel ignored `MAP_FIXED_NOREPLACE`.
                unsafe {
                    let _ = libc::munmap(p, len);
                }
            }
        }

        // SAFETY: OS-chosen anonymous private RW mapping of `len` bytes.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, rw, anon, -1, 0) };
        if p == libc::MAP_FAILED {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            return Err(LoadError::OsMemoryFailed { op: "mmap", code });
        }
        let first = Self {
            base: p as usize,
            len,
        };
        if force_relocate && first.base == preferred_image_base {
            // SAFETY: OS-chosen anonymous private RW mapping while holding `first`.
            let p2 = unsafe { libc::mmap(std::ptr::null_mut(), len, rw, anon, -1, 0) };
            if p2 == libc::MAP_FAILED {
                let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                return Err(LoadError::OsMemoryFailed { op: "mmap", code });
            }
            return Ok(Self {
                base: p2 as usize,
                len,
            });
        }
        Ok(first)
    }

    pub(crate) fn into_raw(mut self) -> (usize, usize) {
        let pair = (self.base, self.len);
        self.base = 0;
        self.len = 0;
        pair
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for RawMapping {
    fn drop(&mut self) {
        if self.base != 0 && self.len != 0 {
            // SAFETY: Unmaps mapping still owned by this error guard on early return.
            unsafe {
                let _ = libc::munmap(self.base as *mut libc::c_void, self.len);
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline]
pub(crate) fn align_up(val: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    val.checked_add(mask).map(|v| v & !mask)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline]
pub(crate) const fn perm_bits_to_linux(bits: u8) -> libc::c_int {
    let mut prot = 0;
    if (bits & PERM_READ) != 0 {
        prot |= libc::PROT_READ;
    }
    if (bits & PERM_WRITE) != 0 {
        prot |= libc::PROT_WRITE;
    }
    if (bits & PERM_EXEC) != 0 {
        prot |= libc::PROT_EXEC;
    }
    if prot == 0 { libc::PROT_NONE } else { prot }
}
