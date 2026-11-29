//! Leonida: AMD FSR 3 frame generation, for cards DLSS Frame Generation does not run on (RTX 20 and 30, and
//! others with Direct3D 12). Ported from trustno1-coder/VIctory-NVIDIA (`crates/victory-gpu/src/streamline/fsr.rs`,
//! `29d8dbf` and later, GPL-3.0), fitted to this tree's presenter and to the inputs [`crate::fg`] keeps.
//!
//! - `LEONIDA_FSR_FRAMEGEN=1` at the start: the presenter's swap chain is FidelityFX's frame interpolation swap
//!   chain, and each present is told the depth and motion vectors of the last upscale (the same inputs DLSS Frame
//!   Generation is handed, [`crate::fg::inputs_for_present`]), so one frame is generated between each two the title
//!   renders. Not with Streamline's swap chain: where DLSS Frame Generation started, this stays off.
//!   While running, the F1 menu turns generation off and on again (`LEONIDA_FSR_FRAMEGEN` unset or `1`); the swap
//!   chain stays FidelityFX's until the next start.
//! - `LEONIDA_FIDELITYFX_DIR`: the folder of AMD's signed `amd_fidelityfx_loader_dx12.dll` and
//!   `amd_fidelityfx_framegeneration_dx12.dll` (the FidelityFX SDK's `bin`; default: a `fidelityfx` folder beside
//!   our exe). Their signatures are checked before they are loaded.
//! - `LEONIDA_FSR_FRAMEGEN_DEBUG=1`: FidelityFX draws its tear and pacing lines.
//!
//! Anything missing (the folder, a signature, the swap chain, the context) leaves the plain present as it was, with
//! a warning in the log. The title gives no camera: as for DLSS Frame Generation, a 60 degree field of view, the
//! upscale's near and far and its render size. On Series S the base plane is the colour without the interface (the
//! interface is the overlay plane composed over it), which FidelityFX uses to keep the interface from moving with
//! the scene; elsewhere no such colour is handed over.

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const LOADER: &str = "amd_fidelityfx_loader_dx12.dll";
const FRAMEGEN: &str = "amd_fidelityfx_framegeneration_dx12.dll";

// Structure types (ffx_api.h, ffx_framegeneration.h, ffx_api_dx12.h and ffx_api_framegeneration_dx12.h of the
// FidelityFX SDK 2.x).
const CREATE_BACKEND_DX12: u64 = 0x0000_0002;
const CREATE_FRAMEGENERATION: u64 = 0x0002_0001;
const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002;
const CREATE_FRAMEGENERATION_HUDLESS: u64 = 0x0002_0009;
const DISPATCH_PREPARE_V2: u64 = 0x0002_000c;
const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000e;
const CREATE_SWAPCHAIN_FOR_HWND_DX12: u64 = 0x0003_0006;
const DISPATCH_WAIT_FOR_PRESENTS_DX12: u64 = 0x0003_0007;
const CREATE_SWAPCHAIN_VERSION_DX12: u64 = 0x0003_000b;
/// The versions our structures are those of.
const FRAMEGENERATION_VERSION: u32 = (4 << 22) | 2;
const SWAPCHAIN_VERSION: u32 = 4 << 22;

// Context creation flags.
const FG_DEPTH_INVERTED: u32 = 1 << 3;
const FG_HIGH_DYNAMIC_RANGE: u32 = 1 << 5;
// Dispatch flags (`LEONIDA_FSR_FRAMEGEN_DEBUG=1`).
const FG_DRAW_DEBUG_TEAR_LINES: u32 = 1 << 0;
const FG_DRAW_DEBUG_PACING_LINES: u32 = 1 << 4;

// Resource states, types and usages as FidelityFX names them.
const STATE_COMMON: u32 = 1 << 0;
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
const STATE_COMPUTE_READ: u32 = 1 << 2;
const STATE_PIXEL_READ: u32 = 1 << 3;
const STATE_COPY_SRC: u32 = 1 << 4;
const STATE_COPY_DEST: u32 = 1 << 5;
const STATE_RENDER_TARGET: u32 = 1 << 8;
const STATE_DEPTH_ATTACHMENT: u32 = 1 << 9;
const TYPE_TEXTURE2D: u32 = 2;
const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTHTARGET: u32 = 1 << 2;
const USAGE_STENCILTARGET: u32 = 1 << 5;

const OK: u32 = 0;
/// The field of view the title's camera is taken to have (as [`crate::fg`]'s constants).
const FOV_Y_DEGREES: f32 = 60.0;

#[repr(C)]
struct Header {
    kind: u64,
    next: *mut Header,
}

impl Header {
    fn new(kind: u64) -> Self {
        Header { kind, next: std::ptr::null_mut() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dims {
    width: u32,
    height: u32,
}

impl From<[u32; 2]> for Dims {
    fn from([width, height]: [u32; 2]) -> Self {
        Dims { width, height }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Floats {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ResourceDescription {
    kind: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mip_count: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: ResourceDescription,
    state: u32,
}

impl Resource {
    const NONE: Resource = Resource {
        resource: std::ptr::null_mut(),
        description: ResourceDescription { kind: 0, format: 0, width: 0, height: 0, depth: 0, mip_count: 0, flags: 0, usage: 0 },
        state: STATE_COMMON,
    };

    /// `ffxApiGetResourceDX12` of a 2D texture in the D3D12 state `state`.
    fn texture(texture: &ID3D12Resource, state: u32) -> Resource {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let depth = match desc.Format {
            DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT => USAGE_DEPTHTARGET,
            DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => USAGE_DEPTHTARGET | USAGE_STENCILTARGET,
            _ => 0,
        };
        let uav = if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) { USAGE_UAV } else { 0 };
        Resource {
            resource: texture.as_raw(),
            description: ResourceDescription {
                kind: TYPE_TEXTURE2D,
                format: surface_format(desc.Format),
                width: desc.Width as u32,
                height: desc.Height,
                depth: u32::from(desc.DepthOrArraySize),
                mip_count: u32::from(desc.MipLevels),
                flags: 0,
                usage: depth | uav,
            },
            state: ffx_state(state),
        }
    }
}

#[repr(C)]
struct CreateSwapChainForHwnd {
    header: Header,
    swap_chain: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

/// A header and one 32-bit word (a version, or the format of the colour without the interface).
#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
struct CreateFrameGeneration {
    header: Header,
    flags: u32,
    display_size: Dims,
    max_render_size: Dims,
    back_buffer_format: u32,
}

#[repr(C)]
struct CreateBackend {
    header: Header,
    device: *mut c_void,
}

type FrameGenerationCallback = unsafe extern "C" fn(params: *mut Header, user: *mut c_void) -> u32;

#[repr(C)]
struct ConfigureFrameGeneration {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_user: *mut c_void,
    frame_generation_callback: Option<FrameGenerationCallback>,
    frame_generation_callback_user: *mut c_void,
    frame_generation_enabled: bool,
    allow_async_workloads: bool,
    hudless_color: Resource,
    flags: u32,
    only_present_generated: bool,
    generation_rect: Rect,
    frame_id: u64,
}

#[repr(C)]
struct PrepareV2 {
    header: Header,
    frame_id: u64,
    flags: u32,
    command_list: *mut c_void,
    render_size: Dims,
    jitter_offset: Floats,
    motion_vector_scale: Floats,
    frame_time_delta: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_angle_vertical: f32,
    view_space_to_meters_factor: f32,
    depth: Resource,
    motion_vectors: Resource,
    camera_position: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_forward: [f32; 3],
}

type Context = *mut c_void;
type Create = unsafe extern "C" fn(context: *mut Context, desc: *mut Header, memory: *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(context: *mut Context, memory: *const c_void) -> u32;
type Configure = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;
type Dispatch = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;

/// A loaded DLL, let go with its owner.
struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference `LoadLibraryExW` took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle, valid on every thread.
unsafe impl Send for Library {}
// SAFETY: as above; nothing is changed through it.
unsafe impl Sync for Library {}

/// The loader's exports, with the two DLLs held for the run.
struct Ffx {
    _framegen: Library,
    _loader: Library,
    create: Create,
    destroy: Destroy,
    configure: Configure,
    dispatch: Dispatch,
}

static FFX: OnceLock<Ffx> = OnceLock::new();
/// The presenter's swap chain is FidelityFX's.
static SWAP_CHAIN: AtomicBool = AtomicBool::new(false);
/// Generation ran at the last present.
static ON: AtomicBool = AtomicBool::new(false);
/// Presents so far (for how often the switch is read).
static PRESENTS: AtomicU32 = AtomicU32::new(0);
/// `LEONIDA_FSR_FRAMEGEN` as last read ([`wanted_now`]).
static WANTED: AtomicBool = AtomicBool::new(true);
// Since the last line of counts: presents with generation on and off, prepare dispatches that failed, and presents
// given the colour without the interface.
static PRESENTS_ON: AtomicU64 = AtomicU64::new(0);
static PRESENTS_OFF: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static HUDLESS_GIVEN: AtomicU64 = AtomicU64::new(0);

/// What a context was made for: display size, largest render size, back buffer format, flags, and the format of
/// the colour without the interface (unknown: none).
type MadeFor = ([u32; 2], [u32; 2], DXGI_FORMAT, u32, DXGI_FORMAT);

/// What is kept from present to present: the contexts (boxed: their addresses are handed out, the frame generation
/// one to the swap chain's callback), what the frame generation context was made for, and the frame ids.
struct Live {
    swap_chain_context: Box<Context>,
    /// The swap chain (not a reference of ours: the presenter holds it).
    swap_chain: *mut c_void,
    framegen: Option<(Box<Context>, MadeFor)>,
    frame_id: u64,
    /// The frame generation context could not be made for these sizes.
    refused: Option<([u32; 2], [u32; 2])>,
    /// When the last fresh inputs were handed over (for the frame time FidelityFX is told).
    last_fresh: Option<Instant>,
}

// SAFETY: FidelityFX contexts, used under the lock by one thread at a time.
unsafe impl Send for Live {}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

fn live() -> std::sync::MutexGuard<'static, Option<Live>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// `LEONIDA_FSR_FRAMEGEN=1` at the start.
fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("LEONIDA_FSR_FRAMEGEN").is_ok_and(|v| v.trim() == "1"))
}

/// Whether generation is wanted now: the F1 menu unsets `LEONIDA_FSR_FRAMEGEN` to turn it off while running. Read
/// at the first present and every eighth after it.
fn wanted_now() -> bool {
    let n = PRESENTS.fetch_add(1, Relaxed);
    if n.is_multiple_of(8) {
        WANTED.store(std::env::var("LEONIDA_FSR_FRAMEGEN").is_ok_and(|v| v.trim() == "1"), Relaxed);
    }
    WANTED.load(Relaxed)
}

/// `LEONIDA_FIDELITYFX_DIR`, or a `fidelityfx` folder beside our exe.
fn dir() -> PathBuf {
    match std::env::var_os("LEONIDA_FIDELITYFX_DIR").filter(|v| !v.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|d| d.join("fidelityfx")))
            .unwrap_or_else(|| PathBuf::from("fidelityfx")),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Whether the file at `path` carries a valid Authenticode signature (Windows' own check, no network).
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 { Ok(()) } else { Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32)) }
}

/// Loads AMD's DLLs from `dir`, signatures checked first.
fn load(dir: &Path) -> Result<Ffx, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let open = |name: &str| -> Result<Library, String> {
        let path = dir.join(name);
        if !path.is_file() {
            return Err(format!("{} is missing", path.display()));
        }
        verify_signature(&path)?;
        let file = wide(&path);
        // Its own folder and System32 only, never the current folder.
        // SAFETY: a NUL-terminated full path.
        let module = unsafe {
            LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
        };
        if module.is_null() {
            return Err(format!("{name} did not load ({})", std::io::Error::last_os_error()));
        }
        Ok(Library(module))
    };
    // The effect first, by its full path: the loader then finds it loaded.
    let framegen = open(FRAMEGEN)?;
    let loader = open(LOADER)?;
    let module = loader.0;
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{LOADER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Ffx {
        create: get!(c"ffxCreateContext", Create),
        destroy: get!(c"ffxDestroyContext", Destroy),
        configure: get!(c"ffxConfigure", Configure),
        dispatch: get!(c"ffxDispatch", Dispatch),
        _loader: loader,
        _framegen: framegen,
    })
}

/// Whether the presents go through FidelityFX's swap chain (upscales then hand their inputs over, and the F1 menu's
/// switch applies at once).
pub(crate) fn live_swap_chain() -> bool {
    SWAP_CHAIN.load(Acquire)
}

/// Frames shown for each one rendered while generation runs (2), else `None`.
pub(crate) fn shown_per_frame() -> Option<u32> {
    (SWAP_CHAIN.load(Relaxed) && ON.load(Relaxed)).then_some(2)
}

/// The presenter's swap chain made by FidelityFX for `hwnd` on `queue` (its frame interpolation swap chain), or
/// `None` to make it as before: not asked for, Streamline's swap chain has the presents, or something failed (then
/// logged).
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if !asked() {
        return None;
    }
    if crate::fg::active() {
        tracing::info!("FSR 3 frame generation stays off: DLSS Frame Generation has the presents");
        return None;
    }
    let ffx = match FFX.get() {
        Some(ffx) => ffx,
        None => {
            let folder = dir();
            match load(&folder) {
                Ok(ffx) => {
                    tracing::info!(folder = %folder.display(), "FSR 3 frame generation: AMD's FidelityFX DLLs loaded (signatures valid)");
                    FFX.get_or_init(|| ffx)
                }
                Err(why) => {
                    tracing::warn!(folder = %folder.display(), "FSR 3 frame generation: {why}; it stays off (LEONIDA_FIDELITYFX_DIR)");
                    return None;
                }
            }
        }
    };
    let mut made: *mut c_void = std::ptr::null_mut();
    let mut version = Version { header: Header::new(CREATE_SWAPCHAIN_VERSION_DX12), version: SWAPCHAIN_VERSION };
    let mut create = CreateSwapChainForHwnd {
        header: Header::new(CREATE_SWAPCHAIN_FOR_HWND_DX12),
        swap_chain: &mut made,
        hwnd,
        desc,
        fullscreen: std::ptr::null(),
        factory: factory.as_raw(),
        queue: queue.as_raw(),
    };
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions that live through the call.
    let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || made.is_null() {
        tracing::warn!(code, "FSR 3 frame generation: FidelityFX did not make the swap chain; made as before, generation off");
        return None;
    }
    // SAFETY: the swap chain FidelityFX made, with the reference it gave us.
    let swap_chain = unsafe { IDXGISwapChain4::from_raw(made) };
    let swap_chain = match swap_chain.cast::<IDXGISwapChain3>() {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "FSR 3 frame generation: the swap chain has no IDXGISwapChain3");
            return None;
        }
    };
    *live() = Some(Live {
        swap_chain_context: context,
        swap_chain: swap_chain.as_raw(),
        framegen: None,
        frame_id: 0,
        refused: None,
        last_fresh: None,
    });
    SWAP_CHAIN.store(true, Release);
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        "FSR 3 frame generation: the swap chain is FidelityFX's frame interpolation swap chain"
    );
    Some(swap_chain)
}

/// The swap chain's buffers are about to be made again (everything sent has run): the frame generation context
/// goes, and is made again for the new size at the next present with an upscale.
pub(crate) fn resizing() {
    let Some(ffx) = FFX.get() else { return };
    let mut live = live();
    if let Some(live) = live.as_mut()
        && retire(ffx, live)
    {
        tracing::info!("FSR 3 frame generation: its context goes with the swap chain's buffers");
    }
}

/// The frame generation context goes: the swap chain is told to stop calling it and its presents in flight are
/// waited for first. Whether there was one.
fn retire(ffx: &Ffx, live: &mut Live) -> bool {
    let Some((mut context, _)) = live.framegen.take() else { return false };
    live.frame_id += 1;
    let mut off = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: live.swap_chain,
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: None,
        frame_generation_callback_user: std::ptr::null_mut(),
        frame_generation_enabled: false,
        allow_async_workloads: false,
        hudless_color: Resource::NONE,
        flags: 0,
        only_present_generated: false,
        generation_rect: Rect::default(),
        frame_id: live.frame_id,
    };
    let mut wait = Header::new(DISPATCH_WAIT_FOR_PRESENTS_DX12);
    // SAFETY: our contexts and filled descriptions; nothing of ours uses the frame generation context after this.
    unsafe {
        (ffx.configure)(&mut *context, (&raw mut off).cast());
        (ffx.dispatch)(&mut *live.swap_chain_context, &raw mut wait);
        (ffx.destroy)(&mut *context, std::ptr::null());
    }
    live.refused = None;
    ON.store(false, Relaxed);
    true
}

/// The swap chain's call to generate a frame: the dispatch goes to the frame generation context it was configured
/// with.
unsafe extern "C" fn generate(params: *mut Header, user: *mut c_void) -> u32 {
    let Some(ffx) = FFX.get() else { return 1 };
    // SAFETY: `user` is the boxed frame generation context the configuration named; `params` the swap chain's
    // dispatch description.
    unsafe { (ffx.dispatch)(user.cast(), params) }
}

/// Into `list` (the presenter's last list before `Present`, on the swap chain's queue): with a fresh upscale, the
/// frame's prepare dispatch from its depth and motion vectors, then the frame's configuration (generation on or
/// off) for the back buffer of `size` and `format`. `hudless` is the colour without the interface and its state
/// (Series S's base plane), if there is one. `keep` holds a texture until `list` has run.
pub(crate) fn before_present(
    device: &ID3D12Device,
    swap_chain: &IDXGISwapChain3,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    format: DXGI_FORMAT,
    hudless: Option<(&ID3D12Resource, u32)>,
    keep: &dyn Fn(&ID3D12Resource),
) {
    if !SWAP_CHAIN.load(Acquire) {
        return;
    }
    let Some(ffx) = FFX.get() else { return };
    let wanted = wanted_now();
    // Of the back buffer's size only (FidelityFX compares the two pixel by pixel).
    let hudless = hudless.filter(|(t, _)| {
        // SAFETY: a live texture.
        let desc = unsafe { t.GetDesc() };
        let same = [desc.Width as u32, desc.Height] == size;
        if !same {
            once!(info, hudless = ?[desc.Width as u32, desc.Height], back_buffer = ?size, "FSR 3 frame generation: the colour without the interface is not the back buffer's size; the interface moves with the scene");
        }
        same
    });
    let hudless_format = hudless.map_or(DXGI_FORMAT_UNKNOWN, |(t, _)| {
        // SAFETY: a live texture.
        unsafe { t.GetDesc() }.Format
    });
    // Taken at every present, even with generation off: left waiting, the first present after it is turned on
    // again would generate from old inputs.
    let fresh = crate::fg::inputs_for_present().filter(|i| i.fresh && wanted);
    let mut guard = live();
    let Some(live) = guard.as_mut() else { return };
    if let Some(inputs) = &fresh {
        let render = inputs.render;
        let flags = create_flags(inputs.near > inputs.far, format);
        // A context made for other sizes or formats goes first (a frame without its colour without the
        // interface keeps the context as it is).
        let stale = live.framegen.as_ref().is_some_and(|(_, (s, r, f, fl, h))| {
            *s != size || r[0] < render[0] || r[1] < render[1] || *f != format || *fl != flags || (hudless_format != DXGI_FORMAT_UNKNOWN && *h != hudless_format)
        });
        if stale {
            // Everything sent so far is waited for: what was recorded with the old context has run.
            crate::host::settle_now(crate::host::WHY_SYNC);
            retire(ffx, live);
            tracing::info!(display = ?size, max_render = ?render, "FSR 3 frame generation: its context is made again for other sizes");
        }
        if live.framegen.is_none() && live.refused != Some((size, render)) {
            match create_context(ffx, device, size, render, format, flags, hudless_format) {
                Some(context) => {
                    tracing::info!(
                        display = ?size,
                        max_render = ?render,
                        format = format.0,
                        hudless_format = hudless_format.0,
                        flags = format_args!("{flags:#x}"),
                        "FSR 3 frame generation: its context was made"
                    );
                    live.framegen = Some((context, (size, render, format, flags, hudless_format)));
                    live.refused = None;
                }
                None => live.refused = Some((size, render)),
            }
        }
    }
    let Some((context, _)) = live.framegen.as_mut() else {
        PRESENTS_OFF.fetch_add(1, Relaxed);
        return;
    };
    live.frame_id += 1;
    let frame_id = live.frame_id;
    let debug = debug_flags();
    let mut prepared = false;
    if let Some(inputs) = &fresh {
        let now = Instant::now();
        let frame_ms = live.last_fresh.map_or(16.7, |t| (now - t).as_secs_f32() * 1000.0).clamp(1.0, 1000.0);
        live.last_fresh = Some(now);
        keep(&inputs.depth.0);
        keep(&inputs.motion.0);
        let mut prepare = PrepareV2 {
            header: Header::new(DISPATCH_PREPARE_V2),
            frame_id,
            flags: debug,
            command_list: list.as_raw(),
            render_size: inputs.render.into(),
            jitter_offset: Floats { x: inputs.jitter[0], y: inputs.jitter[1] },
            motion_vector_scale: Floats { x: inputs.mv_pixels[0], y: inputs.mv_pixels[1] },
            frame_time_delta: frame_ms,
            reset: inputs.reset,
            // As the title gives them to its upscaler (FidelityFX's terms: near and far swapped with inverted depth).
            camera_near: inputs.near,
            camera_far: inputs.far,
            camera_fov_angle_vertical: FOV_Y_DEGREES.to_radians(),
            view_space_to_meters_factor: 1.0,
            depth: Resource::texture(&inputs.depth.0, inputs.depth.1),
            motion_vectors: Resource::texture(&inputs.motion.0, inputs.motion.1),
            camera_position: [0.0; 3],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_forward: [0.0, 0.0, 1.0],
        };
        // SAFETY: our context and a filled description of live textures in the states they are in when `list` runs.
        let code = unsafe { (ffx.dispatch)(&mut **context, (&raw mut prepare).cast()) };
        if code == OK {
            prepared = true;
            once!(
                info,
                render = ?inputs.render,
                back_buffer = ?size,
                depth_state = format_args!("{:#x}", inputs.depth.1),
                motion_state = format_args!("{:#x}", inputs.motion.1),
                near = inputs.near,
                far = inputs.far,
                jitter = ?inputs.jitter,
                mv_scale = ?inputs.mv_pixels,
                frame_ms,
                "FSR 3 frame generation: first frame prepared from depth and motion vectors"
            );
        } else {
            FAILED.fetch_add(1, Relaxed);
            once!(warn, code, "FSR 3 frame generation: the prepare dispatch failed");
        }
    }
    let on = prepared && wanted;
    if let Some((texture, _)) = hudless.filter(|_| on) {
        keep(texture);
    }
    let mut configure = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: swap_chain.as_raw(),
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: Some(generate),
        frame_generation_callback_user: (&raw mut **context).cast(),
        frame_generation_enabled: on,
        allow_async_workloads: false,
        hudless_color: match hudless {
            Some((texture, state)) if on => Resource::texture(texture, state),
            _ => Resource::NONE,
        },
        flags: debug,
        only_present_generated: false,
        generation_rect: Rect { left: 0, top: 0, width: size[0] as i32, height: size[1] as i32 },
        frame_id,
    };
    // SAFETY: our context and a filled description.
    let code = unsafe { (ffx.configure)(&mut **context, (&raw mut configure).cast()) };
    if code != OK {
        once!(warn, code, "FSR 3 frame generation: the configuration failed");
    }
    let on = on && code == OK;
    if ON.swap(on, Relaxed) != on {
        tracing::info!(on, frame_id, "FSR 3 frame generation switched");
    }
    if on {
        PRESENTS_ON.fetch_add(1, Relaxed);
        if hudless.is_some() {
            HUDLESS_GIVEN.fetch_add(1, Relaxed);
            once!(info, "FSR 3 frame generation: first frame with the colour without the interface");
        }
    } else {
        PRESENTS_OFF.fetch_add(1, Relaxed);
    }
    let presents = PRESENTS.load(Relaxed);
    if presents.is_multiple_of(600) {
        tracing::info!(
            on = PRESENTS_ON.swap(0, Relaxed),
            off = PRESENTS_OFF.swap(0, Relaxed),
            failed = FAILED.swap(0, Relaxed),
            hudless = HUDLESS_GIVEN.swap(0, Relaxed),
            "FSR 3 frame generation: presents with it on and off, failed prepares and presents given the colour without the interface, since the last line"
        );
    }
}

fn create_context(
    ffx: &Ffx,
    device: &ID3D12Device,
    size: [u32; 2],
    render: [u32; 2],
    format: DXGI_FORMAT,
    flags: u32,
    hudless_format: DXGI_FORMAT,
) -> Option<Box<Context>> {
    let mut backend = CreateBackend { header: Header::new(CREATE_BACKEND_DX12), device: device.as_raw() };
    // The colour without the interface in a format of its own (else the back buffer's is assumed).
    let own_hudless = hudless_format != DXGI_FORMAT_UNKNOWN && hudless_format != format;
    let mut hudless = Version { header: Header::new(CREATE_FRAMEGENERATION_HUDLESS), version: surface_format(hudless_format) };
    hudless.header.next = (&raw mut backend).cast();
    let after_version: *mut Header = if own_hudless { (&raw mut hudless).cast() } else { (&raw mut backend).cast() };
    let mut version = Version { header: Header::new(CREATE_FRAMEGENERATION_VERSION), version: FRAMEGENERATION_VERSION };
    version.header.next = after_version;
    let mut create = CreateFrameGeneration {
        header: Header::new(CREATE_FRAMEGENERATION),
        flags,
        display_size: size.into(),
        max_render_size: render.into(),
        back_buffer_format: surface_format(format),
    };
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions that live through the call.
    let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || context.is_null() {
        tracing::warn!(code, display = ?size, max_render = ?render, format = format.0, "FSR 3 frame generation: its context was not made; presents stay plain");
        return None;
    }
    Some(context)
}

/// The context's flags: inverted depth (the upscale's near beyond its far, as [`crate::fg`] reads it), and high
/// dynamic range for a float back buffer only (what is presented is after the title's tone mapping).
fn create_flags(depth_inverted: bool, format: DXGI_FORMAT) -> u32 {
    let mut flags = 0;
    if depth_inverted {
        flags |= FG_DEPTH_INVERTED;
    }
    if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= FG_HIGH_DYNAMIC_RANGE;
    }
    flags
}

/// `LEONIDA_FSR_FRAMEGEN_DEBUG=1`: tear and pacing lines drawn.
fn debug_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        if std::env::var("LEONIDA_FSR_FRAMEGEN_DEBUG").is_ok_and(|v| v.trim() == "1") {
            FG_DRAW_DEBUG_TEAR_LINES | FG_DRAW_DEBUG_PACING_LINES
        } else {
            0
        }
    })
}

/// A D3D12 state as FidelityFX names it.
fn ffx_state(state: u32) -> u32 {
    let s = D3D12_RESOURCE_STATES(state as i32);
    if s == D3D12_RESOURCE_STATE_COMMON {
        return STATE_COMMON;
    }
    let pairs = [
        (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, STATE_UNORDERED_ACCESS),
        (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, STATE_COMPUTE_READ),
        (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, STATE_PIXEL_READ),
        (D3D12_RESOURCE_STATE_COPY_SOURCE, STATE_COPY_SRC),
        (D3D12_RESOURCE_STATE_COPY_DEST, STATE_COPY_DEST),
        (D3D12_RESOURCE_STATE_RENDER_TARGET, STATE_RENDER_TARGET),
        (D3D12_RESOURCE_STATE_DEPTH_WRITE, STATE_DEPTH_ATTACHMENT),
        (D3D12_RESOURCE_STATE_DEPTH_READ, STATE_DEPTH_ATTACHMENT),
    ];
    let out = pairs.iter().filter(|(d3d, _)| s.contains(*d3d)).fold(0, |out, (_, ffx)| out | ffx);
    if out == 0 { STATE_COMMON } else { out }
}

/// `ffxApiGetSurfaceFormatDX12`.
fn surface_format(format: DXGI_FORMAT) -> u32 {
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        DXGI_FORMAT_R32G32B32A32_UINT => 2,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R32G32_FLOAT => 6,
        DXGI_FORMAT_R8_UINT | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT => 7,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        DXGI_FORMAT_R11G11B10_FLOAT => 16,
        DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        DXGI_FORMAT_R16G16_FLOAT => 18,
        DXGI_FORMAT_R16G16_UINT => 19,
        DXGI_FORMAT_R16_FLOAT => 21,
        DXGI_FORMAT_R16_UINT => 22,
        DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_D16_UNORM => 23,
        DXGI_FORMAT_R16_SNORM => 24,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => 25,
        DXGI_FORMAT_R8G8_UNORM => 26,
        DXGI_FORMAT_R8G8_UINT => 27,
        DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => 28,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        DXGI_FORMAT_R32G32_TYPELESS => 31,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        DXGI_FORMAT_R16G16_TYPELESS => 33,
        DXGI_FORMAT_R16_TYPELESS => 34,
        DXGI_FORMAT_R8_TYPELESS => 35,
        DXGI_FORMAT_R8G8_TYPELESS => 36,
        DXGI_FORMAT_R32_TYPELESS => 37,
        DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_headers() {
        // x64 sizes and offsets of the C structures (FidelityFX SDK 2.x headers).
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<ResourceDescription>(), 32);
        assert_eq!(size_of::<Resource>(), 48);
        assert_eq!(size_of::<CreateFrameGeneration>(), 40);
        assert_eq!(size_of::<CreateSwapChainForHwnd>(), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, hudless_color), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, generation_rect), 120);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, frame_id), 136);
        assert_eq!(size_of::<ConfigureFrameGeneration>(), 144);
        assert_eq!(std::mem::offset_of!(PrepareV2, command_list), 32);
        assert_eq!(std::mem::offset_of!(PrepareV2, frame_time_delta), 64);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_near), 72);
        assert_eq!(std::mem::offset_of!(PrepareV2, depth), 88);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_position), 184);
        assert_eq!(size_of::<PrepareV2>(), 232);
    }

    #[test]
    fn states_and_formats() {
        assert_eq!(ffx_state(0), STATE_COMMON);
        assert_eq!(ffx_state(0x8), STATE_UNORDERED_ACCESS);
        assert_eq!(ffx_state(0xC0), STATE_COMPUTE_READ | STATE_PIXEL_READ);
        assert_eq!(ffx_state(0x20), STATE_DEPTH_ATTACHMENT);
        assert_eq!(ffx_state(0x10), STATE_DEPTH_ATTACHMENT);
        assert_eq!(surface_format(DXGI_FORMAT_R8G8B8A8_UNORM), 10);
        assert_eq!(surface_format(DXGI_FORMAT_R10G10B10A2_UNORM), 17);
        assert_eq!(surface_format(DXGI_FORMAT_R32_TYPELESS), 37);
    }

    #[test]
    fn flags_from_depth_and_back_buffer() {
        assert_eq!(create_flags(false, DXGI_FORMAT_R8G8B8A8_UNORM), 0);
        assert_eq!(create_flags(true, DXGI_FORMAT_R10G10B10A2_UNORM), FG_DEPTH_INVERTED);
        assert_eq!(create_flags(true, DXGI_FORMAT_R16G16B16A16_FLOAT), FG_DEPTH_INVERTED | FG_HIGH_DYNAMIC_RANGE);
    }

    /// Exercises the signed native FSR swap chain without a title or frame-generation inputs.
    #[test]
    #[ignore = "requires an AMD GPU and signed AMD DLLs in LEONIDA_FIDELITYFX_DIR"]
    fn signed_fsr_swap_chain_presents_on_amd() {
        const CHILD: &str = "LEONIDA_TEST_FSR_SWAP_CHAIN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "--nocapture", "fsr::tests::signed_fsr_swap_chain_presents_on_amd"])
                .env(CHILD, "1")
                .env("LEONIDA_FSR_FRAMEGEN", "1")
                .env_remove("LEONIDA_FRAME_GEN")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{stderr}");
            print!("{stdout}");
            return;
        }

        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::UI::WindowsAndMessaging::*;
        use windows::core::w;

        assert!(std::env::var_os("LEONIDA_FIDELITYFX_DIR").is_some_and(|folder| !folder.is_empty()));
        assert!(!live_swap_chain());
        let want = std::env::var("LEONIDA_TEST_FSR_ADAPTER").unwrap_or_else(|_| "AMD Radeon RX 6800".into());
        // SAFETY: uses a device on the matched adapter and a hidden test window owned by this thread.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let adapter = (0..)
                .map_while(|i| factory.EnumAdapters1(i).ok())
                .find(|adapter| {
                    let Ok(desc) = adapter.GetDesc1() else { return false };
                    let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                    desc.VendorId == 0x1002 && String::from_utf16_lossy(&desc.Description[..len]).eq_ignore_ascii_case(&want)
                })
                .unwrap_or_else(|| panic!("no AMD DXGI adapter named {want:?}"));
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            }).unwrap();
            let hwnd = CreateWindowExW(
                WS_EX_NOACTIVATE, w!("STATIC"), w!("FSR swap chain test"), WS_OVERLAPPEDWINDOW,
                0, 0, 640, 360, None, None, None, None,
            ).unwrap();
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 640,
                Height: 360,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let chain = swap_chain(&factory, &queue, hwnd, &desc);
            assert!(FFX.get().is_some(), "the production loader rejected the DLLs in {}", dir().display());
            let chain = chain.expect("FidelityFX did not create a swap chain");
            assert!(live_swap_chain());
            for _ in 0..2 {
                let back: ID3D12Resource = chain.GetBuffer(chain.GetCurrentBackBufferIndex()).unwrap();
                let resource = back.GetDesc();
                assert_eq!((resource.Width, resource.Height, resource.Format), (640, 360, desc.Format));
                drop(back);
                let status = chain.Present(0, DXGI_PRESENT(0));
                status.ok().expect("Present on the FidelityFX swap chain");
                println!("{want}: Present returned {status:?}");
            }
            assert!(!IsWindowVisible(hwnd).as_bool());
            drop(chain);
            DestroyWindow(hwnd).unwrap();
        }
    }
}
