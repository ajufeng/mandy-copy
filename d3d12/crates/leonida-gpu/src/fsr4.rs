//! AMD FSR 4 in place of the title's FidelityFX upscale (`LEONIDA_UPSCALE=fsr4`), through AMD's signed PC
//! `amd_fidelityfx_upscaler_dx12.dll` (FidelityFX SDK v2.4.0) on AMD cards. After Darner (TrustNo1/Darner,
//! GPL-3.0-or-later) commit 5345be7 by ggwp, itself adapted from Marvisak/VIctory PR #2751
//! (`crates/darner-hle/src/modules/fidelityfx/pc.rs`), fitted to this tree's upscale (`crate::list::upscale_now`,
//! as [`crate::dlss`]) instead of serving the title's own FidelityFX contexts.
//!
//! The title's upscale asks for what FSR 4 takes (colour, depth, motion vectors, exposure, jitter), through the
//! same public API (`ffx_upscale.h`): its numbers are handed over as it gives them. The context is ours, made on the
//! host device for the colour texture's size and the output's, with the flags the title made its own context with
//! (`crate::list::upscale_create_flags`); the title's own context (made by `leonida_hle`'s `ffx.rs` at the sizes
//! its upscaler ships) still answers its queries. AMD's DLL offers its providers for the card: the newest FSR 4.x
//! is taken (FP8 on RDNA 4, INT8 on RDNA 2, 3 and 3.5), else the newest FSR 3.1.x ([`pick_provider`]).
//!
//! - Off unless `LEONIDA_UPSCALE=fsr4`, and never on an adapter that is not AMD's (vendor 0x1002): the DLL is not
//!   even loaded there ([`vendor_allowed`]).
//! - `LEONIDA_FIDELITYFX_DIR`: the folder of the DLL (as `crate::fsr`'s; default a `fidelityfx` folder beside our
//!   exe; `scripts/get-amd-fidelityfx.ps1 -Upscaler` fetches it). Its Authenticode signature is checked first.
//!
//! `LEONIDA_FSR4_FLAGS=<hex>`: the FSR 4 context's creation flags instead of the title's (`ffx_upscale.h`'s
//! `FfxApiCreateContextUpscaleFlags`, such as 0x68), for A/B runs; unset, the title's own.
//!
//! Anything missing (an AMD card, the DLL, its signature, a provider, the context) leaves the upscale a stretch
//! with one line in the log, and is not tried again; a refused dispatch leaves that one upscale a stretch.

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::fsr::{
    CREATE_BACKEND_DX12, Context, Create, CreateBackend, Destroy, Dims, Dispatch, Floats, Header, Library, OK, Resource,
};

/// AMD's upscaler, which exports the whole FidelityFX API itself.
pub(crate) const UPSCALER: &str = "amd_fidelityfx_upscaler_dx12.dll";

/// AMD's PCI vendor ID.
const AMD: u32 = 0x1002;

// Structure types (ffx_api.h, ffx_upscale.h of the FidelityFX SDK v2.4.0).
const QUERY_GET_VERSIONS: u64 = 4;
const OVERRIDE_VERSION: u64 = 5;
const QUERY_GET_PROVIDER_VERSION: u64 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;

// `FfxApiCreateContextUpscaleFlags`.
const HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
const DEPTH_INVERTED: u32 = 1 << 3;
const AUTO_EXPOSURE: u32 = 1 << 5;
const DYNAMIC_RESOLUTION: u32 = 1 << 6;
/// The flags that say what the inputs are (bits 0 to 6, and 8: non-linear colour); the two debug ones (7, 9) are
/// left out of the title's.
const INPUT_FLAGS: u32 = 0x17f;

/// D3D12 states the inputs and the output are put in (`crate::list::upscale_now`).
const SHADER_READ: u32 = 0x40;
const UNORDERED: u32 = 0x8;

#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: Dims,
    max_upscale: Dims,
    message: *const c_void,
}

#[repr(C)]
struct GetVersions {
    header: Header,
    create_type: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[repr(C)]
struct OverrideVersion {
    header: Header,
    id: u64,
}

#[repr(C)]
struct ProviderVersion {
    header: Header,
    id: u64,
    name: *const c_char,
}

#[repr(C)]
struct DispatchUpscale {
    header: Header,
    list: *mut c_void,
    colour: Resource,
    depth: Resource,
    motion: Resource,
    exposure: Resource,
    reactive: Resource,
    composition: Resource,
    output: Resource,
    jitter: Floats,
    motion_scale: Floats,
    render: Dims,
    upscale: Dims,
    enable_sharpening: bool,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov: f32,
    view_to_meters: f32,
    flags: u32,
}

type Query = unsafe extern "C" fn(context: *mut Context, desc: *mut Header) -> u32;

/// What the title gives an upscale, as the host's resources.
pub(crate) struct Inputs<'a> {
    pub colour: &'a ID3D12Resource,
    pub depth: Option<&'a ID3D12Resource>,
    pub motion: Option<&'a ID3D12Resource>,
    pub exposure: Option<&'a ID3D12Resource>,
    pub output: &'a ID3D12Resource,
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub render: [u32; 2],
    pub reset: bool,
    pub pre_exposure: f32,
    pub near: f32,
    pub far: f32,
    pub frame_ms: f32,
    pub fov: f32,
}

/// The DLL's exports, with the DLL held for the run.
struct Api {
    _library: Library,
    create: Create,
    destroy: Destroy,
    query: Query,
    dispatch: Dispatch,
}

/// A context and what it was made for: colour texture width and height, output width and height, flags.
struct Made {
    context: Box<Context>,
    key: [u32; 5],
}

struct Fsr4 {
    api: Api,
    /// The provider asked for at each creation (`None`: the DLL's default).
    provider: Option<(u64, String)>,
    made: Option<Made>,
    /// Contexts of sizes no longer asked for, with the upscales still to record before they are let go: lists
    /// recorded with them may still be on the card, and AMD's destroy does not wait for them.
    retired: Vec<(Box<Context>, u32)>,
    /// A context was refused: every upscale stays a stretch.
    refused: bool,
}

/// Upscales recorded after a context was replaced before it is destroyed (more than the frames in flight).
const RETIRE_AFTER: u32 = 16;

// SAFETY: the DLL's contexts and exports, used under the mutex only.
unsafe impl Send for Fsr4 {}

/// `None` until tried; `Some(None)`: unavailable, never tried again (the stretch stays).
static FSR4: Mutex<Option<Option<Fsr4>>> = Mutex::new(None);

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Whether the PC upscaler may be loaded for an adapter of vendor `vendor`: AMD's only. Unknown is no.
pub(crate) fn vendor_allowed(vendor: Option<u32>) -> bool {
    vendor == Some(AMD)
}

/// An AMD RDNA 2, 3, 3.5 or 4 card by its adapter name ("AMD Radeon RX 9070 XT", "Radeon RX 6600 XT",
/// "AMD Radeon 8060S", "AMD Radeon 890M"), on which AMD's DLL is expected to offer FSR 4 (INT8 on RDNA 2 to 3.5,
/// FP8 on RDNA 4). Only for the log: the provider is the DLL's choice ([`pick_provider`]). After Darner's
/// `amd_fsr4_card` (`apps/darner/src/play.rs`).
pub(crate) fn fsr4_card(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !(lower.contains("radeon") || lower.starts_with("amd ")) {
        return false;
    }
    let clean: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { ' ' }).collect();
    let words: Vec<&str> = clean.split_whitespace().collect();
    // RX 6xxx (RDNA 2), 7xxx (RDNA 3), 9xxx (RDNA 4).
    let rx = words.windows(2).any(|pair| {
        pair[0] == "RX"
            && pair[1].len() == 4
            && pair[1].bytes().all(|b| b.is_ascii_digit())
            && matches!(pair[1].as_bytes()[0], b'6' | b'7' | b'9')
    });
    // Radeon 80x0S (RDNA 3.5, Strix Halo) and 6x0M, 7x0M, 8x0M (RDNA 2, 3 and 3.5 integrated: 680M, 780M, 890M).
    rx || words.iter().any(|w| {
        let b = w.as_bytes();
        (b.len() == 5 && b[0] == b'8' && b[1] == b'0' && b[2].is_ascii_digit() && b[3].is_ascii_digit() && b[4] == b'S')
            || (b.len() == 4 && matches!(b[0], b'6' | b'7' | b'8') && b[1].is_ascii_digit() && b[2].is_ascii_digit() && b[3] == b'M')
    })
}

/// The newest FSR 4.x provider offered (4.1.2 INT8 on RDNA 2 to 3.5, FP8 on RDNA 4), else the newest FSR 3.1.x,
/// else the first offered; `None` when none is.
pub(crate) fn pick_provider(offered: &[(u64, String)]) -> Option<(u64, &str)> {
    let parse = |s: &str| -> Option<(u32, u32, u32)> {
        let mut p = s.trim().split('.').map(|n| n.parse::<u32>().ok());
        Some((p.next()??, p.next()??, p.next().flatten().unwrap_or(0)))
    };
    let best = |want: fn((u32, u32, u32)) -> bool| {
        offered
            .iter()
            .filter_map(|(id, name)| parse(name).filter(|&v| want(v)).map(|v| (v, *id, name.as_str())))
            .max_by_key(|(v, _, _)| *v)
            .map(|(_, id, name)| (id, name))
    };
    best(|(major, _, _)| major >= 4)
        .or_else(|| best(|(major, minor, _)| major == 3 && minor >= 1))
        .or_else(|| offered.first().map(|(id, name)| (*id, name.as_str())))
}

/// The context's flags: `LEONIDA_FSR4_FLAGS` if set, else the title's own (what says what the inputs are), else
/// high dynamic range by a float colour and inverted depth by near beyond far. Always dynamic resolution (the
/// render size moves inside the colour texture) and, without an exposure texture, automatic exposure.
pub(crate) fn create_flags(asked: Option<u32>, title: Option<u32>, float_colour: bool, inverted: bool, exposure: bool) -> u32 {
    let mut flags = match (asked, title) {
        (Some(asked), _) => return asked,
        (None, Some(title)) => title & INPUT_FLAGS,
        (None, None) => {
            (if float_colour { HIGH_DYNAMIC_RANGE } else { 0 }) | if inverted { DEPTH_INVERTED } else { 0 }
        }
    };
    flags |= DYNAMIC_RESOLUTION;
    if !exposure {
        flags |= AUTO_EXPOSURE;
    }
    flags
}

/// `LEONIDA_FSR4_FLAGS`, as hexadecimal (with or without 0x) or decimal.
fn asked_flags() -> Option<u32> {
    let v = std::env::var("LEONIDA_FSR4_FLAGS").ok()?;
    let v = v.trim();
    match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    }
}

/// Loads the signed upscaler from `dir` and finds its exports.
fn load(dir: &Path) -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let path = dir.join(UPSCALER);
    if !path.is_file() {
        return Err(format!("{} is missing (scripts\\get-amd-fidelityfx.ps1 -Upscaler fetches it)", path.display()));
    }
    crate::fsr::verify_signature(&path)?;
    let file = crate::fsr::wide(&path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path of a signed DLL.
    let module = unsafe {
        LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
    };
    if module.is_null() {
        return Err(format!("{UPSCALER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{UPSCALER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Api {
        create: get!(c"ffxCreateContext", Create),
        destroy: get!(c"ffxDestroyContext", Destroy),
        query: get!(c"ffxQuery", Query),
        dispatch: get!(c"ffxDispatch", Dispatch),
        _library: library,
    })
}

/// The providers the DLL offers for `device`: (id, version name).
fn offered(api: &Api, device: &ID3D12Device) -> Vec<(u64, String)> {
    let mut count = 0u64;
    let mut versions = GetVersions {
        header: Header::new(QUERY_GET_VERSIONS),
        create_type: CREATE_UPSCALE,
        device: device.as_raw(),
        count: &mut count,
        ids: std::ptr::null_mut(),
        names: std::ptr::null_mut(),
    };
    // SAFETY: a null context enumerates the providers for the device.
    if unsafe { (api.query)(std::ptr::null_mut(), &mut versions.header) } != OK || count == 0 {
        return Vec::new();
    }
    let n = count.min(64) as usize;
    let mut ids = vec![0u64; n];
    let mut names = vec![std::ptr::null::<c_char>(); n];
    count = n as u64;
    versions.ids = ids.as_mut_ptr();
    versions.names = names.as_mut_ptr();
    // SAFETY: arrays of the capacity `count` says.
    if unsafe { (api.query)(std::ptr::null_mut(), &mut versions.header) } != OK {
        return Vec::new();
    }
    (0..(count as usize).min(n))
        .map(|i| {
            let name = if names[i].is_null() {
                String::new()
            } else {
                // SAFETY: the SDK returns static NUL-terminated names.
                unsafe { CStr::from_ptr(names[i]) }.to_string_lossy().into_owned()
            };
            (ids[i], name)
        })
        .collect()
}

/// The adapter's name, for the log.
fn adapter_name(device: &ID3D12Device) -> String {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};
    // SAFETY: plain queries.
    let desc = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
    };
    desc.map(|d| {
        let end = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
        String::from_utf16_lossy(&d.Description[..end])
    })
    .unwrap_or_default()
}

/// `start` on an AMD adapter only: on any other (or an unknown one) it is not called, and nothing is loaded.
fn gated<T>(vendor: Option<u32>, start: impl FnOnce() -> Option<T>) -> Option<T> {
    if !vendor_allowed(vendor) {
        tracing::warn!(
            vendor = format_args!("{:#x}", vendor.unwrap_or(0)),
            "FSR 4: LEONIDA_UPSCALE=fsr4 is for AMD cards only; AMD's upscaler is not loaded and the upscale stays a stretch"
        );
        return None;
    }
    start()
}

fn init(vendor: Option<u32>, device: &ID3D12Device) -> Option<Fsr4> {
    gated(vendor, || init_amd(device))
}

fn init_amd(device: &ID3D12Device) -> Option<Fsr4> {
    let dir = crate::fsr::dir();
    let api = match load(&dir) {
        Ok(api) => api,
        Err(why) => {
            tracing::warn!(folder = %dir.display(), "FSR 4: {why}; the upscale stays a stretch (LEONIDA_FIDELITYFX_DIR)");
            return None;
        }
    };
    let offered = offered(&api, device);
    if offered.is_empty() {
        tracing::warn!("FSR 4: AMD's upscaler offers no provider for this card; the upscale stays a stretch");
        return None;
    }
    let provider = pick_provider(&offered).map(|(id, name)| (id, name.to_owned()));
    let card = adapter_name(device);
    tracing::info!(
        card = %card,
        fsr4_card = fsr4_card(&card),
        offered = ?offered.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>(),
        picked = provider.as_ref().map_or("default", |(_, n)| n.as_str()),
        dll = %dir.join(UPSCALER).display(),
        "FSR 4: AMD's upscaler loaded; the title's upscale is FSR (LEONIDA_UPSCALE=fsr4)"
    );
    Some(Fsr4 { api, provider, made: None, retired: Vec::new(), refused: false })
}

impl Fsr4 {
    /// One more upscale for the retired contexts: those whose count ran out are destroyed.
    fn age_retired(&mut self) {
        let destroy = self.api.destroy;
        self.retired.retain_mut(|(context, left)| {
            *left = left.saturating_sub(1);
            if *left > 0 {
                return true;
            }
            // SAFETY: a context the DLL made, unused for RETIRE_AFTER upscales.
            unsafe { destroy(&mut **context, std::ptr::null()) };
            false
        });
    }

    /// A context for `key`, made on `device` with the picked provider; `None` (logged) if the DLL refuses it.
    fn make(&self, device: &ID3D12Device, key: [u32; 5]) -> Option<Box<Context>> {
        let mut backend = CreateBackend { header: Header::new(CREATE_BACKEND_DX12), device: device.as_raw() };
        let mut version = self.provider.as_ref().map(|(id, _)| OverrideVersion { header: Header::new(OVERRIDE_VERSION), id: *id });
        if let Some(v) = version.as_mut() {
            v.header.next = (&raw mut backend).cast();
        }
        let next: *mut Header = match version.as_mut() {
            Some(v) => (&raw mut *v).cast(),
            None => (&raw mut backend).cast(),
        };
        let mut create = CreateUpscale {
            header: Header { kind: CREATE_UPSCALE, next },
            flags: key[4],
            max_render: [key[0], key[1]].into(),
            max_upscale: [key[2], key[3]].into(),
            message: std::ptr::null(),
        };
        let mut context: Box<Context> = Box::new(std::ptr::null_mut());
        // SAFETY: filled descriptions that live through the call.
        let code = unsafe { (self.api.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
        if code != OK || context.is_null() {
            tracing::warn!(
                code,
                max_render = ?[key[0], key[1]],
                output = ?[key[2], key[3]],
                flags = format_args!("{:#x}", key[4]),
                "FSR 4: AMD's upscaler made no context for these sizes; the upscale stays a stretch"
            );
            return None;
        }
        let mut provider = ProviderVersion { header: Header::new(QUERY_GET_PROVIDER_VERSION), id: 0, name: std::ptr::null() };
        // SAFETY: a live context and a description to fill.
        let named = unsafe { (self.api.query)(&mut *context, &mut provider.header) } == OK && !provider.name.is_null();
        tracing::info!(
            max_render = ?[key[0], key[1]],
            output = ?[key[2], key[3]],
            flags = format_args!("{:#x}", key[4]),
            // SAFETY: the SDK returns a static NUL-terminated name.
            provider = %if named { unsafe { CStr::from_ptr(provider.name) }.to_string_lossy().into_owned() } else { "?".to_owned() },
            "FSR 4: context made"
        );
        Some(context)
    }
}

/// Records AMD's upscale over `inputs` into `list`; false if it could not (the caller stretches instead). The
/// list's descriptor heaps and root state are the DLL's afterwards: the caller replays the title's.
pub(crate) fn record(vendor: Option<u32>, device: &ID3D12Device, list: &ID3D12GraphicsCommandList, inputs: &Inputs<'_>) -> bool {
    let mut guard = FSR4.lock().unwrap_or_else(|e| e.into_inner());
    let fsr = match guard.get_or_insert_with(|| init(vendor, device)) {
        Some(f) => f,
        None => return false,
    };
    if fsr.refused {
        return false;
    }
    fsr.age_retired();
    // SAFETY: live resources.
    let (out, colour) = unsafe { (inputs.output.GetDesc(), inputs.colour.GetDesc()) };
    if crate::host::legal_state(inputs.output, UNORDERED) & UNORDERED == 0 {
        once!(warn, "FSR 4: the upscale's output cannot be written by a compute pass; it stays a stretch");
        return false;
    }
    let (in_w, in_h) = (colour.Width as u32, colour.Height);
    let render = [
        if inputs.render[0] == 0 { in_w } else { inputs.render[0].min(in_w) },
        if inputs.render[1] == 0 { in_h } else { inputs.render[1].min(in_h) },
    ];
    let float_colour = matches!(
        colour.Format,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R11G11B10_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS
    );
    let flags = create_flags(
        asked_flags(),
        crate::list::upscale_create_flags(),
        float_colour,
        inputs.near > inputs.far,
        inputs.exposure.is_some(),
    );
    let key = [in_w, in_h, out.Width as u32, out.Height, flags];
    if fsr.made.as_ref().is_none_or(|m| m.key != key) {
        if let Some(old) = fsr.made.take() {
            fsr.retired.push((old.context, RETIRE_AFTER));
        }
        match fsr.make(device, key) {
            Some(context) => fsr.made = Some(Made { context, key }),
            None => {
                // Never asked again; what was loaded and made stays held (lists may still use a retired context).
                fsr.refused = true;
                return false;
            }
        }
    }
    let Some(made) = fsr.made.as_mut() else { return false };
    let input = |r: Option<&ID3D12Resource>| {
        r.map_or(Resource::NONE, |r| Resource::texture(r, crate::host::legal_state(r, SHADER_READ)))
    };
    let pair = |v: [f32; 2]| Floats { x: v[0], y: v[1] };
    let scale = |s: f32| if s == 0.0 { 1.0 } else { s };
    let fov = if inputs.fov.is_finite() && inputs.fov > 0.0 && inputs.fov < std::f32::consts::PI {
        inputs.fov
    } else {
        60f32.to_radians()
    };
    let mut desc = DispatchUpscale {
        header: Header::new(DISPATCH_UPSCALE),
        list: list.as_raw(),
        colour: Resource::texture(inputs.colour, crate::host::legal_state(inputs.colour, SHADER_READ)),
        depth: input(inputs.depth),
        motion: input(inputs.motion),
        exposure: input(inputs.exposure),
        reactive: Resource::NONE,
        composition: Resource::NONE,
        output: Resource::texture(inputs.output, UNORDERED),
        jitter: pair(inputs.jitter),
        motion_scale: pair([scale(inputs.motion_scale[0]), scale(inputs.motion_scale[1])]),
        render: render.into(),
        upscale: [out.Width as u32, out.Height].into(),
        enable_sharpening: false,
        sharpness: 0.0,
        frame_time_delta: if inputs.frame_ms > 0.0 { inputs.frame_ms } else { 1000.0 / 60.0 },
        pre_exposure: if inputs.pre_exposure > 0.0 { inputs.pre_exposure } else { 1.0 },
        reset: inputs.reset,
        camera_near: inputs.near,
        camera_far: inputs.far,
        camera_fov: fov,
        view_to_meters: 1.0,
        flags: 0,
    };
    // SAFETY: a live context, live resources and an open list.
    let code = unsafe { (fsr.api.dispatch)(&mut *made.context, (&raw mut desc).cast()) };
    if code != OK {
        once!(warn, code, "FSR 4: AMD's upscaler refused an upscale; those stay a stretch");
        return false;
    }
    once!(info, render = ?render, output = ?[out.Width as u32, out.Height], "FSR 4: first upscale recorded");
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_the_headers() {
        // x64 sizes and offsets of the C structures (ffx_api.h, ffx_upscale.h of the SDK v2.4.0).
        assert_eq!(size_of::<CreateUpscale>(), 0x30);
        assert_eq!(size_of::<GetVersions>(), 0x38);
        assert_eq!(size_of::<OverrideVersion>(), 0x18);
        assert_eq!(size_of::<ProviderVersion>(), 0x20);
        assert_eq!(offset_of!(DispatchUpscale, colour), 0x18);
        assert_eq!(offset_of!(DispatchUpscale, output), 0x138);
        assert_eq!(offset_of!(DispatchUpscale, jitter), 0x168);
        assert_eq!(offset_of!(DispatchUpscale, render), 0x178);
        assert_eq!(offset_of!(DispatchUpscale, enable_sharpening), 0x188);
        assert_eq!(offset_of!(DispatchUpscale, reset), 0x198);
        assert_eq!(offset_of!(DispatchUpscale, camera_near), 0x19c);
        assert_eq!(offset_of!(DispatchUpscale, flags), 0x1ac);
        assert_eq!(size_of::<DispatchUpscale>(), 0x1b0);
    }

    #[test]
    fn the_newest_fsr4_provider_is_picked_then_fsr31() {
        let offered = vec![(1, "4.1.2".to_owned()), (2, "3.1.6".to_owned()), (3, "2.3.4".to_owned())];
        assert_eq!(pick_provider(&offered), Some((1, "4.1.2")));
        assert_eq!(pick_provider(&offered[1..]), Some((2, "3.1.6")));
        // The newest 4.x of several, by number and not by text.
        let rdna4 = vec![(7, "4.0.2".to_owned()), (8, "4.0.10".to_owned()), (9, "3.1.5".to_owned())];
        assert_eq!(pick_provider(&rdna4), Some((8, "4.0.10")));
        // Neither 4.x nor 3.1.x: the first offered; nothing: none.
        assert_eq!(pick_provider(&offered[2..]), Some((3, "2.3.4")));
        assert_eq!(pick_provider(&[]), None);
        // A name that is not a version is never the pick before one that is.
        let odd = vec![(4, "beta".to_owned()), (5, "3.1.0".to_owned())];
        assert_eq!(pick_provider(&odd), Some((5, "3.1.0")));
    }

    #[test]
    fn only_amd_adapters_load_it() {
        assert!(vendor_allowed(Some(0x1002)));
        assert!(!vendor_allowed(Some(0x10de)), "NVIDIA");
        assert!(!vendor_allowed(Some(0x8086)), "Intel");
        assert!(!vendor_allowed(Some(0x1414)), "Microsoft's software adapter");
        assert!(!vendor_allowed(None));
    }

    #[test]
    fn fsr4_cards_by_name() {
        for name in [
            "AMD Radeon RX 9070 XT",
            "AMD Radeon RX 9060 XT",
            "AMD Radeon RX 7900 XTX",
            "AMD Radeon RX 7600",
            "AMD Radeon RX 6800 XT",
            "Radeon RX 6600 XT",
            "AMD Radeon 8060S Graphics",
            "AMD Radeon 890M Graphics",
            "AMD Radeon 780M",
            "AMD Radeon 680M",
        ] {
            assert!(fsr4_card(name), "{name}");
        }
        for name in [
            "AMD Radeon RX 5700 XT",
            "AMD Radeon RX 580",
            "AMD Radeon 540M",
            "Radeon RX Vega 64",
            "AMD Radeon(TM) Graphics",
            "NVIDIA GeForce RTX 4070 Laptop GPU",
            "NVIDIA GeForce RTX 9070",
            "Intel(R) Arc(TM) B580 Graphics",
        ] {
            assert!(!fsr4_card(name), "{name}");
        }
    }

    #[test]
    fn flags_follow_the_switch_then_the_title_then_the_inputs() {
        // The switch wins as it is.
        assert_eq!(create_flags(Some(0x9), Some(0x3ff), true, true, false), 0x9);
        // The title's, without its debug bits, with dynamic resolution and automatic exposure without a texture.
        assert_eq!(create_flags(None, Some(0x3ff), false, false, true), INPUT_FLAGS | DYNAMIC_RESOLUTION);
        assert_eq!(create_flags(None, Some(DEPTH_INVERTED), false, false, false), DEPTH_INVERTED | DYNAMIC_RESOLUTION | AUTO_EXPOSURE);
        // No title context seen: by the colour's format and the depth's direction.
        assert_eq!(create_flags(None, None, true, true, true), HIGH_DYNAMIC_RANGE | DEPTH_INVERTED | DYNAMIC_RESOLUTION);
        assert_eq!(create_flags(None, None, false, false, true), DYNAMIC_RESOLUTION);
    }

    /// No DLL in the folder: an error that says what fetches it, and nothing loaded (the caller stretches).
    #[test]
    fn a_missing_dll_is_an_error_not_a_crash() {
        let dir = std::env::temp_dir().join("leonida-fsr4-test-no-dll");
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::remove_file(dir.join(UPSCALER));
        let Err(why) = load(&dir) else { panic!("loaded from an empty folder") };
        assert!(why.contains("is missing") && why.contains("-Upscaler"), "{why}");
    }

    /// A file of that name that is not AMD's signed DLL is refused before it is loaded.
    #[test]
    fn an_unsigned_dll_is_refused() {
        let dir = std::env::temp_dir().join("leonida-fsr4-test-unsigned");
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join(UPSCALER), b"MZ not AMD's").expect("a scratch file");
        let Err(why) = load(&dir) else { panic!("an unsigned file was loaded") };
        assert!(why.contains("not validly signed"), "{why}");
        let _ = std::fs::remove_file(dir.join(UPSCALER));
    }

    /// On a card that is not AMD's, or one whose vendor is not known, nothing is started (no DLL is looked for or
    /// loaded) and every upscale stays a stretch; on AMD's, it is.
    #[test]
    fn a_card_that_is_not_amds_falls_back_without_loading() {
        for vendor in [Some(0x10de), Some(0x8086), None] {
            assert_eq!(gated(vendor, || -> Option<()> { panic!("started on {vendor:?}") }), None);
        }
        assert_eq!(gated(Some(0x1002), || Some(7)), Some(7));
        // Started but refused (no DLL, no provider, no context): none, which `record` keeps as "never again".
        assert_eq!(gated(Some(0x1002), || None::<()>), None);
    }
}
