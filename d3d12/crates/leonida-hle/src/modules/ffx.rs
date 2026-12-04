//! `amd_fidelityfx_loader_xbox.dll`: the upscale dispatch.
//!
//! The title's Series S mode renders below its output size and calls the
//! console's FidelityFX upscaler to make the output. The loader and the
//! upscaler are the title's own DLLs and run as they are, but the
//! upscaler's passes are compute pipelines in a container we do not
//! translate: its output stayed black. `ffxDispatch` alone is taken here:
//! an upscale dispatch becomes a plain stretch of the colour input
//! (`leonida_gpu::list::upscale_stretch`), DLSS (`LEONIDA_UPSCALE=dlss`) or, on
//! AMD cards, AMD's PC FSR 4 (`LEONIDA_UPSCALE=fsr4`, `leonida_gpu`'s
//! `fsr4.rs`, after Darner commit 5345be7); anything else, and an upscale we
//! could not stretch, goes to the title's DLL.
//!
//! The structures are the public FidelityFX API's (`ffx_api.h`,
//! `ffx_upscale.h`): a header of a type and a next pointer, and resources of
//! a pointer, a 32-byte description and a state.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// The DLL whose `ffxDispatch` is taken.
pub const LOADER: &str = "amd_fidelityfx_loader_xbox.dll";

static REAL: AtomicUsize = AtomicUsize::new(0);

/// The title's own `ffxDispatch`, for what is not stretched here.
pub fn set_real_dispatch(address: usize) {
    REAL.store(address, Ordering::Relaxed);
}

#[repr(C)]
struct Header {
    kind: u64,
    next: *const Header,
}

/// The header of a dispatch or creation description. The description is the
/// title's own buffer and need not be aligned for the struct, so it is read
/// unaligned; `None` when the title passes none.
fn read_header(desc: *const Header) -> Option<Header> {
    if desc.is_null() {
        return None;
    }
    // SAFETY: the title passes a description, whose header says what follows
    // it.
    Some(unsafe { std::ptr::read_unaligned(desc) })
}

#[repr(C)]
struct Resource {
    resource: *const c_void,
    description: [u32; 8],
    state: u32,
}

#[repr(C)]
struct Upscale {
    header: Header,
    list: *const c_void,
    colour: Resource,
    depth: Resource,
    motion: Resource,
    exposure: Resource,
    reactive: Resource,
    composition: Resource,
    output: Resource,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    // The rest of `ffxDispatchDescUpscale` (`ffx_upscale.h`), read by the
    // probe only.
    enable_sharpening: u8,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: u8,
    camera_near: f32,
    camera_far: f32,
    camera_fov: f32,
    view_to_meters: f32,
    flags: u32,
}

/// `LEONIDA_UPSCALE_PROBE=1`: logs what the title gives each upscale (the
/// inputs a temporal upscaler such as DLSS or FSR 2 needs), now and then.
fn probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_UPSCALE_PROBE").is_some_and(|v| v == "1"))
}

const _: () = assert!(size_of::<Resource>() == 48);
const _: () = assert!(std::mem::offset_of!(Upscale, output) == 0x138);

/// `FFX_API_RETURN_ERROR`: what a dispatch nothing could answer returns.
const ERROR: u32 = 1;

/// `FFX_API_DISPATCH_DESC_TYPE_UPSCALE`.
const UPSCALE: u64 = 0x0001_0001;

type Dispatch = extern "system" fn(*mut *mut c_void, *const Header) -> u32;

extern "system" fn dispatch(context: *mut *mut c_void, desc: *const Header) -> u32 {
    if let Some(header) = read_header(desc) {
        static SEEN: AtomicU32 = AtomicU32::new(0);
        let first = SEEN.fetch_add(1, Ordering::Relaxed) < 4;
        if header.kind == UPSCALE {
            // SAFETY: an upscale description, by its type.
            let d = unsafe { std::ptr::read_unaligned(desc.cast::<Upscale>()) };
            if first {
                tracing::info!(
                    list = ?d.list,
                    colour = ?d.colour.resource,
                    colour_size = ?(d.colour.description[2], d.colour.description[3]),
                    output = ?d.output.resource,
                    output_size = ?(d.output.description[2], d.output.description[3]),
                    render = ?d.render,
                    upscale = ?d.upscale,
                    "upscale dispatch"
                );
            }
            #[cfg(windows)]
            if probe() {
                static N: AtomicU32 = AtomicU32::new(0);
                let n = N.fetch_add(1, Ordering::Relaxed);
                // the first 12 upscales, then one in 300
                if n < 12 || n.is_multiple_of(300) {
                    let inputs = leonida_gpu::list::upscale_inputs(&[
                        d.colour.resource,
                        d.depth.resource,
                        d.motion.resource,
                        d.exposure.resource,
                        d.reactive.resource,
                        d.composition.resource,
                        d.output.resource,
                    ]);
                    tracing::info!(
                        n,
                        colour = %inputs[0],
                        depth = %inputs[1],
                        motion = %inputs[2],
                        exposure = %inputs[3],
                        reactive = %inputs[4],
                        composition = %inputs[5],
                        output = %inputs[6],
                        jitter = ?d.jitter,
                        motion_scale = ?d.motion_scale,
                        render = ?d.render,
                        upscale = ?d.upscale,
                        sharpening = d.enable_sharpening,
                        sharpness = d.sharpness,
                        frame_time_delta = d.frame_time_delta,
                        pre_exposure = d.pre_exposure,
                        reset = d.reset,
                        near = d.camera_near,
                        far = d.camera_far,
                        fov = d.camera_fov,
                        meters = d.view_to_meters,
                        flags = format_args!("{:#x}", d.flags),
                        "upscale probe"
                    );
                }
            }
            #[cfg(windows)]
            {
                let up = leonida_gpu::list::Upscale {
                    colour: d.colour.resource as u64,
                    depth: d.depth.resource as u64,
                    motion: d.motion.resource as u64,
                    exposure: d.exposure.resource as u64,
                    output: d.output.resource as u64,
                    render: d.render,
                    jitter: d.jitter,
                    motion_scale: d.motion_scale,
                    reset: d.reset != 0,
                    pre_exposure: d.pre_exposure,
                    near: d.camera_near,
                    far: d.camera_far,
                    frame_ms: d.frame_time_delta,
                    dlss: std::env::var_os("LEONIDA_UPSCALE").is_some_and(|v| v == "dlss"),
                    mv_jittered: context_mv_jittered(),
                    // AMD's PC FSR 4 (`leonida_gpu`'s `fsr4.rs`, AMD cards only), else the stretch.
                    fsr4: std::env::var_os("LEONIDA_UPSCALE").is_some_and(|v| v == "fsr4"),
                    fov: d.camera_fov,
                };
                if leonida_gpu::list::upscale(d.list, &up) {
                    return 0;
                }
            }
            if first {
                tracing::warn!("upscale dispatch not stretched: left to the title's upscaler");
            }
        } else if first {
            tracing::info!(
                kind = format_args!("{:#x}", header.kind),
                "another FidelityFX dispatch"
            );
        }
    }
    if holds_stand_in(context) {
        // A context of ours (see `create`): the title's own DLL has none to dispatch on.
        return ERROR;
    }
    match REAL.load(Ordering::Relaxed) {
        // Neither stretched nor passed on: the output was not written, and
        // the title is told so instead of presenting it as it is.
        0 => {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| {
                tracing::error!(
                    "a FidelityFX dispatch was not answered: no stretch was recorded and the title's own ffxDispatch was not found"
                );
            });
            ERROR
        }
        // SAFETY: the title's own `ffxDispatch`, with its own arguments.
        real => unsafe { std::mem::transmute::<usize, Dispatch>(real)(context, desc) },
    }
}

static REAL_CREATE: AtomicUsize = AtomicUsize::new(0);

/// The title's own `ffxCreateContext`, which [`create`] calls.
pub fn set_real_create(address: usize) {
    REAL_CREATE.store(address, Ordering::Relaxed);
}

/// `ffxCreateContextDescUpscale` (`ffx_upscale.h`), up to its sizes.
#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
}

/// `FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE`.
const CREATE_UPSCALE: u64 = 0x0001_0000;
/// `FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION` (`ffx_upscale.h`).
const FLAG_MV_JITTER_CANCELLATION: u32 = 1 << 2;
/// Whether the last upscale context asked FidelityFX to cancel jitter in motion vectors
/// (`0`: none seen yet, `1`: unjittered, `2`: jittered).
static CONTEXT_MV_JITTERED: AtomicU32 = AtomicU32::new(0);

fn context_mv_jittered() -> bool {
    CONTEXT_MV_JITTERED.load(Ordering::Relaxed) == 2
}

/// Notes the flags of the title's upscale context: its jitter flag for DLSS and frame generation
/// ([`context_mv_jittered`]), and all of them for the PC FSR 4 context (`leonida_gpu`'s `fsr4.rs`, whose
/// creation keeps the title's input flags, the jitter one among them), so both follow the same flags.
fn note_context_flags(flags: u32) {
    CONTEXT_MV_JITTERED.store(
        if flags & FLAG_MV_JITTER_CANCELLATION != 0 { 2 } else { 1 },
        Ordering::Relaxed,
    );
    leonida_gpu::list::note_upscale_create_flags(flags);
}

/// The fixed sizes (render, upscale) the console's upscaler makes a context for: it
/// ships the tables of its fixed 1.5x mode only, and says so of any other ("Shipping FSR4
/// configuration mismatch: maxUpscaleSize must be 1920x1080; received 3840x2160", run of
/// 2026-11-27 with `LEONIDA_FSR_UPSCALER=1` on the Series X profile). Its legacy allocation
/// also accepts max_render equal to the output size.
const SHIPPED: ([u32; 2], [u32; 2]) = ([1280, 720], [1920, 1080]);

type Create = extern "system" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;

/// The sizes a context is made with, where they are not [`SHIPPED`]: `None` for those the
/// DLL takes as they are, and for what does not read as two sizes.
fn sizes_to_stand_in(render: [u32; 2], upscale: [u32; 2]) -> Option<([u32; 2], [u32; 2])> {
    let size = |s: [u32; 2]| (1..=16384).contains(&s[0]) && (1..=16384).contains(&s[1]);
    let accepted_render = render == SHIPPED.0 || render == SHIPPED.1;
    (size(render) && size(upscale) && (upscale != SHIPPED.1 || !accepted_render))
        .then_some(SHIPPED)
}

/// The two sizes of the title's own creation description, written where the
/// public API has them. The description is the title's own buffer and need
/// not be aligned for the struct.
fn write_sizes(desc: *mut Header, sizes: ([u32; 2], [u32; 2])) {
    let d = desc.cast::<CreateUpscale>();
    // SAFETY: the title's description holds both sizes.
    unsafe {
        std::ptr::addr_of_mut!((*d).max_render).write_unaligned(sizes.0);
        std::ptr::addr_of_mut!((*d).max_upscale).write_unaligned(sizes.1);
    }
}

/// `ffxCreateContext` while the dispatch is ours ([`dispatch`]: DLSS or the stretch).
///
/// On the Series X profile the title asks for a context of 2560x1440 to 3840x2160; the DLL
/// refuses it, the title goes on without one, its query of the jitter phase count answers
/// nothing, and its frame counter is divided by that zero right after the first upscale
/// (0xC0000094 at title+0x28f03e8). Series S at 960x540 to 1920x1080 has the same failure:
/// a shipped output size alone does not make its smaller render allocation valid.
/// The context passes are never run here, only its queries
/// (the jitter sequence, which is arithmetic on the sizes each query names), so the DLL is
/// asked for the context it does make and the description of the title is put back.
extern "system" fn create(
    context: *mut *mut c_void,
    desc: *mut Header,
    memory: *const c_void,
) -> u32 {
    let (render, upscale) = creation_sizes(desc);
    let real = REAL_CREATE.load(Ordering::Relaxed);
    let result = match real {
        0 => ERROR,
        // SAFETY: the title's own `ffxCreateContext`, set from its DLL's export.
        real => create_real(unsafe { std::mem::transmute::<usize, Create>(real) }, context, desc, memory),
    };
    if safe_jitter() && !context.is_null() && read_header(desc.cast_const()).is_some_and(|h| h.kind == CREATE_UPSCALE) {
        // SAFETY: the title's pointer for the context, which its own create would write.
        let made = unsafe { std::ptr::read_unaligned(context) };
        let reason = if real == 0 {
            Some("the title's own ffxCreateContext was not found")
        } else if result != 0 {
            Some("the title's upscaler refused the context")
        } else if made.is_null() {
            Some("the title's upscaler made no context")
        } else {
            None
        };
        if let Some(reason) = reason {
            if result != 0 && !made.is_null() && REAL_DESTROY.load(Ordering::Relaxed) != 0 {
                // What the DLL wrote before it refused is let go of first.
                destroy(context, memory);
            }
            // SAFETY: as above, for the write.
            unsafe { std::ptr::write_unaligned(context, stand_in()) };
            tracing::warn!(
                render = ?render,
                upscale = ?upscale,
                result,
                reason,
                "upscale context: a stand-in context of ours is given, so that the title's later calls (its jitter phase count) are safe; our own upscale still draws"
            );
            return 0;
        }
    }
    result
}

/// The sizes the title asks a context for, zeros for a description that is not an upscale
/// context's.
fn creation_sizes(desc: *mut Header) -> ([u32; 2], [u32; 2]) {
    match read_header(desc.cast_const()) {
        Some(h) if h.kind == CREATE_UPSCALE => {
            // SAFETY: an upscale context's description, by its type.
            let d = unsafe { std::ptr::read_unaligned(desc.cast::<CreateUpscale>()) };
            (d.max_render, d.max_upscale)
        }
        _ => ([0; 2], [0; 2]),
    }
}

/// The creation proper: the title's DLL, asked for the sizes it ships where the title's
/// are not those.
fn create_real(
    real: Create,
    context: *mut *mut c_void,
    desc: *mut Header,
    memory: *const c_void,
) -> u32 {
    if let Some(header) = read_header(desc.cast_const())
        && header.kind == CREATE_UPSCALE
    {
        // SAFETY: an upscale context's description, by its type; the title's own memory,
        // which nothing else reads during its call.
        let d = unsafe { std::ptr::read_unaligned(desc.cast::<CreateUpscale>()) };
        // What the title says of its inputs (HDR, inverted depth, jittered motion vectors, ...): DLSS and frame
        // generation follow its jitter flag, the PC FSR 4 context takes them all (`note_context_flags`).
        note_context_flags(d.flags);
        let asked = (d.max_render, d.max_upscale);
        if let Some(stand_in) = sizes_to_stand_in(asked.0, asked.1) {
            write_sizes(desc, stand_in);
            let result = real(context, desc, memory);
            write_sizes(desc, asked);
            // The title's own upscaler may have changed the flags while it
            // made the context.
            let flags = unsafe { std::ptr::read_unaligned(desc.cast::<CreateUpscale>()).flags };
            note_context_flags(flags);
            tracing::info!(
                render = ?asked.0,
                upscale = ?asked.1,
                made_for = ?stand_in,
                flags = format_args!("{:#x}", flags),
                result,
                "upscale context: the title's upscaler makes one of its own sizes; the upscale itself is ours"
            );
            return result;
        }
        tracing::info!(render = ?asked.0, upscale = ?asked.1, flags = format_args!("{:#x}", d.flags), "upscale context");
    }
    real(context, desc, memory)
}

/// `LEONIDA_FFX_SAFE_JITTER=0` gives back what was before: a refused context stays refused
/// and the title's own jitter queries are not checked. On by default.
pub fn safe_jitter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_FFX_SAFE_JITTER").is_none_or(|v| v != "0"))
}

/// What a stand-in context points to: ours alone, so that it is told from a context of the
/// title's DLL by its address, and never read or written.
#[repr(align(16))]
#[allow(dead_code)]
struct StandIn([u8; 16]);
static STAND_IN: StandIn = StandIn([0; 16]);

fn stand_in() -> *mut c_void {
    std::ptr::addr_of!(STAND_IN).cast_mut().cast()
}

/// Whether the context the title holds is our stand-in.
fn holds_stand_in(context: *mut *mut c_void) -> bool {
    // SAFETY: the title's pointer for its context, read where it is not null.
    !context.is_null() && unsafe { std::ptr::read_unaligned(context) } == stand_in()
}

/// The most phases a sequence is given: the ratio of two sizes of any use is far below it.
const MAX_PHASES: u128 = 4096;

/// The phase count of the public FSR 2 API (GPUOpen, `ffxFsr2GetJitterPhaseCount`, and the
/// FidelityFX API's `ffxQueryDescUpscaleGetJitterPhaseCount`): `ceil(8 * (output / render)^2)`
/// for the widths, at least 1. A width that is 0 is no ratio: 8, that of ratio 1.
fn jitter_phase_count(render_width: u32, display_width: u32) -> i32 {
    if render_width == 0 || display_width == 0 {
        return 8;
    }
    let (r, d) = (u128::from(render_width), u128::from(display_width));
    let phases = (8 * d * d).div_ceil(r * r);
    i32::try_from(phases.clamp(1, MAX_PHASES)).unwrap_or(1)
}

/// The `index`-th jitter offset of a sequence of `phases`, in pixels (-0.5..0.5): the
/// Halton (2, 3) sequence of the public FSR 2 API (`ffxFsr2GetJitterOffset`).
fn jitter_offset(index: i32, phases: i32) -> [f32; 2] {
    fn halton(mut i: u32, base: u32) -> f32 {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    }
    let phases = phases.max(1);
    let at = u32::try_from(index.rem_euclid(phases)).unwrap_or(0) + 1;
    [halton(at, 2) - 0.5, halton(at, 3) - 0.5]
}

/// `FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT` and `..._GETJITTEROFFSET`
/// (`ffx_upscale.h`, FidelityFX SDK, MIT; 0x10002 and 0x10003 are the upscale ratio and the render
/// resolution of a quality mode, which are not touched).
const QUERY_JITTER_PHASES: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;

/// `ffxQueryDescUpscaleGetJitterPhaseCount`.
#[repr(C)]
struct QueryPhases {
    header: Header,
    render_width: u32,
    display_width: u32,
    out: *mut i32,
}

/// `ffxQueryDescUpscaleGetJitterOffset`.
#[repr(C)]
struct QueryOffset {
    header: Header,
    index: i32,
    phase_count: i32,
    out_x: *mut f32,
    out_y: *mut f32,
}

static REAL_QUERY: AtomicUsize = AtomicUsize::new(0);

/// The title's own `ffxQuery`, which [`query`] calls.
pub fn set_real_query(address: usize) {
    REAL_QUERY.store(address, Ordering::Relaxed);
}

type Query = extern "system" fn(*mut *mut c_void, *mut Header) -> u32;

fn note_fallback(render_width: u32, display_width: u32, reason: &str) {
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| {
        tracing::warn!(
            render_width,
            display_width,
            reason,
            "upscale jitter: the phase count is made here (public FSR 2 formula), not by the title's upscaler; LEONIDA_FFX_SAFE_JITTER=0 gives the title's own back"
        );
    });
}

/// `ffxQuery`: the jitter phase count is never 0 (the title divides its frame counter by
/// it, 0xC0000094), and a query on a stand-in context is answered here.
extern "system" fn query(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let kind = read_header(desc.cast_const()).map(|h| h.kind);
    let standing = holds_stand_in(context);
    let real = REAL_QUERY.load(Ordering::Relaxed);
    let ask_real = |context, desc| match real {
        0 => ERROR,
        // SAFETY: the title's own `ffxQuery`, with its own arguments.
        real => unsafe { std::mem::transmute::<usize, Query>(real)(context, desc) },
    };
    if !safe_jitter() {
        return ask_real(context, desc);
    }
    match kind {
        Some(QUERY_JITTER_PHASES) => {
            // SAFETY: a phase count query's description, by its type.
            let d = unsafe { std::ptr::read_unaligned(desc.cast::<QueryPhases>()) };
            let result = if standing { ERROR } else { ask_real(context, desc) };
            if d.out.is_null() {
                return result;
            }
            // SAFETY: the title's own output, read where the DLL has written it.
            let got = if result == 0 { unsafe { std::ptr::read_unaligned(d.out) } } else { 0 };
            if result == 0 && got > 0 {
                return 0;
            }
            let reason = if standing {
                "stand-in context"
            } else if result != 0 {
                "the title's upscaler answered an error"
            } else {
                "the title's upscaler answered 0"
            };
            note_fallback(d.render_width, d.display_width, reason);
            // SAFETY: as above, for the write.
            unsafe { std::ptr::write_unaligned(d.out, jitter_phase_count(d.render_width, d.display_width)) };
            0
        }
        Some(QUERY_JITTER_OFFSET) if standing => {
            // SAFETY: an offset query's description, by its type.
            let d = unsafe { std::ptr::read_unaligned(desc.cast::<QueryOffset>()) };
            let [x, y] = jitter_offset(d.index, d.phase_count);
            // SAFETY: the title's own outputs, written where it gave them.
            unsafe {
                if !d.out_x.is_null() {
                    std::ptr::write_unaligned(d.out_x, x);
                }
                if !d.out_y.is_null() {
                    std::ptr::write_unaligned(d.out_y, y);
                }
            }
            0
        }
        _ if standing => ERROR,
        _ => ask_real(context, desc),
    }
}

static REAL_DESTROY: AtomicUsize = AtomicUsize::new(0);

/// The title's own `ffxDestroyContext`, which [`destroy`] calls.
pub fn set_real_destroy(address: usize) {
    REAL_DESTROY.store(address, Ordering::Relaxed);
}

type Destroy = extern "system" fn(*mut *mut c_void, *const c_void) -> u32;

/// `ffxDestroyContext`: a stand-in context is let go of here, the title's DLL never having
/// made it.
extern "system" fn destroy(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    if holds_stand_in(context) {
        // SAFETY: the title's pointer for its context, not null (`holds_stand_in`).
        unsafe { std::ptr::write_unaligned(context, std::ptr::null_mut()) };
        return 0;
    }
    match REAL_DESTROY.load(Ordering::Relaxed) {
        0 => ERROR,
        // SAFETY: the title's own `ffxDestroyContext`, with its own arguments.
        real => unsafe { std::mem::transmute::<usize, Destroy>(real)(context, memory) },
    }
}

static REAL_CONFIGURE: AtomicUsize = AtomicUsize::new(0);

/// The title's own `ffxConfigure`, which [`configure`] calls.
pub fn set_real_configure(address: usize) {
    REAL_CONFIGURE.store(address, Ordering::Relaxed);
}

type Configure = extern "system" fn(*mut *mut c_void, *const Header) -> u32;

/// `ffxConfigure`: on a stand-in context there is nothing to configure.
extern "system" fn configure(context: *mut *mut c_void, desc: *const Header) -> u32 {
    if holds_stand_in(context) {
        return 0;
    }
    match REAL_CONFIGURE.load(Ordering::Relaxed) {
        0 => ERROR,
        // SAFETY: the title's own `ffxConfigure`, with its own arguments.
        real => unsafe { std::mem::transmute::<usize, Configure>(real)(context, desc) },
    }
}

/// What the title's import of `ffxCreateContext` is bound to while its dispatch is ours.
pub fn create_address() -> usize {
    create as *const () as usize
}

/// What the title's imports of `ffxQuery`, `ffxDestroyContext` and `ffxConfigure` are bound
/// to when `ffxCreateContext` is ours: they must answer for a stand-in context.
pub fn query_address() -> usize {
    query as *const () as usize
}

/// See [`query_address`].
pub fn destroy_address() -> usize {
    destroy as *const () as usize
}

/// See [`query_address`].
pub fn configure_address() -> usize {
    configure as *const () as usize
}

/// What the title's import of `ffxDispatch` is bound to. The DLL is not an
/// HLE module: the title's own must load, for its other entry points and
/// for the dispatches passed on.
pub fn dispatch_address() -> usize {
    dispatch as *const () as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    /// A buffer at an address a title's own memory can be at: 8-byte
    /// aligned, so that a byte into it is at an odd address for every type
    /// the description holds.
    #[repr(align(8))]
    struct Aligned([u8; 512]);

    /// The title's own dispatch and create, for the tests that set them:
    /// they are process-wide, so the tests that change them take this.
    static REALS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// What the title's own create saw of the description.
    static SEEN: std::sync::Mutex<Option<([u32; 2], [u32; 2])>> = std::sync::Mutex::new(None);

    /// The title's own `ffxCreateContext`, for the tests: it reads the
    /// sizes the way the DLL would and leaves them as they are.
    extern "system" fn fake_create(
        _: *mut *mut c_void,
        desc: *mut Header,
        _: *const c_void,
    ) -> u32 {
        // SAFETY: the description the title's own DLL would read.
        let d = unsafe { std::ptr::read_unaligned(desc.cast::<CreateUpscale>()) };
        SEEN.lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace((d.max_render, d.max_upscale));
        0
    }

    /// The upscale description as the public API lays it out: what the
    /// stretch reads sits where the title wrote it.
    #[test]
    fn the_upscale_description_is_laid_out_as_the_public_api() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(offset_of!(Upscale, list), 0x10);
        assert_eq!(offset_of!(Upscale, colour), 0x18);
        assert_eq!(offset_of!(Upscale, depth), 0x48);
        assert_eq!(offset_of!(Upscale, motion), 0x78);
        assert_eq!(offset_of!(Upscale, output), 0x138);
        assert_eq!(offset_of!(Upscale, jitter), 0x168);
        assert_eq!(offset_of!(Upscale, motion_scale), 0x170);
        assert_eq!(offset_of!(Upscale, render), 0x178);
        assert_eq!(offset_of!(Upscale, upscale), 0x180);
        assert_eq!(offset_of!(Upscale, enable_sharpening), 0x188);
        assert_eq!(offset_of!(Upscale, sharpness), 0x18c);
        assert_eq!(offset_of!(Upscale, reset), 0x198);
        assert_eq!(offset_of!(Upscale, camera_near), 0x19c);
        assert_eq!(offset_of!(Upscale, flags), 0x1ac);
        assert_eq!(offset_of!(Resource, description), 8);
        assert_eq!(offset_of!(Resource, state), 40);
    }

    /// The sizes sit where the public API has them, and only a context the DLL would refuse
    /// is made with other sizes.
    #[test]
    fn a_context_of_other_sizes_is_made_with_the_shipped_ones() {
        assert_eq!(offset_of!(CreateUpscale, flags), 16);
        assert_eq!(offset_of!(CreateUpscale, max_render), 20);
        assert_eq!(offset_of!(CreateUpscale, max_upscale), 28);
        assert_eq!(sizes_to_stand_in([2560, 1440], [3840, 2160]), Some(SHIPPED));
        assert_eq!(sizes_to_stand_in([1280, 720], [1920, 1080]), None);
        assert_eq!(sizes_to_stand_in([960, 540], [1920, 1080]), Some(SHIPPED));
        assert_eq!(sizes_to_stand_in([1152, 648], [1920, 1080]), Some(SHIPPED));
        assert_eq!(sizes_to_stand_in([1920, 1080], [1920, 1080]), None);
        // not sizes: left as it is
        assert_eq!(sizes_to_stand_in([0, 0], [3840, 2160]), None);
        assert_eq!(sizes_to_stand_in([2560, 1440], [0x7fff_0000, 2160]), None);
    }

    /// A dispatch that is not an upscale, with no DLL of the title's to
    /// pass it to, is an error and not a silent success.
    #[test]
    fn a_dispatch_nothing_answers_is_an_error() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        let before = REAL.swap(0, Ordering::Relaxed);
        let other = Header {
            kind: 0x0002_0001,
            next: std::ptr::null(),
        };
        assert_eq!(dispatch(std::ptr::null_mut(), &other), ERROR);
        assert_eq!(dispatch(std::ptr::null_mut(), std::ptr::null()), ERROR);
        REAL.store(before, Ordering::Relaxed);
    }

    /// A dispatch description in the title's own buffer need not be aligned
    /// for the struct: the aligned access this replaces panics in a debug
    /// build.
    #[test]
    fn a_dispatch_description_at_an_odd_address_is_read() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        let before = REAL.swap(0, Ordering::Relaxed);

        // The aligned description, for the misaligned one to match.
        let mut aligned = Aligned([0u8; 512]);
        // SAFETY: the buffer holds the description.
        unsafe {
            aligned
                .0
                .as_mut_ptr()
                .cast::<u64>()
                .write_unaligned(UPSCALE)
        };
        let expected = dispatch(
            std::ptr::null_mut(),
            aligned.0.as_mut_ptr().cast::<Header>(),
        );

        // An 8-byte aligned buffer plus 1: the description is at an odd
        // address.
        let mut buffer = Aligned([0u8; 512]);
        let at = unsafe { buffer.0.as_mut_ptr().add(1) }.cast::<Header>();
        assert_eq!((at as usize) % std::mem::align_of::<Header>(), 1);
        // SAFETY: the buffer holds the description.
        unsafe { at.cast::<u64>().write_unaligned(UPSCALE) };
        assert_eq!(dispatch(std::ptr::null_mut(), at), expected);

        REAL.store(before, Ordering::Relaxed);
    }

    /// The creation description in the title's own buffer need not be aligned
    /// for the struct: the aligned access this replaces panics in a debug
    /// build. The sizes are written into it, so the write is unaligned too.
    #[test]
    fn a_creation_description_at_an_odd_address_is_read_and_written() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        let before = REAL_CREATE.swap(fake_create as *const () as usize, Ordering::Relaxed);
        *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = None;

        // The aligned description, for the misaligned one to match.
        let mut aligned = Aligned([0u8; 512]);
        let at = aligned.0.as_mut_ptr().cast::<CreateUpscale>();
        // SAFETY: the buffer holds the description.
        unsafe {
            at.write_unaligned(CreateUpscale {
                header: Header {
                    kind: CREATE_UPSCALE,
                    next: std::ptr::null(),
                },
                flags: 0,
                max_render: [2560, 1440],
                max_upscale: [3840, 2160],
            })
        };
        let result = create(std::ptr::null_mut(), at.cast::<Header>(), std::ptr::null());
        // The title's own upscaler was asked for the sizes it makes.
        assert_eq!(
            *SEEN.lock().unwrap_or_else(|e| e.into_inner()),
            Some((SHIPPED.0, SHIPPED.1))
        );
        // The title's own sizes are back in its description.
        // SAFETY: the buffer holds the description.
        let d = unsafe { std::ptr::read_unaligned(at) };
        assert_eq!((d.max_render, d.max_upscale), ([2560, 1440], [3840, 2160]));

        // An 8-byte aligned buffer plus 1: the description is at an odd
        // address.
        let mut buffer = Aligned([0u8; 512]);
        let odd = unsafe { buffer.0.as_mut_ptr().add(1) }.cast::<CreateUpscale>();
        assert_eq!((odd as usize) % std::mem::align_of::<CreateUpscale>(), 1);
        // SAFETY: the buffer holds the description.
        unsafe {
            odd.write_unaligned(CreateUpscale {
                header: Header {
                    kind: CREATE_UPSCALE,
                    next: std::ptr::null(),
                },
                flags: 0,
                max_render: [2560, 1440],
                max_upscale: [3840, 2160],
            })
        };
        let odd_result = create(std::ptr::null_mut(), odd.cast::<Header>(), std::ptr::null());
        assert_eq!(odd_result, result);
        assert_eq!(
            *SEEN.lock().unwrap_or_else(|e| e.into_inner()),
            Some((SHIPPED.0, SHIPPED.1))
        );
        // SAFETY: the buffer holds the description.
        let d = unsafe { std::ptr::read_unaligned(odd) };
        assert_eq!((d.max_render, d.max_upscale), ([2560, 1440], [3840, 2160]));

        REAL_CREATE.store(before, Ordering::Relaxed);
    }

    #[test]
    fn creation_flags_record_whether_motion_vectors_are_jittered() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        let before = REAL_CREATE.swap(fake_create as *const () as usize, Ordering::Relaxed);
        let mut buf = Aligned([0u8; 512]);
        let at = buf.0.as_mut_ptr().cast::<CreateUpscale>();
        // HDR | DEPTH_INVERTED | AUTO_EXPOSURE (0x29): bit 2 off -> unjittered motion vectors.
        // SAFETY: the buffer holds the description.
        unsafe {
            at.write_unaligned(CreateUpscale {
                header: Header { kind: CREATE_UPSCALE, next: std::ptr::null() },
                flags: 0x29,
                max_render: SHIPPED.0,
                max_upscale: SHIPPED.1,
            });
        }
        create(std::ptr::null_mut(), at.cast::<Header>(), std::ptr::null());
        assert!(!context_mv_jittered());
        // With FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION (0x04) set -> jittered.
        // SAFETY: the buffer holds the description.
        unsafe {
            at.write_unaligned(CreateUpscale {
                header: Header { kind: CREATE_UPSCALE, next: std::ptr::null() },
                flags: 0x29 | FLAG_MV_JITTER_CANCELLATION,
                max_render: SHIPPED.0,
                max_upscale: SHIPPED.1,
            });
        }
        create(std::ptr::null_mut(), at.cast::<Header>(), std::ptr::null());
        assert!(context_mv_jittered());
        CONTEXT_MV_JITTERED.store(0, Ordering::Relaxed);
        REAL_CREATE.store(before, Ordering::Relaxed);
    }

    extern "system" fn refusing_create(_: *mut *mut c_void, _: *mut Header, _: *const c_void) -> u32 {
        1
    }

    fn upscale_desc() -> CreateUpscale {
        CreateUpscale {
            header: Header { kind: CREATE_UPSCALE, next: std::ptr::null() },
            flags: 0,
            max_render: [960, 540],
            max_upscale: [1920, 1080],
        }
    }

    /// A refused creation, or none to ask, still gives the title a context that is not null.
    #[test]
    fn a_refused_context_is_a_stand_in_that_is_not_null() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        for real in [refusing_create as *const () as usize, 0] {
            let before = REAL_CREATE.swap(real, Ordering::Relaxed);
            let mut desc = upscale_desc();
            let mut context: *mut c_void = std::ptr::null_mut();
            let result = create(&mut context, std::ptr::addr_of_mut!(desc).cast(), std::ptr::null());
            assert_eq!(result, 0);
            assert!(!context.is_null());
            assert!(holds_stand_in(&mut context));
            // The stand-in does nothing dangerous: a dispatch is an error with no stretch
            // (never passed to the DLL), a configure is nothing, a destroy lets it go.
            let upscale = Header { kind: UPSCALE, next: std::ptr::null() };
            assert_eq!(dispatch(&mut context, &upscale), ERROR);
            assert_eq!(configure(&mut context, &upscale), 0);
            assert_eq!(destroy(&mut context, std::ptr::null()), 0);
            assert!(context.is_null());
            REAL_CREATE.store(before, Ordering::Relaxed);
        }
    }

    /// A context the DLL made is the DLL's.
    #[test]
    fn a_made_context_is_not_replaced() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        extern "system" fn making(c: *mut *mut c_void, _: *mut Header, _: *const c_void) -> u32 {
            // SAFETY: the test's own pointer.
            unsafe { *c = 0x1000 as *mut c_void };
            0
        }
        let before = REAL_CREATE.swap(making as *const () as usize, Ordering::Relaxed);
        let mut desc = upscale_desc();
        let mut context: *mut c_void = std::ptr::null_mut();
        assert_eq!(create(&mut context, std::ptr::addr_of_mut!(desc).cast(), std::ptr::null()), 0);
        assert_eq!(context as usize, 0x1000);
        REAL_CREATE.store(before, Ordering::Relaxed);
    }

    #[test]
    fn the_phase_count_is_the_public_formula() {
        assert_eq!(jitter_phase_count(1280, 1920), 18);
        assert_eq!(jitter_phase_count(960, 1920), 32);
        assert_eq!(jitter_phase_count(1920, 1920), 8);
        // ceil: 8 * (1920 / 1000)^2 = 29.49..
        assert_eq!(jitter_phase_count(1000, 1920), 30);
    }

    #[test]
    fn the_phase_count_is_never_below_one() {
        let sizes = [0, 1, 2, 540, 1920, 3840, 16384, u32::MAX];
        for r in sizes {
            for d in sizes {
                let n = jitter_phase_count(r, d);
                assert!((1..=MAX_PHASES as i32).contains(&n), "{r} {d} {n}");
            }
        }
        assert_eq!(jitter_phase_count(u32::MAX, 1), 1);
    }

    #[test]
    fn the_offsets_are_halton_and_stay_in_the_pixel() {
        assert_eq!(jitter_offset(0, 8), [0.0, 1.0 / 3.0 - 0.5]);
        for i in -3..40 {
            for p in [-1, 0, 1, 8, 32] {
                let [x, y] = jitter_offset(i, p);
                assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y));
            }
        }
    }

    /// The title's query on a stand-in context, or on one whose DLL answers 0 or an error,
    /// gives a count above 0.
    #[test]
    fn the_jitter_query_is_never_answered_zero() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        extern "system" fn zero(_: *mut *mut c_void, d: *mut Header) -> u32 {
            // SAFETY: the test's own description.
            unsafe { *(*d.cast::<QueryPhases>()).out = 0 };
            0
        }
        extern "system" fn error(_: *mut *mut c_void, _: *mut Header) -> u32 {
            1
        }
        extern "system" fn forty(_: *mut *mut c_void, d: *mut Header) -> u32 {
            // SAFETY: the test's own description.
            unsafe { *(*d.cast::<QueryPhases>()).out = 40 };
            0
        }
        let ask = |context: *mut *mut c_void| {
            let mut out = -7i32;
            let mut q = QueryPhases {
                header: Header { kind: QUERY_JITTER_PHASES, next: std::ptr::null() },
                render_width: 1280,
                display_width: 1920,
                out: &mut out,
            };
            let result = query(context, std::ptr::addr_of_mut!(q).cast());
            (result, out)
        };
        let before = REAL_QUERY.load(Ordering::Relaxed);
        let mut stand = stand_in();
        assert_eq!(ask(&mut stand), (0, 18));
        let mut made = 0x1000 as *mut c_void;
        for real in [zero as *const () as usize, error as *const () as usize, 0] {
            REAL_QUERY.store(real, Ordering::Relaxed);
            assert_eq!(ask(&mut made), (0, 18));
        }
        // what the DLL answers well is not touched
        REAL_QUERY.store(forty as *const () as usize, Ordering::Relaxed);
        assert_eq!(ask(&mut made), (0, 40));
        REAL_QUERY.store(before, Ordering::Relaxed);
    }

    /// The layouts and numbers of the public `ffx_upscale.h` (`runtime/test/ffx_api_min.h`).
    #[test]
    fn the_query_descriptions_are_laid_out_as_the_public_api() {
        assert_eq!(QUERY_JITTER_PHASES, 0x0001_0004);
        assert_eq!(QUERY_JITTER_OFFSET, 0x0001_0005);
        assert_eq!(offset_of!(QueryPhases, render_width), 16);
        assert_eq!(offset_of!(QueryPhases, display_width), 20);
        assert_eq!(offset_of!(QueryPhases, out), 24);
        assert_eq!(offset_of!(QueryOffset, index), 16);
        assert_eq!(offset_of!(QueryOffset, phase_count), 20);
        assert_eq!(offset_of!(QueryOffset, out_x), 24);
        assert_eq!(offset_of!(QueryOffset, out_y), 32);
    }

    /// The upscale ratio (0x10002, a float out) and render resolution (0x10003, a mode and
    /// two integer outs) queries on a stand-in context write nothing: an integer into a
    /// float, or a quality mode taken for a pointer, is not possible.
    #[test]
    fn a_ratio_or_resolution_query_on_a_stand_in_writes_nothing() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        let mut stand = stand_in();
        let mut ratio = f32::from_bits(0xdead_beef);
        #[repr(C)]
        struct Ratio {
            header: Header,
            quality_mode: u32,
            out: *mut f32,
        }
        let mut q = Ratio {
            header: Header { kind: 0x0001_0002, next: std::ptr::null() },
            quality_mode: 3,
            out: &mut ratio,
        };
        assert_eq!(query(&mut stand, std::ptr::addr_of_mut!(q).cast()), ERROR);
        assert_eq!(ratio.to_bits(), 0xdead_beef);
        #[repr(C)]
        struct Resolution {
            header: Header,
            display_width: u32,
            display_height: u32,
            quality_mode: u32,
            out_width: *mut u32,
            out_height: *mut u32,
        }
        let (mut w, mut h) = (0xdead_beefu32, 0xdead_beefu32);
        let mut r = Resolution {
            header: Header { kind: 0x0001_0003, next: std::ptr::null() },
            display_width: 1920,
            display_height: 1080,
            quality_mode: 3,
            out_width: &mut w,
            out_height: &mut h,
        };
        assert_eq!(query(&mut stand, std::ptr::addr_of_mut!(r).cast()), ERROR);
        assert_eq!((w, h), (0xdead_beef, 0xdead_beef));
    }

    /// Only an upscale context's creation is given a stand-in.
    #[test]
    fn another_creation_is_not_given_a_stand_in() {
        let _guard = REALS.lock().unwrap_or_else(|e| e.into_inner());
        let before = REAL_CREATE.swap(refusing_create as *const () as usize, Ordering::Relaxed);
        let mut desc = upscale_desc();
        desc.header.kind = 0x0002_0000;
        let mut context: *mut c_void = std::ptr::null_mut();
        assert_eq!(create(&mut context, std::ptr::addr_of_mut!(desc).cast(), std::ptr::null()), 1);
        assert!(context.is_null());
        REAL_CREATE.store(before, Ordering::Relaxed);
    }
}
