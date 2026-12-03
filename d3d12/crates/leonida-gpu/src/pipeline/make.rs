//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is. The
//! budget is one for all the title's recording threads, and waits that
//! overlap count once ([`deadline_on`]).
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

mod completion;
#[cfg(test)]
mod completion_tests;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::guard;
use super::host::{GraphicsState, HostPipeline, TargetFormats};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    completion: completion::Completion,
    /// Who is building it: 0 none, a guarded worker's slot plus one
    /// ([`guard::claim`]), else `usize::MAX` for any other thread. The atomic
    /// is the claim itself, so the guard can give a parked worker's back
    /// without taking a lock.
    claim: AtomicUsize,
    /// Signalled when a build ends. Never held while `build` runs: the
    /// builder takes it only afterwards, to wake the waiters, so the guard
    /// can wake them from a build that crashed.
    built: (Mutex<()>, Condvar),
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
    /// LOCAL: how long draws have waited for it so far, counted once over
    /// the threads that waited for it together ([`wait_once`]).
    waits: Mutex<Waited>,
    /// LOCAL (fxceless a35c557393): the formats its state declares (zeros
    /// without a graphics state), and the same shaders and state for other
    /// formats bound at a draw ([`for_formats`]): a chain, one link per set.
    pub(crate) formats: TargetFormats,
    variant: OnceLock<Arc<Pending>>,
}

fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    static SKIP_RT_RESOLVE: OnceLock<bool> = OnceLock::new();
    let skip_rt = *SKIP_RT_RESOLVE.get_or_init(|| {
        // (hardware ray tracing, `LEONIDA_HW_RT`, has real structures too)
        let builder = std::env::var_os("LEONIDA_BVH_BUILDER").is_some_and(|v| v == "1") || crate::hwrt::active();
        if builder {
            return false;
        }
        // Without BVH, ~1,000 CS_RaytracingResolve shaders shade no hits while
        // clogging the cold compiler queue; skip unless LEONIDA_RT_RESOLVE=1.
        std::env::var_os("LEONIDA_RT_RESOLVE").is_none_or(|v| v == "0")
    });
    if skip_rt && named(shaders, b"CS_RaytracingResolve") {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    static SKIP_ACTIVATE_RAYS: OnceLock<bool> = OnceLock::new();
    let skip_activate = *SKIP_ACTIVATE_RAYS.get_or_init(|| {
        let builder = std::env::var_os("LEONIDA_BVH_BUILDER").is_some_and(|v| v == "1") || crate::hwrt::active();
        if builder {
            return std::env::var_os("LEONIDA_ACTIVATE_RAYS").is_some_and(|v| v == "0");
        }
        std::env::var_os("LEONIDA_ACTIVATE_RAYS").is_none_or(|v| v == "0")
    });
    if skip_activate && named(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some("ray activation shader without BVH, left out");
    }
    if skip_rt_shadow() && RT_SHADOW_NAMES.iter().any(|name| named(shaders, name)) {
        return Some("traces shadows without BVH, left out (LEONIDA_SKIP_RT_SHADOW=1)");
    }
    None
}

/// The entry points of the compute programs that trace the shadows of the
/// screen tiles the title marks for rays (the edges of the cascades' shadows,
/// hair): the sun's and the local lights'.
const RT_SHADOW_NAMES: [&[u8]; 3] = [b"CS_GenerateShadowMasks_Raytraced", b"CS_RTShadowTrace", b"CS_RaytraceShadows"];

/// Whether the traced shadow passes ([`RT_SHADOW_NAMES`]) are left out
/// (`LEONIDA_SKIP_RT_SHADOW=1`; off by default: they run, as before). Never
/// with the builder (`LEONIDA_BVH_BUILDER=1`), whose rays have something to
/// hit.
///
/// With every ray a miss (`LEONIDA_BVH_MISS=1`) the tiles they trace come out
/// lit: in the fork, stair-stepped sun patches on walls and clothes and hair
/// glowing in the sun. Left out, those tiles keep what their targets held.
/// The fork measured no frame rate from it (prison walk, RTX 4060 Ti, Series
/// S: 21.9 fps against 22.6) and keeps it opt-in, so it is opt-in here: a
/// switch for telling these passes' part in a picture fault from that of the
/// 1,000 `CS_RaytracingResolve` programs, which `scripts/rt_off_hashes.txt`
/// only leaves out together with them.
///
/// The names are 24 of the compute programs one run had made (its
/// `known-shaders.bin`, 2026-11-27). That list holds 21 of them and 13 these
/// names do not (the twelve `CS_RTDistantShadow*` and
/// `CS_SetRTShadowsIndirectArgs`), and lacks `CS_GenerateShadowMasks_Raytraced`
/// and the two `CS_RaytraceShadows_*`.
///
/// From edsuuu/VI-BR-PORT a04f601 (edsuuu), GPL-3.0.
fn skip_rt_shadow() -> bool {
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| {
        std::env::var_os("LEONIDA_SKIP_RT_SHADOW").is_some_and(|v| v == "1")
            && std::env::var_os("LEONIDA_BVH_BUILDER").is_none_or(|v| v != "1")
            && !crate::hwrt::active()
    })
}

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        matches!(
            s.hash.as_str(),
            "970c4fbb3b017c0e"
                | "068c90badc86f1fd"
                | "e4a7e088c7780ce8"
                | "ebe4e53f031f5249"
                | "2cc4c197ee29e291"
                | "369cbe906ea72764"
        ) || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
    })
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
            // A masked twin (`Shader::masked`) has the title shader's hash: its form tells them
            // apart (the plain key stays as it was).
            if let Some(mask) = s.mask {
                key.update(b"masked");
                key.update(&mask.position_row.map_or(u64::MAX, u64::from).to_le_bytes());
            }
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let scene_input = scene_input(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input;
        let left_out = left_out(&shaders);
        Pending {
            screen,
            scene_input,
            left_out,
            formats: graphics.as_ref().map_or([0; 9], |g| g.formats()),
            variant: OnceLock::new(),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            completion: completion::Completion::default(),
            claim: AtomicUsize::new(0),
            built: (Mutex::new(()), Condvar::new()),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            waits: Mutex::new(Waited::new()),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        self.make_with(|| {
            let began = Instant::now();
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
            made
        });
    }

    /// [`Pending::make`] by `build`. A build that panics (a shader the
    /// translator trips over) is a pipeline refused: the entry is complete,
    /// its waiters are woken and the worker goes on to the next one. Before,
    /// the panic ended the worker's thread with the entry never made: every
    /// draw with it waited out its budget, and with each such pipeline one
    /// worker fewer made the others. `LEONIDA_PIPELINE_PANIC_CATCH=0`: the
    /// panic goes on, as before.
    ///
    /// A pipeline the driver's compiler crashed on in an earlier run is
    /// listed in `warm-bad.txt` and is not built again ([`super::guard`]).
    ///
    /// One thread builds one pipeline: it claims it ([`Pending::claim`]) and
    /// the others wait for the build to end ([`Pending::built`]). Not through
    /// `OnceLock::get_or_init`: a worker the driver's compiler crashed under
    /// would be asleep inside it for good, and everyone else asking would
    /// wait for it forever ([`super::guard`]).
    ///
    /// From aki-gta6/aki-runtime d9d1341 (Aki-Developer; their port of
    /// fxceless/victory-fork 46da5ee, pull request 1353), GPL-3.0.
    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        static CATCH: OnceLock<bool> = OnceLock::new();
        let catch = *CATCH.get_or_init(|| std::env::var_os("LEONIDA_PIPELINE_PANIC_CATCH").is_none_or(|v| v != "0"));
        let me = guard::claim();
        let mut published = false;
        loop {
            if self.made.get().is_some() {
                break;
            }
            if self.claim.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                // (Dropped when this block ends: the claim goes back and the
                // waiters wake, also if the build unwinds.)
                let _claim = Claim { p: self, me };
                let made = if guard::bad_key(&self.key) {
                    tracing::warn!(
                        pipeline = %self.key,
                        shaders = ?self.shaders,
                        "not made: the driver's compiler crashed on it before"
                    );
                    None
                } else if !catch {
                    build()
                } else {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(build)) {
                        Ok(pipeline) => pipeline,
                        Err(_) => {
                            tracing::warn!(shaders = ?self.shaders, "a host pipeline's build panicked: it counts as refused");
                            None
                        }
                    }
                };
                published = self.made.set(made).is_ok();
                break;
            }
            // Another thread is building it: wait until that build ends
            // (made, or its claim given back), then look again.
            let (lock, done) = &self.built;
            let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
            while self.made.get().is_none() && self.claim.load(Ordering::Acquire) != 0 {
                // (A timeout only matters if the wake is missed: a claim
                // given back by the guard is not waited for under a lock.)
                held = done.wait_timeout(held, Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
        if published {
            self.completion.notify();
        }
    }

    /// Gives up the claim the worker at `slot` holds, if it still holds it:
    /// the atomic, and the waiters' wake. Whether it did. The guard's watcher
    /// releases a worker its handler parked with this: it does not wait for
    /// any lock the parked thread could hold (the only lock is tried, and a
    /// missed wake is covered by the waiters' timeout).
    fn release_claim(&self, slot: usize) -> bool {
        if self.claim.compare_exchange(slot + 1, 0, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        if let Ok(_held) = self.built.0.try_lock() {
            self.built.1.notify_all();
        }
        true
    }

    /// Wakes those waiting for this pipeline's build to end.
    fn notify_built(&self) {
        let (lock, done) = &self.built;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// A build of `p` this thread claimed: dropped when the build ends, giving
/// the claim back and waking those waiting for it. It runs too if the build
/// unwinds (`LEONIDA_PIPELINE_PANIC_CATCH=0`), so that a later caller can try.
struct Claim<'a> {
    p: &'a Pending,
    me: usize,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if self.p.claim.compare_exchange(self.me, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            self.p.notify_built();
        }
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Why a pipeline has no host pipeline, for the drop counters
/// (`crate::drops`). From aki-gta6/aki-runtime d9d1341 (Aki-Developer).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Gone {
    /// Left out on purpose (`left_out`).
    LeftOut,
    /// Not made yet (queued or compiling), or, for a draw into formats other
    /// than the title's, the pipeline made again for them is not.
    Making,
    /// Made, and there is none: a shader does not translate or the host
    /// refused it.
    Refused,
}

pub(crate) fn gone(p: &Pending) -> Gone {
    if p.left_out.is_some() {
        Gone::LeftOut
    } else if matches!(p.made.get(), Some(None)) {
        Gone::Refused
    } else {
        Gone::Making
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("LEONIDA_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`LEONIDA_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("LEONIDA_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Pipelines made again for the formats bound at a draw, since the start.
static VARIANTS: AtomicU64 = AtomicU64::new(0);

/// Whether a draw into views of other formats than its pipeline declares
/// gets a host pipeline for those formats ([`for_formats`]); on unless
/// `LEONIDA_TARGET_VARIANTS=0`.
fn variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TARGET_VARIANTS").is_none_or(|v| v != "0"))
}

/// The host pipeline for a draw with `p` into views of the formats `bound`
/// that `p` does not declare: that of the same shaders and state for those
/// formats, queued and waited for like the title's own.
#[cold]
pub(crate) fn for_formats<'a>(p: &'a Arc<Pending>, bound: &TargetFormats) -> Option<&'a HostPipeline> {
    match p.graphics.as_deref() {
        Some(g) if variants_on() => ready(variant(p, g, &super::host::formats_for(&p.formats, bound))),
        _ => ready(p),
    }
}

/// The pipeline of `p`'s shaders and state `g` for the formats `bound`:
/// found in the chain from `p`, or added to it (logged once per set).
fn variant<'a>(p: &'a Arc<Pending>, g: &GraphicsState, bound: &TargetFormats) -> &'a Arc<Pending> {
    let mut at = p;
    for _ in 0..64 {
        let next = at.variant.get_or_init(|| {
            let so_far = VARIANTS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                pipeline = %hashes(p),
                declared = ?p.formats,
                bound = ?bound,
                so_far,
                "a pipeline is made again for the render target formats bound at its draw (LEONIDA_TARGET_VARIANTS=0: the draw goes out with the title's pipeline)"
            );
            Arc::new(Pending::new(p.shaders.clone(), Some(Box::new(g.with_formats(bound)))))
        });
        if next.formats == *bound {
            return next;
        }
        at = next;
    }
    p
}

/// The pipeline with a pixel shader for the console's sample mask (`super::host_pipeline_masked`)
/// for the bound targets, queued on the pipeline workers and waited for within the frame's budget
/// like [`ready`]: fast and cached twins finish before the first masked draw is recorded, while a
/// cold compile that outlasts the budget falls back to the ordinary pipeline until a worker
/// finishes it.
pub(crate) fn masked_for<'a>(p: &'a Arc<Pending>, bound: &TargetFormats) -> Option<&'a HostPipeline> {
    let p = match p.graphics.as_deref() {
        Some(g) if variants_on() && p.formats != *bound && super::host::formats_differ(&p.formats, bound) => {
            variant(p, g, &super::host::formats_for(&p.formats, bound))
        }
        _ => p,
    };
    ready(p)
}

fn note_use(p: &Pending) {
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    note_use(p);
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    if p.made.get().is_none() {
        let _caller = p.completion.demand();
        p.make();
    }
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    if p.left_out.is_some() {
        return;
    }
    if !p.shaders.is_empty() && (p.scene_input || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `LEONIDA_PIPELINE_WAIT_SHARED=0` counts the frame's budget
/// as before (a pipeline's own budget is counted in real time in every mode,
/// [`wait_once`]). How the threads share it: [`deadline_on`].
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Whether the shared budget counts the frame's waits once over the threads
/// that wait at the same time ([`Waited`]): what passed while at least one
/// recording thread waited. A thread that begins to wait while others do is
/// left what is left of the budget at that count, so that waits that overlap
/// end together and cost the frame its budget once (the reason for
/// [`shared_budget`]); the time a thread records between two waits is not
/// counted. Before, the budget was reserved: the first thread to wait in a
/// frame took all that was left of it, and every other thread recording in
/// that frame, as well as a thread still on an older frame, was left
/// nothing, so that its draw went out without a wait and was dropped as not
/// made. On first starts (no pipeline book) 400 to 3,600 draws, dispatches
/// and indirect executions a frame were dropped as not made at the arrival
/// in the world (RTX 3090, NVIDIA 621.40; reproduced on an RTX 4070 Laptop),
/// hundreds a frame even with a budget of ten minutes, and the character's
/// head, drawn by a pass the title runs once, was missing for the whole run
/// (8 runs of 8). With the frame's waits ending at one deadline (an earlier
/// form of this count, from the frame's first wait) the head was drawn on 2
/// first starts of 2, and missing on the one with this switch off (RTX
/// 3090). Only with the shared budget: no effect with
/// `LEONIDA_PIPELINE_WAIT_SHARED=0`. On by default;
/// `LEONIDA_PIPELINE_WAIT_DEADLINE=0` reserves the frame's budget as before
/// (only the frame's: a pipeline's own budget is counted in real time in every
/// mode, [`wait_once`]; with `LEONIDA_AB`, on and off while the title runs).
fn deadline_on() -> bool {
    crate::toggled!("LEONIDA_PIPELINE_WAIT_DEADLINE")
}

/// LOCAL (the problem of fxceless issue #1181): whether one pipeline is
/// waited for at most one budget over the whole run, not one budget every
/// frame. A pipeline whose make takes longer than the budget (a driver
/// compile of tens of seconds, or one that never ends) otherwise cost the
/// whole budget in every frame in which a draw asked for it: with
/// `LEONIDA_PIPELINE_WAIT_MS=10000` the picture stood still while the thing
/// drawn with it was in view, and moved again when the camera turned away.
/// After its budget its draws are dropped until it is made, as with any
/// pipeline past the frame's budget. The time is counted once over the
/// threads that wait for it at the same time ([`Waited`]): counted per
/// thread, a pass the title runs once that several threads waited for
/// together ran out of its budget early (13 such pipelines on a first start,
/// some reported two or three times at the same millisecond). So it is in
/// every sharing of the frame's budget ([`Sharing`]). On by default;
/// `LEONIDA_PIPELINE_WAIT_ONCE=0` waits as before.
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PIPELINE_WAIT_ONCE").is_none_or(|v| v != "0"))
}

/// How the threads recording a frame share its budget ([`wait`]). Only the
/// frame's budget: a pipeline's own is counted in real time in every case
/// ([`wait_once`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sharing {
    /// The frame's waits counted once ([`deadline_on`]).
    Deadline,
    /// A thread takes what is left and gives back what it did not use
    /// (`LEONIDA_PIPELINE_WAIT_DEADLINE=0`).
    Reserved,
    /// A budget per thread, counted as each wait ends
    /// (`LEONIDA_PIPELINE_WAIT_SHARED=0`).
    PerThread,
}

/// The sharing that the switches give: `shared` ([`shared_budget`]), and
/// `deadline` ([`deadline_on`]), which counts only with the shared budget.
fn sharing_from(shared: bool, deadline: bool) -> Sharing {
    match (shared, deadline) {
        (false, _) => Sharing::PerThread,
        (true, true) => Sharing::Deadline,
        (true, false) => Sharing::Reserved,
    }
}

/// The time waited by threads that may wait at the same time, counted once:
/// what passed while at least one of them waited. The count takes the begins
/// and ends in the order it is told them, so their times must be read in that
/// order: under its lock ([`wait_with`]). A time older than the latest it
/// has seen is taken as that latest: an end gives back nothing counted, and a
/// begin counts nothing twice.
struct Waited {
    /// Over the waits that have ended.
    spent: Duration,
    /// Waits under way, and since when one has been.
    waiting: u32,
    since: Option<Instant>,
    /// The latest time a wait began or ended at.
    last: Option<Instant>,
}

impl Waited {
    const fn new() -> Self {
        Self {
            spent: Duration::ZERO,
            waiting: 0,
            since: None,
            last: None,
        }
    }

    /// What has been waited by `now`.
    fn at(&self, now: Instant) -> Duration {
        self.spent + self.since.map_or(Duration::ZERO, |since| now.saturating_duration_since(since))
    }

    /// `now`, or the latest time seen if that is later; the latest time seen
    /// from then on.
    fn seen(&mut self, now: Instant) -> Instant {
        let now = self.last.map_or(now, |last| last.max(now));
        self.last = Some(now);
        now
    }

    /// A wait begins at `now`.
    fn begin(&mut self, now: Instant) {
        let now = self.seen(now);
        if self.waiting == 0 {
            self.since = Some(now);
        }
        self.waiting += 1;
    }

    /// A wait ends at `now`.
    fn end(&mut self, now: Instant) {
        debug_assert!(self.waiting > 0, "a wait ended that had not begun");
        let now = self.seen(now);
        self.waiting = self.waiting.saturating_sub(1);
        if self.waiting == 0
            && let Some(since) = self.since.take()
        {
            self.spent += now.saturating_duration_since(since);
        }
    }
}

/// What a frame has waited for pipelines, of one [`Class`].
struct FrameWait {
    /// The frame it is of.
    frame: u64,
    /// What threads took or were charged ([`Sharing::Reserved`],
    /// [`Sharing::PerThread`]).
    spent: Duration,
    /// Its waits, counted once ([`Sharing::Deadline`]).
    waited: Waited,
}

impl FrameWait {
    const fn new(frame: u64) -> Self {
        Self {
            frame,
            spent: Duration::ZERO,
            waited: Waited::new(),
        }
    }

    /// How long a thread recording frame `frame` may wait from `now` (at most
    /// `own`, and within the frame's `budget` as `sharing` counts it), and
    /// the frame whose waits it joins ([`FrameWait::give_back`]).
    fn take(
        &mut self,
        frame: u64,
        now: Instant,
        budget: Duration,
        own: Duration,
        sharing: Sharing,
    ) -> (Duration, u64) {
        if frame > self.frame {
            *self = Self::new(frame);
        }
        let left = match sharing {
            // Recording threads sample the frame before taking the lock: one
            // still on an older frame waits now, in the newer frame's time, so
            // it joins that frame's waits (and opens no budget of its own).
            Sharing::Deadline => budget.saturating_sub(self.waited.at(now)),
            _ if frame < self.frame => return (Duration::ZERO, frame),
            _ => budget.saturating_sub(self.spent),
        }
        .min(own);
        match sharing {
            Sharing::Deadline if !left.is_zero() => self.waited.begin(now),
            Sharing::Reserved => self.spent += left,
            _ => {}
        }
        (left, self.frame)
    }

    /// A wait in the waits of frame `joined` that [`FrameWait::take`] gave
    /// `left` ended at `now`, after `waited`.
    fn give_back(
        &mut self,
        joined: u64,
        now: Instant,
        left: Duration,
        waited: Duration,
        sharing: Sharing,
    ) {
        // A frame that began meanwhile has its own budget.
        if self.frame != joined {
            return;
        }
        match sharing {
            Sharing::Deadline => self.waited.end(now),
            Sharing::Reserved => {
                self.spent = self.spent.saturating_sub(left.saturating_sub(waited));
            }
            Sharing::PerThread => self.spent += waited,
        }
    }
}

/// Which budget of the frame a pipeline's waits count against.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    World = 0,
    /// Passes over the screen, while they go first ([`screens_first`]).
    Screen = 1,
}

fn class_of(p: &Pending, screens_first: bool) -> Class {
    if p.screen && screens_first {
        Class::Screen
    } else {
        Class::World
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    // The frame each budget belongs to, and what was waited of it.
    static WAITS: [Mutex<FrameWait>; 2] = [const { Mutex::new(FrameWait::new(0)) }; 2];
    static TOLD: AtomicBool = AtomicBool::new(false);
    let class = class_of(p, screens_first());
    let budget = match class {
        Class::Screen => screen_budget(),
        Class::World => wait_budget(),
    };
    let sharing = sharing_from(shared_budget(), deadline_on());
    if !TOLD.load(Ordering::Relaxed) && !TOLD.swap(true, Ordering::Relaxed) {
        tracing::info!(
            ?sharing,
            ms = wait_budget().as_millis() as u64,
            screen_ms = screen_budget().as_millis() as u64,
            once = wait_once(),
            "how frames wait for host pipelines not made yet, as at the first wait (LEONIDA_AB can change it later; Deadline: the waits of a frame counted once; Reserved: LEONIDA_PIPELINE_WAIT_DEADLINE=0; PerThread: LEONIDA_PIPELINE_WAIT_SHARED=0)"
        );
    }
    wait_in(p, frame, &WAITS[class as usize], &QUEUE, budget, sharing, class == Class::Screen);
}

/// [`wait`], with the waits `waits` of the frame's budget `budget` (that of
/// the passes over the screen if `screen`), and the `queue` in which `p` is
/// moved forward.
fn wait_in(
    p: &Pending,
    frame: u64,
    waits: &Mutex<FrameWait>,
    queue: &Mutex<Queue>,
    budget: Duration,
    sharing: Sharing,
    screen: bool,
) {
    wait_with(p, frame, waits, budget, sharing, screen, &Real { p, queue });
}

/// What [`wait_with`] reads the time from and waits with: in the title, the
/// clock and [`until_made`] ([`Real`]).
trait Waiting {
    /// The time now.
    fn now(&self) -> Instant;
    /// Waits up to `left` for the pipeline to be made; how long it took.
    fn until_made(&self, left: Duration) -> Duration;
}

/// The title's [`Waiting`]: the clock, and the wait for `p`, moved forward
/// in `queue`.
struct Real<'a> {
    p: &'a Pending,
    queue: &'a Mutex<Queue>,
}

impl Waiting for Real<'_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn until_made(&self, left: Duration) -> Duration {
        until_made(self.p, left, self.queue)
    }
}

/// [`wait_in`], with the time and the wait of `how`.
fn wait_with(
    p: &Pending,
    frame: u64,
    waits: &Mutex<FrameWait>,
    budget: Duration,
    sharing: Sharing,
    screen: bool,
    how: &impl Waiting,
) {
    if budget.is_zero() {
        return;
    }
    let once = wait_once();
    // LOCAL: what is left of this pipeline's own budget ([`wait_once`]).
    let own = if once {
        budget.saturating_sub(billed(p, how.now()))
    } else {
        Duration::MAX
    };
    if own.is_zero() {
        return;
    }
    // Each begin and end is timed under the lock of the count it goes into
    // ([`Waited`]), so that the count is told them in the order of their
    // times. Read before the lock, a time could be told after a later one (the
    // thread stopped in between), and an end then gave back time others had
    // waited. A wait counts until its end is timed.
    let (left, joined) = {
        let mut frame_waits = waits.lock().unwrap_or_else(|e| e.into_inner());
        frame_waits.take(frame, how.now(), budget, own, sharing)
    };
    if left.is_zero() {
        return;
    }
    if once {
        let mut charged = p.waits.lock().unwrap_or_else(|e| e.into_inner());
        charged.begin(how.now());
    }
    let took = how.until_made(left);
    let waited = took.min(left);
    // Told by the wait that ends the last one under way, once past the budget.
    let past = once && {
        let mut charged = p.waits.lock().unwrap_or_else(|e| e.into_inner());
        let before = charged.spent;
        charged.end(how.now());
        before < budget && charged.spent >= budget
    };
    {
        let mut frame_waits = waits.lock().unwrap_or_else(|e| e.into_inner());
        frame_waits.give_back(joined, how.now(), left, waited, sharing);
    }
    if past && p.made.get().is_none() {
        tracing::info!(
            shaders = ?p.shaders,
            ms = budget.as_millis() as u64,
            "a pipeline not made within its wait: its draws are dropped until it is (LEONIDA_PIPELINE_WAIT_ONCE=0: waited for every frame)"
        );
    }
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (LEONIDA_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, took.as_micros() as u64);
}

/// What `p` has been waited for by `now` ([`wait_once`]).
fn billed(p: &Pending, now: Instant) -> Duration {
    p.waits.lock().unwrap_or_else(|e| e.into_inner()).at(now)
}

/// Waits up to `left` for `p` to be made, moved in `queue` before the others
/// asked for first ([`await_first`]); how long it took.
fn until_made(p: &Pending, left: Duration, queue: &Mutex<Queue>) -> Duration {
    // Before the promotion: the queue's lock it may wait for is part of this
    // wait, not on top of it.
    let started = Instant::now();
    if await_first() {
        promote_in(queue, p);
    }
    p.completion.wait(started, left, || p.made.get().is_some());
    started.elapsed()
}

/// Whether a pipeline a frame waits for goes before the others asked for
/// ([`AWAITED`]). A draw's pipeline went to the back of the queue: on the
/// first visit to the world about 1,700 were queued at once (562 of them took
/// over a second each), and with the launcher's 10 s budget every frame waited
/// its whole budget for one that a thousand others stood before, then dropped
/// its draws anyway: 0.35 fps for three and a half minutes (RTX 3080, 8
/// workers). On by default; `LEONIDA_PIPELINE_AWAIT_FIRST=0`: in the order
/// asked, as before.
fn await_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PIPELINE_AWAIT_FIRST").is_none_or(|v| v != "0"))
}

/// Moves `p`, asked for and not taken by a worker yet, to the front of its
/// list in `queue` as a frame begins to wait for it. (A frame waiting again
/// for one already moved or being made does not take the lock.)
fn promote_in(queue: &Mutex<Queue>, p: &Pending) {
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        queue.lock().unwrap_or_else(|e| e.into_inner()).promote(p);
    }
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
/// Requested, and a frame waits for it: at the front of its list, after
/// those awaited before it ([`Queue::promote`]).
const AWAITED: u8 = 3;
const MAKING: u8 = 4;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `LEONIDA_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("LEONIDA_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            (configured_workers() / 4).max(1)
        }
    })
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// Moves `p` from its place among those asked for to the front, after
    /// those awaited before it; whether it moved (not if a worker has it, it
    /// is not asked for, or it was moved already). Behind the earlier ones,
    /// not before them: with the shared budget their frames' waits have run
    /// out, but taking them in turn keeps any from waiting forever. It does
    /// not stop a make a worker has begun: the next free worker takes it.
    fn promote(&mut self, p: &Pending) -> bool {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED {
            return false;
        }
        let list = if p.screen && screens_first() {
            &mut self.screen
        } else {
            &mut self.requested
        };
        let Some(at) = list.iter().position(|q| std::ptr::eq(Arc::as_ptr(q), p)) else {
            return false;
        };
        let Some(q) = list.remove(at) else {
            return false;
        };
        q.queue_state.store(AWAITED, Ordering::Relaxed);
        let front = list
            .iter()
            .position(|q| q.queue_state.load(Ordering::Relaxed) != AWAITED)
            .unwrap_or(list.len());
        list.insert(front, q);
        true
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = self.screen.pop_front();
        if p.is_none() && !screens_only {
            p = self.requested.pop_front().or_else(|| unclaimed(&mut self.early));
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop(screens_only, slow_limit()) {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: `asked` (`LEONIDA_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn configured_workers() -> usize {
    static COUNT: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        worker_count_for(
            std::env::var("LEONIDA_PIPELINE_WORKERS").ok().and_then(|v| v.trim().parse().ok()),
            std::thread::available_parallelism().map_or(2, |n| n.get()),
            crate::residency::limited_host_ram(),
        )
    });
    *COUNT
}

fn worker_count_for(asked: Option<usize>, processors: usize, limited_ram: bool) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// Starts the workers ([`configured_workers`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = configured_workers();
        tracing::info!(workers, "pipeline workers");
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        guard::start(worker_lost);
        for i in 0..workers + screens {
            let slot = guard::next_slot();
            if spawn_worker(slot, i >= workers) {
                running = true;
            }
        }
        running
    })
}

/// Starts one worker: one for passes over the screen alone, or one of the
/// others. The guard gives it a slot, and another worker takes its place if
/// the driver's compiler crashes under it ([`worker_lost`]).
fn spawn_worker(slot: usize, screens_only: bool) -> bool {
    let spawned = std::thread::Builder::new()
        .name(format!("leonida-pipelines-{slot}"))
        .spawn(move || {
            use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST};
            guard::attach(slot);
            // Workers run at normal priority while a caller waits; otherwise general workers
            // run at lowest (`LEONIDA_PIPELINE_LOWEST=0`: below normal instead).
            let lowest = !screens_only && std::env::var_os("LEONIDA_PIPELINE_LOWEST").is_none_or(|v| v != "0");
            let base = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
            completion::set_current(base);
            loop {
                let p = next(screens_only);
                p.completion.build(base, || {
                    // (If the compiler crashes in here this thread never
                    // returns: `worker_lost` does what follows for it.)
                    let _compile = guard::Compile::begin(slot, &p, screens_only);
                    p.make();
                });
                if p.was_slow.load(Ordering::Relaxed) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.slow_now -= 1;
                    AVAILABLE.notify_all();
                }
                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                    drained();
                } else {
                    super::library::save(false);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// The worker at `slot` is gone with the pipeline it was making: the
/// driver's compiler crashed on it. [`guard`] names the pipeline in
/// `warm-bad.txt`, the claim it held is given back and its waiters hear it
/// has none, the counts the worker held are given back, and another worker
/// takes its place.
///
/// It takes no lock the parked worker could hold: the claim is the atomic
/// ([`Pending::release_claim`]), the waiters' mutex is only taken after a
/// build returns ([`Pending::built`]), per-pipeline frame waiters are woken
/// through [`completion::Completion::notify`] (`build` drops its mutex before
/// [`guard::Compile::begin`] and the handler excludes our own image), the
/// pipeline library is not saved (a worker may crash inside a library call),
/// and the queue lock below is not held while a pipeline is made ([`next`]
/// lets it go first).
fn worker_lost(slot: usize, p: Arc<Pending>, screens_only: bool) {
    let (address, rip) = guard::fault(slot);
    tracing::error!(
        pipeline = %p.key,
        shaders = ?p.shaders,
        rip = %format!("{rip:#x}"),
        address = %format!("{address:#x}"),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced"
    );
    if p.claim.load(Ordering::Acquire) == slot + 1 {
        guard::note_bad(&p.key, &format!("ended the compiler in a run: {:?}", p.shaders));
        // The claim stays with the parked worker until the pipeline is final:
        // a waiter that claimed it in between would win the `set` below and
        // its pipeline would be dropped.
        if p.made.set(None).is_ok() {
            p.completion.notify();
        }
        p.release_claim(slot);
    } else {
        tracing::warn!(
            pipeline = %p.key,
            "the compiler crashed under a worker that was not building this pipeline: it is not named bad"
        );
    }
    if p.was_slow.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now = queue.slow_now.saturating_sub(1);
        AVAILABLE.notify_all();
    }
    WAITING.fetch_sub(1, Ordering::Relaxed);
    // (No save here: the library's locks may be the parked worker's, and the
    // next pipeline made saves anyway.)
    if !spawn_worker(slot, screens_only) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// A pipeline no worker will make (taken, as by a worker that does not
    /// finish): a wait for it runs to its end.
    fn never_made() -> Arc<Pending> {
        let p = Pending::new(Vec::new(), None);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Arc::new(p)
    }

    /// Waits until a thread waits in `waits` (failing past ten seconds).
    fn until_waiting(waits: &Mutex<FrameWait>) {
        let began = Instant::now();
        while waits.lock().unwrap().waited.waiting == 0 {
            assert!(began.elapsed() < Duration::from_secs(10), "no thread began to wait");
            std::thread::yield_now();
        }
    }

    /// With both switches at their default (on) the waits of a frame count
    /// once; `LEONIDA_PIPELINE_WAIT_DEADLINE=0` reserves, and
    /// `LEONIDA_PIPELINE_WAIT_SHARED=0` counts per thread whatever the other.
    #[test]
    fn the_switches_choose_how_a_frame_shares_its_budget() {
        assert_eq!(sharing_from(true, true), Sharing::Deadline);
        assert_eq!(sharing_from(true, false), Sharing::Reserved);
        assert_eq!(sharing_from(false, true), Sharing::PerThread);
        assert_eq!(sharing_from(false, false), Sharing::PerThread);
    }

    /// Waits at the same time count once: what passed while one at least
    /// was under way.
    #[test]
    fn waits_at_the_same_time_count_once() {
        let t0 = Instant::now();
        let at = |n| t0 + ms(n);
        let mut w = Waited::new();
        w.begin(at(0));
        w.begin(at(50));
        assert_eq!(w.at(at(100)), ms(100));
        w.end(at(200));
        assert_eq!(w.at(at(250)), ms(250), "one still waits");
        w.end(at(300));
        assert_eq!(w.at(at(900)), ms(300), "none waits: the time does not count");
        w.begin(at(1000));
        w.end(at(1100));
        assert_eq!((w.at(at(2000)), w.waiting), (ms(400), 0));
    }

    /// Threads recording one frame wait to one deadline while their waits
    /// overlap: the second to wait is left what is left of the first's, not
    /// nothing (the reservation gave the first all of the budget) and not a
    /// budget of its own.
    #[test]
    fn threads_of_a_frame_wait_to_one_deadline() {
        let (budget, t0) = (ms(500), Instant::now());
        let mut w = FrameWait::new(0);
        let take =
            |w: &mut FrameWait, at, own| w.take(42, t0 + ms(at), budget, own, Sharing::Deadline);
        assert_eq!(take(&mut w, 0, budget), (budget, 42));
        assert_eq!(take(&mut w, 100, budget), (ms(400), 42));
        // Its own budget ([`wait_once`]) still holds a thread back.
        assert_eq!(take(&mut w, 100, ms(50)), (ms(50), 42));
        // The first ends early: the others wait on, and so does the count.
        w.give_back(42, t0 + ms(150), budget, ms(150), Sharing::Deadline);
        assert_eq!(take(&mut w, 200, budget), (ms(300), 42));
        assert_eq!(take(&mut w, 600, budget), (Duration::ZERO, 42));
    }

    /// The time a thread records between two waits is not counted: only
    /// that during which one thread at least waited.
    #[test]
    fn the_time_between_waits_is_not_counted() {
        let (budget, t0) = (ms(500), Instant::now());
        let mut w = FrameWait::new(0);
        let at = |n| t0 + ms(n);
        assert_eq!(w.take(42, at(0), budget, budget, Sharing::Deadline), (budget, 42));
        w.give_back(42, at(100), budget, ms(100), Sharing::Deadline);
        assert_eq!(w.take(42, at(1100), budget, budget, Sharing::Deadline), (ms(400), 42));
        w.give_back(42, at(1500), ms(400), ms(400), Sharing::Deadline);
        assert_eq!(w.take(42, at(1600), budget, budget, Sharing::Deadline), (Duration::ZERO, 42));
    }

    /// andrew-ai's case (review of pull request 3000) on the count itself: A
    /// waits 0-20 ms, B 10-85 ms, and A's end is told after B's. What has been
    /// waited is what passed while one at least waited, 85 ms, whatever the
    /// order the ends are told in: an end older than the latest time the count
    /// has seen gives back nothing.
    #[test]
    fn an_older_end_gives_back_nothing() {
        let t0 = Instant::now();
        let at = |n| t0 + ms(n);
        let mut w = Waited::new();
        w.begin(at(0));
        w.begin(at(10));
        w.end(at(85));
        w.end(at(20));
        assert_eq!((w.at(at(86)), w.waiting), (ms(85), 0), "85 ms were waited");
    }

    /// Nor is a time counted twice: a wait told to begin at a time older than
    /// the latest the count has seen begins at that latest. (With the times
    /// read under the count's lock, a begin is never older: a guard only.)
    #[test]
    fn an_older_begin_counts_no_time_twice() {
        let t0 = Instant::now();
        let at = |n| t0 + ms(n);
        let mut w = Waited::new();
        w.begin(at(0));
        w.end(at(85));
        w.begin(at(50));
        w.end(at(95));
        assert_eq!(w.at(at(100)), ms(95), "waited 0-85 and 50-95: 95 ms");
    }

    /// An end older than a begin told before it is taken at that begin: A
    /// begins at 0 and B at 50, and their ends come with older times, 30 and
    /// 40. Waited: 0-50.
    #[test]
    fn an_end_older_than_a_begin_gives_back_nothing() {
        let t0 = Instant::now();
        let at = |n| t0 + ms(n);
        let mut w = Waited::new();
        w.begin(at(0));
        w.begin(at(50));
        w.end(at(30));
        w.end(at(40));
        assert_eq!((w.at(at(60)), w.waiting), (ms(50), 0));
    }

    /// andrew-ai's case through the frame's count: B's end at 85 ms told before
    /// A's at 20, a wait that begins at 86 ms is left 15 ms of 100, not 80.
    #[test]
    fn an_older_end_gives_back_nothing_to_the_frame() {
        let (budget, t0) = (ms(100), Instant::now());
        let at = |n| t0 + ms(n);
        let mut w = FrameWait::new(0);
        let take = |w: &mut FrameWait, n| w.take(9, at(n), budget, budget, Sharing::Deadline);
        assert_eq!(take(&mut w, 0), (budget, 9));
        assert_eq!(take(&mut w, 10), (ms(90), 9));
        w.give_back(9, at(85), ms(90), ms(75), Sharing::Deadline);
        w.give_back(9, at(20), budget, ms(20), Sharing::Deadline);
        assert_eq!(take(&mut w, 86), (ms(15), 9));
    }

    /// The same through a pipeline's own count ([`wait_once`]): charged 85 ms,
    /// not 20.
    #[test]
    fn an_older_end_gives_back_nothing_to_the_pipeline() {
        let (p, t0) = (never_made(), Instant::now());
        let at = |n| t0 + ms(n);
        {
            let mut w = p.waits.lock().unwrap();
            w.begin(at(0));
            w.begin(at(10));
            w.end(at(85));
            w.end(at(20));
        }
        assert_eq!(billed(&p, at(86)), ms(85));
    }

    /// A thread that sampled an older frame before taking the lock does not
    /// open that frame's budget again (pull request 2601), and joins the
    /// newer frame's waits instead of not waiting at all: it waits now, in
    /// the newer frame's time.
    #[test]
    fn older_frames_cannot_reopen_a_pipeline_wait_budget() {
        let (budget, t0) = (ms(500), Instant::now());
        let mut w = FrameWait::new(0);
        let take = |w: &mut FrameWait, frame, at| {
            w.take(frame, t0 + ms(at), budget, budget, Sharing::Deadline)
        };
        assert_eq!(take(&mut w, 42, 0), (budget, 42));
        assert_eq!(take(&mut w, 41, 100), (ms(400), 42));
        assert_eq!(take(&mut w, 42, 200), (ms(300), 42));
        // The next frame has a budget of its own; a thread still on the one
        // before joins it, and what ends in the frame before leaves it be.
        assert_eq!(take(&mut w, 43, 300), (budget, 43));
        assert_eq!(take(&mut w, 42, 400), (ms(400), 43));
        w.give_back(42, t0 + ms(450), ms(400), ms(350), Sharing::Deadline);
        assert_eq!(w.waited.waiting, 2);
    }

    /// `LEONIDA_PIPELINE_WAIT_DEADLINE=0` and `LEONIDA_PIPELINE_WAIT_SHARED=0`
    /// count the frame's budget as before.
    #[test]
    fn the_switches_off_count_the_budget_as_before() {
        let (budget, t0) = (ms(500), Instant::now());
        for sharing in [Sharing::Reserved, Sharing::PerThread] {
            let mut w = FrameWait::new(0);
            assert_eq!(w.take(42, t0, budget, budget, sharing).0, budget);
            if sharing == Sharing::PerThread {
                // Without a reservation, the wait is charged when it finishes.
                w.give_back(42, t0, budget, budget, sharing);
            }
            assert_eq!(w.take(41, t0, budget, budget, sharing).0, Duration::ZERO);
            assert_eq!(w.take(42, t0, budget, budget, sharing).0, Duration::ZERO);
            assert_eq!(w.take(43, t0, budget, budget, sharing).0, budget);
        }
        // The reservation gives back what a wait did not use.
        let mut w = FrameWait::new(0);
        assert_eq!(w.take(7, t0, budget, budget, Sharing::Reserved).0, budget);
        w.give_back(7, t0, budget, ms(100), Sharing::Reserved);
        assert_eq!(w.take(7, t0, budget, budget, Sharing::Reserved).0, ms(400));
    }

    /// Two threads of one frame wait at once for pipelines not made: both
    /// wait, the second to the first's deadline, so that the frame waits its
    /// budget once.
    #[test]
    fn overlapping_waits_cost_the_frame_its_budget_once() {
        let budget = ms(600);
        let (waits, queue) = (Mutex::new(FrameWait::new(0)), Mutex::new(Queue::new()));
        let (a, b) = (never_made(), never_made());
        let began = Instant::now();
        let (first, second) = std::thread::scope(|s| {
            let first = s.spawn(|| {
                let t = Instant::now();
                wait_in(&a, 9, &waits, &queue, budget, Sharing::Deadline, false);
                t.elapsed()
            });
            until_waiting(&waits);
            std::thread::sleep(ms(200));
            let t = Instant::now();
            wait_in(&b, 9, &waits, &queue, budget, Sharing::Deadline, false);
            let second = t.elapsed();
            (first.join().unwrap(), second)
        });
        let together = began.elapsed();
        assert!(first >= budget, "the first waits the budget: {first:?}");
        assert!(second >= ms(100), "the second is not left with nothing: {second:?}");
        assert!(second < ms(500), "the second waits to the first's deadline: {second:?}");
        assert!(together < budget + ms(300), "the frame waits its budget once: {together:?}");
    }

    /// A pipeline that two threads wait for together is charged the time it
    /// was waited for once ([`wait_once`]), not the threads' time added up.
    #[test]
    fn a_pipeline_is_charged_the_time_it_was_waited_for_once() {
        let budget = ms(300);
        let (waits, queue) = (Mutex::new(FrameWait::new(0)), Mutex::new(Queue::new()));
        let p = never_made();
        std::thread::scope(|s| {
            let first =
                s.spawn(|| wait_in(&p, 9, &waits, &queue, budget, Sharing::Deadline, false));
            until_waiting(&waits);
            wait_in(&p, 9, &waits, &queue, budget, Sharing::Deadline, false);
            first.join().unwrap();
        });
        let charged = billed(&p, Instant::now());
        let once = budget..budget + ms(150);
        assert!(once.contains(&charged), "charged {charged:?} for {budget:?}");
    }

    /// The time two threads, [`A`] and [`B`], read in [`wait_with`], and when
    /// their waits end: as the test says. A is stopped once, as the system may
    /// stop a thread anywhere, where the test says ([`Stop`]), until the test
    /// lets it go.
    struct Script {
        t0: Instant,
        scene: Mutex<Scene>,
        moved: Condvar,
    }

    #[derive(Default)]
    struct Scene {
        /// The time, in ms from `t0`.
        now: u64,
        /// What each thread's wait was left, once it waits; whether it may end.
        left: [Option<Duration>; 2],
        ends: [bool; 2],
        /// A is stopped; it may go on.
        stopped: bool,
        go: bool,
    }

    const A: usize = 0;
    const B: usize = 1;

    impl Script {
        fn new() -> Self {
            Self {
                t0: Instant::now(),
                scene: Mutex::new(Scene::default()),
                moved: Condvar::new(),
            }
        }

        fn at(&self, n: u64) -> Instant {
            self.t0 + ms(n)
        }

        fn change(&self, f: impl FnOnce(&mut Scene)) {
            f(&mut self.scene.lock().unwrap());
            self.moved.notify_all();
        }

        fn set(&self, n: u64) {
            self.change(|s| s.now = n);
        }

        /// Waits until `holds` of the scene, for at most `limit`; whether it did.
        fn within(&self, limit: Duration, holds: impl Fn(&Scene) -> bool) -> bool {
            let began = Instant::now();
            let mut scene = self.scene.lock().unwrap();
            while !holds(&scene) {
                let rest = limit.saturating_sub(began.elapsed());
                if rest.is_zero() {
                    return false;
                }
                scene = self.moved.wait_timeout(scene, rest).unwrap().0;
            }
            true
        }

        /// As [`Script::within`], failing past ten seconds.
        fn until(&self, what: &str, holds: impl Fn(&Scene) -> bool) {
            assert!(self.within(Duration::from_secs(10), holds), "{what}");
        }

        /// A is stopped until the test lets it go, for at most `limit`.
        fn stop(&self, limit: Duration) {
            self.change(|s| s.stopped = true);
            self.within(limit, |s| s.go);
        }
    }

    /// Where A is stopped after its wait: just after it reads the time for the
    /// end of the frame's count, or of the pipeline's own, or as soon as its
    /// wait ends, before it reads the time at all.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stop {
        Frame,
        Pipeline,
        Wait,
    }

    /// A thread of the [`Script`] waiting for `p` in the frame's waits `waits`.
    struct Actor<'a> {
        script: &'a Script,
        who: usize,
        stop: Stop,
        p: &'a Pending,
        waits: &'a Mutex<FrameWait>,
        /// Its wait has ended; A has been stopped.
        ended: Cell<bool>,
        stopped: Cell<bool>,
    }

    impl Waiting for Actor<'_> {
        fn now(&self) -> Instant {
            let script = self.script;
            let now = script.at(script.scene.lock().unwrap().now);
            // The reading that times the end A is stopped at: its first after
            // its wait that is either under that count's lock or under no lock
            // of either count. (B holds neither when A reads, in every script:
            // `try_lock` cannot tell A's lock from B's.)
            if self.who == A && self.ended.get() && !self.stopped.get() && self.stop != Stop::Wait {
                let frame = self.waits.try_lock().is_err();
                let pipeline = self.p.waits.try_lock().is_err();
                let about = match self.stop {
                    Stop::Frame => frame,
                    _ => pipeline,
                };
                if about || !(frame || pipeline) {
                    self.stopped.set(true);
                    // Holding the lock, A goes on alone after a while: B
                    // cannot go on behind it. Holding none, it waits for the
                    // test.
                    let limit = if about {
                        ms(500)
                    } else {
                        Duration::from_secs(10)
                    };
                    script.stop(limit);
                }
            }
            now
        }

        fn until_made(&self, left: Duration) -> Duration {
            let script = self.script;
            let began = script.scene.lock().unwrap().now;
            script.change(|s| s.left[self.who] = Some(left));
            script.until("the test ends the wait", |s| s.ends[self.who]);
            self.ended.set(true);
            if self.who == A && self.stop == Stop::Wait {
                self.stopped.set(true);
                script.stop(Duration::from_secs(10));
            }
            ms(script.scene.lock().unwrap().now - began)
        }
    }

    /// Thread `who` of `script` waits for `p` in `waits`, frame 9, budget
    /// 100 ms, the frame's waits counted once (and a pipeline's own budget
    /// counted, as by default: `LEONIDA_PIPELINE_WAIT_ONCE` unset).
    fn act(script: &Script, who: usize, stop: Stop, p: &Pending, waits: &Mutex<FrameWait>) {
        let actor = Actor {
            script,
            who,
            stop,
            p,
            waits,
            ended: Cell::new(false),
            stopped: Cell::new(false),
        };
        wait_with(p, 9, waits, ms(100), Sharing::Deadline, false, &actor);
    }

    /// andrew-ai's case through [`wait_with`]: A waits 0-20 ms and B 10-85 ms,
    /// and A, stopped where `stop` says, goes on after B has ended (or, holding
    /// the lock B waits for, before). Read before the lock, A's time of 20 ms
    /// was told after B's 85 and gave back B's time.
    fn a_wait_told_after_a_later_one(
        stop: Stop,
        a: (&Pending, &Mutex<FrameWait>),
        b: (&Pending, &Mutex<FrameWait>),
    ) -> Script {
        let script = Script::new();
        std::thread::scope(|s| {
            let first = s.spawn(|| act(&script, A, stop, a.0, a.1));
            script.until("A waits", |s| s.left[A].is_some());
            script.set(10);
            let second = s.spawn(|| act(&script, B, stop, b.0, b.1));
            script.until("B waits", |s| s.left[B].is_some());
            script.set(20);
            script.change(|s| s.ends[A] = true);
            script.until("A is stopped", |s| s.stopped);
            script.set(85);
            script.change(|s| s.ends[B] = true);
            second.join().unwrap();
            script.change(|s| s.go = true);
            first.join().unwrap();
        });
        script
    }

    #[test]
    fn an_end_told_late_gives_back_nothing_to_the_frame() {
        let waits = Mutex::new(FrameWait::new(0));
        let (pa, pb) = (never_made(), never_made());
        let script = a_wait_told_after_a_later_one(Stop::Frame, (&pa, &waits), (&pb, &waits));
        let left = waits
            .lock()
            .unwrap()
            .take(9, script.at(86), ms(100), ms(100), Sharing::Deadline)
            .0;
        assert_eq!(left, ms(15), "the frame's waits lasted 85 ms of its 100");
    }

    #[test]
    fn an_end_told_late_gives_back_nothing_to_the_pipeline() {
        let (wa, wb) = (Mutex::new(FrameWait::new(0)), Mutex::new(FrameWait::new(0)));
        let p = never_made();
        let script = a_wait_told_after_a_later_one(Stop::Pipeline, (&p, &wa), (&p, &wb));
        assert_eq!(
            billed(&p, script.at(86)),
            ms(85),
            "the pipeline was waited for 85 ms"
        );
    }

    /// merzleckeier's case through [`wait_with`]: A waits 0-10 ms and is
    /// stopped where `stop` says; B begins to wait at 40 ms, A goes on (or,
    /// holding the lock B waits for, has gone on before), B ends at 50.
    fn a_wait_told_after_the_next_began(
        stop: Stop,
        a: (&Pending, &Mutex<FrameWait>),
        b: (&Pending, &Mutex<FrameWait>),
    ) -> Script {
        let script = Script::new();
        std::thread::scope(|s| {
            let first = s.spawn(|| act(&script, A, stop, a.0, a.1));
            script.until("A waits", |s| s.left[A].is_some());
            script.set(10);
            script.change(|s| s.ends[A] = true);
            script.until("A is stopped", |s| s.stopped);
            script.set(40);
            let second = s.spawn(|| act(&script, B, stop, b.0, b.1));
            script.until("B waits", |s| s.left[B].is_some());
            script.change(|s| s.go = true);
            first.join().unwrap();
            script.set(50);
            script.change(|s| s.ends[B] = true);
            second.join().unwrap();
        });
        script
    }

    /// An end, once timed, is counted before a begin timed later: read under
    /// the frame's lock, A's 10 ms is counted before B begins at 40, which is
    /// left 90 ms, and 80 are left after both. Read before the lock, A's time
    /// was told after B's begin: A was taken to wait still, B was left 60 ms,
    /// and the 30 ms between the waits were counted (50 left).
    #[test]
    fn an_end_timed_before_a_begin_is_counted_before_it_in_the_frame() {
        let waits = Mutex::new(FrameWait::new(0));
        let (pa, pb) = (never_made(), never_made());
        let script = a_wait_told_after_the_next_began(Stop::Frame, (&pa, &waits), (&pb, &waits));
        let given = script.scene.lock().unwrap().left[B];
        let left = waits
            .lock()
            .unwrap()
            .take(9, script.at(51), ms(100), ms(100), Sharing::Deadline)
            .0;
        assert_eq!(
            (given, left),
            (Some(ms(90)), ms(80)),
            "B left 90 ms at 40; 80 left after both"
        );
    }

    /// The same for a pipeline both wait for: B is left 90 ms of its budget,
    /// and the pipeline is charged 20, not 60 and 50.
    #[test]
    fn an_end_timed_before_a_begin_is_counted_before_it_in_the_pipeline() {
        let (wa, wb) = (Mutex::new(FrameWait::new(0)), Mutex::new(FrameWait::new(0)));
        let p = never_made();
        let script = a_wait_told_after_the_next_began(Stop::Pipeline, (&p, &wa), (&p, &wb));
        let given = script.scene.lock().unwrap().left[B];
        assert_eq!(
            (given, billed(&p, script.at(51))),
            (Some(ms(90)), ms(20)),
            "B left 90 ms at 40; 20 charged"
        );
    }

    /// What is left by design: a wait counts until its end is timed. A stopped
    /// as its wait ends, before it reads the time, counts as waiting when B
    /// begins (left 60 ms) and until it goes on, at 40: the frame is charged
    /// 50 ms. The count cannot know A's end sooner.
    #[test]
    fn a_wait_counts_until_its_end_is_timed() {
        let waits = Mutex::new(FrameWait::new(0));
        let (pa, pb) = (never_made(), never_made());
        let script = a_wait_told_after_the_next_began(Stop::Wait, (&pa, &waits), (&pb, &waits));
        let given = script.scene.lock().unwrap().left[B];
        let left = waits
            .lock()
            .unwrap()
            .take(9, script.at(51), ms(100), ms(100), Sharing::Deadline)
            .0;
        assert_eq!((given, left), (Some(ms(60)), ms(50)));
    }

    /// A frame that begins to wait for a pipeline moves it before those
    /// asked for earlier ([`await_first`]).
    #[test]
    fn a_frame_wait_moves_the_pipeline_forward() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (earlier, awaited) = (new(), new());
        let (waits, queue) = (Mutex::new(FrameWait::new(0)), Mutex::new(Queue::new()));
        for p in [&earlier, &awaited] {
            assert_eq!(queue.lock().unwrap().push_as(p, REQUESTED, false), Some(true));
        }
        wait_in(&awaited, 9, &waits, &queue, ms(20), Sharing::Deadline, false);
        assert_eq!(awaited.queue_state.load(Ordering::Relaxed), AWAITED);
        in_order(&mut queue.lock().unwrap(), false, &[&awaited, &earlier]);
    }

    /// Passes over the screen count against a budget of their own while
    /// they go first; other pipelines, and all with screens not first,
    /// against the world's.
    #[test]
    fn passes_over_the_screen_have_a_budget_of_their_own() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            p
        };
        assert_eq!(class_of(&of(true), true), Class::Screen);
        assert_eq!(class_of(&of(true), false), Class::World);
        assert_eq!(class_of(&of(false), true), Class::World);
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count_for(None, 1, false), 2);
        assert_eq!(worker_count_for(None, 24, false), 16);
        assert_eq!(worker_count_for(None, 64, false), 16);
        assert_eq!(worker_count_for(Some(0), 24, false), 1);
        assert_eq!(worker_count_for(Some(20), 24, false), 20);
        assert_eq!(worker_count_for(None, 8, true), 6);
        assert_eq!(worker_count_for(None, 16, true), 8);
        assert_eq!(worker_count_for(None, 24, true), 8);
        assert_eq!(worker_count_for(Some(12), 8, true), 12);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn first_masked_draw_observes_the_finished_build() {
        const CHILD: &str = "TEST_FIRST_MASKED_DRAW_CHILD";
        if std::env::var_os(CHILD).is_some() {
            // An empty stage list finishes within the frame's wait budget as refused,
            // distinguishing a finished refusal from an in-flight twin.
            let p = Arc::new(Pending::new(Vec::new(), None));
            assert!(masked_for(&p, &p.formats).is_none());
            assert!(matches!(p.made.get(), Some(None)));
            assert_eq!(gone(&p), Gone::Refused);
            return;
        }
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "pipeline::make::tests::first_masked_draw_observes_the_finished_build"])
            .env("LEONIDA_PIPELINE_WORKERS", "1")
            .env("LEONIDA_PIPELINE_WAIT_MS", "2000")
            .env("LEONIDA_SCREEN_WAIT_MS", "0")
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "stdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    /// A build that panics leaves a refused pipeline, and the thread that
    /// made it goes on (aki-runtime d9d1341, after fxceless 46da5ee).
    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let bad = Arc::new(Pending::new(Vec::new(), None));
        let good = Arc::new(Pending::new(Vec::new(), None));
        let (failed, next) = (bad.clone(), good.clone());
        let worker = std::thread::spawn(move || {
            failed.make_with(|| panic!("synthetic pipeline build panic"));
            next.make_with(|| None);
        });
        worker.join().expect("the pipeline worker should survive");
        assert!(matches!(bad.made.get(), Some(None)));
        assert!(matches!(good.made.get(), Some(None)));
        assert_eq!(gone(&bad), Gone::Refused);
        // (Complete: it is not built a second time.)
        bad.make_with(|| panic!("the refused pipeline should stay complete"));
    }

    /// A pipeline the driver's compiler crashed on before is not built
    /// again: its key is in `warm-bad.txt` (the guard's list).
    #[test]
    fn a_pipeline_the_compiler_crashed_on_is_not_built_again() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "compiler-crash-test-pipeline".to_owned();
        super::super::guard::bad_keys(|keys| {
            keys.insert(p.key.clone());
        });
        let built = Cell::new(false);
        p.make_with(|| {
            built.set(true);
            None
        });
        assert!(!built.get(), "a listed pipeline is not built");
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// Two threads that ask for one pipeline build it once: one claims it,
    /// the other waits for the claim to go back.
    #[test]
    fn a_pipeline_is_built_once_by_two_threads() {
        let mut pending = Pending::new(Vec::new(), None);
        pending.key = "built-once-test-pipeline".to_owned();
        let p = Arc::new(pending);
        let builds = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|s| {
            for _ in 0..2 {
                let (p, builds, barrier) = (p.clone(), builds.clone(), barrier.clone());
                s.spawn(move || {
                    barrier.wait();
                    p.make_with(|| {
                        builds.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(ms(150));
                        None
                    });
                });
            }
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1, "one build for two callers");
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A caller that finds the pipeline building waits until the build ends;
    /// it does not build a second time.
    #[test]
    fn a_waiter_waits_for_the_build_to_end() {
        let mut pending = Pending::new(Vec::new(), None);
        pending.key = "waiter-test-pipeline".to_owned();
        let p = Arc::new(pending);
        let (started, build_started) = std::sync::mpsc::channel::<()>();
        let (end, build_may_end) = std::sync::mpsc::channel::<()>();
        let builder = {
            let p = p.clone();
            std::thread::spawn(move || {
                p.make_with(|| {
                    started.send(()).expect("the test waits for the build");
                    build_may_end.recv().expect("the test ends the build");
                    None
                });
            })
        };
        build_started.recv().expect("the build began");
        let (done, waited) = std::sync::mpsc::channel::<()>();
        let waiter = {
            let p = p.clone();
            std::thread::spawn(move || {
                p.make_with(|| None);
                done.send(()).expect("the test waits for the caller");
            })
        };
        assert!(waited.recv_timeout(ms(150)).is_err(), "the caller waits for the build");
        end.send(()).expect("the build ends");
        waited.recv_timeout(Duration::from_secs(10)).expect("the caller goes on");
        builder.join().expect("the build");
        waiter.join().expect("the caller");
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// The guard gives a parked worker's claim back without a lock, and a
    /// later caller can then build the pipeline.
    #[test]
    fn a_released_claim_lets_a_later_caller_build() {
        let mut pending = Pending::new(Vec::new(), None);
        pending.key = "released-claim-test-pipeline".to_owned();
        let p = Arc::new(pending);
        assert!(
            p.claim.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok(),
            "the worker at slot 0 claims"
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let (done, waited) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|s| {
            let (caller, builds) = (p.clone(), builds.clone());
            s.spawn(move || {
                caller.make_with(|| {
                    builds.fetch_add(1, Ordering::SeqCst);
                    None
                });
                done.send(()).expect("the test waits for the caller");
            });
            assert!(waited.recv_timeout(ms(150)).is_err(), "the claim holds the caller back");
            assert!(p.release_claim(0), "the parked worker's claim is given back");
            waited.recv_timeout(Duration::from_secs(10)).expect("the caller builds it");
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// Only the claim of the worker the guard parked is given back, not one
    /// another thread builds under.
    #[test]
    fn another_builders_claim_is_not_released() {
        let p = Pending::new(Vec::new(), None);
        assert!(p.claim.compare_exchange(0, usize::MAX, Ordering::AcqRel, Ordering::Acquire).is_ok());
        assert!(!p.release_claim(0), "another thread's claim stays");
        assert_eq!(p.claim.load(Ordering::Acquire), usize::MAX);
        assert!(p.made.get().is_none());
        p.claim.store(1, Ordering::Release);
        assert!(!p.release_claim(1), "slot 1 cannot release slot 0's claim");
        assert!(p.release_claim(0));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn slow_slots_follow_the_configured_general_pool() {
        const CHILD: &str = "TEST_EXPECTED_SLOW_SLOTS";
        if let Ok(slots) = std::env::var(CHILD) {
            assert_eq!(slow_limit(), slots.parse::<usize>().unwrap());
            return;
        }
        // These settings are read once per process. Exercise small overrides
        // on any test host, without changing the environment of sibling tests.
        for (workers, expected) in [("1", "1"), ("2", "1"), ("8", "2")] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "pipeline::make::tests::slow_slots_follow_the_configured_general_pool"])
                .env("LEONIDA_PIPELINE_WORKERS", workers)
                .env_remove("LEONIDA_PIPELINE_SLOW")
                .env(CHILD, expected)
                .output().unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(result.status.success() && stdout.contains("1 passed"), "{workers} workers: {stdout}");
        }
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    fn in_order(queue: &mut Queue, screens_only: bool, expected: &[&Arc<Pending>]) {
        let made: Vec<_> = std::iter::from_fn(|| queue.pop(screens_only, 1)).collect();
        assert_eq!(made.len(), expected.len());
        for (i, (got, want)) in made.iter().zip(expected).enumerate() {
            assert!(Arc::ptr_eq(got, want), "pipeline {i} out of order");
        }
    }

    /// A pipeline a frame waits for is made next, before those asked for
    /// earlier; those awaited keep their order among themselves.
    #[test]
    fn an_awaited_pipeline_is_made_before_those_asked_earlier() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (a, b, c, d, e) = (new(), new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&a, &b, &c, &d] {
            assert_eq!(queue.push_as(p, REQUESTED, false), Some(true));
        }
        // c, then a, are waited for: they go first, c before a, once each.
        assert!(queue.promote(&c));
        assert!(queue.promote(&a));
        assert!(!queue.promote(&a));
        // One a draw has not asked for, or that a worker has, stays where it is.
        assert!(!queue.promote(&e));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &c));
        assert!(!queue.promote(&c));
        in_order(&mut queue, false, &[&a, &b, &d]);
    }

    #[test]
    fn an_awaited_early_pipeline_is_claimed_once() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (early, asked) = (new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&early, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&asked, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&early, REQUESTED, false), Some(false));
        assert!(queue.promote(&early));
        // Already past asked for: a draw asking again changes nothing.
        assert_eq!(queue.push_as(&early, REQUESTED, false), None);
        // (The early list's stale entry is passed over.)
        in_order(&mut queue, false, &[&early, &asked]);
    }

    #[test]
    fn an_awaited_pass_over_the_screen_goes_first_among_them() {
        let pass = || {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = true;
            Arc::new(p)
        };
        let (first, second) = (pass(), pass());
        let mut queue = Queue::new();
        assert_eq!(queue.push(&first, REQUESTED), Some(true));
        assert_eq!(queue.push(&second, REQUESTED), Some(true));
        assert!(queue.promote(&second));
        in_order(&mut queue, true, &[&second, &first]);
    }

    #[derive(Default)]
    struct RefuseMessageVisitor {
        message: String,
    }

    impl tracing::field::Visit for RefuseMessageVisitor {
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.message = value.to_owned();
            }
        }

        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.message = format!("{value:?}");
            }
        }
    }

    struct RefuseProbeSubscriber {
        observed: Arc<Mutex<Option<(std::thread::ThreadId, String, i32)>>>,
        hold: Option<(
            std::sync::mpsc::SyncSender<()>,
            Mutex<std::sync::mpsc::Receiver<()>>,
            Duration,
        )>,
    }

    impl tracing::Subscriber for RefuseProbeSubscriber {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn register_callsite(
            &self,
            _: &'static tracing::Metadata<'static>,
        ) -> tracing::subscriber::Interest {
            tracing::subscriber::Interest::always()
        }

        fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
            Some(tracing::level_filters::LevelFilter::TRACE)
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_NORMAL,
            };
            let mut visitor = RefuseMessageVisitor::default();
            event.record(&mut visitor);
            if !visitor
                .message
                .contains("no host pipeline: no vertex or mesh shader")
            {
                return;
            }
            let current = std::thread::current();
            let id = current.id();
            let name = current.name().unwrap_or_default().to_owned();
            if name.starts_with("leonida-pipelines-") {
                let deadline = Instant::now() + Duration::from_millis(250);
                // SAFETY: plain query of the calling worker thread's priority.
                while unsafe { GetThreadPriority(GetCurrentThread()) } != THREAD_PRIORITY_NORMAL
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            // SAFETY: plain query of the calling thread's priority.
            let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            *self.observed.lock().unwrap_or_else(|e| e.into_inner()) = Some((id, name, prio));
            if let Some((entered_tx, release_rx, hold_dur)) = &self.hold {
                let _ = entered_tx.send(());
                let _ = release_rx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .recv_timeout(*hold_dur);
            }
        }

        fn enter(&self, _: &tracing::span::Id) {}

        fn exit(&self, _: &tracing::span::Id) {}
    }

    fn synthetic_host_pipeline(name: &str) -> HostPipeline {
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::{
            D3D_ROOT_SIGNATURE_VERSION_1, D3D12_COMPUTE_PIPELINE_STATE_DESC,
            D3D12_ROOT_SIGNATURE_DESC, D3D12_SHADER_BYTECODE, D3D12CreateDevice,
            D3D12SerializeRootSignature, ID3D12Device,
        };
        let cs = crate::host::compile(
            "[numthreads(1,1,1)] void main() {}",
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("D3DCompile trivial cs_5_1");
        let warp_device;
        let device: &ID3D12Device = if let Some(host) = crate::host::host() {
            &host.device
        } else {
            let adapter = crate::host::warp_adapter().expect("WARP adapter");
            let mut dev: Option<ID3D12Device> = None;
            // SAFETY: creates a standalone WARP device when no hardware host exists.
            unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) }
                .expect("WARP D3D12CreateDevice");
            warp_device = dev.unwrap();
            &warp_device
        };
        let root_desc = D3D12_ROOT_SIGNATURE_DESC::default();
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: `root_desc` is an empty valid root signature; `blob` is owned here.
        let root = unsafe {
            D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .expect("serialize empty root signature");
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            device
                .CreateRootSignature(0, bytes)
                .expect("create empty root signature")
        };
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: borrowed COM pointer, never released by `desc`.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: cs.as_ptr().cast(),
                BytecodeLength: cs.len(),
            },
            ..Default::default()
        };
        // SAFETY: `desc` points to live `root` and `cs` bytecode.
        let pso =
            unsafe { device.CreateComputePipelineState(&desc) }.expect("create trivial compute PSO");
        HostPipeline {
            compute: true,
            mesh: false,
            pso,
            root,
            stages: Vec::new(),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            name: name.to_owned(),
            state: String::new(),
            amplify: None,
        }
    }

    #[test]
    fn masked_twin_dispatches_to_pipeline_worker_with_priority_donation() {
        const CHILD: &str = "TEST_MASKED_WORKER_PRIORITY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            use windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL;
            assert!(workers());
            let observed = Arc::new(Mutex::new(None));
            tracing::subscriber::set_global_default(RefuseProbeSubscriber {
                observed: observed.clone(),
                hold: None,
            })
            .expect("install refuse probe subscriber");

            let caller_id = std::thread::current().id();
            let p = Arc::new(Pending::new(Vec::new(), None));
            assert!(masked_for(&p, &p.formats).is_none());
            assert!(matches!(p.made.get(), Some(None)));

            let (builder_id, builder_name, builder_prio) = observed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .expect("expected refusal event inside masked_for build");
            assert_ne!(
                builder_id, caller_id,
                "masked_for built synchronously on caller thread instead of pipeline worker pool"
            );
            assert!(
                builder_name.starts_with("leonida-pipelines-"),
                "expected leonida-pipelines-* worker thread, got {builder_name:?}"
            );
            assert_eq!(
                builder_prio, THREAD_PRIORITY_NORMAL,
                "live waiter in masked_for must donate THREAD_PRIORITY_NORMAL to the pipeline worker"
            );

            // Format-mismatch masked twins also route their variant onto the worker pool.
            let mut g = GraphicsState::default();
            g.targets.NumRenderTargets = 1;
            g.targets.RTFormats[0].0 = 28;
            let p_fmt = Arc::new(Pending::new(Vec::new(), Some(Box::new(g))));
            let mut other_bound = p_fmt.formats;
            other_bound[0] = 29;
            assert!(masked_for(&p_fmt, &other_bound).is_none());
            let var = p_fmt
                .variant
                .get()
                .expect("format-differing masked_for must create variant");
            assert_ne!(var.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
            assert!(matches!(var.made.get(), Some(None)));
            return;
        }

        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pipeline::make::tests::masked_twin_dispatches_to_pipeline_worker_with_priority_donation",
            ])
            .env("LEONIDA_PIPELINE_WORKERS", "1")
            .env("LEONIDA_PIPELINE_WAIT_MS", "3000")
            .env("LEONIDA_SCREEN_WAIT_MS", "0")
            .env("LEONIDA_PIPELINE_LOWEST", "1")
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "stdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    #[test]
    fn masked_twin_exceeding_wait_budget_returns_promptly_and_resolves_once_built() {
        const CHILD: &str = "TEST_MASKED_BUDGET_MODE";
        if let Ok(mode) = std::env::var(CHILD) {
            match mode.as_str() {
                "worker_timeout" => {
                    assert!(workers());
                    let observed = Arc::new(Mutex::new(None));
                    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
                    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
                    tracing::subscriber::set_global_default(RefuseProbeSubscriber {
                        observed: observed.clone(),
                        hold: Some((entered_tx, Mutex::new(release_rx), Duration::from_millis(800))),
                    })
                    .expect("install hold subscriber");

                    let p = Arc::new(Pending::new(Vec::new(), None));
                    let started = Instant::now();
                    let first = masked_for(&p, &p.formats);
                    let elapsed = started.elapsed();

                    assert!(first.is_none());
                    assert!(
                        elapsed < Duration::from_millis(500),
                        "masked_for stalled caller for {elapsed:?} instead of honoring 40 ms wait budget"
                    );
                    assert!(
                        p.made.get().is_none(),
                        "timed-out masked twin must stay pending (not marked refused) while worker builds"
                    );
                    assert_eq!(gone(&p), Gone::Making);

                    entered_rx
                        .recv_timeout(Duration::from_secs(2))
                        .expect("pipeline worker should have entered build");
                    let (builder_id, builder_name, _) = observed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                        .expect("worker observation missing");
                    assert_ne!(builder_id, std::thread::current().id());
                    assert!(builder_name.starts_with("leonida-pipelines-"));

                    let _ = release_tx.send(());
                    let wait_done = Instant::now();
                    while p.made.get().is_none() && wait_done.elapsed() < Duration::from_secs(2) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    assert!(matches!(p.made.get(), Some(None)));
                    assert_eq!(gone(&p), Gone::Refused);
                }
                "resolves_once_built" => {
                    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_LOWEST;
                    let built = synthetic_host_pipeline("synthetic-masked-twin");
                    let twin = Arc::new(Pending::new(Vec::new(), None));
                    twin.queue_state.store(MAKING, Ordering::Relaxed);

                    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
                    let (finish_tx, finish_rx) = std::sync::mpsc::sync_channel(1);
                    let worker_twin = twin.clone();
                    let worker = std::thread::spawn(move || {
                        completion::set_current(THREAD_PRIORITY_LOWEST);
                        worker_twin.completion.build(THREAD_PRIORITY_LOWEST, || {
                            started_tx.send(()).unwrap();
                            finish_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                            worker_twin.make_with(|| Some(built));
                        });
                    });
                    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

                    let t0 = Instant::now();
                    let timed_out = masked_for(&twin, &twin.formats);
                    let first_wait = t0.elapsed();
                    assert!(timed_out.is_none());
                    assert!(
                        first_wait < Duration::from_millis(500),
                        "masked_for exceeded wait budget: {first_wait:?}"
                    );
                    assert!(
                        twin.made.get().is_none(),
                        "in-flight masked twin must not be overwritten or marked refused on timeout"
                    );
                    assert_eq!(gone(&twin), Gone::Making);
                    assert!(billed(&twin, Instant::now()) >= Duration::from_millis(25));

                    finish_tx.send(()).unwrap();
                    worker.join().unwrap();

                    let t_ready = Instant::now();
                    let resolved = masked_for(&twin, &twin.formats)
                        .expect("subsequent masked_for must return Some(...) once worker finishes");
                    assert_eq!(resolved.name, "synthetic-masked-twin");
                    assert!(t_ready.elapsed() < Duration::from_millis(100));
                }
                other => panic!("unknown mode {other}"),
            }
            return;
        }

        for mode in ["worker_timeout", "resolves_once_built"] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline::make::tests::masked_twin_exceeding_wait_budget_returns_promptly_and_resolves_once_built",
                ])
                .env("LEONIDA_PIPELINE_WORKERS", "1")
                .env("LEONIDA_PIPELINE_WAIT_MS", "40")
                .env("LEONIDA_SCREEN_WAIT_MS", "0")
                .env("LEONIDA_PIPELINE_WAIT_ONCE", "1")
                .env(CHILD, mode)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "mode {mode}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }
}
