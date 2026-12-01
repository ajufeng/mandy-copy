//! An amplification stage in front of the title's mesh pipelines, which launches an indirect
//! execution of one record itself (`LEONIDA_MESH_AMPLIFY`; off by default, `LEONIDA_AB` can name
//! it): no clamp pass ahead of the draw.
//!
//! Measured slower in the game, and off: by turns of 4 s standing (run d279, RTX 4060 Ti) the
//! frame +4.42 +-0.40 ms, the card +7.64 +-0.68. The batches' passes open for the title's indirect
//! dispatches and vertex draws, which the mesh executions only read from (860 opened a frame with the
//! stage, 871 without), so the stage took no pass away and added its own cost to every mesh draw
//! (docs/findings.md).
//!
//! Why. The title's mesh draws are indirect executions of one record each, which its culling
//! passes write: 8,600 a frame standing at the waterside, clamped by 955 batch passes (run d275,
//! `LEONIDA_BATCH_WHY`). Each pass is a compute dispatch of ours between the draws, with a wait
//! for its result: on an RTX 4060 Ti (driver 616.64) 9,000 mesh draws of about one microsecond
//! each took 23.9 ms from records clamped every 9 draws against 10.8 ms read as they were, and
//! 10.7 to 11.5 ms through this stage (a benchmark kept local). The frame's passes were measured
//! at about 10 us of the frame each (`LEONIDA_INDIRECT_BATCH=2` against `1`, docs/findings.md).
//!
//! What it does. One thread a draw reads the execution's record through a root view the host
//! appends to the pipeline's root signature (`t0` in [`SPACE`], the record's own address), and
//! launches its groups: X alone, Y and Z as 1 (the terrain's records are (X, 0, 0), which D3D12
//! drops), none past 65,535, as the batched clamp bounds a mesh record (`batch.rs`). The record is
//! read where a batch would have clamped it: the execution waits for every earlier shader write
//! where a new batch would have opened (`crate::draw`), so it reads what the clamp would have.
//!
//! It writes nothing. A stage that only declares a writable view made every wait for earlier
//! shader writes after its draws a full one (the same benchmark: 9,000 such draws with a wait every
//! 9, 4.4 ms against 1.1 without the view): so the list's budget is not charged for these records,
//! and only the 65,535 groups of a draw bound them. (The largest record of the title's in 55 runs
//! with batches asked for 2,828 groups.)
//!
//! The stage's code is DXC's (`as_6_6`) of `amplify.hlsl`, written into `amplify_dxil.rs` by
//! `tools/make_amplify_dxil.py`: the translator's own DXIL writer makes no amplification stage.
//! `LEONIDA_MESH_AMPLIFY_DXIL=<file>` takes another build of it from that file, to try one.

use std::sync::OnceLock;

/// The register space of the stage's root view (`t0`): one no translated shader uses.
pub(crate) const SPACE: u32 = 2;

/// The switch set (to anything but `0`).
fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_MESH_AMPLIFY").is_some_and(|v| v != "0"))
}

#[path = "amplify_dxil.rs"]
mod code;

/// The stage's code, if the switch is set: mesh pipelines are then made with the stage beside their
/// plain form ([`crate::pipeline`]), whether the executions go through it now or not ([`now`]).
pub(crate) fn dxil() -> Option<&'static [u8]> {
    static CODE: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    CODE.get_or_init(|| {
        if !asked() {
            return None;
        }
        let Some(path) = std::env::var_os("LEONIDA_MESH_AMPLIFY_DXIL") else {
            tracing::info!("mesh pipelines get the amplification stage");
            return Some(code::DXIL.to_vec());
        };
        match std::fs::read(&path) {
            Ok(code) => {
                tracing::info!(path = %std::path::Path::new(&path).display(), bytes = code.len(), "mesh pipelines get the amplification stage, from a file");
                Some(code)
            }
            Err(e) => {
                tracing::warn!(error = %e, "the amplification stage's file could not be read: none");
                None
            }
        }
    })
    .as_deref()
}

/// Whether an indirect mesh execution goes through the stage now (by turns with
/// `LEONIDA_AB=<s>,LEONIDA_MESH_AMPLIFY`; either way the record is read after the same waits).
pub(crate) fn now() -> bool {
    if dxil().is_none() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_MESH_AMPLIFY") {
        return on;
    }
    true
}

/// Executions launched through the stage since the last frame line.
pub(crate) static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Waits recorded for them where a batch would have opened.
pub(crate) static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the frame line: the executions through the stage and the waits for them, per frame.
pub(crate) fn line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (runs, waits) = (RUNS.swap(0, Relaxed), WAITS.swap(0, Relaxed));
    if runs > 0 {
        tracing::info!(
            "mesh executions launched by the amplification stage (LEONIDA_MESH_AMPLIFY) per frame: {:.0}, with {:.0} waits for earlier writes ahead of them",
            runs as f64 / frames,
            waits as f64 / frames
        );
    }
}
