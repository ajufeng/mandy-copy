//! Versioned frame-IR capture (`FrameCapture`), BLAKE3 integrity verification, exact
//! `vk-cmd-ir` round-trip reconstruction, draw-range slicer, and binary-search bisection
//! harness (`BisectPlan` / `BisectSession`).

mod command;
mod decode;
mod encode;
mod types;

use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use vk_cmd_ir::{CommandListType, CommandRecorder, RecordedCommandList};

use crate::error::DiagError;

pub use command::CapturedCommand;
pub use types::{
    CapturedBarrierLayout, CapturedBindPoint, CapturedCompareOp,
    CapturedDebugMarkerKind, CapturedDescriptorHeapBinding, CapturedDescriptorHeapKind,
    CapturedDescriptorHeaps, CapturedDiscardRegion, CapturedDsv, CapturedFootprint,
    CapturedIndexBufferView, CapturedIndexFormat, CapturedIndirectKind, CapturedIndirectRootArg,
    CapturedIndirectRootArgKind, CapturedListType, CapturedPredicationOp, CapturedQueryKind,
    CapturedRaytracingAsKind, CapturedRaytracingInput, CapturedResourceBarrier, CapturedRtv,
    CapturedScissorRect, CapturedTextureBox, CapturedTextureCopyLocation, CapturedTextureShape,
    CapturedTopology, CapturedValueSize, CapturedVertexBufferView, CapturedViewport,
    CapturedWriteValueFlags, CapturedXdxrBoxFormat, F32Bits, PayloadSpan,
};

/// Alias for `vk-cmd-ir`'s recorded command list snapshot.
pub type CommandList = RecordedCommandList;

/// Four-byte file/stream magic identifying a Leonida Vulkan frame capture (`"LVKC"`).
pub const FRAME_CAPTURE_MAGIC: [u8; 4] = *b"LVKC";
/// Current supported [`FrameCapture`] binary/container format version.
pub const FRAME_CAPTURE_VERSION: u32 = 1;
/// Header size in bytes: `4 (magic) + 4 (version) + 32 (blake3) + 4 (body_len)`.
const BINARY_HEADER_BYTES: usize = 44;

/// Optional descriptive metadata attached to a [`FrameCapture`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameCaptureMeta {
    /// Optional human-readable label (e.g., queue name, pass label, or test case).
    pub label: String,
    /// Original `RecordedCommandList::generation()` at capture time.
    pub source_generation: u64,
    /// Number of executable segments (`WaitValue` splits) in the captured list.
    pub segment_count: u32,
    /// Number of draw/dispatch commands contained in this capture.
    pub draw_dispatch_count: u32,
    /// If this capture was produced by [`slice_draw_range`], records the inclusive slice bounds.
    pub sliced_draw_range: Option<RangeInclusive<u32>>,
}

/// Internal body deserialized from the `"LVKC"` binary envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct FrameCaptureBody {
    frame_index: u64,
    list_type: CapturedListType,
    metadata: FrameCaptureMeta,
    commands: Vec<CapturedCommand>,
    payload_bytes: Vec<u8>,
}

/// Borrowed mirror of [`FrameCaptureBody`] for zero-clone canonical encoding & BLAKE3 hashing.
#[derive(Serialize)]
struct FrameCaptureBodyRef<'a> {
    frame_index: u64,
    list_type: CapturedListType,
    metadata: &'a FrameCaptureMeta,
    commands: &'a [CapturedCommand],
    payload_bytes: &'a [u8],
}

/// Serializable, BLAKE3-verified snapshot of a `vk-cmd-ir` command list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameCapture {
    /// Container magic (must equal [`FRAME_CAPTURE_MAGIC`], `"LVKC"`).
    pub magic: [u8; 4],
    /// Format version (must equal [`FRAME_CAPTURE_VERSION`]).
    pub version: u32,
    /// Captured frame index.
    pub frame_index: u64,
    /// Recorded command list type (`Direct`, `Bundle`, `Compute`, `Copy`).
    pub list_type: CapturedListType,
    /// Capture metadata.
    pub metadata: FrameCaptureMeta,
    /// Flat sequence of captured IR commands.
    pub commands: Vec<CapturedCommand>,
    /// Packed out-of-line payload bytes referenced by [`PayloadSpan`] fields.
    pub payload_bytes: Vec<u8>,
    /// BLAKE3 integrity digest covering magic, version, and the exact canonical wire body bytes.
    pub blake3_digest: [u8; 32],
}

impl FrameCapture {
    /// Encodes the canonical wire body bytes hashed by [`Self::compute_digest`].
    fn encode_canonical_body(&self) -> Result<Vec<u8>, DiagError> {
        let body = FrameCaptureBodyRef {
            frame_index: self.frame_index,
            list_type: self.list_type,
            metadata: &self.metadata,
            commands: &self.commands,
            payload_bytes: &self.payload_bytes,
        };
        Ok(serde_json::to_vec(&body)?)
    }

    /// Computes the canonical BLAKE3 digest for this capture's header and exact wire body bytes.
    pub fn compute_digest(&self) -> [u8; 32] {
        compute_parts_digest(
            self.magic,
            self.version,
            self.frame_index,
            self.list_type,
            &self.metadata,
            &self.commands,
            &self.payload_bytes,
        )
    }

    /// Returns the hex-encoded BLAKE3 digest string.
    pub fn digest_hex(&self) -> String {
        hex_encode(&self.blake3_digest)
    }

    /// Returns the number of draw/dispatch commands in this capture.
    pub fn draw_dispatch_count(&self) -> u32 {
        u32::try_from(
            self.commands
                .iter()
                .filter(|c| c.is_draw_or_dispatch())
                .count(),
        )
        .unwrap_or(u32::MAX)
    }

    /// Verifies magic, format version, all payload spans, and the BLAKE3 integrity digest.
    pub fn verify_integrity(&self) -> Result<(), DiagError> {
        if self.magic != FRAME_CAPTURE_MAGIC {
            return Err(DiagError::InvalidCaptureMagic { got: self.magic });
        }
        if self.version != FRAME_CAPTURE_VERSION {
            return Err(DiagError::UnsupportedCaptureVersion {
                version: self.version,
                supported: FRAME_CAPTURE_VERSION,
            });
        }
        for cmd in &self.commands {
            cmd.validate_payload_spans(self.payload_bytes.len())?;
        }
        let body_bytes = self.encode_canonical_body()?;
        let computed = compute_wire_digest(self.magic, self.version, &body_bytes);
        if computed != self.blake3_digest {
            return Err(DiagError::IntegrityMismatch {
                expected: hex_encode(&self.blake3_digest),
                computed: hex_encode(&computed),
            });
        }
        Ok(())
    }

    /// Encodes this capture into the versioned `"LVKC"` binary envelope with BLAKE3 digest.
    pub fn to_bytes(&self) -> Result<Vec<u8>, DiagError> {
        if self.magic != FRAME_CAPTURE_MAGIC {
            return Err(DiagError::InvalidCaptureMagic { got: self.magic });
        }
        if self.version != FRAME_CAPTURE_VERSION {
            return Err(DiagError::UnsupportedCaptureVersion {
                version: self.version,
                supported: FRAME_CAPTURE_VERSION,
            });
        }
        for cmd in &self.commands {
            cmd.validate_payload_spans(self.payload_bytes.len())?;
        }
        let body_bytes = self.encode_canonical_body()?;
        let computed = compute_wire_digest(self.magic, self.version, &body_bytes);
        if computed != self.blake3_digest {
            return Err(DiagError::IntegrityMismatch {
                expected: hex_encode(&self.blake3_digest),
                computed: hex_encode(&computed),
            });
        }
        let body_len = u32::try_from(body_bytes.len()).map_err(|_| DiagError::MalformedCapture {
            reason: "capture body exceeds u32::MAX bytes".to_owned(),
        })?;

        let mut out = Vec::with_capacity(BINARY_HEADER_BYTES + body_bytes.len());
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.blake3_digest);
        out.extend_from_slice(&body_len.to_le_bytes());
        out.extend_from_slice(&body_bytes);
        Ok(out)
    }

    /// Decodes a `"LVKC"` binary envelope, verifying magic, version, exact length, and BLAKE3
    /// integrity over the raw wire body bytes **before** parsing untrusted JSON.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DiagError> {
        if bytes.len() < BINARY_HEADER_BYTES {
            return Err(DiagError::MalformedCapture {
                reason: format!(
                    "buffer too short: {} bytes (minimum header is {BINARY_HEADER_BYTES})",
                    bytes.len()
                ),
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().expect("slice len 4");
        if magic != FRAME_CAPTURE_MAGIC {
            return Err(DiagError::InvalidCaptureMagic { got: magic });
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("slice len 4"));
        if version != FRAME_CAPTURE_VERSION {
            return Err(DiagError::UnsupportedCaptureVersion {
                version,
                supported: FRAME_CAPTURE_VERSION,
            });
        }
        let blake3_digest: [u8; 32] = bytes[8..40].try_into().expect("slice len 32");
        let body_len = u32::from_le_bytes(bytes[40..44].try_into().expect("slice len 4")) as usize;
        if BINARY_HEADER_BYTES.saturating_add(body_len) != bytes.len() {
            return Err(DiagError::MalformedCapture {
                reason: format!(
                    "header body_len {body_len} does not match remaining {} bytes",
                    bytes.len() - BINARY_HEADER_BYTES
                ),
            });
        }

        // Verify BLAKE3 over exact wire header+body bytes BEFORE parsing untrusted JSON.
        let body_bytes = &bytes[BINARY_HEADER_BYTES..];
        let computed = compute_wire_digest(magic, version, body_bytes);
        if computed != blake3_digest {
            return Err(DiagError::IntegrityMismatch {
                expected: hex_encode(&blake3_digest),
                computed: hex_encode(&computed),
            });
        }

        let body: FrameCaptureBody = serde_json::from_slice(body_bytes)?;
        let capture = Self {
            magic,
            version,
            frame_index: body.frame_index,
            list_type: body.list_type,
            metadata: body.metadata,
            commands: body.commands,
            payload_bytes: body.payload_bytes,
            blake3_digest,
        };
        for cmd in &capture.commands {
            cmd.validate_payload_spans(capture.payload_bytes.len())?;
        }
        Ok(capture)
    }

    /// Saves this capture atomically to `path`.
    pub fn save_to_file(&self, path: &Path) -> Result<(), DiagError> {
        let bytes = self.to_bytes()?;
        crate::crash_bundle::write_file_atomic(path, &bytes)
    }

    /// Loads and BLAKE3-verifies a capture file from `path`.
    pub fn load_from_file(path: &Path) -> Result<Self, DiagError> {
        let bytes = std::fs::read(path).map_err(|source| DiagError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }
}

/// Captures a `vk-cmd-ir` [`RecordedCommandList`] into a BLAKE3-sealed [`FrameCapture`].
pub fn capture_command_list(list: &CommandList) -> FrameCapture {
    capture_command_list_with_meta(list, 0, FrameCaptureMeta::default())
}

/// Captures a `vk-cmd-ir` [`RecordedCommandList`] with an explicit frame index and metadata.
pub fn capture_command_list_with_meta(
    list: &CommandList,
    frame_index: u64,
    mut metadata: FrameCaptureMeta,
) -> FrameCapture {
    let mut payload_bytes = Vec::new();
    let mut commands = Vec::with_capacity(list.commands().len());
    let mut draw_count = 0u32;

    for &cmd in list.commands() {
        let encoded = encode::encode_command(cmd, list.arena(), &mut payload_bytes);
        if encoded.is_draw_or_dispatch() {
            draw_count = draw_count.saturating_add(1);
        }
        commands.push(encoded);
    }

    metadata.source_generation = list.generation();
    metadata.segment_count = u32::try_from(list.segments().len()).unwrap_or(u32::MAX);
    metadata.draw_dispatch_count = draw_count;

    let list_type = CapturedListType::from(list.list_type());
    let blake3_digest = compute_parts_digest(
        FRAME_CAPTURE_MAGIC,
        FRAME_CAPTURE_VERSION,
        frame_index,
        list_type,
        &metadata,
        &commands,
        &payload_bytes,
    );

    FrameCapture {
        magic: FRAME_CAPTURE_MAGIC,
        version: FRAME_CAPTURE_VERSION,
        frame_index,
        list_type,
        metadata,
        commands,
        payload_bytes,
        blake3_digest,
    }
}

/// Verifies integrity and reconstructs an executable [`RecordedCommandList`] from `capture`.
pub fn reconstruct_command_list(capture: &FrameCapture) -> Result<CommandList, DiagError> {
    capture.verify_integrity()?;
    let list_type: CommandListType = capture.list_type.into();
    let mut recorder = CommandRecorder::new(list_type);
    for cmd in &capture.commands {
        decode::decode_command(cmd, &capture.payload_bytes, &mut recorder)?;
    }
    let snapshot = recorder.close()?;
    // Drop the recorder so its allocator releases its pooled clone of `snapshot`, guaranteeing
    // `Arc::try_unwrap` succeeds with zero copies.
    drop(recorder);
    Arc::try_unwrap(snapshot).map_err(|_| DiagError::MalformedCapture {
        reason: "reconstructed command list unexpectedly retained extra Arc references".to_owned(),
    })
}

/// Produces a new BLAKE3-sealed [`FrameCapture`] preserving ALL state-setting, barrier, clear,
/// copy, query, synchronization, and debug-marker commands while retaining only draws/dispatches
/// whose 0-based draw index falls within `draw_range`.
pub fn slice_draw_range(
    capture: &FrameCapture,
    draw_range: RangeInclusive<u32>,
) -> Result<FrameCapture, DiagError> {
    capture.verify_integrity()?;
    if draw_range.start() > draw_range.end() {
        return Err(DiagError::InvalidBisectRange {
            reason: format!(
                "inverted draw range {}..={}",
                draw_range.start(),
                draw_range.end()
            ),
        });
    }

    let mut commands = Vec::with_capacity(capture.commands.len());
    let mut payload_bytes = Vec::new();
    let mut draw_idx = 0u32;
    let mut kept_draws = 0u32;

    for cmd in &capture.commands {
        if cmd.is_draw_or_dispatch() {
            let keep = draw_range.contains(&draw_idx);
            draw_idx = draw_idx.saturating_add(1);
            if !keep {
                continue;
            }
            kept_draws = kept_draws.saturating_add(1);
        }
        commands.push(cmd.clone_repacked(&capture.payload_bytes, &mut payload_bytes)?);
    }

    let mut metadata = capture.metadata.clone();
    metadata.segment_count = count_segments(&commands);
    metadata.draw_dispatch_count = kept_draws;
    metadata.sliced_draw_range = Some(draw_range);

    let blake3_digest = compute_parts_digest(
        FRAME_CAPTURE_MAGIC,
        FRAME_CAPTURE_VERSION,
        capture.frame_index,
        capture.list_type,
        &metadata,
        &commands,
        &payload_bytes,
    );

    Ok(FrameCapture {
        magic: FRAME_CAPTURE_MAGIC,
        version: FRAME_CAPTURE_VERSION,
        frame_index: capture.frame_index,
        list_type: capture.list_type,
        metadata,
        commands,
        payload_bytes,
        blake3_digest,
    })
}

/// Next action or terminal isolation verdict returned by [`BisectSession`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BisectStep {
    /// Execute a probe with `prefix_range` (`0..=mid`, preserving earlier draw dependencies) or
    /// `window_range` (`lo..=mid`), then feed the verdict into [`BisectSession::step`].
    TestRange {
        /// Cumulative prefix `0..=mid` (recommended default for dependent GPU draws).
        prefix_range: RangeInclusive<u32>,
        /// Isolated lower half `lo..=mid` of the current candidate interval.
        window_range: RangeInclusive<u32>,
        /// Current narrowed candidate interval `lo..=hi`.
        candidate_bounds: RangeInclusive<u32>,
        /// Number of `step()` verdicts recorded so far.
        steps_taken: u32,
    },
    /// Binary search converged to a single culprit draw/dispatch index.
    Isolated {
        /// 0-based draw/dispatch index that introduces the fault/artifact.
        draw_index: u32,
        /// Total number of `step()` verdicts needed (`<= ceil(log2(total_draws))`).
        steps_taken: u32,
    },
}

/// Single recorded bisection probe verdict in a [`BisectPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BisectProbeRecord {
    pub step_index: u32,
    pub tested_prefix: RangeInclusive<u32>,
    pub tested_window: RangeInclusive<u32>,
    pub is_bad: bool,
    pub resulting_bounds: RangeInclusive<u32>,
}

/// Stateful binary-search bisection session narrowing a `N`-draw frame in `<= ceil(log2(N))` steps
/// (e.g., `<= 14` steps for a 10,000-draw frame).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BisectSession {
    lo: u32,
    hi: u32,
    steps_taken: u32,
    history: Vec<BisectProbeRecord>,
}

impl BisectSession {
    /// Starts a bisection session over `total_draws` draws (`0..=(total_draws - 1)`).
    pub fn new(total_draws: u32) -> Result<Self, DiagError> {
        if total_draws == 0 {
            return Err(DiagError::InvalidBisectRange {
                reason: "cannot bisect a capture with 0 draws/dispatches".to_owned(),
            });
        }
        Self::from_range(0..=(total_draws - 1))
    }

    /// Starts a bisection session over an explicit inclusive draw range `lo..=hi`.
    pub fn from_range(range: RangeInclusive<u32>) -> Result<Self, DiagError> {
        let (lo, hi) = (*range.start(), *range.end());
        if lo > hi {
            return Err(DiagError::InvalidBisectRange {
                reason: format!("inverted bisect bounds {lo}..={hi}"),
            });
        }
        Ok(Self {
            lo,
            hi,
            steps_taken: 0,
            history: Vec::new(),
        })
    }

    /// Returns the theoretical worst-case step count `ceil(log2(hi - lo + 1))`.
    pub fn max_steps_bound(&self) -> u32 {
        let span = u64::from(self.hi) - u64::from(self.lo) + 1;
        if span <= 1 {
            0
        } else {
            64 - (span - 1).leading_zeros()
        }
    }

    /// Returns the current narrowed candidate interval `lo..=hi`.
    #[inline]
    pub fn candidate_bounds(&self) -> RangeInclusive<u32> {
        self.lo..=self.hi
    }

    /// Returns the number of `step()` verdicts recorded so far.
    #[inline]
    pub fn steps_taken(&self) -> u32 {
        self.steps_taken
    }

    /// Returns `true` once the session has converged to a single draw index.
    #[inline]
    pub fn is_isolated(&self) -> bool {
        self.lo == self.hi
    }

    /// Returns the chronological probe history.
    #[inline]
    pub fn history(&self) -> &[BisectProbeRecord] {
        &self.history
    }

    /// Returns the current [`BisectStep`] to evaluate (or `Isolated` if already converged).
    pub fn current_probe(&self) -> BisectStep {
        if self.lo == self.hi {
            return BisectStep::Isolated {
                draw_index: self.lo,
                steps_taken: self.steps_taken,
            };
        }
        let mid = self.lo + (self.hi - self.lo) / 2;
        BisectStep::TestRange {
            prefix_range: 0..=mid,
            window_range: self.lo..=mid,
            candidate_bounds: self.lo..=self.hi,
            steps_taken: self.steps_taken,
        }
    }

    /// Advances the binary search given whether the current probe (`0..=mid` / `lo..=mid`)
    /// reproduced the failure (`is_bad == true`) or passed (`is_bad == false`).
    pub fn step(&mut self, is_bad: bool) -> BisectStep {
        if self.lo == self.hi {
            return BisectStep::Isolated {
                draw_index: self.lo,
                steps_taken: self.steps_taken,
            };
        }
        let mid = self.lo + (self.hi - self.lo) / 2;
        let tested_prefix = 0..=mid;
        let tested_window = self.lo..=mid;
        if is_bad {
            self.hi = mid;
        } else {
            self.lo = mid + 1;
        }
        self.steps_taken = self.steps_taken.saturating_add(1);
        self.history.push(BisectProbeRecord {
            step_index: self.steps_taken,
            tested_prefix,
            tested_window,
            is_bad,
            resulting_bounds: self.lo..=self.hi,
        });
        self.current_probe()
    }
}

/// High-level bisection plan pairing a [`FrameCapture`] with a [`BisectSession`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BisectPlan {
    /// Captured frame index being bisected.
    pub frame_index: u64,
    /// BLAKE3 hex digest of the source [`FrameCapture`].
    pub capture_digest_hex: String,
    /// Total draws/dispatches in the source capture.
    pub total_draws: u32,
    /// Active binary-search session.
    pub session: BisectSession,
}

impl BisectPlan {
    /// Creates a [`BisectPlan`] for `capture` (verifying its BLAKE3 integrity first).
    pub fn for_capture(capture: &FrameCapture) -> Result<Self, DiagError> {
        capture.verify_integrity()?;
        let total_draws = capture.draw_dispatch_count();
        let session = BisectSession::new(total_draws)?;
        Ok(Self {
            frame_index: capture.frame_index,
            capture_digest_hex: capture.digest_hex(),
            total_draws,
            session,
        })
    }

    /// Slices `capture` to match the current probe's prefix range (`0..=mid`, or `0..=draw_index`
    /// once isolated), verifying that `capture` matches the capture this plan was created for.
    pub fn slice_current_probe(&self, capture: &FrameCapture) -> Result<FrameCapture, DiagError> {
        capture.verify_integrity()?;
        let got_digest = capture.digest_hex();
        if got_digest != self.capture_digest_hex {
            return Err(DiagError::IntegrityMismatch {
                expected: self.capture_digest_hex.clone(),
                computed: got_digest,
            });
        }
        let range = match self.session.current_probe() {
            BisectStep::TestRange { prefix_range, .. } => prefix_range,
            BisectStep::Isolated { draw_index, .. } => 0..=draw_index,
        };
        slice_draw_range(capture, range)
    }
}

/// Computes exact `vk-cmd-ir` `SegmentSplitter` segment count for a flat captured command stream.
fn count_segments(commands: &[CapturedCommand]) -> u32 {
    let mut segments = 0u32;
    let mut current_start = 0usize;
    let mut has_entry_wait = false;
    let mut has_work = false;
    let mut has_non_state = false;

    for (idx, cmd) in commands.iter().enumerate() {
        if matches!(cmd, CapturedCommand::WaitValue { .. }) {
            if has_work || has_non_state || has_entry_wait {
                segments = segments.saturating_add(1);
                has_work = false;
                has_non_state = false;
            }
            current_start = idx + 1;
            has_entry_wait = true;
            continue;
        }
        if cmd.is_gpu_work() {
            has_work = true;
            has_non_state = true;
        } else if matches!(cmd, CapturedCommand::DebugMarker { .. }) {
            has_non_state = true;
        }
    }

    let has_tail_commands = current_start < commands.len();
    if segments == 0 || has_tail_commands || has_entry_wait {
        segments = segments.saturating_add(1);
    }
    segments
}

fn compute_wire_digest(magic: [u8; 4], version: u32, body_bytes: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&magic);
    h.update(&version.to_le_bytes());
    h.update(&(body_bytes.len() as u64).to_le_bytes());
    h.update(body_bytes);
    *h.finalize().as_bytes()
}

fn compute_parts_digest(
    magic: [u8; 4],
    version: u32,
    frame_index: u64,
    list_type: CapturedListType,
    metadata: &FrameCaptureMeta,
    commands: &[CapturedCommand],
    payload_bytes: &[u8],
) -> [u8; 32] {
    let body = FrameCaptureBodyRef {
        frame_index,
        list_type,
        metadata,
        commands,
        payload_bytes,
    };
    let body_bytes =
        serde_json::to_vec(&body).expect("FrameCaptureBodyRef contains only JSON-safe types");
    compute_wire_digest(magic, version, &body_bytes)
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0F) as usize] as char);
    }
    out
}
