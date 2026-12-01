//! Crash-safe per-pipeline disk cache, append/compact journal, RAII `VkPipelineCache`,
//! and `VkPipelineCreationFeedback`-driven cache hit telemetry.
//!
//! Structural guarantees (Plan v5.1 §3.7 & Triage §1.3):
//! - Keyed by `VulkanDevice::cache_identity_hash()` + `SpecKeyDigest`(s) + PSO state digest
//!   (BLAKE3-256).
//! - Persists **per-pipeline** cache files via atomic temp-write + `sync_all` + rename
//!   (never a single exit-only monolithic blob).
//! - Maintains a crash-safe `known_pipelines.journal` supporting durable append, truncated-tail
//!   recovery, and atomic compaction.
//! - Computes cache hit rate **strictly via `VkPipelineCreationFeedbackCreateInfo`**
//!   (`APPLICATION_PIPELINE_CACHE_HIT`), never from file existence.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use vk_backend::{PipelineLayoutTier, VulkanDevice};
use vk_spv_ir::SpecKeyDigest;

use crate::compile_gate::PipelineKind;
use crate::error::{PipelineError, VkResultExt};

/// Current on-disk journal schema version.
pub const JOURNAL_SCHEMA_VERSION: u32 = 1;

/// Canonical 256-bit BLAKE3 key identifying one compiled pipeline cache entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PipelineCacheKey(pub [u8; 32]);

impl PipelineCacheKey {
    /// Computes a deterministic BLAKE3-256 cache key from the device cache identity hash,
    /// shader specialization digest(s), and PSO state digest.
    pub fn compute(
        device_cache_identity: [u8; 32],
        kind: PipelineKind,
        spec_digests: &[SpecKeyDigest],
        pso_state_digest: [u8; 32],
    ) -> Self {
        Self::compute_with_tier_tag(
            device_cache_identity,
            0,
            kind,
            spec_digests,
            pso_state_digest,
        )
    }

    /// Computes a deterministic BLAKE3-256 cache key folding [`PipelineLayoutTier`] (`Full160` vs
    /// `TailUbo128`) so hand-crafted `SpecKeyDigest`s cannot collide across layout tiers.
    pub fn compute_for_layout(
        device_cache_identity: [u8; 32],
        layout_tier: PipelineLayoutTier,
        kind: PipelineKind,
        spec_digests: &[SpecKeyDigest],
        pso_state_digest: [u8; 32],
    ) -> Self {
        let tier_tag = match layout_tier {
            PipelineLayoutTier::Full160 => 1u8,
            PipelineLayoutTier::TailUbo128 { .. } => 2u8,
        };
        Self::compute_with_tier_tag(
            device_cache_identity,
            tier_tag,
            kind,
            spec_digests,
            pso_state_digest,
        )
    }

    fn compute_with_tier_tag(
        device_cache_identity: [u8; 32],
        layout_tier_tag: u8,
        kind: PipelineKind,
        spec_digests: &[SpecKeyDigest],
        pso_state_digest: [u8; 32],
    ) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"leonida-vk-pipeline-cache-key-v1\0");
        h.update(&device_cache_identity);
        h.update(&[layout_tier_tag, kind.index() as u8]);
        h.update(&(spec_digests.len() as u32).to_le_bytes());
        for d in spec_digests {
            h.update(d.as_bytes());
        }
        h.update(&pso_state_digest);
        Self(*h.finalize().as_bytes())
    }

    /// Returns the raw 32-byte key.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encodes this key as 64 lowercase hexadecimal characters.
    pub fn to_hex(&self) -> String {
        encode_hex(&self.0)
    }
}

/// Encodes a byte slice as lowercase hexadecimal.
pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Parsed feedback returned by `VkPipelineCreationFeedbackCreateInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCreationFeedbackInfo {
    /// `VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT`.
    pub valid: bool,
    /// `VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT`.
    pub cache_hit: bool,
    /// `VK_PIPELINE_CREATION_FEEDBACK_BASE_PIPELINE_ACCELERATION_BIT`.
    pub base_pipeline_acceleration: bool,
    /// Driver-reported compilation duration in nanoseconds.
    pub duration_ns: u64,
}

impl PipelineCreationFeedbackInfo {
    /// Decodes a Vulkan [`vk::PipelineCreationFeedback`] struct.
    #[inline]
    pub fn from_vk(fb: vk::PipelineCreationFeedback) -> Self {
        let valid = fb.flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
        let cache_hit = valid
            && fb
                .flags
                .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
        let base_pipeline_acceleration = valid
            && fb
                .flags
                .contains(vk::PipelineCreationFeedbackFlags::BASE_PIPELINE_ACCELERATION);
        Self {
            valid,
            cache_hit,
            base_pipeline_acceleration,
            duration_ns: fb.duration,
        }
    }
}

/// Thread-safe telemetry tracking pipeline creation cache hits strictly from
/// `VkPipelineCreationFeedback`.
#[derive(Debug, Default)]
pub struct PipelineCacheTelemetry {
    total_creates: AtomicU64,
    feedback_valid_creates: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    base_pipeline_accelerations: AtomicU64,
    total_compile_time_ns: AtomicU64,
    max_compile_time_ns: AtomicU64,
    disk_bytes_loaded: AtomicU64,
    disk_bytes_written: AtomicU64,
}

/// Point-in-time snapshot of [`PipelineCacheTelemetry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheTelemetrySnapshot {
    pub total_creates: u64,
    pub feedback_valid_creates: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub base_pipeline_accelerations: u64,
    pub total_compile_time_ns: u64,
    pub max_compile_time_ns: u64,
    pub disk_bytes_loaded: u64,
    pub disk_bytes_written: u64,
}

impl CacheTelemetrySnapshot {
    /// Returns cache hit rate in `[0.0, 1.0]` over feedback-valid pipeline creations.
    pub fn hit_rate(&self) -> f64 {
        if self.feedback_valid_creates == 0 {
            0.0
        } else {
            self.cache_hits as f64 / self.feedback_valid_creates as f64
        }
    }
}

impl PipelineCacheTelemetry {
    /// Creates zeroed cache telemetry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the feedback reported by `vkCreateComputePipelines` / `vkCreateGraphicsPipelines`.
    pub fn record_feedback(&self, info: PipelineCreationFeedbackInfo) {
        self.total_creates.fetch_add(1, Ordering::Relaxed);
        if info.valid {
            self.feedback_valid_creates.fetch_add(1, Ordering::Relaxed);
            if info.cache_hit {
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.cache_misses.fetch_add(1, Ordering::Relaxed);
            }
            if info.base_pipeline_acceleration {
                self.base_pipeline_accelerations
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.total_compile_time_ns
                .fetch_add(info.duration_ns, Ordering::Relaxed);
            self.max_compile_time_ns
                .fetch_max(info.duration_ns, Ordering::Relaxed);
        }
    }

    /// Records bytes loaded from a per-pipeline disk cache file (does NOT count as a hit!).
    pub fn record_disk_load(&self, bytes: u64) {
        self.disk_bytes_loaded.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Records bytes persisted to a per-pipeline disk cache file.
    pub fn record_disk_write(&self, bytes: u64) {
        self.disk_bytes_written.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Returns a consistent snapshot of all counters.
    pub fn snapshot(&self) -> CacheTelemetrySnapshot {
        CacheTelemetrySnapshot {
            total_creates: self.total_creates.load(Ordering::Relaxed),
            feedback_valid_creates: self.feedback_valid_creates.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            base_pipeline_accelerations: self.base_pipeline_accelerations.load(Ordering::Relaxed),
            total_compile_time_ns: self.total_compile_time_ns.load(Ordering::Relaxed),
            max_compile_time_ns: self.max_compile_time_ns.load(Ordering::Relaxed),
            disk_bytes_loaded: self.disk_bytes_loaded.load(Ordering::Relaxed),
            disk_bytes_written: self.disk_bytes_written.load(Ordering::Relaxed),
        }
    }
}

/// RAII wrapper around a Vulkan `VkPipelineCache` guaranteeing clean `vkDestroyPipelineCache`.
pub struct OwnedPipelineCache {
    device: Arc<VulkanDevice>,
    handle: vk::PipelineCache,
}

impl OwnedPipelineCache {
    /// Creates a `VkPipelineCache`, optionally seeded with serialized binary cache bytes.
    pub fn new(
        device: Arc<VulkanDevice>,
        initial_data: Option<&[u8]>,
    ) -> Result<Self, PipelineError> {
        let mut ci = vk::PipelineCacheCreateInfo::default();
        if let Some(bytes) = initial_data
            && !bytes.is_empty()
        {
            ci = ci.initial_data(bytes);
        }
        // SAFETY: `device` is a valid logical Vulkan device and `initial_data` slice lives
        // for the duration of `create_pipeline_cache`.
        let handle = unsafe {
            device
                .raw()
                .create_pipeline_cache(&ci, None)
                .vk_ctx("vkCreatePipelineCache")?
        };
        Ok(Self { device, handle })
    }

    /// Returns the raw `vk::PipelineCache` handle.
    #[inline]
    pub fn raw(&self) -> vk::PipelineCache {
        self.handle
    }

    /// Extracts serialized driver binary bytes via `vkGetPipelineCacheData`.
    pub fn get_data(&self) -> Result<Vec<u8>, PipelineError> {
        // SAFETY: `self.handle` is a valid `VkPipelineCache` owned by `self.device`.
        unsafe {
            self.device
                .raw()
                .get_pipeline_cache_data(self.handle)
                .vk_ctx("vkGetPipelineCacheData")
        }
    }
}

impl Drop for OwnedPipelineCache {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created from `self.device` and is destroyed before `device`.
        unsafe {
            self.device.raw().destroy_pipeline_cache(self.handle, None);
        }
    }
}

/// Record stored in `known_pipelines.journal` for ahead-of-time prewarming.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalEntry {
    pub schema_version: u32,
    pub key_hex: String,
    pub kind: String,
    pub shader_ids: Vec<String>,
    pub pso_state_digest_hex: String,
    pub is_gpl: bool,
    pub is_sample_mask_twin: bool,
}

impl JournalEntry {
    /// Constructs a new versioned journal entry.
    pub fn new(
        key: PipelineCacheKey,
        kind: PipelineKind,
        shader_ids: Vec<String>,
        pso_state_digest: [u8; 32],
        is_gpl: bool,
        is_sample_mask_twin: bool,
    ) -> Self {
        Self {
            schema_version: JOURNAL_SCHEMA_VERSION,
            key_hex: key.to_hex(),
            kind: match kind {
                PipelineKind::Compute => "compute".to_owned(),
                PipelineKind::GraphicsOrMesh => "graphics".to_owned(),
            },
            shader_ids,
            pso_state_digest_hex: encode_hex(&pso_state_digest),
            is_gpl,
            is_sample_mask_twin,
        }
    }
}

const KEY_LOCK_STRIPES: usize = 64;

/// Crash-safe per-pipeline disk cache and `known_pipelines.journal` manager,
/// namespaced by `VulkanDevice::cache_identity_hash()`.
pub struct PipelineCacheStore {
    device_identity: [u8; 32],
    namespace_dir: PathBuf,
    pipelines_dir: PathBuf,
    journal_path: PathBuf,
    telemetry: Arc<PipelineCacheTelemetry>,
    journal_lock: Mutex<()>,
    key_locks: [Mutex<()>; KEY_LOCK_STRIPES],
    temp_seq: AtomicU64,
}

impl PipelineCacheStore {
    /// Opens or creates a per-device cache namespace under `root_dir`.
    pub fn open(
        root_dir: impl AsRef<Path>,
        device_identity: [u8; 32],
        telemetry: Arc<PipelineCacheTelemetry>,
    ) -> Result<Self, PipelineError> {
        let id_hex = encode_hex(&device_identity);
        let namespace_dir = root_dir.as_ref().join(&id_hex[..32]);
        let pipelines_dir = namespace_dir.join("pipelines");
        let journal_path = namespace_dir.join("known_pipelines.journal");
        fs::create_dir_all(&pipelines_dir)
            .map_err(|e| PipelineError::cache_io(pipelines_dir.display().to_string(), &e))?;
        Ok(Self {
            device_identity,
            namespace_dir,
            pipelines_dir,
            journal_path,
            telemetry,
            journal_lock: Mutex::new(()),
            key_locks: std::array::from_fn(|_| Mutex::new(())),
            temp_seq: AtomicU64::new(1),
        })
    }

    #[inline]
    fn key_lock(&self, key: PipelineCacheKey) -> &Mutex<()> {
        &self.key_locks[(key.0[0] as usize) % KEY_LOCK_STRIPES]
    }

    /// Returns the 256-bit device cache identity hash isolating this cache directory.
    #[inline]
    pub const fn device_identity(&self) -> [u8; 32] {
        self.device_identity
    }

    /// Returns the root directory for this device's cache namespace.
    #[inline]
    pub fn namespace_dir(&self) -> &Path {
        &self.namespace_dir
    }

    /// Returns the path of `known_pipelines.journal`.
    #[inline]
    pub fn journal_path(&self) -> &Path {
        &self.journal_path
    }

    /// Returns the path for a single per-pipeline cache file.
    pub fn pipeline_cache_path(&self, key: PipelineCacheKey) -> PathBuf {
        self.pipelines_dir.join(format!("{}.vkcache", key.to_hex()))
    }

    /// Returns the associated telemetry recorder.
    #[inline]
    pub fn telemetry(&self) -> &Arc<PipelineCacheTelemetry> {
        &self.telemetry
    }

    /// Loads per-pipeline cache bytes from disk, if present.
    ///
    /// Note: loading bytes does **not** increment cache-hit telemetry; hits are counted strictly
    /// from `VkPipelineCreationFeedback`.
    pub fn load_pipeline_bytes(
        &self,
        key: PipelineCacheKey,
    ) -> Result<Option<Vec<u8>>, PipelineError> {
        let _stripe = self.key_lock(key).lock();
        let path = self.pipeline_cache_path(key);
        match fs::read(&path) {
            Ok(bytes) => {
                self.telemetry.record_disk_load(bytes.len() as u64);
                Ok(Some(bytes))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(PipelineError::cache_io(path.display().to_string(), &err)),
        }
    }

    /// Creates an [`OwnedPipelineCache`] seeded from this pipeline's on-disk cache file (if any).
    pub fn open_vk_cache(
        &self,
        device: Arc<VulkanDevice>,
        key: PipelineCacheKey,
    ) -> Result<OwnedPipelineCache, PipelineError> {
        let bytes = self.load_pipeline_bytes(key)?;
        OwnedPipelineCache::new(device, bytes.as_deref())
    }

    /// Atomically persists per-pipeline cache bytes via temp-write + `sync_all` + rename.
    pub fn save_pipeline_bytes(
        &self,
        key: PipelineCacheKey,
        bytes: &[u8],
    ) -> Result<(), PipelineError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let _stripe = self.key_lock(key).lock();
        let target = self.pipeline_cache_path(key);
        self.atomic_write_file(&target, bytes)?;
        self.telemetry.record_disk_write(bytes.len() as u64);
        Ok(())
    }

    /// Extracts bytes from `cache` and persists them atomically to the per-pipeline file.
    pub fn persist_vk_cache(
        &self,
        key: PipelineCacheKey,
        cache: &OwnedPipelineCache,
    ) -> Result<usize, PipelineError> {
        let data = cache.get_data()?;
        let len = data.len();
        self.save_pipeline_bytes(key, &data)?;
        Ok(len)
    }

    /// Extracts bytes from `cache` and persists them atomically only when they differ from
    /// `loaded_bytes` (or when the on-disk file is missing/size-mismatched).
    ///
    /// Eliminates redundant temp-write + `sync_all` + rename disk storms when a driver reports
    /// `cache_hit == false` while returning identical pipeline-cache bytes (e.g. header-only or
    /// unchanged blobs). Returns `Ok(true)` if bytes were written to disk.
    pub fn persist_vk_cache_if_changed(
        &self,
        key: PipelineCacheKey,
        cache: &OwnedPipelineCache,
        loaded_bytes: Option<&[u8]>,
    ) -> Result<bool, PipelineError> {
        let data = cache.get_data()?;
        if data.is_empty() {
            return Ok(false);
        }
        if let Some(prev) = loaded_bytes
            && prev == data.as_slice()
            && std::fs::metadata(self.pipeline_cache_path(key))
                .is_ok_and(|m| m.is_file() && m.len() == data.len() as u64)
        {
            return Ok(false);
        }
        self.save_pipeline_bytes(key, &data)?;
        Ok(true)
    }

    /// Durably appends a single [`JournalEntry`] to `known_pipelines.journal` (`write` + `sync_all`).
    ///
    /// If a prior mid-write crash left an unterminated trailing line without `\n`, inserts a
    /// newline separator first so the new JSON entry is never glued onto the torn tail.
    pub fn append_journal_entry(&self, entry: &JournalEntry) -> Result<(), PipelineError> {
        let _guard = self.journal_lock.lock();
        let mut line = serde_json::to_string(entry).map_err(|e| PipelineError::CacheIo {
            path: self.journal_path.display().to_string(),
            detail: format!("failed serializing journal entry: {e}"),
        })?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&self.journal_path)
            .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
        let file_len = file
            .seek(SeekFrom::End(0))
            .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
        let needs_leading_newline = if file_len > 0 {
            file.seek(SeekFrom::End(-1))
                .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
            let mut last = [0u8; 1];
            file.read_exact(&mut last)
                .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
            last[0] != b'\n'
        } else {
            false
        };

        if needs_leading_newline {
            file.write_all(b"\n")
                .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
        }
        file.write_all(line.as_bytes())
            .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
        file.sync_all()
            .map_err(|e| PipelineError::cache_io(self.journal_path.display().to_string(), &e))?;
        Ok(())
    }

    /// Reads all valid [`JournalEntry`] records from `known_pipelines.journal`.
    ///
    /// Crash-safe: ignores a truncated or malformed trailing line left by a mid-write crash,
    /// returning all valid preceding entries.
    pub fn load_journal(&self) -> Result<Vec<JournalEntry>, PipelineError> {
        let _guard = self.journal_lock.lock();
        self.load_journal_locked()
    }

    fn load_journal_locked(&self) -> Result<Vec<JournalEntry>, PipelineError> {
        let file = match File::open(&self.journal_path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(PipelineError::cache_io(
                    self.journal_path.display().to_string(),
                    &err,
                ));
            }
        };
        let reader = BufReader::new(file);
        let mut entries = Vec::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = match line_res {
                Ok(l) => l,
                Err(err) => {
                    tracing::warn!(
                        line = line_idx + 1,
                        error = %err,
                        "stopping journal read at unreadable trailing line"
                    );
                    break;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<JournalEntry>(trimmed) {
                Ok(entry) if entry.schema_version == JOURNAL_SCHEMA_VERSION => {
                    entries.push(entry);
                }
                Ok(entry) => {
                    tracing::warn!(
                        line = line_idx + 1,
                        schema = entry.schema_version,
                        "skipping journal entry with mismatched schema version"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        line = line_idx + 1,
                        error = %err,
                        "skipping corrupt/truncated journal line"
                    );
                }
            }
        }
        Ok(entries)
    }

    /// Deduplicates `known_pipelines.journal` by `key_hex` and rewrites it atomically via
    /// temp-write + `sync_all` + rename while holding `journal_lock` continuously (zero TOCTOU loss).
    pub fn compact_journal(&self) -> Result<usize, PipelineError> {
        let _guard = self.journal_lock.lock();
        let entries = self.load_journal_locked()?;
        let mut seen = FxHashSet::default();
        let mut compacted = Vec::with_capacity(entries.len());
        for entry in entries {
            if seen.insert(entry.key_hex.clone()) {
                compacted.push(entry);
            }
        }
        let mut buf = Vec::new();
        for entry in &compacted {
            let line = serde_json::to_string(entry).map_err(|e| PipelineError::CacheIo {
                path: self.journal_path.display().to_string(),
                detail: format!("failed serializing compacted journal entry: {e}"),
            })?;
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
        }
        self.atomic_write_file(&self.journal_path, &buf)?;
        Ok(compacted.len())
    }

    fn atomic_write_file(&self, target: &Path, bytes: &[u8]) -> Result<(), PipelineError> {
        let parent = target.parent().unwrap_or(&self.namespace_dir);
        let file_name = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cache");
        let seq = self.temp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

        let write_res = (|| -> std::io::Result<()> {
            let mut f = File::create(&tmp_path)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            drop(f);
            // Bounded retry handles transient `PermissionDenied` on Windows when another process
            // or antivirus scanner briefly holds a read handle on `target`.
            let mut last_err = None;
            for attempt in 0..8u32 {
                match fs::rename(&tmp_path, target) {
                    Ok(()) => return Ok(()),
                    Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && attempt < 7 => {
                        last_err = Some(e);
                        std::thread::sleep(Duration::from_millis(1 << attempt.min(4)));
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(last_err.unwrap_or_else(|| std::io::Error::other("rename failed")))
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(PipelineError::cache_io(target.display().to_string(), &err));
        }
        Ok(())
    }
}
