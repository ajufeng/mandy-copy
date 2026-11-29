//! Shared helpers for the Wave 4.1 hardware qualification & forced-strategy stress matrix.
//!
//! Strictly capability-driven (zero vendor IDs or vendor names) and platform-clean across
//! Linux and Windows (`x86_64-pc-windows-gnu`).

pub mod quirks_high;
pub mod quirks_low;
pub mod shadow_and_devlost;
pub mod strategy_stress;
pub mod wave_sample_mask;

use std::ffi::c_void;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use ash::vk;
use vk_backend::{
    DeviceSelection, QueueRole, SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance,
    ZERO_PAGE_BYTES,
};
use vk_hle_bridge::{BridgeError, RuntimeConfig, VulkanRuntimeHost};
use vk_memory::{
    MemoryBackingKind, MemoryCapabilities, arena_buffer_create_flags, arena_buffer_usage_flags,
    select_memory_type, vk_memory_allocate_flags_info,
};
use vk_scheduler::{GateStats, QueueTicket, SchedulerHandle, SubmitGate, SubmitGateGuard, SubmitWork};

/// Fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers, clean-room).
#[rustfmt::skip]
pub const FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047,
    0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a,
    0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
    0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b,
    0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012,
    0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b,
    0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e,
    0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
    0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020,
    0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e,
    0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b, 0x00000006, 0x00000023,
    0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003,
    0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d,
    0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022,
    0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

/// Push-constant `vec4 color` fragment shader (offset 0..16, SPIR-V 1.5, clean-room).
#[rustfmt::skip]
pub const COLOR_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008,
    0x00000009, 0x00000003, 0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000009,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009,
    0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011,
    0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
];

/// Boots a headless `VulkanRuntimeHost` with Khronos VVL + Synchronization Validation enabled,
/// honoring environment device selection (`MESA_VK_DEVICE_SELECT` / `LEONIDA_VK_DEVICE`) with
/// zero hardcoded vendor IDs.
///
/// Only returns `None` (SKIP) when `allow_backend_skip == true` AND the failure is strictly a
/// Vulkan ICD/device backend availability error (`BridgeError::Backend(_)`). All other errors
/// (and any failure on subsequent strategy/tier iterations) panic immediately so no matrix case
/// can silently skip to false-green!
pub fn try_boot_vvl_host_opt(
    mut cfg: RuntimeConfig,
    allow_backend_skip: bool,
) -> Option<VulkanRuntimeHost> {
    cfg.surface_mode = SurfaceMode::Headless;
    cfg.validation = ValidationMode::Enabled;
    cfg.synchronization_validation = true;
    cfg.device_selection = DeviceSelection::from_env();
    match VulkanRuntimeHost::new_headless(cfg) {
        Ok(host) => Some(host),
        Err(BridgeError::Backend(err)) if allow_backend_skip => {
            eprintln!("SKIP: Vulkan backend unavailable on this host: {err}");
            None
        }
        Err(err) => panic!("VulkanRuntimeHost boot failed unexpectedly: {err}"),
    }
}

/// Convenience wrapper for single-host tests (`allow_backend_skip = true`).
pub fn try_boot_vvl_host(cfg: RuntimeConfig) -> Option<VulkanRuntimeHost> {
    try_boot_vvl_host_opt(cfg, true)
}

/// Validates a SPIR-V word stream with `spirv-val --target-env vulkan1.3` when available.
pub fn validate_spirv_with_spirv_val(words: &[u32], label: &str) {
    let bin = if Path::new("/usr/bin/spirv-val").exists() {
        "/usr/bin/spirv-val"
    } else {
        "spirv-val"
    };
    let mut spv_bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut child = match Command::new(bin)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("SKIP spirv-val ({label}): binary not present on this host");
            return;
        }
        Err(e) => panic!("failed to spawn spirv-val for {label}: {e}"),
    };
    child
        .stdin
        .take()
        .expect("spirv-val stdin")
        .write_all(&spv_bytes)
        .expect("write SPIR-V bytes to spirv-val");
    let output = child.wait_with_output().expect("wait spirv-val");
    assert!(
        output.status.success(),
        "spirv-val --target-env vulkan1.3 failed for {label}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Asserts zero VVL/SyncVal errors on `instance` and zero `quiescence_heuristic_releases`.
pub fn assert_zero_vvl_and_quiescence(
    instance: &VulkanInstance,
    gate_stats: Option<GateStats>,
    ctx: &str,
) {
    if let Some(gs) = gate_stats {
        assert_eq!(
            gs.quiescence_heuristic_releases, 0,
            "expected 0 quiescence_heuristic_releases during {ctx}, got {}",
            gs.quiescence_heuristic_releases
        );
    }
    let count = instance.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL/SyncVal errors during {ctx}, got {count}: {:?}",
        instance.validation_errors()
    );
}

/// Clean-room RDNA2 compute kernel that copies 1 u32 per lane from `s[0:1]` to `s[2:3]`:
/// ```text
/// v_lshlrev_b32_e32 v1, 2, v0          ; byte offset = lane * 4
/// global_load_dword v2, v1, s[0:1]     ; v2 = *(u32*)(src_bda + lane*4)
/// s_waitcnt vmcnt(0)
/// global_store_dword v1, v2, s[2:3]    ; *(u32*)(dst_bda + lane*4) = v2
/// s_endpgm
/// ```
pub fn rdna2_copy_u32_lanes_kernel() -> Vec<u8> {
    let words: [u32; 7] = [
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8000, // global_load_dword v2, v1, s[0:1] (w0)
        0x0200_0001, // vdst=2, saddr=0 (s[0:1]), addr=1 (v1)
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC70_8000, // global_store_dword v1, v2, s[2:3] (w0)
        0x0002_0201, // saddr=2 (s[2:3]), data=2 (v2), addr=1 (v1)
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Clean-room RDNA2 compute kernel performing GPU-authored 64-bit BDA pointer chasing:
/// ```text
/// v_lshlrev_b32_e32 v1, 3, v0          ; ptr table offset = lane * 8
/// global_load_dwordx2 v[2:3], v1, s[0:1] ; v[2:3] = *(u64*)(ptr_table_bda + lane*8)
/// s_waitcnt vmcnt(0)
/// v_add_nc_u32_e32 v4, s2, v0          ; val = magic + lane
/// global_store_dword v[2:3], v4, off   ; *(u32*)(chased_bda) = val
/// s_endpgm
/// ```
pub fn rdna2_pointer_chase_kernel() -> Vec<u8> {
    let words: [u32; 8] = [
        0x3402_0083, // v_lshlrev_b32_e32 v1, 3, v0
        0xDC34_8000, // global_load_dwordx2 v[2:3], v1, s[0:1] (w0)
        0x0200_0001, // vdst=2, saddr=0 (s[0:1]), addr=1 (v1)
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x4A08_0002, // v_add_nc_u32_e32 v4, s2, v0
        0xDC70_8000, // global_store_dword v[2:3], v4, off (w0)
        0x007F_0402, // saddr=0x7F (off), data=4 (v4), addr=2 (v[2:3])
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Clean-room RDNA2 compute kernel writing a table of 64-bit GPU BDA pointers
/// (`base_lo + lane*4, base_hi`) into `s[0:1] + lane*8` (caller must assert no 32-bit low-word
/// wrap across `+256` bytes because `v_add_nc_u32_e32` does not propagate carry into `v3`):
/// ```text
/// v_lshlrev_b32_e32 v1, 2, v0            ; v1 = lane * 4
/// v_add_nc_u32_e32  v2, s2, v1           ; v2 = target_bda_lo + lane * 4
/// v_mov_b32_e32     v3, s3               ; v3 = target_bda_hi
/// v_lshlrev_b32_e32 v4, 3, v0            ; v4 = lane * 8
/// global_store_dwordx2 v4, v[2:3], s[0:1]; *(u64*)(ptr_table_bda + lane*8) = v[2:3]
/// s_endpgm
/// ```
pub fn rdna2_author_bda_table_kernel() -> Vec<u8> {
    let words: [u32; 7] = [
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0x4A04_0202, // v_add_nc_u32_e32 v2, s2, v1
        0x7E06_0203, // v_mov_b32_e32 v3, s3
        0x3408_0083, // v_lshlrev_b32_e32 v4, 3, v0
        0xDC74_8000, // global_store_dwordx2 v4, v[2:3], s[0:1] (w0)
        0x0000_0204, // saddr=0 (s[0:1]), data=2 (v[2:3]), addr=4 (v4)
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Initializes all capability-gated core, EDS1, EDS2, and EDS3 dynamic states on `cmd`.
///
/// # Safety
/// `cmd` must be a valid primary `VkCommandBuffer` in recording state on `device`'s Direct family.
pub unsafe fn emit_graphics_dynamic_defaults(device: &VulkanDevice, cmd: vk::CommandBuffer) {
    let raw = device.raw();
    let caps = device.caps();
    // SAFETY: Caller guarantees `cmd` is recording on a graphics-capable queue family.
    unsafe {
        raw.cmd_set_depth_bias(cmd, 0.0, 0.0, 0.0);
        raw.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
        raw.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
        raw.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
        raw.cmd_set_blend_constants(cmd, &[0.0, 0.0, 0.0, 0.0]);
        if caps.depth_bounds {
            raw.cmd_set_depth_bounds(cmd, 0.0, 1.0);
        }
        if caps.extended_dynamic_state {
            raw.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
            raw.cmd_set_front_face(cmd, vk::FrontFace::COUNTER_CLOCKWISE);
            raw.cmd_set_depth_test_enable(cmd, false);
            raw.cmd_set_depth_write_enable(cmd, false);
            raw.cmd_set_depth_compare_op(cmd, vk::CompareOp::ALWAYS);
            raw.cmd_set_stencil_test_enable(cmd, false);
            raw.cmd_set_stencil_op(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::CompareOp::ALWAYS,
            );
            raw.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
            if caps.depth_bounds {
                raw.cmd_set_depth_bounds_test_enable(cmd, false);
            }
        }
        if caps.extended_dynamic_state2 {
            raw.cmd_set_rasterizer_discard_enable(cmd, false);
            raw.cmd_set_depth_bias_enable(cmd, false);
            raw.cmd_set_primitive_restart_enable(cmd, false);
        }
        if caps.extended_dynamic_state3
            && let Some(ref eds3) = device.extensions().extended_dynamic_state3
        {
            let max_att = (caps.descriptor_limits.max_color_attachments as usize).clamp(1, 8);
            if caps.eds3_polygon_mode {
                eds3.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
            }
            if caps.eds3_color_write_mask {
                let masks = [vk::ColorComponentFlags::RGBA; 8];
                eds3.cmd_set_color_write_mask(cmd, 0, &masks[..max_att]);
            }
            if caps.eds3_sample_mask {
                eds3.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[0xFFFF_FFFF]);
            }
            if caps.eds3_color_blend_enable {
                let enables = [vk::FALSE; 8];
                eds3.cmd_set_color_blend_enable(cmd, 0, &enables[..max_att]);
            }
            if caps.eds3_color_blend_equation {
                let eq = vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ZERO)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD);
                let eqs = [eq; 8];
                eds3.cmd_set_color_blend_equation(cmd, 0, &eqs[..max_att]);
            }
            if caps.eds3_depth_clamp_enable {
                eds3.cmd_set_depth_clamp_enable(cmd, false);
            }
            if caps.eds3_depth_clip_enable {
                eds3.cmd_set_depth_clip_enable(cmd, true);
            }
        }
    }
}

/// Custom [`SubmitGate`] that can pause physical queue-owner threads inside `enter_submit()`
/// on demand (used by the 1 µs `SUBMIT_ASYNC` overwrite isolation stress test).
pub struct BlockingSubmitGate {
    hold: Mutex<bool>,
    cv: Condvar,
    blocked_waiters: AtomicUsize,
    entered_count: AtomicUsize,
    hold_enabled: AtomicBool,
}

/// RAII guard keeping [`BlockingSubmitGate`] held and unconditionally releasing it on `Drop`
/// (prevents `QueueScheduler::drop` deadlocks if an assertion panics while the gate is held).
pub struct GateHoldGuard<'a> {
    gate: &'a BlockingSubmitGate,
}

impl Drop for GateHoldGuard<'_> {
    fn drop(&mut self) {
        self.gate.set_held(false);
    }
}

impl BlockingSubmitGate {
    pub fn new(initially_held: bool) -> Arc<Self> {
        Arc::new(Self {
            hold: Mutex::new(initially_held),
            cv: Condvar::new(),
            blocked_waiters: AtomicUsize::new(0),
            entered_count: AtomicUsize::new(0),
            hold_enabled: AtomicBool::new(initially_held),
        })
    }

    pub fn set_held(&self, held: bool) {
        self.hold_enabled.store(held, Ordering::Release);
        let mut g = self.hold.lock().expect("BlockingSubmitGate lock");
        *g = held;
        if !held {
            self.cv.notify_all();
        }
    }

    /// Arms the gate and returns an RAII guard that releases it unconditionally on drop.
    pub fn hold_guard(&self) -> GateHoldGuard<'_> {
        self.set_held(true);
        GateHoldGuard { gate: self }
    }

    pub fn blocked_waiters(&self) -> usize {
        self.blocked_waiters.load(Ordering::Acquire)
    }

    pub fn entered_count(&self) -> usize {
        self.entered_count.load(Ordering::Acquire)
    }
}

impl SubmitGate for BlockingSubmitGate {
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        self.entered_count.fetch_add(1, Ordering::AcqRel);
        if self.hold_enabled.load(Ordering::Acquire) {
            let mut g = self.hold.lock().expect("BlockingSubmitGate lock");
            if *g {
                self.blocked_waiters.fetch_add(1, Ordering::AcqRel);
                while *g {
                    g = self.cv.wait(g).expect("BlockingSubmitGate wait");
                }
                self.blocked_waiters.fetch_sub(1, Ordering::AcqRel);
            }
        }
        SubmitGateGuard::noop()
    }
}

/// RAII command pool with pre-allocated primary command buffers, destroyed cleanly on `Drop`.
pub struct OwnedCommandPool {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    pub cmds: Vec<vk::CommandBuffer>,
}

impl OwnedCommandPool {
    pub fn new_direct(device: Arc<VulkanDevice>, count: u32) -> Self {
        let fam = device.queues().direct.family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(fam);
        // SAFETY: `device` is live and `fam` is the Direct queue family.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .expect("create OwnedCommandPool")
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: `pool` belongs to `device`.
        let cmds = match unsafe { device.raw().allocate_command_buffers(&alloc_ci) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Clean up `pool` before panicking on allocation failure.
                unsafe { device.raw().destroy_command_pool(pool, None) };
                panic!("allocate_command_buffers failed: {e:?}");
            }
        };
        Self { device, pool, cmds }
    }
}

impl Drop for OwnedCommandPool {
    fn drop(&mut self) {
        // SAFETY: Caller declares `OwnedCommandPool` before `QueueScheduler` so GPU work drains
        // idle before `Drop` destroys `self.pool`.
        unsafe {
            self.device.raw().destroy_command_pool(self.pool, None);
        }
    }
}

/// RAII COM guard calling `IUnknown::Release` (slot 2) unconditionally on `Drop`.
pub struct ComGuard {
    raw: *mut c_void,
}

impl ComGuard {
    /// Wraps a newly created non-null COM object pointer.
    ///
    /// # Safety
    /// `raw` must be a valid COM object pointer whose vtable slot 2 is `IUnknown::Release`.
    pub unsafe fn new(raw: *mut c_void) -> Self {
        assert!(!raw.is_null(), "ComGuard received null COM pointer");
        Self { raw }
    }

    #[inline]
    pub fn as_raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is a live COM object whose vtable slot 2 is `IUnknown::Release`.
        unsafe {
            type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
            let vtbl = *(self.raw as *const *const vk_d3d12x::VtableSlot);
            let rel: ReleaseFn = std::mem::transmute(*vtbl.add(2));
            let _ = rel(self.raw);
        }
    }
}

/// RAII one-shot primary command pool + command buffer on `QueueRole::Direct`.
pub struct OneShotDirectCmd {
    pool: OwnedCommandPool,
    pub cmd: vk::CommandBuffer,
}

impl OneShotDirectCmd {
    pub fn begin(device: Arc<VulkanDevice>) -> Self {
        let pool = OwnedCommandPool::new_direct(Arc::clone(&device), 1);
        let cmd = pool.cmds[0];
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is freshly allocated from `pool`.
        unsafe {
            device
                .raw()
                .begin_command_buffer(cmd, &begin_ci)
                .expect("begin one-shot cmd");
        }
        Self { pool, cmd }
    }

    pub fn end_submit_and_wait(self, scheduler: &SchedulerHandle) -> QueueTicket {
        // SAFETY: Matching `begin_command_buffer` succeeded in `Self::begin`.
        unsafe {
            self.pool
                .device
                .raw()
                .end_command_buffer(self.cmd)
                .expect("end one-shot cmd");
        }
        let work = SubmitWork::from_command_buffer(self.cmd);
        // SAFETY: `self.cmd` is executable on `QueueRole::Direct` and `self.pool` stays alive
        // until `wait_ticket` retires on the GPU before `Drop`.
        let outcome = unsafe { scheduler.submit(QueueRole::Direct, work) }
            .expect("submit one-shot")
            .wait()
            .expect("dispatch one-shot");
        assert!(
            scheduler
                .wait_ticket(outcome.ticket, Duration::from_secs(5))
                .expect("wait one-shot ticket"),
            "one-shot GPU submission timed out"
        );
        outcome.ticket
    }
}

/// Real Vulkan sparse BDA `VkBuffer` + single 64 KiB physical sparse backing allocation whose
/// memory flags and host-mapping strictly obey `MemoryBackingKind`.
pub struct SparsePageFixture {
    device: Arc<VulkanDevice>,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub device_address: u64,
    pub strategy: MemoryBackingKind,
    mapped: Option<*mut u8>,
    pub sparse_map_calls: usize,
}

impl SparsePageFixture {
    pub fn new(device: Arc<VulkanDevice>, strategy: MemoryBackingKind, num_pages: u64) -> Self {
        let raw = device.raw();
        let arena_caps = device.arena_capabilities();
        let unique_fams = device.queues().unique_family_indices();
        let total_size = num_pages.max(1) * ZERO_PAGE_BYTES;

        let mut ci = vk::BufferCreateInfo::default()
            .flags(arena_buffer_create_flags(false))
            .size(total_size)
            .usage(arena_buffer_usage_flags(&arena_caps));
        if unique_fams.len() > 1 {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&unique_fams);
        } else {
            ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        // SAFETY: `ci` uses probed sparse buffer create/usage flags.
        let buffer = unsafe { raw.create_buffer(&ci, None) }.expect("create sparse buffer");
        // SAFETY: `buffer` belongs to `device`.
        let reqs = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let mem_facts: &MemoryCapabilities = device.vulkan_memory_facts();

        let (required, preferred, allow_map) = match strategy {
            MemoryBackingKind::RebarHostSparse => (
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                true,
            ),
            MemoryBackingKind::DeviceLocalStagedSparse => (
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            ),
            MemoryBackingKind::HeadlessLavapipeSparse => (
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::empty(),
                true,
            ),
        };
        let mem_type = select_memory_type(
            mem_facts,
            reqs.memory_type_bits,
            required,
            preferred,
            ZERO_PAGE_BYTES,
        )
        .expect("select sparse page memory type");

        let mut flags_info = vk_memory_allocate_flags_info(false);
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(ZERO_PAGE_BYTES)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        // SAFETY: `mem_type` satisfies `reqs.memory_type_bits` and `DEVICE_ADDRESS` flag is set.
        let memory = unsafe { raw.allocate_memory(&alloc_ci, None) }.expect("alloc sparse page");

        let (mapped, sparse_map_calls) = if allow_map {
            // SAFETY: `RebarHostSparse` guarantees `HOST_VISIBLE | HOST_COHERENT` memory type.
            let ptr = unsafe {
                raw.map_memory(memory, 0, ZERO_PAGE_BYTES, vk::MemoryMapFlags::empty())
                    .expect("map host-visible sparse unit")
            };
            (Some(ptr.cast::<u8>()), 1)
        } else {
            // Hard invariant for DeviceLocalStagedSparse: ZERO `vkMapMemory` on sparse units!
            (None, 0)
        };

        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: `buffer` has `SHADER_DEVICE_ADDRESS` usage.
        let device_address = unsafe { raw.get_buffer_device_address(&addr_info) };

        Self {
            device,
            buffer,
            memory,
            size: total_size,
            device_address,
            strategy,
            mapped,
            sparse_map_calls,
        }
    }

    /// Writes directly into the host-mapped sparse page (only valid when `mapped.is_some()`).
    pub fn direct_host_write(&self, offset: usize, bytes: &[u8]) {
        let ptr = self
            .mapped
            .expect("direct_host_write only permitted on host-mapped RebarHostSparse");
        assert!(offset + bytes.len() <= ZERO_PAGE_BYTES as usize);
        // SAFETY: `[offset..offset + bytes.len())` is within the mapped 64 KiB sparse unit.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(offset), bytes.len());
        }
    }
}

impl Drop for SparsePageFixture {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Caller drains GPU idle before dropping `SparsePageFixture`.
        unsafe {
            if self.mapped.is_some() {
                raw.unmap_memory(self.memory);
            }
            raw.destroy_buffer(self.buffer, None);
            raw.free_memory(self.memory, None);
        }
    }
}
