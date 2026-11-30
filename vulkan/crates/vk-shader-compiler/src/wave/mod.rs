//! Isolated capability-driven wave lowering strategies.
//!
//! Dispatched strictly on [`vk_spv_ir::WaveLoweringMode`] with zero vendor checks:
//! - [`native::NativeWave`] (`WaveLoweringMode::Native`)
//! - [`split_halves::SplitHalvesWave`] (`WaveLoweringMode::SplitHalves`)
//! - [`emulated_xbuf::EmulatedXbufWave`] (`WaveLoweringMode::EmulatedXbuf`)
//! - [`graphics_partition::GraphicsPartitionWave`] (`WaveLoweringMode::GraphicsPartition`)

pub mod emulated_xbuf;
pub mod graphics_partition;
pub mod native;
mod helpers;
pub mod split_halves;

pub(crate) use helpers::*;

use vk_rdna_decode::DsSwizzleMode;
use vk_spv_ir::{
    BuiltIn, InstFlags, IrBuilder, MemoryAccess, ShaderStage,
    SpecializationKey, StorageClass, ValueId, VarDecorations, WaveLoweringMode, WaveSize,
};

use crate::abi::ShaderAbi;
use crate::error::CompileError;

/// Logical wave lane mask represented strictly in 32-bit halves (zero `Int64` required).
#[derive(Clone, Copy, Debug)]
pub struct LaneMask {
    /// Low 32 lanes (`0..32`).
    pub lo: ValueId,
    /// High 32 lanes (`32..64`), `Some` when `program_wave == Wave64`, `None` for `Wave32`.
    pub hi: Option<ValueId>,
}

/// Bitwise operation applied by `s_*_saveexec_b32/b64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecMaskOp {
    And,
    Or,
    Xor,
    AndN2,
    OrN2,
    Nand,
    Nor,
    Xnor,
}

/// Shared lazily-initialized wave resources owned by the lowering context.
pub struct WaveState {
    pub stage: ShaderStage,
    pub program_wave: WaveSize,
    pub uses_demote: bool,
    pub local_invocation_index: Option<ValueId>,
    pub helper_invocation: Option<ValueId>,
    pub subgroup_local_id: Option<ValueId>,
    /// Workgroup cross-lane exchange scratch array (`[u32; xbuf_len]`) for `EmulatedXbuf` and
    /// Wave64 `SplitHalves`.
    pub xbuf_var: Option<ValueId>,
    pub xbuf_len: u32,
    /// Exact workgroup invocation count (`tx * ty * tz`, min 1) for partial-wave bounds guards.
    pub wg_threads: u32,
}

impl WaveState {
    /// Initializes wave lowering resources for the active [`WaveLoweringMode`].
    pub fn init(
        b: &mut IrBuilder,
        abi: &ShaderAbi,
        key: &SpecializationKey,
    ) -> Result<Self, CompileError> {
        let [tx, ty, tz] = abi.meta.num_threads;
        let actual_wg = tx.max(1).saturating_mul(ty.max(1)).saturating_mul(tz.max(1));
        let w = key.program_wave.lanes();
        let xbuf_slots = actual_wg.div_ceil(w).saturating_mul(w).max(w);
        let needs_xbuf = match key.wave_mode {
            WaveLoweringMode::EmulatedXbuf => true,
            WaveLoweringMode::SplitHalves => {
                key.program_wave == WaveSize::Wave64 && key.stage.has_workgroup_memory()
            }
            WaveLoweringMode::Native | WaveLoweringMode::GraphicsPartition => false,
        };

        let (xbuf_var, xbuf_len) = if needs_xbuf {
            let xbuf_bytes = xbuf_slots.saturating_mul(4);
            let total_bytes = abi.meta.lds_bytes.saturating_add(xbuf_bytes);
            if total_bytes > key.max_shared_memory {
                return Err(CompileError::SharedMemoryExceeded {
                    required_bytes: total_bytes,
                    limit_bytes: key.max_shared_memory,
                });
            }
            let u32_ty = b.ty_u32();
            let len_val = b.const_u32(xbuf_slots);
            let arr_ty = b.ty_array(u32_ty, len_val, None);
            let (_, v) = b.add_global(
                StorageClass::Workgroup,
                arr_ty,
                VarDecorations::default(),
                Some("x_buf"),
            );
            (Some(v), xbuf_slots)
        } else {
            (None, 0)
        };

        Ok(Self {
            stage: key.stage,
            program_wave: key.program_wave,
            uses_demote: key.sample_mask_demote,
            local_invocation_index: abi.local_invocation_index,
            helper_invocation: abi.helper_invocation,
            subgroup_local_id: None,
            xbuf_var,
            xbuf_len,
            wg_threads: actual_wg,
        })
    }

    /// Lazily declares and loads `BuiltIn::SubgroupLocalInvocationId` (forbidden in `EmulatedXbuf`).
    pub fn load_subgroup_local_id(&mut self, b: &mut IrBuilder) -> ValueId {
        let var = if let Some(v) = self.subgroup_local_id {
            v
        } else {
            let u32_ty = b.ty_u32();
            let (_, v) = b.add_global(
                StorageClass::Input,
                u32_ty,
                VarDecorations {
                    builtin: Some(BuiltIn::SubgroupLocalInvocationId),
                    flat: self.stage == ShaderStage::Fragment,
                    ..Default::default()
                },
                Some("gl_SubgroupInvocationID"),
            );
            self.subgroup_local_id = Some(v);
            v
        };
        let u32_ty = b.ty_u32();
        b.load(u32_ty, var, MemoryAccess::NONE, InstFlags::NONE)
    }

    /// Loads `BuiltIn::LocalInvocationIndex` (defaults to `0` if unavailable).
    pub fn load_local_invocation_index(&self, b: &mut IrBuilder) -> ValueId {
        if let Some(var) = self.local_invocation_index {
            let u32_ty = b.ty_u32();
            b.load(u32_ty, var, MemoryAccess::NONE, InstFlags::NONE)
        } else {
            b.const_u32(0)
        }
    }

    /// Reads whether the current fragment invocation is a helper lane (fresh `OpIsHelperInvocationEXT`
    /// whenever demote is enabled, never stale `BuiltIn::HelperInvocation`!).
    pub fn load_is_helper(&mut self, b: &mut IrBuilder) -> ValueId {
        if self.uses_demote {
            b.is_helper_invocation()
        } else {
            let var = if let Some(v) = self.helper_invocation {
                v
            } else {
                let bool_ty = b.ty_bool();
                let (_, v) = b.add_global(
                    StorageClass::Input,
                    bool_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::HelperInvocation),
                        ..Default::default()
                    },
                    Some("gl_HelperInvocation"),
                );
                self.helper_invocation = Some(v);
                v
            };
            let bool_ty = b.ty_bool();
            b.load(bool_ty, var, MemoryAccess::NONE, InstFlags::NONE)
        }
    }
}

/// Capability-driven wave lowering interface implemented by all 4 isolated wave modules.
pub trait WaveOps {
    fn lane_id(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId;
    fn active_exec_mask(&self, b: &mut IrBuilder, st: &mut WaveState, active: ValueId) -> LaneMask;
    fn ballot(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> LaneMask;
    fn any(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> ValueId;
    fn readfirstlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> ValueId;
    fn readlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lane: ValueId,
    ) -> ValueId;
    fn permute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        dst_lane: ValueId,
        active: ValueId,
    ) -> ValueId;
    fn bpermute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        src_lane: ValueId,
        active: ValueId,
    ) -> ValueId;
    fn ds_swizzle(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        mode: DsSwizzleMode,
        active: ValueId,
    ) -> ValueId;
    /// Evaluates DPP16 on `src0` (`val`), returning `(src0_val, dst_write_en)` where `dst_write_en`
    /// enforces `row_mask`, `bank_mask`, and `bound_ctrl:0` (preserving `old_vdst` on masked/OOB lanes).
    #[allow(clippy::too_many_arguments)]
    fn dpp16(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
        active: ValueId,
    ) -> (ValueId, ValueId);
    fn dpp8(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lanes: [u8; 8],
        fi: bool,
        active: ValueId,
    ) -> ValueId;
    fn cmp_to_mask(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        pred: ValueId,
        active: ValueId,
    ) -> LaneMask;
    fn exec_save_and_mask(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        active: ValueId,
        rhs: LaneMask,
        op: ExecMaskOp,
    ) -> (LaneMask, ValueId);
    fn exec_restore(&self, b: &mut IrBuilder, st: &mut WaveState, mask: LaneMask) -> ValueId;
    /// Broadcasts a descriptor index to wave-uniform form; returns `(val, needs_non_uniform)`.
    fn desc_uniform(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> (ValueId, bool);
}

/// Static dispatch enum wrapping the 4 completely isolated wave lowering strategies.
#[derive(Clone, Copy, Debug)]
pub enum WaveLowering {
    Native(native::NativeWave),
    SplitHalves(split_halves::SplitHalvesWave),
    EmulatedXbuf(emulated_xbuf::EmulatedXbufWave),
    GraphicsPartition(graphics_partition::GraphicsPartitionWave),
}

impl WaveLowering {
    /// Selects the isolated wave lowering module purely from [`WaveLoweringMode`].
    #[inline]
    pub const fn from_mode(mode: WaveLoweringMode) -> Self {
        match mode {
            WaveLoweringMode::Native => Self::Native(native::NativeWave),
            WaveLoweringMode::SplitHalves => Self::SplitHalves(split_halves::SplitHalvesWave),
            WaveLoweringMode::EmulatedXbuf => Self::EmulatedXbuf(emulated_xbuf::EmulatedXbufWave),
            WaveLoweringMode::GraphicsPartition => {
                Self::GraphicsPartition(graphics_partition::GraphicsPartitionWave)
            }
        }
    }
}

impl WaveOps for WaveLowering {
    fn lane_id(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId {
        match self {
            Self::Native(w) => w.lane_id(b, st),
            Self::SplitHalves(w) => w.lane_id(b, st),
            Self::EmulatedXbuf(w) => w.lane_id(b, st),
            Self::GraphicsPartition(w) => w.lane_id(b, st),
        }
    }
    fn active_exec_mask(&self, b: &mut IrBuilder, st: &mut WaveState, active: ValueId) -> LaneMask {
        match self {
            Self::Native(w) => w.active_exec_mask(b, st, active),
            Self::SplitHalves(w) => w.active_exec_mask(b, st, active),
            Self::EmulatedXbuf(w) => w.active_exec_mask(b, st, active),
            Self::GraphicsPartition(w) => w.active_exec_mask(b, st, active),
        }
    }
    fn ballot(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> LaneMask {
        match self {
            Self::Native(w) => w.ballot(b, st, pred),
            Self::SplitHalves(w) => w.ballot(b, st, pred),
            Self::EmulatedXbuf(w) => w.ballot(b, st, pred),
            Self::GraphicsPartition(w) => w.ballot(b, st, pred),
        }
    }
    fn any(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> ValueId {
        match self {
            Self::Native(w) => w.any(b, st, pred),
            Self::SplitHalves(w) => w.any(b, st, pred),
            Self::EmulatedXbuf(w) => w.any(b, st, pred),
            Self::GraphicsPartition(w) => w.any(b, st, pred),
        }
    }
    fn readfirstlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> ValueId {
        match self {
            Self::Native(w) => w.readfirstlane(b, st, val, active),
            Self::SplitHalves(w) => w.readfirstlane(b, st, val, active),
            Self::EmulatedXbuf(w) => w.readfirstlane(b, st, val, active),
            Self::GraphicsPartition(w) => w.readfirstlane(b, st, val, active),
        }
    }
    fn readlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lane: ValueId,
    ) -> ValueId {
        match self {
            Self::Native(w) => w.readlane(b, st, val, lane),
            Self::SplitHalves(w) => w.readlane(b, st, val, lane),
            Self::EmulatedXbuf(w) => w.readlane(b, st, val, lane),
            Self::GraphicsPartition(w) => w.readlane(b, st, val, lane),
        }
    }
    fn permute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        dst_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        match self {
            Self::Native(w) => w.permute(b, st, val, dst_lane, active),
            Self::SplitHalves(w) => w.permute(b, st, val, dst_lane, active),
            Self::EmulatedXbuf(w) => w.permute(b, st, val, dst_lane, active),
            Self::GraphicsPartition(w) => w.permute(b, st, val, dst_lane, active),
        }
    }
    fn bpermute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        src_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        match self {
            Self::Native(w) => w.bpermute(b, st, val, src_lane, active),
            Self::SplitHalves(w) => w.bpermute(b, st, val, src_lane, active),
            Self::EmulatedXbuf(w) => w.bpermute(b, st, val, src_lane, active),
            Self::GraphicsPartition(w) => w.bpermute(b, st, val, src_lane, active),
        }
    }
    fn ds_swizzle(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        mode: DsSwizzleMode,
        active: ValueId,
    ) -> ValueId {
        match self {
            Self::Native(w) => w.ds_swizzle(b, st, val, mode, active),
            Self::SplitHalves(w) => w.ds_swizzle(b, st, val, mode, active),
            Self::EmulatedXbuf(w) => w.ds_swizzle(b, st, val, mode, active),
            Self::GraphicsPartition(w) => w.ds_swizzle(b, st, val, mode, active),
        }
    }
    fn dpp16(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
        active: ValueId,
    ) -> (ValueId, ValueId) {
        match self {
            Self::Native(w) => {
                w.dpp16(b, st, val, ctrl, row_mask, bank_mask, bound_ctrl, fi, active)
            }
            Self::SplitHalves(w) => {
                w.dpp16(b, st, val, ctrl, row_mask, bank_mask, bound_ctrl, fi, active)
            }
            Self::EmulatedXbuf(w) => {
                w.dpp16(b, st, val, ctrl, row_mask, bank_mask, bound_ctrl, fi, active)
            }
            Self::GraphicsPartition(w) => {
                w.dpp16(b, st, val, ctrl, row_mask, bank_mask, bound_ctrl, fi, active)
            }
        }
    }
    fn dpp8(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lanes: [u8; 8],
        fi: bool,
        active: ValueId,
    ) -> ValueId {
        match self {
            Self::Native(w) => w.dpp8(b, st, val, lanes, fi, active),
            Self::SplitHalves(w) => w.dpp8(b, st, val, lanes, fi, active),
            Self::EmulatedXbuf(w) => w.dpp8(b, st, val, lanes, fi, active),
            Self::GraphicsPartition(w) => w.dpp8(b, st, val, lanes, fi, active),
        }
    }
    fn cmp_to_mask(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        pred: ValueId,
        active: ValueId,
    ) -> LaneMask {
        match self {
            Self::Native(w) => w.cmp_to_mask(b, st, pred, active),
            Self::SplitHalves(w) => w.cmp_to_mask(b, st, pred, active),
            Self::EmulatedXbuf(w) => w.cmp_to_mask(b, st, pred, active),
            Self::GraphicsPartition(w) => w.cmp_to_mask(b, st, pred, active),
        }
    }
    fn exec_save_and_mask(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        active: ValueId,
        rhs: LaneMask,
        op: ExecMaskOp,
    ) -> (LaneMask, ValueId) {
        match self {
            Self::Native(w) => w.exec_save_and_mask(b, st, active, rhs, op),
            Self::SplitHalves(w) => w.exec_save_and_mask(b, st, active, rhs, op),
            Self::EmulatedXbuf(w) => w.exec_save_and_mask(b, st, active, rhs, op),
            Self::GraphicsPartition(w) => w.exec_save_and_mask(b, st, active, rhs, op),
        }
    }
    fn exec_restore(&self, b: &mut IrBuilder, st: &mut WaveState, mask: LaneMask) -> ValueId {
        match self {
            Self::Native(w) => w.exec_restore(b, st, mask),
            Self::SplitHalves(w) => w.exec_restore(b, st, mask),
            Self::EmulatedXbuf(w) => w.exec_restore(b, st, mask),
            Self::GraphicsPartition(w) => w.exec_restore(b, st, mask),
        }
    }
    fn desc_uniform(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> (ValueId, bool) {
        match self {
            Self::Native(w) => w.desc_uniform(b, st, val, active),
            Self::SplitHalves(w) => w.desc_uniform(b, st, val, active),
            Self::EmulatedXbuf(w) => w.desc_uniform(b, st, val, active),
            Self::GraphicsPartition(w) => w.desc_uniform(b, st, val, active),
        }
    }
}

