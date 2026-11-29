//! Pass 1 — Memory Coherency & Barrier Pass (MUST RUN STRICTLY BEFORE `lower_addr64`!).
//!
//! Detects:
//! - Any coherent (`glc`/`dlc`) memory access, OR
//! - Any intra-workgroup barrier (`OpControlBarrier` with `Workgroup` scope) coexisting with a
//!   buffer, PSB, storage-image, or Workgroup LDS write.
//!
//! When triggered, upgrades the module to `MemoryModel::Vulkan`, upgrades `0x948` workgroup
//! barriers to `0x6948` (`MakeAvailable | MakeVisible`), tags PSB/SSBO/Workgroup loads/stores
//! with `NonPrivatePointer` (+ `MakePointerVisible`/`MakePointerAvailable`), tags storage image
//! ops with `NonPrivateTexel` (+ `MakeTexelVisible`/`MakeTexelAvailable`), and strips any
//! `Coherent` decoration forbidden under `VulkanMemoryModel`.

use vk_spv_ir::{
    IrModule, IrType, MemoryModel, MemorySemantics, Op, Scope, StorageClass, ValueId,
};

/// Result metadata produced by [`run_vmm_coherency`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmmReport {
    pub upgraded_to_vmm: bool,
    pub writes_buffer: bool,
    pub reads_glc_buffer: bool,
}

/// Runs Pass 1 (`vmm_coherency`) in place on `module`.
pub fn run_vmm_coherency(module: &mut IrModule, has_coherent_mem_op: bool) -> VmmReport {
    let mut has_wg_barrier = false;
    let mut has_shared_write = false;
    let mut writes_buffer = false;
    let mut has_buffer_atomic = false;

    for func in &module.functions {
        for blk in &func.blocks {
            for &inst_id in &blk.insts {
                match &func.inst(inst_id).op {
                    Op::ControlBarrier { mem_scope, .. }
                    | Op::MemoryBarrier { mem_scope, .. } => {
                        if *mem_scope == Scope::Workgroup {
                            has_wg_barrier = true;
                        }
                    }
                    Op::Store { ptr, .. } => {
                        if let Some(sc) = ptr_storage_class(module, *ptr) {
                            match sc {
                                StorageClass::PhysicalStorageBuffer
                                | StorageClass::StorageBuffer => {
                                    has_shared_write = true;
                                    writes_buffer = true;
                                }
                                StorageClass::Workgroup => {
                                    has_shared_write = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    Op::ImageWrite { .. } => {
                        has_shared_write = true;
                    }
                    Op::AtomicStore { ptr, .. }
                    | Op::AtomicExchange { ptr, .. }
                    | Op::AtomicCompareExchange { ptr, .. }
                    | Op::AtomicIAdd { ptr, .. }
                    | Op::AtomicISub { ptr, .. }
                    | Op::AtomicSMin { ptr, .. }
                    | Op::AtomicUMin { ptr, .. }
                    | Op::AtomicSMax { ptr, .. }
                    | Op::AtomicUMax { ptr, .. }
                    | Op::AtomicAnd { ptr, .. }
                    | Op::AtomicOr { ptr, .. }
                    | Op::AtomicXor { ptr, .. } => {
                        has_shared_write = true;
                        if let Some(sc) = ptr_storage_class(module, *ptr)
                            && matches!(
                                sc,
                                StorageClass::PhysicalStorageBuffer | StorageClass::StorageBuffer
                            )
                        {
                            writes_buffer = true;
                            has_buffer_atomic = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let needs_vmm = has_coherent_mem_op || (has_wg_barrier && has_shared_write) || has_buffer_atomic;
    if !needs_vmm {
        return VmmReport {
            upgraded_to_vmm: false,
            writes_buffer,
            reads_glc_buffer: false,
        };
    }

    // 1. Upgrade module memory model to Vulkan and clear any banned Coherent global decorations.
    module.memory_model = MemoryModel::Vulkan;
    for g in &mut module.globals {
        g.decorations.coherent = false;
    }

    // Scope for MakePointerVisible/Available on buffer/image ops:
    // Device scope when glc/dlc/buffer atomics exist, Workgroup scope for intra-workgroup barrier only.
    let buf_scope = if has_coherent_mem_op || has_buffer_atomic {
        Scope::Device
    } else {
        Scope::Workgroup
    };

    // Pre-classify pointer & image storage classes before mutating function instructions.
    let mut load_upgrades: Vec<(usize, usize, StorageClass)> = Vec::new();
    let mut store_upgrades: Vec<(usize, usize, StorageClass)> = Vec::new();
    let mut img_read_upgrades: Vec<(usize, usize)> = Vec::new();
    let mut img_write_upgrades: Vec<(usize, usize)> = Vec::new();

    for (fi, func) in module.functions.iter().enumerate() {
        for (ii, inst) in func.insts.iter().enumerate() {
            match &inst.op {
                Op::Load { ptr, .. } => {
                    if let Some(sc) = ptr_storage_class(module, *ptr)
                        && is_vmm_non_private_sc(sc)
                    {
                        load_upgrades.push((fi, ii, sc));
                    }
                }
                Op::Store { ptr, .. } => {
                    if let Some(sc) = ptr_storage_class(module, *ptr)
                        && is_vmm_non_private_sc(sc)
                    {
                        store_upgrades.push((fi, ii, sc));
                    }
                }
                Op::ImageRead { image, .. } if is_storage_image(module, *image) => {
                    img_read_upgrades.push((fi, ii));
                }
                Op::ImageWrite { image, .. } if is_storage_image(module, *image) => {
                    img_write_upgrades.push((fi, ii));
                }
                _ => {}
            }
        }
    }

    // 2. Upgrade barriers (`0x948` -> `0x6948`).
    for func in &mut module.functions {
        for inst in &mut func.insts {
            match &mut inst.op {
                Op::ControlBarrier {
                    mem_scope,
                    semantics,
                    ..
                }
                | Op::MemoryBarrier {
                    mem_scope,
                    semantics,
                } if *mem_scope == Scope::Workgroup => {
                    *semantics = MemorySemantics::WORKGROUP_VMM_COHERENT;
                }
                _ => {}
            }
        }
    }

    // 3. Tag loads/stores with NonPrivatePointer (+ MakePointerVisible/Available).
    for (fi, ii, sc) in load_upgrades {
        if let Op::Load { access, .. } = &mut module.functions[fi].insts[ii].op {
            access.non_private_pointer = true;
            if matches!(
                sc,
                StorageClass::PhysicalStorageBuffer | StorageClass::StorageBuffer
            ) {
                access.make_pointer_visible = Some(buf_scope);
            }
        }
    }
    for (fi, ii, sc) in store_upgrades {
        if let Op::Store { access, .. } = &mut module.functions[fi].insts[ii].op {
            access.non_private_pointer = true;
            if matches!(
                sc,
                StorageClass::PhysicalStorageBuffer | StorageClass::StorageBuffer
            ) {
                access.make_pointer_available = Some(buf_scope);
            }
        }
    }

    // 4. Tag storage image reads/writes with NonPrivateTexel (+ MakeTexelVisible/Available).
    for (fi, ii) in img_read_upgrades {
        if let Op::ImageRead { operands, .. } = &mut module.functions[fi].insts[ii].op {
            operands.non_private_texel = true;
            operands.make_texel_visible = Some(buf_scope);
        }
    }
    for (fi, ii) in img_write_upgrades {
        if let Op::ImageWrite { operands, .. } = &mut module.functions[fi].insts[ii].op {
            operands.non_private_texel = true;
            operands.make_texel_available = Some(buf_scope);
        }
    }

    VmmReport {
        upgraded_to_vmm: true,
        writes_buffer,
        reads_glc_buffer: has_coherent_mem_op,
    }
}

fn ptr_storage_class(module: &IrModule, val: ValueId) -> Option<StorageClass> {
    match module.ty(module.value_ty(val)) {
        IrType::Pointer { storage_class, .. } => Some(*storage_class),
        _ => None,
    }
}

fn is_vmm_non_private_sc(sc: StorageClass) -> bool {
    matches!(
        sc,
        StorageClass::PhysicalStorageBuffer
            | StorageClass::StorageBuffer
            | StorageClass::Workgroup
    )
}

fn is_storage_image(module: &IrModule, val: ValueId) -> bool {
    matches!(
        module.ty(module.value_ty(val)),
        IrType::Image(img) if img.sampled == 2
    )
}
