//! Reachability-driven SPIR-V capability/extension collector, RPO block ordering,
//! and SPIR-V 1.4+ transitive `OpEntryPoint` interface closure.
//!
//! Uses `BTreeSet` / sorted `Vec` exclusively so emitted `OpCapability`, `OpExtension`,
//! types, globals, functions, and `OpEntryPoint` interface lists are 100% deterministic.

use std::collections::BTreeSet;

use vk_spv_ir::{
    AddressingModel, BlockId, BuiltIn, ConstValue, ExecutionMode, FuncId, GlobalVar, ImageDim,
    ImageFormat, InstFlags, IrFunction, IrModule, IrType, MemoryModel, Op, Scope, ShaderStage,
    StorageClass, TypeId, ValueDef, ValueId, VarId,
};

use crate::constants::cap;

/// Deduplicated, deterministically ordered reachability & capability metadata for an [`IrModule`].
#[derive(Debug, Default)]
pub struct CollectedMeta {
    pub capabilities: BTreeSet<u32>,
    pub extensions: BTreeSet<&'static str>,
    pub uses_glsl_ext: bool,
    /// Reachable functions in deterministic emit order (helpers ascending by `FuncId`, entry last).
    pub reachable_funcs: Vec<FuncId>,
    /// Reachable blocks in Reverse Post-Order per `FuncId` (index by `func.index()`).
    pub func_rpo_blocks: Vec<Vec<BlockId>>,
    /// Reachable types (in `TypeId` order) — dead arena types (e.g. post-`lower_addr64` `U64`)
    /// are excluded so they cannot leak unwanted capabilities like `Int64`.
    pub reachable_types: BTreeSet<TypeId>,
    /// Reachable module-scope constant / spec-const / undef `ValueId`s.
    pub reachable_module_values: BTreeSet<ValueId>,
    /// SPIR-V 1.4+ transitive interface closure of global `VarId`s referenced by `entry_func`,
    /// ordered deterministically with `%ms_cull` strictly before `%ms_out_vtx`.
    pub entry_interface: Vec<VarId>,
}

/// Computes reachable basic blocks of `func` in Reverse Post-Order starting at `BlockId(0)`.
///
/// Guarantees `BlockId(0)` is always first (required for `StorageClass::Function` locals) and
/// every dominator strictly precedes every block it dominates in reducible CFGs.
pub fn compute_reachable_rpo(func: &IrFunction) -> Vec<BlockId> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();

    visited[0] = true;
    let mut succs0 = Vec::new();
    if let Some(term) = &func.blocks[0].terminator {
        term.for_each_successor(|s| {
            if s.index() < n {
                succs0.push(s);
            }
        });
    }
    stack.push((BlockId(0), 0, succs0));

    while let Some((b, idx, succs)) = stack.last_mut() {
        if *idx < succs.len() {
            let next = succs[*idx];
            *idx += 1;
            if !visited[next.index()] {
                visited[next.index()] = true;
                let mut next_succs = Vec::new();
                if let Some(term) = &func.blocks[next.index()].terminator {
                    term.for_each_successor(|s| {
                        if s.index() < n {
                            next_succs.push(s);
                        }
                    });
                }
                stack.push((next, 0, next_succs));
            }
        } else {
            let finished = *b;
            stack.pop();
            postorder.push(finished);
        }
    }

    postorder.reverse();
    // Ensure any `MergeInfo` target of a reachable block (e.g. a merge block after returning arms)
    // is also emitted so `OpSelectionMerge`/`OpLoopMerge` never references an unallocated ID 0.
    let mut i = 0;
    while i < postorder.len() {
        let b = postorder[i];
        if let Some(merge) = func.blocks[b.index()].merge {
            match merge {
                vk_spv_ir::MergeInfo::Selection { merge, .. } => {
                    if merge.index() < n && !visited[merge.index()] {
                        visited[merge.index()] = true;
                        postorder.push(merge);
                    }
                }
                vk_spv_ir::MergeInfo::Loop { merge, cont, .. } => {
                    if cont.index() < n && !visited[cont.index()] {
                        visited[cont.index()] = true;
                        postorder.push(cont);
                    }
                    if merge.index() < n && !visited[merge.index()] {
                        visited[merge.index()] = true;
                        postorder.push(merge);
                    }
                }
            }
        }
        i += 1;
    }
    postorder
}

/// Inspects `module` from `entry_func` transitively over reachable functions and RPO blocks,
/// collecting every required capability, companion extension, reachable types/values, and
/// SPIR-V 1.4+ entry-point interface closure.
pub fn collect_module_meta(module: &IrModule) -> CollectedMeta {
    let mut meta = CollectedMeta {
        func_rpo_blocks: vec![Vec::new(); module.functions.len()],
        ..Default::default()
    };
    meta.capabilities.insert(cap::SHADER);

    // 1. Discover reachable functions (starting at entry_func) and their RPO block lists.
    let mut visited_funcs = BTreeSet::new();
    let mut func_worklist = vec![module.entry_func];
    let mut referenced_globals = BTreeSet::new();

    while let Some(fid) = func_worklist.pop() {
        if !visited_funcs.insert(fid) || fid.index() >= module.functions.len() {
            continue;
        }
        let func = module.func(fid);
        let rpo = compute_reachable_rpo(func);

        // Mark function return/param/local types & local initializers reachable.
        mark_type_reachable(module, func.ret_ty, &mut meta);
        for &p in &func.params {
            mark_value_reachable(module, p, &mut referenced_globals, &mut meta);
        }
        for lv in &func.local_vars {
            mark_type_reachable(module, lv.pointee_ty, &mut meta);
            mark_type_reachable(module, module.value_ty(lv.value), &mut meta);
            if let Some(init) = lv.initializer {
                mark_value_reachable(module, init, &mut referenced_globals, &mut meta);
            }
        }

        // Walk ONLY reachable blocks in RPO order!
        for &bid in &rpo {
            let blk = func.block(bid);
            for &inst_id in &blk.insts {
                let inst = func.inst(inst_id);
                if let Some(res) = inst.result {
                    mark_type_reachable(module, module.value_ty(res), &mut meta);
                }
                if inst.flags.contains(InstFlags::NON_UNIFORM) {
                    meta.capabilities.insert(cap::SHADER_NON_UNIFORM);
                }
                match &inst.op {
                    Op::Phi(incoming) => {
                        for &(val, _) in incoming {
                            mark_value_reachable(module, val, &mut referenced_globals, &mut meta);
                        }
                    }
                    Op::FunctionCall { func: callee, args } => {
                        for &arg in args {
                            mark_value_reachable(module, arg, &mut referenced_globals, &mut meta);
                        }
                        if !visited_funcs.contains(callee) {
                            func_worklist.push(*callee);
                        }
                    }
                    other => {
                        other.for_each_non_phi_operand(|val| {
                            mark_value_reachable(module, val, &mut referenced_globals, &mut meta);
                        });
                    }
                }
                collect_inst_caps(module, inst.flags, &inst.op, &mut meta);
            }
            if let Some(term) = &blk.terminator {
                term.for_each_operand(|val| {
                    mark_value_reachable(module, val, &mut referenced_globals, &mut meta);
                });
            }
        }

        meta.func_rpo_blocks[fid.index()] = rpo;
    }

    // Order reachable functions deterministically: helpers ascending by FuncId, entry last.
    meta.reachable_funcs = visited_funcs
        .iter()
        .copied()
        .filter(|&fid| fid != module.entry_func)
        .collect();
    if visited_funcs.contains(&module.entry_func) {
        meta.reachable_funcs.push(module.entry_func);
    }

    // 2. Stage-driven capabilities & extensions.
    match module.stage {
        ShaderStage::Geometry => {
            meta.capabilities.insert(cap::GEOMETRY);
        }
        ShaderStage::Mesh => {
            meta.capabilities.insert(cap::MESH_SHADING_EXT);
            meta.extensions.insert("SPV_EXT_mesh_shader");
        }
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute => {}
    }

    // 3. Addressing & memory model capabilities & extensions.
    if module.addressing_model == AddressingModel::PhysicalStorageBuffer64 {
        meta.capabilities
            .insert(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        meta.extensions.insert("SPV_KHR_physical_storage_buffer");
    }
    if module.memory_model == MemoryModel::Vulkan {
        meta.capabilities.insert(cap::VULKAN_MEMORY_MODEL);
        meta.extensions.insert("SPV_KHR_vulkan_memory_model");
    }

    // 4. Execution modes -> float controls & PostDepthCoverage.
    for &mode in &module.execution_modes {
        match mode {
            ExecutionMode::DenormPreserve(_) => {
                meta.capabilities.insert(cap::DENORM_PRESERVE);
                meta.extensions.insert("SPV_KHR_float_controls");
            }
            ExecutionMode::DenormFlushToZero(_) => {
                meta.capabilities.insert(cap::DENORM_FLUSH_TO_ZERO);
                meta.extensions.insert("SPV_KHR_float_controls");
            }
            ExecutionMode::SignedZeroInfNanPreserve(_) => {
                meta.capabilities.insert(cap::SIGNED_ZERO_INF_NAN_PRESERVE);
                meta.extensions.insert("SPV_KHR_float_controls");
            }
            ExecutionMode::PostDepthCoverage => {
                meta.capabilities.insert(cap::SAMPLE_MASK_POST_DEPTH_COVERAGE);
                meta.extensions.insert("SPV_KHR_post_depth_coverage");
            }
            _ => {}
        }
    }

    // 5. Collect capabilities from reachable globals & reachable types ONLY (zero dead-type leakage!).
    for &vid in &referenced_globals {
        let g = module.global(vid);
        if g.storage_class == StorageClass::UniformConstant
            && matches!(module.ty(g.pointee_ty), IrType::RuntimeArray { .. })
        {
            meta.capabilities.insert(cap::RUNTIME_DESCRIPTOR_ARRAY);
        }
        if g.decorations.sample {
            meta.capabilities.insert(cap::SAMPLE_RATE_SHADING);
        }
        if g.decorations.per_vertex_khr {
            meta.capabilities.insert(cap::FRAGMENT_BARYCENTRIC_KHR);
            meta.extensions
                .insert("SPV_KHR_fragment_shader_barycentric");
        }
        if let Some(bi) = g.decorations.builtin {
            collect_builtin_caps(bi, &mut meta);
        }
        if g.decorations.non_uniform {
            meta.capabilities.insert(cap::SHADER_NON_UNIFORM);
        }
    }

    let reachable_types_snapshot: Vec<TypeId> = meta.reachable_types.iter().copied().collect();
    for tid in reachable_types_snapshot {
        collect_type_caps(module, module.ty(tid), &mut meta);
    }

    // 6. Order SPIR-V 1.4+ OpEntryPoint interface list (`%ms_cull` strictly before `%ms_out_vtx`).
    let mut iface: Vec<VarId> = referenced_globals.into_iter().collect();
    if module.stage == ShaderStage::Mesh {
        iface.sort_by_key(|&vid| {
            let g = module.global(vid);
            let rank = if is_mesh_cull_global(module, g) {
                0u8
            } else if is_mesh_vertex_output_global(module, g) {
                2u8
            } else {
                1u8
            };
            (rank, vid.raw())
        });
    } else {
        iface.sort_unstable();
    }
    meta.entry_interface = iface;

    meta
}

fn mark_value_reachable(
    module: &IrModule,
    val_id: ValueId,
    referenced_globals: &mut BTreeSet<VarId>,
    meta: &mut CollectedMeta,
) {
    if val_id.index() >= module.values.len() {
        return;
    }
    mark_type_reachable(module, module.value_ty(val_id), meta);
    match &module.values[val_id.index()].def {
        ValueDef::Const(cv) => {
            if meta.reachable_module_values.insert(val_id)
                && let ConstValue::Composite(elems) = cv
            {
                for &e in elems {
                    mark_value_reachable(module, e, referenced_globals, meta);
                }
            }
        }
        ValueDef::SpecConst { .. } | ValueDef::Undef => {
            meta.reachable_module_values.insert(val_id);
        }
        ValueDef::GlobalVar(var_id) => {
            if referenced_globals.insert(*var_id) {
                let g = module.global(*var_id);
                mark_type_reachable(module, g.pointee_ty, meta);
                mark_type_reachable(module, module.value_ty(g.value), meta);
                if let Some(init) = g.initializer {
                    mark_value_reachable(module, init, referenced_globals, meta);
                }
            }
        }
        ValueDef::LocalVar { .. } | ValueDef::FuncParam { .. } | ValueDef::Inst { .. } => {}
    }
}

fn mark_type_reachable(module: &IrModule, ty_id: TypeId, meta: &mut CollectedMeta) {
    if ty_id.index() >= module.types.len() || !meta.reachable_types.insert(ty_id) {
        return;
    }
    match module.ty(ty_id) {
        IrType::Void | IrType::Bool | IrType::Int { .. } | IrType::Float { .. } | IrType::Sampler => {}
        IrType::Vec { elem, .. } | IrType::RuntimeArray { elem, .. } => {
            mark_type_reachable(module, *elem, meta);
        }
        IrType::Array { elem, len, .. } => {
            mark_type_reachable(module, *elem, meta);
            if len.index() < module.values.len() {
                mark_type_reachable(module, module.value_ty(*len), meta);
                meta.reachable_module_values.insert(*len);
            }
        }
        IrType::Struct(st) => {
            for m in &st.members {
                mark_type_reachable(module, m.ty, meta);
            }
        }
        IrType::Pointer { pointee, .. } => mark_type_reachable(module, *pointee, meta),
        IrType::Image(img) => mark_type_reachable(module, img.sampled_type, meta),
        IrType::SampledImage { image } => mark_type_reachable(module, *image, meta),
        IrType::Function { ret, params } => {
            mark_type_reachable(module, *ret, meta);
            for &p in params {
                mark_type_reachable(module, p, meta);
            }
        }
    }
}

fn collect_builtin_caps(bi: BuiltIn, meta: &mut CollectedMeta) {
    match bi {
        BuiltIn::ClipDistance => {
            meta.capabilities.insert(cap::CLIP_DISTANCE);
        }
        BuiltIn::CullDistance => {
            meta.capabilities.insert(cap::CULL_DISTANCE);
        }
        BuiltIn::SampleId | BuiltIn::SamplePosition => {
            meta.capabilities.insert(cap::SAMPLE_RATE_SHADING);
        }
        BuiltIn::Layer => {
            meta.capabilities.insert(cap::SHADER_LAYER);
        }
        BuiltIn::ViewportIndex => {
            meta.capabilities.insert(cap::SHADER_VIEWPORT_INDEX);
        }
        BuiltIn::BaseVertex | BuiltIn::BaseInstance | BuiltIn::DrawIndex => {
            meta.capabilities.insert(cap::DRAW_PARAMETERS);
        }
        BuiltIn::SubgroupSize
        | BuiltIn::NumSubgroups
        | BuiltIn::SubgroupId
        | BuiltIn::SubgroupLocalInvocationId => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
        }
        BuiltIn::SubgroupEqMask
        | BuiltIn::SubgroupGeMask
        | BuiltIn::SubgroupGtMask
        | BuiltIn::SubgroupLeMask
        | BuiltIn::SubgroupLtMask => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM_BALLOT);
        }
        BuiltIn::BaryCoordKHR | BuiltIn::BaryCoordNoPerspKHR => {
            meta.capabilities.insert(cap::FRAGMENT_BARYCENTRIC_KHR);
            meta.extensions
                .insert("SPV_KHR_fragment_shader_barycentric");
        }
        _ => {}
    }
}

fn collect_type_caps(module: &IrModule, ty: &IrType, meta: &mut CollectedMeta) {
    match ty {
        IrType::Int { width: 8, .. } => {
            meta.capabilities.insert(cap::INT8);
        }
        IrType::Int { width: 16, .. } => {
            meta.capabilities.insert(cap::INT16);
        }
        IrType::Int { width: 64, .. } => {
            meta.capabilities.insert(cap::INT64);
        }
        IrType::Float { width: 16 } => {
            meta.capabilities.insert(cap::FLOAT16);
        }
        IrType::Float { width: 64 } => {
            meta.capabilities.insert(cap::FLOAT64);
        }
        IrType::Struct(st) => {
            for m in &st.members {
                if let Some(bi) = m.builtin {
                    collect_builtin_caps(bi, meta);
                }
            }
        }
        IrType::Image(img) => {
            match img.dim {
                ImageDim::Dim1D => {
                    if img.sampled == 2 {
                        meta.capabilities.insert(cap::IMAGE_1D);
                    } else {
                        meta.capabilities.insert(cap::SAMPLED_1D);
                    }
                }
                ImageDim::Buffer => {
                    if img.sampled == 2 {
                        meta.capabilities.insert(cap::IMAGE_BUFFER);
                    } else {
                        meta.capabilities.insert(cap::SAMPLED_BUFFER);
                    }
                }
                ImageDim::Cube if img.arrayed => {
                    meta.capabilities.insert(cap::SAMPLED_CUBE_ARRAY);
                }
                _ => {}
            }
            if img.multisampled && img.arrayed {
                meta.capabilities.insert(cap::IMAGE_MS_ARRAY);
            }
            if matches!(img.format, ImageFormat::R64ui | ImageFormat::R64i) {
                meta.capabilities.insert(cap::INT64);
                meta.capabilities.insert(cap::INT64_IMAGE_EXT);
                meta.extensions.insert("SPV_EXT_shader_image_int64");
            }
            if let IrType::Int { width: 64, .. } = module.ty(img.sampled_type) {
                meta.capabilities.insert(cap::INT64);
            }
        }
        _ => {}
    }
}

fn note_scope(module: &IrModule, scope: Scope, meta: &mut CollectedMeta) {
    if module.memory_model == MemoryModel::Vulkan && scope == Scope::Device {
        meta.capabilities
            .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
    }
}

fn collect_inst_caps(
    module: &IrModule,
    flags: InstFlags,
    op: &Op,
    meta: &mut CollectedMeta,
) {
    match op {
        Op::GlslExt { .. } => {
            meta.uses_glsl_ext = true;
        }
        Op::Load { access, .. } | Op::Store { access, .. } => {
            if access.uses_device_scope() && module.memory_model == MemoryModel::Vulkan {
                meta.capabilities
                    .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
            }
        }
        Op::ControlBarrier { mem_scope, .. } | Op::MemoryBarrier { mem_scope, .. } => {
            note_scope(module, *mem_scope, meta);
        }
        Op::AtomicLoad { ptr, scope, .. }
        | Op::AtomicStore { ptr, scope, .. }
        | Op::AtomicExchange { ptr, scope, .. }
        | Op::AtomicCompareExchange { ptr, scope, .. }
        | Op::AtomicIAdd { ptr, scope, .. }
        | Op::AtomicISub { ptr, scope, .. }
        | Op::AtomicSMin { ptr, scope, .. }
        | Op::AtomicUMin { ptr, scope, .. }
        | Op::AtomicSMax { ptr, scope, .. }
        | Op::AtomicUMax { ptr, scope, .. }
        | Op::AtomicAnd { ptr, scope, .. }
        | Op::AtomicOr { ptr, scope, .. }
        | Op::AtomicXor { ptr, scope, .. } => {
            note_scope(module, *scope, meta);
            if let IrType::Pointer { pointee, .. } = module.ty(module.value_ty(*ptr))
                && matches!(module.ty(*pointee), IrType::Int { width: 64, .. })
            {
                meta.capabilities.insert(cap::INT64);
                meta.capabilities.insert(cap::INT64_ATOMICS);
            }
        }
        Op::AccessChain { base, .. } | Op::PtrAccessChain { base, .. } => {
            if flags.contains(InstFlags::NON_UNIFORM) {
                mark_nonuniform_indexing_cap(module, *base, meta);
            }
        }
        Op::GroupNonUniformElect { .. } => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
        }
        Op::GroupNonUniformAll { .. } | Op::GroupNonUniformAny { .. } => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM_VOTE);
        }
        Op::GroupNonUniformBallot { .. }
        | Op::GroupNonUniformBallotBitCount { .. }
        | Op::GroupNonUniformBallotFindLSB { .. }
        | Op::GroupNonUniformBroadcast { .. }
        | Op::GroupNonUniformBroadcastFirst { .. } => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM_BALLOT);
        }
        Op::GroupNonUniformShuffle { .. } => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM_SHUFFLE);
        }
        Op::GroupNonUniformQuadBroadcast { .. } | Op::GroupNonUniformQuadSwap { .. } => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM_QUAD);
        }
        Op::GroupNonUniformIAdd { .. } | Op::GroupNonUniformFAdd { .. } => {
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM);
            meta.capabilities.insert(cap::GROUP_NON_UNIFORM_ARITHMETIC);
        }
        Op::DemoteToHelperInvocation | Op::IsHelperInvocationEXT => {
            meta.capabilities
                .insert(cap::DEMOTE_TO_HELPER_INVOCATION_EXT);
            meta.extensions
                .insert("SPV_EXT_demote_to_helper_invocation");
        }
        Op::ImageRead {
            image, operands, ..
        } => {
            if operands.uses_device_scope() && module.memory_model == MemoryModel::Vulkan {
                meta.capabilities
                    .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
            }
            if let IrType::Image(img) = module.ty(module.value_ty(*image))
                && img.format == ImageFormat::Unknown
            {
                meta.capabilities
                    .insert(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            }
        }
        Op::ImageWrite {
            image, operands, ..
        } => {
            if operands.uses_device_scope() && module.memory_model == MemoryModel::Vulkan {
                meta.capabilities
                    .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
            }
            if let IrType::Image(img) = module.ty(module.value_ty(*image))
                && img.format == ImageFormat::Unknown
            {
                meta.capabilities
                    .insert(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            }
        }
        Op::ImageSampleImplicitLod { operands, .. }
        | Op::ImageSampleExplicitLod { operands, .. }
        | Op::ImageSampleDrefImplicitLod { operands, .. }
        | Op::ImageSampleDrefExplicitLod { operands, .. }
        | Op::ImageFetch { operands, .. } => {
            if operands.min_lod.is_some() {
                meta.capabilities.insert(cap::MIN_LOD);
            }
        }
        Op::ImageGather { operands, .. } | Op::ImageDrefGather { operands, .. } => {
            if operands.offset.is_some() {
                meta.capabilities.insert(cap::IMAGE_GATHER_EXTENDED);
            }
            if operands.min_lod.is_some() {
                meta.capabilities.insert(cap::MIN_LOD);
            }
        }
        Op::ImageQuerySizeLod { .. }
        | Op::ImageQuerySize { .. }
        | Op::ImageQueryLevels { .. }
        | Op::ImageQueryLod { .. } => {
            meta.capabilities.insert(cap::IMAGE_QUERY);
        }
        Op::SDot {
            a, packed_format, ..
        }
        | Op::UDot {
            a, packed_format, ..
        } => {
            meta.capabilities.insert(cap::DOT_PRODUCT_KHR);
            meta.extensions.insert("SPV_KHR_integer_dot_product");
            if packed_format.is_some() {
                meta.capabilities
                    .insert(cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED);
            } else if let IrType::Vec { elem, len: 4 } = module.ty(module.value_ty(*a))
                && matches!(module.ty(*elem), IrType::Int { width: 8, .. })
            {
                meta.capabilities.insert(cap::DOT_PRODUCT_INPUT_4X8_BIT);
            } else {
                meta.capabilities.insert(cap::DOT_PRODUCT_INPUT_ALL);
            }
        }
        Op::FmaKHR { .. } => {
            meta.capabilities.insert(cap::FMA_KHR);
            meta.extensions.insert("SPV_KHR_fma");
        }
        Op::ReadClockKHR { .. } => {
            meta.capabilities.insert(cap::SHADER_CLOCK_KHR);
            meta.extensions.insert("SPV_KHR_shader_clock");
        }
        _ => {}
    }
}

fn mark_nonuniform_indexing_cap(module: &IrModule, base: ValueId, meta: &mut CollectedMeta) {
    let IrType::Pointer { pointee, .. } = module.ty(module.value_ty(base)) else {
        return;
    };
    let elem = match module.ty(*pointee) {
        IrType::Array { elem, .. } | IrType::RuntimeArray { elem, .. } => *elem,
        _ => *pointee,
    };
    match module.ty(elem) {
        IrType::Image(img) if img.sampled == 2 => {
            meta.capabilities
                .insert(cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
        }
        IrType::Image(_) | IrType::SampledImage { .. } | IrType::Sampler => {
            meta.capabilities
                .insert(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
        }
        _ => {}
    }
}

fn is_mesh_cull_global(module: &IrModule, g: &GlobalVar) -> bool {
    if g.decorations.builtin == Some(BuiltIn::CullPrimitiveEXT) {
        return true;
    }
    type_contains_builtin(module, g.pointee_ty, BuiltIn::CullPrimitiveEXT)
}

fn is_mesh_vertex_output_global(module: &IrModule, g: &GlobalVar) -> bool {
    if g.storage_class != StorageClass::Output || g.decorations.per_primitive_ext {
        return false;
    }
    if matches!(
        g.decorations.builtin,
        Some(
            BuiltIn::CullPrimitiveEXT
                | BuiltIn::PrimitiveTriangleIndicesEXT
                | BuiltIn::PrimitiveLineIndicesEXT
                | BuiltIn::PrimitivePointIndicesEXT
        )
    ) {
        return false;
    }
    !type_contains_builtin(module, g.pointee_ty, BuiltIn::CullPrimitiveEXT)
}

fn type_contains_builtin(module: &IrModule, ty: TypeId, target: BuiltIn) -> bool {
    match module.ty(ty) {
        IrType::Array { elem, .. } | IrType::RuntimeArray { elem, .. } => {
            type_contains_builtin(module, *elem, target)
        }
        IrType::Struct(st) => st.members.iter().any(|m| m.builtin == Some(target)),
        _ => false,
    }
}
