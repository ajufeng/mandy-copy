//! End-to-end SPIR-V 1.5 binary emission tests validated directly against `/usr/bin/spirv-val`
//! under BOTH `--target-env vulkan1.2` and `--target-env vulkan1.3`.

use std::io::Write;
use std::process::{Command, Stdio};

use vk_spv_emit::{EmitOptions, emit_module, emit_module_with_options};
use vk_spv_emit::constants::{cap, dec, exec_mode, op};
use vk_spv_ir::{
    AddressingModel, BuiltIn, ExecutionMode, ImageDim, ImageFormat, ImageOperands, ImageType,
    InstFlags, IrBuilder, LoopControl, MemoryAccess, MemoryModel, MemorySemantics, Op,
    PushConstantTier, SPEC_ID_DEPTH_BIAS, SPEC_ID_HDR_CLAMP_MAX, Scope, SelectionControl,
    ShaderStage, StorageClass, StructMember, ValueDef, VarDecorations,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn run_spirv_val(words: &[u32], target_env: &str) {
    let spv_bytes = words_to_bytes(words);
    let mut child = Command::new("/usr/bin/spirv-val")
        .args(["--target-env", target_env])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn /usr/bin/spirv-val");

    child
        .stdin
        .as_mut()
        .expect("stdin pipe")
        .write_all(&spv_bytes)
        .expect("write spv bytes");

    let output = child.wait_with_output().expect("wait spirv-val");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let disasm = Command::new("/usr/bin/spirv-dis")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .and_then(|mut c| {
                c.stdin.as_mut().unwrap().write_all(&spv_bytes)?;
                c.wait_with_output()
            })
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        panic!(
            "spirv-val --target-env {target_env} failed:\n{stderr}\n--- disassembly ---\n{disasm}"
        );
    }
}

fn validate_both_vulkan_envs(words: &[u32]) {
    run_spirv_val(words, "vulkan1.2");
    run_spirv_val(words, "vulkan1.3");
}

fn collect_opcodes(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut res = Vec::new();
    let mut pos = 5;
    while pos < words.len() {
        let header = words[pos];
        let len = (header >> 16) as usize;
        let opc = (header & 0xFFFF) as u16;
        res.push((opc, &words[pos..pos + len]));
        pos += len;
    }
    res
}

fn count_capability(words: &[u32], cap_id: u32) -> usize {
    collect_opcodes(words)
        .into_iter()
        .filter(|&(opc, inst)| opc == op::CAPABILITY && inst[1] == cap_id)
        .count()
}

/// Test 1: Compute shader with `VulkanMemoryModel` + `PhysicalStorageBuffer` (`uvec2` `OpBitcast`
/// WITHOUT `Int64`!) + `NonPrivatePointer` + `0x6948` barrier + bounded LDS!
#[test]
fn spirv_val_compute_vmm_psb_uvec2_bitcast_0x6948_bounded_lds() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Vulkan);
    b.add_execution_mode(ExecutionMode::LocalSize(64, 1, 1));
    b.add_execution_mode(ExecutionMode::DenormFlushToZero(32));
    b.add_execution_mode(ExecutionMode::SignedZeroInfNanPreserve(32));

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let uvec2_ty = b.ty_vec(u32_ty, 2);
    let uvec3_ty = b.ty_vec(u32_ty, 3);

    // Push constant block holding a 64-bit BDA split into uvec2 (lo, hi) — zero Int64 needed!
    let pc_struct = b.ty_struct(
        Some("PushConsts"),
        vec![StructMember::with_offset(uvec2_ty, 0)],
        true,
    );
    let (_, pc_var) = b.add_global(
        StorageClass::PushConstant,
        pc_struct,
        VarDecorations::default(),
        Some("pc"),
    );

    // GlobalInvocationId built-in input.
    let (_, gid_var) = b.add_global(
        StorageClass::Input,
        uvec3_ty,
        VarDecorations {
            builtin: Some(BuiltIn::GlobalInvocationId),
            ..Default::default()
        },
        Some("gid"),
    );

    // Bounded Workgroup LDS array: [u32; 256]
    let lds_len = b.const_u32(256);
    let lds_arr_ty = b.ty_array(u32_ty, lds_len, None);
    let (_, lds_var) = b.add_global(
        StorageClass::Workgroup,
        lds_arr_ty,
        VarDecorations::default(),
        Some("lds"),
    );

    // PhysicalStorageBuffer Block struct holding one u32 and one f32.
    let psb_struct = b.ty_struct(
        Some("PsbCell"),
        vec![
            StructMember::with_offset(u32_ty, 0),
            StructMember::with_offset(f32_ty, 4),
        ],
        true,
    );
    let psb_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, psb_struct);
    let psb_u32_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, u32_ty);
    let psb_f32_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, f32_ty);
    let pc_uvec2_ptr_ty = b.ty_ptr(StorageClass::PushConstant, uvec2_ty);
    let lds_elem_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c256 = b.const_u32(256);
    let c_scale = b.const_f32(2.0);

    // Read gid.x
    let gid_vec = b.load(uvec3_ty, gid_var, MemoryAccess::NONE, InstFlags::NONE);
    let tid = b.composite_extract(u32_ty, gid_vec, &[0]);

    // Bounded LDS write inside leaf OOB guard: if (tid < 256) lds[tid] = tid;
    let in_bounds = b.uless_than(tid, c256);
    let write_blk = b.create_block(Some("lds_write"));
    let post_write = b.create_block(Some("post_lds_write"));
    b.set_lane_divergent_guard(write_blk, true);

    b.selection_merge(post_write, SelectionControl::None);
    b.branch_cond(in_bounds, write_blk, post_write);

    b.switch_to_block(write_blk);
    let lds_ptr = b.access_chain(lds_elem_ptr_ty, lds_var, &[tid], InstFlags::NONE);
    b.store(lds_ptr, tid, MemoryAccess::NONE);
    b.branch(post_write);

    // Uniform top-level 0x6948 VulkanMemoryModel barrier!
    b.switch_to_block(post_write);
    b.control_barrier(
        Scope::Workgroup,
        Scope::Workgroup,
        MemorySemantics::WORKGROUP_VMM_COHERENT,
    );

    // Read uvec2 BDA from push constants and OpBitcast to PhysicalStorageBuffer pointer (NO Int64!).
    let pc_addr_ptr = b.access_chain(pc_uvec2_ptr_ty, pc_var, &[c0], InstFlags::NONE);
    let addr_uvec2 = b.load(uvec2_ty, pc_addr_ptr, MemoryAccess::NONE, InstFlags::NONE);
    let psb_ptr = b.bitcast(psb_ptr_ty, addr_uvec2);

    // Load PSB f32 with Aligned(4) | NonPrivatePointer | MakePointerVisible(Device).
    let psb_f_ptr = b.access_chain(psb_f32_ptr_ty, psb_ptr, &[c1], InstFlags::NONE);
    let f_val = b.load(
        f32_ty,
        psb_f_ptr,
        MemoryAccess::aligned(4)
            .with_non_private()
            .with_make_visible(Scope::Device),
        InstFlags::NONE,
    );
    // Per-op NoContraction float arithmetic (NEVER ContractionOff!).
    let f_doubled = b.fmul_no_contraction(f_val, c_scale);
    let f_added = b.fadd_no_contraction(f_doubled, f_val);

    // Store PSB u32 & f32 with Aligned(4) | NonPrivatePointer | MakePointerAvailable(Device).
    let psb_u_ptr = b.access_chain(psb_u32_ptr_ty, psb_ptr, &[c0], InstFlags::NONE);
    b.store(
        psb_u_ptr,
        tid,
        MemoryAccess::aligned(4)
            .with_non_private()
            .with_make_available(Scope::Device),
    );
    b.store(
        psb_f_ptr,
        f_added,
        MemoryAccess::aligned(4)
            .with_non_private()
            .with_make_available(Scope::Device),
    );
    b.ret();

    let module = b.finish();
    let words1 = emit_module(&module).expect("emit compute VMM PSB module");
    let words2 = emit_module(&module).expect("deterministic re-emit");
    assert_eq!(words1, words2, "binary emission must be bit-identical");

    // Verify ZERO Int64 capability emitted (uvec2 bitcast keeps Int64 off!).
    assert_eq!(count_capability(&words1, cap::INT64), 0);
    assert_eq!(count_capability(&words1, cap::VULKAN_MEMORY_MODEL), 1);
    assert_eq!(
        count_capability(&words1, cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE),
        1
    );
    assert_eq!(
        count_capability(&words1, cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES),
        1
    );
    // Verify per-op NoContraction decorations exist.
    let no_contraction_count = collect_opcodes(&words1)
        .into_iter()
        .filter(|&(opc, inst)| opc == op::DECORATE && inst[2] == dec::NO_CONTRACTION)
        .count();
    assert_eq!(no_contraction_count, 2);

    validate_both_vulkan_envs(&words1);
}

/// Test 2: Compute shader with `R64ui` Binding 29 `OpAtomicIAdd` (`Int64` + `Int64Atomics` + `Int64ImageEXT`)!
#[test]
fn spirv_val_compute_r64ui_binding29_atomic_iadd() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Vulkan);
    b.add_execution_mode(ExecutionMode::LocalSize(8, 8, 1));

    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let u64_ty = b.ty_u64();
    let uvec3_ty = b.ty_vec(u32_ty, 3);
    let ivec2_ty = b.ty_vec(i32_ty, 2);

    // Set 0, Binding 29: 2D R64ui storage image (`sampled = 2`).
    let img_ty = b.ty_image(ImageType {
        sampled_type: u64_ty,
        dim: ImageDim::Dim2D,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled: 2,
        format: ImageFormat::R64ui,
    });
    let (_, img_var) = b.add_global(
        StorageClass::UniformConstant,
        img_ty,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(29),
            ..Default::default()
        },
        Some("img_r64ui_b29"),
    );

    let (_, gid_var) = b.add_global(
        StorageClass::Input,
        uvec3_ty,
        VarDecorations {
            builtin: Some(BuiltIn::GlobalInvocationId),
            ..Default::default()
        },
        Some("gid"),
    );

    let img_texel_ptr_ty = b.ty_ptr(StorageClass::Image, u64_ty);
    let c0_u32 = b.const_u32(0);
    let c1_u64 = b.const_u64(1);

    let gid = b.load(uvec3_ty, gid_var, MemoryAccess::NONE, InstFlags::NONE);
    let gx_u = b.composite_extract(u32_ty, gid, &[0]);
    let gy_u = b.composite_extract(u32_ty, gid, &[1]);
    let gx = b.bitcast(i32_ty, gx_u);
    let gy = b.bitcast(i32_ty, gy_u);
    let coord = b.composite_construct(ivec2_ty, &[gx, gy]);

    let texel_ptr = b.image_texel_pointer(img_texel_ptr_ty, img_var, coord, c0_u32);
    let _old = b.atomic_iadd(
        u64_ty,
        texel_ptr,
        Scope::Device,
        MemorySemantics::NONE,
        c1_u64,
    );
    b.ret();

    let module = b.finish();
    let words = emit_module(&module).expect("emit R64ui atomic compute module");

    // Verify Int64 emitted STRICTLY ONCE alongside Int64Atomics and Int64ImageEXT!
    assert_eq!(count_capability(&words, cap::INT64), 1);
    assert_eq!(count_capability(&words, cap::INT64_ATOMICS), 1);
    assert_eq!(count_capability(&words, cap::INT64_IMAGE_EXT), 1);

    validate_both_vulkan_envs(&words);
}

/// Test 3: Fragment shader with `EarlyFragmentTests` + `BuiltIn FragCoord` +
/// `OpGroupNonUniformQuadSwap` + `NonUniform` bindless descriptor indexing + `OpSpecConstant`!
#[test]
fn spirv_val_fragment_early_depth_quad_swap_nonuniform_bindless_specconst() {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);
    b.add_execution_mode(ExecutionMode::EarlyFragmentTests);

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let vec2_ty = b.ty_vec(f32_ty, 2);
    let vec4_ty = b.ty_vec(f32_ty, 4);

    // Continuous per-PSO parameters via OpSpecConstant (SpecId 0 and SpecId 3).
    let spec_bias = b.spec_const_f32(SPEC_ID_DEPTH_BIAS, 0.0, Some("depth_bias"));
    let spec_hdr_max = b.spec_const_f32(SPEC_ID_HDR_CLAMP_MAX, 65504.0, Some("hdr_clamp_max"));

    // BuiltIn FragCoord input.
    let (_, frag_coord_var) = b.add_global(
        StorageClass::Input,
        vec4_ty,
        VarDecorations {
            builtin: Some(BuiltIn::FragCoord),
            ..Default::default()
        },
        Some("frag_coord"),
    );

    // Flat dynamic bindless texture index input at Location 0.
    let (_, idx_var) = b.add_global(
        StorageClass::Input,
        u32_ty,
        VarDecorations {
            location: Some(0),
            flat: true,
            ..Default::default()
        },
        Some("tex_idx"),
    );

    // Bindless Set 0 Binding 0: runtime array of 2D sampled float images.
    let img2d_ty = b.ty_image(ImageType {
        sampled_type: f32_ty,
        dim: ImageDim::Dim2D,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled: 1,
        format: ImageFormat::Unknown,
    });
    let img2d_arr_ty = b.ty_runtime_array(img2d_ty, None);
    let (_, tex_heap_var) = b.add_global(
        StorageClass::UniformConstant,
        img2d_arr_ty,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(0),
            ..Default::default()
        },
        Some("bindless_tex2d"),
    );

    // Bindless Set 0 Binding 1: runtime array of samplers.
    let sampler_ty = b.ty_sampler();
    let sampler_arr_ty = b.ty_runtime_array(sampler_ty, None);
    let (_, samp_heap_var) = b.add_global(
        StorageClass::UniformConstant,
        sampler_arr_ty,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(1),
            ..Default::default()
        },
        Some("bindless_samplers"),
    );

    // SV_Target0 output at Location 0.
    let (_, out_color_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            location: Some(0),
            ..Default::default()
        },
        Some("out_color"),
    );

    let img_ptr_ty = b.ty_ptr(StorageClass::UniformConstant, img2d_ty);
    let samp_ptr_ty = b.ty_ptr(StorageClass::UniformConstant, sampler_ty);
    let sampled_img_ty = b.ty_sampled_image(img2d_ty);

    let c0 = b.const_u32(0);
    let fc = b.load(vec4_ty, frag_coord_var, MemoryAccess::NONE, InstFlags::NONE);
    let fx = b.composite_extract(f32_ty, fc, &[0]);
    let fy = b.composite_extract(f32_ty, fc, &[1]);

    // QuadSwap horizontal (direction = 0) on FragCoord.x in logical-wave-uniform CF!
    let fx_swap = b.quad_swap(Scope::Subgroup, fx, c0);
    let u = b.fadd_no_contraction(fx_swap, spec_bias);
    let uv = b.composite_construct(vec2_ty, &[u, fy]);

    // NonUniform bindless descriptor index, AccessChain, loaded image, and SampledImage!
    let dyn_idx = b.load(u32_ty, idx_var, MemoryAccess::NONE, InstFlags::NON_UNIFORM);
    let img_ptr = b.access_chain(img_ptr_ty, tex_heap_var, &[dyn_idx], InstFlags::NON_UNIFORM);
    let img_val = b.load(img2d_ty, img_ptr, MemoryAccess::NONE, InstFlags::NON_UNIFORM);

    let samp_ptr = b.access_chain(samp_ptr_ty, samp_heap_var, &[c0], InstFlags::NONE);
    let samp_val = b.load(sampler_ty, samp_ptr, MemoryAccess::NONE, InstFlags::NONE);

    let combined = b.sampled_image(sampled_img_ty, img_val, samp_val, InstFlags::NON_UNIFORM);
    let sample = b.image_sample_implicit_lod(vec4_ty, combined, uv, ImageOperands::NONE);

    // Apply spec-const HDR clamp via GLSL.std.450 FMin.
    let hdr_vec = b.composite_construct(
        vec4_ty,
        &[spec_hdr_max, spec_hdr_max, spec_hdr_max, spec_hdr_max],
    );
    let clamped = b.glsl(
        vec4_ty,
        vk_spv_ir::GlslOp::FMin,
        &[sample, hdr_vec],
        InstFlags::NONE,
    );

    b.store(out_color_var, clamped, MemoryAccess::NONE);
    b.ret();

    let module = b.finish();
    let words = emit_module_with_options(
        &module,
        EmitOptions {
            emit_debug_names: true,
            verify_ir: true,
            verify_binary: true,
        },
    )
    .expect("emit fragment quad+nonuniform+specconst module");

    assert_eq!(count_capability(&words, cap::GROUP_NON_UNIFORM_QUAD), 1);
    assert_eq!(count_capability(&words, cap::SHADER_NON_UNIFORM), 1);
    assert_eq!(
        count_capability(&words, cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        1
    );
    assert_eq!(count_capability(&words, cap::RUNTIME_DESCRIPTOR_ARRAY), 1);

    let spec_id_count = collect_opcodes(&words)
        .into_iter()
        .filter(|&(opc, inst)| opc == op::DECORATE && inst[2] == dec::SPEC_ID)
        .count();
    assert_eq!(spec_id_count, 2);

    validate_both_vulkan_envs(&words);
}

/// Test 4: Fragment shader with `OMSetSampleMaskX` `OpDemoteToHelperInvocation` +
/// `OpIsHelperInvocationEXT` (and `EarlyFragmentTests` ABSENT)!
#[test]
fn spirv_val_fragment_sample_mask_demote_and_is_helper() {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);
    // Explicitly NO EarlyFragmentTests on OMSetSampleMaskX masked twin!

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);

    // 160 B push constant tail slot holding user_pixel_mask at byte offset 152.
    let pc_struct = b.ty_struct(
        Some("PushConsts160"),
        vec![StructMember::with_offset(u32_ty, 152)],
        true,
    );
    let (_, pc_var) = b.add_global(
        StorageClass::PushConstant,
        pc_struct,
        VarDecorations::default(),
        Some("pc"),
    );

    let (_, frag_coord_var) = b.add_global(
        StorageClass::Input,
        vec4_ty,
        VarDecorations {
            builtin: Some(BuiltIn::FragCoord),
            ..Default::default()
        },
        Some("frag_coord"),
    );

    let (_, out_color_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            location: Some(0),
            ..Default::default()
        },
        Some("out_color"),
    );

    let pc_u32_ptr_ty = b.ty_ptr(StorageClass::PushConstant, u32_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let cf0 = b.const_f32(0.0);
    let cf1 = b.const_f32(1.0);

    // bit_idx = (uint(FragCoord.x) & 1u) | ((uint(FragCoord.y) & 1u) << 1u)
    let fc = b.load(vec4_ty, frag_coord_var, MemoryAccess::NONE, InstFlags::NONE);
    let fx = b.composite_extract(f32_ty, fc, &[0]);
    let fy = b.composite_extract(f32_ty, fc, &[1]);
    let ux = b.convert_f_to_u(u32_ty, fx);
    let uy = b.convert_f_to_u(u32_ty, fy);
    let bx = b.bitwise_and(ux, c1);
    let by_low = b.bitwise_and(uy, c1);
    let by = b.shift_left(by_low, c1);
    let bit_idx = b.bitwise_or(bx, by);

    let mask_ptr = b.access_chain(pc_u32_ptr_ty, pc_var, &[c0], InstFlags::NONE);
    let user_mask = b.load(u32_ty, mask_ptr, MemoryAccess::NONE, InstFlags::NONE);
    let shifted = b.shift_right_logical(user_mask, bit_idx);
    let bit = b.bitwise_and(shifted, c1);
    let should_demote = b.iequal(bit, c0);

    let demote_blk = b.create_block(Some("demote"));
    let cont_blk = b.create_block(Some("after_demote"));
    b.selection_merge(cont_blk, SelectionControl::None);
    b.branch_cond(should_demote, demote_blk, cont_blk);

    b.switch_to_block(demote_blk);
    b.demote_to_helper();
    b.branch(cont_blk);

    b.switch_to_block(cont_blk);
    // Read fresh helper status via OpIsHelperInvocationEXT (never stale BuiltIn HelperInvocation!).
    let is_helper = b.is_helper_invocation();
    let red = b.select(is_helper, cf0, cf1);
    let color = b.composite_construct(vec4_ty, &[red, cf0, cf0, cf1]);
    b.store(out_color_var, color, MemoryAccess::NONE);
    b.ret();

    let module = b.finish();
    let words = emit_module(&module).expect("emit fragment demote module");

    assert_eq!(
        count_capability(&words, cap::DEMOTE_TO_HELPER_INVOCATION_EXT),
        1
    );
    // Confirm EarlyFragmentTests is absent!
    let has_early_depth = collect_opcodes(&words)
        .into_iter()
        .any(|(opc, inst)| opc == op::EXECUTION_MODE && inst[2] == exec_mode::EARLY_FRAGMENT_TESTS);
    assert!(!has_early_depth);

    validate_both_vulkan_envs(&words);
}

/// Test 5: Mesh shader (`MeshEXT`) with `OpSetMeshOutputsEXT`, `CullPrimitiveEXT` (in
/// `PerPrimitiveEXT` Block struct), `PrimitiveTriangleIndicesEXT`, and verified
/// `%ms_cull < %ms_out_vtx` `OpEntryPoint` interface ordering!
#[test]
fn spirv_val_mesh_ext_outputs_cull_before_vtx_order() {
    let mut b = IrBuilder::new(ShaderStage::Mesh, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(32, 1, 1));
    b.add_execution_mode(ExecutionMode::OutputVertices(3));
    b.add_execution_mode(ExecutionMode::OutputPrimitivesEXT(1));
    b.add_execution_mode(ExecutionMode::OutputTrianglesEXT);

    let bool_ty = b.ty_bool();
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let uvec3_ty = b.ty_vec(u32_ty, 3);
    let vec4_ty = b.ty_vec(f32_ty, 4);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c_false = b.const_bool(false);
    let c_true = b.const_bool(true);

    // Deliberately declare vertex output BEFORE cull output in IR globals to verify
    // `vk-spv-emit` automatically reorders `%ms_cull` strictly BEFORE `%ms_out_vtx` in OpEntryPoint!
    let vtx_struct = b.ty_struct(
        Some("PerVertexOut"),
        vec![StructMember::with_builtin(vec4_ty, BuiltIn::Position)],
        true,
    );
    let vtx_arr_ty = b.ty_array(vtx_struct, c3, None);
    let (_, ms_out_vtx_var) = b.add_global(
        StorageClass::Output,
        vtx_arr_ty,
        VarDecorations::default(),
        Some("ms_out_vtx"),
    );

    // PrimitiveTriangleIndicesEXT: Output [uvec3; 1]
    let tri_arr_ty = b.ty_array(uvec3_ty, c1, None);
    let (_, ms_tri_idx_var) = b.add_global(
        StorageClass::Output,
        tri_arr_ty,
        VarDecorations {
            builtin: Some(BuiltIn::PrimitiveTriangleIndicesEXT),
            ..Default::default()
        },
        Some("ms_tri_idx"),
    );

    // CullPrimitiveEXT inside PerPrimitiveEXT Block struct (VUID-07036)!
    let mut cull_member = StructMember::with_builtin(bool_ty, BuiltIn::CullPrimitiveEXT);
    cull_member.per_primitive = true;
    let cull_struct = b.ty_struct(Some("PerPrimCull"), vec![cull_member], true);
    let cull_arr_ty = b.ty_array(cull_struct, c1, None);
    let (_, ms_cull_var) = b.add_global(
        StorageClass::Output,
        cull_arr_ty,
        VarDecorations {
            per_primitive_ext: true,
            ..Default::default()
        },
        Some("ms_cull"),
    );

    let (_, lidx_var) = b.add_global(
        StorageClass::Input,
        u32_ty,
        VarDecorations {
            builtin: Some(BuiltIn::LocalInvocationIndex),
            ..Default::default()
        },
        Some("lidx"),
    );

    // Uniform OpSetMeshOutputsEXT(3, 1).
    b.set_mesh_outputs(c3, c1);

    let lidx = b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
    let is_lane0 = b.iequal(lidx, c0);

    let emit_blk = b.create_block(Some("emit_prim"));
    let done_blk = b.create_block(Some("done"));
    b.selection_merge(done_blk, SelectionControl::None);
    b.branch_cond(is_lane0, emit_blk, done_blk);

    b.switch_to_block(emit_blk);
    let pos_ptr_ty = b.ty_ptr(StorageClass::Output, vec4_ty);
    let tri_ptr_ty = b.ty_ptr(StorageClass::Output, uvec3_ty);
    let cull_ptr_ty = b.ty_ptr(StorageClass::Output, bool_ty);

    let cf0 = b.const_f32(0.0);
    let cf1 = b.const_f32(1.0);
    let p0 = b.const_composite(vec4_ty, &[cf0, cf0, cf0, cf1]);
    let p1 = b.const_composite(vec4_ty, &[cf1, cf0, cf0, cf1]);
    let p2 = b.const_composite(vec4_ty, &[cf0, cf1, cf0, cf1]);
    for (idx, pos) in [(c0, p0), (c1, p1), (c2, p2)] {
        let ptr = b.access_chain(pos_ptr_ty, ms_out_vtx_var, &[idx, c0], InstFlags::NONE);
        b.store(ptr, pos, MemoryAccess::NONE);
    }

    let tri = b.const_composite(uvec3_ty, &[c0, c1, c2]);
    let tptr = b.access_chain(tri_ptr_ty, ms_tri_idx_var, &[c0], InstFlags::NONE);
    b.store(tptr, tri, MemoryAccess::NONE);

    // SHADER-575 pattern: write literal %false / %true via OpBranchConditional to CullPrimitiveEXT.
    let cull_ptr = b.access_chain(cull_ptr_ty, ms_cull_var, &[c0, c0], InstFlags::NONE);
    let keep_blk = b.create_block(Some("keep_prim"));
    let drop_blk = b.create_block(Some("drop_prim"));
    let after_cull = b.create_block(Some("after_cull"));
    b.selection_merge(after_cull, SelectionControl::None);
    b.branch_cond(is_lane0, keep_blk, drop_blk);

    b.switch_to_block(keep_blk);
    b.store(cull_ptr, c_false, MemoryAccess::NONE);
    b.branch(after_cull);

    b.switch_to_block(drop_blk);
    b.store(cull_ptr, c_true, MemoryAccess::NONE);
    b.branch(after_cull);

    b.switch_to_block(after_cull);
    b.branch(done_blk);

    b.switch_to_block(done_blk);
    b.ret();

    let module = b.finish();
    let words = emit_module_with_options(
        &module,
        EmitOptions {
            emit_debug_names: true,
            verify_ir: true,
            verify_binary: true,
        },
    )
    .expect("emit MeshEXT module");

    assert_eq!(count_capability(&words, cap::MESH_SHADING_EXT), 1);

    // Verify `%ms_cull` appears strictly BEFORE `%ms_out_vtx` in OpEntryPoint interface list!
    let ops = collect_opcodes(&words);
    let mut name_to_id = std::collections::HashMap::new();
    for &(opc, inst) in &ops {
        if opc == op::NAME {
            let mut bytes = Vec::new();
            for &w in &inst[2..] {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(nul) = bytes.iter().position(|&x| x == 0) {
                bytes.truncate(nul);
            }
            if let Ok(s) = String::from_utf8(bytes) {
                name_to_id.insert(s, inst[1]);
            }
        }
    }
    let cull_id = *name_to_id.get("ms_cull").expect("ms_cull OpName");
    let vtx_id = *name_to_id.get("ms_out_vtx").expect("ms_out_vtx OpName");
    let entry_inst = ops
        .iter()
        .find(|&&(opc, _)| opc == op::ENTRY_POINT)
        .expect("OpEntryPoint")
        .1;
    // Skip opcode(0), exec_model(1), func_id(2), and "main\0" (2 words: 3..5 -> Wait: "main\0" = 5 bytes = 2 words).
    let iface = &entry_inst[5..];
    let cull_pos = iface.iter().position(|&id| id == cull_id).expect("ms_cull in OpEntryPoint");
    let vtx_pos = iface.iter().position(|&id| id == vtx_id).expect("ms_out_vtx in OpEntryPoint");
    assert!(
        cull_pos < vtx_pos,
        "AMD LLPC invariant violated: ms_cull ({cull_pos}) must precede ms_out_vtx ({vtx_pos})"
    );

    validate_both_vulkan_envs(&words);
}

/// Test 6: Compute shader with structured `OpLoopMerge` + `OpPhi` back-edge + helper function
/// call referencing a global `StorageBuffer` (verifying SPIR-V 1.4+ transitive interface closure!).
#[test]
fn spirv_val_compute_structured_loop_phi_and_helper_interface_closure() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(32, 1, 1));

    let u32_ty = b.ty_u32();
    let void_ty = b.ty_void();
    let ssbo_struct = b.ty_struct(
        Some("OutBuf"),
        vec![StructMember::with_offset(u32_ty, 0)],
        true,
    );
    // Global referenced ONLY inside helper function `write_result` — must still appear in
    // `main`'s SPIR-V 1.4+ `OpEntryPoint` interface list!
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_struct,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(2),
            ..Default::default()
        },
        Some("out_buf"),
    );

    let ssbo_u32_ptr_ty = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c16 = b.const_u32(16);

    // Helper function: fn write_result(val: u32) -> void
    let entry_func = b.current_func();
    let helper_func = b.add_function("write_result", void_ty, &[u32_ty]);
    let helper_param = b.module().func(helper_func).params[0];
    b.switch_to_func(helper_func);
    let field_ptr = b.access_chain(ssbo_u32_ptr_ty, ssbo_var, &[c0], InstFlags::NONE);
    b.store(field_ptr, helper_param, MemoryAccess::NONE);
    b.ret();

    // Main function: structured loop accumulating sum 0..16 with OpPhi back-edges.
    b.switch_to_func(entry_func);
    let entry_blk = b.current_block();
    let loop_hdr = b.create_block(Some("loop_hdr"));
    let loop_body = b.create_block(Some("loop_body"));
    let loop_cont = b.create_block(Some("loop_cont"));
    let loop_merge = b.create_block(Some("loop_merge"));

    b.branch(loop_hdr);

    b.switch_to_block(loop_hdr);
    let i_phi = b.phi(u32_ty, &[(c0, entry_blk)]);
    let sum_phi = b.phi(u32_ty, &[(c0, entry_blk)]);
    let cond = b.uless_than(i_phi, c16);
    b.loop_merge(loop_merge, loop_cont, LoopControl::DontUnroll);
    b.branch_cond(cond, loop_body, loop_merge);

    b.switch_to_block(loop_body);
    let next_sum = b.iadd(sum_phi, i_phi);
    b.branch(loop_cont);

    b.switch_to_block(loop_cont);
    let next_i = b.iadd(i_phi, c1);
    b.branch(loop_hdr);

    b.switch_to_block(loop_merge);
    let _call = b.emit_val(
        void_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: helper_func,
            args: [sum_phi].into_iter().collect(),
        },
    );
    b.ret();

    let mut module = b.finish();
    for (phi_val, back_val) in [(i_phi, next_i), (sum_phi, next_sum)] {
        if let ValueDef::Inst { func, inst, .. } = module.value(phi_val).def
            && let Op::Phi(ref mut incoming) = module.func_mut(func).inst_mut(inst).op
        {
            incoming.push((back_val, loop_cont));
        }
    }

    let words = emit_module(&module).expect("emit loop+helper compute module");
    validate_both_vulkan_envs(&words);
}

/// Test 7: Fragment shader on 128 B `--pc-tail-ubo` tier (Set 1, Binding 0 dynamic UBO tail block
/// holding `user_pixel_mask` at byte offset 24 + `OpDemoteToHelperInvocation`)!
#[test]
fn spirv_val_fragment_tail_ubo_128b_sample_mask_demote() {
    assert_eq!(PushConstantTier::TailUbo128.push_constant_bytes(), 128);
    assert_eq!(PushConstantTier::TailUbo128.user_pixel_mask_offset(), 24);

    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);

    // Set 1, Binding 0 Uniform tail block: user_pixel_mask at offset 24.
    let tail_struct = b.ty_struct(
        Some("PcTailUbo"),
        vec![StructMember::with_offset(
            u32_ty,
            PushConstantTier::TailUbo128.user_pixel_mask_offset(),
        )],
        true,
    );
    let (_, tail_var) = b.add_global(
        StorageClass::Uniform,
        tail_struct,
        VarDecorations {
            descriptor_set: Some(1),
            binding: Some(0),
            ..Default::default()
        },
        Some("pc_tail"),
    );

    let (_, out_color_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            location: Some(0),
            ..Default::default()
        },
        Some("out_color"),
    );

    let ubo_u32_ptr_ty = b.ty_ptr(StorageClass::Uniform, u32_ty);
    let c0 = b.const_u32(0);
    let cf1 = b.const_f32(1.0);
    let mask_ptr = b.access_chain(ubo_u32_ptr_ty, tail_var, &[c0], InstFlags::NONE);
    let mask = b.load(u32_ty, mask_ptr, MemoryAccess::NONE, InstFlags::NONE);
    let is_zero = b.iequal(mask, c0);

    let demote_blk = b.create_block(Some("demote"));
    let cont_blk = b.create_block(Some("cont"));
    b.selection_merge(cont_blk, SelectionControl::None);
    b.branch_cond(is_zero, demote_blk, cont_blk);

    b.switch_to_block(demote_blk);
    b.demote_to_helper();
    b.branch(cont_blk);

    b.switch_to_block(cont_blk);
    let col = b.const_composite(vec4_ty, &[cf1, cf1, cf1, cf1]);
    b.store(out_color_var, col, MemoryAccess::NONE);
    b.ret();

    let module = b.finish();
    let words = emit_module(&module).expect("emit TailUbo128 demote fragment module");
    validate_both_vulkan_envs(&words);
}

/// Test 8: Out-of-RPO blocks (`entry -> b2 -> b1` where `b1` was created before `b2`) +
/// unreachable dead block + dead `U64` type in arena -> confirms RPO emission passes `spirv-val`
/// AND dead `U64` does NOT leak `OpCapability Int64`!
#[test]
fn spirv_val_out_of_rpo_blocks_and_dead_int64_elision() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));

    // Allocate a dead U64 type that is never referenced by any reachable block.
    let _dead_u64 = b.ty_u64();
    let u32_ty = b.ty_u32();
    let c1 = b.const_u32(1);

    // Deliberately create `use_blk` BEFORE `def_blk`, then branch `entry -> def_blk -> use_blk`!
    let use_blk = b.create_block(Some("use_blk"));
    let def_blk = b.create_block(Some("def_blk"));
    let dead_blk = b.create_block(Some("unreachable_dead"));

    b.branch(def_blk);

    b.switch_to_block(def_blk);
    let x = b.iadd(c1, c1);
    b.branch(use_blk);

    b.switch_to_block(use_blk);
    let _y = b.iadd(x, c1);
    b.ret();

    // Unreachable block with a U64 constant use — must NOT be emitted or leak Int64!
    b.switch_to_block(dead_blk);
    let dead_c64 = b.const_u64(42);
    let _dead_add = b.iadd(dead_c64, dead_c64);
    b.ret();

    let _ = u32_ty;
    let words = emit_module(&b.finish()).expect("emit out-of-RPO module");
    assert_eq!(
        count_capability(&words, cap::INT64),
        0,
        "dead U64 type and unreachable block must not leak Int64 capability"
    );
    validate_both_vulkan_envs(&words);
}

/// Test 9: Sub-32-bit `OpConstant` / `OpSpecConstant` literal bit-extension (`i8`, `u8`, `i16`,
/// `u16`, `f16`) per SPIR-V 1.5 §3.32.6 (sign-extending negative signed ints, zero-extending
/// unsigned ints & f16)!
#[test]
fn spirv_val_sub32_constants_sign_and_zero_extension() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));

    let neg_i8 = b.const_i8(-5);
    let pos_u8 = b.const_u8(200);
    let neg_i16 = b.const_i16(-1234);
    let pos_u16 = b.const_u16(50_000);
    let one_f16 = b.const_f16_bits(0x3C00); // 1.0_f16

    // Also test dirty upper bits in SpecConstDefault::Scalar32 for i16/f16.
    let i16_ty = b.ty_i16();
    let f16_ty = b.ty_f16();
    let spec_i16 = b.module_mut().add_spec_const(
        i16_ty,
        0,
        vk_spv_ir::SpecConstDefault::Scalar32(0x0000_FFFE), // -2 as i16 with zero high bits -> must sign-extend!
        Some("spec_i16".to_string()),
    );
    let spec_f16 = b.module_mut().add_spec_const(
        f16_ty,
        1,
        vk_spv_ir::SpecConstDefault::Scalar32(0xDEAD_3C00), // dirty high bits -> must zero-extend!
        Some("spec_f16".to_string()),
    );

    let _s8 = b.iadd(neg_i8, neg_i8);
    let _u8 = b.iadd(pos_u8, pos_u8);
    let _s16 = b.iadd(neg_i16, spec_i16);
    let _u16 = b.iadd(pos_u16, pos_u16);
    let _f16 = b.fadd_no_contraction(one_f16, spec_f16);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit sub-32-bit constants module");
    assert_eq!(count_capability(&words, cap::INT8), 1);
    assert_eq!(count_capability(&words, cap::INT16), 1);
    assert_eq!(count_capability(&words, cap::FLOAT16), 1);
    validate_both_vulkan_envs(&words);
}

/// Test 10: `OpSDot` (packed 4x8-bit -> `DotProductKHR` + `DotProductInput4x8BitPacked`) +
/// `BuiltIn::SubgroupLocalInvocationId` (auto-collecting `GroupNonUniform` without any
/// `OpGroupNonUniform*` op)!
#[test]
fn spirv_val_sdot_packed_and_subgroup_builtin_caps() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(32, 1, 1));

    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let (_, sgl_var) = b.add_global(
        StorageClass::Input,
        u32_ty,
        VarDecorations {
            builtin: Some(BuiltIn::SubgroupLocalInvocationId),
            ..Default::default()
        },
        Some("sgl"),
    );

    let sgl = b.load(u32_ty, sgl_var, MemoryAccess::NONE, InstFlags::NONE);
    let c_pack = b.const_u32(0x0102_0304);
    // PackedVectorFormat4x8Bit = 0
    let _dot = b.emit_val(
        i32_ty,
        InstFlags::NONE,
        Op::SDot {
            a: sgl,
            b: c_pack,
            packed_format: Some(0),
        },
    );
    b.ret();

    let words = emit_module(&b.finish()).expect("emit SDot + SubgroupLocalInvocationId module");
    assert_eq!(count_capability(&words, cap::GROUP_NON_UNIFORM), 1);
    assert_eq!(count_capability(&words, cap::DOT_PRODUCT_KHR), 1);
    assert_eq!(
        count_capability(&words, cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED),
        1
    );
    validate_both_vulkan_envs(&words);
}
