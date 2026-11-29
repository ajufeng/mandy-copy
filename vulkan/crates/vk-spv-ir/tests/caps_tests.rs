//! Unit and validation tests for capability-driven `TargetCaps` and `SpecializationKey`.

use vk_spv_ir::{
    FmaMode, PushConstantTier, ScheduleMode, ShaderClockMode, ShaderStage, SpecKeyDigest,
    SpirvVersion, StageLinkEntry, StageLinkMap, StageSubgroupGuarantee, TargetCaps,
    TargetCapsError, WaveLoweringMode, WaveSize, blake3_hash,
};

#[test]
fn blake3_matches_official_vectors() {
    let empty = SpecKeyDigest::from_bytes(blake3_hash(b""));
    assert_eq!(
        empty.to_hex(),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    let abc = SpecKeyDigest::from_bytes(blake3_hash(b"abc"));
    assert_eq!(
        abc.to_hex(),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );
}

#[test]
fn stage_link_map_hash_is_order_independent() {
    let a = StageLinkEntry {
        ps_attr: 1,
        location: 2,
        per_primitive: false,
        flat: false,
    };
    let b = StageLinkEntry {
        ps_attr: 4,
        location: 7,
        per_primitive: true,
        flat: true,
    };
    let m1 = StageLinkMap {
        entries: vec![a, b],
    };
    let m2 = StageLinkMap {
        entries: vec![b, a],
    };
    assert_eq!(m1.canonical_hash(), m2.canonical_hash());
    assert_ne!(m1.canonical_hash(), 0);
}

#[test]
fn wave_mode_selection_purely_capability_driven() {
    assert_eq!(
        WaveLoweringMode::select(
            WaveSize::Wave64,
            ShaderStage::Compute,
            StageSubgroupGuarantee::Exact(64)
        ),
        WaveLoweringMode::Native
    );
    assert_eq!(
        WaveLoweringMode::select(
            WaveSize::Wave32,
            ShaderStage::Fragment,
            StageSubgroupGuarantee::DefaultFixed(64)
        ),
        WaveLoweringMode::SplitHalves
    );
    assert_eq!(
        WaveLoweringMode::select(
            WaveSize::Wave64,
            ShaderStage::Compute,
            StageSubgroupGuarantee::Exact(32)
        ),
        WaveLoweringMode::EmulatedXbuf
    );
    assert_eq!(
        WaveLoweringMode::select(
            WaveSize::Wave64,
            ShaderStage::Mesh,
            StageSubgroupGuarantee::Exact(32)
        ),
        WaveLoweringMode::EmulatedXbuf
    );
    assert_eq!(
        WaveLoweringMode::select(
            WaveSize::Wave64,
            ShaderStage::Fragment,
            StageSubgroupGuarantee::DefaultFixed(32)
        ),
        WaveLoweringMode::GraphicsPartition
    );
}

#[test]
fn spec_key_digest_deterministic_and_sensitive() {
    let caps = TargetCaps::default();
    let k1 = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let k2 = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    k1.validate(&caps).expect("default key must validate");
    assert_eq!(k1.digest(), k2.digest());

    let mut k3 = k1.clone();
    k3.sample_mask_demote = true;
    assert_ne!(k1.digest(), k3.digest());

    let mut k4 = k1.clone();
    k4.pc_tier = PushConstantTier::TailUbo128;
    assert_ne!(k1.digest(), k4.digest());

    let mut map = StageLinkMap::default();
    map.entries.push(StageLinkEntry {
        ps_attr: 2,
        location: 5,
        per_primitive: false,
        flat: true,
    });
    let k5 = k1.clone().with_stage_link_map(&map);
    assert_ne!(k1.digest(), k5.digest());
    assert_ne!(k5.stage_link_hash, 0);
}

#[test]
fn target_caps_validate_rejects_inconsistent_configs() {
    let base = TargetCaps::default();
    base.validate().expect("default caps valid");

    let mut bad_pc = base;
    bad_pc.max_push_constants_size = 64;
    assert!(matches!(
        bad_pc.validate(),
        Err(TargetCapsError::InconsistentCaps(_))
    ));

    let mut bad_vmm = base;
    bad_vmm.vulkan_memory_model = false;
    bad_vmm.vulkan_memory_model_device_scope = true;
    assert!(matches!(
        bad_vmm.validate(),
        Err(TargetCapsError::InconsistentCaps(_))
    ));

    let mut bad_i64_img = base;
    bad_i64_img.shader_int64 = false;
    bad_i64_img.shader_image_atomic_int64 = true;
    assert!(matches!(
        bad_i64_img.validate(),
        Err(TargetCapsError::InconsistentCaps(_))
    ));

    let mut bad_sg = base;
    bad_sg.subgroup_compute = StageSubgroupGuarantee::Exact(48);
    assert!(matches!(
        bad_sg.validate(),
        Err(TargetCapsError::InvalidSubgroupGuarantee { .. })
    ));

    let mut bad_var = base;
    bad_var.subgroup_fragment = StageSubgroupGuarantee::Varying { min: 64, max: 32 };
    assert!(matches!(
        bad_var.validate(),
        Err(TargetCapsError::InvalidSubgroupGuarantee { .. })
    ));
}

#[test]
fn specialization_key_validate_rejects_incompatible_options() {
    let caps = TargetCaps {
        max_push_constants_size: 128,
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        subgroup_fragment: StageSubgroupGuarantee::DefaultFixed(32),
        shader_fma_khr: false,
        shader_clock_khr: false,
        mesh_shader: false,
        ftz32: false,
        ..Default::default()
    };

    let ok_cs = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    ok_cs.validate(&caps).expect("default emulated CS key valid");

    // Full160 rejected on 128 B device.
    let mut bad_pc = ok_cs.clone();
    bad_pc.pc_tier = PushConstantTier::Full160;
    assert!(matches!(
        bad_pc.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));

    // Native wave64 rejected when subgroup is 32.
    let mut bad_native = ok_cs.clone();
    bad_native.wave_mode = WaveLoweringMode::Native;
    bad_native.schedule_mode = ScheduleMode::DirectStructured;
    assert!(matches!(
        bad_native.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));

    // Spv1_6 rejected without Exact subgroup guarantee.
    let mut bad_spv16 = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    bad_spv16.spirv_version = SpirvVersion::Spv1_6;
    assert!(matches!(
        bad_spv16.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));

    // FmaMode::Khr rejected when !shader_fma_khr.
    let mut bad_fma = ok_cs.clone();
    bad_fma.fma_mode = FmaMode::Khr;
    assert!(matches!(
        bad_fma.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));

    // ShaderClockMode::Khr rejected when !shader_clock_khr.
    let mut bad_clk = ok_cs.clone();
    bad_clk.shader_clock = ShaderClockMode::Khr;
    assert!(matches!(
        bad_clk.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));

    // Wave64EmulateRounds rejected on Fragment stage.
    let mut bad_sched = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave64);
    bad_sched.schedule_mode = ScheduleMode::Wave64EmulateRounds;
    assert!(matches!(
        bad_sched.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));

    // Native Mesh without mesh_compute rejected when !caps.mesh_shader.
    let mut bad_mesh = caps.default_specialization_key(ShaderStage::Mesh, WaveSize::Wave32);
    bad_mesh.mesh_compute = false;
    assert!(matches!(
        bad_mesh.validate(&caps),
        Err(TargetCapsError::IncompatibleSpecialization(_))
    ));
}
