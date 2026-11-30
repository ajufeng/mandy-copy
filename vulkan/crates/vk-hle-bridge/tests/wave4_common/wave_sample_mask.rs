//! Wave 4.1 Test 4: RDNA2 shader wave modes (`NativeWave64` & `Wave32Emulated`) +
//! `OMSetSampleMaskX` masked twin patching on BOTH `Full160` (160 B) AND `TailUbo128` (128 B).

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{PipelineLayoutMode, QueueRole};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, CopyTextureRegionDesc, GpuVa, PipelineBindPoint, PipelineId,
    PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, Viewport,
};
use vk_hle_bridge::{OwnedRenderTexture, RuntimeConfig, synthetic_rdna2_store_lanes_kernel};
use vk_pipelines::{
    ColorBlendAttachment, CompilePriority, ComputePsoDesc, GraphicsPsoDesc, LookupResult,
    PsoSideEffects, SampleMaskSource, SampleMaskTwinCache, ShaderStageInput, ShaderStageKind,
    quad_pixels, target_caps_from_device,
};
use vk_rdna_decode::{ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWave};
use vk_replay::{
    OwnedBdaBuffer, ReplayBufferBinding, ReplayContext, ReplayPipelineEntry, ReplayRecorder,
    ReplayResourceTable,
};
use vk_scheduler::WaitSet;

use super::{
    COLOR_FS_SPIRV, FS_TRI_VS_SPIRV, OneShotDirectCmd, assert_zero_vvl_and_quiescence,
    emit_graphics_dynamic_defaults, try_boot_vvl_host, try_boot_vvl_host_opt,
    validate_spirv_with_spirv_val,
};

/// Test 4: RDNA2 wave modes (`NativeWave64` & `Wave32Emulated`) + `OMSetSampleMaskX`
/// masked twin patching on BOTH `Full160` AND `TailUbo128`, with `spirv-val` validation.
pub fn run_shader_wave_modes_and_sample_mask() {
    // Part A: Wave64 RDNA2 compute shader under BOTH NativeWave64 AND Wave32Emulated.
    {
        let Some(host) = try_boot_vvl_host(RuntimeConfig {
            app_name: "w4-wave-modes".to_owned(),
            ..RuntimeConfig::default()
        }) else {
            return;
        };

        let rdna = synthetic_rdna2_store_lanes_kernel();
        let hdr_w64 = ProgramHeader {
            stage: DecodeStage::Cs,
            wave_size: DecodeWave::Wave64,
            lds_bytes: 0,
            user_sgprs: 4,
            vgpr_count: 8,
            sgpr_count: 8,
            db_shader_control: None,
            spi_ps_input_addr: None,
            compute_rsrc1: None,
            compute_rsrc2: None,
            num_threads: [64, 1, 1],
            max_vertices: 0,
            max_primitives: 0,
            mesh_topology: 0,
            clip_cntl: 0,
            ps_inputs: Vec::new(),
            vs_inputs: Vec::new(),
            producer_outputs: Vec::new(),
            export_patches: Vec::new(),
            isg1: Vec::new(),
            osg1: Vec::new(),
            psg1: Vec::new(),
            psv0: None,
            rdef: None,
            sfi0: None,
            inline_vb_table_abi: false,
            code: Cow::Borrowed(&rdna),
        };

        let caps_native = target_caps_from_device(host.device().caps());
        let compiled_native =
            vk_shader_compiler::compile_bytes(&rdna, &caps_native, Some(&hdr_w64), None)
                .expect("compile native Wave64");
        validate_spirv_with_spirv_val(&compiled_native.spirv, "w4_native_wave64_cs");
        let native_sg = if host.device().caps().max_subgroup_size >= 64 {
            assert_eq!(format!("{:?}", compiled_native.manifest.wave_mode), "Native");
            Some(64u32)
        } else {
            Some(host.device().caps().subgroup_size)
        };

        let mut dev_caps_32 = host.device().caps().clone();
        dev_caps_32.max_subgroup_size = 32;
        dev_caps_32.subgroup_size = 32;
        let caps_w32_emu = target_caps_from_device(&dev_caps_32);
        let compiled_emu =
            vk_shader_compiler::compile_bytes(&rdna, &caps_w32_emu, Some(&hdr_w64), None)
                .expect("compile Wave32Emulated");
        validate_spirv_with_spirv_val(&compiled_emu.spirv, "w4_wave32_emulated_cs");
        assert_eq!(
            format!("{:?}", compiled_emu.manifest.wave_mode),
            "EmulatedXbuf"
        );
        assert_eq!(
            format!("{:?}", compiled_emu.manifest.schedule_mode),
            "Wave64EmulateRounds"
        );

        let variants = [
            ("native_wave64", compiled_native, native_sg, 0x6400_0000u32, 401u64),
            ("wave32_emulated", compiled_emu, Some(32u32), 0x32E0_0000u32, 402u64),
        ];

        for (label, shader, req_sg, magic, id_num) in variants {
            let mut stage_in = ShaderStageInput::new(
                shader.spirv,
                shader.spec_digest,
                shader.manifest.writes_buffer,
            );
            stage_in.required_subgroup_size = req_sg;
            let cs_desc = ComputePsoDesc {
                shader: stage_in,
                spec_params: None,
                side_effects: PsoSideEffects {
                    writes_uav_or_bda: true,
                    ..PsoSideEffects::default()
                },
            };
            let pso = match host
                .pipeline_library()
                .get_or_enqueue_compute(cs_desc, CompilePriority::Foreground)
            {
                LookupResult::Ready(p) => p,
                LookupResult::Pending(t) => t.wait().expect("compile compute PSO"),
                LookupResult::Failed(e) => panic!("{label} PSO failed: {e}"),
            };
            let pso_id = PipelineId(id_num);
            host.submitter()
                .register_compiled_pipeline(pso_id, pso, false, false, false);

            let out_id = ResourceId(id_num);
            let out_b = host
                .submitter()
                .create_host_bda_buffer(out_id, 64 * 4, GpuVa(0x4000_0000 + id_num * 0x1000))
                .expect("wave output buffer");
            let mut rec = CommandRecorder::new(CommandListType::Direct);
            rec.set_compute_pipeline(pso_id).unwrap();
            let out_va = host.submitter().shader_va_for_bda(out_b.device_address);
            rec.set_root_data(
                PipelineBindPoint::Compute,
                0,
                &[out_va as u32, (out_va >> 32) as u32, magic],
            )
            .unwrap();
            rec.dispatch(1, 1, 1).unwrap();
            let list = rec.close().expect("close wave list");
            host.submitter()
                .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
                .expect("submit wave compute");
            assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

            let bytes = host
                .submitter()
                .read_buffer_bytes(out_id, 0, 64 * 4)
                .expect("readback wave64");
            for lane in 0..64u32 {
                let off = (lane as usize) * 4;
                let got = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                assert_eq!(got, magic + lane, "{label}: lane {lane} mismatch");
            }
        }

        let gstats = host.scheduler_handle().stats().expect("stats").gates;
        let inst = Arc::clone(host.instance());
        drop(host);
        assert_zero_vvl_and_quiescence(&inst, Some(gstats), "w4_shader_wave_modes");
    }

    // Part B: `OMSetSampleMaskX` masked twin patching on BOTH `Full160` AND `TailUbo128`.
    let tier_cases = [
        (
            PipelineLayoutMode::ForceFull160,
            160u32,
            SampleMaskSource::PushConstantOffset(152),
        ),
        (
            PipelineLayoutMode::ForceTailUbo128,
            128u32,
            SampleMaskSource::TailUboBinding {
                set: 1,
                binding: 0,
                offset: 24,
            },
        ),
    ];

    for (idx, (mode, expected_pc_bytes, expected_src)) in tier_cases.into_iter().enumerate() {
        let Some(host) = try_boot_vvl_host_opt(
            RuntimeConfig {
                app_name: format!("w4-sample-mask-{mode:?}"),
                pipeline_layout_mode: mode,
                ..RuntimeConfig::default()
            },
            idx == 0,
        ) else {
            return;
        };
        assert_eq!(host.pipeline_layout().push_constant_bytes(), expected_pc_bytes);

        let target_caps = *host.online_shader_provider().target_caps();
        let probe = vk_shader_compiler::compile_bytes(
            &0xBF81_0000u32.to_le_bytes(),
            &target_caps,
            None,
            None,
        )
        .expect("probe wave");
        let vs_key = target_caps
            .default_specialization_key(ShaderStageKind::Vertex.into(), probe.manifest.program_wave);
        let fs_key = target_caps.default_specialization_key(
            ShaderStageKind::Fragment.into(),
            probe.manifest.program_wave,
        );

        let twin_cache = SampleMaskTwinCache::new();
        let mask_src = SampleMaskSource::from_layout_tier(host.pipeline_layout().tier());
        assert_eq!(
            mask_src, expected_src,
            "SampleMaskSource ABI mismatch for {mode:?}"
        );
        let fs_digest = vk_pipelines::hash_spirv_words(COLOR_FS_SPIRV);
        let patched_fs = twin_cache
            .get_or_patch(fs_digest, COLOR_FS_SPIRV, mask_src)
            .expect("patch_fragment_sample_mask")
            .expect("COLOR_FS_SPIRV must produce a valid masked twin");
        validate_spirv_with_spirv_val(&patched_fs, &format!("w4_sample_mask_fs_{mode:?}"));

        let build_gfx = |fs_words: Vec<u32>, is_twin: bool| {
            let mut key = fs_key.clone();
            key.sample_mask_demote = is_twin;
            let mut desc = GraphicsPsoDesc {
                vertex_shader: Some(ShaderStageInput::new(
                    FS_TRI_VS_SPIRV.to_vec(),
                    vs_key.digest(),
                    false,
                )),
                fragment_shader: Some(ShaderStageInput::new(fs_words, key.digest(), false)),
                ..GraphicsPsoDesc::default()
            };
            desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
            desc.blend_attachments.push(ColorBlendAttachment::default());
            match host
                .pipeline_library()
                .get_or_enqueue_graphics(desc, CompilePriority::Foreground)
            {
                LookupResult::Ready(p) => p,
                LookupResult::Pending(t) => t.wait().expect("compile gfx PSO"),
                LookupResult::Failed(e) => panic!("gfx PSO failed: {e}"),
            }
        };
        let base_pso = build_gfx(COLOR_FS_SPIRV.to_vec(), false);
        let twin_pso = build_gfx(patched_fs, true);

        let mut replay_ctx = ReplayContext::new(
            Arc::clone(host.device()),
            host.pipeline_layout().tier(),
            Some(host.pipeline_layout()),
        )
        .expect("ReplayContext::new");

        let rtv_id = ResourceId(501);
        let rb_id = ResourceId(502);
        let pso_id = PipelineId(510);
        let rtv_tex = OwnedRenderTexture::new_color_2d(
            Arc::clone(host.device()),
            8,
            8,
            vk::Format::R8G8B8A8_UNORM,
            28,
        )
        .expect("create 8x8 RTV");
        let rb_buf = OwnedBdaBuffer::new(
            Arc::clone(host.device()),
            8 * 8 * 4,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
            true,
        )
        .expect("readback buf");

        let mut res_tbl =
            ReplayResourceTable::new(host.device().caps().separate_depth_stencil_layouts);
        res_tbl.insert_image(rtv_id, rtv_tex.replay_binding(), vk::ImageLayout::UNDEFINED);
        res_tbl.insert_view(rtv_tex.replay_view(rtv_id));
        res_tbl.insert_buffer(
            rb_id,
            ReplayBufferBinding {
                buffer: rb_buf.raw(),
                offset: 0,
                size: rb_buf.size(),
                device_address: rb_buf.device_address(),
                guest_va: GpuVa(0x5000_0000),
            },
        );
        res_tbl.insert_pipeline(
            pso_id,
            ReplayPipelineEntry::from_compiled(
                &base_pso,
                Some(&twin_pso),
                None,
                false,
                false,
                host.pipeline_layout(),
            ),
        );

        let rtv = RenderTargetView {
            resource: rtv_id,
            base_va: GpuVa::NULL,
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.clear_render_target(rtv, [0.0, 0.0, 1.0, 1.0], &[])
            .unwrap();
        rec.set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 8.0,
            height: 8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
        rec.set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 8,
            bottom: 8,
        }])
        .unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList)
            .unwrap();
        rec.set_graphics_pipeline(pso_id).unwrap();

        rec.set_sample_mask(quad_pixels(0x0000_0000_0000_0001))
            .unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();

        rec.set_sample_mask(quad_pixels(0x0001_0000_0000_0000))
            .unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();

        rec.copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(0x5000_0000),
                    dxgi_format: 28,
                    width: 8,
                    height: 8,
                    depth: 1,
                    row_pitch: 8 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: rtv_id,
                subresource_index: 0,
                shape: TextureShape::flat_2d(28, 8, 8, 1),
            },
            src_box: None,
        })
        .unwrap();
        let list = rec.close().expect("close sample_mask list");

        let shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
        // SAFETY: `shot.cmd` is recording on Direct family outside dynamic rendering.
        unsafe { emit_graphics_dynamic_defaults(host.device(), shot.cmd) };
        let mut recorder = ReplayRecorder::new(host.pipeline_layout().tier());
        // SAFETY: `shot.cmd` is recording on Direct family outside dynamic rendering.
        let replayed = unsafe {
            recorder.replay_segment_into_raw_cmd(
                &mut replay_ctx,
                shot.cmd,
                QueueRole::Direct,
                &mut res_tbl,
                &list,
                &list.segments()[0],
            )
        }
        .expect("replay sample_mask segment");
        shot.end_submit_and_wait(&host.scheduler_handle());
        drop(replayed.scratch_batch);

        assert_eq!(replayed.stats.state_cache.masked_twin_binds, 2);
        let pixels = rb_buf.read_bytes(0, 8 * 8 * 4).expect("readback pixels");
        for y in 0..8usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                let px = [pixels[off], pixels[off + 1], pixels[off + 2], pixels[off + 3]];
                match (x & 1, y & 1) {
                    (0, 0) => assert_eq!(px, [255, 0, 0, 255], "mode={mode:?} ({x},{y}) RED"),
                    (1, 1) => assert_eq!(px, [0, 255, 0, 255], "mode={mode:?} ({x},{y}) GREEN"),
                    _ => assert_eq!(px, [0, 0, 255, 255], "mode={mode:?} ({x},{y}) BLUE"),
                }
            }
        }

        let gstats = host.scheduler_handle().stats().expect("stats").gates;
        drop(rb_buf);
        drop(rtv_tex);
        drop(replay_ctx);
        drop(twin_pso);
        drop(base_pso);
        let inst = Arc::clone(host.instance());
        drop(host);
        assert_zero_vvl_and_quiescence(
            &inst,
            Some(gstats),
            &format!("w4_sample_mask_twin({mode:?})"),
        );
    }
}
