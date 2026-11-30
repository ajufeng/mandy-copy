//! Unit tests for capability probing plans and memory-heap classification.

use std::collections::BTreeSet;

use ash::vk;
use vk_memory::{MemoryHeapInfo, MemoryTypeInfo};

use super::{PNextChainPlan, summarize_memory_heaps};

#[test]
fn pnext_chain_plan_strictly_guards_api_versions() {
    let exts = BTreeSet::new();

    let p10 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_0, &exts);
    assert!(!p10.vulkan11_struct);
    assert!(!p10.vulkan12_struct);
    assert!(!p10.vulkan13_struct);
    assert!(!p10.is_vulkan14);

    let p11 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_1, &exts);
    assert!(!p11.vulkan11_struct);
    assert!(!p11.vulkan12_struct);
    assert!(!p11.vulkan13_struct);

    let p12 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_2, &exts);
    assert!(p12.vulkan11_struct);
    assert!(p12.vulkan12_struct);
    assert!(!p12.vulkan13_struct);

    let p13 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(p13.vulkan11_struct);
    assert!(p13.vulkan12_struct);
    assert!(p13.vulkan13_struct);
    assert!(!p13.is_vulkan14);

    let p14 = PNextChainPlan::from_api_and_extensions(vk::make_api_version(0, 1, 4, 0), &exts);
    assert!(p14.vulkan13_struct);
    assert!(p14.is_vulkan14);
}

#[test]
fn pnext_chain_plan_requires_pipeline_library_for_gpl() {
    let mut exts = BTreeSet::new();
    exts.insert("VK_EXT_graphics_pipeline_library".to_owned());
    let without_dep = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(!without_dep.ext_graphics_pipeline_library);

    exts.insert("VK_KHR_pipeline_library".to_owned());
    let with_dep = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(with_dep.ext_graphics_pipeline_library);
}

#[test]
fn pnext_chain_plan_guards_wave2_extension_dependencies() {
    let mut exts = BTreeSet::new();
    exts.insert("VK_EXT_pageable_device_local_memory".to_owned());
    exts.insert("VK_KHR_pipeline_binary".to_owned());
    exts.insert("VK_EXT_vertex_input_dynamic_state".to_owned());
    exts.insert("VK_EXT_shader_object".to_owned());

    // On Vulkan 1.3 without dependencies: pageable & pipeline_binary must stay off.
    let p13_missing = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(!p13_missing.ext_pageable_device_local_memory);
    assert!(!p13_missing.khr_pipeline_binary);
    assert!(p13_missing.ext_vertex_input_dynamic_state);
    assert!(p13_missing.ext_shader_object);

    // On Vulkan 1.4: pipeline_binary is satisfied by core maintenance5.
    let p14 = PNextChainPlan::from_api_and_extensions(vk::make_api_version(0, 1, 4, 0), &exts);
    assert!(p14.khr_pipeline_binary);
    assert!(!p14.ext_pageable_device_local_memory);

    // Adding VK_EXT_memory_priority and VK_KHR_maintenance5 enables both on 1.3.
    exts.insert("VK_EXT_memory_priority".to_owned());
    exts.insert("VK_KHR_maintenance5".to_owned());
    let p13_full = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(p13_full.ext_memory_priority);
    assert!(p13_full.ext_pageable_device_local_memory);
    assert!(p13_full.khr_pipeline_binary);
}

#[test]
fn summarize_memory_heaps_detects_rebar_and_apu() {
    let heaps = vec![
        MemoryHeapInfo {
            size: 16 * 1024 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        },
        MemoryHeapInfo {
            size: 32 * 1024 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::empty(),
        },
    ];
    let types = vec![
        MemoryTypeInfo {
            index: 0,
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
        },
        MemoryTypeInfo {
            index: 1,
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        },
        MemoryTypeInfo {
            index: 2,
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        },
    ];

    let (rebar, vram, unified) =
        summarize_memory_heaps(vk::PhysicalDeviceType::DISCRETE_GPU, &types, &heaps);
    assert_eq!(rebar, 16 * 1024 * 1024 * 1024);
    assert_eq!(vram, 16 * 1024 * 1024 * 1024);
    assert!(!unified);

    let (apu_rebar, _, apu_unified) =
        summarize_memory_heaps(vk::PhysicalDeviceType::INTEGRATED_GPU, &types, &heaps);
    assert_eq!(apu_rebar, 16 * 1024 * 1024 * 1024);
    assert!(apu_unified);
}
