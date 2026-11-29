//! Embedded Vulkan 1.3 SPIR-V compute shaders used by `vk-replay` subsystems.
//!
//! All modules use pure Vulkan 1.3 core + `PhysicalStorageBufferAddresses` (`bufferDeviceAddress`)
//! with zero descriptor sets and zero optional integer-width extensions, and every binary passes
//! `/usr/bin/spirv-val --target-env vulkan1.3`.

mod helpers_spv;
mod xdxr_spv;

pub use helpers_spv::{
    BINARY_OCCLUSION_SPIRV, INDIRECT_CLAMP_SPIRV, PREDICATED_COPY_SPIRV, PREDICATE_REDUCE_SPIRV,
    QUAD_INDEX_EXPAND_SPIRV, RECT_LIST_EXPAND_SPIRV, STATISTICS_SUM_SPIRV, UAV_CLEAR_SPIRV,
    WRITE_VALUE_BDA_SPIRV,
};
pub use xdxr_spv::XDXR_BUILD_SPIRV;

/// Returns `(name, spirv_words)` for every embedded SPIR-V module in `vk-replay`.
pub fn all_embedded_spirv() -> &'static [(&'static str, &'static [u32])] {
    &[
        ("xdxr_build.comp", XDXR_BUILD_SPIRV),
        ("indirect_clamp.comp", INDIRECT_CLAMP_SPIRV),
        ("quad_index_expand.comp", QUAD_INDEX_EXPAND_SPIRV),
        ("rect_list_expand.comp", RECT_LIST_EXPAND_SPIRV),
        ("predicate_reduce.comp", PREDICATE_REDUCE_SPIRV),
        ("predicated_copy.comp", PREDICATED_COPY_SPIRV),
        ("uav_clear.comp", UAV_CLEAR_SPIRV),
        ("statistics_sum.comp", STATISTICS_SUM_SPIRV),
        ("binary_occlusion.comp", BINARY_OCCLUSION_SPIRV),
        ("write_value_bda.comp", WRITE_VALUE_BDA_SPIRV),
    ]
}
