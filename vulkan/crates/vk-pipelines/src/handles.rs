//! RAII Vulkan shader-module and pipeline handle wrappers guaranteeing zero VVL leaks.

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;

use crate::cache::{PipelineCacheKey, PipelineCreationFeedbackInfo};
use crate::compile_gate::PipelineKind;
use crate::error::{PipelineError, VkResultExt};
use crate::pso::{PipelineBuildMode, PsoSideEffects};

/// RAII wrapper around `vk::ShaderModule` destroying the module cleanly on `Drop`.
pub struct OwnedShaderModule {
    device: Arc<VulkanDevice>,
    handle: vk::ShaderModule,
}

impl OwnedShaderModule {
    /// Creates a `VkShaderModule` from SPIR-V words.
    pub fn new(device: Arc<VulkanDevice>, spirv: &[u32]) -> Result<Self, PipelineError> {
        if spirv.len() < 5 {
            return Err(PipelineError::InvalidDescriptor(
                "SPIR-V module shorter than 5-word header".into(),
            ));
        }
        let ci = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: `device` is valid and `spirv` is a valid aligned `u32` slice.
        let handle = unsafe {
            device
                .raw()
                .create_shader_module(&ci, None)
                .vk_ctx("vkCreateShaderModule")?
        };
        Ok(Self { device, handle })
    }

    #[inline]
    pub fn raw(&self) -> vk::ShaderModule {
        self.handle
    }
}

impl Drop for OwnedShaderModule {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created from `self.device` and is destroyed before `device`.
        unsafe {
            self.device.raw().destroy_shader_module(self.handle, None);
        }
    }
}

/// RAII wrapper around an executable Vulkan `VkPipeline` with creation feedback & metadata.
pub struct CompiledPipeline {
    device: Arc<VulkanDevice>,
    handle: vk::Pipeline,
    kind: PipelineKind,
    cache_key: PipelineCacheKey,
    feedback: PipelineCreationFeedbackInfo,
    build_mode: PipelineBuildMode,
    side_effects: PsoSideEffects,
    sample_mask_twin: bool,
}

impl CompiledPipeline {
    /// Constructs a [`CompiledPipeline`] taking ownership of `handle`.
    ///
    /// # Safety
    /// `handle` must be a valid `VkPipeline` created from `device` that is not owned elsewhere.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        device: Arc<VulkanDevice>,
        handle: vk::Pipeline,
        kind: PipelineKind,
        cache_key: PipelineCacheKey,
        feedback: PipelineCreationFeedbackInfo,
        build_mode: PipelineBuildMode,
        side_effects: PsoSideEffects,
        sample_mask_twin: bool,
    ) -> Self {
        Self {
            device,
            handle,
            kind,
            cache_key,
            feedback,
            build_mode,
            side_effects,
            sample_mask_twin,
        }
    }

    #[inline]
    pub fn raw(&self) -> vk::Pipeline {
        self.handle
    }

    #[inline]
    pub const fn kind(&self) -> PipelineKind {
        self.kind
    }

    #[inline]
    pub const fn cache_key(&self) -> PipelineCacheKey {
        self.cache_key
    }

    #[inline]
    pub const fn feedback(&self) -> PipelineCreationFeedbackInfo {
        self.feedback
    }

    #[inline]
    pub const fn build_mode(&self) -> PipelineBuildMode {
        self.build_mode
    }

    #[inline]
    pub const fn side_effects(&self) -> PsoSideEffects {
        self.side_effects
    }

    #[inline]
    pub const fn is_sample_mask_twin(&self) -> bool {
        self.sample_mask_twin
    }
}

impl Drop for CompiledPipeline {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created from `self.device` and is destroyed before `device`.
        unsafe {
            self.device.raw().destroy_pipeline(self.handle, None);
        }
    }
}
