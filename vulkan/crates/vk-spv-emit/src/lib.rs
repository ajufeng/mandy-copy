//! Direct binary SPIR-V 1.5 (`0x00010500`) §2.4 `Vec<u32>` encoder for `vk-spv-ir`.

#![forbid(unsafe_code)]

pub mod constants;
pub mod encode;
mod encode_inst;
mod encode_inst_ext;
mod encode_types;
pub mod sections;
pub mod verify;

pub use encode::{
    EmitError, EmitOptions, emit_module, emit_module_with_meta, emit_module_with_options,
};
pub use sections::{CollectedMeta, collect_module_meta};
pub use verify::verify_spirv_words;
