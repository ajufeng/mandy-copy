//! Exact SPIR-V 1.5 binary word constants and low-level instruction word-packing helpers.
//!
//! All numeric values are verified directly against Khronos `spirv.h` and `GLSL.std.450.h`.

use vk_spv_ir::{
    AddressingModel, BuiltIn, ImageDim, ImageFormat, MemoryModel, ShaderStage, StorageClass,
};

/// SPIR-V binary magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// Canonical SPIR-V 1.5 version word (`0x00010500`).
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
/// Optional SPIR-V 1.6 version word (`0x00010600`).
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
/// Unregistered generator magic word (`0` per SPIR-V §2.3).
pub const GENERATOR_ID: u32 = 0;

/// Packs a SPIR-V instruction word header (`(word_count << 16) | opcode`) and appends operands.
#[inline]
pub fn emit_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = operands.len() + 1;
    assert!(
        word_count <= 0xFFFF,
        "SPIR-V instruction opcode {opcode} exceeds 65535-word encoding limit ({word_count} words)"
    );
    out.push(((word_count as u32) << 16) | (opcode as u32));
    out.extend_from_slice(operands);
}

/// Encodes a NUL-terminated UTF-8 literal string padded to a 4-byte word boundary.
pub fn encode_literal_string(s: &str, out: &mut Vec<u32>) {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1;
    let word_count = total_bytes.div_ceil(4);
    for w in 0..word_count {
        let mut word = 0u32;
        for b in 0..4 {
            let idx = w * 4 + b;
            let byte = if idx < bytes.len() { bytes[idx] } else { 0 };
            word |= (byte as u32) << (b * 8);
        }
        out.push(word);
    }
}

/// Emits an instruction whose tail is a single literal string (e.g. `OpExtension`, `OpName`).
pub fn emit_inst_with_string(out: &mut Vec<u32>, opcode: u16, prefix: &[u32], s: &str) {
    let start = out.len();
    out.push(0); // placeholder for header word
    out.extend_from_slice(prefix);
    encode_literal_string(s, out);
    let word_count = out.len() - start;
    assert!(
        word_count <= 0xFFFF,
        "SPIR-V instruction opcode {opcode} exceeds 65535-word encoding limit ({word_count} words)"
    );
    out[start] = ((word_count as u32) << 16) | (opcode as u32);
}

/// SPIR-V opcode numbers.
pub mod op {
    pub const NOP: u16 = 0;
    pub const UNDEF: u16 = 1;
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const SPEC_CONSTANT_TRUE: u16 = 48;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_INSERT_DYNAMIC: u16 = 78;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_SIZE: u16 = 104;
    pub const IMAGE_QUERY_LOD: u16 = 105;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_PTR_TO_U: u16 = 117;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const S_REM: u16 = 138;
    pub const S_MOD: u16 = 139;
    pub const F_REM: u16 = 140;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const EMIT_VERTEX: u16 = 218;
    pub const END_PRIMITIVE: u16 = 219;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    pub const FMA_KHR: u16 = 4427;
    pub const S_DOT: u16 = 4450;
    pub const U_DOT: u16 = 4451;
    pub const READ_CLOCK_KHR: u16 = 5056;
    pub const SET_MESH_OUTPUTS_EXT: u16 = 5295;
    pub const DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
    pub const IS_HELPER_INVOCATION_EXT: u16 = 5381;
}

/// SPIR-V capability numbers.
pub mod cap {
    pub const SHADER: u32 = 1;
    pub const GEOMETRY: u32 = 2;
    pub const FLOAT16: u32 = 9;
    pub const FLOAT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const INT64_ATOMICS: u32 = 12;
    pub const INT16: u32 = 22;
    pub const IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const CLIP_DISTANCE: u32 = 32;
    pub const CULL_DISTANCE: u32 = 33;
    pub const SAMPLE_RATE_SHADING: u32 = 35;
    pub const INT8: u32 = 39;
    pub const MIN_LOD: u32 = 42;
    pub const SAMPLED_1D: u32 = 43;
    pub const IMAGE_1D: u32 = 44;
    pub const SAMPLED_CUBE_ARRAY: u32 = 45;
    pub const SAMPLED_BUFFER: u32 = 46;
    pub const IMAGE_BUFFER: u32 = 47;
    pub const IMAGE_MS_ARRAY: u32 = 48;
    pub const IMAGE_QUERY: u32 = 50;
    pub const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
    pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_VOTE: u32 = 62;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const GROUP_NON_UNIFORM_QUAD: u32 = 68;
    pub const SHADER_LAYER: u32 = 69;
    pub const SHADER_VIEWPORT_INDEX: u32 = 70;
    pub const DRAW_PARAMETERS: u32 = 4427;
    pub const SAMPLE_MASK_POST_DEPTH_COVERAGE: u32 = 4447;
    pub const DENORM_PRESERVE: u32 = 4464;
    pub const DENORM_FLUSH_TO_ZERO: u32 = 4465;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
    pub const INT64_IMAGE_EXT: u32 = 5016;
    pub const SHADER_CLOCK_KHR: u32 = 5055;
    pub const MESH_SHADING_EXT: u32 = 5283;
    pub const FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
    pub const STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const DEMOTE_TO_HELPER_INVOCATION_EXT: u32 = 5379;
    pub const DOT_PRODUCT_INPUT_ALL: u32 = 6016;
    pub const DOT_PRODUCT_INPUT_4X8_BIT: u32 = 6017;
    pub const DOT_PRODUCT_INPUT_4X8_BIT_PACKED: u32 = 6018;
    pub const DOT_PRODUCT_KHR: u32 = 6019;
    pub const FMA_KHR: u32 = 6030;
}

/// SPIR-V decoration numbers.
pub mod dec {
    pub const SPEC_ID: u32 = 1;
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const FLAT: u32 = 14;
    pub const CENTROID: u32 = 16;
    pub const SAMPLE: u32 = 17;
    pub const COHERENT: u32 = 23;
    pub const NON_WRITABLE: u32 = 24;
    pub const LOCATION: u32 = 30;
    pub const COMPONENT: u32 = 31;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
    pub const PER_PRIMITIVE_EXT: u32 = 5271;
    pub const PER_VERTEX_KHR: u32 = 5285;
    pub const NON_UNIFORM: u32 = 5300;
}

/// SPIR-V execution mode numbers.
pub mod exec_mode {
    pub const ORIGIN_UPPER_LEFT: u32 = 7;
    pub const EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const DEPTH_REPLACING: u32 = 12;
    pub const LOCAL_SIZE: u32 = 17;
    pub const TRIANGLES: u32 = 22;
    pub const OUTPUT_VERTICES: u32 = 26;
    pub const OUTPUT_POINTS: u32 = 27;
    pub const OUTPUT_TRIANGLE_STRIP: u32 = 29;
    pub const POST_DEPTH_COVERAGE: u32 = 4446;
    pub const DENORM_PRESERVE: u32 = 4459;
    pub const DENORM_FLUSH_TO_ZERO: u32 = 4460;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
    pub const OUTPUT_LINES_EXT: u32 = 5269;
    pub const OUTPUT_PRIMITIVES_EXT: u32 = 5270;
    pub const OUTPUT_TRIANGLES_EXT: u32 = 5298;
}

pub const fn execution_model_word(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Geometry => 3,
        ShaderStage::Fragment => 4,
        ShaderStage::Compute => 5,
        ShaderStage::Mesh => 5365,
    }
}

pub const fn addressing_model_word(model: AddressingModel) -> u32 {
    match model {
        AddressingModel::Logical => 0,
        AddressingModel::PhysicalStorageBuffer64 => 5348,
    }
}

pub const fn memory_model_word(model: MemoryModel) -> u32 {
    match model {
        MemoryModel::Glsl450 => 1,
        MemoryModel::Vulkan => 3,
    }
}

pub const fn storage_class_word(sc: StorageClass) -> u32 {
    match sc {
        StorageClass::UniformConstant => 0,
        StorageClass::Input => 1,
        StorageClass::Uniform => 2,
        StorageClass::Output => 3,
        StorageClass::Workgroup => 4,
        StorageClass::Private => 6,
        StorageClass::Function => 7,
        StorageClass::PushConstant => 9,
        StorageClass::Image => 11,
        StorageClass::StorageBuffer => 12,
        StorageClass::PhysicalStorageBuffer => 5349,
    }
}

pub const fn dim_word(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::Dim1D => 0,
        ImageDim::Dim2D => 1,
        ImageDim::Dim3D => 2,
        ImageDim::Cube => 3,
        ImageDim::Buffer => 5,
    }
}

pub const fn image_format_word(fmt: ImageFormat) -> u32 {
    match fmt {
        ImageFormat::Unknown => 0,
        ImageFormat::Rgba32f => 1,
        ImageFormat::Rgba16f => 2,
        ImageFormat::R32f => 3,
        ImageFormat::Rgba8 => 4,
        ImageFormat::Rgba32i => 21,
        ImageFormat::R32i => 24,
        ImageFormat::Rgba32ui => 30,
        ImageFormat::R32ui => 33,
        ImageFormat::R64ui => 40,
        ImageFormat::R64i => 41,
    }
}

pub const fn builtin_word(bi: BuiltIn) -> u32 {
    match bi {
        BuiltIn::Position => 0,
        BuiltIn::PointSize => 1,
        BuiltIn::ClipDistance => 3,
        BuiltIn::CullDistance => 4,
        BuiltIn::PrimitiveId => 7,
        BuiltIn::InvocationId => 8,
        BuiltIn::Layer => 9,
        BuiltIn::ViewportIndex => 10,
        BuiltIn::FragCoord => 15,
        BuiltIn::PointCoord => 16,
        BuiltIn::FrontFacing => 17,
        BuiltIn::SampleId => 18,
        BuiltIn::SamplePosition => 19,
        BuiltIn::SampleMask => 20,
        BuiltIn::FragDepth => 22,
        BuiltIn::HelperInvocation => 23,
        BuiltIn::NumWorkgroups => 24,
        BuiltIn::WorkgroupSize => 25,
        BuiltIn::WorkgroupId => 26,
        BuiltIn::LocalInvocationId => 27,
        BuiltIn::GlobalInvocationId => 28,
        BuiltIn::LocalInvocationIndex => 29,
        BuiltIn::SubgroupSize => 36,
        BuiltIn::NumSubgroups => 38,
        BuiltIn::SubgroupId => 40,
        BuiltIn::SubgroupLocalInvocationId => 41,
        BuiltIn::VertexIndex => 42,
        BuiltIn::InstanceIndex => 43,
        BuiltIn::SubgroupEqMask => 4416,
        BuiltIn::SubgroupGeMask => 4417,
        BuiltIn::SubgroupGtMask => 4418,
        BuiltIn::SubgroupLeMask => 4419,
        BuiltIn::SubgroupLtMask => 4420,
        BuiltIn::BaseVertex => 4424,
        BuiltIn::BaseInstance => 4425,
        BuiltIn::DrawIndex => 4426,
        BuiltIn::BaryCoordKHR => 5286,
        BuiltIn::BaryCoordNoPerspKHR => 5287,
        BuiltIn::PrimitivePointIndicesEXT => 5294,
        BuiltIn::PrimitiveLineIndicesEXT => 5295,
        BuiltIn::PrimitiveTriangleIndicesEXT => 5296,
        BuiltIn::CullPrimitiveEXT => 5299,
    }
}
