//! SPIR-V 1.5 binary word constants (opcodes, storage classes, decorations, built-ins, scopes).

pub const MAGIC: u32 = 0x0723_0203;

pub mod op {
    pub const NOP: u16 = 0;
    pub const UNDEF: u16 = 1;
    pub const SOURCE: u16 = 3;
    pub const SOURCE_EXTENSION: u16 = 4;
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const STRING: u16 = 7;
    pub const LINE: u16 = 8;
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
    pub const TYPE_MATRIX: u16 = 24;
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
    pub const SPEC_CONSTANT_COMPOSITE: u16 = 51;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_INSERT_DYNAMIC: u16 = 78;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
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
    pub const F_MOD: u16 = 141;
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    pub const DOT: u16 = 148;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const ANY: u16 = 154;
    pub const ALL: u16 = 155;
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
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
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
    pub const ATOMIC_I_INCREMENT: u16 = 232;
    pub const ATOMIC_I_DECREMENT: u16 = 233;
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
    pub const NO_LINE: u16 = 317;
    pub const EXECUTION_MODE_ID: u16 = 331;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
    pub const GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const GROUP_NON_UNIFORM_I_MUL: u16 = 351;
    pub const GROUP_NON_UNIFORM_F_MUL: u16 = 352;
    pub const GROUP_NON_UNIFORM_S_MIN: u16 = 353;
    pub const GROUP_NON_UNIFORM_U_MIN: u16 = 354;
    pub const GROUP_NON_UNIFORM_F_MIN: u16 = 355;
    pub const GROUP_NON_UNIFORM_S_MAX: u16 = 356;
    pub const GROUP_NON_UNIFORM_U_MAX: u16 = 357;
    pub const GROUP_NON_UNIFORM_F_MAX: u16 = 358;
    pub const GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
    pub const GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
    pub const GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    pub const FMA_KHR: u16 = 4427;
    pub const S_DOT: u16 = 4450;
    pub const U_DOT: u16 = 4451;
    pub const SU_DOT: u16 = 4452;
    pub const S_DOT_ACC_SAT: u16 = 4453;
    pub const U_DOT_ACC_SAT: u16 = 4454;
    pub const SU_DOT_ACC_SAT: u16 = 4455;
    pub const READ_CLOCK_KHR: u16 = 5056;
    pub const SET_MESH_OUTPUTS_EXT: u16 = 5295;
    pub const DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
    pub const IS_HELPER_INVOCATION_EXT: u16 = 5381;
}

pub mod sc {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const IMAGE: u32 = 11;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

pub mod dec {
    pub const SPEC_ID: u32 = 1;
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const FLAT: u32 = 14;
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

pub mod exec_model {
    pub const VERTEX: u32 = 0;
    pub const GEOMETRY: u32 = 3;
    pub const FRAGMENT: u32 = 4;
    pub const GL_COMPUTE: u32 = 5;
    pub const MESH_EXT: u32 = 5365;
}

pub mod exec_mode {
    pub const LOCAL_SIZE: u32 = 17;
    pub const OUTPUT_VERTICES: u32 = 26;
    pub const OUTPUT_PRIMITIVES_EXT: u32 = 5270;
}

pub mod builtin {
    pub const POSITION: u32 = 0;
    pub const POINT_SIZE: u32 = 1;
    pub const CLIP_DISTANCE: u32 = 3;
    pub const CULL_DISTANCE: u32 = 4;
    pub const PRIMITIVE_ID: u32 = 7;
    pub const INVOCATION_ID: u32 = 8;
    pub const LAYER: u32 = 9;
    pub const VIEWPORT_INDEX: u32 = 10;
    pub const FRAG_COORD: u32 = 15;
    pub const POINT_COORD: u32 = 16;
    pub const FRONT_FACING: u32 = 17;
    pub const SAMPLE_ID: u32 = 18;
    pub const SAMPLE_POSITION: u32 = 19;
    pub const SAMPLE_MASK: u32 = 20;
    pub const FRAG_DEPTH: u32 = 22;
    pub const HELPER_INVOCATION: u32 = 23;
    pub const NUM_WORKGROUPS: u32 = 24;
    pub const WORKGROUP_SIZE: u32 = 25;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const SUBGROUP_SIZE: u32 = 36;
    pub const NUM_SUBGROUPS: u32 = 38;
    pub const SUBGROUP_ID: u32 = 40;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const VERTEX_INDEX: u32 = 42;
    pub const INSTANCE_INDEX: u32 = 43;
    pub const SUBGROUP_EQ_MASK: u32 = 4416;
    pub const SUBGROUP_GE_MASK: u32 = 4417;
    pub const SUBGROUP_GT_MASK: u32 = 4418;
    pub const SUBGROUP_LE_MASK: u32 = 4419;
    pub const SUBGROUP_LT_MASK: u32 = 4420;
    pub const BASE_VERTEX: u32 = 4424;
    pub const BASE_INSTANCE: u32 = 4425;
    pub const DRAW_INDEX: u32 = 4426;
    pub const BARY_COORD_KHR: u32 = 5286;
    pub const BARY_COORD_NO_PERSP_KHR: u32 = 5287;
    pub const PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
    pub const PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
    pub const PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
    pub const CULL_PRIMITIVE_EXT: u32 = 5299;
}

pub mod scope {
    pub const CROSS_DEVICE: u32 = 0;
    pub const DEVICE: u32 = 1;
    pub const WORKGROUP: u32 = 2;
    pub const SUBGROUP: u32 = 3;
    pub const INVOCATION: u32 = 4;
    pub const QUEUE_FAMILY: u32 = 5;
}

/// Minimum operand count for function-body SPIR-V instructions (prevents panics on truncated binaries).
pub fn min_body_operands(opc: u16) -> usize {
    match opc {
        op::NOP
        | op::RETURN
        | op::KILL
        | op::UNREACHABLE
        | op::DEMOTE_TO_HELPER_INVOCATION
        | op::EMIT_VERTEX
        | op::END_PRIMITIVE => 0,
        op::BRANCH | op::RETURN_VALUE => 1,
        op::STORE
        | op::MEMORY_BARRIER
        | op::SELECTION_MERGE
        | op::SWITCH
        | op::SET_MESH_OUTPUTS_EXT
        | op::IS_HELPER_INVOCATION_EXT
        | op::UNDEF
        | op::PHI
        | op::COMPOSITE_CONSTRUCT => 2,
        op::LOOP_MERGE
        | op::BRANCH_CONDITIONAL
        | op::CONTROL_BARRIER
        | op::VARIABLE
        | op::LOAD
        | op::ACCESS_CHAIN
        | op::IN_BOUNDS_ACCESS_CHAIN
        | op::IMAGE_WRITE
        | op::FUNCTION_CALL
        | op::GROUP_NON_UNIFORM_ELECT
        | op::READ_CLOCK_KHR
        | op::COPY_OBJECT
        | op::BITCAST
        | op::CONVERT_U_TO_PTR
        | op::CONVERT_PTR_TO_U
        | op::ANY
        | op::ALL
        | op::S_NEGATE
        | op::F_NEGATE
        | op::NOT
        | op::LOGICAL_NOT
        | op::BIT_COUNT
        | op::BIT_REVERSE
        | op::IS_NAN
        | op::IS_INF
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_U_TO_F
        | op::CONVERT_S_TO_F
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::COMPOSITE_EXTRACT
        | op::IMAGE_QUERY_SIZE
        | op::IMAGE_QUERY_LEVELS => 3,
        op::PTR_ACCESS_CHAIN
        | op::EXT_INST
        | op::COMPOSITE_INSERT
        | op::VECTOR_SHUFFLE
        | op::VECTOR_EXTRACT_DYNAMIC
        | op::SAMPLED_IMAGE
        | op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_FETCH
        | op::IMAGE_READ
        | op::IMAGE_QUERY_SIZE_LOD
        | op::IMAGE_QUERY_LOD
        | op::ATOMIC_STORE
        | op::GROUP_NON_UNIFORM_ALL
        | op::GROUP_NON_UNIFORM_ANY
        | op::GROUP_NON_UNIFORM_ALL_EQUAL
        | op::GROUP_NON_UNIFORM_BALLOT
        | op::GROUP_NON_UNIFORM_INVERSE_BALLOT
        | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB
        | op::VECTOR_TIMES_SCALAR
        | op::DOT
        | op::I_ADD_CARRY
        | op::I_SUB_BORROW
        | op::U_MUL_EXTENDED
        | op::S_MUL_EXTENDED
        | op::S_DOT
        | op::U_DOT
        | op::SU_DOT
        | op::I_ADD
        | op::I_SUB
        | op::I_MUL
        | op::U_DIV
        | op::S_DIV
        | op::U_MOD
        | op::S_MOD
        | op::S_REM
        | op::F_ADD
        | op::F_SUB
        | op::F_MUL
        | op::F_DIV
        | op::F_REM
        | op::F_MOD
        | op::BITWISE_AND
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::SHIFT_LEFT_LOGICAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::LOGICAL_EQUAL
        | op::LOGICAL_NOT_EQUAL
        | op::LOGICAL_OR
        | op::LOGICAL_AND
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::U_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::S_LESS_THAN
        | op::S_LESS_THAN_EQUAL
        | op::S_GREATER_THAN
        | op::S_GREATER_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_UNORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_UNORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN
        | op::F_UNORD_LESS_THAN
        | op::F_ORD_LESS_THAN_EQUAL
        | op::F_UNORD_LESS_THAN_EQUAL
        | op::F_ORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::F_UNORD_GREATER_THAN_EQUAL => 4,
        op::SELECT
        | op::VECTOR_INSERT_DYNAMIC
        | op::IMAGE_TEXEL_POINTER
        | op::IMAGE_GATHER
        | op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_DREF_GATHER
        | op::ATOMIC_LOAD
        | op::ATOMIC_I_INCREMENT
        | op::ATOMIC_I_DECREMENT
        | op::FMA_KHR
        | op::S_DOT_ACC_SAT
        | op::U_DOT_ACC_SAT
        | op::SU_DOT_ACC_SAT
        | op::BIT_FIELD_U_EXTRACT
        | op::BIT_FIELD_S_EXTRACT
        | op::GROUP_NON_UNIFORM_BROADCAST
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | op::GROUP_NON_UNIFORM_SHUFFLE
        | op::GROUP_NON_UNIFORM_SHUFFLE_XOR
        | op::GROUP_NON_UNIFORM_SHUFFLE_UP
        | op::GROUP_NON_UNIFORM_SHUFFLE_DOWN
        | op::GROUP_NON_UNIFORM_QUAD_BROADCAST
        | op::GROUP_NON_UNIFORM_QUAD_SWAP
        | op::GROUP_NON_UNIFORM_I_ADD
        | op::GROUP_NON_UNIFORM_F_ADD
        | op::GROUP_NON_UNIFORM_I_MUL
        | op::GROUP_NON_UNIFORM_F_MUL
        | op::GROUP_NON_UNIFORM_S_MIN
        | op::GROUP_NON_UNIFORM_U_MIN
        | op::GROUP_NON_UNIFORM_F_MIN
        | op::GROUP_NON_UNIFORM_S_MAX
        | op::GROUP_NON_UNIFORM_U_MAX
        | op::GROUP_NON_UNIFORM_F_MAX
        | op::GROUP_NON_UNIFORM_BITWISE_AND
        | op::GROUP_NON_UNIFORM_BITWISE_OR
        | op::GROUP_NON_UNIFORM_BITWISE_XOR => 5,
        op::BIT_FIELD_INSERT
        | op::ATOMIC_EXCHANGE
        | op::ATOMIC_I_ADD
        | op::ATOMIC_I_SUB
        | op::ATOMIC_S_MIN
        | op::ATOMIC_U_MIN
        | op::ATOMIC_S_MAX
        | op::ATOMIC_U_MAX
        | op::ATOMIC_AND
        | op::ATOMIC_OR
        | op::ATOMIC_XOR => 6,
        op::ATOMIC_COMPARE_EXCHANGE => 8,
        _ => 0,
    }
}
