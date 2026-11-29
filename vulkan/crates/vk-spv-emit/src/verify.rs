//! Fast in-process structural SPIR-V §2.4 binary verifier.

use rustc_hash::FxHashSet;

use crate::constants::{SPIRV_MAGIC, SPIRV_VERSION_1_5, SPIRV_VERSION_1_6, op};
use crate::encode::EmitError;

/// Returns the word index of the result ID defined by `opcode`, if any.
fn result_id_index(opcode: u16) -> Option<usize> {
    match opcode {
        // Opcodes with ResultId at operand word 1 (no ResultType)
        op::EXT_INST_IMPORT
        | op::TYPE_VOID
        | op::TYPE_BOOL
        | op::TYPE_INT
        | op::TYPE_FLOAT
        | op::TYPE_VECTOR
        | op::TYPE_IMAGE
        | op::TYPE_SAMPLER
        | op::TYPE_SAMPLED_IMAGE
        | op::TYPE_ARRAY
        | op::TYPE_RUNTIME_ARRAY
        | op::TYPE_STRUCT
        | op::TYPE_POINTER
        | op::TYPE_FUNCTION
        | op::LABEL => Some(1),
        // Opcodes with ResultType at word 1 and ResultId at word 2
        op::UNDEF
        | op::CONSTANT_TRUE
        | op::CONSTANT_FALSE
        | op::CONSTANT
        | op::CONSTANT_COMPOSITE
        | op::CONSTANT_NULL
        | op::SPEC_CONSTANT_TRUE
        | op::SPEC_CONSTANT_FALSE
        | op::SPEC_CONSTANT
        | op::FUNCTION
        | op::FUNCTION_PARAMETER
        | op::FUNCTION_CALL
        | op::VARIABLE
        | op::IMAGE_TEXEL_POINTER
        | op::LOAD
        | op::ACCESS_CHAIN
        | op::PTR_ACCESS_CHAIN
        | op::VECTOR_EXTRACT_DYNAMIC
        | op::VECTOR_INSERT_DYNAMIC
        | op::VECTOR_SHUFFLE
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_EXTRACT
        | op::COMPOSITE_INSERT
        | op::SAMPLED_IMAGE
        | op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_FETCH
        | op::IMAGE_GATHER
        | op::IMAGE_DREF_GATHER
        | op::IMAGE_READ
        | op::IMAGE_QUERY_SIZE_LOD
        | op::IMAGE_QUERY_SIZE
        | op::IMAGE_QUERY_LOD
        | op::IMAGE_QUERY_LEVELS
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::CONVERT_PTR_TO_U
        | op::CONVERT_U_TO_PTR
        | op::BITCAST
        | op::S_NEGATE
        | op::F_NEGATE
        | op::I_ADD
        | op::F_ADD
        | op::I_SUB
        | op::F_SUB
        | op::I_MUL
        | op::F_MUL
        | op::U_DIV
        | op::S_DIV
        | op::F_DIV
        | op::U_MOD
        | op::S_REM
        | op::S_MOD
        | op::F_REM
        | op::I_ADD_CARRY
        | op::I_SUB_BORROW
        | op::IS_NAN
        | op::IS_INF
        | op::LOGICAL_EQUAL
        | op::LOGICAL_NOT_EQUAL
        | op::LOGICAL_OR
        | op::LOGICAL_AND
        | op::LOGICAL_NOT
        | op::SELECT
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_GREATER_THAN
        | op::S_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::S_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::S_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::S_LESS_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_UNORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN
        | op::F_UNORD_LESS_THAN
        | op::F_ORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN
        | op::F_ORD_LESS_THAN_EQUAL
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BITWISE_AND
        | op::NOT
        | op::BIT_FIELD_INSERT
        | op::BIT_FIELD_S_EXTRACT
        | op::BIT_FIELD_U_EXTRACT
        | op::BIT_REVERSE
        | op::BIT_COUNT
        | op::ATOMIC_LOAD
        | op::ATOMIC_EXCHANGE
        | op::ATOMIC_COMPARE_EXCHANGE
        | op::ATOMIC_I_ADD
        | op::ATOMIC_I_SUB
        | op::ATOMIC_S_MIN
        | op::ATOMIC_U_MIN
        | op::ATOMIC_S_MAX
        | op::ATOMIC_U_MAX
        | op::ATOMIC_AND
        | op::ATOMIC_OR
        | op::ATOMIC_XOR
        | op::PHI
        | op::EXT_INST
        | op::GROUP_NON_UNIFORM_ELECT
        | op::GROUP_NON_UNIFORM_ALL
        | op::GROUP_NON_UNIFORM_ANY
        | op::GROUP_NON_UNIFORM_BROADCAST
        | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
        | op::GROUP_NON_UNIFORM_BALLOT
        | op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | op::GROUP_NON_UNIFORM_SHUFFLE
        | op::GROUP_NON_UNIFORM_I_ADD
        | op::GROUP_NON_UNIFORM_F_ADD
        | op::GROUP_NON_UNIFORM_QUAD_BROADCAST
        | op::GROUP_NON_UNIFORM_QUAD_SWAP
        | op::FMA_KHR
        | op::S_DOT
        | op::U_DOT
        | op::READ_CLOCK_KHR
        | op::IS_HELPER_INVOCATION_EXT => Some(2),
        _ => None,
    }
}

/// Returns `true` for module-scope opcodes forbidden inside an `OpFunction..OpFunctionEnd` body.
const fn is_module_only_opcode(opcode: u16) -> bool {
    matches!(
        opcode,
        op::CAPABILITY
            | op::EXTENSION
            | op::EXT_INST_IMPORT
            | op::MEMORY_MODEL
            | op::ENTRY_POINT
            | op::EXECUTION_MODE
            | op::NAME
            | op::MEMBER_NAME
            | op::DECORATE
            | op::MEMBER_DECORATE
            | op::TYPE_VOID
            | op::TYPE_BOOL
            | op::TYPE_INT
            | op::TYPE_FLOAT
            | op::TYPE_VECTOR
            | op::TYPE_IMAGE
            | op::TYPE_SAMPLER
            | op::TYPE_SAMPLED_IMAGE
            | op::TYPE_ARRAY
            | op::TYPE_RUNTIME_ARRAY
            | op::TYPE_STRUCT
            | op::TYPE_POINTER
            | op::TYPE_FUNCTION
            | op::CONSTANT_TRUE
            | op::CONSTANT_FALSE
            | op::CONSTANT
            | op::CONSTANT_COMPOSITE
            | op::CONSTANT_NULL
            | op::SPEC_CONSTANT_TRUE
            | op::SPEC_CONSTANT_FALSE
            | op::SPEC_CONSTANT
    )
}

/// Fast in-process structural binary SPIR-V §2.4 verifier.
///
/// Checks header magic/version/bound, instruction framing, §2.4 section monotonicity,
/// zero duplicate `OpCapability` or `OpExtension`, and unique `1..bound` result IDs.
pub fn verify_spirv_words(words: &[u32]) -> Result<(), EmitError> {
    if words.len() < 5 {
        return Err(EmitError::BinaryVerify(
            "SPIR-V binary shorter than 5-word header".to_string(),
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(EmitError::BinaryVerify(format!(
            "bad SPIR-V magic 0x{:08x}",
            words[0]
        )));
    }
    if words[1] != SPIRV_VERSION_1_5 && words[1] != SPIRV_VERSION_1_6 {
        return Err(EmitError::BinaryVerify(format!(
            "unexpected SPIR-V version 0x{:08x}",
            words[1]
        )));
    }
    let bound = words[3];
    if bound <= 1 {
        return Err(EmitError::BinaryVerify(format!(
            "invalid SPIR-V ID bound {}",
            bound
        )));
    }
    if words[4] != 0 {
        return Err(EmitError::BinaryVerify(format!(
            "non-zero SPIR-V schema word {}",
            words[4]
        )));
    }

    let mut pos = 5usize;
    let mut section = 0u8;
    let mut in_function = false;
    let mut seen_caps = FxHashSet::default();
    let mut seen_exts: FxHashSet<Vec<u32>> = FxHashSet::default();
    let mut defined_ids = FxHashSet::default();
    let mut seen_memory_model = false;
    let mut seen_entry_point = false;

    while pos < words.len() {
        let header = words[pos];
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if word_count == 0 || pos + word_count > words.len() {
            return Err(EmitError::BinaryVerify(format!(
                "invalid instruction word_count {} at word offset {}",
                word_count, pos
            )));
        }
        let inst = &words[pos..pos + word_count];

        if let Some(res_idx) = result_id_index(opcode) {
            if res_idx >= word_count {
                return Err(EmitError::BinaryVerify(format!(
                    "truncated instruction opcode {} at word {}",
                    opcode, pos
                )));
            }
            let rid = inst[res_idx];
            if rid == 0 || rid >= bound {
                return Err(EmitError::BinaryVerify(format!(
                    "result ID {} out of bounds (1..{}) at word {}",
                    rid, bound, pos
                )));
            }
            if !defined_ids.insert(rid) {
                return Err(EmitError::BinaryVerify(format!(
                    "duplicate definition of result ID {} at word {}",
                    rid, pos
                )));
            }
        }

        let inst_section = if in_function {
            if opcode == op::FUNCTION {
                return Err(EmitError::BinaryVerify(format!(
                    "nested OpFunction inside active function at word {}",
                    pos
                )));
            }
            if is_module_only_opcode(opcode) {
                return Err(EmitError::BinaryVerify(format!(
                    "module-scope opcode {} inside function body at word {}",
                    opcode, pos
                )));
            }
            if opcode == op::FUNCTION_END {
                in_function = false;
            }
            10
        } else {
            match opcode {
                op::CAPABILITY => {
                    if word_count < 2 {
                        return Err(EmitError::BinaryVerify("truncated OpCapability".to_string()));
                    }
                    if !seen_caps.insert(inst[1]) {
                        return Err(EmitError::BinaryVerify(format!(
                            "duplicate OpCapability {}",
                            inst[1]
                        )));
                    }
                    1
                }
                op::EXTENSION => {
                    if !seen_exts.insert(inst[1..].to_vec()) {
                        return Err(EmitError::BinaryVerify("duplicate OpExtension".to_string()));
                    }
                    2
                }
                op::EXT_INST_IMPORT => 3,
                op::MEMORY_MODEL => {
                    if seen_memory_model {
                        return Err(EmitError::BinaryVerify(
                            "duplicate OpMemoryModel instruction".to_string(),
                        ));
                    }
                    seen_memory_model = true;
                    4
                }
                op::ENTRY_POINT => {
                    seen_entry_point = true;
                    5
                }
                op::EXECUTION_MODE => 6,
                op::NAME | op::MEMBER_NAME => 7,
                op::DECORATE | op::MEMBER_DECORATE => 8,
                op::TYPE_VOID
                | op::TYPE_BOOL
                | op::TYPE_INT
                | op::TYPE_FLOAT
                | op::TYPE_VECTOR
                | op::TYPE_IMAGE
                | op::TYPE_SAMPLER
                | op::TYPE_SAMPLED_IMAGE
                | op::TYPE_ARRAY
                | op::TYPE_RUNTIME_ARRAY
                | op::TYPE_STRUCT
                | op::TYPE_POINTER
                | op::TYPE_FUNCTION
                | op::CONSTANT_TRUE
                | op::CONSTANT_FALSE
                | op::CONSTANT
                | op::CONSTANT_COMPOSITE
                | op::CONSTANT_NULL
                | op::SPEC_CONSTANT_TRUE
                | op::SPEC_CONSTANT_FALSE
                | op::SPEC_CONSTANT
                | op::UNDEF
                | op::VARIABLE => 9,
                op::FUNCTION => {
                    in_function = true;
                    10
                }
                _ => {
                    return Err(EmitError::BinaryVerify(format!(
                        "function-body opcode {} outside OpFunction at word {}",
                        opcode, pos
                    )));
                }
            }
        };

        if inst_section < section {
            return Err(EmitError::BinaryVerify(format!(
                "SPIR-V §2.4 section order violation: opcode {} (section {}) after section {} at word {}",
                opcode, inst_section, section, pos
            )));
        }
        section = inst_section;
        pos += word_count;
    }

    if in_function {
        return Err(EmitError::BinaryVerify(
            "unterminated OpFunction (missing OpFunctionEnd)".to_string(),
        ));
    }
    if !seen_memory_model {
        return Err(EmitError::BinaryVerify(
            "missing OpMemoryModel instruction".to_string(),
        ));
    }
    if !seen_entry_point {
        return Err(EmitError::BinaryVerify(
            "missing OpEntryPoint instruction".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{cap, emit_inst};

    #[test]
    fn catches_bad_magic_and_duplicate_capability() {
        let mut words = vec![0xDEAD_BEEF, SPIRV_VERSION_1_5, 0, 2, 0];
        assert!(matches!(
            verify_spirv_words(&words),
            Err(EmitError::BinaryVerify(_))
        ));

        words[0] = SPIRV_MAGIC;
        emit_inst(&mut words, op::CAPABILITY, &[cap::SHADER]);
        emit_inst(&mut words, op::CAPABILITY, &[cap::SHADER]);
        assert!(matches!(
            verify_spirv_words(&words),
            Err(EmitError::BinaryVerify(msg)) if msg.contains("duplicate OpCapability")
        ));
    }

    #[test]
    fn catches_section_order_and_bound_violations() {
        let mut words = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 3, 0];
        emit_inst(&mut words, op::MEMORY_MODEL, &[0, 1]);
        // Out-of-order OpCapability after OpMemoryModel!
        emit_inst(&mut words, op::CAPABILITY, &[cap::SHADER]);
        assert!(matches!(
            verify_spirv_words(&words),
            Err(EmitError::BinaryVerify(msg)) if msg.contains("section order")
        ));

        let mut words2 = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 2, 0];
        emit_inst(&mut words2, op::CAPABILITY, &[cap::SHADER]);
        emit_inst(&mut words2, op::MEMORY_MODEL, &[0, 1]);
        // Result ID 5 exceeds bound 2!
        emit_inst(&mut words2, op::TYPE_VOID, &[5]);
        assert!(matches!(
            verify_spirv_words(&words2),
            Err(EmitError::BinaryVerify(msg)) if msg.contains("out of bounds")
        ));
    }

    #[test]
    fn catches_duplicate_memory_model_body_outside_fn_and_nested_fn() {
        // Duplicate OpMemoryModel
        let mut w1 = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 4, 0];
        emit_inst(&mut w1, op::CAPABILITY, &[cap::SHADER]);
        emit_inst(&mut w1, op::MEMORY_MODEL, &[0, 1]);
        emit_inst(&mut w1, op::MEMORY_MODEL, &[0, 1]);
        assert!(matches!(
            verify_spirv_words(&w1),
            Err(EmitError::BinaryVerify(msg)) if msg.contains("duplicate OpMemoryModel")
        ));

        // Body opcode OpReturn outside OpFunction
        let mut w2 = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 4, 0];
        emit_inst(&mut w2, op::CAPABILITY, &[cap::SHADER]);
        emit_inst(&mut w2, op::MEMORY_MODEL, &[0, 1]);
        emit_inst(&mut w2, op::RETURN, &[]);
        assert!(matches!(
            verify_spirv_words(&w2),
            Err(EmitError::BinaryVerify(msg)) if msg.contains("outside OpFunction")
        ));

        // Nested OpFunction inside active OpFunction
        let mut w3 = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 0];
        emit_inst(&mut w3, op::CAPABILITY, &[cap::SHADER]);
        emit_inst(&mut w3, op::MEMORY_MODEL, &[0, 1]);
        emit_inst(&mut w3, op::TYPE_VOID, &[1]);
        emit_inst(&mut w3, op::TYPE_FUNCTION, &[2, 1]);
        emit_inst(&mut w3, op::FUNCTION, &[1, 3, 0, 2]);
        emit_inst(&mut w3, op::FUNCTION, &[1, 4, 0, 2]);
        assert!(matches!(
            verify_spirv_words(&w3),
            Err(EmitError::BinaryVerify(msg)) if msg.contains("nested OpFunction")
        ));
    }
}
