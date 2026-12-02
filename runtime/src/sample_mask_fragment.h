#pragma once

// Console OMSetSampleMaskX (newer Xbox command list slot 142, 0x470):
//
// The title fades between levels of detail by drawing two passes with complementary 2x2 quad
// sample masks (PA_SC_AA_MASK_X0Y0_X1Y0 / _X0Y1_X1Y1: 16 sample bits per pixel in the 2x2 quad).
// Vulkan's VkPipelineMultisampleStateCreateInfo::pSampleMask is per-sample and uniform across
// every pixel of a quad, so per-quad pixel masking is emulated by a masked twin fragment shader:
//   - strips EarlyFragmentTests so discarded fragments do not write depth or stencil;
//   - reads the 4-bit quad pixel mask from a dedicated push-constant dword at offset 144 (right
//     after the 144-byte ShaderUserData block);
//   - at entry of the fragment shader (after Function-storage OpVariables), computes
//     bit = (uint(FragCoord.x) & 1u) | ((uint(FragCoord.y) & 1u) << 1u) and discards with OpKill
//     when ((pixel_mask >> bit) & 1u) == 0u.
//
// Plain draws (quad_pixels(mask) == 0xF) use the unpatched pipeline and 144-byte push layout with
// zero compile or runtime overhead. Draws with no fragment shader (depth-only) are not masked.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace leonida {

inline constexpr std::uint32_t kPixelMaskPushOffset = 144u;
inline constexpr std::uint32_t kPixelMaskPushBytes = 148u;
inline constexpr std::uint8_t kFullPixelMask = 0x0Fu;

// Extracts the 4-bit 2x2 quad pixel mask (sample 0 of each pixel: X0Y0, X1Y0, X0Y1, X1Y1)
// from the Xbox 64-bit PA_SC_AA_MASK_X0Y0_X1Y0 / _X0Y1_X1Y1 sample mask.
// 0xF means all 4 pixels in every 2x2 quad are kept (plain unmasked draw).
inline constexpr std::uint8_t quad_pixels(std::uint64_t mask) noexcept {
    return static_cast<std::uint8_t>(
        ((mask >> 0) & 1u) |
        (((mask >> 16) & 1u) << 1) |
        (((mask >> 32) & 1u) << 2) |
        (((mask >> 48) & 1u) << 3));
}

namespace spirv_sample_mask {

enum : std::uint32_t {
    op_undef = 1,
    op_line = 8,
    op_entry_point = 15,
    op_execution_mode = 16,
    op_type_void = 19,
    op_type_bool = 20,
    op_type_int = 21,
    op_type_float = 22,
    op_type_vector = 23,
    op_type_struct = 30,
    op_type_pointer = 32,
    op_constant = 43,
    op_function = 54,
    op_function_parameter = 55,
    op_function_end = 56,
    op_variable = 59,
    op_load = 61,
    op_access_chain = 65,
    op_decorate = 71,
    op_member_decorate = 72,
    op_composite_extract = 81,
    op_convert_f_to_u = 109,
    op_i_equal = 170,
    op_shift_right_logical = 194,
    op_shift_left_logical = 196,
    op_bitwise_or = 197,
    op_bitwise_and = 199,
    op_phi = 245,
    op_selection_merge = 247,
    op_label = 248,
    op_branch_conditional = 250,
    op_kill = 252,
    op_no_line = 317,
    op_execution_mode_id = 331,
};

enum : std::uint32_t {
    model_fragment = 4,
    mode_early_fragment_tests = 9,
    mode_post_depth_coverage = 4446,
    storage_input = 1,
    storage_function = 7,
    storage_push_constant = 9,
    decoration_block = 2,
    decoration_builtin = 11,
    decoration_offset = 35,
    builtin_frag_coord = 15,
};

using Inst = std::vector<std::uint32_t>;

inline std::uint32_t opcode(const Inst& i) noexcept { return i[0] & 0xffffu; }

inline Inst make(std::uint32_t op, std::initializer_list<std::uint32_t> operands) {
    Inst i;
    i.reserve(operands.size() + 1);
    i.push_back((static_cast<std::uint32_t>(operands.size() + 1) << 16) | op);
    i.insert(i.end(), operands.begin(), operands.end());
    return i;
}

inline void fix_length(Inst& i) noexcept {
    i[0] = (static_cast<std::uint32_t>(i.size()) << 16) | opcode(i);
}

inline std::size_t string_words(const Inst& i, std::size_t at) noexcept {
    std::size_t w = at;
    while (w < i.size()) {
        const std::uint32_t word = i[w++];
        if ((word & 0xff000000u) == 0 || (word & 0x00ff0000u) == 0 ||
            (word & 0x0000ff00u) == 0 || (word & 0x000000ffu) == 0)
            break;
    }
    return w - at;
}

// SPIR-V §2.4 sections 1..8 (capabilities, extensions, imports, memory model, entry points,
// execution modes, debug strings/names, annotations). Everything after these — including
// OpLine/OpNoLine, core or extension OpType*, OpConstant*, OpVariable, OpUndef, or OpFunction —
// begins section 9 (types/constants/globals) or section 10 (functions).
inline bool is_pre_global_section(std::uint32_t op) noexcept {
    return op == 17 /* OpCapability */ || op == 10 /* OpExtension */ || op == 11 /* OpExtInstImport */ ||
           op == 14 /* OpMemoryModel */ || op == op_entry_point || op == op_execution_mode ||
           op == op_execution_mode_id ||
           op == 2 /* OpSourceContinued */ || op == 3 /* OpSource */ || op == 4 /* OpSourceExtension */ ||
           op == 5 /* OpName */ || op == 6 /* OpMemberName */ || op == 7 /* OpString */ ||
           op == 330 /* OpModuleProcessed */ ||
           op == op_decorate || op == op_member_decorate || op == 73 /* OpDecorationGroup */ ||
           op == 74 /* OpGroupDecorate */ || op == 75 /* OpGroupMemberDecorate */ ||
           op == 332 /* OpDecorateId */ || op == 5632 /* OpDecorateString */ ||
           op == 5633 /* OpMemberDecorateString */;
}

inline bool is_terminator(std::uint32_t op) noexcept {
    return op == 249 /* OpBranch */ || op == op_branch_conditional || op == 251 /* OpSwitch */ ||
           op == op_kill || op == 253 /* OpReturn */ || op == 254 /* OpReturnValue */ ||
           op == 255 /* OpUnreachable */ || op == 4416 /* OpTerminateInvocation */;
}

}  // namespace spirv_sample_mask

// Patches a fragment SPIR-V module to discard fragments whose 2x2 quad bit in the push-constant
// uint32 at `push_offset` (default 144) is 0. Returns the patched SPIR-V words, or an empty vector
// with `why` set on error.
inline std::vector<std::uint32_t> sample_mask_patch_fragment(const std::vector<std::uint32_t>& words,
                                                             std::string& why,
                                                             std::uint32_t push_offset = kPixelMaskPushOffset) {
    using namespace spirv_sample_mask;
    why.clear();
    if (push_offset % 4u != 0u) {
        why = "push-constant offset must be 4-byte aligned";
        return {};
    }
    if (words.size() < 5 || words[0] != 0x07230203u) {
        why = "not a SPIR-V module";
        return {};
    }
    std::vector<std::uint32_t> header(words.begin(), words.begin() + 5);
    const std::uint32_t version = header[1];
    std::uint32_t next_id = header[3];
    if (next_id == 0) {
        why = "invalid SPIR-V id bound";
        return {};
    }
    const auto fresh = [&]() -> std::uint32_t { return next_id++; };

    std::vector<Inst> insts;
    for (std::size_t w = 5; w < words.size();) {
        const std::uint32_t count = words[w] >> 16;
        if (count == 0 || w + count > words.size()) {
            why = "truncated SPIR-V instruction";
            return {};
        }
        insts.emplace_back(words.begin() + static_cast<std::ptrdiff_t>(w),
                           words.begin() + static_cast<std::ptrdiff_t>(w + count));
        w += count;
    }

    // Locate the unique fragment entry point and validate execution modes.
    std::uint32_t entry = 0;
    std::size_t first_func_idx = insts.size();
    for (std::size_t idx = 0; idx < insts.size(); ++idx) {
        const Inst& i = insts[idx];
        const std::uint32_t op = opcode(i);
        if (op == op_function) {
            first_func_idx = idx;
            break;
        }
        if (op == op_entry_point && i.size() > 2 && i[1] == model_fragment) {
            if (entry) {
                why = "more than one fragment entry point";
                return {};
            }
            entry = i[2];
        }
    }
    if (!entry) {
        why = "no fragment entry point";
        return {};
    }
    for (std::size_t idx = 0; idx < first_func_idx; ++idx) {
        const Inst& i = insts[idx];
        const std::uint32_t op = opcode(i);
        if ((op == op_execution_mode || op == op_execution_mode_id) && i.size() >= 3 && i[1] == entry &&
            i[2] == mode_post_depth_coverage) {
            why = "PostDepthCoverage requires EarlyFragmentTests";
            return {};
        }
    }

    // Index global types, constants, decorations, pointers, and variables.
    std::uint32_t t_bool = 0, t_uint = 0, t_float = 0, t_v4float = 0;
    std::size_t t_uint_idx = insts.size();
    std::uint32_t ptr_in_v4float = 0, ptr_pc_uint = 0;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> ptr_types;  // id -> (storage, pointee)
    std::unordered_map<std::uint32_t, std::size_t> type_inst_idx;                          // any OpType* id -> idx
    std::unordered_map<std::uint32_t, std::size_t> struct_inst_idx;                        // struct_id -> insts idx
    std::unordered_map<std::uint32_t, std::uint32_t> uint_constants;                       // value -> const_id
    std::unordered_map<std::uint32_t, std::uint64_t> int_const_values;                     // const_id -> u64 value
    std::unordered_map<std::uint32_t, std::uint32_t> array_strides;                        // arr_type -> stride
    std::unordered_set<std::uint32_t> frag_coord_decorated;
    // struct_id -> (member -> offset / matrix_stride)
    std::unordered_map<std::uint32_t, std::unordered_map<std::uint32_t, std::uint32_t>> member_offsets;
    std::unordered_map<std::uint32_t, std::unordered_map<std::uint32_t, std::uint32_t>> member_matrix_strides;
    std::uint32_t existing_frag_coord = 0;
    std::uint32_t pc_var = 0;
    std::size_t pc_var_idx = insts.size();
    std::uint32_t pc_ptr_type = 0;

    for (std::size_t idx = 0; idx < first_func_idx; ++idx) {
        const Inst& i = insts[idx];
        const std::uint32_t op = opcode(i);
        if (op == op_decorate && i.size() == 4 && i[2] == decoration_builtin && i[3] == builtin_frag_coord) {
            frag_coord_decorated.insert(i[1]);
        } else if (op == op_decorate && i.size() == 4 && i[2] == 6u /* ArrayStride */) {
            array_strides[i[1]] = i[3];
        } else if (op == op_member_decorate && i.size() == 5 && i[3] == decoration_builtin &&
                   i[4] == builtin_frag_coord) {
            why = "BuiltIn FragCoord is a struct member (Input block)";
            return {};
        } else if (op == op_member_decorate && i.size() == 5 && i[3] == decoration_offset) {
            member_offsets[i[1]][i[2]] = i[4];
        } else if (op == op_member_decorate && i.size() == 5 && i[3] == 7u /* MatrixStride */) {
            member_matrix_strides[i[1]][i[2]] = i[4];
        } else if (op >= op_type_void && op <= 39) {
            if (i.size() >= 2) type_inst_idx[i[1]] = idx;
            if (op == op_type_bool && i.size() == 2) {
                t_bool = i[1];
            } else if (op == op_type_int && i.size() == 4 && i[2] == 32 && i[3] == 0) {
                t_uint = i[1];
                t_uint_idx = idx;
            } else if (op == op_type_float && i.size() == 3 && i[2] == 32) {
                t_float = i[1];
            } else if (op == op_type_struct && i.size() >= 2) {
                struct_inst_idx[i[1]] = idx;
            } else if (op == op_type_pointer && i.size() == 4) {
                ptr_types[i[1]] = {i[2], i[3]};
            }
        }
    }
    for (std::size_t idx = 0; idx < first_func_idx; ++idx) {
        const Inst& i = insts[idx];
        const std::uint32_t op = opcode(i);
        if (op == op_type_vector && i.size() == 4 && t_float && i[2] == t_float && i[3] == 4) {
            t_v4float = i[1];
        }
    }
    for (const auto& [pid, info] : ptr_types) {
        if (t_v4float && info.first == storage_input && info.second == t_v4float) ptr_in_v4float = pid;
        if (t_uint && info.first == storage_push_constant && info.second == t_uint) ptr_pc_uint = pid;
    }
    for (std::size_t idx = 0; idx < first_func_idx; ++idx) {
        const Inst& i = insts[idx];
        const std::uint32_t op = opcode(i);
        if (op == op_constant && i.size() >= 4) {
            if (t_uint && i[1] == t_uint && i.size() == 4) uint_constants.emplace(i[3], i[2]);
            if (const auto tit = type_inst_idx.find(i[1]); tit != type_inst_idx.end()) {
                const Inst& ti = insts[tit->second];
                if (opcode(ti) == op_type_int && ti.size() == 4) {
                    if (ti[2] <= 32 && i.size() == 4)
                        int_const_values[i[2]] = i[3];
                    else if (ti[2] == 64 && i.size() == 5)
                        int_const_values[i[2]] = (std::uint64_t(i[4]) << 32) | i[3];
                }
            }
        } else if (op == op_variable && i.size() >= 4) {
            const std::uint32_t var_ptr = i[1];
            const std::uint32_t var_id = i[2];
            const std::uint32_t storage = i[3];
            if (storage == storage_input && frag_coord_decorated.count(var_id)) {
                const auto it = ptr_types.find(var_ptr);
                if (it != ptr_types.end() && it->second.first == storage_input && it->second.second == t_v4float) {
                    existing_frag_coord = var_id;
                }
            } else if (storage == storage_push_constant) {
                if (pc_var) {
                    why = "multiple PushConstant variables in fragment shader";
                    return {};
                }
                pc_var = var_id;
                pc_var_idx = idx;
                pc_ptr_type = var_ptr;
            }
        }
    }

    // Collect newly synthesized declarations.
    // `early_types` are scalar types with no operand dependencies, emitted at the start of the
    // types section so any existing OpTypeStruct we extend can legally reference `t_uint`.
    std::vector<Inst> new_decorations;
    std::vector<Inst> early_types;
    std::vector<Inst> late_globals;
    std::size_t skip_moved_uint_idx = insts.size();

    if (!t_bool) {
        t_bool = fresh();
        early_types.push_back(make(op_type_bool, {t_bool}));
    }
    if (!t_uint) {
        t_uint = fresh();
        early_types.push_back(make(op_type_int, {t_uint, 32, 0}));
    }
    if (!t_float) {
        t_float = fresh();
        early_types.push_back(make(op_type_float, {t_float, 32}));
    }
    if (!t_v4float) {
        t_v4float = fresh();
        late_globals.push_back(make(op_type_vector, {t_v4float, t_float, 4}));
    }
    if (!ptr_pc_uint) {
        ptr_pc_uint = fresh();
        late_globals.push_back(make(op_type_pointer, {ptr_pc_uint, storage_push_constant, t_uint}));
    }

    const auto get_u32_const = [&](std::uint32_t value) -> std::uint32_t {
        if (const auto it = uint_constants.find(value); it != uint_constants.end()) return it->second;
        const std::uint32_t id = fresh();
        late_globals.push_back(make(op_constant, {t_uint, id, value}));
        uint_constants.emplace(value, id);
        return id;
    };

    // FragCoord variable: reuse existing or synthesize a new Input BuiltIn FragCoord variable.
    std::uint32_t frag_coord = existing_frag_coord;
    if (!frag_coord) {
        if (!ptr_in_v4float) {
            ptr_in_v4float = fresh();
            late_globals.push_back(make(op_type_pointer, {ptr_in_v4float, storage_input, t_v4float}));
        }
        frag_coord = fresh();
        late_globals.push_back(make(op_variable, {ptr_in_v4float, frag_coord, storage_input}));
        new_decorations.push_back(make(op_decorate, {frag_coord, decoration_builtin, builtin_frag_coord}));
    }

    // PushConstant variable and pixel_mask member at `push_offset`.
    std::uint32_t pc_member_index = 0;
    if (pc_var) {
        const auto ptr_it = ptr_types.find(pc_ptr_type);
        if (ptr_it == ptr_types.end() || ptr_it->second.first != storage_push_constant) {
            why = "invalid PushConstant pointer type";
            return {};
        }
        const std::uint32_t pc_struct = ptr_it->second.second;
        const auto struct_it = struct_inst_idx.find(pc_struct);
        if (struct_it == struct_inst_idx.end()) {
            why = "PushConstant variable does not point to an OpTypeStruct";
            return {};
        }
        const std::size_t s_idx = struct_it->second;
        Inst& s_inst = insts[s_idx];
        const std::uint32_t member_count = static_cast<std::uint32_t>(s_inst.size() - 2);

        // Compute conservative byte size of a SPIR-V type (0 if unknown/variable).
        auto type_byte_size = [&](auto& self, std::uint32_t tid, std::uint32_t mat_stride, int depth) -> std::uint64_t {
            if (depth > 8) return 0;
            const auto tit = type_inst_idx.find(tid);
            if (tit == type_inst_idx.end()) return 0;
            const Inst& ti = insts[tit->second];
            const std::uint32_t top = opcode(ti);
            if ((top == op_type_int && ti.size() == 4) || (top == op_type_float && ti.size() == 3)) {
                return ti[2] >= 8 ? std::uint64_t(ti[2] / 8u) : 0;
            }
            if (top == op_type_vector && ti.size() == 4) {
                const std::uint64_t elem = self(self, ti[2], 0, depth + 1);
                return elem ? elem * ti[3] : 0;
            }
            if (top == 24u /* OpTypeMatrix */ && ti.size() == 4) {
                if (!mat_stride) return 0;
                return std::uint64_t(mat_stride) * ti[3];
            }
            if (top == 28u /* OpTypeArray */ && ti.size() == 4) {
                const auto sit = array_strides.find(tid);
                const auto lit = int_const_values.find(ti[3]);
                if (sit == array_strides.end() || lit == int_const_values.end() || sit->second == 0) return 0;
                return std::uint64_t(sit->second) * lit->second;
            }
            if (top == op_type_struct && ti.size() >= 2) {
                const auto oit = member_offsets.find(tid);
                if (oit == member_offsets.end()) return 0;
                std::uint64_t end = 0;
                const std::uint32_t mc = static_cast<std::uint32_t>(ti.size() - 2);
                for (std::uint32_t m = 0; m < mc; ++m) {
                    const auto mo = oit->second.find(m);
                    if (mo == oit->second.end()) return 0;
                    std::uint32_t ms = 0;
                    if (const auto msit = member_matrix_strides.find(tid); msit != member_matrix_strides.end()) {
                        if (const auto mm = msit->second.find(m); mm != msit->second.end()) ms = mm->second;
                    }
                    const std::uint64_t msz = self(self, ti[2 + m], ms, depth + 1);
                    if (!msz) return 0;
                    const std::uint64_t mend = std::uint64_t(mo->second) + msz;
                    if (mend > end) end = mend;
                }
                return end;
            }
            return 0;
        };

        // Check if a uint32 member already exists at push_offset, or if any existing member overlaps
        // [push_offset, push_offset + 4) — including members starting at off < push_offset whose size
        // extends past push_offset.
        bool found_member = false;
        const auto off_it = member_offsets.find(pc_struct);
        if (member_count > 0 && off_it == member_offsets.end()) {
            why = "PushConstant struct members lack Offset decorations";
            return {};
        }
        if (off_it != member_offsets.end()) {
            for (std::uint32_t m = 0; m < member_count; ++m) {
                const auto mo = off_it->second.find(m);
                if (mo == off_it->second.end()) {
                    why = "PushConstant struct member lacks Offset decoration";
                    return {};
                }
                const std::uint32_t off = mo->second;
                if (off == push_offset && s_inst[2 + m] == t_uint) {
                    pc_member_index = m;
                    found_member = true;
                    break;
                }
                if (off >= push_offset && off < push_offset + 4u) {
                    why = "push-constant offset overlaps an existing member";
                    return {};
                }
                if (off < push_offset) {
                    std::uint32_t ms = 0;
                    if (const auto msit = member_matrix_strides.find(pc_struct); msit != member_matrix_strides.end()) {
                        if (const auto mm = msit->second.find(m); mm != msit->second.end()) ms = mm->second;
                    }
                    const std::uint64_t sz = type_byte_size(type_byte_size, s_inst[2 + m], ms, 0);
                    if (sz == 0 || std::uint64_t(off) + sz > push_offset) {
                        why = "push-constant offset overlaps an existing member";
                        return {};
                    }
                }
            }
        }
        if (!found_member) {
            // Check whether pc_struct is referenced by any non-PushConstant type/pointer.
            bool shared_struct = false;
            for (const auto& [pid, info] : ptr_types) {
                if (info.second == pc_struct && info.first != storage_push_constant) {
                    shared_struct = true;
                    break;
                }
            }
            if (!shared_struct) {
                for (std::size_t idx = 0; idx < first_func_idx; ++idx) {
                    const Inst& i = insts[idx];
                    const std::uint32_t op = opcode(i);
                    if (op == op_type_pointer || idx == s_idx) continue;
                    if (op >= op_type_void && op <= 39) {
                        for (std::size_t k = 2; k < i.size(); ++k) {
                            if (i[k] == pc_struct) {
                                shared_struct = true;
                                break;
                            }
                        }
                    }
                    if (shared_struct) break;
                }
            }

            if (shared_struct) {
                // Reject if pc_var is loaded whole (cloning its struct type would mismatch OpLoad's ResultType).
                for (std::size_t idx = first_func_idx; idx < insts.size(); ++idx) {
                    const Inst& i = insts[idx];
                    if (opcode(i) == op_load && i.size() >= 4 && i[3] == pc_var) {
                        why = "shared PushConstant struct loaded as a whole value";
                        return {};
                    }
                }
                const std::uint32_t cloned_struct = fresh();
                Inst cloned = s_inst;
                cloned[1] = cloned_struct;
                cloned.push_back(t_uint);
                fix_length(cloned);
                pc_member_index = member_count;
                // Copy decorations of pc_struct onto cloned_struct.
                for (std::size_t idx = 0; idx < first_func_idx; ++idx) {
                    const Inst& i = insts[idx];
                    const std::uint32_t op = opcode(i);
                    if ((op == op_decorate || op == op_member_decorate) && i.size() >= 3 && i[1] == pc_struct) {
                        Inst copy = i;
                        copy[1] = cloned_struct;
                        new_decorations.push_back(std::move(copy));
                    }
                }
                new_decorations.push_back(
                    make(op_member_decorate, {cloned_struct, pc_member_index, decoration_offset, push_offset}));
                const std::uint32_t cloned_ptr = fresh();
                late_globals.push_back(std::move(cloned));
                late_globals.push_back(make(op_type_pointer, {cloned_ptr, storage_push_constant, cloned_struct}));
                // Move pc_var to late_globals (after cloned_ptr) so type precedes variable definition.
                Inst moved_var = insts[pc_var_idx];
                moved_var[1] = cloned_ptr;
                late_globals.push_back(std::move(moved_var));
                insts[pc_var_idx].clear();
            } else {
                // Extend existing PushConstant struct in place; ensure t_uint precedes s_idx.
                if (t_uint_idx < insts.size() && t_uint_idx > s_idx) {
                    early_types.push_back(insts[t_uint_idx]);
                    skip_moved_uint_idx = t_uint_idx;
                }
                pc_member_index = member_count;
                s_inst.push_back(t_uint);
                fix_length(s_inst);
                new_decorations.push_back(
                    make(op_member_decorate, {pc_struct, pc_member_index, decoration_offset, push_offset}));
            }
        }
    } else {
        const std::uint32_t pc_struct = fresh();
        const std::uint32_t ptr_pc_struct = fresh();
        pc_var = fresh();
        pc_member_index = 0;
        new_decorations.push_back(make(op_decorate, {pc_struct, decoration_block}));
        new_decorations.push_back(make(op_member_decorate, {pc_struct, 0u, decoration_offset, push_offset}));
        late_globals.push_back(make(op_type_struct, {pc_struct, t_uint}));
        late_globals.push_back(make(op_type_pointer, {ptr_pc_struct, storage_push_constant, pc_struct}));
        late_globals.push_back(make(op_variable, {ptr_pc_struct, pc_var, storage_push_constant}));
    }

    const std::uint32_t c_zero = get_u32_const(0u);
    const std::uint32_t c_one = get_u32_const(1u);
    const std::uint32_t c_member = get_u32_const(pc_member_index);

    // Find %entry function, its entry label, and the insertion point immediately after
    // Function-storage OpVariables in the entry block.
    std::size_t entry_func_idx = insts.size();
    std::size_t entry_func_end = insts.size();
    std::size_t entry_label_idx = insts.size();
    std::uint32_t entry_label_id = 0;
    std::size_t insert_after_idx = insts.size();
    for (std::size_t idx = first_func_idx; idx < insts.size(); ++idx) {
        if (insts[idx].empty()) continue;
        const std::uint32_t op = opcode(insts[idx]);
        if (op == op_function && insts[idx].size() >= 3 && insts[idx][2] == entry) {
            entry_func_idx = idx;
            for (std::size_t k = idx + 1; k < insts.size(); ++k) {
                if (insts[k].empty()) continue;
                const std::uint32_t kop = opcode(insts[k]);
                if (kop == op_function_end) {
                    entry_func_end = k;
                    break;
                }
                if (entry_label_idx == insts.size()) {
                    if (kop == op_label && insts[k].size() == 2) {
                        entry_label_idx = k;
                        entry_label_id = insts[k][1];
                        insert_after_idx = k;
                    }
                } else if (kop == op_label || is_terminator(kop)) {
                    // Stop scanning for entry-block OpVariables once the first block ends;
                    // continue searching for OpFunctionEnd.
                    for (std::size_t m = k; m < insts.size(); ++m) {
                        if (!insts[m].empty() && opcode(insts[m]) == op_function_end) {
                            entry_func_end = m;
                            break;
                        }
                    }
                    break;
                } else if (kop == op_variable) {
                    insert_after_idx = k;
                }
            }
            break;
        }
    }
    if (entry_func_idx == insts.size() || entry_label_idx == insts.size() || entry_func_end == insts.size()) {
        why = "fragment entry point body not found";
        return {};
    }

    // Build entry-block discard guard.
    const std::uint32_t pm_ptr = fresh();
    const std::uint32_t pm = fresh();
    const std::uint32_t fc = fresh();
    const std::uint32_t fc_x = fresh();
    const std::uint32_t fc_y = fresh();
    const std::uint32_t ux = fresh();
    const std::uint32_t uy = fresh();
    const std::uint32_t bx = fresh();
    const std::uint32_t by0 = fresh();
    const std::uint32_t by = fresh();
    const std::uint32_t bit_idx = fresh();
    const std::uint32_t shifted = fresh();
    const std::uint32_t kept = fresh();
    const std::uint32_t should_discard = fresh();
    const std::uint32_t discard_label = fresh();
    const std::uint32_t continue_label = fresh();

    std::vector<Inst> guard;
    guard.reserve(19);
    guard.push_back(make(op_access_chain, {ptr_pc_uint, pm_ptr, pc_var, c_member}));
    guard.push_back(make(op_load, {t_uint, pm, pm_ptr}));
    guard.push_back(make(op_load, {t_v4float, fc, frag_coord}));
    guard.push_back(make(op_composite_extract, {t_float, fc_x, fc, 0u}));
    guard.push_back(make(op_composite_extract, {t_float, fc_y, fc, 1u}));
    guard.push_back(make(op_convert_f_to_u, {t_uint, ux, fc_x}));
    guard.push_back(make(op_convert_f_to_u, {t_uint, uy, fc_y}));
    guard.push_back(make(op_bitwise_and, {t_uint, bx, ux, c_one}));
    guard.push_back(make(op_bitwise_and, {t_uint, by0, uy, c_one}));
    guard.push_back(make(op_shift_left_logical, {t_uint, by, by0, c_one}));
    guard.push_back(make(op_bitwise_or, {t_uint, bit_idx, bx, by}));
    guard.push_back(make(op_shift_right_logical, {t_uint, shifted, pm, bit_idx}));
    guard.push_back(make(op_bitwise_and, {t_uint, kept, shifted, c_one}));
    guard.push_back(make(op_i_equal, {t_bool, should_discard, kept, c_zero}));
    guard.push_back(make(op_selection_merge, {continue_label, 0u}));
    guard.push_back(make(op_branch_conditional, {should_discard, discard_label, continue_label}));
    guard.push_back(make(op_label, {discard_label}));
    guard.push_back(make(op_kill, {}));
    guard.push_back(make(op_label, {continue_label}));

    // Rewrite any OpPhi in %entry whose incoming block was %entry_label to %continue_label,
    // since the original entry block's body and terminator now live in %continue_label.
    for (std::size_t idx = entry_label_idx + 1; idx < entry_func_end; ++idx) {
        Inst& i = insts[idx];
        if (!i.empty() && opcode(i) == op_phi) {
            for (std::size_t w = 4; w < i.size(); w += 2) {
                if (i[w] == entry_label_id) i[w] = continue_label;
            }
        }
    }

    // Interface variables to ensure on OpEntryPoint Fragment:
    // - Input (FragCoord): required in all SPIR-V versions (1.0 - 1.6).
    // - PushConstant: required in SPIR-V 1.4+, forbidden in SPIR-V 1.0 - 1.3.
    std::vector<std::uint32_t> interface_ids{frag_coord};
    if (version >= 0x00010400u) interface_ids.push_back(pc_var);

    // Reassemble the module in valid SPIR-V section order.
    std::vector<Inst> out;
    out.reserve(insts.size() + new_decorations.size() + early_types.size() + late_globals.size() + guard.size());
    bool decorations_emitted = false;
    bool early_types_emitted = false;
    bool late_globals_emitted = false;

    for (std::size_t idx = 0; idx < insts.size(); ++idx) {
        if (idx == skip_moved_uint_idx || insts[idx].empty()) continue;
        Inst& i = insts[idx];
        const std::uint32_t op = opcode(i);

        // Strip EarlyFragmentTests on the fragment entry point.
        if ((op == op_execution_mode || op == op_execution_mode_id) && i.size() >= 3 && i[1] == entry &&
            i[2] == mode_early_fragment_tests) {
            continue;
        }

        // Add missing interface IDs to OpEntryPoint Fragment.
        if (op == op_entry_point && i.size() > 2 && i[1] == model_fragment && i[2] == entry) {
            const std::size_t iface_start = 3 + string_words(i, 3);
            for (const std::uint32_t id : interface_ids) {
                bool listed = false;
                for (std::size_t w = iface_start; w < i.size(); ++w) {
                    if (i[w] == id) {
                        listed = true;
                        break;
                    }
                }
                if (!listed) i.push_back(id);
            }
            fix_length(i);
        }

        if (!decorations_emitted && !is_pre_global_section(op)) {
            for (Inst& d : new_decorations) out.push_back(std::move(d));
            decorations_emitted = true;
        }
        if (!early_types_emitted && !is_pre_global_section(op)) {
            for (Inst& t : early_types) out.push_back(std::move(t));
            early_types_emitted = true;
        }
        if (!late_globals_emitted && op == op_function) {
            for (Inst& g : late_globals) out.push_back(std::move(g));
            late_globals_emitted = true;
        }

        out.push_back(std::move(i));
        if (idx == insert_after_idx) {
            for (Inst& g : guard) out.push_back(std::move(g));
        }
    }

    header[3] = next_id;
    std::vector<std::uint32_t> result = std::move(header);
    result.reserve(words.size() + 128);
    for (const Inst& i : out) result.insert(result.end(), i.begin(), i.end());
    return result;
}

}  // namespace leonida
