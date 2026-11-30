#pragma once

// Runtime VS/MS -> PS varying interface linking by FSSM signature row and DXBC semantic.
//
// The offline translator links `exp paramN` of a vertex or mesh shader to SPIR-V `Location N` and a pixel shader's
// `v_interp attrA` to `Location A` (docs/design.md, "Inputs and outputs" and "Pixel-shader interpolants"). On Xbox,
// the console links stages by signature row / DXBC semantic: a pixel shader may skip earlier rows or use a subset
// signature with different register numbers, so `ps_attr != producer_param`.
//
// At graphics PSO creation, once both producer (VS or MS) and PS are known, `link_stage_varyings`:
//   1. Parses the producer and PS FSSM stage tables (VS/MS output records at E+0xC8 / count E+0x188, PS input records
//      at E+0x24 / count E+0x124; keeping mesh vertex and per-primitive rows separate and resolving the 2020 mesh
//      compiler's zeroed usage==0 && row==0 entry via the unique unnamed OSG1 register).
//   2. Matches each PS input record to a producer `param`:
//        - Primary: DXBC `ISG1[ps.row]` semantic `(system ? ("sys", system, index) : (UPPER(name), index))` against
//          producer `OSG1` (and `PSG1` for mesh per-primitive outputs), checking `first_component(osg.mask) ==
//          first_component(isg.mask)` and reporting component-offset mismatches cleanly without corrupting SPIR-V.
//        - Fallback: direct FSSM `row` match for unresolved rows past `ISG1` (e.g. packed f16) or bare FSSM blobs.
//   3. Fast-paths with zero SPIR-V edits when every mapped `ps_attr == producer_param`.
//   4. Patches ONLY PS `Input` `OpDecorate %var_id Location <new_loc>` simultaneously by `%var_id` (so swaps like
//      `0 <-> 1` never clobber, VS/MS outputs and `rect_list_geometry` stay untouched, and both plain `vec4` and
//      `PerVertexKHR` `vec4[3]` inputs work identically). Any unmapped PS `Input` whose original `Location` is claimed
//      by a remapped attr is relocated descending from `top_location` while leaving `--bary-fallback` `%bary` (`vec3`)
//      pinned and enforcing strict injectivity.
//
// Pure C++20 stdlib, no Vulkan or Windows headers, no thread_local state.

#include "spirv_f16_halves.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace leonida {

enum class ProducerStage : std::uint8_t { vertex, mesh };

struct FssmProducerOutput {
    std::uint8_t usage = 0;
    std::uint8_t row = 0;
    std::uint8_t param = 0;  // bits 0..6 (exp paramN)
    bool per_prim = false;   // bit 7 (mesh shader per-primitive / PSG1 output)
    std::uint8_t row2 = 0;
    std::uint8_t slot = 0;
    std::uint8_t flags = 0;
};

struct FssmPixelInput {
    std::uint8_t usage = 0;
    std::uint8_t row = 0;
    std::uint8_t mask = 0;
    std::uint8_t attr = 0;  // v_interp attrA
    std::uint8_t default_val = 0;
    std::uint8_t row2 = 0;
    std::uint8_t slot = 0;
    std::uint8_t flags = 0;
};

struct DxbcSigElement {
    std::uint32_t stream = 0;
    std::string name;
    std::uint32_t index = 0;
    std::uint32_t system_value = 0;
    std::uint32_t component_type = 0;
    std::uint32_t reg = 0;
    std::uint8_t mask = 0;
    std::uint8_t rw_mask = 0;
};

struct StageLinkResult {
    bool ok = true;                  // false if linking failed / aborted (ps_words left untouched)
    bool remapped = false;           // true iff ps_words was modified
    bool component_mismatch = false; // true if first_component(osg.mask) != first_component(isg.mask) or split packing
    bool non_injective = false;      // true if two distinct declared PS Inputs would share a Location
    // Resolved PS attr -> producer param pairs (populated on success, including identity mappings).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> attr_to_param;
    // Exact PS Input OpDecorate Location edits applied: orig_loc -> new_loc (compact, <=32 entries for lazy replay).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> location_remap;
    std::string message;
};

namespace stage_link_detail {

inline constexpr std::size_t kFssmPayloadOffset = 0x10;
inline constexpr std::size_t kFssmSlotVs = 0x38;   // payload + 0x08 + 8 * 4
inline constexpr std::size_t kFssmSlotPs = 0x40;   // payload + 0x08 + 8 * 5
inline constexpr std::size_t kFssmSlotMs = 0x58;   // payload + 0x48
inline constexpr std::size_t kFssmMinHeader = 0x60;
inline constexpr std::uint64_t kFssmUnusedSlot = 0xDEADBEEFDEADBEEFull;
inline constexpr std::size_t kFssmStageDataOffset = 0x54;
inline constexpr std::size_t kFssmPsTable = 0x24;
inline constexpr std::size_t kFssmPsRecordSize = 8;
inline constexpr std::size_t kFssmPsCount = 0x124;
inline constexpr std::size_t kFssmOutTable = 0xC8;
inline constexpr std::size_t kFssmOutRecordSize = 6;
inline constexpr std::size_t kFssmOutCount = 0x188;
inline constexpr std::uint32_t kFssmMaxRecords = 32;

inline std::uint32_t read_u32_le(std::span<const std::uint8_t> data, std::size_t off) {
    std::uint32_t v = 0;
    std::memcpy(&v, data.data() + off, 4);
    return v;
}

inline std::uint64_t read_u64_le(std::span<const std::uint8_t> data, std::size_t off) {
    std::uint64_t v = 0;
    std::memcpy(&v, data.data() + off, 8);
    return v;
}

inline std::string ascii_upper(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
        out.push_back(c);
    }
    return out;
}

inline int first_component(std::uint8_t mask) {
    const unsigned m = unsigned(mask) & 0x0Fu;
    if (m == 0) return -1;
    for (int bit = 0; bit < 4; ++bit) {
        if ((m & (1u << bit)) != 0) return bit;
    }
    return -1;
}

struct SemanticKey {
    bool is_system = false;
    std::uint32_t system_value = 0;
    std::string name_upper;
    std::uint32_t index = 0;

    bool operator<(const SemanticKey& o) const {
        if (is_system != o.is_system) return is_system < o.is_system;
        if (system_value != o.system_value) return system_value < o.system_value;
        if (name_upper != o.name_upper) return name_upper < o.name_upper;
        return index < o.index;
    }
};

inline SemanticKey make_semantic_key(const DxbcSigElement& e) {
    SemanticKey k;
    k.index = e.index;
    if (e.system_value != 0) {
        k.is_system = true;
        k.system_value = e.system_value;
    } else {
        k.is_system = false;
        k.name_upper = ascii_upper(e.name);
    }
    return k;
}

inline bool resolve_stage_data_base(std::span<const std::uint8_t> fssm, std::size_t slot_offset,
                                    std::size_t& out_base) {
    if (fssm.size() < kFssmMinHeader || slot_offset + 8 > fssm.size()) return false;
    if (std::memcmp(fssm.data(), "FSSM", 4) != 0) return false;
    const std::uint64_t rel = read_u64_le(fssm, slot_offset);
    if (rel == kFssmUnusedSlot) return false;
    constexpr std::uint64_t kFixed = std::uint64_t(kFssmPayloadOffset) + std::uint64_t(kFssmStageDataOffset);
    if (rel > std::uint64_t(fssm.size()) || kFixed > std::uint64_t(fssm.size()) - rel) return false;
    out_base = std::size_t(kFixed + rel);
    return true;
}

struct PsInputVar {
    std::uint32_t var_id = 0;
    std::uint32_t orig_loc = 0;
    bool is_bary_vec3 = false;
};

// Collects all global SPIR-V Input OpVariables carrying `OpDecorate %var Location <loc>`, flagging `--bary-fallback`
// `vec3` float inputs so they remain pinned. Returns false if two distinct Input variables already share a Location.
inline bool collect_ps_input_vars(const spirv_detail::Module& mod, std::vector<PsInputVar>& out,
                                  std::map<std::uint32_t, std::size_t>& loc_to_index) {
    using namespace spirv_detail;
    out.clear();
    loc_to_index.clear();

    std::set<std::uint32_t> float32_types;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> vec3_candidates;  // (vec_ty, comp_ty)
    std::map<std::uint32_t, std::uint32_t> ptr_pointee;
    std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> var_info;  // var_id -> (storage, ptr_ty)

    for (const Inst& inst : mod.insts) {
        if (inst.opcode == kOpFunction) break;
        if (inst.opcode == kOpTypeFloat && inst.words.size() == 3 && inst.words[2] == 32) {
            float32_types.insert(inst.words[1]);
        } else if (inst.opcode == kOpTypeVector && inst.words.size() == 4 && inst.words[3] == 3) {
            vec3_candidates.emplace_back(inst.words[1], inst.words[2]);
        } else if (inst.opcode == kOpTypePointer && inst.words.size() == 4) {
            ptr_pointee[inst.words[1]] = inst.words[3];
        } else if (inst.opcode == kOpVariable && inst.words.size() >= 4) {
            var_info[inst.words[2]] = {inst.words[3], inst.words[1]};
        }
    }

    std::set<std::uint32_t> vec3_float_types;
    for (const auto& [vec_ty, comp_ty] : vec3_candidates) {
        if (float32_types.count(comp_ty)) vec3_float_types.insert(vec_ty);
    }

    std::map<std::uint32_t, std::uint32_t> var_to_loc;
    for (const Inst& inst : mod.insts) {
        if (inst.opcode == kOpDecorate && inst.words.size() >= 4 && inst.words[2] == kDecorationLocation) {
            const std::uint32_t target = inst.words[1];
            const auto vit = var_info.find(target);
            if (vit != var_info.end() && vit->second.first == kStorageInput) {
                var_to_loc[target] = inst.words[3];
            }
        }
    }

    for (const auto& [var_id, loc] : var_to_loc) {
        const auto vit = var_info.find(var_id);
        const auto pit = ptr_pointee.find(vit->second.second);
        const bool is_bary = (pit != ptr_pointee.end() && vec3_float_types.count(pit->second) != 0);
        const std::size_t idx = out.size();
        if (!loc_to_index.emplace(loc, idx).second) {
            return false;  // duplicate Location among declared Input vars
        }
        out.push_back(PsInputVar{var_id, loc, is_bary});
    }
    return true;
}

}  // namespace stage_link_detail

// Parses the FSSM output record table for a VS or MS shader (`E + 0xC8`, count at `E + 0x188`).
inline bool parse_fssm_producer_outputs(std::span<const std::uint8_t> fssm, ProducerStage stage,
                                        std::vector<FssmProducerOutput>& out) {
    using namespace stage_link_detail;
    out.clear();
    const std::size_t slot_off = (stage == ProducerStage::mesh) ? kFssmSlotMs : kFssmSlotVs;
    std::size_t base = 0;
    if (!resolve_stage_data_base(fssm, slot_off, base)) return false;
    if (kFssmOutCount + 4 > fssm.size() - base) return false;
    const std::uint32_t count = read_u32_le(fssm, base + kFssmOutCount);
    if (count > kFssmMaxRecords) return false;
    const std::size_t table_end = kFssmOutTable + std::size_t(count) * kFssmOutRecordSize;
    if (table_end > fssm.size() - base) return false;

    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint8_t* r = fssm.data() + base + kFssmOutTable + std::size_t(i) * kFssmOutRecordSize;
        FssmProducerOutput rec;
        rec.usage = r[0];
        rec.row = r[1];
        rec.param = std::uint8_t(r[2] & 0x7Fu);
        rec.per_prim = (r[2] & 0x80u) != 0;
        rec.row2 = r[3];
        rec.slot = r[4];
        rec.flags = r[5];
        out.push_back(rec);
    }
    return true;
}

// Parses the FSSM pixel input record table (`E + 0x24`, count at `E + 0x124`).
inline bool parse_fssm_pixel_inputs(std::span<const std::uint8_t> fssm, std::vector<FssmPixelInput>& out) {
    using namespace stage_link_detail;
    out.clear();
    std::size_t base = 0;
    if (!resolve_stage_data_base(fssm, kFssmSlotPs, base)) return false;
    if (kFssmPsCount + 4 > fssm.size() - base) return false;
    const std::uint32_t count = read_u32_le(fssm, base + kFssmPsCount);
    if (count > kFssmMaxRecords) return false;
    const std::size_t table_end = kFssmPsTable + std::size_t(count) * kFssmPsRecordSize;
    if (table_end > fssm.size() - base) return false;

    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint8_t* r = fssm.data() + base + kFssmPsTable + std::size_t(i) * kFssmPsRecordSize;
        FssmPixelInput rec;
        rec.usage = r[0];
        rec.row = r[1];
        rec.mask = r[2];
        rec.attr = r[3];
        rec.default_val = r[4];
        rec.row2 = r[5];
        rec.slot = r[6];
        rec.flags = r[7];
        out.push_back(rec);
    }
    return true;
}

// Parses a DXBC signature part (`"OSG1"`, `"PSG1"`, `"ISG1"`). Returns false if the part is absent or malformed.
inline bool parse_dxbc_signature(std::span<const std::uint8_t> container, const char (&fourcc)[5],
                                 std::vector<DxbcSigElement>& out) {
    using namespace stage_link_detail;
    out.clear();
    const auto part = dxbc_part(container, fourcc);
    if (part.size() < 8) return false;
    const std::uint32_t count = read_u32_le(part, 0);
    const std::uint32_t first = read_u32_le(part, 4);
    if (first > part.size() || count > (part.size() - first) / 32u) return false;

    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::size_t at = std::size_t(first) + 32u * std::size_t(i);
        DxbcSigElement e;
        e.stream = read_u32_le(part, at + 0);
        const std::uint32_t name_off = read_u32_le(part, at + 4);
        e.index = read_u32_le(part, at + 8);
        e.system_value = read_u32_le(part, at + 12);
        e.component_type = read_u32_le(part, at + 16);
        e.reg = read_u32_le(part, at + 20);
        e.mask = part[at + 24];
        e.rw_mask = part[at + 25];
        if (name_off >= part.size()) {
            out.clear();
            return false;
        }
        std::size_t end = name_off;
        while (end < part.size() && part[end] != 0) ++end;
        if (end >= part.size()) {
            out.clear();
            return false;
        }
        e.name.assign(reinterpret_cast<const char*>(part.data() + name_off), end - name_off);
        out.push_back(std::move(e));
    }
    return true;
}

// Applies a precomputed PS `orig_loc -> new_loc` remap simultaneously by `%var_id` (used for lazy pipeline replay
// in `stage_words()` without retaining FSSM or DXBC blobs). Replaces `ps_words` only on success.
inline bool apply_ps_location_remap(std::vector<std::uint32_t>& ps_words,
                                    std::span<const std::pair<std::uint32_t, std::uint32_t>> location_remap,
                                    std::string* error = nullptr) {
    const auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (location_remap.empty()) return true;

    using namespace spirv_detail;
    using namespace stage_link_detail;

    Module ps_mod;
    if (!ps_mod.parse(ps_words)) return fail("stage_link: malformed PS SPIR-V");

    std::vector<PsInputVar> inputs;
    std::map<std::uint32_t, std::size_t> loc_to_idx;
    if (!collect_ps_input_vars(ps_mod, inputs, loc_to_idx))
        return fail("stage_link: PS SPIR-V declares duplicate Input Location");

    std::map<std::uint32_t, std::uint32_t> var_new_loc;
    for (const auto& [orig_loc, new_loc] : location_remap) {
        const auto it = loc_to_idx.find(orig_loc);
        if (it == loc_to_idx.end()) continue;
        const PsInputVar& v = inputs[it->second];
        if (v.is_bary_vec3 && new_loc != orig_loc)
            return fail("stage_link: refusing to remap pinned vec3 barycentric input");
        var_new_loc[v.var_id] = new_loc;
    }

    // Verify strict injectivity across all declared PS Input variables.
    std::set<std::uint32_t> final_locs;
    for (const PsInputVar& v : inputs) {
        const auto it = var_new_loc.find(v.var_id);
        const std::uint32_t dst = (it != var_new_loc.end()) ? it->second : v.orig_loc;
        if (!final_locs.insert(dst).second)
            return fail("stage_link: non-injective PS Input Location remap onto Location " + std::to_string(dst));
    }

    bool changed = false;
    for (Inst& inst : ps_mod.insts) {
        if (inst.opcode == kOpDecorate && inst.words.size() >= 4 && inst.words[2] == kDecorationLocation) {
            const auto it = var_new_loc.find(inst.words[1]);
            if (it != var_new_loc.end() && inst.words[3] != it->second) {
                inst.words[3] = it->second;
                changed = true;
            }
        }
    }
    if (changed) ps_words = ps_mod.serialize();
    return true;
}

// Translates `ps_entry.f16_halves` keys (`ps_attr -> producer_param`) and half locations (`orig_loc -> new_loc`) so
// `link_f16_halves()` synthesizes decoded halves from the true producer `param` after `link_stage_varyings()`.
inline ShaderEntry remap_ps_f16_halves_entry(const ShaderEntry& ps_entry,
                                             std::span<const std::pair<std::uint32_t, std::uint32_t>> attr_to_param,
                                             std::span<const std::pair<std::uint32_t, std::uint32_t>> location_remap = {}) {
    ShaderEntry out = ps_entry;
    if (ps_entry.f16_halves.empty() || (attr_to_param.empty() && location_remap.empty())) return out;

    std::map<std::uint32_t, std::uint32_t> attr_map(attr_to_param.begin(), attr_to_param.end());
    std::map<std::uint32_t, std::uint32_t> loc_map(location_remap.begin(), location_remap.end());

    const auto remap_pair = [&](std::array<std::uint32_t, 2> pair) {
        for (std::uint32_t& loc : pair) {
            if (const auto lit = loc_map.find(loc); lit != loc_map.end()) loc = lit->second;
        }
        return pair;
    };

    out.f16_halves.clear();
    // Insert mapped entries before unmapped entries so an unmapped attr A < B cannot block a mapped B -> A.
    for (const auto& [attr, pair] : ps_entry.f16_halves) {
        if (const auto ait = attr_map.find(attr); ait != attr_map.end()) {
            out.f16_halves.emplace(ait->second, remap_pair(pair));
        }
    }
    for (const auto& [attr, pair] : ps_entry.f16_halves) {
        if (!attr_map.count(attr)) {
            out.f16_halves.emplace(attr, remap_pair(pair));
        }
    }
    return out;
}

// Links producer (VS or MS) outputs to PS inputs by DXBC semantic (primary) and FSSM signature row (fallback),
// patching ONLY PS `Input` `OpDecorate Location` decorations in place when any mapped `ps_attr != producer_param`.
//
// `ps_words` is modified ONLY when `result.ok && result.remapped`. On identity fast-path, component mismatch,
// non-injective mapping, or error, `ps_words` is left completely untouched.
inline StageLinkResult link_stage_varyings(ProducerStage producer_stage,
                                           std::span<const std::uint8_t> producer_container,
                                           std::span<const std::uint8_t> producer_fssm,
                                           std::span<const std::uint32_t> producer_words,
                                           std::span<const std::uint8_t> ps_container,
                                           std::span<const std::uint8_t> ps_fssm,
                                           std::vector<std::uint32_t>& ps_words,
                                           std::uint32_t top_location = 29) {
    using namespace spirv_detail;
    using namespace stage_link_detail;

    StageLinkResult result;
    if (producer_fssm.empty() || ps_fssm.empty()) return result;

    std::vector<FssmProducerOutput> prod_recs;
    std::vector<FssmPixelInput> ps_recs;
    if (!parse_fssm_producer_outputs(producer_fssm, producer_stage, prod_recs)) {
        result.ok = false;
        result.message = "stage_link: failed to parse producer FSSM output table";
        return result;
    }
    if (!parse_fssm_pixel_inputs(ps_fssm, ps_recs)) {
        result.ok = false;
        result.message = "stage_link: failed to parse PS FSSM input table";
        return result;
    }
    if (ps_recs.empty()) return result;

    // Optional DXBC signatures (absent for bare FSSM blobs).
    std::vector<DxbcSigElement> osg1, psg1, isg1;
    parse_dxbc_signature(producer_container, "OSG1", osg1);
    if (producer_stage == ProducerStage::mesh) parse_dxbc_signature(producer_container, "PSG1", psg1);
    parse_dxbc_signature(ps_container, "ISG1", isg1);

    // Mesh 2020-compiler quirk: a zeroed per-vertex entry (`usage == 0 && row == 0`) refers to the unique non-system
    // `OSG1` register not named by any other per-vertex output record.
    if (producer_stage == ProducerStage::mesh && !osg1.empty()) {
        std::size_t zeroed_count = 0;
        std::set<std::uint32_t> named_vtx_rows;
        for (const FssmProducerOutput& r : prod_recs) {
            if (r.per_prim) continue;
            if (r.usage == 0 && r.row == 0) {
                ++zeroed_count;
            } else if (r.usage != 0) {
                named_vtx_rows.insert(r.row);
            }
        }
        if (zeroed_count == 1) {
            std::set<std::uint32_t> free_regs;
            for (const DxbcSigElement& e : osg1) {
                if (e.system_value == 0 && !named_vtx_rows.count(e.reg)) free_regs.insert(e.reg);
            }
            if (free_regs.size() == 1 && *free_regs.begin() <= 0xFFu) {
                const std::uint8_t resolved = std::uint8_t(*free_regs.begin());
                for (FssmProducerOutput& r : prod_recs) {
                    if (!r.per_prim && r.usage == 0 && r.row == 0) r.row = resolved;
                }
            }
        }
    }

    // Separate vertex rows (`!per_prim`) and mesh per-primitive rows (`per_prim`, PSG1).
    std::map<std::uint32_t, std::uint32_t> prod_vtx_rows;
    std::map<std::uint32_t, std::uint32_t> prod_prim_rows;
    for (const FssmProducerOutput& r : prod_recs) {
        if (r.per_prim)
            prod_prim_rows.emplace(r.row, r.param);
        else
            prod_vtx_rows.emplace(r.row, r.param);
    }

    struct ProdSemTarget {
        std::uint32_t param = 0;
        int first_comp = -1;
        bool per_prim = false;
    };
    std::map<SemanticKey, ProdSemTarget> prod_semantics;
    for (const DxbcSigElement& e : osg1) {
        if (const auto it = prod_vtx_rows.find(e.reg); it != prod_vtx_rows.end()) {
            prod_semantics.emplace(make_semantic_key(e),
                                   ProdSemTarget{it->second, first_component(e.mask), false});
        }
    }
    if (producer_stage == ProducerStage::mesh) {
        if (!psg1.empty()) {
            for (const DxbcSigElement& e : psg1) {
                if (const auto it = prod_prim_rows.find(e.reg); it != prod_prim_rows.end()) {
                    prod_semantics.emplace(make_semantic_key(e),
                                           ProdSemTarget{it->second, first_component(e.mask), true});
                }
            }
        } else if (!prod_prim_rows.empty()) {
            // Simplified mesh container without a separate PSG1 part: match per-prim rows against OSG1 registers not
            // already claimed by vertex rows.
            for (const DxbcSigElement& e : osg1) {
                if (!prod_vtx_rows.count(e.reg)) {
                    if (const auto it = prod_prim_rows.find(e.reg); it != prod_prim_rows.end()) {
                        prod_semantics.emplace(make_semantic_key(e),
                                               ProdSemTarget{it->second, first_component(e.mask), true});
                    }
                }
            }
        }
    }

    std::map<std::uint32_t, std::vector<const DxbcSigElement*>> isg1_by_reg;
    for (const DxbcSigElement& e : isg1) isg1_by_reg[e.reg].push_back(&e);

    // Compute `ps_attr -> producer_param` map.
    std::map<std::uint32_t, std::uint32_t> attr_map;
    const auto record_attr = [&](std::uint32_t attr, std::uint32_t param) -> bool {
        const auto [it, inserted] = attr_map.emplace(attr, param);
        if (!inserted && it->second != param) {
            result.ok = false;
            result.component_mismatch = true;
            result.message = "stage_link: conflicting producer params (" + std::to_string(it->second) + " vs " +
                             std::to_string(param) + ") for PS attr " + std::to_string(attr);
            return false;
        }
        return true;
    };

    const bool have_prod_sig = !prod_semantics.empty();
    for (const FssmPixelInput& ps : ps_recs) {
        const auto isg_it = have_prod_sig ? isg1_by_reg.find(ps.row) : isg1_by_reg.end();
        if (isg_it != isg1_by_reg.end() && !isg_it->second.empty()) {
            // Primary: DXBC semantic match.
            bool matched = false;
            std::uint32_t matched_param = 0;
            for (const DxbcSigElement* e : isg_it->second) {
                const auto pit = prod_semantics.find(make_semantic_key(*e));
                if (pit == prod_semantics.end()) continue;
                const int isg_comp = first_component(e->mask);
                const int prod_comp = pit->second.first_comp;
                if (isg_comp >= 0 && prod_comp >= 0 && isg_comp != prod_comp) {
                    result.ok = false;
                    result.component_mismatch = true;
                    result.message = "stage_link: component offset mismatch for " + e->name +
                                     std::to_string(e->index) + " (producer comp " + std::to_string(prod_comp) +
                                     " != PS comp " + std::to_string(isg_comp) + ")";
                    return result;
                }
                if (matched && matched_param != pit->second.param) {
                    result.ok = false;
                    result.component_mismatch = true;
                    result.message = "stage_link: PS attr " + std::to_string(ps.attr) +
                                     " packs semantics from different producer params (" +
                                     std::to_string(matched_param) + " and " + std::to_string(pit->second.param) + ")";
                    return result;
                }
                matched = true;
                matched_param = pit->second.param;
            }
            if (matched && !record_attr(ps.attr, matched_param)) return result;
        } else {
            // Fallback: unresolved row past ISG1 (e.g. packed f16) or bare FSSM without DXBC signatures.
            const auto vit = prod_vtx_rows.find(ps.row);
            const auto pit = (producer_stage == ProducerStage::mesh) ? prod_prim_rows.find(ps.row)
                                                                     : prod_prim_rows.end();
            const bool has_vtx = (vit != prod_vtx_rows.end());
            const bool has_prim = (pit != prod_prim_rows.end());
            if (has_vtx && (!has_prim || vit->second == pit->second)) {
                if (!record_attr(ps.attr, vit->second)) return result;
            } else if (has_prim && !has_vtx) {
                if (!record_attr(ps.attr, pit->second)) return result;
            }
        }
    }

    bool any_diff = false;
    result.attr_to_param.reserve(attr_map.size());
    for (const auto& [attr, param] : attr_map) {
        result.attr_to_param.emplace_back(attr, param);
        if (attr != param) any_diff = true;
    }

    // Fast-path: every mapped ps_attr == producer_param -> zero SPIR-V edits.
    if (!any_diff) return result;

    Module ps_mod;
    if (!ps_mod.parse(ps_words)) {
        result.ok = false;
        result.message = "stage_link: malformed PS SPIR-V";
        return result;
    }

    std::vector<PsInputVar> ps_inputs;
    std::map<std::uint32_t, std::size_t> loc_to_idx;
    if (!collect_ps_input_vars(ps_mod, ps_inputs, loc_to_idx)) {
        result.ok = false;
        result.non_injective = true;
        result.message = "stage_link: PS SPIR-V already declares duplicate Input Location";
        return result;
    }

    // Pin `%bary` (`vec3`) inputs at their existing locations, then assign targets for mapped inputs while enforcing
    // injectivity across all declared PS Input variables.
    std::map<std::uint32_t, std::uint32_t> target_owner;  // target_loc -> var_id
    std::map<std::uint32_t, std::uint32_t> var_new_loc;   // var_id -> target_loc
    std::vector<PsInputVar> unmapped_vars;

    for (const PsInputVar& v : ps_inputs) {
        if (v.is_bary_vec3) target_owner[v.orig_loc] = v.var_id;
    }

    bool any_var_moved = false;
    for (const PsInputVar& v : ps_inputs) {
        if (v.is_bary_vec3) continue;
        const auto ait = attr_map.find(v.orig_loc);
        if (ait == attr_map.end()) {
            unmapped_vars.push_back(v);
            continue;
        }
        const std::uint32_t target = ait->second;
        const auto own = target_owner.find(target);
        if (own != target_owner.end() && own->second != v.var_id) {
            result.ok = false;
            result.non_injective = true;
            result.message = "stage_link: non-injective mapping onto PS Input Location " + std::to_string(target);
            return result;
        }
        target_owner[target] = v.var_id;
        var_new_loc[v.var_id] = target;
        if (target != v.orig_loc) any_var_moved = true;
    }

    // None of the declared PS Input variables actually needed a Location change (e.g. remapped attrs are dead or
    // f16_halves-only). `attr_to_param` is still populated for `remap_ps_f16_halves_entry()`.
    if (!any_var_moved) return result;

    std::set<std::uint32_t> prod_params;
    for (const FssmProducerOutput& r : prod_recs) prod_params.insert(r.param);

    // Partition unmapped PS inputs into untouched (no collision) and colliding (must relocate). Treat an unmapped PS
    // input as colliding both when another PS input claims its Location AND when the producer exports an unrelated
    // param there, so it never accidentally reads an unrelated producer output.
    std::vector<PsInputVar> colliding_unmapped;
    for (const PsInputVar& v : unmapped_vars) {
        if (target_owner.count(v.orig_loc) || prod_params.count(v.orig_loc)) {
            colliding_unmapped.push_back(v);
        } else {
            target_owner[v.orig_loc] = v.var_id;
        }
    }

    if (!colliding_unmapped.empty()) {
        std::set<std::uint32_t> occupied;
        for (const auto& [loc, vid] : target_owner) occupied.insert(loc);
        occupied.insert(prod_params.begin(), prod_params.end());
        if (!producer_words.empty()) {
            Module prod_mod;
            if (prod_mod.parse(producer_words)) {
                for (const auto& [loc, vid] : collect_located_vars(prod_mod, kStorageOutput)) occupied.insert(loc);
            }
        }
        std::sort(colliding_unmapped.begin(), colliding_unmapped.end(),
                  [](const PsInputVar& a, const PsInputVar& b) { return a.orig_loc < b.orig_loc; });
        for (const PsInputVar& v : colliding_unmapped) {
            bool found = false;
            std::uint32_t free_loc = 0;
            for (std::int64_t loc = top_location; loc >= 0; --loc) {
                if (!occupied.count(std::uint32_t(loc))) {
                    free_loc = std::uint32_t(loc);
                    found = true;
                    break;
                }
            }
            if (!found) {
                result.ok = false;
                result.message = "stage_link: no free Location in 0.." + std::to_string(top_location) +
                                 " to relocate colliding unmapped PS Input " + std::to_string(v.orig_loc);
                return result;
            }
            occupied.insert(free_loc);
            target_owner[free_loc] = v.var_id;
            var_new_loc[v.var_id] = free_loc;
        }
    }

    // Record compact `orig_loc -> new_loc` remap sorted by `orig_loc` for lazy pipeline replay.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> loc_remap;
    for (const PsInputVar& v : ps_inputs) {
        const auto it = var_new_loc.find(v.var_id);
        if (it != var_new_loc.end() && it->second != v.orig_loc) {
            loc_remap.emplace_back(v.orig_loc, it->second);
        }
    }
    std::sort(loc_remap.begin(), loc_remap.end());

    // Simultaneous patch by `%var_id`: each OpDecorate Location is rewritten at most once.
    bool patched = false;
    for (Inst& inst : ps_mod.insts) {
        if (inst.opcode == kOpDecorate && inst.words.size() >= 4 && inst.words[2] == kDecorationLocation) {
            const auto it = var_new_loc.find(inst.words[1]);
            if (it != var_new_loc.end() && inst.words[3] != it->second) {
                inst.words[3] = it->second;
                patched = true;
            }
        }
    }

    if (patched) {
        ps_words = ps_mod.serialize();
        result.remapped = true;
        result.location_remap = std::move(loc_remap);
    }
    return result;
}

}  // namespace leonida
