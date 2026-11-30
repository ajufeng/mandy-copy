// Pure-CPU tests for runtime/src/spirv_stage_link.h:
//   - identity fast-path (zero SPIR-V edits when every mapped ps_attr == producer_param);
//   - FSSM row-skip mismatch (bare FSSM without DXBC signatures);
//   - subset-renumbered DXBC OSG1/ISG1 semantic match (case-insensitive, reg != reg);
//   - unresolved high row past ISG1 falling back to direct FSSM row match;
//   - component-offset mismatch detection (first_component(osg.mask) != first_component(isg.mask)) without corruption;
//   - simultaneous Location swap (0 <-> 1) without cascading overwrites + lazy apply_ps_location_remap replay;
//   - unmapped PS Input collision relocation descending from top_location while pinning %bary (vec3) and skipping
//     producer outputs;
//   - both plain vec4 and PerVertexKHR vec4[3] PS Input variables;
//   - non-injective mapping (and collision with pinned %bary) safely rejected without modifying SPIR-V;
//   - mesh MS -> PS linking with separate PSG1 per-primitive rows (bit 7 = 0x80) and 2020-compiler usage==0 && row==0
//     unnamed OSG1 quirk;
//   - FSSM bounds / UNUSED-slot bailout and remap_ps_f16_halves_entry() helper;
//   - SPIR-V structural validation + spirv-val --target-env vulkan1.2 (when spirv-val is on PATH).
// No GPU or game files required.

#include "../src/spirv_stage_link.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "spirv_stage_link_test line %d: %s\n", __LINE__, #cond); \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

using namespace leonida;
using namespace leonida::spirv_detail;

constexpr std::uint16_t kOpTypeVoid = 19;
constexpr std::uint16_t kOpTypeArray = 28;
constexpr std::uint16_t kOpTypeFunction = 33;
constexpr std::uint16_t kOpConstant = 43;
constexpr std::uint16_t kOpLabel = 248;
constexpr std::uint32_t kDecorationPerVertexKHR = 5285;
constexpr std::uint32_t kCapabilityFragmentBarycentricKHR = 5284;

void append_inst(std::vector<std::uint32_t>& w, std::uint16_t op, std::initializer_list<std::uint32_t> args) {
    w.push_back((std::uint32_t(1 + args.size()) << 16) | op);
    for (std::uint32_t a : args) w.push_back(a);
}

void append_inst_vec(std::vector<std::uint32_t>& w, std::uint16_t op, const std::vector<std::uint32_t>& args) {
    w.push_back((std::uint32_t(1 + args.size()) << 16) | op);
    w.insert(w.end(), args.begin(), args.end());
}

void append_string_words(std::vector<std::uint32_t>& out, const char* s) {
    const std::size_t len = std::strlen(s) + 1;
    for (std::size_t i = 0; i < len; i += 4) {
        std::uint32_t word = 0;
        for (std::size_t b = 0; b < 4 && i + b < len; ++b) {
            word |= std::uint32_t(static_cast<std::uint8_t>(s[i + b])) << (8 * b);
        }
        out.push_back(word);
    }
}

void put_u32(std::vector<std::uint8_t>& buf, std::size_t off, std::uint32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}

void put_u64(std::vector<std::uint8_t>& buf, std::size_t off, std::uint64_t v) {
    std::memcpy(buf.data() + off, &v, 8);
}

struct SigSpec {
    std::string name;
    std::uint32_t index = 0;
    std::uint32_t system_value = 0;
    std::uint32_t reg = 0;
    std::uint8_t mask = 0xF;
};

std::vector<std::uint8_t> build_sig_part(const std::vector<SigSpec>& elems) {
    std::vector<std::uint8_t> names;
    std::map<std::string, std::uint32_t> name_offs;
    const std::uint32_t base = std::uint32_t(8 + 32 * elems.size());
    for (const SigSpec& e : elems) {
        if (!name_offs.count(e.name)) {
            name_offs[e.name] = base + std::uint32_t(names.size());
            names.insert(names.end(), e.name.begin(), e.name.end());
            names.push_back(0);
        }
    }
    std::vector<std::uint8_t> part(base + names.size(), 0);
    put_u32(part, 0, std::uint32_t(elems.size()));
    put_u32(part, 4, 8u);
    for (std::size_t i = 0; i < elems.size(); ++i) {
        const std::size_t at = 8 + 32 * i;
        put_u32(part, at + 0, 0u);  // stream
        put_u32(part, at + 4, name_offs[elems[i].name]);
        put_u32(part, at + 8, elems[i].index);
        put_u32(part, at + 12, elems[i].system_value);
        put_u32(part, at + 16, 3u);  // float32
        put_u32(part, at + 20, elems[i].reg);
        part[at + 24] = elems[i].mask;
        part[at + 25] = elems[i].mask;
    }
    if (!names.empty()) std::memcpy(part.data() + base, names.data(), names.size());
    return part;
}

std::vector<std::uint8_t> build_dxbc(const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& parts) {
    const std::size_t header_size = 32 + 4 * parts.size();
    std::size_t total = header_size;
    std::vector<std::uint32_t> offsets;
    for (const auto& [tag, data] : parts) {
        offsets.push_back(std::uint32_t(total));
        total += 8 + data.size();
    }
    std::vector<std::uint8_t> out(total, 0);
    std::memcpy(out.data(), "DXBC", 4);
    put_u32(out, 20, 1u);
    put_u32(out, 24, std::uint32_t(total));
    put_u32(out, 28, std::uint32_t(parts.size()));
    for (std::size_t i = 0; i < parts.size(); ++i) {
        put_u32(out, 32 + 4 * i, offsets[i]);
        const std::size_t at = offsets[i];
        std::memcpy(out.data() + at, parts[i].first.data(), 4);
        put_u32(out, at + 4, std::uint32_t(parts[i].second.size()));
        if (!parts[i].second.empty())
            std::memcpy(out.data() + at + 8, parts[i].second.data(), parts[i].second.size());
    }
    return out;
}

// Builds a synthetic FSSM blob with stage table at payload offset 0xB0 (blob offset 0xC0, E = 0x114).
std::vector<std::uint8_t> build_producer_fssm(ProducerStage stage,
                                              const std::vector<std::tuple<std::uint8_t, std::uint8_t, std::uint8_t>>& recs) {
    std::vector<std::uint8_t> blob(0x400, 0);
    std::memcpy(blob.data(), "FSSM", 4);
    put_u32(blob, 4, 0x101u);
    put_u64(blob, 8, blob.size() - 0x10);
    for (std::size_t s = 0; s < 6; ++s) put_u64(blob, 0x18 + 8 * s, stage_link_detail::kFssmUnusedSlot);
    put_u64(blob, 0x58, stage_link_detail::kFssmUnusedSlot);
    put_u64(blob, 0x60, stage_link_detail::kFssmUnusedSlot);
    const std::size_t slot_off = (stage == ProducerStage::mesh) ? stage_link_detail::kFssmSlotMs
                                                                : stage_link_detail::kFssmSlotVs;
    put_u64(blob, slot_off, 0xB0ull);
    const std::size_t e = 0x10 + 0xB0 + 0x54;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const auto [usage, row, param_byte] = recs[i];
        std::uint8_t* r = blob.data() + e + 0xC8 + 6 * i;
        r[0] = usage;
        r[1] = row;
        r[2] = param_byte;
        r[3] = row;
        r[4] = std::uint8_t((param_byte & 0x7Fu) + 1u);
        r[5] = 0;
    }
    put_u32(blob, e + 0x188, std::uint32_t(recs.size()));
    return blob;
}

std::vector<std::uint8_t> build_ps_fssm(const std::vector<std::tuple<std::uint8_t, std::uint8_t, std::uint8_t>>& recs) {
    std::vector<std::uint8_t> blob(0x400, 0);
    std::memcpy(blob.data(), "FSSM", 4);
    put_u32(blob, 4, 0x101u);
    put_u64(blob, 8, blob.size() - 0x10);
    for (std::size_t s = 0; s < 6; ++s) put_u64(blob, 0x18 + 8 * s, stage_link_detail::kFssmUnusedSlot);
    put_u64(blob, 0x58, stage_link_detail::kFssmUnusedSlot);
    put_u64(blob, 0x60, stage_link_detail::kFssmUnusedSlot);
    put_u64(blob, stage_link_detail::kFssmSlotPs, 0xB0ull);
    const std::size_t e = 0x10 + 0xB0 + 0x54;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const auto [usage, row, attr] = recs[i];
        std::uint8_t* r = blob.data() + e + 0x24 + 8 * i;
        r[0] = usage;
        r[1] = row;
        r[2] = 0x0Fu;
        r[3] = attr;
        r[4] = 0;
        r[5] = row;
        r[6] = std::uint8_t(attr + 1u);
        r[7] = 2;
    }
    put_u32(blob, e + 0x124, std::uint32_t(recs.size()));
    return blob;
}

// Minimal valid Vertex SPIR-V module exporting `out_locs` vec4 Output variables + BuiltIn Position.
std::vector<std::uint32_t> build_vs_spirv(const std::vector<std::uint32_t>& out_locs) {
    std::uint32_t next_id = 10;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> outs;
    for (std::uint32_t loc : out_locs) outs.emplace_back(next_id++, loc);

    std::vector<std::uint32_t> w = {kSpirvMagic, 0x00010500u, 0, next_id, 0};
    append_inst(w, kOpCapability, {1});      // Shader
    append_inst(w, kOpMemoryModel, {0, 1});  // Logical GLSL450
    std::vector<std::uint32_t> ep = {kExecModelVertex, 7, 0x6e69616du, 0x00000000u, 9};
    for (const auto& [vid, loc] : outs) ep.push_back(vid);
    append_inst_vec(w, kOpEntryPoint, ep);

    append_inst(w, kOpDecorate, {9, 11, 0});  // BuiltIn Position
    for (const auto& [vid, loc] : outs) append_inst(w, kOpDecorate, {vid, kDecorationLocation, loc});

    append_inst(w, kOpTypeVoid, {1});
    append_inst(w, kOpTypeFunction, {2, 1});
    append_inst(w, kOpTypeFloat, {3, 32});
    append_inst(w, kOpTypeVector, {4, 3, 4});
    append_inst(w, kOpTypePointer, {5, kStorageOutput, 4});
    append_inst(w, kOpConstantNull, {4, 6});
    append_inst(w, kOpVariable, {5, 9, kStorageOutput});
    for (const auto& [vid, loc] : outs) append_inst(w, kOpVariable, {5, vid, kStorageOutput});

    append_inst(w, kOpFunction, {1, 7, 0, 2});
    append_inst(w, kOpLabel, {8});
    append_inst(w, kOpStore, {9, 6});
    for (const auto& [vid, loc] : outs) append_inst(w, kOpStore, {vid, 6});
    append_inst(w, kOpReturn, {});
    append_inst(w, kOpFunctionEnd, {});
    return w;
}

enum class PsInputKind { vec4, per_vertex_vec4_3, bary_vec3 };

struct PsInputSpec {
    std::uint32_t loc = 0;
    PsInputKind kind = PsInputKind::vec4;
};

// Minimal valid Fragment SPIR-V module supporting plain vec4, PerVertexKHR vec4[3], and --bary-fallback vec3 inputs,
// plus a single SV_Target0 vec4 output at Location 0. Returns the SPIR-V words and maps each spec index to its var_id.
std::vector<std::uint32_t> build_ps_spirv(const std::vector<PsInputSpec>& specs,
                                          std::vector<std::uint32_t>& out_var_ids) {
    bool has_pv = false;
    bool has_bary = false;
    for (const PsInputSpec& s : specs) {
        if (s.kind == PsInputKind::per_vertex_vec4_3) has_pv = true;
        if (s.kind == PsInputKind::bary_vec3) has_bary = true;
    }

    // Fixed IDs:
    // 1=%void, 2=%fn, 3=%float, 4=%v4float, 5=%ptr_in_v4, 6=%ptr_out_v4, 7=%null_v4, 8=%out0, 9=%main, 10=%entry
    // Optional: 11=%uint, 12=%c3, 13=%arr3_v4, 14=%ptr_in_arr3_v4, 15=%v3float, 16=%ptr_in_v3
    std::uint32_t next_id = 20;
    out_var_ids.clear();
    for (std::size_t i = 0; i < specs.size(); ++i) out_var_ids.push_back(next_id++);

    std::vector<std::uint32_t> w = {kSpirvMagic, 0x00010500u, 0, next_id, 0};
    append_inst(w, kOpCapability, {1});  // Shader
    if (has_pv) {
        append_inst(w, kOpCapability, {kCapabilityFragmentBarycentricKHR});
        std::vector<std::uint32_t> ext;
        append_string_words(ext, "SPV_KHR_fragment_shader_barycentric");
        append_inst_vec(w, kOpExtension, ext);
    }
    append_inst(w, kOpMemoryModel, {0, 1});  // Logical GLSL450
    std::vector<std::uint32_t> ep = {kExecModelFragment, 9, 0x6e69616du, 0x00000000u, 8};
    for (std::uint32_t vid : out_var_ids) ep.push_back(vid);
    append_inst_vec(w, kOpEntryPoint, ep);
    append_inst(w, kOpExecutionMode, {9, 7});  // OriginUpperLeft

    append_inst(w, kOpDecorate, {8, kDecorationLocation, 0});  // SV_Target0 Output Location 0
    for (std::size_t i = 0; i < specs.size(); ++i) {
        append_inst(w, kOpDecorate, {out_var_ids[i], kDecorationLocation, specs[i].loc});
        if (specs[i].kind == PsInputKind::per_vertex_vec4_3) {
            append_inst(w, kOpDecorate, {out_var_ids[i], kDecorationPerVertexKHR});
        }
    }

    append_inst(w, kOpTypeVoid, {1});
    append_inst(w, kOpTypeFunction, {2, 1});
    append_inst(w, kOpTypeFloat, {3, 32});
    append_inst(w, kOpTypeVector, {4, 3, 4});
    append_inst(w, kOpTypePointer, {5, kStorageInput, 4});
    append_inst(w, kOpTypePointer, {6, kStorageOutput, 4});
    append_inst(w, kOpConstantNull, {4, 7});
    if (has_pv) {
        append_inst(w, kOpTypeInt, {11, 32, 0});
        append_inst(w, kOpConstant, {11, 12, 3});
        append_inst(w, kOpTypeArray, {13, 4, 12});
        append_inst(w, kOpTypePointer, {14, kStorageInput, 13});
    }
    if (has_bary) {
        append_inst(w, kOpTypeVector, {15, 3, 3});
        append_inst(w, kOpTypePointer, {16, kStorageInput, 15});
    }

    append_inst(w, kOpVariable, {6, 8, kStorageOutput});
    for (std::size_t i = 0; i < specs.size(); ++i) {
        std::uint32_t ptr_ty = 5;
        if (specs[i].kind == PsInputKind::per_vertex_vec4_3) ptr_ty = 14;
        if (specs[i].kind == PsInputKind::bary_vec3) ptr_ty = 16;
        append_inst(w, kOpVariable, {ptr_ty, out_var_ids[i], kStorageInput});
    }

    append_inst(w, kOpFunction, {1, 9, 0, 2});
    append_inst(w, kOpLabel, {10});
    append_inst(w, kOpStore, {8, 7});
    append_inst(w, kOpReturn, {});
    append_inst(w, kOpFunctionEnd, {});
    return w;
}

// Structural validation: valid SPIR-V framing, unique Input Locations, unique Output Locations, PerVertexKHR intact.
bool inspect_ps_locations(const std::vector<std::uint32_t>& words,
                          std::map<std::uint32_t, std::uint32_t>& out_var_to_in_loc,
                          std::map<std::uint32_t, std::uint32_t>& out_var_to_out_loc,
                          std::set<std::uint32_t>& out_per_vertex_vars) {
    Module mod;
    if (!mod.parse(words)) return false;
    out_var_to_in_loc.clear();
    out_var_to_out_loc.clear();
    out_per_vertex_vars.clear();

    std::map<std::uint32_t, std::uint32_t> var_storage;
    for (const Inst& inst : mod.insts) {
        if (inst.opcode == kOpFunction) break;
        if (inst.opcode == kOpVariable && inst.words.size() >= 4) var_storage[inst.words[2]] = inst.words[3];
    }

    std::set<std::uint32_t> seen_in_locs;
    std::set<std::uint32_t> seen_out_locs;
    for (const Inst& inst : mod.insts) {
        if (inst.opcode == kOpDecorate && inst.words.size() >= 3) {
            const std::uint32_t vid = inst.words[1];
            const std::uint32_t dec = inst.words[2];
            const auto it = var_storage.find(vid);
            if (it == var_storage.end()) continue;
            if (dec == kDecorationPerVertexKHR) out_per_vertex_vars.insert(vid);
            if (dec == kDecorationLocation && inst.words.size() >= 4) {
                if (it->second == kStorageInput) {
                    if (!seen_in_locs.insert(inst.words[3]).second) return false;
                    out_var_to_in_loc[vid] = inst.words[3];
                } else if (it->second == kStorageOutput) {
                    if (!seen_out_locs.insert(inst.words[3]).second) return false;
                    out_var_to_out_loc[vid] = inst.words[3];
                }
            }
        }
    }
    return true;
}

bool has_spirv_val() {
#if defined(_WIN32)
    return std::system("spirv-val --version >NUL 2>&1") == 0;
#else
    return std::system("spirv-val --version >/dev/null 2>&1") == 0;
#endif
}

bool validate_with_spirv_val(const std::vector<std::uint32_t>& words, const char* tag, bool available) {
    if (!available) return true;
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / (std::string("leonida_stage_link_") + tag + ".spv");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(words.data()),
                static_cast<std::streamsize>(words.size() * sizeof(std::uint32_t)));
    }
    const std::string cmd = "spirv-val --target-env vulkan1.2 \"" + tmp.string() + "\"";
    const int rc = std::system(cmd.c_str());
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return rc == 0;
}

}  // namespace

int main() {
    const bool spirv_val_ok = has_spirv_val();

    // 1. Identity fast-path: every mapped ps_attr == producer_param -> zero SPIR-V edits.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"SV_Position", 0, 1, 0, 0xF},
                                                                  {"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"TEXCOORD", 1, 0, 2, 0xF}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"SV_Position", 0, 1, 0, 0xF},
                                                                  {"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"TEXCOORD", 1, 0, 2, 0xF}})}});
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 0}, {6, 2, 1}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 2, 1}});
        const auto vs_spv = build_vs_spirv({0, 1});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {1, PsInputKind::vec4}}, ps_vars);
        const auto ps_orig = ps_spv;

        const StageLinkResult res = link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc,
                                                        ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(!res.remapped);
        CHECK(!res.component_mismatch);
        CHECK(!res.non_injective);
        CHECK(res.location_remap.empty());
        CHECK(ps_spv == ps_orig);
    }

    // 2. Row-skip mismatch (bare FSSM, no DXBC): VS exports row 0 -> param 0, row 2 -> param 1;
    //    PS reads row 2 at attr 0 -> PS Input Location 0 patched to 1, PS Output Location 0 untouched.
    {
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 0, 0}, {6, 2, 1}});
        const auto ps_fssm = build_ps_fssm({{6, 2, 0}});
        const auto vs_spv = build_vs_spirv({0, 1});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}}, ps_vars);

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_fssm, vs_fssm, vs_spv, ps_fssm, ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(res.remapped);
        CHECK(res.location_remap.size() == 1 && res.location_remap[0].first == 0 && res.location_remap[0].second == 1);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 1);
        CHECK(out_locs[8] == 0);  // SV_Target0 must stay at Location 0
        CHECK(validate_with_spirv_val(ps_spv, "row_skip", spirv_val_ok));
    }

    // 3. Subset-renumbered DXBC OSG1/ISG1 semantic match (case-insensitive):
    //    VS: OSG1 TEXCOORD0 (reg 1 -> param 0), TEXCOORD1 (reg 2 -> param 2).
    //    PS: ISG1 texcoord1 (reg 0 -> attr 0) -> PS Location 0 patched to 2.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"SV_Position", 0, 1, 0, 0xF},
                                                                  {"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"TEXCOORD", 1, 0, 2, 0x3}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"texcoord", 1, 0, 0, 0x3}})}});
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 0}, {6, 2, 2}});
        const auto ps_fssm = build_ps_fssm({{6, 0, 0}});
        const auto vs_spv = build_vs_spirv({0, 2});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}}, ps_vars);

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(res.remapped);
        CHECK(res.location_remap.size() == 1 && res.location_remap[0].first == 0 && res.location_remap[0].second == 2);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 2);
        CHECK(validate_with_spirv_val(ps_spv, "subset_semantic", spirv_val_ok));
    }

    // 4. Unresolved high row past ISG1 falls back to direct FSSM row match.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF}})}});
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 0}, {6, 7, 3}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 7, 1}});
        const auto vs_spv = build_vs_spirv({0, 3});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {1, PsInputKind::vec4}}, ps_vars);

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(res.remapped);
        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 0);
        CHECK(in_locs[ps_vars[1]] == 3);
        CHECK(validate_with_spirv_val(ps_spv, "unresolved_high_row", spirv_val_ok));
    }

    // 5. Component-offset mismatch: OSG1 has TEXCOORD2 in .zw (mask 0xC, first_comp=2),
    //    ISG1 has TEXCOORD2 in .xy (mask 0x3, first_comp=0) -> reported cleanly, PS SPIR-V untouched.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"TEXCOORD", 1, 0, 2, 0x3},
                                                                  {"TEXCOORD", 2, 0, 2, 0xC}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 2, 0, 1, 0x3}})}});
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 2, 1}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}});
        const auto vs_spv = build_vs_spirv({1});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}}, ps_vars);
        const auto ps_orig = ps_spv;

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv);
        CHECK(!res.ok);
        CHECK(res.component_mismatch);
        CHECK(!res.remapped);
        CHECK(!res.message.empty());
        CHECK(ps_spv == ps_orig);
    }

    // 6. Location swap (attr 0 -> param 1, attr 1 -> param 0) without cascading overwrite + lazy replay.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"TEXCOORD", 1, 0, 2, 0xF}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"TEXCOORD", 1, 0, 2, 0xF}})}});
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 1}, {6, 2, 0}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 2, 1}});
        const auto vs_spv = build_vs_spirv({0, 1});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {1, PsInputKind::vec4}}, ps_vars);
        auto ps_lazy = ps_spv;

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(res.remapped);
        CHECK(res.location_remap.size() == 2);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 1);
        CHECK(in_locs[ps_vars[1]] == 0);
        CHECK(validate_with_spirv_val(ps_spv, "swap", spirv_val_ok));

        // Lazy pipeline replay produces the exact same patched SPIR-V bytes without FSSM/DXBC.
        std::string replay_err;
        CHECK(apply_ps_location_remap(ps_lazy, res.location_remap, &replay_err));
        CHECK(ps_lazy == ps_spv);
    }

    // 7. Unmapped PS Input collision relocation descending from top_location, skipping %bary (vec3) and producer
    //    outputs, while leaving %bary untouched.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"COLOR", 0, 0, 2, 0xF}})}});
        // VS exports TEXCOORD0 at param 1 (plus another output at Location 28 in SPIR-V).
        // PS reads TEXCOORD0 at attr 0 (-> moves to 1), COLOR0 (unmapped) at attr 1 (collides with 1!), and %bary
        // (vec3) at Location 29. Unmapped attr 1 must skip 29 (%bary) and 28 (VS output) -> land at 27.
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 1}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 2, 1}});
        const auto vs_spv = build_vs_spirv({1, 28});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv(
            {{0, PsInputKind::vec4}, {1, PsInputKind::vec4}, {29, PsInputKind::bary_vec3}}, ps_vars);
        auto ps_lazy = ps_spv;

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv, 29);
        CHECK(res.ok);
        CHECK(res.remapped);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 1);   // mapped TEXCOORD0: 0 -> 1
        CHECK(in_locs[ps_vars[1]] == 27);  // unmapped COLOR0: 1 -> 27 (skipped 29 %bary & 28 VS output)
        CHECK(in_locs[ps_vars[2]] == 29);  // %bary vec3 untouched!
        CHECK(validate_with_spirv_val(ps_spv, "relocate_bary", spirv_val_ok));

        std::string replay_err;
        CHECK(apply_ps_location_remap(ps_lazy, res.location_remap, &replay_err));
        CHECK(ps_lazy == ps_spv);
    }

    // 7b. Collision with pinned %bary (vec3): if a mapped attr targets %bary's Location, reject safely.
    {
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 2}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}});
        const auto vs_spv = build_vs_spirv({2});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {2, PsInputKind::bary_vec3}}, ps_vars);
        const auto ps_orig = ps_spv;

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_fssm, vs_fssm, vs_spv, ps_fssm, ps_fssm, ps_spv);
        CHECK(!res.ok);
        CHECK(res.non_injective);
        CHECK(!res.remapped);
        CHECK(ps_spv == ps_orig);
    }

    // 8. Both plain vec4 AND PerVertexKHR vec4[3] PS inputs remapped cleanly with PerVertexKHR preserved.
    {
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 0, 2}, {6, 1, 3}});
        const auto ps_fssm = build_ps_fssm({{6, 0, 0}, {6, 1, 1}});
        const auto vs_spv = build_vs_spirv({2, 3});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {1, PsInputKind::per_vertex_vec4_3}}, ps_vars);

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_fssm, vs_fssm, vs_spv, ps_fssm, ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(res.remapped);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 2);
        CHECK(in_locs[ps_vars[1]] == 3);
        CHECK(pv.count(ps_vars[1]) == 1);
        CHECK(pv.count(ps_vars[0]) == 0);
        CHECK(validate_with_spirv_val(ps_spv, "per_vertex", spirv_val_ok));
    }

    // 9. Non-injective mapping: two distinct declared PS Input vars map to the same target Location -> safely rejected.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"TEXCOORD", 0, 0, 2, 0xF}})}});
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 2}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 2, 1}});
        const auto vs_spv = build_vs_spirv({2});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {1, PsInputKind::vec4}}, ps_vars);
        const auto ps_orig = ps_spv;

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv);
        CHECK(!res.ok);
        CHECK(res.non_injective);
        CHECK(!res.remapped);
        CHECK(!res.message.empty());
        CHECK(ps_spv == ps_orig);
    }

    // 10. Mesh MS -> PS with separate PSG1 per-primitive rows (0x80 bit) and 2020-compiler usage==0 && row==0 quirk.
    {
        // MS OSG1: reg 0 = SV_Position (sys=1), reg 1 = TEXCOORD0 (sys=0, unnamed by 2020 compiler!), reg 2 = TEXCOORD1.
        // MS PSG1: reg 0 = PRIMDATA0 (sys=0) -- note reg 0 overlaps OSG1 reg 0; must stay separate!
        const auto ms_dxbc = build_dxbc({
            {"OSG1", build_sig_part({{"SV_Position", 0, 1, 0, 0xF},
                                     {"TEXCOORD", 0, 0, 1, 0xF},
                                     {"TEXCOORD", 1, 0, 2, 0xF}})},
            {"PSG1", build_sig_part({{"PRIMDATA", 0, 0, 0, 0xF}})},
        });
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"PRIMDATA", 0, 0, 2, 0xF}})}});
        // Record 0: usage=0, row=0 -> param 2 (2020-compiler quirk resolves to OSG1 reg 1 = TEXCOORD0).
        // Record 1: usage=6, row=2 -> param 0 (OSG1 reg 2 = TEXCOORD1).
        // Record 2: usage=6, row=0, per_prim (0x80 | 3) -> param 3 (PSG1 reg 0 = PRIMDATA0).
        const auto ms_fssm =
            build_producer_fssm(ProducerStage::mesh, {{0, 0, 2}, {6, 2, 0}, {6, 0, std::uint8_t(0x80u | 3u)}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 2, 1}});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {1, PsInputKind::vec4}}, ps_vars);

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::mesh, ms_dxbc, ms_fssm, {}, ps_dxbc, ps_fssm, ps_spv);
        CHECK(res.ok);
        CHECK(res.remapped);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 2);  // TEXCOORD0 -> param 2 (via 2020 quirk)
        CHECK(in_locs[ps_vars[1]] == 3);  // PRIMDATA0 -> param 3 (via PSG1 + bit 7)
        CHECK(validate_with_spirv_val(ps_spv, "mesh_psg1_quirk", spirv_val_ok));
    }

    // 11. FSSM bounds / UNUSED slot bailout + remap_ps_f16_halves_entry() helper.
    {
        std::vector<FssmProducerOutput> prod_out;
        std::vector<FssmPixelInput> ps_in;
        const std::vector<std::uint8_t> bad_magic(0x100, 0);
        CHECK(!parse_fssm_producer_outputs(bad_magic, ProducerStage::vertex, prod_out));
        CHECK(!parse_fssm_pixel_inputs(bad_magic, ps_in));

        // Asking for MS slot on a VS-only blob hits UNUSED_SLOT (0xDEADBEEFDEADBEEF) cleanly.
        const auto vs_only = build_producer_fssm(ProducerStage::vertex, {{6, 1, 0}});
        CHECK(parse_fssm_producer_outputs(vs_only, ProducerStage::vertex, prod_out));
        CHECK(prod_out.size() == 1);
        CHECK(!parse_fssm_producer_outputs(vs_only, ProducerStage::mesh, prod_out));

        // count > 32 rejected cleanly.
        auto bad_count = vs_only;
        put_u32(bad_count, 0x10 + 0xB0 + 0x54 + 0x188, 33u);
        CHECK(!parse_fssm_producer_outputs(bad_count, ProducerStage::vertex, prod_out));

        // Empty FSSM -> clean no-op.
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}}, ps_vars);
        const auto ps_orig = ps_spv;
        const StageLinkResult empty_res = link_stage_varyings(ProducerStage::vertex, {}, {}, {}, {}, {}, ps_spv);
        CHECK(empty_res.ok && !empty_res.remapped && ps_spv == ps_orig);

        // remap_ps_f16_halves_entry translates attr keys -> producer params and relocated half locations.
        ShaderEntry ps_e;
        ps_e.f16_halves = {{0, {28, 29}}, {1, {26, 27}}};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> attr_to_param = {{0, 2}, {1, 0}};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> loc_remap = {{28, 25}};
        const ShaderEntry remapped = remap_ps_f16_halves_entry(ps_e, attr_to_param, loc_remap);
        CHECK(remapped.f16_halves.size() == 2);
        CHECK(remapped.f16_halves.at(2) == (std::array<std::uint32_t, 2>{25, 29}));
        CHECK(remapped.f16_halves.at(0) == (std::array<std::uint32_t, 2>{26, 27}));

        // Unmapped attr A < B must not block mapped B -> A; non-colliding unmapped entries stay intact.
        ShaderEntry ps_e2;
        ps_e2.f16_halves = {{0, {28, 29}}, {1, {26, 27}}, {3, {24, 25}}};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> attr_to_param2 = {{1, 0}};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> loc_remap2 = {{26, 22}, {24, 20}};
        const ShaderEntry remapped2 = remap_ps_f16_halves_entry(ps_e2, attr_to_param2, loc_remap2);
        CHECK(remapped2.f16_halves.size() == 2);
        CHECK(remapped2.f16_halves.at(0) == (std::array<std::uint32_t, 2>{22, 27}));
        CHECK(remapped2.f16_halves.at(3) == (std::array<std::uint32_t, 2>{20, 25}));
    }

    // 12. Unmapped PS Input at a Location exported by an unrelated producer param (not in target_owner) must relocate
    //     so it never accidentally reads that unrelated producer output.
    {
        const auto vs_dxbc = build_dxbc({{"OSG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"NORMAL", 0, 0, 2, 0xF}})}});
        const auto ps_dxbc = build_dxbc({{"ISG1", build_sig_part({{"TEXCOORD", 0, 0, 1, 0xF},
                                                                  {"COLOR", 0, 0, 2, 0xF}})}});
        // VS exports TEXCOORD0 at param 1 and NORMAL0 at param 2.
        // PS reads TEXCOORD0 at attr 0 (-> moves to 1) and unmapped COLOR0 at attr 2 (not in target_owner {1},
        // but collides with VS prod_recs param 2!). Unmapped COLOR0 must relocate to top_location (29).
        const auto vs_fssm = build_producer_fssm(ProducerStage::vertex, {{6, 1, 1}, {6, 2, 2}});
        const auto ps_fssm = build_ps_fssm({{6, 1, 0}, {6, 2, 2}});
        const auto vs_spv = build_vs_spirv({1, 2});
        std::vector<std::uint32_t> ps_vars;
        auto ps_spv = build_ps_spirv({{0, PsInputKind::vec4}, {2, PsInputKind::vec4}}, ps_vars);
        auto ps_lazy = ps_spv;

        const StageLinkResult res =
            link_stage_varyings(ProducerStage::vertex, vs_dxbc, vs_fssm, vs_spv, ps_dxbc, ps_fssm, ps_spv, 29);
        CHECK(res.ok);
        CHECK(res.remapped);

        std::map<std::uint32_t, std::uint32_t> in_locs, out_locs;
        std::set<std::uint32_t> pv;
        CHECK(inspect_ps_locations(ps_spv, in_locs, out_locs, pv));
        CHECK(in_locs[ps_vars[0]] == 1);   // mapped TEXCOORD0: 0 -> 1
        CHECK(in_locs[ps_vars[1]] == 29);  // unmapped COLOR0: 2 -> 29 (relocated away from VS NORMAL0 at param 2)
        CHECK(validate_with_spirv_val(ps_spv, "relocate_prod_param", spirv_val_ok));

        std::string replay_err;
        CHECK(apply_ps_location_remap(ps_lazy, res.location_remap, &replay_err));
        CHECK(ps_lazy == ps_spv);
    }

    std::printf("spirv_stage_link_test: all checks passed (spirv-val=%s)\n", spirv_val_ok ? "enabled" : "unavailable");
    return 0;
}
