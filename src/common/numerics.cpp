// Numerics modes: parsing, capability table, precise-mode KV decisions (see include/whirl/numerics.h).
// SPDX-License-Identifier: Apache-2.0

#include "whirl/numerics.h"

#include "whirl/dump.h"
#include "whirl/kernels_abi.h"  // feat026-moep: kMoepGu / kMoepDn variant names, v0251-a7port kMoepDefault
#include "whirl/small_helpers.h"  // lowerAscii (arch025-N6, lane 1 leg 11)

#include <algorithm>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <utility>

namespace whirl::numerics {

namespace {

struct ItemInfo {
    const char* name;
    const char* desc;
};
constexpr std::array<ItemInfo, n_items> k_items = {{
    {"fp8", "MXFP4 dense prefill GEMMs with fp8 activations"},
    {"moefp8", "MoE expert prefill GEMMs with fp8 activations"},
    {"gdnwmma", "f16-WMMA DeltaNet prefill chunks"},
    {"h16", "f16 FFN / DeltaNet GEMM outputs"},
    {"kvq8", "q8h KV (dense models; MoE models on the Radeon 8060S)"},
    {"specsample", "race-coupled sampled MTP drafts (temperature > 0)"},
    {"kvq4", "4-bit KV"},
    {"relaxacc", "relaxed speculative acceptance"},
    {"headq", "low-bit output head in decode"},
    {"moeskip", "skip low-weight MoE experts"},
    {"a8", "int8 activations for K-quant prefill (W4A8)"},
    {"a4", "int4 activations for prefill (W4A4)"},
    {"ngram4", "4-bit n-gram table file"},
}};

// v0252-headq: the plan note of headq (no parenthesis or semicolon: tests cut an item entry at its closing one and the
// plan line joins its sections with "; ")
constexpr const char* k_headq_note = "Q4_K copy of the Q6_K output head for the decode and verify logits, draft head unchanged";

constexpr const char* k_q8dec = "q8dec (int8 activations in the decode / verify GEMV, as llama.cpp's q8_1)";
constexpr const char* k_f16dec = "f16 decode / verify activations into the f16 GEMM, f32 accumulation (no int8)";

std::string trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return std::string(s);
}

std::uint32_t parseItems(std::string_view list) {
    std::uint32_t m = 0;
    std::size_t p = 0;
    while (p <= list.size()) {
        std::size_t e = list.find(',', p);
        if (e == std::string_view::npos) e = list.size();
        const std::string t = lowerAscii(trim(list.substr(p, e - p)));
        if (!t.empty()) {
            if (t == "all") m |= balance_items | fast_only_items;
            else if (t == "balance" || t == "balanced") m |= balance_items;
            else if (t == "q8dec") {
                // always on (listed for completeness)
            } else if (auto it = itemFromName(t)) m |= bit(*it);
            else {
                std::string known;
                for (const ItemInfo& ii : k_items) known += (known.empty() ? "" : ", ") + std::string(ii.name);
                throw std::invalid_argument(std::format("unknown numerics item '{}' (items: {})", t, known));
            }
        }
        p = e + 1;
    }
    return m;
}

void jsonStr(std::string& b, std::string_view s) {
    b += '"';
    for (char c : s) {
        if (c == '"' || c == '\\') {
            b += '\\';
            b += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            b += std::format("\\u{:04x}", static_cast<unsigned>(static_cast<unsigned char>(c)));
        } else {
            b += c;
        }
    }
    b += '"';
}

double gib(std::uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); }

}  // namespace

const char* modeName(Mode m) {
    switch (m) {
        case Mode::precise: return "precise";
        case Mode::balance: return "balance";
        case Mode::fast: return "fast";
    }
    return "precise";
}

const char* itemName(Item it) { return k_items[static_cast<std::size_t>(it)].name; }
const char* itemDesc(Item it) { return k_items[static_cast<std::size_t>(it)].desc; }

std::optional<Item> itemFromName(std::string_view s) {
    for (std::size_t i = 0; i < n_items; ++i)
        if (s == k_items[i].name) return static_cast<Item>(i);
    return std::nullopt;
}

Request parseMode(std::string_view spec, std::string source) {
    const std::string s = trim(spec);
    std::string name = s, items;
    if (const std::size_t c = s.find_first_of(":="); c != std::string::npos) {
        name = s.substr(0, c);
        items = s.substr(c + 1);
    }
    name = lowerAscii(trim(name));
    Request r;
    r.source = std::move(source);
    if (name == "precise") r.mode = Mode::precise;
    else if (name == "balance" || name == "balanced" || name.empty() || name == "default") r.mode = Mode::balance;
    else if (name == "fast") r.mode = Mode::fast;
    else throw std::invalid_argument(std::format("unknown numerics mode '{}' (precise, balance or fast)", name));
    if (r.mode == Mode::precise) {
        if (!trim(items).empty()) throw std::invalid_argument("precise mode takes no item list (precise has no lossy items)");
        return r;
    }
    if (trim(items).empty()) {
        // v0252-f5: a plain --fast leaves out the opt-in items (fast_optin_items: moeskip; plan() adds them by the per-card
        // fast default rule, Target::moeskip_default)
        r.items = r.mode == Mode::balance ? balance_items : (balance_items | (fast_only_items & ~fast_optin_items));
    } else {
        r.items = parseItems(items);
        r.custom = true;
        if (r.mode == Mode::balance && (r.items & fast_only_items) != 0)
            throw std::invalid_argument(
                "balance mode takes balance items only (fp8, moefp8, gdnwmma, h16, kvq8, specsample); use --fast=... for the others");
    }
    return r;
}

bool modeFlag(std::string_view arg, std::string* spec, bool* takes_next) {
    *takes_next = false;
    if (arg == "--precise") {
        *spec = "precise";
        return true;
    }
    for (std::string_view f : {std::string_view("--balance"), std::string_view("--balanced"), std::string_view("--fast")}) {
        if (arg == f) {
            *spec = std::string(f.substr(2));
            return true;
        }
        if (arg.size() > f.size() && arg.substr(0, f.size()) == f && arg[f.size()] == '=') {
            *spec = std::string(f.substr(2)) + ":" + std::string(arg.substr(f.size() + 1));
            return true;
        }
    }
    if (arg == "--mode") {
        *takes_next = true;
        return true;
    }
    if (arg.size() > 7 && arg.substr(0, 7) == "--mode=") {
        *spec = std::string(arg.substr(7));
        return true;
    }
    return false;
}

Request resolve(std::optional<std::string> cli_spec, std::optional<std::string> env_mode) {
    if (cli_spec) return parseMode(*cli_spec, "command line");
    if (env_mode && !trim(*env_mode).empty()) return parseMode(*env_mode, "WHIRL_MODE");
    return parseMode("balance", "default");  // no flag: balance (precise and fast are opt-in)
}

Request forModel(const Request& r, bool moe) {
    Request o = r;
    if (moe && r.mode == Mode::balance && !r.custom) {
        o.moved |= o.items & moe_fast_items;
        o.items &= ~moe_fast_items;
    }
    return o;
}

bool q8decDefault(const Request& r, [[maybe_unused]] bool moe) {
    return r.mode != Mode::precise;  // MOE-BAL-3: the same for dense and MoE models
}

// ---- arch025-N2a: per-variable overrides and the execution flags

const std::array<EnvValues::Entry, EnvValues::n_fields>& EnvValues::names() {
    using S = EnvValues;
    static const std::array<Entry, n_fields> t = {{
        {"FP8", &S::fp8},
        {"FP8_MASK", &S::fp8_mask},
        {"G8T", &S::g8t},
        {"GDN_WMMA", &S::gdn_wmma},
        {"ACT_FUSE", &S::act_fuse},
        {"GEMMH", &S::gemmh},
        {"GEMMHQ", &S::gemmhq},
        {"ATTN_KX", &S::attn_kx},
        {"ATTN_KG", &S::attn_kg},
        {"ATTN_DQF", &S::attn_dqf},
        {"ATTN_SEG", &S::attn_seg},
        {"GDN_BA", &S::gdn_ba},
        {"GDN_IN2", &S::gdn_in2},
        {"Q4_RELAXED", &S::q4_relaxed},
        {"FFN_H16", &S::ffn_h16},
        {"GDN_STRIX", &S::gdn_strix},
        {"GDN_STRIX_MIN", &S::gdn_strix_min},
        {"KV", &S::kv},
        {"Q8DEC", &S::q8dec},
        {"RELAX", &S::relax},
        {"RELAX_K", &S::relax_k},
        {"RELAX_ALPHA", &S::relax_alpha},
        {"RELAX_EPS", &S::relax_eps},
        {"RELAX_DELTA", &S::relax_delta},
        {"SPEC_SAMPLE", &S::spec_sample},
        {"MOE_FP8", &S::moe_fp8},
        {"MOE_MXW", &S::moe_mxw},
        {"MOE_WIDE", &S::moe_wide},
        {"MOE_RBF", &S::moe_rbf},
        {"MOEP_GU", &S::moep_gu},
        {"MOEP_DN", &S::moep_dn},
        {"MOEP_COMB", &S::moep_comb},
        {"MOE_RFUSE", &S::moe_rfuse},
        {"ATTN_KGVAR", &S::attn_kgvar},
        {"MOE_FUSE", &S::moe_fuse},    // v0252-c3port (feat026-moedec)
        {"GEMVH_F32", &S::gemvh_f32},  // v0252-c3port (feat026-moedec)
        {"GEMVH_GRP", &S::gemvh_grp},  // v0252-8sdec (PLAN V1-142)
        {"ATTN_WS4R", &S::attn_ws4r},  // v0252-ws4r97b (PLAN V1-87 phase 2)
        {"ATTN_LSPLIT", &S::attn_lsplit},  // v0252-l2split (PLAN V1-88)
        {"MOESKIP", &S::moeskip},  // v0252-f5
        {"ATTN_SX", &S::attn_sx},      // v0252-strixc2
        {"ATTN_I4QK", &S::attn_i4qk},  // v0252-8sfp
        {"ATTN_I4PF", &S::attn_i4pf},  // v0252-8sattn3
        {"ATTN_PFX", &S::attn_pfx},    // v0252-attnlat
        {"ATTN_SXN", &S::attn_sxn},    // v0252-attnsx
        {"MOEP_GUW", &S::moep_guw},    // v0252-8smoe
        {"MOEP_DHS", &S::moep_dhs},    // v0252-8smoe2 (C)
        {"MOEP_DNA", &S::moep_dna},    // v0252-8smoe2 (D)
        {"MOEP_FQ", &S::moep_fq},      // v0252-8smoe2 (E)
        {"DQ4_ORDER", &S::dq4_order},  // v0252-8sq4 (F8 order)
        {"DQ4_MINKEYS", &S::dq4_min_keys},  // v0252-8sq4 (F8 split)
        {"DQ4_SPLITS", &S::dq4_splits},  // v0252-8sq5 (measured split table)
        {"W4A4_SIM", &S::w4a4_sim},  // v0252-w4a4k2 (W4A4 fake-quant research arm)
        {"W4A4", &S::w4a4},          // v0252-w4a4p (product W4A4 iu4 GEMM, fast opt-in)
        {"HEADQ", &S::headq},  // v0252-headq (fast Q4_K copy of the output head)
        {"HC_XNH", &S::hc_xnh},  // v0252-qwen4-xnhdef (HC f16-xn prefill norm, per-card per-mode default)
        {"HC_DNR", &S::hc_dnr},  // v0252-qwen4-hcdnrdef (HC down split-K of a prefill mixer, per-card per-mode default)
        {"QSA_PFDEV", &S::qsa_pfdev},  // v0252-qwen4-r97c0 (device-written QSA prefill cache rows, per-card per-mode default)
        {"GEMMH16", &S::gemmh16},  // v0252-qwen4-r97gemmo (16-wave gemmh twins, per-card default, same bits)
        {"PLE_GATEP", &S::ple_gatep},  // v0252-qwen4-pleg (parallel PLE gate kernel of a prefill, per-card per-mode default)
        {"PLE_GATES", &S::ple_gates},  // v0252-qwen4-r97pleg (coalesced PLE gate kernel, same bits, per-card default)
        {"GDN_SCSPLIT", &S::gdn_scsplit},  // v0252-qwen4-8sgdnsc (strix chunked scan split over value-column groups, same bits)
        {"HC_UPOCC8S", &S::hc_upocc8s},  // v0252-qwen4-8shcupo (gfx1151 HC up GEMM with less LDS, same bits)
    }};
    return t;
}

const Raw* EnvValues::find(std::string_view name) const {
    for (const Entry& e : names())
        if (name == e.name) return &(this->*e.field);
    for (std::size_t i = 0; k_numerics_switches[i] != nullptr; ++i)
        if (name == k_numerics_switches[i]) return &switches[i];
    return nullptr;
}

Raw* EnvValues::find(std::string_view name) { return const_cast<Raw*>(static_cast<const EnvValues*>(this)->find(name)); }

const std::array<RuntimeValues::Entry, RuntimeValues::n_fields>& RuntimeValues::names() {
    using S = RuntimeValues;
    static const std::array<Entry, n_fields> t = {{
        {"FLOAT_GEMV", &S::float_gemv},
        {"DBG", &S::dbg, true},
        {"GEMV_MAX", &S::gemv_max, true},
        {"NO_GRAPH", &S::no_graph, true},
        {"NO_FUSE", &S::no_fuse},
        {"DRAFT_WINDOW", &S::draft_window},
        {"DRAFT_WINDOW_MIN", &S::draft_window_min},
        {"NAIVE_ATTN", &S::naive_attn},
        {"ATTN_WIDE", &S::attn_wide},
        {"ATTN_DQ4", &S::attn_dq4},
        {"DQ4_DYN", &S::dq4_dyn},
        {"ATTN_WS4", &S::attn_ws4},
        {"MOE_BN", &S::moe_bn},
        {"GDN_SEQ", &S::gdn_seq},
        {"GV_GROUP", &S::gv_group, true},
        {"GV_NMAX", &S::gv_nmax, true},
        {"GDN_V0", &S::gdn_v0},
        {"WIDE_VERIFY", &S::wide_verify},
        {"HEAD_CHUNK", &S::head_chunk},
    }};
    return t;
}

const std::vector<FlagInfo>& flagTable() {
    static const std::vector<FlagInfo> t = [] {
        std::vector<FlagInfo> v;
#define WHIRL_NF_INFO_B(n, key) v.push_back({#n, key, FlagKind::b, &Flags::n, nullptr, nullptr});
#define WHIRL_NF_INFO_U(n, key) v.push_back({#n, key, FlagKind::u, nullptr, &Flags::n, nullptr});
#define WHIRL_NF_INFO_F(n, key) v.push_back({#n, key, FlagKind::f, nullptr, nullptr, &Flags::n});
#define WHIRL_NF_INFO(k, n, d, key) WHIRL_NF_INFO_##k(n, key)
        WHIRL_NUMERICS_FLAGS(WHIRL_NF_INFO)
#undef WHIRL_NF_INFO
#undef WHIRL_NF_INFO_B
#undef WHIRL_NF_INFO_U
#undef WHIRL_NF_INFO_F
        return v;
    }();
    return t;
}

std::string flagValue(const Flags& fl, const FlagInfo& fi) {
    switch (fi.kind) {
        case FlagKind::b: return fl.*fi.b ? "1" : "0";
        case FlagKind::u: return std::to_string(fl.*fi.u);
        case FlagKind::f: return std::format("{:.9g}", fl.*fi.f);
    }
    return {};
}

std::string Plan::bitsKey() const {
    std::string k = std::format("mode={};", modeName(mode));
    for (const ItemState& s : items) k += std::format("{}={};", itemName(s.item), s.enabled ? 1 : 0);
    k += std::format("q8dec={};", q8dec ? 1 : 0);
    for (const FlagInfo& fi : flagTable()) k += std::format("{}={};", fi.name, flagValue(flags, fi));
    return k;
}

// v0252-w4a4k2: WHIRL_W4A4_SIM values (numerics.h)
std::optional<std::uint32_t> parseW4a4Sim(std::string_view s) {
    if (s.empty() || s == "0") return 0u;
    if (s == "1") return w4a4_sim_w | w4a4_sim_a;
    // round 2: the weight token (longest first), then the activation token
    static constexpr std::pair<std::string_view, std::uint32_t> kW[] = {{"w1e", 2u}, {"w1d", 3u}, {"w1", 1u}, {"wb", 4u}, {"w", 0u}};
    std::uint32_t v = 0;
    for (const auto& [tok, grid] : kW)
        if (s.substr(0, tok.size()) == tok) {
            v = w4a4_sim_w | (grid << w4a4_sim_grid_shift);
            s.remove_prefix(tok.size());
            break;
        }
    // round 3: the gain modifier (only after a weight token): g = per tensor, r = per output row
    if (v != 0 && !s.empty() && (s.front() == 'g' || s.front() == 'r')) {
        v |= s.front() == 'g' ? w4a4_sim_g : w4a4_sim_r;
        s.remove_prefix(1);
    }
    if (s.empty()) return v != 0 ? std::optional<std::uint32_t>(v) : std::nullopt;
    if (s == "a") return v | w4a4_sim_a;
    if (s == "am") return v | w4a4_sim_am;
    return std::nullopt;
}

// v0252-w4a4p: WHIRL_W4A4 values (numerics.h)
std::optional<std::uint32_t> parseW4a4(std::string_view s) {
    if (s.empty() || s == "0") return 0u;
    if (s == "1") return w4a4_sim_wga | w4a4_iu4;
    if (s == "2") return w4a4_sim_wga | w4a4_iu4 | w4a4_iu4_lut;  // round 2: the LUT form
    if (s == "3") return w4a4_sim_wga | w4a4_iu4 | w4a4_iu4_lut | w4a4_iu4_xreuse;  // round 2: + activation reuse per group
    if (s == "4") return w4a4_sim_wga | w4a4_iu4 | w4a4_iu4_lut | w4a4_iu4_xreuse | w4a4_iu4_wide;  // round 2b: + 256-token tile
    if (s == "5") return w4a4_sim_wga | w4a4_iu4 | w4a4_iu4_lut | w4a4_iu4_xreuse | w4a4_iu4_occ8;  // round 3: + 192-VGPR kernel
    if (s == "6") return w4a4_sim_wga | w4a4_iu4 | w4a4_iu4_lut | w4a4_iu4_xreuse | w4a4_iu4_rpipe;  // w4a4lut: + remap in the compute phase
    return std::nullopt;
}

// v0252-w4a4vram (numerics.h)
W4a4CopyPick w4a4CopyPick(std::uint64_t copy_bytes, std::optional<std::uint64_t> room) {
    W4a4CopyPick p;
    p.known = room.has_value();
    p.room = room.value_or(0);
    p.margin = w4a4_copy_margin;
    p.need = copy_bytes + w4a4_copy_margin;
    p.copy = p.known && copy_bytes != 0 && p.room >= p.need;
    return p;
}

std::string w4a4CopyPickLine(const W4a4CopyPick& p, std::uint32_t copy_digit, std::uint32_t lut_digit) {
    constexpr double g = 1024.0 * 1024.0 * 1024.0;
    const double copy = static_cast<double>(p.need - p.margin) / g, margin = static_cast<double>(p.margin) / g, need = static_cast<double>(p.need) / g;
    const std::string room_txt = p.known ? std::format("free {:.2f} GiB in GPU memory after the model and the KV pool", static_cast<double>(p.room) / g)
                                         : std::string("free memory unknown (only the server on an integrated GPU with a known carve-out measures it)");
    if (p.copy)
        return std::format("w4a4 iu4 form: copy form (WHIRL_W4A4={}: int4 weights converted once per matrix at load) - needed {:.2f} GiB of weight "
                           "copies + {:.2f} GiB margin = {:.2f} GiB, {}",
                           copy_digit, copy, margin, need, room_txt);
    return std::format("w4a4 iu4 form: LUT form (WHIRL_W4A4={}: no weight copy) - the copy form needs {:.2f} GiB of weight copies + {:.2f} GiB "
                       "margin = {:.2f} GiB, {}",
                       lut_digit, copy, margin, need, room_txt);
}

namespace {

// v0252-w4a4k2: where the W4A4 fake-quant arm may run: fast, the gfx1151 object (its kernels), a dense model with MXFP4 tensors
bool w4a4SimTaken(const Request& r, const Target& t) { return r.mode == Mode::fast && t.gfx1151 && !t.moe && t.has_mxfp4; }

// v0252-w4a4def: where the device row's WHIRL_W4A4 default applies - the same place as an explicit value, WHIRL_W4A4 not set,
// no WHIRL_W4A4_SIM research value ("0" / "" count as unset there), and a row value other than 0
bool w4a4DefaultTaken(const Request& r, const Target& t) {
    const Raw& sim = r.env.w4a4_sim;
    const bool sim_set = sim && !sim->empty() && *sim != "0";
    return w4a4SimTaken(r, t) && !r.env.w4a4 && !sim_set && t.w4a4_dense_fast_profile != 0;
}

// v0252-headq (PLAN V1-143): why the fast item headq does not apply to this target ("" = it applies). The Radeon 8060S
// only: the copy is screened there (8060S fast decode); the R9700 keeps the Q6_K head until a screen of its own (one note,
// never an error). v0252-headqmoe: dense and MoE models alike - the head is the same Q6_K tensor kind and the same
// decode / verify GEMV for both (llama.cpp qwen35.cpp:233 == qwen35moe.cpp:243; progress\v0252-headq.PRIOR_ART.md "MoE").
std::string headqWhy(const Target& t) {
    if (!t.gfx1151) return "the Q4_K output-head copy is screened on the Radeon 8060S only";
    if (!t.k_head_q4k) return "the output head is not a Q6_K head with a Q4_K requantizer in this code object";
    return std::string();
}

// "if (v) x = *v != "0"" (tune.cpp:853, :876-885, :896)
void setNe0(bool& x, const Raw& v) {
    if (v) x = *v != "0";
}
// EnvSnapshot::flag / envFlag: not set -> def, else value != "0" (loader.cpp:550-553)
bool flagOr(const Raw& v, bool def) { return v ? *v != "0" : def; }
// bug-fastonly (audit F-D): an on / off runtime switch (WHIRL_NAIVE_ATTN, NO_FUSE, FLOAT_GEMV, GDN_SEQ, NO_GRAPH) is on
// for any value but "0" and "" (was: set at all, so WHIRL_NAIVE_ATTN=0 turned the naive attention ON); the same rule as
// GV_GROUP / ATTN_WIDE here and llama.cpp ggml_cuda_env_flag (atoi(v) != 0)
// (the rule is dump::switchOnValue, whirl/dump.h: one copy with dump::switchOn, arch025-N6 lane 1 leg 7)
// cli main.cpp:345-353 envU32: std::stoul, any exception -> not set
std::optional<std::uint32_t> cliU32(const Raw& v) {
    if (!v) return std::nullopt;
    try {
        return static_cast<std::uint32_t>(std::stoul(*v));
    } catch (...) {
    }
    return std::nullopt;
}
// server_main.cpp:314-326 envU32: the whole value a number <= 0xffffffff, else def (the server logs a warning)
std::uint32_t srvU32(const Raw& v, std::uint32_t def) {
    if (!v) return def;
    try {
        std::size_t used = 0;
        const unsigned long x = std::stoul(*v, &used);
        if (used == v->size() && x <= 0xffffffffull) return static_cast<std::uint32_t>(x);
    } catch (const std::exception&) {
    }
    return def;
}

// v0251-a7pol: the plan's MoE prefill combine without WHIRL_MOEP_COMB (the gfx1151 MXFP4-expert default, else 0).
// v0252-moedf16 (PLAN V1-76): on the gfx1201 code object (R9700) with MXFP4 routed experts, a request with the balance item
// h16 (f16 intermediates: balance and fast, never precise) takes 3 = the down projection's output moe_yd stored f16 +
// moe_combine4h (ops::chooseMoe, fp8 kind); A/B by WHIRL_MOEP_COMB=0 (the f32 path) / 3.
// v0252-ornkv2 (PLAN V1-94): the gfx1151 code object (Radeon 8060S) takes 3 as well, in BALANCE with the item h16:
// gemm_moepdh_* (f16 moe_yd) + moe_combine4h on the moep GU / DN defaults (ops::chooseMoe, moep branch). Env-only screen
// on the frozen int0252 7dc6832 exe (scratch\abscreen\moedf8s, 4 ABBA rounds, KEEP): Ornith balance prefill 8k +1.00 %,
// 32k +1.14 %; with WHIRL_MOEP_DN=m64w4n128k64 on top NEAR (+0.6..+0.7 %), so the DN default stays. Precise never (f16
// intermediates are a balance item). A/B by WHIRL_MOEP_COMB=1 (the f32 moe_yd) / 3.
// v0252-b5 round 3 (PLAN V1-95 / V1-94, item (d)): the gfx1151 FAST plan takes 3 as well (fast prefill +1.05..+1.61 %
// +-0.80) - where moeskip is off: this function is the mode's combine WITHOUT moeskip; loadOverrides replaces it by
// moepCombMoeSkip when the fast plan runs moeskip (the default for MXFP4 MoE models since round 3, PLAN V1-116).
// v0252-qwen4-prefill (PLAN V1-175): the 8060S moep prefill plan's MXFP4 condition - every MoE layer, or (a mixed file,
// Target::moe_mxfp4_some) some of them: ops::chooseMoe takes the moep GEMMs per layer only where the experts are MXFP4
bool moepMx(const Target& t) { return t.moe_mxfp4 || t.moe_mxfp4_some; }

std::uint32_t moepCombDefault(const Request& r, const Target& t) {
    const bool h16 = r.has(Item::h16);
    if (t.gfx1151) {
        if (!moepMx(t)) return 0u;
        return r.mode != Mode::precise && h16 ? 3u : kernels::kMoepDefault.comb;
    }
    return t.moe_mxfp4 && h16 ? 3u : 0u;
}

// v0252-b5 round 3 (the combine rule accepted 2026-11-13, PLAN V1-116): the combine of a fast plan that runs moeskip when
// WHIRL_MOEP_COMB is not set = the card's non-f16 one (gfx1151 MXFP4 experts: kMoepDefault.comb = 1; gfx1201: 0), because
// ops::chooseMoe (skipOk) refuses the moeskip prefill path with the f16 moe_yd combines (pl.ydh: 3 / 4) and with the fused
// one. An explicit WHIRL_MOEP_COMB wins (with 3 the decode skips and the prefill does not: the screen's other arm).
// v0252-8smoe (A, PLAN V1-95): the family's row device::Profile::moep_comb_fast_skip (Target::moep_comb_fast_skip_profile)
// replaces it where set: the gfx1151 row is 5, the atomic scatter fused into the down projection (skipOk takes the moeskip
// prefill path with it; fast only, as this function is reached only by a fast plan running moeskip). WHIRL_MOEP_COMB=1 is
// the 0.2.5.1 arm.
std::uint32_t moepCombMoeSkip(const Target& t) {
    if (t.moe_mxfp4 && t.moep_comb_fast_skip_profile != 0) return t.moep_comb_fast_skip_profile;
    return t.gfx1151 && t.moe_mxfp4 ? kernels::kMoepDefault.comb : 0u;
}

// loader.cpp:548-553 and :743, then tune.cpp:850-914 (before the numerics block)
void loadFlags(const Request& r, const Target& t, Flags& F) {
    const EnvValues& e = r.env;
    // loader.cpp:743 (fp8_prefill) and :550-553 (arch025-N2b-r2: numerics::loaderFlags, which Model::load also applies)
    numerics::loaderFlags(r, F);
    // v0251-a7port: the Radeon 8060S MoE prefill expert GEMMs (feat026-moep) by default on the gfx1151 code object with
    // MXFP4 routed experts, every mode (bit-identical: kt moemx, golden); ops::chooseMoe still needs the kernels in the
    // code object and falls back to the fused_gu path without them. Everything else: off, as before.
    if (t.gfx1151 && moepMx(t)) {
        F.moep_gu = static_cast<std::uint32_t>(kernels::kMoepDefault.gu) + 1;
        F.moep_dn = static_cast<std::uint32_t>(kernels::kMoepDefault.dn) + 1;
    }
    // the combine default of every card (gfx1151: kMoepDefault.comb, v0252-ornkv2 / v0252-b5 3 in balance and fast with the
    // item h16; v0252-moedf16 gfx1201: 3 with the item h16, else 0); loadOverrides: the non-f16 one where fast runs moeskip
    F.moep_comb = moepCombDefault(r, t);
    // feat026-moep (was loader.cpp, envGet): WHIRL_MOEP_GU / _DN name a variant (index + 1); any other value ("0", "",
    // an unknown name) is off; WHIRL_MOEP_COMB by std::strtoul (unparsable = 0 = moe_combine)
    if (e.moep_gu) {
        F.moep_gu = 0;
        for (int i = 0; i < kernels::kMoepGuN; ++i)
            if (*e.moep_gu == kernels::kMoepGu[i].name) F.moep_gu = static_cast<std::uint32_t>(i) + 1;
    }
    if (e.moep_dn) {
        F.moep_dn = 0;
        for (int i = 0; i < kernels::kMoepDnN; ++i)
            if (*e.moep_dn == kernels::kMoepDn[i].name) F.moep_dn = static_cast<std::uint32_t>(i) + 1;
    }
    if (e.moep_comb) F.moep_comb = static_cast<std::uint32_t>(std::strtoul(e.moep_comb->c_str(), nullptr, 10));
    // v0252-8smoe (B, PLAN V1-147): the routing-aware wide gate + up tile (device::Profile::moep_guw) in balance / fast on the
    // card's moep plan (gfx1151, MXFP4 routed experts); ops::chooseMoe takes it per forward from bn tokens per expert. Every
    // moep gate + up variant stores the same bits (kt moemx), so WHIRL_MOEP_GUW names a variant in any mode ("0", "" or an
    // unknown name = off), as WHIRL_MOEP_GU does
    if (t.gfx1151 && moepMx(t) && r.mode != Mode::precise) F.moep_guw = t.moep_guw_profile;
    if (e.moep_guw) {
        F.moep_guw = 0;
        for (int i = 0; i < kernels::kMoepGuN; ++i)
            if (*e.moep_guw == kernels::kMoepGu[i].name) F.moep_guw = static_cast<std::uint32_t>(i) + 1;
    }
    // v0252-8smoe2 (PLAN V1-147): the card's row on the moep plan (gfx1151, MXFP4 routed experts). v0252-8sflip: C and E are
    // the gfx1151 default (device::Profile rows on; gfx1201 off: no moep kernels there). E moep_fq (the fused-dequant twins,
    // same bits as the kernels they replace) in EVERY mode - screens 8smoe2-e / -ec-bands (balance / fast KEEP, balance hash
    // same) and 8smoe2-e-precise (precise pp 2048 +9.47 % +-1.49, 8192 +6.22 % +-1.59, 32768 +4.50 % +-1.35, output hash
    // same 6 of 6). C moep_dhs where the f16 epilogue (gemm_moepdh, pl.ydh) can run: balance / fast (COMB 3 with the item
    // h16; fast runs it only without moeskip); precise never stores f16 expert outputs, so its row is not applied there.
    // D moep_dna in fast (COMB 5 is fast-only; row 0 = opt-in, screen OPEN). The variables override the row in any mode, as
    // WHIRL_MOEP_GUW: MOEP_DHS / MOEP_FQ "0" / "" = off (the previous kernels: the reference arm of later screens), any
    // other value on; MOEP_DNA a kMoepDn name ("0", "", unknown = off). ops::chooseMoe uses each only where its kernel
    // exists and its path is taken.
    if (t.gfx1151 && moepMx(t)) {
        F.moep_fq = t.moep_fq_profile;
        if (r.mode != Mode::precise) F.moep_dhs = t.moep_dhs_profile;
    }
    if (t.gfx1151 && moepMx(t) && r.mode == Mode::fast) F.moep_dna = t.moep_dna_profile;
    auto onOff = [](const Raw& v) { return !v->empty() && *v != "0"; };
    if (e.moep_dhs) F.moep_dhs = onOff(e.moep_dhs);
    if (e.moep_fq) F.moep_fq = onOff(e.moep_fq);
    if (e.moep_dna) {
        F.moep_dna = 0;
        for (int i = 0; i < kernels::kMoepDnN; ++i)
            if (*e.moep_dna == kernels::kMoepDn[i].name) F.moep_dna = static_cast<std::uint32_t>(i) + 1;
    }
    // v0252-8sq4 (PLAN V1-140 / V1-109, F8), fast only (q4 KV exists only there; precise / balance keep false / 0 and ignore
    // the variables): the card's rows (device::Profile attn_dq4_row_order / dq4_min_keys, opt-in), then WHIRL_DQ4_ORDER ("0" /
    // "" off, any other value on) and WHIRL_DQ4_MINKEYS (a whole decimal 1 .. 1048576 = the keys-per-split target; "0", ""
    // or anything else = 0 = today's rule). ops::chooseAttnDecode uses them only on the attn_dq4 path.
    if (r.mode == Mode::fast) {
        F.dq4_order = t.dq4_order_profile;
        F.dq4_min_keys = t.dq4_min_keys_profile;
        if (e.dq4_order) F.dq4_order = onOff(e.dq4_order);
        if (e.dq4_min_keys) F.dq4_min_keys = parseDq4MinKeys(*e.dq4_min_keys);
        // v0252-8sq5 (PLAN V1-109): the q4 decode split count from the profile's measured table (auto); WHIRL_DQ4_SPLITS =
        // auto / 0 (today's rule ops::dq4Splits: the screen's A arm) / 1..256; an invalid value keeps auto (noted below)
        F.dq4_splits = kDq4SplitsAuto;
        if (e.dq4_splits)
            if (const std::optional<std::uint32_t> v = parseDq4Splits(*e.dq4_splits)) F.dq4_splits = *v;
    }
    // v0251-a11port (feat026-router): the fused MoE router by default for MoE models, every mode (bit-identical to
    // moe_logits_f32 + moe_topk: kt moemx, golden); 0.2.5.1 on the gfx1151 code object (Radeon 8060S), v0252-c5port also
    // on the gfx1201 one (R9700): both kernel sets carry it, so the default no longer depends on the card (llama.cpp's
    // topk-moe fusion is chosen the same way: by shape, on every arch). WHIRL_MOE_RFUSE overrides it by the loader's
    // envFlag rule ("0" = off = the 0.2.5 path, any other value on). ops::chooseMoe still needs the kernel in the code
    // object and the shape (else moe_logits_f32 + moe_topk).
    F.moe_rfuse = flagOr(e.moe_rfuse, t.moe);
    // v0252-c3port (feat026-moedec-p25 0ae5530: WHIRL_MOE_FUSE / WHIRL_GEMVH_F32, the envFlag rule): the fused precise MoE
    // decode launch and gemvh on f32 input (bitwise switches, class B; only the gfx1201 code object has the kernels:
    // ops::chooseMoeFuse / ops::gemvhF32 keep the old path elsewhere). v0252-c3bdef (PLAN V1-36; q7 9505 c3bgold=ok, q7 9507
    // screen KEEP, Ornith precise decode plain +4.26 % / MTP +5.93 %, hash diffs 0): moe_fuse is the default on the gfx1201
    // code object (R9700) for MoE models, every mode (ops::chooseMoeFuse takes it only on the precise f32 decode chain);
    // off on dense models and on the gfx1151 one (8060S: no moe_gus*_f kernels, the 0.2.5.1 plan). gemvh_f32 stays off
    // everywhere (C3 screen: Swift -10 %). WHIRL_MOE_FUSE=0 / any other value overrides it (the loader's envFlag rule).
    F.moe_fuse = flagOr(e.moe_fuse, !t.gfx1151 && t.moe);
    F.gemvh_f32 = flagOr(e.gemvh_f32, false);
    // v0252-8sdec (PLAN V1-142): the precise grouped gemvh, default on dense models where the device profile says so
    // (v0252-8sgrp: the gfx1151 row); bitwise (same per-tile kernel body). v0252-8sgrp: the profile default is precise only
    // (the screened cell): balance / fast plans keep it off (their bitsKey does not move); WHIRL_GEMVH_GRP still sets it in
    // every mode by the envFlag rule ("0" off, any other value on); MoE models off (Ornith not screened)
    F.gemvh_grp = flagOr(e.gemvh_grp, t.gemvh_grp_profile && !t.moe && r.mode == Mode::precise);
    // tune.cpp:852-861
    if (e.fp8) F.fp8_prefill = *e.fp8 != "0";
    if (e.fp8 && *e.fp8 == "0") F.moe_fp8 = false;
    if (e.fp8_mask) {
        try {
            F.fp8_mask = static_cast<std::uint8_t>(std::stoul(*e.fp8_mask, nullptr, 0));
        } catch (...) {
            F.fp8_mask = 7;
        }
    }
    // tune.cpp:862-870: g8t was set by Model::useTiledFp8 under this condition (arch025-N2b: decided here; Model::hasTiledFp8 = t.k_gemm8t)
    if (t.has_mxfp4 && flagOr(e.g8t, true) && F.fp8_prefill && t.k_gemm8 && t.k_gemm8t) F.g8t = true;
    // tune.cpp:873-897
    const bool dense_q = !t.has_mxfp4 && !t.moe && !t.gfx1151;
    F.gdn_wmma = (t.has_mxfp4 || dense_q) && r.has(Item::gdnwmma);
    setNe0(F.gdn_wmma, e.gdn_wmma);
    setNe0(F.act_fuse, e.act_fuse);
    setNe0(F.gemmh_on, e.gemmh);
    setNe0(F.gemmhq_on, e.gemmhq);
    setNe0(F.attn_kx_on, e.attn_kx);
    setNe0(F.attn_kg_on, e.attn_kg);
    // v0252-c1port (feat026-attnkg97 / -97k): 1 = attn_kgv, 3 = attn_kgk (both designed bit-identical: class B, every
    // mode), 0 = the shipped attn_kg (var 2 attn_kgw is not ported). v0252-c1acc (REVIEW-v0252-c1 C-1 / C-3): the default
    // is "auto" on the gfx1201 code object (ops::kAttnKgAuto: var 3 only on the measured NP x KV paths) and 0 on the
    // gfx1151 one; WHIRL_ATTN_KGVAR = auto / 0 / 1 / 3 overrides it, any other value keeps the default (loadOverrides
    // notes it once in Plan::ignored instead of silently turning the variant off)
    F.attn_kg_var = t.gfx1151 ? 0u : kAttnKgVarAuto;
    if (e.attn_kgvar)
        if (const std::optional<std::uint32_t> v = parseKgVar(*e.attn_kgvar)) F.attn_kg_var = *v;
    // v0252-ws4r97b (PLAN V1-87 phase 2): the gfx1201 attn_ws4r variant (class B, every mode): auto on every card (the device
    // profile rows decide: gfx1201 q8 / q8h -> b, f16 -> plain; gfx1151 off); WHIRL_ATTN_WS4R = auto / 0 / 1 / 2 overrides it,
    // any other value keeps auto (loadOverrides notes it once in Plan::ignored)
    F.attn_ws4r = kAttnWs4rAuto;
    if (e.attn_ws4r)
        if (const std::optional<std::uint32_t> v = parseWs4r(*e.attn_ws4r)) F.attn_ws4r = *v;
    // v0252-l2split (PLAN V1-88): the decode / verify attention split count by machine fill (ops::lsplitCount) changes the
    // split partition and so the f32 combine order: by MODE, precise never (0 = today's split, bit-identical; WHIRL_ATTN_LSPLIT
    // ignored there, loadOverrides notes it), balance / fast auto (device::Profile::attn_lsplit_blocks); WHIRL_ATTN_LSPLIT =
    // auto / 0..4096 overrides it in balance / fast, any other value keeps auto (loadOverrides notes it)
    F.attn_lsplit = r.mode == Mode::precise ? 0u : kAttnLsplitAuto;
    if (r.mode != Mode::precise && e.attn_lsplit)
        if (const std::optional<std::uint32_t> v = parseLsplit(*e.attn_lsplit)) F.attn_lsplit = *v;
    setNe0(F.attn_dqf_on, e.attn_dqf);
    if (e.attn_seg) F.attn_seg = static_cast<std::uint32_t>(std::strtoul(e.attn_seg->c_str(), nullptr, 10)) / 256 * 256;
    setNe0(F.gdn_ba_on, e.gdn_ba);
    setNe0(F.gdn_in2_on, e.gdn_in2);
    F.ffn_h16 = (t.has_mxfp4 || dense_q) && r.has(Item::h16);
    if (e.q4_relaxed && *e.q4_relaxed != "0") {
        F.gdn_wmma = true;
        F.ffn_h16 = true;
    }
    setNe0(F.ffn_h16, e.ffn_h16);
    F.h16_dq = F.ffn_h16 && dense_q;
    // tune.cpp:905-914 (m.gdn_chunked is true at tune time: WHIRL_GDN_SEQ is a front-end knob applied after loadOrTune)
    F.gdn_strix = false;
    if ((!e.gdn_strix || *e.gdn_strix != "0") && t.strix_profile && t.k_gdn_sx && F.gdn_chunked && (t.has_mxfp4 || !t.moe) &&
        r.has(Item::gdnwmma) && t.gdn_strix_shape) {
        F.gdn_strix = true;
        if (e.gdn_strix_min)
            F.gdn_strix_min = static_cast<std::uint32_t>(std::max<unsigned long>(32, std::strtoul(e.gdn_strix_min->c_str(), nullptr, 10)));
    }
    // v0252-strixc2 (PLAN V1-09): the gfx1151 balance prefill attention attn_sx (strix-llama.cpp fattn-rdna35: GQA-packed
    // columns, split-D scores, lazy rescale; f32 scores / O / row sums, f16 P) - not bitwise, so balance only, under its
    // item h16 (f16 intermediates); precise and fast never (fast keeps its own path). The device row decides
    // (device::Profile::attn_sx_balance, like gdn_strix); ops::chooseAttnPrefill still needs the kernel and the shape.
    // Like h16 itself on this GPU ("MXFP4 models only"), only for models with MXFP4 tensors (the product models).
    // WHIRL_ATTN_SX=0 turns it off (A/B arm); other values change nothing (loadOverrides notes them in precise / fast).
    // v0252-b5 round 3, item (h): the DEFAULT was the MoE class only (Ornith screen KEEP: balance long prefill +1.60 % +-0.63 /
    // +1.37 % +-1.25). v0252-swattn (PLAN V1-148): dense models too where the row says so (device::Profile::attn_sx_dense, the
    // 8060S; Swift screen swattn-sx KEEP: balance server pp98304 +0.53 % +-0.38; the per-chunk gate then gives attn_sxn2 up to
    // attn_sxn_kv_max keys and attn_sx2 deeper).
    // WHIRL_ATTN_SX=1 forces it on wherever it may run (a dense model too: the arm of that screen), =0 forces the old kernel.
    const bool sx_can = r.mode == Mode::balance && t.attn_sx_profile && t.has_mxfp4 && r.has(Item::h16);
    const bool sx_default = t.moe || t.attn_sx_dense_profile;
    const bool sx_on = e.attn_sx && *e.attn_sx == "1" ? true : sx_default;
    F.attn_sx = sx_can && sx_on && !(e.attn_sx && *e.attn_sx == "0");
    // v0252-8sfp (PLAN V1-144): the FAST gfx1151 prefill attention with int4 Q.K^T (attn_prefill_wmma_i4 / _s_i4 on
    // v_wmma_i32_16x16x16_iu4, 2x the f16 WMMA rate on this card; per-row int4 query / key scales, kernels/shared/attn_i4qk.h).
    // Changes the output, so fast only (the mode standard: 4-bit-level quality); precise / balance never. The device row
    // decides (device::Profile::attn_i4qk_fast); models with MXFP4 tensors only (the product models, like h16 here);
    // ops::chooseAttnPrefill still needs both kernels and the KG-3 copy path. WHIRL_ATTN_I4QK=0 turns it off (A/B arm).
    F.attn_i4qk = r.mode == Mode::fast && t.attn_i4qk_profile && t.has_mxfp4 && !(e.attn_i4qk && *e.attn_i4qk == "0");
    // v0252-8sattn3 (PLAN V1-148): the second int4 form (attn_prefill_wmma_i4p / _s_i4p: int4 Q codes in LDS + K / V register
    // prefetch; bit-identical to the int4 kernels), only where attn_i4qk is on (fast, gfx1151 row, MXFP4) - so precise /
    // balance and the R9700 never take it. The card's row (device::Profile::attn_i4_qlds_pf, opt-in), then WHIRL_ATTN_I4PF
    // ("0" / "" off, any other value on: the WHIRL_DQ4_ORDER rule). ops::chooseAttnPrefill still needs both i4p kernels.
    if (F.attn_i4qk) F.attn_i4pf = e.attn_i4pf ? !e.attn_i4pf->empty() && *e.attn_i4pf != "0" : t.attn_i4pf_profile;
    // v0252-w4a4k2 (PLAN V1-144, kill-screen K2): the W4A4 fake-quant research arm of the dense prefill GEMM (WHIRL_W4A4_SIM,
    // parseW4a4Sim): changes the output at 4-bit level, so fast only; only the gfx1151 object has its kernels (8060S) and only
    // the dense MXFP4 path is simulated (no MoE expert path): precise / balance / the R9700 / MoE models never take it
    // (loadOverrides notes it). Default off everywhere.
    if (w4a4SimTaken(r, t) && e.w4a4_sim)
        if (const std::optional<std::uint32_t> v = parseW4a4Sim(*e.w4a4_sim)) F.w4a4_sim = *v;
    // v0252-w4a4p (PLAN V1-144 round 1): WHIRL_W4A4=1, the PRODUCT W4A4 iu4 GEMM, where the arm may run (same rule: fast,
    // gfx1151, dense MXFP4); it replaces any WHIRL_W4A4_SIM value by its reference arm wga + the iu4 bit (loadOverrides notes it)
    if (w4a4SimTaken(r, t) && e.w4a4)
        if (const std::optional<std::uint32_t> v = parseW4a4(*e.w4a4); v && *v != 0) F.w4a4_sim = *v;
    // v0252-w4a4def (PLAN V1-144): WHIRL_W4A4 UNSET -> the device row's value (device::Profile::w4a4_dense_fast; the gfx1151
    // row 3 = the copy-free LUT form + activation reuse), under exactly the rule of an explicit value (fast, gfx1151, dense
    // MXFP4) and only when no WHIRL_W4A4_SIM research value is set (an explicit arm wins over a default). "0" / "" = off.
    // v0252-w4a4vram (PLAN V1-144): the row's copy-form digit instead (device::Profile::w4a4_dense_fast_copy, the gfx1151 row 1 =
    // the converted int4 copy) when the load measured room for the copy and its margin (w4a4CopyPick); else the row value above.
    if (w4a4DefaultTaken(r, t)) {
        std::uint32_t digit = t.w4a4_dense_fast_profile;
        if (t.w4a4_copy_profile != 0 && w4a4CopyPick(t.w4a4_copy_bytes, t.w4a4_copy_room).copy) digit = t.w4a4_copy_profile;
        if (const std::optional<std::uint32_t> v = parseW4a4(std::to_string(digit))) F.w4a4_sim = *v;
    }
    // v0252-attnlat (PLAN V1-148): the f16 prefill attention with all 13 K / V loads of a 32-key step in one clause
    // (attn_pfx_f16r, bit-identical to attn_prefill_wmma), in EVERY mode (same bits: precise reads the f16 cache, balance /
    // fast the one-range KG-3 copy). The card's row (device::Profile::attn_pfx_f16r, opt-in: off on both rows), then
    // WHIRL_ATTN_PFX ("0" / "" off, any other value on: the WHIRL_DQ4_ORDER rule). ops::chooseAttnPrefill still needs the
    // kernel (gfx1151 object only) and a K / V buffer below 4 GiB (32-bit byte offsets; ops::attnPfxPick).
    F.attn_pfx = e.attn_pfx ? !e.attn_pfx->empty() && *e.attn_pfx != "0" : t.attn_pfx_profile;
    // v0252-attnsx (PLAN V1-148): attn_sxn<NP> (attn_sx<NP> without the key < kv_end select at the K / V load; same bits) only
    // where attn_sx is on (balance, gfx1151 row). The card's row (device::Profile::attn_sx_nosel: on in the gfx1151 row since round 5),
    // then WHIRL_ATTN_SXN ("0" / "" off, any other value on). ops::attnSxFor still needs the attn_sxn kernel of that NP.
    if (F.attn_sx) F.attn_sxn = e.attn_sxn ? !e.attn_sxn->empty() && *e.attn_sxn != "0" : t.attn_sxn_profile;
    // v0252-qwen4-xnhdef (PLAN V1-169): the HC mixer norm of a prefill keeps xn only as f16 (hc_comb_norm_v4xh + the f16-xn up
    // kernel; Context::hcNormLaunch). xn as an f16 intermediate = the balance item h16, so balance / fast only and only with
    // h16; precise never. Default = the card's per-mode row (device::Profile::hc_xnh_balance / _fast: since v0252-qwen4-x16cap on in
    // balance and fast on both cards - the screens are in device_profile.h); WHIRL_HC_XNH=1 forces it on, =0 off,
    // any other value keeps the default. Needs the HC mixer and the kernels (Target::k_hc_xnh).
    if (r.mode != Mode::precise && t.k_hc_xnh && r.has(Item::h16)) {
        const bool def = r.mode == Mode::balance ? t.hc_xnh_balance : t.hc_xnh_fast;
        F.hc_xnh = e.hc_xnh && *e.hc_xnh == "1" ? true : e.hc_xnh && *e.hc_xnh == "0" ? false : def;
    }
    // v0252-qwen4-hcdnrdef (PLAN V1-169): the HC down(/inject) GEMM of a prefill mixer as split-K partials + hc_lo_ps
    // (Context::hcDnr). Another sum order over K and the f16 xn / f16 weights (item h16, f16 intermediates), so balance / fast
    // only and only with h16; precise never. Default = the card's per-mode row (device::Profile::hc_dnr_balance / _fast: gfx1201
    // balance "2f", fast off; gfx1151 off - the screens are in device_profile.h); WHIRL_HC_DNR (parseHcDnr) overrides it:
    // "0" / "" off, "<S>[m|f]" that form; an invalid value keeps the default (loadOverrides notes it). Needs the HC mixer and a
    // split-K kernel (Target::k_hc_dnr); Context::hcEnsure still checks the form's own kernels.
    if (r.mode != Mode::precise && t.k_hc_dnr && r.has(Item::h16)) {
        const std::uint32_t def = r.mode == Mode::balance ? t.hc_dnr_balance : t.hc_dnr_fast;
        const std::optional<std::uint32_t> v = e.hc_dnr ? parseHcDnr(*e.hc_dnr) : std::nullopt;
        F.hc_dnr = v ? *v : def;
    }
    // v0252-qwen4-r97c0 (PLAN V1-169): the QSA indexer cache rows of a prefill written on the device (qsa_kstore / qsa_kpool,
    // Context::qsaAttn) instead of the per-layer sync + download + host pooling + upload; the host mirror is fetched lazily.
    // The device RoPE of the pooled keys differs from the host's in the last bits (pfcheck: typical rel 3e-7 .. 8.5e-6), which
    // can change a balance / fast sparse selection: balance / fast only, precise never. Default = the card's per-mode row
    // (device::Profile::qsa_pfdev_balance / _fast: gfx1201 on / on, gfx1151 off / off); WHIRL_QSA_PFDEV=1 forces it on, =0 off,
    // any other value keeps the default (Context::qsaPfOn reads "2" itself: the probe's full host mirror). Needs a QSA model
    // and the kernels (Target::k_qsa_pfdev).
    if (r.mode != Mode::precise && t.k_qsa_pfdev) {
        const bool def = r.mode == Mode::balance ? t.qsa_pfdev_balance : t.qsa_pfdev_fast;
        F.qsa_pfdev = e.qsa_pfdev && *e.qsa_pfdev == "1" ? true : e.qsa_pfdev && *e.qsa_pfdev == "0" ? false : def;
    }
    // v0252-qwen4-r97gemmo (PLAN V1-169): the 16-wave f16 prefill GEMM twins (gemmh16_f16 / gemmhh16_f16: same tile and grid,
    // 512 threads, half the accumulators per wave; every output keeps the same WMMA chain over k, so the same bits as
    // gemmh_f16 in every mode). Default = the card's row (Target::gemmh16_profile); WHIRL_GEMMH16=1 forces it on, =0 off.
    // ops::chooseGemmF16 takes the twin only where the code object has it.
    // Round 2: Flags::gemmh16 0 = off, 1 = the shape-gated twin (ops::GemmFlags::gemmh16_rmax / gemmh16_kmin; the profile's on
    // value), 2 = every gemmh shape (WHIRL_GEMMH16=2, the round-1 behaviour, kept for the A/B).
    F.gemmh16 = !e.gemmh16 ? (t.gemmh16_profile ? 1u : 0u)
                : *e.gemmh16 == "1" ? 1u : *e.gemmh16 == "2" ? 2u : *e.gemmh16 == "0" ? 0u : (t.gemmh16_profile ? 1u : 0u);
    // v0252-qwen4-pleg (PLAN V1-169): the parallel PLE gate kernel of a prefill (ple_gate_xp: block tree sums instead of the
    // serial per-(row, stream) sums of ple_gate_x - another float summation order): balance / fast only, precise never.
    // Default = the card's per-mode row (device::Profile::ple_gatep_balance / _fast); WHIRL_PLE_GATEP=1 forces it on, =0 off,
    // any other value keeps the default. Needs the kernel (Target::k_ple_gatep: gfx1151 object only).
    if (r.mode != Mode::precise && t.k_ple_gatep) {
        const bool def = r.mode == Mode::balance ? t.ple_gatep_balance : t.ple_gatep_fast;
        F.ple_gatep = e.ple_gatep && *e.ple_gatep == "1" ? true : e.ple_gatep && *e.ple_gatep == "0" ? false : def;
    }
    // v0252-qwen4-r97pleg (PLAN V1-169): ple_gate_xs (ple_gate_x's serial sums in the same order, loads coalesced through LDS:
    // the same bits, so every mode). Default = the card's row (Target::ple_gates_profile); WHIRL_PLE_GATES=1 forces it on, =0
    // off, any other value keeps the default. Needs the kernel (Target::k_ple_gates: gfx1201 object only). Where ple_gatep is
    // on (balance / fast) the forward takes ple_gate_xp first.
    if (t.k_ple_gates)
        F.ple_gates = e.ple_gates && *e.ple_gates == "1" ? true : e.ple_gates && *e.ple_gates == "0" ? false : t.ple_gates_profile;
    // v0252-qwen4-8sgdnsc (PLAN V1-174): the strix chunked scan with each head's value columns split over N workgroups
    // (gdn_sx_scan_c<N>: the same per-column arithmetic and order, bitwise gdn_sx_scan, so every mode). Only where the
    // strix prefill runs (flag gdn_strix) and the code object has the kernels; WHIRL_GDN_SCSPLIT = 1 / 2 / 4 / 8, any
    // other value = the default. Round 3: the default is the card's row (Target::gdn_scan_rv_profile -> gdn_scsplit_rv, the
    // spill-trimmed gdn_sx_scan_rv: gfx1151 on), so WHIRL_GDN_SCSPLIT=0 is the old gdn_sx_scan.
    F.gdn_scsplit = 0;
    if (F.gdn_strix && t.k_gdn_scsplit) {
        const std::uint32_t def = t.gdn_scan_rv_profile ? gdn_scsplit_rv : 0u;
        const std::string v = e.gdn_scsplit ? *e.gdn_scsplit : std::string();
        F.gdn_scsplit = v == "0" ? 0u : v == "1" ? 1u : v == "2" ? 2u : v == "4" ? 4u : v == "8" ? 8u
                        : v == "r" ? gdn_scsplit_r : v == "rv" ? gdn_scsplit_rv : def;  // round 2: r / rv
    }
    // v0252-qwen4-8shcupo (PLAN V1-175): the gfx1151 HC up GEMM of the f16-xn prefill path (hc_up_gmv_q8_0h) as
    // hc_up_gmo<N>_q8_0h: BK 32 and the gate stage sharing the K-stage LDS (55296 -> 32768 / 34816 B), so more workgroups fit a
    // WGP; the same WMMA chain over k and the same gate mean, bitwise equal, so every mode. Needs the kernels
    // (Target::k_hc_upocc8s: gfx1151 object only). WHIRL_HC_UPOCC8S = 1 / 2 / 3 / 4 picks the variant, 0 = hc_up_gmv_q8_0h,
    // unset / other = the card's default (Target::hc_upocc8s_profile, 0 until the screen).
    F.hc_upocc8s = 0;
    if (t.k_hc_upocc8s) {
        const std::uint32_t def = t.hc_upocc8s_profile <= 4 ? t.hc_upocc8s_profile : 0u;
        const std::string v = e.hc_upocc8s ? *e.hc_upocc8s : std::string();
        F.hc_upocc8s = v == "0" ? 0u : v == "1" ? 1u : v == "2" ? 2u : v == "3" ? 3u : v == "4" ? 4u : def;
    }
}

// tune.cpp:939-982 on the item table (the per-item overrides, WHIRL_Q8DEC, relaxacc, noteSwitches) and the flags
// decided there (prec_dec, relax_*). The PreciseKernels refusal (tune.cpp:958-967) stays with the caller: it needs
// the kernel table (Model::precMissing); plan reports prec_dec.
void loadOverrides(Plan& p, const Request& r, const Target& t, bool items) {
    const EnvValues& e = r.env;
    Flags& F = p.flags;
    const Raw& fp8_env = e.fp8;
    if (items) {
        if (fp8_env) applyOverride(p, Item::fp8, "FP8", *fp8_env, F.fp8_prefill, t.has_mxfp4 && t.k_gemm8);
        const bool moe_ok = t.moe && t.moe_mxfp4 && t.k_gemm8_moe;
        if (const Raw& v = e.moe_fp8; v && !(fp8_env && *fp8_env == "0"))
            applyOverride(p, Item::moefp8, "MOE_FP8", *v, F.moe_fp8, moe_ok);
        else if (fp8_env && *fp8_env == "0")
            applyOverride(p, Item::moefp8, "FP8", *fp8_env, F.moe_fp8, moe_ok);
        const bool relaxed = e.q4_relaxed && *e.q4_relaxed != "0";
        if (relaxed) applyOverride(p, Item::gdnwmma, "Q4_RELAXED", *e.q4_relaxed, F.gdn_wmma, t.k_gdn_wmma && F.gdn_chunked);
        else if (e.gdn_wmma) applyOverride(p, Item::gdnwmma, "GDN_WMMA", *e.gdn_wmma, F.gdn_wmma, t.k_gdn_wmma && F.gdn_chunked);
        if (e.ffn_h16) applyOverride(p, Item::h16, "FFN_H16", *e.ffn_h16, F.ffn_h16, true);
        else if (relaxed) applyOverride(p, Item::h16, "Q4_RELAXED", *e.q4_relaxed, F.ffn_h16, true);
        // bug-fastonly (audit F-B): 4-bit KV is fast-only; precise / balance ignore WHIRL_KV=q4 (chooseKv as well)
        if (const Raw& v = e.kv; v && *v == "q4") {
            if (std::string ign = applyFastOnlyOverride(p, Item::kvq4, "KV", *v, true, true); !ign.empty()) p.ignored.push_back(std::move(ign));
        } else if (v && !v->empty() && *v != "auto")
            // v0252-ornkv2: a MoE model on gfx1151 has kvq8 on by default, as a dense model: WHIRL_KV=f16 turns it off
            // (the way back to f16 KV in balance); the R9700 MoE rule is unchanged (kvq8 is skipped there)
            applyOverride(p, Item::kvq8, "KV", *v, *v != "f16", !t.moe || t.gfx1151 || *v != "f16");
    }
    // tune.cpp:954-957
    F.prec_dec = !p.q8dec_default;
    if (e.q8dec && !e.q8dec->empty()) F.prec_dec = *e.q8dec == "0";
    if (items) setQ8dec(p, !F.prec_dec, e.q8dec ? *e.q8dec : std::string());
    // v0251-a7pol (B26-41): the MoE prefill combine by the MODE (owner mode standard 2026-10-26), not by prec_dec (which
    // WHIRL_Q8DEC=1 clears in precise): WHIRL_MOEP_COMB=5 (atomic scatter, f32 order varies run to run) is fast-only;
    // 3 / 4 (f16 expert outputs, the balance item f16 intermediates) never in precise. Refused as bug-fastonly does: the
    // mode's own combine stays (moepCombDefault) and Plan::ignored says so; ops::chooseMoe checks the mode again.
    // v0252-8sdet (PLAN V1-140): 6 = the fixed-point (i32) combine fused into the down projection (order-independent,
    // 4-bit-level rounding of each expert output): fast-only like 5.
    if (const Raw& v = e.moep_comb; v && F.moep_comb >= 3 && F.moep_comb <= 6) {
        const char* why = nullptr;
        std::string tail;
        if (F.moep_comb == 5 && p.mode != Mode::fast) {
            why = "the atomic-scatter MoE combine (f32 order varies run to run) is fast-only";
            tail = std::format(" ({} never takes it)", modeName(p.mode));
        } else if (F.moep_comb == 6 && p.mode != Mode::fast) {
            why = "the fixed-point MoE combine (i32 sums, 4-bit-level) is fast-only";
            tail = std::format(" ({} never takes it)", modeName(p.mode));
        } else if (F.moep_comb != 5 && F.moep_comb != 6 && p.mode == Mode::precise) {
            why = "f16 MoE expert outputs are a balance item";
            tail = " (precise never takes them)";
        }
        if (why != nullptr) {
            F.moep_comb = moepCombDefault(r, t);
            if (items) p.ignored.push_back(std::format("WHIRL_MOEP_COMB={} ignored: {}{}", *v, why, tail));
        }
    }
    // tune.cpp:968-979
    // bug-fastonly (audit F-A): relaxed acceptance is fast-only; precise / balance ignore WHIRL_RELAX (and its parameters)
    if (items)
        if (const Raw& v = e.relax; v && !v->empty())
            if (std::string ign = applyFastOnlyOverride(p, Item::relaxacc, "RELAX", *v, *v != "0", true); !ign.empty())
                p.ignored.push_back(std::move(ign));
    const Flags dflt{};
    F.relax_on = dflt.relax_on;
    F.relax_k = dflt.relax_k;
    F.relax_alpha = dflt.relax_alpha;
    F.relax_eps = dflt.relax_eps;
    F.relax_delta = dflt.relax_delta;
    // (items == false: the item table is the mode's; relaxacc there is what loadOrTune sees when no WHIRL_RELAX is set)
    p.relax_drafts = 0;
    if (p.mode == Mode::fast && p.on(Item::relaxacc)) {
        F.relax_on = true;
        // v0252-f2: on a MoE model the arm (default or forced by WHIRL_RELAX=1) gives the base k / alpha / drafts; the
        // WHIRL_RELAX_* values below still override them. No arm: the Flags defaults (dense, and MoE forced as before).
        // v0252-b5 round 3 (PLAN V1-97): a dense model takes its own arm the same way (Target::relax_dense_arm: k8a02 on
        // gfx1201, and on gfx1151 since v0252-8sdec)
        if (const RelaxArm* arm = t.moe ? relaxArm(t.relax_moe_arm) : relaxDenseArm(t.relax_dense_arm); arm != nullptr && arm->on) {
            F.relax_k = arm->k;
            F.relax_alpha = arm->alpha;
            p.relax_drafts = arm->drafts;
        }
        if (const Raw& v = e.relax_k; v && !v->empty()) F.relax_k = static_cast<std::uint32_t>(std::stoul(*v));
        if (const Raw& v = e.relax_alpha; v && !v->empty()) F.relax_alpha = std::stof(*v);
        if (const Raw& v = e.relax_eps; v && !v->empty()) F.relax_eps = std::stof(*v);
        if (const Raw& v = e.relax_delta; v && !v->empty()) F.relax_delta = std::stof(*v);
        if (items) {
            const std::uint32_t k = F.relax_k < 1 ? 1 : (F.relax_k > 16 ? 16 : F.relax_k);  // relax::Params::topk
            p.items[static_cast<std::size_t>(Item::relaxacc)].note +=
                std::format(" [k {}, alpha {:.2f}, eps {:.2f}, delta {:.2f}]", k, F.relax_alpha, F.relax_eps, F.relax_delta);
        }
    }
    // v0252-f5 (feat027 moeskip): WHIRL_MOESKIP=T[:M] is fast-only (precise / balance: plan untouched, one note for any value
    // but "0"); in fast T > 0 = on (a user override where the mode did not request it), "0" = off, a malformed value = one
    // note and nothing else. moe_skip_thr / moe_skip_min: fast + the item on + int8 decode activations (not prec_dec: the
    // precise decode experts never see id -1), from the value or the defaults (moeskip_default_thr / _min = the arm k6,
    // static top 6; a value "T" without ":M" keeps the top moeskip_value_min = 1); else 0 / 1.
    std::optional<MoeSkipValue> skv;
    if (const Raw& v = e.moeskip; v && !v->empty()) {
        if (p.mode != Mode::fast) {
            if (items)
                if (std::string ign = applyFastOnlyOverride(p, Item::moeskip, "MOESKIP", *v, *v != "0", true); !ign.empty())
                    p.ignored.push_back(std::move(ign));
        } else if (!(skv = parseMoeSkip(*v))) {
            if (items)
                p.ignored.push_back(std::format("WHIRL_MOESKIP={} ignored: not T or T:M (T in [0, 1], M a whole number in [1, 64]; e.g. 0.05, 1:6)", *v));
        } else if (items) {
            applyOverride(p, Item::moeskip, "MOESKIP", *v, skv->thr > 0.f, t.moe && t.moe_mxfp4 && t.k_moe_skip);
        }
    }
    // v0252-headq (PLAN V1-143): WHIRL_HEADQ is fast-only (precise / balance: plan untouched, one note for any value but "0");
    // in fast a value but "0" requests headq where it applies (else one note: why not), "0" turns a listed headq off. No Flags
    // field: the Model reads the item (Model::applyHeadq), and bitsKey carries it (headq=1).
    if (const Raw& v = e.headq; items && v && !v->empty()) {
        const bool forced = *v != "0";
        if (p.mode != Mode::fast) {
            if (std::string ign = applyFastOnlyOverride(p, Item::headq, "HEADQ", *v, forced, true); !ign.empty()) p.ignored.push_back(std::move(ign));
        } else if (const std::string why = headqWhy(t); forced && !why.empty()) {
            p.ignored.push_back(std::format("WHIRL_HEADQ={} ignored: {}", *v, why));
        } else {
            applyOverride(p, Item::headq, "HEADQ", *v, forced, why.empty());
            if (p.on(Item::headq)) p.items[static_cast<std::size_t>(Item::headq)].note += std::format(" [{}]", k_headq_note);
        }
    }
    F.moe_skip_thr = 0.f;
    F.moe_skip_min = moeskip_value_min;
    if (p.mode == Mode::fast && p.on(Item::moeskip) && !F.prec_dec) {
        const bool by_value = skv && skv->thr > 0.f;  // WHIRL_MOESKIP=T[:M]; else the default arm (static top 6)
        F.moe_skip_thr = by_value ? skv->thr : moeskip_default_thr;
        F.moe_skip_min = by_value ? skv->min_keep.value_or(moeskip_value_min) : moeskip_default_min;
        if (items)
            p.items[static_cast<std::size_t>(Item::moeskip)].note +=
                F.moe_skip_thr >= 1.f ? std::format(" [static top {}]", F.moe_skip_min)
                                      : std::format(" [tau {:.3f}, top {} kept]", F.moe_skip_thr, F.moe_skip_min);
    }
    // v0252-b5 round 3 (the combine rule, PLAN V1-116): fast with moeskip running and no WHIRL_MOEP_COMB = the card's
    // non-f16 MoE prefill combine (moepCombMoeSkip); the explicit value wins; balance / precise never get here with
    // moe_skip_thr > 0. The note says so in the plan line (no parenthesis in it: tests cut the item's entry at its closing
    // one; no semicolon: the plan line joins its sections with "; ").
    if (F.moe_skip_thr > 0.f && !e.moep_comb) {
        const std::uint32_t comb = moepCombMoeSkip(t);
        if (items && comb != F.moep_comb)
            p.items[static_cast<std::size_t>(Item::moeskip)].note +=
                std::format(" [MoE prefill combine {} instead of {}: the moeskip prefill path needs f32 expert outputs, WHIRL_MOEP_COMB overrides]", comb,
                            F.moep_comb);
        F.moep_comb = comb;
    }
    // v0252-c1acc (C-3): an invalid WHIRL_ATTN_KGVAR is reported once (the default from loadFlags stays)
    if (items)
        if (const Raw& v = e.attn_kgvar; v && !parseKgVar(*v))
            p.ignored.push_back(std::format("WHIRL_ATTN_KGVAR={} ignored: not auto, 0, 1 or 3 (the default {} stays)", *v, t.gfx1151 ? "0" : "auto"));
    // v0252-ws4r97b: an invalid WHIRL_ATTN_WS4R is reported once (auto stays)
    if (items)
        if (const Raw& v = e.attn_ws4r; v && !parseWs4r(*v))
            p.ignored.push_back(std::format("WHIRL_ATTN_WS4R={} ignored: not auto, 0, 1 or 2 (auto stays)", *v));
    // v0252-l2split: WHIRL_ATTN_LSPLIT in precise (never another split: bit-identical) or an invalid value, reported once
    if (items)
        if (const Raw& v = e.attn_lsplit; v) {
            if (r.mode == Mode::precise)
                p.ignored.push_back(std::format("WHIRL_ATTN_LSPLIT={} ignored: precise keeps the split count (bit-identical)", *v));
            else if (!parseLsplit(*v))
                p.ignored.push_back(std::format("WHIRL_ATTN_LSPLIT={} ignored: not auto or 0..4096 (auto stays)", *v));
        }
    // v0252-strixc2: WHIRL_ATTN_SX turns the balance attn_sx off ("0") or forces it on ("1", v0252-b5 round 3: also for
    // the model class whose default is off); a non-"0" value in precise / fast is noted once
    // (the flag stays off there: the kernel is not bitwise, and fast keeps its own path)
    if (items)
        if (const Raw& v = e.attn_sx; v && *v != "0" && p.mode != Mode::balance)
            p.ignored.push_back(std::format("WHIRL_ATTN_SX={} ignored: the strix prefill attention is balance-only ({} never takes it)", *v,
                                            modeName(p.mode)));
    // v0252-8sfp: WHIRL_ATTN_I4QK other than "0" in precise / balance is noted once (the flag stays off there: the
    // output would change)
    if (items)
        if (const Raw& v = e.attn_i4qk; v && *v != "0" && p.mode != Mode::fast)
            p.ignored.push_back(std::format("WHIRL_ATTN_I4QK={} ignored: the int4 Q.K^T prefill attention is fast-only ({} never takes it)", *v,
                                            modeName(p.mode)));
    // v0252-w4a4k2: WHIRL_W4A4_SIM other than "0" / "" where it is not taken (not fast, not the 8060S, a MoE model, no MXFP4
    // tensors) or with an invalid value is noted once (the flag stays 0)
    if (items)
        if (const Raw& v = e.w4a4_sim; v && !v->empty() && *v != "0") {
            if (!parseW4a4Sim(*v))
                p.ignored.push_back(std::format("WHIRL_W4A4_SIM={} ignored: not [w|w1|w1e|w1d|wb][g|r][a|am], a, am or 1 (the W4A4 fake-quant arm stays off)", *v));
            else if (!w4a4SimTaken(r, t))
                p.ignored.push_back(std::format("WHIRL_W4A4_SIM={} ignored: the W4A4 fake-quant arm is fast-only, 8060S dense MXFP4 models ({} never takes it here)",
                                                *v, modeName(p.mode)));
        }
    // v0252-w4a4p: WHIRL_W4A4 other than "0" / "" where it is not taken or with an invalid value is noted once; a
    // WHIRL_W4A4_SIM value that WHIRL_W4A4=1 replaces is noted too
    if (items)
        if (const Raw& v = e.w4a4; v && !v->empty() && *v != "0") {
            if (!parseW4a4(*v))
                p.ignored.push_back(std::format("WHIRL_W4A4={} ignored: not 1, 2, 3, 4 or 0 (the W4A4 iu4 GEMM stays off)", *v));
            else if (!w4a4SimTaken(r, t))
                p.ignored.push_back(std::format("WHIRL_W4A4={} ignored: the W4A4 iu4 GEMM is fast-only, 8060S dense MXFP4 models ({} never takes it here)",
                                                *v, modeName(p.mode)));
            else if (const Raw& s = e.w4a4_sim; s && !s->empty() && *s != "0")
                p.ignored.push_back(std::format("WHIRL_W4A4_SIM={} ignored: WHIRL_W4A4={} runs the product kernel with its reference arm wga", *s, *v));
        }
    // v0252-8sattn3: WHIRL_ATTN_I4PF other than "0" in precise / balance is noted once (it rides on the fast-only int4 form)
    if (items)
        if (const Raw& v = e.attn_i4pf; v && *v != "0" && p.mode != Mode::fast)
            p.ignored.push_back(std::format("WHIRL_ATTN_I4PF={} ignored: the int4 Q.K^T prefill attention is fast-only ({} never takes it)", *v,
                                            modeName(p.mode)));
    // v0252-qwen4-xnhdef: WHIRL_HC_XNH in precise is noted once (the flag stays off: f16 xn changes the bits)
    if (items)
        if (const Raw& v = e.hc_xnh; v && p.mode == Mode::precise)
            p.ignored.push_back(std::format("WHIRL_HC_XNH={} ignored: the HC f16-xn prefill norm is balance / fast only (precise never takes it)", *v));
    // v0252-qwen4-hcdnrdef: WHIRL_HC_DNR in precise is noted once (the flag stays off: split-K changes the bits); an invalid
    // value in balance / fast is noted once (the card's default is kept)
    if (items)
        if (const Raw& v = e.hc_dnr) {
            if (p.mode == Mode::precise)
                p.ignored.push_back(std::format("WHIRL_HC_DNR={} ignored: the HC down split-K is balance / fast only (precise never takes it)", *v));
            else if (!parseHcDnr(*v))
                p.ignored.push_back(std::format("WHIRL_HC_DNR={} ignored: not 0 or 2 / 4 / 8 / 16 with an optional m or f (the card's default is kept)", *v));
        }
    // v0252-qwen4-r97c0: WHIRL_QSA_PFDEV in precise is noted once (the flag stays off: the device pooled keys differ in bits)
    if (items)
        if (const Raw& v = e.qsa_pfdev; v && p.mode == Mode::precise)
            p.ignored.push_back(std::format("WHIRL_QSA_PFDEV={} ignored: the device-written QSA prefill rows are balance / fast only (precise never takes it)", *v));
    // v0252-qwen4-pleg: WHIRL_PLE_GATEP in precise is noted once (the flag stays off: the tree sums change the bits)
    if (items)
        if (const Raw& v = e.ple_gatep; v && p.mode == Mode::precise)
            p.ignored.push_back(std::format("WHIRL_PLE_GATEP={} ignored: the parallel PLE gate kernel is balance / fast only (precise never takes it)", *v));
    // v0252-attnsx: WHIRL_ATTN_SXN other than "0" outside balance is noted once (it rides on the balance-only attn_sx)
    if (items)
        if (const Raw& v = e.attn_sxn; v && *v != "0" && p.mode != Mode::balance)
            p.ignored.push_back(std::format("WHIRL_ATTN_SXN={} ignored: the strix prefill attention is balance-only ({} never takes it)", *v,
                                            modeName(p.mode)));
    // v0252-8sq4: WHIRL_DQ4_ORDER / WHIRL_DQ4_MINKEYS other than "0" outside fast are noted once each (q4 KV and its attn_dq4
    // path exist only in fast; the flags stay off there)
    if (items) {
        if (const Raw& v = e.dq4_order; v && *v != "0" && p.mode != Mode::fast)
            p.ignored.push_back(std::format("WHIRL_DQ4_ORDER={} ignored: the q4 KV decode attention is fast-only ({} never takes it)", *v,
                                            modeName(p.mode)));
        if (const Raw& v = e.dq4_min_keys; v && *v != "0" && p.mode != Mode::fast)
            p.ignored.push_back(std::format("WHIRL_DQ4_MINKEYS={} ignored: the q4 KV decode attention is fast-only ({} never takes it)", *v,
                                            modeName(p.mode)));
        // v0252-8sq5: WHIRL_DQ4_SPLITS: outside fast any value but "0" / "" is noted (the flag stays 0); in fast an invalid one
        if (const Raw& v = e.dq4_splits; v && p.mode != Mode::fast && *v != "0" && !v->empty())
            p.ignored.push_back(std::format("WHIRL_DQ4_SPLITS={} ignored: the q4 KV decode attention is fast-only ({} never takes it)", *v,
                                            modeName(p.mode)));
        else if (v && p.mode == Mode::fast && !parseDq4Splits(*v))
            p.ignored.push_back(std::format("WHIRL_DQ4_SPLITS={} ignored: not auto, 0 or 1..256 (auto stays)", *v));
    }
    if (items) {
        if (const Raw& v = e.spec_sample; v && !v->empty())
            applyOverride(p, Item::specsample, "SPEC_SAMPLE", *v, *v != "0", t.mtp && t.k_spec_sample);
        noteSwitches(p, [&e](const char* n) -> std::optional<std::string> {
            const Raw* v = e.find(n);
            return v ? *v : std::nullopt;
        });
    }
}

// The front end's after-load knobs (after loadOrTune in both)
void runtimeFlags(Front front, const RuntimeValues& v, bool k_gdn_v0, Flags& F) {
    if (front == Front::cli) {
        // cli main.cpp:1030-1048 (applyRuntimeEnv; applyGemvEnv at :1032 sets tune rows, not a flag)
        if (dump::switchOnValue(v.float_gemv)) F.float_gemv = true;
        if (auto x = cliU32(v.dbg)) F.dbg_flags = *x;
        if (auto x = cliU32(v.gemv_max)) F.gemv_max = std::clamp<std::uint32_t>(*x, 1, 16);  // q::max_small_batch
        if (dump::switchOnValue(v.no_graph)) F.use_graph = false;
        if (dump::switchOnValue(v.no_fuse)) F.no_fuse = true;
        if (auto x = cliU32(v.draft_window)) F.draft_window = *x;
        if (auto x = cliU32(v.draft_window_min)) F.draft_window_min = *x;
        if (dump::switchOnValue(v.naive_attn)) F.naive_attn = true;
        if (v.attn_wide && *v.attn_wide == "0") F.attn_wide = false;
        if (v.attn_dq4 && *v.attn_dq4 == "0") F.attn_dq4 = false;
        if (v.dq4_dyn && *v.dq4_dyn == "0") F.dq4_dyn = false;
        if (v.attn_ws4 && *v.attn_ws4 == "0") F.attn_ws4 = false;
        if (auto x = cliU32(v.moe_bn)) F.moe_bn_force = *x;
        if (dump::switchOnValue(v.gdn_seq)) F.gdn_chunked = false;
        if (v.gv_group) F.gv_group = *v.gv_group != "0";
        if (auto x = cliU32(v.gv_nmax)) F.gv_nmax = *x;
        // cli main.cpp:1340 (chat only: other CLI commands leave runtime.gdn_v0 unset)
        if (v.gdn_v0 && k_gdn_v0) F.gdn_v0 = true;
    } else if (front == Front::server) {
        // server_main.cpp:1041-1045
        if (dump::switchOnValue(v.no_fuse)) F.no_fuse = true;
        if (dump::switchOnValue(v.float_gemv)) F.float_gemv = true;
        if (dump::switchOnValue(v.naive_attn)) F.naive_attn = true;
        if (dump::switchOnValue(v.gdn_seq)) F.gdn_chunked = false;
        if (v.moe_bn) F.moe_bn_force = static_cast<std::uint32_t>(std::strtoul(v.moe_bn->c_str(), nullptr, 10));
        // :1052-1053, :1056 (the server never replays the decode graph)
        F.draft_window = srvU32(v.draft_window, F.draft_window);
        F.draft_window_min = srvU32(v.draft_window_min, F.draft_window_min);
        F.use_graph = false;
        // :1089-1090
        if (v.wide_verify && *v.wide_verify == "0") F.wide_verify = false;
        if (v.head_chunk) F.head_chunk = std::max<std::uint32_t>(32, srvU32(v.head_chunk, F.head_chunk) / 32 * 32);
        // :1112-1114
        if (v.gdn_v0 && k_gdn_v0) F.gdn_v0 = true;
        // :1117-1120 (!envOn(name, true): set and == "0")
        if (v.attn_wide && *v.attn_wide == "0") F.attn_wide = false;
        if (v.attn_dq4 && *v.attn_dq4 == "0") F.attn_dq4 = false;
        if (v.dq4_dyn && *v.dq4_dyn == "0") F.dq4_dyn = false;
        if (v.attn_ws4 && *v.attn_ws4 == "0") F.attn_ws4 = false;
    }
}

}  // namespace

// v0252-c1acc (C-3): WHIRL_ATTN_KGVAR values (numerics.h)
std::optional<std::uint32_t> parseKgVar(std::string_view s) {
    if (s == "auto") return kAttnKgVarAuto;
    if (s.empty() || s.size() > 8) return std::nullopt;
    std::uint32_t v = 0;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint32_t>(ch - '0');
    }
    if (v == 0 || v == 1 || v == 3) return v;
    return std::nullopt;
}

// v0252-ws4r97b: WHIRL_ATTN_WS4R values (numerics.h)
std::optional<std::uint32_t> parseWs4r(std::string_view s) {
    if (s == "auto") return kAttnWs4rAuto;
    if (s.empty() || s.size() > 8) return std::nullopt;
    std::uint32_t v = 0;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint32_t>(ch - '0');
    }
    if (v <= 2) return v;
    return std::nullopt;
}

// v0252-l2split: WHIRL_ATTN_LSPLIT values (numerics.h)
std::optional<std::uint32_t> parseLsplit(std::string_view s) {
    if (s == "auto") return kAttnLsplitAuto;
    if (s.empty() || s.size() > 4) return std::nullopt;
    std::uint32_t v = 0;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint32_t>(ch - '0');
    }
    if (v <= 4096) return v;
    return std::nullopt;
}

// v0252-qwen4-hcdnrdef: WHIRL_HC_DNR / device::Profile::hc_dnr_* values (numerics.h)
std::optional<std::uint32_t> parseHcDnr(std::string_view s) {
    if (s.empty() || s == "0") return 0u;
    std::uint32_t form = 0;
    if (s.back() == 'm') form = hc_dnr_m64;
    else if (s.back() == 'f') form = hc_dnr_f16;
    if (form != 0) s.remove_suffix(1);
    if (s == "2") return 2u | form;
    if (s == "4") return 4u | form;
    if (s == "8") return 8u | form;
    if (s == "16") return 16u | form;
    return std::nullopt;
}

// v0252-8sq5: WHIRL_DQ4_SPLITS values (numerics.h)
std::optional<std::uint32_t> parseDq4Splits(std::string_view s) {
    if (s == "auto") return kDq4SplitsAuto;
    if (s.empty()) return 0u;
    if (s.size() > 3) return std::nullopt;
    std::uint32_t v = 0;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint32_t>(ch - '0');
    }
    if (v <= 256) return v;
    return std::nullopt;
}

// v0252-8sq4: WHIRL_DQ4_MINKEYS values (numerics.h)
std::uint32_t parseDq4MinKeys(std::string_view s) {
    if (s.empty() || s.size() > 7) return 0;
    std::uint32_t v = 0;
    for (const char ch : s) {
        if (ch < '0' || ch > '9') return 0;
        v = v * 10 + static_cast<std::uint32_t>(ch - '0');
    }
    return v <= 1048576u ? v : 0u;
}

// v0252-qwen4-fastmx: the load-time Q8_0 -> MXFP4 expert requant (numerics.h)
bool fastExpertMx(Mode mode, const std::optional<std::string>& env) { return mode == Mode::fast && !(env && *env == "0"); }

// v0252-qwen4-fastdmx: the load-time dense Q8_0 -> MXFP4 requant (numerics.h)
bool fastDenseMx(Mode mode, const std::optional<std::string>& env, bool card_default) {
    if (mode != Mode::fast) return false;
    if (env && *env == "1") return true;
    if (env && *env == "0") return false;
    return card_default;
}

// v0252-8sq4: the fallback's load-time decision (numerics.h)
bool fastKvQ8hMoe(std::uint32_t row, const std::optional<std::string>& env, std::uint32_t ctx) {
    std::uint32_t thr = row;
    if (env) {
        const std::string& s = *env;
        bool num = !s.empty() && s.size() <= 9;
        std::uint32_t v = 0;
        for (const char ch : s) {
            if (ch < '0' || ch > '9') {
                num = false;
                break;
            }
            v = v * 10 + static_cast<std::uint32_t>(ch - '0');
        }
        if (num) thr = v;
    }
    if (thr == 0) return false;
    return ctx == 0 || ctx >= thr;
}

// v0252-f5: "T" or "T:M" - T a plain decimal in [0, 1] (digits with at most one '.', no sign, exponent, hex, inf or nan),
// M a whole decimal in [1, 64]
std::optional<MoeSkipValue> parseMoeSkip(std::string_view s) {
    const std::size_t colon = s.find(':');
    const std::string_view ts = s.substr(0, colon);
    if (ts.empty() || ts.size() > 12) return std::nullopt;
    int dots = 0, digits = 0;
    for (const char ch : ts) {
        if (ch == '.') ++dots;
        else if (ch >= '0' && ch <= '9') ++digits;
        else return std::nullopt;
    }
    if (dots > 1 || digits == 0) return std::nullopt;
    const double t = std::strtod(std::string(ts).c_str(), nullptr);
    if (!(t >= 0.0 && t <= 1.0)) return std::nullopt;
    MoeSkipValue v;
    v.thr = static_cast<float>(t);
    if (colon != std::string_view::npos) {
        const std::string_view ms = s.substr(colon + 1);
        if (ms.empty() || ms.size() > 2) return std::nullopt;
        std::uint32_t m = 0;
        for (const char ch : ms) {
            if (ch < '0' || ch > '9') return std::nullopt;
            m = m * 10 + static_cast<std::uint32_t>(ch - '0');
        }
        if (m < 1 || m > 64) return std::nullopt;
        v.min_keep = m;
    }
    return v;
}

// loader.cpp:537-540 and :730 before arch025-N2b (envFlag = flagOr)
void loaderFlags(const Request& r, Flags& F) {
    const EnvValues& e = r.env;
    F.fp8_prefill = r.has(Item::fp8);
    F.moe_fp8 = flagOr(e.moe_fp8, r.has(Item::moefp8));
    F.moe_mxw = flagOr(e.moe_mxw, true);
    F.moe_wide = flagOr(e.moe_wide, false);
    F.moe_rbf = flagOr(e.moe_rbf, true);
}

Plan plan(const Request& r_in, const Target& t) {
    Request r = forModel(r_in, t.moe);
    // v0252-f5 (DISCOVERY v4 F5): the fast default rule - a plain --fast (no item list) requests moeskip where the loader set
    // Target::moeskip_default (moeskip_fast_default_r9700 / _8060s), for MoE models with MXFP4 experts only (a dense model's
    // log line stays as it was)
    if (r.mode == Mode::fast && !r.custom && t.moeskip_default && t.moe && t.moe_mxfp4) r.items |= bit(Item::moeskip);
    // v0252-qwen4-ngram: ngram4 by the per-mode table (ngram_prec_by_mode) for a plain mode; on a model without a PLE table
    // never requested, also not by an explicit list (its plan and log line stay exactly as they were)
    if (!t.ple) r.items &= ~bit(Item::ngram4);
    else if (!r.custom) {
        if (ngram_prec_by_mode[static_cast<std::size_t>(r.mode)] == NgramPrec::q4) r.items |= bit(Item::ngram4);
        else r.items &= ~bit(Item::ngram4);
    }
    Plan p;
    p.mode = r.mode;
    p.source = r.source;
    p.q8dec = q8decDefault(r, t.moe);  // the loader confirms (setQ8dec: WHIRL_Q8DEC, kernels)
    p.q8dec_default = p.q8dec;
    loadFlags(r, t, p.flags);
    const bool strix = p.flags.gdn_strix;
    for (std::size_t i = 0; i < n_items; ++i) {
        const Item it = static_cast<Item>(i);
        ItemState& s = p.items[i];
        s.item = it;
        s.requested = r.has(it);
        s.moved = !s.requested && (r.moved & bit(it)) != 0;
        if (!s.requested && !s.moved) continue;
        std::string why;  // non-empty: skipped
        std::string note;
        switch (it) {
            case Item::fp8:
                if (!t.k_gemm8) why = t.gfx1151 ? "no fp8 WMMA on this GPU (gfx1151)" : "no fp8 GEMM kernels on this GPU";
                else if (!t.has_mxfp4) why = "no MXFP4 tensors in this model";
                break;
            case Item::moefp8:
                if (!t.moe) why = "dense model";
                else if (!t.moe_mxfp4) why = "experts are not MXFP4";
                else if (!t.k_gemm8_moe) why = t.gfx1151 ? "no fp8 WMMA on this GPU (gfx1151)" : "no fp8 expert GEMM kernels on this GPU";
                break;
            case Item::gdnwmma:
                if (strix) {
                    note = "strix-llama.cpp chunks on this GPU";
                    break;
                }
                if (!t.k_gdn_wmma) why = "no WMMA DeltaNet kernels on this GPU";
                else if (!t.has_mxfp4 && !denseQuantRelaxed(t)) why = "MoE: MXFP4 experts only for now (WHIRL_Q4_RELAXED=1 forces it)";
                break;
            case Item::h16:
                if (!t.has_mxfp4 && !denseQuantRelaxed(t))
                    why = t.gfx1151 ? "MXFP4 models only on this GPU (WHIRL_Q4_RELAXED=1 forces it)"
                                    : "MoE: MXFP4 experts only for now (WHIRL_Q4_RELAXED=1 forces it)";
                else if (t.gfx1151) note = "f16 weights only on this GPU";
                break;
            case Item::kvq8:
                // v0252-ornkv2 (PLAN V1-113): MoE models take int8 KV on the gfx1151 card (balance item int8 KV; Ornith
                // balance server decode q8h vs f16 +7.94 % at 32k, +15.52 % at 64k, 2k and prefill inside the band:
                // scratch\abscreen\ornkv8s, KEEP). The R9700 keeps f16 KV on MoE models: its q8h screen was a DROP
                // (decode 128k -3.60 %, KB v0252-b8s2 R1). KvCaps::moe_q8 is the same rule in chooseKv.
                if (t.moe && !t.gfx1151) why = "MoE models keep f16 KV";
                else note = t.k_kv_q8h ? "q8h KV (int8 + f16 scale / 32, Hadamard-rotated q/k)" : "q8 KV (int8 + f16 scale / 32)";
                break;
            case Item::specsample:
                if (!t.mtp) why = "no MTP head";
                else if (!t.k_spec_sample) why = "no draft sampling kernel";
                else note = "temperature > 0: race sampler (other tokens for a seed than precise), text independent of drafts";
                break;
            case Item::kvq4:
                if (!t.k_kv_q4)
                    why = t.gfx1151 ? "no q4 KV kernels in this code object" : "no 4-bit KV kernels on this GPU yet (Radeon 8060S only): f16 KV";
                else if (t.kv_explicit) why = "WHIRL_KV picks the KV format";
                else if (t.fast_kv_q8h && !t.moe) why = "Radeon 8060S dense models: q8h KV (faster decode than q4)";
                else note = "q4: int4 + f16 scale / 32, Hadamard-rotated q/k";
                break;
            case Item::relaxacc:
                if (!t.mtp) {
                    why = "no MTP head (relaxacc relaxes MTP drafts only)";
                    break;
                }
                if (t.moe) {
                    // v0252-f2: the fast MoE arm (Target::relax_moe_arm, the loader's relaxMoeDefaultName). No arm / "off":
                    // FAST-2 (8060S): MoE runs one MTP draft per cycle there; relaxed acceptance moved
                    // Ornith 1.75 -> 1.85 tok/cycle with no decode gain (short +2%, 32k -12%, n=1)
                    const RelaxArm* arm = relaxArm(t.relax_moe_arm);
                    if (arm == nullptr || !arm->on) why = "MoE: one MTP draft per cycle, no measured gain (WHIRL_RELAX=1 forces it)";
                    // R9700: today's topk_rows check is ~5.5-12 % of an Ornith cycle [est, DISCOVERY v4 A1]; 8060S 1.6-2.9 % [meas]
                    else if (!t.gfx1151 && !t.k_relax_rank)
                        why = std::format("MoE arm {}: needs the one-pass relaxacc check (F1) on this GPU (WHIRL_RELAX=1 forces it)", arm->name);
                    else
                        note = std::format("MoE arm {}: drafts accepted when close to the target (greedy: top-k + p ratio; sampling: "
                                           "typical acceptance){}",
                                           arm->name, arm->drafts > 0 ? std::format(", {} MTP drafts per cycle", arm->drafts) : std::string());
                    break;
                }
                note = "drafts accepted when close to the target (greedy: top-k + p ratio; sampling: typical acceptance)";
                break;
            case Item::headq:
                // v0252-headq (PLAN V1-143): the Model builds the copy at load from this item (Model::applyHeadq)
                why = headqWhy(t);
                if (why.empty()) note = k_headq_note;
                break;
            case Item::ngram4:
                // v0252-qwen4-ngram: the loader passes Target::ngram_q4_file; ngram::choose() takes the file (no note text with
                // parentheses or semicolons: tests cut an item entry at its closing one)
                if (!t.ple) why = "no PLE n-gram table in this model";
                else if (!t.ngram_q4_file) why = "no 4-bit n-gram file given with --ngram-fast: the Q8_0 file is used";
                else note = "4-bit n-gram table file from --ngram-fast";
                break;
            case Item::moeskip:
                // v0252-f5 (feat027-moeskip-r1 4b6474b): the routing entry points in this code object; the per-path decode /
                // prefill entry points are ops::chooseMoe's (a block without them runs moe_topk: no id -1 there)
                if (!t.moe) why = "dense model";
                else if (!t.moe_mxfp4) why = "experts are not MXFP4";
                else if (!t.k_moe_skip) why = "no moe_topk_skip / moe_route_skip kernels in this code object";
                else note = "routed slots with renormalized weight < tau dropped (the top ones kept), kept weights renormalized";
                break;
            default:
                why = "not yet implemented (balance behaviour)";
                break;
        }
        if (s.moved && why.empty())
            why = "MoE: fast only (--fast turns it on)";
        s.enabled = s.moved ? false : why.empty();
        s.note = s.enabled ? note : why;
    }
    loadOverrides(p, r, t, r.load_overrides);
    runtimeFlags(r.front, r.runtime, t.k_gdn_v0, p.flags);
    return p;
}

void applyFront(Plan& p, Front f, const RuntimeValues& v, bool k_gdn_v0) { runtimeFlags(f, v, k_gdn_v0, p.flags); }

// v0252-kgcrash (numerics.h)
std::optional<std::string> serializeKernelNoGraph(const Raw& amd_serialize_kernel, RuntimeValues& v) {
    if (!amd_serialize_kernel || v.no_graph) return std::nullopt;
    const char* s = amd_serialize_kernel->c_str();
    char* end = nullptr;
    const unsigned long x = std::strtoul(s, &end, 0);
    if (end == s || (x & 2ul) == 0) return std::nullopt;
    v.no_graph = std::string("1");
    return std::format("AMD_SERIALIZE_KERNEL={}: decode hip graph off (as WHIRL_NO_GRAPH=1): the HIP runtime corrupts the heap "
                       "replaying a graph when it waits after each launch (bit 2); WHIRL_NO_GRAPH=0 keeps the graph",
                       *amd_serialize_kernel);
}

void setQ8dec(Plan& p, bool q8, const std::string& env) {
    p.q8dec = q8;
    const bool def = p.q8dec_default;
    if (env.empty() || q8 == def) return;
    if (q8) {
        p.overrides.push_back(std::format("WHIRL_Q8DEC={}: q8dec on (lossy, user-requested)", env));
        p.lossy_override = true;
    } else {
        p.overrides.push_back(std::format("WHIRL_Q8DEC={}: q8dec off (f16 decode activations)", env));
    }
}

// v0252-f2
const RelaxArm* relaxArm(std::string_view name) {
    for (const RelaxArm& a : relax_moe_arms)
        if (a.name == name) return &a;
    return nullptr;
}
std::string_view relaxMoeDefaultName(bool gfx1151) { return gfx1151 ? relax_moe_default_8060s : relax_moe_default_r9700; }
// v0252-b5 round 3 (PLAN V1-97)
const RelaxArm* relaxDenseArm(std::string_view name) {
    for (const RelaxArm& a : relax_dense_arms)
        if (a.name == name) return &a;
    return nullptr;
}
std::string_view relaxDenseDefaultName(bool gfx1151) { return gfx1151 ? relax_dense_default_8060s : relax_dense_default_r9700; }

void skipItem(Plan& p, Item it, const std::string& why) {
    ItemState& s = p.items[static_cast<std::size_t>(it)];
    if (!s.enabled) return;
    s.enabled = false;
    s.note = why;
}

const char* const k_numerics_switches[] = {"FD_SPLITS", "GEMV_MAX",   "GV_NMAX",  "GV_GROUP", "NO_FUSE", "FLOAT_GEMV",
                                           "GDN_SEQ",   "NAIVE_ATTN", "DBG",      "ATTN_WIDE", "ATTN_DQ4", "ATTN_WS4", "MOE_BN", nullptr};

void noteSwitches(Plan& p, const std::function<std::optional<std::string>(const char*)>& get) {
    for (const char* const* n = k_numerics_switches; *n != nullptr; ++n) {
        const auto v = get(*n);
        if (!v || v->empty()) continue;
        p.overrides.push_back(std::format("WHIRL_{}={}: A/B switch (kernel paths differ from the tested defaults)", *n, *v));
        p.lossy_override = true;
    }
}

void applyOverride(Plan& p, Item it, const char* var, const std::string& value, bool forced, bool applicable) {
    ItemState& s = p.items[static_cast<std::size_t>(it)];
    const bool eff = forced && applicable;
    if (eff == s.enabled) return;
    if (eff) {
        s.enabled = true;
        s.note = std::format("{}={}, user-requested", var, value);
        p.overrides.push_back(std::format("WHIRL_{}={}: {} on (lossy, user-requested)", var, value, itemName(it)));
        if (p.mode == Mode::precise || !s.requested) p.lossy_override = true;
    } else {
        s.enabled = false;
        s.note = std::format("off by WHIRL_{}={}", var, value);
        p.overrides.push_back(std::format("WHIRL_{}={}: {} off", var, value, itemName(it)));
    }
}

std::string applyFastOnlyOverride(Plan& p, Item it, const char* var, const std::string& value, bool forced, bool applicable) {
    if (p.mode == Mode::fast) {
        applyOverride(p, it, var, value, forced, applicable);
        return {};
    }
    if (!forced) return {};
    return std::format("WHIRL_{}={} ignored: {} is a fast-only item ({} never takes it)", var, value, itemName(it), modeName(p.mode));
}

// bug-fastonly: the same note for a refusal outside the plan (chooseKv: a forced 4-bit KV format)
std::string fastOnlyIgnoredNote(Mode m, Item it, const char* var, const std::string& value) {
    return std::format("WHIRL_{}={} ignored: {} is a fast-only item ({} never takes it)", var, value, itemName(it), modeName(m));
}

std::string modeLabel(const Plan& p) {
    std::string l = modeName(p.mode);
    if (p.lossy_override) l += "+overrides";
    return l;
}

std::string logLine(const Plan& p) {
    std::string en, sk;
    for (const ItemState& s : p.items) {
        if (s.enabled) en += std::format("{}{}{}", en.empty() ? "" : ", ", itemName(s.item), s.note.empty() ? "" : " (" + s.note + ")");
        else if (s.requested || s.moved) sk += std::format("{}{} ({})", sk.empty() ? "" : ", ", itemName(s.item), s.note);
    }
    std::string l = "numerics: " + modeLabel(p);
    if (p.mode == Mode::precise && en.empty())
        l += std::string(" - f16/f32 prefill activations, ") + (p.q8dec ? "" : "f16 decode / verify activations, ") + "f32 DeltaNet, f16 KV";
    else l += " - enabled: " + (en.empty() ? std::string("none") : en);
    if (p.mode != Mode::precise || !sk.empty()) l += "; skipped: " + (sk.empty() ? std::string("none") : sk);
    if (p.mode == Mode::fast && !p.on(Item::kvq4) && !p.on(Item::relaxacc) && !p.on(Item::moeskip) && !p.on(Item::headq) &&
        !p.on(Item::ngram4))
        l += "; no fast item applies here: fast runs as balance";
    for (const std::string& o : p.overrides) l += "; " + o;
    l += std::string("; decode: ") + (p.q8dec ? k_q8dec : k_f16dec);
    return l;
}

std::string propsJson(const Plan& p, std::string_view kv) {
    std::string b = "{\"mode\":";
    jsonStr(b, modeName(p.mode));
    b += ",\"source\":";
    jsonStr(b, p.source);
    b += ",\"label\":";
    jsonStr(b, modeLabel(p));
    b += ",\"enabled\":[";
    bool first = true;
    for (const ItemState& s : p.items) {
        if (!s.enabled) continue;
        if (!first) b += ',';
        first = false;
        jsonStr(b, itemName(s.item));
    }
    b += "],\"skipped\":[";
    first = true;
    for (const ItemState& s : p.items) {
        if (s.enabled || (!s.requested && !s.moved)) continue;
        if (!first) b += ',';
        first = false;
        b += "{\"item\":";
        jsonStr(b, itemName(s.item));
        b += ",\"reason\":";
        jsonStr(b, s.note);
        b += '}';
    }
    b += "],\"overrides\":[";
    for (std::size_t i = 0; i < p.overrides.size(); ++i) {
        if (i) b += ',';
        jsonStr(b, p.overrides[i]);
    }
    b += "],\"kv\":";
    jsonStr(b, kv);
    b += ",\"decode\":";
    jsonStr(b, p.q8dec ? "q8dec" : "f16");
    b += ",\"always_on\":[";
    if (p.q8dec) b += "{\"item\":\"q8dec\",\"note\":\"int8 activations in the decode / verify GEMV (llama.cpp q8_1 class)\"}";
    b += "]}";
    return b;
}

namespace {
// chooseKv without a forced format: the mode's choice
KvChoice chooseKvMode(const Request& r, bool moe, const KvCaps& caps) {
    KvChoice c;
    const char* model = moe ? "MoE model" : "dense model";
    // int8 with rotation where the code object has it, else plain int8 (every code object has q8)
    const KvFormat q8 = caps.q8h ? KvFormat::q8h : KvFormat::q8;
    if (r.has(Item::kvq4)) {
        if (caps.fast_q8h && caps.q8h && (!moe || caps.fast_q8h_moe)) {
            // RC6 (FAST-8S, 3-run means on the Radeon 8060S): q8h decodes +7/+19/+14% faster than q4 at
            // 32k/64k/128k, prefill within noise, KL error 4-10x smaller. v0252-8sq4 (fallback): MoE models too where
            // caps.fast_q8h_moe (opt-in; the q4 verify rows re-read the KV per row there, progress/v0252-8sq4.HANDOFF.md)
            c.kv = KvFormat::q8h;
            c.why = std::format("{}, {}: q8h (Radeon 8060S: faster decode than q4)", modeName(r.mode), model);
            return c;
        }
        if (caps.q4) {
            c.kv = KvFormat::q4;
            c.why = std::format("{}, {}: q4", modeName(r.mode), model);
        } else {
            // no q4 KV kernels in this code object (gfx1201 before FAST-1c): f16, the KV
            // fast had there before (no int8 stand-in for q4)
            c.kv = KvFormat::f16;
            c.why = std::format("{}, {}: f16 (no q4 KV kernels on this GPU yet)", modeName(r.mode), model);
        }
        return c;
    }
    // v0252-ornkv2: MoE models too where caps.moe_q8 (gfx1151). q8h, not q8v: half the KV bytes (q8v saves V only) and
    // the gfx1151 q8h decode attention is the tuned int8 path; progress\v0252-ornkv.PRIOR_ART.md
    if (r.has(Item::kvq8) && (!moe || caps.moe_q8)) {
        c.kv = q8;
        c.why = std::format("{}, {}: {}", modeName(r.mode), model, kvFormatName(q8));
        return c;
    }
    c.kv = KvFormat::f16;
    c.why = std::format("{}, {}: f16", modeName(r.mode), model);
    return c;
}

}  // namespace

KvChoice chooseKv(const Request& r, bool moe, const KvCaps& caps, std::optional<KvFormat> forced) {
    KvChoice c;
    // bug-fastonly (audit F-B): a forced 4-bit format is fast-only; precise / balance keep their own choice (below)
    std::string ignored;
    if (forced && kvIs4bit(*forced) && r.mode != Mode::fast) {
        ignored = fastOnlyIgnoredNote(r.mode, Item::kvq4, "KV", kvFormatName(*forced)) + "; ";
        forced.reset();
    }
    if (forced) {
        c.kv = *forced;
        c.debug = true;
        c.why = std::format("WHIRL_KV={} (debug override)", kvFormatName(*forced));
        return c;
    }
    c = chooseKvMode(r, moe, caps);
    c.why = ignored + c.why;
    return c;
}


KvFitLabel kvFitLabel(const Request& r, bool moe, KvFormat kv, bool moe_q8) {
    KvFitLabel l;
    l.mode = modeName(r.mode);
    l.fmt = kvFormatName(kv);
    // a lower-precision mode only helps where it changes the format (precise, dense: balance is q8h; v0252-ornkv2: a
    // MoE model too where its balance KV is int8, moe_q8 = the Radeon 8060S - on the R9700 MoE balance is f16 as well)
    l.alt = r.mode == Mode::precise && (!moe || moe_q8) && kv == KvFormat::f16 ? "--balance allows int8 KV" : "";
    return l;
}

std::optional<KvFormat> kvEstimateRequest(const std::optional<std::string>& kv_env) {
    return kv_env && *kv_env != "auto" ? kvFormatFromName(*kv_env) : std::nullopt;
}

KvFormat kvEstimate(KvEstSite site, const Request& r, bool moe, std::optional<KvFormat> req, bool fast_q8h_moe) {
    const KvCaps caps = kvCapsEstimate(kvEstSiteIntegrated(site), fast_q8h_moe);
    return dump::kv(kvEstSiteName(site), r, moe, caps, req, chooseKv(r, moe, caps, req)).kv;
}

namespace {

// "alt; tail" or "tail"
std::string altThen(const KvFitLabel& lb, std::string_view tail) {
    return lb.alt.empty() ? std::string(tail) : lb.alt + "; " + std::string(tail);
}
// " (alt)" or ""
std::string orAlt(const KvFitLabel& lb) { return lb.alt.empty() ? std::string() : " (" + lb.alt + ")"; }

}  // namespace

CtxFit cliCtxFit(std::uint32_t ctx, bool ctx_explicit, std::uint32_t min_ctx, std::uint64_t free, std::uint64_t later,
                 std::uint64_t per_token, std::uint32_t page, const KvFitLabel& lb) {
    CtxFit r;
    r.ctx = ctx;
    const std::uint64_t toks = (static_cast<std::uint64_t>(ctx) + page - 1) / page * page;
    if (per_token == 0 || toks * per_token + later <= free) return r;
    const std::uint64_t room = free > later ? free - later : 0;
    const std::uint64_t fit = room / per_token / page * page;
    const std::string what = std::format("{} KV for {} tokens needs {:.2f} GiB, about {:.2f} GiB of GPU memory is left for it", lb.fmt, ctx,
                                         gib(toks * per_token), gib(room));
    if (!ctx_explicit && fit >= std::max<std::uint64_t>(min_ctx, page)) {
        r.ctx = static_cast<std::uint32_t>(std::min<std::uint64_t>(fit, ctx));
        r.shrunk = true;
        r.msg = std::format("{} mode keeps the KV cache in {}: {}; context lowered to {} tokens ({})", lb.mode, lb.fmt, what, r.ctx,
                            altThen(lb, "--ctx N sets the context"));
        return r;
    }
    r.refuse = true;
    r.msg = std::format("{} mode keeps the KV cache in {}: {} (room for about {} tokens). Use a shorter --ctx{}", lb.mode, lb.fmt, what, fit,
                        orAlt(lb));
    return r;
}

PoolFit serverPoolFit(std::uint64_t avail, std::uint64_t per_token, std::optional<std::uint32_t> pool_req, bool pool_explicit,
                      std::uint32_t slot_ctx, bool slot_explicit, std::uint32_t page, std::uint32_t pool_cap, const KvFitLabel& lb) {
    PoolFit r;
    r.slot_ctx = slot_ctx;
    const std::uint64_t by_mem = per_token ? std::min<std::uint64_t>(avail / per_token, pool_cap) / page * page : 0;
    bool from_mem = !pool_req;
    if (pool_req) {
        if (static_cast<std::uint64_t>(*pool_req) * per_token <= avail) {
            r.pool = *pool_req;
        } else if (pool_explicit) {
            r.refuse = true;
            r.msg = std::format("{} mode keeps the KV cache in {}: a pool of {} tokens (--ctx) needs {:.2f} GiB, about {:.2f} GiB of "
                                "GPU memory is usable (room for about {} tokens). Use a smaller --ctx{}",
                                lb.mode, lb.fmt, *pool_req, gib(static_cast<std::uint64_t>(*pool_req) * per_token), gib(avail), by_mem,
                                orAlt(lb));
            return r;
        } else {
            r.pool = static_cast<std::uint32_t>(by_mem);
            r.shrunk_pool = true;
            from_mem = true;
        }
    } else {
        r.pool = static_cast<std::uint32_t>(by_mem);
    }
    if (r.pool < 4096) {
        r.refuse = true;
        r.msg = std::format("not enough GPU memory left for a {} KV cache ({} mode): a pool of {} tokens (at least 4096 needed).\n"
                            "  Use a smaller model or quantization, a shorter context{}, or close other programs that use the GPU.",
                            lb.fmt, lb.mode, r.pool, lb.alt.empty() ? std::string() : ", " + lb.alt);
        return r;
    }
    if (from_mem && r.pool < r.slot_ctx) {
        if (slot_explicit) {
            r.refuse = true;
            r.msg = std::format("{} mode keeps the KV cache in {}: --ctx-per-slot {} does not fit, the {} pool holds about {} "
                                "tokens. Use a smaller --ctx-per-slot{}",
                                lb.mode, lb.fmt, r.slot_ctx, lb.fmt, r.pool, orAlt(lb));
            return r;
        }
        r.slot_ctx = r.pool;
        r.shrunk_ctx = true;
    }
    if (r.shrunk_pool || r.shrunk_ctx)
        r.msg = std::format("{} mode keeps the KV cache in {}: pool {} tokens{}{} ({})", lb.mode, lb.fmt, r.pool,
                            r.shrunk_pool ? std::format(" (wanted {})", pool_req.value_or(0)) : std::string(),
                            r.shrunk_ctx ? std::format(", context per request lowered to {} tokens (wanted {})", r.slot_ctx, slot_ctx)
                                         : std::string(),
                            altThen(lb, "--ctx / --ctx-per-slot choose explicitly"));
    return r;
}

}  // namespace whirl::numerics
