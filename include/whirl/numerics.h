// Numerics modes: precise, balance (default), fast.
// SPDX-License-Identifier: Apache-2.0
//
// One mode per process, decided at load (KV format, kernel set and tuning are load-time):
//  - precise (opt-in, --precise): GGUF weights dequantized to f16, f16/f32 activations and accumulation in
//    prefill, f32 DeltaNet chunks, f16 KV on every card (never quantized unless the user sets
//    WHIRL_KV). If f16 KV does not fit, the context shrinks (when not given explicitly) or the load
//    stops with a message pointing to --balance / a shorter context.
//  - balance: the speed-oriented defaults (MXFP4 fp8 prefill activations, f16-WMMA DeltaNet,
//    f16 GEMM intermediates, int8 decode activations q8dec); KV q8h on dense models; MoE models f16, on the
//    Radeon 8060S q8h (v0252-ornkv2: KvCaps::moe_q8; the R9700 screen of q8h on MoE was a DROP, so f16 there).
//    Balance is defined by its allowed items (owner policy 2026-10-16, MODES-MXFP4): fp8, moefp8,
//    q8dec, f16 intermediates (h16, gdnwmma), int8 KV - near-lossless, not bitwise. MoE models get
//    the same items (fp8 + moefp8 back in MoE balance; MOE-BAL 2026-10-13 had made them fast-only).
//  - fast: balance plus aggressive gated items (4-bit KV, relaxed speculative acceptance, ...).
//    Implemented: kvq4 (4-bit KV where the code object has it: Radeon 8060S; elsewhere fast keeps
//    f16 KV until there are q4 kernels) and relaxacc; opt-in (fast_optin_items: an explicit list, "all", WHIRL_MOESKIP or
//    the per-card fast default rule, Target::moeskip_default): moeskip (MoE: routed slots whose renormalized router weight is
//    below a threshold dropped, kept weights renormalized; v0252-f5 from feat027). The others are listed as skipped.
// KV format: fixed per mode and model type (chooseKv), never switched by what fits: a format that
// does not fit shrinks the context (when not given) or refuses. WHIRL_KV is a debug override.
// Items not applicable to the device or model are listed as skipped, never an error.
// The pure parts (parsing, the capability table, KV / context decisions) live here for unit tests.

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "whirl/kv_format.h"

namespace whirl::numerics {

enum class Mode : std::uint8_t { precise, balance, fast };
const char* modeName(Mode m);

enum class Item : std::uint8_t {
    // balance items (implemented)
    fp8,      // MXFP4 dense GEMM with fp8 (e4m3) activations, incl. exponent folding of the weights
    moefp8,   // MoE routed experts (MXFP4) with fp8 activations in prefill
    gdnwmma,  // f16-WMMA DeltaNet chunked prefill (vs the f32 chunk path)
    h16,      // f16 FFN / DeltaNet GEMM outputs before the elementwise ops
    kvq8,     // q8h KV (int8 K and V + f16 scale / 32, Hadamard-rotated q / k): dense models; MoE models on the
              // Radeon 8060S (v0252-ornkv2), f16 KV on the R9700
    specsample,  // temperature > 0: MTP drafts drawn from the draft distribution, accepted with min(1, p/q)
                 // (same output distribution as plain sampling, not the same tokens for a seed)
    // fast items (kvq4 and relaxacc implemented, the rest not yet)
    kvq4,     // 4-bit KV (gfx1151: q4 = int4 + f16 scale / 32, Hadamard-rotated q/k; dense and MoE)
    relaxacc, // relaxed / typical speculative acceptance (whirl/relax_accept.h; changes greedy output)
    headq,    // low-bit output head in the main decode: v0252-headq, a Q4_K copy of a Q6_K head (requant_q6k_q4k at load) read by
              // the decode / verify / prompt-end logits; the draft head is unchanged. Fast-only, opt-in (WHIRL_HEADQ=1), the
              // Radeon 8060S only, dense and MoE models (Target::k_head_q4k + plan(); not screened elsewhere)
    moeskip,  // skip low-weight MoE experts (v0252-f5: renormalized top-K weight < Flags::moe_skip_thr dropped, top
              // Flags::moe_skip_min kept, kept weights renormalized; fast-only, opt-in; new kernel entry points only)
    a8,       // int8 activations for Q4_K / Q5_K / Q6_K prefill (W4A8)
    a4,       // W4A4 prefill
    ngram4,   // v0252-qwen4-ngram (PLAN V1-158, ADR-0027 amendment 4): the Qwen4 PLE n-gram table from the 4-bit file
              // (--ngram-fast) instead of the Q8_0 file (--ngram). Fast-only and on by default (not opt-in); requested only on a
              // model with a PLE table (Target::ple), so no other model's plan, log line or flags change. Which modes read the
              // 4-bit file is ngram_prec_by_mode below (the one place to flip balance, ADR-0027 amendment 5).
    n_items
};
inline constexpr std::size_t n_items = static_cast<std::size_t>(Item::n_items);
const char* itemName(Item it);
const char* itemDesc(Item it);
std::optional<Item> itemFromName(std::string_view s);
inline constexpr std::uint32_t bit(Item it) { return 1u << static_cast<unsigned>(it); }
inline constexpr std::uint32_t balance_items = bit(Item::fp8) | bit(Item::moefp8) | bit(Item::gdnwmma) | bit(Item::h16) | bit(Item::kvq8) | bit(Item::specsample);
inline constexpr std::uint32_t fast_only_items =
    bit(Item::kvq4) | bit(Item::relaxacc) | bit(Item::headq) | bit(Item::moeskip) | bit(Item::a8) | bit(Item::a4) | bit(Item::ngram4);
// MoE models: balance items that only the fast mode enables (an explicit item list still enables
// them). Empty since MODES-MXFP4 (owner 2026-10-16): MoE balance has fp8 + moefp8 again
// (MOE-BAL 2026-10-13 had moved them here). Kept as the per-model-type hook of forModel.
inline constexpr std::uint32_t moe_fast_items = 0;
// implemented items (the rest are "not yet implemented": skipped, the mode runs as balance)
inline constexpr std::uint32_t implemented_items =
    balance_items | bit(Item::kvq4) | bit(Item::relaxacc) | bit(Item::moeskip) | bit(Item::headq) |  // headq: v0252-headq
    bit(Item::ngram4);  // v0252-qwen4-ngram
// v0252-f5 (moeskip, from feat027-moeskip-r1 4b6474b; the F4 port v0252-f4 introduces the same set for moeshx: at the merge
// the set is the union): fast items a plain --fast does not request (only an explicit list, "all", their WHIRL_ switch or
// the per-card fast default rule below): implemented, waiting for their GPU kernel tests / task-accuracy screen (G5 / G6)
// v0252-headq (PLAN V1-143): headq is opt-in as well (WHIRL_HEADQ=1 or an explicit item list), until its fast screen and the
// fast task-accuracy run accept it as the 8060S default.
inline constexpr std::uint32_t fast_optin_items = bit(Item::moeskip) | bit(Item::headq);
// v0252-qwen4-ngram (ADR-0027 amendments 4 / 5; Sir Pifeng 2026-12-05 "precise and balance use the q8 n-gram, fast the q4
// n-gram"): the n-gram table file each mode reads, indexed by Mode. The one table-driven place: plan() requests ngram4 for a
// mode whose entry is q4 (plain mode, PLE model), and ngram::choose() takes the file from that. Flipping balance to q4 after
// the main session's measurement = this entry (plus moving ngram4 into balance_items, which only decides what an explicit
// --balance=items list may name).
enum class NgramPrec : std::uint8_t { q8, q4 };
inline constexpr std::array<NgramPrec, 3> ngram_prec_by_mode = {NgramPrec::q8, NgramPrec::q8, NgramPrec::q4};
// v0252-f5 (DISCOVERY v4 F5): the per-card fast default rule of moeskip - plain --fast requests it for MoE models with MXFP4
// experts on the card whose constant is true (Target::moeskip_default, filled by the loader). Both shipped false until the
// G5 (R9700) / G6 (8060S) screens (speed ABBA + taskacc v2 S arms >= 92 % of precise) accepted an arm; flipping one is
// the whole switch (plus its pin test, testMoeSkipPlan S1).
// v0252-b5 round 3 (PLAN V1-116; the screens re-judged KEEP for the arm k6 on 2026-11-12): on for both cards. The fast
// task-accuracy acceptance of the default is the final batch's step. WHIRL_MOESKIP=0 is the way back (the arm without it).
inline constexpr bool moeskip_fast_default_r9700 = true;
inline constexpr bool moeskip_fast_default_8060s = true;
// v0252-f5: the threshold / min-keep moeskip runs with when no WHIRL_MOESKIP value sets them. v0252-b5 round 3: the screened
// arm k6 = static top 6 (thr 1, min 6 = WHIRL_MOESKIP=1:6; was the estimate tau 0.05 / top 1 before the G5 / G6 screens).
inline constexpr float moeskip_default_thr = 1.0f;
inline constexpr std::uint32_t moeskip_default_min = 6;
// the top slots always kept when a WHIRL_MOESKIP value gives "T" without ":M" (its own meaning, not the default arm's 6),
// and the value of Flags::moe_skip_min wherever moeskip is off (precise / balance plans do not move with the default arm)
inline constexpr std::uint32_t moeskip_value_min = 1;
// WHIRL_MOESKIP = "T" or "T:M": T in [0, 1] (0 = off; 1 = static top-M, as llama.cpp's expert_used_count = M with the
// weights renormalized over the kept slots), M a whole number in [1, 64] (the top M always kept; default
// moeskip_value_min = 1). std::nullopt = malformed (the plan ignores it with a note).
struct MoeSkipValue {
    float thr = 0.f;
    std::optional<std::uint32_t> min_keep;
};
std::optional<MoeSkipValue> parseMoeSkip(std::string_view s);

// ---- arch025-N2a (R-5): the per-variable overrides as Request fields (raw values, parsed in plan())
//
// Every WHIRL_* value that decides a numerics / execution flag of the Model is a Request field, holding the raw value
// (std::nullopt = not set, "" = set to the empty string), exactly as config::EnvSnapshot (arch025-N1, plan C6) keeps
// it. plan() parses each one with the rule its old call site had (file:line next to each field). Not wired yet: the
// loader, loadOrTune, the CLI and the server still decide the Model's flags themselves and pass none of these (N2b
// fills them and deletes the old code). numerics is in the core library, so it cannot see EnvSnapshot (whirl_model)
// or cache::fingerprintEnvKept (whirl_cache); the tests (model_tests, cache_tests) hold the two name lists together.
using Raw = std::optional<std::string>;

// Load-time values (loader + loadOrTune; CLI and server alike: Model::load / loadOrTune run for both).
struct EnvValues {
    // src/model/tune.cpp:852-982 (loadOrTuneImpl)
    Raw fp8, fp8_mask, g8t, gdn_wmma, act_fuse, gemmh, gemmhq, attn_kx, attn_kg, attn_dqf, attn_seg, gdn_ba, gdn_in2, q4_relaxed,
        ffn_h16, gdn_strix, gdn_strix_min, kv, q8dec, relax, relax_k, relax_alpha, relax_eps, relax_delta, spec_sample;
    // src/model/loader.cpp:550-553; feat026-moep: moep_gu / moep_dn / moep_comb (WHIRL_MOEP_GU / _DN / _COMB);
    // v0251-a11port (feat026-router): moe_rfuse (WHIRL_MOE_RFUSE)
    Raw moe_fp8, moe_mxw, moe_wide, moe_rbf, moep_gu, moep_dn, moep_comb, moe_rfuse;
    // v0252-c1port (feat026-attnkg97 / -97k): attn_kgvar (WHIRL_ATTN_KGVAR, the gfx1201 f16 attn_kg variant; class B)
    Raw attn_kgvar;
    // v0252-c3port (feat026-moedec): moe_fuse / gemvh_f32 (WHIRL_MOE_FUSE / WHIRL_GEMVH_F32)
    Raw moe_fuse, gemvh_f32;
    // v0252-8sdec (PLAN V1-142): gemvh_grp (WHIRL_GEMVH_GRP, the precise grouped gemvh; class B)
    Raw gemvh_grp;
    // v0252-ws4r97b (PLAN V1-87 phase 2): attn_ws4r (WHIRL_ATTN_WS4R, the gfx1201 attn_ws4r variant; class B)
    Raw attn_ws4r;
    // v0252-l2split (PLAN V1-88): attn_lsplit (WHIRL_ATTN_LSPLIT, the gfx1201 decode / verify split count by machine fill; lossy
    // class: balance / fast only)
    Raw attn_lsplit;
    // v0252-f5 (feat027 moeskip): WHIRL_MOESKIP=T[:M], fast-only (applyFastOnlyOverride; precise / balance ignore it)
    Raw moeskip;
    // v0252-strixc2 (PLAN V1-09): attn_sx (WHIRL_ATTN_SX: "0" turns the balance gfx1151 attn_sx prefill attention off;
    // any other value keeps the plan's choice; never on in precise / fast - Plan::ignored notes a non-"0" value there)
    Raw attn_sx;
    // v0252-8sfp (PLAN V1-144): attn_i4qk (WHIRL_ATTN_I4QK: "0" turns the fast gfx1151 int4 Q.K^T prefill attention off;
    // any other value keeps the plan's choice; never on in precise / balance - Plan::ignored notes a non-"0" value there)
    Raw attn_i4qk;
    // v0252-8sattn3 (PLAN V1-148): attn_i4pf (WHIRL_ATTN_I4PF: the int4 prefill attention with Q codes in LDS + K / V prefetch,
    // bit-identical to the int4 form; "0" / "" off, any other value on, unset = the profile; only where attn_i4qk is on -
    // Plan::ignored notes a non-"0" value in precise / balance)
    Raw attn_i4pf;
    // v0252-attnlat (PLAN V1-148): attn_pfx (WHIRL_ATTN_PFX: the f16 prefill attention with its K / V loads in one clause,
    // attn_pfx_f16r, bit-identical to attn_prefill_wmma; "0" / "" off, any other value on, unset = the profile; every mode)
    Raw attn_pfx;
    // v0252-attnsx (PLAN V1-148): attn_sxn (WHIRL_ATTN_SXN: attn_sxn<NP> in place of attn_sx<NP>, same bits; "0" / "" off,
    // any other value on, unset = the profile; only where attn_sx is on, i.e. balance)
    Raw attn_sxn;
    // v0252-8smoe (PLAN V1-147): moep_guw (WHIRL_MOEP_GUW: a kernels::kMoepGu variant name = the routing-aware wide gate + up
    // tile; "0", "" or an unknown name = off; class B: every moep gate + up variant stores the same bits)
    Raw moep_guw;
    // v0252-8smoe2 (PLAN V1-147): moep_dhs (WHIRL_MOEP_DHS: the coalesced f16 down epilogue, class B), moep_dna (WHIRL_MOEP_DNA:
    // a kernels::kMoepDn name = the COMB 5 atomic down variant, class L as MOEP_COMB), moep_fq (WHIRL_MOEP_FQ: the
    // fused-dequant moep twins, class B); bool ones: "0" / "" = off, any other value on
    Raw moep_dhs, moep_dna, moep_fq;
    // v0252-8sq4 (PLAN V1-140 / V1-109, F8; q4 KV = fast only): dq4_order (WHIRL_DQ4_ORDER: attn_dq4o, the verify-row-first
    // block order, class B: same partials) and dq4_min_keys (WHIRL_DQ4_MINKEYS: the attn_dq4 split count from a keys-per-split
    // target, class F: another partition and combine order). Applied in fast only; "0" / "" = off
    Raw dq4_order, dq4_min_keys;
    // v0252-8sq5 (PLAN V1-109; fast only): dq4_splits (WHIRL_DQ4_SPLITS: the q4 decode / verify split count; "auto" = the
    // device profile's measured table, "0" / "" = today's rule, 1..256 = that count; class F: another partition)
    Raw dq4_splits;
    // v0252-w4a4k2 (PLAN V1-144 K2): w4a4_sim (WHIRL_W4A4_SIM, the W4A4 fake-quant research arm of the fast gfx1151 dense prefill
    // GEMM; parseW4a4Sim; fast only, gfx1151, dense MXFP4 models; default off; Plan::ignored notes it where it is not taken)
    Raw w4a4_sim;
    // v0252-w4a4p (PLAN V1-144 round 1): w4a4 (WHIRL_W4A4=1: the PRODUCT W4A4 iu4 GEMM of the fast gfx1151 dense prefill =
    // Flags::w4a4_sim = wga | w4a4_iu4; parseW4a4; fast only, gfx1151, dense MXFP4 models; default off)
    Raw w4a4;
    // v0252-headq (PLAN V1-143): headq (WHIRL_HEADQ: "0" / "" off, any other value requests the fast item headq, the Q4_K copy
    // of the output head; fast-only through applyFastOnlyOverride - precise / balance: plan untouched, one Plan::ignored note)
    Raw headq;
    // v0252-qwen4-xnhdef (PLAN V1-169): hc_xnh (WHIRL_HC_XNH: "1" forces the HC f16-xn prefill norm on, "0" off, unset / other
    // = the card's per-mode default; balance / fast only, under item h16 - precise never, Plan::ignored notes a value there)
    Raw hc_xnh;
    // v0252-qwen4-hcdnrdef (PLAN V1-169): hc_dnr (WHIRL_HC_DNR, parseHcDnr: "0" forces the HC down split-K off, "<S>[m|f]"
    // forces that form, unset / invalid = the card's per-mode default; balance / fast only, under item h16 - precise never,
    // Plan::ignored notes a value there and an invalid value)
    Raw hc_dnr;
    // v0252-qwen4-r97c0 (PLAN V1-169): qsa_pfdev (WHIRL_QSA_PFDEV: "1" forces the device-written QSA prefill cache rows on,
    // "0" off, unset / other = the card's per-mode default; balance / fast only - precise never, Plan::ignored notes a value)
    Raw qsa_pfdev;
    // v0252-qwen4-r97gemmo (PLAN V1-169): gemmh16 (WHIRL_GEMMH16: "1" the 16-wave gemmh twins gemmh16_f16 / gemmhh16_f16 on
    // the shapes of ops::GemmFlags::gemmh16_rmax / gemmh16_kmin (round 2: only 2048 x K4096 won), "2" on every gemmh shape (round 1),
    // "0" the 8-wave gemmh_f16 / gemmhh_f16, unset / other = the card's default Target::gemmh16_profile; same bits, every mode)
    Raw gemmh16;
    // v0252-qwen4-pleg (PLAN V1-169): ple_gatep (WHIRL_PLE_GATEP: "1" forces the parallel PLE gate kernel ple_gate_xp on, "0"
    // off, unset / other = the card's per-mode default; balance / fast only - precise never, Plan::ignored notes a value)
    Raw ple_gatep;
    // v0252-qwen4-r97pleg (PLAN V1-169): ple_gates (WHIRL_PLE_GATES: "1" forces ple_gate_xs - ple_gate_x's bits with coalesced
    // loads - on, "0" off, unset / other = the card's default Target::ple_gates_profile; same bits, every mode)
    Raw ple_gates;
    // v0252-qwen4-8sgdnsc (PLAN V1-174): gdn_scsplit (WHIRL_GDN_SCSPLIT: "1" / "2" / "4" / "8" run the gfx1151 strix
    // chunked scan as gdn_sx_scan_c<N>, each head's value columns split over N workgroups; "0", unset or another value =
    // gdn_sx_scan; bitwise equal, so every mode - only where flag gdn_strix is on); round 2: "r" / "rv" the spill-trimmed
    // unsplit scans gdn_sx_scan_r / gdn_sx_scan_rv (flag values gdn_scsplit_r / gdn_scsplit_rv)
    Raw gdn_scsplit;
    // v0252-qwen4-8shcupo (PLAN V1-175): hc_upocc8s (WHIRL_HC_UPOCC8S: "1" / "2" / "3" / "4" run the gfx1151 HC up GEMM of
    // the f16-xn prefill path as hc_up_gmo<N>_q8_0h instead of hc_up_gmv_q8_0h - less LDS so more workgroups fit a WGP; the
    // same WMMA chain and gate mean, bitwise equal, so every mode; "0" = hc_up_gmv_q8_0h, unset or another value = the card's
    // default Target::hc_upocc8s_profile)
    Raw hc_upocc8s;
    // numerics::noteSwitches (k_numerics_switches, same order): recorded as overrides only
    std::array<Raw, 13> switches{};

    struct Entry {
        const char* name;  // without the WHIRL_ prefix
        Raw EnvValues::* field;
    };
    static constexpr std::size_t n_fields = 63;  // v0252-qwen4-8shcupo: + hc_upocc8s (62 -> 63)  // merge r97pleg + 8sgdnsc: ple_gates, gdn_scsplit (60 -> 62)  // v0252-qwen4-r97pleg: + ple_gates (60 -> 61)  // v0252-qwen4-8sgdnsc: + gdn_scsplit (60 -> 61)  // v0252-qwen4-r97gemmo: + gemmh16 (59 -> 60)  // v0252-qwen4-pleg: + ple_gatep (58 -> 59)  // v0252-qwen4-r97c0: + qsa_pfdev (57 -> 58)  // v0252-qwen4-hcdnrdef: + hc_dnr (56 -> 57)  // v0252-qwen4-xnhdef: + hc_xnh (55 -> 56)  // merge v0252-gemvlds + v0252-kvlong: + headq (54 -> 55)  // merge v0252-w4a4 + v0252-kvlong: attn_pfx, attn_sxn (52 -> 54)  // v0252-w4a4p: + w4a4 (51 -> 52)  // v0252-w4a4k2: + w4a4_sim (50 -> 51)  // v0252-8sq5: + dq4_splits (49 -> 50)  // v0252-8sattn3: + attn_i4pf (48 -> 49)  // v0252-8sq4: + dq4_order, dq4_min_keys (46 -> 48)  // v0252-8smoe2: + moep_dhs, moep_dna, moep_fq (43 -> 46)  // v0252-8smoe: + moep_guw (41 -> 42; merge: add other branches' rows); v0252-mrg2: + v0252-8sdec gemvh_grp (42 -> 43)
    // every Raw field once (switches are k_numerics_switches); the reflection test checks the count against sizeof
    static const std::array<Entry, n_fields>& names();
    // by name, switches included (nullptr for an unknown name)
    const Raw* find(std::string_view name) const;
    Raw* find(std::string_view name);
};

// Which front end applies its after-load knobs, and with which parse rules. none: no front end (host-only tests,
// --dump-only cells: the S0b-2 dumps are taken after loadOrTune, before these knobs).
enum class Front : std::uint8_t { none, cli, server };

// After-load knobs of the front ends: src/cli/build_model.cpp applyRuntimeEnv (GDN_V0: chat only; arch025-C2);
// src/server/server_main.cpp:1040-1120. A front end fills only the names it applies (the server sends none of the
// CLI-only ones: DBG, GEMV_MAX, NO_GRAPH, GV_GROUP, GV_NMAX = Entry::cli_only, arch025-lane1 leg 9).
struct RuntimeValues {
    Raw float_gemv, dbg, gemv_max, no_graph, no_fuse, draft_window, draft_window_min, naive_attn, attn_wide, attn_dq4, dq4_dyn,
        attn_ws4, moe_bn, gdn_seq, gv_group, gv_nmax, gdn_v0, wide_verify, head_chunk;
    struct Entry {
        const char* name;
        Raw RuntimeValues::* field;
        bool cli_only = false;  // whirl.exe only: whirl-server does not read or send it
    };
    static constexpr std::size_t n_fields = 19;
    static const std::array<Entry, n_fields>& names();
};

// The requested mode and items.
struct Request {
    Mode mode = Mode::precise;
    std::uint32_t items = 0;  // requested lossy items
    bool custom = false;      // an explicit item list (--balance=fp8,kvq8)
    std::string source = "default";
    std::uint32_t moved = 0;  // items the mode would request but forModel moved to fast for this model
    // arch025-N2a: per-variable overrides (empty: the mode's choice; plan() then decides exactly as before N2a)
    EnvValues env;
    // true: plan() also does loadOrTune's part on the items (per-item overrides, WHIRL_Q8DEC, the relaxacc parameter
    // note, noteSwitches; tune.cpp:939-982). false (every caller until N2b): the items exactly as before N2a, and
    // loadOrTune adds that part itself. Plan::flags are computed either way.
    bool load_overrides = false;
    Front front = Front::none;
    RuntimeValues runtime;  // read only when front != none
    bool has(Item it) const { return (items & bit(it)) != 0; }
};

// "precise" | "balance" ("balanced") | "fast", optionally ":item,item" ("=item,item" for the
// --balance= / --fast= flags is split off by the caller). Throws std::invalid_argument.
Request parseMode(std::string_view spec, std::string source);
// The request for a model type: balance (no explicit item list) on a MoE model drops
// moe_fast_items (recorded in `moved`, reported as skipped; empty since MODES-MXFP4). Precise, fast, custom lists and dense
// models are unchanged. Idempotent; the loader applies it
// once the model type is known.
Request forModel(const Request& r, bool moe);
// The mode's default decode / verify / small-batch activation form for a model type: true = int8
// (q8dec). precise -> f16; balance and fast -> int8 on dense and MoE models alike (MOE-BAL-3).
bool q8decDefault(const Request& r, bool moe);
// Command line (flags already collected: --mode V / --precise / --balance[=items] / --fast[=items];
// several flags -> invalid_argument) first, else WHIRL_MODE, else precise.
Request resolve(std::optional<std::string> cli_spec, std::optional<std::string> env_mode);
// One command-line argument: true (and *spec set) if it is a mode flag. "--mode" takes the next
// argument (*takes_next = true). Throws std::invalid_argument for a malformed flag.
bool modeFlag(std::string_view arg, std::string* spec, bool* takes_next);

// What the device and model support (filled by the loader; plain bools for tests).
struct Target {
    bool gfx1151 = false;            // Radeon 8060S code object
    bool has_mxfp4 = false;          // any MXFP4 tensor
    bool moe = false;
    bool moe_mxfp4 = false;          // routed experts are MXFP4
    // v0252-qwen4-prefill (PLAN V1-175): some MoE layer's three routed expert tensors are MXFP4 while the first MoE layer's are
    // not (a mixed file: the Qwen4 C5 file keeps Q8_0 experts in its edge layers); the 8060S moep prefill defaults then apply
    // as for an all-MXFP4 file (ops::chooseMoe takes the moep GEMMs per layer only where all three are MXFP4). moeskip / moefp8
    // still follow moe_mxfp4. tune.cpp numericsTarget; WHIRL_MOEP_MIXED=0 leaves it false (the previous plan; any other value or unset = on).
    bool moe_mxfp4_some = false;
    bool k_gemm8 = false;            // fp8 WMMA GEMMs present
    bool k_gemm8_moe = false;        // MXFP4 x fp8 grouped expert GEMMs present
    bool k_gdn_wmma = false;         // f16-WMMA DeltaNet kernels present
    bool k_kv_q8v = false, k_kv_q8h = false;
    bool mtp = true;                 // MTP head present
    bool k_spec_sample = true;       // draft_sample_rows kernel present
    bool k_kv_q4 = false;      // q4 KV kernels present (gfx1151)
    bool kv_explicit = false;  // WHIRL_KV set to a format (the KV items then do not choose)
    bool fast_kv_q8h = false;  // fast takes q8h for kvq4 on dense models (KvCaps::fast_q8h, gfx1151)
    // ---- arch025-N2a: what Plan::flags needs besides the above. arch025-N2b: the gdn_strix input is gone; plan()
    // decides flags.gdn_strix from the fields below (gdnwmma runs as the gfx1151 strix-llama.cpp chunked prefill, GDN-8S).
    bool strix_profile = false;  // device::Profile::gdn_strix (gfx1151 row)
    bool k_gdn_sx = false;       // gdn_sx_prep and gdn_sx_scan present
    bool gdn_strix_shape = false;  // d_state 128, head V 128, n_k_heads > 0, n_v_heads % n_k_heads == 0, ratio <= 4
    bool k_gemm8t = false;       // the whole fragment-tiled fp8 set (Model::useTiledFp8, forward.cpp:269-277)
    bool k_gdn_v0 = false;       // gdn_step_norm_v0 present (WHIRL_GDN_V0)
    // ---- v0252-f2 (DISCOVERY v4 row F2): fast MoE relaxed acceptance. relax_moe_arm = the name of the RelaxArm fast
    // takes on a MoE model by default (the loader fills relaxMoeDefaultName(gfx1151); "" = off, every hand-built
    // Target); k_relax_rank = the one-pass relaxacc check (F1, argmax_rank_rows_to) is in the code object and enabled
    // on this family (v0252-f2def2: device::Profile::relax_rank_check, both GPUs since v0252-f1flip): the R9700 takes the arm only
    // with it (the topk_rows check costs ~5.5-12 % of an R9700 Ornith cycle [est]); the 8060S arm needs no F1.
    std::string_view relax_moe_arm{};
    bool k_relax_rank = false;
    // v0252-b5 round 3 (PLAN V1-97): the name of the RelaxArm fast takes on a DENSE model (relax_dense_arms; the loader fills
    // relaxDenseDefaultName(gfx1151); "" = the Flags defaults k 4 / alpha 0.1, every hand-built Target)
    std::string_view relax_dense_arm{};
    // v0252-f5 (moeskip): the routing kernels (moe_topk_skip, moe_skip_apply, moe_route_skip, moe_combine_skip; both code
    // objects) and the per-card fast default rule (moeskip_fast_default_r9700 / _8060s)
    bool k_moe_skip = false;
    bool moeskip_default = false;
    // v0252-strixc2 (PLAN V1-09): device::Profile::attn_sx_balance (the gfx1151 row): balance prefill attention attn_sx
    bool attn_sx_profile = false;
    // v0252-swattn (PLAN V1-148): device::Profile::attn_sx_dense (the gfx1151 row): attn_sx by default for dense models too
    bool attn_sx_dense_profile = false;
    // v0252-8sfp (PLAN V1-144): device::Profile::attn_i4qk_fast (the gfx1151 row): fast prefill attention int4 Q.K^T
    bool attn_i4qk_profile = false;
    // v0252-8sattn3 (PLAN V1-148): device::Profile::attn_i4_qlds_pf (opt-in on both rows): the int4 Q-in-LDS + prefetch form
    bool attn_i4pf_profile = false;
    // v0252-w4a4def (PLAN V1-144): device::Profile::w4a4_dense_fast - the WHIRL_W4A4 digit a fast dense MXFP4 plan takes when
    // WHIRL_W4A4 is unset (0 = off; the gfx1151 row 3)
    std::uint32_t w4a4_dense_fast_profile = 0;
    // v0252-w4a4vram (PLAN V1-144): the form of that default by memory (w4a4CopyPick). w4a4_copy_profile = device::Profile::
    // w4a4_dense_fast_copy (the digit taken instead when the copy fits; 0 = never, the gfx1151 row 1); w4a4_copy_bytes = the
    // converted copies this model would add (w4a4CopyBytesOf over the matrices the copy form takes, Context::w4qCopyBytes);
    // w4a4_copy_room = the GPU memory left after the model, the KV pool and every other load-time allocation, as the load
    // estimated it (the server on an integrated GPU: carve-out minus its UMA estimate; nullopt = unknown -> the LUT form)
    std::uint32_t w4a4_copy_profile = 0;
    std::uint64_t w4a4_copy_bytes = 0;
    std::optional<std::uint64_t> w4a4_copy_room;
    // v0252-attnlat (PLAN V1-148): device::Profile::attn_pfx_f16r (opt-in, off on both rows): the one-clause f16 prefill attention
    bool attn_pfx_profile = false;
    // v0252-attnsx (PLAN V1-148): device::Profile::attn_sx_nosel (on in the gfx1151 row, round 5): attn_sxn<NP> for attn_sx<NP>
    bool attn_sxn_profile = false;
    // v0252-8smoe (A, PLAN V1-95): device::Profile::moep_comb_fast_skip - the MoE prefill combine of a fast plan that runs
    // moeskip (MXFP4 routed experts, no WHIRL_MOEP_COMB); 0 = the family's non-f16 combine (moepCombMoeSkip)
    std::uint32_t moep_comb_fast_skip_profile = 0;
    // v0252-8smoe (B, PLAN V1-147): device::Profile::moep_guw - the routing-aware wide gate + up variant (kMoepGu index + 1,
    // 0 = off) of a balance / fast plan with the moep GEMMs (gfx1151, MXFP4 routed experts)
    std::uint32_t moep_guw_profile = 0;
    // v0252-8smoe2 (PLAN V1-147): device::Profile moep_dhs / moep_dna / moep_fq (gfx1151 moep plans; opt-in rows)
    bool moep_dhs_profile = false;
    std::uint32_t moep_dna_profile = 0;
    bool moep_fq_profile = false;
    // v0252-8sq4 (F8): device::Profile attn_dq4_row_order / dq4_min_keys (opt-in rows; the fast plan's dq4_order / dq4_min_keys)
    bool dq4_order_profile = false;
    std::uint32_t dq4_min_keys_profile = 0;
    // v0252-8sdec (PLAN V1-142): device::Profile::gemvh_group_dense (the gfx1151 row): numerics flag gemvh_grp on dense models
    bool gemvh_grp_profile = false;
    // v0252-headq (PLAN V1-143): the model's output head can get a Q4_K copy for the decode (ops::chooseHeadSrc with the item on:
    // a Q6_K head with whole 256-value superblocks, requant_q6k_q4k and the q4_k decode GEMV in the code object)
    bool k_head_q4k = false;
    // v0252-qwen4-ngram: the model has a PLE n-gram table (Qwen4 cfg.q4.ple) / the 4-bit table file was given (--ngram-fast)
    bool ple = false;
    bool ngram_q4_file = false;
    // v0252-qwen4-xnhdef (PLAN V1-169): k_hc_xnh = the model has the HC mixer (cfg.q4.hc_count > 0) and the code object has
    // hc_comb_norm_v4xh plus an f16-xn up kernel (hc_up_gm2vh_q8_0 or hc_up_gm_q8_0h); hc_xnh_balance / hc_xnh_fast =
    // device::Profile::hc_xnh_balance / _fast (the card's per-mode default of flag hc_xnh)
    bool k_hc_xnh = false;
    bool hc_xnh_balance = false;
    bool hc_xnh_fast = false;
    // v0252-qwen4-hcdnrdef (PLAN V1-169): k_hc_dnr = the model has the HC mixer and the code object has hc_lo_ps plus a split-K
    // HC down kernel (hc_dnr_q8_0 / hc_dnr64_q8_0 / hc_dnr_f16: gfx1201 only); hc_dnr_balance / hc_dnr_fast = parseHcDnr of
    // device::Profile::hc_dnr_balance / _fast (the card's per-mode default of flag hc_dnr; 0 = off)
    bool k_hc_dnr = false;
    std::uint32_t hc_dnr_balance = 0;
    std::uint32_t hc_dnr_fast = 0;
    // v0252-qwen4-r97c0 (PLAN V1-169): k_qsa_pfdev = a QSA model (cfg.q4.qsa) and the code object has qsa_kstore + qsa_kpool;
    // qsa_pfdev_balance / _fast = device::Profile::qsa_pfdev_balance / _fast (the card's per-mode default of flag qsa_pfdev)
    bool k_qsa_pfdev = false;
    bool qsa_pfdev_balance = false;
    bool qsa_pfdev_fast = false;
    // v0252-qwen4-r97gemmo: gemmh16_profile = device::Profile::gemmh16 (the card's default of flag gemmh16: the 16-wave
    // f16 prefill GEMM twins, bitwise == gemmh_f16; every mode); ops::chooseGemmF16 also needs the kernels
    bool gemmh16_profile = false;
    // v0252-qwen4-pleg (PLAN V1-169): k_ple_gatep = the code object has ple_gate_xp; ple_gatep_balance / _fast =
    // device::Profile::ple_gatep_balance / _fast (the card's per-mode default of flag ple_gatep)
    bool k_ple_gatep = false;
    bool ple_gatep_balance = false;
    bool ple_gatep_fast = false;
    // v0252-qwen4-r97pleg (PLAN V1-169): k_ple_gates = the code object has ple_gate_xs; ple_gates_profile =
    // device::Profile::ple_gates (the card's default of flag ple_gates: bitwise == ple_gate_x, every mode)
    bool k_ple_gates = false;
    bool ple_gates_profile = false;
    // v0252-qwen4-8sgdnsc (PLAN V1-174): k_gdn_scsplit = the code object has the column-split scans gdn_sx_scan_c1 / c2 /
    // c4 / c8 and (round 2) the spill-trimmed gdn_sx_scan_r / _rv (gfx1151); flag gdn_scsplit needs it
    bool k_gdn_scsplit = false;
    // round 3: gdn_scan_rv_profile = device::Profile::gdn_scan_rv (the card's default of flag gdn_scsplit: gdn_scsplit_rv)
    bool gdn_scan_rv_profile = false;
    // v0252-qwen4-8shcupo (PLAN V1-175): k_hc_upocc8s = the code object has hc_up_gmo1..4_q8_0h (gfx1151); hc_upocc8s_profile =
    // device::Profile::hc_upocc8s (the card's default of flag hc_upocc8s, 0 = hc_up_gmv_q8_0h)
    bool k_hc_upocc8s = false;
    std::uint32_t hc_upocc8s_profile = 0;
};

// ---- v0252-f2: the fast MoE relaxacc arms (the G3a / G4a screen arms) and the shipped default per GPU.
// drafts = the fixed MTP drafts per cycle with this arm (0 = the device's default, spec::mtpDefaults: 1 on MoE).
// The F2 screen ran the arms on builds whose default was "off", where WHIRL_RELAX=1 meant k4a10. Since v0252-f2def
// ships an arm, WHIRL_RELAX=1 (or no WHIRL_RELAX) on Ornith fast = the GPU's shipped arm (R9700 k4a10d2 with 2 drafts,
// 8060S k6a05), and WHIRL_RELAX_K / _ALPHA override k / alpha but keep the arm's drafts (numerics.cpp loadOverrides).
// So a runner must name every knob of an arm: off = WHIRL_RELAX=0; k4a10 = WHIRL_RELAX=1 WHIRL_RELAX_K=4
// WHIRL_RELAX_ALPHA=0.1 WHIRL_MTP_DRAFTS=1; k6a05 = ... K=6 ALPHA=0.05 DRAFTS=1; k4a10d2 = ... K=4 ALPHA=0.1 DRAFTS=2.
// Landing a new pick = changing the name below (and its pin in tests/unit numerics_plan_tests testRelaxMoeArms), not
// the rule.
struct RelaxArm {
    std::string_view name;
    bool on;
    std::uint32_t k;
    float alpha;
    std::uint32_t drafts;
};
inline constexpr std::array<RelaxArm, 4> relax_moe_arms{{
    {"off", false, 4, 0.1f, 0},
    {"k4a10", true, 4, 0.1f, 0},
    {"k6a05", true, 6, 0.05f, 0},
    {"k4a10d2", true, 4, 0.1f, 2},
}};
// Shipped defaults (v0252-f2def; DISCOVERY v4 §5.5; ADR-0011 fast acceptance = task accuracy >= 92 % of precise):
// 8060S k6a05 (G4a +9.1 % chat; T1 task accuracy R 0.9851, q7 job 96); R9700 k4a10d2 (G3a +17.9 % chat; T1 R 0.9915 on
// the fixed build, KB v0252-btl:gpu-confirm-r9700; needs F1's one-pass check, Target::k_relax_rank).
inline constexpr std::string_view relax_moe_default_8060s = "k6a05";
inline constexpr std::string_view relax_moe_default_r9700 = "k4a10d2";
// nullptr for an unknown name ("" included)
const RelaxArm* relaxArm(std::string_view name);
// The default arm name for the code object (Target::gfx1151): relax_moe_default_8060s / _r9700.
std::string_view relaxMoeDefaultName(bool gfx1151);
// ---- v0252-b5 round 3 (PLAN V1-97): the fast DENSE relaxacc arms, the same mechanism (Target::relax_dense_arm). A dense
// model always ran relaxed acceptance in fast with the Flags defaults (k 4, alpha 0.1): an arm only replaces k / alpha
// (drafts 0 = the device's draft count, unchanged); WHIRL_RELAX_K / _ALPHA still override, WHIRL_RELAX=0 turns it off.
// Shipped: gfx1201 (R9700) k8a02 = K 8, alpha 0.02 (Swift fast screen KEEP, KB v0252-k8p1:p1-gate-r9700); gfx1151 (8060S)
// k8a02 too since v0252-8sdec (PLAN V1-143; its screen progress/8sdec-screen.json; the 8060S keeps its own draft count,
// slope 0.12). The A arm on either card = WHIRL_RELAX_K=4 WHIRL_RELAX_ALPHA=0.1 (the plan before the arm).
inline constexpr std::array<RelaxArm, 1> relax_dense_arms{{
    {"k8a02", true, 8, 0.02f, 0},
}};
inline constexpr std::string_view relax_dense_default_r9700 = "k8a02";
inline constexpr std::string_view relax_dense_default_8060s = "k8a02";
// nullptr for an unknown name ("" included)
const RelaxArm* relaxDenseArm(std::string_view name);
// The default dense arm name for the code object (Target::gfx1151): relax_dense_default_8060s / _r9700.
std::string_view relaxDenseDefaultName(bool gfx1151);

// gdnwmma / h16 for a model without MXFP4 tensors (KG-1): dense models on the R9700 only
// (MoE non-MXFP4 models and the Radeon 8060S keep the f32 paths).
inline bool denseQuantRelaxed(const Target& t) { return !t.has_mxfp4 && !t.moe && !t.gfx1151; }

struct ItemState {
    Item item{};
    bool requested = false;
    bool moved = false;    // not requested: a fast-only item for this model type (Request::moved)
    bool enabled = false;  // requested (or user-forced) and applicable
    std::string note;      // enabled: detail; skipped: reason
};

// ---- arch025-N2a: the concrete execution flags (the Model's numerics members, one field each)
//
// X(kind, name, default, dump key): kind B = bool, U = std::uint32_t, F = float; default = the Model member's
// initializer (include/whirl/model.h; gv_group / gv_nmax: src/model/config.cpp:23-24); dump key = the "D exec:" key of
// WHIRL_DUMP_EXEC (src/model/exec_dump.cpp), "" = not in the dump (gdn_v0 swaps a kernel: the launch log pins it).
// Every flag is in bitsKey(): none is proven not to change the bits (use_graph replays the same launches, but that is
// not pinned at level 5; the CLI and the server differ there, the tier fingerprint is the server's only).
// Not here (decided elsewhere, listed in tests/unit numerics_flags_scope): the KV format and its bools (kv_q8, kv_rot,
// kv_kf16, kv_q4, kv_mode, fd_splits: numerics::chooseKv / resolveFdSplits, N3), the tune results (gemv_r, gemv_w,
// tune table, WHIRL_GEMV_R / _W / _WH: config.cpp applyGemvEnv), per-forward state (out_h16, mm_class, small_max,
// head_phase, mtp_batch, mrope_on, rpos_rows) and sizes.
// feat026-moep: moep_gu / moep_dn = the kernels::kMoepGu / kMoepDn variant index + 1 (0 = off), moep_comb = the
// MoeFlags combine; v0251-a7port: on the Radeon 8060S (Target::gfx1151) with MXFP4 routed experts plan() starts from
// kernels::kMoepDefault, WHIRL_MOEP_GU / _DN name a variant ("0", "" or an unknown name = off), WHIRL_MOEP_COMB by
// std::strtoul. Not in the S0b-2 dump (recorded before them): the launch log pins the kernels.
// v0252-ornkv2 (PLAN V1-94): the gfx1151 combine default is 3 (f16 moe_yd + moe_combine4h, balance item f16
// intermediates) in balance with the item h16; precise and fast keep kMoepDefault.comb (1).
// v0252-c1port: attn_kg_var = WHIRL_ATTN_KGVAR by std::strtoul, kept only as 1 (attn_kgv) or 3 (attn_kgk), any other
// value 0 (the shipped attn_kg; var 2 attn_kgw of feat026-attnkg97 is not ported: not bit-identical); default 0 on
// every card. Not in the S0b-2 dump either (the launch log pins the kernel).
// v0252-c1acc (REVIEW-v0252-c1 C-1 / C-3): default kAttnKgVarAuto on the gfx1201 code object (ops::kAttnKgAuto picks the
// variant per NP x KV path), 0 on the gfx1151 one (no attn_kg there); WHIRL_ATTN_KGVAR = "auto" or a whole decimal 0 / 1 /
// 3 (parseKgVar) overrides it in every mode; any other value keeps the default and Plan::ignored carries one note. Still
// in bitsKey (C-4, conservative: the default change re-keys the gfx1201 KV tiers once).
// v0252-ws4r97b (PLAN V1-87 phase 2): attn_ws4r = kAttnWs4rAuto on every card (device::Profile::attn_ws4r_q8 / _f16 pick the
// gfx1201 attn_ws4r variant per KV format; gfx1151 rows 0); WHIRL_ATTN_WS4R = "auto" or a whole decimal 0 / 1 / 2
// (parseWs4r) overrides it in every mode, class B (bit-identical to attn_wsplit1 / 2, kt ws4r); any other value keeps auto
// with one Plan::ignored note. In bitsKey like every flag (the new field re-keys the KV tiers of both cards once). Not in
// the S0b-2 dump (the launch log pins the kernel).
// v0252-l2split (PLAN V1-88): attn_lsplit = the decode / verify attention split count rule of the gfx1201 attn_wsplit /
// attn_ws4r path (ops::lsplitCount): 0 = today's split count (fd_splits), kAttnLsplitAuto = device::Profile::
// attn_lsplit_blocks (the machine-fill block target; gfx1201 64, gfx1151 0 = off), N = N blocks. By MODE (owner mode
// standard 2026-10-26): precise is always 0 (bit-identical, golden unchanged) and ignores WHIRL_ATTN_LSPLIT (one
// Plan::ignored note); balance / fast default to auto, WHIRL_ATTN_LSPLIT = "auto" or a whole decimal 0..4096 (parseLsplit)
// overrides it (another split partition = another f32 combine order: near-lossless, not bitwise). Not in the S0b-2 dump.
// v0252-c3port (feat026-moedec, gfx1201 precise decode): moe_fuse (WHIRL_MOE_FUSE: ops::chooseMoeFuse, the fused
// routed + shared gate/up + SwiGLU launch) and gemvh_f32 (WHIRL_GEMVH_F32: ops::gemvhF32, gemvh on the f32 input):
// bitwise switches, the loader's envFlag rule ("0" off, any other value on), class B (no +overrides label, never lossy);
// not in the S0b-2 dump (the launch log pins the kernels). v0252-c3bdef: moe_fuse defaults on for MoE models on the
// gfx1201 code object (R9700 A/B q7 9507 KEEP), off on dense models and on gfx1151; gemvh_f32 default off everywhere.
// v0252-8sdec (PLAN V1-142): gemvh_grp (WHIRL_GEMVH_GRP: ops::chooseGemvhGroup, the same-input precise gemvh matrices of
// one matmulGroup in one gemvhg launch): bitwise switch, envFlag rule, class B; default = Target::gemvh_grp_profile on a
// dense model (gfx1151), off on MoE models and on gfx1201 (no gemvhg there). Only precise decode / verify rows can take it.
// v0252-f5 (moeskip, feat027): moe_skip_thr = the threshold (Item moeskip on in fast with int8 decode activations, i.e. not
// prec_dec; 0 = off everywhere else), moe_skip_min = the top slots always kept. ops::chooseMoe takes the skip entry points
// of a MoE block only when every kernel of that block's path has one (else the block runs moe_topk and no slot id is -1).
// Not in the S0b-2 dump (the launch log pins the kernels).
#define WHIRL_NUMERICS_FLAGS(X)                                  \
    X(B, use_graph, true, "use_graph")                           \
    X(B, no_fuse, false, "no_fuse")                              \
    X(U, dbg_flags, 0, "dbg_flags")                              \
    X(B, naive_attn, false, "naive_attn")                        \
    X(B, attn_wide, true, "attn_wide")                           \
    X(B, attn_dq4, true, "attn_dq4")                             \
    X(B, dq4_dyn, true, "dq4_dyn")                               \
    X(B, attn_ws4, true, "attn_ws4")                             \
    X(B, wide_verify, true, "wide_verify")                       \
    X(B, moe_wide, false, "moe_wide")                            \
    X(U, head_chunk, 248320, "head_chunk")                       \
    X(B, float_gemv, false, "float_gemv")                        \
    X(B, prec_dec, false, "prec_dec")                            \
    X(U, gemv_max, 16, "gemv_max")                               \
    X(B, fp8_prefill, true, "fp8_prefill")                       \
    X(U, fp8_mask, 7, "fp8_mask")                                \
    X(B, relax_on, false, "relax.on")                            \
    X(U, relax_k, 4, "relax.k")                                  \
    X(F, relax_alpha, 0.1f, "relax.alpha")                       \
    X(F, relax_eps, 0.09f, "relax.eps")                          \
    X(F, relax_delta, 0.3f, "relax.delta")                       \
    X(B, gdn_chunked, true, "gdn_chunked")                       \
    X(B, gdn_wmma, false, "gdn_wmma")                            \
    X(B, gdn_strix, false, "gdn_strix")                          \
    X(U, gdn_strix_min, 256, "gdn_strix_min")                    \
    X(B, act_fuse, true, "act_fuse")                             \
    X(B, attn_kx_on, true, "attn_kx_on")                         \
    X(B, gdn_ba_on, true, "gdn_ba_on")                           \
    X(B, gdn_in2_on, true, "gdn_in2_on")                         \
    X(B, attn_dqf_on, true, "attn_dqf_on")                       \
    X(U, attn_seg, 0, "attn_seg")                                \
    X(B, attn_kg_on, true, "attn_kg_on")                         \
    X(U, attn_kg_var, 0, "")                                     \
    X(U, attn_ws4r, 255, "")                                         X(U, attn_lsplit, 0, "")                                     \
    X(B, ffn_h16, false, "ffn_h16")                              \
    X(B, h16_dq, false, "h16_dq")                                \
    X(B, g8t, false, "g8t")                                      \
    X(B, gemmh_on, true, "gemmh_on")                             \
    X(B, gemmhq_on, false, "gemmhq_on")                          \
    X(U, draft_window, 16384, "draft_window")                    \
    X(U, draft_window_min, 65536, "draft_window_min")            \
    X(U, moe_bn_force, 0, "moe_bn_force")                        \
    X(B, moe_fp8, true, "moe_fp8")                               \
    X(B, moe_mxw, true, "moe_mxw")                               \
    X(B, moe_rbf, true, "moe_rbf")                               \
    X(U, moep_gu, 0, "")                                         \
    X(U, moep_dn, 0, "")                                         \
    X(U, moep_comb, 0, "")                                       \
    X(B, moe_rfuse, false, "")                                   \
    X(B, moe_fuse, false, "")                                    \
    X(B, gemvh_f32, false, "")                                   \
    X(B, gemvh_grp, false, "")                                   \
    X(B, gv_group, true, "gv_group")                             \
    X(U, gv_nmax, 0, "gv_nmax")                                  \
    X(B, gdn_v0, false, "")                                      \
    X(F, moe_skip_thr, 0.f, "")                                  \
    X(U, moe_skip_min, 1, "")                                    \
    X(B, attn_sx, false, "")                                     \
    X(B, attn_i4qk, false, "")                                   \
    X(B, attn_i4pf, false, "")                                       X(B, attn_pfx, false, "")                                    \
    X(B, attn_sxn, false, "")                                    \
    X(U, moep_guw, 0, "")                                            X(B, moep_dhs, false, "")                                        X(U, moep_dna, 0, "")                                            X(B, moep_fq, false, "")                                         X(B, dq4_order, false, "")                                       X(U, dq4_min_keys, 0, "")                                    \
    X(U, dq4_splits, 0, "")                                          X(U, w4a4_sim, 0, "")         \
    X(B, hc_xnh, false, "")                                      \
    X(U, hc_dnr, 0, "")                                          \
    X(B, qsa_pfdev, false, "")                                   \
    X(U, gemmh16, 0, "")                                     \
    X(B, ple_gatep, false, "")                                   \
    X(B, ple_gates, false, "")                                   \
    X(U, gdn_scsplit, 0, "")                                  \
    X(U, hc_upocc8s, 0, "")

// v0252-w4a4k2 (PLAN V1-144 K2): Flags::w4a4_sim bits (WHIRL_W4A4_SIM): w = the weights re-quantized per 32 to the int4 grid
// (MatmulKernels::w4s_dq), a = the activations round-tripped per 32 through int4 with step amax / 7, am = the same with the
// MSE-best step (w4s_quant_x16 mse 1). kernels/shared/gemm_w4a4_sim.h has the math.
// v0252-qwen4-8sgdnsc round 2: Flags::gdn_scsplit values of the spill-trimmed unsplit scans (WHIRL_GDN_SCSPLIT=r / rv);
// 1 / 2 / 4 / 8 = the column-split scans gdn_sx_scan_c<N> (round 1, dropped), 0 = gdn_sx_scan
inline constexpr std::uint32_t gdn_scsplit_r = 16, gdn_scsplit_rv = 17;
inline constexpr std::uint32_t w4a4_sim_w = 1, w4a4_sim_a = 2, w4a4_sim_am = 4;
// round 2 (2026-11-26): the weight grid of the w half in bits 8..10 (w4a4_sim >> w4a4_sim_grid_shift & 7): 0 = w (the 6/7 grid),
// 1 = w1 (step one e2m1 unit, halves up), 2 = w1e (halves to even), 3 = w1d (halves dithered by K parity), 4 = wb (per block
// the better of w and w1); kernels/shared/gemm_w4a4_sim.h, MatmulKernels::w4s_dq[grid]
inline constexpr std::uint32_t w4a4_sim_grid_shift = 8;
// round 3 (2026-11-27): least-squares gain of the w half: g = one gain per weight tensor (bit 11), r = one per output row
// (bit 12); written right after the weight token (wg, w1dr, wbra, ...); at most one; never without a weight token
inline constexpr std::uint32_t w4a4_sim_g = 0x800, w4a4_sim_r = 0x1000;
// value = [weight token][activation token] or "1" (= "wa"); weight token w | w1 | w1e | w1d | wb (with w set and the grid
// above), activation token a | am; e.g. "w1", "w1ea", "wbam", "a", "am"; "0" / "" -> 0 (off); anything else -> nullopt (invalid)
std::optional<std::uint32_t> parseW4a4Sim(std::string_view s);
// v0252-w4a4p (PLAN V1-144 round 1): bit w4a4_iu4 of Flags::w4a4_sim = run the PRODUCT W4A4 iu4 GEMM (kernels/gfx1151/gemm_w4a4q.hip,
// math kernels/shared/gemm_w4a4_prod.h) wherever ops::w4a4Takes accepts the matrix; every other matrix of the arm keeps the
// sim path of the same value. Set only by WHIRL_W4A4=1, always together with its reference arm wga (w4a4_sim_wga).
inline constexpr std::uint32_t w4a4_iu4 = 0x10000;
// round 2 (v0252-w4a4p r2): variants of the product GEMM, each with its own WHIRL_W4A4 value (screen arms on one exe):
// w4a4_iu4_lut = the LUT form (MatmulKernels::w4q_qxm / w4q_gemm_m read the MXFP4 matrix in the loop: no converted weight
// copy; ops::w4a4LutTakes), w4a4_iu4_xreuse = the packed activations of the LUT form reused inside one matmulGroup. Both
// keep round 1's codes, scales and fold order: the outputs are bitwise WHIRL_W4A4=1's (kt rows, unit test_w4q_m_fold).
inline constexpr std::uint32_t w4a4_iu4_lut = 0x20000, w4a4_iu4_xreuse = 0x40000;
// round 2b: w4a4_iu4_wide = the LUT GEMM on the 256-token tile (MatmulKernels::w4q_gemm_m2: 512 threads; each remapped weight
// stage serves twice the tokens); the same bits as w4q_gemm_m (kt rows)
inline constexpr std::uint32_t w4a4_iu4_wide = 0x80000;
// round 3 (v0252-w4a4r3): w4a4_iu4_occ8 = the LUT GEMM with its per-32-block loop kept rolled (MatmulKernels::w4q_gemm_m8:
// 191 VGPRs -> 8 waves per SIMD, 4 blocks per WGP instead of 3); the same fold order, so the same bits as w4q_gemm_m (kt rows)
inline constexpr std::uint32_t w4a4_iu4_occ8 = 0x100000;
// v0252-w4a4lut: w4a4_iu4_rpipe = the LUT GEMM with the MXFP4 -> int4 level remap in the compute phase instead of the
// barrier-serialized store phase (MatmulKernels::w4q_gemm_mp); the same LDS bytes and fold order, so the same bits as
// w4q_gemm_m (kt rows)
inline constexpr std::uint32_t w4a4_iu4_rpipe = 0x200000;
inline constexpr std::uint32_t w4a4_sim_wga = w4a4_sim_w | w4a4_sim_g | w4a4_sim_a;  // grid w (0), tensor gain, absmax activations
// WHIRL_W4A4 values: "1" -> w4a4_sim_wga | w4a4_iu4; "2" -> + w4a4_iu4_lut; "3" -> + w4a4_iu4_lut | w4a4_iu4_xreuse (round 2); "4" -> "3" + w4a4_iu4_wide (round 2b);
// "5" -> "3" + w4a4_iu4_occ8 (round 3); "6" -> "3" + w4a4_iu4_rpipe (v0252-w4a4lut);
// "0" / "" -> 0 (off); anything else -> nullopt (invalid)
std::optional<std::uint32_t> parseW4a4(std::string_view s);

// v0252-w4a4vram (PLAN V1-144): the copy form or the LUT form of the fast dense MXFP4 W4A4 iu4 DEFAULT (WHIRL_W4A4 unset; an
// explicit value is never overridden). Bytes of one matrix's converted copy (Context::w4qMatOf: int4 codes nrows x ncols / 2 +
// one f32 scale per 32 weights; 55705600 for 5120 x 17408):
constexpr std::uint64_t w4a4CopyBytesOf(std::uint64_t nrows, std::uint64_t ncols) { return nrows * ncols / 2 + nrows * (ncols / 32) * 4; }
// Margin kept free besides the copy: 1 GiB (the fit margin of qwen35::dqCopyFits and llama.cpp common_fit_params) + 1 GiB for
// what the carve-out estimate leaves out (the prefill attention f16 KV copy, <= 0.5 GiB at 262144 keys on Swift; the copy form's
// own overhead beyond these bytes, measured 0.05 GiB: 14.21 GiB over the LUT form for 14.16 GiB of copies, w4a4p-pp2).
inline constexpr std::uint64_t w4a4_copy_margin = 2ull << 30;
struct W4a4CopyPick {
    bool copy = false;         // take the copy form
    bool known = false;        // the room was known
    std::uint64_t need = 0;    // copy bytes + margin
    std::uint64_t room = 0;    // the room given (0 when unknown)
    std::uint64_t margin = 0;  // w4a4_copy_margin
};
// The one rule: copy iff the room is known, there are copy bytes and room >= copy bytes + w4a4_copy_margin.
W4a4CopyPick w4a4CopyPick(std::uint64_t copy_bytes, std::optional<std::uint64_t> room);
// The load-log line of a pick ("w4a4 iu4 form: ..." with needed / free / margin in GiB); copy_digit / lut_digit = the
// WHIRL_W4A4 values of the two forms (the row's w4a4_dense_fast_copy / w4a4_dense_fast).
std::string w4a4CopyPickLine(const W4a4CopyPick& p, std::uint32_t copy_digit, std::uint32_t lut_digit);

struct Flags {
#define WHIRL_NF_B bool
#define WHIRL_NF_U std::uint32_t
#define WHIRL_NF_F float
#define WHIRL_NF_FIELD(k, n, d, key) WHIRL_NF_##k n = d;
    WHIRL_NUMERICS_FLAGS(WHIRL_NF_FIELD)
#undef WHIRL_NF_FIELD
#undef WHIRL_NF_B
#undef WHIRL_NF_U
#undef WHIRL_NF_F
    bool operator==(const Flags&) const = default;
};

enum class FlagKind : std::uint8_t { b, u, f };
struct FlagInfo {
    const char* name;
    const char* dump_key;  // "" = not in WHIRL_DUMP_EXEC
    FlagKind kind;
    bool Flags::* b;
    std::uint32_t Flags::* u;
    float Flags::* f;
};
// every Flags field once, in declaration order (generated from WHIRL_NUMERICS_FLAGS)
const std::vector<FlagInfo>& flagTable();
// the field's value as bitsKey / the dump print it: bool 0/1, u32 decimal, float {:.9g} (exec_dump.cpp:53)
std::string flagValue(const Flags& fl, const FlagInfo& fi);

struct Plan {
    Mode mode = Mode::precise;
    std::string source = "default";  // where the mode came from: default (balance), command line, WHIRL_MODE
    std::array<ItemState, n_items> items{};
    std::vector<std::string> overrides;  // per-item environment variables that changed the mode's choice
    // bug-fastonly: WHIRL_* values for fast-only items this mode refused (applyFastOnlyOverride: the plan is untouched);
    // the loader writes each to the load log. Descriptions only: not in logLine, bitsKey or the exec dump.
    std::vector<std::string> ignored;
    bool lossy_override = false;         // an override made precise lossy
    // decode / verify / small-batch matmul activations: int8 (q8_1 class; balance, fast) or f16
    // into the f16 GEMM with f32 accumulation (precise). Set by the loader (setQ8dec).
    bool q8dec = true;
    bool q8dec_default = true;  // the mode's choice (q8decDefault) before WHIRL_Q8DEC
    // arch025-N2a: the Model's execution flags this plan decides; arch025-N2b: the Model reads them (Model::nf())
    Flags flags;
    bool on(Item it) const { return items[static_cast<std::size_t>(it)].enabled; }
    // Everything here that decides the bits of the output, as "key=value;" in a fixed order: the mode, every item's
    // enabled state, q8dec and every Flags field (flagTable order). Descriptions (notes, overrides, source) are not in
    // it. Not used by the tier fingerprint yet (freeze, plan O6).
    std::string bitsKey() const;
    // v0252-f2: the MTP draft count the fast MoE relaxacc arm asks for (0 = the device default). Spec policy, like
    // WHIRL_MTP_DRAFTS: not a Flags field, not in bitsKey (the KV bits of committed tokens do not depend on it).
    std::uint32_t relax_drafts = 0;
};

// v0252-f2: the default MTP draft count of a run: the arm's (Plan::relax_drafts) while relaxacc is on, else `def`
// (spec::mtpDefaults). The user's WHIRL_MTP_DRAFTS / --mtp-drafts still win over this (the callers apply them after).
inline std::uint32_t mtpDraftsDefault(std::uint32_t def, const Plan& p) {
    return p.flags.relax_on && p.relax_drafts > 0 ? p.relax_drafts : def;
}

// Capability table: requested items -> enabled / skipped with the reason. arch025-N2a: also every execution flag
// (Plan::flags), from the Request's per-variable overrides (r.env, and r.runtime for r.front), with the rules of
// loader.cpp:548-553 / :743, tune.cpp:850-982, cli main.cpp:1030-1048 / :1340 and server_main.cpp:1040-1120. With no
// overrides set the items, notes and q8dec are exactly what plan() gave before N2a (loadOrTune applies its own
// overrides afterwards until N2b). Throws std::invalid_argument / std::out_of_range where loadOrTune threw
// (WHIRL_RELAX_K / _ALPHA / _EPS / _DELTA that std::stoul / std::stof reject, with relaxacc on).
Plan plan(const Request& r, const Target& t);
// v0252-c1acc: attn_kg_var "auto" (= ops::kAttnKgVarAuto; numerics is in the core library and does not include ops)
inline constexpr std::uint32_t kAttnKgVarAuto = 255;
// v0252-c1acc: WHIRL_ATTN_KGVAR -> "auto" = kAttnKgVarAuto, a whole decimal 0 / 1 / 3 = that var; anything else
// (2, 4, "", "x", "3x", "-1") = std::nullopt (invalid: the default stays and plan() notes it in Plan::ignored)
std::optional<std::uint32_t> parseKgVar(std::string_view s);
// v0252-ws4r97b (PLAN V1-87 phase 2): attn_ws4r "auto" (= ops::kAttnWs4rAuto): device::Profile::attn_ws4r_q8 / _f16 decide
inline constexpr std::uint32_t kAttnWs4rAuto = 255;
// v0252-ws4r97b: WHIRL_ATTN_WS4R -> "auto" = kAttnWs4rAuto, a whole decimal 0 / 1 / 2 = off / plain / b; anything else
// (3, 255, "", "x", "2b", "-1") = std::nullopt (invalid: auto stays and plan() notes it in Plan::ignored)
std::optional<std::uint32_t> parseWs4r(std::string_view s);
// v0252-l2split (PLAN V1-88): attn_lsplit "auto" (= ops::kAttnLsplitAuto): device::Profile::attn_lsplit_blocks decides
inline constexpr std::uint32_t kAttnLsplitAuto = 0xFFFFFFFFu;
// v0252-l2split: WHIRL_ATTN_LSPLIT -> "auto" = kAttnLsplitAuto, a whole decimal 0..4096 = that block target (0 = today's split
// count); anything else ("", "x", "64b", "-1", "4097") = std::nullopt (invalid: the mode's default stays, Plan::ignored notes it)
std::optional<std::uint32_t> parseLsplit(std::string_view s);
// v0252-8sq4 (F8 split): WHIRL_DQ4_MINKEYS -> a whole decimal 1 .. 1048576 = that keys-per-split target; "0", "" and
// anything else ("x", "1k", "-1", "1048577") = 0 (today's attn_dq4 split rule)
std::uint32_t parseDq4MinKeys(std::string_view s);
// v0252-8sq5 (PLAN V1-109): flag dq4_splits "auto" (= ops::kDq4SplitsAuto): the device profile's dq4_split_table decides
// (a row that is off: today's rule). The fast default; precise / balance 0 (no q4 KV path there)
inline constexpr std::uint32_t kDq4SplitsAuto = 65535;
// v0252-8sq5: WHIRL_DQ4_SPLITS -> "auto" = kDq4SplitsAuto, "0" or "" = 0 (today's rule ops::dq4Splits), a whole decimal
// 1..256 = that split count; anything else ("x", "257", "-1", " 8", "AUTO") = std::nullopt (fast keeps auto, Plan::ignored
// notes it)
std::optional<std::uint32_t> parseDq4Splits(std::string_view s);
// v0252-qwen4-hcdnrdef (PLAN V1-169): flag hc_dnr = the HC down(/inject) GEMM of a balance / fast prefill mixer as split-K
// partials + hc_lo_ps (Context::hcDnr, forward/hc.cpp). Code: bits 0..7 = S, the K slices (2 / 4 / 8 / 16; 0 = off),
// hc_dnr_m64 = hc_dnr64_q8_0 (64 rows per block), hc_dnr_f16 = dequant_f16 into w16 + hc_dnr_f16 (else hc_dnr_q8_0).
inline constexpr std::uint32_t hc_dnr_m64 = 0x100, hc_dnr_f16 = 0x200;
// WHIRL_HC_DNR / device::Profile::hc_dnr_* -> "0" or "" = 0 (off), "2" / "4" / "8" / "16" with an optional trailing "m" or
// "f" = that code (e.g. "2f" = 2 | hc_dnr_f16); anything else ("3", "2x", "f", "32") = std::nullopt (invalid)
std::optional<std::uint32_t> parseHcDnr(std::string_view s);
// v0252-8sq4 (fallback): does fast mode on a MoE model take q8h KV at this load (KvCaps::fast_q8h_moe)? row =
// device::Profile::fast_kv_q8h_moe_ctx (0 off, N = from N tokens of per-request context), env = WHIRL_FAST_KVQ8H (unset = the
// row; a whole decimal: 0 off, N the same meaning; anything else = the row), ctx = the load's per-request context (0 =
// unknown: true for any threshold > 0, the larger format - a pre-load estimate never undersizes the pool)
bool fastKvQ8hMoe(std::uint32_t row, const std::optional<std::string>& env, std::uint32_t ctx);
// v0252-qwen4-fastmx (PLAN V1-169): does this load requantize Q8_0 routed-expert tensors to MXFP4 (WeightLoader::setExpertMx)?
// Fast mode only, on unless WHIRL_FAST_EXPMX is "0" (any other value or unset = on); precise / balance never (their weights
// and plans stay exactly as in the file).
bool fastExpertMx(Mode mode, const std::optional<std::string>& env);
// v0252-qwen4-fastdmx (PLAN V1-174): does this load requantize the dense Q8_0 matrices (attention / DeltaNet projections,
// shared expert, hyper-connection mixers, PLE, MTP eh_proj; WeightLoader::setDenseMx, qwen4exp only) to MXFP4? Fast mode only:
// WHIRL_FASTDMX "1" on, "0" off, unset / any other value = the card's default (device::Profile::fast_dmx); precise / balance
// never (their weights and plans stay exactly as in the file).
bool fastDenseMx(Mode mode, const std::optional<std::string>& env, bool card_default);
// arch025-N2b-r2: the five flags every load decides (Model::load, before loadOrTune; before N2b loader.cpp:537-540 and
// :730): fp8_prefill = the item fp8; moe_fp8 = WHIRL_MOE_FP8 (r.env) else the item moefp8; moe_mxw / moe_wide / moe_rbf =
// WHIRL_MOE_MXW / _WIDE / _RBF else true / false / true. WHIRL_FP8 is not applied here (plan() applies it in loadOrTune, as
// before N2b). plan() starts from these rules (loadFlags), so a command without loadOrTune (selftest, dflash-check) and
// one with it see the same load-time values. r: a per-model-type request (forModel), as Model::num_req.
void loaderFlags(const Request& r, Flags& F);
// arch025-N2b: the front end's after-load knobs (the CLI's applyRuntimeEnv, the server's knob block) on a plan made with
// Front::none: the same rules plan() applies for r.front / r.runtime (plan(r) with a front == plan(r without) then this).
// k_gdn_v0 = Target::k_gdn_v0. Front::none: no change.
void applyFront(Plan& p, Front f, const RuntimeValues& v, bool k_gdn_v0);
// v0252-kgcrash (PLAN V1-127): AMD_SERIALIZE_KERNEL (the HIP runtime's switch; its leading number, base 0 as strtoul, an
// unparsable value = 0) with bit 2 set (2 = wait for completion after each enqueue, 3 = both) makes the runtime corrupt the
// host heap inside hipGraphLaunch of a graph with ~128+ kernel nodes (amdhip64_7.dll 10.0.3683.0; a WHIRL-free repro,
// progress/v0252-graphfix.HANDOFF.md section 2). For the CLI's decode graph: when v.no_graph is unset (an explicit
// WHIRL_NO_GRAPH, 0 or 1, wins as before), sets v.no_graph = "1" (the WHIRL_NO_GRAPH path) and returns the one line the
// front end prints; otherwise returns nullopt and leaves v alone. The graph replays the same launches: output unchanged.
std::optional<std::string> serializeKernelNoGraph(const Raw& amd_serialize_kernel, RuntimeValues& v);
// Per-item override from the environment: `forced` = the effective value after the variable.
// Records "WHIRL_X=v: item on (lossy, user-requested)" or "... item off" when it differs.
void applyOverride(Plan& p, Item it, const char* var, const std::string& value, bool forced, bool applicable);
// The WHIRL_ switch of a fast-only item (moeshx): applyOverride in fast; in precise / balance the switch is ignored
// (the plan is unchanged) and the returned note says so for the load log ("" when applied or when it asks for off).
std::string applyFastOnlyOverride(Plan& p, Item it, const char* var, const std::string& value, bool forced, bool applicable);
// bug-fastonly (audit F-A / F-B): WHIRL_RELAX and WHIRL_KV=q4 use it too (loadOverrides keeps the notes in
// Plan::ignored, the loader logs them); fastOnlyIgnoredNote = the same note for chooseKv's forced 4-bit format.
// By the mode standard (owner 2026-10-26) precise and balance never take a fast-only item, not even from the environment.
std::string fastOnlyIgnoredNote(Mode m, Item it, const char* var, const std::string& value);

// The decode activation form actually used: q8 = int8 (default: q8dec_default). env = the
// WHIRL_Q8DEC value ("" = unset); a value that changes the mode's default is recorded as an
// override (int8 in precise: lossy, user-requested).
void setQ8dec(Plan& p, bool q8, const std::string& env);

// An item the run cannot use after all (e.g. relaxacc with --draft dflash): skipped with `why`.
void skipItem(Plan& p, Item it, const std::string& why);

// WHIRL_* A/B switches that change which kernels run (WHIRL_FD_SPLITS, WHIRL_GEMV_MAX, ...):
// each one set is recorded as an override ("+overrides" label), so the log and /props show that
// the run's bits are not the mode's tested paths. get(name) reads WHIRL_<name>.
extern const char* const k_numerics_switches[];
void noteSwitches(Plan& p, const std::function<std::optional<std::string>(const char*)>& get);

// "numerics: balance - enabled: fp8 (...), ...; skipped: gdnwmma (...); always: q8dec (...)"
std::string logLine(const Plan& p);
// JSON object for GET /props ("numerics"); kv = the KV format name
std::string propsJson(const Plan& p, std::string_view kv);
// the mode label: "precise", "precise+overrides", "balance", "fast (runs as balance)"
std::string modeLabel(const Plan& p);

// ---- KV format (BAL-Q8): one fixed format per mode x model type, CLI and server alike

// (the format is whirl::KvFormat, whirl/kv_format.h; names kvFormatName / kvFormatFromName, arch025-N3)
// KV kernels in the code object (f16 and q8 are always there)
struct KvCaps {
    bool q8h = false;
    bool q8v = false;
    bool q4 = false;
    // RC6: this GPU's fast mode takes q8h instead of q4 KV on dense models (gfx1151: the q8h decode
    // attention is faster than q4's at 32k-128k and the error 4-10x smaller, FAST-8S; the R9700 keeps q4)
    bool fast_q8h = false;
    // v0252-ornkv2 (PLAN V1-113): this GPU takes int8 KV (kvq8) on MoE models too (gfx1151: Ornith balance server
    // decode q8h vs f16 +7.9 % at 32k, +15.5 % at 64k, 2k and prefill inside the band; the R9700 keeps f16 KV on
    // MoE models: its screen was a DROP, decode 128k -3.60 %). Not in the "D kv:" dump line (its format is pinned).
    bool moe_q8 = false;
    // v0252-8sq4 (fallback, PLAN V1-140): where fast_q8h holds, MoE models too take q8h in fast (balance's KV format and
    // decode / verify path) - decided per load by numerics::fastKvQ8hMoe (device::Profile::fast_kv_q8h_moe_ctx,
    // WHIRL_FAST_KVQ8H); opt-in (false). Not in the "D kv:" dump line either (the "kv pool:" log line shows the format)
    bool fast_q8h_moe = false;
};
// The KV caps the pre-load VRAM estimates assume, before any code object is loaded (Model::load's UMA check,
// the server's dGPU and UMA estimates; arch025-N3: were the literals {true, true, true(, true)} at each site):
// every KV kernel (both shipped code objects have q8h / q8v / q4 since FAST-1c / FC-1c) and fast_q8h / moe_q8 on an
// integrated GPU (the Radeon 8060S, device::Profile::numerics_8060s). whirl-tests testKvEstimateCaps checks the
// choice made with these equals the choice Model::load makes with each GPU's real caps.
// v0252-8sq4: fast_q8h_moe = the site's numerics::fastKvQ8hMoe (with ctx 0 when the site does not know it: the larger format)
constexpr KvCaps kvCapsEstimate(bool integrated, bool fast_q8h_moe = false) {
    return KvCaps{true, true, true, integrated, integrated, integrated && fast_q8h_moe};
}
struct KvChoice {
    KvFormat kv = KvFormat::f16;
    bool debug = false;  // WHIRL_KV chose it (debug override: no fit check, sizing as before)
    std::string why;     // "balance, dense model: q8h"
};
// The three pre-load KV estimates (arch025-N3-r1, review C1: each site wrote out caps -> chooseKv -> "D kv:" line
// itself). The site decides both its "D kv:" name and which GPU kind it sizes for: the server's dGPU branch runs on
// a discrete GPU, Model::load's UMA check and the server's UMA branch on an integrated one (the Radeon 8060S).
enum class KvEstSite : std::uint8_t { loader_uma, server_dgpu, server_uma };
constexpr std::string_view kvEstSiteName(KvEstSite s) {
    switch (s) {
        case KvEstSite::loader_uma: return "loader.uma_est";
        case KvEstSite::server_dgpu: return "server.est_dgpu";
        case KvEstSite::server_uma: return "server.est_uma";
    }
    return "?";
}
constexpr bool kvEstSiteIntegrated(KvEstSite s) { return s != KvEstSite::server_dgpu; }
// The server estimates' WHIRL_KV reading (both branches): unset, "auto" and a name kvFormatFromName does not know
// are no request; Model::load refuses the unknown name afterwards (kvRequestFromEnv), as before arch025-N3.
// Model::load's own UMA estimate reads the request strictly (loader.cpp kvRequestOf), the same as its load.
std::optional<KvFormat> kvEstimateRequest(const std::optional<std::string>& kv_env);
// The KV format a pre-load estimate sizes for: chooseKv(r, moe, kvCapsEstimate(kvEstSiteIntegrated(site)), req),
// with one "D kv: site=<kvEstSiteName(site)>" line under WHIRL_DUMP_KV (dump::kv). whirl-tests testKvEstimateCaps
// checks it per site against the load's choice with that site's GPU caps.
KvFormat kvEstimate(KvEstSite site, const Request& r, bool moe, std::optional<KvFormat> req, bool fast_q8h_moe = false);
// The request's KV format: WHIRL_KV (forced) wins, except a 4-bit format (q4, fast-only) outside fast (bug-fastonly):
// that is ignored (the mode's own choice below, debug = false) and the why starts with fastOnlyIgnoredNote; else kvq4 -> q4 (where the kernels exist,
// else f16: R9700 has no q4 KV kernels yet, and int8 is no stand-in), dense and MoE, except a dense
// model where caps.fast_q8h (gfx1151) -> q8h; else kvq8 on
// a dense model, or on a MoE model where caps.moe_q8 (gfx1151, v0252-ornkv2) -> q8h (q8 where the code object has
// no q8h kernels); else f16 (precise, MoE in balance on the R9700). Independent of free memory and card size.
KvChoice chooseKv(const Request& r, bool moe, const KvCaps& caps, std::optional<KvFormat> forced);

// Wording of the "does not fit" messages for the chosen format
struct KvFitLabel {
    std::string mode = "precise";
    std::string fmt = "f16";
    std::string alt = "--balance allows int8 KV";  // a lower-precision alternative the user may choose ("" = none)
};
// moe_q8: MoE models take int8 KV in balance on this card (KvCaps::moe_q8, the gfx1151 row; v0252-b5 round 3 (f))
KvFitLabel kvFitLabel(const Request& r, bool moe, KvFormat kv, bool moe_q8 = false);

// ---- KV fit (every mode: the chosen format only, never a lower-precision one)

// CLI / bench: f16 KV for `ctx` tokens next to `later` bytes in `free` bytes.
// Fits -> ctx unchanged. Else when ctx was not given explicitly: the largest page-aligned context
// that fits, if >= min_ctx (shrunk = true); else refuse (with the message).
struct CtxFit {
    std::uint32_t ctx = 0;
    bool shrunk = false;
    bool refuse = false;
    std::string msg;
};
CtxFit cliCtxFit(std::uint32_t ctx, bool ctx_explicit, std::uint32_t min_ctx, std::uint64_t free, std::uint64_t later,
                 std::uint64_t per_token, std::uint32_t page, const KvFitLabel& lb = {});

// Server: f16 pool from the usable VRAM. pool_req = --ctx (explicit) or the UMA default pool;
// slot_ctx = per-request context; *_explicit = given on the command line.
struct PoolFit {
    std::uint32_t pool = 0;
    std::uint32_t slot_ctx = 0;
    bool shrunk_pool = false;
    bool shrunk_ctx = false;
    bool refuse = false;
    std::string msg;  // warning (shrunk) or error (refuse)
};
PoolFit serverPoolFit(std::uint64_t avail, std::uint64_t per_token, std::optional<std::uint32_t> pool_req, bool pool_explicit,
                      std::uint32_t slot_ctx, bool slot_explicit, std::uint32_t page, std::uint32_t pool_cap, const KvFitLabel& lb = {});

}  // namespace whirl::numerics
