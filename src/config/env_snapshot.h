// EnvSnapshot (arch025 R-4 / N1): the model layer's WHIRL_* environment, read once into an immutable value.
// SPDX-License-Identifier: Apache-2.0
//
// One field per variable, holding the raw value exactly as the process environment had it (plan C6: nothing is parsed
// here; std::nullopt = not set, "" = set to the empty string). Each reader keeps its own parse at its use site, so the
// semantics of every variable are the same as when the site called envGet. capture() is the only reader of the process
// environment for these names (and envGet / envFlag, defined in env_snapshot.cpp, the one for everyone else).
// Prior art: progress\arch025-N1.PRIOR_ART.md (llama.cpp common_params, hipfire ProcessConfig).
#pragma once

#include <array>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace whirl::config {

class EnvSnapshot {
public:
    using Value = std::optional<std::string>;

    // src/model/tune.cpp (loadOrTune; checkGemvBitwise: gemv_bitwise_float)
    Value fp8, fp8_mask, g8t, gdn_wmma, act_fuse, gemmh, gemmhq, attn_kx, attn_kg, attn_dqf, attn_seg, gdn_ba, gdn_in2, q4_relaxed,
        ffn_h16, gdn_strix, gdn_strix_min, moe_fp8, kv, q8dec, relax, relax_k, relax_alpha, relax_eps, relax_delta, spec_sample,
        gemv_bitwise_float;
    // numerics::noteSwitches (k_numerics_switches, src/common/numerics.cpp), read by loadOrTune through get()
    Value fd_splits, gemv_max, gv_nmax, gv_group, no_fuse, float_gemv, gdn_seq, naive_attn, dbg, attn_wide, attn_dq4, attn_ws4, moe_bn;
    // src/model/loader.cpp (kv, fd_splits above), src/model/config.cpp, src/model/device.cpp, src/model/dflash.cpp
    Value code_object, moe_mxw, moe_wide, moe_rbf, moep_gu, moep_dn, moep_comb, moe_rfuse, moe_fuse, gemvh_f32, gemvh_grp, gemv_r, gemv_w, gemv_wh, gpu_share, gpu_wait, device, dflash_prof;
    // src/model/qwen35/forward/dispatch.cpp (arch025-F7, through forwardEnv below): gemvLaunch, gemmFlags
    Value head_gemvx, prec_gemvh, prec_gs;
    // src/model/loader.cpp (v0251-a3port, through qwen35::fdqEnv at Model::load): the gemmfq slot / row threshold
    Value fdq8s, fdq8s_min;
    // src/model/config.cpp applyGemvEnv / applyGemvKEnv (v0251-a6port, feat026-ggemv): the gfx1151 gemvk table override
    Value gemv_k;
    // numerics::loadFlags through numericsRequest (v0252-c1port, feat026-attnkg97): the gfx1201 f16 attn_kg variant
    Value attn_kgvar;
    // numerics::loadFlags through numericsRequest (v0252-ws4r97b, PLAN V1-87 phase 2): the gfx1201 attn_ws4r variant
    Value attn_ws4r;
    // numerics::loadFlags through numericsRequest (v0252-l2split, PLAN V1-88): the gfx1201 decode split count by machine fill
    Value attn_lsplit;
    // numerics::loadOverrides through numericsRequest (v0252-f5, feat027 moeskip): fast-only, ignored in precise / balance
    Value moeskip;
    // Model::load (v0252-f1arg3, Context::argmaxMbMode): the gfx1201 multi-block verify argmax twins (WHIRL_ARGMAX_MB)
    Value argmax_mb;
    // numerics::loadFlags (v0252-strixc2): WHIRL_ATTN_SX=0 turns the gfx1151 balance attn_sx prefill attention off
    Value attn_sx;
    // numerics::loadFlags (v0252-8sfp): WHIRL_ATTN_I4QK=0 turns the gfx1151 fast int4 Q.K^T prefill attention off
    Value attn_i4qk;
    // numerics::loadFlags (v0252-w4a4k2): WHIRL_W4A4_SIM, the fast gfx1151 W4A4 fake-quant research arm (default off)
    Value w4a4_sim;
    // numerics::loadFlags (v0252-w4a4p): WHIRL_W4A4=1, the fast gfx1151 product W4A4 iu4 GEMM (default off)
    Value w4a4;
    // numerics::loadFlags (v0252-8sattn3): WHIRL_ATTN_I4PF, the int4 Q-in-LDS + prefetch form of that kernel (opt-in)
    Value attn_i4pf;
    // numerics::loadFlags (v0252-attnlat): WHIRL_ATTN_PFX, the one-clause f16 prefill attention attn_pfx_f16r (opt-in, same bits)
    Value attn_pfx;
    // numerics::loadFlags (v0252-attnsx): WHIRL_ATTN_SXN, attn_sxn<NP> for attn_sx<NP> (opt-in, same bits)
    Value attn_sxn;
    // Model::load (v0252-kvlong2, O1): WHIRL_DQ_FULL=0 keeps the q8 / q8h / q4 prefill dequant copy FFN-sized (the plan before O1)
    Value dq_full;
    // Model::load (v0252-pp2k2, through gemmTailEnv below): the f16 GEMM token-tail split (ops::GemmFlags::gemm_tail)
    Value gemm_tail;
    // Model::load (v0252-qwen4-8sdfq8, through ops::denseFq8Mode): the dense Q8_0 fused-dequant GEMM (ops::GemmFlags::fq8_dense)
    Value dense_fq8;
    // numerics::loadFlags (v0252-8smoe, PLAN V1-147): WHIRL_MOEP_GUW, the routing-aware wide moep gate + up variant (or 0 = off)
    Value moep_guw;
    // numerics::loadFlags (v0252-8smoe2, PLAN V1-147): WHIRL_MOEP_DHS (C, coalesced f16 down epilogue), WHIRL_MOEP_DNA (D, the
    // COMB 5 atomic down variant name), WHIRL_MOEP_FQ (E, fused-dequant moep twins); all opt-in
    Value moep_dhs, moep_dna, moep_fq;
    // numerics::loadFlags (v0252-8sq4, F8): WHIRL_DQ4_ORDER, WHIRL_DQ4_MINKEYS; Model::load (fallback): WHIRL_FAST_KVQ8H
    Value dq4_order, dq4_min_keys, fast_kvq8h;
    // numerics::loadFlags (v0252-8sq5): WHIRL_DQ4_SPLITS (the q4 decode split count: profile table / today's rule / forced)
    Value dq4_splits;
    // numerics::loadOverrides (v0252-headq): WHIRL_HEADQ (the fast Q4_K copy of the output head; fast-only, opt-in)
    Value headq;
    // Model::load (v0252-qwen4-sparse, PLAN V1-166): WHIRL_QSA_SPARSE=1, qwen4exp's block-sparse QSA past 2051 tokens (opt-in;
    // lifts q4load::ctxCap; forward/qsa.cpp reads the same variable)
    Value qsa_sparse;
    // tune.cpp numericsTarget (v0252-qwen4-prefill, PLAN V1-175): WHIRL_MOEP_MIXED=0 keeps the 8060S moep prefill plan off on a
    // mixed-expert file (Target::moe_mxfp4_some false: the previous plan)
    Value moep_mixed;
    // Model::hcTuneMats (v0252-qwen4-prefill, PLAN V1-175): WHIRL_HC_TUNE=0 leaves the hyper-connection mixer GEMMs untuned
    // (tune choice 0, the previous plan)
    Value hc_tune;
    // Model::load (v0252-qwen4-pleov, PLAN V1-175): WHIRL_PLE_THREADS=<n>, host threads of a qwen4exp prefill's n-gram row fetch
    // (ngram::parseThreads; unset = 8, =1 the single-thread fetch); same bits
    Value ple_threads;
    // Model::load (v0252-qwen4-fastmx, PLAN V1-169): WHIRL_FAST_EXPMX=0 keeps a fast load's Q8_0 routed experts as Q8_0 (the
    // previous fast plan); unset / other = requantized to MXFP4 at load (numerics::fastExpertMx; precise / balance never)
    Value fast_expmx;
    // Model::load (v0252-qwen4-fastdmx, PLAN V1-174): WHIRL_FASTDMX=1 / =0 turn a fast qwen4exp load's dense Q8_0 -> MXFP4
    // requant on / off; unset / other = the card's default device::Profile::fast_dmx (numerics::fastDenseMx; precise / balance never)
    Value fastdmx;
    // numerics::loadFlags (v0252-qwen4-xnhdef, PLAN V1-169): WHIRL_HC_XNH=1 / =0 force the HC f16-xn prefill norm on / off
    // (balance / fast; unset = the card's per-mode default, device::Profile::hc_xnh_balance / _fast)
    Value hc_xnh;
    // numerics::loadFlags (v0252-qwen4-hcdnrdef, PLAN V1-169): WHIRL_HC_DNR = "0" / "<S>[m|f]" forces the HC down split-K of a
    // prefill mixer off / to that form (balance / fast; unset = the card's per-mode default, device::Profile::hc_dnr_balance / _fast)
    Value hc_dnr;
    // numerics::loadFlags (v0252-qwen4-r97c0, PLAN V1-169): WHIRL_QSA_PFDEV=1 / =0 force the device-written QSA prefill cache
    // rows on / off (balance / fast; unset = the card's per-mode default, device::Profile::qsa_pfdev_balance / _fast)
    Value qsa_pfdev;
    // numerics::loadFlags (v0252-qwen4-r97gemmo): WHIRL_GEMMH16=1 / =0 force the 16-wave gemmh twins on / off (same bits)
    Value gemmh16;
    // numerics::loadFlags (v0252-qwen4-pleg, PLAN V1-169): WHIRL_PLE_GATEP=1 / =0 force the parallel PLE gate kernel of a
    // prefill on / off (balance / fast; unset = the card's per-mode default, device::Profile::ple_gatep_balance / _fast)
    Value ple_gatep;
    // numerics::loadFlags (v0252-qwen4-r97pleg, PLAN V1-169): WHIRL_PLE_GATES=1 / =0 force ple_gate_xs (ple_gate_x's bits,
    // coalesced loads) on / off (every mode; unset = the card's default, device::Profile::ple_gates)
    Value ple_gates;
    // numerics::loadFlags (v0252-qwen4-8sgdnsc, PLAN V1-174): WHIRL_GDN_SCSPLIT=1 / 2 / 4 / 8 split the gfx1151 strix chunked
    // scan over that many value-column groups per head (same bits; unset / 0 = gdn_sx_scan)
    Value gdn_scsplit;
    // numerics::loadFlags (v0252-qwen4-8shcupo, PLAN V1-175): WHIRL_HC_UPOCC8S=1..4 run the gfx1151 HC up GEMM hc_up_gmv_q8_0h as
    // hc_up_gmo<N>_q8_0h (less LDS, more workgroups per WGP; same bits; unset / 0 = hc_up_gmv_q8_0h)
    Value hc_upocc8s;

    struct Entry {
        const char* name;  // without the WHIRL_ prefix
        Value EnvSnapshot::* field;
    };
    static constexpr std::size_t n_names = 102;  // v0252-qwen4-8shcupo: + hc_upocc8s (101 -> 102)  // merge r97pleg + 8sgdnsc: ple_gates, gdn_scsplit (99 -> 101)  // v0252-qwen4-r97pleg: + ple_gates (99 -> 100)  // v0252-qwen4-8sgdnsc: + gdn_scsplit (99 -> 100)  // v0252-qwen4-r97gemmo: + gemmh16 (98 -> 99)  // v0252-qwen4-8sdfq8: + dense_fq8 (97 -> 98)  // v0252-qwen4-fastdmx: + fastdmx (96 -> 97)  // v0252-qwen4-pleg: + ple_gatep (95 -> 96)  // v0252-qwen4-r97c0: + qsa_pfdev (94 -> 95)  // v0252-qwen4-hcdnrdef: + hc_dnr (93 -> 94)  // v0252-qwen4-xnhdef: + hc_xnh (92 -> 93)  // v0252-qwen4-fastmx: + fast_expmx (91 -> 92)  // v0252-qwen4-pleov: + ple_threads (90 -> 91)  // merge v0252-qwen4-sparse + v0252-qwen4-prefill: + qsa_sparse, moep_mixed, hc_tune (87 -> 90)  // merge v0252-gemvlds + v0252-kvlong: + headq (86 -> 87)  // merge v0252-w4a4 + v0252-kvlong: ATTN_PFX, ATTN_SXN (84 -> 86)  // v0252-w4a4p: + w4a4 (83 -> 84)  // v0252-w4a4k2: + w4a4_sim (82 -> 83)  // v0252-8sq5: + dq4_splits (81 -> 82)  // v0252-8sattn3: + attn_i4pf (80 -> 81)  // v0252-8sq4: + dq4_order, dq4_min_keys, fast_kvq8h (77 -> 80)  // v0252-8smoe2: + moep_dhs, moep_dna, moep_fq (74 -> 77)  // v0252-8smoe: + moep_guw (72 -> 73; merge: add other branches' rows); v0252-mrg2: + v0252-8sdec gemvh_grp (73 -> 74)
    // every field, once; the reflection test checks the count against sizeof(EnvSnapshot)
    static const std::array<Entry, n_names>& names();

    // Reads WHIRL_<name> for every entry of names() (through envGet: the UTF-8 of the wide value since bug-envpaths).
    static EnvSnapshot capture();
    // Tests: the given values, every other name not set. Throws std::invalid_argument on a name not in names().
    static EnvSnapshot fromValues(const std::vector<std::pair<std::string, Value>>& values);

    // The raw value by name (numerics::noteSwitches takes its names from a list). Throws std::logic_error on a name
    // that is not in names(): a reader that was not given a field is a programming error, never a silent "not set".
    const Value& get(std::string_view name) const;

    // envFlag semantics: not set -> def, else value != "0" (so "" and "auto" are on).
    static bool flag(const Value& v, bool def = false) { return v ? *v != "0" : def; }
};

// arch025-F7: the forward's three research switches, parsed once per load (Model::load -> Model::head_gemvx /
// prec_gemvh / prec_gs) with the rules of the pre-F7 sites, verbatim:
//   HEAD_GEMVX: envFlag("HEAD_GEMVX", false), read at every wide gemvLaunch (forward.cpp:56, I3 (i)): not set -> off,
//               else value != "0" ("" and "auto" on)
//   PREC_GEMVH: static, first gemmFlags call (forward.cpp:245-248, I3 (ii)): v == nullptr || *v != '0' (the FIRST
//               character: "00" and "0x" are off, "" is on)
//   PREC_GS:    static, first gemmFlags call (forward.cpp:249-252): v != nullptr && *v != 0 ? atoi(v) : -1 ("" -> -1,
//               "abc" -> 0)
// Behaviour change (plan I3): a process that changes WHIRL_HEAD_GEMVX after the load no longer sees the new value at
// the next call; nothing in src/ or tests/ does (model tests: testForwardEnv grep). feat026-o6 removes the three
// switches for 0.2.6 (warn and ignore): on that merge these fields, ForwardEnv and the Model members go away.
struct ForwardEnv {
    bool head_gemvx = false;
    bool prec_gemvh = true;
    int prec_gs = -1;
};
inline ForwardEnv forwardEnv(const EnvSnapshot& env) {
    ForwardEnv f;
    f.head_gemvx = EnvSnapshot::flag(env.head_gemvx, false);
    f.prec_gemvh = !env.prec_gemvh || env.prec_gemvh->c_str()[0] != '0';
    f.prec_gs = env.prec_gs && env.prec_gs->c_str()[0] != 0 ? std::atoi(env.prec_gs->c_str()) : -1;
    return f;
}

// v0252-pp2k2: WHIRL_GEMM_TAIL, read once per load (Model::load -> Context::gemm_tail): not set / "" -> -1 (the device
// profile's gemm_tail), "0" -> 0 (off), any other value -> 1 (on, on any family)
inline int gemmTailEnv(const EnvSnapshot& env) {
    if (!env.gemm_tail || env.gemm_tail->empty()) return -1;
    return *env.gemm_tail == "0" ? 0 : 1;
}

// The snapshot of the load that made `m` (LoadOptions::env, kept by Model::load). A Model that did not come from
// Model::load (host-only tests) has none: then the environment is read now, at the call, as the sites did before N1.
template <class M>
std::shared_ptr<const EnvSnapshot> snapshotOf(const M& m) {
    if (m.env_snap) return m.env_snap;
    return std::make_shared<const EnvSnapshot>(EnvSnapshot::capture());
}

}  // namespace whirl::config
