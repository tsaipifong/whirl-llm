// EnvSnapshot (arch025 R-4 / N1): the model layer's reads of the process environment. envGet / envFlag are
// config.settings' (src/config/env_get.h, src/config/run_settings.cpp; arch025-N6, lane 1 leg 11).
// SPDX-License-Identifier: Apache-2.0

#include "config/env_snapshot.h"

#include "platform/env.h"
#include "config/env_get.h"  // envGet / envFlag (config.settings since arch025-N6, lane 1 leg 11)

#include <string>

namespace whirl::config {

namespace {
using S = EnvSnapshot;
constexpr std::array<S::Entry, S::n_names> k_names{{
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
    {"MOE_FP8", &S::moe_fp8},
    {"KV", &S::kv},
    {"Q8DEC", &S::q8dec},
    {"RELAX", &S::relax},
    {"RELAX_K", &S::relax_k},
    {"RELAX_ALPHA", &S::relax_alpha},
    {"RELAX_EPS", &S::relax_eps},
    {"RELAX_DELTA", &S::relax_delta},
    {"SPEC_SAMPLE", &S::spec_sample},
    {"GEMV_BITWISE_FLOAT", &S::gemv_bitwise_float},
    {"FD_SPLITS", &S::fd_splits},
    {"GEMV_MAX", &S::gemv_max},
    {"GV_NMAX", &S::gv_nmax},
    {"GV_GROUP", &S::gv_group},
    {"NO_FUSE", &S::no_fuse},
    {"FLOAT_GEMV", &S::float_gemv},
    {"GDN_SEQ", &S::gdn_seq},
    {"NAIVE_ATTN", &S::naive_attn},
    {"DBG", &S::dbg},
    {"ATTN_WIDE", &S::attn_wide},
    {"ATTN_DQ4", &S::attn_dq4},
    {"ATTN_WS4", &S::attn_ws4},
    {"MOE_BN", &S::moe_bn},
    {"CODE_OBJECT", &S::code_object},
    {"MOE_MXW", &S::moe_mxw},
    {"MOE_WIDE", &S::moe_wide},
    {"MOE_RBF", &S::moe_rbf},
    {"MOEP_GU", &S::moep_gu},
    {"MOEP_DN", &S::moep_dn},
    {"MOEP_COMB", &S::moep_comb},
    {"MOE_RFUSE", &S::moe_rfuse},
    {"MOE_FUSE", &S::moe_fuse},    // v0252-c3port (feat026-moedec)
    {"GEMVH_F32", &S::gemvh_f32},  // v0252-c3port (feat026-moedec)
    {"GEMVH_GRP", &S::gemvh_grp},  // v0252-8sdec (PLAN V1-142)
    {"GEMV_R", &S::gemv_r},
    {"GEMV_W", &S::gemv_w},
    {"GEMV_WH", &S::gemv_wh},
    {"GPU_SHARE", &S::gpu_share},
    {"GPU_WAIT", &S::gpu_wait},
    {"DEVICE", &S::device},
    {"DFLASH_PROF", &S::dflash_prof},
    {"HEAD_GEMVX", &S::head_gemvx},
    {"PREC_GEMVH", &S::prec_gemvh},
    {"PREC_GS", &S::prec_gs},
    {"FDQ8S", &S::fdq8s},
    {"FDQ8S_MIN", &S::fdq8s_min},
    {"GEMV_K", &S::gemv_k},
    {"ATTN_KGVAR", &S::attn_kgvar},
    {"ATTN_WS4R", &S::attn_ws4r},  // v0252-ws4r97b
    {"ATTN_LSPLIT", &S::attn_lsplit},  // v0252-l2split (PLAN V1-88)
    {"MOESKIP", &S::moeskip},  // v0252-f5
    {"ARGMAX_MB", &S::argmax_mb},  // v0252-f1arg3
    {"ATTN_SX", &S::attn_sx},  // v0252-strixc2
    {"ATTN_I4QK", &S::attn_i4qk},  // v0252-8sfp
    {"W4A4_SIM", &S::w4a4_sim},  // v0252-w4a4k2
    {"W4A4", &S::w4a4},  // v0252-w4a4p
    {"ATTN_I4PF", &S::attn_i4pf},  // v0252-8sattn3
    {"ATTN_PFX", &S::attn_pfx},    // v0252-attnlat
    {"ATTN_SXN", &S::attn_sxn},    // v0252-attnsx
    {"DQ_FULL", &S::dq_full},  // v0252-kvlong2 (WHIRL_DQ_FULL)
    {"GEMM_TAIL", &S::gemm_tail},  // v0252-pp2k2
    {"DENSE_FQ8", &S::dense_fq8},  // v0252-qwen4-8sdfq8
    {"MOEP_GUW", &S::moep_guw},  // v0252-8smoe
    {"MOEP_DHS", &S::moep_dhs},  // v0252-8smoe2 (C)
    {"MOEP_DNA", &S::moep_dna},  // v0252-8smoe2 (D)
    {"MOEP_FQ", &S::moep_fq},    // v0252-8smoe2 (E)
    {"DQ4_ORDER", &S::dq4_order},  // v0252-8sq4 (F8 order)
    {"DQ4_MINKEYS", &S::dq4_min_keys},  // v0252-8sq4 (F8 split)
    {"DQ4_SPLITS", &S::dq4_splits},  // v0252-8sq5 (measured split table)
    {"FAST_KVQ8H", &S::fast_kvq8h},  // v0252-8sq4 (fallback, Model::load)
    {"HEADQ", &S::headq},  // v0252-headq (fast Q4_K copy of the output head)
    {"QSA_SPARSE", &S::qsa_sparse},  // v0252-qwen4-sparse (qwen4exp block-sparse QSA past 2051 tokens)
    {"MOEP_MIXED", &S::moep_mixed},  // v0252-qwen4-prefill (tune.cpp numericsTarget: moep on a mixed-expert file)
    {"HC_TUNE", &S::hc_tune},  // v0252-qwen4-prefill (loader.cpp Model::hcTuneMats: the HC mixer GEMMs tuned)
    {"PLE_THREADS", &S::ple_threads},  // v0252-qwen4-pleov (loader.cpp Model::load: host threads of the n-gram row fetch)
    {"FAST_EXPMX", &S::fast_expmx},  // v0252-qwen4-fastmx (loader.cpp Model::load: fast Q8_0 experts -> MXFP4 at load)
    {"FASTDMX", &S::fastdmx},  // v0252-qwen4-fastdmx (loader.cpp Model::load: fast qwen4exp dense Q8_0 -> MXFP4 at load)
    {"HC_XNH", &S::hc_xnh},  // v0252-qwen4-xnhdef (numerics loadFlags: HC f16-xn prefill norm, per-card per-mode default)
    {"HC_DNR", &S::hc_dnr},  // v0252-qwen4-hcdnrdef (numerics loadFlags: HC down split-K of a prefill mixer, per-card per-mode default)
    {"QSA_PFDEV", &S::qsa_pfdev},  // v0252-qwen4-r97c0 (numerics loadFlags: device-written QSA prefill rows, per-card per-mode default)
    {"GEMMH16", &S::gemmh16},  // v0252-qwen4-r97gemmo (numerics loadFlags: 16-wave gemmh twins, per-card default, same bits)
    {"PLE_GATEP", &S::ple_gatep},  // v0252-qwen4-pleg (numerics loadFlags: parallel PLE gate kernel of a prefill, per-card per-mode default)
    {"PLE_GATES", &S::ple_gates},  // v0252-qwen4-r97pleg (numerics loadFlags: coalesced PLE gate kernel, same bits, per-card default)
    {"GDN_SCSPLIT", &S::gdn_scsplit},  // v0252-qwen4-8sgdnsc (numerics loadFlags: strix chunked scan split over value-column groups, same bits)
    {"HC_UPOCC8S", &S::hc_upocc8s},  // v0252-qwen4-8shcupo (numerics loadFlags: gfx1151 HC up GEMM with less LDS, same bits)
}};
// every field is in the table (a field added without an entry would never be read)
static_assert(sizeof(EnvSnapshot) == S::n_names * sizeof(S::Value));

const S::Entry* find(std::string_view name) {
    for (const S::Entry& e : k_names)
        if (name == e.name) return &e;
    return nullptr;
}
}  // namespace

const std::array<EnvSnapshot::Entry, EnvSnapshot::n_names>& EnvSnapshot::names() { return k_names; }

EnvSnapshot EnvSnapshot::capture() {
    EnvSnapshot s;
    for (const Entry& e : k_names) s.*e.field = envGet(e.name);
    return s;
}

EnvSnapshot EnvSnapshot::fromValues(const std::vector<std::pair<std::string, Value>>& values) {
    EnvSnapshot s;
    for (const auto& [n, v] : values) {
        const Entry* e = find(n);
        if (e == nullptr) throw std::invalid_argument("EnvSnapshot: no field for WHIRL_" + n);
        s.*e->field = v;
    }
    return s;
}

const EnvSnapshot::Value& EnvSnapshot::get(std::string_view name) const {
    const Entry* e = find(name);
    if (e == nullptr) throw std::logic_error("EnvSnapshot: WHIRL_" + std::string(name) + " is not captured (add it to names())");
    return this->*e->field;
}

}  // namespace whirl::config
