// Kernel table: resolves the WHIRL kernels by name from a loaded module.
// SPDX-License-Identifier: Apache-2.0
//
// The required / optional split and the KV-format selection follow the
// prototype's kernel table (model/qwen35.zig, Kernels.load).

#include "whirl/kernels_abi.h"

#include "platform/env.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
// arch025 PL1: the _dupenv_s read is platform::env::get
std::optional<std::string> getEnv(std::string_view name) {
    const std::string key = std::string("WHIRL_") + std::string(name);
    return whirl::platform::env::get(key);
}
}

namespace whirl::kernels {

int gemvhwEnv() {
    static const int v = [] {
        const std::optional<std::string> e = getEnv("GEMVHW");
        return e && !e->empty() ? std::max(0, std::atoi(e->c_str())) : -1;
    }();
    return v;
}

GemvqwSel gemvqwEnv() {
    static const GemvqwSel v = [] {
        GemvqwSel r;
        const std::optional<std::string> e = getEnv("GEMVQW");
        if (!e || e->empty()) return r;
        r.has = true;
        unsigned f[3] = {0, 0, 0};
        std::size_t a = 0;
        for (int i = 0; i < 3 && a <= e->size(); ++i) {
            std::size_t b = e->find(':', a);
            if (b == std::string::npos) b = e->size();
            f[i] = static_cast<unsigned>(std::max(0, std::atoi(e->substr(a, b - a).c_str())));
            a = b + 1;
        }
        r.big = f[0] < kGemvqwRows.size() ? f[0] : 0;
        r.small = f[1] < kGemvqwRows.size() ? f[1] : 0;
        r.rows = f[2];
        return r;
    }();
    return v;
}

int gemvhWavesEnv() {
    const std::optional<std::string> e = getEnv("GEMVH_WAVES");
    return e ? std::atoi(e->c_str()) : 0;
}

const char* typeSuffix(QType t) {
    switch (t) {
        case QType::f32: return "f32";
        case QType::f16: return "f16";
        case QType::q8_0: return "q8_0";
        case QType::q3_k: return "q3_k";
        case QType::q4_k: return "q4_k";
        case QType::q5_k: return "q5_k";
        case QType::q6_k: return "q6_k";
        case QType::iq4_nl: return "iq4_nl";
        case QType::iq3_s: return "iq3_s";
        case QType::iq4_xs: return "iq4_xs";
        case QType::mxfp4: return "mxfp4";
    }
    return nullptr;
}

BlockInfo blockInfo(QType t) {
    switch (t) {
        case QType::f32: return {1, 4};
        case QType::f16: return {1, 2};
        case QType::q8_0: return {32, 34};
        case QType::q3_k: return {256, 110};
        case QType::q4_k: return {256, 144};
        case QType::q5_k: return {256, 176};
        case QType::q6_k: return {256, 210};
        case QType::iq4_nl: return {32, 18};
        case QType::iq3_s: return {256, 110};
        case QType::iq4_xs: return {256, 136};
        case QType::mxfp4: return {256, 136};  // WHIRL load-time layout
    }
    return {0, 0};
}

std::uint8_t repackMxfp4Row(const std::uint8_t* src, std::uint8_t* dst, int ncols, std::uint64_t* lossy,
                            std::uint8_t* scratch) {
    if (ncols < 0 || ncols % 256 != 0) throw std::invalid_argument("repackMxfp4Row: ncols must be a multiple of 256");
    const std::size_t nsb = static_cast<std::size_t>(ncols) / 256;
    std::uint8_t emax = 0;
    for (std::size_t sb = 0; sb < nsb; ++sb) {
        for (std::size_t i = 0; i < 8; ++i) {
            const std::uint8_t* blk = src + (sb * 8 + i) * 17;
            scratch[sb * 136 + i] = blk[0];
            std::memcpy(&scratch[sb * 136 + 8 + i * 16], blk + 1, 16);
            emax = std::max(emax, blk[0]);
        }
    }
    if (lossy != nullptr) {
        for (std::size_t bi = 0; bi < nsb * 8; ++bi) {
            // blocks that are all +-0 do not matter for the fold
            const std::uint8_t* blk = src + bi * 17;
            if (static_cast<unsigned>(emax) - blk[0] > 8) {
                bool nz = false;
                for (int q = 1; q <= 16; ++q) nz = nz || (blk[q] & 0x77) != 0;
                if (nz) ++*lossy;
            }
        }
    }
    std::memcpy(dst, scratch, nsb * 136);
    return emax;
}

std::uint8_t repackMxfp4Row(const std::uint8_t* src, std::uint8_t* dst, int ncols, std::uint64_t* lossy) {
    if (ncols < 0 || ncols % 256 != 0) throw std::invalid_argument("repackMxfp4Row: ncols must be a multiple of 256");
    std::vector<std::uint8_t> scratch(static_cast<std::size_t>(ncols) / 256 * 136);
    return repackMxfp4Row(src, dst, ncols, lossy, scratch.data());
}

namespace {
// IEEE half -> float, exact for every half value (ggml GGML_FP16_TO_FP32)
float halfBitsToFloat(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t man = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;
    } else {  // subnormal half: normalise
        exp = 113u;
        while ((man & 0x400u) == 0) {
            man <<= 1;
            --exp;
        }
        bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
// ggml_e8m0_to_fp32_half (ggml-impl.h): 2^(e - 128)
float e8m0Half(std::uint8_t x) {
    const std::uint32_t bits = x < 2 ? (0x00200000u << x) : (static_cast<std::uint32_t>(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
// best_index_mxfp4 (ggml-quants.c) over kvalues_mxfp4 {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}: the first index with the
// smallest |kv * d - x|. The errors of index 8 + k (k > 0) equal those of k with x negated (negation is exact), index 8's
// equals index 0's (so index 0 wins), and the other sign's entries are never smaller (|v d + |x|| > |x| >= the minimum,
// v d >= |x| / 16 here): the search over the 8 magnitudes of |x| with the sign added afterwards picks the same index.
std::uint8_t bestIndexMxfp4(float x, float d) {
    static constexpr float mag[8] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f};
    const float ax = std::fabs(x);
    int best = 0;
    float best_err = std::fabs(mag[0] * d - ax);
    for (int i = 1; i < 8; ++i) {
        const float err = std::fabs(mag[i] * d - ax);
        if (err < best_err) {
            best = i;
            best_err = err;
        }
    }
    if (best == 0) return 0;
    return static_cast<std::uint8_t>(x < 0.f ? best + 8 : best);
}
}  // namespace

void quantizeQ80RowMxfp4(const std::uint8_t* src, std::uint8_t* dst, int ncols) {
    if (ncols < 0 || ncols % 32 != 0) throw std::invalid_argument("quantizeQ80RowMxfp4: ncols must be a multiple of 32");
    float x[32];
    for (int b = 0; b < ncols / 32; ++b) {
        const std::uint8_t* blk = src + static_cast<std::size_t>(b) * 34;
        std::uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float dq = halfBitsToFloat(dh);
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) {
            x[j] = static_cast<float>(static_cast<std::int8_t>(blk[2 + j])) * dq;
            if (amax < std::fabs(x[j])) amax = std::fabs(x[j]);
        }
        const std::uint8_t e = amax > 0.f ? static_cast<std::uint8_t>(std::floor(std::log2(amax)) - 2 + 127) : 0;
        const float d = e8m0Half(e);
        std::uint8_t* out = dst + static_cast<std::size_t>(b) * 17;
        out[0] = e;
        for (int j = 0; j < 16; ++j) out[1 + j] = static_cast<std::uint8_t>(bestIndexMxfp4(x[j], d) | (bestIndexMxfp4(x[16 + j], d) << 4));
    }
}

static std::string sfx(QType t) {
    const char* s = typeSuffix(t);
    if (s == nullptr) throw std::invalid_argument("kernels: unsupported weight type");
    return s;
}

std::string gemvqNtName(QType t, int nt, bool grouped) {
    return std::string(grouped ? "g" : "") + "gemvq_nt" + std::to_string(nt) + "_" + sfx(t);
}
std::string gemvqMrName(QType t, int nt, int r, bool grouped) {
    return std::string(grouped ? "g" : "") + "gemvq_nt" + std::to_string(nt) + "r" + std::to_string(r) + "_" + sfx(t);
}
std::string gemvwName(QType t, int nt, int v, bool grouped) {
    return std::string(grouped ? "g" : "") + "gemvw_nt" + std::to_string(nt) + "v" + std::to_string(v) + "_" + sfx(t);
}
std::string gemvkName(int nt, int v, bool grouped) {
    return std::string(grouped ? "g" : "") + "gemvk_nt" + std::to_string(nt) + "v" + std::to_string(v) + "_mxfp4";
}
std::string gemmcName(QType t, int cfg) { return "gemm_c" + std::to_string(cfg) + "_" + sfx(t); }
std::string gemmsName(QType t, int cfg, bool f16_out) {
    return std::string(f16_out ? "gemmsh_c" : "gemms_c") + std::to_string(cfg) + "_" + sfx(t);
}

GemmFqNames gemmFqNames(const std::optional<std::string>& fq_raster) {
    GemmFqNames r;
    for (std::size_t fi = 0; fi < kGemmFqCfgs.size(); ++fi) {
        r.slot[fi] = std::string("gemmfq_") + kGemmFqNames[fi] + "_mxfp4";
        r.grp[fi] = fq_raster ? std::string() : std::string("gemmfq_") + kGemmFqNames[fi] + "g" + std::to_string(kGemmFqGrpG) + "_mxfp4";
    }
    if (!fq_raster) return r;
    // the job-94 parse: tokens <slot>g<G> separated by ','; anything else ignored ("off": all product kernels)
    const std::string& fr = *fq_raster;
    std::size_t p = 0;
    while (p <= fr.size()) {
        const std::size_t q = std::min(fr.find(',', p), fr.size());
        const std::string tok = fr.substr(p, q - p);
        p = q + 1;
        if (tok.size() < 4 || tok[2] != 'g') continue;
        for (std::size_t fi = 0; fi < kGemmFqCfgs.size(); ++fi)
            if (tok.compare(0, 2, kGemmFqNames[fi]) == 0) r.slot[fi] = "gemmfq_" + tok + "_mxfp4";
    }
    return r;
}

namespace {

struct Loader {
    const hip::Module& m;
    Function req(const std::string& n) const { return m.getFunction(n.c_str()); }
    Function opt(const std::string& n) const { return m.getFunctionOpt(n.c_str()); }
};

constexpr int ti(QType t) { return static_cast<int>(t); }

}  // namespace

Caps Caps::probe(const hip::Module& m) {
    const Loader L{m};
    Caps c;
    c.fp8_gemm = L.opt("gemm8_c0") != nullptr;
    c.kv_q8v = L.opt("attn_decode_q8v") != nullptr;
    c.kv_q8h = L.opt("attn_prep_q8h") != nullptr;
    c.kv_q4 = L.opt("attn_prep_q4") != nullptr;
    c.gemvw = L.opt("gemvw_nt2v1_q4_k") != nullptr;
    c.gdn_replay = c.gemvw;
    c.mrope = L.opt("attn_prep_m") != nullptr;
    c.xd_sum = L.opt("whirl_cap_xd_sum") != nullptr;
    c.attn_group1 = L.opt("whirl_cap_attn_group1") != nullptr;
    c.gdn_select = L.opt("whirl_cap_gdn_select") != nullptr;  // v0252-e1s8
    c.gdn_replay_twins = L.opt("whirl_cap_gdn_replay_twins") != nullptr;  // v0252-gdnrep
    c.draft_window = L.opt("whirl_cap_no_draft_window") == nullptr;
    return c;
}

namespace {

// ---- per-op loaders (ARCH-1 K-5): each fills its own table; only the attention table reads the KV format.
// Every field is assigned in the same order as before the split (a field's later assignment overrides an earlier
// one only within one loader), so the resolved table is the same.

void loadMatmul(MatmulKernels& k, const Loader& L) {
    // Every type but MXFP4: the core kernels are required.
    constexpr QType base_types[] = {QType::f32, QType::f16, QType::q8_0, QType::q3_k, QType::q4_k,
                                    QType::q5_k, QType::q6_k, QType::iq4_nl, QType::iq3_s, QType::iq4_xs};
    for (QType t : base_types) {
        const std::string s = sfx(t);
        k.gemv1[ti(t)] = L.req("gemv_" + s + "_1");
        if (t == QType::f32 || t == QType::f16) {
            k.gemv4[ti(t)] = L.opt("gemv_" + s + "_4");
            k.gemv8[ti(t)] = L.opt("gemv_" + s + "_8");
        }
        k.gemm[ti(t)] = L.req("gemm3_" + s);
        if (t != QType::f16) k.dequant_f16[ti(t)] = L.req("dequant_f16_" + s);
        k.gemmhq[ti(t)] = L.opt("gemmhq_" + s);
        k.gemmhqh[ti(t)] = L.opt("gemmhqh_" + s);
        for (int ci = 0; ci < static_cast<int>(kGemmCfgs.size()); ++ci) k.gemmc[ci][ti(t)] = L.req(gemmcName(t, ci));
    }
    k.gv_grp = L.opt("gemv_grouped_abi") != nullptr;
    for (QType t : {QType::q4_k, QType::q5_k, QType::iq4_xs, QType::q6_k, QType::iq4_nl, QType::q8_0, QType::q3_k,
                    QType::iq3_s}) {
        k.gemvq[ti(t)] = L.req("gemvq_" + sfx(t));
        for (int nt = 2; nt <= kMaxSmallBatch; ++nt) {
            k.gemvq_nt[nt - 2][ti(t)] = L.req(gemvqNtName(t, nt, false));
            k.gemvq_nt_g[nt - 2][ti(t)] = L.opt(gemvqNtName(t, nt, true));
        }
    }
    for (QType t : {QType::q4_k, QType::q5_k, QType::iq4_xs, QType::q6_k}) {
        for (int nt = 2; nt <= kMaxSmallBatch; ++nt) {
            for (int ri = 0; ri < 2; ++ri) {
                const int r = ri == 0 ? 2 : 4;
                k.gemvq_mr[ri][nt - 2][ti(t)] = L.req(gemvqMrName(t, nt, r, false));
                k.gemvq_mr_g[ri][nt - 2][ti(t)] = L.opt(gemvqMrName(t, nt, r, true));
            }
        }
    }
    // KLIB-1 (opt-in A/B, WHIRL_Q3K_U16=1, gfx1151 code object only): Q3_K int8 GEMV with llama.cpp's
    // vec_dot_q3_K_q8_1 unit split (16 weights per 8 loaded bytes), the 1-token, multi-token and multi-row
    // entries of that variant (verify == decode bit for bit within it; NOT bit-identical to the default q3_k).
    if (getEnv("Q3K_U16").value_or("0") == "1" && L.opt("gemvq_q3_k16") != nullptr) {
        const int i = ti(QType::q3_k);
        k.gemvq[i] = L.req("gemvq_q3_k16");
        for (int nt = 2; nt <= kMaxSmallBatch; ++nt) {
            k.gemvq_nt[nt - 2][i] = L.req("gemvq_nt" + std::to_string(nt) + "_q3_k16");
            k.gemvq_nt_g[nt - 2][i] = L.opt("ggemvq_nt" + std::to_string(nt) + "_q3_k16");
            for (int ri = 0; ri < 2; ++ri) {
                k.gemvq_mr[ri][nt - 2][i] = L.opt("gemvq_nt" + std::to_string(nt) + "r" + std::to_string(ri == 0 ? 2 : 4) + "_q3_k16");
                k.gemvq_mr_g[ri][nt - 2][i] = nullptr;
            }
        }
    }
    const std::string vx_var = getEnv("GEMVX_VARIANT").value_or("v5");
    for (QType t : {QType::q4_k, QType::q5_k, QType::iq4_xs, QType::q6_k, QType::mxfp4})
        k.gemvx[ti(t)] = L.opt("gemvx_" + vx_var + "_" + sfx(t));
    k.gemvw_head_s = L.opt("gemvw_nt16v2s_q6_k");
    k.gemvw_head_2p = L.opt("gemvw_nt16x2s_q6_k");
    for (QType t : {QType::q4_k, QType::q5_k, QType::iq4_xs, QType::q6_k, QType::iq4_nl, QType::q3_k, QType::iq3_s}) {
        for (int nt = 2; nt <= kMaxSmallBatch; ++nt) {
            for (int v = 1; v < kNGemvw; ++v) {
                k.gemvw[v][nt - 2][ti(t)] = L.opt(gemvwName(t, nt, v, false));
                k.gemvw_g[v][nt - 2][ti(t)] = L.opt(gemvwName(t, nt, v, true));
            }
        }
    }
    struct Named {
        Function MatmulKernels::*f;
        const char* name;
    };
    static constexpr Named required[] = {
        {&KernelTable::f32_to_f16, "f32_to_f16"},
        {&KernelTable::quantize_q8, "quantize_q8"},
    };
    for (const Named& n : required) k.*(n.f) = L.req(n.name);
    for (int nt = 1; nt <= kMaxSmallBatch; ++nt) k.gemv_d2[nt - 1] = L.opt("gemv_d2_nt" + std::to_string(nt));
    // MXFP4: every lookup optional (the fp8 kernels are gfx1201 only).
    {
        const QType t = QType::mxfp4;
        const int i = ti(t);
        const bool gk = L.opt("gemvk_abi_mxfp4") != nullptr;
        k.gemv1[i] = L.opt("gemv_mxfp4_1");
        k.gemm[i] = L.opt("gemm3_mxfp4");
        k.dequant_f16[i] = L.opt("dequant_f16_mxfp4");
        k.gemmhq[i] = L.opt("gemmhq_mxfp4");
        k.gemmhqh[i] = L.opt("gemmhqh_mxfp4");
        // v0251-a3port: the gfx1151 fused-dequant GEMMs (absent from the gfx1201 object: null there)
        for (std::size_t fi = 0; fi < kGemmFqCfgs.size(); ++fi) k.gemmfq[fi] = L.opt(std::string("gemmfq_") + kGemmFqNames[fi] + "_mxfp4");
        // v0252-qwen4-gdnpf: the fused-dequant Q8_0 twins (gfx1151 object only; ops::chooseGemmF16 with GemmFlags::fq8)
        for (std::size_t fi = 0; fi < kGemmFqCfgs.size(); ++fi) k.gemmfq8[fi] = L.opt(std::string("gemmfq8_") + kGemmFqNames[fi] + "_q8_0");
        // v0252-qwen4-gdnproj: their grouped-raster twins (GemmFlags::fq8_grp; same tile, grid and bits)
        for (std::size_t fi = 0; fi < kGemmFqCfgs.size(); ++fi)
            k.gemmfq8_grp[fi] = L.opt(std::string("gemmfq8_") + kGemmFqNames[fi] + "g" + std::to_string(kGemmFqGrpG) + "_q8_0");
        k.gemmfq8_x = L.opt("gemmfq8_c2g8x_q8_0");  // v0252-qwen4-8sfq8 (GemmFlags::fq8_x; same bits as gemmfq8_c2g8)
        // v0252-8sbal / v0252-8sbadopt (PLAN V1-53): WHIRL_FQ_RASTER=<slot>g<G>[,...] (development A/B, e.g. "c2g8") loads
        // that grouped-raster prototype into its slot and no twin; unset, the slots keep the product kernels and
        // gemmfq_grp gets their g8 twins, which ops::chooseGemmF16 runs where GemmFlags::fq_grp has the slot's bit (the
        // gfx1151 default per model class, device::Profile::fq_grp_dense / fq_grp_moe). Same tile, ABI, grid and bits
        // either way; one code object, so the layout is the one built (gemmFqNames, kernels_abi.h).
        {
            const GemmFqNames fqn = gemmFqNames(getEnv("FQ_RASTER"));
            for (std::size_t fi = 0; fi < kGemmFqCfgs.size(); ++fi) {
                if (fqn.slot[fi] != std::string("gemmfq_") + kGemmFqNames[fi] + "_mxfp4")
                    if (const Function f = L.opt(fqn.slot[fi])) k.gemmfq[fi] = f;
                k.gemmfq_grp[fi] = fqn.grp[fi].empty() ? nullptr : L.opt(fqn.grp[fi]);
            }
        }
        for (int ci = 0; ci < static_cast<int>(kGemmCfgs.size()); ++ci) k.gemmc[ci][i] = L.opt(gemmcName(t, ci));
        // v0252-w4a4k2: the W4A4 fake-quant arm (gfx1151 object only; null elsewhere: the numerics flag is gfx1151-only too)
        for (std::size_t g = 0; g < k.w4s_dq.size(); ++g) k.w4s_dq[g] = L.opt(kW4sDqNames[g]);
        for (std::size_t g = 0; g < k.w4s_dqg.size(); ++g) k.w4s_dqg[g] = L.opt(kW4sDqgNames[g]);  // round 3
        k.w4s_gterms = L.opt("w4s_gain_terms");
        k.w4s_qx = L.opt("w4s_quant_x16");
        // v0252-w4a4p: the product W4A4 iu4 GEMM (gfx1151 object only)
        k.w4q_wc = L.opt("w4q_wconv_mxfp4");
        k.w4q_qx = L.opt("w4q_quant_x");
        k.w4q_gemm = L.opt("w4q_gemm");
        k.w4q_qxm = L.opt("w4q_quant_xm");  // round 2: the LUT form
        k.w4q_gemm_m = L.opt("w4q_gemm_m");
        k.w4q_gemm_m2 = L.opt("w4q_gemm_m2");  // round 2b: the 256-token tile
        k.w4q_gemm_m8 = L.opt("w4q_gemm_m8");  // round 3: the 192-VGPR LUT GEMM
        k.w4q_gemm_mp = L.opt("w4q_gemm_mp");  // v0252-w4a4lut: the remap in the compute phase
        k.gemvq[i] = L.opt("gemvq_mxfp4");
        for (int nt = 2; nt <= kMaxSmallBatch; ++nt) {
            k.gemvq_nt[nt - 2][i] = L.opt(gemvqNtName(t, nt, false));
            k.gemvq_nt_g[nt - 2][i] = L.opt(gemvqNtName(t, nt, true));
            for (int ri = 0; ri < 2; ++ri) {
                k.gemvq_mr[ri][nt - 2][i] = L.opt(gemvqMrName(t, nt, ri == 0 ? 2 : 4, false));
                k.gemvq_mr_g[ri][nt - 2][i] = L.opt(gemvqMrName(t, nt, ri == 0 ? 2 : 4, true));
            }
            for (int v = 1; v < kNGemvw; ++v) {
                k.gemvw[v][nt - 2][i] = L.opt(gemvwName(t, nt, v, false));
                k.gemvw_g[v][nt - 2][i] = L.opt(gemvwName(t, nt, v, true));
            }
            // feat026-ggemv: gfx1151 K-balanced gemvk (optional; used only when WHIRL_GEMV_K selects it;
            // looked up only in a code object with the marker, 2..8 tokens)
            for (int v = 1; v < kNGemvk && gk && nt <= kGemvkMaxNt; ++v) {
                k.gemvk[v][nt - 2] = L.opt(gemvkName(nt, v, false));
                k.gemvk_g[v][nt - 2] = L.opt(gemvkName(nt, v, true));
            }
        }
        for (int ci = 0; ci < static_cast<int>(kGemm8Cfgs.size()); ++ci) {
            k.gemm8[ci] = L.opt("gemm8_c" + std::to_string(ci));
            k.gemm8h[ci] = L.opt("gemm8h_c" + std::to_string(ci));
        }
        for (int ci = 0; ci < static_cast<int>(kGemm8tCfgs.size()); ++ci) {
            k.gemm8t[ci] = L.opt("gemm8t_c" + std::to_string(ci));
            k.gemm8th[ci] = L.opt("gemm8th_c" + std::to_string(ci));
        }
        for (int ci = 0; ci < static_cast<int>(kGemmCfgs.size()); ++ci)
            k.gemmch[ci] = L.opt("gemm_ch" + std::to_string(ci) + "_f16");
        static constexpr Named mx[] = {
            {&KernelTable::qact_fp8, "qact_fp8"},
            {&KernelTable::qact_fp8t, "qact_fp8t"},
            {&KernelTable::gemmh_f16, "gemmh_f16"},
            {&KernelTable::gemmhh_f16, "gemmhh_f16"},
            {&KernelTable::gemmh16_f16, "gemmh16_f16"},
            {&KernelTable::gemmhh16_f16, "gemmhh16_f16"},
        };
        for (const Named& n : mx) k.*(n.f) = L.opt(n.name);
    }
    // Precise decode / verify matmul (absent on code objects without it: gemms / gemm_c then).
    for (QType t : {QType::f16, QType::q8_0, QType::q3_k, QType::q4_k, QType::q5_k, QType::q6_k, QType::iq4_nl, QType::iq3_s,
                    QType::iq4_xs, QType::mxfp4}) {
        k.gemvh[ti(t)] = L.opt(std::string("gemvh_") + sfx(t));
        k.gemvh2[ti(t)] = L.opt(std::string("gemvh2_") + sfx(t));
        // v0252-qwen4-r97dec (gfx1201 code object only, q8_0): the multi-wave gemvh
        k.gemvhw[ti(t)] = L.opt(std::string("gemvhw_") + sfx(t));
        k.gemvhw2[ti(t)] = L.opt(std::string("gemvhw2_") + sfx(t));
        if (t == QType::q8_0)  // v0252-qwen4-gemvq: one-token Q8_0 int8 GEMV variants
            for (std::size_t v = 1; v < k.gemvqw.size(); ++v) k.gemvqw[v] = L.opt("gemvqw" + std::to_string(v) + "_q8_0");
        // v0252-c3port (feat026-moedec L1; gfx1201 code object only, no f16 entry): gemvh on f32 x
        k.gemvhf[ti(t)] = L.opt(std::string("gemvhf_") + sfx(t));
        k.gemvhf2[ti(t)] = L.opt(std::string("gemvhf2_") + sfx(t));
        // v0252-8sdec (gfx1151 code object only, paired types): the grouped gemvh
        k.gemvhg[ti(t)] = L.opt(std::string("gemvhg_") + sfx(t));
    }
    // Small-batch GEMM (absent configurations stay null).
    for (QType t : {QType::q8_0, QType::q3_k, QType::q4_k, QType::q5_k, QType::q6_k, QType::iq4_nl, QType::iq3_s,
                    QType::iq4_xs, QType::mxfp4}) {
        for (int ci = 0; ci < static_cast<int>(kGemmsCfgs.size()); ++ci) {
            k.gemms[ci][ti(t)] = L.opt(gemmsName(t, ci, false));
            k.gemmsh[ci][ti(t)] = L.opt(gemmsName(t, ci, true));
        }
    }
    // A code object whose small-batch GEMM slots have their own block geometry exports
    // it (marker whirl_cap_gemms_geom + int32 whirl_gemms_geom[slot][BM, BN, threads]).
    if (L.opt("whirl_cap_gemms_geom") != nullptr) {
        std::size_t bytes = 0;
        const DevPtr g = L.m.getGlobal("whirl_gemms_geom", &bytes);
        std::array<std::int32_t, kGemmsCfgs.size() * 3> v{};
        if (bytes != sizeof(v)) throw std::runtime_error("kernels: whirl_gemms_geom has an unexpected size");
        hip::download(v.data(), g, sizeof(v));
        for (std::size_t ci = 0; ci < kGemmsCfgs.size(); ++ci) k.gemms_geom[ci] = GemmCfg{v[3 * ci], v[3 * ci + 1], v[3 * ci + 2]};
    }
}

// the only loader that reads the KV format: attn_* / kv_store / attn_prep(_m) variants
void loadAttn(AttnKernels& k, const Loader& L, KvFormat kv) {
    struct Named {
        Function AttnKernels::*f;
        const char* name;
    };
    static constexpr Named required[] = {
        {&KernelTable::rope_neox, "rope_neox"},
        {&KernelTable::attn_decode, "attn_decode"},
        {&KernelTable::kv_store, "kv_store"},
        {&KernelTable::attn_split, "attn_split"},
        {&KernelTable::attn_combine, "attn_combine"},
        {&KernelTable::attn_prefill_wmma, "attn_prefill_wmma"},
    };
    for (const Named& n : required) k.*(n.f) = L.req(n.name);
    static constexpr Named optional[] = {
        {&KernelTable::attn_prep, "attn_prep"},
        {&KernelTable::attn_combine_q8, "attn_combine_q8"},
        {&KernelTable::attn_wsplit1, "attn_wsplit1"},
        {&KernelTable::attn_wsplit2, "attn_wsplit2"},
    };
    for (const Named& n : optional) k.*(n.f) = L.opt(n.name);
    // KV-format variants (same launch shapes as the f16 kernels).
    if (kv == KvFormat::q8v) {
        k.attn_decode = L.req("attn_decode_q8v");
        k.kv_store = L.req("kv_store_q8v");
        k.attn_split = L.req("attn_split_q8v");
        k.attn_prefill_wmma = L.req("attn_prefill_wmma_q8v");
        k.attn_prep = L.req("attn_prep_q8v");
        k.attn_wsplit1 = L.opt("attn_wsplit1_q8v");
        k.attn_wsplit2 = L.opt("attn_wsplit2_q8v");
    } else if (kv == KvFormat::q4) {
        k.attn_decode = L.req("attn_decode_q4");
        k.kv_store = L.req("kv_store_q4");
        k.attn_split = L.req("attn_split_q4");
        k.attn_prefill_wmma = L.req("attn_prefill_wmma_q4");
        k.attn_prep = L.req("attn_prep_q4");
        k.attn_wsplit1 = L.opt("attn_wsplit1_q4");
        k.attn_wsplit2 = L.opt("attn_wsplit2_q4");
        k.attn_dq4 = L.opt("attn_dq4");
        k.attn_dq4o = L.opt("attn_dq4o");  // v0252-8sq4 (gfx1151 object only)
    } else if (kv == KvFormat::q8 || kv == KvFormat::q8h) {
        k.attn_decode = L.req("attn_decode_q8");
        k.kv_store = L.req("kv_store_q8");
        k.attn_split = L.req("attn_split_q8");
        k.attn_prefill_wmma = L.req("attn_prefill_wmma_q8");
        k.attn_prep = L.opt(kv == KvFormat::q8h ? "attn_prep_q8h" : "attn_prep_q8");
        k.attn_wsplit1 = L.opt("attn_wsplit1_q8");
        k.attn_wsplit2 = L.opt("attn_wsplit2_q8");
    }
    const char* kvs = kv == KvFormat::q8v ? "_q8v" : kv == KvFormat::q4 ? "_q4" : kv == KvFormat::f16 ? "" : "_q8";
    k.attn_kx = L.opt(std::string("attn_kx") + kvs);
    k.attn_ws4 = L.opt(std::string("attn_ws4") + kvs);  // gfx1151 only (no q8v variant)
    if (kv == KvFormat::f16 || kv == KvFormat::q8 || kv == KvFormat::q8h)  // gfx1151 only (f16 / int8 K/V)
        for (int cg = 1; cg <= 3; ++cg) k.attn_ws4g[cg - 1] = L.opt(std::string("attn_ws4g") + std::to_string(cg) + (kv == KvFormat::f16 ? "" : "_q8"));
    // v0252-8sws: the gfx1151 q8 / q8h attn_ws4 / attn_ws4g at the other split constants (ops::ws4SplitCount)
    if (kv == KvFormat::q8 || kv == KvFormat::q8h)
        for (int i = 0; i < 2; ++i) {
            k.attn_ws4_sp[i] = L.opt(ws4SplitName(0, kWs4SplitCounts[i]));
            for (int cg = 1; cg <= 3; ++cg) k.attn_ws4g_sp[i][cg - 1] = L.opt(ws4SplitName(cg, kWs4SplitCounts[i]));
        }
    // v0252-ws4r97b: gfx1201 attn_ws4r (f16 and the int8 K/V layout of q8 / q8h only; no q8v / q4 variant)
    if (kv == KvFormat::f16 || kv == KvFormat::q8 || kv == KvFormat::q8h) {
        const std::string s = kv == KvFormat::f16 ? "" : "_q8";
        k.attn_ws4r1[0] = L.opt("attn_ws4r1" + s);
        k.attn_ws4r1[1] = L.opt("attn_ws4r1b" + s);
        k.attn_ws4r2[0] = L.opt("attn_ws4r2" + s);
        k.attn_ws4r2[1] = L.opt("attn_ws4r2b" + s);
    }
    {
        // q8 and q8h share the int8 K/V layout, so both use the _q8 variants.
        const std::string s = kvs;
        k.attn_kg6 = L.opt("attn_kg6" + s);
        k.attn_kg4 = L.opt("attn_kg4" + s);
        k.attn_kg2 = L.opt("attn_kg2" + s);
        // v0252-c1port (C1): the f16 attn_kg variants (gfx1201 only; f16 entries for every KV format: the plain f16
        // path and the f16 kernel on dequantized rows, Q8P)
        k.attn_kgv6 = L.opt("attn_kgv6");
        k.attn_kgv4 = L.opt("attn_kgv4");
        k.attn_kgv2 = L.opt("attn_kgv2");
        k.attn_kgk6 = L.opt("attn_kgk6");
        k.attn_kgk4 = L.opt("attn_kgk4");
        k.attn_kgk2 = L.opt("attn_kgk2");
        if (kv == KvFormat::q8 || kv == KvFormat::q8h || kv == KvFormat::q4) {
            if (kv != KvFormat::q4) k.kv_dq_rows = L.opt("kv_dq_rows");
            k.kv_dq_rows_r = L.opt(kv == KvFormat::q4 ? "kv_dq_rows_r_q4" : "kv_dq_rows_r");
            k.attn_kgf6 = L.opt("attn_kg6");
            k.attn_kgf4 = L.opt("attn_kg4");
            k.attn_kgf2 = L.opt("attn_kg2");
            k.attn_kgs6 = L.opt("attn_kgs6");
            k.attn_kgs4 = L.opt("attn_kgs4");
            k.attn_kgs2 = L.opt("attn_kgs2");
        }
        // gfx1151 (KG-3): the f16 attn_prefill_wmma (on dequantized rows) and its key-range variant
        k.attn_pws = L.opt("attn_prefill_wmma_s");
        if (k.attn_pws != nullptr) k.attn_pwf = L.opt("attn_prefill_wmma");
        // v0252-8sfp: the fast-only int4 Q.K^T pair (both or neither)
        k.attn_pws_i4 = L.opt("attn_prefill_wmma_s_i4");
        if (k.attn_pws_i4 != nullptr) k.attn_pwf_i4 = L.opt("attn_prefill_wmma_i4");
        if (k.attn_pwf_i4 == nullptr) k.attn_pws_i4 = nullptr;
        // v0252-8sattn3: the int4 Q-in-LDS + prefetch pair (both or neither)
        k.attn_pws_i4p = L.opt("attn_prefill_wmma_s_i4p");
        if (k.attn_pws_i4p != nullptr) k.attn_pwf_i4p = L.opt("attn_prefill_wmma_i4p");
        if (k.attn_pwf_i4p == nullptr) k.attn_pws_i4p = nullptr;
        // v0252-attnlat: the one-clause f16 prefill attention (opt-in, ops::attnPfxPick)
        k.attn_pfx = L.opt("attn_pfx_f16r");
        // v0252-strixc2: f16 entries for every KV format (the f16 cache, or the KG-3 f16 copy of q8 / q8h keys)
        k.attn_sx2 = L.opt("attn_sx2");
        k.attn_sx4 = L.opt("attn_sx4");
        k.attn_sx8 = L.opt("attn_sx8");
        k.attn_sxn2 = L.opt("attn_sxn2");  // v0252-attnsx
        k.attn_sxn4 = L.opt("attn_sxn4");
        k.attn_sxn8 = L.opt("attn_sxn8");
    }
    // vision: multi-section RoPE attention prep (same KV-format choice as attn_prep)
    k.attn_prep_m = L.opt(kv == KvFormat::q8v ? "attn_prep_m_q8v" : kv == KvFormat::q8h ? "attn_prep_m_q8h" : kv == KvFormat::q8 ? "attn_prep_m_q8" : kv == KvFormat::q4 ? "attn_prep_m_q4" : "attn_prep_m");
    k.set_rpos = L.opt("set_rpos");
}

void loadMoe(MoeKernels& k, const Loader& L) {
    struct Named {
        Function MoeKernels::*f;
        const char* name;
    };
    static constexpr Named required[] = {
        {&KernelTable::moe_logits_f32, "moe_logits_f32"},
        {&KernelTable::moe_topk, "moe_topk"},
        {&KernelTable::moe_route, "moe_route"},
        {&KernelTable::moe_gather_f16, "moe_gather_f16"},
        {&KernelTable::moe_act_f16, "moe_act_f16"},
        {&KernelTable::moe_combine, "moe_combine"},
    };
    for (const Named& n : required) k.*(n.f) = L.req(n.name);
    for (QType t : {QType::q4_k, QType::q5_k, QType::q6_k, QType::q8_0, QType::iq4_xs, QType::iq4_nl, QType::q3_k,
                    QType::iq3_s}) {
        const std::string s = sfx(t);
        k.moe_gu[ti(t)] = L.req("moe_gu_" + s);
        k.moe_down[ti(t)] = L.req("moe_down_" + s);
        k.gemm_moe[ti(t)] = L.req("gemm_moe_" + s);
        k.gemm_moe32[ti(t)] = L.req("gemm_moe32_" + s);
        k.gemm_moe32r[ti(t)] = L.opt("gemm_moe32r_" + s);
        k.gemm_moegu[ti(t)] = L.opt("gemm_moegu_" + s);
    }
    k.moe_tiles = L.opt("moe_tiles");
    // feat026-router (both code objects: v0251-a11port the 8060S default, v0252-c5port the R9700 default;
    // numerics::Flags::moe_rfuse)
    k.moe_router_fused_i16 = L.opt("moe_router_fused_i16");
    k.moe_router_fused_i24 = L.opt("moe_router_fused_i24");
    {
        // routed experts, MXFP4: generic entries + whole-block decode + fp8 grouped GEMM (all optional)
        const int i = ti(QType::mxfp4);
        k.moe_gu[i] = L.opt("moe_gu_mxfp4");
        k.moe_down[i] = L.opt("moe_down_mxfp4");
        k.gemm_moe[i] = L.opt("gemm_moe_mxfp4");
        k.gemm_moe32[i] = L.opt("gemm_moe32_mxfp4");
        k.gemm_moe32r[i] = L.opt("gemm_moe32r_mxfp4");
        k.gemm_moegu[i] = L.opt("gemm_moegu_mxfp4");
        k.moe_gu_mxw = L.opt("moe_gu_mxfp4w");
        k.moe_down_mxw = L.opt("moe_down_mxfp4w");
        k.gemm8_moe = L.opt("gemm8_moe");
        k.gemm8_moe32 = L.opt("gemm8_moe32");
        k.gemm8_moeh = L.opt("gemm8_moeh");
        k.gemm8_moe32h = L.opt("gemm8_moe32h");
        k.gemm8r_moe = L.opt("gemm8r_moe");
        k.gemm8r_moe32 = L.opt("gemm8r_moe32");
        k.gemm8r_moeh = L.opt("gemm8r_moeh");
        k.gemm8r_moe32h = L.opt("gemm8r_moe32h");
        for (int i = 0; i < 7; ++i) {
            k.g8prb[i] = L.opt("g8prb_" + std::to_string(MoeKernels::kG8Prb[i]));
            k.g8prbf[i] = L.opt("g8prbf_" + std::to_string(MoeKernels::kG8Prb[i]));
        }
        k.gemmr_moegu = L.opt("gemmr_moegu_mxfp4");
        k.gemmr_moegu32 = L.opt("gemmr_moegu32_mxfp4");
        k.gemmr_moedn = L.opt("gemmr_moedn_mxfp4");
        k.gemmr_moedn32 = L.opt("gemmr_moedn32_mxfp4");
        k.gemmr_moegu_q8 = L.opt("gemmr_moegu_q8_0");  // v0252-qwen4-shared c1 (gfx1201)
        k.gemmr_moegu32_q8 = L.opt("gemmr_moegu32_q8_0");
        k.gemmr_moedn_q8 = L.opt("gemmr_moedn_q8_0");
        k.gemmr_moedn32_q8 = L.opt("gemmr_moedn32_q8_0");
        k.moe_gather_fp8 = L.opt("moe_gather_fp8");
    }
    // feat026-moep (gfx1151 code object only; all optional; v0251-a7port: kMoepDefault is the gfx1151 default)
    for (int v = 0; v < kMoepGuN; ++v) k.moep_gu[v] = L.opt(std::string("gemm_moepgu_") + kMoepGu[v].name + "_mxfp4");
    for (int v = 0; v < kMoepDnN; ++v) {
        k.moep_dn[v] = L.opt(std::string("gemm_moepdn_") + kMoepDn[v].name + "_mxfp4");
        k.moep_dc[v] = L.opt(std::string("gemm_moepdc_") + kMoepDn[v].name + "_mxfp4");
        k.moep_dh[v] = L.opt(std::string("gemm_moepdh_") + kMoepDn[v].name + "_mxfp4");
        k.moep_dhc[v] = L.opt(std::string("gemm_moepdhc_") + kMoepDn[v].name + "_mxfp4");
        k.moep_da[v] = L.opt(std::string("gemm_moepda_") + kMoepDn[v].name + "_mxfp4");
        // v0252-8smoe2 (C / E; opt-in twins, same bits)
        k.moep_dhs[v] = L.opt(std::string("gemm_moepdhs_") + kMoepDn[v].name + "_mxfp4");
        k.moep_fq_dn[v] = L.opt(std::string("gemm_moepfqdn_") + kMoepDn[v].name + "_mxfp4");
        k.moep_fq_dh[v] = L.opt(std::string("gemm_moepfqdh_") + kMoepDn[v].name + "_mxfp4");
        k.moep_fq_dhs[v] = L.opt(std::string("gemm_moepfqdhs_") + kMoepDn[v].name + "_mxfp4");
        k.moep_fq_da[v] = L.opt(std::string("gemm_moepfqda_") + kMoepDn[v].name + "_mxfp4");
        k.moep_di[v] = L.opt(std::string("gemm_moepdi_") + kMoepDn[v].name + "_mxfp4");  // v0252-8sdet (COMB 6)
        k.moep_fq_di[v] = L.opt(std::string("gemm_moepfqdi_") + kMoepDn[v].name + "_mxfp4");  // v0252-8sdet round 3 (COMB 6, fq twin)
    }
    k.moe_fix_zero = L.opt("moe_fix_zero");  // v0252-8sdet (COMB 6)
    // v0252-qwen4-prefill c5 (gfx1151, optional): the Q8_0 expert twins of the moep GEMMs
    for (int v = 0; v < kMoepGuN; ++v) k.moep_gu_q8[v] = L.opt(std::string("gemm_moepgu_") + kMoepGu[v].name + "_q8_0");
    for (int v = 0; v < kMoepDnN; ++v) {
        k.moep_dn_q8[v] = L.opt(std::string("gemm_moepdn_") + kMoepDn[v].name + "_q8_0");
        k.moep_dh_q8[v] = L.opt(std::string("gemm_moepdh_") + kMoepDn[v].name + "_q8_0");
    }
    for (int v = 0; v < kMoepGuN; ++v) k.moep_fq_gu[v] = L.opt(std::string("gemm_moepfqgu_") + kMoepGu[v].name + "_mxfp4");  // v0252-8smoe2 (E)
    k.moe_combine4 = L.opt("moe_combine4");
    k.moe_combine4h = L.opt("moe_combine4h");
    // v0252-f5 moeskip (fast; all optional): routing / grouping / combine twins (both code objects), the generic MXFP4 decode
    // twins (both), the whole-block twins (gfx1201), the 64-token list and float4 combine twins (gfx1151)
    k.moe_topk_skip = L.opt("moe_topk_skip");
    k.moe_skip_apply = L.opt("moe_skip_apply");
    k.moe_route_skip = L.opt("moe_route_skip");
    k.moe_combine_skip = L.opt("moe_combine_skip");
    k.moe_gu_skip_mx = L.opt("moe_gu_skip_mxfp4");
    k.moe_down_skip_mx = L.opt("moe_down_skip_mxfp4");
    k.moe_gu_skip_mxw = L.opt("moe_gu_skip_mxfp4w");
    k.moe_down_skip_mxw = L.opt("moe_down_skip_mxfp4w");
    k.moe_tiles_skip = L.opt("moe_tiles_skip");
    k.moe_combine4_skip = L.opt("moe_combine4_skip");
    for (QType t : {QType::q4_k, QType::q5_k, QType::q6_k, QType::q8_0, QType::iq4_xs, QType::iq4_nl, QType::q3_k, QType::iq3_s,
                    QType::mxfp4}) {
        k.moe_gu_f[ti(t)] = L.opt(std::string("moe_gu_f_") + sfx(t));
        k.moe_down_f[ti(t)] = L.opt(std::string("moe_down_f_") + sfx(t));
    }
    // v0252-c3port (feat026-moedec; gfx1201 code object only, null on gfx1151): fused precise MoE decode launch
    k.moe_gus_f = L.opt("moe_gus_f_mxfp4");
    k.moe_gus2_f = L.opt("moe_gus2_f_mxfp4");
}

void loadDeltaNet(DeltaNetKernels& k, const Loader& L) {
    struct Named {
        Function DeltaNetKernels::*f;
        const char* name;
    };
    static constexpr Named required[] = {
        {&KernelTable::gdn_conv_seq, "gdn_conv_seq"},
        {&KernelTable::gdn_gates, "gdn_gates"},
        {&KernelTable::gdn_seq_128, "gdn_seq_128"},
        {&KernelTable::gdn_gated_norm, "gdn_gated_norm"},
        {&KernelTable::gdn_chunk_prep, "gdn_chunk_prep"},
        {&KernelTable::gdn_chunk_scan, "gdn_chunk_scan"},
        {&KernelTable::gdn_conv_par, "gdn_conv_par"},
        {&KernelTable::gdn_conv_state, "gdn_conv_state"},
        {&KernelTable::gdn_ab_q8_0, "gdn_ab_q8_0"},
        {&KernelTable::gdn_conv_l2, "gdn_conv_l2"},
        {&KernelTable::gdn_step_norm, "gdn_step_norm"},
    };
    for (const Named& n : required) k.*(n.f) = L.req(n.name);
    for (QType t : {QType::q4_k, QType::q5_k, QType::q6_k, QType::q8_0, QType::iq4_xs, QType::iq4_nl, QType::q3_k,
                    QType::iq3_s}) {
        const std::string s = sfx(t);
        k.gdn_ab[ti(t)] = L.req("gdn_ab_" + s);
        k.gdn_abconv[ti(t)] = L.opt("gdn_abconv_" + s);
        k.gdn_abconv_sel[ti(t)] = L.opt("gdn_abconv_sel_" + s);  // v0252-e1s8 round 2
        k.gdn_abconv_rep[ti(t)] = L.opt("gdn_abconv_rep_" + s);  // v0252-gdnrep
    }
    static constexpr Named optional[] = {
        {&KernelTable::gdn_wprep, "gdn_wprep"},
        {&KernelTable::gdn_wscan8, "gdn_wscan8"},
        {&KernelTable::gdn_sx_prep, "gdn_sx_prep"},
        {&KernelTable::gdn_sx_scan, "gdn_sx_scan"},
        {&KernelTable::gdn_gates_ba, "gdn_gates_ba"},
        {&KernelTable::gdn_conv_l2_sel, "gdn_conv_l2_sel"},      // v0252-e1s8 round 2 (gfx1151)
        {&KernelTable::gdn_step_norm_sel, "gdn_step_norm_sel"},  // v0252-e1s8 round 2 (gfx1151)
        {&KernelTable::gdn_conv_l2_rep, "gdn_conv_l2_rep"},      // v0252-gdnrep (gfx1151)
        {&KernelTable::gdn_step_norm_rep, "gdn_step_norm_rep"},  // v0252-gdnrep (gfx1151)
        {&KernelTable::gdn_gated_norm_sg, "gdn_gated_norm_sg"},        // v0252-qwen4-gdn / -r97up: sigmoid-gate twins (sel / rep: gfx1151 only)
        {&KernelTable::gated_norm_x16_sg, "gated_norm_x16_sg"},
        {&KernelTable::gated_norm_x16h_sg, "gated_norm_x16h_sg"},
        {&KernelTable::gdn_step_norm_sg, "gdn_step_norm_sg"},
        {&KernelTable::gdn_step_norm_sel_sg, "gdn_step_norm_sel_sg"},
        {&KernelTable::gdn_step_norm_rep_sg, "gdn_step_norm_rep_sg"},
        {&KernelTable::gdn_chunk_prep_s16, "gdn_chunk_prep_s16"},  // v0252-qwen4-gdnpf c2 (gfx1151)
        {&KernelTable::gdn_chunk_prep_t, "gdn_chunk_prep_t"},      // v0252-qwen4-gdnpf c6 (gfx1151)
        {&KernelTable::gdn_sx_scan_c1, "gdn_sx_scan_c1"},          // v0252-qwen4-8sgdnsc (gfx1151): column-split scan
        {&KernelTable::gdn_sx_scan_c2, "gdn_sx_scan_c2"},
        {&KernelTable::gdn_sx_scan_c4, "gdn_sx_scan_c4"},
        {&KernelTable::gdn_sx_scan_c8, "gdn_sx_scan_c8"},
        {&KernelTable::gdn_sx_scan_r, "gdn_sx_scan_r"},    // v0252-qwen4-8sgdnsc round 2 (gfx1151): spill-trimmed scan
        {&KernelTable::gdn_sx_scan_rv, "gdn_sx_scan_rv"},
    };
    for (const Named& n : optional) k.*(n.f) = L.opt(n.name);
    {
        const int i = ti(QType::mxfp4);
        k.gdn_ab[i] = L.opt("gdn_ab_mxfp4");
        k.gdn_abconv[i] = L.opt("gdn_abconv_mxfp4");
        k.gdn_abconv_sel[i] = L.opt("gdn_abconv_sel_mxfp4");  // v0252-e1s8 round 2
        k.gdn_abconv_rep[i] = L.opt("gdn_abconv_rep_mxfp4");  // v0252-gdnrep
        static constexpr Named mx[] = {
            {&KernelTable::gdn_conv_l2n, "gdn_conv_l2n"},
            {&KernelTable::gdn_conv_l2n_h, "gdn_conv_l2n_h"},
            {&KernelTable::gdn_conv_state_h, "gdn_conv_state_h"},
        };
        for (const Named& n : mx) k.*(n.f) = L.opt(n.name);
    }
}

void loadMisc(MiscKernels& k, const Loader& L) {
    constexpr QType base_types[] = {QType::f32, QType::f16, QType::q8_0, QType::q3_k, QType::q4_k,
                                    QType::q5_k, QType::q6_k, QType::iq4_nl, QType::iq3_s, QType::iq4_xs};
    for (QType t : base_types) k.get_rows[ti(t)] = L.req("get_rows_" + sfx(t));
    struct Named {
        Function MiscKernels::*f;
        const char* name;
    };
    static constexpr Named required[] = {
        {&KernelTable::rmsnorm, "rmsnorm"},
        {&KernelTable::l2norm, "l2norm"},
        {&KernelTable::add_inplace, "add_inplace"},
        {&KernelTable::silu_mul, "silu_mul"},
        {&KernelTable::argmax, "argmax"},
        {&KernelTable::rmsnorm_q8, "rmsnorm_q8"},
        {&KernelTable::silu_mul_q8, "silu_mul_q8"},
        {&KernelTable::requant_q6k_q4k, "requant_q6k_q4k"},
        {&KernelTable::set_tokens, "set_tokens"},
        {&KernelTable::argmax_rows, "argmax_rows"},
        {&KernelTable::argmax_prob, "argmax_prob"},
        {&KernelTable::draft_pick, "draft_pick"},
        {&KernelTable::set_rows, "set_rows"},
        {&KernelTable::rmsnorm_q8_rows, "rmsnorm_q8_rows"},
        {&KernelTable::argmax_rows_to, "argmax_rows_to"},
        {&KernelTable::draft_pick_rows, "draft_pick_rows"},
    };
    for (const Named& n : required) k.*(n.f) = L.req(n.name);
    static constexpr Named optional[] = {
        {&KernelTable::requant_q6k_d2, "requant_q6k_d2"},
        {&KernelTable::requant_q80_q4k, "requant_q80_q4k"},
        {&KernelTable::rmsnorm_x8, "rmsnorm_x8"},
        {&KernelTable::rmsnorm_x16, "rmsnorm_x16"},
        {&KernelTable::silu_mul_x8, "silu_mul_x8"},
        {&KernelTable::silu_mul_x16, "silu_mul_x16"},
        {&KernelTable::gated_norm_x8, "gated_norm_x8"},
        {&KernelTable::gated_norm_x16, "gated_norm_x16"},
        {&KernelTable::topk_rows, "topk_rows"},
        {&KernelTable::draft_sample_rows, "draft_sample_rows"},
        {&KernelTable::argmax_rank_rows_to, "argmax_rank_rows_to"},  // v0252-f1
        {&KernelTable::silu_mul_x8w, "silu_mul_x8w"},                // v0252-silu (gfx1201 only)
        {&KernelTable::silu_mul_x8w4, "silu_mul_x8w4"},
        {&KernelTable::spec_accept_rows, "spec_accept_rows"},  // v0252-e1p1 (feat026-acc; null: host accept)
        {&KernelTable::set_rows_dp, "set_rows_dp"},                // v0252-e1p1b (E1 device inputs; null: no E1 path)
        {&KernelTable::rmsnorm_q8_rows_dv, "rmsnorm_q8_rows_dv"},  // v0252-e1p1b
        {&KernelTable::spec_accept_relax_rows, "spec_accept_relax_rows"},  // v0252-e1fast (gfx1151 only)
        {&KernelTable::argmax_rows_to_mb, "argmax_rows_to_mb"},  // v0252-f1arg (gfx1201 only)
        {&KernelTable::argmax_rank_rows_to_mb, "argmax_rank_rows_to_mb"},  // v0252-f1arg (gfx1201 only)
        {&KernelTable::hc_comb_norm, "hc_comb_norm"},  // v0252-qwen4-hcgpu / -r97up (both sets): qwen4exp hyper-connection kernels
        {&KernelTable::hc_lo, "hc_lo"},
        {&KernelTable::hc_gate_mean, "hc_gate_mean"},
        {&KernelTable::qsa_kstore, "qsa_kstore"},  // v0252-qwen4-sparse / -r97qsa (both sets): qwen4exp QSA past the dense limit
        {&KernelTable::qsa_kpool, "qsa_kpool"},
        {&KernelTable::qsa_score, "qsa_score"},
        {&KernelTable::qsa_topk, "qsa_topk"},
        {&KernelTable::hc_comb_norm_h, "hc_comb_norm_h"},  // v0252-qwen4-prefill (gfx1151 only): + the f16 norm for the down GEMM
        {&KernelTable::hc_up_gm_q8_0, "hc_up_gm_q8_0"},  // v0252-qwen4-prefill c4 (gfx1151 only): up GEMM + gate-mean epilogue
        {&KernelTable::ple_gate_x, "ple_gate_x"},  // v0252-qwen4-pledev (both sets): qwen4exp PLE injection of a prefill
        {&KernelTable::ple_conv_inject, "ple_conv_inject"},
        {&KernelTable::ple_gate_xp, "ple_gate_xp"},  // v0252-qwen4-pleg (both sets since v0252-qwen4-r97pleg): parallel ple_gate_x (flag ple_gatep)
        {&KernelTable::ple_gate_xs, "ple_gate_xs"},  // v0252-qwen4-r97pleg (gfx1201 only): ple_gate_x's bits, coalesced (flag ple_gates)
        {&KernelTable::hc_down_ps_q8_0, "hc_down_ps_q8_0"},  // v0252-qwen4-hcfuse (both sets): HC down split-K GEMM + lo
        {&KernelTable::hc_lo_ps, "hc_lo_ps"},
        {&KernelTable::hc_comb_norm_v4, "hc_comb_norm_v4"},  // v0252-qwen4-hcfuse (both sets): float4 hc_comb_norm (balance / fast prefill)
        {&KernelTable::hc_up_gm2_q8_0, "hc_up_gm2_q8_0"},  // v0252-qwen4-hcfuse c4 (both sets; gm2b gfx1151 only): HC up GEMM + gate mean in registers
        {&KernelTable::hc_up_gm2b_q8_0, "hc_up_gm2b_q8_0"},
        {&KernelTable::hc_up_gm2v_q8_0, "hc_up_gm2v_q8_0"},  // v0252-qwen4-r97hcup (gfx1201 only): float4 gate-mean epilogue
        {&KernelTable::hc_comb_norm_v4xh, "hc_comb_norm_v4xh"},  // v0252-qwen4-r97up16 (gfx1201 only): norm -> res + f16 xn only
        {&KernelTable::hc_up_gm2vh_q8_0, "hc_up_gm2vh_q8_0"},  // v0252-qwen4-r97up16 (gfx1201 only): up epilogue reads the f16 xn
        {&KernelTable::hc_up_gm_q8_0h, "hc_up_gm_q8_0h"},
        {&KernelTable::hc_comb_norm_v4xt, "hc_comb_norm_v4xt"},  // v0252-qwen4-8hcn (gfx1151 only): hc_comb_norm_v4xh token-major (same bits)  // v0252-qwen4-xnh8s (gfx1151 only): hc_up_gm_q8_0 reading the f16 xn
        {&KernelTable::hc_dnr_q8_0, "hc_dnr_q8_0"},  // v0252-qwen4-r97hcdn / -r97hcgap (gfx1201 only): split-K HC down GEMM (WHIRL_HC_DNR)
        {&KernelTable::hc_dnr64_q8_0, "hc_dnr64_q8_0"},
        {&KernelTable::hc_dnr_f16, "hc_dnr_f16"},  // v0252-qwen4-r97hcgap: f16-weight twin (WHIRL_HC_DNR "<S>f", after dequant_f16)
        {&KernelTable::hc_up_gmv_q8_0, "hc_up_gmv_q8_0"},  // v0252-qwen4-8shcup (gfx1151 only): hc_up_gm_q8_0, float4 epilogue
        {&KernelTable::hc_up_gmv_q8_0h, "hc_up_gmv_q8_0h"},  // v0252-qwen4-8shcup (gfx1151 only): hc_up_gm_q8_0h, float4 epilogue
    };
    for (const Named& n : optional) k.*(n.f) = L.opt(n.name);
    {
        // v0252-qwen4-8shcupo (gfx1151 only): hc_up_gmv_q8_0h with less LDS (flag hc_upocc8s, WHIRL_HC_UPOCC8S)
        static constexpr const char* go[4] = {"hc_up_gmo1_q8_0h", "hc_up_gmo2_q8_0h", "hc_up_gmo3_q8_0h", "hc_up_gmo4_q8_0h"};
        for (int i = 0; i < 4; ++i) k.hc_up_gmo_q8_0h[i] = L.opt(go[i]);
    }
    {
        static constexpr const char* qa[4] = {"qsa_attn", "qsa_attn_q8", "qsa_attn_q8v", "qsa_attn_q4"};  // v0252-qwen4-sparse
        for (int i = 0; i < 4; ++i) k.qsa_attn[i] = L.opt(qa[i]);
        k.qsa_vis = L.opt("qsa_vis");  // v0252-qwen4-qsagpu
        static constexpr const char* sm[3] = {"qsa_sxm2", "qsa_sxm4", "qsa_sxm8"};
        for (int i = 0; i < 3; ++i) k.qsa_sxm[i] = L.opt(sm[i]);
        // v0252-qwen4-r97qsa: the gfx1201 set has no attn_sx; its WMMA form is qsa_kgm<NP> (attn_kgv + the vis mask, same
        // arguments, grid (ceil(n / 16), heads / NP), block 64 * NP; Context::qsaWmmaPick / qsaSparseAttn pick NP and grid
        // by arch) in slots 0 / 1 (NP 2 / 4); slot 2 stays null there
        static constexpr const char* km[2] = {"qsa_kgm2", "qsa_kgm4"};
        for (int i = 0; i < 2; ++i)
            if (k.qsa_sxm[i] == nullptr) k.qsa_sxm[i] = L.opt(km[i]);
    }
    k.copy_rows_map = L.opt("copy_rows_map");
    k.dflash_conv = L.opt("dflash_conv");
    k.dflash_topk = L.opt("dflash_topk");
    k.dflash_lattice = L.opt("dflash_lattice");
    k.dflash_walk = L.opt("dflash_walk");
    k.dflash_attn = L.opt("dflash_attn");
    k.dflash_attn_long = L.opt("dflash_attn_long");
    k.get_rows[ti(QType::mxfp4)] = L.opt("get_rows_mxfp4");
    static constexpr Named mx[] = {
        {&KernelTable::silu_mul_x8h, "silu_mul_x8h"},
        {&KernelTable::gated_norm_x8h, "gated_norm_x8h"},
        {&KernelTable::silu_mul_x16h, "silu_mul_x16h"},
        {&KernelTable::gated_norm_x16h, "gated_norm_x16h"},
        {&KernelTable::rmsnorm_x8t, "rmsnorm_x8t"},
        {&KernelTable::rmsnorm_x8h16, "rmsnorm_x8h16"},
        {&KernelTable::rmsnorm_x8h16t, "rmsnorm_x8h16t"},
        {&KernelTable::silu_mul_x8t, "silu_mul_x8t"},
        {&KernelTable::silu_mul_x8ht, "silu_mul_x8ht"},
        {&KernelTable::gated_norm_x8t, "gated_norm_x8t"},
        {&KernelTable::gated_norm_x8ht, "gated_norm_x8ht"},
    };
    for (const Named& n : mx) k.*(n.f) = L.opt(n.name);
}

}  // namespace

KernelTable KernelTable::load(const hip::Module& m, KvFormat kv) {
    const Loader L{m};
    KernelTable k;
    k.caps = Caps::probe(m);
    if (!k.caps.supports(kv))
        throw std::invalid_argument(std::string("kernels: this GPU's code object has no ") + (kv == KvFormat::q8v ? "q8v" : kv == KvFormat::q4 ? "q4" : "q8h") +
                                    " KV kernels");
    loadMatmul(k, L);
    loadAttn(k, L, kv);
    loadMoe(k, L);
    loadDeltaNet(k, L);
    loadMisc(k, L);
    return k;
}

static void checkNt(int nt) {
    if (nt < 2 || nt > kMaxSmallBatch) throw std::out_of_range("kernels: token count must be 2..16");
}

Function MatmulKernels::gemvqNt(QType t, int nt, bool grouped) const {
    checkNt(nt);
    return (grouped ? gemvq_nt_g : gemvq_nt)[nt - 2][ti(t)];
}
Function MatmulKernels::gemvqMr(QType t, int nt, int r, bool grouped) const {
    checkNt(nt);
    if (r != 2 && r != 4) throw std::out_of_range("kernels: multi-row R must be 2 or 4");
    return (grouped ? gemvq_mr_g : gemvq_mr)[r / 2 - 1][nt - 2][ti(t)];
}
Function MatmulKernels::gemvK(int nt, int v, bool grouped) const {
    checkNt(nt);
    if (v < 1 || v >= kNGemvk) throw std::out_of_range("kernels: gemvk variant must be 1..9");
    return (grouped ? gemvk_g : gemvk)[static_cast<std::size_t>(v)][static_cast<std::size_t>(nt - 2)];
}
Function MatmulKernels::gemvW(QType t, int nt, int v, bool grouped) const {
    checkNt(nt);
    if (v < 1 || v >= kNGemvw) throw std::out_of_range("kernels: gemvw variant must be 1..8");
    return (grouped ? gemvw_g : gemvw)[v][nt - 2][ti(t)];
}

}  // namespace whirl::kernels
