// Matmul kernel choice (ARCH-1 K-1), see matmul.h. Moved from src/model/forward.cpp (Model::matmulPath,
// floatGemvN, gemvKernels, gemvLaunch); the choices and grids are the same, pinned by the K-0 launch tables.
// SPDX-License-Identifier: Apache-2.0

#include "whirl/ops/matmul.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace whirl::ops {

namespace {
constexpr std::size_t ti(GgmlType t) { return static_cast<std::size_t>(t); }
constexpr Dim3 D(std::uint64_t x) { return Dim3{static_cast<unsigned>(x), 1, 1}; }
}  // namespace

const char* bitClassName(BitClass b) {
    switch (b) {
        case BitClass::q8_row: return "q8_row";
        case BitClass::f32_row: return "f32_row";
        case BitClass::f16_gemm: return "f16_gemm";
        case BitClass::fp8_gemm: return "fp8_gemm";
    }
    return "?";
}

BitClass bitClassOf(MatmulPath p) {
    switch (p) {
        case MatmulPath::gemvq: return BitClass::q8_row;
        case MatmulPath::gemv1:
        case MatmulPath::float_gemv: return BitClass::f32_row;
        case MatmulPath::gemm_fp8: return BitClass::fp8_gemm;
        case MatmulPath::gemm_f16: return BitClass::f16_gemm;
    }
    return BitClass::f16_gemm;
}

bool floatGemvN(const MatShape& w, std::uint32_t n, std::uint32_t gv_max, const kernels::MatmulKernels& k) {
    const std::size_t t = ti(w.ty);
    return n >= 2 && n <= gv_max && (w.ty == GgmlType::f32 || w.ty == GgmlType::f16) && k.gemvq[t] == nullptr && k.gemv1[t] != nullptr;
}

// Candidates in order of preference, each with its class; precise decode / verify rows (prec_dec, n <= gv_max)
// skip every candidate outside the precise class, so they always reach the f16 GEMM.
MatmulPath chooseMatmulPath(const MatShape& w, std::uint32_t n, const MatmulFlags& f, const kernels::MatmulKernels& k) {
    const std::size_t t = ti(w.ty);
    auto allowed = [&](MatmulPath p) { return preciseAllows(bitClassOf(p), f.prec_dec, n, f.gv_max); };
    if (allowed(MatmulPath::gemvq) && n <= f.gv_max && k.gemvq[t] != nullptr && !f.float_gemv) return MatmulPath::gemvq;
    if (allowed(MatmulPath::gemv1) && n == 1) return MatmulPath::gemv1;
    if (allowed(MatmulPath::float_gemv) && floatGemvN(w, n, f.gv_max, k)) return MatmulPath::float_gemv;
    if (allowed(MatmulPath::gemm_fp8) && f.fp8_prefill && (f.fp8_mask & f.mm_class) != 0 && w.ty == GgmlType::mxfp4 && w.has_ref &&
        k.gemm8[0] != nullptr)
        return MatmulPath::gemm_fp8;
    return MatmulPath::gemm_f16;
}

std::uint32_t gvNmax(GgmlType ty, std::uint32_t gv_nmax_override) {
    if (gv_nmax_override != 0) return gv_nmax_override;
    return ty == GgmlType::mxfp4 ? 13 : 11;
}

// n <= 16: the one-token / multi-token int8 GEMV, its int8-WMMA (gemvw) or multi-row (gemvq_mr) variant from the
// tuned tables, grouped over the matrices through the "g" twin when the group fits gvNmax. Every variant computes
// each token row as the one-token gemvq does (class q8_row), so the tables only move speed.
GemvPlan chooseGemvTile(const MatShape* mats, std::size_t n_mats, std::uint32_t n, const kernels::MatmulKernels& k, const GemvTune& tn) {
    if (n_mats < 1 || n_mats > 3 || n < 1 || n > static_cast<std::uint32_t>(kernels::kMaxSmallBatch))
        throw std::invalid_argument("ops::chooseGemvTile: 1..3 matrices and 1..16 rows");
    const MatShape& w = mats[0];
    const std::size_t t = ti(w.ty);
    Function f = n == 1 ? k.gemvq[t] : k.gemvq_nt[n - 2][t];
    Function fg = n == 1 ? nullptr : k.gemvq_nt_g[n - 2][t];
    std::uint32_t rows_per_block = 8;
    const std::uint8_t wv = n < 2 ? 0 : (w.ty == GgmlType::q6_k && w.head) ? (*tn.gemv_w_head)[n] : (*tn.gemv_w)[t % kernels::kNTypes][n];
    const Function wf = wv > 0 ? k.gemvw[wv][n - 2][t] : nullptr;
    if (wf != nullptr) {
        f = wf;
        fg = k.gemvw_g[wv][n - 2][t];
        rows_per_block = static_cast<std::uint32_t>(kernels::kGemvwRows[wv]);
    } else if (n >= 2 && (*tn.gemv_r)[n] > 1) {
        const Function mr = k.gemvq_mr[(*tn.gemv_r)[n] / 2 - 1][n - 2][t];
        if (mr != nullptr) {
            f = mr;
            fg = k.gemvq_mr_g[(*tn.gemv_r)[n] / 2 - 1][n - 2][t];
            rows_per_block = 8 * static_cast<std::uint32_t>((*tn.gemv_r)[n]);
        }
    }
    // feat026-ggemv: opt-in gfx1151 gemvk (same bits per row and token as gemvq; only where the code object has it)
    if (wf == nullptr && n >= 2 && n <= static_cast<std::uint32_t>(kernels::kGemvkMaxNt) && w.ty == GgmlType::mxfp4 &&
        tn.gemv_k != nullptr && (*tn.gemv_k)[n] != 0) {
        std::uint32_t total_rows = 0;
        for (std::size_t si = 0; si < n_mats; ++si) total_rows += mats[si].nrows;
        const std::uint8_t sel = (*tn.gemv_k)[n];
        const std::uint8_t v = sel == kGemvkAuto ? gemvkAuto(w.ncols, total_rows) : sel;
        if (v >= 1 && v < kernels::kNGemvk && k.gemvk[v][n - 2] != nullptr) {
            f = k.gemvk[v][n - 2];
            fg = k.gemvk_g[v][n - 2];
            rows_per_block = static_cast<std::uint32_t>(kernels::gemvkRows(v));
        }
    }
    GemvPlan p;
    // v0252-qwen4-gemvq: one-token Q8_0 variant by launch size (same GvArgs ABI; gqu / gqw same bits, gqk summation order)
    if (n == 1 && w.ty == GgmlType::q8_0 && (tn.qw_big != 0 || tn.qw_small != 0)) {
        std::uint32_t total_rows = 0;
        bool fit = true;
        for (std::size_t si = 0; si < n_mats; ++si) {
            total_rows += mats[si].nrows;
            fit = fit && mats[si].ncols % 256 == 0 && mats[si].row_bytes % 16 == 0;
        }
        const std::uint8_t v = total_rows >= tn.qw_rows ? tn.qw_big : tn.qw_small;
        if (fit && v >= 1 && v < k.gemvqw.size() && k.gemvqw[v] != nullptr) {
            f = k.gemvqw[v];
            rows_per_block = kernels::kGemvqwRows[v];
            p.block = Dim3{kernels::kGemvqwThreads[v], 1, 1};
        }
    }
    // one-token entries always take GvArgs (gv_grp); a multi-token group takes the twin
    const bool twin = n >= 2 && n_mats > 1 && fg != nullptr && n <= gvNmax(w.ty, tn.gv_nmax_override);
    if (twin) f = fg;
    p.f = f;
    p.rows_per_block = rows_per_block;
    p.grouped = (k.gv_grp && n == 1) || twin;
    if (p.grouped) {
        std::uint32_t nb = 0;
        for (std::size_t si = 0; si < n_mats; ++si) nb += (mats[si].nrows + rows_per_block - 1) / rows_per_block;
        p.grid[0] = D(nb);
    } else {
        for (std::size_t si = 0; si < n_mats; ++si) p.grid[si] = D((mats[si].nrows + rows_per_block - 1) / rows_per_block);
    }
    return p;
}

std::uint8_t gemvkAuto(std::uint32_t ncols, std::uint32_t total_rows) {
    const std::uint32_t nsb = ncols / 256;
    std::uint32_t kw = 0;
    for (std::uint32_t c : {8u, 4u, 2u})  // largest KW without idle slots and >= 4 superblocks per wave
        if (kw == 0 && nsb % c == 0 && nsb / c >= 4) kw = c;
    if (kw == 0)
        for (std::uint32_t c : {2u, 4u, 8u})  // else the most superblocks per wave without idle slots
            if (kw == 0 && nsb % c == 0) kw = c;
    if (kw == 0) {  // else the least idle: waste = KW * ceil(nsb / KW) - nsb
        std::uint32_t best = ~0u;
        for (std::uint32_t c : {2u, 4u, 8u}) {
            const std::uint32_t waste = c * ((nsb + c - 1) / c) - nsb;
            if (waste < best) best = waste, kw = c;
        }
    }
    while (kw < 8 && (total_rows + 16 * (8 / kw) - 1) / (16 * (8 / kw)) < 80) kw *= 2;
    return kw == 8 ? 6 : kw == 4 ? 2 : 4;
}

GemvWide chooseGemvWide(const MatShape& w0, std::size_t n_mats, const kernels::MatmulKernels& k, bool head_gemvx) {
    const std::size_t t = ti(w0.ty);
    if (k.gemvx[t] != nullptr && (!w0.head || head_gemvx)) return GemvWide::gemvx;
    if (w0.head && w0.ty == GgmlType::q6_k && k.gemvw_head_s != nullptr && n_mats == 1) return GemvWide::head_split;
    return GemvWide::pieces;
}

Dim3 gemvxGrid(std::uint32_t nrows) { return D((nrows + 15) / 16); }
Dim3 headSplitGrid(std::uint32_t chunk_rows) { return D((chunk_rows + 31) / 32); }

// v0252-headq (matmul.h)
HeadSrc chooseHeadSrc(const HeadqProblem& p) {
    const bool ok = p.on && p.head_ty == GgmlType::q6_k && p.ncols > 0 && p.ncols % 256 == 0 && p.k_requant && p.k_gemv_q4k;
    return ok ? HeadSrc::q4k_copy : HeadSrc::model;
}

std::uint64_t headQ4kBytes(std::uint32_t nrows, std::uint32_t ncols) { return static_cast<std::uint64_t>(nrows) * (ncols / 256) * 144; }


std::size_t gemm8Cfg(std::uint32_t n) { return n <= 64 ? 3 : n <= 256 ? 1 : 0; }
std::size_t gemm8tCfg(std::uint32_t n) { return n <= 32 ? 3 : n <= 48 ? 4 : n <= 64 ? 2 : n <= 192 ? 1 : 0; }

Gemm8Plan chooseGemm8(std::uint32_t nrows, std::uint32_t n, bool out_h16, bool g8t, const kernels::MatmulKernels& k) {
    const std::size_t ci = g8t ? gemm8tCfg(n) : gemm8Cfg(n);
    const kernels::GemmCfg c = g8t ? kernels::kGemm8tCfgs[ci] : kernels::kGemm8Cfgs[ci];
    Gemm8Plan p;
    p.f = g8t ? ((out_h16 && k.gemm8th[ci] != nullptr) ? k.gemm8th[ci] : k.gemm8t[ci]) : ((out_h16 && k.gemm8h[ci] != nullptr) ? k.gemm8h[ci] : k.gemm8[ci]);
    p.grid = Dim3{static_cast<unsigned>((n + c.bn - 1) / c.bn), static_cast<unsigned>((nrows + c.bm - 1) / c.bm), 1};
    p.block = D(c.nth);
    return p;
}

// Precise rows: the small-batch WMMA GEMM on the raw quantized bytes (gemms) with the narrowest token tile that
// holds n (then the smaller row block; the larger one where the profile says so, GEMVH-2), else the tuned fused
// config (gemm_c on the quantized bytes) - never the whole-matrix dequant into w16.
std::uint32_t precChoice(const MatShape& w, std::uint32_t n, std::uint8_t tuned, const GemmFlags& f, const kernels::MatmulKernels& k) {
    const std::size_t G = kernels::kGemmCfgs.size();
    const std::size_t t = ti(w.ty);
    if (w.ty != GgmlType::f16 && w.ty != GgmlType::f32 && w.ncols % 256 == 0) {
        if (f.prec_gs >= 0 && static_cast<std::size_t>(f.prec_gs) < k.gemms.size() && k.gemms[f.prec_gs][t] != nullptr)
            return static_cast<std::uint32_t>(2 * G + f.prec_gs);
        int best = -1;
        for (std::size_t si = 0; si < k.gemms.size(); ++si) {
            if (k.gemms[si][t] == nullptr) continue;
            const kernels::GemmCfg c = k.gemms_geom[si];
            if (best < 0) {
                best = static_cast<int>(si);
                continue;
            }
            const kernels::GemmCfg b = k.gemms_geom[best];
            const bool c_fits = static_cast<std::uint32_t>(c.bn) >= n, b_fits = static_cast<std::uint32_t>(b.bn) >= n;
            if (c_fits != b_fits) {
                if (c_fits) best = static_cast<int>(si);
                continue;
            }
            // both hold n: narrower tile, then smaller row block (larger on gfx1151); neither: wider tile
            const bool tie_bigger_bm = f.gemms_tie_larger_bm;
            if (c_fits ? (c.bn < b.bn || (c.bn == b.bn && (tie_bigger_bm ? c.bm > b.bm : c.bm < b.bm))) : c.bn > b.bn) best = static_cast<int>(si);
        }
        if (best >= 0) return static_cast<std::uint32_t>(2 * G + best);
    }
    const std::uint32_t c = tuned;
    return c >= 2 * G ? 0u : static_cast<std::uint32_t>(c % G);
}

int gdnFq8Mode(const char* v) {
    if (v == nullptr) return 5;
    const std::string s(v);
    return s == "0" ? 0 : (s == "c2" || s == "1") ? 1 : s == "t2" ? 2 : s == "c2g8" ? 3 : s == "t2g8" ? 4 : 5;
}

int denseFq8Mode(const char* v) {
    if (v == nullptr || v[0] == 0) return -1;
    const std::string s(v);
    return s == "1" ? 5 : gdnFq8Mode(v);
}

namespace {
// the gemmfq8 plan of slot s (1 c2, 2 t2) with its grouped-raster twin (grp) and the c2g8x schedule twin (x); f null when
// the slot is out of range or the object lacks the slot kernel (the caller keeps its plan)
GemmPlan fq8Plan(const MatShape& w, std::uint32_t n, int s, bool grp, bool x, const kernels::MatmulKernels& k) {
    GemmPlan p;
    if (s <= 0 || static_cast<std::size_t>(s) > k.gemmfq8.size() || k.gemmfq8[static_cast<std::size_t>(s - 1)] == nullptr) return p;
    const std::size_t si = static_cast<std::size_t>(s - 1);
    const kernels::GemmCfg fc = kernels::kGemmFqCfgs[si];
    p.kind = GemmKind::gemmfq;
    // v0252-qwen4-gdnproj: the grouped-raster twin where asked for (same grid and bits)
    const Function g8 = grp ? k.gemmfq8_grp[si] : nullptr;
    p.f = g8 != nullptr ? g8 : k.gemmfq8[si];
    // v0252-qwen4-8sfq8: the c2g8 schedule twin (same tile, grid and bits) where asked for
    if (x && g8 != nullptr && si == 0 && k.gemmfq8_x != nullptr) p.f = k.gemmfq8_x;
    p.grid = Dim3{static_cast<unsigned>((n + fc.bn - 1) / fc.bn), static_cast<unsigned>((w.nrows + fc.bm - 1) / fc.bm), 1};
    p.block = D(fc.nth);
    return p;
}
int fq8ModeSlot(int mode) { return mode == 1 || mode == 3 || mode == 5 ? 1 : mode == 2 || mode == 4 ? 2 : 0; }
}  // namespace

GemmPlan chooseGemmF16(const MatShape& w, std::uint32_t n, std::uint8_t tuned, const GemmFlags& f, const kernels::MatmulKernels& k) {
    const std::size_t t = ti(w.ty);
    const std::size_t G = kernels::kGemmCfgs.size();
    GemmPlan p;
    const bool precise_rows = preciseRows(f.prec_dec, n, f.gv_max);
    // v0252-w4a4k2 (K2): the W4A4 fake-quant weight half - an MXFP4 matrix takes the dequant path through w4s_dq whatever the
    // tuned choice (GemmFlags::w4s_w); every kernel that decodes the original MXFP4 values is skipped below
    const std::array<Function, 5>& w4s_tab = f.w4s_gain != 0 ? k.w4s_dqg : k.w4s_dq;  // round 3: the gain twins
    const Function w4s_fn = f.w4s_w > 0 && f.w4s_w <= w4s_tab.size() ? w4s_tab[f.w4s_w - 1u] : nullptr;
    const bool w4s = w4s_fn != nullptr && w.ty == GgmlType::mxfp4 && w.ncols % 256 == 0 && w.row_bytes % 8 == 0;
    if (precise_rows && n <= 32 && w.ncols % 256 == 0 && !f.out_h16 && !w4s) {
        // precise decode / verify: the decode-shaped f16 GEMM (bitwise == every choice below)
        const Function hv = n <= 16 ? k.gemvh[t] : k.gemvh2[t];
        if (f.prec_gemvh && hv != nullptr) {
            p.kind = GemmKind::gemvh;
            p.f = hv;
            p.grid = D(f.gemvh_cap != 0 ? kernels::gemvhGridCap(w.nrows, f.gemvh_cap) : (w.nrows + 15) / 16);
            p.block = D(32);
            // v0252-qwen4-r97dec: few row tiles -> the multi-wave twin (one block per tile, same bits)
            const Function hw = n <= 16 ? k.gemvhw[t] : k.gemvhw2[t];
            // n 1 only: screened for single-token decode; at n 4 one shape (256 x 8192) was slower in the kt bench
            if (hw != nullptr && n == 1 && f.gemvh_cap == 0 && (w.nrows + 15) / 16 <= f.gemvhw_max_tiles) {
                p.f = hw;
                p.grid = D((w.nrows + 15) / 16);
                p.block = D(kernels::kGemvhwThreads);
            }
            return p;
        }
    }
    // v0252-qwen4-gdnpf (GemmFlags::fq8): the gfx1151 fused-dequant Q8_0 GEMM (bitwise == dequant_f16_q8_0 + gemm_c<i>_f16
    // == every tuned Q8_0 choice: the same f16 weights in LDS, the same WMMA chain over k), any tuned choice replaced
    if (f.fq8 > 0 && w.ty == GgmlType::q8_0 && !f.out_h16 && n >= f.fdq_min && w.ncols % 64 == 0) {
        const GemmPlan q = fq8Plan(w, n, f.fq8, f.fq8_grp, f.fq8_x, k);
        if (q.f != nullptr) return q;
    }
    std::uint32_t choice = precise_rows && !w4s ? precChoice(w, n, tuned, f, k) : tuned;
    if (w4s && (choice < G || choice >= 2 * G)) choice = static_cast<std::uint32_t>(G + (choice < G ? choice : 0));
    // h16_dq: a fused quantized choice cannot write f16; its dequant twin (same bits) can
    if (f.out_h16 && f.h16_dq && choice < G && w.ty != GgmlType::f16) choice += static_cast<std::uint32_t>(G);
    const std::size_t gcfg = choice % G;
    const kernels::GemmCfg c = kernels::kGemmCfgs[gcfg];
    if (choice >= 2 * G) {
        // small-batch GEMM straight from the quantized weights (bitwise == gemm_cN)
        const std::size_t si = choice - 2 * G;
        const kernels::GemmCfg sc = k.gemms_geom[si];  // a code object may export its own geometry (gfx1151)
        p.kind = GemmKind::gemms;
        p.f = f.out_h16 ? k.gemmsh[si][t] : k.gemms[si][t];
        p.grid = Dim3{static_cast<unsigned>((n + sc.bn - 1) / sc.bn), static_cast<unsigned>((w.nrows + sc.bm - 1) / sc.bm), 1};
        p.block = D(sc.nth);
        p.y_h16 = f.out_h16;
        return p;
    }
    const bool hq_h16 = f.out_h16 && k.gemmch[gcfg] != nullptr;
    const Function hq = hq_h16 ? k.gemmhqh[t] : k.gemmhq[t];
    if (choice >= G && w.ty != GgmlType::f16 && f.gemmh_on && f.gemmhq_on && hq != nullptr && n >= gemmh_min && w.ncols % 32 == 0 && !w4s) {
        // dequant fused into the fragment-order f16 GEMM (bitwise == dequant_f16 + gemm_cN_f16)
        p.kind = GemmKind::gemmhq;
        p.f = hq;
        p.grid = Dim3{(n + gemmh_bn - 1) / gemmh_bn, (w.nrows + 127) / 128, 1};
        p.y_h16 = hq_h16;
        return p;
    }
    // v0251-a3fix: from fdq_big_min rows the slot is fdq_big (-1 = fdq): gfx1151 c2 there, t2 below (GemmFlags)
    const int fs = n >= f.fdq_big_min && f.fdq_big >= 0 ? f.fdq_big : f.fdq;
    if (choice >= G && w.ty == GgmlType::mxfp4 && fs > 0 && static_cast<std::size_t>(fs) <= k.gemmfq.size() && !f.out_h16 && !w4s &&
        n >= f.fdq_min && w.ncols % 256 == 0 && w.row_bytes % 8 == 0 && k.gemmfq[static_cast<std::size_t>(fs - 1)] != nullptr) {
        // v0251-a3port (feat026-fdq): the MXFP4 dequant fused into the f16 GEMM, gfx1151 gemmfq (bitwise == dequant_f16 +
        // gemm_c<i>_f16 for every i: same f16 weights in LDS, same WMMA chain over k)
        const std::size_t si = static_cast<std::size_t>(fs - 1);
        const kernels::GemmCfg fc = kernels::kGemmFqCfgs[si];
        p.kind = GemmKind::gemmfq;
        // v0252-8sbadopt: the slot's grouped-raster twin where GemmFlags::fq_grp has its bit (same grid and bits)
        const Function grp = ((f.fq_grp >> si) & 1u) != 0 ? k.gemmfq_grp[si] : nullptr;
        p.f = grp != nullptr ? grp : k.gemmfq[si];
        p.grid = Dim3{static_cast<unsigned>((n + fc.bn - 1) / fc.bn), static_cast<unsigned>((w.nrows + fc.bm - 1) / fc.bm), 1};
        p.block = D(fc.nth);
        return p;
    }
    // v0252-qwen4-8sdfq8 (PLAN V1-174, GemmFlags::fq8_dense): a Q8_0 dequant choice -> the fused-dequant gemmfq8 of the mode
    // (bitwise == dequant_f16_q8_0 + gemm_c<i>_f16 / gemmh_f16: the same f16 weights in LDS, the same WMMA chain over k)
    // round 3: only the shapes that won inside the forward (GemmFlags::fq8_dense_kmin / fq8_dense_rmin)
    if (f.fq8_dense > 0 && choice >= G && w.ty == GgmlType::q8_0 && !f.out_h16 && !w4s && n >= f.fdq_min && w.ncols % 64 == 0 &&
        (w.ncols >= f.fq8_dense_kmin || w.nrows >= f.fq8_dense_rmin)) {
        const GemmPlan q = fq8Plan(w, n, fq8ModeSlot(f.fq8_dense), f.fq8_dense >= 3, f.fq8_dense == 5, k);
        if (q.f != nullptr) return q;
    }
    std::uint64_t wrb = w.row_bytes;
    GgmlType wty = w.ty;
    if (choice >= G && w.ty != GgmlType::f16) {
        const std::uint64_t groups = static_cast<std::uint64_t>(w.ncols / 8) * w.nrows;
        p.dequant = true;
        p.dq = w4s ? w4s_fn : k.dequant_f16[t];  // v0252-w4a4k2: the re-quantized grid under the arm
        p.dq_gain = w4s && f.w4s_gain != 0;
        p.dq_grid = D(std::min<std::uint64_t>((groups + 255) / 256, 65535));
        wrb = static_cast<std::uint64_t>(w.ncols) * 2;
        wty = GgmlType::f16;
    }
    const bool use_ch = f.out_h16 && wty == GgmlType::f16 && k.gemmch[gcfg] != nullptr;
    const Function gf = use_ch ? k.gemmch[gcfg] : k.gemmc[gcfg][ti(wty)];
    const Function hf = use_ch ? k.gemmhh_f16 : k.gemmh_f16;
    if (f.gemmh_on && hf != nullptr && wty == GgmlType::f16 && n >= gemmh_min && w.ncols % 32 == 0 && wrb == static_cast<std::uint64_t>(w.ncols) * 2) {
        // 128 rows x 256 tokens, bitwise the same as gf
        p.kind = GemmKind::gemmh;
        p.f = hf;
        p.grid = Dim3{(n + gemmh_bn - 1) / gemmh_bn, (w.nrows + 127) / 128, 1};
        p.y_h16 = use_ch;
        // v0252-qwen4-r97gemmo: the 16-wave twin (same tile, grid and bits; 512 threads) where GemmFlags::gemmh16 asks for it,
        // round 2: only on the shapes of GemmFlags::gemmh16_rmax / gemmh16_kmin
        if (const Function h16 = use_ch ? k.gemmhh16_f16 : k.gemmh16_f16;
            f.gemmh16 && h16 != nullptr && w.nrows <= f.gemmh16_rmax && w.ncols >= f.gemmh16_kmin) {
            p.f = h16;
            p.block = D(512);
        }
    } else {
        p.kind = GemmKind::gemmc;
        p.f = gf;
        p.grid = Dim3{static_cast<unsigned>((n + c.bn - 1) / c.bn), static_cast<unsigned>((w.nrows + c.bm - 1) / c.bm), 1};
        p.block = D(c.nth);
    }
    return p;
}

// v0252-w4a4p (matmul.h): the product W4A4 iu4 GEMM selection
bool w4a4Takes(const MatShape& w, bool iu4, const kernels::MatmulKernels& k) {
    return iu4 && w.ty == GgmlType::mxfp4 && !w.head && w.ncols % 256 == 0 && w.nrows % 128 == 0 && w.nrows > 0 && k.w4q_wc != nullptr &&
           k.w4q_qx != nullptr && k.w4q_gemm != nullptr && k.w4s_gterms != nullptr;
}

// v0252-w4a4p round 2 (ops/matmul.h)
bool w4a4LutTakes(const MatShape& w, bool lut, const kernels::MatmulKernels& k) {
    return lut && w4a4Takes(w, true, k) && k.w4q_qxm != nullptr && k.w4q_gemm_m != nullptr && w.row_bytes % 8 == 0;
}

// round 2b (ops/matmul.h)
bool w4a4WideTakes(const MatShape& w, bool wide, const kernels::MatmulKernels& k) {
    return wide && w4a4LutTakes(w, true, k) && k.w4q_gemm_m2 != nullptr;
}

// round 3 (ops/matmul.h)
bool w4a4Occ8Takes(const MatShape& w, bool occ8, const kernels::MatmulKernels& k) {
    return occ8 && w4a4LutTakes(w, true, k) && k.w4q_gemm_m8 != nullptr;
}

// v0252-w4a4lut (ops/matmul.h)
bool w4a4RpipeTakes(const MatShape& w, bool rpipe, const kernels::MatmulKernels& k) {
    return rpipe && w4a4LutTakes(w, true, k) && k.w4q_gemm_mp != nullptr;
}

// v0252-w4a4k2 round 3 (matmul.h): the least-squares gains of the W4A4 fake-quant weight grids
void w4sGains(const double* num, const double* den, std::uint32_t nrows, int mode, float* out) {
    auto gain = [](double n, double d) {
        if (!(d > 0.0) || !std::isfinite(n) || !std::isfinite(d)) return 1.0f;
        const double q = n / d;
        const float g = static_cast<float>(q);
        return std::isfinite(q) && std::isfinite(g) ? g : 1.0f;
    };
    if (mode == 1) {
        double n = 0.0, d = 0.0;
        for (std::uint32_t r = 0; r < nrows; ++r) {
            n += num[r];
            d += den[r];
        }
        const float g = gain(n, d);
        for (std::uint32_t r = 0; r < nrows; ++r) out[r] = g;
        return;
    }
    for (std::uint32_t r = 0; r < nrows; ++r) out[r] = mode == 2 ? gain(num[r], den[r]) : 1.0f;
}

// v0252-pp2k2 (F1 GEMM tail split; rule and bits in matmul.h). Prior art: progress/v0252-pp2k.PRIOR_ART.md (llama.cpp picks
// one tile width per call, hipfire splits a partial grid into an interior and one guarded tail launch; here the tail goes
// to the narrower gemms kernel because the loss is the work of a 256-wide tile for <= the widest gemms tile of tokens).
GemmPieces planGemmF16(const MatShape& w, std::uint32_t n, std::uint8_t tuned, const GemmFlags& f, const kernels::MatmulKernels& k) {
    GemmPieces out;
    const GemmPlan p = chooseGemmF16(w, n, tuned, f, k);
    out.p[0] = GemmPiece{0, n, p};
    out.n = 1;
    if (!f.gemm_tail || (p.kind != GemmKind::gemmh && p.kind != GemmKind::gemmhq)) return out;
    if (p.dequant && p.dq != nullptr && (p.dq_gain || std::find(k.w4s_dq.begin(), k.w4s_dq.end(), p.dq) != k.w4s_dq.end())) return out;  // v0252-w4a4k2: the gemms tail would read the original MXFP4 bytes
    const std::uint32_t r = n % gemmh_bn;
    if (r == 0 || n < gemmh_bn) return out;
    // the tail's slot: precChoice for r rows (raw quantized bytes; none for f16 / f32 weights or ncols % 256 != 0)
    const std::size_t G = kernels::kGemmCfgs.size();
    const std::uint32_t c = precChoice(w, r, tuned, f, k);
    if (c < 2 * G) return out;
    const std::size_t si = c - 2 * G;
    const kernels::GemmCfg sc = k.gemms_geom[si];
    if (static_cast<std::uint32_t>(sc.bn) < r) return out;  // no gemms tile holds r (or WHIRL_PREC_GS forces a narrower one): the old plan
    const std::size_t t = ti(w.ty);
    const Function tf = p.y_h16 ? k.gemmsh[si][t] : k.gemms[si][t];
    if (tf == nullptr) return out;
    GemmPlan tail;
    tail.kind = GemmKind::gemms;
    tail.f = tf;
    tail.grid = Dim3{static_cast<unsigned>((r + sc.bn - 1) / sc.bn), static_cast<unsigned>((w.nrows + sc.bm - 1) / sc.bm), 1};
    tail.block = D(sc.nth);
    tail.y_h16 = p.y_h16;
    out.p[0].rows = n - r;
    out.p[0].plan.grid.x = (n - r) / gemmh_bn;
    out.p[1] = GemmPiece{n - r, r, tail};
    out.n = 2;
    return out;
}

// v0252-c3port (feat026-moedec-p25 0ae5530 forward/dispatch.cpp, as a pure rule): the plan's gemvh kernel of this type
// -> its f32-input twin; anything else (off, another kind, a grid-capped gemvh, no twin) -> null = the 0.2.5.1 path
Function gemvhF32(const GemmPlan& p, GgmlType ty, bool enabled, const GemmFlags& f, const kernels::MatmulKernels& k) {
    if (!enabled || p.kind != GemmKind::gemvh || p.f == nullptr || f.gemvh_cap != 0) return nullptr;
    const std::size_t t = ti(ty);
    if (p.f == k.gemvh[t]) return k.gemvhf[t];
    if (p.f == k.gemvh2[t]) return k.gemvhf2[t];
    return nullptr;
}

// v0252-8sdec (PLAN V1-142): rule and bits in matmul.h
GemvhGroupPlan chooseGemvhGroup(const MatShape* ws, std::size_t n_mats, std::uint32_t n, bool enabled, const MatmulFlags& mf, const GemmFlags& f,
                                const kernels::MatmulKernels& k) {
    GemvhGroupPlan out;
    if (!enabled || n_mats < 2 || n_mats > 3) return out;
    const std::size_t t = ti(ws[0].ty);
    const Function g = k.gemvhg[t];
    if (g == nullptr) return out;
    std::uint32_t base[3] = {0, 0, 0}, tiles = 0;
    for (std::size_t i = 0; i < n_mats; ++i) {
        const MatShape& w = ws[i];
        if (w.ty != ws[0].ty || w.ncols != ws[0].ncols) return out;
        if (chooseMatmulPath(w, n, mf, k) != MatmulPath::gemm_f16) return out;
        const GemmPlan p = chooseGemmF16(w, n, 0, f, k);
        if (p.kind != GemmKind::gemvh || p.f == nullptr || p.f != k.gemvh[t]) return out;
        base[i] = tiles;
        tiles += (w.nrows + 15) / 16;
    }
    out.f = g;
    out.b1 = static_cast<std::int32_t>(base[1]);
    if (n_mats == 3) out.b2 = static_cast<std::int32_t>(base[2]);
    out.tiles = tiles;
    out.grid = D(f.gemvh_cap != 0 ? kernels::gemvhGridCap(tiles * 16, f.gemvh_cap) : tiles);
    out.block = D(32);
    return out;
}

}  // namespace whirl::ops
