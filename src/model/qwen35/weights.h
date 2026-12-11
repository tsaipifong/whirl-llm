// qwen35 weights (arch025-M1, R-8a): the weight types of a Qwen3.5-family checkpoint and qwen35::Weights, the
// tensors Model::load binds (embeddings, output head, trunk layers, MTP block) and the load statistics they carry.
// SPDX-License-Identifier: Apache-2.0
//
// Model derives from Weights (include/whirl/model.h), so every reader keeps its spelling (m.layers, tok_embd, ...).
// The binding itself (file reads, MXFP4 repack, name -> field, type / kernel / shape checks) is WeightLoader
// (weight_loader.h, weights.cpp). The device memory behind the pointers stays in the Model's allocation ledger
// (Model::alloc / allocations): GDN layers allocate their recurrent state between weight uploads, and the ledger's
// order is the process's free order at teardown (alloc log, invariant I2), see progress\arch025-M1.PRIOR_ART.md.

#pragma once

#include "device/handles.h"
#include "whirl/gguf.h"
#include "whirl/hip.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace whirl::qwen35 {

using hip::DevPtr;
using gguf::GgmlType;

constexpr std::uint32_t n_types = 40;  // > every GgmlType used (mxfp4 = 39)
// Prefill GEMM autotune buckets (tune_sizes, tuneBucket: include/whirl/model.h).
constexpr std::uint32_t n_tune = 11;

struct Mat {
    DevPtr ptr = 0;
    // Prefill GEMM choice per batch bucket (tuneBucket): [0, 24) fused dequant
    // with gemm_cfgs[c]; [24, 48) dequantize to f16 first, then f16 GEMM with
    // gemm_cfgs[c - 24]; [48, 56) small-batch GEMM gemms_cfgs[c - 48].
    std::array<std::uint8_t, n_tune> tune = {};
    GgmlType ty = GgmlType::f32;
    // MXFP4 only: per-row reference exponent (u8) for the fp8 prefill GEMM.
    DevPtr ref = 0;
    std::uint32_t ncols = 0;
    std::uint32_t nrows = 0;
    std::uint64_t row_bytes = 0;
    // v0252-qwen4-fastdmx round 2 (PLAN V1-174): an MXFP4 copy of this Q8_0 matrix (0 = none; fast qwen4exp loads with
    // WHIRL_FASTDMX on, WeightLoader::mat): the same rows and cols, row bytes mxShadowRowBytes(ncols), its own per-row
    // reference exponents sx_ref. Only the GEMV range (Context::matmul / matmulGroup: n <= gvMax(), the one-token decode and
    // the MTP verify / draft widths) reads it (useShadow, shadowView); every prefill GEMM reads ptr (Q8_0) as with no copy.
    DevPtr sx = 0;
    DevPtr sx_ref = 0;
};

inline std::uint64_t mxShadowRowBytes(std::uint32_t ncols) { return static_cast<std::uint64_t>(ncols) / 32 * 17; }

// v0252-qwen4-fastdmx round 2: the matmul of n rows reads the MXFP4 copy when there is one and n is in the GEMV range
// (gv_max = Context::gvMax()); else the matrix as loaded
inline bool useShadow(const Mat& m, std::uint32_t n, std::uint32_t gv_max) { return m.sx != 0 && n >= 1 && n <= gv_max; }

// The MXFP4 copy as a plain MXFP4 matrix (no copy of its own); only valid when m.sx != 0
inline Mat shadowView(const Mat& m) {
    Mat r = m;
    r.ty = GgmlType::mxfp4;
    r.ptr = m.sx;
    r.ref = m.sx_ref;
    r.row_bytes = mxShadowRowBytes(m.ncols);
    r.sx = 0;
    r.sx_ref = 0;
    return r;
}

// v0252-qwen4-run1: rows [r0, r0 + n) of a bound matrix, for the parts of a merged qwen4exp tensor (one upload; upstream
// views the same row ranges of the one GEMM output, llama.cpp b12969 src/models/qwen4exp.cpp:687-697, 1120-1128). An
// MXFP4 matrix's per-row reference exponents move with the rows; so does a Q8_0 matrix's MXFP4 copy (v0252-qwen4-fastdmx).
inline Mat rowView(const Mat& m, std::uint32_t r0, std::uint32_t n) {
    Mat r = m;
    r.ptr = m.ptr + static_cast<std::uint64_t>(r0) * m.row_bytes;
    if (m.ref != 0) r.ref = m.ref + r0;
    if (m.sx != 0) {
        r.sx = m.sx + static_cast<std::uint64_t>(r0) * mxShadowRowBytes(m.ncols);
        r.sx_ref = m.sx_ref + r0;
    }
    r.nrows = n;
    return r;
}

// True when b's rows directly follow a's in one allocation (same type and row
// layout), so [a; b] can be read as one (a.nrows + b.nrows)-row matrix. MXFP4 copies (sx): none on either, or b's copy
// directly follows a's too (v0252-qwen4-fastdmx), so concatRows keeps a valid copy.
inline bool rowsContiguous(const Mat& a, const Mat& b) {
    const bool sx_ok = (a.sx == 0 && b.sx == 0) ||
                       (a.sx != 0 && b.sx == a.sx + static_cast<std::uint64_t>(a.nrows) * mxShadowRowBytes(a.ncols) && b.sx_ref == a.sx_ref + a.nrows);
    return a.ptr != 0 && a.ty == b.ty && a.ncols == b.ncols && a.row_bytes == b.row_bytes && a.ref == 0 && b.ref == 0 &&
           b.ptr == a.ptr + static_cast<std::uint64_t>(a.nrows) * a.row_bytes && sx_ok;
}

// [a; b] as one matrix (a's tune); only valid when rowsContiguous(a, b).
inline Mat concatRows(const Mat& a, const Mat& b) {
    Mat r = a;
    r.nrows = a.nrows + b.nrows;
    return r;
}

struct AttnW {
    Mat q, k, v, o;
    DevPtr q_norm = 0, k_norm = 0;
};

struct GdnW {
    Mat qkv, gate, beta, alpha, out;
    DevPtr conv = 0, dt = 0, a = 0, norm = 0;
};

// Routed experts of a qwen35moe FFN (the shared expert is the layer's
// ffn_gate / ffn_up / ffn_down).
struct MoeW {
    Mat router;          // [n_expert][n_embd] f32
    DevPtr sh_gate = 0;  // shared-expert gate vector [n_embd] f32 (0 = none)
    Mat gate, up, down;  // 3D expert tensors: expert e owns rows [e*rows_e, (e+1)*rows_e)
};

// v0252-qwen4-hc (qwen4exp): one hyper-connection mixer (forward/hc.cpp, whirl/hc.h): gamma [hc E] f32, either the merged
// down_inject [rank + hc rows of hc E] or the split down [rank rows] + inject [hc rows] (no inject: the head mixers), and
// up [hc E rows of rank]. Names: <prefix>_norm / _down_inject / _down / _inject / _up .weight (WeightLoader::hcMixer).
struct HcMixW {
    DevPtr norm = 0;
    Mat down, inject, down_inject, up;
};

// The two mixers of one qwen4exp trunk layer: before the token mixer (blk.N.hc_attn_*) and before the MoE (blk.N.hc_ffn_*).
struct HcLayerW {
    HcMixW attn, ffn;
};

// The nextn (MTP) block. v0252-qwen4-mtp (q4 = true, qwen4exp): no attn_norm / post_norm / head_norm; the block's two
// hyper-connection mixers (blk.<n_layer>.hc_attn_* / hc_ffn_*) and its own head mixer (blk.<n_layer>.nextn.hc_head_*);
// hnorm is [hc E] (grouped, one gamma per stream), eh_proj [2 E -> E] runs per stream (forward/hc.cpp mtpBodyHc).
struct MtpW {
    AttnW attn;
    DevPtr attn_norm = 0, post_norm = 0;
    Mat ffn_gate, ffn_up, ffn_down;
    Mat eh_proj;
    DevPtr enorm = 0, hnorm = 0, head_norm = 0;
    std::optional<MoeW> moe;
    bool q4 = false;
    HcLayerW hc;
    HcMixW hc_head;
};

enum class LayerKind { attn, gdn };

struct Layer {
    DevPtr attn_norm = 0, post_norm = 0;
    Mat ffn_gate, ffn_up, ffn_down;
    LayerKind kind = LayerKind::gdn;
    AttnW attn;  // kind == attn
    GdnW gdn;    // kind == gdn
    std::optional<MoeW> moe;
};

// v0252-qwen4-qsa (qwen4exp): the lightning indexer of one attention layer (whirl/qsa.h, forward/qsa.cpp): q_proj [E ->
// heads x D] and k_proj [E -> D] (BF16 in the file, F32 on the device), q_norm / k_norm gamma [D] f32.
struct IdxW {
    Mat q_proj, k_proj;
    DevPtr q_norm = 0, k_norm = 0;
};

// v0252-qwen4-ple (qwen4exp): the PLE block of layer cfg.q4.ple_layer (forward/ple.cpp, whirl/ple.h): key [hc E rows of E],
// value [E rows of E], the three grouped-norm gammas [hc E] f32 and the depthwise conv [hc E][ple.conv_kernel] f32. Names:
// blk.L.ple_key / ple_value / ple_norm_key / ple_norm_query / ple_norm_conv / ple_conv1d .weight (WeightLoader::pleBlock).
struct PleW {
    Mat key, value;
    DevPtr norm_key = 0, norm_query = 0, norm_conv = 0, conv = 0;
};

struct MatList {
    std::array<Mat, 8> items{};
    std::size_t len = 0;
    // v0252-graphfix: a span INTO this list; deleted on a temporary, where it would dangle after the full expression (the
    // range-for `for (... : layerMats(L).slice())` read a dead MatList: ASan stack-use-after-scope). Name the list first:
    // `for (const MatList lm = layerMats(L); const Mat& w : lm.slice())`. Pinned by tests/iso/forward.state (SliceOf).
    std::span<const Mat> slice() const& { return {items.data(), len}; }
    std::span<const Mat> slice() const&& = delete;
    void add(const Mat& m) { items[len++] = m; }
};

// The bound tensors of one checkpoint (Model::load through WeightLoader) and what the binding counted.
struct Weights {
    Mat tok_embd;
    device::PinnedBuf embd_host;  // token_embd in pinned host memory (embd_on_host), else empty
    Mat output;
    DevPtr output_norm = 0;
    std::vector<Layer> layers;
    std::optional<MtpW> mtp;
    // v0252-qwen4-hc: the hyper-connection mixers of a qwen4exp file (empty / unbound for qwen35 and qwen35moe): one pair per
    // trunk layer, and the head mixer output_hc_* that replaces output_norm (WeightLoader::hcTrunk)
    std::vector<HcLayerW> hc_layers;
    HcMixW hc_head;
    // v0252-qwen4-ple: the PLE block's weights (unbound, key.ptr == 0, for qwen35 / qwen35moe and until the loader binds them)
    PleW ple_w;
    // v0252-qwen4-qsa: the indexer of each qwen4exp attention layer (index = trunk layer; DeltaNet layers unbound; empty for
    // qwen35 / qwen35moe; WeightLoader::qsaTrunk)
    std::vector<IdxW> qsa_layers;
    // bytes uploaded per GGUF type (WeightLoader; a DFlash2 drafter's tensors are counted too). v0252-qwen4-qsa (V1-159): a
    // BF16 tensor is uploaded as F32, so type_bytes[bf16] counts its VRAM (F32) bytes and bf16_src_bytes its file bytes
    std::array<std::uint64_t, n_types> type_bytes{};
    std::uint64_t bf16_src_bytes = 0;
    // MXFP4 repack (WeightLoader::uploadMx, kernels::repackMxfp4Row): folded blocks that were rounded (tune.cpp log)
    std::uint64_t mx_fold_lossy = 0;
    // v0252-qwen4-fastdmx (PLAN V1-174) round 2: dense Q8_0 matrices that got an MXFP4 copy at load (Mat::sx;
    // WeightLoader::setDenseMx; 0 = none). The Q8_0 matrices stay, so the prefill GEMM tune table is the one of a load
    // without copies (no tune key of its own, unlike round 1's in-place requant).
    std::uint32_t dense_mx_shadows = 0;
};

// v0252-qwen4-fastdmx2 (PLAN V1-174 round 3): every bound matrix of a Weights (trunk layers with their MoE, the embedding and
// head, the MTP block, the hyper-connection mixers, the PLE block, the QSA indexers), for the loader's one pass that turns the
// placeholder MXFP4 copy addresses into the copies' block (WeightLoader::finishDenseMx). A new Mat field of Weights / Layer /
// MtpW / HcMixW / ... must be added here; the loader refuses a copy no Mat refers to, and testFastDenseMxCopies checks the
// copy bytes of every dense field of the C5 form.
template <class W, class F>
void forEachMat(W& w, F&& fn) {
    auto attn = [&](auto& a) {
        fn(a.q);
        fn(a.k);
        fn(a.v);
        fn(a.o);
    };
    auto moe = [&](auto& m) {
        if (!m) return;
        fn(m->router);
        fn(m->gate);
        fn(m->up);
        fn(m->down);
    };
    auto hc = [&](auto& h) {
        fn(h.down);
        fn(h.inject);
        fn(h.down_inject);
        fn(h.up);
    };
    fn(w.tok_embd);
    fn(w.output);
    for (auto& L : w.layers) {
        fn(L.ffn_gate);
        fn(L.ffn_up);
        fn(L.ffn_down);
        attn(L.attn);
        fn(L.gdn.qkv);
        fn(L.gdn.gate);
        fn(L.gdn.beta);
        fn(L.gdn.alpha);
        fn(L.gdn.out);
        moe(L.moe);
    }
    if (w.mtp) {
        auto& m = *w.mtp;
        attn(m.attn);
        fn(m.ffn_gate);
        fn(m.ffn_up);
        fn(m.ffn_down);
        fn(m.eh_proj);
        moe(m.moe);
        hc(m.hc.attn);
        hc(m.hc.ffn);
        hc(m.hc_head);
    }
    for (auto& h : w.hc_layers) {
        hc(h.attn);
        hc(h.ffn);
    }
    hc(w.hc_head);
    fn(w.ple_w.key);
    fn(w.ple_w.value);
    for (auto& x : w.qsa_layers) {
        fn(x.q_proj);
        fn(x.k_proj);
    }
}

}  // namespace whirl::qwen35
