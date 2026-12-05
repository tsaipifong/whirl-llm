// The hyper-connection residual of qwen4exp (Qwen4-35B-A3B; v0252-qwen4-hc, PLAN V1-160, ADR-0028 amendment 1): the CPU
// reference of its ops, one token at a time, f32 with a fixed (sequential) summation order. The forward's plumbing
// (src/model/qwen35/forward/hc.cpp) runs the elementwise steps through these same functions until the HC kernels exist
// (V1-166); unit tests: tests/model/qwen4_hc_tests.inc.
// SPDX-License-Identifier: Apache-2.0
//
// Formulas: llama.cpp b12969 src/models/qwen4exp.cpp build_hc_mix / build_hc_combine (progress\v0252-qwen4-hc.PRIOR_ART.md
// section 1). The residual is hc streams of E values, stream s of a token at [s * E, (s + 1) * E). Weight arrays are the
// GGUF tensors dequantized to f32, row-major with ggml's ne0 as the row:
//   norm        gamma, ggml {E, hc} or flat {hc E}  -> [hc][E]   (the converter already folded gamma to 1 + w)
//   down        ggml {hc E, rank}                   -> [rank][hc E]
//   inject      ggml {hc E, hc}                     -> [hc][hc E]          (the layer mixers; the head mixers have none)
//   down_inject ggml {hc E, rank + hc}              -> [rank + hc][hc E]   (merged form: down rows, then inject rows)
//   up          ggml {rank, hc E}                   -> [hc E][rank]
// mix:     xn[s] = rmsnorm(res[s]) * gamma[s]; lo = silu(down . xn / hc); inject = inject . xn / hc;
//          gate = up . lo; mixed = (1 / hc) sum_s xn[s] * sigmoid(gate[s])            (the block input / the head input)
// combine: res[s] += block_out * 2 sigmoid(inject[s])

#pragma once

#include "whirl/model_types.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace whirl::hc {

// One mixer's f32 weights (see above). Exactly one of {down_inject} / {down (+ inject)} is set; inject null = no scatter
// weights (the head mixers).
struct MixW {
    std::uint32_t hc = 0, E = 0, rank = 0;
    float eps = 0;
    const float* norm = nullptr;
    const float* down = nullptr;
    const float* inject = nullptr;
    const float* down_inject = nullptr;
    const float* up = nullptr;
};

// The route: a qwen4exp config (q4.hc) runs the hyper-connection forward (Context::run -> runHc); qwen35 / qwen35moe never.
inline bool hcPath(const qwen35::Config& c) { return c.q4.hc && c.q4.hc_count > 1; }
// Width of the residual the forward carries per token: hc E for qwen4exp, E otherwise.
inline std::uint64_t residualWidth(const qwen35::Config& c) { return hcPath(c) ? c.q4.hcWidth(c.n_embd) : c.n_embd; }

// Grouped RMSNorm: each stream over its own E values, scaled by its own gamma (ggml_rms_norm on [E, hc] * gamma).
inline void normGrouped(const float* res, const float* gamma, std::uint32_t hc, std::uint32_t E, float eps, float* xn) {
    for (std::uint32_t s = 0; s < hc; ++s) {
        const float* r = res + static_cast<std::size_t>(s) * E;
        float ss = 0.0f;
        for (std::uint32_t e = 0; e < E; ++e) ss += r[e] * r[e];
        const float scale = 1.0f / std::sqrt(ss / static_cast<float>(E) + eps);
        for (std::uint32_t e = 0; e < E; ++e) xn[static_cast<std::size_t>(s) * E + e] = r[e] * scale * gamma[static_cast<std::size_t>(s) * E + e];
    }
}

// y[r] = sum_j W[r][j] x[j], r < nrows, j < ncols (sequential f32).
inline void dot(const float* W, const float* x, std::uint32_t ncols, std::uint32_t nrows, float* y) {
    for (std::uint32_t r = 0; r < nrows; ++r) {
        const float* w = W + static_cast<std::size_t>(r) * ncols;
        float a = 0.0f;
        for (std::uint32_t j = 0; j < ncols; ++j) a += w[j] * x[j];
        y[r] = a;
    }
}

inline float silu(float v) { return v / (1.0f + std::exp(-v)); }
inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// lo[0, rank + n_inject) *= 1 / hc (upstream scales the merged down | inject rows before the split), then silu on the
// first rank values (the down part); the inject part stays linear.
inline void scaleLo(float* lo, std::uint32_t rank, std::uint32_t n_inject, std::uint32_t hc) {
    const float inv = 1.0f / static_cast<float>(hc);
    for (std::uint32_t i = 0; i < rank + n_inject; ++i) lo[i] *= inv;
    for (std::uint32_t i = 0; i < rank; ++i) lo[i] = silu(lo[i]);
}

// mixed[e] = (sum_s xn[s][e] * sigmoid(gate[s][e])) * (1 / hc), streams added in order 0 .. hc - 1.
inline void gateMean(const float* xn, const float* gate, std::uint32_t hc, std::uint32_t E, float* mixed) {
    const float inv = 1.0f / static_cast<float>(hc);
    for (std::uint32_t e = 0; e < E; ++e) {
        float a = xn[e] * sigmoid(gate[e]);
        for (std::uint32_t s = 1; s < hc; ++s) {
            const std::size_t i = static_cast<std::size_t>(s) * E + e;
            a += xn[i] * sigmoid(gate[i]);
        }
        mixed[e] = a * inv;
    }
}

// One token through a mixer: mixed [E]; inject [hc] when the mixer has scatter weights and inject_out is not null
// (else inject_out is not written).
inline void mix(const MixW& w, const float* res, float* mixed, float* inject_out) {
    const std::uint32_t HC = w.hc, E = w.E, R = w.rank;
    const std::uint32_t W = HC * E;
    std::vector<float> xn(W), lo(static_cast<std::size_t>(R) + HC), gate(W);
    normGrouped(res, w.norm, HC, E, w.eps, xn.data());
    const bool has_inject = w.down_inject != nullptr || w.inject != nullptr;
    if (w.down_inject != nullptr) {
        dot(w.down_inject, xn.data(), W, R + HC, lo.data());
    } else {
        dot(w.down, xn.data(), W, R, lo.data());
        if (w.inject != nullptr) dot(w.inject, xn.data(), W, HC, lo.data() + R);
    }
    scaleLo(lo.data(), R, has_inject ? HC : 0, HC);
    dot(w.up, lo.data(), R, W, gate.data());
    gateMean(xn.data(), gate.data(), HC, E, mixed);
    if (has_inject && inject_out != nullptr)
        for (std::uint32_t s = 0; s < HC; ++s) inject_out[s] = lo[R + s];
}

// res[s][e] += block_out[e] * (2 * sigmoid(inject[s])).
inline void combine(float* res, const float* block_out, const float* inject, std::uint32_t hc, std::uint32_t E) {
    for (std::uint32_t s = 0; s < hc; ++s) {
        const float wgt = sigmoid(inject[s]) * 2.0f;
        float* r = res + static_cast<std::size_t>(s) * E;
        for (std::uint32_t e = 0; e < E; ++e) r[e] += block_out[e] * wgt;
    }
}

// res[s] = embd for every stream (the residual's start).
inline void init(const float* embd, std::uint32_t hc, std::uint32_t E, float* res) {
    for (std::uint32_t s = 0; s < hc; ++s)
        for (std::uint32_t e = 0; e < E; ++e) res[static_cast<std::size_t>(s) * E + e] = embd[e];
}

// out[e] = (sum_s res[s][e]) * (1 / hc) - the layer input a DFlash2 drafter reads (upstream hc_stream_mean).
inline void streamMean(const float* res, std::uint32_t hc, std::uint32_t E, float* out) {
    const float inv = 1.0f / static_cast<float>(hc);
    for (std::uint32_t e = 0; e < E; ++e) {
        float a = res[e];
        for (std::uint32_t s = 1; s < hc; ++s) a += res[static_cast<std::size_t>(s) * E + e];
        out[e] = a * inv;
    }
}

}  // namespace whirl::hc
