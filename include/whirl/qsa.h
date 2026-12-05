// Qwen Sparse Attention (QSA) of qwen4exp (Qwen4-35B-A3B; v0252-qwen4-qsa, PLAN V1-162, ADR-0028 amendment 1): the rules
// and the CPU reference of the lightning indexer, one token at a time, f32 with a fixed (sequential) summation order.
// First version: a sequence of at most denseLimit(cfg) tokens attends to every one of its cells (QSA selects all blocks
// there, so attention IS the existing dense attention); a longer one is refused (contextRefusal). The indexer cache is
// written per position all the same (forward/qsa.cpp), so the sparse kernels (V1-166) find their inputs.
// Unit tests: tests/model/qwen4_qsa_tests.inc. Upstream: progress\v0252-qwen4-qsa.PRIOR_ART.md (llama.cpp b12969
// src/models/qwen4exp.cpp build_qsa_sel, src/llama-memory-hybrid-idx.cpp set_input_kpool).
// SPDX-License-Identifier: Apache-2.0
//
// c = compress ratio (cells per block), D = indexer key length, H = indexer heads, budget = top_k / c blocks.
//   raw key      k_raw = k_proj . x                   (no norm, no RoPE)               -> cache row p, [0, D)
//   pooled key   rope(rmsnorm(mean of the c raw keys of a block) * k_norm, position of the block's FIRST cell)
//                                                                                     -> cache row of its LAST cell, [D, 2D)
//   query        per head: rope(rmsnorm(q_h) * q_norm, own position)
//   score        sum_h max(q_h . k_pool, 0) / sqrt(D)
//   selection    the query at rank r sees (r + 1) / c complete blocks and the (r + 1) % c newest cells (the tail);
//                it keeps the top min(visible, budget) blocks by score plus the tail.
//   dense limit  c * budget + c - 1 tokens: up to there every visible block is kept (2051 for Qwen4-35B-A3B).
// RoPE is NEOX over the first n_rot dims (pairs i, i + n_rot / 2), theta_i = pos * base^(-2 i / n_rot): text-only IMRoPE.

#pragma once

#include "whirl/model_types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace whirl::qsa {

// Only a qwen4exp config (q4.qsa) takes the QSA path; qwen35 / qwen35moe never do.
inline bool qsaPath(const qwen35::Config& c) { return c.q4.qsa && c.q4.compress > 1 && c.q4.idx_top_k >= c.q4.compress; }

// Blocks a query keeps at most (top_k / c).
inline std::uint32_t blockBudget(const qwen35::Config& c) { return qsaPath(c) ? c.q4.idx_top_k / c.q4.compress : 0; }

// Most tokens of one sequence for which QSA keeps every cell (= dense causal attention); 0 off the QSA path.
inline std::uint32_t denseLimit(const qwen35::Config& c) { return qsaPath(c) ? c.q4.compress * blockBudget(c) + c.q4.compress - 1 : 0; }

// "" when a sequence of n_tokens tokens (positions 0 .. n_tokens - 1) runs on this build, else the refusal.
inline std::string contextRefusal(const qwen35::Config& c, std::uint64_t n_tokens) {
    const std::uint32_t lim = denseLimit(c);
    if (lim == 0 || n_tokens <= lim) return {};
    return "qwen4exp sparse attention: this build runs a sequence of at most " + std::to_string(lim) +
           " tokens (prompt + output; up to there QSA keeps every block and equals dense attention), the request needs " +
           std::to_string(n_tokens) + "; the block-sparse kernels for longer contexts are not in this build yet";
}

// The blocks a query keeps from the scores of its visible complete blocks (index = block number): all of them when they
// fit the budget, else the `budget` best, ties to the lower block (deterministic). Ascending block numbers.
inline std::vector<std::uint32_t> selectBlocks(std::span<const float> scores, std::uint32_t budget) {
    std::vector<std::uint32_t> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0u);
    if (scores.size() > budget) {
        std::stable_sort(idx.begin(), idx.end(), [&](std::uint32_t a, std::uint32_t b) { return scores[a] > scores[b]; });
        idx.resize(budget);
        std::sort(idx.begin(), idx.end());
    }
    return idx;
}

// The cells (ascending) the query at rank `rank` attends to: its kept blocks' cells and the tail.
// scores.size() must be (rank + 1) / c.
inline std::vector<std::uint32_t> selectedCells(std::uint32_t rank, std::uint32_t c, std::span<const float> scores, std::uint32_t budget) {
    std::vector<std::uint32_t> cells;
    for (const std::uint32_t b : selectBlocks(scores, budget))
        for (std::uint32_t k = 0; k < c; ++k) cells.push_back(b * c + k);
    const std::uint32_t full = (rank + 1) / c * c;
    for (std::uint32_t p = full; p <= rank; ++p) cells.push_back(p);
    return cells;
}

// x[0, n) <- rmsnorm(x) * gamma
inline void rmsnorm(float* x, const float* gamma, std::uint32_t n, float eps) {
    float ss = 0.0f;
    for (std::uint32_t e = 0; e < n; ++e) ss += x[e] * x[e];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (std::uint32_t e = 0; e < n; ++e) x[e] = x[e] * scale * gamma[e];
}

// NEOX RoPE of x's first n_rot dims at position pos (the rest unchanged).
inline void ropeNeox(float* x, std::uint32_t n_rot, std::int32_t pos, float base) {
    const std::uint32_t half = n_rot / 2;
    for (std::uint32_t i = 0; i < half; ++i) {
        const float theta = static_cast<float>(pos) * std::pow(base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
        const float cs = std::cos(theta), sn = std::sin(theta);
        const float a = x[i], b = x[i + half];
        x[i] = a * cs - b * sn;
        x[i + half] = a * sn + b * cs;
    }
}

struct Rope {
    std::uint32_t n_rot = 0;
    float base = 0;
};

// The pooled key of one block: c raw keys of D values (row stride `stride` floats) -> out[D].
inline void poolKey(const float* raw, std::size_t stride, std::uint32_t c, std::uint32_t D, const float* k_norm, float eps, std::int32_t pos_first,
                    Rope rope, float* out) {
    for (std::uint32_t e = 0; e < D; ++e) out[e] = raw[e];
    for (std::uint32_t k = 1; k < c; ++k)
        for (std::uint32_t e = 0; e < D; ++e) out[e] += raw[k * stride + e];
    const float inv = 1.0f / static_cast<float>(c);
    for (std::uint32_t e = 0; e < D; ++e) out[e] *= inv;
    rmsnorm(out, k_norm, D, eps);
    ropeNeox(out, rope.n_rot, pos_first, rope.base);
}

// The indexer query in place: q[H][D] -> per head rope(rmsnorm(q_h) * q_norm, pos).
inline void indexerQ(float* q, std::uint32_t H, std::uint32_t D, const float* q_norm, float eps, std::int32_t pos, Rope rope) {
    for (std::uint32_t h = 0; h < H; ++h) {
        rmsnorm(q + static_cast<std::size_t>(h) * D, q_norm, D, eps);
        ropeNeox(q + static_cast<std::size_t>(h) * D, rope.n_rot, pos, rope.base);
    }
}

// The lightning-indexer score of one pooled key: sum over heads (in order) of max(q_h . k, 0) / sqrt(D).
inline float score(const float* q, std::uint32_t H, std::uint32_t D, const float* k) {
    const float w = 1.0f / std::sqrt(static_cast<float>(D));
    float s = 0.0f;
    for (std::uint32_t h = 0; h < H; ++h) {
        float d = 0.0f;
        for (std::uint32_t e = 0; e < D; ++e) d += q[static_cast<std::size_t>(h) * D + e] * k[e];
        s += std::max(d, 0.0f) * w;
    }
    return s;
}

// One sequence's indexer cache of one QSA layer: `rows` rows of 2 D f32, row p = [raw key of position p | pooled key of
// the block ending at p (zeros until that block is complete)].
struct CacheGeom {
    std::uint32_t D = 0, c = 0, rows = 0;
    std::size_t rowFloats() const { return 2 * static_cast<std::size_t>(D); }
    std::size_t floats() const { return rowFloats() * rows; }
};

// Writes position pos's raw key into its row; when pos completes a block (pos + 1 multiple of c), (re)computes that
// block's pooled key from the raw keys in the cache into row pos's second half. Rows are written in position order, so a
// rewritten position (a rejected draft, a re-run) leaves its block's pooled key to be recomputed when the block completes.
inline void writeRow(float* cache, const CacheGeom& g, std::uint32_t pos, const float* raw, const float* k_norm, float eps, Rope rope) {
    float* row = cache + static_cast<std::size_t>(pos) * g.rowFloats();
    std::copy(raw, raw + g.D, row);
    if ((pos + 1) % g.c != 0) return;
    const std::uint32_t first = pos + 1 - g.c;
    poolKey(cache + static_cast<std::size_t>(first) * g.rowFloats(), g.rowFloats(), g.c, g.D, k_norm, eps, static_cast<std::int32_t>(first), rope, row + g.D);
}

}  // namespace whirl::qsa
