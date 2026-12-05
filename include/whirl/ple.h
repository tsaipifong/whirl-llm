// The PLE n-gram embedding of qwen4exp (Qwen4-35B-A3B; v0252-qwen4-ple, PLAN V1-161, ADR-0028 amendment 1): the CPU
// reference of every op after the table rows, one token at a time, f32 with a fixed (sequential) summation order, plus the
// per-sequence history (the conv state rows and the last ngram-1 tokens) keyed by position. The forward's plumbing
// (src/model/qwen35/forward/ple.cpp) runs these same functions on the host until the PLE kernels exist (V1-166); unit
// tests: tests/model/qwen4_ple_tests.inc.
// SPDX-License-Identifier: Apache-2.0
//
// Formulas: llama.cpp b12969 src/models/qwen4exp.cpp build_inp_ple / build_ple (:1419-1514; progress\v0252-qwen4-ple.PRIOR_ART.md
// section 1). Per token, E = n_embd, hc streams, W = hc E, K = ple.conv_kernel, dil = ple.ngram_size, hist = (K - 1) dil:
//   emb    = the heads() table rows of the token, concatenated head by head ([heads * ple_dim] = [E]; ngram::Table::fetch order)
//   key    = Wk emb  [W]        value = Wv emb  [E]        (GEMVs: blk.L.ple_key {E, W}, blk.L.ple_value {E, E})
//   kn[s]  = rmsnorm(key[s]) * norm_key[s];  qn[s] = rmsnorm(res[s]) * norm_query[s]      (grouped: per stream of E)
//   sc[s]  = (sum_e kn[s][e] qn[s][e]) * (1 / sqrt(E));  gate[s] = sigmoid(sgn(sc) sqrt(max(|sc|, 1e-6)))
//   g[s]   = value * gate[s]                                            (ple_gated_value)
//   x[s]   = rmsnorm(g[s]) * norm_conv[s]                               (the conv input; its rows are the conv state)
//   c[i]   = silu(sum_{k<K} w[i][k] x_{t - (K-1-k) dil}[i])               (depthwise causal conv, dilated; ple_conv_out)
//   res    = res + (g + c)                                              (into the hc residual before layer L's mixers)
// A missing history row (before the sequence start, or never computed) is zero (upstream's zero-initialized state); the
// gammas are used as stored (the converter already folded 1 + w, conversion/qwen4exp.py:206-209).

#pragma once

#include "whirl/hc.h"
#include "whirl/model_types.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace whirl::ple {

// rows past the conv history a sequence's state keeps, so a forward of up to this many rows (a verify) can be rolled back to
// any of its rows: the next forward may start at any position after the forward's first row (>= qwen35::max_verify_rows)
inline constexpr std::uint32_t kRollbackRows = 64;

struct Dims {
    std::uint32_t hc = 0, E = 0, kernel = 0, dil = 0, ngram = 0;
    float eps = 0;
    std::uint32_t W() const { return hc * E; }
    std::uint32_t hist() const { return kernel == 0 ? 0 : (kernel - 1) * dil; }
    std::uint32_t nprev() const { return ngram == 0 ? 0 : ngram - 1; }
};

// The route: a qwen4exp config with ple.layers runs the PLE block before layer cfg.q4.ple_layer; qwen35 / qwen35moe never.
inline bool plePath(const qwen35::Config& c) { return hc::hcPath(c) && c.q4.ple && c.q4.ple_conv > 0 && c.q4.ple_ngram >= 2; }
inline Dims dimsOf(const qwen35::Config& c) {
    Dims d;
    d.hc = c.q4.hc_count;
    d.E = c.n_embd;
    d.kernel = c.q4.ple_conv;
    d.dil = c.q4.ple_ngram;  // upstream: the conv is dilated by the n-gram size (qwen4exp.cpp:1487)
    d.ngram = c.q4.ple_ngram;
    d.eps = c.eps;
    return d;
}

// The layer's f32 weights: norms [hc][E] (ggml {E, hc}), conv [W][K] (ggml {K, 1, W}: channel i's K taps, tap k multiplies
// the input (K-1-k) dil steps back).
struct LayerW {
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const float* conv = nullptr;
};

// gate[s] from the key [W] and the residual [W] (upstream ple_gate).
inline void gate(const Dims& d, const LayerW& w, const float* key, const float* res, float* gate_out) {
    const std::uint32_t W = d.W(), E = d.E;
    std::vector<float> kn(W), qn(W);
    hc::normGrouped(key, w.norm_key, d.hc, E, d.eps, kn.data());
    hc::normGrouped(res, w.norm_query, d.hc, E, d.eps, qn.data());
    const float inv = 1.0f / std::sqrt(static_cast<float>(E));
    for (std::uint32_t s = 0; s < d.hc; ++s) {
        float a = 0.0f;
        for (std::uint32_t e = 0; e < E; ++e) a += kn[static_cast<std::size_t>(s) * E + e] * qn[static_cast<std::size_t>(s) * E + e];
        const float sc = a * inv;
        const float mag = std::sqrt(std::fmax(std::fabs(sc), 1e-6f));
        const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        gate_out[s] = hc::sigmoid(sgn * mag);
    }
}

// g[s][e] = value[e] * gate[s] (upstream ple_gated_value).
inline void gatedValue(const Dims& d, const float* value, const float* gate_v, float* g) {
    for (std::uint32_t s = 0; s < d.hc; ++s)
        for (std::uint32_t e = 0; e < d.E; ++e) g[static_cast<std::size_t>(s) * d.E + e] = value[e] * gate_v[s];
}

// One output row of the conv: taps[k] = the conv input (K-1-k) dil steps back (taps[K-1] = this token's), null = zero.
// out[i] = silu(sum_k w[i][k] taps[k][i]), k in order 0 .. K-1 (upstream ple_conv_out).
inline void convRow(const Dims& d, const float* conv_w, const float* const* taps, float* out) {
    const std::uint32_t W = d.W(), K = d.kernel;
    for (std::uint32_t i = 0; i < W; ++i) {
        float a = 0.0f;
        for (std::uint32_t k = 0; k < K; ++k)
            if (taps[k] != nullptr) a += conv_w[static_cast<std::size_t>(i) * K + k] * taps[k][i];
        out[i] = hc::silu(a);
    }
}

// res[i] = res[i] + (g[i] + c[i]) (upstream ggml_add(hidden, ggml_add(gated, conv_out))).
inline void inject(const Dims& d, float* res, const float* g, const float* c) {
    for (std::uint32_t i = 0; i < d.W(); ++i) res[i] = res[i] + (g[i] + c[i]);
}

// One sequence's PLE history, keyed by absolute position: the conv input rows (the conv state: the last hist() rows before
// the next position) and the tokens (the n-gram predecessors: the last nprev()). Ring buffers of hist() + kRollbackRows
// (rows) and nprev() + kRollbackRows (tokens) entries tagged with their position, so a later forward that restarts inside
// the last forward (a verify that kept only some drafts) reads the right entries and rewrites the rest in order. A position
// whose entry was never written (or was overwritten) reads as missing: zero row / no token (cuts the n-gram window), the
// same as before the sequence start. Writing position p never evicts an entry a later row of the same forward reads.
class History {
public:
    void init(const Dims& d) {
        W_ = d.W();
        rcap_ = d.hist() + kRollbackRows;
        tcap_ = d.nprev() + kRollbackRows;
        rows_.assign(static_cast<std::size_t>(rcap_) * W_, 0.0f);
        rpos_.assign(rcap_, -1);
        tpos_.assign(tcap_, -1);
        toks_.assign(tcap_, 0);
    }
    bool ready() const { return rcap_ != 0; }
    void clear() {
        std::fill(rpos_.begin(), rpos_.end(), -1);
        std::fill(tpos_.begin(), tpos_.end(), -1);
    }
    const float* row(std::int64_t pos) const {
        if (pos < 0 || rcap_ == 0) return nullptr;
        const std::size_t k = static_cast<std::size_t>(pos % rcap_);
        return rpos_[k] == pos ? rows_.data() + k * W_ : nullptr;
    }
    void putRow(std::int64_t pos, const float* r) {
        const std::size_t k = static_cast<std::size_t>(pos % rcap_);
        rpos_[k] = pos;
        std::copy(r, r + W_, rows_.begin() + static_cast<std::ptrdiff_t>(k * W_));
    }
    // the token at pos, or kNone when missing
    static constexpr std::int64_t kNone = -1;
    std::int64_t tok(std::int64_t pos) const {
        if (pos < 0 || tcap_ == 0) return kNone;
        const std::size_t k = static_cast<std::size_t>(pos % tcap_);
        return tpos_[k] == pos ? toks_[k] : kNone;
    }
    void putTok(std::int64_t pos, std::int64_t t) {
        const std::size_t k = static_cast<std::size_t>(pos % tcap_);
        tpos_[k] = pos;
        toks_[k] = t;
    }
    std::uint32_t width() const { return W_; }

private:
    std::uint32_t W_ = 0, rcap_ = 0, tcap_ = 0;
    std::vector<float> rows_;
    std::vector<std::int64_t> rpos_, tpos_, toks_;
};

// The table side the forward needs: the hash and the rows (implemented over ngram::rowsAt / ngram::Table by
// ngram::TableSource, src/model/ngram/ple_source.h; the forward does not link the table module). heads() * dim() = E.
class RowSource {
public:
    virtual ~RowSource() = default;
    virtual std::uint32_t heads() const = 0;
    virtual std::uint32_t dim() const = 0;
    // heads() row numbers of one position (tok, its predecessors nearest first, History::kNone = missing)
    virtual void rowsAt(std::int64_t tok, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) const = 0;
    // rows.size() * dim() floats in the order given (the concatenated heads of each position: the embedding emb)
    virtual void fetch(std::span<const std::uint32_t> rows, std::span<float> out) const = 0;
};

// One row of a forward: its sequence (index into the History span), absolute position and token (ngram::kImageToken for an
// image position).
struct RowMeta {
    std::uint32_t seq = 0;
    std::int64_t pos = 0;
    std::int64_t tok = 0;
};

// Pass A over the rows in order: the n-gram predecessors of each row (nearest first, History::kNone when missing) come from
// the history, then the row's token is recorded. rowsAt(tok, prev_span, out_span) writes `heads` row numbers (the
// ngram::rowsAt signature, passed in so this header does not depend on the table module); out: rows.size() * heads.
template <class RowsAt>
void tableRows(const Dims& d, std::span<const RowMeta> rows, std::span<History> hist, std::uint32_t heads, RowsAt rowsAt,
               std::uint32_t* out) {
    std::vector<std::int64_t> prev(d.nprev());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        History& h = hist[rows[r].seq];
        for (std::uint32_t s = 1; s <= d.nprev(); ++s) prev[s - 1] = h.tok(rows[r].pos - s);
        rowsAt(rows[r].tok, std::span<const std::int64_t>(prev), std::span<std::uint32_t>(out + r * heads, heads));
        h.putTok(rows[r].pos, rows[r].tok);
    }
}

// Optional per-row outputs for comparisons with a reference dump: gate [n][hc], gated [n][W], conv input [n][W], conv out [n][W].
struct Trace {
    std::vector<float> gate, gated, conv_in, conv_out;
};

// Pass B over the rows in order: key [n][W] and value [n][E] (the GEMV outputs), res [n][W] updated in place; each row's conv
// input goes into its sequence's history before the next row reads it.
inline void applyRows(const Dims& d, const LayerW& w, std::span<const RowMeta> rows, std::span<History> hist, const float* key,
                      const float* value, float* res, Trace* tr = nullptr) {
    const std::uint32_t W = d.W(), K = d.kernel;
    const std::size_t n = rows.size();
    std::vector<float> g(W), x(W), c(W), gt(d.hc);
    std::vector<const float*> taps(K);
    if (tr != nullptr) {
        tr->gate.resize(n * d.hc);
        tr->gated.resize(n * W);
        tr->conv_in.resize(n * W);
        tr->conv_out.resize(n * W);
    }
    for (std::size_t r = 0; r < n; ++r) {
        History& h = hist[rows[r].seq];
        float* rr = res + r * W;
        gate(d, w, key + r * W, rr, gt.data());
        gatedValue(d, value + r * d.E, gt.data(), g.data());
        hc::normGrouped(g.data(), w.norm_conv, d.hc, d.E, d.eps, x.data());
        h.putRow(rows[r].pos, x.data());
        for (std::uint32_t k = 0; k < K; ++k) taps[k] = h.row(rows[r].pos - static_cast<std::int64_t>(K - 1 - k) * d.dil);
        convRow(d, w.conv, taps.data(), c.data());
        if (tr != nullptr) {
            std::copy(gt.begin(), gt.end(), tr->gate.begin() + static_cast<std::ptrdiff_t>(r * d.hc));
            std::copy(g.begin(), g.end(), tr->gated.begin() + static_cast<std::ptrdiff_t>(r * W));
            std::copy(x.begin(), x.end(), tr->conv_in.begin() + static_cast<std::ptrdiff_t>(r * W));
            std::copy(c.begin(), c.end(), tr->conv_out.begin() + static_cast<std::ptrdiff_t>(r * W));
        }
        inject(d, rr, g.data(), c.data());
    }
}

}  // namespace whirl::ple
