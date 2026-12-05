// Model forward, Qwen Sparse Attention of qwen4exp, first version (v0252-qwen4-qsa, PLAN V1-162; ADR-0028 amendment 1).
// runHc (forward/hc.cpp) calls qsaBegin once per forward and qsaAttn in place of attnBlock on the attention layers of a
// QSA model (whirl/qsa.h qsaPath; a qwen35 / qwen35moe model never comes here).
// SPDX-License-Identifier: Apache-2.0
//
// Up to qsa::denseLimit(cfg) tokens per sequence (2051 for Qwen4-35B-A3B) QSA keeps every block, so the attention itself
// is the existing dense attnBlock, unchanged; a forward with a row past the limit is refused before any work
// (ModelError "QsaContextLimit"). The lightning indexer's raw keys are computed and written into the indexer cache all the
// same - one per position, and the pooled key of every completed block (whirl/qsa.h writeRow) - so the block-sparse
// kernels (V1-166) find their inputs; nothing reads them yet.
//
// Indexer cache: per sequence slot one device buffer [qsa layer][denseLimit rows][2 D] f32 (row p = raw key of position
// p | pooled key of the block ending at p), and a host mirror of it (the pooling runs on the host through whirl/qsa.h
// until the kernels exist). Allocated at the sequence's first QSA forward (the server's slots are few: 21 MB each for
// Qwen4-35B-A3B). The query projection is not computed (no selection in this version).
//
// PLUMBING ONLY: compiled and unit-tested on the host (whirl/qsa.h); never run on a GPU yet (Model::load still refuses
// qwen4exp; the first GPU run is V1-165). The host round trip (one sync + download + upload per QSA layer) is slow by
// design until V1-166.

#include "../forward_internal.h"

#include "whirl/qsa.h"

#include "q4prof.h"  // v0252-qwen4-prof: WHIRL_Q4PROF stage timer (default off)

namespace whirl::qwen35 {

void Context::qsaEnsure() {
    if (qsab.kraw != 0) return;
    const u32 D = cfg.q4.idx_dim;
    qsab.kraw = alloc(static_cast<u64>(max_batch) * D * 4);
    qsab.slot.assign(cfg.n_layer, -1);
    u32 ns = 0;
    for (u32 i = 0; i < cfg.n_layer; ++i)
        if (cfg.isAttn(i)) qsab.slot[i] = static_cast<std::int32_t>(ns++);
    qsab.n_slots = ns;
    // the k_norm gammas on the host (the pooling runs there)
    qsab.h_knorm.assign(cfg.n_layer, {});
    for (u32 i = 0; i < cfg.n_layer && i < qsa_layers.size(); ++i) {
        if (qsab.slot[i] < 0 || qsa_layers[i].k_norm == 0) continue;
        qsab.h_knorm[i].resize(D);
        hip::download(qsab.h_knorm[i].data(), qsa_layers[i].k_norm, static_cast<std::size_t>(D) * 4);
    }
}

// The cache of sequence s (device + host mirror), allocated on first use.
Context::QsaSeqCache& Context::qsaSeq(u32 s) {
    if (qsab.seqs.size() <= s) qsab.seqs.resize(static_cast<std::size_t>(s) + 1);
    QsaSeqCache& c = qsab.seqs[s];
    if (c.dev == 0) {
        const qsa::CacheGeom g{cfg.q4.idx_dim, cfg.q4.compress, qsa::denseLimit(cfg)};
        const u64 floats = static_cast<u64>(qsab.n_slots) * g.floats();
        c.dev = allocZero(floats * 4);
        c.host.assign(static_cast<std::size_t>(floats), 0.0f);
    }
    return c;
}

// Once per forward of a QSA model, before any work: each row's sequence and position (pos_buf), and the refusal when a
// row's position reaches past the dense limit.
void Context::qsaBegin(u32 n) {
    if (qsab.h_pos.size() < n) qsab.h_pos.resize(n);
    if (qsab.h_seq.size() < n) qsab.h_seq.resize(n);
    hip::streamSync(stream);
    hip::download(qsab.h_pos.data(), pos_buf, static_cast<std::size_t>(n) * 4);
    if (bplan != nullptr) {
        u32 row = 0;
        for (const VSeg& sg : bplan->segs)
            for (u32 r = 0; r <= sg.nd && row < n; ++r) qsab.h_seq[row++] = sg.seq;
        if (row != n) throw ModelError("QsaUnsupported", "batch rows do not match the batch plan's segments");
    } else {
        std::fill(qsab.h_seq.begin(), qsab.h_seq.begin() + n, cur_seq);
    }
    std::int64_t top = 0;
    for (u32 t = 0; t < n; ++t) top = std::max<std::int64_t>(top, static_cast<std::int64_t>(qsab.h_pos[t]) + 1);
    if (const std::string why = qsa::contextRefusal(cfg, static_cast<u64>(top)); !why.empty()) throw ModelError("QsaContextLimit", why);
}

// One attention layer of a QSA model: the indexer cache write, then the dense attention (equal to QSA up to the limit).
void Context::qsaAttn(std::size_t i, u32 n) {
    if (qsa_layers.size() != layers.size() || qsa_layers[i].k_proj.ptr == 0) throw ModelError("QsaUnsupported", "indexer weights not bound");
    qsaEnsure();
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsa::denseLimit(cfg)};
    const qsa::Rope rope{cfg.n_rot, cfg.rope_base};
    const std::size_t slot_floats = g.floats() * static_cast<std::size_t>(qsab.slot[i]);
    matmul(qsa_layers[i].k_proj, h, qsab.kraw, n, false);
    if (qsab.h_kraw.size() < static_cast<std::size_t>(n) * D) qsab.h_kraw.resize(static_cast<std::size_t>(n) * D);
    hip::streamSync(stream);
    hip::download(qsab.h_kraw.data(), qsab.kraw, static_cast<std::size_t>(n) * D * 4);
    // rows in order (positions ascending within a sequence), then each touched sequence's row range back to the device
    std::vector<std::pair<u32, u32>> span(qsab.seqs.size() + n, {~0u, 0u});
    for (u32 t = 0; t < n; ++t) {
        const u32 s = qsab.h_seq[t];
        const u32 p = static_cast<u32>(qsab.h_pos[t]);
        QsaSeqCache& c = qsaSeq(s);
        if (span.size() <= s) span.resize(static_cast<std::size_t>(s) + 1, {~0u, 0u});
        qsa::writeRow(c.host.data() + slot_floats, g, p, qsab.h_kraw.data() + static_cast<std::size_t>(t) * D, qsab.h_knorm[i].data(), cfg.eps, rope);
        span[s].first = std::min(span[s].first, p);
        span[s].second = std::max(span[s].second, p);
    }
    for (u32 s = 0; s < span.size(); ++s) {
        if (span[s].first == ~0u) continue;
        const QsaSeqCache& c = qsab.seqs[s];
        const std::size_t off = slot_floats + static_cast<std::size_t>(span[s].first) * g.rowFloats();
        const std::size_t cnt = static_cast<std::size_t>(span[s].second - span[s].first + 1) * g.rowFloats();
        hip::upload(c.dev + off * 4, c.host.data() + off, cnt * 4);
    }
    mark(OpClass::attn);
    q4prof::lap(stream, q4prof::qsa_idx);
    attnBlock(layers[i].attn, kvLayer(i), n);
}

}  // namespace whirl::qwen35
