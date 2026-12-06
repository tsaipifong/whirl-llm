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
// design until V1-166. v0252-qwen4-dgraph: in a captured decode token (forward/hc.cpp decodeStepHc) the raw keys go
// to per-layer deferred rows on the device and the host pooling runs at the next host step (qsaDeferred, below).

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
    if (hcg.capturing) return;  // v0252-qwen4-dgraph: decodeStepHc refused on the host position before the capture
    qsaRowsPool();              // v0252-qwen4-mtp: rows a forward that threw left (h_pos / h_seq are still its own)
    if (qsab.h_pos.size() < n) qsab.h_pos.resize(n);
    if (qsab.h_seq.size() < n) qsab.h_seq.resize(n);
    if (n <= max_small_batch && row_n == n && bplan == nullptr) {
        // v0252-qwen4-mtp: the host wrote these rows' positions (setTokensDev: pos_buf = row_pos), no read back
        for (u32 t = 0; t < n; ++t) qsab.h_pos[t] = row_pos[t];
    } else {
        hip::streamSync(stream);
        hip::download(qsab.h_pos.data(), pos_buf, static_cast<std::size_t>(n) * 4);
    }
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
    if (hcg.capturing) {
        // v0252-qwen4-dgraph: a captured decode row: the raw key into this layer's deferred row, pooled by the next host
        // step (qsaDeferred); the attention below reads nothing of the indexer cache
        if (n != 1 || qsab.kd_cur == 0) throw ModelError("QsaUnsupported", "captured QSA forward without its deferred rows");
        matmul(qsa_layers[i].k_proj, h, qsab.kd_cur + static_cast<u64>(qsab.slot[i]) * D * 4, 1, false);
        mark(OpClass::attn);
        attnBlock(layers[i].attn, kvLayer(i), n);
        return;
    }
    if (n <= max_small_batch) {
        // v0252-qwen4-mtp: a small eager forward (an MTP verify): the raw keys stay on the device until qsaRowsPool at the end
        // of the forward (nothing in the forward reads the indexer cache, see the file comment)
        const u64 S = std::max<u32>(qsab.n_slots, 1);
        if (qsab.kr == 0) {
            qsab.kr = alloc(S * max_small_batch * D * 4);
            qsab.pin_rows = std::shared_ptr<void>(hip::hostMalloc(static_cast<std::size_t>(S) * max_small_batch * (D + g.rowFloats()) * 4), hip::hostFree);
        }
        matmul(qsa_layers[i].k_proj, h, qsab.kr + static_cast<u64>(qsab.slot[i]) * max_small_batch * D * 4, n, false);
        qsab.kr_n = n;
        qsab.kr_pend = true;
        mark(OpClass::attn);
        q4prof::lap(stream, q4prof::qsa_idx);
        attnBlock(layers[i].attn, kvLayer(i), n);
        return;
    }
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

// ---------------------------------------------------------------------------
// v0252-qwen4-dgraph: the deferred indexer rows of a captured decode token (forward/hc.cpp decodeStepHc). The graph writes
// each QSA layer's raw key of its one row into kd_cur and the row's position into pos_cur (runHc), after copying the
// previous token's cur to prev; the host pools them later with the same writeRow / upload as qsaAttn above (row by
// row, so the host mirror and the device cache end up as an eager decode leaves them).

void Context::qsaDeferEnsure() {
    qsaEnsure();
    if (qsab.kd_cur != 0) return;
    const u32 D = cfg.q4.idx_dim;
    const u64 S = std::max<u32>(qsab.n_slots, 1);
    const qsa::CacheGeom g{D, cfg.q4.compress, qsa::denseLimit(cfg)};
    qsab.kd_cur = allocZero(S * D * 4);
    qsab.kd_prev = allocZero(S * D * 4);
    qsab.pos_cur = allocZero(4);
    qsab.pos_prev = allocZero(4);
    // pinned staging: [pos (16 bytes)][S][D] raw keys down, [S][2 D] cache rows up (async copies, one stream sync)
    const std::size_t bytes = 16 + static_cast<std::size_t>(S) * D * 4 + static_cast<std::size_t>(S) * g.rowFloats() * 4;
    qsab.pin = std::shared_ptr<void>(hip::hostMalloc(bytes), hip::hostFree);
}

// Pools one deferred row: the same writeRow per QSA layer as qsaAttn, on the host mirror; the touched cache row of each
// layer goes back to the device with an async copy from pinned memory (the next deferred pooling syncs the stream first).
void Context::qsaDeferred(bool prev) {
    bool& pend = prev ? qsab.pend_prev : qsab.pend_cur;
    if (!pend) return;
    pend = false;
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsa::denseLimit(cfg)};
    const qsa::Rope rope{cfg.n_rot, cfg.rope_base};
    const u32 s = prev ? qsab.seq_prev : qsab.seq_cur;
    auto* base = static_cast<unsigned char*>(qsab.pin.get());
    auto* pin_pos = reinterpret_cast<std::int32_t*>(base);
    auto* pin_kd = reinterpret_cast<float*>(base + 16);
    float* pin_up = pin_kd + static_cast<std::size_t>(std::max<u32>(qsab.n_slots, 1)) * D;
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::downloadAsync(pin_pos, prev ? qsab.pos_prev : qsab.pos_cur, 4, stream);
    hip::downloadAsync(pin_kd, prev ? qsab.kd_prev : qsab.kd_cur, static_cast<std::size_t>(qsab.n_slots) * D * 4, stream);
    hip::streamSync(stream);
    q4prof::xfer(t);
    const u32 p = static_cast<u32>(*pin_pos);
    QsaSeqCache& c = qsaSeq(s);
    for (std::size_t i = 0; i < qsab.slot.size(); ++i) {
        if (qsab.slot[i] < 0) continue;
        const std::size_t sl = static_cast<std::size_t>(qsab.slot[i]);
        const std::size_t slot_floats = g.floats() * sl;
        qsa::writeRow(c.host.data() + slot_floats, g, p, pin_kd + sl * D, qsab.h_knorm[i].data(), cfg.eps, rope);
        const std::size_t off = slot_floats + static_cast<std::size_t>(p) * g.rowFloats();
        float* up = pin_up + sl * g.rowFloats();
        std::copy(c.host.data() + off, c.host.data() + off + g.rowFloats(), up);
        hip::uploadAsync(c.dev + off * 4, up, g.rowFloats() * 4, stream);
    }
}

// v0252-qwen4-mtp: the rows a small eager forward left in qsab.kr (qsaAttn above): one download and one sync, then per QSA
// layer the same writeRow of each row in order as qsaAttn's eager path and the touched row range back to the device (async
// from pinned memory; the next pooling syncs before it reuses the staging).
void Context::qsaRowsPool() {
    if (!qsab.kr_pend) return;
    qsab.kr_pend = false;
    const u32 n = qsab.kr_n;
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsa::denseLimit(cfg)};
    const qsa::Rope rope{cfg.n_rot, cfg.rope_base};
    const u64 S = std::max<u32>(qsab.n_slots, 1);
    auto* pin_k = static_cast<float*>(qsab.pin_rows.get());
    float* pin_up = pin_k + S * max_small_batch * D;
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::downloadAsync(pin_k, qsab.kr, static_cast<std::size_t>(S) * max_small_batch * D * 4, stream);
    hip::streamSync(stream);
    q4prof::xfer(t);
    for (std::size_t i = 0; i < qsab.slot.size(); ++i) {
        if (qsab.slot[i] < 0) continue;
        const std::size_t sl = static_cast<std::size_t>(qsab.slot[i]);
        const std::size_t slot_floats = g.floats() * sl;
        std::vector<std::pair<u32, u32>> span(qsab.seqs.size() + n, {~0u, 0u});
        for (u32 r = 0; r < n; ++r) {
            const u32 s = qsab.h_seq[r];
            const u32 p = static_cast<u32>(qsab.h_pos[r]);
            QsaSeqCache& c = qsaSeq(s);
            if (span.size() <= s) span.resize(static_cast<std::size_t>(s) + 1, {~0u, 0u});
            qsa::writeRow(c.host.data() + slot_floats, g, p, pin_k + (sl * max_small_batch + r) * D, qsab.h_knorm[i].data(), cfg.eps, rope);
            span[s].first = std::min(span[s].first, p);
            span[s].second = std::max(span[s].second, p);
        }
        std::size_t up_off = sl * max_small_batch * g.rowFloats();
        for (u32 s = 0; s < span.size(); ++s) {
            if (span[s].first == ~0u) continue;
            const QsaSeqCache& c = qsab.seqs[s];
            const std::size_t off = slot_floats + static_cast<std::size_t>(span[s].first) * g.rowFloats();
            const std::size_t cnt = static_cast<std::size_t>(span[s].second - span[s].first + 1) * g.rowFloats();
            if (up_off + cnt > (sl + 1) * max_small_batch * g.rowFloats()) {
                hip::upload(c.dev + off * 4, c.host.data() + off, cnt * 4);  // (a span wider than the staging: rows of several sequences)
                continue;
            }
            std::copy(c.host.data() + off, c.host.data() + off + cnt, pin_up + up_off);
            hip::uploadAsync(c.dev + off * 4, pin_up + up_off, cnt * 4, stream);
            up_off += cnt;
        }
    }
}

void Context::qsaFlush() {
    qsaRowsPool();
    qsaDeferred(true);
    qsaDeferred(false);
}

}  // namespace whirl::qwen35
