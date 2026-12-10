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

// v0252-qwen4-sparse (PLAN V1-166): with WHIRL_QSA_SPARSE=1 a sequence may run past the limit: the indexer cache holds
// max_ctx rows (qsaRows), and a forward with a row past the limit runs the block-sparse path at the end of this file
// (qsaSparseAttn: kernels/gfx1151/qsa.hip). Forwards within the limit are unchanged. Without the switch: as above.

#include "../forward_internal.h"

#include "whirl/qsa.h"

#include "q4prof.h"  // v0252-qwen4-prof: WHIRL_Q4PROF stage timer (default off)

#include <algorithm>  // v0252-qwen4-qsaunion
#include <cstdio>  // v0252-qwen4-sparse: WHIRL_QSA_DUMPSEL
#include <cstdlib>  // v0252-qwen4-qsaunion: std::strtoul, std::atexit
#include <chrono>  // v0252-qwen4-r97c0: WHIRL_QSA_PFTIME
#include <cmath>  // v0252-qwen4-r97c0: std::fabs (WHIRL_QSA_PFCHECK)
#include <cstring>  // v0252-qwen4-r97c0: std::memcmp (WHIRL_QSA_PFCHECK)
#include <vector>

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
        const qsa::CacheGeom g{cfg.q4.idx_dim, cfg.q4.compress, qsaRows()};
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
    // v0252-qwen4-sparse: past the dense limit the block-sparse path when it is available, else the refusal as before
    qsab.sparse_fwd = qsaSparseNeeded(static_cast<u64>(top));
}

// One attention layer of a QSA model: the indexer cache write, then the dense attention (equal to QSA up to the limit).
void Context::qsaAttn(std::size_t i, u32 n) {
    if (qsa_layers.size() != layers.size() || qsa_layers[i].k_proj.ptr == 0) throw ModelError("QsaUnsupported", "indexer weights not bound");
    qsaEnsure();
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsaRows()};
    const qsa::Rope rope{cfg.n_rot, cfg.rope_base};
    const std::size_t slot_floats = g.floats() * static_cast<std::size_t>(qsab.slot[i]);
    if (hcg.capturing) {
        // v0252-qwen4-dgraph: a captured decode row: the raw key into this layer's deferred row, pooled by the next host
        // step (qsaDeferred); the attention below reads nothing of the indexer cache
        if (n != 1 || qsab.kd_cur == 0) throw ModelError("QsaUnsupported", "captured QSA forward without its deferred rows");
        matmul(qsa_layers[i].k_proj, h, qsab.kd_cur + static_cast<u64>(qsab.slot[i]) * D * 4, 1, false);
        if (qsab.sparse_fwd) {  // v0252-qwen4-sparse: this token's row into the device cache (pooled there), then sparse attention
            qsaDevRows(i, 1, qsab.kd_cur + static_cast<u64>(qsab.slot[i]) * D * 4, D);
            qsaSparseAttn(i, n);
            return;
        }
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
        if (qsab.sparse_fwd) {  // v0252-qwen4-sparse: the rows into the device cache now (the host pooling still follows)
            qsaDevRows(i, n, qsab.kr + static_cast<u64>(qsab.slot[i]) * max_small_batch * D * 4, D);
            mark(OpClass::attn);
            q4prof::lap(stream, q4prof::qsa_idx);
            qsaSparseAttn(i, n);
            return;
        }
        mark(OpClass::attn);
        q4prof::lap(stream, q4prof::qsa_idx);
        attnBlock(layers[i].attn, kvLayer(i), n);
        return;
    }
    if (bplan == nullptr && qsaPfOn()) {
        // v0252-qwen4-r97c0 (PLAN V1-169): the cache rows of this forward on the device (raw key copy + pooled keys, the
        // reference's order), no host stop here; the host mirror is owed to the next host step (qsaPfPool). A forward with
        // rows of several sequences keeps the host path below (qsaDevRows writes cur_seq's cache only).
        matmul(qsa_layers[i].k_proj, h, qsab.kraw, n, false);
        qsaDevRows(i, n, qsab.kraw, D);
        qsab.pf_pend = true;
        qsab.pf_n = n;
        qsab.pf_seq = cur_seq;
        qsaPfTail(i, n);  // try3: the incomplete block's rows the next host pooling reads, gathered on the device
        mark(OpClass::attn);
        q4prof::lap(stream, q4prof::qsa_idx);
        if (qsab.sparse_fwd) {
            qsaSparseAttn(i, n);
            return;
        }
        attnBlock(layers[i].attn, kvLayer(i), n);
        return;
    }
    matmul(qsa_layers[i].k_proj, h, qsab.kraw, n, false);
    if (qsab.h_kraw.size() < static_cast<std::size_t>(n) * D) qsab.h_kraw.resize(static_cast<std::size_t>(n) * D);
    hip::streamSync(stream);
    hip::download(qsab.h_kraw.data(), qsab.kraw, static_cast<std::size_t>(n) * D * 4);
    // v0252-qwen4-r97c0: the stale rows (a device-written prefill's) each row's block reads, all before any host write
    for (u32 t = 0; t < n; ++t) {
        const u32 p = static_cast<u32>(qsab.h_pos[t]);
        qsaHostRows(qsab.h_seq[t], p + 1 >= g.c ? p + 1 - g.c : 0, p);
    }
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
    if (qsab.sparse_fwd) {  // v0252-qwen4-sparse: the cache rows of this forward are on the device (synchronous upload above)
        qsaSparseAttn(i, n);
        return;
    }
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
    const qsa::CacheGeom g{D, cfg.q4.compress, qsaRows()};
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
    qsaPfPool();  // v0252-qwen4-r97c0: a device-written prefill's host mirror rows come first (earlier positions)
    bool& pend = prev ? qsab.pend_prev : qsab.pend_cur;
    if (!pend) return;
    pend = false;
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsaRows()};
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
    qsaHostRows(s, p + 1 >= g.c ? p + 1 - g.c : 0, p);  // v0252-qwen4-r97c0: stale rows of a device-written prefill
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
void Context::qsaRowsPool(bool pf) {
    if (pf) qsaPfPool();
    if (!qsab.kr_pend) return;
    qsab.kr_pend = false;
    const u32 n = qsab.kr_n;
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsaRows()};
    const qsa::Rope rope{cfg.n_rot, cfg.rope_base};
    const u64 S = std::max<u32>(qsab.n_slots, 1);
    auto* pin_k = static_cast<float*>(qsab.pin_rows.get());
    float* pin_up = pin_k + S * max_small_batch * D;
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::downloadAsync(pin_k, qsab.kr, static_cast<std::size_t>(S) * max_small_batch * D * 4, stream);
    hip::streamSync(stream);
    q4prof::xfer(t);
    // v0252-qwen4-r97c0: the stale rows (a device-written prefill's) each row's block reads, all before any host write
    for (u32 t = 0; t < n; ++t) {
        const u32 p = static_cast<u32>(qsab.h_pos[t]);
        qsaHostRows(qsab.h_seq[t], p + 1 >= g.c ? p + 1 - g.c : 0, p);
    }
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

// v0252-qwen4-r97c0 (PLAN V1-169): numerics flag qsa_pfdev (gfx1201 balance / fast default on, WHIRL_QSA_PFDEV=1 / =0) turns on the device-written prefill cache rows (qsaAttn) in balance /
// fast (the device pooled keys differ from the host ones in the last bits of the RoPE: never precise).
// WHIRL_QSA_PFDEV=2: the same, but the host mirror is filled in full at the next host step (try1's form, kept for the probe).
bool Context::qsaPfOn() {
    if (qsab.pf_env < 0) {
        const auto v = platform::env::get("WHIRL_QSA_PFDEV");
        const bool ok = k.qsa_kstore != nullptr && k.qsa_kpool != nullptr;  // (kernels in the code object)
        // the plan flag (numerics loadFlags: the card's per-mode default, WHIRL_QSA_PFDEV=1 / =0 force it; precise never);
        // WHIRL_QSA_PFDEV=2 (probe): the full host mirror at the next host step instead of the lazy fetch
        qsab.pf_env = (!ok || !nf().qsa_pfdev) ? 0 : (v && *v == "2") ? 2 : 1;
        const auto c = platform::env::get("WHIRL_QSA_PFCHECK");
        qsab.pf_check = (c && *c == "1") ? 1 : 0;
        const auto t = platform::env::get("WHIRL_QSA_PFTIME");
        qsab.pf_time = (t && *t == "1") ? 1 : 0;
    }
    return qsab.pf_env >= 1 && num_plan.mode != numerics::Mode::precise;
}

// The host mirror rows [lo, hi] of sequence s, in every QSA layer, before a host writeRow may read them (its block's
// earlier raw keys): the rows a WHIRL_QSA_PFDEV prefill wrote only on the device (c.st_lo .. c.st_hi) are downloaded
// once, then no longer stale. The device cache is always current (every host write is uploaded), so a refetch is harmless.
void Context::qsaHostRows(u32 s, u32 lo, u32 hi) {
    if (s >= qsab.seqs.size()) return;
    QsaSeqCache& c = qsab.seqs[s];
    if (c.st_lo > c.st_hi) return;
    const u32 a = std::max(lo, c.st_lo), b = std::min(hi, c.st_hi);
    if (a > b) return;
    const auto t0 = std::chrono::steady_clock::now();
    const qsa::CacheGeom g{cfg.q4.idx_dim, cfg.q4.compress, qsaRows()};
    const std::size_t rf = g.rowFloats();
    hip::streamSync(stream);
    for (std::size_t i = 0; i < qsab.slot.size(); ++i) {
        if (qsab.slot[i] < 0) continue;
        const std::size_t off = g.floats() * static_cast<std::size_t>(qsab.slot[i]) + static_cast<std::size_t>(a) * rf;
        hip::download(c.host.data() + off, c.dev + off * 4, static_cast<std::size_t>(b - a + 1) * rf * 4);
    }
    if (a <= c.st_lo) {
        if (b >= c.st_hi) c.st_lo = 1, c.st_hi = 0;  // all fetched
        else c.st_lo = b + 1;
    } else if (b >= c.st_hi) {
        c.st_hi = a - 1;
    }  // (a range inside: the hull stays; the refetch is harmless)
    if (qsab.pf_time == 1)
        std::fprintf(stderr, "[qsa-pftime] host rows %u..%u fetched in %.3f ms\n", a, b,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// v0252-qwen4-r97c0 try3: per QSA layer of a WHIRL_QSA_PFDEV=1 prefill (no PFCHECK), the rows of the block the forward's
// last row leaves incomplete ([tlo, hi], at most c - 1 rows; none when the last row completes a block) are copied on the
// device (async, stream order after qsa_kstore / qsa_kpool) into pf_tail [slot][c][2 D]; qsaPfPool fetches all of them
// with one download at the next host step, so the first decode pooling (which reads exactly those raw keys) needs no
// per-layer synchronous download. Rows further back stay stale for qsaHostRows (a rewind / re-run).
void Context::qsaPfTail(std::size_t i, u32 n) {
    qsab.pf_tn = 0;
    if (qsab.pf_env != 1 || qsab.pf_check == 1) return;
    const qsa::CacheGeom g{cfg.q4.idx_dim, cfg.q4.compress, qsaRows()};
    u32 hi = 0;
    bool any = false;
    for (u32 t = 0; t < n; ++t) {
        const u32 p = static_cast<u32>(qsab.h_pos[t]);
        if (p >= g.rows) continue;
        hi = any ? std::max(hi, p) : p;
        any = true;
    }
    if (!any) return;
    const u32 tlo = (hi + 1) / g.c * g.c;
    if (tlo > hi) return;  // the last row completes its block
    const std::size_t rf = g.rowFloats();
    const u64 S = std::max<u32>(qsab.n_slots, 1);
    if (qsab.pf_tail == 0) qsab.pf_tail = alloc(S * g.c * rf * 4);
    const std::size_t sl = static_cast<std::size_t>(qsab.slot[i]);
    const DevPtr cache = qsaSeq(cur_seq).dev;
    hip::copyAsync(qsab.pf_tail + sl * g.c * rf * 4, cache + (g.floats() * sl + static_cast<std::size_t>(tlo) * rf) * 4,
                   static_cast<std::size_t>(hi - tlo + 1) * rf * 4, stream);
    qsab.pf_tlo = tlo;
    qsab.pf_tn = hi - tlo + 1;
}

// The end of a WHIRL_QSA_PFDEV prefill forward's bookkeeping, at the next host step. PFDEV=1 (and no PFCHECK): the
// forward's rows only join the sequence's stale range (qsaHostRows fetches the few a later host pooling needs). PFDEV=2
// or WHIRL_QSA_PFCHECK=1: one sync, per QSA layer one download of the forward's rows and the host writeRow of each (the
// host mirror in full); PFCHECK compares the device pooled key of every completed block with the host one (count, max
// absolute / relative difference, the first differing keys) on stderr.
void Context::qsaPfPool() {
    if (!qsab.pf_pend) return;
    qsab.pf_pend = false;
    const u32 n = qsab.pf_n;
    const u32 D = cfg.q4.idx_dim;
    const qsa::CacheGeom g{D, cfg.q4.compress, qsaRows()};
    const qsa::Rope rope{cfg.n_rot, cfg.rope_base};
    const std::size_t rf = g.rowFloats();
    u32 lo = ~0u, hi = 0;
    for (u32 t = 0; t < n; ++t) {
        const u32 p = static_cast<u32>(qsab.h_pos[t]);
        if (p >= g.rows) continue;  // (qsa_kstore skips such a row as well)
        lo = std::min(lo, p);
        hi = std::max(hi, p);
    }
    if (lo > hi) return;
    QsaSeqCache& c = qsaSeq(qsab.pf_seq);
    if (qsab.pf_env == 1 && qsab.pf_check != 1) {
        if (c.st_lo > c.st_hi) c.st_lo = lo, c.st_hi = hi;
        else c.st_lo = std::min(c.st_lo, lo), c.st_hi = std::max(c.st_hi, hi);
        // try3: the gathered tail rows (qsaPfTail) in one download, into the host mirror; they are no longer stale
        if (qsab.pf_tn > 0 && qsab.pf_tlo + qsab.pf_tn - 1 == hi && c.st_hi == hi) {
            const auto t0 = std::chrono::steady_clock::now();
            const u32 tn = qsab.pf_tn, tlo = qsab.pf_tlo;
            const u64 S = std::max<u32>(qsab.n_slots, 1);
            if (qsab.h_pf.size() < S * g.c * rf) qsab.h_pf.resize(S * g.c * rf);
            hip::streamSync(stream);
            hip::download(qsab.h_pf.data(), qsab.pf_tail, static_cast<std::size_t>(S) * g.c * rf * 4);
            for (std::size_t i = 0; i < qsab.slot.size(); ++i) {
                if (qsab.slot[i] < 0) continue;
                const std::size_t sl = static_cast<std::size_t>(qsab.slot[i]);
                std::copy(qsab.h_pf.data() + sl * g.c * rf, qsab.h_pf.data() + sl * g.c * rf + static_cast<std::size_t>(tn) * rf,
                          c.host.data() + g.floats() * sl + static_cast<std::size_t>(tlo) * rf);
            }
            if (tlo <= c.st_lo) c.st_lo = 1, c.st_hi = 0;
            else c.st_hi = tlo - 1;
            if (qsab.pf_time == 1)
                std::fprintf(stderr, "[qsa-pftime] tail rows %u..%u (one download) in %.3f ms\n", tlo, hi,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        qsab.pf_tn = 0;
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    qsaHostRows(qsab.pf_seq, lo + 1 >= g.c ? lo + 1 - g.c : 0, lo);  // a block's earlier rows (none stale in this form)
    const std::size_t rows = static_cast<std::size_t>(hi - lo) + 1;
    if (qsab.h_pf.size() < rows * rf) qsab.h_pf.resize(rows * rf);
    hip::streamSync(stream);
    u64 pooled = 0, bad = 0, shown = 0;
    double max_abs = 0, max_rel = 0;
    for (std::size_t i = 0; i < qsab.slot.size(); ++i) {
        if (qsab.slot[i] < 0) continue;
        const std::size_t slot_floats = g.floats() * static_cast<std::size_t>(qsab.slot[i]);
        hip::download(qsab.h_pf.data(), c.dev + (slot_floats + static_cast<std::size_t>(lo) * rf) * 4, rows * rf * 4);
        for (u32 t = 0; t < n; ++t) {
            const u32 p = static_cast<u32>(qsab.h_pos[t]);
            if (p >= g.rows) continue;
            const float* dev_row = qsab.h_pf.data() + static_cast<std::size_t>(p - lo) * rf;
            qsa::writeRow(c.host.data() + slot_floats, g, p, dev_row, qsab.h_knorm[i].data(), cfg.eps, rope);
            if (qsab.pf_check == 1 && (p + 1) % g.c == 0) {
                ++pooled;
                const float* hk = c.host.data() + slot_floats + static_cast<std::size_t>(p) * rf + D;
                const float* dk = dev_row + D;
                if (std::memcmp(hk, dk, static_cast<std::size_t>(D) * 4) == 0) continue;
                ++bad;
                u32 nd = 0, e0 = D;
                double ka = 0, kr = 0;
                for (u32 e = 0; e < D; ++e) {
                    if (hk[e] == dk[e]) continue;
                    ++nd;
                    if (e0 == D) e0 = e;
                    const double d = std::fabs(static_cast<double>(hk[e]) - dk[e]);
                    ka = std::max(ka, d);
                    kr = std::max(kr, d / std::max(std::fabs(static_cast<double>(hk[e])), 1e-30));
                }
                max_abs = std::max(max_abs, ka);
                max_rel = std::max(max_rel, kr);
                if (shown++ < 4)
                    std::fprintf(stderr, "[qsa-pfcheck] layer %zu pos %u: %u of %u values differ, first e %u host %.9g dev %.9g, max abs %.3g rel %.3g\n",
                                 i, p, nd, D, e0, hk[e0], dk[e0], ka, kr);
            }
        }
    }
    // these rows are on the host now
    if (c.st_lo <= c.st_hi && lo <= c.st_lo && hi >= c.st_hi) c.st_lo = 1, c.st_hi = 0;
    if (qsab.pf_check == 1)
        std::fprintf(stderr, "[qsa-pfcheck] rows %u..%u pooled keys %llu differing from the host pooling %llu (max abs %.3g, max rel %.3g)\n", lo, hi,
                     static_cast<unsigned long long>(pooled), static_cast<unsigned long long>(bad), max_abs, max_rel);
    if (qsab.pf_time == 1)
        std::fprintf(stderr, "[qsa-pftime] full host mirror rows %u..%u in %.3f ms\n", lo, hi,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Context::qsaFlush() {
    qsaRowsPool();
    qsaDeferred(true);
    qsaDeferred(false);
}

// ---------------------------------------------------------------------------
// v0252-qwen4-sparse (PLAN V1-166): QSA past the dense limit. A forward whose last row lies past qsa::denseLimit (2051
// tokens for Qwen4-35B-A3B) runs, per QSA layer: the q / k / v projections and the K / V store (attnBlock with
// attn_kv_only), the indexer query (q_proj), then per chunk of kSpRows rows qsa_score (every visible block's score),
// qsa_topk (the budget best blocks + the tail cells) and qsa_attn_* (attention over those cells of the paged KV),
// attn_combine (the existing merge + sigmoid gate) and the o projection. Below the limit nothing here runs (the dense
// attnBlock, bit for bit as before). The decode graph captures the same launches (fixed shapes, lengths from pos_buf).
// WHIRL_QSA_SPARSE=1 turns the path on (default off until its screen is read); off, a longer sequence is refused as before.

namespace {
constexpr u32 kSpRows = 64;     // rows per score / top-k / attention chunk (the scores scratch is kSpRows x max_blocks)
constexpr u32 kSpUnits = 128;   // rows x splits of the attention partials
// v0252-qwen4-qsaunion: rows per score / top-k / vis launch (the scalar attention keeps its kSpRows pieces, so its split
// partition and bits stay as before). WHIRL_QSA_CHUNK=<rows> (a multiple of kSpRows, 64 .. 1024; default 512), capped
// so that the scores scratch stays within 16 MiB at long contexts.
u32 spChunkEnv() {
    static const u32 v = [] {
        const auto e = platform::env::get("WHIRL_QSA_CHUNK");
        u32 r = 8 * kSpRows;
        if (e && !e->empty()) r = static_cast<u32>(std::strtoul(e->c_str(), nullptr, 10));
        r = std::clamp<u32>(r / kSpRows * kSpRows, kSpRows, 1024);
        return r;
    }();
    return v;
}
u32 spChunk(u32 max_blocks) {
    const u64 cap = (16ull << 20) / (static_cast<u64>(std::max<u32>(max_blocks, 1)) * 4) / kSpRows * kSpRows;
    return static_cast<u32>(std::max<u64>(kSpRows, std::min<u64>(spChunkEnv(), cap)));
}
// v0252-qwen4-qsaunion: WHIRL_QSA_SCORE8 (default on, "0" off): qsa_score scores 8-row tiles (each thread keeps its pooled key in registers;
// same arithmetic, same scores); needs idx_dim 128 and idx_heads * idx_dim <= 512, else one row per grid row as before.
int scoreRows() {
    static const int v = [] {
        const auto e = platform::env::get("WHIRL_QSA_SCORE8");
        return (e && *e == "0") ? 1 : 8;
    }();
    return v;
}
// v0252-qwen4-qsaunion: qsa_topk's algorithm, WHIRL_QSA_TOPK (default on) the radix form (same selection, every mode); "0" the bit form.
int topkAlg() {
    static const int v = [] {
        const auto e = platform::env::get("WHIRL_QSA_TOPK");
        return (e && *e == "0") ? 0 : 1;
    }();
    return v;
}
// WHIRL_QSA_TOPKCHK=1 (debug, nothing kept): after every radix top-k the bit form runs again on the same scores and the
// two selections are compared on the host; the counts are printed at exit.
struct TopkChk {
    long long rows = 0, bad = 0;
};
TopkChk& topkChk() {
    static TopkChk c;
    return c;
}
bool topkChkOn() {
    static const bool v = [] {
        const auto e = platform::env::get("WHIRL_QSA_TOPKCHK");
        const bool on = e && *e == "1";
        if (on)
            std::atexit([] {
                std::fprintf(stderr, "qsa topk check: %lld rows compared, %lld differ (radix vs bit form)\n", topkChk().rows, topkChk().bad);
            });
        return on;
    }();
    return v;
}
int kvKernelFormat(KvFormat f) {
    switch (f) {
        case KvFormat::f16: return 0;
        case KvFormat::q8:
        case KvFormat::q8h: return 1;
        case KvFormat::q8v: return 2;
        case KvFormat::q4: return 3;
    }
    return -1;
}
}  // namespace

std::uint32_t Context::qsaRows() {
    if (qsab.rows != 0) return qsab.rows;
    const u32 lim = qsa::denseLimit(cfg);
    u32 r = lim;
    if (qsaSparseReady()) {
        const u32 c = std::max<u32>(cfg.q4.compress, 1);
        r = std::max<u32>(max_ctx, lim + 1);
        r = (r + c - 1) / c * c;
    }
    qsab.rows = r;
    return r;
}

// The sparse path exists on this build / model / mode (the switch, the kernels, the shapes the kernels are written for);
// its scratch is allocated here (before any capture).
bool Context::qsaSparseReady() {
    if (qsab.sparse_env < 0) {
        const auto v = platform::env::get("WHIRL_QSA_SPARSE");
        qsab.sparse_env = (v && *v == "1") ? 1 : 0;
    }
    if (qsab.sparse_env != 1 || !qsa::qsaPath(cfg)) return false;
    const int fmt = kvKernelFormat(kv_fmt);
    if (k.qsa_kstore == nullptr || k.qsa_kpool == nullptr || k.qsa_score == nullptr || k.qsa_topk == nullptr || fmt < 0 ||
        k.qsa_attn[fmt] == nullptr || k.attn_combine == nullptr)
        return false;
    const u32 dim = cfg.q4.idx_dim, H = cfg.q4.idx_heads;
    if (cfg.head_dim != 256 || cfg.n_head_kv == 0 || cfg.n_head % cfg.n_head_kv != 0 || cfg.n_head / cfg.n_head_kv > 8 || dim == 0 || dim > 256 ||
        H == 0 || H > 8 || H * dim > 1024 || cfg.n_rot > dim)
        return false;
    if (qsa_layers.size() != layers.size()) return false;
    if (qsab.qidx == 0 && !hcg.capturing) {
        const u32 c = std::max<u32>(cfg.q4.compress, 1);
        const u32 rows = std::max<u32>(max_ctx, qsa::denseLimit(cfg) + 1);
        qsab.max_blocks = (rows + c - 1) / c;
        qsab.sel_stride = (qsa::blockBudget(cfg) * c + c - 1 + 3) / 4 * 4;
        qsab.qidx = alloc(static_cast<u64>(max_batch) * H * dim * 4);
        const u32 cr = spChunk(qsab.max_blocks);  // v0252-qwen4-qsaunion: rows per score / top-k launch
        qsab.scores = alloc(static_cast<u64>(cr) * qsab.max_blocks * 4);
        qsab.sel = alloc(static_cast<u64>(cr) * qsab.sel_stride * 4);
        qsab.nsel = alloc(static_cast<u64>(cr) * 4);
        qsab.pml = alloc(static_cast<u64>(kSpUnits) * cfg.n_head * 2 * 4);
        qsab.pacc = alloc(static_cast<u64>(kSpUnits) * cfg.n_head * cfg.head_dim * 4);
    }
    return qsab.qidx != 0;
}

// A forward whose last row is at position top - 1: false = dense (top within the limit); true = the sparse path; refused
// when the sparse path cannot run it.
bool Context::qsaSparseNeeded(std::uint64_t top) {
    if (top <= qsa::denseLimit(cfg)) return false;
    std::string why;
    if (!qsaSparseReady())
        why = qsa::contextRefusal(cfg, top) + " (WHIRL_QSA_SPARSE=1 runs the block-sparse path)";
    else if (bplan != nullptr || !psegs.empty())
        why = "qwen4exp sparse attention: a batch of several sequences past " + std::to_string(qsa::denseLimit(cfg)) + " tokens is not supported yet";
    else if (top > qsaRows())
        why = "qwen4exp sparse attention: position " + std::to_string(top) + " past the indexer cache (" + std::to_string(qsaRows()) + " rows)";
    if (!why.empty()) throw ModelError("QsaContextLimit", why);
    return true;
}

// The raw indexer keys of the forward's n rows (kraw, row stride ks floats) into the current sequence's device cache of
// QSA layer i, and the pooled key of every block a row completes (positions from pos_buf).
void Context::qsaDevRows(std::size_t i, u32 n, DevPtr kraw, u32 ks) {
    const u32 dim = cfg.q4.idx_dim;
    const qsa::CacheGeom g{dim, cfg.q4.compress, qsaRows()};
    const DevPtr cache = qsaSeq(cur_seq).dev + g.floats() * static_cast<u64>(qsab.slot[i]) * 4;
    hip::launch(k.qsa_kstore, D(n), D(128), 0, stream, kraw, I(ks), pos_buf, cache, I(dim), I(g.rows));
    hip::launch(k.qsa_kpool, D(n), D(256), 0, stream, cache, pos_buf, qsa_layers[i].k_norm, I(dim), I(cfg.q4.compress), I(g.rows), cfg.eps,
                I(cfg.n_rot), cfg.rope_base);
}

// Debug (WHIRL_QSA_DUMPSEL=<file>, eager forwards only): appends the last row's position, selected cells and block scores of
// trunk layer WHIRL_QSA_DUMPLAYER (default 3) to <file> as text, for the comparison with llama.cpp's indexer_top_k /
// indexer_score (scratch/qwen4_sparse). One sync and download per dump; never inside a capture.
void Context::qsaDumpSel(std::size_t i, u32 r0, u32 rn) {
    static const auto path = platform::env::get("WHIRL_QSA_DUMPSEL");
    if (!path || path->empty() || hcg.capturing) return;
    static const auto lay = platform::env::get("WHIRL_QSA_DUMPLAYER");
    const std::size_t want = lay ? static_cast<std::size_t>(std::stoul(*lay)) : 3;
    if (i != want) return;
    hip::streamSync(stream);
    std::int32_t ns = 0, p = 0;
    hip::download(&ns, qsab.nsel + static_cast<u64>(rn - 1) * 4, 4);
    hip::download(&p, pos_buf + static_cast<u64>(r0 + rn - 1) * 4, 4);
    std::vector<std::int32_t> cells(static_cast<std::size_t>(std::max(ns, 0)));
    if (ns > 0) hip::download(cells.data(), qsab.sel + static_cast<u64>(rn - 1) * qsab.sel_stride * 4, cells.size() * 4);
    const u32 nv = static_cast<u32>(p + 1) / cfg.q4.compress;
    std::vector<float> sc(nv);
    if (nv > 0) hip::download(sc.data(), qsab.scores + static_cast<u64>(rn - 1) * qsab.max_blocks * 4, nv * 4);
    if (std::FILE* f = std::fopen(path->c_str(), "a")) {
        std::fprintf(f, "layer %zu pos %d nsel %d\ncells", i, p, ns);
        for (const std::int32_t x : cells) std::fprintf(f, " %d", x);
        std::fprintf(f, "\nscores");
        for (const float x : sc) std::fprintf(f, " %.9g", x);
        std::fprintf(f, "\n");
        std::fclose(f);
    }
}

// v0252-qwen4-qsagpu (PLAN V1-175, progress/v0252-qwen4-qsagpu.PRIOR_ART.md): the WMMA form of the sparse prefill attention:
// per chunk the same scores and exact top-k as below, then qsa_vis (selection bit rows); after the chunks one f16 K / V copy
// (KG-3 kv_dq_rows_r into ffn_g / ffn_u, as prefillAttn) and one qsa_sxm<NP> over all n rows (attn_sx<NP> masked by the bits,
// llama.cpp's form). Not bitwise the scalar qsa_attn_* (f16 P, WMMA order): balance / fast only. v0252-qwen4-qsaunion: default
// on (paired screens progress/v0252-qwen4-qsaunion.HANDOFF.md); WHIRL_QSA_WMMA=0 turns it off (the scalar qsa_attn_* form). Eager prefill forwards of one sequence with more than max_small_batch rows; otherwise -1 (scalar).
int Context::qsaWmmaPick(u32 n) {
    if (qsab.wmma_env < 0) {
        const auto v = platform::env::get("WHIRL_QSA_WMMA");
        qsab.wmma_env = (v && *v == "0") ? 0 : 1;
    }
    if (qsab.wmma_env != 1 || hcg.capturing || n <= max_small_batch || bplan != nullptr || mtp_batch || num_plan.mode == numerics::Mode::precise)
        return -1;
    const u32 grp = cfg.n_head / cfg.n_head_kv;
    // gfx1151 qsa_sxm2 / 4 / 8 (attn_sx); v0252-qwen4-r97qsa: gfx1201 qsa_kgm2 / 4 (attn_kgv form, NP 2 << idx) in slots 0 / 1
    const int idx = arch == hip::Arch::gfx1201 ? (grp % 4 == 0 ? 1 : grp % 2 == 0 ? 0 : -1)
                                               : (grp % 8 == 0 ? 2 : grp % 4 == 0 ? 1 : grp % 2 == 0 ? 0 : -1);
    if (idx < 0 || k.qsa_vis == nullptr || k.qsa_sxm[idx] == nullptr || cfg.head_dim != 256 || kv_fmt == KvFormat::q8v) return -1;
    const u64 keys = static_cast<u64>(fwd_pos0) + n;
    if (kv_fmt != KvFormat::f16 && (k.kv_dq_rows_r == nullptr || dq_ptab == 0 || keys > dq_rows || keys > kDqMaxKeys)) return -1;
    const u32 words = (qsaRows() + 31) / 32;
    if (words > 4096) return -1;  // qsa.hip QSA_VIS_MAXW; attn_sx MAX_CLS steps (8192) then hold as well
    if (qsab.vis == 0) {
        qsab.vis_words = words;
        qsab.vis = alloc(static_cast<u64>(max_batch) * words * 4);
    }
    return idx;
}

void Context::qsaSparseAttn(std::size_t i, u32 n) {
    const AttnW& a = layers[i].attn;
    if (qsa_layers[i].q_proj.ptr == 0 || qsa_layers[i].q_norm == 0) throw ModelError("QsaUnsupported", "indexer q weights not bound");
    q4prof::subBegin(stream);  // v0252-qwen4-qsaunion: WHIRL_Q4PROF sub-steps (off: returns at once)
    {
        ValueScope<bool> kv_only(attn_kv_only, true);  // q / k / v projections, norm + RoPE, K / V store
        attnBlock(a, kvLayer(i), n);
    }
    q4prof::sub(stream, q4prof::qsa_kvproj);
    matmul(qsa_layers[i].q_proj, h, qsab.qidx, n, false);
    q4prof::sub(stream, q4prof::qsa_qproj);
    const u32 dim = cfg.q4.idx_dim, H = cfg.q4.idx_heads, c = cfg.q4.compress, hd = cfg.head_dim;
    const qsa::CacheGeom g{dim, c, qsaRows()};
    const DevPtr cache = qsaSeq(cur_seq).dev + g.floats() * static_cast<u64>(qsab.slot[i]) * 4;
    const bool batched = bplan != nullptr || mtp_batch;
    const KvArgs kva = kvArgs(kvLayer(i), batched ? kvbase_buf : 0, kv_off);
    const auto fa = k.qsa_attn[kvKernelFormat(kv_fmt)];
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int wm = qsaWmmaPick(n);  // v0252-qwen4-qsagpu: >= 0 = the WMMA form after the chunk loop
    const u32 cr = spChunk(qsab.max_blocks);  // v0252-qwen4-qsaunion: score / top-k / vis rows per launch (kSpRows: as before)
    const int alg = topkAlg();
    for (u32 c0 = 0; c0 < n; c0 += cr) {
        const u32 cn = std::min<u32>(cr, n - c0);
        const DevPtr pos = pos_buf + static_cast<u64>(c0) * 4;
        const int rt = (scoreRows() > 1 && dim == 128 && H * dim <= 512) ? scoreRows() : 1;
        hip::launch(k.qsa_score, D((qsab.max_blocks + 255) / 256, rt > 1 ? (cn + rt - 1) / rt : cn), D(256), 0, stream,
                    qsab.qidx + static_cast<u64>(c0) * H * dim * 4, qsa_layers[i].q_norm, pos, cache, qsab.scores, I(qsab.max_blocks), I(H), I(dim),
                    I(c), cfg.eps, I(cfg.n_rot), cfg.rope_base, I(cn), I(rt));
        q4prof::sub(stream, q4prof::qsa_score);
        hip::launch(k.qsa_topk, D(cn), D(256), 0, stream, qsab.scores, pos, qsab.sel, qsab.nsel, I(qsab.max_blocks), I(qsa::blockBudget(cfg)),
                    I(c), I(qsab.sel_stride), I(alg));
        if (alg == 1 && topkChkOn()) {  // debug: the bit form on the same scores, compared on the host
            hip::streamSync(stream);
            std::vector<std::int32_t> na(cn), nb(cn), sa(static_cast<std::size_t>(cn) * qsab.sel_stride), sb(sa.size());
            hip::download(na.data(), qsab.nsel, static_cast<u64>(cn) * 4);
            hip::download(sa.data(), qsab.sel, sa.size() * 4);
            hip::launch(k.qsa_topk, D(cn), D(256), 0, stream, qsab.scores, pos, qsab.sel, qsab.nsel, I(qsab.max_blocks), I(qsa::blockBudget(cfg)),
                        I(c), I(qsab.sel_stride), I(0));
            hip::streamSync(stream);
            hip::download(nb.data(), qsab.nsel, static_cast<u64>(cn) * 4);
            hip::download(sb.data(), qsab.sel, sb.size() * 4);
            for (u32 t = 0; t < cn; ++t) {
                const std::size_t o = static_cast<std::size_t>(t) * qsab.sel_stride;
                const bool same = na[t] == nb[t] && na[t] >= 0 && std::equal(sa.begin() + o, sa.begin() + o + na[t], sb.begin() + o);
                topkChk().rows += 1;
                topkChk().bad += same ? 0 : 1;
            }
        }
        q4prof::sub(stream, q4prof::qsa_topk);
        if (c0 + cn == n) qsaDumpSel(i, c0, cn);
        if (wm >= 0) {
            hip::launch(k.qsa_vis, D(cn), D(256), 0, stream, qsab.sel, qsab.nsel, I(qsab.sel_stride), qsab.vis, I(qsab.vis_words), I(c0));
            q4prof::sub(stream, q4prof::qsa_vis);
            continue;
        }
        for (u32 r0 = c0; r0 < c0 + cn; r0 += kSpRows) {  // the scalar attention in kSpRows pieces (split partition as before)
            const u32 rn = std::min<u32>(kSpRows, c0 + cn - r0);
            const u64 so = static_cast<u64>(r0 - c0);
            const u32 ns = std::clamp<u32>(kSpUnits / rn, 1, 32);
            const DevPtr qrow = qf + static_cast<u64>(r0) * cfg.n_head * 2 * hd * 4;
            hip::launch(fa, D(cfg.n_head_kv, ns, rn), D(256), 0, stream, qrow, kva, qsab.sel + so * qsab.sel_stride * 4, qsab.nsel + so * 4,
                        I(qsab.sel_stride), I(r0), qsab.pml, qsab.pacc, I(cfg.n_head), I(cfg.n_head_kv), I(hd), I(2 * hd), scale);
            hip::launch(k.attn_combine, D(cfg.n_head, rn), D(256), 0, stream, qsab.pml, qsab.pacc, qrow,
                        attn_out + static_cast<u64>(r0) * cfg.n_head * hd * 4, I(cfg.n_head), I(hd), I(2 * hd), I(ns));
        }
        q4prof::sub(stream, q4prof::qsa_scalar);
    }
    if (wm >= 0 && q4prof::on()) {  // v0252-qwen4-qsaunion: key coverage of the bit rows (measurement only, outside the sub timers)
        hip::streamSync(stream);
        std::int32_t p0 = 0;
        hip::download(&p0, pos_buf, 4);
        std::vector<std::uint32_t> vh(static_cast<std::size_t>(n) * qsab.vis_words);
        hip::download(vh.data(), qsab.vis, vh.size() * 4);
        q4prof::unionRows(vh.data(), n, qsab.vis_words, static_cast<std::uint32_t>(p0));
        q4prof::subBegin(stream);
    }
    if (wm >= 0) {
        const u32 keys = fwd_pos0 + n, row_el = cfg.n_head_kv * hd;
        KvArgs kv = kva;
        if (kv_fmt != KvFormat::f16) {  // keys [0, keys) as f16 rows in ffn_g / ffn_u (prefillAttn's KG-3 copy)
            hip::launch(k.kv_dq_rows_r, D(static_cast<u32>((static_cast<u64>(keys) * row_el + 2047) / 2048)), D(256), 0, stream, kva, ffn_g, ffn_u,
                        I(0), I(keys), I(row_el));
            q4prof::sub(stream, q4prof::qsa_kvcopy);
            kv = KvArgs{};
            kv.k = ffn_g;
            kv.v = ffn_u;
            kv.ptab = dq_ptab;
        }
        const u32 np = 2u << wm;
        // head ranges of at most ~4096 x 128k query-key pairs per launch (Windows TDR), as ops::chooseAttnPrefill
        const u64 work = static_cast<u64>(n) * keys, budget = 4096ull * 131072ull;
        u32 parts = static_cast<u32>(std::min<u64>(cfg.n_head / np, (work + budget - 1) / budget));
        while (parts > 1 && (cfg.n_head / np) % parts != 0) parts += 1;
        const u32 hp = cfg.n_head / parts;
        const u32 cols = 64 / np;
        const bool kgm = arch == hip::Arch::gfx1201;  // v0252-qwen4-r97qsa: qsa_kgm<NP> grid (ceil(n / 16), hp / NP), block 64 * NP
        for (u32 p = 0; p < parts; ++p)
            hip::launch(k.qsa_sxm[wm], kgm ? D((n + 15) / 16, hp / np) : D((n + cols - 1) / cols * (hp / np)), kgm ? D(64 * np) : D(256), 0,
                        stream, qf, kv, attn_out, I(cfg.n_head), I(cfg.n_head_kv), I(2 * hd), pos_buf, I(n), scale, I(p * hp), qsab.vis,
                        I(qsab.vis_words));
        q4prof::sub(stream, q4prof::qsa_main);
    }
    mark(OpClass::attn);
    matmul(a.o, attn_out, x, n, true);
    q4prof::sub(stream, q4prof::qsa_oproj);
}

}  // namespace whirl::qwen35
