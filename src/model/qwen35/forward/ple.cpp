// Model forward, the PLE n-gram block of qwen4exp (v0252-qwen4-ple, PLAN V1-161; ADR-0028 amendment 1): Context::pleBlock,
// called by runHc (forward/hc.cpp) on the hc residual hcb.res before the mixers of layer cfg.q4.ple_layer, in decode,
// verify and prefill alike (they all go through run -> runHc). A qwen35 / qwen35moe model never comes here
// (cfg.q4.ple is false). Formulas: llama.cpp b12969 src/models/qwen4exp.cpp build_inp_ple / build_ple
// (progress\v0252-qwen4-ple.PRIOR_ART.md section 1); the CPU reference is whirl/ple.h.
// SPDX-License-Identifier: Apache-2.0
//
// PLUMBING ONLY (V1-161): the row hash and the table rows run on the host (ple_src, the mode's table file), the key / value
// GEMVs on the existing matmul (blk.L.ple_key / ple_value), the rest (gate, gated value, grouped norm, dilated conv,
// injection) on the host through whirl/ple.h after a stream sync - there is no PLE kernel yet (V1-166). Not run on a GPU
// yet (the first run is V1-165). The rows' tokens and positions are read back from the device (ids / pos_buf), so device-
// resident decode and E1 verify rows work the same as host rows. The history of a sequence is keyed by position (ple.h
// History): a verify that keeps only some drafts needs no rollback, the next forward rewrites the later positions in order.
// A sequence whose run starts at position 0 drops its history first. Restoring a sequence from a prefix-cache checkpoint or
// the SSD tier must also restore its History (the last hist() conv rows and nprev() tokens): V1-164.
// v0252-qwen4-dgraph: a one-row block (decode; in the decode graph it is the host step between graph a and the rest) moves
// its rows through pinned memory with async copies (two stream syncs instead of seven synchronous copies), and first pools
// the previous decode-graph token's QSA indexer rows (qsaDeferred). Same data and host arithmetic, same bits.
// v0252-qwen4-pledev (V1-175): by default (WHIRL_PLE_DEV=0: the host path) a prefill block (more than max_small_batch rows of one sequence at
// consecutive positions, no batch plan) runs the gate / grouped norms / conv / injection on the device (ple_gate_x,
// ple_conv_inject: kernels/shared/ple_rows_kernels.h) in the host reference's arithmetic order with the UCRT-matching exp, so
// the residual gets the host path's bits in every mode: no key / value / residual read-back, no residual upload. The conv
// input rows of the hist positions before the block go up from the History (xh); the block's last hist() + kRollbackRows conv
// input rows come back asynchronously (pinned) and enter the History at the start of the next block (which syncs anyway), in
// position order - the same History the host path leaves. Decode and verify blocks stay on the host.

#include "../forward_internal.h"

#include "whirl/ple.h"

#include <algorithm>
#include <cmath>

#include "q4prof.h"  // v0252-qwen4-prof: WHIRL_Q4PROF stage timer (default off); also platform::env (WHIRL_PLE_DEV)

namespace whirl::qwen35 {

struct Context::PleState {
    whirl::ple::Dims d;
    std::vector<float> nk, nq, nc, cw;  // host copies of the norms [hc E] and the conv [hc E][K]
    std::vector<whirl::ple::History> hist;     // one per sequence index
    DevPtr emb = 0, key = 0, val = 0;   // [max_batch][E], [max_batch][hc E], [max_batch][E] f32
    std::vector<float> h_emb, h_key, h_val, h_res;
    std::vector<std::int32_t> h_ids, h_pos;
    std::vector<std::uint32_t> rows;
    std::vector<whirl::ple::RowMeta> meta;
    // v0252-qwen4-dgraph: pinned staging of a one-row block; v0252-qwen4-mtp: of a block of up to max_small_batch rows (a
    // verify): [ids][pos] (max_small_batch i32 each), then [rows][E] emb, [rows][W] key, [rows][E] val, [rows][W] res f32
    std::shared_ptr<void> pin;
    // v0252-qwen4-pledev: the device path (dev_env: WHIRL_PLE_DEV, -1 = not read yet); gate [max_batch][hc], xh [hist][W]
    int dev_env = -1;
    DevPtr gate = 0, xh = 0;
    std::vector<float> h_xh;
    std::shared_ptr<void> xpin;  // [hist + kRollbackRows][W] f32: the last conv input rows of a device block
    u32 pend_rows = 0, pend_seq = 0;
    std::int64_t pend_pos0 = 0;  // position of xpin row 0
    // v0252-qwen4-pleov: WHIRL_PLE_EARLY (-1 = not read yet; default 0); early_n = rows pleEarly prepared for this forward
    int early_env = -1;
    u32 early_n = 0;
};

namespace {

template <class T>
void toHost(hip::Stream s, std::vector<T>& v, DevPtr src, u64 count) {
    if (v.size() < count) v.resize(static_cast<std::size_t>(count));
    hip::streamSync(s);
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::download(v.data(), src, static_cast<std::size_t>(count * sizeof(T)));
    q4prof::xfer(t);
}

}  // namespace

void Context::pleState() {
    if (ple_src == nullptr) throw ModelError("PleUnsupported", "PLE n-gram table not opened (--ngram / --ngram-fast)");
    if (ple_w.key.ptr == 0 || ple_w.value.ptr == 0 || ple_w.norm_key == 0 || ple_w.norm_query == 0 || ple_w.norm_conv == 0 || ple_w.conv == 0)
        throw ModelError("PleUnsupported", "PLE weights not bound");
    const u32 E = cfg.n_embd;
    const u64 W = cfg.q4.hcWidth(E);
    if (static_cast<u64>(ple_src->heads()) * ple_src->dim() != E) throw ModelError("PleUnsupported", "PLE table rows do not make n_embd");
    if (!ple_st || ple_st->emb == 0) {
        q4prof::subBegin(stream);
        pleHostState();
        PleState& st = *ple_st;
        st.emb = alloc(static_cast<u64>(max_batch) * E * 4);
        st.key = alloc(static_cast<u64>(max_batch) * W * 4);
        st.val = alloc(static_cast<u64>(max_batch) * E * 4);
        q4prof::sub(stream, q4prof::ple_init);
    }
}

// the state's host side: norm / conv host copies (made once)
void Context::pleHostState() {
    if (ple_st) return;
    const u64 W = cfg.q4.hcWidth(cfg.n_embd);
    auto st = std::make_shared<PleState>();
    st->d = whirl::ple::dimsOf(cfg);
    const u64 K = cfg.q4.ple_conv;
    toHost(stream, st->nk, ple_w.norm_key, W);
    toHost(stream, st->nq, ple_w.norm_query, W);
    toHost(stream, st->nc, ple_w.norm_conv, W);
    toHost(stream, st->cw, ple_w.conv, W * K);
    ple_st = std::move(st);
}

// v0252-qwen4-pleov: at the end of a load (WHIRL_PLE_WARM: unset = device::Profile::ple_overlap, gfx1201 on, gfx1151 off;
// =1 / =0 force it; off = at the first block, as before), the PLE state's host
// side: the norm / conv host copies and the device path's pinned conv-row buffer (hipHostMalloc: pinned host memory, no
// VRAM). The device buffers stay at the first block (pleState / pleDevBlock): they are not in the load's VRAM fit, and the
// server sizes its shared KV pool after the load. Same contents, made earlier: same bits.
void Context::pleWarm() {
    if (!whirl::ple::plePath(cfg) || ple_src == nullptr || ple_w.norm_key == 0 || ple_w.norm_query == 0 || ple_w.norm_conv == 0 ||
        ple_w.conv == 0)
        return;
    const auto v = platform::env::get("WHIRL_PLE_WARM");
    const bool on = (v && *v == "1") ? true : (v && *v == "0") ? false : device::profile(arch).ple_overlap;  // unset: the profile
    if (!on) return;
    pleHostState();
    PleState& S = *ple_st;
    const u64 W = cfg.q4.hcWidth(cfg.n_embd);
    if (!S.xpin && k.ple_gate_x != nullptr && k.ple_conv_inject != nullptr && S.d.hist() <= 32)
        S.xpin = std::shared_ptr<void>(hip::hostMalloc(static_cast<std::size_t>(S.d.hist() + whirl::ple::kRollbackRows) * W * 4), hip::hostFree);
}

// v0252-qwen4-pleov: a prefill block's host part before the embedding is enqueued (WHIRL_PLE_EARLY: unset = the profile's
// ple_overlap, gfx1201 on, gfx1151 off; =1 / =0 force it). Only
// blocks pleBlock would read through the non-pinned path (more than max_small_batch rows, not inside a graph capture).
void Context::pleEarly(u32 n) {
    if (ple_st) ple_st->early_n = 0;
    if (!whirl::ple::plePath(cfg) || n <= max_small_batch || hcg.capturing) return;
    pleState();
    PleState& S = *ple_st;
    if (S.early_env < 0) {
        // unset: the device profile's default (gfx1201 on, gfx1151 off); =1 / =0 force it
        const auto v = platform::env::get("WHIRL_PLE_EARLY");
        S.early_env = (v && *v == "1") ? 1 : (v && *v == "0") ? 0 : device::profile(arch).ple_overlap ? 1 : 0;
    }
    if (S.early_env != 1) return;
    pleRead(n);
    S.early_n = n;
}

// v0252-qwen4-pleov: the rest of pleEarly's host part, after runHc enqueued the embedding / hc init (the GPU runs them now)
void Context::pleEarlyRows(u32 n) {
    if (!ple_st || ple_st->early_n != n) return;
    pleRows(n);
}

void Context::pleHost(u32 n) {
    pleRead(n);
    pleRows(n);
}

void Context::pleRead(u32 n) {
    PleState& S = *ple_st;
    const u32 E = cfg.n_embd;
    const u64 W = cfg.q4.hcWidth(E);
    // the rows: tokens and positions as the embedding / attention read them (device-resident decode and E1 rows included)
    // v0252-qwen4-dgraph: one row (decode) through pinned memory and async copies: one sync here, one before applyRows;
    // v0252-qwen4-mtp: the same for up to max_small_batch rows (an MTP verify): the same data, two syncs instead of seven
    constexpr u32 pin_rows = max_small_batch;
    const bool one = n <= pin_rows;
    q4prof::subBegin(stream);
    // the staging is pinned at the first small block (a decode step or a verify), not at the first block (a prefill:
    // hipHostMalloc inside the prefill cost ~1% of a 1725-token prefill, timing_final.txt)
    if (one && !S.pin)
        S.pin = std::shared_ptr<void>(
            hip::hostMalloc(2 * pin_rows * 4 + static_cast<std::size_t>(pin_rows) * (2 * static_cast<std::size_t>(E) + 2 * static_cast<std::size_t>(W)) * 4),
            hip::hostFree);
    auto* pin_i = static_cast<std::int32_t*>(S.pin.get());
    if (one) {
        if (S.h_ids.size() < n) S.h_ids.resize(n);
        if (S.h_pos.size() < n) S.h_pos.resize(n);
        const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
        hip::downloadAsync(pin_i, ids, static_cast<std::size_t>(n) * 4, stream);
        hip::downloadAsync(pin_i + pin_rows, pos_buf, static_cast<std::size_t>(n) * 4, stream);
        hip::streamSync(stream);
        q4prof::xfer(t);
        for (u32 r = 0; r < n; ++r) {
            S.h_ids[r] = pin_i[r];
            S.h_pos[r] = pin_i[pin_rows + r];
        }
    } else {
        toHost(stream, S.h_ids, ids, n);
        toHost(stream, S.h_pos, pos_buf, n);
    }
    q4prof::sub(stream, q4prof::ple_readback);
    S.meta.assign(n, {});
    if (bplan != nullptr) {
        u32 r = 0;
        for (const VSeg& sg : bplan->segs)
            for (u32 k = 0; k < sg.nd + 1 && r < n; ++k) S.meta[r++].seq = sg.seq;
        if (r != n) throw ModelError("PleUnsupported", "verify rows do not match the batch plan");
    } else {
        for (auto& m : S.meta) m.seq = cur_seq;
    }
    for (u32 r = 0; r < n; ++r) {
        S.meta[r].pos = S.h_pos[r];
        S.meta[r].tok = S.h_ids[r];
    }
    // v0252-qwen4-pledev: the conv input rows a device block left (its download finished: the ids read-back above synced)
    if (S.pend_rows != 0) {
        whirl::ple::History& ph = S.hist[S.pend_seq];
        const float* xr = static_cast<const float*>(S.xpin.get());
        for (u32 r = 0; r < S.pend_rows; ++r) ph.putRow(S.pend_pos0 + r, xr + static_cast<std::size_t>(r) * W);
        S.pend_rows = 0;
    }
    // image positions hash as the image token (vision rows injected after the embedding lookup)
    for (u32 k = 0; k < n_inj; ++k)
        for (u32 r = inj[k].row; r < inj[k].row + inj[k].n && r < n; ++r) S.meta[r].tok = -2;  // ngram::kImageToken
    u32 nseq = 0;
    for (const auto& m : S.meta) nseq = std::max(nseq, m.seq + 1);
    if (S.hist.size() < nseq) S.hist.resize(nseq);
    for (u32 r = 0; r < n; ++r) {
        whirl::ple::History& h = S.hist[S.meta[r].seq];
        if (!h.ready()) h.init(S.d);
        // a sequence that starts over (its run begins at position 0) drops what an earlier use of the slot left
        if (S.meta[r].pos == 0 && (r == 0 || S.meta[r - 1].seq != S.meta[r].seq)) h.clear();
    }
}

void Context::pleRows(u32 n) {
    PleState& S = *ple_st;
    const u32 E = cfg.n_embd;
    const u32 H = ple_src->heads();
    q4prof::subBegin(stream);
    S.rows.resize(static_cast<std::size_t>(n) * H);
    whirl::ple::tableRows(S.d, S.meta, S.hist, H,
                   [this](std::int64_t t, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) { ple_src->rowsAt(t, prev, out); },
                   S.rows.data());
    q4prof::sub(stream, q4prof::ple_hash);
    q4prof::lap(stream, q4prof::ple_rows);
    S.h_emb.resize(static_cast<std::size_t>(n) * E);
    ple_src->fetch(S.rows, S.h_emb);
    q4prof::lap(stream, q4prof::ple_fetch);
}

void Context::pleBlock(u32 n) {
    if (!whirl::ple::plePath(cfg)) return;
    pleState();
    PleState& S = *ple_st;
    const u32 E = cfg.n_embd;
    const u64 W = cfg.q4.hcWidth(E);
    qsaDeferred(true);  // v0252-qwen4-dgraph: the previous decode-graph token's indexer rows (this block syncs anyway)
    constexpr u32 pin_rows = max_small_batch;
    const bool one = n <= pin_rows;
    if (S.early_n == n && !one) {
        S.early_n = 0;  // pleEarly did the host part of this forward (before the embedding)
    } else {
        S.early_n = 0;
        pleHost(n);
    }
    float* pin_emb = reinterpret_cast<float*>(static_cast<unsigned char*>(S.pin.get()) + 2 * pin_rows * 4);
    float* pin_key = pin_emb + static_cast<std::size_t>(pin_rows) * E;
    float* pin_val = pin_key + static_cast<std::size_t>(pin_rows) * W;
    float* pin_res = pin_val + static_cast<std::size_t>(pin_rows) * E;
    if (one) {
        std::copy(S.h_emb.begin(), S.h_emb.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(n) * E), pin_emb);
        hip::uploadAsync(S.emb, pin_emb, static_cast<std::size_t>(n) * E * 4, stream);
        xq_src = 0;  // as hcToDev: the conversion caches are keyed by pointer
        x16_src = 0;
    } else {
        hcToDev(S.emb, S.h_emb, static_cast<u64>(n) * E);
    }
    matmul(ple_w.key, S.emb, S.key, n, false);
    matmul(ple_w.value, S.emb, S.val, n, false);
    q4prof::lap(stream, q4prof::ple_gemv);
    if (pleDevBlock(n)) {
        mark(OpClass::misc);
        q4prof::lap(stream, q4prof::ple_host);
        return;
    }
    const whirl::ple::LayerW lw{S.nk.data(), S.nq.data(), S.nc.data(), S.cw.data()};
    if (one) {
        const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
        hip::downloadAsync(pin_key, S.key, static_cast<std::size_t>(n) * W * 4, stream);
        hip::downloadAsync(pin_val, S.val, static_cast<std::size_t>(n) * E * 4, stream);
        hip::downloadAsync(pin_res, hcb.res, static_cast<std::size_t>(n) * W * 4, stream);
        hip::streamSync(stream);
        q4prof::xfer(t);
        whirl::ple::applyRows(S.d, lw, S.meta, S.hist, pin_key, pin_val, pin_res);
        hip::uploadAsync(hcb.res, pin_res, static_cast<std::size_t>(n) * W * 4, stream);  // the next small block syncs before reuse
        xq_src = 0;
        x16_src = 0;
    } else {
        toHost(stream, S.h_key, S.key, static_cast<u64>(n) * W);
        toHost(stream, S.h_val, S.val, static_cast<u64>(n) * E);
        toHost(stream, S.h_res, hcb.res, static_cast<u64>(n) * W);
        whirl::ple::applyRows(S.d, lw, S.meta, S.hist, S.h_key.data(), S.h_val.data(), S.h_res.data());
        hcToDev(hcb.res, S.h_res, static_cast<u64>(n) * W);
    }
    mark(OpClass::misc);
    q4prof::lap(stream, q4prof::ple_host);
}

// v0252-qwen4-pledev: the injection of a prefill block on the device (after the key / value GEMVs); false = not this block
// (switch off, kernels missing, a small block, a batch plan, several sequences or non-consecutive positions): the host path.
bool Context::pleDevBlock(u32 n) {
    PleState& S = *ple_st;
    if (S.dev_env < 0) {
        // default on since 2026-12-07 (main session KEEP; paired AB/BA screen scratch/qwen4_ple/gpu_summary2.txt, prefill on vs
        // off, 95 % interval): R9700 2k precise +32.55 % +-4.23, balance +36.91 % +-9.98, fast +35.97 % +-0.93; 8k +14.39 % +-0.82,
        // +15.17 % +-6.10, +14.42 % +-1.76 (all GAIN); 8060S 2k balance +7.73 % +-4.49, fast +6.70 % +-4.20 (GAIN), precise
        // +6.34 % +-15.15 and 8k OPEN; decode unchanged, no LOSS; precise logits bit-identical on both cards (DONE_bitcmp2).
        // WHIRL_PLE_DEV=0: the host path.
        const auto v = platform::env::get("WHIRL_PLE_DEV");
        S.dev_env = (v && *v == "0") ? 0 : 1;
    }
    const whirl::ple::Dims& d = S.d;
    const u32 hist = d.hist();
    if (S.dev_env != 1 || k.ple_gate_x == nullptr || k.ple_conv_inject == nullptr || n <= max_small_batch || bplan != nullptr ||
        hcg.capturing || hist > 32 || d.kernel == 0 || d.kernel > hist + 1)
        return false;
    for (u32 r = 1; r < n; ++r)
        if (S.h_pos[r] != S.h_pos[0] + static_cast<std::int64_t>(r)) return false;
    const u32 E = d.E, HC = d.hc, W = d.W(), K = d.kernel;
    const u32 keep = std::min(n, hist + whirl::ple::kRollbackRows);
    q4prof::subBegin(stream);
    if (S.gate == 0) {
        S.gate = alloc(static_cast<u64>(max_batch) * HC * 4);
        S.xh = alloc(static_cast<u64>(std::max(hist, 1u)) * W * 4);
    }
    if (!S.xpin)
        S.xpin = std::shared_ptr<void>(hip::hostMalloc(static_cast<std::size_t>(hist + whirl::ple::kRollbackRows) * W * 4), hip::hostFree);
    q4prof::sub(stream, q4prof::ple_init);
    // the conv input rows of the hist positions before the block (the History after this block's clear, as applyRows reads them)
    const std::int64_t p0 = S.h_pos[0];
    const whirl::ple::History& h = S.hist[cur_seq];
    std::uint32_t hmask = 0;
    S.h_xh.assign(static_cast<std::size_t>(hist) * W, 0.0f);
    for (u32 j = 0; j < hist; ++j) {
        const float* row = h.row(p0 - static_cast<std::int64_t>(hist) + j);
        if (row == nullptr) continue;
        std::copy(row, row + W, S.h_xh.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(j) * W));
        hmask |= 1u << j;
    }
    if (hmask != 0) hcToDev(S.xh, S.h_xh, static_cast<u64>(hist) * W);
    q4prof::sub(stream, q4prof::ple_dev_prep);
    const float inv = 1.0f / std::sqrt(static_cast<float>(E));  // as whirl::ple::gate
    // v0252-qwen4-pleg (PLAN V1-169): numerics flag ple_gatep (balance / fast; the card's default, WHIRL_PLE_GATEP=1 / =0;
    // precise never) = ple_gate_xp, one 256-thread block per (row, stream) with tree sums (both objects, E % 4 == 0,
    // E <= 4096); else ple_gate_x, one serial thread per (row, stream) - the host path's bits.
    // v0252-qwen4-r97pleg (PLAN V1-169): numerics flag ple_gates (every mode; the card's default, WHIRL_PLE_GATES=1 / =0) =
    // ple_gate_xs, ple_gate_x's bits with the loads coalesced through LDS: 32 (row, stream) items per 256-thread block
    // (kernels/shared/ple_gates.h PLEGS_ITEMS / PLEGS_THREADS; E % 64 == 0, plegsFits; gfx1201 object only).
    if (nf().ple_gatep && k.ple_gate_xp != nullptr && E % 4 == 0 && E <= 4096)
        hip::launch(k.ple_gate_xp, D(static_cast<u64>(n) * HC), D(256), 0, stream, S.key, S.val, hcb.res, ple_w.norm_key,
                    ple_w.norm_query, ple_w.norm_conv, S.gate, I(n), I(E), I(HC), d.eps, inv);
    else if (nf().ple_gates && k.ple_gate_xs != nullptr && E % 64 == 0)
        hip::launch(k.ple_gate_xs, D((static_cast<u64>(n) * HC + 31) / 32), D(256), 0, stream, S.key, S.val, hcb.res, ple_w.norm_key,
                    ple_w.norm_query, ple_w.norm_conv, S.gate, I(n), I(E), I(HC), d.eps, inv);
    else
        hip::launch(k.ple_gate_x, D((static_cast<u64>(n) * HC + 63) / 64), D(64), 0, stream, S.key, S.val, hcb.res, ple_w.norm_key,
                    ple_w.norm_query, ple_w.norm_conv, S.gate, I(n), I(E), I(HC), d.eps, inv);
    hip::launch(k.ple_conv_inject, D((W + 255) / 256, n), D(256), 0, stream, hcb.res, S.key, S.xh, S.val, S.gate, ple_w.conv, I(E),
                I(HC), I(K), I(d.dil), I(hist), hmask);
    // the block's last conv input rows (S.key now holds x) for the History; applied at the next block's start
    hip::downloadAsync(S.xpin.get(), S.key + static_cast<u64>(n - keep) * W * 4, static_cast<std::size_t>(keep) * W * 4, stream);
    q4prof::sub(stream, q4prof::ple_dev_kern);
    S.pend_rows = keep;
    S.pend_seq = cur_seq;
    S.pend_pos0 = p0 + static_cast<std::int64_t>(n - keep);
    // hcb.res and S.key were rewritten on the device: the conversion caches keyed by pointer are stale
    xq_src = 0;
    x16_src = 0;
    return true;
}

}  // namespace whirl::qwen35
