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

#include "../forward_internal.h"

#include "whirl/ple.h"

#include "q4prof.h"  // v0252-qwen4-prof: WHIRL_Q4PROF stage timer (default off)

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

void Context::pleBlock(u32 n) {
    if (!whirl::ple::plePath(cfg)) return;
    if (ple_src == nullptr) throw ModelError("PleUnsupported", "PLE n-gram table not opened (--ngram / --ngram-fast)");
    if (ple_w.key.ptr == 0 || ple_w.value.ptr == 0 || ple_w.norm_key == 0 || ple_w.norm_query == 0 || ple_w.norm_conv == 0 || ple_w.conv == 0)
        throw ModelError("PleUnsupported", "PLE weights not bound");
    const u32 E = cfg.n_embd;
    const u64 W = cfg.q4.hcWidth(E);
    if (static_cast<u64>(ple_src->heads()) * ple_src->dim() != E) throw ModelError("PleUnsupported", "PLE table rows do not make n_embd");
    if (!ple_st) {
        auto st = std::make_shared<PleState>();
        st->d = whirl::ple::dimsOf(cfg);
        const u64 K = cfg.q4.ple_conv;
        toHost(stream, st->nk, ple_w.norm_key, W);
        toHost(stream, st->nq, ple_w.norm_query, W);
        toHost(stream, st->nc, ple_w.norm_conv, W);
        toHost(stream, st->cw, ple_w.conv, W * K);
        st->emb = alloc(static_cast<u64>(max_batch) * E * 4);
        st->key = alloc(static_cast<u64>(max_batch) * W * 4);
        st->val = alloc(static_cast<u64>(max_batch) * E * 4);
        ple_st = std::move(st);
    }
    PleState& S = *ple_st;
    const u32 H = ple_src->heads();
    // the rows: tokens and positions as the embedding / attention read them (device-resident decode and E1 rows included)
    toHost(stream, S.h_ids, ids, n);
    toHost(stream, S.h_pos, pos_buf, n);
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
    S.rows.resize(static_cast<std::size_t>(n) * H);
    whirl::ple::tableRows(S.d, S.meta, S.hist, H,
                   [this](std::int64_t t, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) { ple_src->rowsAt(t, prev, out); },
                   S.rows.data());
    q4prof::lap(stream, q4prof::ple_rows);
    S.h_emb.resize(static_cast<std::size_t>(n) * E);
    ple_src->fetch(S.rows, S.h_emb);
    q4prof::lap(stream, q4prof::ple_fetch);
    hcToDev(S.emb, S.h_emb, static_cast<u64>(n) * E);
    matmul(ple_w.key, S.emb, S.key, n, false);
    matmul(ple_w.value, S.emb, S.val, n, false);
    q4prof::lap(stream, q4prof::ple_gemv);
    toHost(stream, S.h_key, S.key, static_cast<u64>(n) * W);
    toHost(stream, S.h_val, S.val, static_cast<u64>(n) * E);
    toHost(stream, S.h_res, hcb.res, static_cast<u64>(n) * W);
    const whirl::ple::LayerW lw{S.nk.data(), S.nq.data(), S.nc.data(), S.cw.data()};
    whirl::ple::applyRows(S.d, lw, S.meta, S.hist, S.h_key.data(), S.h_val.data(), S.h_res.data());
    hcToDev(hcb.res, S.h_res, static_cast<u64>(n) * W);
    mark(OpClass::misc);
    q4prof::lap(stream, q4prof::ple_host);
}

}  // namespace whirl::qwen35
