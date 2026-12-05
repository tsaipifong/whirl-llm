// Model forward, the hyper-connection residual of qwen4exp (v0252-qwen4-hc, PLAN V1-160; ADR-0028 amendment 1): the layer
// loop runHc that Context::run takes when hc::hcPath(cfg) (a qwen35 / qwen35moe model never comes here), the mixer
// hcMixRows (grouped RMSNorm -> down (+ inject) -> silu(./hc) -> up -> sigmoid gate -> stream mean) and the combine
// hcCombine (res[s] += block_out * 2 sigmoid(inject[s])). Formulas: llama.cpp b12969 src/models/qwen4exp.cpp
// build_hc_mix / build_hc_combine (progress\v0252-qwen4-hc.PRIOR_ART.md section 1); the CPU reference is whirl/hc.h.
// SPDX-License-Identifier: Apache-2.0
//
// PLUMBING ONLY (V1-160): the grouped norm and the down / inject / up GEMVs run on the existing kernels (rmsnorm with
// row strides, matmul); the elementwise steps (scaleLo, gateMean, combine, init) run on the host through whirl/hc.h after
// a stream sync - there is no HC kernel yet (V1-166). So a hyper-connection model never captures the decode graph
// (run.cpp decodeStep). The blocks keep their "add into x" contract: x is zeroed before each block, so after it x holds
// exactly the block output (0 + v is exact in f32). Not run on a GPU yet (the first run is V1-165).

#include "../forward_internal.h"

#include "whirl/hc.h"
#include "whirl/qsa.h"  // v0252-qwen4-qsa: qsaPath
#include "q4prof.h"     // v0252-qwen4-prof: WHIRL_Q4PROF stage timer (default off)

namespace whirl::qwen35 {

namespace {

void hcToHost(hip::Stream s, std::vector<float>& v, DevPtr src, u64 count) {
    if (v.size() < count) v.resize(static_cast<std::size_t>(count));
    hip::streamSync(s);
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::download(v.data(), src, static_cast<std::size_t>(count * 4));
    q4prof::xfer(t);
}

}  // namespace

void Context::hcToDev(DevPtr dst, const std::vector<float>& v, u64 count) {
    hip::streamSync(stream);
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::upload(dst, v.data(), static_cast<std::size_t>(count * 4));
    q4prof::xfer(t);
    // the conversion caches are keyed by pointer: an upload behind their back makes them stale
    xq_src = 0;
    x16_src = 0;
}

void Context::hcEnsure() {
    if (hcb.res != 0) return;
    const u64 B = max_batch;
    const u64 W = cfg.q4.hcWidth(cfg.n_embd);
    const u64 lo = static_cast<u64>(cfg.q4.hc_rank) + cfg.q4.hc_count;
    hcb.res = alloc(B * W * 4);
    hcb.xn = alloc(B * W * 4);
    hcb.gate = alloc(B * std::max<u64>(W, cfg.q4.hc_count) * 4);
    hcb.lo = alloc(B * lo * 4);
    hcb.zero = allocZero(B * cfg.n_embd * 4);
}

// The mixer over rows [0, n) of res ([n][hc E] f32 on the device) into out ([n][E] f32 on the device); keep_inject: the
// [n][hc] scatter weights (already * 1/hc) into hcb.h_inj (the layer mixers; the head mixers have none).
void Context::hcMixRows(const HcMixW& w, DevPtr res, u32 n, DevPtr out, bool keep_inject) {
    const u32 E = cfg.n_embd;
    const u32 HC = cfg.q4.hc_count;
    const u32 R = cfg.q4.hc_rank;
    const u64 W = cfg.q4.hcWidth(E);
    if (w.norm == 0 || w.up.ptr == 0 || (w.down.ptr == 0 && w.down_inject.ptr == 0)) throw ModelError("HcUnsupported", "hyper-connection mixer not bound");
    q4prof::subBegin(stream);
    // grouped RMSNorm: one rmsnorm per stream over the [n][hc][E] rows (row stride hc E), each with its own gamma
    for (u32 s = 0; s < HC; ++s)
        rmsnorm(res + static_cast<u64>(s) * E * 4, w.norm + static_cast<u64>(s) * E * 4, hcb.xn + static_cast<u64>(s) * E * 4, E, n,
                static_cast<u32>(W), static_cast<u32>(W));
    const bool merged = w.down_inject.ptr != 0;
    const u32 nlo = merged ? R + HC : R;
    matmul(merged ? w.down_inject : w.down, hcb.xn, hcb.lo, n, false);
    q4prof::sub(stream, q4prof::mix_gpu_down);
    hcToHost(stream, hcb.h_lo, hcb.lo, static_cast<u64>(n) * nlo);
    const bool split_inj = keep_inject && !merged && w.inject.ptr != 0;
    if (split_inj) {
        matmul(w.inject, hcb.xn, hcb.gate, n, false);
        hcToHost(stream, hcb.h_gate, hcb.gate, static_cast<u64>(n) * HC);
    }
    if (hcb.h_loa.size() < static_cast<std::size_t>(n) * R) hcb.h_loa.resize(static_cast<std::size_t>(n) * R);
    if (keep_inject && hcb.h_inj.size() < static_cast<std::size_t>(n) * HC) hcb.h_inj.resize(static_cast<std::size_t>(n) * HC);
    for (u32 t = 0; t < n; ++t) {
        float* lo = hcb.h_lo.data() + static_cast<std::size_t>(t) * nlo;
        hc::scaleLo(lo, R, merged ? HC : 0, HC);
        std::copy(lo, lo + R, hcb.h_loa.data() + static_cast<std::size_t>(t) * R);
        if (!keep_inject) continue;
        float* injv = hcb.h_inj.data() + static_cast<std::size_t>(t) * HC;
        if (merged) {
            std::copy(lo + R, lo + R + HC, injv);
        } else if (split_inj) {
            std::copy(hcb.h_gate.data() + static_cast<std::size_t>(t) * HC, hcb.h_gate.data() + static_cast<std::size_t>(t + 1) * HC, injv);
            hc::scaleLo(injv, 0, HC, HC);
        } else {
            std::fill(injv, injv + HC, 0.0f);
        }
    }
    hcToDev(hcb.lo, hcb.h_loa, static_cast<u64>(n) * R);
    q4prof::sub(stream, q4prof::mix_lo_host);
    matmul(w.up, hcb.lo, hcb.gate, n, false);
    q4prof::sub(stream, q4prof::mix_gpu_up);
    hcToHost(stream, hcb.h_xn, hcb.xn, static_cast<u64>(n) * W);
    hcToHost(stream, hcb.h_gate, hcb.gate, static_cast<u64>(n) * W);
    q4prof::sub(stream, q4prof::mix_readback);
    if (hcb.h_x.size() < static_cast<std::size_t>(n) * E) hcb.h_x.resize(static_cast<std::size_t>(n) * E);
    for (u32 t = 0; t < n; ++t)
        hc::gateMean(hcb.h_xn.data() + static_cast<std::size_t>(t) * W, hcb.h_gate.data() + static_cast<std::size_t>(t) * W, HC, E,
                     hcb.h_x.data() + static_cast<std::size_t>(t) * E);
    q4prof::sub(stream, q4prof::mix_host);
    hcToDev(out, hcb.h_x, static_cast<u64>(n) * E);
    q4prof::sub(stream, q4prof::mix_upload);
    mark(OpClass::misc);
}

// res[t][s] += x[t] * 2 sigmoid(inject[t][s]) for rows [0, n); x holds the block output (zeroed before the block).
void Context::hcCombine(u32 n) {
    const u32 E = cfg.n_embd;
    const u32 HC = cfg.q4.hc_count;
    const u64 W = cfg.q4.hcWidth(E);
    q4prof::subBegin(stream);
    hcToHost(stream, hcb.h_x, x, static_cast<u64>(n) * E);
    hcToHost(stream, hcb.h_res, hcb.res, static_cast<u64>(n) * W);
    q4prof::sub(stream, q4prof::comb_readback);
    for (u32 t = 0; t < n; ++t)
        hc::combine(hcb.h_res.data() + static_cast<std::size_t>(t) * W, hcb.h_x.data() + static_cast<std::size_t>(t) * E,
                    hcb.h_inj.data() + static_cast<std::size_t>(t) * HC, HC, E);
    q4prof::sub(stream, q4prof::comb_host);
    hcToDev(hcb.res, hcb.h_res, static_cast<u64>(n) * W);
    q4prof::sub(stream, q4prof::comb_upload);
    mark(OpClass::misc);
}

// The layer loop of a hyper-connection model (Context::run after its replay / select bookkeeping).
void Context::runHc(u32 n) {
    // not wired for hyper-connection models yet: the DFlash2 capture (it reads x at a layer input; upstream feeds the
    // stream mean, hc_stream_mean) and the segmented prefill (it takes per-segment logits from x)
    if (cap_buf) throw ModelError("HcUnsupported", "DFlash2 layer-input capture on a hyper-connection model");
    if (!psegs.empty()) throw ModelError("HcUnsupported", "segmented prefill on a hyper-connection model");
    if (hc_layers.size() != layers.size()) throw ModelError("HcUnsupported", "hyper-connection weights not bound");
    const bool qsa_on = qsa::qsaPath(cfg);
    q4prof::begin(stream, n);  // v0252-qwen4-prof: no-op unless WHIRL_Q4PROF
    if (qsa_on) qsaBegin(n);  // v0252-qwen4-qsa: rows past the dense limit are refused here, before any work
    hcEnsure();
    const u32 E = cfg.n_embd;
    const u32 HC = cfg.q4.hc_count;
    const u64 W = cfg.q4.hcWidth(E);
    xq_src = 0;
    x16_src = 0;
    hip::launch(k.get_rows[ti(tok_embd.ty)], D(8, n), D(128), 0, stream, tok_embd.ptr, tok_embd.row_bytes, ids, x, I(cfg.n_embd));
    if (n_inj > 0) injectRows();
    mark(OpClass::embed);
    // the wide residual starts as hc copies of the embedding row
    hcToHost(stream, hcb.h_x, x, static_cast<u64>(n) * E);
    if (hcb.h_res.size() < static_cast<std::size_t>(n) * W) hcb.h_res.resize(static_cast<std::size_t>(n) * W);
    for (u32 t = 0; t < n; ++t) hc::init(hcb.h_x.data() + static_cast<std::size_t>(t) * E, HC, E, hcb.h_res.data() + static_cast<std::size_t>(t) * W);
    hcToDev(hcb.res, hcb.h_res, static_cast<u64>(n) * W);
    q4prof::lap(stream, q4prof::embed_init);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const Layer& L = layers[i];
        const HcLayerW& H = hc_layers[i];
        if (cfg.q4.ple && i == cfg.q4.ple_layer) pleBlock(n);  // v0252-qwen4-ple: into hcb.res before this layer's mixers
        // token mixer: its input is the mixer output (no RMSNorm, no norm fusion), its output lands in the zeroed x
        hcMixRows(H.attn, hcb.res, n, h, true);
        q4prof::lap(stream, q4prof::mix_attn);
        plainInput(h, n, fused(n));
        hip::copyAsync(x, hcb.zero, static_cast<std::size_t>(n) * E * 4, stream);
        if (L.kind == LayerKind::attn && qsa_on)
            qsaAttn(i, n);  // v0252-qwen4-qsa (forward/qsa.cpp): indexer cache write + the dense attention
        else if (L.kind == LayerKind::attn)
            attnBlock(L.attn, kvLayer(i), n);
        else
            gdnLayer(i, L.gdn, n, false);
        q4prof::lap(stream, L.kind == LayerKind::attn ? q4prof::attn : q4prof::gdn);
        hcCombine(n);
        q4prof::lap(stream, q4prof::comb_attn);
        // FFN / MoE: post_norm 0 = h already holds the input (ffn.cpp)
        hcMixRows(H.ffn, hcb.res, n, h, true);
        q4prof::lap(stream, q4prof::mix_ffn);
        hip::copyAsync(x, hcb.zero, static_cast<std::size_t>(n) * E * 4, stream);
        if (L.moe)
            moeBlock(0, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, n);
        else
            ffnBlock(0, L.ffn_gate, L.ffn_up, L.ffn_down, n);
        q4prof::lap(stream, q4prof::moe);
        hcCombine(n);
        q4prof::lap(stream, q4prof::comb_ffn);
    }
    // the head mixer replaces output_norm
    if (keep_hidden) hcMixRows(hc_head, hcb.res, n, hn, false);
    if (keep_hidden && all_logits && n <= small_max) {
        head_phase = true;
        matmul(output, hn, logits, n, false);
        head_phase = false;
        q4prof::lap(stream, q4prof::head);
        q4prof::end(stream);
        return;
    }
    hcMixRows(hc_head, hcb.res + static_cast<u64>(n - 1) * W * 4, 1, h, false);
    head_phase = true;
    matmul(output, h, logits, 1, false);
    head_phase = false;
    q4prof::lap(stream, q4prof::head);
    q4prof::end(stream);
}

}  // namespace whirl::qwen35
