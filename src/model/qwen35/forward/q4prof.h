// Model forward, the qwen4exp stage timer (v0252-qwen4-prof, PLAN V1-170): WHIRL_Q4PROF=1 (default off) times the stages of
// Context::runHc (forward/hc.cpp) and its PLE / QSA calls (forward/ple.cpp, forward/qsa.cpp) by host wall clock with a
// stream sync at each stage boundary, and prints one table per row kind (decode = 1-row forwards, prefill = wider) to
// stderr at process exit. Measurement only: with the switch off every call returns at the first test (no sync, no clock
// read), so the default path's work and output are unchanged. A qwen35 / qwen35moe model never comes here.
// Include only from the forward sources, after forward_internal.h.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "platform/env.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace whirl::qwen35::q4prof {

enum Stage : int {
    embed_init,   // qsaBegin + token embedding + the hc residual init (hc_comb_norm op 2; v0252-qwen4-hcgpu)
    ple_rows,     // PLE: ids / pos read back + row hashes (host)
    ple_fetch,    // PLE: table rows read from the n-gram file (host, mmap)
    ple_gemv,     // PLE: embedding upload + key / value GEMVs (GPU)
    ple_host,     // PLE: key / value / res read back, gate / norm / conv on the host, res upload
    mix_attn,     // hcMixRows before the token mixer
    qsa_idx,      // QSA indexer: k_proj GEMV + host pooling + cache upload
    attn,         // attnBlock (full attention layers), incl. plainInput / zeroing of x
    gdn,          // gdnLayer (DeltaNet layers), incl. plainInput / zeroing of x
    comb_attn,    // hcCombine after the token mixer
    mix_ffn,      // hcMixRows before the FFN
    moe,          // moeBlock / ffnBlock, incl. zeroing of x (layers whose routed experts are all MXFP4, or a dense FFN)
    moe_q8,       // v0252-qwen4-prefill: moeBlock of a layer with a non-MXFP4 routed expert tensor (Q8_0 in the C5 file)
    comb_ffn,     // hcCombine after the FFN
    head,         // head mixer + output GEMV (logits)
    n_stage
};

inline const char* stageName(int s) {
    static constexpr const char* k[n_stage] = {"embed+hc_init", "ple.rows(hash)", "ple.fetch(file)", "ple.gemv",     "ple.host",
                                               "hc.mix_attn",   "qsa.indexer",    "attn(full)",      "gdn(deltanet)", "hc.comb_attn",
                                               "hc.mix_ffn",    "moe/ffn",        "moe(q8 exps)",    "hc.comb_ffn",     "head+logits"};
    return k[s];
}

// sub-steps of the hc mixer / combine (forward/hc.cpp), each inside the hc.* stages above
enum Sub : int {
    mix_gpu_down,   // grouped RMSNorm (hc_comb_norm, unless the previous combine did it) + down(/inject) GEMV, to the sync
    mix_gpu_lo,     // hc_lo: scale / silu of lo, inject split (v0252-qwen4-hcgpu; was: lo read back, host silu, upload)
    mix_gpu_up,     // up GEMV, to the sync
    mix_readback,   // (v0252-qwen4-hcgpu: gone, stays 0) xn + gate read back
    mix_gpu_gate,   // hc_gate_mean: sigmoid gate + stream mean (v0252-qwen4-hcgpu; was on the host)
    mix_upload,     // (v0252-qwen4-hcgpu: gone, stays 0) mixed row upload
    comb_readback,  // (v0252-qwen4-hcgpu: gone, stays 0) block output + residual read back
    comb_gpu,       // hc_comb_norm: res += out * 2 sigmoid(inject) (v0252-qwen4-hcgpu; was on the host)
    comb_upload,    // (v0252-qwen4-hcgpu: gone, stays 0) residual upload
    mix_gpu_norm,   // v0252-qwen4-prefill: the grouped RMSNorm alone (taken out of mix_gpu_down when the mixer runs it)
    moe_route,      // v0252-qwen4-prefill (moeBlock prefill path): router logits + top-k + grouping + tile lists + gather
    moe_gu,         // routed gate + up (+ SwiGLU) grouped GEMM(s)
    moe_down,       // routed down GEMM (when not fused with the combine)
    moe_shared,     // shared expert (gate, up, SwiGLU, down)
    moe_comb,       // combine into x (or down + combine fused)
    n_sub
};

inline const char* subName(int s) {
    static constexpr const char* k[n_sub] = {"mix.gpu_norm_down", "mix.gpu_lo",    "mix.gpu_up", "mix.readback", "mix.gpu_gatemean",
                                             "mix.upload",        "comb.readback", "comb.gpu",   "comb.upload",  "mix.gpu_norm",
                                             "moe.route_gather",  "moe.gate_up",   "moe.down",   "moe.shared",   "moe.combine"};
    return k[s];
}

using Clock = std::chrono::steady_clock;

struct Acc {
    std::array<double, n_stage> ms{};
    std::array<double, n_sub> sub{};
    double total_ms = 0, xfer_ms = 0;
    long long calls = 0, rows = 0, syncs = 0;
};

struct State {
    bool on = false;
    std::array<Acc, 2> a;  // 0 decode (1 row), 1 prefill (> 1 row)
    int kind = 0;
    Clock::time_point t0, lap, sub_t;
};

inline void printAtExit();

// State is trivially destructible, so the exit handler may read it in any order with the static destructors
inline State& st() {
    static State s = [] {
        State x;
        const auto v = platform::env::get("WHIRL_Q4PROF");
        x.on = v.has_value() && !v->empty() && *v != "0";
        if (x.on) std::atexit(printAtExit);
        return x;
    }();
    return s;
}

inline bool on() { return st().on; }

inline double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// start of a forward of n rows (after a sync, so earlier queued work is not charged to it)
inline void begin(hip::Stream s, std::uint32_t n) {
    State& S = st();
    if (!S.on) return;
    hip::streamSync(s);
    S.kind = n > 1 ? 1 : 0;
    S.a[S.kind].calls++;
    S.a[S.kind].rows += n;
    S.t0 = S.lap = Clock::now();
}

// close the current stage: everything since the previous lap (GPU work drained by the sync) goes to stage `stage`
inline void lap(hip::Stream s, Stage stage) {
    State& S = st();
    if (!S.on) return;
    hip::streamSync(s);
    const auto now = Clock::now();
    S.a[S.kind].ms[stage] += std::chrono::duration<double, std::milli>(now - S.lap).count();
    S.lap = now;
}

// sub-step cursor: start (after a sync) / close a sub-step
inline void subBegin(hip::Stream s) {
    State& S = st();
    if (!S.on) return;
    hip::streamSync(s);
    S.sub_t = Clock::now();
}

inline void sub(hip::Stream s, Sub k) {
    State& S = st();
    if (!S.on) return;
    hip::streamSync(s);
    const auto now = Clock::now();
    S.a[S.kind].sub[k] += std::chrono::duration<double, std::milli>(now - S.sub_t).count();
    S.sub_t = now;
}

inline void end(hip::Stream s) {
    State& S = st();
    if (!S.on) return;
    hip::streamSync(s);
    S.a[S.kind].total_ms += since(S.t0);
}

// one host <-> device copy that follows a stream sync (counted inside the stage that makes it)
inline void xfer(Clock::time_point t) {
    State& S = st();
    if (!S.on) return;
    S.a[S.kind].xfer_ms += since(t);
    S.a[S.kind].syncs++;
}

inline void printAtExit() {
    State& S = st();
    for (int k = 0; k < 2; ++k) {
        const Acc& A = S.a[k];
        if (A.calls == 0) continue;
        double sum = 0;
        for (double v : A.ms) sum += v;
        const double per = k == 0 ? static_cast<double>(A.calls) : static_cast<double>(A.rows) / 1000.0;
        std::fprintf(stderr, "q4prof | %s: %lld forwards, %lld rows, forward wall %.1f ms, stage sum %.1f ms (%s)\n",
                     k == 0 ? "decode" : "prefill", A.calls, A.rows, A.total_ms, sum, k == 0 ? "per token below" : "per 1k rows below");
        for (int i = 0; i < n_stage; ++i)
            std::fprintf(stderr, "q4prof | %s %-16s %10.3f ms %6.1f %%\n", k == 0 ? "decode " : "prefill", stageName(i), A.ms[i] / per,
                         A.total_ms > 0 ? 100.0 * A.ms[i] / A.total_ms : 0.0);
        std::fprintf(stderr, "q4prof | %s %-16s %10.3f ms (host<->device copies after a sync, inside the stages above; %.1f per %s)\n",
                     k == 0 ? "decode " : "prefill", "xfer(sub)", A.xfer_ms / per, static_cast<double>(A.syncs) / per,
                     k == 0 ? "token" : "1k rows");
        std::fprintf(stderr, "q4prof | %s %-16s %10.3f ms\n", k == 0 ? "decode " : "prefill", "forward", A.total_ms / per);
        for (int i = 0; i < n_sub; ++i)
            std::fprintf(stderr, "q4prof | %s   sub %-18s %10.3f ms %6.1f %%\n", k == 0 ? "decode " : "prefill", subName(i), A.sub[i] / per,
                         A.total_ms > 0 ? 100.0 * A.sub[i] / A.total_ms : 0.0);
    }
    std::fflush(stderr);
}

}  // namespace whirl::qwen35::q4prof
