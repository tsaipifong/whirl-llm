// Model forward, the qwen4exp stage timer (v0252-qwen4-prof, PLAN V1-170): WHIRL_Q4PROF=1 (default off) times the stages of
// Context::runHc (forward/hc.cpp) and its PLE / QSA calls (forward/ple.cpp, forward/qsa.cpp) by host wall clock with a
// stream sync at each stage boundary, and prints one table per row kind (decode = 1-row forwards, prefill = wider) to
// stderr at process exit. Measurement only: with the switch off every call returns at the first test (no sync, no clock
// read), so the default path's work and output are unchanged. A qwen35 / qwen35moe model never comes here.
// Include only from the forward sources, after forward_internal.h.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "platform/env.h"

#include <algorithm>
#include <array>
#include <bitset>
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
    // v0252-qwen4-qsaunion: sub-steps of Context::qsaSparseAttn (forward/qsa.cpp), inside the attn(full) stage
    qsa_kvproj,     // attnBlock(kv_only): q / k / v projections, norm + RoPE, K / V store
    qsa_qproj,      // indexer q projection (matmul)
    qsa_score,      // qsa_score, every chunk
    qsa_topk,       // qsa_topk, every chunk
    qsa_vis,        // qsa_vis bit rows (WMMA form), every chunk
    qsa_scalar,     // qsa_attn_* + attn_combine (scalar form), every chunk
    qsa_kvcopy,     // kv_dq_rows_r f16 K / V copy (WMMA form)
    qsa_main,       // qsa_sxm<NP> / qsa_kgm<NP> (WMMA form)
    qsa_oproj,      // output projection
    n_sub
};

inline const char* subName(int s) {
    static constexpr const char* k[n_sub] = {"mix.gpu_norm_down", "mix.gpu_lo",    "mix.gpu_up", "mix.readback", "mix.gpu_gatemean",
                                             "mix.upload",        "comb.readback", "comb.gpu",   "comb.upload",  "mix.gpu_norm",
                                             "moe.route_gather",  "moe.gate_up",   "moe.down",   "moe.shared",   "moe.combine",
                                             "qsa.kv_proj",       "qsa.q_proj",    "qsa.score",  "qsa.topk",     "qsa.vis",
                                             "qsa.attn_scalar",   "qsa.kv_f16copy", "qsa.attn_wmma", "qsa.o_proj"};
    return k[s];
}

using Clock = std::chrono::steady_clock;

struct Acc {
    std::array<double, n_stage> ms{};
    std::array<double, n_sub> sub{};
    double total_ms = 0, xfer_ms = 0;
    long long calls = 0, rows = 0, syncs = 0;
};

// v0252-qwen4-qsaunion: key coverage of the sparse prefill selection (WMMA form; host copy of the qsa_vis bit rows): per
// token-tile size T (tokens sharing one WMMA tile) the keys a tile walks at 32-key-step granularity (today's step skip) and
// the keys of the union at 4-key-group granularity (the gufo / AMD VSA union list), against the causal (dense) keys; sel =
// the rows' own selected keys.
constexpr int kUnionT = 5;
inline constexpr int kUnionTs[kUnionT] = {1, 4, 5, 8, 16};
struct Union {
    double dense = 0, sel = 0;
    std::array<double, kUnionT> step{}, group{};
};

struct State {
    bool on = false;
    Union un;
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

// v0252-qwen4-qsaunion: add the coverage of n bit rows (row t = position pos0 + t, `words` 32-bit words a row) to S.un
inline void unionRows(const std::uint32_t* vis, std::uint32_t n, std::uint32_t words, std::uint32_t pos0) {
    State& S = st();
    if (!S.on) return;
    for (int j = 0; j < kUnionT; ++j) {
        const std::uint32_t T = static_cast<std::uint32_t>(kUnionTs[j]);
        for (std::uint32_t t0 = 0; t0 < n; t0 += T) {
            // key-row pairs: every key a tile walks is computed for each of its t1 - t0 rows
            const std::uint32_t t1 = std::min(n, t0 + T), kv_end = pos0 + t1;  // the tile's keys 0 .. its last position
            const std::uint32_t wend = std::min(words, (kv_end + 31) / 32);
            if (j == 0) {
                S.un.dense += static_cast<double>(kv_end);
                for (std::uint32_t w = 0; w < wend; ++w) S.un.sel += static_cast<double>(std::bitset<32>(vis[static_cast<std::size_t>(t0) * words + w]).count());
            }
            double steps = 0, groups = 0;
            for (std::uint32_t w = 0; w < wend; ++w) {
                std::uint32_t o = 0;
                for (std::uint32_t t = t0; t < t1; ++t) o |= vis[static_cast<std::size_t>(t) * words + w];
                if (o) steps += 1;
                for (int g = 0; g < 8; ++g) groups += ((o >> (4 * g)) & 0xFu) ? 1 : 0;
            }
            S.un.step[j] += 32.0 * steps * static_cast<double>(t1 - t0);
            S.un.group[j] += 4.0 * groups * static_cast<double>(t1 - t0);
        }
    }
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
    if (S.un.dense > 0) {
        const Union& U = S.un;
        std::fprintf(stderr, "q4prof | qsa keys per tile vs its causal keys: each row's own selection (mean) %.1f %%\n", 100.0 * U.sel / U.dense);
        for (int j = 0; j < kUnionT; ++j)
            std::fprintf(stderr, "q4prof | qsa keys T=%-2d tokens/tile: 32-key steps walked %.1f %%, 4-key-group union %.1f %%\n", kUnionTs[j],
                         100.0 * U.step[j] / U.dense, 100.0 * U.group[j] / U.dense);
    }
    std::fflush(stderr);
}

}  // namespace whirl::qwen35::q4prof
