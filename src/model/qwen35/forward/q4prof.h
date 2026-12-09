// Model forward, the qwen4exp stage timer (v0252-qwen4-prof, PLAN V1-170): WHIRL_Q4PROF=1 (default off) times the stages of
// Context::runHc (forward/hc.cpp) and its PLE / QSA calls (forward/ple.cpp, forward/qsa.cpp) by host wall clock with a
// stream sync at each stage boundary, and prints one table per row kind (decode = 1-row forwards, prefill = wider) to
// stderr at process exit. Measurement only: with the switch off every call returns at the first test (no sync, no clock
// read), so the default path's work and output are unchanged. A qwen35 / qwen35moe model comes only to the gdn / moe layer
// timers (prefill-wide calls; v0252-qwen4-gdnpf, v0252-qwen4-shared).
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
#include <vector>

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
    // v0252-qwen4-gdnpf: the DeltaNet layer (forward/gdn.cpp gdnLayer), each inside the gdn(deltanet) stage; also counted
    // for qwen35 / qwen35moe (no hc forward timer there: printed as a gdn-only table per 1k layer rows)
    gdn_proj_in,    // qkv + z GEMMs (matmulGroup)
    gdn_gates,      // beta / alpha GEMM(s) + the gates kernel (decode: the fused gates / conv launch)
    gdn_conv,       // short conv (+ the fused q / k L2 norm when the kernel has it) + the conv state write
    gdn_l2,         // the separate q / k L2 norm (when the conv kernel does not fuse it)
    gdn_prep,       // the chunked recurrence's prep launch (gdn_chunk_prep / gdn_wprep / gdn_sx_prep; 0 for the sequential scan)
    gdn_scan,       // the recurrence's scan: chunked scan, strix scan, or the sequential scan (decode: the step)
    gdn_norm,       // gated RMSNorm (sigmoid / silu output gate), fused or not into the out-proj input
    gdn_proj_out,   // output projection GEMM into x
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
    // v0252-qwen4-shared: moeBlock entry (input norm unless the hc mixer did it) + router logits (+ top-k), before the
    // prefill grouping; with moe_route .. moe_comb the whole timed moeBlock
    moe_norm_router,
    // v0252-qwen4-pleov: sub-steps of the PLE host part (forward/ple.cpp), inside ple.rows(hash) / ple.host
    ple_init,       // first-block state: norm / conv read-back, device buffers, the device path's buffers and pinned rows
    ple_readback,   // ids / pos read back (+ the previous device block's conv rows into the History)
    ple_hash,       // meta + History setup + row hashes (tableRows)
    ple_dev_prep,   // device path: History rows before the block (xh) gathered and uploaded
    ple_dev_kern,   // device path: ple_gate_x + ple_conv_inject + the conv rows download, to the sync (GPU)
    n_sub
};

inline const char* subName(int s) {
    static constexpr const char* k[n_sub] = {"mix.gpu_norm_down", "mix.gpu_lo",    "mix.gpu_up", "mix.readback", "mix.gpu_gatemean",
                                             "mix.upload",        "comb.readback", "comb.gpu",   "comb.upload",  "mix.gpu_norm",
                                             "moe.route_gather",  "moe.gate_up",   "moe.down",   "moe.shared",   "moe.combine",
                                             "gdn.proj_in",       "gdn.gates",     "gdn.conv",   "gdn.l2",       "gdn.chunk_prep",
                                             "gdn.scan",          "gdn.gated_norm", "gdn.proj_out",
                                             "qsa.kv_proj",       "qsa.q_proj",    "qsa.score",  "qsa.topk",     "qsa.vis",
                                             "qsa.attn_scalar",   "qsa.kv_f16copy", "qsa.attn_wmma", "qsa.o_proj",
                                             "moe.norm_router",   "ple.init",      "ple.readback", "ple.hash",     "ple.dev_prep",
                                             "ple.dev_kern"};
    return k[s];
}

using Clock = std::chrono::steady_clock;

struct Acc {
    std::array<double, n_stage> ms{};
    std::array<double, n_sub> sub{};
    double total_ms = 0, xfer_ms = 0;
    long long calls = 0, rows = 0, syncs = 0;
    long long gdn_layers = 0, gdn_rows = 0;  // v0252-qwen4-gdnpf: gdnLayer calls and their rows (summed over the layers)
    // v0252-qwen4-shared: timed prefill moeBlock calls and their rows, by routed-expert class (0 MXFP4, 1 other: Q8_0), the
    // MoE sub-steps by class, and the prefill plans taken (packed signature, see moePlan) with their call counts
    std::array<long long, 2> moe_layers{}, moe_rows{};
    std::array<std::array<double, 6>, 2> moe_sub{};  // moe_route .. moe_comb, moe_norm_router
    std::array<std::array<std::uint32_t, 2>, 8> plan_sig{};  // {signature + 1, class}
    std::array<long long, 8> plan_n{};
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
    bool hc_fwd = false;  // v0252-qwen4-gdnpf: inside an hc forward (begin() .. end(); that forward already syncs per stage)
    bool gdn_on = false;  // v0252-qwen4-gdnpf: this gdnLayer is timed (gdnBegin)
    bool moe_on = false;  // v0252-qwen4-shared: this moeBlock is timed (moeBegin)
    int moe_cls = 0;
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
    S.hc_fwd = true;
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

// v0252-qwen4-gdnpf: start of a gdnLayer of n rows (sub-step cursor; the row kind from n, as begin() sets it). Outside an hc
// forward (qwen35 / qwen35moe) only prefill-wide layers (n > 64) are timed: their decode / verify forwards may be inside a
// HIP graph capture, where a stream sync fails (hipError 900, seen on Ornith decode with the first version of this timer).
inline void gdnBegin(hip::Stream s, std::uint32_t n) {
    State& S = st();
    if (!S.on) return;
    S.gdn_on = S.hc_fwd || n > 64;
    if (!S.gdn_on) return;
    hip::streamSync(s);
    S.kind = n > 1 ? 1 : 0;
    S.a[S.kind].gdn_layers++;
    S.a[S.kind].gdn_rows += n;
    S.sub_t = Clock::now();
}

// v0252-qwen4-gdnpf: close a gdnLayer sub-step (no-op when gdnBegin did not time this layer)
inline void gdnSub(hip::Stream s, Sub k) {
    State& S = st();
    if (!S.on || !S.gdn_on) return;
    hip::streamSync(s);
    const auto now = Clock::now();
    S.a[S.kind].sub[k] += std::chrono::duration<double, std::milli>(now - S.sub_t).count();
    S.sub_t = now;
}

// v0252-qwen4-shared: start of a moeBlock of n rows; q8 = a routed expert tensor that is not MXFP4; grouped = the block takes
// the grouped prefill GEMMs (decode experts are not timed here). Timed as gdnBegin: inside an hc forward, or a
// prefill-wide call (n > 64) outside it (no sync inside a decode graph capture)
inline void moeBegin(hip::Stream s, std::uint32_t n, bool q8, bool grouped) {
    State& S = st();
    if (!S.on) return;
    S.moe_on = grouped && (S.hc_fwd || n > 64);
    if (!S.moe_on) return;
    hip::streamSync(s);
    S.kind = n > 1 ? 1 : 0;
    S.moe_cls = q8 ? 1 : 0;
    S.a[S.kind].moe_layers[S.moe_cls]++;
    S.a[S.kind].moe_rows[S.moe_cls] += n;
    S.sub_t = Clock::now();
}

// v0252-qwen4-shared: close a moeBlock sub-step (no-op when moeBegin did not time this block)
inline void moeSub(hip::Stream s, Sub k) {
    State& S = st();
    if (!S.on || !S.moe_on) return;
    hip::streamSync(s);
    const auto now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - S.sub_t).count();
    S.a[S.kind].sub[k] += ms;
    const int j = k == moe_norm_router ? 5 : k - moe_route;
    if (j >= 0 && j < 6) S.a[S.kind].moe_sub[S.moe_cls][j] += ms;
    S.sub_t = now;
}

// v0252-qwen4-shared: count the prefill plan of the timed moeBlock (sig: kind | flags << 3 | gu_bn << 12 | bn << 20)
inline void moePlan(std::uint32_t sig) {
    State& S = st();
    if (!S.on || !S.moe_on) return;
    Acc& A = S.a[S.kind];
    for (std::size_t i = 0; i < A.plan_sig.size(); ++i) {
        if (A.plan_sig[i][0] == 0) A.plan_sig[i] = {sig + 1, static_cast<std::uint32_t>(S.moe_cls)};
        if (A.plan_sig[i][0] == sig + 1 && A.plan_sig[i][1] == static_cast<std::uint32_t>(S.moe_cls)) {
            A.plan_n[i]++;
            return;
        }
    }
}

inline void end(hip::Stream s) {
    State& S = st();
    if (!S.on) return;
    hip::streamSync(s);
    S.a[S.kind].total_ms += since(S.t0);
    S.hc_fwd = false;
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

// v0252-qwen4-shared: the shared parts (DeltaNet, MoE by expert class) per 1k LAYER rows (every model; the hc table below
// is per 1k prompt rows)
inline void printLayerRows(const Acc& A, const char* kn) {
    if (A.gdn_layers > 0) {
        double g = 0;
        for (int i = gdn_proj_in; i <= gdn_proj_out; ++i) g += A.sub[i];
        const double per = static_cast<double>(A.gdn_rows) / 1000.0;
        std::fprintf(stderr, "q4prof | %s gdn layers: %lld gdnLayer calls, %lld layer rows, gdn sub sum %.1f ms, %.3f ms per 1k layer rows\n", kn,
                     A.gdn_layers, A.gdn_rows, g, g / per);
        for (int i = gdn_proj_in; i <= gdn_proj_out; ++i)
            std::fprintf(stderr, "q4prof | %s   lsub %-18s %10.3f ms %6.1f %%\n", kn, subName(i), A.sub[i] / per, g > 0 ? 100.0 * A.sub[i] / g : 0.0);
    }
    static constexpr const char* cls[2] = {"mxfp4", "q8_0/other"};
    static constexpr const char* kinds[5] = {"fp8", "fused_gu", "gemmr", "generic", "moep"};
    for (int c = 0; c < 2; ++c) {
        if (A.moe_layers[c] == 0) continue;
        double m = 0;
        for (double v : A.moe_sub[c]) m += v;
        const double per = static_cast<double>(A.moe_rows[c]) / 1000.0;
        std::fprintf(stderr, "q4prof | %s moe layers [%s]: %lld moeBlock calls, %lld layer rows, moe sum %.1f ms, %.3f ms per 1k layer rows\n", kn,
                     cls[c], A.moe_layers[c], A.moe_rows[c], m, m / per);
        for (int j = 0; j < 6; ++j) {
            const int i = j == 5 ? moe_norm_router : moe_route + j;
            std::fprintf(stderr, "q4prof | %s   lsub[%s] %-18s %10.3f ms %6.1f %%\n", kn, cls[c], subName(i), A.moe_sub[c][j] / per,
                         m > 0 ? 100.0 * A.moe_sub[c][j] / m : 0.0);
        }
    }
    for (std::size_t i = 0; i < A.plan_sig.size() && A.plan_sig[i][0] != 0; ++i) {
        const std::uint32_t g = A.plan_sig[i][0] - 1;
        std::fprintf(stderr,
                     "q4prof | %s moe plan [%s] x%lld: kind=%s comb_fused=%u comb_atomic=%u comb_fix=%u ydh=%u comb4=%u rbf=%u skip=%u small=%u gu_bn=%u bn=%u\n",
                     kn, cls[A.plan_sig[i][1]], A.plan_n[i], (g & 7) < 5 ? kinds[g & 7] : "?", (g >> 3) & 1, (g >> 4) & 1, (g >> 5) & 1, (g >> 6) & 1,
                     (g >> 7) & 1, (g >> 8) & 1, (g >> 9) & 1, (g >> 10) & 1, (g >> 12) & 0xff, (g >> 20) & 0xfff);
    }
}

inline void printAtExit() {
    State& S = st();
    for (int k = 0; k < 2; ++k) {
        const Acc& A = S.a[k];
        printLayerRows(A, k == 0 ? "decode " : "prefill");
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

// v0252-qwen4-r97moe (measurement only): WHIRL_G8P_PROBE=1 under WHIRL_Q4PROF on the R9700 fp8 MoE prefill path: the product
// gate+up / down launches each timed alone (sync before and after), the probe twins g8prb_<P> run next to them, and the
// tile list's fill. Printed at exit. Off: probeOn() is false and nothing else runs.
struct G8Probe {
    bool on = false;
    long long layers = 0, rows = 0;
    double real[2] = {0, 0};          // [0] gate+up, [1] down (product kernels)
    double prb[2][7] = {};             // probe arms, same order as MoeKernels::kG8Prb
    long long tiles = 0, pairs = 0, frags = 0;
    std::array<long long, 9> hist{};   // per-expert routed rows: 0, 1-16, 17-32, 33-48, 49-64, 65-128, 129-192, 193-256, >256
    std::array<long long, 5> tfill{};  // tiles by rows: 1-16, 17-32, 33-48, 49-63, 64
};
inline void g8Print();
inline G8Probe& g8() {
    static G8Probe g = [] {
        G8Probe x;
        const auto pv = platform::env::get("WHIRL_G8P_PROBE");
        x.on = st().on && pv.has_value() && *pv == "1";
        if (x.on) std::atexit(g8Print);
        return x;
    }();
    return g;
}
inline bool probeOn() { return g8().on; }
// time one launch (fn issues it): sync, clock, launch, sync
template <class Fn> inline double g8Time(hip::Stream s, Fn&& fn) {
    hip::streamSync(s);
    const auto t = Clock::now();
    fn();
    hip::streamSync(s);
    return since(t);
}
// tile list of one layer (int4 {expert, first pos, count, -}), E experts
inline void g8Tiles(const int* t4, int nt, int E) {
    G8Probe& G = g8();
    std::vector<long long> per(static_cast<std::size_t>(E), 0);
    G.tiles += nt;
    for (int i = 0; i < nt; ++i) {
        const int e = t4[4 * i], c = t4[4 * i + 2];
        if (e >= 0 && e < E) per[static_cast<std::size_t>(e)] += c;
        G.pairs += c;
        G.frags += (c + 15) / 16;
        G.tfill[c >= 64 ? 4 : c > 48 ? 3 : c > 32 ? 2 : c > 16 ? 1 : 0]++;
    }
    for (long long c : per) {
        const int b = c == 0 ? 0 : c <= 16 ? 1 : c <= 32 ? 2 : c <= 48 ? 3 : c <= 64 ? 4 : c <= 128 ? 5 : c <= 192 ? 6 : c <= 256 ? 7 : 8;
        G.hist[static_cast<std::size_t>(b)]++;
    }
}
inline void g8Print() {
    const G8Probe& G = g8();
    if (G.layers == 0) return;
    const double per = static_cast<double>(G.rows) / 1000.0;
    std::fprintf(stderr, "g8probe | %lld fp8 MoE layers, %lld layer rows; ms per 1k layer rows (each launch alone, sync before / after)\n", G.layers, G.rows);
    static const char* nm[2] = {"gate_up", "down"};
    static const char* an[7] = {"prb0 (product body twin)", "prb1 no decode", "prb2 no WMMA", "prb3 skeleton (loads+LDS+barriers)",
                                "prb35 skeleton, no barriers", "prb192 FULL, L2-hot A+W", "prb195 skeleton, L2-hot A+W"};
    for (int g = 0; g < 2; ++g) {
        std::fprintf(stderr, "g8probe | %-7s product            %9.3f ms\n", nm[g], G.real[g] / per);
        for (int i = 0; i < 7; ++i)
            if (G.prb[g][i] > 0)
                std::fprintf(stderr, "g8probe | %-7s %-34s %9.3f ms  (%.3f of product)\n", nm[g], an[i], G.prb[g][i] / per,
                             G.real[g] > 0 ? G.prb[g][i] / G.real[g] : 0.0);
    }
    std::fprintf(stderr, "g8probe | tiles %lld, pairs %lld, slot fill (pairs / tiles*64) %.3f, 16-row fragment fill %.3f\n", G.tiles, G.pairs,
                 G.tiles > 0 ? static_cast<double>(G.pairs) / (64.0 * static_cast<double>(G.tiles)) : 0.0,
                 G.frags > 0 ? static_cast<double>(G.pairs) / (16.0 * static_cast<double>(G.frags)) : 0.0);
    std::fprintf(stderr, "g8probe | tiles by rows 1-16 / 17-32 / 33-48 / 49-63 / 64: %lld %lld %lld %lld %lld\n", G.tfill[0], G.tfill[1], G.tfill[2],
                 G.tfill[3], G.tfill[4]);
    std::fprintf(stderr, "g8probe | experts (summed over layers) by routed rows 0 / 1-16 / 17-32 / 33-48 / 49-64 / 65-128 / 129-192 / 193-256 / >256: "
                 "%lld %lld %lld %lld %lld %lld %lld %lld %lld\n", G.hist[0], G.hist[1], G.hist[2], G.hist[3], G.hist[4], G.hist[5], G.hist[6], G.hist[7], G.hist[8]);
    std::fflush(stderr);
}

}  // namespace whirl::qwen35::q4prof
