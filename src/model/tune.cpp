// Prefill GEMM autotune + tune cache, runtime switches
// and the bitwise self-checks of the GEMV / GEMM / attention kernels.
// SPDX-License-Identifier: Apache-2.0
// Reimplements the WHIRL Zig research prototype's model/qwen35.zig (autotuneGemm, writeTune,
// readTune, checkGemvq, checkGemvBitwise, checkPrefillInvariance,
// checkAttnGroups) and gguf_cli.zig (loadOrTune).

#include "config/env_snapshot.h"
#include "model/exec_dump.h"
#include "model/tune_cache.h"
#include "platform/fs.h"
#include "platform/path_budget.h"
#include "platform/paths.h"
#include "whirl/dump.h"
#include "whirl/model.h"

#include "whirl/common.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <tuple>

namespace whirl::qwen35 {

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;

constexpr std::size_t ti(GgmlType t) { return static_cast<std::size_t>(t); }

double nowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

std::string tyName(GgmlType t) {
    std::string s = gguf::typeName(t);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<float> randomNormal(std::size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng) * scale;
    return v;
}

// fast autotune: a candidate whose first timed launch takes this many times the best
// candidate's first timed launch is dropped (timings on the 8060S vary by a few percent)
constexpr double kTuneRejectFactor = 1.5;
// ...only at batch >= this: below it a launch is short enough that the single launch's
// sync overhead dominates, and early rejection dropped the faster small-batch GEMMs
// (Swift MXFP4 n=96: fused gemm_c picked over gemms, prefill 88 -6.9%)
constexpr u32 kTuneRejectMinN = 512;

}  // namespace

// The kernel(s) Model::matmul launches for tune choice cj of w at batch n (mirrors its
// dispatch): {0, cfg} fused gemm_c, {1, cfg} dequant + gemm_c f16, {2, slot} gemms,
// {3, 0} fused dequant gemmhq, {4, 0} dequant + gemmh_f16, {5, 0} gemmh_f16 on f16 weights.
static std::pair<int, int> tuneKernelKey(const Model& m, const Mat& w, u32 cj, u32 n) {
    using ops::gemmh_min;  // the f16 GEMM's own threshold (include/whirl/ops/matmul.h)
    const u32 nc = static_cast<u32>(gemm_cfgs.size());
    if (cj >= 2 * nc) return {2, static_cast<int>(cj - 2 * nc)};
    const bool deq = cj >= nc && w.ty != GgmlType::f16;
    const bool hok = m.nf().gemmh_on && n >= gemmh_min && w.ncols % 32 == 0;
    if (deq && hok && m.nf().gemmhq_on && m.k.gemmhq[ti(w.ty)] != nullptr) return {3, 0};
    if (hok && m.k.gemmh_f16 != nullptr && (deq || (w.ty == GgmlType::f16 && w.row_bytes == static_cast<u64>(w.ncols) * 2)))
        return {deq ? 4 : 5, 0};
    return {deq ? 1 : 0, static_cast<int>(cj % nc)};
}

// Pick the fastest prefill GEMM configuration for every distinct (type, rows,
// cols) at batch tune_sizes[bucket]; writes the choice into the layers' Mats.
void Model::autotuneGemm(std::size_t bucket, u32 reps, std::string* log) {
    const u32 n = tune_sizes[bucket];
    std::map<std::tuple<u32, u32, u32>, std::uint8_t> chosen;
    Profile* saved_prof = prof;
    prof = nullptr;
    const bool saved_fp8 = nf().fp8_prefill;
    num_plan.flags.fp8_prefill = false;
    const bool saved_prec = nf().prec_dec;  // (tune sizes are >= 32 > gvMax(); kept off regardless)
    num_plan.flags.prec_dec = false;
    double total_best = 0, total_default = 0;
    // Radeon 8060S: the candidate list is long (24 fused + 24 dequant + 8 small-batch GEMMs)
    // and the GPU is slow, so the first tune of a 27B model took ~8.5 min. There each kernel
    // is timed once per shape (choices that launch the same kernel are skipped) and a
    // candidate whose first timed launch is far behind the best so far is not timed further
    // (batch >= kTuneRejectMinN only).
    // Every choice computes the same bits, so this only affects which fast kernel is found.
    const bool fast = device::profile(arch).tune_fast && !tune_cold;
    const bool early_reject = fast && n >= kTuneRejectMinN;  // else time like the full tune
    // v0252-qwen4-prefill (PLAN V1-175): the layers' matrices, then the hyper-connection mixers' (hcTuneMats; none without HC)
    std::vector<Mat> todo;
    for (const Layer& L : layers) {
        const MatList all = layerMats(L);
        for (const Mat& w : all.slice()) todo.push_back(w);
    }
    for (Mat* mp : hcTuneMats()) todo.push_back(*mp);
    {
        for (const Mat& w : todo) {
            const auto key = std::make_tuple(static_cast<u32>(w.ty), w.nrows, w.ncols);
            if (chosen.count(key)) continue;
            std::uint8_t best_ci = 0;
            double best_ms = std::numeric_limits<double>::infinity();
            double best_one = std::numeric_limits<double>::infinity();  // best's first timed launch (early_reject)
            double ms_default = 0;
            const DevPtr xin = w.ncols == cfg.n_embd ? h : ffn_g;
            std::set<std::pair<int, int>> timed;  // kernels already timed for this shape (fast mode)
            for (u32 cj = 0; cj < n_choices; ++cj) {
                if (cj >= 64 || (tune_mask & (1ull << cj)) == 0) continue;
                if (cj >= 2 * gemm_cfgs.size() && (k.gemms[cj - 2 * gemm_cfgs.size()][ti(w.ty)] == nullptr || w.ncols % 256 != 0)) continue;
                if (fast && !timed.insert(tuneKernelKey(*this, w, cj, n)).second) continue;
                Mat probe = w;
                probe.tune.fill(static_cast<std::uint8_t>(cj));
                matmul(probe, xin, ffn_u, n, false);  // warm-up
                double ms_sum = 0, one = 0;
                if (early_reject) {
                    // one timed launch first; a candidate already far behind the best stops there
                    hip::sync();
                    const double t0 = nowMs();
                    matmul(probe, xin, ffn_u, n, false);
                    hip::sync();
                    one = nowMs() - t0;
                    if (one > kTuneRejectFactor * best_one) continue;  // like with like: single launch vs single launch
                    const double t1 = nowMs();
                    for (u32 r = 1; r < reps; ++r) matmul(probe, xin, ffn_u, n, false);
                    hip::sync();
                    ms_sum = one + (nowMs() - t1);
                } else if (!tune_cold) {
                    // back-to-back launches in one timed window, like real inference
                    hip::sync();
                    const double t0 = nowMs();
                    for (u32 r = 0; r < reps; ++r) matmul(probe, xin, ffn_u, n, false);
                    hip::sync();
                    ms_sum = nowMs() - t0;
                } else {
                    for (u32 r = 0; r < reps; ++r) {
                        hip::memset(gc_w, 0, 96u * 1024 * 1024);  // evict the Infinity Cache (gc_w is idle scratch)
                        hip::sync();
                        const double t0 = nowMs();
                        matmul(probe, xin, ffn_u, n, false);
                        hip::sync();
                        ms_sum += nowMs() - t0;
                    }
                }
                const double ms = ms_sum / reps;
                if (cj == 0) ms_default = ms;
                if (ms < best_ms) {
                    best_ms = ms;
                    best_one = one;
                    best_ci = static_cast<std::uint8_t>(cj);
                }
            }
            chosen[key] = best_ci;
            total_best += best_ms;
            total_default += ms_default;
            if (log) {
                const bool small = best_ci >= 2 * gemm_cfgs.size();
                *log += fmt("    %-7s %6ux%-6u -> cfg %u%s (%.3f ms, cfg0 %.3f ms)\n", tyName(w.ty).c_str(), w.nrows, w.ncols,
                            small ? best_ci - static_cast<u32>(2 * gemm_cfgs.size()) : best_ci % static_cast<u32>(gemm_cfgs.size()),
                            small ? " small" : best_ci >= gemm_cfgs.size() ? " +deq" : "", best_ms, ms_default);
            }
        }
    }
    for (Layer& L : layers)
        for (Mat* mp : tuneMats(L)) mp->tune[bucket] = chosen.at(std::make_tuple(static_cast<u32>(mp->ty), mp->nrows, mp->ncols));
    for (Mat* mp : hcTuneMats()) mp->tune[bucket] = chosen.at(std::make_tuple(static_cast<u32>(mp->ty), mp->nrows, mp->ncols));
    prof = saved_prof;
    num_plan.flags.fp8_prefill = saved_fp8;
    num_plan.flags.prec_dec = saved_prec;
    if (log) *log += fmt("    distinct shapes %zu: sum of best %.1f ms vs cfg0 %.1f ms\n", chosen.size(), total_best, total_default);
}

// Model::writeTune / readTune: src/model/qwen35/tune_table.cpp (arch025-M3)

// v0251-a3key: the tune cache key (include/whirl/model.h). The fingerprint reads the tables and fields the tuner and
// Model::matmul use, not copies of them; the threshold / slot part appears only on a family with a gemmfq slot, so a
// threshold change does not force a new table revision where the slot is 0 (gfx1201).
std::string tuneCandidateKey(const device::Profile& p) {
    std::string s = fmt("tunekey1 choices=%u buckets=", n_choices);
    for (const u32 b : tune_sizes) s += fmt("%u,", b);
    const auto cfgs = [&s](const char* name, const auto& table) {
        s += fmt(" %s=", name);
        for (const auto& c : table) s += fmt("%d/%d/%d,", c.bm, c.bn, c.nth);
    };
    cfgs("gemm", kernels::kGemmCfgs);
    cfgs("gemms", kernels::kGemmsCfgs);
    s += fmt(" gemmh_min=%u fast=%d", ops::gemmh_min, p.tune_fast ? 1 : 0);
    if (p.tune_fast) s += fmt(" reject=%.2f@%u", kTuneRejectFactor, kTuneRejectMinN);
    s += fmt(" tie_bm=%d h16_cand=%d fdq=%u/%u", p.gemms_tie_larger_bm ? 1 : 0, p.h16_from_candidates ? 1 : 0,
             static_cast<unsigned>(p.fdq_default), static_cast<unsigned>(p.fdq_big));
    if (p.fdq_default != 0 || p.fdq_big != 0) {
        s += fmt(" fdq_min=%u fdq_big_min=%u", FdqEnv{}.fdq_min, ops::GemmFlags{}.fdq_big_min);
        cfgs("gemmfq", kernels::kGemmFqCfgs);
        s += " fq_names=";
        for (const char* nm : kernels::kGemmFqNames) s += fmt("%s,", nm);
    }
    return s;
}

// The parsed values (Model::fdq / fdq_min), so "t2" and "2" share a table and no raw environment text reaches the file
// name. Without a gemmfq kernel in the code object the switches change nothing (ops::chooseGemmF16 keeps the old plan).
std::string tuneSelectionSuffix(int fdq, std::uint32_t fdq_min, bool has_gemmfq) {
    const FdqEnv def;
    if (!has_gemmfq || (fdq == def.fdq && fdq_min == def.fdq_min)) return std::string();
    if (fdq == 0) return "-fdq0";
    return (fdq < 0 ? std::string("-fdqd-") : fmt("-fdq%d-", fdq)) + std::to_string(fdq_min);
}

std::string tuneCacheStem(const Model& m, const std::string& file_name, std::uintmax_t file_size) {
    bool has_fq = false;
    for (const auto fn : m.k.gemmfq) has_fq = has_fq || fn != nullptr;
    return file_name + "-" + std::to_string(file_size) + device::profile(m.arch).tune_cache_suffix +
           tuneSelectionSuffix(m.fdq, m.fdq_min, has_fq) + ".txt";
}

// Per quant type: int8-activation GEMV vs f32 GEMV on one real matrix.
bool Model::checkGemvq(std::string& log) {
    struct PrecOff {
        bool& p;
        bool s;
        ~PrecOff() { p = s; }
    } prec_off{num_plan.flags.prec_dec, num_plan.flags.prec_dec};
    num_plan.flags.prec_dec = false;  // the int8 kernels (balance / fast), whatever the mode
    const std::vector<float> xs = randomNormal(ff_scratch, 42);
    bool done[n_types] = {};
    bool ok_all = true;
    for (const Layer& L : layers)
        for (const MatList lm = layerMats(L); const Mat& w : lm.slice()) {
            const std::size_t t = ti(w.ty) % n_types;
            if (done[t] || k.gemvq[t] == nullptr) continue;
            done[t] = true;
            hip::upload(ffn_g, xs.data(), w.ncols * 4ull);
            std::vector<float> a(w.nrows), b(w.nrows);
            num_plan.flags.float_gemv = true;
            xq_src = 0;
            x16_src = 0;
            matmul(w, ffn_g, ffn_u, 1, false);
            hip::download(a.data(), ffn_u, a.size() * 4);
            num_plan.flags.float_gemv = false;
            xq_src = 0;
            x16_src = 0;
            matmul(w, ffn_g, ffn_u, 1, false);
            hip::download(b.data(), ffn_u, b.size() * 4);
            double num = 0, den = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
                den += static_cast<double>(a[i]) * a[i];
            }
            const double rel = std::sqrt(num / den);
            if (!(rel < 0.03)) ok_all = false;
            log += fmt("    %-7s %ux%u: rel err %.4f %s\n", tyName(w.ty).c_str(), w.nrows, w.ncols, rel, rel < 0.03 ? "ok" : "FAIL");
        }
    return ok_all;
}

// Multi-row and multi-token GEMV must reproduce the one-token GEMV bitwise
// (MTP greedy == plain greedy): every type, token counts 2..16, R = 1, 2, 4 and
// the WMMA variants, compared per token row with the n = 1 result.
bool Model::checkGemvBitwise(std::string& log) {
    struct PrecOff {
        bool& p;
        bool s;
        ~PrecOff() { p = s; }
    } prec_off{num_plan.flags.prec_dec, num_plan.flags.prec_dec};
    num_plan.flags.prec_dec = false;  // the int8 kernels (balance / fast), whatever the mode
    const std::size_t cols_max = ff_scratch;
    const std::vector<float> xs = randomNormal(max_verify_rows * cols_max, 7);
    bool done[n_types] = {};
    bool all_ok = true;
    const GemvR saved = gemv_r;
    const GemvW saved_w = gemv_w;
    const GemvR saved_k = gemv_k;
    gemv_k = GemvR{};
    for (std::size_t li = 0; li <= layers.size(); ++li) {
        MatList all;
        if (li < layers.size())
            all = layerMats(layers[li]);
        else
            all.add(output);
        for (const Mat& w : all.slice()) {
            const std::size_t t = ti(w.ty) % n_types;
            // f32 / f16 have no int8 GEMV: n = 1 runs gemv_<t>_1 (f32 activations), n = 2..16 the
            // f16 GEMM. They are checked too (C-13): the check FAILS on such files until the
            // multi-token path is made bitwise (known bug; WHIRL_GEMV_BITWISE_FLOAT=warn reports
            // without failing).
            const bool flt = w.ty == GgmlType::f32 || w.ty == GgmlType::f16;
            if (li < layers.size() && done[t]) continue;
            if (k.gemvq[t] == nullptr && !flt) continue;
            done[t] = true;
            const std::size_t nr = w.nrows;
            // (f32 / f16 are also checked for the 17..32-row wide verify, RC-R1: ref rows up to max_verify_rows)
            const u32 n_ref = flt ? max_verify_rows : max_small_batch;
            std::vector<float> ref(n_ref * nr), got(n_ref * nr);
            for (u32 tk = 0; tk < n_ref; ++tk) {
                hip::upload(ffn_g, xs.data() + tk * w.ncols, w.ncols * 4ull);
                xq_src = 0;
                matmul(w, ffn_g, ffn_u, 1, false);
                hip::download(ref.data() + tk * nr, ffn_u, nr * 4);
            }
            hip::upload(ffn_g, xs.data(), static_cast<std::size_t>(n_ref) * w.ncols * 4);
            u32 bad = 0;
            for (u32 nt = 2; nt <= max_small_batch; ++nt) {
                for (int r : {1, 2, 4, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29}) {
                    gemv_k[nt] = 0;
                    if (r > 20) {  // feat026-ggemv gemvk variant r - 20 (gfx1151 MXFP4, 2..8 tokens)
                        if (w.ty != GgmlType::mxfp4 || nt > static_cast<u32>(kernels::kGemvkMaxNt) || k.gemvk[r - 20][nt - 2] == nullptr) continue;
                        gemv_w[t][nt] = 0;
                        gemv_k[nt] = static_cast<std::uint8_t>(r - 20);
                    } else if (r < 10) {
                        if (r > 1 && k.gemvq_mr[r / 2 - 1][nt - 2][t] == nullptr) continue;
                        gemv_r[nt] = static_cast<std::uint8_t>(r);
                        gemv_w[t][nt] = 0;
                    } else {
                        if (k.gemvw[r - 10][nt - 2][t] == nullptr) continue;
                        gemv_w[t][nt] = static_cast<std::uint8_t>(r - 10);
                    }
                    xq_src = 0;
                    matmul(w, ffn_g, ffn_u, nt, false);
                    hip::download(got.data(), ffn_u, nt * nr * 4);
                    if (std::memcmp(got.data(), ref.data(), nt * nr * 4) != 0) {
                        bad += 1;
                        if (bad <= 3) {
                            std::size_t nd = 0;
                            float maxd = 0;
                            for (std::size_t i = 0; i < nt * nr; ++i) {
                                if (got[i] != ref[i]) nd += 1;
                                maxd = std::max(maxd, std::fabs(got[i] - ref[i]));
                            }
                            log += fmt("    %-7s nt=%u %s=%d: MISMATCH (%zu of %zu differ, max |d| %.3e)\n", tyName(w.ty).c_str(), nt,
                                       r < 10 ? "R" : r < 20 ? "W" : "K", r < 10 ? r : r < 20 ? r - 10 : r - 20, nd, static_cast<std::size_t>(nt) * nr, maxd);
                        }
                    }
                }
                gemv_r = saved;
                gemv_w = saved_w;
                gemv_k[nt] = 0;
            }
            if (flt) {
                // wide verify (17..32 rows, small_max raised like the verify entry points do): the GEMV family
                // must still reproduce the n = 1 kernel per token
                struct SmallMax {
                    u32& v;
                    u32 s;
                    ~SmallMax() { v = s; }
                } sm_guard{small_max, small_max};
                small_max = max_verify_rows;
                for (u32 nt = max_small_batch + 1; nt <= max_verify_rows; ++nt) {
                    xq_src = 0;
                    matmul(w, ffn_g, ffn_u, nt, false);
                    hip::download(got.data(), ffn_u, nt * nr * 4);
                    if (std::memcmp(got.data(), ref.data(), nt * nr * 4) != 0) {
                        bad += 1;
                        if (bad <= 3) log += fmt("    %-7s nt=%u (wide verify): MISMATCH\n", tyName(w.ty).c_str(), nt);
                    }
                }
            }
            const auto env = whirl::config::snapshotOf(*this);  // the load's (arch025-N1)
            const auto& fw = env->gemv_bitwise_float;
            const bool warn_only = flt && fw && *fw == "warn";
            if (bad > 0 && !warn_only) all_ok = false;
            log += fmt("    %-7s %ux%u: multi-token / multi-row GEMV bitwise == 1-token: %s\n", tyName(w.ty).c_str(), w.nrows, w.ncols,
                       bad == 0 ? "ok" : (warn_only ? "FAIL (known bug C-13, warn only)" : "FAIL"));
        }
    }
    gemv_r = saved;
    gemv_w = saved_w;
    gemv_k = saved_k;
    xq_src = 0;
    return all_ok;
}

// Prefill-batch invariance: a row's GEMM result must not depend on the GEMM
// config, and a token's MoE output not on the expert token tile or the other
// rows. Random inputs, bitwise.
bool Model::checkPrefillInvariance(std::string& log) {
    const u32 n = 200;
    const std::vector<float> xs = randomNormal(static_cast<std::size_t>(n) * ff_scratch, 7);
    bool done[n_types] = {};
    bool all_ok = true;
    for (const Layer& L : layers)
        for (const MatList lm = layerMats(L); const Mat& w0 : lm.slice()) {
            const std::size_t t = ti(w0.ty) % n_types;
            if (done[t] || k.gemmc[0][t] == nullptr) continue;
            done[t] = true;
            Mat w = w0;
            hip::upload(ffn_g, xs.data(), static_cast<std::size_t>(n) * w.ncols * 4);
            std::vector<float> ref(static_cast<std::size_t>(n) * w.nrows), got(ref.size());
            u32 bad_cfg = 0;
            int first_bad = -1;
            for (u32 c = 0; c < n_choices; ++c) {
                if (c >= gemm_cfgs.size() && c < 2 * gemm_cfgs.size() && w.ty == GgmlType::f16) continue;
                if (c >= 2 * gemm_cfgs.size()) {
                    if (k.gemms[c - 2 * gemm_cfgs.size()][t] == nullptr || w.ncols % 256 != 0) continue;
                } else if (k.gemmc[c % gemm_cfgs.size()][t] == nullptr) {
                    continue;
                }
                w.tune.fill(static_cast<std::uint8_t>(c));
                xq_src = 0;
                x16_src = 0;
                matmul(w, ffn_g, ffn_u, n, false);
                hip::download(c == 0 ? ref.data() : got.data(), ffn_u, ref.size() * 4);
                if (c == 0) continue;
                if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
                    bad_cfg += 1;
                    if (first_bad < 0) first_bad = static_cast<int>(c);
                }
            }
            w.tune.fill(0);
            xq_src = 0;
            x16_src = 0;
            matmul(w, ffn_g, ffn_u, 40, false);
            hip::download(got.data(), ffn_u, 40ull * w.nrows * 4);
            const bool sub_ok = std::memcmp(ref.data(), got.data(), 40ull * w.nrows * 4) == 0;
            if (!(bad_cfg == 0 && sub_ok)) all_ok = false;
            log += fmt("    GEMM %-7s %ux%u, %u rows: configs differing from cfg 0: %u (first %d), 40-row subset %s %s\n", tyName(w.ty).c_str(), w.nrows,
                       w.ncols, n, bad_cfg, first_bad, sub_ok ? "same" : "DIFFERENT", bad_cfg == 0 && sub_ok ? "ok" : "FAIL");
        }
    // v0252-pp2k2 (F1 GEMM tail split): a 256-token-tile f16 GEMM (gemmh_f16 / gemmhq, a dequant choice from 512 rows) whose
    // rows are just past a 256 multiple runs as the full tiles + one gemms launch for the tail (ops::planGemmF16). Per type
    // with a gemms kernel: 2058 rows (the 2k cell) and 1033 (the MTP batch after the capture row), split on vs one launch,
    // every output bitwise equal, and the plan must really be split (2 pieces), else the comparison proves nothing. The f16
    // GEMM path is forced as in checkPreciseDecode (a balance / fast load would take the fp8 GEMM for MXFP4 matrices).
    // Rows past the scratch (max_batch) are skipped and logged.
    {
        bool tdone[n_types] = {};
        const int saved_tail = gemm_tail;
        const bool saved_fp8 = nf().fp8_prefill, saved_out_h16 = out_h16;
        num_plan.flags.fp8_prefill = false;
        out_h16 = false;
        for (const Layer& L : layers)
            for (const MatList lm = layerMats(L); const Mat& w0 : lm.slice()) {
                const std::size_t t = ti(w0.ty) % n_types;
                if (tdone[t] || w0.ty == GgmlType::f16 || w0.ty == GgmlType::f32 || w0.ncols % 256 != 0) continue;
                bool has_gemms = false;
                for (std::size_t s = 0; s < k.gemms.size(); ++s) has_gemms = has_gemms || k.gemms[s][t] != nullptr;
                if (!has_gemms || k.gemmh_f16 == nullptr) continue;
                tdone[t] = true;
                Mat w = w0;
                // a dequant choice whose f16 kernel exists: from 512 rows its plan is gemmh_f16 (or gemmhq when on)
                int deq = -1;
                for (std::size_t c = 0; c < gemm_cfgs.size() && deq < 0; ++c)
                    if (k.gemmc[c][ti(GgmlType::f16)] != nullptr) deq = static_cast<int>(gemm_cfgs.size() + c);
                if (deq < 0) continue;
                w.tune.fill(static_cast<std::uint8_t>(deq));
                for (const u32 nt : {2058u, 1033u}) {
                    if (nt > max_batch || static_cast<std::uint64_t>(nt) * std::max(w.ncols, w.nrows) > static_cast<std::uint64_t>(max_batch) * ff_scratch) {
                        log += fmt("    GEMM tail %-7s %u rows: skipped (scratch holds %u rows)\n", tyName(w.ty).c_str(), nt, max_batch);
                        continue;
                    }
                    const std::vector<float> xt = randomNormal(static_cast<std::size_t>(nt) * w.ncols, 11);
                    std::vector<float> one(static_cast<std::size_t>(nt) * w.nrows), split(one.size());
                    hip::upload(ffn_g, xt.data(), xt.size() * 4);
                    const ops::GemmPieces pc = ops::planGemmF16(matShape(w), nt, w.tune[tuneBucket(nt)], [&] {
                        ops::GemmFlags f = gemmFlags();
                        f.gemm_tail = true;
                        return f;
                    }(), k);
                    for (const int on : {0, 1}) {
                        gemm_tail = on;
                        xq_src = 0;
                        x16_src = 0;
                        matmul(w, ffn_g, ffn_u, nt, false);
                        hip::download((on ? split : one).data(), ffn_u, one.size() * 4);
                    }
                    const bool same = std::memcmp(one.data(), split.data(), one.size() * 4) == 0;
                    if (!same || pc.n != 2) all_ok = false;
                    log += fmt("    GEMM tail %-7s %ux%u, %u rows: %zu launch piece(s) (tail %u rows) vs one launch: %s\n", tyName(w.ty).c_str(), w.nrows,
                               w.ncols, nt, pc.n, pc.n == 2 ? pc.p[1].rows : 0u,
                               pc.n != 2 ? "NOT SPLIT FAIL" : same ? "same ok" : "DIFFERENT FAIL");
                }
            }
        gemm_tail = saved_tail;
        num_plan.flags.fp8_prefill = saved_fp8;
        out_h16 = saved_out_h16;
    }
    // MoE: tile 32 vs 64, and the first 40 tokens alone
    for (const Layer& L : layers) {
        if (!L.moe) continue;
        const u32 E = cfg.n_embd;
        std::vector<float> a(static_cast<std::size_t>(n) * E), b(a.size());
        const u32 saved = nf().moe_bn_force;
        const u32 bns[3] = {32, 64, 32};
        for (int pass = 0; pass < 3; ++pass) {
            const u32 rows = pass == 2 ? 40 : n;
            num_plan.flags.moe_bn_force = bns[pass];
            hip::upload(x, xs.data(), static_cast<std::size_t>(rows) * E * 4);
            moeBlock(L.post_norm, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, rows);
            hip::download((pass == 0 ? a : b).data(), x, static_cast<std::size_t>(rows) * E * 4);
            if (pass == 0) continue;
            const bool same = std::memcmp(a.data(), b.data(), static_cast<std::size_t>(rows) * E * 4) == 0;
            if (!same) all_ok = false;
            log += fmt("    MoE tile 32 vs %s: %s\n", pass == 1 ? "64 (200 rows)" : "32 (first 40 rows alone)", same ? "same ok" : "DIFFERENT");
        }
        num_plan.flags.moe_bn_force = saved;
        break;
    }
    return all_ok;
}

// Precise decode (P-8): per weight type, every row of a small batch (n = 2..16, and 17 / 32
// as in a wide verify) bitwise == the same token alone (n = 1), and (not the head) == the
// same row inside a 40-row prefill GEMM; MoE: a token's block output alone == inside a
// batch of 16 == inside the 40-row prefill path. Random inputs.
bool Model::checkPreciseDecode(std::string& log) {
    const bool saved_prec = nf().prec_dec;
    const u32 saved_small = small_max;
    // The model may be loaded in balance / fast (selftest's default mode is balance since
    // 0.2.0): turn every lossy prefill item off, as a --precise load has them, or the
    // "== prefill GEMM rows" and MoE prefill-path comparisons below measure the fp8 / h16
    // paths instead of the precise ones.
    const bool saved_fp8 = nf().fp8_prefill, saved_moe_fp8 = nf().moe_fp8, saved_out_h16 = out_h16;
    const auto restore = [&] {
        num_plan.flags.prec_dec = saved_prec;
        small_max = saved_small;
        num_plan.flags.fp8_prefill = saved_fp8;
        num_plan.flags.moe_fp8 = saved_moe_fp8;
        out_h16 = saved_out_h16;
    };
    num_plan.flags.fp8_prefill = false;
    num_plan.flags.moe_fp8 = false;
    out_h16 = false;
    num_plan.flags.prec_dec = true;
    const u32 NP = 40;  // > every gvMax(): the prefill GEMM
    const std::vector<float> xs = randomNormal(static_cast<std::size_t>(NP) * ff_scratch, 13);
    bool done[n_types] = {};
    bool all_ok = true;
    const std::string miss = precMissing();
    if (!miss.empty()) {
        log += "    precise decode: missing " + miss + " - FAIL\n";
        restore();
        return false;
    }
    for (std::size_t li = 0; li <= layers.size(); ++li) {
        MatList all;
        if (li < layers.size())
            all = layerMats(layers[li]);
        else
            all.add(output);
        for (const Mat& w : all.slice()) {
            const bool head = w.ptr == output.ptr;
            const std::size_t t = ti(w.ty) % n_types;
            if (!head && done[t]) continue;
            if (!head) done[t] = true;
            const std::size_t nr = w.nrows;
            const DevPtr yb = head ? logits : ffn_u;
            std::vector<float> solo(32 * nr), got(32 * nr), pre;
            hip::upload(ffn_g, xs.data(), static_cast<std::size_t>(NP) * w.ncols * 4);
            small_max = max_small_batch;
            for (u32 tk = 0; tk < 32; ++tk) {
                x16_src = 0;
                xq_src = 0;
                matmul(w, ffn_g + static_cast<DevPtr>(tk) * w.ncols * 4, yb, 1, false);
                hip::download(solo.data() + tk * nr, yb, nr * 4);
            }
            u32 bad = 0;
            std::string where;
            for (u32 nt : {2u, 3u, 4u, 8u, 13u, 16u, 17u, 32u}) {
                small_max = nt > max_small_batch ? max_verify_rows : max_small_batch;
                x16_src = 0;
                xq_src = 0;
                matmul(w, ffn_g, yb, nt, false);
                hip::download(got.data(), yb, nt * nr * 4);
                if (std::memcmp(got.data(), solo.data(), nt * nr * 4) != 0) {
                    bad += 1;
                    where += fmt(" n=%u", nt);
                }
            }
            small_max = max_small_batch;
            bool pre_ok = true;
            if (!head) {
                pre.resize(static_cast<std::size_t>(NP) * nr);
                x16_src = 0;
                matmul(w, ffn_g, yb, NP, false);
                hip::download(pre.data(), yb, pre.size() * 4);
                pre_ok = std::memcmp(pre.data(), solo.data(), 32 * nr * 4) == 0;
            }
            // accuracy vs a double-precision CPU product of the same f16 activations is in the
            // kernel test; here: the solo row vs the f32-activation reference GEMV (sanity)
            double num = 0, den = 0;
            {
                std::vector<float> ref(nr);
                const bool fg = nf().float_gemv, pd = nf().prec_dec;
                num_plan.flags.float_gemv = true;
                num_plan.flags.prec_dec = false;
                x16_src = 0;
                xq_src = 0;
                if (k.gemv1[t] != nullptr) {
                    matmul(w, ffn_g, yb, 1, false);
                    hip::download(ref.data(), yb, nr * 4);
                    for (std::size_t i = 0; i < nr; ++i) {
                        const double d = static_cast<double>(ref[i]) - solo[i];
                        num += d * d;
                        den += static_cast<double>(ref[i]) * ref[i];
                    }
                }
                num_plan.flags.float_gemv = fg;
                num_plan.flags.prec_dec = pd;
            }
            const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
            const bool ok = bad == 0 && pre_ok && rel < 0.01;
            if (!ok) all_ok = false;
            log += fmt("    precise %-7s %ux%u%s: batch rows == solo: %s%s; == prefill GEMM rows: %s; rel err vs f32 GEMV %.2e %s\n",
                       tyName(w.ty).c_str(), w.nrows, w.ncols, head ? " (head)" : "", bad == 0 ? "yes" : "NO", where.c_str(),
                       head ? "n/a" : (pre_ok ? "yes" : "NO"), rel, ok ? "ok" : "FAIL");
        }
    }
    for (const Layer& L : layers) {
        if (!L.moe) continue;
        const u32 E = cfg.n_embd;
        const std::vector<float> xm = randomNormal(static_cast<std::size_t>(NP) * E, 17);
        std::vector<float> solo(32ull * E), got(static_cast<std::size_t>(NP) * E);
        for (u32 tk = 0; tk < 32; ++tk) {
            hip::upload(x, xm.data() + static_cast<std::size_t>(tk) * E, E * 4ull);
            moeBlock(L.post_norm, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, 1);
            hip::download(solo.data() + static_cast<std::size_t>(tk) * E, x, E * 4ull);
        }
        std::string res;
        bool ok = true;
        for (u32 rows : {2u, 3u, 4u, 8u, 16u, 17u, 24u, 32u}) {  // 17..32: wide verify (n-gram drafts)
            hip::upload(x, xm.data(), static_cast<std::size_t>(rows) * E * 4);
            moeBlock(L.post_norm, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, rows);
            hip::download(got.data(), x, static_cast<std::size_t>(rows) * E * 4);
            const bool same = std::memcmp(got.data(), solo.data(), static_cast<std::size_t>(rows) * E * 4) == 0;
            if (!same) ok = false;
            res += fmt(" n=%u %s", rows, same ? "same" : "DIFFERENT");
        }
        {
            // sanity: the decode experts vs the prefill (f16 GEMM) path on the same tokens
            hip::upload(x, xm.data(), static_cast<std::size_t>(NP) * E * 4);
            moeBlock(L.post_norm, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, NP);
            hip::download(got.data(), x, static_cast<std::size_t>(NP) * E * 4);
            double num = 0, den = 0;
            for (std::size_t i = 0; i < 16ull * E; ++i) {
                const double dx = static_cast<double>(got[i]) - xm[i], ds = static_cast<double>(solo[i]) - xm[i];
                num += (dx - ds) * (dx - ds);
                den += ds * ds;
            }
            const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
            if (!(rel < 0.02)) ok = false;
            res += fmt("; MoE output vs prefill path rel diff %.2e", rel);
        }
        if (!ok) all_ok = false;
        log += fmt("    precise MoE block, a token alone vs in a batch:%s %s\n", res.c_str(), ok ? "ok" : "FAIL");
        {
            // balance / fast (int8 decode experts): a 17..32-row wide verify batch (small_max
            // raised as in verifyBatch) must give every row the bits of its 1-token decode
            num_plan.flags.prec_dec = false;
            num_plan.flags.fp8_prefill = saved_fp8;  // the loaded balance / fast items
            num_plan.flags.moe_fp8 = saved_moe_fp8;
            small_max = max_small_batch;
            for (u32 tk = 0; tk < 32; ++tk) {
                hip::upload(x, xm.data() + static_cast<std::size_t>(tk) * E, E * 4ull);
                moeBlock(L.post_norm, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, 1);
                hip::download(solo.data() + static_cast<std::size_t>(tk) * E, x, E * 4ull);
            }
            std::string rb;
            bool okb = true;
            for (u32 rows : {2u, 8u, 16u, 17u, 24u, 32u}) {
                small_max = rows > max_small_batch ? max_verify_rows : max_small_batch;
                hip::upload(x, xm.data(), static_cast<std::size_t>(rows) * E * 4);
                moeBlock(L.post_norm, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, rows);
                hip::download(got.data(), x, static_cast<std::size_t>(rows) * E * 4);
                const bool same = std::memcmp(got.data(), solo.data(), static_cast<std::size_t>(rows) * E * 4) == 0;
                if (!same) okb = false;
                rb += fmt(" n=%u %s", rows, same ? "same" : "DIFFERENT");
            }
            small_max = max_small_batch;
            num_plan.flags.prec_dec = true;
            num_plan.flags.fp8_prefill = false;
            num_plan.flags.moe_fp8 = false;
            if (!okb) all_ok = false;
            log += fmt("    balance MoE block (int8 decode experts), a token alone vs in a verify batch:%s %s\n", rb.c_str(), okb ? "ok" : "FAIL");
        }
        break;
    }
    restore();
    xq_src = 0;
    x16_src = 0;
    return all_ok;
}

// DFlash2 hidden capture: captureLayerInput copies exactly x into each slot.
bool Model::checkCapture(std::string& log) {
    // capture slots for the embeddings, a middle layer and the last layer output
    const std::vector<u32> keep_ids = dflash ? dflash->cfg.target_layers : std::vector<u32>{};
    const u32 keep_rows = cap_rows;
    const std::vector<u32> layer_ids = {0, cfg.n_layer / 2, cfg.n_layer};
    const u32 rows = std::min<u32>(256, max_batch), n = std::min<u32>(300, max_batch);
    enableCaptureLayers(layer_ids, rows);
    const u32 c = std::min(n, rows);
    const u64 E = cfg.n_embd;
    bool ok = true;
    for (std::size_t j = 0; j < layer_ids.size(); ++j) {
        const std::vector<float> xs = randomNormal(static_cast<std::size_t>(n) * E, 31 + static_cast<u32>(j));
        hip::upload(x, xs.data(), xs.size() * 4);
        captureLayerInput(layer_ids[j], n);
        hip::streamSync(stream);
        std::vector<float> got(static_cast<std::size_t>(c) * E);
        hip::download(got.data(), cap_buf + static_cast<u64>(j) * cap_rows * E * 4, got.size() * 4);
        ok = ok && cap_n == c && std::memcmp(got.data(), xs.data() + static_cast<std::size_t>(n - c) * E, got.size() * 4) == 0;
    }
    log += fmt("    DFlash2 hidden capture (layer inputs 0 / %u / %u, last %u of %u rows) == x: %s\n", cfg.n_layer / 2, cfg.n_layer, c, n,
               ok ? "ok" : "FAIL");
    if (!keep_ids.empty() && keep_rows > 0) enableCaptureLayers(keep_ids, keep_rows);
    else disableCapture();
    return ok;
}

// attn_wsplit consistency: the grouped (verify) launch must give every query
// the same partials, bit for bit, as its own one-query launch.
bool Model::checkAttnGroups(std::string& log, u32 p0, u32 n, bool wide) {
    const u32 hd = cfg.head_dim;
    if (k.attn_wsplit1 == nullptr || hd != 256) return true;
    if (wide && k.attn_wsplit2 == nullptr) return true;
    if (kvKf16(kv_fmt) || kvIs4bit(kv_fmt)) return true;  // probe: q8 or f16 only
    std::size_t li_attn = 0;
    for (std::size_t i = 0; i < layers.size(); ++i)
        if (layers[i].kind == LayerKind::attn) {
            li_attn = i;
            break;
        }
    std::mt19937_64 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::size_t qn = static_cast<std::size_t>(n) * cfg.n_head * 2 * hd;
    std::vector<float> qh(qn);
    for (float& v : qh) v = nd(rng);
    hip::upload(qf, qh.data(), qn * 4);
    const std::size_t kvn = static_cast<std::size_t>(p0 + n) * cfg.n_head_kv * hd;
    auto f16bits = [](float f) {
        // round-to-nearest-even float -> half (finite, normal range inputs)
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        const std::uint32_t sign = (u >> 16) & 0x8000;
        int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
        std::uint32_t mant = u & 0x7fffff;
        if (e <= 0) return static_cast<std::uint16_t>(sign);
        if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7c00);
        std::uint32_t hm = mant >> 13;
        const std::uint32_t rem = mant & 0x1fff;
        if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) {
            hm += 1;
            if (hm == 0x400) {
                hm = 0;
                e += 1;
            }
        }
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e) << 10) | hm);
    };
    if (kvQuant(kv_fmt)) {
        std::uniform_int_distribution<int> qd(-127, 127);
        std::uniform_real_distribution<float> sd(0.0f, 1.0f);
        std::vector<std::int8_t> q8(kvn);
        std::vector<std::uint16_t> sh(kvn / 32);
        const DevPtr dsts[2] = {kcache[li_attn], vcache[li_attn]};
        const DevPtr sdst[2] = {kscale[li_attn], vscale[li_attn]};
        for (int j = 0; j < 2; ++j) {
            for (auto& v : q8) v = static_cast<std::int8_t>(qd(rng));
            for (auto& v : sh) v = f16bits(0.02f + 0.01f * sd(rng));
            hip::upload(dsts[j], q8.data(), q8.size());
            hip::upload(sdst[j], sh.data(), sh.size() * 2);
        }
    } else {
        std::vector<std::uint16_t> kvh(kvn);
        for (auto& v : kvh) v = f16bits(nd(rng) * 0.5f);
        hip::upload(kcache[li_attn], kvh.data(), kvn * 2);
        for (auto& v : kvh) v = f16bits(nd(rng) * 0.5f);
        hip::upload(vcache[li_attn], kvh.data(), kvn * 2);
    }
    std::vector<i32> posv(n);
    for (u32 r = 0; r < n; ++r) posv[r] = static_cast<i32>(p0 + r);
    hip::upload(pos_buf, posv.data(), n * 4);
    const u32 n_split = std::min<u32>(64, (max_ctx + 63) / 64);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const std::size_t ml_n = static_cast<std::size_t>(n) * n_split * cfg.n_head * 2;
    const std::size_t acc_n = static_cast<std::size_t>(n) * n_split * cfg.n_head * hd;
    std::vector<float> ml_a(ml_n), acc_a(acc_n), ml_b(ml_n), acc_b(acc_n);
    const KvArgs kva = kvArgs(kvLayer(li_attn), 0, 0);
    for (int mode = 0; mode < 2; ++mode) {
        hip::memset(part_ml, 0, ml_n * 4);
        hip::memset(part_acc, 0, acc_n * 4);
        AwGroups groups;
        u32 ng = 0;
        if (mode == 0) {
            groups.first[0] = 0;
            groups.count[0] = static_cast<i32>(n);
            ng = 1;
        } else {
            for (u32 r = 0; r < n; ++r) {
                groups.first[r] = static_cast<i32>(r);
                groups.count[r] = 1;
            }
            ng = n;
        }
        hip::launch(mode == 0 && wide ? k.attn_wsplit2 : k.attn_wsplit1, hip::Dim3{cfg.n_head_kv, n_split, ng}, hip::Dim3{128}, 0, stream, qf,
                    kva, part_ml, part_acc,
                    static_cast<i32>(cfg.n_head), static_cast<i32>(cfg.n_head_kv), static_cast<i32>(2 * hd), pos_buf, scale, u64(0), groups);
        hip::sync();
        hip::download((mode == 0 ? ml_a : ml_b).data(), part_ml, ml_n * 4);
        hip::download((mode == 0 ? acc_a : acc_b).data(), part_acc, acc_n * 4);
    }
    std::size_t bad_ml = 0, bad_acc = 0;
    float maxd = 0;
    const std::size_t per_q_ml = static_cast<std::size_t>(n_split) * cfg.n_head * 2;
    for (u32 t = 0; t < n; ++t)
        for (u32 sp = 0; sp < n_split; ++sp)
            for (u32 hh = 0; hh < cfg.n_head; ++hh) {
                const std::size_t i = t * per_q_ml + (static_cast<std::size_t>(sp) * cfg.n_head + hh) * 2;
                if (std::isinf(ml_a[i]) && ml_a[i] < 0 && std::isinf(ml_b[i]) && ml_b[i] < 0) continue;
                if (std::memcmp(&ml_a[i], &ml_b[i], 8) != 0) bad_ml += 1;
                const std::size_t ai = (static_cast<std::size_t>(t) * n_split * cfg.n_head + static_cast<std::size_t>(sp) * cfg.n_head + hh) * hd;
                for (u32 d = 0; d < hd; ++d)
                    if (std::memcmp(&acc_a[ai + d], &acc_b[ai + d], 4) != 0) {
                        bad_acc += 1;
                        maxd = std::max(maxd, std::fabs(acc_a[ai + d] - acc_b[ai + d]));
                    }
            }
    const bool ok = bad_ml == 0 && bad_acc == 0;
    log += fmt("  attn_wsplit%s grouped vs per-query, %u queries at pos %u: ml mismatches %zu, acc mismatches %zu (max |d| %.3e) %s\n",
               wide ? "2" : "1", n, p0, bad_ml, bad_acc, maxd, ok ? "ok" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// tune cache + runtime switches

namespace {

bool tryRead(const std::string& path, std::string& out) {
    try {
        std::error_code ec;
        if (!std::filesystem::exists(widen(path), ec)) return false;
        out = readFile(path);
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

// arch025-N2b: what numerics::plan needs from the Model (tune.cpp:917-937 before N2b, plus the N2a fields)
whirl::numerics::Target numericsTarget(const Model& m) {
    namespace nu = whirl::numerics;
    nu::Target t;
    const device::Profile& prof = device::profile(m.arch);
    t.gfx1151 = prof.numerics_8060s;
    t.has_mxfp4 = m.type_bytes[ti(GgmlType::mxfp4)] > 0;
    t.moe = m.cfg.moe;
    for (const Layer& L : m.layers)
        if (L.moe) {
            t.moe_mxfp4 = L.moe->gate.ty == GgmlType::mxfp4 && L.moe->up.ty == GgmlType::mxfp4 && L.moe->down.ty == GgmlType::mxfp4;
            break;
        }
    // v0252-qwen4-prefill (PLAN V1-175): a mixed file (first MoE layer not MXFP4, some other layer all-MXFP4: the Qwen4 C5
    // file) gets the 8060S moep prefill plan for its MXFP4 layers; WHIRL_MOEP_MIXED=0 = off (the previous plan, the screen's
    // reference arm). A qwen35 / qwen35moe file is all-MXFP4 or all-not, so moe_mxfp4_some stays false for it.
    if (!t.moe_mxfp4) {
        const auto env_p = whirl::config::snapshotOf(m);  // the load's (arch025-N1)
        const auto& v = env_p->moep_mixed;
        if (!(v && *v == "0"))
            for (const Layer& L : m.layers)
                if (L.moe && L.moe->gate.ty == GgmlType::mxfp4 && L.moe->up.ty == GgmlType::mxfp4 && L.moe->down.ty == GgmlType::mxfp4) {
                    t.moe_mxfp4_some = true;
                    break;
                }
    }
    t.k_gemm8 = m.k.gemm8[0] != nullptr;
    t.k_gemm8_moe = m.k.gemm8_moe != nullptr && m.k.gemm8_moe32 != nullptr && m.k.gemm8_moeh != nullptr && m.k.gemm8_moe32h != nullptr &&
                    m.k.moe_gather_fp8 != nullptr;
    t.k_gdn_wmma = m.k.gdn_wprep != nullptr;
    t.k_kv_q8v = m.k.caps.kv_q8v;
    t.k_kv_q8h = m.k.caps.kv_q8h;
    t.mtp = m.mtp.has_value();
    t.k_spec_sample = m.k.draft_sample_rows != nullptr;
    t.k_kv_q4 = m.k.caps.kv_q4;
    t.kv_explicit = m.kv_req.has_value();
    t.fast_kv_q8h = t.gfx1151 && t.k_kv_q8h;
    // GDN-8S (tune.cpp:905-909 before N2b): the gfx1151 strix-llama.cpp chunked prefill's device, kernels and shape
    t.strix_profile = prof.gdn_strix;
    t.k_gdn_sx = m.k.gdn_sx_prep != nullptr && m.k.gdn_sx_scan != nullptr;
    // v0252-qwen4-8sgdnsc: the column-split scans (flag gdn_scsplit); round 3: the card's default gdn_sx_scan_rv
    t.gdn_scan_rv_profile = prof.gdn_scan_rv;
    // v0252-qwen4-8shcupo: the less-LDS HC up GEMMs hc_up_gmo1..4_q8_0h (flag hc_upocc8s)
    t.k_hc_upocc8s = m.k.hc_up_gmo_q8_0h[0] != nullptr && m.k.hc_up_gmo_q8_0h[1] != nullptr && m.k.hc_up_gmo_q8_0h[2] != nullptr &&
                     m.k.hc_up_gmo_q8_0h[3] != nullptr;
    t.hc_upocc8s_profile = prof.hc_upocc8s;
    t.k_gdn_scsplit = m.k.gdn_sx_scan_c1 != nullptr && m.k.gdn_sx_scan_c2 != nullptr && m.k.gdn_sx_scan_c4 != nullptr &&
                      m.k.gdn_sx_scan_c8 != nullptr && m.k.gdn_sx_scan_r != nullptr && m.k.gdn_sx_scan_rv != nullptr;
    t.gdn_strix_shape = m.cfg.d_state == 128 && m.cfg.headV() == 128 && m.cfg.n_k_heads > 0 && m.cfg.n_v_heads % m.cfg.n_k_heads == 0 &&
                        m.cfg.n_v_heads / m.cfg.n_k_heads <= 4;
    t.k_gemm8t = m.hasTiledFp8();
    // v0252-f2: the fast MoE relaxacc arm this GPU ships (numerics::relax_moe_default_*); v0252-f2def: k_relax_rank =
    // F1's one-pass check (KernelTable::argmax_rank_rows_to) is in the code object (the R9700 takes the arm only with it)
    // and (v0252-f2def2) the family enables it (device::Profile::relax_rank_check; Context::setRelaxRank reads the same)
    t.relax_moe_arm = whirl::numerics::relaxMoeDefaultName(t.gfx1151);
    // v0252-b5 round 3 (PLAN V1-97): the dense fast arm of this GPU (gfx1201 k8a02; gfx1151 k8a02 since v0252-8sdec)
    t.relax_dense_arm = whirl::numerics::relaxDenseDefaultName(t.gfx1151);
    t.k_relax_rank = prof.relax_rank_check && m.k.argmax_rank_rows_to != nullptr;
    // v0252-f5 (moeskip): the routing / grouping / combine entry points (both code objects) and the per-card fast default rule
    t.k_moe_skip = m.k.moe_topk_skip != nullptr && m.k.moe_skip_apply != nullptr && m.k.moe_route_skip != nullptr && m.k.moe_combine_skip != nullptr;
    t.moeskip_default = t.gfx1151 ? nu::moeskip_fast_default_8060s : nu::moeskip_fast_default_r9700;
    t.attn_sx_dense_profile = prof.attn_sx_dense;  // v0252-swattn: attn_sx by default for dense models too (8060S)
    t.attn_sx_profile = prof.attn_sx_balance;  // v0252-strixc2: the gfx1151 balance prefill attention (numerics flag attn_sx)
    t.attn_i4qk_profile = prof.attn_i4qk_fast;  // v0252-8sfp: the gfx1151 fast int4 Q.K^T prefill attention (flag attn_i4qk)
    t.attn_sxn_profile = prof.attn_sx_nosel;  // v0252-attnsx: attn_sxn<NP> for attn_sx<NP> (flag attn_sxn; the 8060S default since round 5)
    t.attn_pfx_profile = prof.attn_pfx_f16r;  // v0252-attnlat: the one-clause f16 prefill attention (flag attn_pfx, opt-in)
    t.attn_i4pf_profile = prof.attn_i4_qlds_pf;  // v0252-8sattn3: its Q-in-LDS + prefetch form (flag attn_i4pf, opt-in)
    // v0252-qwen4-xnhdef (PLAN V1-169): the HC f16-xn prefill norm (flag hc_xnh): the model has the HC mixer and the code object
    // the f16-xn norm + up kernels; the card's per-mode default (gfx1201 balance, gfx1151 fast)
    t.k_hc_xnh = m.cfg.q4.hc_count > 0 && m.k.hc_comb_norm_v4xh != nullptr && (m.k.hc_up_gm2vh_q8_0 != nullptr || m.k.hc_up_gm_q8_0h != nullptr);
    t.hc_xnh_balance = prof.hc_xnh_balance;
    t.hc_xnh_fast = prof.hc_xnh_fast;
    // v0252-qwen4-hcdnrdef (PLAN V1-169): the HC down split-K of a prefill mixer (flag hc_dnr): the model has the HC mixer and
    // the code object hc_lo_ps plus a split-K kernel (gfx1201); the card's per-mode default (gfx1201 balance "2f")
    t.k_hc_dnr = m.cfg.q4.hc_count > 0 && m.k.hc_lo_ps != nullptr &&
                 (m.k.hc_dnr_q8_0 != nullptr || m.k.hc_dnr64_q8_0 != nullptr || m.k.hc_dnr_f16 != nullptr);
    t.hc_dnr_balance = nu::parseHcDnr(prof.hc_dnr_balance).value_or(0);
    t.hc_dnr_fast = nu::parseHcDnr(prof.hc_dnr_fast).value_or(0);
    // v0252-qwen4-r97c0 (PLAN V1-169): the device-written QSA prefill cache rows (flag qsa_pfdev): a QSA model (cfg.q4.qsa) and the code
    // object's qsa_kstore + qsa_kpool; the card's per-mode default (gfx1201 balance / fast on)
    t.k_qsa_pfdev = m.cfg.q4.qsa && m.k.qsa_kstore != nullptr && m.k.qsa_kpool != nullptr;
    t.qsa_pfdev_balance = prof.qsa_pfdev_balance;
    t.qsa_pfdev_fast = prof.qsa_pfdev_fast;
    t.gemmh16_profile = prof.gemmh16;  // v0252-qwen4-r97gemmo: the 16-wave gemmh twins (flag gemmh16)
    // v0252-qwen4-pleg (PLAN V1-169): the parallel PLE gate kernel (flag ple_gatep): the code object has ple_gate_xp (both objects since v0252-qwen4-r97pleg)
    t.k_ple_gatep = m.k.ple_gate_xp != nullptr;
    t.ple_gatep_balance = prof.ple_gatep_balance;
    t.ple_gatep_fast = prof.ple_gatep_fast;
    // v0252-qwen4-r97pleg (PLAN V1-169): ple_gate_xs, ple_gate_x's bits with coalesced loads (flag ple_gates; gfx1201 object)
    t.k_ple_gates = m.k.ple_gate_xs != nullptr;
    t.ple_gates_profile = prof.ple_gates;
    t.w4a4_dense_fast_profile = prof.w4a4_dense_fast;  // v0252-w4a4def: the fast dense MXFP4 W4A4 iu4 default (WHIRL_W4A4 unset)
    // v0252-w4a4vram: its form by memory - the row's copy digit, the copy bytes of this model's trunk matrices (each layer's
    // layerMats; the matrices matmul's product branch converts) and the room the caller measured (LoadOptions)
    t.w4a4_copy_profile = prof.w4a4_dense_fast_copy;
    if (t.w4a4_copy_profile != 0 && t.gfx1151 && !t.moe && t.has_mxfp4)
        for (const Layer& L : m.layers) {
            const MatList lm = m.layerMats(L);  // copies of the layer's Mats: used inside this iteration only
            std::vector<const Mat*> mats;
            for (const Mat& w : lm.slice()) mats.push_back(&w);
            t.w4a4_copy_bytes += m.w4qCopyBytes(mats);
        }
    t.w4a4_copy_room = m.w4a4_copy_room;
    t.moep_comb_fast_skip_profile = prof.moep_comb_fast_skip;  // v0252-8smoe (A): the fast moeskip MoE prefill combine
    t.moep_guw_profile = prof.moep_guw;  // v0252-8smoe (B): the routing-aware wide moep gate + up tile (flag moep_guw)
    t.moep_dhs_profile = prof.moep_dhs;  // v0252-8smoe2 (C): coalesced f16 down epilogue (flag moep_dhs)
    t.moep_dna_profile = prof.moep_dna;  // v0252-8smoe2 (D): COMB 5 atomic down variant (flag moep_dna)
    t.dq4_order_profile = prof.attn_dq4_row_order;  // v0252-8sq4 (F8 order)
    t.dq4_min_keys_profile = prof.dq4_min_keys;     // v0252-8sq4 (F8 split)
    t.moep_fq_profile = prof.moep_fq;    // v0252-8smoe2 (E): fused-dequant moep twins (flag moep_fq)
    t.gemvh_grp_profile = prof.gemvh_group_dense;  // v0252-8sdec: the gfx1151 precise grouped gemvh (numerics flag gemvh_grp)
    // v0252-headq: the head can get its Q4_K copy (the same rule Model::applyHeadq applies, with the item on)
    {
        whirl::ops::HeadqProblem hp;
        hp.on = true;
        hp.head_ty = m.output.ty;
        hp.ncols = m.output.ncols;
        hp.k_requant = m.k.requant_q6k_q4k != nullptr;
        hp.k_gemv_q4k = m.k.gemvq[ti(GgmlType::q4_k)] != nullptr;
        t.k_head_q4k = whirl::ops::chooseHeadSrc(hp) == whirl::ops::HeadSrc::q4k_copy;
    }
    return t;
}

whirl::numerics::Request numericsRequest(const Model& m, const whirl::config::EnvSnapshot& env) {
    namespace nu = whirl::numerics;
    nu::Request r = m.num_req;
    r.load_overrides = true;  // plan() also applies the per-item overrides, WHIRL_Q8DEC and the switch notes
    for (const auto& e : nu::EnvValues::names()) r.env.*e.field = env.get(e.name);
    for (std::size_t i = 0; nu::k_numerics_switches[i] != nullptr; ++i) r.env.switches[i] = env.get(nu::k_numerics_switches[i]);
    return r;
}

void applyLoadFlags(Model& m) {
    const auto env_p = whirl::config::snapshotOf(m);
    whirl::numerics::loaderFlags(numericsRequest(m, *env_p), m.num_plan.flags);
}

namespace {
void loadOrTuneImpl(Model& m, const std::string& model_path, std::string& log);
}  // namespace

// arch025-S0a: the body is loadOrTuneImpl (unchanged; it returns early on a cached tune table); the baseline dumps
// (WHIRL_DUMP_EXEC, --dump-only, whirl/dump.h) run after it, on every path that returns normally
void loadOrTune(Model& m, const std::string& model_path, std::string& log) {
    loadOrTuneImpl(m, model_path, log);
    // v0252-w4a4vram (PLAN V1-144): the copy form taken by the fast dense W4A4 default's memory rule (WHIRL_W4A4 unset,
    // numerics::w4a4CopyPick) converts every trunk matrix now; an allocation that fails frees the copies and falls back to
    // the row's LUT form (one line). An explicit WHIRL_W4A4=1 keeps its first-use conversion.
    {
        namespace nu = whirl::numerics;
        const std::uint32_t s = m.num_plan.flags.w4a4_sim;
        const auto env_p = whirl::config::snapshotOf(m);
        if ((s & nu::w4a4_iu4) != 0 && (s & nu::w4a4_iu4_lut) == 0 && !env_p->w4a4) {
            bool ok = true;
            std::uint64_t bytes = 0;
            for (const Layer& L : m.layers) {
                const MatList lm = m.layerMats(L);  // copies of the layer's Mats (w4qMatOf keys the copy by Mat::ptr)
                std::vector<const Mat*> mats;
                for (const Mat& w : lm.slice()) mats.push_back(&w);
                bytes += m.w4qCopyBytes(mats);
                if (!m.w4qConvertAtLoad(mats)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                log += fmt("  w4a4 iu4 form: %llu bytes of weight copies converted at load\n", static_cast<unsigned long long>(bytes));
            } else {
                const std::uint32_t lut = device::profile(m.arch).w4a4_dense_fast;
                m.num_plan.flags.w4a4_sim = nu::parseW4a4(std::to_string(lut)).value_or(0u);
                log += fmt("  w4a4 iu4 form: the weight copies did not fit at load: LUT form (WHIRL_W4A4=%u: no weight copy) instead\n", lut);
            }
        }
    }
    // v0252-headq: after the tune (it read / tuned the Q6_K head's tables): the fast item headq swaps the decode head for its
    // Q4_K copy (no-op unless the plan has headq on; the draft head is built later from the kept Q6_K head)
    m.applyHeadq(log);
    afterLoadTune(m);
}

// v0251-int (merge of v0251-path PATH-256 P2 and v0251-a3key): tune_cache::resolveKeyed (model/tune_cache.h, v0251-tunetest:
// declared there for the tests) is resolve() with the a3key selection key (tuneSelectionSuffix, "" at the defaults);
// defined below with resolve, which is resolveKeyed(.., "", ..)

namespace {
void loadOrTuneImpl(Model& m, const std::string& model_path, std::string& log) {
    namespace nu = whirl::numerics;
    const bool has_mx = m.type_bytes[ti(GgmlType::mxfp4)] > 0;
    const nu::Request& rq = m.num_req;
    // arch025-N1: every WHIRL_* read below comes from the load's snapshot (LoadOptions::env / Model::load)
    const auto env_p = whirl::config::snapshotOf(m);
    const whirl::config::EnvSnapshot& env = *env_p;
    // arch025-N2b (R-5): numerics::plan decides the mode's items and every execution flag (Plan::flags) from the
    // request, the load's WHIRL_* values and what this GPU / model has (the decisions that were here and in the loader
    // moved there in arch025-N2a, rule by rule). The Model reads them as nf() = num_plan.flags.
    const nu::Target t = numericsTarget(m);
    // PreciseKernels: f16 decode activations need kernels this code object may not have (the mode never falls back)
    const auto refusePrecise = [&m, &rq] {
        const std::string miss = m.precMissing();
        if (!miss.empty())
            throw ModelError("PreciseKernels",
                             std::string(rq.mode == nu::Mode::precise ? "precise mode" : "f16 decode activations (WHIRL_Q8DEC=0)") +
                                 ": this GPU's kernels have no " + miss + ", and the mode never falls back to int8 decode activations. Use " +
                                 (rq.mode == nu::Mode::precise ? "--balance" : "WHIRL_Q8DEC unset") +
                                 " (int8 decode / verify activations, as llama.cpp's q8_1)");
    };
    nu::Plan p;
    try {
        p = nu::plan(numericsRequest(m, env), t);
    } catch (...) {
        // plan() throws only for a relaxacc parameter std::stoul / std::stof rejects (WHIRL_RELAX_K / _ALPHA / _EPS /
        // _DELTA); before arch025-N2b the f16-decode refusal came first, so check it with those values left out
        nu::Request r0 = numericsRequest(m, env);
        r0.env.relax_k = r0.env.relax_alpha = r0.env.relax_eps = r0.env.relax_delta = std::nullopt;
        const nu::Plan p0 = nu::plan(r0, t);
        m.num_plan.flags = p0.flags;
        if (p0.flags.prec_dec) refusePrecise();
        throw;
    }
    const nu::Flags& f = p.flags;
    if (has_mx) {
        if (f.fp8_prefill && m.k.gemm8[0] != nullptr)
            log += fmt("  MXFP4 prefill: fp8 activations (%llu folded blocks rounded)\n", static_cast<unsigned long long>(m.mx_fold_lossy));
        else
            log += "  MXFP4 prefill: f16 activations\n";
        // fragment-tiled fp8 GEMM (bitwise == gemm8), default on; WHIRL_G8T=0 keeps gemm8
        if (f.g8t) log += "  fp8 prefill GEMM: fragment-tiled (gemm8t)\n";
    }
    if (f.gdn_wmma && f.gdn_chunked && m.k.gdn_wprep != nullptr) log += "  DeltaNet prefill: f16 WMMA chunks\n";
    if (f.gdn_strix)
        log += fmt("  DeltaNet prefill: f16 WMMA chunks (strix-llama.cpp, runs >= %u rows; WHIRL_GDN_STRIX=0 turns it off)\n", f.gdn_strix_min);
    // (the flags first: a refused load leaves them as before arch025-N2b, the plan's notes unset)
    m.num_plan.flags = f;
    if (f.prec_dec) refusePrecise();
    m.num_plan = p;
    // feat026-moep (was loader.cpp at the load): a WHIRL_MOEP_GU / _DN value that names no variant is off, with a note
    // (v0251-a7port: "0" and "" are the documented off values, no note)
    if (env.moep_gu && f.moep_gu == 0 && !env.moep_gu->empty() && *env.moep_gu != "0")
        std::fprintf(stderr, "whirl: WHIRL_MOEP_GU=%s: unknown variant (off)\n", env.moep_gu->c_str());
    if (env.moep_dn && f.moep_dn == 0 && !env.moep_dn->empty() && *env.moep_dn != "0")
        std::fprintf(stderr, "whirl: WHIRL_MOEP_DN=%s: unknown variant (off)\n", env.moep_dn->c_str());
    if (env.moep_guw && f.moep_guw == 0 && !env.moep_guw->empty() && *env.moep_guw != "0")  // v0252-8smoe
        std::fprintf(stderr, "whirl: WHIRL_MOEP_GUW=%s: unknown variant (off)\n", env.moep_guw->c_str());
    if (env.moep_dna && f.moep_dna == 0 && !env.moep_dna->empty() && *env.moep_dna != "0")  // v0252-8smoe2 (D)
        std::fprintf(stderr, "whirl: WHIRL_MOEP_DNA=%s: unknown variant (off)\n", env.moep_dna->c_str());
    log += "  " + nu::logLine(p) + "\n";
    // bug-fastonly: WHIRL_RELAX / WHIRL_KV=q4 refused by precise / balance (fast-only items; the plan is untouched)
    for (const std::string& ign : p.ignored) log += "  " + ign + "\n";
    // v0252-w4a4p (PLAN V1-144 round 1): one load-log line where WHIRL_W4A4=1 is taken (fast, gfx1151, dense MXFP4)
    // round 2: WHIRL_W4A4=2 / 3 (the LUT form; 3 also reuses the packed activations per matmul group) have their own lines
    // v0252-w4a4vram: the copy form taken by the default's memory rule (WHIRL_W4A4 unset) converts at load (loadOrTune)
    const bool w4a4_default_copy = (f.w4a4_sim & nu::w4a4_iu4) != 0 && (f.w4a4_sim & nu::w4a4_iu4_lut) == 0 && !env.w4a4;
    if (w4a4_default_copy)
        log += "  w4a4 iu4: WHIRL_W4A4=1 runs the product W4A4 iu4 prefill GEMM (reference arm WHIRL_W4A4_SIM=wga; weights converted once per matrix at load)\n";
    else if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && (f.w4a4_sim & nu::w4a4_iu4_lut) == 0)
        log += "  w4a4 iu4: WHIRL_W4A4=1 runs the product W4A4 iu4 prefill GEMM (reference arm WHIRL_W4A4_SIM=wga; weights converted once per matrix at its first use)\n";
    else if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && (f.w4a4_sim & nu::w4a4_iu4_xreuse) == 0)
        log += "  w4a4 iu4: WHIRL_W4A4=2 runs the product W4A4 iu4 prefill GEMM, LUT form (reference arm WHIRL_W4A4_SIM=wga; MXFP4 weights read in the loop, no weight copy)\n";
    else if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && (f.w4a4_sim & nu::w4a4_iu4_occ8) != 0)
        log += "  w4a4 iu4: WHIRL_W4A4=5 runs the product W4A4 iu4 prefill GEMM, LUT form + activation reuse per matmul group, 192-VGPR kernel (reference arm WHIRL_W4A4_SIM=wga; no weight copy)\n";
    else if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && (f.w4a4_sim & nu::w4a4_iu4_rpipe) != 0)  // v0252-w4a4lut
        log += "  w4a4 iu4: WHIRL_W4A4=6 runs the product W4A4 iu4 prefill GEMM, LUT form + activation reuse per matmul group, "
               "remap in the compute phase (reference arm WHIRL_W4A4_SIM=wga; no weight copy)\n";
    else if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && (f.w4a4_sim & nu::w4a4_iu4_wide) != 0)
        log += "  w4a4 iu4: WHIRL_W4A4=4 runs the product W4A4 iu4 prefill GEMM, LUT form + activation reuse per matmul group, 256-token tile (reference arm WHIRL_W4A4_SIM=wga; no weight copy)\n";
    else if ((f.w4a4_sim & nu::w4a4_iu4) != 0)
        log += "  w4a4 iu4: WHIRL_W4A4=3 runs the product W4A4 iu4 prefill GEMM, LUT form + activation reuse per matmul group (reference arm WHIRL_W4A4_SIM=wga; no weight copy)\n";
    // v0252-w4a4def: the line above is printed in the default case too (the screen specs match it); this one says the device
    // default took it (WHIRL_W4A4 not set)
    if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && !env.w4a4)
        log += "  w4a4 iu4 default: WHIRL_W4A4 not set, fast-mode default of this GPU for dense MXFP4 models (device::Profile::w4a4_dense_fast; WHIRL_W4A4=0 turns it off)\n";
    // v0252-w4a4vram: which form the default took and why (needed / free / margin), wherever the row has a copy digit
    if ((f.w4a4_sim & nu::w4a4_iu4) != 0 && !env.w4a4 && t.w4a4_copy_profile != 0)
        log += "  " + nu::w4a4CopyPickLine(nu::w4a4CopyPick(t.w4a4_copy_bytes, t.w4a4_copy_room), t.w4a4_copy_profile, t.w4a4_dense_fast_profile) + "\n";
    if (!m.load_note.empty()) log += "  " + m.load_note;

    // PATH-256 (v0.2.5.1 PLAN V1-22, pathlen256.DISCOVERY.md v3.1 2b-1): the tune5 file (at most 61 characters, keyed by
    // the model's name on disk and its size), then a copy-only import of the v0.2.5 tables in their read order
    // (model/tune_cache.h). Which table is read never changes an output: tune only picks kernels.
    std::string cache_path, cache_name;
    std::uint64_t cache_size = 0;
    // only an older table: keep its buckets 0 / 1 (512 / 4096), tune the small-batch ones
    bool have_old = false;
    const std::string base = platform::paths::localAppData().value_or(std::string());  // arch025 PL1 (PATH-256 2c #3: nullopt when too long)
    if (!base.empty()) {
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(widen(model_path), ec);
        if (!ec) {
            // the R9700 (gfx1201) keeps the plain file name; other code objects get their own.
            // gfx1151 table revision 2: the small-batch WMMA GEMMs (gemms) became candidates; revision 3
            // (v0251-a3key): the fused-dequant gemmfq joined the dequant family. Tables written before are
            // tuned again (and kept: user files); tests/model testTuneCacheKey fails when the candidate set
            // changes without a new revision. WHIRL_FDQ8S / _MIN set: a table of its own (tuneSelectionSuffix):
            // in the v0.2.5 stems read for the import (= tuneCacheStem of the name on disk) and in the tune5 key
            // (tune_cache::resolveKeyed: hashed into h16, so the tune5 name keeps path_budget::kTune5NameMax).
            const std::string sfx = device::profile(m.arch).tune_cache_suffix;
            bool has_fq = false;
            for (const auto fn : m.k.gemmfq) has_fq = has_fq || fn != nullptr;
            // (v0252-qwen4-fastdmx round 2: the dense MXFP4 copies are read by the GEMV range only, never by a tuned prefill
            // GEMM, so WHIRL_FASTDMX=1 / =0 loads share one table)
            const std::string sel = tuneSelectionSuffix(m.fdq, m.fdq_min, has_fq);
            std::filesystem::create_directories(widen(platform::paths::whirlDir(base)), ec);
            const tune_cache::Plan plan = tune_cache::resolveKeyed(
                base, model_path, fsz, sfx, sel, n_tune,
                [&m](const std::string& text, std::size_t nb) { return m.readTune(text, nb); }, tune_cache::realIo());
            for (const std::string& note : plan.notes) log += "  " + note + "\n";
            if (plan.found == tune_cache::Found::full) {
                log += "  prefill GEMM tune: cached (" + plan.read_path + ")\n";
                return;
            }
            have_old = plan.found == tune_cache::Found::old_buckets01;
            cache_path = plan.write_path;
            cache_name = plan.name;
            cache_size = plan.size;
        }
    }
    // one-time notice (stderr): the tuning pause would otherwise look like a hang
    // (measured: R9700 ~100 s for a 27B Q4_K_M model, a few s for MXFP4; Radeon 8060S
    // ~460 s for the 27B Q4_K_M)
    std::fprintf(stderr,
                 "First run with this model on this GPU: tuning the prefill kernels. This takes up to about\n"
                 "%s and happens only once%s%s.\n",
                 device::profile(m.arch).tune_time_hint,
                 cache_path.empty() ? "" : "; the result is cached in ", cache_path.c_str());
    std::fflush(stderr);
    const double t0 = nowMs();
    hip::sync();
    hip::memset(m.scratch().h, 0, 4ull * m.max_batch * m.cfg.n_embd);
    hip::memset(m.scratch().ffn_g, 0, 4ull * m.max_batch * m.scratch().ff_scratch);
    if (!have_old) {
        m.autotuneGemm(0, 3, nullptr);
        m.autotuneGemm(1, 3, nullptr);
    }
    for (std::size_t b = 2; b < n_tune; ++b) m.autotuneGemm(b, 3, nullptr);
    hip::sync();
    log += fmt("  prefill GEMM autotune: %.1f s\n", (nowMs() - t0) / 1000.0);
    if (!cache_path.empty()) {
        try {
            writeFile(cache_path, tune_cache::fileText(cache_name, cache_size, m.writeTune()));
        } catch (...) {
        }
    }
}
}  // namespace

// PATH-256 P2 (v0.2.5.1 PLAN V1-22): the tune5 cache and the copy-only import of older tables (model/tune_cache.h,
// pathlen256.DISCOVERY.md v3.1 2b-1; REVIEW-pathlen256-discovery-v3 F-1 / C-b)
namespace tune_cache {
namespace {
std::string typedName(const std::string& path) { return narrow(std::filesystem::path(widen(path)).filename().wstring()); }
}  // namespace

Io realIo() {
    Io io;
    io.read = [](const std::string& path) -> std::optional<std::string> {
        std::string text;
        if (tryRead(path, text)) return text;
        return std::nullopt;
    };
    // FindFirstFileW (platform::fs::forEachMatch) of the path: cFileName is the name the file system stores (any case,
    // the 8.3 name). A pattern is not a file name (the \\?\ prefix itself holds a '?'); a failure (a folder without list
    // permission) is nullopt and resolve() uses the typed name, as v0.2.5
    io.disk_name = [](const std::string& model_path) -> std::optional<std::string> {
        const std::wstring w = widen(model_path);
        if (platform::path_budget::stripLongPrefix(w).find_first_of(L"*?") != std::wstring::npos) return std::nullopt;
        std::optional<std::string> name;
        platform::fs::forEachMatch(platform::fs::longPathForm(w), [&name](const wchar_t* n, std::uint64_t) {
            if (!name) name = narrow(n);
        });
        return name;
    };
    io.copy_no_replace = [](const std::string& from, const std::string& to) {
        return platform::fs::copyNoReplace(widen(from).c_str(), widen(to).c_str());
    };
    io.append = [](const std::string& path, const std::string& line) {
        std::FILE* f = platform::fs::openStdio(widen(path).c_str(), L"ab");
        if (f == nullptr) return false;
        const bool wrote = std::fwrite(line.data(), 1, line.size(), f) == line.size();
        return std::fclose(f) == 0 && wrote;
    };
    io.stamp = [](const std::string& path) -> std::optional<Stamp> {
        const std::wstring w = platform::fs::longPathForm(widen(path));
        platform::fs::Attributes a;
        if (!platform::fs::attributes(w.c_str(), &a)) return std::nullopt;
        Stamp s;
        s.name = typedName(path);
        s.size = a.size;
        s.last_write = a.last_write;
        platform::fs::forEachMatch(w, [&s](const wchar_t* n, std::uint64_t) { s.name = narrow(n); });
        return s;
    };
    return io;
}

Plan resolve(const std::string& base, const std::string& model_path, std::uint64_t size, const std::string& suffix,
             std::size_t n_tune, const Accept& accept, const Io& io) {
    return resolveKeyed(base, model_path, size, suffix, std::string(), n_tune, accept, io);
}

// v0251-int: the tune5 name of a load with a selection override (tuneSelectionSuffix != ""): tune5Name's text with h16 =
// fnv1a64(name, NUL, size, NUL, selection), so the name keeps its length (kTune5NameMax: "-gfx1151r3" already fills
// kTuneSuffixMax, "-fdq2-1025" does not fit as a visible suffix). selection "" = tune5Name unchanged (v0251-path).
std::string tune5KeyedName(const std::string& name, std::uint64_t size, const std::string& suffix, const std::string& selection) {
    namespace pp = platform::paths;
    std::string n5 = pp::tune5Name(name, size, suffix);
    if (selection.empty()) return n5;
    std::string key = name;
    key.push_back('\0');
    key += std::to_string(size);
    key.push_back('\0');
    key += selection;
    char h16[17];
    std::snprintf(h16, sizeof h16, "%016llx", static_cast<unsigned long long>(pp::fnv1a64(key)));
    n5.replace(n5.size() - 4 - suffix.size() - 16, 16, h16);
    return n5;
}

Plan resolveKeyed(const std::string& base, const std::string& model_path, std::uint64_t size, const std::string& suffix,
                  const std::string& selection, std::size_t n_tune, const Accept& accept, const Io& io) {
    namespace pp = platform::paths;
    namespace pb = platform::path_budget;
    Plan p;
    if (base.empty()) return p;
    const std::optional<std::string> disk = io.disk_name(model_path);
    p.name = disk ? *disk : typedName(model_path);
    p.size = size;
    const std::string n5 = tune5KeyedName(p.name, size, suffix, selection);
    p.write_path = pp::tune5Path(base, n5);
    if (const std::optional<std::string> text = io.read(p.write_path); text && accept(*text, n_tune)) {
        p.found = Found::full;
        p.read_path = p.write_path;
        return p;
    }
    // F-1: once a model's tune5 name is in the ledger, no old table of the model is read again (deleting tune5 tunes again)
    const std::string ledger = pp::tune5LedgerPath(base);
    if (const std::optional<std::string> led = io.read(ledger)) {
        for (std::size_t pos = 0; pos < led->size();) {
            std::size_t e = led->find('\n', pos);
            if (e == std::string::npos) e = led->size();
            const std::string_view line(led->data() + pos, e - pos);
            if (line.size() > n5.size() && line.substr(0, n5.size()) == n5 && line[n5.size()] == '\t') return p;
            pos = e + 1;
        }
    }
    // the v0.2.5 names (built with the same name) in the v0.2.5 order; one longer than kPathMax is skipped (2c #7).
    // With a selection: the stem tuneCacheStem gives (v0251-a3key: the research prototype's tables, same format)
    const std::string stem = p.name + "-" + std::to_string(size) + suffix + selection + ".txt";
    const auto fits = [](const std::string& path) { return pb::utf16Units(path) <= pb::kPathMax; };
    const auto record = [&](const std::string& old) {
        std::string line = n5 + "\t";
        if (const std::optional<Stamp> st = io.stamp(old))
            line += st->name + "\t" + std::to_string(st->size) + "\t" + std::to_string(st->last_write);
        else
            line += typedName(old) + "\t-\t-";
        if (!io.append(ledger, line + "\n"))
            p.notes.push_back("WARN prefill GEMM tune: cannot add a line to " + ledger +
                              " (deleting the tune5 file would import the same old table again)");
    };
    for (const std::string& old : pp::tuneReadPaths4(base, stem)) {
        if (!fits(old)) continue;
        const std::optional<std::string> text = io.read(old);
        if (!text || !accept(*text, n_tune)) continue;
        io.copy_no_replace(old, p.write_path);  // never over an existing tune5; a failure only means this run used the old file
        record(old);
        p.found = Found::full;
        p.read_path = old;
        return p;
    }
    for (const std::string& old : pp::tuneReadPathsOld(base, stem)) {
        if (!fits(old)) continue;
        const std::optional<std::string> text = io.read(old);
        if (!text || !accept(*text, 2)) continue;
        record(old);
        p.found = Found::old_buckets01;
        p.read_path = old;
        return p;
    }
    return p;
}

std::string fileText(const std::string& name, std::uint64_t size, const std::string& table) {
    return "# model " + name + " " + std::to_string(size) + "\n" + table;
}
}  // namespace tune_cache

}  // namespace whirl::qwen35
