// whirl-kernel-test --bench FAMILY[,FAMILY] [--jsonl F] [--ab HSACO]: per-kernel timing on real production shapes
// (measure-tools P2; progress\measure-tools.DESIGN.md A1 and (d), progress\mt-p2.PRIOR_ART.md).
// SPDX-License-Identifier: Apache-2.0
//
// Every cell: output check first (vs the C++ CPU reference, the family's existing tolerance; a failed check writes no
// timing row and is a normal FAIL), then kt::Bench (blocked hipEvent timing, warm-up, stop rule, rotation of input
// copies past the last-level cache, anchor drift / cooldown, burst idle) and one JSONL row (tests\bench\bench_out.h ->
// `db_record.py jsonl`). With --ab HSACO the same kernel name from the candidate code object is checked (bitwise vs A,
// else vs the CPU) and timed against A in ABBA order; rows for A, B and the paired ratio B / A are written.
// Families (kernels):
//   gemv  gemvq_<T> (int8 activations, n = 1)                 Swift dense weights  bytes = weight bytes
//   gemvh gemvh_<T> (precise f16 activations, n = 1 / 4)      Swift dense weights  bytes = weight bytes
//   gemm  gemmhq_<T>, gemm_c0_<T> (f16 activations, n = 2048) Swift dense weights  flops = 2 n rows cols
//   attn  attn_wsplit1 + attn_combine (f16 KV, 24 / 4 heads, hd 256, one decode query at L = 2k / 32k / 128k)
//   moe   moe_gu_mxfp4[w], moe_down_mxfp4[w] (Ornith MXFP4 experts, n = 1, K routed experts per launch)
//   gdn   gdn_step_norm (one decode row, 48 v heads x 128 x 128 state)
//   fdq   in-object A/B: dequant_f16_mxfp4 + gemm_c<i>_f16 (the shipped MXFP4 dequant choice) vs gemmfq_<v>_mxfp4 (gfx1151),
//         B bitwise == A on the full output first, then ABBA pairs; rows --fdq-n, slots --fdq-v (v0251-a3port)
//   fdq8  in-object A/B: dequant_f16_q8_0 + gemm_c2_f16 vs gemmfq8_<c2g8x|c2|t2>_q8_0 (gfx1151) at the Qwen4 dense Q8_0
//         prefill shapes, B bitwise == A first, then ABBA pairs + geometric mean; rows --fdq-n, kernels --fdq-v (v0252-qwen4-8sdfq8)
//   ws4r  in-object A/B: attn_wsplit1 / attn_wsplit2 (_q8) vs attn_ws4r1 / 2 [b] (_q8) (gfx1201 decode / verify
//         attention, Swift 24 / 4 heads, L 2k..128k, 1 / 2 / 4 rows; v0252-ws4r97)
//   silu  in-object A/B (v0252-silu, gfx1201): silu_mul_x8h vs silu_mul_x8w / silu_mul_x8w4 on the real Ornith f16 g / u of
//         kt::siluRealGu (rt_code2k / 8k / 32k last full forward, layer 20), B bitwise == A first, then ABBA pairs
//   lsplit in-object A/B of the decode / verify attention split count: attn_ws4r* + attn_combine over today's 64 splits vs the
//         machine-fill grid (v0252-l2split; Swift q8 / f16, Ornith f16; L x rows x blocks; tolerance check, not bitwise)
//   ggemv gemvq_nt<N>r2_mxfp4 vs gemvk_nt<N>v1..10_mxfp4 (gfx1151 verify GEMV, N = every gemvk width 2..8 of
//         kt::ggemvBenchNts(), --bench-nt a subset; feat026-ggemv, v0251-a6bench)
//   argmax in-object A/B (gfx1201): argmax_rows_to / argmax_rank_rows_to vs the multi-block twins *_mb, 248320 logits x
//         1 / 2 / 3 / 4 / 8 verify rows, hot and cold input; B bitwise == A first and after the timing (v0252-f1arg)
//   moepc in-object A/B (gfx1151, v0252-8sdet): COMB 6 (moe_fix_zero + gemm_moep[fq]di_<v>) vs COMB 5 (moe_combine4 K 0 +
//         gemm_moepda_<v>) and vs COMB 1 (gemm_moepdn_<v> + moe_combine4), Ornith layer 0 down experts, n 2048 / 4096;
//         B within the fixed-point bound of A and B run 2 bitwise == run 1 first, then ABBA pairs
//   dq4s  in-object A/B of the q4-KV decode / verify attention split count (v0252-8sq5, gfx1151 fast): attn_dq4o +
//         attn_combine at split S vs at S_ship = ops::dq4Splits (today's grid); Ornith 16 / 2, Swift 24 / 4, keys 8k..128k,
//         rows 1 / 2 / 3 / MTP draft row; tolerance check, then ABBA pairs and a geometric mean with a 95 % interval
//   ws4s  in-object A/B of the gfx1151 balance / precise decode / verify attention split count (v0252-8sws): attn_ws4 /
//         attn_ws4g<CG>[_q8] + attn_combine at 64 (today, ws4::kNs) vs the bench-only entries <name>_ns<S> (S 8 16 32 128);
//         q8h and f16 KV, Ornith / Swift, keys 8k..128k, rows 1 / 2 / 3 / MTP draft row; tolerance check, ABBA, geometric mean
//   w4a4p W4A4 SPEED PROBE (v0252-w4a4, gfx1151, bench-only entries w4a4p_*): register-rate A/B (f16 vs iu8 / iu4 +- fold),
//         gemmfq_t2_mxfp4 vs the iu4 GEMMs per Swift dense shape (B checked vs its own CPU reference), the int4 activation
//         producer, and the projected prefill gain (benchW4a4p, kt_w4a4p.h)
//   hcn   in-object A/B (v0252-qwen4-8hcn, gfx1151): the Qwen4 prefill HC combine + norm hc_comb_norm_v4xh (grid (n, hc)) vs
//         hc_comb_norm_v4xt (grid (n), one block per token, x read once); E 2048, hc 4, n 2048 / 8192; A vs the host formulas, B bitwise == A
//   plegs in-object A/B (v0252-qwen4-r97pleg, gfx1201): ple_gate_x vs ple_gate_xs (the same serial sums, coalesced loads):
//         B bitwise == A on the full output; E 2048, hc 4, n 1027 / 1024 / 2048 / 3072 / 4096 / 8192
//   pleg  in-object A/B (v0252-qwen4-pleg, gfx1151): the Qwen4 prefill PLE gate ple_gate_x (one serial thread per (row,
//         stream)) vs ple_gate_xp (one 256-thread block per (row, stream), tree sums); E 2048, hc 4, n 2048 / 4096 / 8192
//         rows; A bitwise == the host pler_gate_x_one (sampled rows), B within the summation-order tolerance of A
//   headq in-object A/B of the decode / verify output head (v0252-headq, fast WHIRL_HEADQ): the Q6_K head vs its Q4_K copy
//         (requant_q6k_q4k) at 4 / 5 / 6 rows, each through the entry ops::chooseGemvTile gives it; each side vs its own CPU
//         reference, then ABBA pairs and a geometric mean with a 95 % interval
// Weights: --mx (Swift-1.5 27B MXFP4-A) for gemv / gemvh / gemm / anchor, --moemx (Ornith-1.5-35B-A3B MXFP4) for moe;
// without a model the cells use synthetic MXFP4 blocks of the same shapes (cell names start with "synthetic.").

#include "../../kernels/shared/hc_rows.h"  // v0252-qwen4-8hcn: family hcn host reference (hcr_comb_w / hcr_comb)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>

#include "../../kernels/moep_map.h"  // v0252-8sdet: moep::fxLimit / kFxShift (family moepc)
#include "argmax_key.h"  // AM_WS_BYTES (family argmax, v0252-f1arg)
#include "cpu_ref.h"
#include "kt_bench.h"
#include "kt_dq4s.h"  // v0252-8sq5: family dq4s cell table, geometric-mean judge line
#include "kt_ws4s.h"  // v0252-8sws: family ws4s cell table (attn_ws4 / attn_ws4g split count)
#include "../../kernels/shared/ple_rows.h"  // v0252-qwen4-pleg: family pleg host reference (pler_gate_x_one)
#include "kt_w4a4p.h"  // v0252-w4a4: family w4a4p (W4A4 speed probe: int4 packing, references, shapes, projection)
#include "kt_ggemv_widths.h"
#include "whirl/device_profile.h"  // v0252-headq: the card's gemv_r row (family headq)
#include "whirl/ops/matmul.h"      // v0252-headq: ops::chooseGemvTile picks both heads' entries

#include <chrono>
#include <map>
#include <random>

namespace kt {

namespace {

namespace wb = whirl::bench;

// shapes used inside launch lambdas (namespace scope: hip::launch takes its arguments by reference)
namespace at {  // Swift full attention
constexpr int heads = 24, nkv = 4, hd = 256, qstride = 2 * hd, row = nkv * hd;
constexpr float scale = 1.0f / 16.0f;
}  // namespace at
namespace gd {  // Swift Gated DeltaNet
constexpr int nk = 16, nv = 48, dk = 128, dv = 128, ch = 2 * nk * dk + nv * dv, dinner = nv * dv;
const float scale = 1.0f / std::sqrt(128.0f);
constexpr float eps = 1e-6f;
}  // namespace gd
namespace amb {  // verify argmax (family argmax): vocabulary of both product models, stats stride, control words
constexpr int n = 248320, stride = 32, words = 128;
}  // namespace amb

// ---------------------------------------------------------------- shared environment
struct Env {
    Ctx& c;
    const BenchOpts& o;
    Bench bench;
    wb::JsonlWriter out;
    hip::Module xmod;  // --ab candidate
    std::vector<char> ximage;
    bool have_b = false;
    std::uint64_t target = 0;
    std::string settings0;
    int rows_written = 0, rows_lost = 0;
    bool anchor_off_noted = false;

    Env(Ctx& cc, const BenchOpts& oo) : c(cc), o(oo), bench(oo.cfg) {}

    std::string settings(std::uint64_t rot_bytes, int copies) const {
        return settings0 + ";rot_bytes=" + std::to_string(rot_bytes) + ";rot_copies=" + std::to_string(copies);
    }
    CellInfo info(const std::string& fam, const std::string& kernel, const std::string& cell, const std::string& shape) const {
        CellInfo ci;
        ci.family = fam;
        ci.kernel = kernel;
        ci.cell = cell;
        ci.shape = shape;
        ci.code_hash = o.code_hash;
        ci.gpu_arch = o.gpu_arch;
        ci.gpu_pci = o.gpu_pci;
        return ci;
    }
    void write(const wb::Row& r) {
        if (out.write(r)) {
            ++rows_written;
        } else {
            ++rows_lost;
            Result res;
            res.family = c.rep.family;
            res.name = "jsonl write failed: " + r.metric + " " + r.cell;
            res.pass = false;
            c.rep.add(res);
        }
    }
};

// Times a block of calls between two hipEvents on the test stream through kt::eventBlock (fresh event pair per block,
// both on c.s, sync, host-wall sanity check, one retry; whirl::hip throws on any HIP error). The first version reused
// one event pair for every block and accepted short blocks: the R9700 smoke (2026-10-25 14:15) read zero / negative
// intervals for most cells (scratch\mt_p2\smoke_dense_r9700_20261025-1415.log).
std::shared_ptr<TimerStats> g_timer = std::make_shared<TimerStats>();

EventApi hipEvents() {
    EventApi a;
    a.create = [] { return static_cast<void*>(hip::eventCreate(true)); };
    a.destroy = [](void* e) { hip::eventDestroy(static_cast<hip::Event>(e)); };
    a.record = [](void* e, void* s) { hip::eventRecord(static_cast<hip::Event>(e), static_cast<hip::Stream>(s)); };
    a.sync = [](void* e) { hip::eventSync(static_cast<hip::Event>(e)); };
    a.stream_sync = [](void* s) { hip::streamSync(static_cast<hip::Stream>(s)); };
    a.elapsed_ms = [](void* e0, void* e1) { return static_cast<double>(hip::eventElapsedMs(static_cast<hip::Event>(e0), static_cast<hip::Event>(e1))); };
    return a;
}

BlockFn hipBlock(Ctx& c, std::function<void(std::uint64_t rot)> call) {
    void* const s = static_cast<void*>(c.s);
    return eventBlock(hipEvents(), s,
                      [s, call = std::move(call)](std::uint64_t rot, void* stream) {
                          if (stream != s) throw std::runtime_error("bench: timer stream != launch stream");
                          call(rot);  // every cell launches on c.s
                      },
                      nullptr, g_timer);
}

std::string shapeStr(int nrows, int ncols) { return std::to_string(nrows) + "x" + std::to_string(ncols); }

void printCell(const CellInfo& ci, const CellStats& cs, const char* side = "") {
    const double med = cs.st.median;
    std::string work;
    char b[96] = "";
    if (cs.ok() && ci.bytes > 0) {
        const double g = ci.bytes / med / 1e3, roof = roofFor(ci.gpu_arch).bw;
        std::snprintf(b, sizeof(b), " %8.1f GB/s %5.1f%% of %.0f", g, roof > 0 ? 100.0 * g * 1e9 / roof : 0.0, roof / 1e9);
    } else if (cs.ok() && ci.flops > 0) {
        const double t = ci.flops / med / 1e6, roof = roofFor(ci.gpu_arch).f16_prac;
        std::snprintf(b, sizeof(b), " %7.2f TF/s %5.1f%% of %.0f", t, roof > 0 ? 100.0 * t * 1e12 / roof : 0.0, roof / 1e12);
    }
    std::printf("   %-5s %-22s %-34s %s%10.2f us  p10 %.2f p90 %.2f  n %3lld blk %4d %-8s%s%s\n", ci.family.c_str(), ci.kernel.c_str(),
                ci.cell.c_str(), side, med, cs.st.p10, cs.st.p90, static_cast<long long>(cs.st.n), cs.block, cs.stop_reason.c_str(), b,
                cs.cooldowns ? (" cooldowns " + std::to_string(cs.cooldowns)).c_str() : "");
    if (!cs.error.empty()) std::printf("         error: %s; last invalid reading: %s\n", cs.error.c_str(), g_timer->last_invalid.c_str());
    if (cs.invalid) std::printf("         %d invalid timer reading(s) dropped\n", cs.invalid);
    std::fflush(stdout);
}

// One cell: check A (and B), time, write rows. call(f, rot) issues one call of the cell with main kernel f; run(f) does
// one clean call and returns the output; verify(out) compares it with the CPU reference.
struct Cell {
    CellInfo ci;
    std::string kernel;  // name looked up in the candidate code object for --ab
    hip::Function fa;
    std::function<void(hip::Function, std::uint64_t)> call;
    std::function<std::vector<float>(hip::Function)> run;
    std::function<Result(const std::vector<float>&)> verify;
    // in-object A/B (family fdq, v0251-a3port): B is ANOTHER call path of the same code object (not an --ab candidate).
    // bitwise_b runs A and B once each on the full output and returns {values compared, mismatches}; B is timed against
    // A (Bench::runAB, ABBA pairs) only when it gives A's bits.
    std::string kernel_b;
    std::function<void(std::uint64_t)> call_b;
    std::function<std::pair<std::size_t, std::size_t>()> bitwise_b;
    // v0252-l2split: what bitwise_b's "mismatch" means, for the report lines (family lsplit: a tolerance, not bits)
    std::string b_rule = "bitwise ==";
    // v0252-8sq5 (family dq4s): also the judge line "B/A geometric mean g, 95% interval [lo, hi] ..." of the paired ratios
    // (kt_dq4s.h geoCi) and its JSONL keys ratio_gmean / ratio_ci95_lo / ratio_ci95_hi on the ab_ratio row
    bool geo = false;
    std::vector<std::pair<std::string, std::string>> ab_extra;  // more JSONL keys on the ab_ratio row (value: JSON text)
    AbStats* ab_out = nullptr;  // v0252-w4a4 (family w4a4p): the in-object A/B's stats, for the family's projection line
    CellStats* cs_out = nullptr;  // v0252-w4a4: a single cell's stats (runCell without B)
    std::function<void()> pre_time;  // v0252-w4a4: called right before the timing starts (the sustained-state heater)
};

// family fdq: A = k.fa through k.call, B = k.call_b of the same object; rows A / B (variant=A / B) and the paired ratio
// B / A (metric kern.<family>.<kernel_b>.ab_ratio, extra a_kernel, in_object)
void runCellInObject(Env& e, Cell& k) {
    Ctx& c = e.c;
    if (e.have_b) std::printf("   %s: in-object A/B, --ab ignored for this cell\n", k.ci.cell.c_str());
    const auto [nb, mb] = k.bitwise_b();
    Result rb;
    rb.kind = Kind::invariant;
    rb.n = nb;
    rb.mismatches = mb;
    rb.pass = nb > 0 && mb == 0;
    rb.name = "bench " + k.kernel_b + " " + k.ci.cell + ": " + k.b_rule + " " + k.kernel + " (full output)";
    c.rep.add(rb);
    if (!rb.pass) {
        std::printf("   %s %s: B is not %s A (%zu of %zu values differ), no timing row\n", k.kernel_b.c_str(), k.ci.cell.c_str(), k.b_rule.c_str(), mb, nb);
        return;
    }
    e.bench.beforeCell();
    if (k.pre_time) k.pre_time();
    k.ci.started = wb::iso_now();
    const BlockFn ba = hipBlock(c, [&k, f = k.fa](std::uint64_t r) { k.call(f, r); });
    const BlockFn bb = hipBlock(c, [&k](std::uint64_t r) { k.call_b(r); });
    const AbStats ab = e.bench.runAB(ba, bb);
    if (k.ab_out) *k.ab_out = ab;
    if (e.bench.anchorSwitchedOff()) std::printf("   anchor: %s\n", e.bench.anchorError().c_str());
    CellInfo ca = k.ci, cb = k.ci;
    ca.variant = "A";
    cb.kernel = k.kernel_b;
    cb.variant = "B";
    printCell(ca, ab.a, "A ");
    printCell(cb, ab.b, "B ");
    std::printf("         B/A %.4f (p10 %.4f p90 %.4f, %d pairs ABBA in one object, order AB %.4f BA %.4f, %s) B %s A\n", ab.ratio.st.median,
                ab.ratio.st.p10, ab.ratio.st.p90, ab.pairs, ab.order_ab, ab.order_ba, ab.ratio.stop_reason.c_str(), k.b_rule.c_str());
    dq4s::GeoCi gci;
    if (k.geo) {
        gci = dq4s::geoCi(ab.ratio.samples);
        std::printf("         %s %s\n", k.ci.cell.c_str(), dq4s::geoLine(gci).c_str());
    }
    if (!ab.ratio.ok()) {
        Result r;
        r.name = "bench in-object A/B timing " + k.kernel_b + " " + k.ci.cell + ": " + ab.ratio.error;
        r.pass = false;
        c.rep.add(r);
        return;
    }
    CellStats sa = ab.a, sb = ab.b;
    for (CellStats* s : {&sa, &sb}) {
        s->anchor_ref_us = ab.ratio.anchor_ref_us;
        s->anchor_min_us = ab.ratio.anchor_min_us;
        s->anchor_max_us = ab.ratio.anchor_max_us;
        s->anchor_name = ab.ratio.anchor_name;
        s->cooldowns = ab.ratio.cooldowns;
        s->stop_reason = ab.ratio.stop_reason;
    }
    ca.settings += ";ab=abba_in_object";
    cb.settings += ";ab=abba_in_object";
    e.write(cellRow(ca, sa, e.o.tool_ver));
    wb::Row rbw = cellRow(cb, sb, e.o.tool_ver);
    rbw.extra.push_back({"b_bitwise", "true"});
    e.write(rbw);
    CellInfo cr = k.ci;
    cr.kernel = k.kernel_b;
    wb::Row rr = abRow(cr, ab, e.o.tool_ver, e.o.code_hash);
    rr.extra.push_back({"b_bitwise", "true"});
    rr.extra.push_back({"a_kernel", wb::json_string(k.kernel)});
    rr.extra.push_back({"in_object", "true"});
    if (k.geo) {
        char g[64];
        auto num = [&g](double v) {
            std::snprintf(g, sizeof(g), "%.6g", v);
            return std::string(g);
        };
        rr.extra.push_back({"ratio_gmean", num(gci.g)});
        rr.extra.push_back({"ratio_ci95_lo", num(gci.lo)});
        rr.extra.push_back({"ratio_ci95_hi", num(gci.hi)});
        rr.extra.push_back({"ratio_n", std::to_string(gci.n)});
    }
    for (const auto& x : k.ab_extra) rr.extra.push_back(x);
    e.write(rr);
}

void runCell(Env& e, Cell& k) {
    Ctx& c = e.c;
    const std::vector<float> ya = k.run(k.fa);
    Result ra = k.verify(ya);
    ra.name = "bench " + k.kernel + " " + k.ci.cell + ": " + ra.name;
    const bool ok_a = ra.pass;
    c.rep.add(ra);
    if (!ok_a) {
        std::printf("   %s %s: output check FAILED, no timing row\n", k.kernel.c_str(), k.ci.cell.c_str());
        return;
    }
    if (k.call_b) {
        runCellInObject(e, k);
        return;
    }
    hip::Function fb = e.have_b ? e.xmod.getFunctionOpt(k.kernel.c_str()) : nullptr;
    bool b_bitwise = false;
    if (fb) {
        const std::vector<float> yb = k.run(fb);
        b_bitwise = yb.size() == ya.size() && std::memcmp(yb.data(), ya.data(), ya.size() * 4) == 0;
        Result rb = b_bitwise ? Result{} : k.verify(yb);
        if (b_bitwise) {
            rb.kind = Kind::invariant;
            rb.pass = true;
            rb.n = ya.size();
            rb.name = "bitwise == A";
        }
        rb.name = "bench --ab " + k.kernel + " " + k.ci.cell + ": " + rb.name;
        const bool ok_b = rb.pass;
        c.rep.add(rb);
        if (!ok_b) {
            std::printf("   --ab %s %s: candidate output check FAILED, A timed alone\n", k.kernel.c_str(), k.ci.cell.c_str());
            fb = nullptr;
        }
    } else if (e.have_b) {
        std::printf("   --ab %s: not in the candidate code object, A timed alone\n", k.kernel.c_str());
    }
    e.bench.beforeCell();
    if (k.pre_time) k.pre_time();
    k.ci.started = wb::iso_now();
    const BlockFn ba = hipBlock(c, [&k, f = k.fa](std::uint64_t r) { k.call(f, r); });
    if (!fb) {
        const CellStats cs = e.bench.run(ba);
        if (k.cs_out) *k.cs_out = cs;
        printCell(k.ci, cs);
        if (e.bench.anchorSwitchedOff() && !e.anchor_off_noted) {
            std::printf("   anchor: %s (later cells: no drift control)\n", e.bench.anchorError().c_str());
            e.anchor_off_noted = true;
        }
        if (!cs.ok()) {
            Result r;
            r.name = "bench timing " + k.kernel + " " + k.ci.cell + ": " + cs.error;
            r.pass = false;
            c.rep.add(r);
            return;
        }
        e.write(cellRow(k.ci, cs, e.o.tool_ver));
        return;
    }
    const BlockFn bb = hipBlock(c, [&k, fb](std::uint64_t r) { k.call(fb, r); });
    const AbStats ab = e.bench.runAB(ba, bb);
    if (e.bench.anchorSwitchedOff()) std::printf("   anchor: %s\n", e.bench.anchorError().c_str());
    printCell(k.ci, ab.a, "A ");
    CellInfo cb = k.ci;
    cb.code_hash = e.o.code_hash_b;
    cb.variant = "B";
    printCell(cb, ab.b, "B ");
    std::printf("         B/A %.4f (p10 %.4f p90 %.4f, %d pairs ABBA, order AB %.4f BA %.4f, %s)%s\n", ab.ratio.st.median, ab.ratio.st.p10,
                ab.ratio.st.p90, ab.pairs, ab.order_ab, ab.order_ba, ab.ratio.stop_reason.c_str(), b_bitwise ? " B bitwise == A" : "");
    if (!ab.ratio.ok()) {
        Result r;
        r.name = "bench --ab timing " + k.kernel + " " + k.ci.cell + ": " + ab.ratio.error;
        r.pass = false;
        c.rep.add(r);
        return;
    }
    CellInfo ca = k.ci;
    ca.variant = "A";
    // per-side rows carry the run's anchor / stop reason through the ratio
    CellStats sa = ab.a, sb = ab.b;
    for (CellStats* s : {&sa, &sb}) {
        s->anchor_ref_us = ab.ratio.anchor_ref_us;
        s->anchor_min_us = ab.ratio.anchor_min_us;
        s->anchor_max_us = ab.ratio.anchor_max_us;
        s->anchor_name = ab.ratio.anchor_name;
        s->cooldowns = ab.ratio.cooldowns;
        s->stop_reason = ab.ratio.stop_reason;
    }
    ca.settings += ";ab=abba";
    cb.settings += ";ab=abba";
    e.write(cellRow(ca, sa, e.o.tool_ver));
    wb::Row rb = cellRow(cb, sb, e.o.tool_ver);
    rb.extra.push_back({"b_bitwise", b_bitwise ? "true" : "false"});
    e.write(rb);
    wb::Row rr = abRow(k.ci, ab, e.o.tool_ver, e.o.code_hash_b);
    rr.extra.push_back({"b_bitwise", b_bitwise ? "true" : "false"});
    e.write(rr);
}

// ---------------------------------------------------------------- weights
struct Weights {
    std::string label;  // "swift", "ornith" or "synthetic"
    std::vector<std::pair<std::string, HostMat>> mats;
};

// Dense Swift tensors of one GDN layer (blk.0) and one full-attention layer (blk.3) plus the output head; absent names
// are skipped. No model: synthetic MXFP4 at the two FFN shapes.
Weights denseWeights(Ctx& c, const std::vector<std::string>& names) {
    Weights w;
    const whirl::gguf::File* f = c.open(c.models.mx);
    if (f) {
        w.label = "swift";
        for (const std::string& n : names)
            if (f->tensor(n)) w.mats.push_back({n, loadMat(*f, n)});
        if (!w.mats.empty()) return w;
    }
    w.label = "synthetic";
    w.mats.push_back({"ffn_gate", randomMat(c, QType::mxfp4, 17408, 5120)});
    w.mats.push_back({"ffn_down", randomMat(c, QType::mxfp4, 5120, 17408)});
    return w;
}

std::string shortName(const std::string& t) {
    std::string s = t;
    const std::string suf = ".weight";
    if (s.size() > suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) s.resize(s.size() - suf.size());
    return s;
}

// copies of a host matrix on the device for rotation
struct DevCopies {
    std::vector<Buf> b;
    int n() const { return static_cast<int>(b.size()); }
    DevPtr at(std::uint64_t r) const { return b[static_cast<std::size_t>(r % b.size())].p(); }
};
DevCopies upload(const Env& e, const std::vector<std::uint8_t>& data) {
    DevCopies d;
    const int n = rotationCopies(data.size(), e.target, e.o.rot_cap);
    for (int i = 0; i < n; ++i) d.b.emplace_back(data);
    return d;
}

// ---------------------------------------------------------------- anchor: one GEMV of a real Swift matrix
// The anchor matrix is ROTATED like the cells (copies past the last-level cache): every anchor launch reads cold
// weights whatever the cell before it did. The first version timed one 47 MB copy: its reference was taken cache-hot in
// the R9700's 64 MB Infinity Cache (33 us = 1.4 TB/s) and every check inside a cell read it cold (~135 us), so every
// cell took 2 cooldowns x 60 s and ended noisy (smoke 2, scratch\mt_p2\smoke_dense_r9700_20261025-1427.jsonl).
std::vector<Buf> g_anchor_w;
std::unique_ptr<Buf> g_anchor_xq, g_anchor_xd, g_anchor_y;

void setAnchor(Env& e) {
    Ctx& c = e.c;
    if (e.o.no_anchor) return;
    const whirl::gguf::File* f = c.open(c.models.mx);
    HostMat m;
    std::string name;
    if (f && f->tensor("blk.0.ffn_down.weight")) {
        m = loadMat(*f, "blk.0.ffn_down.weight");
        name = "gemvq:swift.blk.0.ffn_down";
    } else {
        m = randomMat(c, QType::mxfp4, 5120, 17408);
        name = "gemvq:synthetic.ffn_down";
    }
    const hip::Function fq = c.k.gemvq[static_cast<int>(m.type)];
    if (!fq) {
        std::printf("   anchor: no gemvq kernel for %s, running without an anchor\n", wk::typeSuffix(m.type));
        return;
    }
    const int ncopies = rotationCopies(m.data.size(), e.target, e.o.rot_cap);
    g_anchor_w.clear();
    for (int i = 0; i < ncopies; ++i) g_anchor_w.emplace_back(m.data);
    const std::vector<float> x = c.randn(static_cast<std::size_t>(m.ncols));
    Buf dx(x);
    g_anchor_xq = std::make_unique<Buf>(static_cast<std::size_t>(m.ncols));
    g_anchor_xd = std::make_unique<Buf>(static_cast<std::size_t>(m.ncols) / 32 * 4);
    g_anchor_y = std::make_unique<Buf>(static_cast<std::size_t>(m.nrows) * 4);
    hip::launch(c.k.quantize_q8, {cdiv(m.ncols, 256), 1, 1}, {256, 1, 1}, 0, c.s, dx.p(), g_anchor_xq->p(), g_anchor_xd->p(), m.ncols);
    c.sync();
    const int nrows = m.nrows, ncols = m.ncols;
    const std::uint64_t rb = m.row_bytes;
    e.bench.setAnchor(hipBlock(c,
                               [&c, fq, nrows, ncols, rb](std::uint64_t r) {
                                   const DevPtr wp = g_anchor_w[static_cast<std::size_t>(r % g_anchor_w.size())].p();
                                   const wk::GvArgs g = wk::gvSingle(wp, g_anchor_y->p(), rb, nrows);
                                   hip::launch(fq, {cdiv(nrows, 8), 1, 1}, {256, 1, 1}, 0, c.s, g, g_anchor_xq->p(), g_anchor_xd->p(), ncols, 0,
                                               DevPtr{0});
                               }),
                      name);
    if (e.bench.hasAnchor())
        std::printf("   anchor %s: %.2f us per launch (reference, %d rotated copies)\n", name.c_str(), e.bench.anchorRefUs(), ncopies);
    else
        std::printf("   anchor %s failed: %s (running without an anchor)\n", name.c_str(), e.bench.anchorError().c_str());
    name += ".rot" + std::to_string(ncopies);
    e.settings0 += ";anchor=" + name;
}

// ---------------------------------------------------------------- gemv
void benchGemv(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "gemv";
    const Weights w = denseWeights(c, {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate.weight",
                                       "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.3.attn_q.weight", "blk.3.attn_k.weight",
                                       "blk.3.attn_v.weight", "blk.3.attn_output.weight", "output.weight"});
    for (const auto& [tn, m] : w.mats) {
        const int ti = static_cast<int>(m.type);
        const std::string kn = std::string("gemvq_") + wk::typeSuffix(m.type);
        if (!c.k.gemvq[ti]) {
            c.rep.skip("gemv", "bench " + kn, "kernel not in this code object");
            continue;
        }
        const int ncols = m.ncols, nrows = m.nrows;
        const std::vector<float> x = c.randn(static_cast<std::size_t>(ncols));
        Buf dx(x), xq(static_cast<std::size_t>(ncols)), xd(static_cast<std::size_t>(ncols) / 32 * 4), y(static_cast<std::size_t>(nrows) * 4);
        hip::launch(c.k.quantize_q8, {cdiv(ncols, 256), 1, 1}, {256, 1, 1}, 0, c.s, dx.p(), xq.p(), xd.p(), ncols);
        c.sync();
        const auto hq = xq.down<std::int8_t>(static_cast<std::size_t>(ncols));
        const auto hd = xd.down<float>(static_cast<std::size_t>(ncols) / 32);
        const DevCopies wc = upload(e, m.data);
        const std::uint64_t rb = m.row_bytes;
        const int crows = std::min(nrows, c.quick ? 64 : 256);
        Cell k;
        k.ci = e.info("gemv", kn, w.label + "." + shortName(tn) + ".n1", shapeStr(nrows, ncols));
        k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
        k.ci.bytes = static_cast<double>(m.data.size()) + ncols;
        k.kernel = kn;
        k.fa = c.k.gemvq[ti];
        k.call = [&](hip::Function f, std::uint64_t r) {
            const wk::GvArgs g = wk::gvSingle(wc.at(r), y.p(), rb, nrows);
            hip::launch(f, {cdiv(nrows, 8), 1, 1}, {256, 1, 1}, 0, c.s, g, xq.p(), xd.p(), ncols, 0, DevPtr{0});
        };
        k.run = [&](hip::Function f) {
            y.fill(0xff);
            k.call(f, 0);
            c.sync();
            return y.down<float>(static_cast<std::size_t>(crows));
        };
        k.verify = [&](const std::vector<float>& got) {
            const std::vector<float> wf = ref::dequantRows(m, 0, crows);
            std::vector<double> ry, rs;
            ref::gemvQ8F64(wf, crows, ncols, hq.data(), hd.data(), 1, ry, rs);
            return cmpTol("vs CPU (" + std::to_string(crows) + " rows)", got, ry, rs, 1e-4, 1e-6);
        };
        runCell(e, k);
    }
}

// ---------------------------------------------------------------- ggemv (feat026-ggemv)
// The balance verify GEMV on the 8060S: the production gemvq_nt<N>r2_mxfp4 (16 rows per block, 8 K-waves) and the
// gfx1151 gemvk variants v1..v10 (gemv_gk.hip; v10 = v7 with the LDS activation panel, v0252-gemvlds), N = every width WHIRL_GEMV_K can select (kt::ggemvBenchNts() = 2..
// kernels::kGemvkMaxNt; v0251-a6bench: the A6 first round timed 2 / 4 only, Swift's MTP verify runs 2..9 rows with the
// 8060S auto drafts 1..8 and Ornith's n-gram verifies 4..16), on the Swift and Ornith dense MXFP4 shapes. Output
// check: the production kernel vs the CPU (tolerance), each gemvk variant BITWISE vs the production kernel's output (the checkGemvBitwise contract). bytes = weight bytes + N x ncols int8 activations.
// Plain (one-matrix) entries; the grouped twins run the same code per block.
void benchGGemv(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "ggemv";
    if (c.k.gemvk[2][0] == nullptr) {
        c.rep.skip("ggemv", "bench gemvk", "kernel not in this code object (gfx1151 only)");
        return;
    }
    const std::vector<int> nts = e.o.ggemv_nt.empty() ? ggemvBenchNts() : e.o.ggemv_nt;
    std::printf("  [info] ggemv bench widths: %s (table %s)\n", joinNts(nts).c_str(), joinNts(ggemvBenchNts()).c_str());
    std::vector<Weights> ws;
    ws.push_back(denseWeights(c, {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate.weight",
                                  "blk.0.ffn_down.weight", "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_output.weight"}));
    if (ws.back().label == "synthetic")  // denseWeights' fallback has the two FFN shapes; add the 5120-column group shape
        ws.back().mats.push_back({"attn_qkv", randomMat(c, QType::mxfp4, 10240, 5120)});
    {
        Weights o;
        const whirl::gguf::File* f = c.models.moemx.empty() ? nullptr : c.open(c.models.moemx);
        if (f) {
            o.label = "ornith";
            for (const char* n : {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_shexp.weight",
                                  "blk.0.ffn_down_shexp.weight", "blk.3.attn_q.weight", "blk.3.attn_output.weight"})
                if (f->tensor(n)) o.mats.push_back({n, loadMat(*f, n)});
        }
        if (o.mats.empty()) {
            o.label = "synthetic_ornith";
            o.mats.push_back({"attn_qkv", randomMat(c, QType::mxfp4, 8192, 2048)});
            o.mats.push_back({"ffn_gate_shexp", randomMat(c, QType::mxfp4, 512, 2048)});
            o.mats.push_back({"ffn_down_shexp", randomMat(c, QType::mxfp4, 2048, 512)});
            o.mats.push_back({"attn_output", randomMat(c, QType::mxfp4, 2048, 4096)});
        }
        ws.push_back(std::move(o));
    }
    for (const Weights& w : ws) {
        for (const auto& [tn, m] : w.mats) {
            if (m.type != QType::mxfp4 || m.ncols % 256 != 0) continue;
            const int ncols = m.ncols, nrows = m.nrows;
            const DevCopies wc = upload(e, m.data);
            const std::uint64_t rb = m.row_bytes;
            for (const int nt : nts) {
                const std::vector<float> x = c.randn(static_cast<std::size_t>(nt) * ncols);
                Buf dx(x), xq(static_cast<std::size_t>(nt) * ncols), xd(static_cast<std::size_t>(nt) * ncols / 32 * 4),
                    y(static_cast<std::size_t>(nt) * nrows * 4);
                hip::launch(c.k.quantize_q8, {cdiv(static_cast<std::uint64_t>(nt) * ncols, 256), 1, 1}, {256, 1, 1}, 0, c.s, dx.p(), xq.p(),
                            xd.p(), nt * ncols);
                c.sync();
                const auto hq = xq.down<std::int8_t>(static_cast<std::size_t>(nt) * ncols);
                const auto hd = xd.down<float>(static_cast<std::size_t>(nt) * ncols / 32);
                const std::size_t cnt = static_cast<std::size_t>(nt) * nrows;
                std::vector<float> base_out;
                struct K {
                    std::string name;
                    hip::Function f;
                    int rows;
                };
                std::vector<K> ks;
                ks.push_back({"gemvq_nt" + std::to_string(nt) + "r2_mxfp4", c.k.gemvqMr(QType::mxfp4, nt, 2, false), 16});
                if (ks[0].f == nullptr) {  // no production baseline: never let a gemvk variant become the reference
                    c.rep.skip("ggemv", "bench " + ks[0].name, "production kernel not in this code object (no baseline for nt" + std::to_string(nt) + ")");
                    continue;
                }
                for (int v = 1; v < wk::kNGemvk; ++v) {
                    if (!e.o.ggemv_v.empty() && std::find(e.o.ggemv_v.begin(), e.o.ggemv_v.end(), v) == e.o.ggemv_v.end()) continue;  // --bench-v
                    ks.push_back({wk::gemvkName(nt, v, false), c.k.gemvK(nt, v, false), wk::gemvkRows(v)});
                }
                for (const K& kk : ks) {
                    if (kk.f == nullptr) continue;
                    const bool is_base = base_out.empty();
                    const int rows = kk.rows;
                    Cell k;
                    k.ci = e.info("ggemv", kk.name, w.label + "." + shortName(tn) + ".n" + std::to_string(nt), shapeStr(nrows, ncols));
                    k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
                    k.ci.bytes = static_cast<double>(m.data.size()) + static_cast<double>(nt) * ncols;
                    k.kernel = kk.name;
                    k.fa = kk.f;
                    k.call = [&, rows](hip::Function f, std::uint64_t r) {
                        hip::launch(f, {cdiv(nrows, rows), 1, 1}, {256, 1, 1}, 0, c.s, wc.at(r), rb, xq.p(), xd.p(), y.p(), ncols, nrows, 0,
                                    DevPtr{0});
                    };
                    k.run = [&](hip::Function f) {
                        y.fill(0xff);
                        k.call(f, 0);
                        c.sync();
                        return y.down<float>(cnt);
                    };
                    k.verify = [&, is_base](const std::vector<float>& got) {
                        if (!is_base) return cmpExact("bitwise == gemvq_nt" + std::to_string(nt) + "r2", got, base_out, Kind::invariant);
                        const int crows = std::min(nrows, c.quick ? 64 : 256);
                        const std::vector<float> wf = ref::dequantRows(m, 0, crows);
                        std::vector<double> ry, rs;
                        ref::gemvQ8F64(wf, crows, ncols, hq.data(), hd.data(), nt, ry, rs);
                        std::vector<float> sub;
                        for (int t = 0; t < nt; ++t)
                            sub.insert(sub.end(), got.begin() + static_cast<std::ptrdiff_t>(t) * nrows,
                                       got.begin() + static_cast<std::ptrdiff_t>(t) * nrows + crows);
                        Result r = cmpTol("vs CPU (" + std::to_string(crows) + " rows)", sub, ry, rs, 1e-4, 1e-6);
                        if (r.pass) base_out = got;
                        return r;
                    };
                    runCell(e, k);
                    if (is_base && base_out.empty()) break;  // the production kernel failed its check: no reference
                }
            }
        }
    }
}

// ---------------------------------------------------------------- gemvh (precise decode)
void benchGemvh(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "gemvh";
    const Weights w = denseWeights(c, {"blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.3.attn_q.weight",
                                       "output.weight"});
    const bool gfx1151 = c.mod.arch() == hip::Arch::gfx1151;
    for (const auto& [tn, m] : w.mats) {
        const int ti = static_cast<int>(m.type);
        const std::string kn = std::string("gemvh_") + wk::typeSuffix(m.type);
        if (!c.k.gemvh[ti]) {
            c.rep.skip("gemvh", "bench " + kn, "kernel not in this code object");
            continue;
        }
        if (m.ncols % 256 != 0) continue;
        const int ncols = m.ncols, nrows = m.nrows;
        const DevCopies wc = upload(e, m.data);
        const std::uint64_t rb = m.row_bytes;
        for (const int nt : {1, 4}) {
            const std::vector<float> x = c.randn(static_cast<std::size_t>(nt) * ncols);
            std::vector<std::uint16_t> xh(x.size());
            std::vector<float> xr(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) {
                xh[i] = f2h(x[i]);
                xr[i] = h2f(xh[i]);
            }
            auto x16 = std::make_shared<Buf>(xh);
            auto y = std::make_shared<Buf>(static_cast<std::size_t>(nt) * nrows * 4);
            const int crows = std::min(nrows, c.quick ? 64 : 256);
            const unsigned gx = gfx1151 ? wk::gemvhGrid(static_cast<unsigned>(nrows)) : cdiv(nrows, 16);
            Cell k;
            k.ci = e.info("gemvh", kn, w.label + "." + shortName(tn) + ".n" + std::to_string(nt), shapeStr(nrows, ncols));
            k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
            k.ci.bytes = static_cast<double>(m.data.size()) + 2.0 * nt * ncols;
            k.kernel = kn;
            k.fa = c.k.gemvh[ti];
            k.call = [&c, &wc, x16, y, rb, ncols, nrows, nt, gx](hip::Function f, std::uint64_t r) {
                hip::launch(f, {gx, 1, 1}, {32, 1, 1}, 0, c.s, wc.at(r), rb, x16->p(), y->p(), ncols, nrows, nt, 0);
            };
            k.run = [&c, &k, y, nt, nrows, crows](hip::Function f) {
                y->fill(0xff);
                k.call(f, 0);
                c.sync();
                const auto all = y->down<float>(static_cast<std::size_t>(nt) * nrows);
                std::vector<float> got;
                for (int t = 0; t < nt; ++t)
                    got.insert(got.end(), all.begin() + static_cast<std::ptrdiff_t>(t) * nrows,
                               all.begin() + static_cast<std::ptrdiff_t>(t) * nrows + crows);
                return got;
            };
            k.verify = [&m, xr, crows, ncols, nt](const std::vector<float>& got) {
                const std::vector<float> wf = ref::dequantRows(m, 0, crows);
                std::vector<double> ry, rs;
                ref::gemvF64(wf, crows, ncols, xr.data(), nt, ncols, ry, rs);
                return cmpTol("vs CPU (" + std::to_string(crows) + " rows x " + std::to_string(nt) + " tokens)", got, ry, rs, 1e-4, 1e-6);
            };
            runCell(e, k);
        }
    }
}

// ---------------------------------------------------------------- gemm (prefill)
void benchGemm(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "gemm";
    const Weights w = denseWeights(c, {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"});
    const int n = c.quick ? 512 : 2048;
    for (const auto& [tn, m] : w.mats) {
        const int ti = static_cast<int>(m.type);
        const std::string sfx = wk::typeSuffix(m.type);
        const int ncols = m.ncols, nrows = m.nrows;
        if (ncols % 32 != 0) continue;
        const std::vector<float> x = c.randn(static_cast<std::size_t>(n) * ncols);
        std::vector<std::uint16_t> xh(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) xh[i] = f2h(x[i]);
        Buf x16(xh), y(static_cast<std::size_t>(n) * nrows * 4);
        const DevCopies wc = upload(e, m.data);
        const std::uint64_t rb = m.row_bytes;
        const int cr = std::min(nrows, c.quick ? 32 : 64), ct = 8;
        struct K {
            std::string name;
            hip::Function f;
            int bm, bn, nth;
        };
        const auto& c0 = wk::kGemmCfgs[0];
        std::vector<K> ks;
        if (c.k.gemmhq[ti]) ks.push_back({"gemmhq_" + sfx, c.k.gemmhq[ti], 128, 256, 256});
        if (c.k.gemmc[0][ti]) ks.push_back({"gemm_c0_" + sfx, c.k.gemmc[0][ti], c0.bm, c0.bn, c0.nth});
        if (ks.empty()) c.rep.skip("gemm", "bench gemm " + sfx, "kernel not in this code object");
        for (const K& kk : ks) {
            Cell k;
            k.ci = e.info("gemm", kk.name, w.label + "." + shortName(tn) + ".n" + std::to_string(n), shapeStr(nrows, ncols));
            k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
            k.ci.flops = 2.0 * n * nrows * ncols;
            k.kernel = kk.name;
            k.fa = kk.f;
            const K g = kk;
            k.call = [&c, &wc, &x16, &y, g, rb, ncols, nrows, n](hip::Function f, std::uint64_t r) {
                hip::launch(f, {cdiv(n, g.bn), cdiv(nrows, g.bm), 1}, {static_cast<unsigned>(g.nth), 1, 1}, 0, c.s, wc.at(r), rb, x16.p(), y.p(),
                            ncols, nrows, n, 0);
            };
            k.run = [&c, &k, &y, n, nrows, cr, ct](hip::Function f) {
                y.fill(0xff);
                k.call(f, 0);
                c.sync();
                const auto all = y.down<float>(static_cast<std::size_t>(n) * nrows);
                std::vector<float> got;
                for (int t = 0; t < ct; ++t)
                    got.insert(got.end(), all.begin() + static_cast<std::ptrdiff_t>(t) * nrows,
                               all.begin() + static_cast<std::ptrdiff_t>(t) * nrows + cr);
                return got;
            };
            k.verify = [&m, &xh, cr, ct, ncols](const std::vector<float>& got) {
                // the f16 weights the GEMM multiplies (dequant_f16 rounding), f16 activations, double accumulation
                std::vector<float> wf(static_cast<std::size_t>(cr) * ncols);
                std::vector<std::uint16_t> wh(static_cast<std::size_t>(ncols));
                for (int r = 0; r < cr; ++r) {
                    ref::dequantRowF16(m.type, m.data.data() + static_cast<std::size_t>(r) * m.row_bytes, ncols, wh.data());
                    for (int q = 0; q < ncols; ++q) wf[static_cast<std::size_t>(r) * ncols + q] = h2f(wh[static_cast<std::size_t>(q)]);
                }
                std::vector<float> xf(static_cast<std::size_t>(ct) * ncols);
                for (std::size_t i = 0; i < xf.size(); ++i) xf[i] = h2f(xh[i]);
                std::vector<double> ry, rs;
                ref::gemvF64(wf, cr, ncols, xf.data(), ct, ncols, ry, rs);
                return cmpTol("vs CPU (" + std::to_string(cr) + " rows x " + std::to_string(ct) + " tokens)", got, ry, rs, 1e-4, 1e-6);
            };
            runCell(e, k);
        }
    }
}

// ---------------------------------------------------------------- attn (decode, f16 KV)
void benchAttnDecode(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "attn";
    using namespace at;
    const hip::Function fw = c.fnOpt("attn_wsplit1");
    if (!fw || !c.k.attn_combine) {
        c.rep.skip("attn", "bench attn_wsplit1", "kernel not in this code object");
        return;
    }
    const std::vector<int> lens = c.quick ? std::vector<int>{2048, 8192} : std::vector<int>{2048, 32768, 131072};
    // one pool for every L: R disjoint regions of pages(L) pages each (rotation), filled from one random chunk
    std::uint64_t max_pages = 0;
    for (int L : lens) {
        const std::uint64_t pg = static_cast<std::uint64_t>(cdiv(L, wk::kKvPage));
        const int R = rotationCopies(pg * wk::kKvPage * row * 2 * 2, e.target, e.o.rot_cap);
        max_pages = std::max<std::uint64_t>(max_pages, pg * static_cast<std::uint64_t>(R));
    }
    const std::size_t pool_el = static_cast<std::size_t>(max_pages) * wk::kKvPage * row;
    constexpr std::size_t kChunk = std::size_t{1} << 22;  // 4 Mi f16 values (8 MB) of N(0, 1) K and V, tiled over the pool
    std::vector<std::uint16_t> ck(kChunk), cv(kChunk);
    {
        const auto a = c.randn(kChunk), b = c.randn(kChunk);
        for (std::size_t i = 0; i < kChunk; ++i) {
            ck[i] = f2h(a[i]);
            cv[i] = f2h(b[i]);
        }
    }
    Buf pk(pool_el * 2), pv(pool_el * 2);
    for (std::size_t off = 0; off < pool_el; off += kChunk) {
        const std::size_t nn = std::min(kChunk, pool_el - off);
        hip::upload(pk.p() + off * 2, ck.data(), nn * 2);
        hip::upload(pv.p() + off * 2, cv.data(), nn * 2);
    }
    hip::sync();
    std::vector<float> q = c.randn(static_cast<std::size_t>(heads) * qstride);
    for (int h = 0; h < heads; ++h)
        for (int d = 0; d < hd; ++d) q[static_cast<std::size_t>(h) * qstride + hd + d] = 30.0f;  // output gate sigmoid(30) = 1.0f
    Buf dq(q);
    for (const int L : lens) {
        const int pages = static_cast<int>(cdiv(L, wk::kKvPage));
        const std::uint64_t region_bytes = static_cast<std::uint64_t>(pages) * wk::kKvPage * row * 2 * 2;
        const int R = rotationCopies(region_bytes, e.target, e.o.rot_cap);
        std::vector<int> ptab(static_cast<std::size_t>(R) * pages);
        for (int r = 0; r < R; ++r) {
            std::vector<int> perm(static_cast<std::size_t>(pages));
            std::iota(perm.begin(), perm.end(), r * pages);
            std::shuffle(perm.begin(), perm.end(), c.rng);
            std::copy(perm.begin(), perm.end(), ptab.begin() + static_cast<std::ptrdiff_t>(r) * pages);
        }
        auto dpt = std::make_shared<Buf>(ptab);
        auto dpos = std::make_shared<Buf>(std::vector<int>{L - 1});
        const int ns = std::min(wk::kFdMaxSplits, static_cast<int>(cdiv(L, wk::kFdChunk)));
        auto ml = std::make_shared<Buf>(static_cast<std::size_t>(ns) * heads * 2 * 4);
        auto acc = std::make_shared<Buf>(static_cast<std::size_t>(ns) * heads * hd * 4);
        auto out = std::make_shared<Buf>(static_cast<std::size_t>(heads) * hd * 4);
        const DevPtr kp = pk.p(), vp = pv.p(), qp = dq.p();
        const hip::Function fc = c.k.attn_combine;
        Cell k;
        k.ci = e.info("attn", "attn_wsplit1", "swift.f16kv.L" + std::to_string(L), "heads24_kv4_hd256_L" + std::to_string(L));
        k.ci.settings = e.settings(region_bytes * static_cast<std::uint64_t>(R), R) + ";kv=f16;kv_values=randn";
        k.ci.bytes = static_cast<double>(L) * row * 2 * 2;
        k.ci.launches_per_call = 2;
        k.kernel = "attn_wsplit1";
        k.fa = fw;
        k.call = [&c, dpt, dpos, ml, acc, out, kp, vp, qp, fc, pages, ns](hip::Function f, std::uint64_t r) {
            wk::KvArgs a{};
            a.k = kp;
            a.v = vp;
            a.ptab = dpt->p() + (r % (dpt->bytes() / 4 / static_cast<std::size_t>(pages))) * static_cast<std::uint64_t>(pages) * 4;
            wk::AwGroups g;
            g.first[0] = 0;
            g.count[0] = 1;
            hip::launch(f, {nkv, static_cast<unsigned>(ns), 1}, {128, 1, 1}, 0, c.s, qp, a, ml->p(), acc->p(), heads, nkv, qstride, dpos->p(), scale,
                        DevPtr{0}, g);
            hip::launch(fc, {heads, 1, 1}, {256, 1, 1}, 0, c.s, ml->p(), acc->p(), qp, out->p(), heads, hd, qstride, ns);
        };
        k.run = [&c, &k, out](hip::Function f) {
            out->fill(0xff);
            k.call(f, 0);
            c.sync();
            return out->down<float>(static_cast<std::size_t>(heads) * hd);
        };
        // CPU softmax attention (double) of 2 heads (different KV heads) over region 0
        k.verify = [&ck, &cv, &q, ptab, L](const std::vector<float>& got) {
            std::vector<float> g;
            std::vector<double> ro, rs;
            for (const int h : {0, 13}) {
                const int kvh = h / (heads / nkv);
                const float* qv = q.data() + static_cast<std::size_t>(h) * qstride;
                std::vector<double> s(static_cast<std::size_t>(L));
                double mx = -INFINITY;
                auto el = [&](int p, int i) {
                    const std::size_t prow = static_cast<std::size_t>(ptab[static_cast<std::size_t>(p / wk::kKvPage)]) * wk::kKvPage + p % wk::kKvPage;
                    return ((prow * nkv + kvh) * hd + i) % kChunk;
                };
                for (int p = 0; p < L; ++p) {
                    double d = 0;
                    for (int i = 0; i < hd; ++i) d += static_cast<double>(qv[i]) * h2f(ck[el(p, i)]);
                    s[static_cast<std::size_t>(p)] = d * scale;
                    mx = std::max(mx, s[static_cast<std::size_t>(p)]);
                }
                double l = 0;
                for (auto& x : s) {
                    x = std::exp(x - mx);
                    l += x;
                }
                std::vector<double> o(hd, 0.0), a(hd, 0.0);
                for (int p = 0; p < L; ++p)
                    for (int d = 0; d < hd; ++d) {
                        const double vv = h2f(cv[el(p, d)]);
                        o[static_cast<std::size_t>(d)] += s[static_cast<std::size_t>(p)] * vv;
                        a[static_cast<std::size_t>(d)] += s[static_cast<std::size_t>(p)] * std::fabs(vv);
                    }
                for (int d = 0; d < hd; ++d) {
                    g.push_back(got[static_cast<std::size_t>(h) * hd + d]);
                    ro.push_back(o[static_cast<std::size_t>(d)] / l);
                    rs.push_back(a[static_cast<std::size_t>(d)] / l);
                }
            }
            return cmpTol("attn_wsplit1 + attn_combine vs CPU (heads 0, 13)", g, ro, rs, 1e-2, 1e-4);
        };
        runCell(e, k);
    }
}

// ---------------------------------------------------------------- moe (decode, Ornith MXFP4 experts)
void benchMoe(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "moe";
    const int ti = static_cast<int>(QType::mxfp4);
    if (!c.k.moe_gu[ti] || !c.k.moe_down[ti] || !c.k.silu_mul_q8) {
        c.rep.skip("moe", "bench moe_gu_mxfp4", "kernel not in this code object");
        return;
    }
    struct Layer {
        HostMat gate, up, down;
    };
    std::vector<Layer> layers;
    int E = 2048, R = 64, K = 8, F = 512;
    std::string label = "synthetic";
    const whirl::gguf::File* f = c.open(c.models.moemx);
    const int nl = std::max(1, e.o.moe_layers);
    if (f && f->tensor("blk.0.ffn_gate_exps.weight") && f->tensor("blk.0.ffn_gate_exps.weight")->type == whirl::gguf::GgmlType::mxfp4) {
        label = "ornith";
        for (int l = 0; l < nl; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!f->tensor(p + "ffn_gate_exps.weight")) break;
            layers.push_back({loadMat(*f, p + "ffn_gate_exps.weight"), loadMat(*f, p + "ffn_up_exps.weight"), loadMat(*f, p + "ffn_down_exps.weight")});
        }
        E = layers[0].gate.ncols;
        F = layers[0].down.ncols;
        R = layers[0].gate.nrows / F;
        K = static_cast<int>(f->getUintOr("qwen35moe.expert_used_count", 8));
    } else {
        for (int l = 0; l < nl; ++l)
            layers.push_back({randomMat(c, QType::mxfp4, R * F, E), randomMat(c, QType::mxfp4, R * F, E), randomMat(c, QType::mxfp4, R * E, F)});
    }
    struct DLayer {
        Buf g, u, d;
    };
    std::vector<DLayer> dl;
    std::uint64_t wbytes = 0;
    for (const Layer& L : layers) {
        dl.push_back({Buf(L.gate.data), Buf(L.up.data), Buf(L.down.data)});
        wbytes += L.gate.data.size() + L.up.data.size() + L.down.data.size();
    }
    // routing sets: S sets of K distinct experts (uniform), so consecutive launches read different experts
    const int S = 64;
    std::vector<int> ids(static_cast<std::size_t>(S) * K);
    {
        std::vector<int> all(static_cast<std::size_t>(R));
        std::iota(all.begin(), all.end(), 0);
        for (int s = 0; s < S; ++s) {
            std::shuffle(all.begin(), all.end(), c.rng);
            std::copy(all.begin(), all.begin() + K, ids.begin() + static_cast<std::ptrdiff_t>(s) * K);
        }
    }
    std::vector<float> wts(static_cast<std::size_t>(K), 1.0f / K);
    auto dids = std::make_shared<Buf>(ids);
    auto dw = std::make_shared<Buf>(wts);
    auto dsg = std::make_shared<Buf>(std::vector<float>{0.5f});
    const std::vector<float> h = c.randn(static_cast<std::size_t>(E));
    const std::vector<float> ysh = c.randn(static_cast<std::size_t>(E));
    const std::vector<float> x0 = c.randn(static_cast<std::size_t>(E));
    Buf dh(h);
    auto dysh = std::make_shared<Buf>(ysh);
    auto xq = std::make_shared<Buf>(static_cast<std::size_t>(E)), xd = std::make_shared<Buf>(static_cast<std::size_t>(E) / 32 * 4);
    hip::launch(c.k.quantize_q8, {cdiv(E, 256), 1, 1}, {256, 1, 1}, 0, c.s, dh.p(), xq->p(), xd->p(), E);
    c.sync();
    const auto hq = xq->down<std::int8_t>(static_cast<std::size_t>(E));
    const auto hd = xd->down<float>(static_cast<std::size_t>(E) / 32);
    const std::size_t ng = static_cast<std::size_t>(K) * F;
    auto yg = std::make_shared<Buf>(ng * 4), yu = std::make_shared<Buf>(ng * 4);
    const bool mxw = c.k.moe_gu_mxw && c.k.moe_down_mxw;
    const hip::Function fgu = mxw ? c.k.moe_gu_mxw : c.k.moe_gu[ti];
    const hip::Function fdn = mxw ? c.k.moe_down_mxw : c.k.moe_down[ti];
    const std::string ngu = mxw ? "moe_gu_mxfp4w" : "moe_gu_mxfp4", ndn = mxw ? "moe_down_mxfp4w" : "moe_down_mxfp4";
    const std::uint64_t grb = layers[0].gate.row_bytes, drb = layers[0].down.row_bytes;
    const int nlay = static_cast<int>(dl.size());
    auto lay = [nlay](std::uint64_t r) { return static_cast<std::size_t>(r % static_cast<std::uint64_t>(nlay)); };
    auto set = [nlay, S](std::uint64_t r) { return static_cast<std::uint64_t>((r / static_cast<std::uint64_t>(nlay)) % static_cast<std::uint64_t>(S)); };
    const std::string settings = e.settings(wbytes, nlay) + ";routing_sets=" + std::to_string(S) + ";routing=uniform";
    // dequantized row of expert e of a [R * rows][cols] matrix
    auto dot = [](const HostMat& m, std::size_t rrow, const std::vector<double>& x, double& y, double& a) {
        std::vector<float> w(static_cast<std::size_t>(m.ncols));
        ref::dequantRow(m.type, m.data.data() + rrow * m.row_bytes, m.ncols, w.data());
        y = 0;
        a = 0;
        for (int i = 0; i < m.ncols; ++i) {
            const double p = w[static_cast<std::size_t>(i)] * x[static_cast<std::size_t>(i)];
            y += p;
            a += std::fabs(p);
        }
    };
    // gate + up
    {
        Cell k;
        k.ci = e.info("moe", ngu, label + ".gate_up.n1.k" + std::to_string(K), "E" + std::to_string(E) + "_F" + std::to_string(F) + "_R" + std::to_string(R));
        k.ci.settings = settings;
        k.ci.bytes = static_cast<double>(K) * 2.0 * F * static_cast<double>(grb);
        k.kernel = ngu;
        k.fa = fgu;
        k.call = [&c, &dl, dids, xq, xd, yg, yu, lay, set, grb, F, E, K](hip::Function fn, std::uint64_t r) {
            const DLayer& L = dl[lay(r)];
            hip::launch(fn, {cdiv(2 * F, 8), static_cast<unsigned>(K), 1}, {256, 1, 1}, 0, c.s, L.g.p(), L.u.p(), grb, F, 2 * F, xq->p(), xd->p(),
                        dids->p() + set(r) * static_cast<std::uint64_t>(K) * 4, yg->p(), yu->p(), E, K, DevPtr{0});
        };
        k.run = [&c, &k, yg, yu, ng](hip::Function fn) {
            yg->fill(0xff);
            yu->fill(0xff);
            k.call(fn, 0);
            c.sync();
            std::vector<float> o = yg->down<float>(ng);
            const auto u = yu->down<float>(ng);
            o.insert(o.end(), u.begin(), u.end());
            return o;
        };
        k.verify = [&layers, &ids, &hq, &hd, &dot, F, E, K, ng](const std::vector<float>& got) {
            std::vector<double> x(static_cast<std::size_t>(E));
            for (int i = 0; i < E; ++i) x[static_cast<std::size_t>(i)] = static_cast<double>(hq[static_cast<std::size_t>(i)]) * ref::xdScale(hd[static_cast<std::size_t>(i) / 32]);
            std::vector<float> g;
            std::vector<double> ro, rs;
            for (int kk = 0; kk < K; ++kk)
                for (int r = 0; r < F; r += 7) {
                    const std::size_t row = static_cast<std::size_t>(ids[static_cast<std::size_t>(kk)]) * F + r;
                    double y, a;
                    dot(layers[0].gate, row, x, y, a);
                    g.push_back(got[static_cast<std::size_t>(kk) * F + r]);
                    ro.push_back(y);
                    rs.push_back(a);
                    dot(layers[0].up, row, x, y, a);
                    g.push_back(got[ng + static_cast<std::size_t>(kk) * F + r]);
                    ro.push_back(y);
                    rs.push_back(a);
                }
            return cmpTol("gate / up vs CPU (every 7th row of the K experts)", g, ro, rs, 1e-4, 1e-6);
        };
        runCell(e, k);
    }
    // down (+ routing weights, shared expert, residual)
    {
        const std::vector<float> act = c.randn(ng, 0.5f);
        Buf dact(act);
        auto aq = std::make_shared<Buf>(ng), ad = std::make_shared<Buf>(ng / 32 * 4);
        hip::launch(c.k.quantize_q8, {cdiv(ng, 256), 1, 1}, {256, 1, 1}, 0, c.s, dact.p(), aq->p(), ad->p(), static_cast<int>(ng));
        c.sync();
        const auto aqh = aq->down<std::int8_t>(ng);
        const auto adh = ad->down<float>(ng / 32);
        auto dx = std::make_shared<Buf>(x0);
        Cell k;
        k.ci = e.info("moe", ndn, label + ".down.n1.k" + std::to_string(K), "E" + std::to_string(E) + "_F" + std::to_string(F) + "_R" + std::to_string(R));
        k.ci.settings = settings;
        k.ci.bytes = static_cast<double>(K) * E * static_cast<double>(drb);
        k.kernel = ndn;
        k.fa = fdn;
        k.call = [&c, &dl, dids, dw, dsg, dysh, aq, ad, dx, lay, set, drb, F, E, K](hip::Function fn, std::uint64_t r) {
            const DLayer& L = dl[lay(r)];
            hip::launch(fn, {cdiv(E, 8), 1, 1}, {256, 1, 1}, 0, c.s, L.d.p(), drb, E, aq->p(), ad->p(), dids->p() + set(r) * static_cast<std::uint64_t>(K) * 4,
                        dw->p(), dsg->p(), dysh->p(), dx->p(), F, K, DevPtr{0});
        };
        k.run = [&c, &k, dx, &x0, E](hip::Function fn) {
            dx->up(x0);  // the kernel adds onto x (residual): start from x0 for the check
            k.call(fn, 0);
            c.sync();
            return dx->down<float>(static_cast<std::size_t>(E));
        };
        k.verify = [&layers, &ids, &wts, &ysh, &x0, &dot, aqh, adh, F, E, K](const std::vector<float>& got) {
            std::vector<float> g;
            std::vector<double> ro, rs;
            for (int r = 0; r < E; r += 5) {
                double acc = 0, a = 0;
                for (int kk = 0; kk < K; ++kk) {
                    std::vector<double> x(static_cast<std::size_t>(F));
                    for (int i = 0; i < F; ++i) {
                        const std::size_t o = static_cast<std::size_t>(kk) * F + i;
                        x[static_cast<std::size_t>(i)] = static_cast<double>(aqh[o]) * ref::xdScale(adh[o / 32]);
                    }
                    double y, aa;
                    dot(layers[0].down, static_cast<std::size_t>(ids[static_cast<std::size_t>(kk)]) * E + r, x, y, aa);
                    acc += wts[static_cast<std::size_t>(kk)] * y;
                    a += wts[static_cast<std::size_t>(kk)] * aa;
                }
                const double shv = 0.5 * ysh[static_cast<std::size_t>(r)];
                g.push_back(got[static_cast<std::size_t>(r)]);
                ro.push_back(x0[static_cast<std::size_t>(r)] + acc + shv);
                rs.push_back(std::fabs(x0[static_cast<std::size_t>(r)]) + a + std::fabs(shv));
            }
            return cmpTol("down (+ weights, shared, residual) vs CPU (every 5th row)", g, ro, rs, 1e-4, 1e-6);
        };
        runCell(e, k);
    }
}

// ---------------------------------------------------------------- silu (v0252-silu, gfx1201 fp8 MoE prefill activation)
// In-object A/B on the real Ornith f16 g / u (kt::siluRealGu: the 11-10 R9700 routing dumps rt_code2k / 8k / 32k, last
// full forward (2054 / 2048 / 2048 tokens x top-8 rows), layer 20 weights, gemm8r_moeh / gemm8r_moe32h by the plan's tile):
//   A = silu_mul_x8h (grid rows x 256 threads, the shipped fp8 MoE prefill activation)
//   B = silu_mul_x8w (ceil(rows / 8) x 256) or silu_mul_x8w4 (ceil(rows / 4) x 128)
// B bitwise == A on every fp8 byte and row scale first (bitwise_b), then ABBA pairs (Bench::runAB) -> ab_ratio B / A.
// The kt job's KEEP rule is in scratch\v0252_silu\silu_kt.ps1 (registered before data).
void benchSilu(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "silu";
    if (!c.k.silu_mul_x8w || !c.k.silu_mul_x8w4 || !c.k.silu_mul_x8h) {
        c.rep.skip("silu", "bench silu_mul_x8w", "kernel not in this code object");
        return;
    }
    const int layer = 20;
    for (const std::string& path : siluDumpPaths()) {
        SiluGu gu;
        std::string why;
        if (!siluRealGu(c, path, layer, gu, why)) {
            Result r;
            r.family = "silu";
            r.name = "bench silu real g, u " + path + ": " + why;
            r.pass = false;
            c.rep.add(r);
            continue;
        }
        const int pairs = gu.pairs, F = gu.F;
        auto hg = std::make_shared<Buf>(gu.g), hu = std::make_shared<Buf>(gu.u);
        auto qa = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * F), sxa = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * 4);
        auto qb = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * F), sxb = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * 4);
        const std::size_t sl = path.find_last_of("\\/");
        std::string base = sl == std::string::npos ? path : path.substr(sl + 1);
        if (base.size() > 4) base.resize(base.size() - 4);  // rt_code2k
        struct V {
            const char* name;
            hip::Function f;
            int wpb;
        };
        const V vs[] = {{"silu_mul_x8w", c.k.silu_mul_x8w, wk::siluWRowsPerBlock(false)}, {"silu_mul_x8w4", c.k.silu_mul_x8w4, wk::siluWRowsPerBlock(true)}};
        for (const V& v : vs) {
            Cell k;
            k.ci = e.info("silu", "silu_mul_x8h", "ornith." + base + ".fwd" + std::to_string(gu.fwd) + ".l" + std::to_string(layer) + "." + v.name,
                          "F" + std::to_string(F) + "_rows" + std::to_string(pairs) + "_n" + std::to_string(gu.n));
            k.ci.settings = e.settings(hg->bytes() + hu->bytes(), 1) + ";routing=" + base + ";forward=" + std::to_string(gu.fwd) + ";layer=" + std::to_string(layer) +
                            ";tile_bn=" + std::to_string(gu.bn);
            k.kernel = k.ci.kernel;
            k.fa = c.k.silu_mul_x8h;
            k.call = [&c, hg, hu, qa, sxa, pairs, F](hip::Function fn, std::uint64_t) {
                hip::launch(fn, {static_cast<unsigned>(pairs), 1, 1}, {256, 1, 1}, 0, c.s, hg->p(), hu->p(), qa->p(), sxa->p(), F);
            };
            k.run = [&c, &k, qa, sxa, pairs, F](hip::Function fn) {
                qa->fill(0x5a);
                sxa->fill(0x5a);
                k.call(fn, 0);
                c.sync();
                const auto s = sxa->down<float>(static_cast<std::size_t>(pairs));
                std::vector<float> o(s.begin(), s.end());
                const auto q = qa->down<std::uint8_t>(static_cast<std::size_t>(pairs) * F);
                for (std::size_t i = 0; i < q.size(); i += 61) o.push_back(static_cast<float>(q[i]));
                return o;
            };
            k.verify = [pairs](const std::vector<float>& got) {
                // A is the shipped kernel (kt silu / moemx check its values); here: every row scale written (none left at
                // the 0x5a fill), finite and positive for these real activations
                std::size_t bad = 0;
                for (int p = 0; p < pairs && p < static_cast<int>(got.size()); ++p)
                    bad += !std::isfinite(got[static_cast<std::size_t>(p)]) || got[static_cast<std::size_t>(p)] <= 0.f || got[static_cast<std::size_t>(p)] > 1e30f;
                Result r;
                r.kind = Kind::invariant;
                r.n = static_cast<std::size_t>(pairs);
                r.mismatches = bad;
                r.pass = bad == 0;
                r.name = "A row scales written, finite and positive";
                return r;
            };
            k.kernel_b = v.name;
            const hip::Function fb = v.f;
            const int wpb = v.wpb;
            k.call_b = [&c, fb, wpb, hg, hu, qb, sxb, pairs, F](std::uint64_t) {
                hip::launch(fb, {cdiv(static_cast<std::uint64_t>(pairs), static_cast<std::uint64_t>(wpb)), 1, 1}, {static_cast<unsigned>(32 * wpb), 1, 1}, 0, c.s,
                            hg->p(), hu->p(), qb->p(), sxb->p(), F, pairs);
            };
            k.bitwise_b = [&c, &k, qa, sxa, qb, sxb, pairs, F]() -> std::pair<std::size_t, std::size_t> {
                qa->fill(0x5a);
                sxa->fill(0x5a);
                qb->fill(0xa5);
                sxb->fill(0xa5);
                k.call(k.fa, 0);
                k.call_b(0);
                c.sync();
                const auto a1 = qa->down<std::uint8_t>(static_cast<std::size_t>(pairs) * F), b1 = qb->down<std::uint8_t>(static_cast<std::size_t>(pairs) * F);
                const auto a2 = sxa->down<std::uint32_t>(static_cast<std::size_t>(pairs)), b2 = sxb->down<std::uint32_t>(static_cast<std::size_t>(pairs));
                std::size_t bad = 0;
                for (int p = 0; p < pairs; ++p) {
                    bad += std::memcmp(&a1[static_cast<std::size_t>(p) * F], &b1[static_cast<std::size_t>(p) * F], static_cast<std::size_t>(F)) != 0;
                    bad += a2[static_cast<std::size_t>(p)] != b2[static_cast<std::size_t>(p)];
                }
                return {2 * static_cast<std::size_t>(pairs), bad};
            };
            runCell(e, k);
        }
    }
}

// ---------------------------------------------------------------- gdn (decode step + gated norm)
void benchGdn(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "gdn";
    using namespace gd;
    if (!c.k.gdn_step_norm) {
        c.rep.skip("gdn", "bench gdn_step_norm", "kernel not in this code object");
        return;
    }
    // inputs of one decode row: unit-norm q / k heads, v ~ N(0, 1); g in [-1.5, -0.01], beta in [0.05, 0.95]
    std::vector<float> qkv = c.randn(static_cast<std::size_t>(ch));
    for (int hh = 0; hh < 2 * nk; ++hh) {
        float* p = qkv.data() + static_cast<std::size_t>(hh) * dk;
        double s = 0;
        for (int i = 0; i < dk; ++i) s += static_cast<double>(p[i]) * p[i];
        const float r = static_cast<float>(1.0 / std::sqrt(s));
        for (int i = 0; i < dk; ++i) p[i] *= r;
    }
    const std::vector<float> g = c.randu(nv, -1.5f, -0.01f), beta = c.randu(nv, 0.05f, 0.95f);
    const std::vector<float> z = c.randn(static_cast<std::size_t>(dinner)), wn = c.randu(dv, 0.5f, 1.5f);
    const std::vector<float> state0 = c.randn(static_cast<std::size_t>(nv) * dk * dv, 0.3f);
    auto dq = std::make_shared<Buf>(qkv), dg = std::make_shared<Buf>(g), db = std::make_shared<Buf>(beta), dz = std::make_shared<Buf>(z),
         dwn = std::make_shared<Buf>(wn);
    auto out = std::make_shared<Buf>(static_cast<std::size_t>(dinner) * 4), xq = std::make_shared<Buf>(static_cast<std::size_t>(dinner)),
         xd = std::make_shared<Buf>(static_cast<std::size_t>(dinner) / 32 * 4);
    const std::uint64_t sbytes = state0.size() * 4;
    const int R = rotationCopies(sbytes, e.target, e.o.rot_cap);
    auto states = std::make_shared<std::vector<Buf>>();
    for (int i = 0; i < R; ++i) states->emplace_back(state0);
    Cell k;
    k.ci = e.info("gdn", "gdn_step_norm", "swift.decode.n1", "nk16_nv48_dk128_dv128");
    k.ci.settings = e.settings(sbytes * static_cast<std::uint64_t>(R), R);
    k.ci.bytes = 2.0 * static_cast<double>(sbytes);
    k.kernel = "gdn_step_norm";
    k.fa = c.k.gdn_step_norm;
    k.call = [&c, dq, dg, db, dz, dwn, out, xq, xd, states](hip::Function f, std::uint64_t r) {
        wk::GdnSegs s;
        s.s[0].state = (*states)[static_cast<std::size_t>(r % states->size())].p();
        s.s[0].row0 = 0;
        s.s[0].nrows = 1;
        hip::launch(f, {nv, 1, 1}, {512, 1, 1}, 0, c.s, dq->p(), dg->p(), db->p(), dz->p(), dwn->p(), out->p(), xq->p(), xd->p(), nk, scale, eps, nv,
                    ch, s);
    };
    k.run = [&c, &k, out, states, &state0](hip::Function f) {
        (*states)[0].up(state0);
        out->fill(0xff);
        k.call(f, 0);
        c.sync();
        std::vector<float> o = out->down<float>(static_cast<std::size_t>(dinner));
        const auto st = (*states)[0].down<float>(state0.size());
        o.insert(o.end(), st.begin(), st.end());
        return o;
    };
    k.verify = [&qkv, &g, &beta, &z, &wn, &state0](const std::vector<float>& got) {
        // delta rule, one row, in double; then gated RMSNorm with silu(z)
        std::vector<double> S(state0.begin(), state0.end()), o(static_cast<std::size_t>(dinner));
        for (int h = 0; h < nv; ++h) {
            const int kh = h % nk;
            const float* q = qkv.data() + static_cast<std::size_t>(kh) * dk;
            const float* kk = qkv.data() + static_cast<std::size_t>(nk + kh) * dk;
            const float* v = qkv.data() + static_cast<std::size_t>(2 * nk) * dk + static_cast<std::size_t>(h) * dv;
            double* Sh = S.data() + static_cast<std::size_t>(h) * dk * dv;
            const double decay = std::exp(static_cast<double>(g[static_cast<std::size_t>(h)])), b = beta[static_cast<std::size_t>(h)];
            for (int i = 0; i < dk * dv; ++i) Sh[i] *= decay;
            for (int j = 0; j < dv; ++j) {
                double sk = 0;
                for (int i = 0; i < dk; ++i) sk += Sh[i * dv + j] * kk[i];
                const double delta = (v[j] - sk) * b;
                double acc = 0;
                for (int i = 0; i < dk; ++i) {
                    Sh[i * dv + j] += kk[i] * delta;
                    acc += Sh[i * dv + j] * q[i];
                }
                o[static_cast<std::size_t>(h) * dv + j] = acc * scale;
            }
        }
        std::vector<double> ref(static_cast<std::size_t>(dinner) + S.size());
        for (int h = 0; h < nv; ++h) {
            const std::size_t b0 = static_cast<std::size_t>(h) * dv;
            double ss = 0;
            for (int j = 0; j < dv; ++j) ss += o[b0 + j] * o[b0 + j];
            const double r = 1.0 / std::sqrt(ss / dv + eps);
            for (int j = 0; j < dv; ++j) {
                const double zz = z[b0 + j];
                ref[b0 + j] = o[b0 + j] * r * wn[static_cast<std::size_t>(j)] * (zz / (1.0 + std::exp(-zz)));
            }
        }
        std::copy(S.begin(), S.end(), ref.begin() + dinner);
        // out: 1e-5 + 1e-4 |ref| (test_gdn cmpTolRel "gdn_step_norm out vs CPU"); state: 1e-4 of the state's rms (tolRms)
        std::vector<double> sc(ref.size());
        double rms = 0;
        for (std::size_t i = dinner; i < ref.size(); ++i) rms += ref[i] * ref[i];
        rms = std::sqrt(rms / static_cast<double>(S.size())) + 1e-30;
        for (std::size_t i = 0; i < ref.size(); ++i) sc[i] = i < static_cast<std::size_t>(dinner) ? std::fabs(ref[i]) : rms;
        return cmpTol("out + state vs CPU delta rule + gated norm", got, ref, sc, 1e-4, 1e-5);
    };
    runCell(e, k);
}

// ---------------------------------------------------------------- fdq (v0251-a3port): in-object pair vs fused A/B
// A = the shipped path of an MXFP4 dequant choice on the 8060S: dequant_f16_mxfp4 into an f16 scratch, then
// gemm_c<i>_f16 on it (i = the tuned config of the shape on this machine: Swift c2, Ornith 512 x 2048 c1;
// %LOCALAPPDATA%\whirl\tune4-*-gfx1151r2.txt bucket 1); B = gemmfq_<v>_mxfp4 on the raw weights. B must be bitwise == A
// on the full output, then ABBA pairs in one process (Bench::runAB). Rows: --fdq-n (default 1024 1280 2048 4096: the
// threshold, a tail forward, the Swift forward, the MoE forward / WHIRL_PREFILL_CHUNK=4096), slots --fdq-v (default all
// in the object). Weights: Swift blk.0 ffn_gate / ffn_down (--mx), Ornith blk.0 ffn_gate_shexp (--moemx, MXFP4 512 x
// 2048); without models synthetic MXFP4 at the Swift shapes.
void benchFdq(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "fdq";
    if (c.mod.arch() != hip::Arch::gfx1151) {
        c.rep.skip("fdq", "bench fdq", "gemmfq exists only in the gfx1151 code object");
        return;
    }
    const int ti = static_cast<int>(QType::mxfp4);
    const hip::Function dq = c.k.dequant_f16[ti];
    // B kernels: the product slots (kGemmFqNames), plus the v0252-8sbal grouped-raster prototypes (kt.h kFqProto) when
    // --fdq-v names them (never by default: the default rows stay the shipped slots)
    struct FqB {
        std::string name;
        wk::GemmCfg g;
    };
    std::vector<FqB> cand;
    for (std::size_t fi = 0; fi < wk::kGemmFqCfgs.size(); ++fi) cand.push_back({wk::kGemmFqNames[fi], wk::kGemmFqCfgs[fi]});
    if (!e.o.fdq_v.empty())
        for (const FqProto& pv : kFqProto) cand.push_back({pv.name, wk::kGemmFqCfgs[static_cast<std::size_t>(pv.base)]});
    std::vector<FqB> slots;
    for (const FqB& cb : cand) {
        const std::string& v = cb.name;
        if (!e.o.fdq_v.empty() && std::find(e.o.fdq_v.begin(), e.o.fdq_v.end(), v) == e.o.fdq_v.end()) continue;
        if (!c.fnOpt("gemmfq_" + v + "_mxfp4")) {
            Result r;
            r.name = "bench fdq: gemmfq_" + v + "_mxfp4 not in this code object";
            r.pass = false;  // a missing B is a failure, never a silent skip (the family exists to time it)
            c.rep.add(r);
            std::printf("   fdq: gemmfq_%s_mxfp4 not in this code object (FAIL)\n", v.c_str());
            continue;
        }
        slots.push_back(cb);
    }
    for (const std::string& v : e.o.fdq_v) {  // a name that is neither a slot nor a prototype is a usage error, not a skip
        bool known = false;
        for (const FqB& cb : cand) known = known || cb.name == v;
        if (!known) {
            Result r;
            r.name = "bench fdq: --fdq-v " + v + " is neither a gemmfq slot nor a kt.h kFqProto prototype";
            r.pass = false;
            c.rep.add(r);
            std::printf("   fdq: unknown --fdq-v %s (FAIL)\n", v.c_str());
        }
    }
    if (!dq || slots.empty()) {
        if (!dq) c.rep.skip("fdq", "bench fdq", "no dequant_f16_mxfp4 in this code object");
        return;
    }
    const std::vector<int> ns = !e.o.fdq_n.empty() ? e.o.fdq_n : std::vector<int>{1024, 1280, 2048, 4096};
    struct FqW {
        std::string label, tensor;
        HostMat m;
        int a_cfg;  // gemm_c<i>_f16 of the shipped pair
    };
    std::vector<FqW> ws;
    {
        const Weights w = denseWeights(c, {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"});
        for (const auto& [tn, m] : w.mats)
            if (m.type == QType::mxfp4) ws.push_back({w.label, tn, m, 2});
        if (const whirl::gguf::File* f = c.open(c.models.moemx); f && f->tensor("blk.0.ffn_gate_shexp.weight")) {
            HostMat m = loadMat(*f, "blk.0.ffn_gate_shexp.weight");
            if (m.type == QType::mxfp4) ws.push_back({"ornith", "blk.0.ffn_gate_shexp.weight", m, 1});
            // v0252-8sbal: with prototypes named, also Ornith's K 2048 / 4096 dense shapes (qkv 8192 x 2048, ssm_out
            // 2048 x 4096: 60 % of the probe in the P1a bench, research\b8s s4.1); the pair is the c2 one (tuned c1/c2
            // there is not known for these shapes: the A side only anchors the ratio, the variants compare B to B)
            bool proto = false;
            for (const FqProto& pv : kFqProto)
                proto = proto || std::find(e.o.fdq_v.begin(), e.o.fdq_v.end(), std::string(pv.name)) != e.o.fdq_v.end();
            for (const char* tn : {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"})
                if (proto && f->tensor(tn)) {
                    HostMat mo = loadMat(*f, tn);
                    if (mo.type == QType::mxfp4) ws.push_back({"ornith", tn, mo, 2});
                }
        }
    }
    for (const FqW& fw : ws) {
        const HostMat& m = fw.m;
        const int ncols = m.ncols, nrows = m.nrows;
        if (ncols % 256 != 0 || m.row_bytes % 8 != 0) continue;
        const hip::Function ga = c.k.gemmc[fw.a_cfg][static_cast<int>(QType::f16)];
        if (!ga) {
            c.rep.skip("fdq", "bench fdq " + fw.label, "no gemm_c" + std::to_string(fw.a_cfg) + "_f16");
            continue;
        }
        const DevCopies wc = upload(e, m.data);
        const std::uint64_t rb = m.row_bytes;
        auto w16 = std::make_shared<Buf>(static_cast<std::size_t>(nrows) * ncols * 2);
        const std::uint64_t groups = static_cast<std::uint64_t>(ncols / 8) * nrows;
        const auto& ac = wk::kGemmCfgs[static_cast<std::size_t>(fw.a_cfg)];
        const std::string a_name = "dequant_f16_mxfp4+gemm_c" + std::to_string(fw.a_cfg) + "_f16";
        const int cr = std::min(nrows, 64), ct = 8;
        for (const int n : ns) {
            if (n < 1) continue;
            const std::vector<float> x = c.randn(static_cast<std::size_t>(n) * ncols);
            std::vector<std::uint16_t> xh(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) xh[i] = f2h(x[i]);
            Buf x16(xh), y(static_cast<std::size_t>(n) * nrows * 4);
            for (const FqB& sb : slots) {
                const wk::GemmCfg g = sb.g;
                const hip::Function fb = c.fnOpt(std::string("gemmfq_") + sb.name + "_mxfp4");
                Cell k;
                // the cell names the B slot too: the A row of each slot's cell is its own pair measurement
                k.ci = e.info("fdq", a_name, fw.label + "." + shortName(fw.tensor) + ".n" + std::to_string(n) + "." + sb.name,
                              shapeStr(nrows, ncols));
                k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
                k.ci.flops = 2.0 * n * nrows * ncols;
                k.kernel = a_name;
                k.kernel_b = std::string("gemmfq_") + sb.name + "_mxfp4";
                k.fa = ga;
                k.call = [&c, &wc, &x16, &y, w16, dq, ac, groups, rb, ncols, nrows, n](hip::Function f, std::uint64_t r) {
                    hip::launch(dq, {static_cast<unsigned>(std::min<std::uint64_t>((groups + 255) / 256, 65535)), 1, 1}, {256, 1, 1}, 0, c.s, wc.at(r),
                                rb, w16->p(), ncols, nrows);
                    hip::launch(f, {cdiv(n, ac.bn), cdiv(nrows, ac.bm), 1}, {static_cast<unsigned>(ac.nth), 1, 1}, 0, c.s, w16->p(),
                                static_cast<std::uint64_t>(ncols) * 2, x16.p(), y.p(), ncols, nrows, n, 0);
                };
                k.call_b = [&c, &wc, &x16, &y, fb, g, rb, ncols, nrows, n](std::uint64_t r) {
                    hip::launch(fb, {cdiv(n, g.bn), cdiv(nrows, g.bm), 1}, {static_cast<unsigned>(g.nth), 1, 1}, 0, c.s, wc.at(r), rb, x16.p(), y.p(),
                                ncols, nrows, n, 0);
                };
                k.run = [&c, &k, &y, n, nrows, cr, ct](hip::Function f) {
                    y.fill(0xff);
                    k.call(f, 0);
                    c.sync();
                    const auto all = y.down<float>(static_cast<std::size_t>(n) * nrows);
                    std::vector<float> got;
                    for (int t = 0; t < ct && t < n; ++t)
                        got.insert(got.end(), all.begin() + static_cast<std::ptrdiff_t>(t) * nrows,
                                   all.begin() + static_cast<std::ptrdiff_t>(t) * nrows + cr);
                    return got;
                };
                k.verify = [&m, &xh, cr, ct, ncols, n](const std::vector<float>& got) {
                    const int tt = std::min(ct, n);
                    std::vector<float> wf(static_cast<std::size_t>(cr) * ncols);
                    std::vector<std::uint16_t> wh(static_cast<std::size_t>(ncols));
                    for (int r = 0; r < cr; ++r) {
                        ref::dequantRowF16(m.type, m.data.data() + static_cast<std::size_t>(r) * m.row_bytes, ncols, wh.data());
                        for (int q = 0; q < ncols; ++q) wf[static_cast<std::size_t>(r) * ncols + q] = h2f(wh[static_cast<std::size_t>(q)]);
                    }
                    std::vector<float> xf(static_cast<std::size_t>(tt) * ncols);
                    for (std::size_t i = 0; i < xf.size(); ++i) xf[i] = h2f(xh[i]);
                    std::vector<double> ry, rs;
                    ref::gemvF64(wf, cr, ncols, xf.data(), tt, ncols, ry, rs);
                    return cmpTol("vs CPU (" + std::to_string(cr) + " rows x " + std::to_string(tt) + " tokens)", got, ry, rs, 1e-4, 1e-6);
                };
                k.bitwise_b = [&c, &k, &y, n, nrows]() -> std::pair<std::size_t, std::size_t> {
                    const std::size_t cnt = static_cast<std::size_t>(n) * nrows;
                    y.fill(0xff);
                    k.call(k.fa, 0);
                    c.sync();
                    const std::vector<float> ya = y.down<float>(cnt);
                    y.fill(0x7f);  // a different fill: an output B never writes cannot match A by accident
                    k.call_b(0);
                    c.sync();
                    const std::vector<float> yb = y.down<float>(cnt);
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < cnt; ++i) bad += std::memcmp(&ya[i], &yb[i], 4) != 0;
                    return {cnt, bad};
                };
                runCell(e, k);
            }
        }
    }
}

// ---------------------------------------------------------------- fdq8 (v0252-qwen4-8sdfq8 round 2, PLAN V1-174)
// In-object A/B per dense Q8_0 prefill shape that GemmFlags::fq8_dense (WHIRL_DENSE_FQ8) can route on the 8060S: A = the
// shipped dequant choice, dequant_f16_q8_0 into an f16 scratch then gemm_c2_f16 (RGP 876b: every one of these 121 calls is
// c2); B = gemmfq8_<v>_q8_0 on the raw Q8_0 weights (c2g8x = the WHIRL_DENSE_FQ8=1 kernel, c2, t2). B must be bitwise == A
// on the full output first (the kernel identity), then ABBA pairs in one process (Bench::runAB) with the geometric mean
// of the paired ratios and its 95 % interval. Shapes (Qwen4-35B-A3B, synthetic Q8_0 blocks: the time does not depend on
// the values): HC down_inject 260 x K 8192, shared-expert gate / up and attention k / v 512 x K 2048, shared-expert down
// 2048 x K 512. Rows --fdq-n (default 2048 4096 8192: a 2k prompt, the 8k forward at WHIRL_PREFILL_CHUNK 4096, one 8k
// forward), kernels --fdq-v (c2g8x, c2, t2; default all three).
void benchFdq8(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "fdq8";
    if (c.mod.arch() != hip::Arch::gfx1151) {
        c.rep.skip("fdq8", "bench fdq8", "gemmfq8 exists only in the gfx1151 code object");
        return;
    }
    const int ti = static_cast<int>(QType::q8_0);
    const hip::Function dq = c.k.dequant_f16[ti];
    // round 3: --fdq-a picks A's gemm config (the shape's tuned dequant choice; RGP: HC down at 1024 rows takes c7)
    const int acfg = e.o.fdq_a;
    if (acfg < 0 || static_cast<std::size_t>(acfg) >= wk::kGemmCfgs.size()) {
        Result r;
        r.name = "bench fdq8: --fdq-a " + std::to_string(acfg) + " is not a kGemmCfgs index";
        r.pass = false;
        c.rep.add(r);
        return;
    }
    const hip::Function ga = c.k.gemmc[static_cast<std::size_t>(acfg)][static_cast<int>(QType::f16)];
    if (!dq || !ga) {
        c.rep.skip("fdq8", "bench fdq8", "no dequant_f16_q8_0 / gemm_c" + std::to_string(acfg) + "_f16 in this code object");
        return;
    }
    struct Fq8B {
        std::string v;
        wk::GemmCfg g;
    };
    const Fq8B all_b[] = {{"c2g8x", wk::kGemmFqCfgs[0]}, {"c2", wk::kGemmFqCfgs[0]}, {"t2", wk::kGemmFqCfgs[1]}};
    std::vector<Fq8B> bs;
    for (const Fq8B& b : all_b)
        if (e.o.fdq_v.empty() || std::find(e.o.fdq_v.begin(), e.o.fdq_v.end(), b.v) != e.o.fdq_v.end()) bs.push_back(b);
    for (const std::string& v : e.o.fdq_v) {
        bool known = false;
        for (const Fq8B& b : all_b) known = known || b.v == v;
        if (!known) {
            Result r;
            r.name = "bench fdq8: --fdq-v " + v + " is not one of c2g8x / c2 / t2";
            r.pass = false;
            c.rep.add(r);
        }
    }
    struct Shape {
        const char* label;
        int nrows, ncols;
    };
    const Shape shapes[] = {{"hc_down_inject", 260, 8192}, {"shexp_gu_attn_kv", 512, 2048}, {"shexp_down", 2048, 512}};
    const std::vector<int> ns = !e.o.fdq_n.empty() ? e.o.fdq_n : std::vector<int>{2048, 4096, 8192};
    const auto& ac = wk::kGemmCfgs[static_cast<std::size_t>(acfg)];
    const std::string a_name = "dequant_f16_q8_0+gemm_c" + std::to_string(acfg) + "_f16";
    for (const Shape& sh : shapes) {
        const int nrows = sh.nrows, ncols = sh.ncols;
        const HostMat m = randomMat(c, QType::q8_0, nrows, ncols);
        const DevCopies wc = upload(e, m.data);
        const std::uint64_t rb = m.row_bytes;
        auto w16 = std::make_shared<Buf>(static_cast<std::size_t>(nrows) * ncols * 2);
        const std::uint64_t groups = static_cast<std::uint64_t>(ncols / 8) * nrows;
        const int cr = std::min(nrows, 64), ct = 8;
        for (const int n : ns) {
            if (n < 1) continue;
            const std::vector<float> x = c.randn(static_cast<std::size_t>(n) * ncols);
            std::vector<std::uint16_t> xh(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) xh[i] = f2h(x[i]);
            Buf x16(xh), y(static_cast<std::size_t>(n) * nrows * 4);
            for (const Fq8B& sb : bs) {
                const std::string bname = "gemmfq8_" + sb.v + "_q8_0";
                const hip::Function fb = c.fnOpt(bname);
                if (!fb) {
                    Result r;
                    r.name = "bench fdq8: " + bname + " not in this code object";
                    r.pass = false;  // a missing B is a failure, never a silent skip (the family exists to time it)
                    c.rep.add(r);
                    continue;
                }
                const wk::GemmCfg g = sb.g;
                Cell k;
                k.ci = e.info("fdq8", a_name, std::string(sh.label) + ".n" + std::to_string(n) + "." + sb.v, shapeStr(nrows, ncols));
                k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
                k.ci.flops = 2.0 * n * nrows * ncols;
                k.kernel = a_name;
                k.kernel_b = bname;
                k.geo = true;
                k.fa = ga;
                k.call = [&c, &wc, &x16, &y, w16, dq, ac, groups, rb, ncols, nrows, n](hip::Function f, std::uint64_t r) {
                    hip::launch(dq, {static_cast<unsigned>(std::min<std::uint64_t>((groups + 255) / 256, 65535)), 1, 1}, {256, 1, 1}, 0, c.s, wc.at(r),
                                rb, w16->p(), ncols, nrows);
                    hip::launch(f, {cdiv(n, ac.bn), cdiv(nrows, ac.bm), 1}, {static_cast<unsigned>(ac.nth), 1, 1}, 0, c.s, w16->p(),
                                static_cast<std::uint64_t>(ncols) * 2, x16.p(), y.p(), ncols, nrows, n, 0);
                };
                k.call_b = [&c, &wc, &x16, &y, fb, g, rb, ncols, nrows, n](std::uint64_t r) {
                    hip::launch(fb, {cdiv(n, g.bn), cdiv(nrows, g.bm), 1}, {static_cast<unsigned>(g.nth), 1, 1}, 0, c.s, wc.at(r), rb, x16.p(), y.p(),
                                ncols, nrows, n, 0);
                };
                k.run = [&c, &k, &y, n, nrows, cr, ct](hip::Function f) {
                    y.fill(0xff);
                    k.call(f, 0);
                    c.sync();
                    const auto yall = y.down<float>(static_cast<std::size_t>(n) * nrows);
                    std::vector<float> got;
                    for (int t = 0; t < ct && t < n; ++t)
                        got.insert(got.end(), yall.begin() + static_cast<std::ptrdiff_t>(t) * nrows,
                                   yall.begin() + static_cast<std::ptrdiff_t>(t) * nrows + cr);
                    return got;
                };
                k.verify = [&m, &xh, cr, ct, ncols, n](const std::vector<float>& got) {
                    const int tt = std::min(ct, n);
                    std::vector<float> wf(static_cast<std::size_t>(cr) * ncols);
                    std::vector<std::uint16_t> wh(static_cast<std::size_t>(ncols));
                    for (int r = 0; r < cr; ++r) {
                        ref::dequantRowF16(m.type, m.data.data() + static_cast<std::size_t>(r) * m.row_bytes, ncols, wh.data());
                        for (int q = 0; q < ncols; ++q) wf[static_cast<std::size_t>(r) * ncols + q] = h2f(wh[static_cast<std::size_t>(q)]);
                    }
                    std::vector<float> xf(static_cast<std::size_t>(tt) * ncols);
                    for (std::size_t i = 0; i < xf.size(); ++i) xf[i] = h2f(xh[i]);
                    std::vector<double> ry, rs;
                    ref::gemvF64(wf, cr, ncols, xf.data(), tt, ncols, ry, rs);
                    return cmpTol("vs CPU (" + std::to_string(cr) + " rows x " + std::to_string(tt) + " tokens)", got, ry, rs, 1e-4, 1e-6);
                };
                k.bitwise_b = [&c, &k, &y, n, nrows]() -> std::pair<std::size_t, std::size_t> {
                    const std::size_t cnt = static_cast<std::size_t>(n) * nrows;
                    y.fill(0xff);
                    k.call(k.fa, 0);
                    c.sync();
                    const std::vector<float> ya = y.down<float>(cnt);
                    y.fill(0x7f);  // a different fill: an output B never writes cannot match A by accident
                    k.call_b(0);
                    c.sync();
                    const std::vector<float> yb = y.down<float>(cnt);
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < cnt; ++i) bad += std::memcmp(&ya[i], &yb[i], 4) != 0;
                    return {cnt, bad};
                };
                runCell(e, k);
            }
        }
    }
}

// ---------------------------------------------------------------- ws4r (v0252-ws4r97, PLAN V1-87 phase 1)
// In-object A/B (gfx1201): A = the shipped attn_wsplit1[_q8] (rows * 6 <= 16 columns) / attn_wsplit2[_q8] (<= 32), B =
// attn_ws4r1[b][_q8] / attn_ws4r2[b][_q8] (kernels/attn_ws4r.hip) on the same arguments: Swift 24 / 4 heads, hd 256, one
// group of R rows at consecutive positions ending at L - 1, 64 splits (kFdMaxSplits: the R9700 decode grid), page tables
// rotated over disjoint pool regions (copies past the 64 MB Infinity Cache). B's partials (m, l, acc) bitwise == A's
// first (both written over the same fill), then ABBA pairs; bytes = the KV bytes read once (L x 4 kv heads x row, + q8 scales).
// Cells: kv q8 / f16 x L (WHIRL_KT_WS4R_L, default 2048 32768 65536 131072; --quick 2048 32768) x rows 1 / 2 / 4
// (WHIRL_KT_WS4R_ROWS) x B in {plain, b}. Values: N(0, 1) f16 (f16 KV); random int8 -127..127 and f16 scales 2^-9..2^-6 (q8).
std::vector<int> ws4rEnvList(const char* name, std::vector<int> def) {
    if (const char* s = std::getenv(name)) {
        std::vector<int> v;
        for (const char* p = s; *p;) {
            v.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
        if (!v.empty()) return v;
    }
    return def;
}

void benchWs4r(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "ws4r";
    using namespace at;
    if (!c.fnOpt("attn_ws4r1_q8") || !c.fnOpt("attn_wsplit1_q8")) {
        c.rep.skip("ws4r", "bench attn_ws4r", "kernel not in this code object");
        return;
    }
    const std::vector<int> lens = ws4rEnvList("WHIRL_KT_WS4R_L", c.quick ? std::vector<int>{2048, 32768} : std::vector<int>{2048, 32768, 65536, 131072});
    const std::vector<int> rowsets = ws4rEnvList("WHIRL_KT_WS4R_ROWS", {1, 2, 4});
    const int ns = wk::kFdMaxSplits, grp = heads / nkv;
    for (const bool q8 : {true, false}) {
        const std::size_t ebytes = q8 ? 1 : 2;  // K / V element bytes
        std::uint64_t max_pages = 0;
        for (int L : lens) {
            const std::uint64_t pg = static_cast<std::uint64_t>(cdiv(L, wk::kKvPage));
            const int R = rotationCopies(pg * wk::kKvPage * row * ebytes * 2, e.target, e.o.rot_cap);
            max_pages = std::max<std::uint64_t>(max_pages, pg * static_cast<std::uint64_t>(R));
        }
        const std::size_t pool_el = static_cast<std::size_t>(max_pages) * wk::kKvPage * row;
        constexpr std::size_t kChunk = std::size_t{1} << 22;
        Buf pk(pool_el * ebytes), pv(pool_el * ebytes), psk(q8 ? pool_el / 32 * 2 : 2), psv(q8 ? pool_el / 32 * 2 : 2);
        {
            std::vector<std::uint8_t> ck(kChunk * ebytes), cv(kChunk * ebytes);
            if (q8) {
                for (auto* v : {&ck, &cv})
                    for (auto& b : *v) {
                        const std::uint8_t y = static_cast<std::uint8_t>(c.rng());
                        b = y == 0x80 ? 0x81 : y;
                    }
            } else {
                const auto a = c.randn(kChunk), b = c.randn(kChunk);
                for (std::size_t i = 0; i < kChunk; ++i) {
                    const std::uint16_t x = f2h(a[i]), y = f2h(b[i]);
                    std::memcpy(&ck[i * 2], &x, 2);
                    std::memcpy(&cv[i * 2], &y, 2);
                }
            }
            for (std::size_t off = 0; off < pool_el; off += kChunk) {
                const std::size_t nn = std::min(kChunk, pool_el - off);
                hip::upload(pk.p() + off * ebytes, ck.data(), nn * ebytes);
                hip::upload(pv.p() + off * ebytes, cv.data(), nn * ebytes);
            }
            if (q8) {
                std::vector<std::uint16_t> s(kChunk / 32);
                for (auto& y : s) {
                    const std::uint32_t r = static_cast<std::uint32_t>(c.rng());
                    y = static_cast<std::uint16_t>(((6 + r % 4) << 10) | ((r >> 8) & 0x3ffu));
                }
                for (std::size_t off = 0; off < pool_el / 32; off += kChunk / 32) {
                    const std::size_t nn = std::min(kChunk / 32, pool_el / 32 - off);
                    hip::upload(psk.p() + off * 2, s.data(), nn * 2);
                    hip::upload(psv.p() + off * 2, s.data(), nn * 2);
                }
            }
            hip::sync();
        }
        const std::vector<float> q = c.randn(static_cast<std::size_t>(8) * heads * qstride);
        auto dq = std::make_shared<Buf>(q);
        for (const int L : lens) {
            const int pages = static_cast<int>(cdiv(L, wk::kKvPage));
            const std::uint64_t region_bytes = static_cast<std::uint64_t>(pages) * wk::kKvPage * row * ebytes * 2;
            const int RC = rotationCopies(region_bytes, e.target, e.o.rot_cap);
            std::vector<int> ptab(static_cast<std::size_t>(RC) * pages);
            for (int r = 0; r < RC; ++r) {
                std::vector<int> perm(static_cast<std::size_t>(pages));
                std::iota(perm.begin(), perm.end(), r * pages);
                std::shuffle(perm.begin(), perm.end(), c.rng);
                std::copy(perm.begin(), perm.end(), ptab.begin() + static_cast<std::ptrdiff_t>(r) * pages);
            }
            auto dpt = std::make_shared<Buf>(ptab);
            for (const int R : rowsets) {
                if (R < 1 || R * grp > 32 || R > L) continue;
                std::vector<int> pos;
                for (int r = L - R; r < L; ++r) pos.push_back(r);
                auto dpos = std::make_shared<Buf>(pos);
                auto ml = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns * heads * 2 * 4);
                auto acc = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns * heads * hd * 4);
                const bool two = R * grp > 16;
                const std::string sfx = q8 ? "_q8" : "";
                const std::string na = std::string(two ? "attn_wsplit2" : "attn_wsplit1") + sfx;
                const hip::Function fa = c.fnOpt(na);
                if (!fa) continue;
                const DevPtr kp = pk.p(), vp = pv.p(), skp = q8 ? psk.p() : DevPtr{0}, svp = q8 ? psv.p() : DevPtr{0}, qp = dq->p();
                auto launch = [&c, dpt, dpos, ml, acc, kp, vp, skp, svp, qp, pages, R, ns](hip::Function f, std::uint64_t r) {
                    wk::KvArgs a{};
                    a.k = kp;
                    a.v = vp;
                    a.ks = skp;
                    a.vs = svp;
                    a.ptab = dpt->p() + (r % (dpt->bytes() / 4 / static_cast<std::size_t>(pages))) * static_cast<std::uint64_t>(pages) * 4;
                    wk::AwGroups g{};
                    g.first[0] = 0;
                    g.count[0] = R;
                    hip::launch(f, {nkv, static_cast<unsigned>(ns), 1}, {128, 1, 1}, 0, c.s, qp, a, ml->p(), acc->p(), heads, nkv, qstride, dpos->p(), scale,
                                DevPtr{0}, g);
                };
                for (const char* var : {"", "b"}) {
                    const std::string nb = std::string(two ? "attn_ws4r2" : "attn_ws4r1") + var + sfx;
                    const hip::Function fb = c.fnOpt(nb);
                    if (!fb) continue;
                    Cell k;
                    const std::string cell = std::string("swift.") + (q8 ? "q8" : "f16") + "kv.L" + std::to_string(L) + ".rows" + std::to_string(R);
                    k.ci = e.info("ws4r", na, cell, "heads24_kv4_hd256_L" + std::to_string(L) + "_rows" + std::to_string(R));
                    k.ci.settings = e.settings(region_bytes * static_cast<std::uint64_t>(RC), RC) + (q8 ? ";kv=q8;kv_values=random_int8" : ";kv=f16;kv_values=randn");
                    k.ci.bytes = static_cast<double>(L) * row * static_cast<double>(ebytes) * 2 + (q8 ? static_cast<double>(L) * row / 32 * 2 * 2 : 0.0);
                    k.kernel = na;
                    k.fa = fa;
                    k.kernel_b = nb;
                    k.call = [launch](hip::Function f, std::uint64_t r) { launch(f, r); };
                    k.call_b = [launch, fb](std::uint64_t r) { launch(fb, r); };
                    k.bitwise_b = [&c, launch, fa, fb, ml, acc, R, ns]() {
                        const std::size_t nml = static_cast<std::size_t>(R) * ns * heads * 2, nacc = static_cast<std::size_t>(R) * ns * heads * hd;
                        auto once = [&](hip::Function f) {
                            ml->fill(0x7f);
                            acc->fill(0x7f);
                            launch(f, 0);
                            c.sync();
                            return std::make_pair(ml->down<float>(nml), acc->down<float>(nacc));
                        };
                        const auto a = once(fa), b = once(fb);
                        std::size_t bad = 0;
                        for (std::size_t i = 0; i < nml; ++i) bad += std::memcmp(&a.first[i], &b.first[i], 4) != 0;
                        for (std::size_t i = 0; i < nacc; ++i) bad += std::memcmp(&a.second[i], &b.second[i], 4) != 0;
                        return std::make_pair(nml + nacc, bad);
                    };
                    runCellInObject(e, k);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- lsplit (v0252-l2split, PLAN V1-88)
// In-object A/B (gfx1201) of the decode / verify attention SPLIT COUNT: the same shipped kernel (q8: attn_ws4r1b_q8 /
// attn_ws4r2b_q8, f16: attn_ws4r1 / attn_ws4r2 - the device profile's attn_ws4r rows) followed by attn_combine, A = today's
// grid (64 splits, kFdMaxSplits) and combine over 64 partials, B = the machine-fill grid of `blocks` blocks: split =
// min(64, max(2, blocks / n_kv)) (ops::lsplitCount, kept in step by hand: the kernel test does not link ops) and combine over
// that many. Shapes: Swift 24 / 4 heads q8 and f16, Ornith 16 / 2 heads f16 (hd 256); one group of R rows at consecutive
// positions ending at L - 1 (rows: Swift 1 / 4 = draft row / 4-row verify, Ornith 1 / 2), page tables rotated over disjoint
// pool regions. Check before timing (another split = another f32 combine order, never bitwise): every combined output value
// |B - A| <= 1e-2 * rms(A) + 1e-4 (the attn family's CPU tolerance is 1e-2 of the term sum + 1e-4; B and A each carry it)
// - a failing cell writes no timing row and is a FAIL. bytes = the KV bytes read once (L x n_kv x hd x 2, + q8 scales).
// Env: WHIRL_KT_LSPLIT_L (default 2048 8192 32768 131072; --quick 2048 32768), WHIRL_KT_LSPLIT_BLOCKS (default 32 64 128),
// WHIRL_KT_LSPLIT_SHAPES (default swq8,orf16 - the product cells: Swift balance q8h, Ornith balance f16; swf16 on request).
// WHIRL_KT_LSPLIT_MUT=1: the check's B run combines only the first half of its splits (a planted wrong combine): every cell
// must FAIL its tolerance row (proves the check is not vacuous; the kt job's case "mut").
void benchLsplit(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "lsplit";
    if (!c.fnOpt("attn_ws4r1b_q8") || !c.fnOpt("attn_ws4r1") || !c.k.attn_combine) {
        c.rep.skip("lsplit", "bench attn_ws4r split count", "kernel not in this code object");
        return;
    }
    const std::vector<int> lens = ws4rEnvList("WHIRL_KT_LSPLIT_L", c.quick ? std::vector<int>{2048, 32768} : std::vector<int>{2048, 8192, 32768, 131072});
    const std::vector<int> blocks = ws4rEnvList("WHIRL_KT_LSPLIT_BLOCKS", {32, 64, 128});
    std::string shapes = "swq8,orf16";
    if (const char* s = std::getenv("WHIRL_KT_LSPLIT_SHAPES")) shapes = s;
    const bool mut = std::getenv("WHIRL_KT_LSPLIT_MUT") != nullptr;
    constexpr int hd = 256, ns_a = wk::kFdMaxSplits;
    struct Shape {
        const char* tag;
        const char* model;
        int heads, nkv;
        bool q8;
        std::vector<int> rowsets;
    };
    const Shape all[] = {{"swq8", "swift", 24, 4, true, {1, 4}}, {"swf16", "swift", 24, 4, false, {1, 4}}, {"orf16", "ornith", 16, 2, false, {1, 2}}};
    for (const Shape& sh : all) {
        if (shapes.find(sh.tag) == std::string::npos) continue;
        const int heads = sh.heads, nkv = sh.nkv, row = nkv * hd, qstride = 2 * hd, grp = heads / nkv;
        const bool q8 = sh.q8;
        const std::size_t ebytes = q8 ? 1 : 2;
        std::uint64_t max_pages = 0;
        for (int L : lens) {
            const std::uint64_t pg = static_cast<std::uint64_t>(cdiv(L, wk::kKvPage));
            const int R = rotationCopies(pg * wk::kKvPage * row * ebytes * 2, e.target, e.o.rot_cap);
            max_pages = std::max<std::uint64_t>(max_pages, pg * static_cast<std::uint64_t>(R));
        }
        const std::size_t pool_el = static_cast<std::size_t>(max_pages) * wk::kKvPage * row;
        constexpr std::size_t kChunk = std::size_t{1} << 22;
        Buf pk(pool_el * ebytes), pv(pool_el * ebytes), psk(q8 ? pool_el / 32 * 2 : 2), psv(q8 ? pool_el / 32 * 2 : 2);
        {
            std::vector<std::uint8_t> ck(kChunk * ebytes), cv(kChunk * ebytes);
            if (q8) {
                for (auto* v : {&ck, &cv})
                    for (auto& b : *v) {
                        const std::uint8_t y = static_cast<std::uint8_t>(c.rng());
                        b = y == 0x80 ? 0x81 : y;
                    }
            } else {
                const auto a = c.randn(kChunk), b = c.randn(kChunk);
                for (std::size_t i = 0; i < kChunk; ++i) {
                    const std::uint16_t x = f2h(a[i]), y = f2h(b[i]);
                    std::memcpy(&ck[i * 2], &x, 2);
                    std::memcpy(&cv[i * 2], &y, 2);
                }
            }
            for (std::size_t off = 0; off < pool_el; off += kChunk) {
                const std::size_t nn = std::min(kChunk, pool_el - off);
                hip::upload(pk.p() + off * ebytes, ck.data(), nn * ebytes);
                hip::upload(pv.p() + off * ebytes, cv.data(), nn * ebytes);
            }
            if (q8) {
                std::vector<std::uint16_t> s(kChunk / 32);
                for (auto& y : s) {
                    const std::uint32_t r = static_cast<std::uint32_t>(c.rng());
                    y = static_cast<std::uint16_t>(((6 + r % 4) << 10) | ((r >> 8) & 0x3ffu));
                }
                for (std::size_t off = 0; off < pool_el / 32; off += kChunk / 32) {
                    const std::size_t nn = std::min(kChunk / 32, pool_el / 32 - off);
                    hip::upload(psk.p() + off * 2, s.data(), nn * 2);
                    hip::upload(psv.p() + off * 2, s.data(), nn * 2);
                }
            }
            hip::sync();
        }
        const std::vector<float> q = c.randn(static_cast<std::size_t>(8) * heads * qstride);
        auto dq = std::make_shared<Buf>(q);
        for (const int L : lens) {
            const int pages = static_cast<int>(cdiv(L, wk::kKvPage));
            const std::uint64_t region_bytes = static_cast<std::uint64_t>(pages) * wk::kKvPage * row * ebytes * 2;
            const int RC = rotationCopies(region_bytes, e.target, e.o.rot_cap);
            std::vector<int> ptab(static_cast<std::size_t>(RC) * pages);
            for (int r = 0; r < RC; ++r) {
                std::vector<int> perm(static_cast<std::size_t>(pages));
                std::iota(perm.begin(), perm.end(), r * pages);
                std::shuffle(perm.begin(), perm.end(), c.rng);
                std::copy(perm.begin(), perm.end(), ptab.begin() + static_cast<std::ptrdiff_t>(r) * pages);
            }
            auto dpt = std::make_shared<Buf>(ptab);
            const int ns_today = std::min(ns_a, static_cast<int>(cdiv(L, wk::kFdChunk)));
            for (const int R : sh.rowsets) {
                if (R < 1 || R * grp > 32 || R > L) continue;
                std::vector<int> pos;
                for (int r = L - R; r < L; ++r) pos.push_back(r);
                auto dpos = std::make_shared<Buf>(pos);
                auto ml = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns_a * heads * 2 * 4);
                auto acc = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns_a * heads * hd * 4);
                auto out = std::make_shared<Buf>(static_cast<std::size_t>(R) * heads * hd * 4);
                const bool two = R * grp > 16;
                const std::string kn_ = std::string(two ? "attn_ws4r2" : "attn_ws4r1") + (q8 ? "b_q8" : "");
                const hip::Function fk = c.fnOpt(kn_);
                if (!fk) continue;
                const hip::Function fc = c.k.attn_combine;
                const DevPtr kp = pk.p(), vp = pv.p(), skp = q8 ? psk.p() : DevPtr{0}, svp = q8 ? psv.p() : DevPtr{0}, qp = dq->p();
                // one decode / verify attention call: the kernel over `ns` splits, then the combine over `nsc` (= ns; the planted
                // mutant of WHIRL_KT_LSPLIT_MUT passes ns / 2)
                auto launch = [&c, dpt, dpos, ml, acc, out, kp, vp, skp, svp, qp, fc, pages, R, heads, nkv, qstride](hip::Function f, int ns, std::uint64_t r,
                                                                                                                     int nsc) {
                    wk::KvArgs a{};
                    a.k = kp;
                    a.v = vp;
                    a.ks = skp;
                    a.vs = svp;
                    a.ptab = dpt->p() + (r % (dpt->bytes() / 4 / static_cast<std::size_t>(pages))) * static_cast<std::uint64_t>(pages) * 4;
                    wk::AwGroups g{};
                    g.first[0] = 0;
                    g.count[0] = R;
                    hip::launch(f, {static_cast<unsigned>(nkv), static_cast<unsigned>(ns), 1}, {128, 1, 1}, 0, c.s, qp, a, ml->p(), acc->p(), heads, nkv,
                                qstride, dpos->p(), at::scale, DevPtr{0}, g);
                    const int hdim = hd;
                    hip::launch(fc, {static_cast<unsigned>(heads), static_cast<unsigned>(R), 1}, {256, 1, 1}, 0, c.s, ml->p(), acc->p(), qp, out->p(), heads,
                                hdim, qstride, nsc);
                };
                for (const int B : blocks) {
                    const int ns_b = std::min(ns_today, std::max(2, B / nkv));
                    Cell k;
                    const std::string cell = std::string(sh.model) + "." + (q8 ? "q8" : "f16") + "kv.L" + std::to_string(L) + ".rows" + std::to_string(R) +
                                             ".blocks" + std::to_string(B);
                    k.ci = e.info("lsplit", kn_, cell,
                                  "heads" + std::to_string(heads) + "_kv" + std::to_string(nkv) + "_hd256_L" + std::to_string(L) + "_rows" + std::to_string(R) +
                                      "_splits" + std::to_string(ns_today) + "to" + std::to_string(ns_b));
                    k.ci.settings = e.settings(region_bytes * static_cast<std::uint64_t>(RC), RC) + (q8 ? ";kv=q8;kv_values=random_int8" : ";kv=f16;kv_values=randn") +
                                    ";split_a=" + std::to_string(ns_today) + ";split_b=" + std::to_string(ns_b) + ";blocks=" + std::to_string(B);
                    k.ci.bytes = static_cast<double>(L) * row * static_cast<double>(ebytes) * 2 + (q8 ? static_cast<double>(L) * row / 32 * 2 * 2 : 0.0);
                    k.ci.launches_per_call = 2;
                    k.kernel = kn_ + "_s" + std::to_string(ns_today);  // kernel + attn_combine over ns_today splits
                    k.fa = fk;
                    k.kernel_b = kn_ + "_s" + std::to_string(ns_b);  // kernel + attn_combine over ns_b splits
                    k.b_rule = "within 1e-2 rms + 1e-4 of";
                    k.call = [launch, ns_today](hip::Function f, std::uint64_t r) { launch(f, ns_today, r, ns_today); };
                    k.call_b = [launch, fk, ns_b](std::uint64_t r) { launch(fk, ns_b, r, ns_b); };
                    k.bitwise_b = [&c, launch, fk, out, ns_today, ns_b, R, heads, mut]() {
                        const std::size_t n = static_cast<std::size_t>(R) * heads * hd;
                        auto once = [&](int ns, int nsc) {
                            out->fill(0x7f);
                            launch(fk, ns, 0, nsc);
                            c.sync();
                            return out->down<float>(n);
                        };
                        const auto a = once(ns_today, ns_today), b = once(ns_b, mut ? ns_b / 2 : ns_b);
                        double ss = 0;
                        for (const float x : a) ss += static_cast<double>(x) * x;
                        const double bound = 1e-2 * std::sqrt(ss / static_cast<double>(n)) + 1e-4;
                        std::size_t bad = 0;
                        for (std::size_t i = 0; i < n; ++i) bad += !(std::fabs(static_cast<double>(b[i]) - a[i]) <= bound);  // NaN counts as bad
                        return std::make_pair(n, bad);
                    };
                    runCellInObject(e, k);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- argmax (v0252-f1arg): verify argmax, one block per row vs
// multi-block. In-object A/B on the gfx1201 code object (runCellInObject): A = argmax_rows_to / argmax_rank_rows_to (one
// 1024-thread block per row, kernels/shared/sample_pick_set_tokens.h), B = argmax_rows_to_mb / argmax_rank_rows_to_mb
// (grid ceil(n / 4096) x rows, 256 threads, kernels/sample_argmax_mb.hip). Rows: the R9700 verify rows of the int0252
// RGP captures (q7 9522: plain decode 1, Ornith precise / balance MTP 2, Ornith fast MTP 3, Swift MTP 4) and 8 (np 2
// batched verify), at the vocabulary of both product models (248320, Swift-1.5 27B and Ornith-1.5-35B-A3B). The rank cells
// give every row but the last (the bonus row) an MTP draft in the control area (the F1 layout of verifyEnqueueEx).
// Two input states per shape: "hot" (one copy, read again every launch: in decode the LM head GEMV has just written the
// logits, so they sit in L2 / Infinity Cache) and "cold" (copies rotated past the 64 MB Infinity Cache, kt rotation).
// Output check: A vs the legacy CPU scan + the F1 rank rule (exact), then B bitwise == A (control words + stats) before
// any timing, and once more after the timed pairs (workspace still zeroed; v0252-f1arg2). Rows kern.argmax.<kernel> (A / B)
// and kern.argmax.<kernel>_mb.ab_ratio (B / A).
void benchArgmax(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "argmax";
    const hip::Function fm = c.fnOpt("argmax_rows_to_mb"), fr = c.fnOpt("argmax_rank_rows_to_mb");
    if (!fm || !fr || !c.k.argmax_rank_rows_to) {
        Result r;
        r.name = "bench argmax: argmax_rows_to_mb / argmax_rank_rows_to_mb / argmax_rank_rows_to not in this code object";
        r.pass = false;  // the family exists to time them (gfx1201): a missing kernel is a failure, never a silent skip
        c.rep.add(r);
        std::printf("   argmax: kernels missing (FAIL)\n");
        return;
    }
    using amb::n;
    using amb::stride;
    using amb::words;
    const unsigned tiles = static_cast<unsigned>(AM_TILES(n));  // the launchers' grid and block size: kernels/argmax_key.h
    auto ws = std::make_shared<Buf>(static_cast<std::size_t>(AM_WS_BYTES));
    ws->zero();
    auto ctl = std::make_shared<Buf>(static_cast<std::size_t>(words) * 4);
    auto st = std::make_shared<Buf>(static_cast<std::size_t>(3 * stride) * 4);
    for (const int rows : {1, 2, 3, 4, 8}) {
        const std::vector<float> x = c.randn(static_cast<std::size_t>(rows) * n, 3.f);
        std::vector<std::uint8_t> raw(x.size() * 4);
        std::memcpy(raw.data(), x.data(), raw.size());
        DevCopies hot;
        hot.b.emplace_back(raw);
        const DevCopies cold = upload(e, raw);
        // control area: argmax words [0, rows), draft words [64, 64 + rows - 1) (never overlapping: the kernels' contract)
        std::vector<int> ctl0(static_cast<std::size_t>(words), -7);
        wk::RowIdx dst, src;
        for (int r = 0; r < 32; ++r) dst.v[r] = -1, src.v[r] = -1;
        std::vector<int> drafts(static_cast<std::size_t>(rows), -1);
        for (int r = 0; r < rows; ++r) {
            dst.v[r] = r;
            if (r + 1 < rows) {
                drafts[static_cast<std::size_t>(r)] = (r * 7919 + 13) % n;  // any token: the scan reads every element either way
                src.v[r] = 64 + r;
                ctl0[static_cast<std::size_t>(64 + r)] = drafts[static_cast<std::size_t>(r)];
            }
        }
        for (int rank = 0; rank < 2; ++rank) {
            // the plain kernels never read the draft words: their cells keep no src (A and B write the same words)
            const wk::RowIdx srcr = rank ? src : dst;
            for (int cs = 0; cs < 2; ++cs) {
                const DevCopies& xs = cs ? cold : hot;
                const std::string ka = rank ? "argmax_rank_rows_to" : "argmax_rows_to";
                Cell k;
                k.ci = e.info("argmax", ka, std::string(cs ? "cold" : "hot") + ".rows" + std::to_string(rows) + ".n" + std::to_string(n),
                              shapeStr(rows, n));
                k.ci.settings = e.settings(static_cast<std::uint64_t>(xs.n()) * raw.size(), xs.n()) + ";input=" + (cs ? "cold" : "hot");
                k.ci.bytes = static_cast<double>(raw.size());
                k.kernel = ka;
                k.kernel_b = ka + "_mb";
                k.fa = rank ? c.k.argmax_rank_rows_to : c.k.argmax_rows_to;
                k.call = [&c, &xs, ctl, st, dst, srcr, rows, rank](hip::Function f, std::uint64_t r) {
                    if (rank)
                        hip::launch(f, {static_cast<unsigned>(rows), 1, 1}, {1024, 1, 1}, 0, c.s, xs.at(r), amb::n, ctl->p(), dst, srcr, st->p(),
                                    amb::stride);
                    else
                        hip::launch(f, {static_cast<unsigned>(rows), 1, 1}, {1024, 1, 1}, 0, c.s, xs.at(r), amb::n, ctl->p(), dst);
                };
                k.call_b = [&c, &xs, ctl, st, ws, dst, srcr, rows, rank, fm, fr, tiles](std::uint64_t r) {
                    if (rank)
                        hip::launch(fr, {tiles, static_cast<unsigned>(rows), 1}, {AM_THREADS, 1, 1}, 0, c.s, xs.at(r), amb::n, ctl->p(), dst, srcr,
                                    st->p(), amb::stride, ws->p());
                    else
                        hip::launch(fm, {tiles, static_cast<unsigned>(rows), 1}, {AM_THREADS, 1, 1}, 0, c.s, xs.at(r), amb::n, ctl->p(), dst, ws->p());
                };
                // one clean call: control words + stats as bit copies in a float vector (exact compares only)
                auto outBits = [&c, ctl, st]() {
                    c.sync();
                    std::vector<int> all = ctl->down<int>(static_cast<std::size_t>(amb::words));
                    const auto sv = st->down<int>(static_cast<std::size_t>(3 * amb::stride));
                    all.insert(all.end(), sv.begin(), sv.end());
                    std::vector<float> f(all.size());
                    std::memcpy(f.data(), all.data(), all.size() * 4);
                    return f;
                };
                k.run = [&k, ctl, st, ctl0, outBits](hip::Function f) {
                    ctl->up(ctl0);
                    st->fill(0x55);
                    k.call(f, 0);
                    return outBits();
                };
                k.verify = [&x, drafts, rows, rank](const std::vector<float>& got) {
                    std::vector<int> g(got.size());
                    std::memcpy(g.data(), got.data(), got.size() * 4);
                    std::size_t bad = 0;
                    for (int r = 0; r < rows; ++r) {
                        const float* row = x.data() + static_cast<std::size_t>(r) * n;
                        float best = -std::numeric_limits<float>::infinity();
                        int idx = 0;
                        for (int i = 0; i < n; ++i)
                            if (row[i] > best) best = row[i], idx = i;
                        bad += g[static_cast<std::size_t>(r)] != idx;
                        if (!rank) continue;
                        const int d = drafts[static_cast<std::size_t>(r)];
                        int rk = std::numeric_limits<int>::max();
                        float ld = -std::numeric_limits<float>::infinity();
                        if (d >= 0) {
                            rk = 0;
                            ld = row[d];
                            for (int i = 0; i < n; ++i) rk += (row[i] > ld || (row[i] == ld && i < d)) ? 1 : 0;  // the F1 rule written out
                        }
                        int mb, lb;
                        std::memcpy(&mb, &best, 4);
                        std::memcpy(&lb, &ld, 4);
                        bad += g[static_cast<std::size_t>(words + r)] != rk;
                        bad += g[static_cast<std::size_t>(words + stride + r)] != mb;
                        bad += g[static_cast<std::size_t>(words + 2 * stride + r)] != lb;
                    }
                    Result res;
                    res.name = "vs the legacy CPU scan" + std::string(rank ? " + the F1 rank rule" : "") + " (" + std::to_string(rows) + " rows)";
                    res.n = static_cast<std::size_t>(rows);
                    res.mismatches = bad;
                    res.pass = bad == 0;
                    return res;
                };
                k.bitwise_b = [&k, ctl, st, ctl0, outBits, ws]() -> std::pair<std::size_t, std::size_t> {
                    // the same starting words for A and B (control area ctl0 = -7 / drafts, stats 0x55555555): every word
                    // either kernel writes holds a token / rank / logit that is not the fill, every other word must stay
                    ctl->up(ctl0);
                    st->fill(0x55);
                    k.call(k.fa, 0);
                    const std::vector<float> ya = outBits();
                    ctl->up(ctl0);
                    st->fill(0x55);
                    k.call_b(0);
                    const std::vector<float> yb = outBits();
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < ya.size(); ++i) bad += std::memcmp(&ya[i], &yb[i], 4) != 0;
                    // the workspace must be zeroed again after B (the next launch relies on it)
                    const auto w = ws->down<std::uint8_t>(static_cast<std::size_t>(AM_WS_BYTES));
                    for (const std::uint8_t b : w) bad += b != 0;
                    return {ya.size() + static_cast<std::size_t>(AM_WS_BYTES), bad};
                };
                runCell(e, k);
                // REVIEW-v0252-f1arg B2 (v0252-f1arg2): after the timed ABBA pairs (A and B launched back to back with no
                // host sync between them, B on one workspace) the workspace is zeroed and B still gives A's bits
                {
                    c.sync();
                    const auto w = ws->down<std::uint8_t>(static_cast<std::size_t>(AM_WS_BYTES));
                    std::size_t dirty = 0;
                    for (const std::uint8_t b : w) dirty += b != 0;
                    const auto [nb2, mb2] = k.bitwise_b();
                    Result rp;
                    rp.kind = Kind::invariant;
                    rp.n = nb2 + static_cast<std::size_t>(AM_WS_BYTES);
                    rp.mismatches = dirty + mb2;
                    rp.pass = nb2 > 0 && rp.mismatches == 0;
                    rp.name = "bench " + k.kernel_b + " " + k.ci.cell + ": after the timed pairs workspace zero and B output == A output";
                    c.rep.add(rp);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- moepc (v0252-8sdet, PLAN V1-140, gfx1151 fast)
// In-object A/B of the MoE prefill down projection + combine on the Ornith down experts
// (--moemx; layer 0), Zipf(1.0) routing, n = 2048 / 4096 tokens (the 8060S MoE forward sizes), the default down variant
// (kMoepDefault.dn) and m128w8n128k64 (lever D); every side is the WHOLE replaced sequence:
//   COMB 5 = moe_combine4 (K = 0: x += sg * ysh) + gemm_moepda_<v> (f32 atomic scatter into x)
//   COMB 1 = gemm_moepdn_<v> (moe_yd f32) + moe_combine4 (K = 8)
//   COMB 6 = moe_fix_zero (sums + counters) + gemm_moepdi_<v> (i32 fixed-point sums, last arriver converts + adds ysh into x)
// Cells: B = COMB 6 against A = COMB 5 and against A = COMB 1. Check before timing (b_rule): B within K * 2^-15 + 2^-14 |A|
// of A on the full x from the same x0 (A and B are different numeric forms: fast may change output), AND B run twice from
// x0 bitwise identical (order independence). Then ABBA pairs in one object (Bench::runAB) -> ab_ratio B / A.
namespace {
std::vector<int> moepcZipf(std::mt19937_64& rng, int n, int K, int R) {
    std::vector<int> rank(static_cast<std::size_t>(R));
    std::iota(rank.begin(), rank.end(), 0);
    std::shuffle(rank.begin(), rank.end(), rng);
    std::vector<double> cdf(static_cast<std::size_t>(R));
    double acc = 0;
    for (int e = 0; e < R; ++e) cdf[static_cast<std::size_t>(e)] = acc += 1.0 / (rank[static_cast<std::size_t>(e)] + 1.0);
    std::uniform_real_distribution<double> u(0.0, acc);
    std::vector<int> ids(static_cast<std::size_t>(n) * K);
    for (int t = 0; t < n; ++t)
        for (int got = 0; got < K;) {
            const int e = std::min(static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u(rng)) - cdf.begin()), R - 1);
            bool dup = false;
            for (int j = 0; j < got; ++j) dup = dup || ids[static_cast<std::size_t>(t) * K + j] == e;
            if (!dup) ids[static_cast<std::size_t>(t) * K + got++] = e;
        }
    return ids;
}
}  // namespace

void benchMoepc(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "moepc";
    const int dv0 = wk::kMoepDefault.dn;
    if (!c.k.moe_fix_zero || !c.k.moep_di[dv0] || !c.k.moep_da[dv0] || !c.k.moep_dn[dv0] || !c.k.moe_combine4 || !c.k.moe_route) {
        c.rep.skip("moepc", "bench gemm_moepdi", "kernel not in this code object");
        return;
    }
    const whirl::gguf::File* f = c.open(c.models.moemx);
    const int layer = 0;  // Ornith layer 0 down experts (the kt moemx layer)
    const std::string tn = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
    if (!f || !f->tensor(tn) || f->tensor(tn)->type != whirl::gguf::GgmlType::mxfp4) {
        c.rep.skip("moepc", "bench gemm_moepdi", "needs --moemx (Ornith MXFP4) with " + tn);
        return;
    }
    const HostMat down = loadMat(*f, tn);
    const int R = static_cast<int>(f->getUintOr("qwen35moe.expert_count", 256));
    const int K = static_cast<int>(f->getUintOr("qwen35moe.expert_used_count", 8));
    const int F = down.ncols, E = down.nrows / R;
    auto ddown = std::make_shared<Buf>(down.data);
    const std::uint64_t drb = down.row_bytes;
    const float lim = moep::fxLimit(K);
    for (const int n : {2048, 4096}) {
        const int pairs = n * K;
        const std::vector<int> ids = moepcZipf(c.rng, n, K, R);
        std::vector<float> wv = c.randu(static_cast<std::size_t>(pairs), 0.f, 0.3f), sgv = c.randu(static_cast<std::size_t>(n), 0.f, 1.f);
        const std::vector<float> x0 = c.randn(static_cast<std::size_t>(n) * E), ysh = c.randn(static_cast<std::size_t>(n) * E);
        std::vector<std::uint16_t> act(static_cast<std::size_t>(pairs) * F);
        {
            const std::vector<float> a = c.randn(act.size(), 0.5f);
            for (std::size_t i = 0; i < act.size(); ++i) act[i] = f2h(a[i]);
        }
        auto dids = std::make_shared<Buf>(ids), dw = std::make_shared<Buf>(wv), dsg = std::make_shared<Buf>(sgv), dysh = std::make_shared<Buf>(ysh),
             dact = std::make_shared<Buf>(act);
        auto xa = std::make_shared<Buf>(static_cast<std::size_t>(n) * E * 4), xb = std::make_shared<Buf>(static_cast<std::size_t>(n) * E * 4);
        auto perm = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * 4), inv = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * 4);
        auto yd = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * E * 4);
        const std::string rt = "zipf";
        for (const int dv : {dv0, 3}) {  // 3 = m128w8n128k64 (lever D, same token tile)
            if (dv >= wk::kMoepDnN || !c.k.moep_di[dv] || !c.k.moep_da[dv] || !c.k.moep_dn[dv] || wk::kMoepDn[dv].bn != wk::kMoepDn[dv0].bn) continue;
            const wk::MoepDnVariant& vd = wk::kMoepDn[dv];
            const int bn = vd.bn, mt = (pairs + bn - 1) / bn + R, nrb = (E + vd.bm - 1) / vd.bm;
            const unsigned grid = static_cast<unsigned>(mt) * static_cast<unsigned>(nrb);
            auto tiles = std::make_shared<Buf>(static_cast<std::size_t>(mt) * 16), ntl = std::make_shared<Buf>(16);
            hip::launch(c.k.moe_route, {1, 1, 1}, {1024, 1, 1}, 0, c.s, dids->p(), pairs, R, bn, perm->p(), inv->p(), tiles->p(), ntl->p());
            c.sync();
            const std::size_t words = static_cast<std::size_t>(n) * E + static_cast<std::size_t>(n) * nrb, words4 = (words + 3) / 4;
            auto fx = std::make_shared<Buf>(words4 * 16);
            const DevPtr cnt = fx->p() + static_cast<std::uint64_t>(n) * E * 4;
            const unsigned zgrid = static_cast<unsigned>(std::min<std::size_t>((words4 + 255) / 256, 1024));
            const int w4 = static_cast<int>(words4);
            // v0252-8sdet round 3: fqs = the fused-dequant twins (the shipping fast plan: WHIRL_MOEP_FQ on): gemm_moepfqda_ /
            // gemm_moepfqdn_ / gemm_moepfqdi_ (cells "...fq.comb6_vs_*"); else the base kernels
            for (const bool fqs : {true, false}) {
            const hip::Function fda = fqs ? c.k.moep_fq_da[dv] : c.k.moep_da[dv], fdn = fqs ? c.k.moep_fq_dn[dv] : c.k.moep_dn[dv],
                                fdi = fqs ? c.k.moep_fq_di[dv] : c.k.moep_di[dv], fc4 = c.k.moe_combine4, fz = c.k.moe_fix_zero;
            if (!fda || !fdn || !fdi || (fqs && (E % 256 != 0 || F % 256 != 0))) continue;  // fq: ops::moepFqShapeOk
            const std::string pre = fqs ? "gemm_moepfq" : "gemm_moep", vtag = fqs ? ".fq" : "";
            const unsigned c4x = static_cast<unsigned>((E + 1023) / 1024);
            const std::string vn = vd.name;
            auto seqB = [&c, ddown, dact, fx, xb, tiles, ntl, perm, inv, dw, dsg, dysh, fz, fdi, zgrid, w4, grid, drb, E, F, K, lim, cnt](std::uint64_t) {
                hip::launch(fz, {zgrid, 1, 1}, {256, 1, 1}, 0, c.s, fx->p(), w4);
                hip::launch(fdi, {grid, 1, 1}, {256, 1, 1}, 0, c.s, ddown->p(), drb, E, dact->p(), fx->p(), F, tiles->p(), ntl->p(), perm->p(), inv->p(),
                            dw->p(), dsg->p(), dysh->p(), xb->p(), cnt, K, lim);
            };
            struct ASide {
                const char* comb;
                hip::Function main;
            };
            for (const ASide& as : {ASide{"comb5", fda}, ASide{"comb1", fdn}}) {
                const bool c5 = std::string(as.comb) == "comb5";
                const std::string kname = c5 ? "moe_combine4_k0+" + pre + "da_" + vn : pre + "dn_" + vn + "+moe_combine4";
                Cell k;
                k.ci = e.info("moepc", kname, "ornith.l" + std::to_string(layer) + ".n" + std::to_string(n) + "." + rt + "." + vn + vtag + ".comb6_vs_" + as.comb,
                              "E" + std::to_string(E) + "_F" + std::to_string(F) + "_R" + std::to_string(R) + "_K" + std::to_string(K));
                k.ci.settings = e.settings(static_cast<std::uint64_t>(down.data.size()), 1) + ";routing=" + rt + ";layer=" + std::to_string(layer) +
                                ";dn=" + vn + ";fq=" + (fqs ? "1" : "0") + ";a=" + as.comb + ";b=comb6";
                k.ci.bytes = static_cast<double>(down.data.size()) + 12.0 * n * E;
                k.kernel = kname;
                k.fa = as.main;
                k.call = [&c, c5, ddown, dact, xa, yd, tiles, ntl, perm, inv, dw, dsg, dysh, fc4, grid, c4x, drb, E, F, K, n](hip::Function fn, std::uint64_t) {
                    if (c5) {
                        hip::launch(fc4, {c4x, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, xa->p(), dysh->p(), dsg->p(), yd->p(), inv->p(), dw->p(), E, 0);
                        hip::launch(fn, {grid, 1, 1}, {256, 1, 1}, 0, c.s, ddown->p(), drb, E, dact->p(), F, tiles->p(), ntl->p(), perm->p(), dw->p(), xa->p(), K);
                    } else {
                        hip::launch(fn, {grid, 1, 1}, {256, 1, 1}, 0, c.s, ddown->p(), drb, E, dact->p(), yd->p(), F, tiles->p(), ntl->p());
                        hip::launch(fc4, {c4x, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, xa->p(), dysh->p(), dsg->p(), yd->p(), inv->p(), dw->p(), E, K);
                    }
                };
                k.run = [&c, &k, xa, &x0](hip::Function fn) {
                    xa->up(x0);
                    k.call(fn, 0);
                    c.sync();
                    return xa->down<float>(x0.size());
                };
                k.verify = [](const std::vector<float>& got) {
                    Result r;
                    r.kind = Kind::invariant;
                    r.n = got.size();
                    r.mismatches = static_cast<std::size_t>(std::count_if(got.begin(), got.end(), [](float v) { return !std::isfinite(v); }));
                    r.pass = r.mismatches == 0;
                    r.name = "A x finite (kt moemx checks A's values)";
                    return r;
                };
                k.kernel_b = "moe_fix_zero+" + pre + "di_" + vn;
                k.b_rule = "within K * 2^-15 + 2^-14 |A| of (and B run 2 bitwise == run 1)";
                k.call_b = seqB;
                k.bitwise_b = [&c, &k, xa, xb, &x0, K]() -> std::pair<std::size_t, std::size_t> {
                    xa->up(x0);
                    k.call(k.fa, 0);
                    xb->up(x0);
                    k.call_b(0);
                    c.sync();
                    const auto a = xa->down<float>(x0.size()), b1 = xb->down<float>(x0.size());
                    xb->up(x0);
                    k.call_b(0);
                    c.sync();
                    const auto b2 = xb->down<float>(x0.size());
                    std::size_t bad = 0;
                    const double abs_tol = K * std::ldexp(1.0, -(moep::kFxShift + 1));
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        bad += !(std::fabs(static_cast<double>(b1[i]) - a[i]) <= abs_tol + std::ldexp(std::fabs(static_cast<double>(a[i])), -14));
                        bad += std::memcmp(&b1[i], &b2[i], 4) != 0;
                    }
                    return {2 * a.size(), bad};
                };
                runCell(e, k);
            }
            }  // fqs
        }
    }
}

// ---------------------------------------------------------------- dq4s (v0252-8sq5, PLAN V1-109, gfx1151 fast)
// In-object A/B of the q4-KV decode / verify attention SPLIT COUNT: the shipped kernel (attn_dq4o on gfx1151 - the profile
// row attn_dq4_row_order; attn_dq4 where the object has no attn_dq4o) + attn_combine, A = the grid the fast plan launches
// today, S_ship = ops::dq4Splits(row_pos, win, 256) (the same host function and arguments as ops::chooseAttnDecode with
// dq4_dyn on), B = grid.y S. The cell table (models, keys, row sets, S, names, which grids the kernel takes) is
// kt_dq4s.h (CPU-tested in whirl-kt-bench-tests). Launch = the engine's (src/model/qwen35/forward/attn.cpp:124-138):
// grid {n_kv, S, rows}, 256 threads, every row its own group, then attn_combine {heads, rows} over S partials.
// Data: a q4 KV pool of random 4-bit codes (random bytes, two codes each) and f16 scales of random sign and magnitude
// 0.12..0.25 per 32 values (the kt attndq4 distribution), Q randn; page tables rotated over disjoint pool regions past the
// last-level cache (kt rotation), rows at positions L - R .. L - 1. Check before timing (another split = another f32
// combine order, never bitwise): every combined value |B - A| <= 1e-2 rms(A) + 1e-4 (the attn family's tolerance, as lsplit)
// - a failing cell writes no timing row and is a FAIL. Then ABBA pairs in one object (Bench::runAB), the B/A median line and
// the judge line "B/A geometric mean g, 95% interval [lo, hi]" (B < 1: S faster than S_ship).
// Env: WHIRL_KT_DQ4S_MODELS / _L / _ROWS / _S / _AA (kt_dq4s.h); WHIRL_KT_DQ4S_MUT=1: the check's B run combines only the
// first half of its splits (a planted wrong combine): every cell must FAIL its tolerance row (the check is not vacuous).
void benchDq4s(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "dq4s";
    hip::Function fk = c.fnOpt("attn_dq4o");
    std::string kn = "attn_dq4o";
    if (!fk) {
        fk = c.fnOpt("attn_dq4");
        kn = "attn_dq4";
    }
    if (!fk || !c.k.attn_combine || !c.k.caps.kv_q4) {
        c.rep.skip("dq4s", "bench attn_dq4o split count", "kernel not in this code object (or no q4 KV)");
        return;
    }
    std::string err;
    const dq4s::Opts opts = dq4s::optsFromEnv([](const char* n) { return std::getenv(n); }, &err);
    if (!err.empty()) {
        Result r;
        r.name = "bench dq4s: bad environment: " + err;
        r.pass = false;
        c.rep.add(r);
        return;
    }
    const std::vector<dq4s::Cell> cells = dq4s::cells(opts);
    const bool mut = std::getenv("WHIRL_KT_DQ4S_MUT") != nullptr;
    std::printf("   dq4s: %zu cells, kernel %s%s\n", cells.size(), kn.c_str(), mut ? ", planted wrong combine (WHIRL_KT_DQ4S_MUT)" : "");
    constexpr int hd = dq4s::kHd;
    for (const dq4s::Shape& sh : dq4s::kShapes) {
        std::vector<const dq4s::Cell*> mine;
        for (const dq4s::Cell& x : cells)
            if (x.model == sh.model) mine.push_back(&x);
        if (mine.empty()) continue;
        const int heads = sh.heads, nkv = sh.nkv, row = nkv * hd, qstride = 2 * hd;
        // q4 bytes per KV row position (K or V): row / 2 codes + row / 32 f16 scales
        auto regionBytes = [row](int L) {
            return static_cast<std::uint64_t>(cdiv(L, wk::kKvPage)) * wk::kKvPage * (static_cast<std::uint64_t>(row) / 2 + static_cast<std::uint64_t>(row) / 32 * 2) * 2;
        };
        std::uint64_t max_pages = 0;
        for (const dq4s::Cell* x : mine) {
            const std::uint64_t pg = static_cast<std::uint64_t>(cdiv(x->keys, wk::kKvPage));
            max_pages = std::max<std::uint64_t>(max_pages, pg * static_cast<std::uint64_t>(rotationCopies(regionBytes(x->keys), e.target, e.o.rot_cap)));
        }
        const std::size_t pool_el = static_cast<std::size_t>(max_pages) * wk::kKvPage * row;
        Buf pk(pool_el / 2), pv(pool_el / 2), psk(pool_el / 32 * 2), psv(pool_el / 32 * 2);
        {
            constexpr std::size_t kChunk = std::size_t{1} << 22;  // elements per uploaded chunk (repeated over the pool)
            std::vector<std::uint8_t> ck(kChunk / 2), cv(kChunk / 2);
            for (auto* v : {&ck, &cv})
                for (auto& b : *v) b = static_cast<std::uint8_t>(c.rng());
            std::vector<std::uint16_t> sk(kChunk / 32), sv(kChunk / 32);
            std::uniform_real_distribution<float> sc(0.12f, 0.25f);
            for (auto* v : {&sk, &sv})
                for (auto& y : *v) y = f2h((c.rng() & 1 ? 1.f : -1.f) * sc(c.rng));
            for (std::size_t off = 0; off < pool_el; off += kChunk) {
                const std::size_t nn = std::min(kChunk, pool_el - off);
                hip::upload(pk.p() + off / 2, ck.data(), nn / 2);
                hip::upload(pv.p() + off / 2, cv.data(), nn / 2);
                hip::upload(psk.p() + off / 32 * 2, sk.data(), nn / 32 * 2);
                hip::upload(psv.p() + off / 32 * 2, sv.data(), nn / 32 * 2);
            }
            hip::sync();
        }
        const std::vector<float> q = c.randn(static_cast<std::size_t>(dq4s::kMaxRows) * heads * qstride);
        auto dq = std::make_shared<Buf>(q);
        int cur_L = -1, pages = 0, RC = 1;
        std::shared_ptr<Buf> dpt;
        for (const dq4s::Cell* x : mine) {
            if (x->keys != cur_L) {  // one rotated page-table set per key count
                cur_L = x->keys;
                pages = static_cast<int>(cdiv(cur_L, wk::kKvPage));
                RC = rotationCopies(regionBytes(cur_L), e.target, e.o.rot_cap);
                std::vector<int> ptab(static_cast<std::size_t>(RC) * pages);
                for (int r = 0; r < RC; ++r) {
                    std::vector<int> perm(static_cast<std::size_t>(pages));
                    std::iota(perm.begin(), perm.end(), r * pages);
                    std::shuffle(perm.begin(), perm.end(), c.rng);
                    std::copy(perm.begin(), perm.end(), ptab.begin() + static_cast<std::ptrdiff_t>(r) * pages);
                }
                dpt = std::make_shared<Buf>(ptab);
            }
            const int R = x->rows, s_a = x->s_ship, s_b = x->s, win = x->win;
            const int ns_max = std::max(s_a, s_b);
            auto dpos = std::make_shared<Buf>(x->pos);
            auto ml = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns_max * heads * 2 * 4);
            auto acc = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns_max * heads * hd * 4);
            auto out = std::make_shared<Buf>(static_cast<std::size_t>(R) * heads * hd * 4);
            const hip::Function fc = c.k.attn_combine;
            const DevPtr kp = pk.p(), vp = pv.p(), skp = psk.p(), svp = psv.p(), qp = dq->p();
            // one decode / verify attention call: the kernel over `ns` splits, then the combine over `nsc` (= ns; the planted
            // mutant passes ns / 2)
            auto launch = [&c, dpt, dpos, ml, acc, out, kp, vp, skp, svp, qp, fc, pages, RC, R, heads, nkv, qstride, win](hip::Function f, int ns,
                                                                                                                       std::uint64_t r, int nsc) {
                wk::KvArgs a{};
                a.k = kp;
                a.v = vp;
                a.ks = skp;
                a.vs = svp;
                a.ptab = dpt->p() + (r % static_cast<std::uint64_t>(RC)) * static_cast<std::uint64_t>(pages) * 4;
                a.win = win;
                wk::AwGroups g{};
                for (int i = 0; i < R; ++i) {
                    g.first[i] = i;
                    g.count[i] = 1;
                }
                hip::launch(f, {static_cast<unsigned>(nkv), static_cast<unsigned>(ns), static_cast<unsigned>(R)}, {256, 1, 1}, 0, c.s, qp, a, ml->p(),
                            acc->p(), heads, nkv, qstride, dpos->p(), at::scale, DevPtr{0}, g);
                const int hdim = hd;
                hip::launch(fc, {static_cast<unsigned>(heads), static_cast<unsigned>(R), 1}, {256, 1, 1}, 0, c.s, ml->p(), acc->p(), qp, out->p(), heads,
                            hdim, qstride, nsc);
            };
            Cell k;
            k.ci = e.info("dq4s", kn, x->name,
                          "heads" + std::to_string(heads) + "_kv" + std::to_string(nkv) + "_hd256_L" + std::to_string(x->keys) + "_rows" + x->rows_tag + "_splits" +
                              std::to_string(s_a) + "to" + std::to_string(s_b));
            k.ci.settings = e.settings(regionBytes(x->keys) * static_cast<std::uint64_t>(RC), RC) +
                            ";kv=q4;kv_values=random_codes_f16_scales_0.12-0.25;split_a=" + std::to_string(s_a) + ";split_b=" + std::to_string(s_b) +
                            ";rows=" + x->rows_tag + ";win=" + std::to_string(win) + ";same_partition=" + (x->same_partition ? "1" : "0");
            k.ci.bytes = static_cast<double>(regionBytes(x->keys)) * x->keys / (static_cast<double>(cdiv(x->keys, wk::kKvPage)) * wk::kKvPage);
            k.ci.launches_per_call = 2;
            k.kernel = kn + "_s" + std::to_string(s_a);  // kernel + attn_combine over S_ship splits
            k.fa = fk;
            k.kernel_b = kn + "_s" + std::to_string(s_b);  // kernel + attn_combine over S splits
            k.b_rule = "within 1e-2 rms + 1e-4 of";
            k.geo = true;
            k.ab_extra = {{"split_a", std::to_string(s_a)},     {"split_b", std::to_string(s_b)}, {"keys", std::to_string(x->keys)},
                          {"rows", wb::json_string(x->rows_tag)}, {"model", wb::json_string(x->model)}, {"same_partition", x->same_partition ? "true" : "false"}};
            k.call = [launch, s_a](hip::Function f, std::uint64_t r) { launch(f, s_a, r, s_a); };
            k.call_b = [launch, fk, s_b](std::uint64_t r) { launch(fk, s_b, r, s_b); };
            k.bitwise_b = [&c, launch, fk, out, s_a, s_b, R, heads, mut]() {
                const std::size_t n = static_cast<std::size_t>(R) * heads * hd;
                auto once = [&](int ns, int nsc) {
                    out->fill(0x7f);
                    launch(fk, ns, 0, nsc);
                    c.sync();
                    return out->down<float>(n);
                };
                const auto a = once(s_a, s_a), b = once(s_b, mut ? std::max(1, s_b / 2) : s_b);
                double ss = 0;
                for (const float v : a) ss += static_cast<double>(v) * v;
                const double bound = 1e-2 * std::sqrt(ss / static_cast<double>(n)) + 1e-4;
                std::size_t bad = 0;
                for (std::size_t i = 0; i < n; ++i) bad += !(std::fabs(static_cast<double>(b[i]) - a[i]) <= bound);  // NaN counts as bad
                return std::make_pair(n, bad);
            };
            runCellInObject(e, k);
        }
    }
}

// ---------------------------------------------------------------- ws4s (v0252-8sws, PLAN V1-88 on gfx1151: balance q8h / f16 control)
// In-object A/B of the gfx1151 decode / verify attention SPLIT COUNT on the ws4 path: A = the shipping kernel (attn_ws4[_q8] for one
// row, attn_ws4g<CG>[_q8] for a verify group) with today's launch (ws4s::plan(.., 64) == ops::chooseAttnDecode, pinned by
// whirl-kt-bench-tests) + attn_combine over 64 partials; B = the bench-only entry <A>_ns<S> (the same impl with the split constant
// S, kernels/gfx1151/attn_ws4.hip) with grid.y S + attn_combine over S. The cell table is kt_ws4s.h. Launch = the engine's
// (src/model/qwen35/forward/attn.cpp): grid / block / groups of the plan, then attn_combine {heads, rows}.
// Data: q8h = random int8 codes (-127..127) with f16 scales of random sign and magnitude 0.008..0.016 per 32 values (dequantized
// values up to about +-2), f16 = randn; Q randn (the Hadamard rotation of q8h is in attn_prep, not in this kernel: the layout and
// the instructions are the same as for any int8 data); page tables rotated over disjoint pool regions past the last-level cache
// (kt rotation), rows at L - R .. L - 1. Check before timing (another split = another f32 combine order, never bitwise): every
// combined value |B - A| <= 1e-2 rms(A) + 1e-4 (the attn family's tolerance, as lsplit / dq4s) - a failing cell writes no timing
// row and is a FAIL. Then ABBA pairs in one object (Bench::runAB), the B/A median line and the judge line "B/A geometric mean g,
// 95% interval [lo, hi]" (B < 1: S faster than 64).
// Round 2 (v0252-8sws): q8 at S 8 / 16 pairs the PRODUCT entries attn_ws4[g<cg>]_q8_sp<S> (the balance / fast default on
// gfx1151); WHIRL_KT_WS4S_TABLE=1 times the count the product rule picks (ops::ws4SplitCount) against 64, cells "<name>.table".
// Env: WHIRL_KT_WS4S_MODELS / _KV / _L / _ROWS / _S / _AA / _TABLE (kt_ws4s.h); WHIRL_KT_WS4S_MUT=1: the check's B run combines only the
// first half of its splits (a planted wrong combine): every cell must FAIL its tolerance row (the check is not vacuous).
void benchWs4s(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "ws4s";
    if (!c.fnOpt("attn_ws4") || !c.fnOpt("attn_ws4_q8") || !c.k.attn_combine) {
        c.rep.skip("ws4s", "bench attn_ws4 split count", "kernel not in this code object (gfx1151 only)");
        return;
    }
    std::string err;
    const ws4s::Opts opts = ws4s::optsFromEnv([](const char* n) { return std::getenv(n); }, &err);
    if (!err.empty()) {
        Result r;
        r.name = "bench ws4s: bad environment: " + err;
        r.pass = false;
        c.rep.add(r);
        return;
    }
    const std::vector<ws4s::Cell> cells = ws4s::cells(opts);
    const bool mut = std::getenv("WHIRL_KT_WS4S_MUT") != nullptr;
    std::printf("   ws4s: %zu cells%s\n", cells.size(), mut ? ", planted wrong combine (WHIRL_KT_WS4S_MUT)" : "");
    constexpr int hd = ws4s::kHd;
    for (const ws4s::Shape& sh : ws4s::kShapes)
        for (const char* kvk : ws4s::kKvKinds) {
            const std::string kv = kvk;
            std::vector<const ws4s::Cell*> mine;
            for (const ws4s::Cell& x : cells)
                if (x.model == sh.model && x.kv == kv) mine.push_back(&x);
            if (mine.empty()) continue;
            const bool q8 = kv == "q8h";
            const int heads = sh.heads, nkv = sh.nkv, row = nkv * hd, qstride = 2 * hd;
            const std::size_t ebytes = q8 ? 1 : 2;
            // K + V bytes of one rotation region of L keys (whole pages), with the q8 scales
            auto regionBytes = [row, q8, ebytes](int L) {
                const std::uint64_t per_pos = static_cast<std::uint64_t>(row) * ebytes + (q8 ? static_cast<std::uint64_t>(row) / 32 * 2 : 0);
                return static_cast<std::uint64_t>(cdiv(L, wk::kKvPage)) * wk::kKvPage * per_pos * 2;
            };
            std::uint64_t max_pages = 0;
            for (const ws4s::Cell* x : mine) {
                const std::uint64_t pg = static_cast<std::uint64_t>(cdiv(x->keys, wk::kKvPage));
                max_pages = std::max<std::uint64_t>(max_pages, pg * static_cast<std::uint64_t>(rotationCopies(regionBytes(x->keys), e.target, e.o.rot_cap)));
            }
            const std::size_t pool_el = static_cast<std::size_t>(max_pages) * wk::kKvPage * row;
            Buf pk(pool_el * ebytes), pv(pool_el * ebytes), psk(q8 ? pool_el / 32 * 2 : 2), psv(q8 ? pool_el / 32 * 2 : 2);
            {
                constexpr std::size_t kChunk = std::size_t{1} << 22;  // elements per uploaded chunk (repeated over the pool)
                std::vector<std::uint8_t> ck(kChunk * ebytes), cv(kChunk * ebytes);
                if (q8) {
                    for (auto* v : {&ck, &cv})
                        for (auto& b : *v) {
                            const std::uint8_t y = static_cast<std::uint8_t>(c.rng());
                            b = y == 0x80 ? 0x81 : y;
                        }
                } else {
                    const auto a = c.randn(kChunk), b = c.randn(kChunk);
                    for (std::size_t i = 0; i < kChunk; ++i) {
                        const std::uint16_t x = f2h(a[i]), y = f2h(b[i]);
                        std::memcpy(&ck[i * 2], &x, 2);
                        std::memcpy(&cv[i * 2], &y, 2);
                    }
                }
                std::vector<std::uint16_t> sk(kChunk / 32), sv(kChunk / 32);
                std::uniform_real_distribution<float> sc(0.008f, 0.016f);
                for (auto* v : {&sk, &sv})
                    for (auto& y : *v) y = f2h((c.rng() & 1 ? 1.f : -1.f) * sc(c.rng));
                for (std::size_t off = 0; off < pool_el; off += kChunk) {
                    const std::size_t nn = std::min(kChunk, pool_el - off);
                    hip::upload(pk.p() + off * ebytes, ck.data(), nn * ebytes);
                    hip::upload(pv.p() + off * ebytes, cv.data(), nn * ebytes);
                    if (q8) {
                        hip::upload(psk.p() + off / 32 * 2, sk.data(), nn / 32 * 2);
                        hip::upload(psv.p() + off / 32 * 2, sv.data(), nn / 32 * 2);
                    }
                }
                hip::sync();
            }
            const std::vector<float> q = c.randn(static_cast<std::size_t>(ws4s::kMaxRows) * heads * qstride);
            auto dq = std::make_shared<Buf>(q);
            int cur_L = -1, pages = 0, RC = 1;
            std::shared_ptr<Buf> dpt;
            for (const ws4s::Cell* x : mine) {
                if (x->keys != cur_L) {  // one rotated page-table set per key count
                    cur_L = x->keys;
                    pages = static_cast<int>(cdiv(cur_L, wk::kKvPage));
                    RC = rotationCopies(regionBytes(cur_L), e.target, e.o.rot_cap);
                    std::vector<int> ptab(static_cast<std::size_t>(RC) * pages);
                    for (int r = 0; r < RC; ++r) {
                        std::vector<int> perm(static_cast<std::size_t>(pages));
                        std::iota(perm.begin(), perm.end(), r * pages);
                        std::shuffle(perm.begin(), perm.end(), c.rng);
                        std::copy(perm.begin(), perm.end(), ptab.begin() + static_cast<std::ptrdiff_t>(r) * pages);
                    }
                    dpt = std::make_shared<Buf>(ptab);
                }
                const hip::Function fa = c.fnOpt(x->kernel_a), fb = c.fnOpt(x->kernel_b);
                if (!fa || !fb) {
                    Result r;
                    r.name = "bench ws4s " + x->name + ": kernel " + (!fa ? x->kernel_a : x->kernel_b) + " not in this code object";
                    r.pass = false;
                    c.rep.add(r);
                    continue;
                }
                const int R = x->rows, s_a = x->s_ship, s_b = x->s, win = x->win;
                const int ns_max = std::max(s_a, s_b);
                auto dpos = std::make_shared<Buf>(x->pos);
                auto ml = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns_max * heads * 2 * 4);
                auto acc = std::make_shared<Buf>(static_cast<std::size_t>(R) * ns_max * heads * hd * 4);
                auto out = std::make_shared<Buf>(static_cast<std::size_t>(R) * heads * hd * 4);
                const hip::Function fc = c.k.attn_combine;
                const DevPtr kp = pk.p(), vp = pv.p(), skp = q8 ? psk.p() : DevPtr{0}, svp = q8 ? psv.p() : DevPtr{0}, qp = dq->p();
                // one decode / verify attention call: kernel f with plan p, then the combine over `nsc` (= p.gy; the planted mutant
                // passes p.gy / 2)
                auto launch = [&c, dpt, dpos, ml, acc, out, kp, vp, skp, svp, qp, fc, pages, RC, R, heads, nkv, qstride, win](hip::Function f, const ws4s::Plan& p,
                                                                                                                       std::uint64_t r, int nsc) {
                    wk::KvArgs a{};
                    a.k = kp;
                    a.v = vp;
                    a.ks = skp;
                    a.vs = svp;
                    a.ptab = dpt->p() + (r % static_cast<std::uint64_t>(RC)) * static_cast<std::uint64_t>(pages) * 4;
                    a.win = win;
                    wk::AwGroups g{};
                    for (std::size_t i = 0; i < p.groups.size(); ++i) {
                        g.first[i] = p.groups[i][0];
                        g.count[i] = p.groups[i][1];
                    }
                    hip::launch(f, {p.gx, p.gy, p.gz}, {p.block, 1, 1}, 0, c.s, qp, a, ml->p(), acc->p(), heads, nkv, qstride, dpos->p(), at::scale,
                                DevPtr{0}, g);
                    const int hdim = hd;
                    hip::launch(fc, {static_cast<unsigned>(heads), static_cast<unsigned>(R), 1}, {256, 1, 1}, 0, c.s, ml->p(), acc->p(), qp, out->p(), heads,
                                hdim, qstride, nsc);
                };
                Cell k;
                k.ci = e.info("ws4s", x->kernel_a, x->name,
                              "heads" + std::to_string(heads) + "_kv" + std::to_string(nkv) + "_hd256_L" + std::to_string(x->keys) + "_rows" + x->rows_tag +
                                  "_splits" + std::to_string(s_a) + "to" + std::to_string(s_b));
                k.ci.settings = e.settings(regionBytes(x->keys) * static_cast<std::uint64_t>(RC), RC) +
                                (q8 ? ";kv=q8h;kv_values=random_int8_f16_scales_0.008-0.016" : ";kv=f16;kv_values=randn") + ";split_a=" + std::to_string(s_a) +
                                ";split_b=" + std::to_string(s_b) + ";rows=" + x->rows_tag + ";win=" + std::to_string(win) +
                                ";same_partition=" + (x->same_partition ? "1" : "0");
                k.ci.bytes = static_cast<double>(regionBytes(x->keys)) * x->keys / (static_cast<double>(cdiv(x->keys, wk::kKvPage)) * wk::kKvPage);
                k.ci.launches_per_call = 2;
                k.kernel = x->kernel_a + "_s" + std::to_string(s_a);    // shipping kernel + attn_combine over 64 splits
                k.fa = fa;
                k.kernel_b = x->kernel_b + "_s" + std::to_string(s_b);  // bench entry + attn_combine over S splits
                k.b_rule = "within 1e-2 rms + 1e-4 of";
                k.geo = true;
                k.ab_extra = {{"split_a", std::to_string(s_a)},     {"split_b", std::to_string(s_b)}, {"keys", std::to_string(x->keys)},
                              {"rows", wb::json_string(x->rows_tag)}, {"model", wb::json_string(x->model)}, {"kv", wb::json_string(x->kv)},
                              {"same_partition", x->same_partition ? "true" : "false"}};
                const ws4s::Plan pa = x->pa, pb = x->pb;
                k.call = [launch, pa](hip::Function f, std::uint64_t r) { launch(f, pa, r, static_cast<int>(pa.gy)); };
                k.call_b = [launch, fb, pb](std::uint64_t r) { launch(fb, pb, r, static_cast<int>(pb.gy)); };
                k.bitwise_b = [&c, launch, fa, fb, pa, pb, out, R, heads, mut]() {
                    const std::size_t n = static_cast<std::size_t>(R) * heads * hd;
                    auto once = [&](hip::Function f, const ws4s::Plan& p, int nsc) {
                        out->fill(0x7f);
                        launch(f, p, 0, nsc);
                        c.sync();
                        return out->down<float>(n);
                    };
                    const auto a = once(fa, pa, static_cast<int>(pa.gy)), b = once(fb, pb, mut ? std::max(1, static_cast<int>(pb.gy) / 2) : static_cast<int>(pb.gy));
                    double ss = 0;
                    for (const float v : a) ss += static_cast<double>(v) * v;
                    const double bound = 1e-2 * std::sqrt(ss / static_cast<double>(n)) + 1e-4;
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < n; ++i) bad += !(std::fabs(static_cast<double>(b[i]) - a[i]) <= bound);  // NaN counts as bad
                    return std::make_pair(n, bad);
                };
                runCellInObject(e, k);
            }
        }
}

// ---------------------------------------------------------------- w4a4p (v0252-w4a4, PLAN V1-144 kill-screen K1, gfx1151)
// SPEED PROBE of a W4A4 prefill GEMM (bench-only entries of kernels/gfx1151/gemm_w4a4p.hip; CPU side kt_w4a4p.h). Three parts,
// all in one process so every ratio is same-run:
//   reg   in-object A/B of register-only WMMA rate probes: A = w4a4p_reg_f16, B = iu8 / iu8 + per-32 fold / iu4 / iu4 + fold
//         (P1a's probe set re-run; TOPS from flops = kt_w4a4p.h regOps())
//   gemm  per Swift dense shape (kt_w4a4p.h kSwift, real blk.0 / blk.3 tensors with --mx, else synthetic MXFP4) and token count:
//         A = the shipped gemmfq_t2_mxfp4 (f16 activations, MXFP4 decoded in the loop; checked vs the CPU f16 product), B = each
//         w4a4p_gemm_* (int4 weights = the MXFP4 codes re-quantized by the LUT form, int4 activations per 32 from the same f16 X);
//         B checked against its own CPU reference (i4: exact int dot; i4f / i4fb: within 8 f32 ulps of the exact fold), then
//         ABBA pairs; the ab_ratio row carries the geometric mean and its 95 % interval
//   quant the activation producer w4a4p_quant_x (f16 -> int4 + f32 scale per 32) at K 5120 / 6144 / 17408, codes and scales
//         bitwise == the CPU quantizer
// and, when WHIRL_KT_W4A4P_SHARE gives the measured GEMM share per token count, one projection line per GEMM variant
// (kt_w4a4p.h project(): R = A-time-weighted B / A over the 7 shapes x launches per forward, producer share, saved fraction and
// pp gain with the interval from the pairs' own noise; verdict GAIN / LOSS / OPEN from the interval alone, ADR-0019).
// Env: WHIRL_KT_W4A4P_N (token counts, default 2048), _SHAPES (kSwift names), _GEMMS (kGemms names), _REG=0 / _QUANT=0 (skip a
// part), _HEAT_S (seconds of untimed A launches right before each A/B: the sustained state; default 0 = burst), _SHARE
// ("2048:0.864,8192:0.851"), _MUT=1 (the B check compares against the NEXT token's reference: every gemm cell must FAIL - the
// check is not vacuous).
std::vector<std::string> w4pEnvNames(const char* name) {
    std::vector<std::string> v;
    if (const char* s = std::getenv(name)) {
        std::string cur;
        for (const char* p = s;; ++p) {
            if (*p == ',' || *p == '\0') {
                if (!cur.empty()) v.push_back(cur);
                cur.clear();
                if (*p == '\0') break;
            } else {
                cur += *p;
            }
        }
    }
    return v;
}
bool w4pPick(const std::vector<std::string>& sel, const std::string& n) { return sel.empty() || std::find(sel.begin(), sel.end(), n) != sel.end(); }

void benchW4a4p(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "w4a4p";
    if (c.mod.arch() != hip::Arch::gfx1151 || !c.fnOpt("w4a4p_gemm_i4")) {
        c.rep.skip("w4a4p", "bench w4a4p", "the W4A4 probe entries exist only in the gfx1151 code object");
        return;
    }
    const std::vector<int> ns = ws4rEnvList("WHIRL_KT_W4A4P_N", {2048});
    const std::vector<std::string> shapes = w4pEnvNames("WHIRL_KT_W4A4P_SHAPES"), gemms = w4pEnvNames("WHIRL_KT_W4A4P_GEMMS");
    const char* heat_env = std::getenv("WHIRL_KT_W4A4P_HEAT_S");
    const double heat_s = heat_env ? std::atof(heat_env) : 0.0;
    const bool mut = std::getenv("WHIRL_KT_W4A4P_MUT") && std::string(std::getenv("WHIRL_KT_W4A4P_MUT")) == "1";
    const bool do_reg = !(std::getenv("WHIRL_KT_W4A4P_REG") && std::string(std::getenv("WHIRL_KT_W4A4P_REG")) == "0");
    const bool do_quant = !(std::getenv("WHIRL_KT_W4A4P_QUANT") && std::string(std::getenv("WHIRL_KT_W4A4P_QUANT")) == "0");
    std::vector<std::pair<int, double>> shares;
    for (const std::string& s : w4pEnvNames("WHIRL_KT_W4A4P_SHARE")) {
        const std::size_t p = s.find(':');
        if (p != std::string::npos) shares.push_back({std::atoi(s.substr(0, p).c_str()), std::atof(s.substr(p + 1).c_str())});
    }
    const std::string st = heat_s > 0 ? "sustained" : "burst";
    std::printf("   w4a4p: SPEED PROBE (bench-only entries, no product path); state %s%s; tokens", st.c_str(),
                heat_s > 0 ? (" (" + std::to_string(heat_s) + " s of A before each pair)").c_str() : "");
    for (const int n : ns) std::printf(" %d", n);
    std::printf("%s\n", mut ? "; WHIRL_KT_W4A4P_MUT: planted wrong B reference (every gemm cell must FAIL)" : "");
    // sustained state: untimed A launches for heat_s seconds right before the timed pairs
    auto heater = [&c, heat_s](std::function<void(std::uint64_t)> call) -> std::function<void()> {
        if (heat_s <= 0) return {};
        return [&c, heat_s, call]() {
            const auto t0 = std::chrono::steady_clock::now();
            std::uint64_t r = 0;
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < heat_s) {
                for (int i = 0; i < 8; ++i) call(r++);
                c.sync();
            }
        };
    };

    // ---- part 1: register-rate probes
    if (do_reg) {
        const hip::Function fa = c.fnOpt(w4a4p::kRegA);
        std::vector<std::uint16_t> hsrc(128 * 16);
        {
            const std::vector<float> r = c.randn(hsrc.size(), 0.5f);
            for (std::size_t i = 0; i < hsrc.size(); ++i) hsrc[i] = f2h(r[i]);
        }
        std::vector<std::int32_t> isrc(128 * 4);
        {
            const std::vector<float> r = c.randn(isrc.size() * 4, 40.0f);
            for (std::size_t i = 0; i < isrc.size(); ++i) {
                std::uint32_t u = 0;
                for (int b = 0; b < 4; ++b) u |= (static_cast<std::uint32_t>(static_cast<int>(std::fmax(-127.f, std::fmin(127.f, r[i * 4 + b])))) & 255u) << (8 * b);
                isrc[i] = static_cast<std::int32_t>(u);
            }
        }
        std::vector<float> scs(128);
        for (std::size_t i = 0; i < scs.size(); ++i) scs[i] = 0.5f + static_cast<float>(i) / 128.f;
        Buf srch(hsrc), srci(isrc), scb(scs), out(static_cast<std::size_t>(w4a4p::kRegBlocks) * 256 * 4);
        const std::size_t nout = static_cast<std::size_t>(w4a4p::kRegBlocks) * 256;
        auto finite = [](const std::vector<float>& y) {
            std::size_t bad = 0;
            for (const float v : y) bad += !std::isfinite(v);
            return bad;
        };
        for (const char* bn : w4a4p::kRegB) {
            const hip::Function fb = c.fnOpt(bn);
            if (!fa || !fb) {
                Result r;
                r.name = std::string("bench w4a4p: ") + (!fa ? w4a4p::kRegA : bn) + " not in this code object";
                r.pass = false;
                c.rep.add(r);
                continue;
            }
            Cell k;
            k.ci = e.info("w4a4p", w4a4p::kRegA, std::string("reg.") + (bn + 10) + "." + st, "reg" + std::to_string(w4a4p::kRegBlocks) + "x256");
            k.ci.settings = e.settings0 + ";reg_blocks=" + std::to_string(w4a4p::kRegBlocks) + ";reg_iters=" + std::to_string(w4a4p::kRegIters) +
                            ";heat_s=" + std::to_string(heat_s);
            k.ci.flops = w4a4p::regOps();
            k.kernel = w4a4p::kRegA;
            k.kernel_b = bn;
            k.fa = fa;
            k.call = [&c, &srch, &out](hip::Function f, std::uint64_t) {
                hip::launch(f, {static_cast<unsigned>(w4a4p::kRegBlocks), 1, 1}, {256, 1, 1}, 0, c.s, srch.p(), out.p(), w4a4p::kRegIters);
            };
            k.call_b = [&c, &srci, &scb, &out, fb](std::uint64_t) {
                hip::launch(fb, {static_cast<unsigned>(w4a4p::kRegBlocks), 1, 1}, {256, 1, 1}, 0, c.s, srci.p(), scb.p(), out.p(), w4a4p::kRegIters);
            };
            k.run = [&c, &k, &out, nout](hip::Function f) {
                out.fill(0xff);
                k.call(f, 0);
                c.sync();
                return out.down<float>(nout);
            };
            k.verify = [finite](const std::vector<float>& y) {
                Result r;
                r.kind = Kind::invariant;
                r.n = y.size();
                r.mismatches = finite(y);
                r.pass = r.n > 0 && r.mismatches == 0;
                r.name = "register rate probe: output finite (no reference: a rate probe)";
                return r;
            };
            k.bitwise_b = [&c, &k, &out, nout, finite]() -> std::pair<std::size_t, std::size_t> {
                out.fill(0xff);
                k.call_b(0);
                c.sync();
                return {nout, finite(out.down<float>(nout))};
            };
            k.b_rule = "finite (rate probe)";
            k.geo = true;
            k.pre_time = heater([&k, fa](std::uint64_t r) { k.call(fa, r); });
            runCell(e, k);
        }
    }

    // ---- part 3 first in the data, timed last: producer medians per (K, n) for the projection
    std::map<std::pair<int, int>, double> prod_us;
    // ---- part 2: GEMM cells
    std::map<std::pair<std::string, int>, std::vector<w4a4p::CellR>> proj;  // (variant, n) -> cells
    const hip::Function fq = c.fnOpt("gemmfq_t2_mxfp4");
    std::size_t t2 = 0;
    for (std::size_t i = 0; i < wk::kGemmFqNames.size(); ++i)
        if (std::string(wk::kGemmFqNames[i]) == "t2") t2 = i;
    const wk::GemmCfg ga = wk::kGemmFqCfgs[t2];
    if (!fq) {
        Result r;
        r.name = "bench w4a4p: gemmfq_t2_mxfp4 (the shipped f16 GEMM, side A) not in this code object";
        r.pass = false;
        c.rep.add(r);
    }
    const whirl::gguf::File* gf = c.open(c.models.mx);
    for (const w4a4p::Shape& sh : w4a4p::kSwift) {
        if (!fq || !w4pPick(shapes, sh.name)) continue;
        HostMat m;
        std::string label = "synthetic";
        if (gf && gf->tensor(sh.tensor)) {
            m = loadMat(*gf, sh.tensor);
            label = "swift";
            if (m.type != QType::mxfp4 || m.nrows != sh.rows || m.ncols != sh.k) {
                std::printf("   w4a4p: %s is not MXFP4 %d x %d in this model: synthetic MXFP4 of the shape instead\n", sh.tensor, sh.rows, sh.k);
                label = "synthetic";
            }
        }
        if (label == "synthetic") m = randomMat(c, QType::mxfp4, sh.rows, sh.k);
        const int rows = sh.rows, K = sh.k;
        const std::size_t wq_bytes = static_cast<std::size_t>(rows) * K / 2, nsc = static_cast<std::size_t>(K) / 32;
        std::vector<std::uint8_t> wcat(wq_bytes + static_cast<std::size_t>(rows) * nsc * 4);
        std::vector<float> wsc(static_cast<std::size_t>(rows) * nsc);
        for (int r = 0; r < rows; ++r)
            w4a4p::mxRowToI4(m.data.data() + static_cast<std::size_t>(r) * m.row_bytes, K, wcat.data() + static_cast<std::size_t>(r) * (K / 2),
                             wsc.data() + static_cast<std::size_t>(r) * nsc);
        std::memcpy(wcat.data() + wq_bytes, wsc.data(), wsc.size() * 4);
        const DevCopies wa = upload(e, m.data), wb4 = upload(e, wcat);
        const std::uint64_t rb = m.row_bytes;
        const int cr = 64, ct = 8;  // A check (as fdq)
        for (const int n : ns) {
            if (!w4a4p::shapeOk(rows, K, n)) {
                c.rep.skip("w4a4p", std::string("bench w4a4p ") + sh.name + " n" + std::to_string(n), "shape does not divide the probe tile");
                continue;
            }
            const std::vector<float> x = c.randn(static_cast<std::size_t>(n) * K);
            std::vector<std::uint16_t> xh(x.size());
            std::vector<float> xf(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) {
                xh[i] = f2h(x[i]);
                xf[i] = h2f(xh[i]);
            }
            std::vector<std::uint8_t> xq(static_cast<std::size_t>(n) * K / 2);
            std::vector<float> xs(static_cast<std::size_t>(n) * nsc);
            for (int t = 0; t < n; ++t)
                w4a4p::quantRow(xf.data() + static_cast<std::size_t>(t) * K, K, xq.data() + static_cast<std::size_t>(t) * (K / 2),
                                xs.data() + static_cast<std::size_t>(t) * nsc);
            Buf x16(xh), xqd(xq), xsd(xs), y(static_cast<std::size_t>(n) * rows * 4);
            // checked outputs of B: the first and the last 128 rows x the first and the last 16 tokens (first / last tiles, all of K)
            std::vector<int> crow, ctok;
            for (int r = 0; r < 128; ++r) crow.push_back(r);
            for (int r = rows - 128; r < rows; ++r) crow.push_back(r);
            for (int t = 0; t < 16; ++t) ctok.push_back(t);
            for (int t = n - 16; t < n; ++t) ctok.push_back(t);
            for (const w4a4p::Gemm& gv : w4a4p::kGemms) {
                if (!w4pPick(gemms, gv.name)) continue;
                const hip::Function fb = c.fnOpt(gv.name);
                if (!fb) {
                    Result r;
                    r.name = std::string("bench w4a4p: ") + gv.name + " not in this code object";
                    r.pass = false;
                    c.rep.add(r);
                    continue;
                }
                Cell k;
                k.ci = e.info("w4a4p", "gemmfq_t2_mxfp4", label + "." + sh.name + ".n" + std::to_string(n) + "." + (gv.name + 6) + "." + st,
                              shapeStr(rows, K));
                k.ci.settings = e.settings(static_cast<std::uint64_t>(wa.n()) * m.data.size(), wa.n()) + ";b_rot_copies=" + std::to_string(wb4.n()) +
                                ";heat_s=" + std::to_string(heat_s);
                k.ci.flops = 2.0 * n * rows * K;
                k.kernel = "gemmfq_t2_mxfp4";
                k.kernel_b = gv.name;
                k.fa = fq;
                k.call = [&c, &wa, &x16, &y, ga, rb, K, rows, n](hip::Function f, std::uint64_t r) {
                    hip::launch(f, {cdiv(n, ga.bn), cdiv(rows, ga.bm), 1}, {static_cast<unsigned>(ga.nth), 1, 1}, 0, c.s, wa.at(r), rb, x16.p(), y.p(), K,
                                rows, n, 0);
                };
                const DevPtr wsoff = static_cast<DevPtr>(wq_bytes);
                const unsigned gx = static_cast<unsigned>(n / gv.bn), gy = static_cast<unsigned>(rows / gv.bm);
                k.call_b = [&c, &wb4, &xqd, &xsd, &y, fb, wsoff, gx, gy, K, rows, n](std::uint64_t r) {
                    const DevPtr w = wb4.at(r);
                    hip::launch(fb, {gx, gy, 1}, {256, 1, 1}, 0, c.s, w, static_cast<DevPtr>(w + wsoff), xqd.p(), xsd.p(), y.p(), K, rows, n);
                };
                k.run = [&c, &k, &y, n, rows, cr, ct](hip::Function f) {
                    y.fill(0xff);
                    k.call(f, 0);
                    c.sync();
                    const auto all = y.down<float>(static_cast<std::size_t>(n) * rows);
                    std::vector<float> got;
                    for (int t = 0; t < ct && t < n; ++t)
                        got.insert(got.end(), all.begin() + static_cast<std::ptrdiff_t>(t) * rows, all.begin() + static_cast<std::ptrdiff_t>(t) * rows + cr);
                    return got;
                };
                k.verify = [&m, &xh, cr, ct, K, n](const std::vector<float>& got) {
                    const int tt = std::min(ct, n);
                    std::vector<float> wf(static_cast<std::size_t>(cr) * K);
                    std::vector<std::uint16_t> wh(static_cast<std::size_t>(K));
                    for (int r = 0; r < cr; ++r) {
                        ref::dequantRowF16(m.type, m.data.data() + static_cast<std::size_t>(r) * m.row_bytes, K, wh.data());
                        for (int q = 0; q < K; ++q) wf[static_cast<std::size_t>(r) * K + q] = h2f(wh[static_cast<std::size_t>(q)]);
                    }
                    std::vector<float> xa(static_cast<std::size_t>(tt) * K);
                    for (std::size_t i = 0; i < xa.size(); ++i) xa[i] = h2f(xh[i]);
                    std::vector<double> ry, rs;
                    ref::gemvF64(wf, cr, K, xa.data(), tt, K, ry, rs);
                    return cmpTol("vs CPU (" + std::to_string(cr) + " rows x " + std::to_string(tt) + " tokens)", got, ry, rs, 1e-4, 1e-6);
                };
                const bool fold = gv.fold;
                k.bitwise_b = [&c, &k, &y, &wcat, &wsc, &xq, &xs, &crow, &ctok, fold, mut, n, rows, K, nsc, gv]() -> std::pair<std::size_t, std::size_t> {
                    y.fill(0x7f);
                    k.call_b(0);
                    c.sync();
                    const std::vector<float> all = y.down<float>(static_cast<std::size_t>(n) * rows);
                    std::size_t cnt = 0, bad = 0, notbits = 0;
                    for (const int t0 : ctok) {
                        const int t = mut ? (t0 + 1) % n : t0;  // planted: the next token's reference
                        const std::uint8_t* xr = xq.data() + static_cast<std::size_t>(t) * (K / 2);
                        const float* xsr = xs.data() + static_cast<std::size_t>(t) * nsc;
                        for (const int r : crow) {
                            const std::uint8_t* wr = wcat.data() + static_cast<std::size_t>(r) * (K / 2);
                            const float* wsr = wsc.data() + static_cast<std::size_t>(r) * nsc;
                            const float got = all[static_cast<std::size_t>(t0) * rows + r];
                            ++cnt;
                            if (!fold) {
                                bad += !(got == static_cast<float>(w4a4p::refI4(wr, xr, K)));
                            } else {
                                double yd, sc;
                                w4a4p::refFoldF64(wr, wsr, xr, xsr, K, yd, sc, gv.fg);
                                bad += !(std::fabs(static_cast<double>(got) - yd) <= 8.0 * 1.1920929e-7 * sc + 1e-30);
                                const float f32 = w4a4p::refFoldF32(wr, wsr, xr, xsr, K, gv.fg);
                                notbits += std::memcmp(&f32, &got, 4) != 0;
                            }
                        }
                    }
                    if (fold) std::printf("   %s: %zu of %zu checked outputs differ in bits from the CPU f32 emulation of the fold (information)\n", gv.name, notbits, cnt);
                    return {cnt, bad};
                };
                k.b_rule = fold ? (gv.fg == 4 ? "within 8 f32 ulps of the term scale of the exact per-128 fold (CPU, int4 W x int4 X)" : "within 8 f32 ulps of the term scale of the exact per-32 fold (CPU, int4 W x int4 X)") : "== the exact int4 x int4 dot (CPU)";
                k.geo = true;
                AbStats ab;
                k.ab_out = &ab;
                k.ab_extra.push_back({"probe", wb::json_string("w4a4p")});
                k.ab_extra.push_back({"launches_per_forward", std::to_string(sh.n)});
                k.ab_extra.push_back({"state", wb::json_string(st)});
                k.pre_time = heater([&k, fq](std::uint64_t r) { k.call(fq, r); });
                runCell(e, k);
                if (ab.pairs > 0 && ab.ratio.ok()) {
                    const dq4s::GeoCi g = dq4s::geoCi(ab.ratio.samples);
                    proj[{gv.name, n}].push_back({ab.a.st.median, g.g, 0.5 * (g.hi - g.lo), sh.n});
                }
            }
        }
    }

    // ---- part 3: the activation producer
    if (do_quant) {
        const hip::Function fp = c.fnOpt("w4a4p_quant_x");
        for (const w4a4p::ProdShape& ps : w4a4p::kProd) {
            for (const int n : ns) {
                if (!fp) break;
                const int K = ps.k;
                const std::size_t nblk = static_cast<std::size_t>(n) * K / 32;
                const std::vector<float> x = c.randn(static_cast<std::size_t>(n) * K);
                std::vector<std::uint16_t> xh(x.size());
                std::vector<float> xf(x.size());
                for (std::size_t i = 0; i < x.size(); ++i) {
                    xh[i] = f2h(x[i]);
                    xf[i] = h2f(xh[i]);
                }
                std::vector<std::uint8_t> qref(nblk * 16);
                std::vector<float> sref(nblk);
                w4a4p::quantRow(xf.data(), static_cast<int>(static_cast<std::size_t>(n) * K), qref.data(), sref.data());  // rows are whole blocks
                Buf x16(xh), xqd(nblk * 16), xsd(nblk * 4);
                Cell k;
                k.ci = e.info("w4a4p", "w4a4p_quant_x", "quant.k" + std::to_string(K) + ".n" + std::to_string(n) + "." + st, shapeStr(n, K));
                k.ci.settings = e.settings0 + ";heat_s=" + std::to_string(heat_s);
                k.ci.bytes = static_cast<double>(n) * K * 2 + static_cast<double>(nblk) * 20;
                k.kernel = "w4a4p_quant_x";
                k.fa = fp;
                const int nb = static_cast<int>(nblk);
                k.call = [&c, &x16, &xqd, &xsd, nb](hip::Function f, std::uint64_t) {
                    hip::launch(f, {cdiv(nb, 256), 1, 1}, {256, 1, 1}, 0, c.s, x16.p(), xqd.p(), xsd.p(), nb);
                };
                k.run = [&c, &k, &xqd, &xsd, nblk](hip::Function f) {
                    xqd.fill(0xee);
                    xsd.fill(0xff);
                    k.call(f, 0);
                    c.sync();
                    std::vector<float> o = xsd.down<float>(nblk);
                    const std::vector<std::uint8_t> q = xqd.down<std::uint8_t>(nblk * 16);
                    for (const std::uint8_t b : q) o.push_back(static_cast<float>(b));
                    return o;
                };
                k.verify = [&qref, &sref, nblk](const std::vector<float>& o) {
                    Result r;
                    r.kind = Kind::exact;
                    r.n = o.size();
                    std::size_t bad = o.size() == nblk * 17 ? 0 : o.size() + 1;
                    for (std::size_t i = 0; i < nblk && bad == 0; ++i) bad += std::memcmp(&o[i], &sref[i], 4) != 0;
                    for (std::size_t i = 0; i < nblk * 16 && o.size() == nblk * 17; ++i) bad += o[nblk + i] != static_cast<float>(qref[i]);
                    r.mismatches = bad;
                    r.pass = bad == 0;
                    r.name = "codes and scales bitwise == the CPU quantizer (amax / 7, rint, clamp -7..7)";
                    return r;
                };
                CellStats cs;
                k.cs_out = &cs;
                runCell(e, k);
                if (cs.ok()) prod_us[{K, n}] = cs.st.median;
            }
        }
    }

    // ---- projection (needs the measured GEMM share per token count)
    for (const auto& [key, cells] : proj) {
        const int n = key.second;
        double f = 0;
        for (const auto& s : shares)
            if (s.first == n) f = s.second;
        double pu = 0;
        bool have_p = true;
        for (const w4a4p::ProdShape& ps : w4a4p::kProd) {
            const auto it = prod_us.find({ps.k, n});
            if (it == prod_us.end()) have_p = false;
            else pu += ps.n * it->second;
        }
        const int nshape = static_cast<int>(cells.size());
        const int want = static_cast<int>(sizeof(w4a4p::kSwift) / sizeof(w4a4p::kSwift[0]));
        if (f <= 0 || nshape != want) {
            std::printf("   w4a4p projection %s n%d: not computed (%s)\n", key.first.c_str(), n,
                        f <= 0 ? "no WHIRL_KT_W4A4P_SHARE for this token count" : (std::to_string(nshape) + " of 7 shapes timed").c_str());
            continue;
        }
        const w4a4p::Projection p = w4a4p::project(cells, have_p ? pu : 0.0, f);
        std::printf("   w4a4p projection %s n%d %s: R (B/A, A-time weighted, 7 shapes) %.4f +- %.4f; producer %s%.4f of GEMM time; GEMM share %.3f -> "
                    "prefill time saved %+.2f %% [%+.2f, %+.2f], pp gain %+.2f %% [%+.2f, %+.2f] -> %s\n",
                    key.first.c_str(), n, st.c_str(), p.R, p.R_half, have_p ? "" : "(not timed: 0) ", p.P, f, 100 * p.saved, 100 * p.saved_lo,
                    100 * p.saved_hi, 100 * p.gain, 100 * p.gain_lo, 100 * p.gain_hi, w4a4p::verdict(p).c_str());
        wb::Row r;
        r.tool = "whirl-kernel-test";
        r.tool_ver = e.o.tool_ver;
        r.component = "K-w4a4p";
        r.cell = "projection." + key.first + ".n" + std::to_string(n) + "." + st;
        r.metric = "kern.w4a4p.projection_gain";
        r.unit = "ratio";
        r.value = p.gain;
        r.code_hash = e.o.code_hash;
        r.gpu_arch = e.o.gpu_arch;
        r.gpu_pci = e.o.gpu_pci;
        r.settings = e.settings0 + ";share=" + std::to_string(f);
        char b[64];
        auto num = [&b](double v) {
            std::snprintf(b, sizeof(b), "%.6g", v);
            return std::string(b);
        };
        for (const auto& kv : std::vector<std::pair<const char*, double>>{{"R", p.R}, {"R_half95", p.R_half}, {"producer_share_of_gemm", p.P}, {"gemm_share", f},
                                                                         {"saved", p.saved}, {"saved_lo", p.saved_lo}, {"saved_hi", p.saved_hi},
                                                                         {"gain_lo", p.gain_lo}, {"gain_hi", p.gain_hi}})
            r.extra.push_back({kv.first, num(kv.second)});
        r.extra.push_back({"verdict", wb::json_string(w4a4p::verdict(p))});
        r.extra.push_back({"producer_timed", have_p ? "true" : "false"});
        e.write(r);
    }
}

// ---------------------------------------------------------------- w4q (v0252-w4a4p round 2, gfx1151)
// In-object A/B of the two WEIGHT FORMS of the product W4A4 iu4 GEMM on the same matrix and input: A = w4q_gemm on round 1's
// converted copy (w4q_wconv_mxfp4: packed int4 + f32 scale per 32, made once outside the timing; WHIRL_W4A4=1), B = w4q_gemm_m
// on the MXFP4 bytes (the LUT form, no copy; WHIRL_W4A4=2 / 3). Each side's own activation packing (w4q_quant_x / _xm) is
// made once outside the timing. Check before timing: the f16 outputs of B == A BITWISE (the claim WHIRL_W4A4=2 / 3 rest on);
// a mismatch writes no timing row and is a FAIL. Synthetic MXFP4 (E8M0 118..125, random codes), gain 0.9375, f16 output.
// A kernel-level probe for the main session's screen arm choice; the screen (w4a4p-pp2) is the speed verdict.
// Env: WHIRL_KT_W4Q_SHAPES (gate, down, q, k, o, r6144, r10240; default gate,down), WHIRL_KT_W4Q_N (tokens, default 2048).
// round 3 (v0252-w4a4r3): one more cell per shape, A = w4q_gemm_m (WHIRL_W4A4=3) vs B = w4q_gemm_m8 (192 VGPRs, WHIRL_W4A4=5),
// both on the MXFP4 bytes, bitwise check first (cell suffix .m8).
// v0252-w4a4lut: three more cells per shape against A = w4q_gemm_m: .mp (w4q_gemm_mp, WHIRL_W4A4=6, bitwise first), .mpipe and
// .mnolut (the kt-bench-only probes w4q_kt_probe_m_pipe (bitwise first) / _m_nolut (wrong numbers by design, timing only)).
void benchW4q(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "w4q";
    const hip::Function fwc = c.fnOpt("w4q_wconv_mxfp4"), fqx = c.fnOpt("w4q_quant_x"), fga = c.fnOpt("w4q_gemm");
    const hip::Function fxm = c.fnOpt("w4q_quant_xm"), fgb = c.fnOpt("w4q_gemm_m");
    if (!fwc || !fqx || !fga || !fxm || !fgb) {
        c.rep.skip("w4q", "bench w4q", "the w4q_* kernels exist only in the gfx1151 code object");
        return;
    }
    struct Sh {
        const char* name;
        int nr, nc;
    };
    const Sh all[] = {{"gate", 17408, 5120}, {"down", 5120, 17408}, {"q", 12288, 5120}, {"k", 1024, 5120},
                      {"o", 5120, 6144},     {"r6144", 6144, 5120}, {"r10240", 10240, 5120}};
    const char* es = std::getenv("WHIRL_KT_W4Q_SHAPES");
    const std::string want = es && *es ? es : "gate,down";
    const char* en = std::getenv("WHIRL_KT_W4Q_N");
    const int n = en && *en ? std::atoi(en) : 2048;
    for (const Sh& sh : all) {
        if (("," + want + ",").find(std::string(",") + sh.name + ",") == std::string::npos) continue;
        const int nr = sh.nr, nc = sh.nc;
        const std::uint64_t rb = static_cast<std::uint64_t>(nc) / 256 * 136;
        std::vector<std::uint8_t> mx(static_cast<std::size_t>(rb) * nr);
        std::uniform_int_distribution<int> ub(0, 255), ue(118, 125);
        for (std::size_t b = 0; b < mx.size(); b += 136) {
            for (int i = 0; i < 8; ++i) mx[b + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(ue(c.rng));
            for (int i = 8; i < 136; ++i) mx[b + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(ub(c.rng));
        }
        auto w = std::make_shared<Buf>(mx);
        auto gain = std::make_shared<Buf>(std::vector<float>(static_cast<std::size_t>(nr), 0.9375f));
        auto wq = std::make_shared<Buf>(static_cast<std::size_t>(nr) * nc / 2), ws = std::make_shared<Buf>(static_cast<std::size_t>(nr) * nc / 32 * 4);
        const std::uint64_t total = static_cast<std::uint64_t>(nr) * (nc / 32);
        hip::launch(fwc, {static_cast<unsigned>(std::min<std::uint64_t>(cdiv(total, 256), 65535)), 1, 1}, {256, 1, 1}, 0, c.s, w->p(), rb, wq->p(), ws->p(), nc, nr,
                    gain->p());
        const std::vector<float> xf = c.randn(static_cast<std::size_t>(n) * nc);
        std::vector<std::uint16_t> xh(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) xh[i] = f2h(xf[i]);
        const std::uint64_t nblk = xh.size() / 32;
        auto x = std::make_shared<Buf>(xh);
        auto xq = std::make_shared<Buf>(xh.size() / 2), xs = std::make_shared<Buf>(nblk * 4), xqm = std::make_shared<Buf>(xh.size() / 2),
             xsm = std::make_shared<Buf>(nblk * 4);
        const unsigned qg = static_cast<unsigned>(std::min<std::uint64_t>(cdiv(nblk, 256), 65535));
        hip::launch(fqx, {qg, 1, 1}, {256, 1, 1}, 0, c.s, x->p(), xq->p(), xs->p(), nblk);
        hip::launch(fxm, {qg, 1, 1}, {256, 1, 1}, 0, c.s, x->p(), xqm->p(), xsm->p(), nblk);
        c.sync();
        auto ya = std::make_shared<Buf>(static_cast<std::size_t>(n) * nr * 2), yb = std::make_shared<Buf>(static_cast<std::size_t>(n) * nr * 2);
        const hip::Dim3 grid{cdiv(n, 128), static_cast<unsigned>(nr / 128), 1};
        Cell k;
        const std::string cell = std::string("swift.") + sh.name + ".n" + std::to_string(n);
        k.ci = e.info("w4q", "w4q_gemm", cell, std::to_string(nr) + "x" + std::to_string(nc) + "_n" + std::to_string(n));
        k.ci.settings = e.settings(wq->bytes() + ws->bytes(), 1) + ";a=converted_copy;b=mxfp4_lut;gain=0.9375;out=f16";
        k.ci.bytes = static_cast<double>(wq->bytes() + ws->bytes()) + static_cast<double>(xq->bytes() + xs->bytes()) + static_cast<double>(ya->bytes());
        k.kernel = "w4q_gemm";
        k.fa = fga;
        k.call = [&c, wq, ws, xq, xs, ya, grid, nc, nr, n](hip::Function f, std::uint64_t) {
            hip::launch(f, grid, {256, 1, 1}, 0, c.s, wq->p(), ws->p(), xq->p(), xs->p(), ya->p(), nc, nr, n, 0, 1);
        };
        k.run = [&c, &k, ya, n, nr](hip::Function f) {
            k.call(f, 0);
            c.sync();
            const auto h = ya->down<std::uint16_t>(static_cast<std::size_t>(n) * nr);
            std::vector<float> o;
            for (std::size_t i = 0; i < h.size(); i += 997) o.push_back(static_cast<float>(h[i]));
            return o;
        };
        k.verify = [](const std::vector<float>& got) {
            Result r;  // A's values are pinned by kt w4s (w4q_gemm == host fold BITWISE); here: the run produced output
            r.kind = Kind::invariant;
            r.n = got.size();
            r.mismatches = got.empty() ? 1 : 0;
            r.pass = !got.empty();
            r.name = "A w4q_gemm ran (values pinned by kt --only w4s)";
            return r;
        };
        k.kernel_b = "w4q_gemm_m";
        k.call_b = [&c, fgb, w, rb, gain, xqm, xsm, yb, grid, nc, nr, n](std::uint64_t) {
            hip::launch(fgb, grid, {256, 1, 1}, 0, c.s, w->p(), rb, gain->p(), xqm->p(), xsm->p(), yb->p(), nc, nr, n, 0, 1);
        };
        k.bitwise_b = [&c, &k, ya, yb, n, nr]() -> std::pair<std::size_t, std::size_t> {
            ya->fill(0x5a);
            yb->fill(0xa5);
            k.call(k.fa, 0);
            k.call_b(0);
            c.sync();
            const std::size_t cnt = static_cast<std::size_t>(n) * nr;
            const auto a = ya->down<std::uint16_t>(cnt), b = yb->down<std::uint16_t>(cnt);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < cnt; ++i) bad += a[i] != b[i];
            return {cnt, bad};
        };
        k.geo = true;
        runCell(e, k);
        // round 3 (v0252-w4a4r3): A = w4q_gemm_m (the current copy-free kernel), B = w4q_gemm_m8 (the same tile at 192 VGPRs)
        if (const hip::Function fg8 = c.fnOpt("w4q_gemm_m8")) {
            Cell k8;
            k8.ci = e.info("w4q", "w4q_gemm_m", cell + ".m8", std::to_string(nr) + "x" + std::to_string(nc) + "_n" + std::to_string(n));
            k8.ci.settings = e.settings(w->bytes(), 1) + ";a=mxfp4_lut;b=mxfp4_lut_vgpr192;gain=0.9375;out=f16";
            k8.ci.bytes = static_cast<double>(w->bytes()) + static_cast<double>(xqm->bytes() + xsm->bytes()) + static_cast<double>(ya->bytes());
            k8.kernel = "w4q_gemm_m";
            k8.fa = fgb;
            k8.call = [&c, w, rb, gain, xqm, xsm, ya, grid, nc, nr, n](hip::Function f, std::uint64_t) {
                hip::launch(f, grid, {256, 1, 1}, 0, c.s, w->p(), rb, gain->p(), xqm->p(), xsm->p(), ya->p(), nc, nr, n, 0, 1);
            };
            k8.run = [&c, &k8, ya, n, nr](hip::Function f) {
                k8.call(f, 0);
                c.sync();
                const auto h = ya->down<std::uint16_t>(static_cast<std::size_t>(n) * nr);
                std::vector<float> o;
                for (std::size_t i = 0; i < h.size(); i += 997) o.push_back(static_cast<float>(h[i]));
                return o;
            };
            k8.verify = [](const std::vector<float>& got) {
                Result r;  // A's values are pinned by kt w4s (w4q_gemm_m == host fold BITWISE); here: the run produced output
                r.kind = Kind::invariant;
                r.n = got.size();
                r.mismatches = got.empty() ? 1 : 0;
                r.pass = !got.empty();
                r.name = "A w4q_gemm_m ran (values pinned by kt --only w4s)";
                return r;
            };
            k8.kernel_b = "w4q_gemm_m8";
            k8.call_b = [&c, fg8, w, rb, gain, xqm, xsm, yb, grid, nc, nr, n](std::uint64_t) {
                hip::launch(fg8, grid, {256, 1, 1}, 0, c.s, w->p(), rb, gain->p(), xqm->p(), xsm->p(), yb->p(), nc, nr, n, 0, 1);
            };
            k8.bitwise_b = [&c, &k8, ya, yb, n, nr]() -> std::pair<std::size_t, std::size_t> {
                ya->fill(0x5a);
                yb->fill(0xa5);
                k8.call(k8.fa, 0);
                k8.call_b(0);
                c.sync();
                const std::size_t cnt = static_cast<std::size_t>(n) * nr;
                const auto a = ya->down<std::uint16_t>(cnt), b = yb->down<std::uint16_t>(cnt);
                std::size_t bad = 0;
                for (std::size_t i = 0; i < cnt; ++i) bad += a[i] != b[i];
                return {cnt, bad};
            };
            k8.geo = true;
            runCell(e, k8);
        }
        // v0252-w4a4lut: A = w4q_gemm_m (=3) vs B = w4q_gemm_mp (=6, the remap in the compute phase; bitwise first) and the two
        // kt-bench-only probes: w4q_kt_probe_m_pipe (the remap as a fenced lump at the end of the compute phase; bitwise first)
        // and w4q_kt_probe_m_nolut (no remap: WRONG numbers by design, timed after a "B ran" check, never a bits claim).
        // Cell suffixes .mp / .mpipe / .mnolut. With the base cell (copy vs m) and .m8 one object times all six kernels.
        struct Bv {
            const char *kernel, *suffix, *tag;
            bool bits;
        };
        const Bv bvs[] = {{"w4q_gemm_mp", ".mp", "mxfp4_lut_remap_compute", true},
                          {"w4q_kt_probe_m_pipe", ".mpipe", "probe_remap_tail_lump", true},
                          {"w4q_kt_probe_m_nolut", ".mnolut", "probe_no_remap_wrong_numbers", false}};
        for (const Bv& bv : bvs) {
            const hip::Function fbv = c.fnOpt(bv.kernel);
            if (!fbv) continue;
            Cell kv;
            kv.ci = e.info("w4q", "w4q_gemm_m", cell + bv.suffix, std::to_string(nr) + "x" + std::to_string(nc) + "_n" + std::to_string(n));
            kv.ci.settings = e.settings(w->bytes(), 1) + ";a=mxfp4_lut;b=" + bv.tag + ";gain=0.9375;out=f16";
            kv.ci.bytes = static_cast<double>(w->bytes()) + static_cast<double>(xqm->bytes() + xsm->bytes()) + static_cast<double>(ya->bytes());
            kv.kernel = "w4q_gemm_m";
            kv.fa = fgb;
            kv.call = [&c, w, rb, gain, xqm, xsm, ya, grid, nc, nr, n](hip::Function f, std::uint64_t) {
                hip::launch(f, grid, {256, 1, 1}, 0, c.s, w->p(), rb, gain->p(), xqm->p(), xsm->p(), ya->p(), nc, nr, n, 0, 1);
            };
            kv.run = [&c, &kv, ya, n, nr](hip::Function f) {
                kv.call(f, 0);
                c.sync();
                const auto h = ya->down<std::uint16_t>(static_cast<std::size_t>(n) * nr);
                std::vector<float> o;
                for (std::size_t i = 0; i < h.size(); i += 997) o.push_back(static_cast<float>(h[i]));
                return o;
            };
            kv.verify = [](const std::vector<float>& got) {
                Result r;  // A's values are pinned by kt w4s (w4q_gemm_m == host fold BITWISE); here: the run produced output
                r.kind = Kind::invariant;
                r.n = got.size();
                r.mismatches = got.empty() ? 1 : 0;
                r.pass = !got.empty();
                r.name = "A w4q_gemm_m ran (values pinned by kt --only w4s)";
                return r;
            };
            kv.kernel_b = bv.kernel;
            kv.call_b = [&c, fbv, w, rb, gain, xqm, xsm, yb, grid, nc, nr, n](std::uint64_t) {
                hip::launch(fbv, grid, {256, 1, 1}, 0, c.s, w->p(), rb, gain->p(), xqm->p(), xsm->p(), yb->p(), nc, nr, n, 0, 1);
            };
            if (!bv.bits) kv.b_rule = "timing probe (wrong numbers by design) and B wrote every output of";
            kv.bitwise_b = [&c, &kv, ya, yb, n, nr, bits = bv.bits]() -> std::pair<std::size_t, std::size_t> {
                ya->fill(0x5a);
                yb->fill(bits ? 0xa5 : 0xff);  // probe nolut: 0xffff = f16 NaN, which finite int4 x finite scale never gives
                kv.call(kv.fa, 0);
                kv.call_b(0);
                c.sync();
                const std::size_t cnt = static_cast<std::size_t>(n) * nr;
                const auto a = ya->down<std::uint16_t>(cnt), b = yb->down<std::uint16_t>(cnt);
                std::size_t bad = 0;
                // probe nolut: a value still 0xffff = an output B never wrote (the tile / grid is wrong, not the numbers)
                for (std::size_t i = 0; i < cnt; ++i) bad += bits ? a[i] != b[i] : b[i] == 0xffff;
                return {cnt, bad};
            };
            kv.geo = true;
            runCell(e, kv);
        }
        // round 2b: B = w4q_gemm_m2 (512 threads x 256 tokens, WHIRL_W4A4=4) against the same A
        const hip::Function fg2 = c.fnOpt("w4q_gemm_m2");
        if (!fg2) continue;
        Cell k2 = k;
        k2.ci = e.info("w4q", "w4q_gemm", cell + ".m2", std::to_string(nr) + "x" + std::to_string(nc) + "_n" + std::to_string(n));
        k2.ci.settings = e.settings(wq->bytes() + ws->bytes(), 1) + ";a=converted_copy;b=mxfp4_lut_bn256;gain=0.9375;out=f16";
        k2.ci.bytes = k.ci.bytes;
        k2.kernel_b = "w4q_gemm_m2";
        const hip::Dim3 grid2{cdiv(n, 256), static_cast<unsigned>(nr / 128), 1};
        k2.call_b = [&c, fg2, w, rb, gain, xqm, xsm, yb, grid2, nc, nr, n](std::uint64_t) {
            hip::launch(fg2, grid2, {512, 1, 1}, 0, c.s, w->p(), rb, gain->p(), xqm->p(), xsm->p(), yb->p(), nc, nr, n, 0, 1);
        };
        k2.bitwise_b = [&c, &k2, ya, yb, n, nr]() -> std::pair<std::size_t, std::size_t> {
            ya->fill(0x5a);
            yb->fill(0xa5);
            k2.call(k2.fa, 0);
            k2.call_b(0);
            c.sync();
            const std::size_t cnt = static_cast<std::size_t>(n) * nr;
            const auto a = ya->down<std::uint16_t>(cnt), b = yb->down<std::uint16_t>(cnt);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < cnt; ++i) bad += a[i] != b[i];
            return {cnt, bad};
        };
        k2.run = [&c, &k2, ya, n, nr](hip::Function f) {
            k2.call(f, 0);
            c.sync();
            const auto h = ya->down<std::uint16_t>(static_cast<std::size_t>(n) * nr);
            std::vector<float> o;
            for (std::size_t i = 0; i < h.size(); i += 997) o.push_back(static_cast<float>(h[i]));
            return o;
        };
        runCell(e, k2);
    }
}

// ---------------------------------------------------------------- headq (v0252-headq, PLAN V1-143)
// In-object A/B of the decode / verify output head at the verify widths 4 / 5 / 6 (the 8060S fast cycle verifies 1 + 3..5
// drafts): A = the Q6_K head through the entry the decode takes today, B = its Q4_K copy (requant_q6k_q4k, as the fast
// plan with WHIRL_HEADQ=1 builds it at load) through the q4_k entry. Both picked by ops::chooseGemvTile with this card's
// gemv_r row (device::Profile) and the default variant tables (config.cpp defaultGemvW / defaultGemvWHead; restated
// here - a change there must change kHeadqW / kHeadqWh). Weights: Swift-1.5 27B MXFP4-A output.weight (--mx; no model:
// a synthetic Q6_K head of the same shape). Checks before timing: A vs the CPU on the Q6_K rows, B vs the CPU on its own
// Q4_K rows (the int8 GEMV rule, 1e-4 / 1e-6; B is NOT compared with A: a 4-bit head changes the logits by design, the
// fast mode is judged by task accuracy). bytes = A's weight bytes + nt x ncols (B reads 144 / 210 of the weight bytes:
// its printed GB/s uses A's bytes; the judged number is the paired ratio B / A).
void benchHeadq(Env& e) {
    namespace ops = whirl::ops;
    using whirl::gguf::GgmlType;
    Ctx& c = e.c;
    c.rep.family = "headq";
    if (!c.k.requant_q6k_q4k) {
        c.rep.skip("headq", "bench headq", "requant_q6k_q4k not in this code object");
        return;
    }
    HostMat m;
    std::string label = "swift";
    if (const whirl::gguf::File* f = c.open(c.models.mx); f && f->tensor("output.weight")) m = loadMat(*f, "output.weight");
    if (m.type != QType::q6_k || m.ncols % 256 != 0) {
        label = "synthetic";
        m = randomMat(c, QType::q6_k, c.quick ? 8192 : 248320, 5120);
    }
    const int nrows = m.nrows, ncols = m.ncols, nsb = ncols / 256;
    const std::uint64_t rb6 = m.row_bytes, rb4 = static_cast<std::uint64_t>(nsb) * 144;
    const DevCopies w6 = upload(e, m.data);
    std::vector<Buf> w4;
    for (int i = 0; i < w6.n(); ++i) {
        w4.emplace_back(static_cast<std::size_t>(nrows) * rb4);
        hip::launch(c.k.requant_q6k_q4k, {static_cast<unsigned>(nrows), static_cast<unsigned>(nsb), 1}, {256, 1, 1}, 0, c.s, w6.at(static_cast<std::uint64_t>(i)),
                    rb6, w4.back().p(), rb4);
    }
    c.sync();
    const int crows = std::min(nrows, c.quick ? 64 : 256);
    HostMat m4;
    m4.type = QType::q4_k;
    m4.ncols = ncols;
    m4.nrows = crows;
    m4.row_bytes = rb4;
    m4.data = w4[0].down<std::uint8_t>(static_cast<std::size_t>(crows) * rb4);
    const std::vector<float> wf6 = ref::dequantRows(m, 0, crows), wf4 = ref::dequantRows(m4, 0, crows);
    // the decode's tables: gemv_r of this card, the default q4_k / q6_k-head variant rows (config.cpp)
    const whirl::device::Profile& prof = whirl::device::profile(c.mod.arch());
    ops::GemvR r = prof.gemv_r;
    std::array<ops::GemvR, wk::kNTypes> w{};
    ops::GemvR wh{};
    for (std::uint32_t n = 2; n <= static_cast<std::uint32_t>(wk::kMaxSmallBatch); ++n) {
        w[static_cast<std::size_t>(GgmlType::q4_k) % wk::kNTypes][n] = static_cast<std::uint8_t>(n >= 8 ? 5 : n >= 4 ? 6 : n >= 3 ? 1 : 0);  // kHeadqW
        wh[n] = static_cast<std::uint8_t>(n >= 6 ? 2 : 0);  // kHeadqWh
    }
    const ops::GemvTune tn{&r, &w, &wh, 0, nullptr};
    ops::MatShape s6, s4;
    s6.ty = GgmlType::q6_k;
    s4.ty = GgmlType::q4_k;
    s6.nrows = s4.nrows = static_cast<std::uint32_t>(nrows);
    s6.ncols = s4.ncols = static_cast<std::uint32_t>(ncols);
    s6.row_bytes = rb6;
    s4.row_bytes = rb4;
    s6.head = s4.head = true;
    const std::vector<int> nts = {4, 5, 6};
    for (const int nt : nts) {
        const ops::GemvPlan pa = ops::chooseGemvTile(&s6, 1, static_cast<std::uint32_t>(nt), c.k, tn);
        const ops::GemvPlan pb = ops::chooseGemvTile(&s4, 1, static_cast<std::uint32_t>(nt), c.k, tn);
        if (pa.f == nullptr || pb.f == nullptr || pa.grouped || pb.grouped) {
            c.rep.skip("headq", "bench headq nt" + std::to_string(nt), "no plain q6_k / q4_k multi-token GEMV entry in this code object");
            continue;
        }
        const std::vector<float> x = c.randn(static_cast<std::size_t>(nt) * ncols);
        auto xq = std::make_shared<Buf>(static_cast<std::size_t>(nt) * ncols);
        auto xd = std::make_shared<Buf>(static_cast<std::size_t>(nt) * ncols / 32 * 4);
        auto ya = std::make_shared<Buf>(static_cast<std::size_t>(nt) * nrows * 4);
        auto yb = std::make_shared<Buf>(static_cast<std::size_t>(nt) * nrows * 4);
        {
            Buf dx(x);
            hip::launch(c.k.quantize_q8, {cdiv(static_cast<std::uint64_t>(nt) * ncols, 256), 1, 1}, {256, 1, 1}, 0, c.s, dx.p(), xq->p(), xd->p(),
                        nt * ncols);
            c.sync();
        }
        const auto hq = xq->down<std::int8_t>(static_cast<std::size_t>(nt) * ncols);
        const auto hd = xd->down<float>(static_cast<std::size_t>(nt) * ncols / 32);
        auto cpuCheck = [&, nt](const std::vector<float>& wf, const std::vector<float>& got, const std::string& what) {
            std::vector<double> ry, rs;
            ref::gemvQ8F64(wf, crows, ncols, hq.data(), hd.data(), nt, ry, rs);
            std::vector<float> sub;
            for (int t = 0; t < nt; ++t)
                sub.insert(sub.end(), got.begin() + static_cast<std::ptrdiff_t>(t) * nrows, got.begin() + static_cast<std::ptrdiff_t>(t) * nrows + crows);
            return cmpTol(what + " vs CPU (" + std::to_string(crows) + " rows)", sub, ry, rs, 1e-4, 1e-6);
        };
        const unsigned ga = cdiv(nrows, pa.rows_per_block), gb = cdiv(nrows, pb.rows_per_block);
        const std::string na = "head_q6_k_nt" + std::to_string(nt) + "_rpb" + std::to_string(pa.rows_per_block);
        const std::string nb = "head_q4_k_nt" + std::to_string(nt) + "_rpb" + std::to_string(pb.rows_per_block);
        Cell k;
        k.ci = e.info("headq", na, label + ".output.n" + std::to_string(nt), shapeStr(nrows, ncols));
        k.ci.settings = e.settings(static_cast<std::uint64_t>(w6.n()) * m.data.size(), w6.n());
        k.ci.bytes = static_cast<double>(m.data.size()) + static_cast<double>(nt) * ncols;
        k.kernel = na;
        k.fa = pa.f;
        k.call = [&c, &w6, xq, xd, ya, ga, rb6, ncols, nrows](hip::Function f, std::uint64_t rr) {
            hip::launch(f, {ga, 1, 1}, {256, 1, 1}, 0, c.s, w6.at(rr), rb6, xq->p(), xd->p(), ya->p(), ncols, nrows, 0, DevPtr{0});
        };
        k.run = [&k, &c, ya, nt, nrows](hip::Function f) {
            ya->fill(0xff);
            k.call(f, 0);
            c.sync();
            return ya->down<float>(static_cast<std::size_t>(nt) * nrows);
        };
        k.verify = [&wf6, cpuCheck](const std::vector<float>& got) { return cpuCheck(wf6, got, "Q6_K head"); };
        k.kernel_b = nb;
        const hip::Function fb = pb.f;
        k.call_b = [&c, &w4, xq, xd, yb, gb, fb, rb4, ncols, nrows](std::uint64_t rr) {
            hip::launch(fb, {gb, 1, 1}, {256, 1, 1}, 0, c.s, w4[static_cast<std::size_t>(rr % w4.size())].p(), rb4, xq->p(), xd->p(), yb->p(), ncols,
                        nrows, 0, DevPtr{0});
        };
        k.bitwise_b = [&k, &c, &wf4, cpuCheck, yb, nt, nrows]() {
            yb->fill(0xff);
            k.call_b(0);
            c.sync();
            const Result rr = cpuCheck(wf4, yb->down<float>(static_cast<std::size_t>(nt) * nrows), "Q4_K head copy");
            return std::pair<std::size_t, std::size_t>(rr.n, rr.pass ? 0 : std::max<std::size_t>(1, rr.mismatches));
        };
        k.b_rule = "== its own CPU reference (Q4_K copy; never compared with";
        k.geo = true;  // the judge line: B / A geometric mean with its 95 % interval (kt_dq4s.h geoCi)
        k.ab_extra.push_back({"b_head_bytes", std::to_string(static_cast<std::uint64_t>(nrows) * rb4)});
        k.ab_extra.push_back({"a_head_bytes", std::to_string(m.data.size())});
        runCell(e, k);
    }
}

// ---------------------------------------------------------------- pleg (v0252-qwen4-pleg)
void benchPleg(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "pleg";
    if (!c.k.ple_gate_x || !c.k.ple_gate_xp) {
        c.rep.skip("pleg", "bench ple_gate_xp", "kernel not in this code object");
        return;
    }
    const int E = 2048, HC = 4, W = E * HC;
    const float eps = 1e-6f, inv = 1.0f / std::sqrt(static_cast<float>(E));
    std::mt19937 rng(20261210u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto fill = [&](std::size_t n, float sc, float off) {
        std::vector<float> v(n);
        for (float& x : v) x = off + sc * u(rng);
        return v;
    };
    const std::vector<float> nk = fill(W, 0.5f, 1.0f), nq = fill(W, 0.5f, 1.0f), nc = fill(W, 0.5f, 1.0f);
    auto dnk = std::make_shared<Buf>(nk), dnq = std::make_shared<Buf>(nq), dnc = std::make_shared<Buf>(nc);
    for (const int n : {2048, 4096, 8192}) {
        const std::vector<float> key = fill(static_cast<std::size_t>(n) * W, 3.0f, 0.0f), res = fill(static_cast<std::size_t>(n) * W, 4.0f, 0.0f),
                                 val = fill(static_cast<std::size_t>(n) * E, 2.0f, 0.0f);
        auto dkey0 = std::make_shared<Buf>(key), dres = std::make_shared<Buf>(res), dval = std::make_shared<Buf>(val);
        auto ka = std::make_shared<Buf>(key), kb = std::make_shared<Buf>(key);
        auto ga = std::make_shared<Buf>(static_cast<std::size_t>(n) * HC * 4), gb = std::make_shared<Buf>(static_cast<std::size_t>(n) * HC * 4);
        Cell k;
        k.ci = e.info("pleg", "ple_gate_x", "qwen4.E2048.hc4.n" + std::to_string(n), "n" + std::to_string(n) + "_hc4_E2048");
        k.ci.settings = e.settings(dkey0->bytes() + dres->bytes() + dval->bytes(), 1);
        k.kernel = k.ci.kernel;
        k.fa = c.k.ple_gate_x;
        auto launchA = [&c, ka, dval, dres, dnk, dnq, dnc, ga, n, E, HC, eps, inv](hip::Function fn) {
            int ni = n, ei = E, hi = HC;
            float ep = eps, iv = inv;
            hip::launch(fn, {cdiv(static_cast<std::uint64_t>(n) * HC, 64), 1, 1}, {64, 1, 1}, 0, c.s, ka->p(), dval->p(), dres->p(), dnk->p(), dnq->p(),
                        dnc->p(), ga->p(), ni, ei, hi, ep, iv);
        };
        auto launchB = [&c, kb, dval, dres, dnk, dnq, dnc, gb, n, E, HC, eps, inv](hip::Function fn) {
            int ni = n, ei = E, hi = HC;
            float ep = eps, iv = inv;
            hip::launch(fn, {static_cast<unsigned>(n * HC), 1, 1}, {256, 1, 1}, 0, c.s, kb->p(), dval->p(), dres->p(), dnk->p(), dnq->p(), dnc->p(),
                        gb->p(), ni, ei, hi, ep, iv);
        };
        k.call = [launchA](hip::Function fn, std::uint64_t) { launchA(fn); };  // in place: later calls read the previous x (timing only)
        k.run = [&c, ka, ga, key, launchA, n, W, HC](hip::Function fn) {
            ka->up(key);
            launchA(fn);
            c.sync();
            std::vector<float> o = ga->down<float>(static_cast<std::size_t>(n) * HC);
            const std::vector<float> x = ka->down<float>(static_cast<std::size_t>(n) * W);
            o.insert(o.end(), x.begin(), x.end());
            return o;
        };
        k.verify = [key, res, val, nk, nq, nc, n, E, HC, W, eps, inv](const std::vector<float>& got) {
            // A = ple_gate_x: bitwise the host pler_gate_x_one on every 97th (row, stream)
            Result r;
            r.kind = Kind::invariant;
            std::size_t bad = 0, cnt = 0;
            std::vector<float> kx(key);
            std::vector<float> g(static_cast<std::size_t>(n) * HC);
            for (int idx = 0; idx < n * HC; idx += 97) {
                pler_gate_x_one(idx, kx.data(), val.data(), res.data(), nk.data(), nq.data(), nc.data(), g.data(), E, HC, eps, inv);
                ++cnt;
                bad += std::memcmp(&g[static_cast<std::size_t>(idx)], &got[static_cast<std::size_t>(idx)], 4) != 0;
                const std::size_t xo = static_cast<std::size_t>(n) * HC + static_cast<std::size_t>(idx) * E;
                bad += std::memcmp(kx.data() + static_cast<std::size_t>(idx) * E, got.data() + xo, static_cast<std::size_t>(E) * 4) != 0;
            }
            (void)W;
            r.n = cnt;
            r.mismatches = bad;
            r.pass = bad == 0;
            r.name = "A bitwise == host pler_gate_x_one (every 97th row-stream)";
            return r;
        };
        k.kernel_b = "ple_gate_xp";
        const hip::Function fb = c.k.ple_gate_xp;
        k.call_b = [launchB, fb](std::uint64_t) { launchB(fb); };
        k.b_rule = "within the summation-order tolerance (gate rel 1e-4, x 1e-4 of the row max) of";
        k.bitwise_b = [&c, ka, kb, ga, gb, key, launchA, launchB, fb, &k, n, E, HC, W]() -> std::pair<std::size_t, std::size_t> {
            ka->up(key);
            kb->up(key);
            launchA(k.fa);
            launchB(fb);
            c.sync();
            const auto g1 = ga->down<float>(static_cast<std::size_t>(n) * HC), g2 = gb->down<float>(static_cast<std::size_t>(n) * HC);
            const auto x1 = ka->down<float>(static_cast<std::size_t>(n) * W), x2 = kb->down<float>(static_cast<std::size_t>(n) * W);
            std::size_t bad = 0;
            double gmax = 0.0, xmax = 0.0;
            for (int idx = 0; idx < n * HC; ++idx) {
                const double a = g1[static_cast<std::size_t>(idx)], b = g2[static_cast<std::size_t>(idx)];
                const double ge = std::fabs(a - b) / std::max(1e-30, std::fabs(a));
                gmax = std::max(gmax, ge);
                double mx = 0.0, d = 0.0;
                for (int i = 0; i < E; ++i) {
                    const std::size_t o = static_cast<std::size_t>(idx) * E + static_cast<std::size_t>(i);
                    mx = std::max(mx, std::fabs(static_cast<double>(x1[o])));
                    d = std::max(d, std::fabs(static_cast<double>(x1[o]) - x2[o]));
                }
                const double xe = d / std::max(mx, 1e-30);
                xmax = std::max(xmax, xe);
                bad += (ge > 1e-4 || xe > 1e-4 || !std::isfinite(b)) ? 1 : 0;
            }
            std::printf("   pleg n %d: B vs A max gate rel %.3g, max x rel %.3g\n", n, gmax, xmax);
            return {static_cast<std::size_t>(n) * HC, bad};
        };
        runCell(e, k);
    }
}


// ---------------------------------------------------------------- plegs (v0252-qwen4-r97pleg)
// in-object A/B (gfx1201): ple_gate_x (one serial thread per (row, stream)) vs ple_gate_xs (the same serial sums, loads
// coalesced through LDS, 32 items per 256-thread block): B must be BITWISE == A on the full output (gate and x), random rows
// on Qwen4's shape E 2048 hc 4, n 1024 / 2048 / 3072 / 4096 / 8192 and n 1027 (a partial last block); A is checked bitwise
// against the host pler_gate_x_one on every 97th (row, stream).
void benchPlegs(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "plegs";
    if (!c.k.ple_gate_x || !c.k.ple_gate_xs) {
        c.rep.skip("plegs", "bench ple_gate_xs", "kernel not in this code object");
        return;
    }
    const int E = 2048, HC = 4, W = E * HC;
    const float eps = 1e-6f, inv = 1.0f / std::sqrt(static_cast<float>(E));
    std::mt19937 rng(20261211u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto fill = [&](std::size_t n, float sc, float off) {
        std::vector<float> v(n);
        for (float& x : v) x = off + sc * u(rng);
        return v;
    };
    const std::vector<float> nk = fill(W, 0.5f, 1.0f), nq = fill(W, 0.5f, 1.0f), nc = fill(W, 0.5f, 1.0f);
    auto dnk = std::make_shared<Buf>(nk), dnq = std::make_shared<Buf>(nq), dnc = std::make_shared<Buf>(nc);
    for (const int n : {1027, 1024, 2048, 3072, 4096, 8192}) {
        const std::vector<float> key = fill(static_cast<std::size_t>(n) * W, 3.0f, 0.0f), res = fill(static_cast<std::size_t>(n) * W, 4.0f, 0.0f),
                                 val = fill(static_cast<std::size_t>(n) * E, 2.0f, 0.0f);
        auto dkey0 = std::make_shared<Buf>(key), dres = std::make_shared<Buf>(res), dval = std::make_shared<Buf>(val);
        auto ka = std::make_shared<Buf>(key), kb = std::make_shared<Buf>(key);
        auto ga = std::make_shared<Buf>(static_cast<std::size_t>(n) * HC * 4), gb = std::make_shared<Buf>(static_cast<std::size_t>(n) * HC * 4);
        Cell k;
        k.ci = e.info("plegs", "ple_gate_x", "qwen4.E2048.hc4.n" + std::to_string(n), "n" + std::to_string(n) + "_hc4_E2048");
        k.ci.settings = e.settings(dkey0->bytes() + dres->bytes() + dval->bytes(), 1);
        k.kernel = k.ci.kernel;
        k.fa = c.k.ple_gate_x;
        auto launchA = [&c, ka, dval, dres, dnk, dnq, dnc, ga, n, E, HC, eps, inv](hip::Function fn) {
            int ni = n, ei = E, hi = HC;
            float ep = eps, iv = inv;
            hip::launch(fn, {cdiv(static_cast<std::uint64_t>(n) * HC, 64), 1, 1}, {64, 1, 1}, 0, c.s, ka->p(), dval->p(), dres->p(), dnk->p(), dnq->p(),
                        dnc->p(), ga->p(), ni, ei, hi, ep, iv);
        };
        auto launchB = [&c, kb, dval, dres, dnk, dnq, dnc, gb, n, E, HC, eps, inv](hip::Function fn) {
            int ni = n, ei = E, hi = HC;
            float ep = eps, iv = inv;
            hip::launch(fn, {cdiv(static_cast<std::uint64_t>(n) * HC, 32), 1, 1}, {256, 1, 1}, 0, c.s, kb->p(), dval->p(), dres->p(), dnk->p(), dnq->p(),
                        dnc->p(), gb->p(), ni, ei, hi, ep, iv);
        };
        k.call = [launchA](hip::Function fn, std::uint64_t) { launchA(fn); };  // in place: later calls read the previous x (timing only)
        k.run = [&c, ka, ga, key, launchA, n, W, HC](hip::Function fn) {
            ka->up(key);
            launchA(fn);
            c.sync();
            std::vector<float> o = ga->down<float>(static_cast<std::size_t>(n) * HC);
            const std::vector<float> x = ka->down<float>(static_cast<std::size_t>(n) * W);
            o.insert(o.end(), x.begin(), x.end());
            return o;
        };
        k.verify = [key, res, val, nk, nq, nc, n, E, HC, eps, inv](const std::vector<float>& got) {
            Result r;
            r.kind = Kind::invariant;
            std::size_t bad = 0, cnt = 0;
            std::vector<float> kx(key);
            std::vector<float> g(static_cast<std::size_t>(n) * HC);
            for (int idx = 0; idx < n * HC; idx += 97) {
                pler_gate_x_one(idx, kx.data(), val.data(), res.data(), nk.data(), nq.data(), nc.data(), g.data(), E, HC, eps, inv);
                ++cnt;
                bad += std::memcmp(&g[static_cast<std::size_t>(idx)], &got[static_cast<std::size_t>(idx)], 4) != 0;
                const std::size_t xo = static_cast<std::size_t>(n) * HC + static_cast<std::size_t>(idx) * E;
                bad += std::memcmp(kx.data() + static_cast<std::size_t>(idx) * E, got.data() + xo, static_cast<std::size_t>(E) * 4) != 0;
            }
            r.n = cnt;
            r.mismatches = bad;
            r.pass = bad == 0;
            r.name = "A bitwise == host pler_gate_x_one (every 97th row-stream)";
            return r;
        };
        k.kernel_b = "ple_gate_xs";
        const hip::Function fb = c.k.ple_gate_xs;
        k.call_b = [launchB, fb](std::uint64_t) { launchB(fb); };
        k.b_rule = "bitwise ==";
        k.bitwise_b = [&c, ka, kb, ga, gb, key, launchA, launchB, fb, &k, n, HC, W]() -> std::pair<std::size_t, std::size_t> {
            ka->up(key);
            kb->up(key);
            launchA(k.fa);
            launchB(fb);
            c.sync();
            const auto g1 = ga->down<float>(static_cast<std::size_t>(n) * HC), g2 = gb->down<float>(static_cast<std::size_t>(n) * HC);
            const auto x1 = ka->down<float>(static_cast<std::size_t>(n) * W), x2 = kb->down<float>(static_cast<std::size_t>(n) * W);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < g1.size(); ++i) bad += std::memcmp(&g1[i], &g2[i], 4) != 0;
            for (std::size_t i = 0; i < x1.size(); ++i) bad += std::memcmp(&x1[i], &x2[i], 4) != 0;
            std::printf("   plegs n %d: B vs A %zu of %zu values differ (gate + x, bitwise)\n", n, bad, g1.size() + x1.size());
            return {g1.size() + x1.size(), bad};
        };
        runCell(e, k);
    }
}

// ---------------------------------------------------------------- hcn (v0252-qwen4-8hcn)
void benchHcn(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "hcn";
    if (!c.k.hc_comb_norm_v4xh || !c.k.hc_comb_norm_v4xt) {
        c.rep.skip("hcn", "bench hc_comb_norm_v4xt", "kernel not in this code object");
        return;
    }
    const int E = 2048, HC = 4, W = E * HC, op = 1;
    const float eps = 1e-6f;
    std::mt19937 rng(20261210u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto fill = [&](std::size_t n, float sc, float off) {
        std::vector<float> v(n);
        for (float& x : v) x = off + sc * u(rng);
        return v;
    };
    const std::vector<float> gam = fill(W, 0.5f, 1.0f);
    auto dg = std::make_shared<Buf>(gam);
    for (const int n : {2048, 8192}) {
        const std::vector<float> res = fill(static_cast<std::size_t>(n) * W, 4.0f, 0.0f), x = fill(static_cast<std::size_t>(n) * E, 2.0f, 0.0f),
                                 inj = fill(static_cast<std::size_t>(n) * HC, 2.0f, 0.0f);
        auto dx = std::make_shared<Buf>(x), dinj = std::make_shared<Buf>(inj);
        auto ra = std::make_shared<Buf>(res), rb = std::make_shared<Buf>(res);
        auto ha = std::make_shared<Buf>(static_cast<std::size_t>(n) * W * 2), hb = std::make_shared<Buf>(static_cast<std::size_t>(n) * W * 2);
        Cell k;
        const std::string cell = "qwen4.E2048.hc4.n" + std::to_string(n);
        k.ci = e.info("hcn", "hc_comb_norm_v4xh", cell, "n" + std::to_string(n) + "_hc4_E2048");
        k.ci.settings = e.settings(ra->bytes() + dx->bytes() + ha->bytes(), 1);
        k.kernel = k.ci.kernel;
        k.fa = c.k.hc_comb_norm_v4xh;
        auto launchA = [&c, ra, dx, dinj, dg, ha, n, E, HC, op, eps](hip::Function fn) {
            int ei = E, hi = HC, oi = op;
            float ep = eps;
            hip::launch(fn, {static_cast<unsigned>(n), static_cast<unsigned>(HC), 1}, {256, 1, 1}, 0, c.s, ra->p(), dx->p(), dinj->p(), dg->p(), ha->p(),
                        ei, hi, oi, ep);
        };
        auto launchB = [&c, rb, dx, dinj, dg, hb, n, E, HC, op, eps](hip::Function fn) {
            int ei = E, hi = HC, oi = op;
            float ep = eps;
            hip::launch(fn, {static_cast<unsigned>(n), 1, 1}, {256, 1, 1}, 0, c.s, rb->p(), dx->p(), dinj->p(), dg->p(), hb->p(), ei, hi, oi, ep);
        };
        k.call = [launchA](hip::Function fn, std::uint64_t) { launchA(fn); };  // in place: later calls combine into the previous res (timing only)
        k.run = [&c, ra, ha, res, launchA, n, W](hip::Function fn) {
            ra->up(res);
            launchA(fn);
            c.sync();
            std::vector<float> o = ra->down<float>(static_cast<std::size_t>(n) * W);
            const std::vector<std::uint16_t> h = ha->down<std::uint16_t>(static_cast<std::size_t>(n) * W);
            o.reserve(o.size() + h.size());
            for (const std::uint16_t v : h) o.push_back(h2f(v));
            return o;
        };
        k.verify = [res, x, inj, gam, n, E, HC, W, eps](const std::vector<float>& got) {
            // A = hc_comb_norm_v4xh vs the host formulas (kernels/shared/hc_rows.h, double norm) on every 37th (row, stream), as a
            // tolerance: the host expf / no FMA contraction differ from the device in the last bits of res (8hcn fix1: the first
            // version asked res bitwise and failed every row, max|d| 0 because it never set max_err), and the norm sums in another
            // order. Bounds: res 1e-5 of the row max, xh 1e-3 of the row max (f16 rounding 4.9e-4 + the sum order); max_err =
            // worst |err| / bound over both. The real check of this family is B bitwise == A (bitwise_b).
            Result r;
            r.kind = Kind::tol;
            std::size_t bad = 0, cnt = 0;
            double worst = 0.0, rmax = 0.0, hmax = 0.0;
            for (int idx = 0; idx < n * HC; idx += 37) {
                const int t = idx / HC, s = idx % HC;
                const std::size_t row = static_cast<std::size_t>(idx) * E;
                const float w = hcr_comb_w(inj[static_cast<std::size_t>(idx)]);
                double ss = 0.0, mr = 0.0;
                std::vector<double> rr(static_cast<std::size_t>(E));
                for (int i = 0; i < E; ++i) {
                    const std::size_t ii = static_cast<std::size_t>(i);
                    rr[ii] = static_cast<double>(res[row + ii]) + static_cast<double>(x[static_cast<std::size_t>(t) * E + ii]) * w;
                    ss += rr[ii] * rr[ii];
                    mr = std::max(mr, std::fabs(rr[ii]));
                }
                const double sc = 1.0 / std::sqrt(ss / E + eps);
                double dr = 0.0, dh = 0.0, mh = 0.0;
                for (int i = 0; i < E; ++i) {
                    const std::size_t ii = static_cast<std::size_t>(i);
                    const double ref = rr[ii] * sc * gam[static_cast<std::size_t>(s) * E + ii];
                    mh = std::max(mh, std::fabs(ref));
                    const double gr = got[row + ii], gh = got[static_cast<std::size_t>(n) * W + row + ii];
                    dr = std::max(dr, std::isfinite(gr) ? std::fabs(gr - rr[ii]) : 1e30);
                    dh = std::max(dh, std::isfinite(gh) ? std::fabs(gh - ref) : 1e30);
                }
                const double er = dr / (1e-5 * std::max(mr, 1e-30)), eh = dh / (1e-3 * std::max(mh, 1e-30));
                rmax = std::max(rmax, dr / std::max(mr, 1e-30));
                hmax = std::max(hmax, dh / std::max(mh, 1e-30));
                worst = std::max(worst, std::max(er, eh));
                bad += (er > 1.0 || eh > 1.0) ? 1 : 0;
                ++cnt;
            }
            r.n = cnt;
            r.mismatches = bad;
            r.max_err = worst;
            r.metric = worst;
            r.pass = bad == 0;
            char nb[160];
            std::snprintf(nb, sizeof(nb), "res max rel %.3g (bound 1e-5), xh max rel %.3g (bound 1e-3)", rmax, hmax);
            r.note = nb;
            std::printf("   hcn n %d: A vs host: %s\n", n, nb);
            r.name = "A res within 1e-5, xh within 1e-3 of the row max of the host formulas (every 37th row-stream)";
            return r;
        };
        k.kernel_b = "hc_comb_norm_v4xt";
        const hip::Function fb = c.k.hc_comb_norm_v4xt;
        k.call_b = [launchB, fb](std::uint64_t) { launchB(fb); };
        k.b_rule = "bitwise (res and the f16 xn) ==";
        k.bitwise_b = [&c, ra, rb, ha, hb, res, launchA, launchB, fb, &k, n, W]() -> std::pair<std::size_t, std::size_t> {
            ra->up(res);
            rb->up(res);
            launchA(k.fa);
            launchB(fb);
            c.sync();
            const auto r1 = ra->down<std::uint32_t>(static_cast<std::size_t>(n) * W), r2 = rb->down<std::uint32_t>(static_cast<std::size_t>(n) * W);
            const auto h1 = ha->down<std::uint16_t>(static_cast<std::size_t>(n) * W), h2 = hb->down<std::uint16_t>(static_cast<std::size_t>(n) * W);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < r1.size(); ++i) bad += (r1[i] != r2[i]) + (h1[i] != h2[i]);
            std::printf("   hcn n %d: B vs A differing values %zu of %zu (res + xh)\n", n, bad, r1.size() * 2);
            return {r1.size() * 2, bad};
        };
        runCell(e, k);
    }
}

}  // namespace

const char* const kBenchFamilies[] = {"gemv", "gemvh", "gemm", "attn", "moe", "gdn", "fdq", "ggemv", "ws4r", "silu", "lsplit", "argmax", "moepc", "dq4s", "ws4s", "w4a4p", "w4q", "headq", "pleg", "hcn", "fdq8", "plegs"};

bool benchFamilyKnown(const std::string& f) {
    for (const char* n : kBenchFamilies)
        if (f == n) return true;
    return false;
}

void runBench(Ctx& c, const BenchOpts& o) {
    Env e(c, o);
    if (!o.jsonl.empty() && !e.out.open(o.jsonl)) {
        Result r;
        r.family = "bench";
        r.name = "cannot open --jsonl " + o.jsonl;
        r.pass = false;
        c.rep.add(r);
        return;
    }
    e.target = o.rot_target ? o.rot_target : rotationTarget(o.gpu_arch);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "state=%s;burst_idle=%g;max_cell_s=%g;rel=%g;min_block_us=%g;warmup_ms=%g", o.state.c_str(), o.cfg.burst_idle_s,
                  o.cfg.max_cell_s, o.cfg.rel_target, o.cfg.min_block_us, o.cfg.warmup_ms);
    e.settings0 = buf;
    if (!o.ab_hsaco.empty()) {
        std::FILE* fp = std::fopen(o.ab_hsaco.c_str(), "rb");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            e.ximage.resize(static_cast<std::size_t>(std::ftell(fp)));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(e.ximage.data(), 1, e.ximage.size(), fp) != e.ximage.size()) e.ximage.clear();
            std::fclose(fp);
        }
        if (e.ximage.empty()) {
            Result r;
            r.family = "bench";
            r.name = "--ab: cannot read " + o.ab_hsaco;
            r.pass = false;
            c.rep.add(r);
            return;
        }
        e.xmod = hip::Module::loadData(e.ximage.data(), c.mod.arch());
        e.have_b = true;
        std::printf("   --ab candidate %s (sha256 %s)\n", o.ab_hsaco.c_str(), o.code_hash_b.c_str());
    }
    std::printf("   rotation target %.0f MB, cap %.0f MB; %s\n", e.target / 1048576.0, o.rot_cap / 1048576.0, e.settings0.c_str());
    setAnchor(e);
    struct F {
        const char* name;
        void (*fn)(Env&);
    };
    const F fams[] = {{"gemv", benchGemv}, {"gemvh", benchGemvh}, {"gemm", benchGemm}, {"attn", benchAttnDecode}, {"moe", benchMoe}, {"gdn", benchGdn},
                      {"fdq", benchFdq}, {"ggemv", benchGGemv}, {"ws4r", benchWs4r}, {"silu", benchSilu}, {"lsplit", benchLsplit},
                      {"argmax", benchArgmax}, {"moepc", benchMoepc}, {"dq4s", benchDq4s}, {"ws4s", benchWs4s}, {"w4a4p", benchW4a4p}, {"w4q", benchW4q},
                      {"headq", benchHeadq}, {"pleg", benchPleg}, {"hcn", benchHcn}, {"fdq8", benchFdq8}, {"plegs", benchPlegs}};
    for (const F& f : fams) {
        if (!o.families.count(f.name)) continue;
        std::printf("== bench %s\n", f.name);
        c.beginFamily(std::string("bench ") + f.name);  // v0252-ktrng: own stream per bench family
        std::fflush(stdout);
        try {
            f.fn(e);
        } catch (const std::exception& ex) {
            Result r;
            r.family = f.name;
            r.name = std::string("bench exception: ") + ex.what();
            r.pass = false;
            c.rep.add(r);
        }
    }
    std::printf("bench: %d rows written%s, %d burst idles, %d groups past %g s\n", e.rows_written,
                o.jsonl.empty() ? " (no --jsonl: console only)" : (" to " + o.jsonl).c_str(), e.bench.bursts(), e.bench.overruns(), o.cfg.burst_s);
    std::printf("bench timer: %lld blocks, %lld retried, %lld invalid after the retry%s%s\n", static_cast<long long>(g_timer->blocks),
                static_cast<long long>(g_timer->retries), static_cast<long long>(g_timer->invalid), g_timer->last_invalid.empty() ? "" : "; last: ",
                g_timer->last_invalid.c_str());
    g_anchor_w.clear();
    g_anchor_xq.reset();
    g_anchor_xd.reset();
    g_anchor_y.reset();
}

}  // namespace kt
