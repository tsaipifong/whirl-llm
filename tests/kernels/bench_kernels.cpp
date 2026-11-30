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
//   ws4r  in-object A/B: attn_wsplit1 / attn_wsplit2 (_q8) vs attn_ws4r1 / 2 [b] (_q8) (gfx1201 decode / verify
//         attention, Swift 24 / 4 heads, L 2k..128k, 1 / 2 / 4 rows; v0252-ws4r97)
//   silu  in-object A/B (v0252-silu, gfx1201): silu_mul_x8h vs silu_mul_x8w / silu_mul_x8w4 on the real Ornith f16 g / u of
//         kt::siluRealGu (rt_code2k / 8k / 32k last full forward, layer 20), B bitwise == A first, then ABBA pairs
//   lsplit in-object A/B of the decode / verify attention split count: attn_ws4r* + attn_combine over today's 64 splits vs the
//         machine-fill grid (v0252-l2split; Swift q8 / f16, Ornith f16; L x rows x blocks; tolerance check, not bitwise)
//   ggemv gemvq_nt<N>r2_mxfp4 vs gemvk_nt<N>v1..9_mxfp4 (gfx1151 verify GEMV, N = every gemvk width 2..8 of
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
// Weights: --mx (Swift-1.5 27B MXFP4-A) for gemv / gemvh / gemm / anchor, --moemx (Ornith-1.5-35B-A3B MXFP4) for moe;
// without a model the cells use synthetic MXFP4 blocks of the same shapes (cell names start with "synthetic.").

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>

#include "../../kernels/moep_map.h"  // v0252-8sdet: moep::fxLimit / kFxShift (family moepc)
#include "argmax_key.h"  // AM_WS_BYTES (family argmax, v0252-f1arg)
#include "cpu_ref.h"
#include "kt_bench.h"
#include "kt_fdq_stride.h"  // v0252-gemm8s3: --fdq-stride rows (K 6144 stride test)
#include "kt_dq4s.h"  // v0252-8sq5: family dq4s cell table, geometric-mean judge line
#include "kt_ws4s.h"  // v0252-8sws: family ws4s cell table (attn_ws4 / attn_ws4g split count)
#include "kt_ggemv_widths.h"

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
    // v0252-gemmlat (family fdq, kt.h kFqAblation): B is a measurement-only ablation; its output is wrong by design, so
    // bitwise_b is not run (no check row), B is timed only, and every row of the cell is marked (markAblationRow)
    bool ablation = false;
};

// family fdq: A = k.fa through k.call, B = k.call_b of the same object; rows A / B (variant=A / B) and the paired ratio
// B / A (metric kern.<family>.<kernel_b>.ab_ratio, extra a_kernel, in_object)
void runCellInObject(Env& e, Cell& k) {
    Ctx& c = e.c;
    if (e.have_b) std::printf("   %s: in-object A/B, --ab ignored for this cell\n", k.ci.cell.c_str());
    if (k.ablation) {
        std::printf("   %s %s: %s (measurement-only ablation: timed only, no product verdict may use these rows)\n", k.kernel_b.c_str(),
                    k.ci.cell.c_str(), kAblationRule);
    } else {
        const auto [nb, mb] = k.bitwise_b();
        Result rb;
        rb.kind = Kind::invariant;
        rb.n = nb;
        rb.mismatches = mb;
        rb.pass = nb > 0 && mb == 0;
        rb.name = "bench " + k.kernel_b + " " + k.ci.cell + ": " + k.b_rule + " " + k.kernel + " (full output)";
        c.rep.add(rb);
        if (!rb.pass) {
            std::printf("   %s %s: B is not %s A (%zu of %zu values differ), no timing row\n", k.kernel_b.c_str(), k.ci.cell.c_str(), k.b_rule.c_str(),
                        mb, nb);
            return;
        }
    }
    e.bench.beforeCell();
    k.ci.started = wb::iso_now();
    const BlockFn ba = hipBlock(c, [&k, f = k.fa](std::uint64_t r) { k.call(f, r); });
    const BlockFn bb = hipBlock(c, [&k](std::uint64_t r) { k.call_b(r); });
    const AbStats ab = e.bench.runAB(ba, bb);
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
    wb::Row raw = cellRow(ca, sa, e.o.tool_ver);
    if (k.ablation) markAblationRow(raw);
    e.write(raw);
    wb::Row rbw = cellRow(cb, sb, e.o.tool_ver);
    if (k.ablation)
        markAblationRow(rbw);
    else
        rbw.extra.push_back({"b_bitwise", "true"});
    e.write(rbw);
    CellInfo cr = k.ci;
    cr.kernel = k.kernel_b;
    wb::Row rr = abRow(cr, ab, e.o.tool_ver, e.o.code_hash);
    if (k.ablation)
        markAblationRow(rr);
    else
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
    k.ci.started = wb::iso_now();
    const BlockFn ba = hipBlock(c, [&k, f = k.fa](std::uint64_t r) { k.call(f, r); });
    if (!fb) {
        const CellStats cs = e.bench.run(ba);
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
// gfx1151 gemvk variants v1..v9 (gemv_gk.hip), N = every width WHIRL_GEMV_K can select (kt::ggemvBenchNts() = 2..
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
    // v0252-gemmlat: plus the measurement-only ablations (kt.h kFqAblation, only in the -DWHIRL_FQ_ABL_PROTOS=1 kt object),
    // likewise only when --fdq-v names them; they are timed only (Cell::ablation)
    struct FqB {
        std::string name;
        wk::GemmCfg g;
        bool ablation = false;
    };
    std::vector<FqB> cand;
    for (std::size_t fi = 0; fi < wk::kGemmFqCfgs.size(); ++fi) cand.push_back({wk::kGemmFqNames[fi], wk::kGemmFqCfgs[fi]});
    if (!e.o.fdq_v.empty()) {
        for (const FqProto& pv : kFqProto) cand.push_back({pv.name, wk::kGemmFqCfgs[static_cast<std::size_t>(pv.base)]});
        for (const FqProto& pv : kFqAblation) cand.push_back({pv.name, wk::kGemmFqCfgs[static_cast<std::size_t>(pv.base)], true});
        // v0252-gemmlat round 2: the bench-only geometry prototypes (kt.h kFqGeomProto; own grid, bitwise-gated like a slot)
        for (const FqGeomProto& gp : kFqGeomProto) cand.push_back({gp.name, gp.g});
    }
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
            r.name = "bench fdq: --fdq-v " + v + " is neither a gemmfq slot nor a kt.h kFqProto / kFqGeomProto prototype nor a kFqAblation ablation";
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
    // v0252-gemm8s3 round 2: --fdq-stride = ONLY the kt_fdq_stride.h rows, in the order given (the K 6144 stride test); a Swift
    // row without --mx or with another shape fails (never a silent skip); synthetic rows are kt randomMat MXFP4, k6144w's rows
    // padded to its w_row_bytes (zeros the kernel never reads). Every row uses the c2 pair as A (the Swift tuned config).
    for (const std::string& rn : e.o.fdq_stride) {
        const kt::fdqstride::Row* sr = kt::fdqstride::find(rn);
        if (!sr) continue;  // the parser already refused unknown names
        HostMat m;
        std::string label = "synth", tensor = sr->name;
        if (sr->tensor) {
            const whirl::gguf::File* f = c.open(c.models.mx);
            if (f && f->tensor(sr->tensor)) m = loadMat(*f, sr->tensor);
            label = "swift";
            tensor = sr->tensor;
        } else {
            m = randomMat(c, QType::mxfp4, sr->nrows, sr->ncols);
        }
        if (m.type != QType::mxfp4 || m.nrows != sr->nrows || m.ncols != sr->ncols) {
            Result r;
            r.name = "bench fdq --fdq-stride " + rn + ": " + (sr->tensor ? std::string(sr->tensor) + " not in --mx or not MXFP4 " : "") +
                     shapeStr(sr->nrows, sr->ncols) + " (got " + shapeStr(m.nrows, m.ncols) + ")";
            r.pass = false;
            c.rep.add(r);
            std::printf("   fdq: %s (FAIL)\n", r.name.c_str());
            continue;
        }
        if (static_cast<int>(m.row_bytes) != sr->w_row_bytes) {
            m.data = kt::fdqstride::padRows(m.data, m.nrows, m.row_bytes, static_cast<std::size_t>(sr->w_row_bytes));
            m.row_bytes = static_cast<std::size_t>(sr->w_row_bytes);
        }
        ws.push_back({label, tensor, m, 2});
    }
    if (e.o.fdq_stride.empty()) {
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
            // v0252-gemm8s3 round 3: --fdq-cond (only with --fdq-stride) = one cell per condition (kt_fdq_stride.h kConds);
            // without it one unnamed base cell, exactly as before. Rotated X / Y copies only when a condition asks for them.
            const std::vector<std::string> conds =
                e.o.fdq_cond.empty() || e.o.fdq_stride.empty() ? std::vector<std::string>{""} : e.o.fdq_cond;
            std::vector<Buf> xr, yr;
            for (const std::string& cn : conds) {
                const kt::fdqstride::Cond* cd = cn.empty() ? &kt::fdqstride::kConds[0] : kt::fdqstride::findCond(cn);
                if (cd && cd->rot_x && xr.empty())
                    for (int i = 0; i < kt::fdqstride::rotCopies(xh.size() * 2); ++i) xr.emplace_back(xh);
                if (cd && cd->rot_y && yr.empty())
                    for (int i = 0; i < kt::fdqstride::rotCopies(static_cast<std::size_t>(n) * nrows * 4); ++i) {
                        yr.emplace_back(static_cast<std::size_t>(n) * nrows * 4);
                        yr.back().zero();
                    }
            }
            for (const std::string& cn : conds)
            for (const FqB& sb : slots) {
                const kt::fdqstride::Cond* cd = cn.empty() ? &kt::fdqstride::kConds[0] : kt::fdqstride::findCond(cn);
                if (!cd) continue;  // the parser refused unknown names
                const int acc = cd->acc ? 1 : 0;
                const bool rot_x = cd->rot_x, rot_y = cd->rot_y;
                const wk::GemmCfg g = sb.g;
                const hip::Function fb = c.fnOpt(std::string("gemmfq_") + sb.name + "_mxfp4");
                Cell k;
                // the cell names the B slot too: the A row of each slot's cell is its own pair measurement
                k.ci = e.info("fdq", a_name, fw.label + "." + shortName(fw.tensor) + ".n" + std::to_string(n) + "." + sb.name + (cn.empty() ? "" : ".c" + cn),
                              shapeStr(nrows, ncols));
                k.ci.settings = e.settings(static_cast<std::uint64_t>(wc.n()) * m.data.size(), wc.n());
                k.ci.flops = 2.0 * n * nrows * ncols;
                k.kernel = a_name;
                k.kernel_b = std::string("gemmfq_") + sb.name + "_mxfp4";
                if (sb.ablation) {
                    k.ablation = true;
                    k.b_rule = kAblationRule;
                }
                if (cd != &kt::fdqstride::kConds[0]) k.ablation = true;  // condition cells: shipped kernel, timed only (y accumulates)
                k.fa = ga;
                auto launch_dq = [&c, &wc, w16, dq, groups, rb, ncols, nrows](std::uint64_t r) {
                    hip::launch(dq, {static_cast<unsigned>(std::min<std::uint64_t>((groups + 255) / 256, 65535)), 1, 1}, {256, 1, 1}, 0, c.s, wc.at(r),
                                rb, w16->p(), ncols, nrows);
                };
                auto pair = [&c, &x16, &y, w16, ac, ncols, nrows, n, launch_dq](hip::Function f, std::uint64_t r) {
                    launch_dq(r);
                    hip::launch(f, {cdiv(n, ac.bn), cdiv(nrows, ac.bm), 1}, {static_cast<unsigned>(ac.nth), 1, 1}, 0, c.s, w16->p(),
                                static_cast<std::uint64_t>(ncols) * 2, x16.p(), y.p(), ncols, nrows, n, 0);
                };
                // A: the shipped pair; for the pre condition the producer alone (T(GEMM after the producer) = T_B - T_A)
                // round 4: the producer variants and the clock probe come from the --ab object (scratch kt_pre.hip, measurement only)
                const kt::fdqstride::PreKind pk = cd->pre_kind;
                const bool clk = cd->clk;
                const hip::Function fprd = e.have_b ? e.xmod.getFunctionOpt("ktpre_read") : nullptr;
                const hip::Function fpwr = e.have_b ? e.xmod.getFunctionOpt("ktpre_write") : nullptr;
                const hip::Function fclk = e.have_b ? e.xmod.getFunctionOpt("probe_clock") : nullptr;
                const bool need_rd = pk == kt::fdqstride::PreKind::read;
                const bool need_wr = pk == kt::fdqstride::PreKind::write || pk == kt::fdqstride::PreKind::write_small;
                // round 5: non-temporal twins and the fill of the GEMM's own input X (the forward's producer -> GEMM pattern)
                const hip::Function fpwn = e.have_b ? e.xmod.getFunctionOpt("ktpre_write_nt") : nullptr;
                const hip::Function ffx = e.have_b ? e.xmod.getFunctionOpt("ktpre_fill") : nullptr;
                const hip::Function ffxn = e.have_b ? e.xmod.getFunctionOpt("ktpre_fill_nt") : nullptr;
                const bool need_wn = pk == kt::fdqstride::PreKind::write_nt, need_fx = pk == kt::fdqstride::PreKind::fill_x,
                           need_fxn = pk == kt::fdqstride::PreKind::fill_x_nt;
                if ((need_rd && !fprd) || (need_wr && !fpwr) || (clk && !fclk) || (need_wn && !fpwn) || (need_fx && !ffx) || (need_fxn && !ffxn)) {
                    Result r;
                    r.name = "bench fdq --fdq-cond " + cn + ": ktpre_read / ktpre_write / ktpre_write_nt / ktpre_fill / ktpre_fill_nt / probe_clock not in the --ab object (scratch kt_pre.hip)";
                    r.pass = false;
                    c.rep.add(r);
                    std::printf("   fdq: %s (FAIL)\n", r.name.c_str());
                    continue;
                }
                const std::uint64_t s16 = static_cast<std::uint64_t>(nrows) * ncols * 2 / 16;  // S = the dequant's w16 bytes
                // the write window as a mask (kt_pre.hip): all ones = a plain stream of S; prews = the 2 MiB window (2^17 x 16 B)
                const std::uint64_t mask16 = pk == kt::fdqstride::PreKind::write_small ? kt::fdqstride::kWriteSmallBytes / 16 - 1 : ~std::uint64_t(0);
                auto sink = std::make_shared<Buf>(std::size_t(4096));
                auto ring = std::make_shared<Buf>(std::size_t(1024) * 24);
                ring->zero();
                const std::uint64_t x16n16 = static_cast<std::uint64_t>(n) * ncols * 2 / 16;  // X = the GEMM's f16 input, n x K x 2 B
                // round 5 fix (gemm8s3-nt BLOCKED 13:11): prex / prexnt write the cell's OWN copy of X (xw) and that cell's GEMM reads it;
                // the shared x16 stays the host X (the A pair's input and the CPU check's), so no later cell sees the 1.0 fill
                const bool fill_x_now = pk == kt::fdqstride::PreKind::fill_x || pk == kt::fdqstride::PreKind::fill_x_nt;
                std::shared_ptr<Buf> xw = fill_x_now ? std::make_shared<Buf>(xh) : nullptr;
                auto launch_pre = [&c, xw, w16, sink, ring, fprd, fpwr, fpwn, ffx, ffxn, fclk, pk, clk, s16, mask16, x16n16, launch_dq](std::uint64_t r) {
                    using PK = kt::fdqstride::PreKind;
                    if (pk == PK::dq) launch_dq(r);
                    if (pk == PK::read) hip::launch(fprd, {1024, 1, 1}, {256, 1, 1}, 0, c.s, w16->p(), s16, sink->p());
                    if (pk == PK::write || pk == PK::write_small)
                        hip::launch(fpwr, {1024, 1, 1}, {256, 1, 1}, 0, c.s, w16->p(), s16, mask16, 0x3c003c00u);
                    if (pk == PK::write_nt) hip::launch(fpwn, {1024, 1, 1}, {256, 1, 1}, 0, c.s, w16->p(), s16, ~std::uint64_t(0), 0x3c003c00u);
                    if (pk == PK::fill_x) hip::launch(ffx, {1024, 1, 1}, {256, 1, 1}, 0, c.s, xw->p(), x16n16, 0x3c003c00u);
                    if (pk == PK::fill_x_nt) hip::launch(ffxn, {1024, 1, 1}, {256, 1, 1}, 0, c.s, xw->p(), x16n16, 0x3c003c00u);
                    if (clk) hip::launch(fclk, {1, 1, 1}, {32, 1, 1}, 0, c.s, ring->p() + (r % 1024) * 24, 5000);
                };
                const bool pre_any = kt::fdqstride::aIsProducer(*cd);
                if (pre_any)
                    k.call = [launch_pre](hip::Function, std::uint64_t r) { launch_pre(r); };
                else
                    k.call = pair;
                k.call_b = [&c, &wc, &x16, &y, &xr, &yr, xw, fill_x_now, fb, g, rb, ncols, nrows, n, acc, rot_x, rot_y, pre_any, launch_pre](std::uint64_t r) {
                    if (pre_any) launch_pre(r);
                    const DevPtr xp = fill_x_now ? xw->p() : rot_x ? xr[static_cast<std::size_t>(r % xr.size())].p() : x16.p();
                    const DevPtr yp = rot_y ? yr[static_cast<std::size_t>(r % yr.size())].p() : y.p();
                    hip::launch(fb, {cdiv(n, g.bn), cdiv(nrows, g.bm), 1}, {static_cast<unsigned>(g.nth), 1, 1}, 0, c.s, wc.at(r), rb, xp, yp,
                                ncols, nrows, n, acc);
                };
                k.run = [&c, &y, n, nrows, cr, ct, pair](hip::Function f) {
                    y.fill(0xff);
                    pair(f, 0);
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
                if (clk) {  // round 4: the probe's shader MHz over every launch of the cell (A and B both ran it)
                    c.sync();
                    const std::vector<std::uint64_t> rv = ring->down<std::uint64_t>(std::size_t(1024) * 3);
                    std::vector<double> mhz;
                    for (std::size_t i = 0; i < 1024; ++i)
                        if (rv[i * 3 + 1] > 0) mhz.push_back(static_cast<double>(rv[i * 3]) / static_cast<double>(rv[i * 3 + 1]) * 100.0);
                    std::sort(mhz.begin(), mhz.end());
                    const auto q = [&mhz](double p) { return mhz.empty() ? 0.0 : mhz[static_cast<std::size_t>(p * (mhz.size() - 1))]; };
                    std::printf("   fdqclock %s mhz_med %.1f p10 %.1f p90 %.1f n %zu (slots of the last 1024 launches)\n", k.ci.cell.c_str(), q(0.5),
                                q(0.1), q(0.9), mhz.size());
                }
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

// v0252-gemmlat round 10: the routings of the expert-GEMM benches moepgu / moepdhs. With WHIRL_KT_MOE_ROUTE=<file> (the raw int32
// ids of ONE prefill forward, layer-major [L][n][K], as `whirl chat` WHIRL_DUMP_MOE writes it; WHIRL_KT_MOE_ROUTE_N = n tokens,
// WHIRL_KT_MOE_ROUTE_L = MoE layers, default 40, WHIRL_KT_MOE_ROUTE_LAYERS = the layers to time, default 0,<L/2>,<L-1>,
// WHIRL_KT_MOE_ROUTE_TAG = a name for the cells, default "real") only those real layers; else Zipf(1.0) n 2048 and uniform n 64.
// A bad file is a FAIL (Result), never a silent fallback.
struct MoeRouting {
    std::string name;
    int n;
    std::vector<int> ids;
};
std::vector<MoeRouting> moeBenchRoutings(Ctx& c, int K, int R) {
    std::vector<MoeRouting> out;
    const char* path = std::getenv("WHIRL_KT_MOE_ROUTE");
    if (path != nullptr && *path != 0) {
        auto envInt = [](const char* k, int d) {
            const char* v = std::getenv(k);
            return v != nullptr && *v != 0 ? std::atoi(v) : d;
        };
        const int n = envInt("WHIRL_KT_MOE_ROUTE_N", 0), L = envInt("WHIRL_KT_MOE_ROUTE_L", 40);
        const char* tg = std::getenv("WHIRL_KT_MOE_ROUTE_TAG");
        const std::string tag = tg != nullptr && *tg != 0 ? tg : "real";
        std::vector<std::int32_t> all;
        {
            std::ifstream in(path, std::ios::binary);
            in.seekg(0, std::ios::end);
            const std::streamoff bytes = in ? static_cast<std::streamoff>(in.tellg()) : 0;
            in.seekg(0);
            all.resize(static_cast<std::size_t>(bytes / 4));
            if (bytes > 0) in.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size() * 4));
        }
        std::vector<int> layers;
        if (const char* ls = std::getenv("WHIRL_KT_MOE_ROUTE_LAYERS"); ls != nullptr && *ls != 0) {
            for (const char* q = ls; *q;) {
                layers.push_back(std::atoi(q));
                while (*q && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        } else {
            layers = {0, L / 2, L - 1};
        }
        for (const int l : layers) {
            std::string err;
            std::vector<int> ids = moeRouteLayer(all, n, K, L, l, R, &err);
            if (ids.empty()) {
                Result r;
                r.name = std::string("bench moe routing file ") + path + " layer " + std::to_string(l) + ": " + err;
                r.pass = false;
                c.rep.add(r);
                continue;
            }
            out.push_back({tag + "L" + std::to_string(l), n, std::move(ids)});
        }
        return out;
    }
    out.push_back({"zipf", 2048, moepcZipf(c.rng, 2048, K, R)});
    {  // uniform top-K: K distinct experts per token
        const int n = 64;
        std::vector<int> ids(static_cast<std::size_t>(n) * K), all(static_cast<std::size_t>(R));
        std::iota(all.begin(), all.end(), 0);
        for (int t = 0; t < n; ++t) {
            std::shuffle(all.begin(), all.end(), c.rng);
            std::copy(all.begin(), all.begin() + K, ids.begin() + static_cast<std::ptrdiff_t>(t) * K);
        }
        out.push_back({"uniform", n, std::move(ids)});
    }
    return out;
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

// ---------------------------------------------------------------- moepgu (v0252-gemmlat round 6, PLAN V1-53, gfx1151)
// Measurement-only ablations of the 8060S MoE prefill gate + up expert kernel (kernel SOP step 5): in-object A/B (ABBA) of
// A = gemm_moepfqgu_g64n64k64_mxfp4 (the shipped kernel, kMoepDefault.gu with WHIRL_MOEP_FQ on) vs B = each kt.h
// kMoepGuAblation kernel present in the code object (only the kt-only object built with -DWHIRL_FQ_ABL_PROTOS=1 has them):
// Ornith layer 0 gate / up experts (--moemx), Zipf(1.0) routing (as bench moepc and kt moemx), n = 2048 tokens (the balance 2k
// forward), random f16 gathered activations, tiles from moe_tiles with the variant's token tile. B is never compared (output
// wrong by design): rows marked by markAblationRow; A is checked finite (kt moemx checks A's bits).
// v0252-gemmlat round 7: + the bench-only gate + up prototypes (kt.h kMoepGuProto; same token tile and row block as the shipped
// variant, so the same tile list and grid) as same-bits B: timed only after the full-output bitwise row (B == A); + a second
// routing that stresses short expert groups: uniform top-K at n = 64 (512 pairs over 256 experts: 1-8 rows per expert).
void benchMoepGu(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "moepgu";
    const int gv = wk::kMoepDefault.gu;
    const hip::Function fa = c.k.moep_fq_gu[gv];
    if (!fa || !c.k.moe_tiles) {
        c.rep.skip("moepgu", "bench gemm_moepfqgu", "kernel not in this code object");
        return;
    }
    struct GuB {
        std::string suffix;
        hip::Function fb;
        bool ablation;
    };
    std::vector<GuB> bs;
    for (const char* an : kMoepGuAblation)
        if (const hip::Function fb = c.fnOpt(std::string("gemm_moepfqgu_") + an + "_mxfp4")) bs.push_back({an, fb, true});
    for (const wk::MoepGuVariant& pv : kMoepGuProto)
        if (const hip::Function fb = c.fnOpt(std::string("gemm_moepfqgu_") + pv.name + "_mxfp4")) {
            if (pv.gr != wk::kMoepGu[gv].gr || pv.bn != wk::kMoepGu[gv].bn) {
                Result r;
                r.name = std::string("bench moepgu: prototype ") + pv.name + " needs the shipped variant's gr / bn (one tile list and grid)";
                r.pass = false;
                c.rep.add(r);
                continue;
            }
            bs.push_back({pv.name, fb, false});
        }
    if (bs.empty()) {
        c.rep.skip("moepgu", "bench gemm_moepfqgu ablations / prototypes",
                   "no kt.h kMoepGuAblation / kMoepGuProto kernel in this code object (kt-only objects: -DWHIRL_FQ_ABL_PROTOS=1 / -DWHIRL_FQ_GU128_PROTO=1)");
        return;
    }
    const whirl::gguf::File* f = c.open(c.models.moemx);
    const int layer = 0;
    const std::string tg = "blk.0.ffn_gate_exps.weight", tu = "blk.0.ffn_up_exps.weight";
    if (!f || !f->tensor(tg) || !f->tensor(tu) || f->tensor(tg)->type != whirl::gguf::GgmlType::mxfp4 || f->tensor(tu)->type != whirl::gguf::GgmlType::mxfp4) {
        c.rep.skip("moepgu", "bench gemm_moepfqgu", "needs --moemx (Ornith MXFP4) with " + tg + " / " + tu);
        return;
    }
    const HostMat gate = loadMat(*f, tg), up = loadMat(*f, tu);
    const int R = static_cast<int>(f->getUintOr("qwen35moe.expert_count", 256));
    const int K = static_cast<int>(f->getUintOr("qwen35moe.expert_used_count", 8));
    const int E = gate.ncols, F = gate.nrows / R;
    if (E % 256 != 0 || F % 256 != 0) {
        c.rep.skip("moepgu", "bench gemm_moepfqgu", "shape not fq-able (E / F % 256)");
        return;
    }
    auto dgate = std::make_shared<Buf>(gate.data), dup = std::make_shared<Buf>(up.data);
    const std::uint64_t grb = gate.row_bytes;
    const wk::MoepGuVariant& vg = wk::kMoepGu[gv];
    for (const MoeRouting& rt : moeBenchRoutings(c, K, R)) {  // v0252-gemmlat round 10: + WHIRL_KT_MOE_ROUTE (real routing)
        const int n = rt.n, pairs = n * K;
        const std::vector<int>& ids = rt.ids;
        std::vector<std::uint16_t> xg(static_cast<std::size_t>(pairs) * E);
        {
            const std::vector<float> a = c.randn(xg.size(), 0.5f);
            for (std::size_t i = 0; i < xg.size(); ++i) xg[i] = f2h(a[i]);
        }
        auto dids = std::make_shared<Buf>(ids), dx = std::make_shared<Buf>(xg);
        auto aout = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * F * 2);
        const int mt = (pairs + vg.bn - 1) / vg.bn + R;
        auto tiles = std::make_shared<Buf>(static_cast<std::size_t>(mt) * 16), ntl = std::make_shared<Buf>(16);
        hip::launch(c.k.moe_tiles, {1, 1, 1}, {1024, 1, 1}, 0, c.s, dids->p(), pairs, R, vg.bn, tiles->p(), ntl->p());
        c.sync();
        const unsigned grid = static_cast<unsigned>(mt) * cdiv(static_cast<std::uint64_t>(F), static_cast<std::uint64_t>(vg.gr));
        // v0252-gemmlat round 13: a prototype listed in kt.h kMoepGuDynLds is launched with that much dynamic LDS (g64n64k64o:
        // the shipped code at k128u's LDS = occupancy only); every other kernel, A included, with 0 as before
        std::vector<std::pair<hip::Function, unsigned>> dyn;
        for (const GuB& gb : bs)
            if (const unsigned d = moepGuDynLds(gb.suffix.c_str())) dyn.push_back({gb.fb, d});
        auto launch = [&c, dgate, dup, dx, aout, tiles, ntl, grb, grid, E, F, dyn](hip::Function fn) {
            unsigned sh = 0;
            for (const auto& d : dyn)
                if (d.first == fn) sh = d.second;
            hip::launch(fn, {grid, 1, 1}, {256, 1, 1}, sh, c.s, dgate->p(), dup->p(), grb, F, dx->p(), aout->p(), E, tiles->p(), ntl->p());
        };
        const std::string an = std::string("gemm_moepfqgu_") + vg.name + "_mxfp4";
        for (const GuB& gb : bs) {
            const std::string& suffix = gb.suffix;
            const hip::Function fb = gb.fb;
            Cell k;
            k.ci = e.info("moepgu", an, "ornith.l" + std::to_string(layer) + ".n" + std::to_string(n) + "." + rt.name + "." + suffix,
                          "E" + std::to_string(E) + "_F" + std::to_string(F) + "_R" + std::to_string(R) + "_K" + std::to_string(K));
            k.ci.settings = e.settings(static_cast<std::uint64_t>(gate.data.size() + up.data.size()), 1) + ";routing=" + rt.name + ";layer=0;gu=" + vg.name;
            k.ci.flops = 2.0 * pairs * (2.0 * F) * E;
            k.kernel = an;
            k.fa = fa;
            k.call = [launch](hip::Function fn, std::uint64_t) { launch(fn); };
            k.run = [&c, launch, aout, pairs, F](hip::Function fn) {
                aout->fill(0x00);
                launch(fn);
                c.sync();
                const auto h = aout->down<std::uint16_t>(static_cast<std::size_t>(pairs) * F);
                std::vector<float> got(h.size());
                for (std::size_t i = 0; i < h.size(); ++i) got[i] = h2f(h[i]);
                return got;
            };
            k.verify = [](const std::vector<float>& got) {
                Result r;
                r.kind = Kind::invariant;
                r.n = got.size();
                r.mismatches = static_cast<std::size_t>(std::count_if(got.begin(), got.end(), [](float v) { return !std::isfinite(v); }));
                r.pass = r.mismatches == 0;
                r.name = "A output finite (kt moemx checks A's bits)";
                return r;
            };
            k.kernel_b = std::string("gemm_moepfqgu_") + suffix + "_mxfp4";
            k.call_b = [launch, fb](std::uint64_t) { launch(fb); };
            if (gb.ablation) {
                k.ablation = true;
                k.b_rule = kAblationRule;
            } else {  // a same-bits prototype: B must give A's bits on the full output before it is timed
                k.bitwise_b = [&c, launch, aout, fa, fb, pairs, F]() -> std::pair<std::size_t, std::size_t> {
                    const std::size_t cnt = static_cast<std::size_t>(pairs) * F;
                    aout->fill(0xff);
                    launch(fa);
                    c.sync();
                    const auto ya = aout->down<std::uint16_t>(cnt);
                    aout->fill(0x7f);  // a different fill: an output B never writes cannot match A by accident
                    launch(fb);
                    c.sync();
                    const auto yb = aout->down<std::uint16_t>(cnt);
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < cnt; ++i) bad += ya[i] != yb[i];
                    return {cnt, bad};
                };
            }
            runCell(e, k);
        }
    }
}

// ---------------------------------------------------------------- moepdhs (v0252-gemmlat round 10, PLAN V1-53, gfx1151)
// Measurement-only ablations of the 8060S MoE prefill DOWN expert kernel of the balance / fast plan, gemm_moepfqdhs_<v>_mxfp4
// (v = kMoepDefault.dn, f16 outputs through the staged epilogue): in-object ABBA of A = the shipped kernel vs B = each kt.h
// kMoepDhsAblation kernel present in the object (kt-only object, -DWHIRL_FQ_ABL_PROTOS=1). Ornith layer 0 down experts
// (--moemx), the routings of moeBenchRoutings (WHIRL_KT_MOE_ROUTE = a real routing, else Zipf n 2048 + uniform n 64), random f16
// SwiGLU activations [pairs][F], tiles from moe_tiles with the variant's token tile. B is never compared (rows marked by
// markAblationRow); A is checked finite.
void benchMoepDhs(Env& e) {
    Ctx& c = e.c;
    c.rep.family = "moepdhs";
    const int dv = wk::kMoepDefault.dn;
    const hip::Function fa = c.k.moep_fq_dhs[dv];
    if (!fa || !c.k.moe_tiles) {
        c.rep.skip("moepdhs", "bench gemm_moepfqdhs", "kernel not in this code object");
        return;
    }
    std::vector<std::pair<std::string, hip::Function>> bs;
    for (const char* an : kMoepDhsAblation)
        if (const hip::Function fb = c.fnOpt(std::string("gemm_moepfqdhs_") + an + "_mxfp4")) bs.push_back({an, fb});
    if (bs.empty()) {
        c.rep.skip("moepdhs", "bench gemm_moepfqdhs ablations", "no kt.h kMoepDhsAblation kernel in this code object (kt-only object: -DWHIRL_FQ_ABL_PROTOS=1)");
        return;
    }
    const whirl::gguf::File* f = c.open(c.models.moemx);
    const int layer = 0;
    const std::string tn = "blk.0.ffn_down_exps.weight";
    if (!f || !f->tensor(tn) || f->tensor(tn)->type != whirl::gguf::GgmlType::mxfp4) {
        c.rep.skip("moepdhs", "bench gemm_moepfqdhs", "needs --moemx (Ornith MXFP4) with " + tn);
        return;
    }
    const HostMat down = loadMat(*f, tn);
    const int R = static_cast<int>(f->getUintOr("qwen35moe.expert_count", 256));
    const int K = static_cast<int>(f->getUintOr("qwen35moe.expert_used_count", 8));
    const int F = down.ncols, E = down.nrows / R;
    if (E % 256 != 0 || F % 256 != 0) {
        c.rep.skip("moepdhs", "bench gemm_moepfqdhs", "shape not fq-able (E / F % 256)");
        return;
    }
    auto ddown = std::make_shared<Buf>(down.data);
    const std::uint64_t drb = down.row_bytes;
    const wk::MoepDnVariant& vd = wk::kMoepDn[dv];
    for (const MoeRouting& rt : moeBenchRoutings(c, K, R)) {
        const int n = rt.n, pairs = n * K;
        std::vector<std::uint16_t> act(static_cast<std::size_t>(pairs) * F);
        {
            const std::vector<float> a = c.randn(act.size(), 0.5f);
            for (std::size_t i = 0; i < act.size(); ++i) act[i] = f2h(a[i]);
        }
        auto dids = std::make_shared<Buf>(rt.ids), dact = std::make_shared<Buf>(act);
        auto yout = std::make_shared<Buf>(static_cast<std::size_t>(pairs) * E * 2);
        const int mt = (pairs + vd.bn - 1) / vd.bn + R;
        auto tiles = std::make_shared<Buf>(static_cast<std::size_t>(mt) * 16), ntl = std::make_shared<Buf>(16);
        hip::launch(c.k.moe_tiles, {1, 1, 1}, {1024, 1, 1}, 0, c.s, dids->p(), pairs, R, vd.bn, tiles->p(), ntl->p());
        c.sync();
        const unsigned grid = static_cast<unsigned>(mt) * cdiv(static_cast<std::uint64_t>(E), static_cast<std::uint64_t>(vd.bm));
        auto launch = [&c, ddown, dact, yout, tiles, ntl, drb, grid, E, F](hip::Function fn) {
            hip::launch(fn, {grid, 1, 1}, {256, 1, 1}, 0, c.s, ddown->p(), drb, E, dact->p(), yout->p(), F, tiles->p(), ntl->p());
        };
        const std::string an = std::string("gemm_moepfqdhs_") + vd.name + "_mxfp4";
        for (const auto& [suffix, fb] : bs) {
            Cell k;
            k.ci = e.info("moepdhs", an, "ornith.l" + std::to_string(layer) + ".n" + std::to_string(n) + "." + rt.name + "." + suffix,
                          "E" + std::to_string(E) + "_F" + std::to_string(F) + "_R" + std::to_string(R) + "_K" + std::to_string(K));
            k.ci.settings = e.settings(static_cast<std::uint64_t>(down.data.size()), 1) + ";routing=" + rt.name + ";layer=0;dn=" + vd.name;
            k.ci.flops = 2.0 * pairs * static_cast<double>(E) * F;
            k.kernel = an;
            k.fa = fa;
            k.call = [launch](hip::Function fn, std::uint64_t) { launch(fn); };
            k.run = [&c, launch, yout, pairs, E](hip::Function fn) {
                yout->fill(0x00);
                launch(fn);
                c.sync();
                const auto h = yout->down<std::uint16_t>(static_cast<std::size_t>(pairs) * E);
                std::vector<float> got(h.size());
                for (std::size_t i = 0; i < h.size(); ++i) got[i] = h2f(h[i]);
                return got;
            };
            k.verify = [](const std::vector<float>& got) {
                Result r;
                r.kind = Kind::invariant;
                r.n = got.size();
                r.mismatches = static_cast<std::size_t>(std::count_if(got.begin(), got.end(), [](float v) { return !std::isfinite(v); }));
                r.pass = r.mismatches == 0;
                r.name = "A output finite (kt moemx checks A's bits)";
                return r;
            };
            k.kernel_b = std::string("gemm_moepfqdhs_") + suffix + "_mxfp4";
            const hip::Function fbb = fb;
            k.call_b = [launch, fbb](std::uint64_t) { launch(fbb); };
            k.ablation = true;
            k.b_rule = kAblationRule;
            runCell(e, k);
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

}  // namespace

const char* const kBenchFamilies[] = {"gemv", "gemvh", "gemm", "attn", "moe", "gdn", "fdq", "ggemv", "ws4r", "silu", "lsplit", "argmax", "moepc", "dq4s", "ws4s", "moepgu", "moepdhs"};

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
                      {"argmax", benchArgmax}, {"moepc", benchMoepc}, {"dq4s", benchDq4s}, {"ws4s", benchWs4s},
                      {"moepgu", benchMoepGu}, {"moepdhs", benchMoepDhs}};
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
