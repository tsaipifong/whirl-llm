// whirl-kernel-test families "gemvqw" (part of the default run) and "gemvqwbench" (timing only, --only gemvqwbench):
// the one-token Q8_0 int8 decode GEMV variants gemvqw<v>_q8_0 (kernels/shared/gemv_qw.h, v0252-qwen4-gemvq).
// SPDX-License-Identifier: Apache-2.0
// gemvqw: every variant in the code object against the production gemvq_q8_0 on the same int8 activations, single and
// grouped (3 matrices) launches, accumulate 0 / 1, Qwen4 decode shapes and tail row counts. v 1..6 (gqu / gqw) must be
// bit for bit equal; v 7..8 (gqk, split k) only change the summation order: |got - ref| <= 1e-4 |ref| + 1e-5 max|ref|.
// gemvqwbench: us per call and GB/s of weight bytes, gemvq_q8_0 vs every variant, the real Qwen4-35B-A3B Q8_0 decode
// shapes (n = 1; verify n >= 2 keeps gemvq_nt*, unchanged by this item).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kt.h"

namespace kt {

namespace {

constexpr int kNv = 9;

struct Act {
    Buf xq, xd;
};
Act makeAct(Ctx& c, int ncols) {
    const std::vector<float> x = c.randn(static_cast<std::size_t>(ncols));
    Buf dx(x);
    Act a{Buf(static_cast<std::size_t>(ncols)), Buf(static_cast<std::size_t>(ncols) / 32 * 4)};
    hip::launch(c.k.quantize_q8, {cdiv(static_cast<std::uint64_t>(ncols), 256), 1, 1}, {256, 1, 1}, 0, c.s, dx.p(), a.xq.p(), a.xd.p(), ncols);
    c.sync();
    return a;
}

hip::Function fn(Ctx& c, int v) {
    return v == 0 ? c.k.gemvq[static_cast<int>(QType::q8_0)] : c.k.gemvqw[static_cast<std::size_t>(v)];
}
unsigned rowsOf(int v) { return v == 0 ? 8u : wk::kGemvqwRows[static_cast<std::size_t>(v)]; }
unsigned threadsOf(int v) { return v == 0 ? 256u : wk::kGemvqwThreads[static_cast<std::size_t>(v)]; }

// grouped launch over up to 3 matrices (the host's Context::gemvKernels arguments)
void launchG(Ctx& c, int v, const std::vector<const Buf*>& ws, const std::vector<int>& nrows, std::uint64_t rb, const std::vector<DevPtr>& ys,
             const Act& a, int ncols, int acc) {
    wk::GvArgs g;
    unsigned nb = 0;
    for (std::size_t si = 0; si < ws.size(); ++si) {
        if (si == 1) g.b1 = static_cast<int>(nb);
        if (si == 2) g.b2 = static_cast<int>(nb);
        g.w[si] = ws[si]->p();
        g.y[si] = ys[si];
        g.rb[si] = rb;
        g.n[si] = nrows[si];
        nb += cdiv(static_cast<std::uint64_t>(nrows[si]), rowsOf(v));
    }
    hip::launch(fn(c, v), {nb, 1, 1}, {threadsOf(v), 1, 1}, 0, c.s, g, a.xq.p(), a.xd.p(), ncols, acc, DevPtr{0});
}

}  // namespace

void testGemvqw(Ctx& c) {
    c.rep.family = "gemvqw";
    if (!fn(c, 0)) return;
    struct Case {
        std::vector<int> rows;
        int ncols;
    };
    const std::vector<Case> cases = {{{260}, 8192}, {{8192}, 256}, {{2048}, 4096}, {{2048}, 512}, {{512, 512}, 2048},
                                     {{8192, 512, 512}, 2048}, {{7}, 768}, {{37, 100, 9}, 1280}, {{1}, 256}, {{64}, 2048}};
    for (const Case& cs : cases) {
        std::vector<HostMat> ms;
        std::vector<Buf> wb;
        for (int r : cs.rows) ms.push_back(randomMat(c, QType::q8_0, r, cs.ncols));
        for (const HostMat& m : ms) wb.emplace_back(m.data);
        std::vector<const Buf*> wp;
        for (const Buf& b : wb) wp.push_back(&b);
        const Act a = makeAct(c, cs.ncols);
        int total = 0;
        for (int r : cs.rows) total += r;
        std::string shape;
        for (std::size_t i = 0; i < cs.rows.size(); ++i) shape += (i ? "+" : "") + std::to_string(cs.rows[i]);
        shape += " x k " + std::to_string(cs.ncols);
        for (int acc = 0; acc < 2; ++acc) {
            const std::vector<float> init = c.randn(static_cast<std::size_t>(total), 3.0f);
            auto run = [&](int v) {
                std::vector<Buf> ys;
                std::vector<DevPtr> yp;
                std::size_t off = 0;
                for (int r : cs.rows) {
                    ys.emplace_back(std::vector<float>(init.begin() + static_cast<std::ptrdiff_t>(off), init.begin() + static_cast<std::ptrdiff_t>(off + r)));
                    off += static_cast<std::size_t>(r);
                }
                for (const Buf& y : ys) yp.push_back(y.p());
                launchG(c, v, wp, cs.rows, ms[0].row_bytes, yp, a, cs.ncols, acc);
                c.sync();
                std::vector<float> out;
                for (std::size_t i = 0; i < ys.size(); ++i) {
                    const auto d = ys[i].down<float>(static_cast<std::size_t>(cs.rows[i]));
                    out.insert(out.end(), d.begin(), d.end());
                }
                return out;
            };
            const std::vector<float> ref = run(0);
            for (int v = 1; v < kNv; ++v) {
                if (!fn(c, v)) continue;
                const std::vector<float> got = run(v);
                const std::string name = "gemvqw" + std::to_string(v) + "_q8_0 " + shape + " acc " + std::to_string(acc);
                if (v <= 6) {
                    c.rep.add(cmpExact(name + " == gemvq_q8_0", got, ref));
                } else {
                    double mx = 0;
                    for (float f : ref) mx = std::max(mx, static_cast<double>(std::fabs(f)));
                    std::vector<double> rd(ref.begin(), ref.end());
                    c.rep.add(cmpTolRel(name + " ~ gemvq_q8_0 (summation order)", got, rd, 1e-4, 1e-5 * mx));
                }
            }
        }
    }
}

void benchGemvqw(Ctx& c) {
    if (!fn(c, 0)) return;
    struct Shape {
        int nrows, ncols;
        const char* what;
    };
    const std::vector<Shape> shapes = {
        {260, 8192, "hc down inject 260x8192"}, {8192, 256, "hc up 8192x256"},     {1024, 2048, "shexp gate+up 1024x2048"},
        {2048, 512, "shexp down 2048x512"},     {2048, 4096, "ssm_out/attn_o 2048x4096"}, {9216, 2048, "attn qkv 9216x2048"},
        {12288, 2048, "gdn qkv+z 12288x2048"},  {248320, 2048, "head 248320x2048"},
    };
    std::vector<int> vl;
    if (const char* e = std::getenv("WHIRL_KT_GEMVQW_VS")) {
        for (const char* q = e; *q;) {
            vl.push_back(std::atoi(q));
            while (*q && *q != ',') ++q;
            if (*q == ',') ++q;
        }
    } else {
        for (int v = 0; v < kNv; ++v) vl.push_back(v);
    }
    for (const Shape& sh : shapes) {
        const HostMat m = randomMat(c, QType::q8_0, sh.nrows, sh.ncols);
        // enough copies that the weights never stay in the 64 MB (R9700) / 32 MB MALL between calls
        const int copies = std::max<int>(1, std::min<int>(48, static_cast<int>((640u << 20) / m.data.size())));
        std::vector<Buf> ws;
        for (int i = 0; i < copies; ++i) ws.emplace_back(m.data);
        const Act a = makeAct(c, sh.ncols);
        Buf y(static_cast<std::size_t>(sh.nrows) * 4);
        for (int v : vl) {
            if (v < 0 || v >= kNv || !fn(c, v)) continue;
            auto launch = [&](int i) {
                const std::vector<const Buf*> wp = {&ws[static_cast<std::size_t>(i % copies)]};
                launchG(c, v, wp, {sh.nrows}, m.row_bytes, {y.p()}, a, sh.ncols, 0);
            };
            for (int i = 0; i < copies; ++i) launch(i);
            c.sync();
            auto timed = [&](int iters) {
                hip::Event e0 = hip::eventCreate(true), e1 = hip::eventCreate(true);
                hip::eventRecord(e0, c.s);
                for (int i = 0; i < iters; ++i) launch(i);
                hip::eventRecord(e1, c.s);
                hip::eventSync(e1);
                const double us1 = 1000.0 * hip::eventElapsedMs(e0, e1) / iters;
                hip::eventDestroy(e0);
                hip::eventDestroy(e1);
                return us1;
            };
            const int base_iters = std::max(copies * 2, 20);
            double us = timed(base_iters);
            const int win = static_cast<int>(std::min(20000.0, std::max<double>(base_iters, 150000.0 / us)));
            timed(win * 2 / 3);
            us = 1e30;
            for (int rep = 0; rep < 3; ++rep) us = std::min(us, timed(win));
            const double gbs = static_cast<double>(m.data.size()) / (us * 1e3);
            std::printf("   gemvqw %-26s v%d %9.2f us %7.1f GB/s\n", sh.what, v, us, gbs);
            std::fflush(stdout);
        }
    }
}

}  // namespace kt
