// DSpine drafter kernels (kernels/dspine.hip, v0252-dspine-p2, PLAN V1-151 U5-U8) vs C++ CPU loops of the same math on
// tiny shapes. The math is tencent/dspine (Apache-2.0) dspine_mlx bridge.py:89-163 (the write after every layer) and
// propose.py:191-246 (the refinement tail), as transcribed in scratch\v0252_dspine\dspine_ref\ref_dspine.py
// (bridge_write, refine_table, greedy_chain):
//   * dspine_read_norm  rms = sqrt(max(mean x^2, FLT_MIN)), nrm = x / (rms + eps)                        (U5)
//   * dspine_read_code  z = scale * p / (||p|| + eps), row 0 = scale * codebook[anchor]                  (U5)
//   * dspine_message    msg[t] = sigmoid(qg[t] + sg[t-1] + b) * vg[t-1], row 0 = 0                       (U6)
//   * dspine_finish     out = f + rms * delta (rows >= 1), raw stash, next RMSNorm * weight             (U7)
//   * dspine_cand       == whirl::dspine::orderCandidates (ascending ids, sender ids) bit for bit       (U8)
//   * dspine_gate_value m = sigmoid(qg[i+1] + s gp + b) * (s gv)                                        (U8)
//   * dspine_refine     refined = raw[i+1] + rms[i+1] d, RMSNorm * weight                               (U8)
//   * dspine_table      table[i][j][c] = refined[i][j] . head[i][c]                                     (U8)
//   * dspine_chain      == whirl::dspine::chainWalk (p_min / n_min) bit for bit                         (U8)
// Tolerances: f32 kernels vs double CPU loops; sums over n elements use the sum of |terms| as the scale (the same rule as
// test_dflash.cpp), elementwise maps |ref|. Bitwise where the kernel does no reduction (row 0 of read_code / message /
// finish, the raw stash, the candidate ordering and the chain on a given table).
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "kt.h"
#include "whirl/dspine_policy.h"

namespace kt {

namespace {

Result passFailDsp(const std::string& name, bool ok, std::size_t n, const std::string& note = "") {
    Result r;
    r.name = name;
    r.n = n;
    r.mismatches = ok ? 0 : 1;
    r.pass = ok;
    if (!ok) r.note = note;
    return r;
}

double sigmoidD(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<float> rowsOf(const std::vector<float>& v, std::size_t from, std::size_t len) {
    return std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(from), v.begin() + static_cast<std::ptrdiff_t>(from + len));
}

}  // namespace

void testDspine(Ctx& c) {
    c.rep.family = "dspine";
    if (!c.k.dspine_read_norm || !c.k.dspine_read_code || !c.k.dspine_message || !c.k.dspine_finish || !c.k.dspine_cand ||
        !c.k.dspine_gate_value || !c.k.dspine_refine || !c.k.dspine_table || !c.k.dspine_chain) {
        c.rep.add(passFailDsp("dspine kernels present in the code object (both sets carry kernels/dspine.hip)", false, 1,
                              "a dspine_* kernel is missing"));
        return;
    }
    const float eps = 1e-6f, scale = 32.0f;
    const DevPtr null_ptr = 0;
    // ---- U5 dspine_read_norm: 6 rows of 5120 (row 3 all zero: the FLT_MIN clamp, nrm 0)
    {
        const int rows = 6, n = 5120;
        std::vector<float> x = c.randn(static_cast<std::size_t>(rows) * n, 3.0f);
        std::fill(x.begin() + 3 * n, x.begin() + 4 * n, 0.0f);
        Buf dx(x), dn(x.size() * 4), dr(static_cast<std::size_t>(rows) * 4);
        hip::launch(c.k.dspine_read_norm, {static_cast<unsigned>(rows), 1, 1}, {256, 1, 1}, 0, c.s, dx.p(), dn.p(), dr.p(), n, eps);
        c.sync();
        std::vector<double> ref_r(rows), ref_n(x.size());
        for (int t = 0; t < rows; ++t) {
            double ss = 0;
            for (int i = 0; i < n; ++i) ss += static_cast<double>(x[static_cast<std::size_t>(t) * n + i]) * x[static_cast<std::size_t>(t) * n + i];
            const double r = std::sqrt(std::max(ss / n, static_cast<double>(std::numeric_limits<float>::min())));
            ref_r[static_cast<std::size_t>(t)] = r;
            for (int i = 0; i < n; ++i) ref_n[static_cast<std::size_t>(t) * n + i] = x[static_cast<std::size_t>(t) * n + i] / (r + eps);
        }
        c.rep.add(cmpTolRel("dspine_read_norm rms vs CPU (6 rows x 5120, one zero row: FLT_MIN clamp)", dr.down<float>(rows), ref_r, 2e-6, 1e-30));
        c.rep.add(cmpTolRel("dspine_read_norm x / (rms + eps) vs CPU", dn.down<float>(x.size()), ref_n, 2e-6, 1e-7));
    }
    // ---- U5 dspine_read_code: 5 rows of 1024; row 0 = scale * anchor codebook row (bitwise), rows >= 1 normalised
    {
        const int rows = 5, C = 1024;
        const std::vector<float> p = c.randn(static_cast<std::size_t>(rows) * C, 0.7f), anc = c.randn(C, 0.05f);
        Buf dp(p), da(anc), dz(p.size() * 4);
        hip::launch(c.k.dspine_read_code, {static_cast<unsigned>(rows), 1, 1}, {256, 1, 1}, 0, c.s, dp.p(), da.p(), dz.p(), C, scale, eps);
        c.sync();
        const std::vector<float> got = dz.down<float>(p.size());
        std::vector<float> want0(C);
        for (int i = 0; i < C; ++i) want0[static_cast<std::size_t>(i)] = scale * anc[static_cast<std::size_t>(i)];
        c.rep.add(cmpExact("dspine_read_code row 0 == scale * codebook[anchor] bitwise", rowsOf(got, 0, C), want0));
        std::vector<double> ref(static_cast<std::size_t>(rows - 1) * C);
        for (int t = 1; t < rows; ++t) {
            double ss = 0;
            for (int i = 0; i < C; ++i) ss += static_cast<double>(p[static_cast<std::size_t>(t) * C + i]) * p[static_cast<std::size_t>(t) * C + i];
            const double nr = std::sqrt(ss);
            for (int i = 0; i < C; ++i) ref[static_cast<std::size_t>(t - 1) * C + i] = scale * p[static_cast<std::size_t>(t) * C + i] / (nr + eps);
        }
        c.rep.add(cmpTolRel("dspine_read_code rows 1.. scale * p / (||p|| + eps) vs CPU (4 rows x 1024)", rowsOf(got, C, ref.size()), ref, 2e-6, 1e-7));
    }
    // ---- U6 dspine_message: 6 rows, R 512, packed [rows][3R] = [qg | sg | vg]; row 0 zero (bitwise)
    {
        const int rows = 6, R = 512;
        const std::vector<float> pk = c.randn(static_cast<std::size_t>(rows) * 3 * R, 1.5f), b = c.randn(R, 0.5f);
        Buf dpk(pk), db(b), dm(static_cast<std::size_t>(rows) * R * 4);
        hip::launch(c.k.dspine_message, {static_cast<unsigned>((R + 255) / 256), static_cast<unsigned>(rows), 1}, {256, 1, 1}, 0, c.s, dpk.p(),
                    db.p(), dm.p(), R, rows);
        c.sync();
        const std::vector<float> got = dm.down<float>(static_cast<std::size_t>(rows) * R);
        c.rep.add(cmpExact("dspine_message row 0 == 0 bitwise", rowsOf(got, 0, R), std::vector<float>(R, 0.0f)));
        std::vector<double> ref(static_cast<std::size_t>(rows - 1) * R);
        for (int t = 1; t < rows; ++t)
            for (int r = 0; r < R; ++r) {
                const double q = pk[static_cast<std::size_t>(t) * 3 * R + r], s = pk[static_cast<std::size_t>(t - 1) * 3 * R + R + r],
                             v = pk[static_cast<std::size_t>(t - 1) * 3 * R + 2 * R + r];
                ref[static_cast<std::size_t>(t - 1) * R + r] = sigmoidD(q + s + b[static_cast<std::size_t>(r)]) * v;
            }
        c.rep.add(cmpTolRel("dspine_message rows 1.. sigmoid(qg[t] + sg[t-1] + b) * vg[t-1] vs CPU (5 rows x 512)",
                            rowsOf(got, R, ref.size()), ref, 2e-6, 1e-7));
    }
    // ---- U7 dspine_finish: 5 rows of 5120; out row 0 == f (bitwise), raw stash == f (bitwise), xin = RMSNorm(out) * w;
    // once in place (out == f, the forward's form) with the stash, once out of place without it
    {
        const int rows = 5, n = 5120;
        const std::vector<float> f = c.randn(static_cast<std::size_t>(rows) * n, 2.0f), d = c.randn(f.size(), 0.3f), w = c.randn(n, 0.2f);
        std::vector<float> rms(rows);
        for (int t = 0; t < rows; ++t) rms[static_cast<std::size_t>(t)] = 0.5f + 0.25f * static_cast<float>(t);
        std::vector<double> ref_out(f.size()), ref_x(f.size());
        for (int t = 0; t < rows; ++t) {
            double ss = 0;
            for (int i = 0; i < n; ++i) {
                const std::size_t k = static_cast<std::size_t>(t) * n + i;
                const double v = t == 0 ? f[k] : static_cast<double>(f[k]) + static_cast<double>(rms[static_cast<std::size_t>(t)]) * d[k];
                ref_out[k] = v;
                ss += v * v;
            }
            const double r = 1.0 / std::sqrt(ss / n + eps);
            for (int i = 0; i < n; ++i) {
                const std::size_t k = static_cast<std::size_t>(t) * n + i;
                ref_x[k] = ref_out[k] * r * w[static_cast<std::size_t>(i)];
            }
        }
        for (int mode = 0; mode < 2; ++mode) {
            const bool inplace = mode == 0;
            Buf df(f), dd(d), dr(rms), dw(w), dout(f.size() * 4), dx(f.size() * 4), draw(f.size() * 4);
            draw.zero();
            const DevPtr out = inplace ? df.p() : dout.p();
            hip::launch(c.k.dspine_finish, {static_cast<unsigned>(rows), 1, 1}, {256, 1, 1}, 0, c.s, df.p(), dd.p(), dr.p(), dw.p(), out, dx.p(),
                        inplace ? draw.p() : null_ptr, n, eps);
            c.sync();
            const std::vector<float> got_o = inplace ? df.down<float>(f.size()) : dout.down<float>(f.size());
            const std::string tag = inplace ? " (in place, raw stash)" : " (out of place, no stash)";
            c.rep.add(cmpExact("dspine_finish row 0 == f bitwise (anchor row unchanged)" + tag, rowsOf(got_o, 0, n), rowsOf(f, 0, n)));
            c.rep.add(cmpTolRel("dspine_finish out = f + rms * delta vs CPU" + tag, got_o, ref_out, 2e-6, 1e-6));
            c.rep.add(cmpTolRel("dspine_finish next RMSNorm * weight vs CPU" + tag, dx.down<float>(f.size()), ref_x, 4e-6, 1e-7));
            if (inplace) c.rep.add(cmpExact("dspine_finish raw stash == f bitwise", draw.down<float>(f.size()), f));
        }
    }
    // ---- U8 candidate ordering: dspine_cand == orderCandidates (15 rows x 16 distinct ids in key order)
    const int n = 15, K = 16;
    std::vector<int> cand_host(static_cast<std::size_t>(n) * K), sid_host(cand_host.size());
    {
        std::vector<int> key(static_cast<std::size_t>(n) * K);
        for (int i = 0; i < n; ++i) {
            std::vector<int> ids = c.randi(static_cast<std::size_t>(K) * 2, 0, 248319);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            while (static_cast<int>(ids.size()) < K) ids.push_back(static_cast<int>(ids.size()) + 248000);
            ids.resize(static_cast<std::size_t>(K));
            std::reverse(ids.begin(), ids.end());  // a non-sorted key order
            std::rotate(ids.begin(), ids.begin() + (i % K), ids.end());
            std::copy(ids.begin(), ids.end(), key.begin() + static_cast<std::ptrdiff_t>(i) * K);
        }
        const int anchor = 248070;
        whirl::dspine::orderCandidates(key.data(), n, K, anchor, cand_host.data(), sid_host.data());
        Buf dk(key), dc(cand_host.size() * 4), ds(sid_host.size() * 4);
        dc.zero();
        ds.zero();
        hip::launch(c.k.dspine_cand, {1, 1, 1}, {64, 1, 1}, 0, c.s, dk.p(), n, K, anchor, dc.p(), ds.p());
        c.sync();
        c.rep.add(cmpExact("dspine_cand ids ascending per row == orderCandidates (15 x 16)", dc.down<int>(cand_host.size()), cand_host));
        c.rep.add(cmpExact("dspine_cand sender ids (anchor row, then rows i-1) == orderCandidates", ds.down<int>(sid_host.size()), sid_host));
    }
    // ---- U8 gate / value: m[ij] = sigmoid(qg[i+1] + s gp[ij] + b) * (s gv[ij]); 3 draft rows (4 block rows), K 4, R 512
    {
        const int nr = 3, k4 = 4, R = 512, NK = nr * k4;
        const std::vector<float> pk = c.randn(static_cast<std::size_t>(nr + 1) * 3 * R, 1.0f), gv = c.randn(static_cast<std::size_t>(NK) * 2 * R, 0.05f),
                                 b = c.randn(R, 0.5f);
        Buf dpk(pk), dgv(gv), db(b), dm(static_cast<std::size_t>(NK) * R * 4);
        hip::launch(c.k.dspine_gate_value, {static_cast<unsigned>((R + 255) / 256), static_cast<unsigned>(NK), 1}, {256, 1, 1}, 0, c.s, dpk.p(),
                    dgv.p(), db.p(), dm.p(), R, k4, nr, scale);
        c.sync();
        std::vector<double> ref(static_cast<std::size_t>(NK) * R);
        for (int ij = 0; ij < NK; ++ij) {
            const int i = ij / k4;
            for (int r = 0; r < R; ++r) {
                const double q = pk[static_cast<std::size_t>(i + 1) * 3 * R + r];
                const double g = scale * static_cast<double>(gv[static_cast<std::size_t>(ij) * 2 * R + r]);
                const double v = scale * static_cast<double>(gv[static_cast<std::size_t>(ij) * 2 * R + R + r]);
                ref[static_cast<std::size_t>(ij) * R + r] = sigmoidD(q + g + b[static_cast<std::size_t>(r)]) * v;
            }
        }
        c.rep.add(cmpTolRel("dspine_gate_value vs CPU (3 rows x K 4 x R 512, scale 32)", dm.down<float>(ref.size()), ref, 4e-6, 1e-7));
    }
    // ---- U8 refine + table: 3 draft rows, K 4, E 5120
    {
        const int nr = 3, k4 = 4, E = 5120, NK = nr * k4;
        const std::vector<float> raw = c.randn(static_cast<std::size_t>(nr + 1) * E, 2.0f), d = c.randn(static_cast<std::size_t>(NK) * E, 0.4f),
                                 w = c.randn(E, 0.3f), hr = c.randn(static_cast<std::size_t>(NK) * E, 0.02f);
        std::vector<float> rms(static_cast<std::size_t>(nr + 1));
        for (int t = 0; t <= nr; ++t) rms[static_cast<std::size_t>(t)] = 0.8f + 0.1f * static_cast<float>(t);
        Buf draw(raw), drms(rms), dd(d), dw(w), dout(static_cast<std::size_t>(NK) * E * 4), dhr(hr), dt(static_cast<std::size_t>(NK) * k4 * 4);
        hip::launch(c.k.dspine_refine, {static_cast<unsigned>(NK), 1, 1}, {256, 1, 1}, 0, c.s, draw.p(), drms.p(), dd.p(), dw.p(), dout.p(), E, k4,
                    nr, eps);
        c.sync();
        std::vector<double> ref(static_cast<std::size_t>(NK) * E);
        for (int ij = 0; ij < NK; ++ij) {
            const int row = ij / k4 + 1;
            double ss = 0;
            for (int e = 0; e < E; ++e) {
                const double v = static_cast<double>(raw[static_cast<std::size_t>(row) * E + e]) +
                                 static_cast<double>(rms[static_cast<std::size_t>(row)]) * d[static_cast<std::size_t>(ij) * E + e];
                ref[static_cast<std::size_t>(ij) * E + e] = v;
                ss += v * v;
            }
            const double nrm = std::sqrt(ss / E + eps);
            for (int e = 0; e < E; ++e) ref[static_cast<std::size_t>(ij) * E + e] = ref[static_cast<std::size_t>(ij) * E + e] / nrm * w[static_cast<std::size_t>(e)];
        }
        const std::vector<float> rn = dout.down<float>(ref.size());
        c.rep.add(cmpTolRel("dspine_refine raw[i+1] + rms[i+1] d, RMSNorm * weight vs CPU (3 x K 4 x 5120)", rn, ref, 4e-6, 1e-7));
        // the table from the GPU's own refined rows (so the row checks the dot products alone)
        hip::launch(c.k.dspine_table, {static_cast<unsigned>(NK), 1, 1}, {256, 1, 1}, 0, c.s, dout.p(), dhr.p(), dt.p(), E, k4);
        c.sync();
        std::vector<double> tref(static_cast<std::size_t>(NK) * k4), tsc(tref.size());
        for (int ij = 0; ij < NK; ++ij) {
            const int i = ij / k4;
            for (int cc = 0; cc < k4; ++cc) {
                double s = 0, a = 0;
                for (int e = 0; e < E; ++e) {
                    const double t = static_cast<double>(rn[static_cast<std::size_t>(ij) * E + e]) * hr[(static_cast<std::size_t>(i) * k4 + cc) * E + e];
                    s += t;
                    a += std::fabs(t);
                }
                tref[static_cast<std::size_t>(ij) * k4 + cc] = s;
                tsc[static_cast<std::size_t>(ij) * k4 + cc] = a;
            }
        }
        c.rep.add(cmpTol("dspine_table refined . head rows vs CPU (3 x K 4 x K 4, E 5120)", dt.down<float>(tref.size()), tref, tsc, 1e-6, 1e-9));
    }
    // ---- U8 chain: dspine_chain == chainWalk on one table (15 x 16 x 16), several p_min / n_min; one table with ties
    {
        std::vector<float> table = c.randn(static_cast<std::size_t>(n) * K * K, 2.0f);
        for (int s = 0; s < K; ++s) {  // row 3: every sender row has a 2-way tie at the top (lanes 5 and 9)
            float* r = table.data() + (static_cast<std::size_t>(3) * K + s) * K;
            r[5] = 9.0f;
            r[9] = 9.0f;
        }
        Buf dt(table), dc(cand_host), dout(static_cast<std::size_t>(1 + n) * 4);
        for (const auto& [p_min, n_min] : {std::pair<float, int>{0.f, 0}, {0.3f, 0}, {0.6f, 0}, {0.999f, 0}, {0.f, n + 1}, {0.3f, 3}}) {
            dout.zero();
            hip::launch(c.k.dspine_chain, {1, 1, 1}, {32, 1, 1}, 0, c.s, dt.p(), dc.p(), n, K, p_min, n_min, dout.p());
            c.sync();
            const std::vector<int> o = dout.down<int>(static_cast<std::size_t>(1 + n));
            const std::vector<std::int32_t> want = whirl::dspine::chainWalk(table.data(), cand_host.data(), n, K, p_min, n_min);
            bool ok = o[0] == static_cast<int>(want.size());
            for (std::size_t q = 0; ok && q < want.size(); ++q) ok = o[1 + q] == want[q];
            c.rep.add(passFailDsp("dspine_chain == chainWalk (p_min " + std::to_string(p_min) + ", n_min " + std::to_string(n_min) + ", " +
                                      std::to_string(want.size()) + " drafts)",
                                  ok, want.size() + 1, "gpu n " + std::to_string(o[0])));
        }
    }
}

}  // namespace kt
