// v0252-qwen4-hc (PLAN V1-160): the hyper-connection residual of qwen4exp - the CPU reference whirl/hc.h (init, grouped
// norm, mix with down / inject / up, combine, the head mixer, the stream mean) against values computed here by plain
// loops written from the upstream formulas (llama.cpp b12969 src/models/qwen4exp.cpp build_hc_mix / build_hc_combine,
// progress\v0252-qwen4-hc.PRIOR_ART.md section 1), merged vs split tensor forms, and the route predicate (a qwen35 /
// qwen35moe config never takes the hyper-connection path). Host-only.
// Included by model_tests.cpp after qwen4_config_tests.inc (uses Qwen4Tiny, TinyModel and the check counters).
// SPDX-License-Identifier: Apache-2.0


namespace hc_test {

// deterministic weights in [-1, 1)
struct Lcg {
    std::uint64_t s;
    float next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<float>(static_cast<double>(s >> 40) / static_cast<double>(1ull << 24) * 2.0 - 1.0);
    }
};

// The independent reference: one token, written from the upstream formulas with [stream][elem] indexing and double sums.
// gamma[s][e]; down[r][s][e]; inject[s2][s][e] (may be empty); up[s][e][r].
struct Ref {
    int hc, E, R;
    double eps;
    std::vector<double> mixed, inject;
    void run(const std::vector<float>& res, const std::vector<float>& gamma, const std::vector<float>& down,
             const std::vector<float>& inj_w, const std::vector<float>& up) {
        std::vector<double> xn(static_cast<std::size_t>(hc * E));
        for (int s = 0; s < hc; ++s) {
            double ss = 0;
            for (int e = 0; e < E; ++e) ss += static_cast<double>(res[s * E + e]) * res[s * E + e];
            const double r = 1.0 / std::sqrt(ss / E + eps);
            for (int e = 0; e < E; ++e) xn[s * E + e] = res[s * E + e] * r * gamma[s * E + e];
        }
        std::vector<double> lo(static_cast<std::size_t>(R));
        for (int r = 0; r < R; ++r) {
            double a = 0;
            for (int s = 0; s < hc; ++s)
                for (int e = 0; e < E; ++e) a += static_cast<double>(down[(r * hc + s) * E + e]) * xn[s * E + e];
            const double v = a / hc;
            lo[r] = v / (1.0 + std::exp(-v));  // silu
        }
        mixed.assign(static_cast<std::size_t>(E), 0.0);
        for (int s = 0; s < hc; ++s)
            for (int e = 0; e < E; ++e) {
                double g = 0;
                for (int r = 0; r < R; ++r) g += static_cast<double>(up[(s * E + e) * R + r]) * lo[r];
                mixed[e] += xn[s * E + e] * (1.0 / (1.0 + std::exp(-g)));
            }
        for (double& m : mixed) m /= hc;
        inject.clear();
        if (inj_w.empty()) return;
        for (int s2 = 0; s2 < hc; ++s2) {
            double a = 0;
            for (int s = 0; s < hc; ++s)
                for (int e = 0; e < E; ++e) a += static_cast<double>(inj_w[(s2 * hc + s) * E + e]) * xn[s * E + e];
            inject.push_back(a / hc);
        }
    }
};

inline bool close(double got, double want, double tol = 2e-5) { return std::fabs(got - want) <= tol * (1.0 + std::fabs(want)); }

std::vector<float> fill(Lcg& g, std::size_t n, float scale = 1.0f, float bias = 0.0f) {
    std::vector<float> v(n);
    for (float& x : v) x = g.next() * scale + bias;
    return v;
}

// Q8_0 block (f16 scale + 32 int8) -> f32 (only for the guarded real-file check)
float f16f(std::uint16_t h) {
    const std::uint32_t sgn = (h >> 15) & 1, ex = (h >> 10) & 31, man = h & 1023;
    float v;
    if (ex == 0)
        v = std::ldexp(static_cast<float>(man), -24);
    else if (ex == 31)
        v = man ? NAN : INFINITY;
    else
        v = std::ldexp(static_cast<float>(man | 1024), static_cast<int>(ex) - 25);
    return sgn ? -v : v;
}

}  // namespace hc_test

void testQwen4Hc() {
    using hc_test::close;
    constexpr int HC = 4, E = 8, R = 2;
    constexpr float eps = 1e-6f;
    hc_test::Lcg g{12345};
    const std::vector<float> gamma = hc_test::fill(g, HC * E, 0.5f, 1.0f);
    const std::vector<float> down = hc_test::fill(g, static_cast<std::size_t>(R) * HC * E);
    const std::vector<float> inj = hc_test::fill(g, static_cast<std::size_t>(HC) * HC * E);
    const std::vector<float> up = hc_test::fill(g, static_cast<std::size_t>(HC) * E * R, 2.0f);
    std::vector<float> res = hc_test::fill(g, HC * E, 3.0f);

    // 1. split form: mixed and inject against the independent reference
    whirl::hc::MixW w;
    w.hc = HC;
    w.E = E;
    w.rank = R;
    w.eps = eps;
    w.norm = gamma.data();
    w.down = down.data();
    w.inject = inj.data();
    w.up = up.data();
    std::vector<float> mixed(E, -7.0f), inject(HC, -7.0f);
    whirl::hc::mix(w, res.data(), mixed.data(), inject.data());
    hc_test::Ref ref{HC, E, R, eps, {}, {}};
    ref.run(res, gamma, down, inj, up);
    {
        bool ok = true;
        for (int e = 0; e < E; ++e) ok = ok && close(mixed[e], ref.mixed[e]);
        for (int s = 0; s < HC; ++s) ok = ok && close(inject[s], ref.inject[s]);
        if (!ok) std::printf("  hc mix: mixed[0] %.8g want %.8g, inject[0] %.8g want %.8g\n", mixed[0], ref.mixed[0], inject[0], ref.inject[0]);
        check(ok, "hc: mix (split down / inject) == upstream formula");
    }

    // 2. merged hc_down_inject [rank + hc][hc E] gives the same bits as the split tensors
    {
        std::vector<float> di(down);
        di.insert(di.end(), inj.begin(), inj.end());
        whirl::hc::MixW wm = w;
        wm.down = nullptr;
        wm.inject = nullptr;
        wm.down_inject = di.data();
        std::vector<float> m2(E, -9.0f), i2(HC, -9.0f);
        whirl::hc::mix(wm, res.data(), m2.data(), i2.data());
        check(std::memcmp(m2.data(), mixed.data(), E * 4) == 0 && std::memcmp(i2.data(), inject.data(), HC * 4) == 0,
              "hc: merged down_inject == split down + inject (bitwise)");
    }

    // 3. head mixer: no inject tensor; mixed == the formula, the inject output is not written
    {
        whirl::hc::MixW wh = w;
        wh.inject = nullptr;
        std::vector<float> mh(E, -7.0f), ih(HC, -3.0f);
        whirl::hc::mix(wh, res.data(), mh.data(), ih.data());
        hc_test::Ref rh{HC, E, R, eps, {}, {}};
        rh.run(res, gamma, down, {}, up);
        bool ok = true;
        for (int e = 0; e < E; ++e) ok = ok && close(mh[e], rh.mixed[e]);
        for (int s = 0; s < HC; ++s) ok = ok && ih[s] == -3.0f;
        check(ok, "hc: head mixer (no inject) == upstream formula");
        check(std::memcmp(mh.data(), mixed.data(), E * 4) == 0, "hc: head mixer's mixed == the layer mixer's (same down / up / norm)");
    }

    // 4. combine: res[s][e] += out[e] * 2 sigmoid(inject[s]); a zero injection is the plain residual add (exact)
    {
        const std::vector<float> out = hc_test::fill(g, E, 2.0f);
        std::vector<float> r2(res);
        whirl::hc::combine(r2.data(), out.data(), inject.data(), HC, E);
        bool ok = true;
        for (int s = 0; s < HC; ++s)
            for (int e = 0; e < E; ++e) {
                const double want = res[s * E + e] + out[e] * 2.0 / (1.0 + std::exp(-static_cast<double>(inject[s])));
                ok = ok && close(r2[s * E + e], want);
            }
        check(ok, "hc: combine == residual + block_out * 2 sigmoid(inject)");
        const std::vector<float> zero(HC, 0.0f);
        std::vector<float> r3(res);
        whirl::hc::combine(r3.data(), out.data(), zero.data(), HC, E);
        bool exact = true;
        for (int s = 0; s < HC; ++s)
            for (int e = 0; e < E; ++e) exact = exact && r3[s * E + e] == res[s * E + e] + out[e];
        check(exact, "hc: combine with zero inject == residual + block_out (bitwise)");
    }

    // 5. init: hc identical copies of the embedding; the stream mean of that is the embedding
    {
        const std::vector<float> emb = hc_test::fill(g, E);
        std::vector<float> r(HC * E, 0.0f), m(E, 0.0f);
        whirl::hc::init(emb.data(), HC, E, r.data());
        bool ok = true;
        for (int s = 0; s < HC; ++s) ok = ok && std::memcmp(r.data() + s * E, emb.data(), E * 4) == 0;
        check(ok, "hc: init repeats the embedding into every stream");
        whirl::hc::streamMean(res.data(), HC, E, m.data());
        bool mo = true;
        for (int e = 0; e < E; ++e) {
            double a = 0;
            for (int s = 0; s < HC; ++s) a += res[s * E + e];
            mo = mo && close(m[e], a / HC);
        }
        check(mo, "hc: streamMean == mean over the streams");
    }

    // 6. the step functions the GPU path runs on the host compose to mix() bit for bit
    {
        std::vector<float> xn(HC * E), lo(R + HC), gate(HC * E), m(E), ij(HC);
        whirl::hc::normGrouped(res.data(), gamma.data(), HC, E, eps, xn.data());
        whirl::hc::dot(down.data(), xn.data(), HC * E, R, lo.data());
        whirl::hc::dot(inj.data(), xn.data(), HC * E, HC, lo.data() + R);
        whirl::hc::scaleLo(lo.data(), R, HC, HC);
        std::copy(lo.begin() + R, lo.end(), ij.begin());
        whirl::hc::dot(up.data(), lo.data(), R, HC * E, gate.data());
        whirl::hc::gateMean(xn.data(), gate.data(), HC, E, m.data());
        check(std::memcmp(m.data(), mixed.data(), E * 4) == 0 && std::memcmp(ij.data(), inject.data(), HC * 4) == 0,
              "hc: normGrouped / dot / scaleLo / gateMean compose to mix (bitwise)");
    }

    // 7. shapes from the config, and the route: qwen35 / qwen35moe never take the hyper-connection path
    {
        const Qwen4Tiny m;
        const std::vector<std::uint8_t> img = m.build();
        const q::Config c = q::Config::fromGguf(gguf::File::parse(img));
        check(whirl::hc::hcPath(c) && whirl::hc::residualWidth(c) == 512, "hc: qwen4exp config takes the hyper-connection path (width hc x E)");
        for (bool moe : {false, true}) {
            const TinyModel t(moe);
            const std::vector<std::uint8_t> im = t.build();
            const q::Config cq = q::Config::fromGguf(gguf::File::parse(im));
            check(!whirl::hc::hcPath(cq) && whirl::hc::residualWidth(cq) == cq.n_embd,
                  moe ? "hc: qwen35moe config keeps the plain residual" : "hc: qwen35 config keeps the plain residual");
        }
    }

    // 8. optional (WHIRL_TEST_QWEN4_GGUF = our Qwen4 file): blk.0 attention mixer on the real weights (Q8_0 down_inject / up
    // dequantized here, F32 gamma), a synthetic residual; reads ~4.5 MB at the tensors' offsets, never the whole file
    char* envp = nullptr;
    std::size_t envl = 0;
    if (_dupenv_s(&envp, &envl, "WHIRL_TEST_QWEN4_GGUF") == 0 && envp != nullptr) {
        const std::string path(envp);
        std::free(envp);
        std::string err;
        try {
            const gguf::File f = gguf::File::open(path);
            const q::Config c = q::Config::fromGguf(f);
            const int hc = static_cast<int>(c.q4.hc_count), EE = static_cast<int>(c.n_embd), RR = static_cast<int>(c.q4.hc_rank);
            std::ifstream in(std::filesystem::path(widen(path)), std::ios::binary);
            auto readF32 = [&](const gguf::TensorInfo& t) {
                std::vector<float> v(t.nbytes() / 4);
                in.seekg(static_cast<std::streamoff>(f.absOffset(t)));
                in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(t.nbytes()));
                return v;
            };
            auto readQ8 = [&](const gguf::TensorInfo& t) {
                if (t.type != gguf::GgmlType::q8_0) throw std::runtime_error(std::string(t.name) + ": not Q8_0");
                std::vector<std::uint8_t> raw(t.nbytes());
                in.seekg(static_cast<std::streamoff>(f.absOffset(t)));
                in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
                std::vector<float> v;
                v.reserve(raw.size() / 34 * 32);
                for (std::size_t b = 0; b + 34 <= raw.size(); b += 34) {
                    const float d = hc_test::f16f(static_cast<std::uint16_t>(raw[b] | (raw[b + 1] << 8)));
                    for (int j = 0; j < 32; ++j) v.push_back(d * static_cast<float>(static_cast<std::int8_t>(raw[b + 2 + j])));
                }
                return v;
            };
            const gguf::TensorInfo* tn = f.tensor("blk.0.hc_attn_norm.weight");
            const gguf::TensorInfo* td = f.tensor("blk.0.hc_attn_down_inject.weight");
            const gguf::TensorInfo* tu = f.tensor("blk.0.hc_attn_up.weight");
            if (!tn || !td || !tu) throw std::runtime_error("blk.0 hyper-connection tensors missing (merged form expected)");
            const std::vector<float> gm = readF32(*tn), di = readQ8(*td), uw = readQ8(*tu);
            hc_test::Lcg rg{777};
            std::vector<float> rr = hc_test::fill(rg, static_cast<std::size_t>(hc) * EE, 0.05f);
            whirl::hc::MixW wr;
            wr.hc = static_cast<std::uint32_t>(hc);
            wr.E = static_cast<std::uint32_t>(EE);
            wr.rank = static_cast<std::uint32_t>(RR);
            wr.eps = c.eps;
            wr.norm = gm.data();
            wr.down_inject = di.data();
            wr.up = uw.data();
            std::vector<float> mx(EE), ij(hc);
            whirl::hc::mix(wr, rr.data(), mx.data(), ij.data());
            const std::vector<float> dsplit(di.begin(), di.begin() + static_cast<std::ptrdiff_t>(RR) * hc * EE);
            const std::vector<float> isplit(di.begin() + static_cast<std::ptrdiff_t>(RR) * hc * EE, di.end());
            hc_test::Ref rf{hc, EE, RR, c.eps, {}, {}};
            rf.run(rr, gm, dsplit, isplit, uw);
            bool ok = true;
            for (int e = 0; e < EE; ++e) ok = ok && close(mx[e], rf.mixed[e], 1e-4);
            for (int s = 0; s < hc; ++s) ok = ok && close(ij[s], rf.inject[s], 1e-4);
            std::printf("  hc real file %s: hc %d E %d rank %d, mixed[0] %.6g (ref %.6g), inject %.4g %.4g %.4g %.4g\n", path.c_str(), hc, EE, RR,
                        mx[0], rf.mixed[0], ij[0], hc > 1 ? ij[1] : 0.f, hc > 2 ? ij[2] : 0.f, hc > 3 ? ij[3] : 0.f);
            if (!ok) err = "mix on the real blk.0 weights differs from the reference";
        } catch (const std::exception& ex) {
            err = ex.what();
        }
        if (!err.empty()) std::printf("  hc real file: %s\n", err.c_str());
        check(err.empty(), "hc: blk.0 mixer on the real Qwen4 file == upstream formula");
    }
}

// v0252-qwen4-hcgpu (PLAN V1-166): the GPU kernels of the hyper-connection (kernels/gfx1151/hc_rows.hip) through host twins
// that run the kernels' loops (256 "threads" per block, the same strides) on the kernels' own per-element math
// (kernels/shared/hc_rows.h), pinned against the CPU reference whirl/hc.h for several rows and both inject forms.
// Tolerances: lo / inject, the gate mean and the combine are the reference's expressions in the reference's order -> bitwise
// (the host has no FMA contraction here; the device may contract a*b+c into one rounding, <= 1 ulp per element, which
// the 8060S correctness run covers). The grouped norm sums its squares per thread then over the threads (the device's
// block_sum order), not sequentially: the f32 sequential sum of E positive squares carries ~sqrt(E) 2^-24 relative error
// (~3e-6 at E 2048), halved by the sqrt -> bound rel 1e-5 on xn, 5e-5 on the mixer outputs (measured maxima are printed).
#include "../../kernels/shared/hc_rows.h"

namespace hc_test {

constexpr int kThreads = 256;

// hc_comb_norm: grid (n, hc); op 0 none / 1 combine / 2 init; gamma null: no norm
void twinCombNorm(std::vector<float>& res, const std::vector<float>& x, const std::vector<float>& inj, const float* gamma,
                  std::vector<float>& xn, int n, int E, int hc, int op, float eps) {
    for (int t = 0; t < n; ++t)
        for (int s = 0; s < hc; ++s) {
            float* r = res.data() + (static_cast<std::size_t>(t) * hc + s) * E;
            const float* xr = x.data() + static_cast<std::size_t>(t) * E;
            if (op == 1) {
                const float w = hcr_comb_w(inj[static_cast<std::size_t>(t) * hc + s]);
                for (int i = 0; i < E; ++i) r[i] = hcr_comb(r[i], xr[i], w);
            } else if (op == 2) {
                for (int i = 0; i < E; ++i) r[i] = xr[i];
            }
            if (gamma == nullptr) continue;
            float part[kThreads] = {};
            for (int tid = 0; tid < kThreads; ++tid)
                for (int i = tid; i < E; i += kThreads) part[tid] += r[i] * r[i];
            float ss = 0.f;
            for (int tid = 0; tid < kThreads; ++tid) ss += part[tid];
            const float sc = hcr_norm_scale(ss, E, eps);
            for (int i = 0; i < E; ++i) xn[(static_cast<std::size_t>(t) * hc + s) * E + i] = hcr_norm(r[i], sc, gamma[static_cast<std::size_t>(s) * E + i]);
        }
}

// hc_lo: grid n
void twinLo(const std::vector<float>& lo, std::vector<float>& loa, const float* inj_src, float* inj, int n, int nlo, int rank, int hc,
            int inj_stride) {
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < rank; ++i) loa[static_cast<std::size_t>(t) * rank + i] = hcr_lo(lo[static_cast<std::size_t>(t) * nlo + i], hc);
        if (inj != nullptr)
            for (int s = 0; s < hc; ++s)
                inj[static_cast<std::size_t>(t) * hc + s] = inj_src != nullptr ? hcr_inj(inj_src[static_cast<std::size_t>(t) * inj_stride + s], hc) : 0.f;
    }
}

// hc_gate_mean: grid (E / 256, n)
void twinGateMean(const std::vector<float>& xn, const std::vector<float>& gate, std::vector<float>& out, int n, int E, int hc) {
    for (int t = 0; t < n; ++t)
        for (int e = 0; e < E; ++e)
            out[static_cast<std::size_t>(t) * E + e] = hcr_gate_mean(xn.data() + static_cast<std::size_t>(t) * hc * E, gate.data() + static_cast<std::size_t>(t) * hc * E, hc, E, e);
}

float relDiff(float a, float b) { return std::fabs(a - b) / (1e-30f + std::fmax(std::fabs(a), std::fabs(b))); }

}  // namespace hc_test

void testQwen4HcKernels() {
    using namespace hc_test;
    // E 8 (one partial per stream) and E 2048 = Qwen4-35B-A3B (8 strided partials per thread); merged and split inject forms
    for (const int E : {8, 2048}) {
        constexpr int HC = 4, R = 3, N = 3;
        const float eps = 1e-6f;
        Lcg g{static_cast<std::uint64_t>(4242 + E)};
        const std::vector<float> gamma = fill(g, static_cast<std::size_t>(HC) * E, 0.5f, 1.0f);
        const std::vector<float> down = fill(g, static_cast<std::size_t>(R) * HC * E, 0.05f);
        const std::vector<float> injw = fill(g, static_cast<std::size_t>(HC) * HC * E, 0.05f);
        const std::vector<float> up = fill(g, static_cast<std::size_t>(HC) * E * R, 2.0f);
        std::vector<float> di(down);
        di.insert(di.end(), injw.begin(), injw.end());
        std::vector<float> res = fill(g, static_cast<std::size_t>(N) * HC * E, 3.0f);
        const std::vector<float> res0(res);
        const std::vector<float> blk = fill(g, static_cast<std::size_t>(N) * E, 2.0f);
        const std::vector<float> inj_prev = fill(g, static_cast<std::size_t>(N) * HC, 2.0f);
        const std::size_t W = static_cast<std::size_t>(HC) * E;

        // 1. combine (op 1, no norm) == hc::combine per row (bitwise)
        std::vector<float> xn(N * W, 0.f), ref(res0);
        twinCombNorm(res, blk, inj_prev, nullptr, xn, N, E, HC, 1, eps);
        for (int t = 0; t < N; ++t) whirl::hc::combine(ref.data() + t * W, blk.data() + static_cast<std::size_t>(t) * E, inj_prev.data() + t * HC, HC, E);
        check(std::memcmp(res.data(), ref.data(), N * W * 4) == 0, E == 8 ? "hc kernels: hc_comb_norm op 1 == hc::combine (bitwise, E 8)" : "hc kernels: hc_comb_norm op 1 == hc::combine (bitwise, E 2048)");

        // 2. combine fused with the next norm: the residual is the same bits as without the norm; the norm == normGrouped
        std::vector<float> res_f(res0), xn_f(N * W, 0.f), xn_ref(N * W, 0.f);
        twinCombNorm(res_f, blk, inj_prev, gamma.data(), xn_f, N, E, HC, 1, eps);
        float worst = 0.f;
        for (int t = 0; t < N; ++t) whirl::hc::normGrouped(ref.data() + t * W, gamma.data(), HC, static_cast<std::uint32_t>(E), eps, xn_ref.data() + t * W);
        for (std::size_t i = 0; i < N * W; ++i) worst = std::fmax(worst, relDiff(xn_f[i], xn_ref[i]));
        std::printf("  hc kernels E %d: grouped norm max rel diff vs normGrouped %.3g\n", E, static_cast<double>(worst));
        check(std::memcmp(res_f.data(), ref.data(), N * W * 4) == 0, "hc kernels: hc_comb_norm fused norm leaves the combined residual bitwise");
        check(worst <= 1e-5f, "hc kernels: hc_comb_norm grouped norm == hc::normGrouped (rel 1e-5)");

        // 3. init (op 2) == hc::init (bitwise), and norm-only (op 0) of it == normGrouped
        {
            std::vector<float> r2(N * W, -5.f), x2(N * W, 0.f), rr(N * W, 0.f);
            twinCombNorm(r2, blk, inj_prev, nullptr, x2, N, E, HC, 2, eps);
            for (int t = 0; t < N; ++t) whirl::hc::init(blk.data() + static_cast<std::size_t>(t) * E, HC, static_cast<std::uint32_t>(E), rr.data() + t * W);
            check(std::memcmp(r2.data(), rr.data(), N * W * 4) == 0, "hc kernels: hc_comb_norm op 2 == hc::init (bitwise)");
        }

        // 4. the whole mixer per row, both inject forms: twin norm -> hc::dot (stands for the down / up matmul) -> hc_lo twin
        // -> hc_gate_mean twin == hc::mix (rel 5e-5, carried from the norm's order)
        for (const bool merged : {true, false}) {
            whirl::hc::MixW w;
            w.hc = HC;
            w.E = static_cast<std::uint32_t>(E);
            w.rank = R;
            w.eps = eps;
            w.norm = gamma.data();
            w.up = up.data();
            if (merged) w.down_inject = di.data();
            else {
                w.down = down.data();
                w.inject = injw.data();
            }
            std::vector<float> xk(N * W, 0.f), rk(res0), lo(static_cast<std::size_t>(N) * (R + HC)), gsplit(static_cast<std::size_t>(N) * HC),
                loa(static_cast<std::size_t>(N) * R), inj(static_cast<std::size_t>(N) * HC, -9.f), gate(N * W), mixed(static_cast<std::size_t>(N) * E);
            twinCombNorm(rk, blk, inj_prev, gamma.data(), xk, N, E, HC, 0, eps);
            const int nlo = merged ? R + HC : R;
            for (int t = 0; t < N; ++t) {
                whirl::hc::dot(merged ? di.data() : down.data(), xk.data() + t * W, static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(nlo), lo.data() + static_cast<std::size_t>(t) * nlo);
                if (!merged) whirl::hc::dot(injw.data(), xk.data() + t * W, static_cast<std::uint32_t>(W), HC, gsplit.data() + static_cast<std::size_t>(t) * HC);
            }
            twinLo(lo, loa, merged ? lo.data() + R : gsplit.data(), inj.data(), N, nlo, R, HC, merged ? nlo : HC);
            for (int t = 0; t < N; ++t) whirl::hc::dot(up.data(), loa.data() + static_cast<std::size_t>(t) * R, R, static_cast<std::uint32_t>(W), gate.data() + t * W);
            twinGateMean(xk, gate, mixed, N, E, HC);
            float wm = 0.f, wi = 0.f;
            for (int t = 0; t < N; ++t) {
                std::vector<float> m(E), ij(HC);
                whirl::hc::mix(w, res0.data() + t * W, m.data(), ij.data());
                for (int e = 0; e < E; ++e) wm = std::fmax(wm, std::fabs(mixed[static_cast<std::size_t>(t) * E + e] - m[e]) / (1.f + std::fabs(m[e])));
                for (int s = 0; s < HC; ++s) wi = std::fmax(wi, std::fabs(inj[static_cast<std::size_t>(t) * HC + s] - ij[s]) / (1.f + std::fabs(ij[s])));
            }
            std::printf("  hc kernels E %d %s: mixer max diff mixed %.3g inject %.3g\n", E, merged ? "merged" : "split", static_cast<double>(wm), static_cast<double>(wi));
            check(wm <= 5e-5f && wi <= 5e-5f, merged ? "hc kernels: mixer (merged down_inject) == hc::mix" : "hc kernels: mixer (split down + inject) == hc::mix");
            // with xn bitwise equal to normGrouped, the lo / gate-mean twins reproduce hc::mix bit for bit
            if (E == 8 && merged) {
                std::vector<float> xr(W), lo1(R + HC), loa1(R), inj1(HC), g1(W), m1(E), mref(E), ijref(HC);
                whirl::hc::normGrouped(res0.data(), gamma.data(), HC, static_cast<std::uint32_t>(E), eps, xr.data());
                whirl::hc::dot(di.data(), xr.data(), static_cast<std::uint32_t>(W), R + HC, lo1.data());
                twinLo(lo1, loa1, lo1.data() + R, inj1.data(), 1, R + HC, R, HC, R + HC);
                whirl::hc::dot(up.data(), loa1.data(), R, static_cast<std::uint32_t>(W), g1.data());
                twinGateMean(xr, g1, m1, 1, E, HC);
                whirl::hc::mix(w, res0.data(), mref.data(), ijref.data());
                check(std::memcmp(m1.data(), mref.data(), E * 4) == 0 && std::memcmp(inj1.data(), ijref.data(), HC * 4) == 0,
                      "hc kernels: hc_lo + hc_gate_mean twins == hc::mix given the same norm (bitwise)");
            }
        }
        // 5. head mixer form: no inject output (inj null) leaves the scatter weights alone; a layer mixer without inject
        // weights writes zeros
        {
            std::vector<float> lo = fill(g, static_cast<std::size_t>(N) * R), loa(static_cast<std::size_t>(N) * R), inj(static_cast<std::size_t>(N) * HC, -3.f);
            twinLo(lo, loa, nullptr, nullptr, N, R, R, HC, HC);
            bool kept = true;
            for (float v : inj) kept = kept && v == -3.f;
            twinLo(lo, loa, nullptr, inj.data(), N, R, R, HC, HC);
            bool zeros = true;
            for (float v : inj) zeros = zeros && v == 0.f;
            check(kept && zeros, "hc kernels: hc_lo without inject source: head form untouched, layer form zeros");
        }
    }
}
