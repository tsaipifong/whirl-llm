// v0252-qwen4-ple (PLAN V1-161): the PLE n-gram embedding of qwen4exp - the CPU reference whirl/ple.h (gate, gated value,
// grouped norm, dilated causal conv with its per-sequence state, injection into the hc residual, the history keyed by
// position) against values computed here by plain loops written from the upstream formulas (llama.cpp b12969
// src/models/qwen4exp.cpp build_ple :1442-1514, progress\v0252-qwen4-ple.PRIOR_ART.md section 1): the conv state carried
// across calls equals one long call, batch prefill equals token by token, two interleaved sequences equal separate runs, a
// rolled-back verify equals the straight run, the n-gram rows of split calls equal ngram::rowsOf of the whole sequence, and
// the route (qwen35 / qwen35moe never take the PLE path). Optional: real weights and the llama.cpp reference dump.
// Included by model_tests.cpp after qwen4_hc_tests.inc (uses Qwen4Tiny, TinyModel, hc_test::Lcg / fill / f16f, check).
// SPDX-License-Identifier: Apache-2.0

namespace ple_test {

namespace P = whirl::ple;

// The independent reference: a whole sequence of T tokens at once, [t][stream][elem] indexing, double sums, the conv over a
// zero-padded array of every conv input (no state object).
struct Ref {
    int hc, E, K, dil;
    double eps;
    std::vector<double> gate, gated, conv, out;  // [T][hc], [T][W], [T][W], [T][W]
    void run(int T, const std::vector<float>& key, const std::vector<float>& value, const std::vector<float>& res,
             const std::vector<float>& nk, const std::vector<float>& nq, const std::vector<float>& nc, const std::vector<float>& w) {
        const int W = hc * E;
        auto rms = [&](const double* x, const float* g, double* y) {
            for (int s = 0; s < hc; ++s) {
                double ss = 0;
                for (int e = 0; e < E; ++e) ss += x[s * E + e] * x[s * E + e];
                const double r = 1.0 / std::sqrt(ss / E + eps);
                for (int e = 0; e < E; ++e) y[s * E + e] = x[s * E + e] * r * g[s * E + e];
            }
        };
        gate.assign(static_cast<std::size_t>(T) * hc, 0);
        gated.assign(static_cast<std::size_t>(T) * W, 0);
        conv.assign(static_cast<std::size_t>(T) * W, 0);
        out.assign(static_cast<std::size_t>(T) * W, 0);
        std::vector<double> xin(static_cast<std::size_t>(T) * W);  // the conv inputs of every token
        std::vector<double> kd(W), qd(W), kn(W), qn(W);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < W; ++i) {
                kd[i] = key[t * W + i];
                qd[i] = res[t * W + i];
            }
            rms(kd.data(), nk.data(), kn.data());
            rms(qd.data(), nq.data(), qn.data());
            for (int s = 0; s < hc; ++s) {
                double a = 0;
                for (int e = 0; e < E; ++e) a += kn[s * E + e] * qn[s * E + e];
                const double sc = a / std::sqrt(static_cast<double>(E));
                const double mag = std::sqrt(std::max(std::fabs(sc), 1e-6));
                const double sg = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0);
                gate[t * hc + s] = 1.0 / (1.0 + std::exp(-sg * mag));
                for (int e = 0; e < E; ++e) gated[t * W + s * E + e] = value[t * E + e] * gate[t * hc + s];
            }
            rms(gated.data() + static_cast<std::size_t>(t) * W, nc.data(), xin.data() + static_cast<std::size_t>(t) * W);
        }
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < W; ++i) {
                double a = 0;
                for (int k = 0; k < K; ++k) {
                    const int src = t - (K - 1 - k) * dil;  // out[c, t] = sum_k w[k, c] x[c, t - (K-1-k) dil] (qwen4exp.cpp:1484)
                    if (src >= 0) a += static_cast<double>(w[i * K + k]) * xin[static_cast<std::size_t>(src) * W + i];
                }
                conv[t * W + i] = a / (1.0 + std::exp(-a));
                out[t * W + i] = res[t * W + i] + (gated[t * W + i] + conv[t * W + i]);
            }
    }
};

struct Case {
    P::Dims d;
    int T = 0;
    std::vector<float> key, value, res, nk, nq, nc, w;
    P::LayerW lw() const { return {nk.data(), nq.data(), nc.data(), w.data()}; }
};

Case makeCase(int T, std::uint64_t seed) {
    Case c;
    c.d.hc = 2;
    c.d.E = 8;
    c.d.kernel = 4;
    c.d.dil = 3;
    c.d.ngram = 3;
    c.d.eps = 1e-6f;
    c.T = T;
    hc_test::Lcg g{seed};
    const std::size_t W = c.d.W();
    c.key = hc_test::fill(g, T * W);
    c.value = hc_test::fill(g, static_cast<std::size_t>(T) * c.d.E, 2.0f);
    c.res = hc_test::fill(g, T * W, 0.5f);
    c.nk = hc_test::fill(g, W, 0.5f, 1.0f);
    c.nq = hc_test::fill(g, W, 0.5f, 1.0f);
    c.nc = hc_test::fill(g, W, 0.5f, 1.0f);
    c.w = hc_test::fill(g, W * c.d.kernel);
    return c;
}

std::vector<P::RowMeta> metas(int t0, int t1, std::uint32_t seq) {
    std::vector<P::RowMeta> m;
    for (int t = t0; t < t1; ++t) m.push_back({seq, t, 100 + t});
    return m;
}

// runs rows [t0, t1) of case c on history h; res_out gets the updated rows
void runSpan(const Case& c, int t0, int t1, std::vector<P::History>& h, std::vector<float>& res_out, P::Trace* tr = nullptr,
             std::uint32_t seq = 0) {
    const std::size_t W = c.d.W();
    const std::vector<P::RowMeta> m = metas(t0, t1, seq);
    std::copy(c.res.begin() + t0 * W, c.res.begin() + t1 * W, res_out.begin() + t0 * W);
    P::applyRows(c.d, c.lw(), m, h, c.key.data() + t0 * W, c.value.data() + static_cast<std::size_t>(t0) * c.d.E,
                 res_out.data() + t0 * W, tr);
}

std::vector<P::History> hist1(const P::Dims& d, std::size_t n = 1) {
    std::vector<P::History> h(n);
    for (auto& x : h) x.init(d);
    return h;
}

double relErr(double got, double want) { return std::fabs(got - want) / std::max(1e-3, std::fabs(want)); }

// ---- the reference dump comparison (optional, section 9 of testQwen4Ple)
struct DumpT {
    std::string file;
    std::array<long long, 4> ne{};
};

// name -> its occurrences in order (one per ubatch: a chunked run writes each ubatch's rows separately)
std::map<std::string, std::vector<DumpT>> readIndex(const std::string& dir) {
    std::map<std::string, std::vector<DumpT>> m;
    std::ifstream in(std::filesystem::path(widen(dir)) / "index.tsv");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string name, occ, op, ty;
        DumpT t;
        ss >> name >> occ >> op >> ty >> t.ne[0] >> t.ne[1] >> t.ne[2] >> t.ne[3] >> t.file;
        if (ty == "f32") m[name].push_back(t);
    }
    return m;
}

// every occurrence of `name` concatenated (tokens are the slowest axis), exactly `want` floats
std::vector<float> readDump(const std::string& dir, const std::map<std::string, std::vector<DumpT>>& ix, const std::string& name, std::size_t want) {
    const auto it = ix.find(name);
    if (it == ix.end()) throw std::runtime_error("dump has no " + name);
    std::vector<float> v;
    v.reserve(want);
    for (const DumpT& t : it->second) {
        const std::size_t cnt = static_cast<std::size_t>(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        const std::size_t at = v.size();
        v.resize(at + cnt);
        std::ifstream in(std::filesystem::path(widen(dir)) / t.file, std::ios::binary);
        in.read(reinterpret_cast<char*>(v.data() + at), static_cast<std::streamsize>(cnt * 4));
        if (static_cast<std::size_t>(in.gcount()) != cnt * 4) throw std::runtime_error(name + ": short read");
    }
    if (v.size() != want) throw std::runtime_error(name + ": " + std::to_string(v.size()) + " values, expected " + std::to_string(want));
    return v;
}

// max |a - b|, max |b| and max elementwise |a - b| / max(|b|, floor) over n values
struct Diff {
    double max_abs = 0, max_ref = 0, max_rel = 0;
    std::size_t n = 0, equal = 0;
    void add(double a, double b, double floor = 1e-6) {
        const double d = std::fabs(a - b);
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::fabs(b));
        max_rel = std::max(max_rel, d / std::max(std::fabs(b), floor));
        ++n;
        equal += a == b ? 1 : 0;
    }
    void print(const char* what) const {
        std::printf("  ple dump: %-44s n=%zu bitwise-equal=%zu max_abs=%.3e max|ref|=%.3e normwise=%.3e max_rel=%.3e\n", what, n,
                    equal, max_abs, max_ref, max_ref > 0 ? max_abs / max_ref : 0.0, max_rel);
    }
};

void qwen4PleDump(const std::string& gpath, const std::string& npath, const std::string& dir) {
    namespace N = whirl::ngram;
    const gguf::File f = gguf::File::open(gpath);
    const q::Config cfg = q::Config::fromGguf(f);
    if (!P::plePath(cfg)) throw std::runtime_error("the model has no PLE layer");
    const P::Dims d = P::dimsOf(cfg);
    const std::uint32_t E = d.E, W = d.W(), L = cfg.q4.ple_layer;
    const N::HashParams hp = N::hashParamsOf(cfg.q4);
    const N::Table tb = N::Table::open(npath, hp);
    std::vector<std::int64_t> toks;
    {
        std::ifstream in(std::filesystem::path(widen(dir)) / "tokens.txt");
        long long t = 0;
        while (in >> t) toks.push_back(t);
    }
    const std::size_t T = toks.size();
    if (T == 0) throw std::runtime_error("no tokens.txt");
    const auto ix = readIndex(dir);
    const std::string sL = std::to_string(L), sP = std::to_string(L - 1);
    std::printf("  ple dump: %s, %zu tokens, PLE layer %u, table %s (%s), E %u, hc %u, K %u, dil %u\n", dir.c_str(), T, L,
                tb.info().base.c_str(), std::string(gguf::typeName(tb.info().type)).c_str(), E, d.hc, d.kernel, d.dil);
    // the rows: ours (rowsOf + Table::fetch, Q8_0 decoded) against ple_embd (llama.cpp's get_rows of the same table)
    // through the forward's row source (ngram::TableSource, ple::tableRows with the history), checked against rowsOf
    const N::TableSource src(hp, tb);
    std::vector<P::RowMeta> m;
    for (std::size_t t = 0; t < T; ++t) m.push_back({0, static_cast<std::int64_t>(t), toks[t]});
    std::vector<std::uint32_t> rows(T * src.heads());
    {
        std::vector<P::History> h0(1);
        h0[0].init(d);
        P::tableRows(d, m, h0, src.heads(),
                     [&](std::int64_t t, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) { src.rowsAt(t, prev, out); },
                     rows.data());
    }
    check(rows == N::rowsOf(hp, toks), "ple dump: tableRows through TableSource equals rowsOf");
    std::vector<float> emb(T * E);
    src.fetch(rows, emb);
    const std::vector<float> emb_ll = readDump(dir, ix, "ple_embd", T * E);
    Diff de;
    for (std::size_t i = 0; i < emb.size(); ++i) de.add(emb[i], emb_ll[i]);
    de.print("ple_embd (rows + Q8_0 decode)");
    check(de.equal == de.n, "ple dump: our n-gram rows and Q8_0 decode equal llama.cpp's ple_embd bitwise");
    // weights at their offsets
    std::ifstream in(std::filesystem::path(widen(gpath)), std::ios::binary);
    auto tensorOf = [&](const std::string& n) {
        const gguf::TensorInfo* t = f.tensor(n);
        if (t == nullptr) throw std::runtime_error("missing " + n);
        return t;
    };
    auto readF32 = [&](const std::string& n) {
        const gguf::TensorInfo* t = tensorOf(n);
        if (t->type != gguf::GgmlType::f32) throw std::runtime_error(n + ": not f32");
        std::vector<float> v(t->nbytes() / 4);
        in.seekg(static_cast<std::streamoff>(f.absOffset(*t)));
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(t->nbytes()));
        return v;
    };
    auto readMat = [&](const std::string& n, std::uint32_t cols, std::uint32_t nrows) {
        const gguf::TensorInfo* t = tensorOf(n);
        std::vector<std::uint8_t> raw(t->nbytes());
        in.seekg(static_cast<std::streamoff>(f.absOffset(*t)));
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        const std::size_t rb = raw.size() / nrows;
        std::vector<float> v(static_cast<std::size_t>(nrows) * cols);
        for (std::uint32_t r = 0; r < nrows; ++r) N::decodeRow(t->type, raw.data() + r * rb, cols, v.data() + static_cast<std::size_t>(r) * cols);
        return v;
    };
    const std::string pre = "blk." + sL + ".";
    const std::vector<float> nk = readF32(pre + "ple_norm_key.weight"), nq = readF32(pre + "ple_norm_query.weight"),
                             nc = readF32(pre + "ple_norm_conv.weight"), cw = readF32(pre + "ple_conv1d.weight");
    const std::vector<float> wk = readMat(pre + "ple_key.weight", E, W), wv = readMat(pre + "ple_value.weight", E, E);
    const P::LayerW lw{nk.data(), nq.data(), nc.data(), cw.data()};
    // our f32 GEMVs against llama.cpp's (which quantizes the activations to 8 bits per 32-block first): the derived bound per
    // output is sum_j |w_j| * d_blk(j) / 2 with d_blk = max|x| of the block / 127 (the activation rounding alone)
    std::vector<float> key(T * W), val(T * E);
    const std::vector<float> key_ll = readDump(dir, ix, "ple_key_mm-" + sL, T * W), val_ll = readDump(dir, ix, "ple_value_mm-" + sL, T * E);
    auto gemv = [&](const std::vector<float>& w, std::uint32_t nrows, std::vector<float>& y, const std::vector<float>& yll, const char* what) {
        Diff df;
        std::size_t within = 0;
        double worst = 0;
        for (std::size_t t = 0; t < T; ++t) {
            const float* x = emb.data() + t * E;
            std::vector<double> half(E);
            for (std::uint32_t b = 0; b < E; b += 32) {
                float amax = 0;
                for (std::uint32_t j = b; j < b + 32; ++j) amax = std::max(amax, std::fabs(x[j]));
                for (std::uint32_t j = b; j < b + 32; ++j) half[j] = amax / 127.0 / 2.0;
            }
            for (std::uint32_t r = 0; r < nrows; ++r) {
                const float* wr = w.data() + static_cast<std::size_t>(r) * E;
                float a = 0;
                double bound = 0;
                for (std::uint32_t j = 0; j < E; ++j) {
                    a += wr[j] * x[j];
                    bound += std::fabs(wr[j]) * half[j];
                }
                y[t * nrows + r] = a;
                const double dd = std::fabs(static_cast<double>(a) - yll[t * nrows + r]);
                within += dd <= bound ? 1 : 0;
                worst = std::max(worst, bound > 0 ? dd / bound : 0.0);
                df.add(a, yll[t * nrows + r]);
            }
        }
        df.print(what);
        std::printf("  ple dump: %-44s within the 8-bit activation bound: %zu / %zu, worst |diff| / bound = %.3f\n", what, within, df.n, worst);
    };
    gemv(wk, W, key, key_ll, "ple_key GEMV (ours f32 vs llama.cpp)");
    gemv(wv, E, val, val_ll, "ple_value GEMV (ours f32 vs llama.cpp)");
    // the residual entering the PLE block = layer L-1's output
    const std::vector<float> res_in = readDump(dir, ix, "l_last-" + sP, T * W);
    const std::vector<float> gate_ll = readDump(dir, ix, "ple_gate-" + sL, T * d.hc), gated_ll = readDump(dir, ix, "ple_gated_value-" + sL, T * W),
                             conv_ll = readDump(dir, ix, "ple_conv_out-" + sL, T * W);
    // (a) llama.cpp's own GEMV outputs as inputs: isolates the elementwise ops; (b) the whole CPU reference from the rows
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<P::History> h(1);
        h[0].init(d);
        std::vector<float> res = res_in;
        P::Trace tr;
        P::applyRows(d, lw, m, h, pass == 0 ? key_ll.data() : key.data(), pass == 0 ? val_ll.data() : val.data(), res.data(), &tr);
        Diff dg, dv, dc, dr;
        for (std::size_t i = 0; i < T * d.hc; ++i) dg.add(tr.gate[i], gate_ll[i]);
        for (std::size_t i = 0; i < T * W; ++i) {
            dv.add(tr.gated[i], gated_ll[i]);
            dc.add(tr.conv_out[i], conv_ll[i]);
            dr.add(res[i], res_in[i] + (gated_ll[i] + conv_ll[i]));
        }
        const char* tag = pass == 0 ? "[llama GEMV in]" : "[ours from rows]";
        dg.print((std::string("ple_gate ") + tag).c_str());
        dv.print((std::string("ple_gated_value ") + tag).c_str());
        dc.print((std::string("ple_conv_out ") + tag).c_str());
        dr.print((std::string("residual after PLE ") + tag).c_str());
        check(std::isfinite(dr.max_abs), std::string("ple dump: CPU reference finite ") + tag);
    }
}

}  // namespace ple_test

static void testQwen4Ple() {
    using namespace ple_test;
    const int T = 14;
    const Case c = makeCase(T, 4242);
    const std::size_t W = c.d.W();

    // 1. the whole forward against the independent loop (gate, gated value, conv out, the injected residual)
    {
        std::vector<P::History> h = hist1(c.d);
        std::vector<float> res(c.res.size());
        P::Trace tr;
        runSpan(c, 0, T, h, res, &tr);
        Ref r{static_cast<int>(c.d.hc), static_cast<int>(c.d.E), static_cast<int>(c.d.kernel), static_cast<int>(c.d.dil), c.d.eps, {}, {}, {}, {}};
        r.run(T, c.key, c.value, c.res, c.nk, c.nq, c.nc, c.w);
        double eg = 0, ev = 0, ec = 0, eo = 0;
        for (std::size_t i = 0; i < r.gate.size(); ++i) eg = std::max(eg, relErr(tr.gate[i], r.gate[i]));
        for (std::size_t i = 0; i < r.gated.size(); ++i) {
            ev = std::max(ev, relErr(tr.gated[i], r.gated[i]));
            ec = std::max(ec, relErr(tr.conv_out[i], r.conv[i]));
            // the sum res + (g + c) can cancel: relative to the operands' magnitude (two f32 adds on top of g / c's own error)
            const std::size_t t = i / W, j = i % W;
            const double mag = std::fabs(c.res[i]) + std::fabs(r.gated[t * W + j]) + std::fabs(r.conv[t * W + j]);
            eo = std::max(eo, std::fabs(res[i] - r.out[i]) / std::max(1e-3, mag));
        }
        check(eg < 1e-5 && ev < 1e-5, "ple: gate and gated value match the upstream formula (rel " + std::to_string(eg) + ", " + std::to_string(ev) + ")");
        check(ec < 1e-5, "ple: dilated causal conv out matches the zero-padded loop (rel " + std::to_string(ec) + ")");
        check(eo < 1e-5, "ple: injected residual res + (gated + conv) matches (rel " + std::to_string(eo) + ")");
        // the conv reached back hist() rows: token hist() is the first with every tap present (its output differs from a
        // run without history), so the state is really read
        bool any_nonzero = false;
        for (std::size_t i = 0; i < W; ++i) any_nonzero = any_nonzero || tr.conv_out[(c.d.hist()) * W + i] != 0.0f;
        check(any_nonzero, "ple: conv output after hist() rows is not zero");
    }

    // 2. the conv state carried across two calls equals one long call (bitwise); 3. token by token equals the batch
    {
        std::vector<float> one(c.res.size()), two(c.res.size()), tok(c.res.size());
        auto h1 = hist1(c.d), h2 = hist1(c.d), h3 = hist1(c.d);
        runSpan(c, 0, T, h1, one);
        runSpan(c, 0, 5, h2, two);
        runSpan(c, 5, T, h2, two);
        for (int t = 0; t < T; ++t) runSpan(c, t, t + 1, h3, tok);
        check(std::memcmp(one.data(), two.data(), one.size() * 4) == 0, "ple: conv state across two calls equals one call (bitwise)");
        check(std::memcmp(one.data(), tok.data(), one.size() * 4) == 0, "ple: token-by-token decode equals the batch prefill (bitwise)");
    }

    // 4. two sequences interleaved in one batch equal separate runs (each its own history)
    {
        Case c2 = makeCase(T, 99);  // other inputs, the same layer weights
        c2.nk = c.nk;
        c2.nq = c.nq;
        c2.nc = c.nc;
        c2.w = c.w;
        std::vector<float> sep1(c.res.size()), sep2(c2.res.size());
        auto ha = hist1(c.d), hb = hist1(c.d);
        runSpan(c, 0, T, ha, sep1);
        runSpan(c2, 0, T, hb, sep2);
        // batch: rows alternate seq 0 (case c) and seq 1 (case c2)
        auto hh = hist1(c.d, 2);
        std::vector<P::RowMeta> m;
        std::vector<float> key, val, res;
        for (int t = 0; t < T; ++t)
            for (std::uint32_t s = 0; s < 2; ++s) {
                const Case& cc = s == 0 ? c : c2;
                m.push_back({s, t, 7});
                key.insert(key.end(), cc.key.begin() + t * W, cc.key.begin() + (t + 1) * W);
                val.insert(val.end(), cc.value.begin() + t * c.d.E, cc.value.begin() + (t + 1) * c.d.E);
                res.insert(res.end(), cc.res.begin() + t * W, cc.res.begin() + (t + 1) * W);
            }
        P::applyRows(c.d, c.lw(), m, hh, key.data(), val.data(), res.data());
        bool same = true;
        for (int t = 0; t < T; ++t) {
            same = same && std::memcmp(res.data() + (2 * t) * W, sep1.data() + t * W, W * 4) == 0;
            same = same && std::memcmp(res.data() + (2 * t + 1) * W, sep2.data() + t * W, W * 4) == 0;
        }
        check(same, "ple: two interleaved sequences equal separate runs (bitwise)");
    }

    // 5. a verify that kept only some rows: rows 0..5, then a verify of rows 6..10 whose rows 7..10 are garbage, then the
    // real rows 7..13 from position 7 -> equals the straight run (the history is keyed by position)
    {
        std::vector<float> straight(c.res.size()), rolled(c.res.size());
        auto hs = hist1(c.d), hr = hist1(c.d);
        runSpan(c, 0, T, hs, straight);
        runSpan(c, 0, 6, hr, rolled);
        Case bad = c;
        hc_test::Lcg g{31337};
        for (int t = 7; t < 11; ++t)
            for (std::size_t i = 0; i < W; ++i) bad.key[t * W + i] = g.next() * 3.0f;
        std::vector<float> scratch(c.res.size());
        runSpan(bad, 6, 11, hr, scratch);
        std::copy(scratch.begin() + 6 * W, scratch.begin() + 7 * W, rolled.begin() + 6 * W);  // row 6 was accepted
        runSpan(c, 7, T, hr, rolled);
        check(std::memcmp(straight.data(), rolled.data(), straight.size() * 4) == 0, "ple: restart inside a verify equals the straight run (bitwise)");
        // a position never written reads as zero / no token
        P::History e;
        e.init(c.d);
        check(e.row(3) == nullptr && e.tok(3) == P::History::kNone && e.row(-1) == nullptr, "ple: missing history reads as zero row / no token");
        // after clear() the old rows are gone
        hr.front().clear();
        check(hr.front().row(12) == nullptr && hr.front().tok(12) == P::History::kNone, "ple: History::clear drops every entry");
    }

    // 6. gate edge cases: zero key -> score 0 -> sgn 0 -> sigmoid(0) = 0.5 exactly; a tiny score is clamped to 1e-6 first
    {
        P::Dims d = c.d;
        std::vector<float> key(W, 0.0f), gt(d.hc);
        P::gate(d, c.lw(), key.data(), c.res.data(), gt.data());
        check(gt[0] == 0.5f && gt[1] == 0.5f, "ple: gate of a zero score is exactly 0.5");
    }

    // 7. n-gram rows through the history: split calls equal ngram::rowsOf of the whole sequence; a rolled-back verify too
    {
        const Qwen4Tiny m;
        const std::vector<std::uint8_t> img = m.build();
        const q::Config cfg = q::Config::fromGguf(gguf::File::parse(img));
        const whirl::ngram::HashParams hp = whirl::ngram::hashParamsOf(cfg.q4);
        const P::Dims d = P::dimsOf(cfg);
        std::vector<std::int64_t> toks = {3, 4, 10, 5, 6, 7, 10, 10, 8, 9, 2, 1};
        const std::vector<std::uint32_t> whole = whirl::ngram::rowsOf(hp, toks);
        auto rowsAt = [&](std::int64_t t, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) {
            whirl::ngram::rowsAt(hp, t, prev, out);
        };
        const std::uint32_t H = hp.heads();
        auto hh = hist1(d);
        std::vector<std::uint32_t> got(toks.size() * H);
        std::vector<P::RowMeta> m1, m2, bad;
        for (int t = 0; t < 5; ++t) m1.push_back({0, t, toks[t]});
        for (int t = 5; t < 9; ++t) bad.push_back({0, t, t == 5 ? toks[t] : 77});  // verify: row 5 right, 6..8 wrong drafts
        for (int t = 6; t < static_cast<int>(toks.size()); ++t) m2.push_back({0, t, toks[t]});
        std::vector<std::uint32_t> junk(bad.size() * H);
        P::tableRows(d, m1, hh, H, rowsAt, got.data());
        P::tableRows(d, bad, hh, H, rowsAt, junk.data());
        std::copy(junk.begin(), junk.begin() + H, got.begin() + 5 * H);
        P::tableRows(d, m2, hh, H, rowsAt, got.data() + 6 * H);
        check(got == whole, "ple: n-gram rows of split calls (with a rolled-back verify) equal rowsOf of the whole sequence");
        check(d.hc == 2 && d.E == 256 && d.kernel == 4 && d.dil == 3 && d.hist() == 9, "ple: dims from the config (dilation = n-gram size)");
    }

    // 8. the route: qwen4exp with ple.layers takes the PLE path; qwen35 / qwen35moe never; qwen4exp without ple.layers neither
    {
        const Qwen4Tiny m;
        const std::vector<std::uint8_t> img = m.build();
        check(P::plePath(q::Config::fromGguf(gguf::File::parse(img))), "ple: qwen4exp config with ple.layers takes the PLE path");
        for (bool moe : {false, true}) {
            const TinyModel t(moe);
            const std::vector<std::uint8_t> im = t.build();
            check(!P::plePath(q::Config::fromGguf(gguf::File::parse(im))), moe ? "ple: qwen35moe never takes the PLE path" : "ple: qwen35 never takes the PLE path");
        }
        Qwen4Tiny np;
        np.arrays.erase("ple.layers");
        for (const char* k : {"ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel", "ple.eos_token_id", "ple.image_token_id",
                              "embedding_length_per_layer_input"})
            np.hp.erase(k);
        for (const char* k : {"ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes"}) np.arrays.erase(k);
        np.makeTensors();
        const std::vector<std::uint8_t> im2 = np.build();
        bool ok = false;
        try {
            ok = !P::plePath(q::Config::fromGguf(gguf::File::parse(im2)));
        } catch (const std::exception& e) {
            ok = false;
            std::printf("  ple: qwen4exp without ple keys did not parse: %s\n", e.what());
        }
        check(ok, "ple: qwen4exp without ple.layers never takes the PLE path");
    }

    // 9. optional: the llama.cpp b12969 reference dump (scratch\qwen4_ref\dump_*, run_dumps.bat) with our file and the Q8_0
    // table: WHIRL_TEST_QWEN4_GGUF (main file), WHIRL_TEST_QWEN4_NGRAM (table), WHIRL_TEST_QWEN4_DUMP (one dump folder).
    // Reads the PLE tensors at their offsets (~22 MB) and only the table rows the prompt hashes to; prints the measured
    // differences (no threshold: the report compares them with the derived rounding); checks only that the inputs agree.
    auto env = [](const char* k) {
        char* p = nullptr;
        std::size_t l = 0;
        std::string v;
        if (_dupenv_s(&p, &l, k) == 0 && p != nullptr) {
            v = p;
            std::free(p);
        }
        return v;
    };
    const std::string gpath = env("WHIRL_TEST_QWEN4_GGUF"), npath = env("WHIRL_TEST_QWEN4_NGRAM"), dpath = env("WHIRL_TEST_QWEN4_DUMP");
    if (!gpath.empty() && !npath.empty() && !dpath.empty()) {
        try {
            qwen4PleDump(gpath, npath, dpath);
        } catch (const std::exception& e) {
            check(false, std::string("ple dump: ") + e.what());
        }
    }
}

// v0252-qwen4-pledev (PLAN V1-175): the prefill PLE kernels ple_gate_x / ple_conv_inject (kernels/shared/ple_rows_kernels.h)
// through host twins that run the kernels' own per-thread functions (kernels/shared/ple_rows.h pler_gate_x_one /
// pler_conv_inject_one) the way Context::pleDevBlock launches them, pinned BIT FOR BIT against the CPU reference
// whirl::ple::applyRows (the host path): the residual of every row, and the History the block leaves. Also pler_expf against
// the C runtime's std::exp(float) (the UCRT fix table: every entry, its neighbours, a sweep) - a Windows update that changes
// ucrtbase expf fails here. The device runs the same IEEE operations (no contraction: the kernel set's ISA with and without
// -ffp-contract=off is identical, scratch/qwen4_ple/devchk); the GPU bit-compare is scratch/qwen4_ple/gpu_ple.sh.
#include "../../kernels/shared/ple_rows.h"
#include "../../kernels/shared/ple_gatep.h"  // v0252-qwen4-pleg: ple_gate_xp math (testQwen4PleGatep; moved from gfx1151/ by v0252-qwen4-r97pleg)
#include "../../kernels/shared/ple_gates.h"  // v0252-qwen4-r97pleg: ple_gate_xs math (testQwen4PleGates)

namespace ple_test {

// the device block on the host: rows [t0, t1) of case c (positions t0 ..), History h of sequence 0 as pleDevBlock reads and
// leaves it; res_out rows [t0, t1) get the injected residual
void twinDevBlock(const Case& c, int t0, int t1, std::vector<P::History>& h, std::vector<float>& res_out) {
    const P::Dims& d = c.d;
    const int E = static_cast<int>(d.E), HC = static_cast<int>(d.hc), W = static_cast<int>(d.W()), K = static_cast<int>(d.kernel);
    const int hist = static_cast<int>(d.hist()), n = t1 - t0;
    std::copy(c.res.begin() + static_cast<std::ptrdiff_t>(t0) * W, c.res.begin() + static_cast<std::ptrdiff_t>(t1) * W,
              res_out.begin() + static_cast<std::ptrdiff_t>(t0) * W);
    if (t0 == 0) h[0].clear();
    std::vector<float> xh(static_cast<std::size_t>(hist) * W, 0.0f);
    unsigned int hmask = 0;
    for (int j = 0; j < hist; ++j) {
        const float* row = h[0].row(static_cast<std::int64_t>(t0) - hist + j);
        if (row == nullptr) continue;
        std::copy(row, row + W, xh.begin() + static_cast<std::ptrdiff_t>(j) * W);
        hmask |= 1u << j;
    }
    std::vector<float> kx(c.key.begin() + static_cast<std::ptrdiff_t>(t0) * W, c.key.begin() + static_cast<std::ptrdiff_t>(t1) * W);
    std::vector<float> gate(static_cast<std::size_t>(n) * HC);
    const float* val = c.value.data() + static_cast<std::size_t>(t0) * E;
    float* res = res_out.data() + static_cast<std::size_t>(t0) * W;
    const float inv = 1.0f / std::sqrt(static_cast<float>(E));
    for (int idx = 0; idx < n * HC; ++idx)
        pler_gate_x_one(idx, kx.data(), val, res, c.nk.data(), c.nq.data(), c.nc.data(), gate.data(), E, HC, d.eps, inv);
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < W; ++i)
            pler_conv_inject_one(i, t, res, kx.data(), xh.data(), val, gate.data(), c.w.data(), E, HC, K, static_cast<int>(d.dil), hist,
                                 hmask);
    const int keep = std::min(n, hist + static_cast<int>(P::kRollbackRows));
    for (int r = n - keep; r < n; ++r) h[0].putRow(t0 + r, kx.data() + static_cast<std::size_t>(r) * W);
}

Case makeCaseE(int T, std::uint64_t seed, std::uint32_t hc, std::uint32_t E) {
    Case c;
    c.d.hc = hc;
    c.d.E = E;
    c.d.kernel = 4;
    c.d.dil = 3;
    c.d.ngram = 3;
    c.d.eps = 1e-6f;
    c.T = T;
    hc_test::Lcg g{seed};
    const std::size_t W = c.d.W();
    c.key = hc_test::fill(g, T * W, 3.0f);
    c.value = hc_test::fill(g, static_cast<std::size_t>(T) * c.d.E, 2.0f);
    c.res = hc_test::fill(g, T * W, 4.0f);
    c.nk = hc_test::fill(g, W, 0.5f, 1.0f);
    c.nq = hc_test::fill(g, W, 0.5f, 1.0f);
    c.nc = hc_test::fill(g, W, 2.0f, 1.0f);
    c.w = hc_test::fill(g, W * c.d.kernel, 3.0f);
    return c;
}

bool sameBits(const float* a, const float* b, std::size_t n, std::size_t* first = nullptr) {
    for (std::size_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, 4) != 0) {
            if (first != nullptr) *first = i;
            return false;
        }
    return true;
}

}  // namespace ple_test

// v0252-qwen4-pleg (PLAN V1-169): host twin of ple_gate_xp (kernels/gfx1151/ple_rows.hip) for (row, stream) idx, in the
// kernel's order: per-thread slot sums (plegp_acc), the wave32 butterfly (lane l: x_l + x_{l ^ off}), waves 0..7 in order
namespace ple_test {
void twinGateXp(int idx, float* key_x, const float* val, const float* res, const float* nk, const float* nq, const float* nc, float* gate,
                int E, int hc, float eps, float inv) {
    const int t = idx / hc, s = idx - t * hc, E4 = E / 4;
    float* k = key_x + static_cast<std::size_t>(idx) * E;
    const float* r = res + static_cast<std::size_t>(idx) * E;
    const float* v = val + static_cast<std::size_t>(t) * E;
    const float *a_n = nk + static_cast<std::size_t>(s) * E, *b_n = nq + static_cast<std::size_t>(s) * E, *c_n = nc + static_cast<std::size_t>(s) * E;
    std::vector<std::array<float, 4>> part(PLEGP_THREADS);
    for (int tid = 0; tid < PLEGP_THREADS; ++tid) {
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < PLEGP_V; ++j) {
            const int e4 = tid + j * PLEGP_THREADS;
            if (e4 < E4) plegp_acc(a, k + 4 * e4, r + 4 * e4, v + 4 * e4, a_n + 4 * e4, b_n + 4 * e4);
        }
        for (int c = 0; c < 4; ++c) part[static_cast<std::size_t>(tid)][static_cast<std::size_t>(c)] = a[c];
    }
    float S[4];
    for (int c = 0; c < 4; ++c) {
        float wsum[PLEGP_WAVES];
        for (int w = 0; w < PLEGP_WAVES; ++w) {
            float x[32];
            for (int l = 0; l < 32; ++l) x[l] = part[static_cast<std::size_t>(32 * w + l)][static_cast<std::size_t>(c)];
            for (int off = 16; off >= 1; off >>= 1) {
                float y[32];
                for (int l = 0; l < 32; ++l) {
                    volatile float sum = x[l] + x[l ^ off];
                    y[l] = sum;
                }
                std::copy(y, y + 32, x);
            }
            wsum[w] = x[0];
        }
        float acc = wsum[0];
        for (int w = 1; w < PLEGP_WAVES; ++w) acc = acc + wsum[w];
        S[c] = acc;
    }
    float g, cs;
    plegp_finish(S, E, eps, inv, &g, &cs);
    gate[idx] = g;
    for (int e = 0; e < E; ++e) k[e] = plegp_x(v[e], g, cs, c_n[e]);
}
}  // namespace ple_test

// v0252-qwen4-pleg: the parallel PLE gate (balance / fast) against the serial one: same gate and conv input up to the
// summation order (relative 1e-5 on the gate, 1e-4 of the row's largest |x| on x), on Qwen4's shape and a small E; and the
// eligibility check (E % 4, E <= 4096). The device runs the twin's functions in the twin's order (kt bench pleg checks it).
static void testQwen4PleGatep() {
    using namespace ple_test;
    check(plegpFits(2048) && plegpFits(8) && plegpFits(4096) && !plegpFits(4100) && !plegpFits(2046) && !plegpFits(0),
          "pleg: plegpFits accepts E % 4 == 0, 0 < E <= 4096 only");
    for (const std::uint32_t E : {8u, 2048u, 4096u}) {
        const int T = 6, HC = 4;
        const Case c = makeCaseE(T, 4242 + E, HC, E);
        const float inv = 1.0f / std::sqrt(static_cast<float>(E));
        std::vector<float> ks = c.key, kp = c.key, gs(static_cast<std::size_t>(T) * HC), gp(gs.size());
        for (int idx = 0; idx < T * HC; ++idx) {
            pler_gate_x_one(idx, ks.data(), c.value.data(), c.res.data(), c.nk.data(), c.nq.data(), c.nc.data(), gs.data(), static_cast<int>(E), HC,
                            c.d.eps, inv);
            twinGateXp(idx, kp.data(), c.value.data(), c.res.data(), c.nk.data(), c.nq.data(), c.nc.data(), gp.data(), static_cast<int>(E), HC,
                       c.d.eps, inv);
        }
        double gerr = 0.0, xerr = 0.0;
        for (std::size_t i = 0; i < gs.size(); ++i) gerr = std::max(gerr, std::fabs(static_cast<double>(gs[i]) - gp[i]) / std::max(1e-30, std::fabs(static_cast<double>(gs[i]))));
        for (int idx = 0; idx < T * HC; ++idx) {
            double mx = 0.0, d = 0.0;
            for (std::uint32_t e = 0; e < E; ++e) {
                const std::size_t i = static_cast<std::size_t>(idx) * E + e;
                mx = std::max(mx, std::fabs(static_cast<double>(ks[i])));
                d = std::max(d, std::fabs(static_cast<double>(ks[i]) - kp[i]));
            }
            xerr = std::max(xerr, d / std::max(mx, 1e-30));
        }
        check(gerr <= 1e-5 && xerr <= 1e-4, "pleg: E " + std::to_string(E) + " ple_gate_xp twin == ple_gate_x within the summation order (gate rel " +
                                                std::to_string(gerr) + ", x rel " + std::to_string(xerr) + ")");
    }
}

// v0252-qwen4-r97pleg (PLAN V1-169): ple_gate_xs (kernels/ple_rows.hip, gfx1201) on the host: the same term functions and the
// same add chains as the kernel (kernels/shared/ple_gates.h), item by item. The kernel's tiling only changes WHO computes a
// term and WHERE it is read from (LDS), never the order of the adds, so this twin is the kernel's arithmetic.
namespace ple_test {
void twinGateXs(int idx, float* key_x, const float* val, const float* res, const float* nk, const float* nq, const float* nc, float* gate,
                int E, int hc, float eps, float inv) {
    const int t = idx / hc, s = idx - t * hc;
    float* k = key_x + static_cast<std::size_t>(idx) * E;
    const float* r = res + static_cast<std::size_t>(idx) * E;
    const float* v = val + static_cast<std::size_t>(t) * E;
    const float *a_n = nk + static_cast<std::size_t>(s) * E, *b_n = nq + static_cast<std::size_t>(s) * E, *c_n = nc + static_cast<std::size_t>(s) * E;
    float s1 = 0.0f, s2 = 0.0f;
    for (int e = 0; e < E; ++e) {
        s1 = plegs_add(s1, plegs_tsq(k[e]));
        s2 = plegs_add(s2, plegs_tsq(r[e]));
    }
    const float sk = pler_scale(s1, E, eps), sq = pler_scale(s2, E, eps);
    float a = 0.0f;
    for (int e = 0; e < E; ++e) a = plegs_add(a, plegs_tdot(k[e], sk, a_n[e], r[e], sq, b_n[e]));
    const float g = plegs_gate(a, inv);
    gate[idx] = g;
    float ss = 0.0f;
    for (int e = 0; e < E; ++e) ss = plegs_add(ss, plegs_tgx(v[e], g));
    const float sc = pler_scale(ss, E, eps);
    for (int e = 0; e < E; ++e) k[e] = plegs_x(v[e], g, sc, c_n[e]);
}
}  // namespace ple_test

// v0252-qwen4-r97pleg: ple_gate_xs (precise-safe) BIT FOR BIT against the serial ple_gate_x (pler_gate_x_one): random rows on
// Qwen4's shape (E 2048, hc 4) and a one-tile E 64, plus rows scaled to 1e-20 (denormal terms) and 1e15 (large sums), gate
// and x; and the eligibility check (E % 64). The GPU bit-compare is kt family plegs (tests/kernels/bench_kernels.cpp).
static void testQwen4PleGates() {
    using namespace ple_test;
    check(plegsFits(2048) && plegsFits(64) && plegsFits(4096) && !plegsFits(2016) && !plegsFits(32) && !plegsFits(0),
          "plegs: plegsFits accepts E % 64 == 0, E > 0 only");
    for (const std::uint32_t E : {64u, 2048u})
        for (const float scale : {1.0f, 1e-20f, 1e15f}) {
            const int T = 6, HC = 4;
            Case c = makeCaseE(T, 9090 + E + static_cast<std::uint32_t>(scale > 1.0f ? 2 : scale < 1.0f ? 1 : 0), HC, E);
            for (float& x : c.key) x *= scale;
            for (float& x : c.res) x *= scale;
            const float inv = 1.0f / std::sqrt(static_cast<float>(E));
            std::vector<float> ks = c.key, kx = c.key, gs(static_cast<std::size_t>(T) * HC), gx(gs.size());
            for (int idx = 0; idx < T * HC; ++idx) {
                pler_gate_x_one(idx, ks.data(), c.value.data(), c.res.data(), c.nk.data(), c.nq.data(), c.nc.data(), gs.data(), static_cast<int>(E), HC,
                                c.d.eps, inv);
                twinGateXs(idx, kx.data(), c.value.data(), c.res.data(), c.nk.data(), c.nq.data(), c.nc.data(), gx.data(), static_cast<int>(E), HC,
                           c.d.eps, inv);
            }
            std::size_t fg = 0, fx = 0;
            const bool g_same = sameBits(gs.data(), gx.data(), gs.size(), &fg), x_same = sameBits(ks.data(), kx.data(), ks.size(), &fx);
            check(g_same && x_same, "plegs: E " + std::to_string(E) + " scale " + std::to_string(scale) +
                                        " ple_gate_xs twin bitwise == ple_gate_x (gate " + (g_same ? "same" : "differs at " + std::to_string(fg)) +
                                        ", x " + (x_same ? "same" : "differs at " + std::to_string(fx)) + ")");
        }
}

static void testQwen4PleKernels() {
    using namespace ple_test;
    // 0. the device side of the shared math uses no approximate intrinsic (12-07 GPU bit-compare: __fsqrt_rn is
    // __ocml_native_sqrt_f32 - v_sqrt_f32 without the correction steps - unless OCML_BASIC_ROUNDED_OPERATIONS is defined, so
    // the norms were up to an ulp off on both cards and the outputs drifted; the host twins cannot see it). sqrtf and '/' are
    // correctly rounded in HIP device code by default (-fhip-fp32-correctly-rounded-divide-sqrt).
#ifdef WHIRL_SOURCE_DIR
    {
        std::ifstream f(std::filesystem::path(WHIRL_SOURCE_DIR) / "kernels" / "shared" / "ple_rows.h", std::ios::binary);
        const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::string hit;
        for (const char* bad : {"__fsqrt_rn", "__frsqrt_rn", "__fdividef", "__expf", "__frcp_rn", "native_", "rsqrtf", "__builtin_amdgcn"})
            if (src.find(bad) != std::string::npos) hit += std::string(hit.empty() ? "" : ", ") + bad;
        check(!src.empty() && hit.empty(), "pledev: kernels/shared/ple_rows.h uses no approximate device intrinsic" +
                                               (hit.empty() ? std::string() : " (found: " + hit + ")"));
    }
#endif
    // 1. exp / sigmoid / silu: the table entries, their float neighbours, a sweep of the bit patterns with |x| <= 256, specials
    {
        std::size_t n = 0, bad = 0, bad_sig = 0;
        auto one = [&](float x) {
            volatile float xv = x;
            const float r = std::exp(static_cast<float>(xv)), p = pler_expf(xv);
            ++n;
            if (std::memcmp(&r, &p, 4) != 0) ++bad;
            const float s0 = whirl::hc::sigmoid(xv), s1 = pler_sigmoid(xv), u0 = whirl::hc::silu(xv), u1 = pler_silu(xv);
            if (std::memcmp(&s0, &s1, 4) != 0 || std::memcmp(&u0, &u1, 4) != 0) ++bad_sig;
        };
        for (int i = 0; i < PLER_EXP_FIX_N; ++i)
            for (int dlt = -1; dlt <= 1; ++dlt) one(pler_float(pler_exp_fix[i] + static_cast<unsigned int>(dlt)));
        const unsigned int top = pler_bits(256.0f);
        for (unsigned int u = 0; u <= top; u += 997u) {
            one(pler_float(u));
            one(pler_float(u | 0x80000000u));
        }
        for (const float x : {0.0f, -0.0f, 1e-30f, -1e-30f, 88.7f, 88.73f, 89.0f, -87.0f, -103.0f, -104.0f, -150.0f, 300.0f, -300.0f})
            one(x);
        check(bad == 0, "pledev: pler_expf == std::exp(float) bit for bit (" + std::to_string(n) + " inputs, " + std::to_string(bad) + " differ)");
        check(bad_sig == 0, "pledev: pler_sigmoid / pler_silu == hc::sigmoid / hc::silu bit for bit (" + std::to_string(bad_sig) + " differ)");
    }
    // 2. the kernels' twins against applyRows: Qwen4-35B-A3B's shape (hc 4, E 2048) and a small one; a block from position 0,
    // then a block that reads the first's History (hist rows), then a third; residual and History bit for bit
    for (const std::uint32_t E : {8u, 2048u}) {
        const int T = E == 8 ? 120 : 60;
        const Case c = makeCaseE(T, 777 + E, 4, E);
        const std::size_t W = c.d.W();
        std::vector<P::History> hh = hist1(c.d), hd = hist1(c.d);
        std::vector<float> rh(c.res.size()), rd(c.res.size());
        const int cut[4] = {0, 23, T - 13, T};  // block 2 starts within hist + kRollbackRows of block 1's end only for E 8
        for (int b = 0; b < 3; ++b) {
            if (cut[b] == 0) hh[0].clear();
            runSpan(c, cut[b], cut[b + 1], hh, rh);
            twinDevBlock(c, cut[b], cut[b + 1], hd, rd);
        }
        std::size_t first = 0;
        const bool same = sameBits(rh.data(), rd.data(), rh.size(), &first);
        check(same, "pledev: E " + std::to_string(E) + " device-twin residual == applyRows bit for bit" +
                        (same ? std::string() : " (first diff at " + std::to_string(first) + ")"));
        bool hsame = true;
        for (std::int64_t p = 0; p < T; ++p) {
            const float* a = hh[0].row(p);
            const float* b = hd[0].row(p);
            if ((a == nullptr) != (b == nullptr) || (a != nullptr && !sameBits(a, b, W))) hsame = false;
        }
        check(hsame, "pledev: E " + std::to_string(E) + " History after the device-twin blocks == after applyRows");
    }
}
