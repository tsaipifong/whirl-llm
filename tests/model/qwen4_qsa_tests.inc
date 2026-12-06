// v0252-qwen4-qsa (PLAN V1-162 / V1-159): Qwen Sparse Attention, first version, and the BF16 upload.
//  1. whirl/bf16.h against an arithmetic decode (sign / exponent / mantissa) of every one of the 65536 BF16 patterns
//     (zeros, subnormals, normals, inf, NaN payloads), bit for bit.
//  2. WeightLoader: a BF16 matrix and a BF16 vector of a TinyModel file are uploaded as F32 (same bits as 1), the Mat says
//     f32 with 4-byte columns, and the type statistics count them (VRAM bytes under bf16, file bytes in bf16_src_bytes).
//  3. The dense limit c * (top_k / c) + c - 1 (2051 for Qwen4-35B-A3B; 11 for the tiny config), the refusal above it,
//     and that a qwen35 / qwen35moe config never takes the QSA path.
//  4. The selection: whirl::qsa::selectedCells against the upstream rule rebuilt here (visible blocks (r + 1) / c with a
//     -inf mask on the rest of the pool, top min(n_pool, budget) by score, live = finite score, plus the (r + 1) % c tail;
//     llama.cpp b12969 build_qsa_sel / set_input_kpool): every cell up to the limit, fewer one token above it.
//  5. The indexer ops (pooled key, query, score) and the cache write against plain double loops.
//  6. bufferBytes counts the hyper-connection and indexer buffers of a qwen4exp config, nothing for qwen35.
//  7. Optional (WHIRL_TEST_QWEN4_GGUF): the real file's limit, and its BF16 indexer k_proj through bf16::toF32Row.
// Included by model_tests.cpp after testWeightBinding (uses runWeights, Qwen4Tiny, TinyModel, hc_test helpers). Host-only.
// SPDX-License-Identifier: Apache-2.0

namespace qsa_test {

// the arithmetic decode: value = (-1)^s * 2^(e - 127) * (1 + m / 128), subnormal 2^-126 * m / 128
double decodeBf16(std::uint16_t h, bool* is_nan, bool* is_inf) {
    const int s = h >> 15, e = (h >> 7) & 0xFF, m = h & 0x7F;
    *is_nan = e == 0xFF && m != 0;
    *is_inf = e == 0xFF && m == 0;
    double v = 0;
    if (e == 0)
        v = std::ldexp(static_cast<double>(m), -126 - 7);
    else if (e != 0xFF)
        v = std::ldexp(static_cast<double>(128 + m), e - 127 - 7);
    return s ? -v : v;
}

bool bf16Matches(std::uint16_t h, float got) {
    std::uint32_t gb;
    std::memcpy(&gb, &got, 4);
    bool nan = false, inf = false;
    const double v = decodeBf16(h, &nan, &inf);
    if (nan) return std::isnan(got) && (gb >> 31) == static_cast<std::uint32_t>(h >> 15) && ((gb >> 16) & 0x7F) == (h & 0x7Fu) && (gb & 0xFFFF) == 0;
    if (inf) return std::isinf(got) && std::signbit(got) == ((h >> 15) != 0);
    const float want = static_cast<float>(v);  // exact: a BF16 value is an f32 value
    std::uint32_t wb;
    std::memcpy(&wb, &want, 4);
    if (v == 0.0) wb = (h >> 15) ? 0x80000000u : 0u;  // keep the zero's sign
    return wb == gb;
}

// the upstream selection rule, rebuilt: the query at rank r, a pool of n_pool blocks (the visible ones first, the rest
// -inf as the pool mask makes them), top n_top = min(n_pool, budget) by score, live = finite, plus the tail cells.
std::vector<std::uint32_t> upstreamCells(std::uint32_t r, std::uint32_t c, std::uint32_t budget, const std::vector<float>& vis, std::uint32_t n_pool) {
    const std::uint32_t nv = (r + 1) / c;
    std::vector<double> sc(n_pool, -INFINITY);
    for (std::uint32_t b = 0; b < nv; ++b) sc[b] = vis[b];
    std::vector<std::uint32_t> ord(n_pool);
    for (std::uint32_t i = 0; i < n_pool; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
    const std::uint32_t n_top = std::min(n_pool, budget);
    std::vector<std::uint32_t> cells;
    for (std::uint32_t i = 0; i < n_top; ++i)
        if (std::isfinite(sc[ord[i]]))
            for (std::uint32_t k = 0; k < c; ++k) cells.push_back(ord[i] * c + k);
    const std::uint32_t n_tail = (r + 1) % c;
    for (std::uint32_t k = 0; k < n_tail; ++k) cells.push_back(r - k);
    std::sort(cells.begin(), cells.end());
    return cells;
}

void rmsD(std::vector<double>& x, const std::vector<float>& g, double eps) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double s = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    for (std::size_t e = 0; e < x.size(); ++e) x[e] = x[e] * s * g[e];
}

void ropeD(std::vector<double>& x, std::size_t off, std::uint32_t n_rot, int pos, double base) {
    const std::uint32_t half = n_rot / 2;
    for (std::uint32_t i = 0; i < half; ++i) {
        const double th = pos * std::pow(base, -2.0 * i / n_rot);
        const double a = x[off + i], b = x[off + i + half];
        x[off + i] = a * std::cos(th) - b * std::sin(th);
        x[off + i + half] = a * std::sin(th) + b * std::cos(th);
    }
}

}  // namespace qsa_test

void testQwen4Qsa() {
    using hc_test::close;
    // 1. BF16 -> F32, every pattern
    {
        bool ok = true;
        int nan_n = 0, inf_n = 0, sub_n = 0;
        std::vector<std::uint8_t> buf(65536 * 2);
        for (std::uint32_t h = 0; h < 65536; ++h) {
            const std::uint16_t b = static_cast<std::uint16_t>(h);
            buf[2 * h] = static_cast<std::uint8_t>(b & 0xFF);
            buf[2 * h + 1] = static_cast<std::uint8_t>(b >> 8);
            const float f = whirl::bf16::toF32(b);
            if (!qsa_test::bf16Matches(b, f)) {
                if (ok) std::printf("  bf16 mismatch at 0x%04X\n", h);
                ok = false;
            }
            bool nn = false, ii = false;
            qsa_test::decodeBf16(b, &nn, &ii);
            nan_n += nn;
            inf_n += ii;
            sub_n += ((b >> 7) & 0xFF) == 0 && (b & 0x7F) != 0;
        }
        check(ok && nan_n == 254 && inf_n == 2 && sub_n == 254, "bf16: every pattern == arithmetic decode (zeros, subnormals, inf, NaN payloads)");
        std::vector<float> row(65536);
        whirl::bf16::toF32Row(buf.data() + 1, row.data(), 1);  // unaligned source
        bool rok = true;
        whirl::bf16::toF32Row(buf.data(), row.data(), 65536);
        for (std::uint32_t h = 0; h < 65536; ++h) rok = rok && qsa_test::bf16Matches(static_cast<std::uint16_t>(h), row[h]);
        check(rok, "bf16: toF32Row == toF32 for every pattern");
    }

    // 2. WeightLoader: BF16 matrix and vector -> F32
    {
        using GT = gguf::GgmlType;
        WeightCase wc;
        wc.types["blk.1.attn_q.weight"] = static_cast<std::uint32_t>(GT::bf16);
        wc.types["blk.1.attn_q_norm.weight"] = static_cast<std::uint32_t>(GT::bf16);
        const std::unique_ptr<WeightRun> r = runWeights(wc);
        check(r->err.empty(), "bf16 load: a TinyModel with a BF16 matrix and a BF16 vector binds");
        if (r->err.empty()) {
            const gguf::File f = gguf::File::parse(r->img);
            const gguf::TensorInfo* tq = f.tensor("blk.1.attn_q.weight");
            const gguf::TensorInfo* tn = f.tensor("blk.1.attn_q_norm.weight");
            const q::Mat& m = r->w.layers[1].attn.q;
            const std::uint64_t ne = tq->ne[0] * tq->rows();
            bool ok = m.ty == GT::f32 && m.ncols == tq->ne[0] && m.nrows == tq->rows() && m.row_bytes == tq->ne[0] * 4;
            const float* got = reinterpret_cast<const float*>(m.ptr);
            const std::uint8_t* src = r->img.data() + f.absOffset(*tq);
            for (std::uint64_t i = 0; ok && i < ne; ++i)
                ok = qsa_test::bf16Matches(static_cast<std::uint16_t>(src[2 * i] | (src[2 * i + 1] << 8)), got[i]);
            check(ok, "bf16 load: matrix uploaded as F32, bit-exact, Mat f32 with 4-byte columns");
            const float* gn = reinterpret_cast<const float*>(r->w.layers[1].attn.q_norm);
            const std::uint8_t* sn = r->img.data() + f.absOffset(*tn);
            bool vok = true;
            for (std::uint64_t i = 0; i < tn->ne[0]; ++i) vok = vok && qsa_test::bf16Matches(static_cast<std::uint16_t>(sn[2 * i] | (sn[2 * i + 1] << 8)), gn[i]);
            check(vok, "bf16 load: vector uploaded as F32, bit-exact");
            const std::uint64_t file_b = tq->nbytes() + tn->nbytes();
            check(r->w.type_bytes[static_cast<std::size_t>(GT::bf16)] == 2 * file_b && r->w.bf16_src_bytes == file_b,
                  "bf16 load: type statistics count the F32 bytes under bf16 and the file bytes in bf16_src_bytes");
        }
        const std::unique_ptr<WeightRun> r0 = runWeights(WeightCase{});
        check(r0->err.empty() && r0->w.bf16_src_bytes == 0 && r0->w.type_bytes[static_cast<std::size_t>(GT::bf16)] == 0,
              "bf16 load: a file without BF16 counts none");
    }

    const Qwen4Tiny m4;
    const std::vector<std::uint8_t> img4 = m4.build();
    const q::Config c4 = q::Config::fromGguf(gguf::File::parse(img4));

    // 3. the dense limit, the refusal, the route
    {
        check(whirl::qsa::qsaPath(c4) && whirl::qsa::blockBudget(c4) == 2 && whirl::qsa::denseLimit(c4) == 11,
              "qsa: tiny qwen4exp (top_k 8, ratio 4): budget 2 blocks, dense limit 4*2+3 = 11");
        q::Config big = c4;
        big.q4.idx_top_k = 2048;
        big.q4.compress = 4;
        check(whirl::qsa::denseLimit(big) == 2051, "qsa: top_k 2048, ratio 4 (Qwen4-35B-A3B): dense limit 2051");
        check(whirl::qsa::contextRefusal(big, 2051).empty() && whirl::qsa::contextRefusal(big, 1).empty(), "qsa: 2051 tokens run");
        const std::string why = whirl::qsa::contextRefusal(big, 2052);
        check(why.find("2051") != std::string::npos && why.find("2052") != std::string::npos && why.find("sparse attention") != std::string::npos,
              "qsa: 2052 tokens refused with the limit and the request size in the message");
        for (bool moe : {false, true}) {
            const TinyModel t(moe);
            const std::vector<std::uint8_t> im = t.build();
            const q::Config cq = q::Config::fromGguf(gguf::File::parse(im));
            check(!whirl::qsa::qsaPath(cq) && whirl::qsa::denseLimit(cq) == 0 && whirl::qsa::contextRefusal(cq, 1u << 30).empty(),
                  moe ? "qsa: a qwen35moe config never takes the QSA path" : "qsa: a qwen35 config never takes the QSA path");
        }
    }

    // 4. the selection against the upstream rule
    {
        const std::uint32_t c = c4.q4.compress, budget = whirl::qsa::blockBudget(c4), lim = whirl::qsa::denseLimit(c4);
        hc_test::Lcg g{4242};
        bool same = true, dense = true;
        for (std::uint32_t r = 0; r < lim + 9; ++r) {
            const std::uint32_t nv = (r + 1) / c;
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<float> vis(nv);
                for (float& v : vis) v = std::max(0.0f, g.next());  // ReLU sums are >= 0; zeros make ties
                const std::vector<std::uint32_t> got = whirl::qsa::selectedCells(r, c, vis, budget);
                const std::vector<std::uint32_t> want = qsa_test::upstreamCells(r, c, budget, vis, nv + 3);
                if (got.size() != want.size()) same = false;
                // with ties the upstream top-k may pick another block of the same score: compare the scores kept
                double sg = 0, sw = 0;
                for (std::uint32_t x : got) sg += x % c == 0 && x / c < nv ? vis[x / c] : 0;
                for (std::uint32_t x : want) sw += x % c == 0 && x / c < nv ? vis[x / c] : 0;
                if (sg != sw) same = false;
                if (r + 1 <= lim) {
                    bool all = got.size() == r + 1;
                    for (std::uint32_t i = 0; all && i <= r; ++i) all = got[i] == i;
                    dense = dense && all && want.size() == r + 1;
                }
            }
        }
        check(same, "qsa: selectedCells keeps what the upstream rule keeps (block scores, tail) for ranks 0 .. limit + 8");
        check(dense, "qsa: up to the dense limit every cell is selected (QSA == dense causal attention)");
        const std::vector<float> vis((lim + 1) / c, 0.5f);
        const std::vector<std::uint32_t> above = whirl::qsa::selectedCells(lim, c, vis, budget);  // rank lim = token lim + 1
        check(above.size() < lim + 1 && above.size() == budget * c, "qsa: one token above the limit selects fewer cells than the context");
        const std::vector<float> tie = {0.25f, 0.25f, 0.25f};
        const std::vector<std::uint32_t> tb = whirl::qsa::selectBlocks(tie, 2);
        check(tb.size() == 2 && tb[0] == 0 && tb[1] == 1, "qsa: equal scores keep the lower blocks (deterministic)");
    }

    // 5. the indexer ops and the cache write against double loops
    {
        const std::uint32_t D = 8, H = 3, c = 4, n_rot = 4;
        const float eps = 1e-6f, base = 10000.0f;
        const whirl::qsa::Rope rope{n_rot, base};
        hc_test::Lcg g{99};
        const std::vector<float> kn = hc_test::fill(g, D, 0.5f, 1.0f), qn = hc_test::fill(g, D, 0.5f, 1.0f);
        const std::uint32_t rows = 10;
        std::vector<float> raws = hc_test::fill(g, static_cast<std::size_t>(rows) * D);
        whirl::qsa::CacheGeom geo{D, c, rows};
        std::vector<float> cache(geo.floats(), 0.0f);
        for (std::uint32_t p = 0; p < rows; ++p) whirl::qsa::writeRow(cache.data(), geo, p, raws.data() + static_cast<std::size_t>(p) * D, kn.data(), eps, rope);
        bool raw_ok = true, pool_ok = true, zero_ok = true;
        for (std::uint32_t p = 0; p < rows; ++p) {
            raw_ok = raw_ok && std::memcmp(cache.data() + p * 2 * D, raws.data() + p * D, D * 4) == 0;
            if ((p + 1) % c != 0) {
                for (std::uint32_t e = 0; e < D; ++e) zero_ok = zero_ok && cache[p * 2 * D + D + e] == 0.0f;
                continue;
            }
            const std::uint32_t first = p + 1 - c;
            std::vector<double> want(D, 0.0);
            for (std::uint32_t k = 0; k < c; ++k)
                for (std::uint32_t e = 0; e < D; ++e) want[e] += raws[(first + k) * D + e] / static_cast<double>(c);
            qsa_test::rmsD(want, kn, eps);
            qsa_test::ropeD(want, 0, n_rot, static_cast<int>(first), base);
            for (std::uint32_t e = 0; e < D; ++e) pool_ok = pool_ok && close(cache[p * 2 * D + D + e], want[e]);
        }
        check(raw_ok, "qsa cache: row p holds position p's raw key (bitwise, no norm, no RoPE)");
        check(pool_ok, "qsa cache: the pooled key (mean -> RMSNorm -> RoPE at the first cell) sits in the block's last row");
        check(zero_ok, "qsa cache: rows that end no block keep a zero pooled half");
        // a rewritten position (rejected draft) and the block's completion recompute the pooled key
        std::vector<float> nr = hc_test::fill(g, D);
        whirl::qsa::writeRow(cache.data(), geo, 5, nr.data(), kn.data(), eps, rope);
        for (std::uint32_t p = 6; p < 8; ++p) whirl::qsa::writeRow(cache.data(), geo, p, raws.data() + p * D, kn.data(), eps, rope);
        std::vector<float> pk(D);
        std::vector<float> blk(static_cast<std::size_t>(c) * D);
        for (std::uint32_t k = 0; k < c; ++k) std::copy_n(k == 1 ? nr.data() : raws.data() + (4 + k) * D, D, blk.data() + k * D);
        whirl::qsa::poolKey(blk.data(), D, c, D, kn.data(), eps, 4, rope, pk.data());
        check(std::memcmp(pk.data(), cache.data() + 7 * 2 * D + D, D * 4) == 0, "qsa cache: a rewritten position's block is re-pooled at its completion");
        // query + score
        std::vector<float> qv = hc_test::fill(g, static_cast<std::size_t>(H) * D);
        std::vector<double> qd(qv.begin(), qv.end());
        whirl::qsa::indexerQ(qv.data(), H, D, qn.data(), eps, 9, rope);
        bool q_ok = true;
        for (std::uint32_t h = 0; h < H; ++h) {
            std::vector<double> part(qd.begin() + h * D, qd.begin() + (h + 1) * D);
            qsa_test::rmsD(part, qn, eps);
            qsa_test::ropeD(part, 0, n_rot, 9, base);
            for (std::uint32_t e = 0; e < D; ++e) q_ok = q_ok && close(qv[h * D + e], part[e]);
        }
        check(q_ok, "qsa: indexer query = per-head RMSNorm then RoPE at its own position");
        const float* kp = cache.data() + 3 * 2 * D + D;
        double want = 0;
        for (std::uint32_t h = 0; h < H; ++h) {
            double d = 0;
            for (std::uint32_t e = 0; e < D; ++e) d += static_cast<double>(qv[h * D + e]) * kp[e];
            want += std::max(d, 0.0) / std::sqrt(static_cast<double>(D));
        }
        check(close(whirl::qsa::score(qv.data(), H, D, kp), want), "qsa: score = sum over heads of ReLU(q_h . k) / sqrt(D)");
        std::vector<float> neg(static_cast<std::size_t>(H) * D);
        for (std::size_t i = 0; i < neg.size(); ++i) neg[i] = -std::fabs(kp[i % D]) * (kp[i % D] >= 0 ? 1.0f : -1.0f);
        check(whirl::qsa::score(neg.data(), H, D, kp) == 0.0f, "qsa: negative head dots are rectified to 0");
    }

    // 6. bufferBytes: hyper-connection + indexer buffers for qwen4exp only
    {
        q::Config plain = c4;
        plain.q4.hc = false;
        plain.q4.qsa = false;
        const std::uint32_t B = 64;
        const std::uint64_t W = c4.q4.hcWidth(c4.n_embd);
        const std::uint64_t want = B * (W * 4 * 2 + std::max<std::uint64_t>(W, c4.q4.hc_count) * 4 + (c4.q4.hc_rank + c4.q4.hc_count) * 4ull * 2 /* lo, then loa + inj */ + c4.n_embd * 4ull) +
                                   B * static_cast<std::uint64_t>(c4.q4.idx_dim) * 4 +
                                   static_cast<std::uint64_t>(q::max_small_batch) * (W - c4.n_embd) * 4 + (B / c4.q4.hc_count) * W * 4 + W * 4 /* v0252-qwen4-mtp: mtp_h hc rows, hcb.mres, hcb.mchain */;
        const std::uint64_t got = q::bufferBytes(c4, B, 1024, 1024) - q::bufferBytes(plain, B, 1024, 1024);
        check(got == want, "qsa: bufferBytes adds the hyper-connection buffers, the MTP hc rows and the indexer key rows of a qwen4exp config");
        const TinyModel t(true);
        const std::vector<std::uint8_t> im = t.build();
        const q::Config cq = q::Config::fromGguf(gguf::File::parse(im));
        q::Config cq2 = cq;
        cq2.q4 = q::Qwen4Config{};
        check(q::bufferBytes(cq, B, 1024, 1024) == q::bufferBytes(cq2, B, 1024, 1024), "qsa: bufferBytes of a qwen35moe config unchanged");
    }

    // 7. optional: the real file
    char* envp = nullptr;
    std::size_t envl = 0;
    if (_dupenv_s(&envp, &envl, "WHIRL_TEST_QWEN4_GGUF") == 0 && envp != nullptr) {
        const std::string path(envp);
        std::free(envp);
        std::string err;
        try {
            const gguf::File f = gguf::File::open(path);
            const q::Config c = q::Config::fromGguf(f);
            const gguf::TensorInfo* tk = f.tensor("blk.3.indexer.k_proj.weight");
            if (!tk || tk->type != gguf::GgmlType::bf16) throw std::runtime_error("blk.3.indexer.k_proj.weight missing or not BF16");
            std::vector<std::uint8_t> raw(tk->nbytes());
            std::ifstream in(std::filesystem::path(widen(path)), std::ios::binary);
            in.seekg(static_cast<std::streamoff>(f.absOffset(*tk)));
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            std::vector<float> w(raw.size() / 2);
            whirl::bf16::toF32Row(raw.data(), w.data(), w.size());
            bool ok = true;
            for (std::size_t i = 0; i < w.size(); ++i) ok = ok && qsa_test::bf16Matches(static_cast<std::uint16_t>(raw[2 * i] | (raw[2 * i + 1] << 8)), w[i]);
            std::printf("  qsa real file %s: dense limit %u (top_k %u, ratio %u, %u heads x %u), k_proj %llu values, w[0] %.6g\n", path.c_str(),
                        whirl::qsa::denseLimit(c), c.q4.idx_top_k, c.q4.compress, c.q4.idx_heads, c.q4.idx_dim,
                        static_cast<unsigned long long>(w.size()), w.empty() ? 0.0f : w[0]);
            if (whirl::qsa::denseLimit(c) != 2051) err = "dense limit of the real file is not 2051";
            if (!ok) err = "BF16 k_proj conversion differs from the arithmetic decode";
        } catch (const std::exception& ex) {
            err = ex.what();
        }
        if (!err.empty()) std::printf("  qsa real file: %s\n", err.c_str());
        check(err.empty(), "qsa: real Qwen4 file: dense limit 2051 and BF16 indexer k_proj converted bit-exact");

        // 8. optional (WHIRL_TEST_QWEN4_REF = a llama.cpp dump folder with index.tsv, e.g. scratch\qwen4_ref\dump_plain, of the
        // same file): layer 3's indexer scores from its dumped input hc_mixed-3 through whirl/qsa.h against indexer_score-3.
        // Prints the measured differences (no threshold); checks only that the comparison ran and that the visibility pattern
        // (finite = visible block, (t + 1) / c of them) is the same.
        char* refp = nullptr;
        std::size_t refl = 0;
        if (_dupenv_s(&refp, &refl, "WHIRL_TEST_QWEN4_REF") == 0 && refp != nullptr) {
            const std::string dir(refp);
            std::free(refp);
            std::string rerr;
            try {
                const gguf::File f = gguf::File::open(path);
                const q::Config c = q::Config::fromGguf(f);
                std::ifstream in(std::filesystem::path(widen(path)), std::ios::binary);
                auto readT = [&](const char* name) {
                    const gguf::TensorInfo* t = f.tensor(name);
                    if (!t) throw std::runtime_error(std::string(name) + " missing");
                    std::vector<std::uint8_t> raw(t->nbytes());
                    in.seekg(static_cast<std::streamoff>(f.absOffset(*t)));
                    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
                    std::vector<float> v;
                    if (t->type == gguf::GgmlType::bf16) {
                        v.resize(raw.size() / 2);
                        whirl::bf16::toF32Row(raw.data(), v.data(), v.size());
                    } else if (t->type == gguf::GgmlType::f32) {
                        v.resize(raw.size() / 4);
                        std::memcpy(v.data(), raw.data(), raw.size());
                    } else {
                        throw std::runtime_error(std::string(name) + ": unexpected type");
                    }
                    return v;
                };
                // index.tsv: name occ op type ne0 ne1 ne2 ne3 file bytes
                std::map<std::string, std::pair<std::string, std::array<std::uint64_t, 2>>> idx;
                {
                    std::ifstream ix(std::filesystem::path(widen(dir)) / "index.tsv");
                    std::string line;
                    std::getline(ix, line);
                    while (std::getline(ix, line)) {
                        std::istringstream ss(line);
                        std::string name, occ, op, ty, file;
                        std::uint64_t ne0 = 0, ne1 = 0, ne2 = 0, ne3 = 0;
                        ss >> name >> occ >> op >> ty >> ne0 >> ne1 >> ne2 >> ne3 >> file;
                        if (occ == "0") idx[name] = {file, {ne0, ne1}};
                    }
                }
                auto readDump = [&](const char* name, std::array<std::uint64_t, 2>* ne) {
                    const auto it = idx.find(name);
                    if (it == idx.end()) throw std::runtime_error(std::string(name) + " not in index.tsv");
                    *ne = it->second.second;
                    std::vector<float> v(static_cast<std::size_t>(ne->at(0) * ne->at(1)));
                    std::ifstream b(std::filesystem::path(widen(dir)) / it->second.first, std::ios::binary);
                    b.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
                    return v;
                };
                std::array<std::uint64_t, 2> nx{}, ns{};
                const std::vector<float> x = readDump("hc_mixed-3", &nx);
                const std::vector<float> sref = readDump("indexer_score-3", &ns);
                const std::uint32_t E = c.n_embd, D = c.q4.idx_dim, H = c.q4.idx_heads, cr = c.q4.compress;
                const std::uint32_t T = static_cast<std::uint32_t>(nx[1]), NP = static_cast<std::uint32_t>(ns[0]);
                if (nx[0] != E || ns[1] != T) throw std::runtime_error("dump shapes do not match the config");
                const std::vector<float> wq = readT("blk.3.indexer.q_proj.weight"), wk = readT("blk.3.indexer.k_proj.weight");
                const std::vector<float> gq = readT("blk.3.indexer.q_norm.weight"), gk = readT("blk.3.indexer.k_norm.weight");
                const whirl::qsa::Rope rope{c.n_rot, c.rope_base};
                // f16 rounding (round to nearest even) of the raw keys, as upstream's indexer cache (type_k f16) stores them
                auto roundF16 = [](float v) {
                    if (!std::isfinite(v)) return v;
                    const float a = std::fabs(v);
                    float qv;
                    if (a < 6.103515625e-05f) {
                        qv = std::nearbyint(a * 16777216.0f) / 16777216.0f;
                    } else {
                        int e = 0;
                        std::frexp(a, &e);
                        const float quantum = std::ldexp(1.0f, e - 11);
                        qv = std::nearbyint(a / quantum) * quantum;
                        if (qv > 65504.0f) qv = INFINITY;
                    }
                    return std::copysign(qv, v);
                };
                double worst32 = 0, worst16 = 0, worst_rel32 = 0, worst_rel16 = 0;
                bool pattern = true;
                for (int variant = 0; variant < 2; ++variant) {
                    const whirl::qsa::CacheGeom g{D, cr, T};
                    std::vector<float> cache(g.floats(), 0.0f), raw(D);
                    for (std::uint32_t t = 0; t < T; ++t) {
                        whirl::hc::dot(wk.data(), x.data() + static_cast<std::size_t>(t) * E, E, D, raw.data());
                        if (variant == 1)
                            for (float& v : raw) v = roundF16(v);
                        whirl::qsa::writeRow(cache.data(), g, t, raw.data(), gk.data(), c.eps, rope);
                    }
                    std::vector<float> qv(static_cast<std::size_t>(H) * D);
                    for (std::uint32_t t = 0; t < T; ++t) {
                        whirl::hc::dot(wq.data(), x.data() + static_cast<std::size_t>(t) * E, E, H * D, qv.data());
                        whirl::qsa::indexerQ(qv.data(), H, D, gq.data(), c.eps, static_cast<std::int32_t>(t), rope);
                        const std::uint32_t nv = (t + 1) / cr;
                        for (std::uint32_t b = 0; b < NP; ++b) {
                            const float r = sref[static_cast<std::size_t>(t) * NP + b];
                            if (b >= nv) {
                                pattern = pattern && std::isinf(r) && r < 0;
                                continue;
                            }
                            pattern = pattern && std::isfinite(r);
                            const float* kp = cache.data() + static_cast<std::size_t>(b * cr + cr - 1) * g.rowFloats() + D;
                            const double d = std::fabs(static_cast<double>(whirl::qsa::score(qv.data(), H, D, kp)) - r);
                            const double rel = d / std::max(1e-30, std::fabs(static_cast<double>(r)));
                            (variant == 0 ? worst32 : worst16) = std::max(variant == 0 ? worst32 : worst16, d);
                            (variant == 0 ? worst_rel32 : worst_rel16) = std::max(variant == 0 ? worst_rel32 : worst_rel16, rel);
                        }
                    }
                }
                std::printf("  qsa vs llama.cpp indexer_score-3 (%u tokens, %u pools): max |diff| f32 raw keys %.3g (rel %.3g), f16-rounded raw keys %.3g (rel %.3g); visibility pattern %s\n",
                            T, NP, worst32, worst_rel32, worst16, worst_rel16, pattern ? "same" : "DIFFERENT");
                if (!pattern) rerr = "visibility pattern differs from the dump";
            } catch (const std::exception& ex) {
                rerr = ex.what();
            }
            if (!rerr.empty()) std::printf("  qsa reference dump: %s\n", rerr.c_str());
            check(rerr.empty(), "qsa: layer-3 indexer scores computed from the llama.cpp dump input (differences printed)");
        }
    }
}
