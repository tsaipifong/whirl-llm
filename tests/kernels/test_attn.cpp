// whirl-kernel-test: paged KV cache and attention.
//   * kv_store / kv_store_q8 / kv_store_q8v / kv_store_q4 exact (CPU emulation of the f16
//     store and of the q8 / q4 quantizers), single-sequence and batched (kvbase);
//   * attn_decode, attn_split + attn_combine, attn_wsplit1 / attn_wsplit2 + attn_combine,
//     attn_prefill_wmma vs a double-precision CPU softmax attention over the
//     cache contents (tolerance; f16 WMMA paths looser); attn_prefill_wmma also over a
//     long (9000-position) random cache, KV heads 4 / 3 / 6;
//   * bitwise invariances: attn_wsplit1 / attn_wsplit2 grouped == per-query (the
//     prototype's checkAttnGroups), attn_kx and attn_kg (f16, q8, q8v), kv_dq_rows + f16 attn_kg (q8) ==
//     attn_prefill_wmma, head-range
//     split launches == one launch, attn_combine_q8 == attn_combine (+ its
//     int8 copy == quantize_q8), attn_prep == rmsnorm + rope_neox + kv_store.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <numeric>

#include <cstddef>
#include <cstdint>
#include <cstring>  // v0252-attnsx: std::memcmp of the diagnosis rows
#include <span>

#include "cpu_ref.h"
#include "kt_rope_bound.h"
#include "whirl/ops/attention.h"  // ops::dq4Splits: the host's attn_dq4 split count (v0252-n2 dynamic-split rows)

namespace kt {

namespace {

constexpr int kHeads = 24, kKv = 4, kHd = 256, kRot = 64, kGrp = kHeads / kKv;
constexpr int kQStride = 2 * kHd;  // q then gate
constexpr int kRow = kKv * kHd;
constexpr int kPages = 8, kMaxCtx = 4096;
const float kScale = 1.0f / 16.0f;  // 1 / sqrt(256)

enum class Fmt { f16, q8, q8v, q4 };
const char* fmtSuffix(Fmt f) { return f == Fmt::f16 ? "" : f == Fmt::q8 ? "_q8" : f == Fmt::q8v ? "_q8v" : "_q4"; }
const char* fmtName(Fmt f) { return f == Fmt::f16 ? "f16" : f == Fmt::q8 ? "q8" : f == Fmt::q8v ? "q8v" : "q4"; }
bool kQ8(Fmt f) { return f == Fmt::q8 || f == Fmt::q4; }  // K quantized (int8 or int4)
bool vQ8(Fmt f) { return f != Fmt::f16; }                  // V quantized
bool fmtOk(const Ctx& c, Fmt f) { return f == Fmt::q8v ? c.k.caps.kv_q8v : f == Fmt::q4 ? c.k.caps.kv_q4 : true; }
// bytes of n elements: f16 2, int8 1, int4 1/2
std::size_t kvBytes(Fmt f, bool v, std::size_t n) { return f == Fmt::q4 ? n / 2 : (v ? vQ8(f) : kQ8(f)) ? n : 2 * n; }

// q4 store of one 32-value group as the kernels do it (int values -8..7 in q).
void q4Group(const float* x, std::int8_t* q, std::uint16_t& s) {
    float mx = -INFINITY, mn = INFINITY;
    for (int i = 0; i < 32; ++i) {
        mx = std::max(mx, x[i]);
        mn = std::min(mn, x[i]);
    }
    const float m = mx >= -mn ? mx : mn;
    s = d2h(static_cast<double>(m) * static_cast<double>(-1.f / 8.f));
    const float sf = h2f(s);
    for (int i = 0; i < 32; ++i) {
        const int qv = sf != 0.f ? static_cast<int>(std::nearbyint(x[i] / sf)) : 0;
        q[i] = static_cast<std::int8_t>(std::max(-8, std::min(7, qv)));
    }
}
// int4 bytes (low nibble first, value + 8) <-> int values
std::vector<std::int8_t> unpack4(const std::vector<std::uint8_t>& b) {
    std::vector<std::int8_t> o(b.size() * 2);
    for (std::size_t i = 0; i < b.size(); ++i) {
        o[2 * i] = static_cast<std::int8_t>((b[i] & 15) - 8);
        o[2 * i + 1] = static_cast<std::int8_t>((b[i] >> 4) - 8);
    }
    return o;
}
std::vector<std::uint8_t> pack4(const std::vector<std::int8_t>& q) {
    std::vector<std::uint8_t> o(q.size() / 2);
    for (std::size_t i = 0; i < o.size(); ++i) o[i] = static_cast<std::uint8_t>((q[2 * i] + 8) | ((q[2 * i + 1] + 8) << 4));
    return o;
}

struct Pool {
    Fmt fmt;
    Buf k, v, ks, vs, ptab;
    std::vector<int> ptab_h;
    Pool(Ctx& c, Fmt f) : fmt(f) {
        const std::size_t rows = static_cast<std::size_t>(kPages) * wk::kKvPage;
        k = Buf(kvBytes(f, false, rows * kRow));
        v = Buf(kvBytes(f, true, rows * kRow));
        ks = Buf(rows * kRow / 32 * 2);
        vs = Buf(rows * kRow / 32 * 2);
        ptab_h.resize(kPages);
        std::iota(ptab_h.begin(), ptab_h.end(), 0);
        std::shuffle(ptab_h.begin(), ptab_h.end(), c.rng);
        ptab = Buf(ptab_h);
        k.zero();
        v.zero();
        ks.zero();
        vs.zero();
    }
    wk::KvArgs args(DevPtr kvbase = 0, int tab0 = 0) const {
        wk::KvArgs a;
        a.k = k.p();
        a.v = v.p();
        a.ks = (kQ8(fmt) ? ks.p() : 0);
        a.vs = (vQ8(fmt) ? vs.p() : 0);
        a.ptab = ptab.p();
        a.kvbase = kvbase;
        a.tab0 = tab0;
        return a;
    }
    int prow(int p) const { return ptab_h[static_cast<std::size_t>(p / wk::kKvPage)] * wk::kKvPage + p % wk::kKvPage; }
};

// q8 store of one 32-value group as the kernels do it.
void q8Group(const float* x, std::int8_t* q, std::uint16_t& s) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    // (_Float16)(amax * (1.f / 127.f)) compiles to v_fma_mixlo_f16: the exact product rounded once to f16
    s = d2h(static_cast<double>(amax) * static_cast<double>(1.f / 127.f));
    const float sf = h2f(s);
    for (int i = 0; i < 32; ++i) {
        int qv = sf > 0.f ? static_cast<int>(std::nearbyint(x[i] / sf)) : 0;
        q[i] = static_cast<std::int8_t>(std::max(-127, std::min(127, qv)));
    }
}

// Host image of the cache after storing rows of k / v at pool rows.
struct HostKv {
    std::vector<std::uint16_t> k16, v16, ks, vs;
    std::vector<std::int8_t> k8, v8;
};

HostKv download(const Pool& p) {
    const std::size_t rows = static_cast<std::size_t>(kPages) * wk::kKvPage, n = rows * kRow;
    HostKv h;
    if (p.fmt == Fmt::q4) {
        h.k8 = unpack4(p.k.down<std::uint8_t>(n / 2));
        h.ks = p.ks.down<std::uint16_t>(n / 32);
        h.v8 = unpack4(p.v.down<std::uint8_t>(n / 2));
        h.vs = p.vs.down<std::uint16_t>(n / 32);
        return h;
    }
    if (kQ8(p.fmt)) {
        h.k8 = p.k.down<std::int8_t>(n);
        h.ks = p.ks.down<std::uint16_t>(n / 32);
    } else {
        h.k16 = p.k.down<std::uint16_t>(n);
    }
    if (vQ8(p.fmt)) {
        h.v8 = p.v.down<std::int8_t>(n);
        h.vs = p.vs.down<std::uint16_t>(n / 32);
    } else {
        h.v16 = p.v.down<std::uint16_t>(n);
    }
    return h;
}

// Value the kernels read for element e (f16, or f16(q * s)).
double kvVal(const std::vector<std::uint16_t>& f16, const std::vector<std::int8_t>& q8, const std::vector<std::uint16_t>& sc,
             std::size_t e) {
    if (!f16.empty()) return h2f(f16[e]);
    return h2f(d2h(static_cast<double>(q8[e]) * h2f(sc[e >> 5])));
}

// CPU softmax attention of query rows (positions qpos[t]) against keys 0..qpos[t].
// win_lo > 0: MTP draft window, keys [256, win_lo) are not attended (sink 256 + window from win_lo)
void attnRef(const HostKv& h, const Pool& p, const std::vector<float>& q, const std::vector<int>& qpos,
             const std::vector<int>& rows, std::vector<double>& out, std::vector<double>& scale, int win_lo = 0) {
    const int n = static_cast<int>(rows.size());
    out.assign(static_cast<std::size_t>(n) * kHeads * kHd, 0.0);
    scale.assign(out.size(), 0.0);
    for (int ri = 0; ri < n; ++ri) {
        const int t = rows[static_cast<std::size_t>(ri)];
        const int np = qpos[static_cast<std::size_t>(t)] + 1;
        for (int hh = 0; hh < kHeads; ++hh) {
            const int kvh = hh / kGrp;
            const float* qv = q.data() + (static_cast<std::size_t>(t) * kHeads + hh) * kQStride;
            std::vector<double> s(static_cast<std::size_t>(np));
            double m = -INFINITY;
            for (int pp = 0; pp < np; ++pp) {
                const std::size_t base = (static_cast<std::size_t>(p.prow(pp)) * kKv + kvh) * kHd;
                double d = 0;
                for (int i = 0; i < kHd; ++i) d += static_cast<double>(qv[i]) * kvVal(h.k16, h.k8, h.ks, base + i);
                s[static_cast<std::size_t>(pp)] = pp >= 256 && pp < win_lo ? -INFINITY : d * kScale;
                m = std::max(m, s[static_cast<std::size_t>(pp)]);
            }
            double l = 0;
            for (auto& x : s) {
                x = std::exp(x - m);
                l += x;
            }
            for (int dd = 0; dd < kHd; ++dd) {
                double o = 0, a = 0;
                for (int pp = 0; pp < np; ++pp) {
                    const double vv =
                        kvVal(h.v16, h.v8, h.vs, (static_cast<std::size_t>(p.prow(pp)) * kKv + kvh) * kHd + dd);
                    o += s[static_cast<std::size_t>(pp)] * vv;
                    a += s[static_cast<std::size_t>(pp)] * std::fabs(vv);
                }
                const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(qv[kHd + dd])));
                const std::size_t oi = (static_cast<std::size_t>(ri) * kHeads + hh) * kHd + dd;
                out[oi] = o / l * g;
                scale[oi] = a / l * g;
            }
        }
    }
}

std::vector<float> pickRows(const std::vector<float>& all, const std::vector<int>& rows) {
    std::vector<float> o;
    for (int t : rows)
        o.insert(o.end(), all.begin() + static_cast<std::ptrdiff_t>(t) * kHeads * kHd,
                 all.begin() + static_cast<std::ptrdiff_t>(t + 1) * kHeads * kHd);
    return o;
}

int nSplit() { return std::min(wk::kFdMaxSplits, (kMaxCtx + wk::kFdChunk - 1) / wk::kFdChunk); }

// FIX-K97 (FR-K97 P2-4): attn_dq4 at production split counts and long contexts. The q4 pool holds 16
// physical pages (random q4 K / V, a per-page scale multiplier so the running max keeps moving) and the
// page table maps up to 1025 logical pages onto them, so contexts up to 256k cost 4096 pool rows; the CPU
// reference scores each physical row once per head and walks the logical keys (same math as attnRef).
//   * grid.y 2 / 4 at 1100 keys (dq_per 576 / 320: 2-3 tiles per wave), 64 at 100k, 256 at 33k / 128k /
//     256k (dq_per caps at 128 active splits: 2048 keys = 8 tiles per wave at 256k) vs CPU;
//   * the 128-split cap: grid.y 256 == grid.y 128 for splits 0..127 (ml / acc bits), splits 128..255
//     write (-inf, 0), and the combined outputs are bitwise equal;
//   * random MTP draft windows (sink 256 + last W keys, W random) vs CPU over the same key set.
void dq4Long(Ctx& c) {
    const hip::Function fd = c.fnOpt("attn_dq4");
    if (!fd || !c.k.caps.kv_q4) {
        c.rep.skip("attndq4", "attn_dq4 long context", "kernel not in this code object");
        return;
    }
    constexpr int kPhys = 16, kLogMax = 262144 / wk::kKvPage + 1;
    const std::size_t rows = static_cast<std::size_t>(kPhys) * wk::kKvPage, n = rows * kRow;
    std::vector<std::int8_t> k8(n), v8(n);
    std::vector<std::uint16_t> ks(n / 32), vs(n / 32);
    {
        std::uniform_int_distribution<int> q4(-8, 7);
        std::uniform_real_distribution<float> sc(0.12f, 0.25f), mul(0.6f, 1.4f);
        for (auto& x : k8) x = static_cast<std::int8_t>(q4(c.rng));
        for (auto& x : v8) x = static_cast<std::int8_t>(q4(c.rng));
        for (int pg = 0; pg < kPhys; ++pg) {
            const float m = mul(c.rng);
            const std::size_t g0 = static_cast<std::size_t>(pg) * wk::kKvPage * kRow / 32, g1 = g0 + static_cast<std::size_t>(wk::kKvPage) * kRow / 32;
            for (std::size_t g = g0; g < g1; ++g) {
                ks[g] = f2h((c.rng() & 1 ? 1.f : -1.f) * sc(c.rng) * m);
                vs[g] = f2h((c.rng() & 1 ? 1.f : -1.f) * sc(c.rng));
            }
        }
    }
    std::vector<int> ptab(kLogMax);
    for (auto& x : ptab) x = static_cast<int>(c.rng() % kPhys);
    Buf dk(pack4(k8)), dv(pack4(v8)), dks(ks), dvs(vs), dpt(ptab);
    wk::KvArgs kv;
    kv.k = dk.p();
    kv.v = dv.p();
    kv.ks = dks.p();
    kv.vs = dvs.p();
    kv.ptab = dpt.p();
    kv.tab0 = 0;
    auto val = [](const std::vector<std::int8_t>& qq, const std::vector<std::uint16_t>& s, std::size_t e) {
        return static_cast<double>(h2f(d2h(static_cast<double>(qq[e]) * h2f(s[e >> 5]))));
    };
    // K / V values once (f16 of q * s, as the kernel reads them)
    std::vector<double> kf(n), vf(n);
    for (std::size_t e = 0; e < n; ++e) {
        kf[e] = val(k8, ks, e);
        vf[e] = val(v8, vs, e);
    }
    const int nq = 2;
    const std::vector<float> q = c.randn(static_cast<std::size_t>(nq) * kHeads * kQStride);
    Buf dq(q);
    // CPU: query t at position pos[t], keys [0, pos], keys [256, win_lo) skipped
    auto ref = [&](const std::vector<int>& pos, int win_lo, std::vector<double>& out, std::vector<double>& scale) {
        out.assign(static_cast<std::size_t>(nq) * kHeads * kHd, 0.0);
        scale.assign(out.size(), 0.0);
        std::vector<double> sp(rows), wsum(rows);
        auto prow = [&](int p) { return static_cast<std::size_t>(ptab[static_cast<std::size_t>(p / wk::kKvPage)]) * wk::kKvPage + p % wk::kKvPage; };
        for (int t = 0; t < nq; ++t) {
            const int np = pos[static_cast<std::size_t>(t)] + 1;
            for (int hh = 0; hh < kHeads; ++hh) {
                const int kvh = hh / kGrp;
                const float* qv = q.data() + (static_cast<std::size_t>(t) * kHeads + hh) * kQStride;
                for (std::size_t r = 0; r < rows; ++r) {
                    const std::size_t base = (r * kKv + kvh) * kHd;
                    double d = 0;
                    for (int i = 0; i < kHd; ++i) d += static_cast<double>(qv[i]) * kf[base + i];
                    sp[r] = d * kScale;
                }
                double m = -INFINITY;
                for (int p = 0; p < np; ++p)
                    if (!(p >= 256 && p < win_lo)) m = std::max(m, sp[prow(p)]);
                std::fill(wsum.begin(), wsum.end(), 0.0);
                double l = 0;
                for (int p = 0; p < np; ++p) {
                    if (p >= 256 && p < win_lo) continue;
                    const double e = std::exp(sp[prow(p)] - m);
                    wsum[prow(p)] += e;
                    l += e;
                }
                for (int dd = 0; dd < kHd; ++dd) {
                    double o = 0, a = 0;
                    for (std::size_t r = 0; r < rows; ++r) {
                        if (wsum[r] == 0) continue;
                        const double vv = vf[(r * kKv + kvh) * kHd + dd];
                        o += wsum[r] * vv;
                        a += wsum[r] * std::fabs(vv);
                    }
                    const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(qv[kHd + dd])));
                    const std::size_t oi = (static_cast<std::size_t>(t) * kHeads + hh) * kHd + dd;
                    out[oi] = o / l * g;
                    scale[oi] = a / l * g;
                }
            }
        }
    };
    struct Out {
        std::vector<float> ml, acc, o;
    };
    // WHIRL_KT_AD8S_HSACO (feat026-attndec8s): the candidate object's attn_dq4 must give this build's bits
    // (ml, acc of every split and the combined output) in every case below
    std::vector<char> cand_img;
    hip::Module cand_mod;
    hip::Function fcand{};
    if (const char* e = std::getenv("WHIRL_KT_AD8S_HSACO")) {
        if (std::FILE* fp = std::fopen(e, "rb")) {
            std::fseek(fp, 0, SEEK_END);
            cand_img.resize(static_cast<std::size_t>(std::ftell(fp)));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(cand_img.data(), 1, cand_img.size(), fp) != cand_img.size()) cand_img.clear();
            std::fclose(fp);
        }
        if (!cand_img.empty()) {
            cand_mod = hip::Module::loadData(cand_img.data(), c.mod.arch());
            fcand = cand_mod.getFunctionOpt("attn_dq4");
            std::printf("   candidate attn_dq4 from %s%s\n", e, fcand ? "" : " (not in it)");
        }
    }
    auto run = [&](const std::vector<int>& pos, int ns, int win, hip::Function fk = hip::Function{}) {
        Buf dp(pos), ml(static_cast<std::size_t>(nq) * ns * kHeads * 2 * 4), acc(static_cast<std::size_t>(nq) * ns * kHeads * kHd * 4),
            out(static_cast<std::size_t>(nq) * kHeads * kHd * 4);
        ml.fill(0x7f);  // garbage: every split must write its ml
        acc.zero();
        wk::AwGroups g{};
        for (int r = 0; r < nq; ++r) {
            g.first[r] = r;
            g.count[r] = 1;
        }
        wk::KvArgs a = kv;
        a.win = win;
        hip::launch(fk ? fk : fd, {kKv, static_cast<unsigned>(ns), static_cast<unsigned>(nq)}, {256, 1, 1}, 0, c.s, dq.p(), a, ml.p(), acc.p(), kHeads,
                    kKv, kQStride, dp.p(), kScale, DevPtr{0}, g);
        hip::launch(c.k.attn_combine, {kHeads, static_cast<unsigned>(nq), 1}, {256, 1, 1}, 0, c.s, ml.p(), acc.p(), dq.p(), out.p(), kHeads, kHd,
                    kQStride, ns);
        c.sync();
        Out o;
        o.ml = ml.down<float>(static_cast<std::size_t>(nq) * ns * kHeads * 2);
        o.acc = acc.down<float>(static_cast<std::size_t>(nq) * ns * kHeads * kHd);
        o.o = out.down<float>(static_cast<std::size_t>(nq) * kHeads * kHd);
        return o;
    };
    auto winArg = [](int w, int min_ctx) { return ((w + 63) / 64) | ((min_ctx / 1024) << 16); };
    struct Case {
        int ctx, ns;
    };
    std::vector<Case> cases = {{1100, 2}, {1100, 4}, {33000, 256}, {100000, 64}, {131072 + 77, 256}, {262144, 256}};
    if (c.quick) cases = {{1100, 2}, {33000, 256}, {262144, 256}};
    for (const Case& cs : cases) {
        const std::vector<int> pos = {cs.ctx - 1, cs.ctx - 2};  // two verify rows (one query per group)
        const std::string tag = " (ctx " + std::to_string(cs.ctx) + ", grid.y " + std::to_string(cs.ns) + ") [kv q4 long]";
        const Out o = run(pos, cs.ns, 0);
        if (fcand) {
            const Out oc = run(pos, cs.ns, 0, fcand);
            c.rep.add(cmpExact("cand attn_dq4 ml == attn_dq4" + tag, oc.ml, o.ml, Kind::exact));
            c.rep.add(cmpExact("cand attn_dq4 acc == attn_dq4" + tag, oc.acc, o.acc, Kind::exact));
            c.rep.add(cmpExact("cand attn_dq4 + combine == attn_dq4 + combine" + tag, oc.o, o.o, Kind::exact));
        }
        std::vector<double> ro, rs;
        ref(pos, 0, ro, rs);
        c.rep.add(cmpTol("attn_dq4 + combine vs CPU" + tag, o.o, ro, rs, 1e-2, 1e-4));
        if (cs.ns == 256) {
            // the cap: splits >= 128 empty, splits < 128 as with grid.y 128, outputs bitwise equal
            const Out h = run(pos, 128, 0);
            std::size_t bad_ml = 0, bad_acc = 0, bad_empty = 0, nml = 0, nempty = 0;
            for (int t = 0; t < nq; ++t)
                for (int sp = 0; sp < 256; ++sp)
                    for (int hh = 0; hh < kHeads; ++hh) {
                        const std::size_t i256 = (static_cast<std::size_t>(t) * 256 + sp) * kHeads + hh;
                        if (sp >= 128) {
                            bad_empty += !(o.ml[i256 * 2] == -INFINITY && o.ml[i256 * 2 + 1] == 0.f);
                            ++nempty;
                            continue;
                        }
                        const std::size_t i128 = (static_cast<std::size_t>(t) * 128 + sp) * kHeads + hh;
                        bad_ml += std::memcmp(&o.ml[i256 * 2], &h.ml[i128 * 2], 8) != 0;
                        bad_acc += std::memcmp(&o.acc[i256 * kHd], &h.acc[i128 * kHd], kHd * 4) != 0;
                        ++nml;
                    }
            Result r1;
            r1.name = "attn_dq4 grid.y 256: splits 128..255 write (-inf, 0)" + tag;
            r1.n = nempty;
            r1.mismatches = bad_empty;
            r1.pass = bad_empty == 0;
            c.rep.add(r1);
            Result r2;
            r2.name = "attn_dq4 grid.y 256 == grid.y 128 for splits 0..127 (ml, acc bits)" + tag;
            r2.kind = Kind::invariant;
            r2.n = 2 * nml;
            r2.mismatches = bad_ml + bad_acc;
            r2.pass = r2.mismatches == 0;
            c.rep.add(r2);
            c.rep.add(cmpExact("attn_dq4 grid.y 256 combined == grid.y 128 combined" + tag, o.o, h.o, Kind::invariant));
        }
        // random MTP draft windows, CPU over the same key set (attnRef's win_lo)
        if (cs.ns > 1) {
            std::uniform_int_distribution<int> uw(1, std::max(1, cs.ctx - 300));
            int done = 0;
            for (int it = 0; it < 8 && done < (c.quick ? 1 : 2); ++it) {
                const int w = uw(c.rng);
                const int w64 = (w + 63) / 64 * 64;
                // each row's key set: sink + [max(256, (n_pos - W) & ~63), n_pos) when that start is > 256
                bool same = true;
                int w0 = 0;
                for (int t = 0; t < nq; ++t) {
                    const int np = pos[static_cast<std::size_t>(t)] + 1, s0 = std::max(256, (np - w64) & ~63);
                    if (t == 0) w0 = s0;
                    same = same && s0 == w0;
                }
                if (!same || w0 <= 256) continue;  // rows' window starts differ, or no window: draw again
                ++done;
                const Out ow = run(pos, cs.ns, winArg(w, 0));
                if (fcand) {
                    const Out owc = run(pos, cs.ns, winArg(w, 0), fcand);
                    c.rep.add(cmpExact("cand attn_dq4 draft window W " + std::to_string(w) + " acc == attn_dq4" + tag, owc.acc, ow.acc, Kind::exact));
                    c.rep.add(cmpExact("cand attn_dq4 draft window W " + std::to_string(w) + " ml == attn_dq4" + tag, owc.ml, ow.ml, Kind::exact));
                    // review N3 (r1): the combined output too, as in the long cases above
                    c.rep.add(cmpExact("cand attn_dq4 draft window W " + std::to_string(w) + " + combine == attn_dq4 + combine" + tag, owc.o, ow.o, Kind::exact));
                }
                std::vector<double> rwo, rws;
                ref(pos, w0, rwo, rws);
                c.rep.add(cmpTol("attn_dq4 draft window W " + std::to_string(w) + " (keys from " + std::to_string(w0) + ") vs CPU" + tag, ow.o, rwo, rws,
                                 1e-2, 1e-4));
            }
        }
    }
    // v0252-n2 (FAST-8S-1 item 1 on gfx1201 too): the split count the host launches for host-known rows,
    // ops::dq4Splits (the production rule, src/ops/attention.cpp), gives the 256 grid's partials bit for bit in its
    // splits, the 256 grid writes (-inf, 0) in every split past it, and the combined outputs are bitwise equal. Two
    // verify rows per case, without and with the MTP draft window (W 16384 from 64k, the server default).
    {
        const int win_def = winArg(16384, 65536);
        std::vector<int> dyn_ctx = {300, 1100, 2048, 2049, 4097, 8192, 8193, 16385, 32768, 32769, 65600, 70001, 131072 + 77};
        if (c.quick) dyn_ctx = {1100, 8193, 70001};
        for (const int ctx : dyn_ctx) {
            const std::vector<int> pos = {ctx - 1, ctx - 2};
            for (const int win : {0, win_def}) {
                if (win != 0 && ctx < 65536) continue;  // below the window threshold: same as win 0
                const std::int32_t pr[2] = {pos[0], pos[1]};
                const int s = static_cast<int>(whirl::ops::dq4Splits(std::span<const std::int32_t>(pr, 2), win, 256));
                const std::string tag = " (ctx " + std::to_string(ctx) + (win ? ", draft window" : "") + ", dyn grid.y " + std::to_string(s) +
                                        " vs 256) [kv q4 dyn]";
                if (s >= 256) {
                    c.rep.skip("attndq4", "attn_dq4 dynamic split" + tag, "dq4Splits keeps the full grid here");
                    continue;
                }
                const Out full = run(pos, 256, win), dyn = run(pos, s, win);
                std::size_t bad = 0, bad_empty = 0, nml = 0, nempty = 0;
                for (int t = 0; t < nq; ++t)
                    for (int sp = 0; sp < 256; ++sp)
                        for (int hh = 0; hh < kHeads; ++hh) {
                            const std::size_t i256 = (static_cast<std::size_t>(t) * 256 + sp) * kHeads + hh;
                            if (sp >= s) {
                                bad_empty += !(full.ml[i256 * 2] == -INFINITY && full.ml[i256 * 2 + 1] == 0.f);
                                ++nempty;
                                continue;
                            }
                            const std::size_t is = (static_cast<std::size_t>(t) * s + sp) * kHeads + hh;
                            // an empty split writes only (ml); its acc is never written (nor read by the combine)
                            const bool keyed = full.ml[i256 * 2] != -INFINITY;
                            bad += std::memcmp(&full.ml[i256 * 2], &dyn.ml[is * 2], 8) != 0;
                            if (keyed) bad += std::memcmp(&full.acc[i256 * kHd], &dyn.acc[is * kHd], kHd * 4) != 0;
                            nml += keyed ? 2 : 1;
                        }
                Result r1;
                r1.name = "attn_dq4 grid.y 256: splits past the dynamic count write (-inf, 0)" + tag;
                r1.n = nempty;
                r1.mismatches = bad_empty;
                r1.pass = bad_empty == 0;
                c.rep.add(r1);
                Result r2;
                r2.name = "attn_dq4 dynamic grid == grid.y 256 in its splits (ml, acc bits)" + tag;
                r2.kind = Kind::invariant;
                r2.n = nml;
                r2.mismatches = bad;
                r2.pass = bad == 0;
                c.rep.add(r2);
                c.rep.add(cmpExact("attn_dq4 dynamic grid combined == grid.y 256 combined" + tag, dyn.o, full.o, Kind::invariant));
            }
        }
    }
    // v0252-8sq4 (PLAN V1-140 / V1-109, F8 order): attn_dq4o (gfx1151 object: attn_dq4 with the verify row fastest) gives
    // attn_dq4's ml / acc of every split and the combined output bit for bit, two verify rows per case, the production
    // split count (ops::dq4Splits), without and with the default MTP draft window. gfx1201: skipped (no attn_dq4o; its
    // attn_dq4 already has this order). 3 rows per case: ml, acc, combined.
    {
        const hip::Function fo = c.fnOpt("attn_dq4o");
        if (!fo) {
            c.rep.skip("attndq4", "attn_dq4o == attn_dq4 [kv q4 order]", "attn_dq4o not in this code object (gfx1201: attn_dq4 has the order)");
        } else {
            const int win_def = winArg(16384, 65536);
            std::vector<int> octx = {1100, 8193, 33000, 70001, 131072 + 77, 262144};
            if (c.quick) octx = {1100, 70001, 131072 + 77};
            for (const int ctx : octx) {
                const std::vector<int> pos = {ctx - 1, ctx - 2};
                for (const int win : {0, win_def}) {
                    if (win != 0 && ctx < 65536) continue;
                    const std::int32_t pr[2] = {pos[0], pos[1]};
                    const int s = static_cast<int>(whirl::ops::dq4Splits(std::span<const std::int32_t>(pr, 2), win, 256));
                    const std::string tag = " (ctx " + std::to_string(ctx) + (win ? ", draft window" : "") + ", grid.y " + std::to_string(s) + ") [kv q4 order]";
                    const Out a = run(pos, s, win), b = run(pos, s, win, fo);
                    c.rep.add(cmpExact("attn_dq4o ml == attn_dq4" + tag, b.ml, a.ml, Kind::exact));
                    c.rep.add(cmpExact("attn_dq4o acc == attn_dq4" + tag, b.acc, a.acc, Kind::exact));
                    c.rep.add(cmpExact("attn_dq4o + combine == attn_dq4 + combine" + tag, b.o, a.o, Kind::exact));
                }
            }
        }
    }
    // v0252-8sq4 (F8 min keys, fast only): the split count ops::dq4MinKeysSplits gives for a keys-per-split target is a new
    // partition (another combine order than today's), so its rows are tolerance rows against the CPU reference (same
    // tolerance as the long cases above), on attn_dq4 and (gfx1151) attn_dq4o. Targets 512 / 1024 / 2048 at 33000; 1024
    // elsewhere; plus the draft window at 70001.
    {
        struct Mk {
            int ctx, mk, win;
        };
        const int win_def = winArg(16384, 65536);
        std::vector<Mk> mks = {{2048, 1024, 0}, {8193, 1024, 0}, {33000, 512, 0}, {33000, 1024, 0}, {33000, 2048, 0}, {65600, 1024, 0},
                               {70001, 1024, win_def}, {131072 + 77, 1024, 0}};
        if (c.quick) mks = {{33000, 1024, 0}, {70001, 1024, win_def}};
        const hip::Function fo = c.fnOpt("attn_dq4o");
        for (const Mk& m : mks) {
            const std::vector<int> pos = {m.ctx - 1, m.ctx - 2};
            const std::int32_t pr[2] = {pos[0], pos[1]};
            const int s = static_cast<int>(whirl::ops::dq4MinKeysSplits(std::span<const std::int32_t>(pr, 2), m.win, 256, static_cast<std::uint32_t>(m.mk)));
            const std::string tag = " (ctx " + std::to_string(m.ctx) + (m.win ? ", draft window" : "") + ", min keys " + std::to_string(m.mk) +
                                    ", grid.y " + std::to_string(s) + ") [kv q4 minkeys]";
            int win_lo = 0;
            if (m.win != 0) {
                const int w64 = 16384, np = pos[0] + 1, s0 = std::max(256, (np - w64) & ~63), np1 = pos[1] + 1, s1 = std::max(256, (np1 - w64) & ~63);
                if (s0 != s1) {
                    c.rep.skip("attndq4", "attn_dq4 min-keys grid" + tag, "the two rows' window starts differ");
                    continue;
                }
                win_lo = s0;
            }
            std::vector<double> ro, rs;
            ref(pos, win_lo, ro, rs);
            const Out o = run(pos, s, m.win);
            c.rep.add(cmpTol("attn_dq4 min-keys grid + combine vs CPU" + tag, o.o, ro, rs, 1e-2, 1e-4));
            if (fo) {
                const Out oo = run(pos, s, m.win, fo);
                c.rep.add(cmpExact("attn_dq4o min-keys grid == attn_dq4 min-keys grid (combined)" + tag, oo.o, o.o, Kind::exact));
            }
        }
    }
}

}  // namespace

// v0252-attnlat (PLAN V1-148, bench-only; spec progress\v0252-attnlim.HANDOFF.md sec. 4 E2): attn_pfx_f16r (gfx1151) issues the
// K / V loads of a key tile as raw loads in one clause (key index clamped for the address only), zeroes the keys >= n_keys of
// the block-uniform last tile in registers before the LDS store and reads the page delta one step ahead; LDS layout,
// __syncthreads, WMMA order and softmax are attn_prefill_wmma's, so it stores the same values and is bitwise == attn_prefill_wmma
// (a kernel-test invariant of this same-bits pair). Its own f16 paged cache (shuffled pages, N(0, 1) values) of L = 4111 keys
// so n = 2048 fits at pos L - n; shapes (24, 4) Swift and (16, 2) Ornith; pos L - n and 0; n 1 / 333 / 2048 (L and 333 are
// not multiples of 32: every block ends in a partial key tile; n 1 and 333 end in a partial query block). A gfx1151 code
// object without attn_pfx_f16r is the build before this item: FAIL, not skip; other objects must not carry it.
static void testPfxF16r(Ctx& c) {
    const bool g1151 = c.mod.arch() == hip::Arch::gfx1151;
    const hip::Function fA = c.fnOpt("attn_prefill_wmma"), fR = c.fnOpt("attn_pfx_f16r");
    if (!g1151 || !fR) {
        Result r;
        r.kind = Kind::invariant;
        r.n = 1;
        r.name = g1151 ? "attn_pfx_f16r (v0252-attnlat bench entry) in the gfx1151 code object"
                       : "attn_pfx_f16r absent from this non-gfx1151 code object";
        r.pass = g1151 ? false : fR == nullptr;
        r.mismatches = r.pass ? 0 : 1;
        if (!r.pass) r.note = g1151 ? "missing from the code object" : "present outside gfx1151";
        c.rep.add(r);
        // v0252-attnlat round 2: always printed (passing rows are printed only with -v; the 2026-11-28 00:37 queue job ran
        // without -v and its parser saw no row at all - a pass that leaves no line is indistinguishable from a skip)
        std::printf("   PFXINV attn_pfx_f16r == attn_prefill_wmma: 0 of 0 rows run (%s)\n",
                    g1151 ? "FAIL: attn_pfx_f16r missing from the gfx1151 code object" : "not gfx1151: the bench entry must be absent");
        return;
    }
    std::size_t rows_run = 0, rows_ok = 0;
    const int L = 4111, hd = 256, qstride = 2 * hd;
    const float scale = 1.0f / 16.0f;
    const int max_kv = 4;
    const int pages = (L + wk::kKvPage - 1) / wk::kKvPage;
    const std::size_t nel = static_cast<std::size_t>(pages) * wk::kKvPage * max_kv * hd;
    std::vector<int> pt(static_cast<std::size_t>(pages));
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), c.rng);
    const std::vector<float> kf = c.randn(nel), vf = c.randn(nel);
    std::vector<std::uint16_t> kh(nel), vh(nel);
    for (std::size_t i = 0; i < nel; ++i) {
        kh[i] = f2h(kf[i]);
        vh[i] = f2h(vf[i]);
    }
    Buf dk(kh), dv(vh), dpt(pt);
    wk::KvArgs a{};
    a.k = dk.p();
    a.v = dv.p();
    a.ptab = dpt.p();
    for (const auto& [nh, nkv] : {std::pair{24, 4}, std::pair{16, 2}}) {
        for (const int n : {1, 333, 2048}) {
            const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * nh * qstride);
            Buf dq(qp);
            const std::size_t cnt = static_cast<std::size_t>(n) * nh * hd;
            for (const int p0 : {L - n, 0}) {
                Buf dpos(std::vector<int>{p0});
                Buf oa(cnt * 4), orr(cnt * 4);
                oa.fill(0x7f);
                orr.fill(0x7f);
                for (const auto& [f, o] : {std::pair<hip::Function, Buf*>{fA, &oa}, std::pair<hip::Function, Buf*>{fR, &orr}})
                    hip::launch(f, {cdiv(n, 128), static_cast<unsigned>(nh), 1}, {256, 1, 1}, 0, c.s, dq.p(), a, o->p(), nh, nkv, qstride,
                                dpos.p(), n, scale, 0);
                c.sync();
                Result r = cmpExact("attn_pfx_f16r == attn_prefill_wmma (" + std::to_string(nh) + " / " + std::to_string(nkv) + " heads, n " +
                                        std::to_string(n) + ", pos " + std::to_string(p0) + ", L " + std::to_string(L) + ") [kv f16]",
                                    orr.down<float>(cnt), oa.down<float>(cnt), Kind::invariant);
                ++rows_run;
                rows_ok += r.pass ? 1 : 0;
                c.rep.add(r);
            }
        }
    }
    std::printf("   PFXINV attn_pfx_f16r == attn_prefill_wmma: %zu of %zu rows bitwise equal\n", rows_ok, rows_run);
    std::fflush(stdout);
}

// v0252-attnsx round 2 (PLAN V1-148): attn_sxn<NP> (gfx1151 product entries, WHIRL_ATTN_SXN) is attn_sx<NP> without the
// key < kv_end select at the K / V load (the address clamp stays): keys >= kv_end of the tile's last step are masked to -inf
// (P = +0) and their V rows are copies of row kv_end - 1, so the output is bitwise == attn_sx<NP> (a kernel-test invariant of
// this same-bits pair). Own f16 paged cache (shuffled pages, N(0, 1)) of 4111 keys; shapes 16 / 2 (Ornith, NP 8), 24 / 4
// (Swift, NP 2), 16 / 4 (NP 4); per shape: L 4096 (a multiple of the 32-key step) and 4111 (not) with n 1 / 37 / 333 / 2048
// at pos L - n (kv_end in mid-step for every tile whose last token is not at a step end), a small L (n 37 at pos 0) and n 2048
// at pos 0, and n 2048 at L 4111 in two head parts (h0 = 0 / half: the head-range partition of ops::chooseAttnPrefill).
// A gfx1151 object without an attn_sxn entry is the build before this item: FAIL; other objects must not carry them.
static void testSxnBits(Ctx& c) {
    const bool g1151 = c.mod.arch() == hip::Arch::gfx1151;
    const hip::Function fx[3] = {c.fnOpt("attn_sx2"), c.fnOpt("attn_sx4"), c.fnOpt("attn_sx8")};
    const hip::Function fn[3] = {c.fnOpt("attn_sxn2"), c.fnOpt("attn_sxn4"), c.fnOpt("attn_sxn8")};
    const bool have = fn[0] && fn[1] && fn[2] && fx[0] && fx[1] && fx[2];
    const bool none = !fn[0] && !fn[1] && !fn[2];
    if (!g1151 || !have) {
        Result r;
        r.kind = Kind::invariant;
        r.n = 1;
        r.name = g1151 ? "attn_sxn2 / 4 / 8 and attn_sx2 / 4 / 8 (v0252-attnsx) in the gfx1151 code object"
                       : "attn_sxn* absent from this non-gfx1151 code object";
        r.pass = g1151 ? false : none;
        r.mismatches = r.pass ? 0 : 1;
        if (!r.pass) r.note = g1151 ? "missing from the code object" : "present outside gfx1151";
        c.rep.add(r);
        std::printf("   SXNINV attn_sxn == attn_sx: 0 of 0 rows run (%s)\n",
                    g1151 ? "FAIL: attn_sxn / attn_sx missing from the gfx1151 code object" : "not gfx1151: the entries must be absent");
        return;
    }
    std::size_t rows_run = 0, rows_ok = 0;
    const int Lcap = 4111, hd = 256, qstride = 2 * hd;
    const float scale = 1.0f / 16.0f;
    const int max_kv = 4;
    const int pages = (Lcap + wk::kKvPage - 1) / wk::kKvPage;
    const std::size_t nel = static_cast<std::size_t>(pages) * wk::kKvPage * max_kv * hd;
    std::vector<int> pt(static_cast<std::size_t>(pages));
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), c.rng);
    const std::vector<float> kf = c.randn(nel), vf = c.randn(nel);
    std::vector<std::uint16_t> kh(nel), vh(nel);
    for (std::size_t i = 0; i < nel; ++i) {
        kh[i] = f2h(kf[i]);
        vh[i] = f2h(vf[i]);
    }
    Buf dk(kh), dv(vh), dpt(pt);
    wk::KvArgs a{};
    a.k = dk.p();
    a.v = dv.p();
    a.ptab = dpt.p();
    struct Case {
        int n, p0, parts;
    };
    std::vector<Case> cases;
    for (const int L : {4096, Lcap})
        for (const int n : {1, 37, 333, 2048}) cases.push_back({n, L - n, 1});
    cases.push_back({37, 0, 1});
    cases.push_back({2048, 0, 1});
    cases.push_back({2048, Lcap - 2048, 2});
    for (const auto& [nh, nkv] : {std::pair{16, 2}, std::pair{24, 4}, std::pair{16, 4}}) {
        const int grp = nh / nkv;
        const int np = grp % 8 == 0 ? 8 : grp % 4 == 0 ? 4 : 2;  // ops::attnSxFor's NP
        const int ix = np == 8 ? 2 : np == 4 ? 1 : 0;
        const unsigned cols = 64u / static_cast<unsigned>(np);
        for (const Case& cs : cases) {
            const int hp = nh / cs.parts;
            if (hp % np != 0) continue;
            const std::vector<float> qp = c.randn(static_cast<std::size_t>(cs.n) * nh * qstride);
            Buf dq(qp);
            const std::size_t cnt = static_cast<std::size_t>(cs.n) * nh * hd;
            Buf dpos(std::vector<int>{cs.p0});
            Buf oa(cnt * 4), ob(cnt * 4);
            oa.fill(0x7f);
            ob.fill(0x7f);
            for (const auto& [f, o] : {std::pair<hip::Function, Buf*>{fx[ix], &oa}, std::pair<hip::Function, Buf*>{fn[ix], &ob}})
                for (int p = 0; p < cs.parts; ++p)
                    hip::launch(f, hip::Dim3{cdiv(cs.n, cols) * static_cast<unsigned>(hp / np), 1, 1}, {256, 1, 1}, 0, c.s, dq.p(), a, o->p(), nh, nkv,
                                qstride, dpos.p(), cs.n, scale, p * hp);
            c.sync();
            const std::string sn = std::to_string(np);
            Result r = cmpExact("attn_sxn" + sn + " == attn_sx" + sn + " (" + std::to_string(nh) + " / " + std::to_string(nkv) + " heads, n " +
                                    std::to_string(cs.n) + ", pos " + std::to_string(cs.p0) + ", L " + std::to_string(cs.p0 + cs.n) + ", parts " +
                                    std::to_string(cs.parts) + ") [kv f16]",
                                ob.down<float>(cnt), oa.down<float>(cnt), Kind::invariant);
            ++rows_run;
            rows_ok += r.pass ? 1 : 0;
            c.rep.add(r);
            // v0252-attnsx round 3 diagnosis (info rows, never a check): the kt-only probes of a -DWHIRL_ATTNSX_PROBES code object
            // (WHIRL_KT_CODE_OBJECT) against attn_sx8 on the same case - nosel (no select), ksel (K selected, V raw), vsel (V
            // selected, K raw); absent from the product object, then nothing is printed
            if (np == 8)
                for (const char* dn : {"attn_sxp_nosel8", "attn_sxp_ksel8", "attn_sxp_vsel8"}) {
                    const hip::Function fd = c.fnOpt(dn);
                    if (!fd) continue;
                    Buf od(cnt * 4);
                    od.fill(0x7f);
                    for (int p = 0; p < cs.parts; ++p)
                        hip::launch(fd, hip::Dim3{cdiv(cs.n, cols) * static_cast<unsigned>(hp / np), 1, 1}, {256, 1, 1}, 0, c.s, dq.p(), a, od.p(), nh, nkv,
                                    qstride, dpos.p(), cs.n, scale, p * hp);
                    c.sync();
                    const auto va = oa.down<float>(cnt), vd = od.down<float>(cnt);
                    std::size_t bad = 0, first = cnt;
                    double ma = 0;
                    for (std::size_t i = 0; i < cnt; ++i)
                        if (std::memcmp(&va[i], &vd[i], 4) != 0) {
                            ++bad;
                            if (first == cnt) first = i;
                            ma = std::max(ma, std::fabs(static_cast<double>(vd[i]) - va[i]));
                        }
                    std::printf("   SXNDIAG %s vs attn_sx8 (16 / 2 heads, n %d, pos %d, L %d, parts %d): %zu of %zu differ, max|d| %.3g, first %zd (token %zd)\n", dn,
                                cs.n, cs.p0, cs.p0 + cs.n, cs.parts, bad, cnt, ma, bad ? static_cast<std::ptrdiff_t>(first) : -1,
                                bad ? static_cast<std::ptrdiff_t>(first / (static_cast<std::size_t>(nh) * hd)) : -1);
                    c.rep.skip("attn", std::string(dn) + " vs attn_sx8 (diagnosis)", "kt-only probe, info row (not a check)");
                }
        }
    }
    std::printf("   SXNINV attn_sxn == attn_sx: %zu of %zu rows bitwise equal\n", rows_ok, rows_run);
    std::fflush(stdout);
}

void testAttn(Ctx& c) {
    c.rep.family = "attn";
    {  // v0252-attnsx: first (before testPfxF16r), the family's random stream restored, so every other row sees the same data
        const std::mt19937_64 saved = c.rng;
        testSxnBits(c);
        c.rng = saved;
        // round 3: WHIRL_KT_ATTN_SXN_ONLY=1 runs only these rows (the attnsx job's invariant / diagnosis cells; the whole family
        // took over 600 s with them on 2026-11-28 13:37 and kt was stopped by its cell cap after printing SXNINV)
        if (const char* e = std::getenv("WHIRL_KT_ATTN_SXN_ONLY"); e != nullptr && *e != '\0' && *e != '0') return;
    }
    {  // v0252-attnlat: first, so the queue job's invariant step fails fast; the family's random stream is restored, so every
       // other attn row sees the same data as before this item
        const std::mt19937_64 saved = c.rng;
        testPfxF16r(c);
        c.rng = saved;
    }
    // v0252-c1port (C1, feat026-attnkg97 / -97k): the f16 attn_kg variants attn_kgv6/4/2 (var 1) and attn_kgk6/4/2
    // (var 3) are in the gfx1201 code object and loaded into the host table (kernels_abi.cpp loadAttn), and absent from
    // the gfx1151 object and table (0.2.5.2 leaves the 8060S untouched). Fails before the port (no kernel). Their bitwise
    // rows (== attn_prefill_wmma, groups 6 and 8, one and two head-range launches; kv_dq_rows + kernel) are in the two
    // attn_kg loops below.
    {
        const bool g1201 = c.mod.arch() == hip::Arch::gfx1201;
        const char* const names[6] = {"attn_kgv6", "attn_kgv4", "attn_kgv2", "attn_kgk6", "attn_kgk4", "attn_kgk2"};
        const hip::Function host[6] = {c.k.attn_kgv6, c.k.attn_kgv4, c.k.attn_kgv2, c.k.attn_kgk6, c.k.attn_kgk4, c.k.attn_kgk2};
        for (int i = 0; i < 6; ++i) {
            const hip::Function f = c.fnOpt(names[i]);
            Result r;
            r.kind = Kind::invariant;
            r.n = 1;
            if (g1201) {
                r.name = std::string(names[i]) + " (C1) in the gfx1201 code object and loaded into the host table";
                r.pass = f != nullptr && host[i] == f;
                if (!r.pass) r.note = f == nullptr ? "missing from the code object" : "not in AttnKernels (loadAttn)";
            } else {
                r.name = std::string(names[i]) + " absent from this non-gfx1201 code object and from the host table";
                r.pass = f == nullptr && host[i] == nullptr;
            }
            r.mismatches = r.pass ? 0 : 1;
            c.rep.add(r);
        }
    }
    const int L = c.quick ? 600 : 1100;  // cached positions (crosses page boundaries)
    for (Fmt fmt : {Fmt::f16, Fmt::q8, Fmt::q8v, Fmt::q4}) {
        const std::string fs = fmtSuffix(fmt);
        const std::string tag = std::string(" [kv ") + fmtName(fmt) + "]";
        if (!fmtOk(c, fmt)) {  // gfx1201: no q4 kernels
            c.rep.skip("attn", std::string("kv ") + fmtName(fmt) + " (kv_store / attn_decode / attn_split / attn_prefill_wmma)",
                       "kernel not in this code object");
            continue;
        }
        Pool pool(c, fmt);
        // ---- kv_store of L rows (single sequence, positions 0..L-1)
        const std::vector<float> kin = c.randn(static_cast<std::size_t>(L) * kRow, 0.7f);
        const std::vector<float> vin = c.randn(static_cast<std::size_t>(L) * kRow, 0.7f);
        {
            Buf dk(kin), dv(vin), pos(std::vector<int>{0});
            hip::launch(c.fn("kv_store" + fs), {static_cast<unsigned>(L), 1, 1}, {256, 1, 1}, 0, c.s, dk.p(), dv.p(),
                        pool.args(), pos.p(), kRow);
            c.sync();
        }
        const HostKv h = download(pool);
        {
            std::size_t n = 0, bad = 0;
            for (int pp = 0; pp < L; ++pp) {
                const std::size_t base = static_cast<std::size_t>(pool.prow(pp)) * kRow;
                for (int g = 0; g < kRow / 32; ++g) {
                    const float* kx = kin.data() + static_cast<std::size_t>(pp) * kRow + 32 * g;
                    const float* vx = vin.data() + static_cast<std::size_t>(pp) * kRow + 32 * g;
                    std::int8_t q[32];
                    std::uint16_t s;
                    for (int which = 0; which < 2; ++which) {
                        const float* x = which ? vx : kx;
                        const bool q8 = which ? vQ8(fmt) : kQ8(fmt);
                        const auto& h16 = which ? h.v16 : h.k16;
                        const auto& h8 = which ? h.v8 : h.k8;
                        const auto& hs = which ? h.vs : h.ks;
                        if (q8) {
                            if (fmt == Fmt::q4)
                                q4Group(x, q, s);
                            else
                                q8Group(x, q, s);
                            bad += hs[(base >> 5) + g] != s;
                            for (int i = 0; i < 32; ++i) bad += h8[base + 32 * g + i] != q[i];
                            n += 33;
                        } else {
                            for (int i = 0; i < 32; ++i) bad += h16[base + 32 * g + i] != f2h(x[i]);
                            n += 32;
                        }
                    }
                }
            }
            Result r;
            r.name = "kv_store" + fs + " (" + std::to_string(L) + " rows, paged)" + tag;
            r.n = n;
            r.mismatches = bad;
            r.pass = bad == 0;
            c.rep.add(r);
        }

        // queries (q then gate per head)
        const int nq = 3;
        const std::vector<float> q = c.randn(static_cast<std::size_t>(16) * kHeads * kQStride);
        Buf dq(q);
        std::vector<int> qpos(16);
        for (int t = 0; t < 16; ++t) qpos[static_cast<std::size_t>(t)] = L - nq + t;  // rows 0..2 valid
        // ---- attn_decode (scalar reference kernel): queries at L-3 .. L-1
        {
            Buf out(static_cast<std::size_t>(nq) * kHeads * kHd * 4), scores(static_cast<std::size_t>(nq) * kHeads * kMaxCtx * 4);
            Buf pos(std::vector<int>{L - nq});
            hip::launch(c.fn("attn_decode" + fs), {kHeads, nq, 1}, {256, 1, 1}, 0, c.s, dq.p(), pool.args(), out.p(),
                        scores.p(), kHeads, kKv, kHd, kQStride, kMaxCtx, pos.p(), kScale);
            c.sync();
            std::vector<double> ro, rs;
            const std::vector<int> rows = {0, 1, 2};
            attnRef(h, pool, q, qpos, rows, ro, rs);
            c.rep.add(cmpTol("attn_decode" + fs + " vs CPU" + tag, out.down<float>(ro.size()), ro, rs, 1e-4, 1e-6));
        }
        // ---- attn_split + attn_combine / attn_combine_q8
        const int ns = nSplit();
        Buf ml(static_cast<std::size_t>(16) * ns * kHeads * 2 * 4), acc(static_cast<std::size_t>(16) * ns * kHeads * kHd * 4);
        Buf posq(qpos);
        auto combine = [&](int n) {
            Buf out(static_cast<std::size_t>(n) * kHeads * kHd * 4);
            hip::launch(c.k.attn_combine, {kHeads, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, ml.p(), acc.p(),
                        dq.p(), out.p(), kHeads, kHd, kQStride, ns);
            c.sync();
            return out.down<float>(static_cast<std::size_t>(n) * kHeads * kHd);
        };
        {
            hip::launch(c.fn("attn_split" + fs), {kKv, static_cast<unsigned>(ns), nq}, {256, 1, 1}, 0, c.s, dq.p(),
                        pool.args(), ml.p(), acc.p(), kHeads, kKv, kHd, kQStride, posq.p(), kScale, 1, DevPtr{0});
            const std::vector<float> out = combine(nq);
            std::vector<double> ro, rs;
            attnRef(h, pool, q, qpos, {0, 1, 2}, ro, rs);
            c.rep.add(cmpTol("attn_split" + fs + " + attn_combine vs CPU" + tag, out, ro, rs, 1e-4, 1e-6));
            if (c.k.attn_combine_q8) {
                Buf o8(out.size() * 4), xq(out.size()), xd(out.size() / 32 * 4);
                hip::launch(c.k.attn_combine_q8, {kHeads, nq, 1}, {kHd, 1, 1}, 0, c.s, ml.p(), acc.p(), dq.p(), o8.p(),
                            kHeads, kHd, kQStride, ns, xq.p(), xd.p());
                c.sync();
                c.rep.add(cmpExact("attn_combine_q8 out == attn_combine" + tag, o8.down<float>(out.size()), out, Kind::invariant));
                std::vector<std::int8_t> rq(out.size());
                std::vector<float> rd(out.size() / 32);
                ref::quantizeQ8(out.data(), static_cast<int>(out.size()), rq.data(), rd.data());
                c.rep.add(cmpExact("attn_combine_q8 xq == quantize_q8(out)" + tag, xq.down<std::int8_t>(rq.size()), rq));
                c.rep.add(cmpExact("attn_combine_q8 xd == quantize_q8(out)" + tag, xd.down<float>(rd.size()), rd));
            }
        }
        // ---- attn_wsplit1: grouped == per-query (checkAttnGroups), and vs CPU
        // ---- attn_wsplit2 (<= 32 columns): grouped == per-query attn_wsplit1
        if (auto fw = c.fnOpt("attn_wsplit1" + fs))
        for (int wv : {1, 2}) {
            const auto fg = wv == 1 ? fw : c.fnOpt("attn_wsplit2" + fs);
            if (!fg) continue;
            const std::string kn = "attn_wsplit" + std::to_string(wv);
            const int ng_q = std::max(1, (16 * wv) / kGrp);  // queries per group (2 / 5 for 24 / 4 heads)
            for (int p0 : {L - 100, L - 77}) {  // a chunk start and a position inside a chunk
                std::vector<int> pv(16);
                for (int t = 0; t < 16; ++t) pv[static_cast<std::size_t>(t)] = p0 + t;
                Buf dpv(pv);
                std::vector<float> mla, acca;
                for (int mode = 0; mode < 2; ++mode) {
                    ml.zero();
                    acc.zero();
                    wk::AwGroups g;
                    unsigned ng = 0;
                    if (mode == 0) {
                        g.first[0] = 0;
                        g.count[0] = ng_q;
                        ng = 1;
                    } else {
                        for (int r = 0; r < ng_q; ++r) {
                            g.first[r] = r;
                            g.count[r] = 1;
                        }
                        ng = static_cast<unsigned>(ng_q);
                    }
                    hip::launch(mode == 0 ? fg : fw, {kKv, static_cast<unsigned>(ns), ng}, {128, 1, 1}, 0, c.s, dq.p(), pool.args(), ml.p(),
                                acc.p(), kHeads, kKv, kQStride, dpv.p(), kScale, DevPtr{0}, g);
                    c.sync();
                    auto m = ml.down<float>(static_cast<std::size_t>(ng_q) * ns * kHeads * 2);
                    auto a = acc.down<float>(static_cast<std::size_t>(ng_q) * ns * kHeads * kHd);
                    if (mode == 0) {
                        mla = m;
                        acca = a;
                        continue;
                    }
                    // compare (empty splits: both -inf)
                    std::size_t bad = 0, n = 0;
                    for (std::size_t i = 0; i < m.size(); i += 2) {
                        if (std::isinf(mla[i]) && mla[i] < 0 && std::isinf(m[i]) && m[i] < 0) continue;
                        n += 2 + kHd;
                        bad += std::memcmp(&mla[i], &m[i], 8) != 0;
                        bad += std::memcmp(&acca[i / 2 * kHd], &a[i / 2 * kHd], kHd * 4) != 0;
                    }
                    Result r;
                    r.name = kn + fs + " grouped == per-query (" + std::to_string(ng_q) + " q at pos " +
                             std::to_string(p0) + ")" + tag;
                    r.kind = Kind::invariant;
                    r.n = n;
                    r.mismatches = bad;
                    r.pass = bad == 0;
                    if (c.k.caps.attn_group1)  // gfx1151: the host never groups queries (not bitwise here)
                        c.rep.skip("attn", r.name, "caps.attn_group1: groups of one query only (" + std::to_string(bad) + " differing rows)");
                    else
                        c.rep.add(r);
                    // per-query result vs CPU
                    const std::vector<float> out = combine(ng_q);
                    std::vector<double> ro, rs;
                    std::vector<int> rows(static_cast<std::size_t>(ng_q));
                    std::iota(rows.begin(), rows.end(), 0);
                    attnRef(h, pool, q, pv, rows, ro, rs);
                    c.rep.add(cmpTol(kn + fs + " + combine vs CPU (pos " + std::to_string(p0) + ")" + tag, out, ro,
                                     rs, 1e-2, 1e-4));
                }
            }
        }
        // ---- MTP draft window (KvArgs::win = W / 64 | threshold / 1024 << 16): a window that reaches
        // the sink, or a context below the threshold, gives the same bits as no window; a narrow
        // window (sink 256 + last 256 from a 64-aligned start) matches the CPU over those keys
        if (auto fw1 = c.fnOpt("attn_wsplit1" + fs)) {
            const std::vector<int> pv1 = {L - 1};
            Buf dp1(pv1);
            wk::AwGroups g1;
            g1.first[0] = 0;
            g1.count[0] = 1;
            auto winArg = [](int w, int min_ctx) { return ((w + 63) / 64) | ((min_ctx / 1024) << 16); };
            auto run = [&](int win) {
                ml.zero();
                acc.zero();
                wk::KvArgs a = pool.args();
                a.win = win;
                hip::launch(fw1, {kKv, static_cast<unsigned>(ns), 1}, {128, 1, 1}, 0, c.s, dq.p(), a, ml.p(), acc.p(), kHeads, kKv,
                            kQStride, dp1.p(), kScale, DevPtr{0}, g1);
                c.sync();
                return std::pair<std::vector<float>, std::vector<float>>{ml.down<float>(static_cast<std::size_t>(ns) * kHeads * 2),
                                                                         acc.down<float>(static_cast<std::size_t>(ns) * kHeads * kHd)};
            };
            const auto base = run(0);
            const auto all = run(winArg(L, 0));            // W >= context: the window reaches the sink
            const auto below = run(winArg(256, L + 1024));  // context below the threshold
            c.rep.add(cmpExact("attn_wsplit1 draft window reaching the sink == off (ml)" + tag, all.first, base.first, Kind::invariant));
            c.rep.add(cmpExact("attn_wsplit1 draft window reaching the sink == off (acc)" + tag, all.second, base.second, Kind::invariant));
            c.rep.add(cmpExact("attn_wsplit1 draft window below threshold == off (ml)" + tag, below.first, base.first, Kind::invariant));
            c.rep.add(cmpExact("attn_wsplit1 draft window below threshold == off (acc)" + tag, below.second, base.second, Kind::invariant));
            const int w0 = std::max(256, (L - 256) & ~63);
            run(winArg(256, 0));
            const std::vector<float> out = combine(1);
            std::vector<double> ro, rs;
            attnRef(h, pool, q, pv1, {0}, ro, rs, w0);
            c.rep.add(cmpTol("attn_wsplit1 draft window (sink 256 + keys from " + std::to_string(w0) + ") + combine vs CPU" + tag, out, ro, rs,
                             1e-2, 1e-4));
        }
        // ---- attn_dq4 (gfx1151 q4 decode / verify; lossy: int8 q, f16 p.v_scale): one query per
        // group, several groups (verify rows) vs CPU, a repeated launch is bitwise the same, and the
        // MTP draft window as for attn_wsplit1 (same key sets)
        if (auto fd = fmt == Fmt::q4 ? c.fnOpt("attn_dq4") : hip::Function{}) {
            auto run = [&](const std::vector<int>& pv, int win) {
                Buf dpv(pv);
                ml.zero();
                acc.zero();
                wk::AwGroups g{};
                for (std::size_t r = 0; r < pv.size(); ++r) {
                    g.first[r] = static_cast<int>(r);
                    g.count[r] = 1;
                }
                wk::KvArgs a = pool.args();
                a.win = win;
                hip::launch(fd, {kKv, static_cast<unsigned>(ns), static_cast<unsigned>(pv.size())}, {256, 1, 1}, 0, c.s, dq.p(), a, ml.p(), acc.p(),
                            kHeads, kKv, kQStride, dpv.p(), kScale, DevPtr{0}, g);
                c.sync();
                const std::size_t n = pv.size();
                return std::pair<std::vector<float>, std::vector<float>>{ml.down<float>(n * ns * kHeads * 2), acc.down<float>(n * ns * kHeads * kHd)};
            };
            for (int p0 : {L - 100, L - 77, 40}) {
                std::vector<int> pv = {p0, p0 + 1, p0 + 2};
                const auto first = run(pv, 0);
                const std::vector<float> out = combine(3);
                std::vector<double> ro, rs;
                attnRef(h, pool, q, pv, {0, 1, 2}, ro, rs);
                c.rep.add(cmpTol("attn_dq4 + combine vs CPU (3 groups at pos " + std::to_string(p0) + ")" + tag, out, ro, rs, 1e-2, 1e-4));
                const auto again = run(pv, 0);
                c.rep.add(cmpExact("attn_dq4 repeated launch == first (ml, pos " + std::to_string(p0) + ")" + tag, again.first, first.first, Kind::invariant));
                c.rep.add(cmpExact("attn_dq4 repeated launch == first (acc, pos " + std::to_string(p0) + ")" + tag, again.second, first.second, Kind::invariant));
            }
            auto winArg = [](int w, int min_ctx) { return ((w + 63) / 64) | ((min_ctx / 1024) << 16); };
            const std::vector<int> pv1 = {L - 1};
            const auto base = run(pv1, 0);
            const auto all = run(pv1, winArg(L, 0));
            const auto below = run(pv1, winArg(256, L + 1024));
            c.rep.add(cmpExact("attn_dq4 draft window reaching the sink == off (ml)" + tag, all.first, base.first, Kind::invariant));
            c.rep.add(cmpExact("attn_dq4 draft window reaching the sink == off (acc)" + tag, all.second, base.second, Kind::invariant));
            c.rep.add(cmpExact("attn_dq4 draft window below threshold == off (ml)" + tag, below.first, base.first, Kind::invariant));
            c.rep.add(cmpExact("attn_dq4 draft window below threshold == off (acc)" + tag, below.second, base.second, Kind::invariant));
            const int w0 = std::max(256, (L - 256) & ~63);
            run(pv1, winArg(256, 0));
            const std::vector<float> out = combine(1);
            std::vector<double> ro, rs;
            attnRef(h, pool, q, pv1, {0}, ro, rs, w0);
            c.rep.add(cmpTol("attn_dq4 draft window (sink 256 + keys from " + std::to_string(w0) + ") + combine vs CPU" + tag, out, ro, rs, 1e-2,
                             1e-4));
        }
        // ---- prefill attention: n queries at L-n .. L-1
        {
            const int n = c.quick ? 130 : 200;
            const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * kHeads * kQStride);
            Buf dqp(qp), pos(std::vector<int>{L - n});
            auto run = [&](hip::Function f, unsigned threads, int h0, int nh) {
                Buf out(static_cast<std::size_t>(n) * kHeads * kHd * 4);
                out.zero();
                hip::launch(f, {cdiv(n, 128), static_cast<unsigned>(nh), 1}, {threads, 1, 1}, 0, c.s, dqp.p(),
                            pool.args(), out.p(), kHeads, kKv, kQStride, pos.p(), n, kScale, h0);
                return out;
            };
            Buf o1 = run(c.fn("attn_prefill_wmma" + fs), 256, 0, kHeads);
            c.sync();
            const auto ref1 = o1.down<float>(static_cast<std::size_t>(n) * kHeads * kHd);
            std::vector<int> qpp(static_cast<std::size_t>(n));
            for (int t = 0; t < n; ++t) qpp[static_cast<std::size_t>(t)] = L - n + t;
            std::vector<int> rows;
            for (int t = 0; t < n; t += (c.quick ? 37 : 13)) rows.push_back(t);
            rows.push_back(n - 1);
            std::vector<double> ro, rs;
            attnRef(h, pool, qp, qpp, rows, ro, rs);
            c.rep.add(cmpTol("attn_prefill_wmma" + fs + " vs CPU (" + std::to_string(rows.size()) + " of " +
                                 std::to_string(n) + " queries)" + tag,
                             pickRows(ref1, rows), ro, rs, 1e-2, 1e-4));
            if (auto fk = c.fnOpt("attn_kx" + fs)) {
                Buf o2 = run(fk, 512, 0, kHeads);
                c.sync();
                c.rep.add(cmpExact("attn_kx" + fs + " == attn_prefill_wmma" + fs + tag, o2.down<float>(ref1.size()), ref1,
                                   Kind::invariant));
            }
            // attn_kg (f16 / q8 / q8v KV): GQA-grouped kernel == attn_prefill_wmma, for
            // group 6 (24 / 4) and group 8 (24 / 3, the pool read with 3 KV heads),
            // one launch and two head-range launches
            for (const int nkv : {kKv, 3}) {
                Buf rb(static_cast<std::size_t>(n) * kHeads * kHd * 4);
                rb.zero();
                hip::launch(c.fn("attn_prefill_wmma" + fs), {cdiv(n, 128), static_cast<unsigned>(kHeads), 1}, {256, 1, 1}, 0, c.s,
                            dqp.p(), pool.args(), rb.p(), kHeads, nkv, kQStride, pos.p(), n, kScale, 0);
                c.sync();
                const auto ref = rb.down<float>(static_cast<std::size_t>(n) * kHeads * kHd);
                const int grp = kHeads / nkv;
                for (const auto& [name, np] : {std::pair{"attn_kg6", 6}, std::pair{"attn_kg4", 4}, std::pair{"attn_kg2", 2},
                                               // v0252-c1port (C1): f16 only (no _q8 / _q8v entries: fnOpt skips them)
                                               std::pair{"attn_kgv6", 6}, std::pair{"attn_kgv4", 4}, std::pair{"attn_kgv2", 2},
                                               std::pair{"attn_kgk6", 6}, std::pair{"attn_kgk4", 4}, std::pair{"attn_kgk2", 2}}) {
                    if (grp % np != 0) continue;
                    auto fk = c.fnOpt(name + fs);
                    if (!fk) continue;
                    for (const int split : {1, 2}) {
                        const int hp = kHeads / split;
                        if (hp % np != 0) continue;
                        Buf ob(static_cast<std::size_t>(n) * kHeads * kHd * 4);
                        ob.zero();
                        for (int h0 = 0; h0 < kHeads; h0 += hp)
                            hip::launch(fk, {cdiv(n, 16), static_cast<unsigned>(hp / np), 1}, {static_cast<unsigned>(64 * np), 1, 1}, 0,
                                        c.s, dqp.p(), pool.args(), ob.p(), kHeads, nkv, kQStride, pos.p(), n, kScale, h0);
                        c.sync();
                        c.rep.add(cmpExact(std::string(name) + fs + " == attn_prefill_wmma" + fs + " (group " + std::to_string(grp) +
                                               (split > 1 ? ", 2 head-range launches)" : ")") + tag,
                                           ob.down<float>(ref.size()), ref, Kind::invariant));
                    }
                }
            }
            {  // two head-range launches (h0 = 0, 12) == one launch
                Buf out(static_cast<std::size_t>(n) * kHeads * kHd * 4);
                for (int h0 : {0, kHeads / 2})
                    hip::launch(c.fn("attn_prefill_wmma" + fs), {cdiv(n, 128), kHeads / 2, 1}, {256, 1, 1}, 0, c.s, dqp.p(),
                                pool.args(), out.p(), kHeads, kKv, kQStride, pos.p(), n, kScale, h0);
                c.sync();
                c.rep.add(cmpExact("attn_prefill_wmma" + fs + " head-split launches == one" + tag,
                                   out.down<float>(ref1.size()), ref1, Kind::invariant));
            }
            // v0252-strixc2 (PLAN V1-09): attn_sx<NP> (gfx1151 only, the BALANCE prefill attention, NOT bitwise). Limits of
            // v0252-b8s-c2 (scratch/v0252_b8s/c2/fa_c2_ref.h, checked there against an f64 flash-attention emulation with >= 5x
            // margin; the 11-07 GPU microbench measured 2.8e-4 .. 7.4e-4): vs the f64 CPU reference rel_rms <= 2e-3 and
            // max |err| <= 2e-2, vs attn_prefill_wmma (the precise kernel) rel_rms <= 4e-3, every output finite; invariants
            // (bitwise): a repeated launch == the first, two head-range launches == one. Shapes (n_head, n_kv): (24, 4) Swift,
            // NP 2, with the CPU reference at pos L - n and 0 and with Q x 3 (scores spread past T_LAZY: lazy max moves; the redo
            // path (step max > m + T_HI) runs in the first step of every block anyway, m starts at -1e30);
            // (16, 2) Ornith, NP 8; (24, 3) NP 8; (8, 2) NP 4 (the pool read with fewer KV heads, as the attn_kg cases above).
            // n = 200 / 130 queries: the last query tile of every NP is partial. Paged pool (pages cross 256-row boundaries).
            if (fmt == Fmt::f16) {
                auto relRms = [](const std::vector<float>& a, const std::vector<float>& b, std::size_t cnt, bool& finite) {
                    double se = 0, sr = 0;
                    finite = true;
                    for (std::size_t i = 0; i < cnt; ++i) {
                        finite = finite && std::isfinite(a[i]);
                        const double d = static_cast<double>(a[i]) - b[i];
                        se += d * d;
                        sr += static_cast<double>(b[i]) * b[i];
                    }
                    return sr > 0 ? std::sqrt(se / sr) : (se > 0 ? INFINITY : 0.0);
                };
                auto sxResult = [](const std::string& name, std::size_t cnt, double rel, double rel_lim, double maxabs, double abs_lim,
                                   bool finite) {
                    Result r;
                    r.name = name;
                    r.kind = Kind::tol;
                    r.n = cnt;
                    r.max_err = maxabs;
                    r.metric = std::max(rel / rel_lim, abs_lim > 0 ? maxabs / abs_lim : 0.0);
                    r.pass = finite && rel <= rel_lim && (abs_lim <= 0 || maxabs <= abs_lim);
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "rel_rms %.3g (limit %.3g), max|err| %.3g%s", rel, rel_lim, maxabs, finite ? "" : ", NOT FINITE");
                    r.note = buf;
                    return r;
                };
                struct SxCase {
                    int nh, nkv, np;
                };
                const SxCase sx_cases[] = {{24, 4, 2}, {16, 2, 8}, {24, 3, 8}, {8, 2, 4}};
                for (const SxCase& sc : sx_cases) {
                    const std::string kname = "attn_sx" + std::to_string(sc.np);
                    const std::string shp = " (" + std::to_string(sc.nh) + " / " + std::to_string(sc.nkv) + " heads)";
                    auto fx = c.fnOpt(kname);
                    if (!fx) {
                        c.rep.skip("attn", kname + shp + tag, "kernel not in this code object");
                        continue;
                    }
                    const unsigned cols = 64u / static_cast<unsigned>(sc.np);
                    const bool cpu = sc.nh == kHeads && sc.nkv == kKv;
                    const std::size_t cnt = static_cast<std::size_t>(n) * sc.nh * kHd;
                    for (const int p0 : {L - n, 0}) {
                        for (const float qs : {1.0f, 3.0f}) {
                            if (qs != 1.0f && !cpu) continue;
                            std::vector<float> qx = qp;
                            for (float& v : qx) v *= qs;
                            Buf dqx(qx), dpos(std::vector<int>{p0});
                            const std::string where = shp + " at pos " + std::to_string(p0) + (qs != 1.0f ? ", Q x 3" : "") + tag;
                            auto launchSx = [&](Buf& o, int h0, int nh_launch) {
                                hip::launch(fx, {cdiv(n, cols) * static_cast<unsigned>(nh_launch / sc.np), 1, 1}, {256, 1, 1}, 0, c.s, dqx.p(),
                                            pool.args(), o.p(), sc.nh, sc.nkv, kQStride, dpos.p(), n, kScale, h0);
                            };
                            Buf ow(static_cast<std::size_t>(n) * kHeads * kHd * 4), os(ow.bytes()), os2(ow.bytes()), oh(ow.bytes());
                            ow.zero();
                            os.zero();
                            os2.zero();
                            oh.zero();
                            hip::launch(c.fn("attn_prefill_wmma"), {cdiv(n, 128), static_cast<unsigned>(sc.nh), 1}, {256, 1, 1}, 0, c.s, dqx.p(),
                                        pool.args(), ow.p(), sc.nh, sc.nkv, kQStride, dpos.p(), n, kScale, 0);
                            launchSx(os, 0, sc.nh);
                            launchSx(os2, 0, sc.nh);
                            const bool split_ok = (sc.nh / 2) % sc.np == 0;
                            if (split_ok)
                                for (const int h0 : {0, sc.nh / 2}) launchSx(oh, h0, sc.nh / 2);
                            c.sync();
                            const auto vw = ow.down<float>(cnt), vs = os.down<float>(cnt);
                            bool fin = true;
                            const double rp = relRms(vs, vw, cnt, fin);
                            double mp = 0;
                            for (std::size_t i = 0; i < cnt; ++i) mp = std::max(mp, std::fabs(static_cast<double>(vs[i]) - vw[i]));
                            c.rep.add(sxResult(kname + " vs attn_prefill_wmma (balance, not bitwise)" + where, cnt, rp, 4e-3, mp, 0, fin));
                            c.rep.add(cmpExact(kname + " repeated launch == first" + where, os2.down<float>(cnt), vs, Kind::invariant));
                            if (split_ok)
                                c.rep.add(cmpExact(kname + " head-range launches == one" + where, oh.down<float>(cnt), vs, Kind::invariant));
                            if (cpu) {
                                std::vector<int> qpp2(static_cast<std::size_t>(n));
                                for (int t = 0; t < n; ++t) qpp2[static_cast<std::size_t>(t)] = p0 + t;
                                std::vector<double> ro2, rs2;
                                attnRef(h, pool, qx, qpp2, rows, ro2, rs2);
                                const std::vector<float> got = pickRows(vs, rows);
                                double se = 0, sr = 0, ma = 0;
                                bool f2 = true;
                                for (std::size_t i = 0; i < ro2.size(); ++i) {
                                    f2 = f2 && std::isfinite(got[i]);
                                    const double d = static_cast<double>(got[i]) - ro2[i];
                                    se += d * d;
                                    sr += ro2[i] * ro2[i];
                                    ma = std::max(ma, std::fabs(d));
                                }
                                const double rc = sr > 0 ? std::sqrt(se / sr) : 0.0;
                                c.rep.add(sxResult(kname + " vs f64 CPU reference (" + std::to_string(rows.size()) + " of " + std::to_string(n) + " queries)" +
                                                       where,
                                                   ro2.size(), rc, 2e-3, ma, 2e-2, f2));
                            }
                        }
                    }
                }
                // v0252-8sattn3 (PLAN V1-148): attn_prefill_wmma_i4p / _s_i4p (gfx1151, fast opt-in WHIRL_ATTN_I4PF: int4 Q codes in
                // LDS + K / V register prefetch) move the query codes and the loads, never a value: bitwise == attn_prefill_wmma_i4 /
                // _s_i4 (one launch, two head-range launches, and the key-range series of 64 / 1024 keys with the softmax state
                // carried). Shapes (24, 4) Swift and (16, 2) Ornith at pos L - n and 0; n = 200 / 130: a partial last query tile.
                // A code object that has attn_prefill_wmma_i4 but not the i4p pair is the build before this item: FAIL, not skip.
                {
                    auto f4 = c.fnOpt("attn_prefill_wmma_i4"), f4s = c.fnOpt("attn_prefill_wmma_s_i4");
                    auto fp = c.fnOpt("attn_prefill_wmma_i4p"), fps = c.fnOpt("attn_prefill_wmma_s_i4p");
                    if (!f4 || !f4s) {
                        c.rep.skip("attn", "attn_prefill_wmma_i4p / _s_i4p" + tag, "attn_prefill_wmma_i4 / _s_i4 not in this code object");
                    } else if (!fp || !fps) {
                        Result r;
                        r.name = "attn_prefill_wmma_i4p / _s_i4p present next to attn_prefill_wmma_i4" + tag;
                        r.pass = false;
                        r.note = "the int4 Q-in-LDS + prefetch forms are missing from this code object";
                        c.rep.add(r);
                    } else {
                        for (const auto& [nh, nkv] : {std::pair{24, 4}, std::pair{16, 2}}) {
                            const std::size_t cnt = static_cast<std::size_t>(n) * nh * kHd;
                            for (const int p0 : {L - n, 0}) {
                                Buf dpos(std::vector<int>{p0});
                                const std::string where =
                                    " (" + std::to_string(nh) + " / " + std::to_string(nkv) + " heads) at pos " + std::to_string(p0) + tag;
                                Buf o4(static_cast<std::size_t>(n) * kHeads * kHd * 4), op(o4.bytes()), oh(o4.bytes());
                                for (Buf* b : {&o4, &op, &oh}) b->fill(0x7f);
                                auto launch1 = [&](hip::Function fn, Buf& o, int h0, int nh_launch) {
                                    hip::launch(fn, {cdiv(n, 128), static_cast<unsigned>(nh_launch), 1}, {256, 1, 1}, 0, c.s, dqp.p(), pool.args(), o.p(), nh,
                                                nkv, kQStride, dpos.p(), n, kScale, h0);
                                };
                                launch1(f4, o4, 0, nh);
                                launch1(fp, op, 0, nh);
                                for (const int h0 : {0, nh / 2}) launch1(fp, oh, h0, nh / 2);
                                c.sync();
                                const auto v4 = o4.down<float>(cnt);
                                c.rep.add(cmpExact("attn_prefill_wmma_i4p == attn_prefill_wmma_i4" + where, op.down<float>(cnt), v4, Kind::invariant));
                                c.rep.add(cmpExact("attn_prefill_wmma_i4p head-range launches == attn_prefill_wmma_i4" + where, oh.down<float>(cnt), v4,
                                                   Kind::invariant));
                                const int n_keys = p0 + n;
                                for (const int seg : {64, 1024}) {
                                    if (seg >= n_keys) continue;
                                    Buf os4(o4.bytes()), osp(o4.bytes()), st4(static_cast<std::size_t>(n) * nh * 2 * 4), stp(st4.bytes());
                                    for (Buf* b : {&os4, &osp}) b->fill(0x7f);
                                    st4.zero();
                                    stp.zero();
                                    for (int r0 = 0; r0 < n_keys; r0 += seg) {
                                        const int r1 = std::min(n_keys, r0 + seg);
                                        hip::launch(f4s, {cdiv(n, 128), static_cast<unsigned>(nh), 1}, {256, 1, 1}, 0, c.s, dqp.p(), pool.args(), os4.p(), nh, nkv,
                                                    kQStride, dpos.p(), n, kScale, 0, r0, r1, st4.p());
                                        hip::launch(fps, {cdiv(n, 128), static_cast<unsigned>(nh), 1}, {256, 1, 1}, 0, c.s, dqp.p(), pool.args(), osp.p(), nh, nkv,
                                                    kQStride, dpos.p(), n, kScale, 0, r0, r1, stp.p());
                                    }
                                    c.sync();
                                    c.rep.add(cmpExact("attn_prefill_wmma_s_i4p key ranges of " + std::to_string(seg) + " == attn_prefill_wmma_s_i4" + where,
                                                       osp.down<float>(cnt), os4.down<float>(cnt), Kind::invariant));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- batched rows (kvbase): two sequences with their own page-table regions
    {
        Pool pool(c, Fmt::f16);
        // page table: sequence 0 uses tab entries [0, 4), sequence 1 entries [4, 8)
        const std::vector<int> base = {0, 4, 0, 4};
        const std::vector<int> pos = {5, 300, 6, 301};
        const std::vector<float> kin = c.randn(4 * kRow), vin = c.randn(4 * kRow);
        Buf dk(kin), dv(vin), dpos(pos), dbase(base);
        hip::launch(c.k.kv_store, {4, 1, 1}, {256, 1, 1}, 0, c.s, dk.p(), dv.p(), pool.args(dbase.p()), dpos.p(), kRow);
        c.sync();
        const HostKv h = download(pool);
        std::size_t bad = 0;
        for (int t = 0; t < 4; ++t) {
            const int pr = pool.ptab_h[static_cast<std::size_t>(base[static_cast<std::size_t>(t)] + pos[static_cast<std::size_t>(t)] / wk::kKvPage)] * wk::kKvPage +
                           pos[static_cast<std::size_t>(t)] % wk::kKvPage;
            for (int i = 0; i < kRow; ++i) {
                bad += h.k16[static_cast<std::size_t>(pr) * kRow + i] != f2h(kin[static_cast<std::size_t>(t) * kRow + i]);
                bad += h.v16[static_cast<std::size_t>(pr) * kRow + i] != f2h(vin[static_cast<std::size_t>(t) * kRow + i]);
            }
        }
        Result r;
        r.name = "kv_store batched rows (kvbase page-table offsets)";
        r.n = 4 * 2 * kRow;
        r.mismatches = bad;
        r.pass = bad == 0;
        c.rep.add(r);
    }

    // ---- attn_prep_q8h (q8 KV with Hadamard-rotated q / k): q vs CPU
    if (auto fh = c.fnOpt("attn_prep_q8h")) {
        const int n = 3;
        const float theta_scale = std::pow(1.0e7f, -2.0f / kRot), eps = 1e-6f;
        const std::vector<float> qf = c.randn(static_cast<std::size_t>(n) * kHeads * kQStride);
        const std::vector<float> kk = c.randn(static_cast<std::size_t>(n) * kRow), vv = c.randn(static_cast<std::size_t>(n) * kRow);
        const std::vector<float> qw = c.randu(kHd, 0.5f, 1.5f), kw = c.randu(kHd, 0.5f, 1.5f);
        const std::vector<int> pos = {10, 11, 12};
        Buf dq(qf), dk(kk), dv(vv), dqw(qw), dkw(kw), dpos(pos);
        Pool pool(c, Fmt::q8);
        hip::launch(fh, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, dq.p(), dk.p(), dv.p(), dqw.p(), dkw.p(),
                    pool.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps);
        c.sync();
        const auto got = dq.down<float>(qf.size());
        std::vector<float> g2;
        std::vector<double> ref;
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < kHeads; ++h) {
                const float* x = qf.data() + (static_cast<std::size_t>(t) * kHeads + h) * kQStride;
                std::vector<double> v(kHd);
                double ss = 0;
                for (int i = 0; i < kHd; ++i) ss += static_cast<double>(x[i]) * x[i];
                const double r = 1.0 / std::sqrt(ss / kHd + eps);
                for (int i = 0; i < kHd; ++i) v[static_cast<std::size_t>(i)] = x[i] * r * qw[static_cast<std::size_t>(i)];
                for (int i = 0; i < kRot / 2; ++i) {
                    const double th = pos[static_cast<std::size_t>(t)] * std::pow(static_cast<double>(theta_scale), i);
                    const double x0 = v[static_cast<std::size_t>(i)], x1 = v[static_cast<std::size_t>(i + kRot / 2)];
                    v[static_cast<std::size_t>(i)] = x0 * std::cos(th) - x1 * std::sin(th);
                    v[static_cast<std::size_t>(i + kRot / 2)] = x0 * std::sin(th) + x1 * std::cos(th);
                }
                for (int len = 1; len < kHd; len <<= 1)
                    for (int i = 0; i < kHd / 2; ++i) {
                        const int a = (i / len) * 2 * len + i % len, b = a + len;
                        const double p0 = v[static_cast<std::size_t>(a)], p1 = v[static_cast<std::size_t>(b)];
                        v[static_cast<std::size_t>(a)] = p0 + p1;
                        v[static_cast<std::size_t>(b)] = p0 - p1;
                    }
                for (int i = 0; i < kHd; ++i) {
                    ref.push_back(v[static_cast<std::size_t>(i)] / std::sqrt(static_cast<double>(kHd)));
                    g2.push_back(got[(static_cast<std::size_t>(t) * kHeads + h) * kQStride + i]);
                }
            }
        c.rep.add(cmpTolRel("attn_prep_q8h rotated q vs CPU (rmsnorm, RoPE, Walsh-Hadamard)", g2, ref, 1e-4, 1e-5));
        // ---- attn_prep_q4: same rotated q / k as attn_prep_q8h (bitwise), K / V cache == q4 of them
        if (auto f4 = c.fnOpt("attn_prep_q4")) {
            Buf dq4(qf), dk4(kk), dv4(vv), dk8(kk);
            Pool p4(c, Fmt::q4);
            hip::launch(f4, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, dq4.p(), dk4.p(), dv4.p(), dqw.p(), dkw.p(),
                        p4.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps);
            Buf dq8(qf), dv8(vv);
            hip::launch(fh, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, dq8.p(), dk8.p(), dv8.p(), dqw.p(), dkw.p(),
                        pool.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps);
            c.sync();
            c.rep.add(cmpExact("attn_prep_q4 rotated q == attn_prep_q8h", dq4.down<float>(qf.size()), dq8.down<float>(qf.size()), Kind::invariant));
            const auto kr = dk4.down<float>(kk.size());
            c.rep.add(cmpExact("attn_prep_q4 rotated k == attn_prep_q8h", kr, dk8.down<float>(kk.size()), Kind::invariant));
            const HostKv h4 = download(p4);
            std::size_t bad = 0, cnt = 0;
            for (int t = 0; t < n; ++t) {
                const std::size_t base = static_cast<std::size_t>(p4.prow(pos[static_cast<std::size_t>(t)])) * kRow;
                for (int g = 0; g < kRow / 32; ++g)
                    for (int which = 0; which < 2; ++which) {
                        const float* x = (which ? vv.data() : kr.data()) + static_cast<std::size_t>(t) * kRow + 32 * g;
                        std::int8_t q[32];
                        std::uint16_t s;
                        q4Group(x, q, s);
                        bad += (which ? h4.vs : h4.ks)[(base >> 5) + g] != s;
                        for (int i = 0; i < 32; ++i) bad += (which ? h4.v8 : h4.k8)[base + 32 * g + i] != q[i];
                        cnt += 33;
                    }
            }
            Result r;
            r.name = "attn_prep_q4 K / V cache == q4(rotated k), q4(v)";
            r.n = cnt;
            r.mismatches = bad;
            r.pass = bad == 0;
            c.rep.add(r);
        }
    }

    // ---- attn_prep == rmsnorm + rope_neox + kv_store (same arithmetic)
    for (Fmt fmt : {Fmt::f16, Fmt::q8, Fmt::q8v}) {
        const std::string fs = fmtSuffix(fmt);
        auto fp = c.fnOpt("attn_prep" + fs);
        if (!fp) continue;
        const int n = 5;
        const float theta_scale = std::pow(1.0e7f, -2.0f / kRot), eps = 1e-6f;
        const std::vector<float> qf = c.randn(static_cast<std::size_t>(n) * kHeads * kQStride);
        const std::vector<float> kk = c.randn(static_cast<std::size_t>(n) * kRow), vv = c.randn(static_cast<std::size_t>(n) * kRow);
        const std::vector<float> qw = c.randu(kHd, 0.5f, 1.5f), kw = c.randu(kHd, 0.5f, 1.5f);
        std::vector<int> pos(static_cast<std::size_t>(n));
        for (int t = 0; t < n; ++t) pos[static_cast<std::size_t>(t)] = 254 + t;  // crosses a page
        Buf dqw(qw), dkw(kw), dpos(pos);
        // A: fused
        Pool pa(c, fmt);
        Buf qa(qf), ka(kk), va(vv);
        hip::launch(fp, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qa.p(), ka.p(), va.p(), dqw.p(),
                    dkw.p(), pa.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps);
        // B: separate kernels (same page table)
        Pool pb(c, fmt);
        pb.ptab_h = pa.ptab_h;
        pb.ptab.up(pb.ptab_h);
        Buf qb(qf), kb(kk), vb(vv);
        hip::launch(c.k.rmsnorm, {static_cast<unsigned>(n * kHeads), 1, 1}, {256, 1, 1}, 0, c.s, qb.p(), dqw.p(), qb.p(), kHd,
                    kQStride, kQStride, eps);
        hip::launch(c.k.rmsnorm, {static_cast<unsigned>(n * kKv), 1, 1}, {256, 1, 1}, 0, c.s, kb.p(), dkw.p(), kb.p(), kHd, kHd,
                    kHd, eps);
        hip::launch(c.k.rope_neox, {kHeads, static_cast<unsigned>(n), 1}, {64, 1, 1}, 0, c.s, qb.p(), dpos.p(), kQStride,
                    kQStride * kHeads, kRot, theta_scale);
        hip::launch(c.k.rope_neox, {kKv, static_cast<unsigned>(n), 1}, {64, 1, 1}, 0, c.s, kb.p(), dpos.p(), kHd, kHd * kKv,
                    kRot, theta_scale);
        hip::launch(c.fn("kv_store" + fs), {static_cast<unsigned>(n), 1, 1}, {256, 1, 1}, 0, c.s, kb.p(), vb.p(), pb.args(),
                    dpos.p(), kRow);
        c.sync();
        const std::size_t nqf = qf.size(), nk = kk.size();
        bool same = std::memcmp(qa.down<float>(nqf).data(), qb.down<float>(nqf).data(), nqf * 4) == 0 &&
                    std::memcmp(ka.down<float>(nk).data(), kb.down<float>(nk).data(), nk * 4) == 0;
        const HostKv ha = download(pa), hb = download(pb);
        same = same && ha.k16 == hb.k16 && ha.v16 == hb.v16 && ha.k8 == hb.k8 && ha.v8 == hb.v8 && ha.ks == hb.ks &&
               ha.vs == hb.vs;
        Result r;
        r.name = "attn_prep" + fs + " == rmsnorm + rope_neox + kv_store" + fs;
        r.kind = Kind::invariant;
        r.n = nqf + nk;
        r.mismatches = same ? 0 : 1;
        r.pass = same;
        c.rep.add(r);
    }

    // ---- vision: attn_prep_m* (multi-section RoPE) and set_rpos
    // (a) equal positions (rpos == null, rdelta = 0; and an rpos table of equal
    //     triples) == attn_prep of the same format, bitwise (q, k, KV pool);
    // (b) distinct {t, h, w} rows vs a double CPU reference (q; rotated for q8h);
    // (c) rdelta: positions pos - rdelta for RoPE, KV row still pos;
    // (d) set_rpos writes the by-value table exactly.
    const int secs[3] = {4, 3, 3};  // pairs i % 3 == 1 (i < 9) take h, i % 3 == 2 (i < 9) take w
    auto pairPos = [&](int i, int pt, int ph, int pw) {
        const int sec = i % 3;
        return (sec == 1 && i < 3 * secs[1]) ? ph : (sec == 2 && i < 3 * secs[2]) ? pw : pt;
    };
    struct MV {
        const char* plain;
        const char* m;
        Fmt fmt;
        bool rot;
    };
    const MV mvs[] = {{"attn_prep", "attn_prep_m", Fmt::f16, false},
                      {"attn_prep_q8", "attn_prep_m_q8", Fmt::q8, false},
                      {"attn_prep_q8h", "attn_prep_m_q8h", Fmt::q8, true},
                      {"attn_prep_q8v", "attn_prep_m_q8v", Fmt::q8v, false},
                      {"attn_prep_q4", "attn_prep_m_q4", Fmt::q4, true}};
    // v0251-tiers B26-53 (a): the RoPE bound's own CPU self-test (kt_rope_bound.h; no GPU, no Ctx rng draw): the 0.2.5.1 gate
    // element and fp32 angles with powf 1 ulp high stay inside the bound, a wrong section / h-w swap / wrong pair / f16 output not
    for (const RopeBoundCase& bc : ropeBoundSelftest()) {
        Result r;
        r.name = "rope bound selftest " + bc.name + (bc.expect_pass ? ": inside the bound" : ": outside the bound");
        r.kind = Kind::exact;
        r.n = 1;
        r.pass = (bc.metric <= 1.0) == bc.expect_pass;
        r.mismatches = r.pass ? 0 : 1;
        r.note = "metric " + std::to_string(bc.metric) + " of the bound";
        c.rep.add(r);
    }
    for (const MV& mv : mvs) {
        auto fm = c.fnOpt(mv.m);
        auto fp = c.fnOpt(mv.plain);
        if (!fm || !fp) {
            c.rep.skip("attn", mv.m, "kernel not in this code object");
            continue;
        }
        const int n = 5;
        const float theta_scale = std::pow(1.0e7f, -2.0f / kRot), eps = 1e-6f;
        const std::vector<float> qf = c.randn(static_cast<std::size_t>(n) * kHeads * kQStride);
        const std::vector<float> kk = c.randn(static_cast<std::size_t>(n) * kRow), vv = c.randn(static_cast<std::size_t>(n) * kRow);
        const std::vector<float> qw = c.randu(kHd, 0.5f, 1.5f), kw = c.randu(kHd, 0.5f, 1.5f);
        std::vector<int> pos(static_cast<std::size_t>(n));
        for (int t = 0; t < n; ++t) pos[static_cast<std::size_t>(t)] = 254 + t;  // crosses a page
        Buf dqw(qw), dkw(kw), dpos(pos);
        std::vector<int> eq3;
        for (int t = 0; t < n; ++t) eq3.insert(eq3.end(), {pos[static_cast<std::size_t>(t)], pos[static_cast<std::size_t>(t)], pos[static_cast<std::size_t>(t)]});
        Buf deq3(eq3);
        // (a) plain vs MR with rpos == null and with equal triples
        Pool pa(c, mv.fmt), pb(c, mv.fmt), pc(c, mv.fmt);
        pb.ptab_h = pa.ptab_h;
        pb.ptab.up(pb.ptab_h);
        pc.ptab_h = pa.ptab_h;
        pc.ptab.up(pc.ptab_h);
        Buf qa(qf), ka(kk), va(vv), qb(qf), kb(kk), vb(vv), qc(qf), kc(kk), vc(vv);
        hip::launch(fp, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qa.p(), ka.p(), va.p(), dqw.p(), dkw.p(),
                    pa.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps);
        hip::launch(fm, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qb.p(), kb.p(), vb.p(), dqw.p(), dkw.p(),
                    pb.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps, DevPtr(0), 0, secs[0], secs[1], secs[2]);
        hip::launch(fm, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qc.p(), kc.p(), vc.p(), dqw.p(), dkw.p(),
                    pc.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps, deq3.p(), 0, secs[0], secs[1], secs[2]);
        c.sync();
        const std::size_t nqf = qf.size(), nk = kk.size();
        const auto q_a = qa.down<float>(nqf), q_b = qb.down<float>(nqf), q_c = qc.down<float>(nqf);
        const auto k_a = ka.down<float>(nk), k_b = kb.down<float>(nk), k_c = kc.down<float>(nk);
        const HostKv ha = download(pa), hb = download(pb), hc = download(pc);
        auto kvSame = [](const HostKv& x, const HostKv& y) {
            return x.k16 == y.k16 && x.v16 == y.v16 && x.k8 == y.k8 && x.v8 == y.v8 && x.ks == y.ks && x.vs == y.vs;
        };
        const bool same_b = std::memcmp(q_a.data(), q_b.data(), nqf * 4) == 0 && std::memcmp(k_a.data(), k_b.data(), nk * 4) == 0 && kvSame(ha, hb);
        const bool same_c = std::memcmp(q_a.data(), q_c.data(), nqf * 4) == 0 && std::memcmp(k_a.data(), k_c.data(), nk * 4) == 0 && kvSame(ha, hc);
        {
            Result r;
            r.name = std::string(mv.m) + " (equal positions: rpos null / equal triples) == " + mv.plain;
            r.kind = Kind::invariant;
            r.n = 2 * (nqf + nk);
            r.mismatches = (same_b ? 0 : 1) + (same_c ? 0 : 1);
            r.pass = same_b && same_c;
            c.rep.add(r);
        }
        // (b) distinct {t, h, w}: q vs CPU
        std::vector<int> rp;
        for (int t = 0; t < n; ++t) rp.insert(rp.end(), {100 + t, 100 + t + 3 * t, 100 + t + 7 * (t % 2)});
        Buf drp(rp), qd(qf), kd(kk), vd(vv);
        Pool pd(c, mv.fmt);
        hip::launch(fm, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qd.p(), kd.p(), vd.p(), dqw.p(), dkw.p(),
                    pd.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps, drp.p(), 0, secs[0], secs[1], secs[2]);
        c.sync();
        const auto got = qd.down<float>(nqf);
        std::vector<float> g2;
        std::vector<double> ref, sc;  // sc: kt_rope_bound.h scale of the non-rotated variants
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < kHeads; ++h) {
                const float* x = qf.data() + (static_cast<std::size_t>(t) * kHeads + h) * kQStride;
                std::vector<double> v(kHd);
                double ss = 0;
                for (int i = 0; i < kHd; ++i) ss += static_cast<double>(x[i]) * x[i];
                const double r = 1.0 / std::sqrt(ss / kHd + eps);
                for (int i = 0; i < kHd; ++i) v[static_cast<std::size_t>(i)] = x[i] * r * qw[static_cast<std::size_t>(i)];
                const std::vector<double> pre(v);  // the head just before the rotation
                for (int i = 0; i < kRot / 2; ++i) {
                    const int pi = pairPos(i, rp[3 * static_cast<std::size_t>(t)], rp[3 * static_cast<std::size_t>(t) + 1], rp[3 * static_cast<std::size_t>(t) + 2]);
                    const double th = pi * std::pow(static_cast<double>(theta_scale), i);
                    const double x0 = v[static_cast<std::size_t>(i)], x1 = v[static_cast<std::size_t>(i + kRot / 2)];
                    v[static_cast<std::size_t>(i)] = x0 * std::cos(th) - x1 * std::sin(th);
                    v[static_cast<std::size_t>(i + kRot / 2)] = x0 * std::sin(th) + x1 * std::cos(th);
                }
                if (mv.rot) {
                    for (int len = 1; len < kHd; len <<= 1)
                        for (int i = 0; i < kHd / 2; ++i) {
                            const int a = (i / len) * 2 * len + i % len, b = a + len;
                            const double p0 = v[static_cast<std::size_t>(a)], p1 = v[static_cast<std::size_t>(b)];
                            v[static_cast<std::size_t>(a)] = p0 + p1;
                            v[static_cast<std::size_t>(b)] = p0 - p1;
                        }
                    for (double& e : v) e /= std::sqrt(static_cast<double>(kHd));
                }
                std::vector<double> hs(kHd);
                if (!mv.rot) ropeBoundScale(pre.data(), v.data(), hs.data(), kHd, kRot);
                for (int i = 0; i < kHd; ++i) {
                    ref.push_back(v[static_cast<std::size_t>(i)]);
                    g2.push_back(got[(static_cast<std::size_t>(t) * kHeads + h) * kQStride + i]);
                    sc.push_back(hs[static_cast<std::size_t>(i)]);
                }
            }
        // the Walsh-Hadamard variants (_q8h, _q4) average the 64 angle errors (R9700 0.124, MC max 0.31): |ref| stays their scale
        if (mv.rot)
            c.rep.add(cmpTolRel(std::string(mv.m) + " q vs CPU (multi-section RoPE {t,h,w}, sections 4/3/3)", g2, ref, 1e-4, 1e-5));
        else
            c.rep.add(cmpTol(std::string(mv.m) + " q vs CPU (multi-section RoPE {t,h,w}, sections 4/3/3; pair scale)", g2, ref, sc,
                             kRopeRtol, kRopeAtol));
        // (c) rdelta: RoPE at pos - 37 (all sections), KV row pos: q == attn_prep at pos - 37
        if (!mv.rot) {
            std::vector<int> pos2(pos);
            for (int& p : pos2) p -= 37;
            Buf dpos2(pos2), qe(qf), ke(kk), ve(vv), qg(qf), kg(kk), vg(vv);
            Pool pe(c, mv.fmt), pg(c, mv.fmt);
            hip::launch(fm, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qe.p(), ke.p(), ve.p(), dqw.p(), dkw.p(),
                        pe.args(), dpos.p(), kHeads, kKv, kHd, kRot, theta_scale, eps, DevPtr(0), 37, secs[0], secs[1], secs[2]);
            hip::launch(fp, {kHeads + kKv, static_cast<unsigned>(n), 1}, {256, 1, 1}, 0, c.s, qg.p(), kg.p(), vg.p(), dqw.p(), dkw.p(),
                        pg.args(), dpos2.p(), kHeads, kKv, kHd, kRot, theta_scale, eps);
            c.sync();
            const bool same_e = qe.down<float>(nqf) == qg.down<float>(nqf) && ke.down<float>(nk) == kg.down<float>(nk);
            Result r;
            r.name = std::string(mv.m) + " (rdelta 37) q, k == " + mv.plain + " at pos - 37";
            r.kind = Kind::invariant;
            r.n = nqf + nk;
            r.mismatches = same_e ? 0 : 1;
            r.pass = same_e;
            c.rep.add(r);
        }
    }
    // ---- attn_prefill_wmma, long KV: random cache contents (f16 / q8 / q8v / q4) behind a shuffled
    // page table of a 17000-position context (9000 for q8v / q4 heads 3 / 6), KV heads 4 / 3 / 6,
    // query counts that are and are not multiples of the 128-query block, at the end of the context
    // (and from position 0): a few rows vs the CPU, and two head-range launches == one launch
    // (bitwise); decode (n 1): attn_split and attn_wsplit1 + attn_combine vs the CPU too
    for (Fmt fmt : {Fmt::f16, Fmt::q8, Fmt::q8v, Fmt::q4}) {
        if (!fmtOk(c, fmt)) continue;
        const std::string fs = fmtSuffix(fmt);
        const bool kq = kQ8(fmt), vq = vQ8(fmt), q4 = fmt == Fmt::q4;
        for (const int nkv : {4, 3, 6}) {
        const int Lk = c.quick ? 3000 : (nkv == 4 || fmt == Fmt::f16 || fmt == Fmt::q8) ? 17000 : 9000;
        const int pages = (Lk + wk::kKvPage - 1) / wk::kKvPage;
        const std::size_t prow = static_cast<std::size_t>(pages) * wk::kKvPage;
            const int grp = kHeads / nkv;
            const std::size_t rowel = static_cast<std::size_t>(nkv) * kHd, nel = prow * rowel;
            std::vector<int> pt(static_cast<std::size_t>(pages));
            std::iota(pt.begin(), pt.end(), 0);
            std::shuffle(pt.begin(), pt.end(), c.rng);
            std::vector<std::uint16_t> k16, v16, ks, vs;
            std::vector<std::int8_t> k8, v8;
            {
                // int values (q8: +-127 with scales 0.002..0.01; q4: -8..7 with 16x the scale)
                std::uniform_int_distribution<int> qd(q4 ? -8 : -127, q4 ? 7 : 127);
                std::uniform_real_distribution<float> sd(0.002f, 0.01f);
                const float sm = q4 ? 16.f : 1.f;
                const std::vector<float> kf = c.randn(nel, 0.7f), vf = c.randn(nel, 0.7f);
                for (int which = 0; which < 2; ++which) {
                    auto& q8v = which ? v8 : k8;
                    auto& h16 = which ? v16 : k16;
                    auto& sc = which ? vs : ks;
                    if (which ? vq : kq) {
                        q8v.resize(nel);
                        for (auto& x : q8v) x = static_cast<std::int8_t>(qd(c.rng));
                        sc.resize(nel / 32);
                        for (auto& x : sc) x = f2h(sd(c.rng) * sm * (which ? 0.5f : 1.f));
                    } else {
                        h16.resize(nel);
                        for (std::size_t i = 0; i < nel; ++i) h16[i] = f2h((which ? vf : kf)[i]);
                    }
                }
            }
            auto devq = [&](const std::vector<std::int8_t>& q) { return q4 ? Buf(pack4(q)) : Buf(q); };
            Buf dk = kq ? devq(k8) : Buf(k16), dv = vq ? devq(v8) : Buf(v16);
            Buf dks = kq ? Buf(ks) : Buf(16), dvs = vq ? Buf(vs) : Buf(16), dpt(pt);
            wk::KvArgs a{};
            a.k = dk.p();
            a.v = dv.p();
            a.ks = kq ? dks.p() : 0;
            a.vs = vq ? dvs.p() : 0;
            a.ptab = dpt.p();
            a.kvbase = 0;
            a.tab0 = 0;
            auto prw = [&](int p) { return static_cast<std::size_t>(pt[static_cast<std::size_t>(p / wk::kKvPage)]) * wk::kKvPage + p % wk::kKvPage; };
            auto kval = [&](const std::vector<std::uint16_t>& f, const std::vector<std::int8_t>& qv, const std::vector<std::uint16_t>& s,
                            std::size_t e) { return f.empty() ? static_cast<double>(h2f(d2h(static_cast<double>(qv[e]) * h2f(s[e >> 5])))) : h2f(f[e]); };
            struct Case {
                int n, p0;
            };
            for (const Case cs : {Case{1, Lk - 1}, Case{17, Lk - 17}, Case{301, Lk - 301}, Case{333, 0}, Case{130, Lk - 131}}) {
                const int n = cs.n, p0 = cs.p0;
                const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * kHeads * kQStride);
                Buf dq(qp), dpos(std::vector<int>{p0});
                const std::size_t on = static_cast<std::size_t>(n) * kHeads * kHd;
                Buf rb(on * 4), sb(on * 4);
                rb.fill(0x7f);
                sb.fill(0x7f);
                hip::launch(c.fn("attn_prefill_wmma" + fs), {cdiv(n, 128), static_cast<unsigned>(kHeads), 1}, {256, 1, 1}, 0, c.s, dq.p(), a,
                            rb.p(), kHeads, nkv, kQStride, dpos.p(), n, kScale, 0);
                for (int h0 : {0, kHeads / 2})
                    hip::launch(c.fn("attn_prefill_wmma" + fs), {cdiv(n, 128), kHeads / 2, 1}, {256, 1, 1}, 0, c.s, dq.p(), a, sb.p(), kHeads,
                                nkv, kQStride, dpos.p(), n, kScale, h0);
                c.sync();
                const auto got = rb.down<float>(on);
                const std::string where = " (long KV, group " + std::to_string(grp) + ", n " + std::to_string(n) + " at " + std::to_string(p0) + ")";
                c.rep.add(cmpExact("attn_prefill_wmma" + fs + " head-split launches == one" + where, sb.down<float>(on), got, Kind::invariant));
                // q8 / q8h prefill (Q8P): kv_dq_rows (keys 0 .. p0 + n - 1 into contiguous f16 rows) +
                // the f16 attn_kg on them == attn_prefill_wmma_q8 bitwise (one and two head-range launches)
                if (fmt == Fmt::q8) {
                    if (const auto fdq = c.fnOpt("kv_dq_rows")) {
                        const int rows = p0 + n, rel = nkv * kHd;
                        Buf k16(static_cast<std::size_t>(rows) * rel * 2), v16(static_cast<std::size_t>(rows) * rel * 2);
                        std::vector<int> idt(static_cast<std::size_t>(rows / wk::kKvPage + 1));
                        std::iota(idt.begin(), idt.end(), 0);
                        Buf did(idt);
                        hip::launch(fdq, {static_cast<unsigned>(cdiv(static_cast<long long>(rows) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a, k16.p(),
                                    v16.p(), rows, rel);
                        wk::KvArgs f{};
                        f.k = k16.p();
                        f.v = v16.p();
                        f.ptab = did.p();
                        for (const auto& [name, np] : {std::pair{"attn_kg6", 6}, std::pair{"attn_kg4", 4}, std::pair{"attn_kg2", 2},
                                                       // v0252-c1port (C1): the variants on the dequantized rows (Q8P)
                                                       std::pair{"attn_kgv6", 6}, std::pair{"attn_kgv4", 4}, std::pair{"attn_kgv2", 2},
                                                       std::pair{"attn_kgk6", 6}, std::pair{"attn_kgk4", 4}, std::pair{"attn_kgk2", 2}}) {
                            const auto fk = c.fnOpt(name);
                            if (!fk || grp % np != 0) continue;
                            for (const int split : {1, 2}) {
                                const int hp = kHeads / split;
                                if (hp % np != 0) continue;
                                Buf ob(on * 4);
                                ob.fill(0x7f);
                                for (int h0 = 0; h0 < kHeads; h0 += hp)
                                    hip::launch(fk, {cdiv(n, 16), static_cast<unsigned>(hp / np), 1}, {static_cast<unsigned>(64 * np), 1, 1}, 0, c.s, dq.p(),
                                                f, ob.p(), kHeads, nkv, kQStride, dpos.p(), n, kScale, h0);
                                c.sync();
                                c.rep.add(cmpExact(std::string("kv_dq_rows + ") + name + " == attn_prefill_wmma_q8" + (split > 1 ? " (2 head-range launches)" : "") + where,
                                                   ob.down<float>(on), got, Kind::invariant));
                            }
                        }
                    }
                }
                // FC-1c: kv_dq_rows_r[_q4] + attn_kgs over key ranges (the softmax state carried in st_ml / the
                // output) == kv_dq_rows_r of all keys + one f16 attn_kg, bitwise (q8 and q4; ranges of 4096 and
                // 1024 keys and the whole context); q4: also vs the CPU below
                std::vector<float> seg_out;
                if (fmt == Fmt::q8 || q4) {
                    const auto fdr = c.fnOpt(q4 ? "kv_dq_rows_r_q4" : "kv_dq_rows_r");
                    if (fdr) {
                        const int rows = p0 + n, rel = nkv * kHd;
                        Buf k16(static_cast<std::size_t>(rows) * rel * 2), v16(static_cast<std::size_t>(rows) * rel * 2);
                        std::vector<int> idt(static_cast<std::size_t>(rows / wk::kKvPage + 1));
                        std::iota(idt.begin(), idt.end(), 0);
                        Buf did(idt), st(static_cast<std::size_t>(n) * kHeads * 2 * 4);
                        hip::launch(fdr, {static_cast<unsigned>(cdiv(static_cast<long long>(rows) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a, k16.p(),
                                    v16.p(), 0, rows, rel);
                        for (const auto& [name, np] : {std::pair{"6", 6}, std::pair{"4", 4}, std::pair{"2", 2}}) {
                            const auto fk = c.fnOpt(std::string("attn_kg") + name), fks = c.fnOpt(std::string("attn_kgs") + name);
                            if (!fk || !fks || grp % np != 0 || (kHeads / 2) % np != 0) continue;
                            wk::KvArgs f{};
                            f.k = k16.p();
                            f.v = v16.p();
                            f.ptab = did.p();
                            Buf ref(on * 4);
                            ref.fill(0x7f);
                            hip::launch(fk, {cdiv(n, 16), static_cast<unsigned>(kHeads / np), 1}, {static_cast<unsigned>(64 * np), 1, 1}, 0, c.s, dq.p(), f,
                                        ref.p(), kHeads, nkv, kQStride, dpos.p(), n, kScale, 0);
                            c.sync();
                            const auto refv = ref.down<float>(on);
                            for (const int seg : {4096, 1024, 1 << 20}) {
                                Buf sk(static_cast<std::size_t>(std::min(seg, rows)) * rel * 2), sv(static_cast<std::size_t>(std::min(seg, rows)) * rel * 2);
                                Buf ob(on * 4);
                                ob.fill(0x7f);
                                for (int r0 = 0; r0 < rows; r0 += seg) {
                                    const int r1 = std::min(rows, r0 + seg), nr = r1 - r0;
                                    hip::launch(fdr, {static_cast<unsigned>(cdiv(static_cast<long long>(nr) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a,
                                                sk.p(), sv.p(), r0, nr, rel);
                                    wk::KvArgs g{};
                                    g.k = sk.p() - static_cast<DevPtr>(r0) * rel * 2;
                                    g.v = sv.p() - static_cast<DevPtr>(r0) * rel * 2;
                                    g.ptab = did.p();
                                    for (int h0 = 0; h0 < kHeads; h0 += kHeads / 2)  // two head-range launches
                                        hip::launch(fks, {cdiv(n, 16), static_cast<unsigned>(kHeads / 2 / np), 1}, {static_cast<unsigned>(64 * np), 1, 1}, 0,
                                                    c.s, dq.p(), g, ob.p(), kHeads, nkv, kQStride, dpos.p(), n, kScale, h0, r0, r1, st.p());
                                }
                                c.sync();
                                const auto sgv = ob.down<float>(on);
                                c.rep.add(cmpExact(std::string("attn_kgs") + name + " key ranges of " + std::to_string(std::min(seg, rows)) + " (" + fmtName(fmt) +
                                                       ") == attn_kg" + name + " over all keys" + where,
                                                   sgv, refv, Kind::invariant));
                                if (seg == 4096 && seg_out.empty()) seg_out = sgv;
                            }
                        }
                    }
                }
                // KG-3 (gfx1151): kv_dq_rows[_r][_q4] + the f16 attn_prefill_wmma (one and two head-range
                // launches) and attn_prefill_wmma_s over key ranges of 4096, 1024 and all keys (softmax state
                // carried in st_ml / the output) == attn_prefill_wmma_q8 / _q4 on the cache, bitwise
                if (fmt == Fmt::q8 || q4) {
                    const auto fdr = c.fnOpt(q4 ? "kv_dq_rows_r_q4" : "kv_dq_rows_r"), fpw = c.fnOpt("attn_prefill_wmma"),
                               fps = c.fnOpt("attn_prefill_wmma_s");
                    if (fdr && fpw && fps) {
                        const int rows = p0 + n, rel = nkv * kHd;
                        std::vector<int> idt(static_cast<std::size_t>(rows / wk::kKvPage + 1));
                        std::iota(idt.begin(), idt.end(), 0);
                        Buf did(idt), st(static_cast<std::size_t>(n) * kHeads * 2 * 4);
                        const std::string fn = fmtName(fmt);
                        {
                            Buf k16(static_cast<std::size_t>(rows) * rel * 2), v16(static_cast<std::size_t>(rows) * rel * 2);
                            if (const auto fdq = q4 ? hip::Function{} : c.fnOpt("kv_dq_rows"))
                                hip::launch(fdq, {static_cast<unsigned>(cdiv(static_cast<long long>(rows) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a,
                                            k16.p(), v16.p(), rows, rel);
                            else
                                hip::launch(fdr, {static_cast<unsigned>(cdiv(static_cast<long long>(rows) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a,
                                            k16.p(), v16.p(), 0, rows, rel);
                            wk::KvArgs f{};
                            f.k = k16.p();
                            f.v = v16.p();
                            f.ptab = did.p();
                            for (const int split : {1, 2}) {
                                const int hp = kHeads / split;
                                Buf ob(on * 4);
                                ob.fill(0x7f);
                                for (int h0 = 0; h0 < kHeads; h0 += hp)
                                    hip::launch(fpw, {cdiv(n, 128), static_cast<unsigned>(hp), 1}, {256, 1, 1}, 0, c.s, dq.p(), f, ob.p(), kHeads, nkv,
                                                kQStride, dpos.p(), n, kScale, h0);
                                c.sync();
                                c.rep.add(cmpExact(std::string(q4 ? "kv_dq_rows_r_q4" : "kv_dq_rows") + " + attn_prefill_wmma == attn_prefill_wmma" + fs +
                                                       (split > 1 ? " (2 head-range launches)" : "") + where,
                                                   ob.down<float>(on), got, Kind::invariant));
                            }
                        }
                        for (const int seg : {4096, 1024, 1 << 20}) {
                            Buf sk(static_cast<std::size_t>(std::min(seg, rows)) * rel * 2), sv(static_cast<std::size_t>(std::min(seg, rows)) * rel * 2);
                            Buf ob(on * 4);
                            ob.fill(0x7f);
                            for (int r0 = 0; r0 < rows; r0 += seg) {
                                const int r1 = std::min(rows, r0 + seg), nr = r1 - r0;
                                hip::launch(fdr, {static_cast<unsigned>(cdiv(static_cast<long long>(nr) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a, sk.p(),
                                            sv.p(), r0, nr, rel);
                                wk::KvArgs g{};
                                g.k = sk.p() - static_cast<DevPtr>(r0) * rel * 2;
                                g.v = sv.p() - static_cast<DevPtr>(r0) * rel * 2;
                                g.ptab = did.p();
                                for (int h0 = 0; h0 < kHeads; h0 += kHeads / 2)  // two head-range launches
                                    hip::launch(fps, {cdiv(n, 128), static_cast<unsigned>(kHeads / 2), 1}, {256, 1, 1}, 0, c.s, dq.p(), g, ob.p(), kHeads, nkv,
                                                kQStride, dpos.p(), n, kScale, h0, r0, r1, st.p());
                            }
                            c.sync();
                            const auto sgv = ob.down<float>(on);
                            c.rep.add(cmpExact("attn_prefill_wmma_s key ranges of " + std::to_string(std::min(seg, rows)) + " (" + fn + ") == attn_prefill_wmma" +
                                                   fs + where,
                                               sgv, got, Kind::invariant));
                            if (seg == 4096 && seg_out.empty()) seg_out = sgv;
                        }
                    }
                }
                // CPU reference: first and last query
                std::vector<int> rows = {0, n - 1};
                if (n == 1) rows = {0};
                std::vector<double> ro, rsc;
                std::vector<float> gp;
                for (int t : rows) {
                    const int npos = p0 + t + 1;
                    for (int hh = 0; hh < kHeads; ++hh) {
                        const int kvh = hh / grp;
                        const float* qv = qp.data() + (static_cast<std::size_t>(t) * kHeads + hh) * kQStride;
                        std::vector<double> s(static_cast<std::size_t>(npos));
                        double mm = -INFINITY;
                        for (int pp = 0; pp < npos; ++pp) {
                            const std::size_t base = prw(pp) * rowel + static_cast<std::size_t>(kvh) * kHd;
                            double d = 0;
                            for (int i = 0; i < kHd; ++i) d += static_cast<double>(qv[i]) * kval(k16, k8, ks, base + i);
                            s[static_cast<std::size_t>(pp)] = d * kScale;
                            mm = std::max(mm, s[static_cast<std::size_t>(pp)]);
                        }
                        double ll = 0;
                        for (auto& x : s) {
                            x = std::exp(x - mm);
                            ll += x;
                        }
                        std::vector<double> o(kHd, 0.0), aa(kHd, 0.0);
                        for (int pp = 0; pp < npos; ++pp) {
                            const std::size_t base = prw(pp) * rowel + static_cast<std::size_t>(kvh) * kHd;
                            for (int dd = 0; dd < kHd; ++dd) {
                                const double vv = kval(v16, v8, vs, base + dd);
                                o[static_cast<std::size_t>(dd)] += s[static_cast<std::size_t>(pp)] * vv;
                                aa[static_cast<std::size_t>(dd)] += s[static_cast<std::size_t>(pp)] * std::fabs(vv);
                            }
                        }
                        for (int dd = 0; dd < kHd; ++dd) {
                            const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(qv[kHd + dd])));
                            ro.push_back(o[static_cast<std::size_t>(dd)] / ll * g);
                            rsc.push_back(aa[static_cast<std::size_t>(dd)] / ll * g);
                            gp.push_back(got[(static_cast<std::size_t>(t) * kHeads + hh) * kHd + dd]);
                        }
                    }
                }
                c.rep.add(cmpTol("attn_prefill_wmma" + fs + " vs CPU (" + std::to_string(rows.size()) + " queries)" + where, gp, ro, rsc, 1e-2, 1e-4));
                if (!seg_out.empty()) {
                    std::vector<float> sp;
                    for (int t : rows)
                        sp.insert(sp.end(), seg_out.begin() + static_cast<std::ptrdiff_t>(t) * kHeads * kHd,
                                  seg_out.begin() + static_cast<std::ptrdiff_t>(t + 1) * kHeads * kHd);
                    c.rep.add(cmpTol(std::string("kv_dq_rows_r + ") + (c.fnOpt("attn_prefill_wmma_s") ? "attn_prefill_wmma_s (" : "attn_kgs (") + fmtName(fmt) + ", 4096-key ranges) vs CPU" + where, sp, ro, rsc, 1e-2, 1e-4));
                }
                if (n != 1) continue;
                // decode at the end of the long context: attn_split / attn_wsplit1 + attn_combine vs the same CPU rows
                const int ns = std::min<int>(wk::kFdMaxSplits, static_cast<int>(cdiv(Lk, wk::kFdChunk)));
                Buf ml(static_cast<std::size_t>(ns) * kHeads * 2 * 4), acc(static_cast<std::size_t>(ns) * kHeads * kHd * 4), dps(std::vector<int>{p0});
                for (int kind = 0; kind < 3; ++kind) {
                    static const char* const kNames[3] = {"attn_split", "attn_wsplit1", "attn_dq4"};
                    if (kind == 2 && !q4) continue;
                    const auto f = c.fnOpt(kind == 2 ? std::string(kNames[2]) : kNames[kind] + fs);
                    if (!f) continue;
                    if (kind == 0) {
                        hip::launch(f, {static_cast<unsigned>(nkv), static_cast<unsigned>(ns), 1}, {256, 1, 1}, 0, c.s, dq.p(), a, ml.p(), acc.p(), kHeads,
                                    nkv, kHd, kQStride, dps.p(), kScale, 1, DevPtr{0});
                    } else {
                        wk::AwGroups g1;
                        g1.first[0] = 0;
                        g1.count[0] = 1;
                        hip::launch(f, {static_cast<unsigned>(nkv), static_cast<unsigned>(ns), 1}, {kind == 2 ? 256u : 128u, 1, 1}, 0, c.s, dq.p(), a,
                                    ml.p(), acc.p(), kHeads, nkv, kQStride, dps.p(), kScale, DevPtr{0}, g1);
                    }
                    Buf out(on * 4);
                    hip::launch(c.k.attn_combine, {kHeads, 1, 1}, {256, 1, 1}, 0, c.s, ml.p(), acc.p(), dq.p(), out.p(), kHeads, kHd, kQStride, ns);
                    c.sync();
                    c.rep.add(cmpTol(std::string(kNames[kind]) + (kind == 2 ? "" : fs) + " + combine vs CPU" + where, out.down<float>(on), ro, rsc,
                                     1e-2, 1e-4));
                }
            }
        }
    }
    if (auto fr = c.fnOpt("set_rpos")) {
        struct Rpos16 {
            int v[48];
            static bool launchPtrWord(std::uint32_t) { return false; }  // positions only (launch-log digest)
        } tab{};
        for (int i = 0; i < 48; ++i) tab.v[i] = 1000 * i - 7;
        for (int n : {1, 7, 16}) {
            Buf d(static_cast<std::size_t>(48) * 4);
            d.fill(0xab);
            hip::launch(fr, {1, 1, 1}, {64, 1, 1}, 0, c.s, d.p(), tab, n);
            c.sync();
            const auto got = d.down<int>(48);
            std::vector<int> ref(48);
            std::memset(ref.data(), 0xab, 48 * 4);
            for (int i = 0; i < 3 * n; ++i) ref[static_cast<std::size_t>(i)] = tab.v[i];
            c.rep.add(cmpExact("set_rpos n=" + std::to_string(n) + " (3n words, the rest untouched)", got, ref));
        }
    } else {
        c.rep.skip("attn", "set_rpos", "kernel not in this code object");
    }
}

// "attndq4": attn_dq4 long-context / 256-split checks (FIX-K97, see dq4Long)
void testAttnDq4(Ctx& c) {
    c.rep.family = "attndq4";
    dq4Long(c);
}

// v0252-c1acc (REVIEW-v0252-c1 AO-2), family "attnkgl" (on request: --only attnkgl): the C1 variants bit for bit at
// product lengths and the product head counts. Shapes: Ornith-1.5-35B-A3B 16 / 2 heads (group 8, NP 4) and Swift-1.5
// 27B 24 / 4 (group 6, NP 6); L = 32768 and 131072 keys (WHIRL_KT_KGL_L overrides, --quick 32768 only); queries: the
// last full 4096-row chunk (pos0 = L - 4096: a multi-chunk prefill's last forward) and 301 rows at the end (partial
// tiles). Paths, each in one launch and in two head-range launches (the host's TDR split):
//   * f16: a random f16 cache behind a shuffled page table; attn_kg<np>, attn_kgv<np>, attn_kgk<np> == attn_prefill_wmma
//     (the reference every attn_kg kernel is bit-identical to; precise golden is recorded on it);
//   * Q8P: a random q8 cache, kv_dq_rows of keys 0 .. pos0 + n - 1 into contiguous f16 rows, then attn_kg<np> (attn_kgf),
//     attn_kgv<np>, attn_kgk<np> on the rows == attn_prefill_wmma_q8 on the cache (Swift balance q8h, Ornith WHIRL_KV=q8).
//   * Q4P (v0252-m0a, M0-A): a random q4 cache, kv_dq_rows_r_q4 into contiguous rows, attn_kgk<np> (1 and 2 launches) and
//     attn_kg<np> == attn_kgs<np> over one key range [0, rows) (the fast prefill today; candidate A routes it to attn_kgk);
//     WHIRL_KT_KGL_PERTURB=1 is the RED control (candidate scale +1 ulp: these rows must fail).
// WHIRL_KT_KGL_PATHS (comma list of f16, q8p, q4p; default all) picks the paths.
// A kernel missing from the code object (gfx1151) is a skip row. The AO-4 mutation object (WHIRL_KGK_INJECT=1, loaded
// through WHIRL_KT_CODE_OBJECT) must fail the attn_kgk rows here and in "attn".
void testAttnKgLong(Ctx& c) {
    c.rep.family = "attnkgl";
    if (!c.fnOpt("attn_kg4") && !c.fnOpt("attn_kg6")) {
        c.rep.skip("attnkgl", "attn_kg family", "not in this code object (gfx1151)");
        return;
    }
    std::vector<int> lens = {32768, 131072};
    if (c.quick) lens = {32768};
    if (const char* e = std::getenv("WHIRL_KT_KGL_L")) lens = {std::atoi(e)};
    // v0252-m0a: WHIRL_KT_KGL_PATHS = comma list of f16, q8p, q4p (default all three)
    const std::string kgl_paths = std::getenv("WHIRL_KT_KGL_PATHS") ? std::string(",") + std::getenv("WHIRL_KT_KGL_PATHS") + "," : std::string(",f16,q8p,q4p,");
    auto pathOn = [&](const char* p) { return kgl_paths.find(std::string(",") + p + ",") != std::string::npos; };
    struct Shape {
        int heads, nkv, np;
        const char* model;
    };
    const float scale = 1.0f / 16.0f;
    for (const Shape sh : {Shape{16, 2, 4, "Ornith"}, Shape{24, 4, 6, "Swift"}}) {
        const std::string s = std::to_string(sh.np);
        const int rel = sh.nkv * kHd;
        for (const int L : lens) {
            const int pages = (L + wk::kKvPage - 1) / wk::kKvPage;
            const std::size_t prow = static_cast<std::size_t>(pages) * wk::kKvPage, nel = prow * static_cast<std::size_t>(rel);
            std::vector<int> pt(static_cast<std::size_t>(pages)), idt(static_cast<std::size_t>(pages) + 1);
            std::iota(pt.begin(), pt.end(), 0);
            std::shuffle(pt.begin(), pt.end(), c.rng);
            std::iota(idt.begin(), idt.end(), 0);
            Buf dpt(pt), did(idt);
            Buf dk16, dv16, dk8, dv8, dks, dvs;
            {
                std::vector<std::uint16_t> h(nel);
                for (int which = 0; which < 2; ++which) {
                    const std::vector<float> f = c.randn(nel, 0.5f);
                    for (std::size_t i = 0; i < nel; ++i) h[i] = f2h(f[i]);
                    (which ? dv16 : dk16) = Buf(h);
                }
                std::vector<std::int8_t> q8(nel);
                std::uniform_int_distribution<int> qd(-127, 127);
                std::uniform_real_distribution<float> sd(0.002f, 0.01f);
                std::vector<std::uint16_t> sc(nel / 32);
                for (int which = 0; which < 2; ++which) {
                    for (auto& x : q8) x = static_cast<std::int8_t>(qd(c.rng));
                    for (auto& x : sc) x = f2h(sd(c.rng) * (which ? 0.5f : 1.f));
                    (which ? dv8 : dk8) = Buf(q8);
                    (which ? dvs : dks) = Buf(sc);
                }
            }
            wk::KvArgs af{}, a8{};
            af.k = dk16.p();
            af.v = dv16.p();
            af.ptab = dpt.p();
            a8.k = dk8.p();
            a8.v = dv8.p();
            a8.ks = dks.p();
            a8.vs = dvs.p();
            a8.ptab = dpt.p();
            // v0252-m0a: a random q4 cache (nibbles, scales 0.02..0.1) behind the same shuffled page table (the Q4P path below)
            Buf dk4, dv4, dk4s, dv4s;
            wk::KvArgs a4{};
            if (pathOn("q4p")) {
                std::vector<std::uint8_t> b4(nel / 2);
                std::vector<std::uint16_t> sc(nel / 32);
                std::uniform_real_distribution<float> sd(0.02f, 0.1f);
                for (int which = 0; which < 2; ++which) {
                    for (auto& x : b4) x = static_cast<std::uint8_t>(c.rng());
                    for (auto& x : sc) x = f2h(sd(c.rng));
                    (which ? dv4 : dk4) = Buf(b4);
                    (which ? dv4s : dk4s) = Buf(sc);
                }
                a4.k = dk4.p();
                a4.v = dv4.p();
                a4.ks = dk4s.p();
                a4.vs = dv4s.p();
                a4.ptab = dpt.p();
            }
            struct Case {
                int n, p0;
            };
            for (const Case cs : {Case{4096, L - 4096}, Case{301, L - 301}}) {
                const int n = cs.n, p0 = cs.p0, rows = p0 + n;
                const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * sh.heads * kQStride);
                Buf dq(qp), dpos(std::vector<int>{p0});
                const std::size_t on = static_cast<std::size_t>(n) * sh.heads * kHd;
                const std::string where = std::string(" (") + sh.model + " " + std::to_string(sh.heads) + "/" + std::to_string(sh.nkv) + ", L " +
                                          std::to_string(L) + ", n " + std::to_string(n) + " at " + std::to_string(p0) + ")";
                for (const bool q8p : {false, true}) {
                    if (!pathOn(q8p ? "q8p" : "f16")) continue;  // v0252-m0a: WHIRL_KT_KGL_PATHS
                    const auto fref = c.fnOpt(q8p ? "attn_prefill_wmma_q8" : "attn_prefill_wmma");
                    const auto fdq = c.fnOpt("kv_dq_rows");
                    if (!fref || (q8p && !fdq)) {
                        c.rep.skip("attnkgl", std::string(q8p ? "Q8P" : "f16") + where, "reference kernel not in this code object");
                        continue;
                    }
                    Buf ref(on * 4);
                    ref.fill(0x7f);
                    hip::launch(fref, {cdiv(n, 128), static_cast<unsigned>(sh.heads), 1}, {256, 1, 1}, 0, c.s, dq.p(), q8p ? a8 : af, ref.p(), sh.heads,
                                sh.nkv, kQStride, dpos.p(), n, scale, 0);
                    c.sync();
                    const auto want = ref.down<float>(on);
                    // Q8P: the dequantized rows (contiguous, identity page table), as ops::chooseAttnPrefill's dq_rows step
                    Buf rk(q8p ? static_cast<std::size_t>(rows) * rel * 2 : 16), rv(q8p ? static_cast<std::size_t>(rows) * rel * 2 : 16);
                    wk::KvArgs ar{};
                    if (q8p) {
                        hip::launch(fdq, {static_cast<unsigned>(cdiv(static_cast<long long>(rows) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a8, rk.p(),
                                    rv.p(), rows, rel);
                        ar.k = rk.p();
                        ar.v = rv.p();
                        ar.ptab = did.p();
                    }
                    const std::string base = "attn_kg";  // Q8P: the f16 attn_kg<np> on the rows (the host loads it as attn_kgf<np>)
                    for (const std::string& name : {base + s, "attn_kgv" + s, "attn_kgk" + s}) {
                        const auto fk = c.fnOpt(name);
                        if (!fk) {
                            c.rep.skip("attnkgl", name + where, "not in this code object");
                            continue;
                        }
                        for (const int split : {1, 2}) {
                            const int hp = sh.heads / split;
                            Buf ob(on * 4);
                            ob.fill(0x7f);
                            for (int h0 = 0; h0 < sh.heads; h0 += hp)
                                hip::launch(fk, {cdiv(n, 16), static_cast<unsigned>(hp / sh.np), 1}, {static_cast<unsigned>(64 * sh.np), 1, 1}, 0, c.s,
                                            dq.p(), q8p ? ar : af, ob.p(), sh.heads, sh.nkv, kQStride, dpos.p(), n, scale, h0);
                            c.sync();
                            c.rep.add(cmpExact((q8p ? "kv_dq_rows + " : "") + name + " == " + (q8p ? "attn_prefill_wmma_q8" : "attn_prefill_wmma") +
                                                   (split > 1 ? " (2 head-range launches)" : "") + where,
                                               ob.down<float>(on), want, Kind::invariant));
                        }
                    }
                }
                // v0252-m0a (PLAN V1-57, DISCOVERY v0252-r97fast §2 A / §4 M0-A): Q4P = the R9700 fast (q4 KV) prefill input.
                // kv_dq_rows_r_q4 of keys 0 .. rows - 1 into contiguous f16 rows (identity page table), then today's FC-1c launch
                // with every key in one range (attn_kgs<np>, kb0 = 0, kb1 = rows; the reference) vs candidate A's launch on the
                // same rows: attn_kgk<np> (one and two head-range launches) and attn_kg<np> (kernels_abi.h: one-range attn_kgs ==
                // attn_kg). Bitwise. WHIRL_KT_KGL_PERTURB=1 (RED control only) runs the candidates with the softmax scale one
                // float ulp up, so these rows must FAIL: proof that the comparison sees a 1-ulp input change.
                if (pathOn("q4p")) {
                    const auto f4 = c.fnOpt("kv_dq_rows_r_q4");
                    const auto fks = c.fnOpt("attn_kgs" + s);
                    if (!f4 || !fks) {
                        c.rep.skip("attnkgl", "Q4P attn_kgs" + s + where, "kv_dq_rows_r_q4 / attn_kgs not in this code object");
                    } else {
                        Buf rk(static_cast<std::size_t>(rows) * rel * 2), rv(static_cast<std::size_t>(rows) * rel * 2);
                        hip::launch(f4, {static_cast<unsigned>(cdiv(static_cast<long long>(rows) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, a4, rk.p(),
                                    rv.p(), 0, rows, rel);
                        wk::KvArgs ar{};
                        ar.k = rk.p();
                        ar.v = rv.p();
                        ar.ptab = did.p();
                        Buf st(static_cast<std::size_t>(n) * sh.heads * 2 * 4);
                        Buf ref(on * 4);
                        ref.fill(0x7f);
                        hip::launch(fks, {cdiv(n, 16), static_cast<unsigned>(sh.heads / sh.np), 1}, {static_cast<unsigned>(64 * sh.np), 1, 1}, 0, c.s, dq.p(),
                                    ar, ref.p(), sh.heads, sh.nkv, kQStride, dpos.p(), n, scale, 0, 0, rows, st.p());
                        c.sync();
                        const auto want = ref.down<float>(on);
                        const bool perturb = std::getenv("WHIRL_KT_KGL_PERTURB") != nullptr;
                        const float csc = perturb ? std::nextafter(scale, 1.0f) : scale;
                        for (const std::string& name : {"attn_kgk" + s, "attn_kg" + s}) {
                            const auto fk = c.fnOpt(name);
                            if (!fk) {
                                c.rep.skip("attnkgl", "Q4P " + name + where, "not in this code object");
                                continue;
                            }
                            for (const int split : {1, 2}) {
                                if (split > 1 && name.rfind("attn_kgk", 0) != 0) continue;  // attn_kg: one launch (the ABI claim)
                                const int hp = sh.heads / split;
                                Buf ob(on * 4);
                                ob.fill(0x7f);
                                for (int h0 = 0; h0 < sh.heads; h0 += hp)
                                    hip::launch(fk, {cdiv(n, 16), static_cast<unsigned>(hp / sh.np), 1}, {static_cast<unsigned>(64 * sh.np), 1, 1}, 0, c.s,
                                                dq.p(), ar, ob.p(), sh.heads, sh.nkv, kQStride, dpos.p(), n, csc, h0);
                                c.sync();
                                c.rep.add(cmpExact("kv_dq_rows_r_q4 + " + name + (split > 1 ? " (2 head-range launches)" : "") + " == attn_kgs" + s +
                                                       " one key range [0, " + std::to_string(rows) + ") (Q4P, fast)" +
                                                       (perturb ? " [RED control: candidate scale +1 ulp, must FAIL]" : "") + where,
                                                   ob.down<float>(on), want, Kind::invariant));
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace kt
