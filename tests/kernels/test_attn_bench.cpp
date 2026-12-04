// whirl-kernel-test family "attnbench" (only with --only attnbench): decode attention timing
// at long contexts (q4 / f16 KV, Ornith 16/2 and Qwen3.8-27B 24/4 head shapes).
// SPDX-License-Identifier: Apache-2.0
// Times attn_wsplit1 (f16), attn_wsplit1_q4 and attn_dq4 (gfx1151 q4 decode kernel) for one
// decode query at the end of the context, prints us / effective KV GB/s, and the largest
// difference of attn_dq4 vs attn_wsplit1_q4 after attn_combine (both lossy vs the CPU in
// different ways; the CPU tolerance tests are in test_attn.cpp).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <thread>

#include "kt.h"
#include "kt_sx_arm.h"

namespace kt {

// v0252-c1acc (AO-1): one bitwise row of the prefill bench as a check (kt Report), so a mismatch fails the family
static void benchBitRow(Ctx& c, const std::string& what, int heads, int nkv, int L, int rd, std::size_t bad, std::size_t n) {
    Result r;
    r.family = "attnbench";
    r.name = "prefill bench " + what + " (heads " + std::to_string(heads) + " / kv " + std::to_string(nkv) + ", L " + std::to_string(L) +
             ", round " + std::to_string(rd + 1) + ")";
    r.kind = Kind::invariant;
    r.n = n;
    r.mismatches = bad;
    r.pass = bad == 0;
    c.rep.add(r);
}

// WHIRL_KT_BENCH_PREFILL=1: prefill attention timing instead (Q8P): n = 4096 queries at the end of
// L keys (WHIRL_KT_BENCH_L, default 32768 and 131072), 24 / 4 heads, attn_kg6 for f16 / q8v / q8 KV
// (plus WHIRL_KT_BENCH_KERNELS, comma-separated "name:fmt" with fmt f16|q8|q8v, NP 6 grid).
// v0252-c11 (C11): WHIRL_KT_BENCH_HEADS / WHIRL_KT_BENCH_NKV set the head shape (default 24 / 4; Ornith 16 / 2 for the
// NP 4 vs NP 8 bench, e.g. WHIRL_KT_BENCH_KERNELS=attn_kg4:f16:4:1,attn_kg8:f16:8:1); a kernel whose NP does not divide
// the GQA group (or the heads) is skipped with a line; f16 outputs are compared bitwise with the first f16 kernel's.
// v0252-c1acc (REVIEW-v0252-c1 AO-1): the f16 cache (fmt "f16") is its own random buffer pair (N(0, 0.5) f16, as
// llama.cpp test-backend-ops initializes every tensor with random data before timing), never written by any kernel,
// so every f16 kernel reads the same contents; before, dk16 / dv16 were the constant 0x3030 until the first "dq" kernel
// overwrote them with dequantized random rows (f16 rows after a dq row read other data than the first). "dq" keeps its
// own scratch. WHIRL_KT_BENCH_ROUNDS (default 2): every round times every kernel, odd rounds in the reverse order; each
// bitwise line is also a check (Result), so the family reports pass / fail.
// v0252-m0a (M0-A): fmt "dqr" (one random q4-derived dq-row set per L, all keys in one range; see below) and
// WHIRL_KT_BENCH_NODEF=1 (drop the default kernel list), e.g. Ornith: WHIRL_KT_BENCH_HEADS=16 WHIRL_KT_BENCH_NKV=2
// WHIRL_KT_BENCH_KERNELS=attn_kgs4:dqr:4:1,attn_kgk4:dqr:4:1 -> "M0A L .. NP 4" ratio lines.
static void benchPrefill(Ctx& c) {
    const int hd = 256, qstride = 2 * hd, n = 4096;
    const int heads = std::getenv("WHIRL_KT_BENCH_HEADS") ? std::atoi(std::getenv("WHIRL_KT_BENCH_HEADS")) : 24;
    const int nkv = std::getenv("WHIRL_KT_BENCH_NKV") ? std::atoi(std::getenv("WHIRL_KT_BENCH_NKV")) : 4;
    if (heads <= 0 || nkv <= 0 || heads % nkv != 0) {
        std::printf("   prefill: WHIRL_KT_BENCH_HEADS %d / WHIRL_KT_BENCH_NKV %d is not a GQA shape\n", heads, nkv);
        return;
    }
    std::printf("   prefill heads %d / kv %d (group %d)\n", heads, nkv, heads / nkv);
    const int rounds = std::getenv("WHIRL_KT_BENCH_ROUNDS") ? std::max(1, std::atoi(std::getenv("WHIRL_KT_BENCH_ROUNDS"))) : 2;
    const float scale = 1.0f / 16.0f;
    std::vector<int> lens = {32768, 131072};
    if (const char* e = std::getenv("WHIRL_KT_BENCH_L")) lens = {std::atoi(e)};
    struct K {
        std::string name, fmt;
        int np = 6, qt = 1;
    };
    std::vector<K> ks = {{"attn_kg6", "f16"}, {"attn_kg6_q8v", "q8v"}, {"attn_kg6_q8", "q8"}, {"attn_kg6", "dq"}};
    if (std::getenv("WHIRL_KT_BENCH_NODEF")) ks.clear();  // v0252-m0a: only the WHIRL_KT_BENCH_KERNELS list
    if (const char* e = std::getenv("WHIRL_KT_BENCH_KERNELS")) {
        std::string s = e;
        std::size_t a = 0;
        while (a < s.size()) {
            std::size_t b = s.find(',', a);
            if (b == std::string::npos) b = s.size();
            const std::string it = s.substr(a, b - a);
            // name:fmt[:np:qt]
            std::vector<std::string> f;
            for (std::size_t x = 0;;) {
                const std::size_t y = it.find(':', x);
                f.push_back(it.substr(x, y == std::string::npos ? std::string::npos : y - x));
                if (y == std::string::npos) break;
                x = y + 1;
            }
            if (f.size() >= 2) ks.push_back({f[0], f[1], f.size() >= 4 ? std::atoi(f[2].c_str()) : 6, f.size() >= 4 ? std::atoi(f[3].c_str()) : 1});
            a = b + 1;
        }
    }
    // WHIRL_KT_BENCH_HSACO: extra kernels (WHIRL_KT_BENCH_KERNELS) from this code object (kernel development)
    std::vector<char> image;
    hip::Module xmod;
    bool have_x = false;
    if (const char* e = std::getenv("WHIRL_KT_BENCH_HSACO")) {
        std::FILE* fp = std::fopen(e, "rb");
        if (fp) {
            std::fseek(fp, 0, SEEK_END);
            image.resize(static_cast<std::size_t>(std::ftell(fp)));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(image.data(), 1, image.size(), fp) != image.size()) image.clear();
            std::fclose(fp);
        }
        if (!image.empty()) {
            xmod = hip::Module::loadData(image.data(), c.mod.arch());
            have_x = true;
        }
    }
    auto fnX = [&](const std::string& nm) { return have_x && nm.find("attn_kg") != 0 ? xmod.getFunctionOpt(nm.c_str()) : c.fnOpt(nm); };
    for (const int L : lens) {
        const int pages = (L + wk::kKvPage - 1) / wk::kKvPage;
        const std::size_t rows = static_cast<std::size_t>(pages) * wk::kKvPage, nel = rows * nkv * hd;
        std::vector<int> pt(static_cast<std::size_t>(pages));
        std::iota(pt.begin(), pt.end(), 0);
        std::shuffle(pt.begin(), pt.end(), c.rng);
        Buf dpt(pt);
        std::vector<std::int8_t> k8(nel), v8(nel);
        for (auto& x : k8) x = static_cast<std::int8_t>(static_cast<int>(c.rng() % 255) - 127);
        for (auto& x : v8) x = static_cast<std::int8_t>(static_cast<int>(c.rng() % 255) - 127);
        std::vector<std::uint16_t> ksc(nel / 32), vsc(nel / 32);
        {
            const auto a = c.randu(nel / 32, 0.001f, 0.004f), b = c.randu(nel / 32, 0.002f, 0.01f);
            for (std::size_t i = 0; i < ksc.size(); ++i) {
                ksc[i] = f2h(a[i]);
                vsc[i] = f2h(b[i]);
            }
        }
        Buf dk8(k8), dv8(v8), dks(ksc), dvs(vsc);
        Buf dk16(nel * 2), dv16(nel * 2);  // the "dq" / "dqs" scratch (kv_dq_rows writes it before every such launch)
        dk16.fill(0x30);
        dv16.fill(0x30);
        // v0252-c1acc (AO-1): the f16 cache, random and read-only (every f16 kernel of every round reads these contents)
        std::vector<std::uint16_t> kc16(nel), vc16(nel);
        {
            const auto kf = c.randn(nel, 0.5f), vf = c.randn(nel, 0.5f);
            for (std::size_t i = 0; i < nel; ++i) {
                kc16[i] = f2h(kf[i]);
                vc16[i] = f2h(vf[i]);
            }
        }
        Buf dkc(kc16), dvc(vc16);
        const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * heads * qstride);
        Buf dq(qp), dpos(std::vector<int>{L - n});
        Buf out(static_cast<std::size_t>(n) * heads * hd * 4);
        std::vector<float> ref_q8, ref_f16;
        std::string ref_q8_name, ref_f16_name;
        // v0252-m0a (PLAN V1-57, DISCOVERY v0252-r97fast §4 M0-A): fmt "dqr" = the fast (q4 KV) prefill input as FC-1c sees it
        // with all keys in one range: L contiguous f16 rows (identity page table) made ONCE per L by kv_dq_rows_r_q4 from a
        // random q4 cache (random nibbles, scales 0.02..0.1, shuffled pages; N(0, 0.5) f16 rows if the kernel is missing),
        // read-only afterwards, so every "dqr" kernel of every round reads the same contents. attn_kgs<np> runs as one key
        // range [0, L) (st_ml scratch), any other kernel (attn_kgk<np>, attn_kg<np>) with the plain attn_kg arguments. Outputs
        // are compared bitwise with the first "dqr" kernel's (a check row); the per-round times feed the M0A ratio lines.
        bool any_dqr = false;
        for (const K& kk : ks) any_dqr = any_dqr || kk.fmt == "dqr";
        const std::size_t drel = static_cast<std::size_t>(L) * nkv * hd;
        Buf drk(any_dqr ? drel * 2 : 16), drv(any_dqr ? drel * 2 : 16);
        std::string dqr_src = "none";
        if (any_dqr) {
            const hip::Function f4 = c.fnOpt("kv_dq_rows_r_q4");
            if (f4) {
                std::vector<std::uint8_t> k4(nel / 2), v4(nel / 2);
                for (auto& x : k4) x = static_cast<std::uint8_t>(c.rng());
                for (auto& x : v4) x = static_cast<std::uint8_t>(c.rng());
                std::vector<std::uint16_t> s4k(nel / 32), s4v(nel / 32);
                const auto a = c.randu(nel / 32, 0.02f, 0.1f), b = c.randu(nel / 32, 0.02f, 0.1f);
                for (std::size_t i = 0; i < s4k.size(); ++i) {
                    s4k[i] = f2h(a[i]);
                    s4v[i] = f2h(b[i]);
                }
                Buf dk4(k4), dv4(v4), dk4s(s4k), dv4s(s4v);
                wk::KvArgs a4{};
                a4.k = dk4.p();
                a4.v = dv4.p();
                a4.ks = dk4s.p();
                a4.vs = dv4s.p();
                a4.ptab = dpt.p();
                hip::launch(f4, {cdiv(static_cast<std::uint64_t>(L) * nkv * hd, 2048), 1, 1}, {256, 1, 1}, 0, c.s, a4, drk.p(), drv.p(), 0, L, nkv * hd);
                c.sync();
                dqr_src = "kv_dq_rows_r_q4 of a random q4 cache";
            } else {
                std::vector<std::uint16_t> h(drel);
                for (int which = 0; which < 2; ++which) {
                    const auto f = c.randn(drel, 0.5f);
                    for (std::size_t i = 0; i < drel; ++i) h[i] = f2h(f[i]);
                    (which ? drv : drk) = Buf(h);
                }
                dqr_src = "N(0, 0.5) f16 (kv_dq_rows_r_q4 not in this code object)";
            }
            std::printf("   prefill L %d dqr rows: %s\n", L, dqr_src.c_str());
        }
        std::vector<float> ref_dqr;
        std::string ref_dqr_name;
        std::vector<std::pair<std::string, std::vector<double>>> dqr_us;  // name -> us per round (M0A ratio lines)
        for (int rd = 0; rd < rounds; ++rd) {
        std::vector<K> order = ks;
        if (rd % 2) std::reverse(order.begin(), order.end());
        {
            std::string names;
            for (const K& kk : order) names += " " + kk.name + ":" + kk.fmt;
            std::printf("   prefill L %d round %d order:%s\n", L, rd + 1, names.c_str());
        }
        double base_us = 0;
        for (const K& kk : order) {
            const std::string& name = kk.name;
            const std::string& fmt = kk.fmt;
            const auto f = fnX(name);
            if (!f) {
                std::printf("   %s: not in this code object\n", name.c_str());
                continue;
            }
            if (kk.np <= 0 || (heads / nkv) % kk.np != 0 || heads % kk.np != 0) {  // v0252-c11: NP must divide the group
                std::printf("   %s: NP %d does not divide group %d (heads %d / kv %d), skipped\n", name.c_str(), kk.np, heads / nkv, heads, nkv);
                continue;
            }
            wk::KvArgs a{};
            a.k = fmt == "q8" ? dk8.p() : dkc.p();  // c1acc: q8v's f16 K is the random cache too ("dq" / "dqs" re-point it below)
            a.v = fmt == "f16" ? dvc.p() : dv8.p();
            a.ks = fmt == "q8" ? dks.p() : 0;
            a.vs = fmt == "f16" ? 0 : dvs.p();
            a.ptab = dpt.p();
            // fmt "dq" (Q8P): kv_dq_rows of the q8 cache into contiguous f16 rows, then the (f16) kernel on them
            const bool dqf = fmt == "dq";
            hip::Function fdq = dqf ? c.fnOpt("kv_dq_rows") : hip::Function{};
            if (dqf && !fdq) continue;
            // fmt "dqs" (FC-1c): kv_dq_rows_r of key ranges of WHIRL_KT_BENCH_SEG rows (default 139264, the
            // R9700 scratch at prefill batch 4096) + attn_kgs over each range (softmax state carried)
            const bool dqs = fmt == "dqs";
            hip::Function fdr = dqs ? c.fnOpt("kv_dq_rows_r") : hip::Function{};
            if (dqs && !fdr) continue;
            const int seg = std::getenv("WHIRL_KT_BENCH_SEG") ? std::atoi(std::getenv("WHIRL_KT_BENCH_SEG")) : 139264;
            Buf dsk(dqs ? static_cast<std::size_t>(std::min(seg, L)) * nkv * hd * 2 : 16), dsv(dqs ? static_cast<std::size_t>(std::min(seg, L)) * nkv * hd * 2 : 16);
            Buf dst(static_cast<std::size_t>(n) * heads * 2 * 4);
            std::vector<int> idt(static_cast<std::size_t>(pages) + 1);
            std::iota(idt.begin(), idt.end(), 0);
            Buf did(idt);
            wk::KvArgs a8 = a;
            if (dqf || dqs) {
                a8.k = dk8.p();
                a8.v = dv8.p();
                a8.ks = dks.p();
                a8.vs = dvs.p();
                a.k = dk16.p();
                a.v = dv16.p();
                a.ks = 0;
                a.vs = 0;
                a.ptab = did.p();
            }
            const bool dqr = fmt == "dqr";  // v0252-m0a
            const bool dqr_seg = dqr && name.rfind("attn_kgs", 0) == 0;
            if (dqr) {
                a.k = drk.p();
                a.v = drv.p();
                a.ks = 0;
                a.vs = 0;
                a.ptab = did.p();
            }
            auto launch = [&]() {
                if (dqr_seg) {  // FC-1c with all L keys in one range
                    hip::launch(f, {static_cast<unsigned>(cdiv(n, 16)), static_cast<unsigned>(heads / kk.np), 1}, {static_cast<unsigned>(64 * kk.np), 1, 1}, 0,
                                c.s, dq.p(), a, out.p(), heads, nkv, qstride, dpos.p(), n, scale, 0, 0, L, dst.p());
                    return;
                }
                if (dqs) {
                    for (int r0 = 0; r0 < L; r0 += seg) {
                        const int r1 = std::min(L, r0 + seg), nr = r1 - r0;
                        hip::launch(fdr, {cdiv(static_cast<std::uint64_t>(nr) * nkv * hd, 2048), 1, 1}, {256, 1, 1}, 0, c.s, a8, dsk.p(), dsv.p(), r0, nr,
                                    nkv * hd);
                        wk::KvArgs g = a;
                        g.k = dsk.p() - static_cast<DevPtr>(r0) * nkv * hd * 2;
                        g.v = dsv.p() - static_cast<DevPtr>(r0) * nkv * hd * 2;
                        hip::launch(f, {static_cast<unsigned>(cdiv(n, 16)), static_cast<unsigned>(heads / kk.np), 1}, {static_cast<unsigned>(64 * kk.np), 1, 1},
                                    0, c.s, dq.p(), g, out.p(), heads, nkv, qstride, dpos.p(), n, scale, 0, r0, r1, dst.p());
                    }
                    return;
                }
                if (dqf)
                    hip::launch(fdq, {cdiv(static_cast<std::uint64_t>(L) * nkv * hd, 2048), 1, 1}, {256, 1, 1}, 0, c.s, a8, dk16.p(), dv16.p(), L,
                                nkv * hd);
                hip::launch(f, {static_cast<unsigned>(cdiv(n, 16 * kk.qt)), static_cast<unsigned>(heads / kk.np), 1},
                            {static_cast<unsigned>(64 * kk.np * kk.qt), 1, 1}, 0, c.s, dq.p(), a,
                            out.p(), heads, nkv, qstride, dpos.p(), n, scale, 0);
            };
            launch();
            c.sync();
            hip::Event e0 = hip::eventCreate(true), e1 = hip::eventCreate(true);
            const int iters = 5;
            hip::eventRecord(e0, c.s);
            for (int i = 0; i < iters; ++i) launch();
            hip::eventRecord(e1, c.s);
            hip::eventSync(e1);
            const double us = 1000.0 * hip::eventElapsedMs(e0, e1) / iters;
            hip::eventDestroy(e0);
            hip::eventDestroy(e1);
            if (base_us == 0) base_us = us;
            std::printf("   prefill %-22s (%3s) n %d L %6d: %9.1f us  %+6.1f%% vs first\n", name.c_str(), fmt.c_str(), n, L, us,
                        100.0 * (us / base_us - 1.0));
            std::fflush(stdout);
            if (fmt == "q8" || dqf || dqs) {  // bitwise vs the first q8 kernel (attn_kg6_q8 or dq)
                launch();
                c.sync();
                const auto o = out.down<float>(static_cast<std::size_t>(n) * heads * hd);
                if (ref_q8.empty()) {
                    ref_q8 = o;
                    ref_q8_name = name + ":" + fmt;
                } else {
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < o.size(); ++i) bad += std::memcmp(&o[i], &ref_q8[i], 4) != 0;
                    std::printf("   prefill %-22s bitwise mismatches vs first q8: %zu of %zu\n", name.c_str(), bad, o.size());
                    benchBitRow(c, name + ":" + fmt + " == " + ref_q8_name, heads, nkv, L, rd, bad, o.size());
                }
            }
            if (dqr) {  // v0252-m0a: per-round time + bitwise vs the first "dqr" kernel (attn_kgk<np> == one-range attn_kgs<np>)
                const std::string key = name + ":dqr";
                auto it = std::find_if(dqr_us.begin(), dqr_us.end(), [&](const auto& pr) { return pr.first == key; });
                if (it == dqr_us.end()) {
                    dqr_us.push_back({key, {}});
                    it = dqr_us.end() - 1;
                }
                it->second.push_back(us);
                launch();
                c.sync();
                const auto o = out.down<float>(static_cast<std::size_t>(n) * heads * hd);
                if (ref_dqr.empty()) {
                    ref_dqr = o;
                    ref_dqr_name = key;
                } else {
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < o.size(); ++i) bad += std::memcmp(&o[i], &ref_dqr[i], 4) != 0;
                    std::printf("   prefill %-22s bitwise mismatches vs first dqr (%s): %zu of %zu\n", name.c_str(), ref_dqr_name.c_str(), bad, o.size());
                    benchBitRow(c, key + " == " + ref_dqr_name, heads, nkv, L, rd, bad, o.size());
                }
            }
            if (fmt == "f16") {  // v0252-c11: bitwise vs the first f16 kernel (attn_kg8 vs attn_kg4 in the C11 bench)
                launch();
                c.sync();
                const auto o = out.down<float>(static_cast<std::size_t>(n) * heads * hd);
                if (ref_f16.empty()) {
                    ref_f16 = o;
                    ref_f16_name = name + ":f16";
                } else {
                    std::size_t bad = 0;
                    for (std::size_t i = 0; i < o.size(); ++i) bad += std::memcmp(&o[i], &ref_f16[i], 4) != 0;
                    std::printf("   prefill %-22s bitwise mismatches vs first f16: %zu of %zu\n", name.c_str(), bad, o.size());
                    benchBitRow(c, name + ":f16 == " + ref_f16_name, heads, nkv, L, rd, bad, o.size());
                }
            }
        }
        }  // rounds
        // v0252-m0a: the M0-A verdict input - kgk<np> / kgs<np> per round (same round = same clock state, the order alternates
        // between rounds), the median of those paired ratios, and the ratio of the best times. Parsed by
        // scratch\v0252_m0a\m0a_gpu.ps1 ("M0A L <L> NP <np>: ... paired-median <r> ...").
        auto times = [&](const std::string& key) -> const std::vector<double>* {
            for (const auto& pr : dqr_us)
                if (pr.first == key) return &pr.second;
            return nullptr;
        };
        for (const char* np : {"6", "4", "2"}) {
            const std::vector<double>* ts = times(std::string("attn_kgs") + np + ":dqr");
            const std::vector<double>* tk = times(std::string("attn_kgk") + np + ":dqr");
            if (!ts || !tk || ts->empty() || ts->size() != tk->size()) continue;
            std::vector<double> rr;
            for (std::size_t i = 0; i < ts->size(); ++i) rr.push_back((*tk)[i] / (*ts)[i]);
            std::sort(rr.begin(), rr.end());
            const std::size_t m = rr.size();
            const double med = m % 2 ? rr[m / 2] : 0.5 * (rr[m / 2 - 1] + rr[m / 2]);
            const double bs = *std::min_element(ts->begin(), ts->end()), bk = *std::min_element(tk->begin(), tk->end());
            std::printf("   M0A L %d NP %s heads %d/%d: attn_kgk%s/attn_kgs%s paired-median %.4f best %.4f (kgs best %.1f us, kgk best %.1f us, %zu rounds, "
                        "min %.4f max %.4f)\n",
                        L, np, heads, nkv, np, np, med, bk / bs, bs, bk, m, rr.front(), rr.back());
            std::fflush(stdout);
        }
    }
}

// gfx1151 (KG-3; no attn_kg): attn_prefill_wmma on f16 / q8 / q4 KV vs the dequantize-then-f16 paths:
// "dq" / "dq4" (kv_dq_rows_r[_q4] of all keys + attn_prefill_wmma) and "dqs" / "dqs4" (key ranges of
// WHIRL_KT_BENCH_SEG rows, default 32768, + attn_prefill_wmma_s); n = 4096 queries at the end of L
// keys (WHIRL_KT_BENCH_L, default 65536 and 131072), 24 / 4 heads, head-range launches as the host
// (~4096 x 128k query-key pairs per launch). The dq paths are checked bitwise against q8 / q4.
static void benchPrefill1151(Ctx& c) {
    const int hd = 256, qstride = 2 * hd, heads = 24, nkv = 4, n = 4096, rel = nkv * hd;
    const float scale = 1.0f / 16.0f;
    std::vector<int> lens = {65536, 131072};
    if (const char* e = std::getenv("WHIRL_KT_BENCH_L")) lens = {std::atoi(e)};
    const int seg = std::getenv("WHIRL_KT_BENCH_SEG") ? std::atoi(std::getenv("WHIRL_KT_BENCH_SEG")) : 32768;
    const bool lp = std::getenv("WHIRL_KT_BENCH_LP") != nullptr;  // launch per 4096 x 32k pairs (instead of 4096 x 128k)
    const auto fpw = c.fnOpt("attn_prefill_wmma"), fq8 = c.fnOpt("attn_prefill_wmma_q8"), fq4 = c.fnOpt("attn_prefill_wmma_q4"),
               fps = c.fnOpt("attn_prefill_wmma_s"), fdr = c.fnOpt("kv_dq_rows_r"), fdr4 = c.fnOpt("kv_dq_rows_r_q4");
    auto parts = [&](long long keys) {
        const long long budget = 4096ll * (lp ? 32768ll : 131072ll);
        int p = static_cast<int>(std::min<long long>(heads, (static_cast<long long>(n) * keys + budget - 1) / budget));
        while (p > 1 && heads % p != 0) ++p;
        return p;
    };
    for (const int L : lens) {
        const int pages = (L + wk::kKvPage - 1) / wk::kKvPage;
        const std::size_t rows = static_cast<std::size_t>(pages) * wk::kKvPage, nel = rows * rel;
        std::vector<int> pt(static_cast<std::size_t>(pages)), idt(static_cast<std::size_t>(pages) + 1);
        std::iota(pt.begin(), pt.end(), 0);
        std::shuffle(pt.begin(), pt.end(), c.rng);
        std::iota(idt.begin(), idt.end(), 0);
        Buf dpt(pt), did(idt);
        std::vector<std::int8_t> k8(nel), v8(nel);
        for (auto& x : k8) x = static_cast<std::int8_t>(static_cast<int>(c.rng() % 255) - 127);
        for (auto& x : v8) x = static_cast<std::int8_t>(static_cast<int>(c.rng() % 255) - 127);
        std::vector<std::uint16_t> ksc(nel / 32), vsc(nel / 32), k16h(nel), v16h(nel);
        {
            const auto a = c.randu(nel / 32, 0.001f, 0.004f), b = c.randu(nel / 32, 0.002f, 0.01f);
            for (std::size_t i = 0; i < ksc.size(); ++i) {
                ksc[i] = f2h(a[i]);
                vsc[i] = f2h(b[i]);
            }
            const auto kf = c.randn(nel, 0.3f), vf = c.randn(nel, 0.3f);
            for (std::size_t i = 0; i < nel; ++i) {
                k16h[i] = f2h(kf[i]);
                v16h[i] = f2h(vf[i]);
            }
        }
        // q4 cache: the same random bytes read as nibble pairs (first half of the int8 buffers)
        Buf dk8(k8), dv8(v8), dks(ksc), dvs(vsc), dkf(k16h), dvf(v16h);
        Buf sk(static_cast<std::size_t>(L) * rel * 2), sv(static_cast<std::size_t>(L) * rel * 2), st(static_cast<std::size_t>(n) * heads * 2 * 4);
        const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * heads * qstride);
        Buf dq(qp), dpos(std::vector<int>{L - n});
        const std::size_t on = static_cast<std::size_t>(n) * heads * hd;
        Buf out(on * 4);
        wk::KvArgs af{}, a8{};
        af.k = dkf.p();
        af.v = dvf.p();
        af.ptab = dpt.p();
        a8.k = dk8.p();
        a8.v = dv8.p();
        a8.ks = dks.p();
        a8.vs = dvs.p();
        a8.ptab = dpt.p();
        wk::KvArgs ad{};
        ad.ptab = did.p();
        const int P = parts(L), hp = heads / P;
        auto direct = [&](hip::Function f, const wk::KvArgs& a) {
            for (int p = 0; p < P; ++p)
                hip::launch(f, {cdiv(n, 128), static_cast<unsigned>(hp), 1}, {256, 1, 1}, 0, c.s, dq.p(), a, out.p(), heads, nkv, qstride, dpos.p(), n,
                            scale, p * hp);
        };
        auto dqAll = [&](hip::Function fd) {
            hip::launch(fd, {cdiv(static_cast<std::uint64_t>(L) * rel, 2048), 1, 1}, {256, 1, 1}, 0, c.s, a8, sk.p(), sv.p(), 0, L, rel);
            wk::KvArgs g = ad;
            g.k = sk.p();
            g.v = sv.p();
            direct(fpw, g);
        };
        auto dqSeg = [&](hip::Function fd) {
            for (int r0 = 0; r0 < L; r0 += seg) {
                const int r1 = std::min(L, r0 + seg), nr = r1 - r0;
                if (!fd) {  // f16 cache: key ranges straight through its page table
                    const int sp = parts(nr), shp = heads / sp;
                    for (int p = 0; p < sp; ++p)
                        hip::launch(fps, {cdiv(n, 128), static_cast<unsigned>(shp), 1}, {256, 1, 1}, 0, c.s, dq.p(), af, out.p(), heads, nkv, qstride,
                                    dpos.p(), n, scale, p * shp, r0, r1, st.p());
                    continue;
                }
                hip::launch(fd, {cdiv(static_cast<std::uint64_t>(nr) * rel, 2048), 1, 1}, {256, 1, 1}, 0, c.s, a8, sk.p(), sv.p(), r0, nr, rel);
                wk::KvArgs g = ad;
                g.k = sk.p() - static_cast<DevPtr>(r0) * rel * 2;
                g.v = sv.p() - static_cast<DevPtr>(r0) * rel * 2;
                const int sp = parts(nr), shp = heads / sp;
                for (int p = 0; p < sp; ++p)
                    hip::launch(fps, {cdiv(n, 128), static_cast<unsigned>(shp), 1}, {256, 1, 1}, 0, c.s, dq.p(), g, out.p(), heads, nkv, qstride, dpos.p(),
                                n, scale, p * shp, r0, r1, st.p());
            }
        };
        struct Run {
            const char* name;
            int ref;  // 0 f16, 1 q8 family, 2 q4 family
            std::function<void()> go;
            bool ok;
        };
        const std::vector<Run> runs = {
            {"attn_prefill_wmma (f16)", 0, [&] { direct(fpw, af); }, static_cast<bool>(fpw)},
            {"f16s: f16 cache ranges + _s", 0, [&] { dqSeg(hip::Function{}); }, static_cast<bool>(fps)},
            {"attn_prefill_wmma (f16) again", 0, [&] { direct(fpw, af); }, static_cast<bool>(fpw)},
            {"attn_prefill_wmma_q8", 1, [&] { direct(fq8, a8); }, static_cast<bool>(fq8)},
            {"dq: kv_dq_rows_r + f16", 1, [&] { dqAll(fdr); }, fdr && fpw},
            {"dqs: ranges + _s", 1, [&] { dqSeg(fdr); }, fdr && fps},
            {"attn_prefill_wmma_q4", 2, [&] { direct(fq4, a8); }, static_cast<bool>(fq4)},
            {"dq4: kv_dq_rows_r_q4 + f16", 2, [&] { dqAll(fdr4); }, fdr4 && fpw},
            {"dqs4: ranges + _s", 2, [&] { dqSeg(fdr4); }, fdr4 && fps},
        };
        double base_us = 0;
        std::vector<float> ref[3];
        for (const Run& r : runs) {
            if (!r.ok) {
                std::printf("   %s: not in this code object\n", r.name);
                continue;
            }
            r.go();
            c.sync();
            hip::Event e0 = hip::eventCreate(true), e1 = hip::eventCreate(true);
            const int iters = 3;
            hip::eventRecord(e0, c.s);
            for (int i = 0; i < iters; ++i) r.go();
            hip::eventRecord(e1, c.s);
            hip::eventSync(e1);
            const double us = 1000.0 * hip::eventElapsedMs(e0, e1) / iters;
            hip::eventDestroy(e0);
            hip::eventDestroy(e1);
            if (base_us == 0) base_us = us;
            std::printf("   prefill %-28s n %d L %6d (seg %d): %10.1f us  %+6.1f%% vs f16\n", r.name, n, L, seg, us, 100.0 * (us / base_us - 1.0));
            const auto o = out.down<float>(on);
            if (ref[r.ref].empty()) {
                ref[r.ref] = o;
            } else {
                std::size_t bad = 0;
                for (std::size_t i = 0; i < o.size(); ++i) bad += std::memcmp(&o[i], &ref[r.ref][i], 4) != 0;
                std::printf("   prefill %-28s bitwise mismatches vs the cache kernel: %zu of %zu\n", r.name, bad, o.size());
            }
            std::fflush(stdout);
        }
    }
}

// v0252-strixc2 (PLAN V1-09): the kernel A/B of the balance prefill attention attn_sx<NP> (B) against attn_prefill_wmma
// (A: the kernel the gfx1151 balance prefill runs today, f16 cache and KG-3 copy alike) - WHIRL_KT_BENCH_SX=1 with
// --only attnbench. f16 paged cache (shuffled pages, as the pool), n queries at the end of L keys (pos L - n), the
// production launch geometry (head ranges of <= 4096 x 128k query-key pairs, ops::chooseAttnPrefill headParts; attn_sx NP
// by ops::attnSxFor's rule). Rounds alternate ABBA / BAAB (each arm timed twice per round, one launch series each after
// one warm series); per round ratio = mean(A) / mean(B) (> 1: attn_sx faster). Cells: WHIRL_KT_BENCH_SHAPES (default
// "24/4,16/2" = Swift, Ornith), WHIRL_KT_BENCH_NS ("2048,4096"), WHIRL_KT_BENCH_LS ("8192,32768,65536,131072"),
// WHIRL_KT_BENCH_ROUNDS (6). Lines: "SXAB <heads>/<kv> n <n> L <L> round <r> A <us> B <us> ratio <x>" per round,
// "SXNUM ... rel_rms <x> maxabs <y> finite <0|1>" per cell (B vs A over the whole output; also a check row: rel_rms <= 4e-3,
// finite - the v0252-b8s-c2 pair limit). The judge (scratch/v0252_strixc2/strixc2_kt_judge.py) applies the KEEP rule.
// v0252-attnlat (PLAN V1-148): WHIRL_KT_BENCH_SX_B=<kernel> (kt_sx_arm.h) replaces arm B by that kernel launched with arm A's
// geometry and arguments ({cdiv(n, 128), heads per launch, 1} x 256): fa_probe_* (a phase removed; SXNUM is an info row, Kind
// skip, never a failure) or a same-bits candidate (attn_pfx_f16r; attn_prefill_wmma = A/A control: SXNUM is a bitwise row).
// v0252-attnsx: an sx_same_bits / sx_probe arm (attn_sx8, attn_sxp_*8 - the probes only in a -DWHIRL_ATTNSX_PROBES code object -
// and round 2's product forms attn_sxn2 / 4 / 8) makes arm A attn_sx<NP> (NP = the arm name's last digit) and runs both arms at
// attn_sx<NP>'s grid; cells whose attn_sx pick is another NP are skipped (SXSKIP).
static std::vector<int> envInts(const char* name, std::vector<int> def) {
    const char* e = std::getenv(name);
    if (!e) return def;
    std::vector<int> v;
    std::string s = e;
    for (std::size_t a = 0; a < s.size();) {
        std::size_t b = s.find_first_of(",/", a);
        if (b == std::string::npos) b = s.size();
        if (b > a) v.push_back(std::atoi(s.substr(a, b - a).c_str()));
        a = b + 1;
    }
    return v.empty() ? def : v;
}

static void benchSx1151(Ctx& c) {
    const int hd = 256, qstride = 2 * hd;
    const float scale = 1.0f / 16.0f;
    const auto fA = c.fnOpt("attn_prefill_wmma");
    const hip::Function fsx[3] = {c.fnOpt("attn_sx2"), c.fnOpt("attn_sx4"), c.fnOpt("attn_sx8")};
    const sxarm::Arm arm = sxarm::armFromEnv(std::getenv("WHIRL_KT_BENCH_SX_B"));
    const hip::Function fX = arm.kind == sxarm::Kind::sx || arm.kind == sxarm::Kind::invalid ? hip::Function{} : c.fnOpt(arm.kernel);
    // v0252-attnsx: sx_same_bits / sx_probe arms run at attn_sx<NP>'s geometry against attn_sx<NP> (kt_sx_arm.h); round 2: NP =
    // the arm name's last digit (attn_sxn2 -> attn_sx2, the probes and attn_sxn8 -> attn_sx8)
    const bool sxg = sxarm::sxGeometry(arm.kind);
    const int armNp = sxg ? sxarm::sxArmNp(arm.kernel) : 0;
    const hip::Function fSxA0 = armNp == 8 ? fsx[2] : armNp == 4 ? fsx[1] : armNp == 2 ? fsx[0] : hip::Function{};
    // v0252-attnsx round 7: WHIRL_KT_BENCH_SX_A (arm A = attn_sxn<NP> instead of attn_sx<NP>) and WHIRL_KT_BENCH_PAGES (contig =
    // identity pages, the server's KG-3 copy layout); both kt_sx_arm.h, unit-tested
    const sxarm::Pages layout = sxarm::pagesFromEnv(std::getenv("WHIRL_KT_BENCH_PAGES"));
    const char* armA = sxg ? sxarm::armAFromEnv(std::getenv("WHIRL_KT_BENCH_SX_A"), armNp) : "";
    const hip::Function fSxA = armA != nullptr && *armA != '\0' ? c.fnOpt(armA) : fSxA0;
    const std::string nameA = !sxg ? "attn_prefill_wmma" : armA != nullptr && *armA != '\0' ? std::string(armA) : "attn_sx" + std::to_string(armNp);
    std::printf("   SXPAGES %s\n", layout == sxarm::Pages::contig ? "contig" : layout == sxarm::Pages::shuffled ? "shuffled" : "invalid");
    if (sxg) std::printf("   SXARM A %s\n", armA == nullptr ? "invalid" : nameA.c_str());
    // v0252-attnsx round 8: sustained mode, only for the attn_sx-geometry arms (both arms attn_sx<NP>-shaped)
    const sxarm::Sustain sus = sxarm::sustainFromEnv(std::getenv("WHIRL_KT_BENCH_SUSTAIN"), std::getenv("WHIRL_KT_BENCH_SUSTAIN_GAP"));
    const auto t_bench0 = std::chrono::steady_clock::now();
    if (sus.on || !sus.valid) std::printf("   SXSUSTAIN %s\n", !sus.valid ? "invalid" : !sxg ? "refused (needs an attn_sx-geometry arm B)" : "on");
    // v0252-attnsx round 9: the KG-3 copy before every sustained call (kt_sx_arm.h copyFromEnv)
    const sxarm::Copy copy = sxarm::copyFromEnv(std::getenv("WHIRL_KT_BENCH_SUSTAIN_COPY"));
    const hip::Function fDq = copy == sxarm::Copy::on ? c.fnOpt("kv_dq_rows_r") : hip::Function{};
    if (copy != sxarm::Copy::off) {
        const char* why = copy == sxarm::Copy::invalid ? "WHIRL_KT_BENCH_SUSTAIN_COPY: not 0 / 1"
                          : !sus.on                    ? "WHIRL_KT_BENCH_SUSTAIN_COPY needs WHIRL_KT_BENCH_SUSTAIN"
                          : layout != sxarm::Pages::contig ? "WHIRL_KT_BENCH_SUSTAIN_COPY needs WHIRL_KT_BENCH_PAGES=contig"
                          : !fDq                       ? "kv_dq_rows_r not in this code object"
                                                       : nullptr;
        std::printf("   SXCOPY %s\n", why ? "refused" : "on (kv_dq_rows_r of keys 0 .. L - 1 before every call)");
        if (why) {
            c.rep.skip("attnbench", "kernel A/B sustained + copy", why);
            return;
        }
    }
    if (!sus.valid || (sus.on && !sxg)) {
        c.rep.skip("attnbench", "kernel A/B sustained", !sus.valid ? "WHIRL_KT_BENCH_SUSTAIN / _GAP: not seconds in (0, 600] / [0, 600]"
                                                                   : "WHIRL_KT_BENCH_SUSTAIN: needs an sx_same_bits / sx_probe arm B");
        return;
    }
    if (layout == sxarm::Pages::invalid || armA == nullptr) {
        c.rep.skip("attnbench", "kernel A/B", layout == sxarm::Pages::invalid ? "WHIRL_KT_BENCH_PAGES: not shuffled / contig" : "WHIRL_KT_BENCH_SX_A: not a same-bits kernel of the arm's NP");
        return;
    }
    if (arm.kind != sxarm::Kind::sx) {
        std::printf("   SXARM B %s kind %s\n", arm.kernel.c_str(), sxarm::kindName(arm.kind));
        if (arm.kind == sxarm::Kind::invalid || (sxg ? !fSxA : !fA) || !fX) {
            c.rep.skip("attnbench", "kernel A/B " + nameA + " vs " + arm.kernel,
                       arm.kind == sxarm::Kind::invalid ? "WHIRL_KT_BENCH_SX_B: not a probe / same-bits kernel (kt_sx_arm.h)" : "kernel not in this code object");
            return;
        }
    } else if (!fA || (!fsx[0] && !fsx[1] && !fsx[2])) {
        std::printf("   SX: attn_prefill_wmma / attn_sx* not in this code object\n");
        c.rep.skip("attnbench", "attn_sx kernel A/B", "kernel not in this code object");
        return;
    }
    const std::vector<int> shp = envInts("WHIRL_KT_BENCH_SHAPES", {24, 4, 16, 2});
    const std::vector<int> ns = envInts("WHIRL_KT_BENCH_NS", {2048, 4096});
    const std::vector<int> ls = envInts("WHIRL_KT_BENCH_LS", {8192, 32768, 65536, 131072});
    const int rounds = std::getenv("WHIRL_KT_BENCH_ROUNDS") ? std::max(1, std::atoi(std::getenv("WHIRL_KT_BENCH_ROUNDS"))) : 6;
    const int lmax = *std::max_element(ls.begin(), ls.end());
    for (std::size_t si = 0; si + 1 < shp.size(); si += 2) {
        const int heads = shp[si], nkv = shp[si + 1];
        if (heads <= 0 || nkv <= 0 || heads % nkv != 0) continue;
        const int grp = heads / nkv;
        // the f16 cache for the longest L of this shape (shorter L read its first keys): random N(0, 0.3) f16 values,
        // a 1M-element random block repeated (generation time), shuffled pages
        const int pages = (lmax + wk::kKvPage - 1) / wk::kKvPage;
        const std::size_t nel = static_cast<std::size_t>(pages) * wk::kKvPage * nkv * hd;
        std::vector<int> pt(static_cast<std::size_t>(pages));
        std::iota(pt.begin(), pt.end(), 0);
        if (layout == sxarm::Pages::shuffled) std::shuffle(pt.begin(), pt.end(), c.rng);  // v0252-attnsx r7: contig = identity pages
        Buf dpt(pt);
        std::vector<std::uint16_t> kh(nel), vh(nel);
        {
            const std::size_t blk = std::min<std::size_t>(nel, 1u << 20);
            const auto kf = c.randn(blk, 0.3f), vf = c.randn(blk, 0.3f);
            for (std::size_t i = 0; i < nel; ++i) {
                kh[i] = f2h(kf[i % blk]);
                vh[i] = f2h(vf[(i * 7 + 3) % blk]);
            }
        }
        Buf dk(kh), dv(vh);
        wk::KvArgs a{};
        a.k = dk.p();
        a.v = dv.p();
        a.ptab = dpt.p();
        for (const int n : ns) {
            const std::vector<float> qp = c.randn(static_cast<std::size_t>(n) * heads * qstride);
            Buf dq(qp), outA(static_cast<std::size_t>(n) * heads * hd * 4), outB(outA.bytes());
            for (const int L : ls) {
                if (L < n) continue;
                Buf dpos(std::vector<int>{L - n});
                // head ranges (ops::chooseAttnPrefill headParts): <= 4096 x 128k query-key pairs per launch
                const long long budget = 4096ll * 131072ll;
                int P = static_cast<int>(std::min<long long>(heads, (static_cast<long long>(n) * L + budget - 1) / budget));
                while (P > 1 && heads % P != 0) ++P;
                const int hp = heads / P;
                int np = 0;
                for (const int x : {8, 4, 2})
                    if (grp % x == 0) {
                        np = hp % x == 0 ? x : 0;
                        break;
                    }
                const bool armx = arm.kind != sxarm::Kind::sx && !sxg;  // arm B at attn_prefill_wmma's geometry
                if (sxg && np != armNp) {
                    std::printf("   SXSKIP %d/%d n %d L %d: attn_sx pick is NP %d, arm %s needs NP %d\n", heads, nkv, n, L, np, arm.kernel.c_str(), armNp);
                    continue;
                }
                const hip::Function fB = armx || sxg ? fX : np == 8 ? fsx[2] : np == 4 ? fsx[1] : np == 2 ? fsx[0] : hip::Function{};
                if (!fB) {
                    std::printf("   SXSKIP %d/%d n %d L %d: no attn_sx for group %d / %d heads per launch\n", heads, nkv, n, L, grp, hp);
                    continue;
                }
                const unsigned cols = armx ? 0u : 64u / static_cast<unsigned>(np);
                auto goA = [&] {
                    for (int p = 0; p < P; ++p) {
                        if (sxg)  // arm A = attn_sx<NP> at its production geometry
                            hip::launch(fSxA, hip::Dim3{cdiv(n, cols) * static_cast<unsigned>(hp / np), 1, 1}, {256, 1, 1}, 0, c.s, dq.p(), a,
                                        outA.p(), heads, nkv, qstride, dpos.p(), n, scale, p * hp);
                        else
                            hip::launch(fA, {cdiv(n, 128), static_cast<unsigned>(hp), 1}, {256, 1, 1}, 0, c.s, dq.p(), a, outA.p(), heads, nkv, qstride,
                                        dpos.p(), n, scale, p * hp);
                    }
                };
                auto goB = [&] {
                    for (int p = 0; p < P; ++p) {
                        const hip::Dim3 grid = armx ? hip::Dim3{cdiv(n, 128), static_cast<unsigned>(hp), 1}
                                                    : hip::Dim3{cdiv(n, cols) * static_cast<unsigned>(hp / np), 1, 1};
                        hip::launch(fB, grid, {256, 1, 1}, 0, c.s, dq.p(), a, outB.p(), heads, nkv, qstride, dpos.p(), n, scale, p * hp);
                    }
                };
                auto timed = [&](const std::function<void()>& go) {
                    hip::Event e0 = hip::eventCreate(true), e1 = hip::eventCreate(true);
                    hip::eventRecord(e0, c.s);
                    go();
                    hip::eventRecord(e1, c.s);
                    hip::eventSync(e1);
                    const double us = 1000.0 * hip::eventElapsedMs(e0, e1);
                    hip::eventDestroy(e0);
                    hip::eventDestroy(e1);
                    return us;
                };
                goA();
                goB();
                c.sync();
                // numerics: B vs A over the whole output
                if (armx) {
                    const std::size_t on = static_cast<std::size_t>(n) * heads * hd;
                    const auto oa = outA.down<float>(on), ob = outB.down<float>(on);
                    const std::string what = arm.kernel + " vs attn_prefill_wmma (heads " + std::to_string(heads) + " / kv " + std::to_string(nkv) +
                                             ", n " + std::to_string(n) + ", L " + std::to_string(L) + ")";
                    if (arm.kind == sxarm::Kind::same_bits) {
                        std::size_t bad = 0;
                        for (std::size_t i = 0; i < on; ++i) bad += std::memcmp(&oa[i], &ob[i], 4) != 0;
                        std::printf("   SXNUM %d/%d n %d L %d B %s parts %d bitwise_mismatches %zu of %zu\n", heads, nkv, n, L, arm.kernel.c_str(), P, bad, on);
                        benchBitRow(c, arm.kernel + " == attn_prefill_wmma, n " + std::to_string(n), heads, nkv, L, 0, bad, on);
                    } else {
                        double ma = 0;
                        for (std::size_t i = 0; i < on; ++i) ma = std::max(ma, std::fabs(static_cast<double>(ob[i]) - oa[i]));
                        std::printf("   SXNUM %d/%d n %d L %d B %s parts %d probe maxabs %.4g (info: output wrong by design)\n", heads, nkv, n, L,
                                    arm.kernel.c_str(), P, ma);
                        c.rep.skip("attnbench", what, "probe kernel: a phase is removed, output wrong by design (info row, not a check)");
                    }
                } else if (sxg) {  // v0252-attnsx: B vs attn_sx<NP> over the whole output
                    const std::size_t on = static_cast<std::size_t>(n) * heads * hd;
                    const auto oa = outA.down<float>(on), ob = outB.down<float>(on);
                    std::size_t bad = 0;
                    double ma = 0;
                    for (std::size_t i = 0; i < on; ++i) {
                        bad += std::memcmp(&oa[i], &ob[i], 4) != 0;
                        ma = std::max(ma, std::fabs(static_cast<double>(ob[i]) - oa[i]));
                    }
                    if (arm.kind == sxarm::Kind::sx_same_bits) {
                        std::printf("   SXNUM %d/%d n %d L %d B %s parts %d bitwise_mismatches %zu of %zu (vs %s)\n", heads, nkv, n, L, arm.kernel.c_str(),
                                    P, bad, on, nameA.c_str());
                        benchBitRow(c, arm.kernel + " == " + nameA + ", n " + std::to_string(n), heads, nkv, L, 0, bad, on);
                    } else {
                        std::printf("   SXNUM %d/%d n %d L %d B %s parts %d probe maxabs %.4g bitwise_mismatches %zu of %zu (vs %s; info: a phase removed)\n",
                                    heads, nkv, n, L, arm.kernel.c_str(), P, ma, bad, on, nameA.c_str());
                        c.rep.skip("attnbench", arm.kernel + " vs " + nameA + " (heads " + std::to_string(heads) + " / kv " + std::to_string(nkv) + ", n " +
                                                    std::to_string(n) + ", L " + std::to_string(L) + ")",
                                   "probe kernel: a phase is removed, output wrong by design (info row, not a check)");
                    }
                } else {
                    const std::size_t on = static_cast<std::size_t>(n) * heads * hd;
                    const auto oa = outA.down<float>(on), ob = outB.down<float>(on);
                    double se = 0, sr = 0, ma = 0;
                    bool fin = true;
                    for (std::size_t i = 0; i < on; ++i) {
                        fin = fin && std::isfinite(ob[i]);
                        const double d = static_cast<double>(ob[i]) - oa[i];
                        se += d * d;
                        sr += static_cast<double>(oa[i]) * oa[i];
                        ma = std::max(ma, std::fabs(d));
                    }
                    const double rel = sr > 0 ? std::sqrt(se / sr) : INFINITY;
                    std::printf("   SXNUM %d/%d n %d L %d np %d parts %d rel_rms %.4g maxabs %.4g finite %d\n", heads, nkv, n, L, np, P, rel, ma, fin ? 1 : 0);
                    Result r;
                    r.family = "attnbench";
                    r.name = "attn_sx" + std::to_string(np) + " vs attn_prefill_wmma (heads " + std::to_string(heads) + " / kv " + std::to_string(nkv) +
                             ", n " + std::to_string(n) + ", L " + std::to_string(L) + ")";
                    r.kind = Kind::tol;
                    r.n = on;
                    r.max_err = ma;
                    r.metric = rel / 4e-3;
                    r.pass = fin && rel <= 4e-3;
                    c.rep.add(r);
                }
                if (sus.on) {  // v0252-attnsx round 8: sustained segments (kt_sx_arm.h sustainFromEnv), per-call lines
                    const hip::Function fClk = c.fnOpt("sxp_probe_clock");  // only in the round-8 probe object (-include)
                    Buf clk(4 * sizeof(unsigned long long));
                    auto mhzNow = [&]() -> double {
                        if (!fClk) return -1.0;
                        hip::launch(fClk, {1, 1, 1}, {32, 1, 1}, 0, c.s, clk.p(), 5000);  // ~50 us at 100 MHz, as on 2026-11-07
                        c.sync();
                        const auto h = clk.down<unsigned long long>(2);
                        return sxarm::clockMhz(h[0], h[1]);
                    };
                    // round 9: the q8 cache the KG-3 copy reads (int8 K / V of every row + an f16 scale per 32, identity pages) and the
                    // copy of keys 0 .. L - 1 into dk / dv (the f16 rows both arms read; contiguous pages = row r at r x rel)
                    const int rel = nkv * hd;
                    Buf q8k, q8v, q8ks, q8vs, q8pt;
                    wk::KvArgs qa{};
                    if (fDq) {
                        const std::size_t qn = static_cast<std::size_t>(L) * rel;
                        std::vector<std::int8_t> qk(qn), qv(qn);
                        for (std::size_t i = 0; i < qn; ++i) {
                            qk[i] = static_cast<std::int8_t>(static_cast<int>(c.rng() % 255) - 127);
                            qv[i] = static_cast<std::int8_t>(static_cast<int>(c.rng() % 255) - 127);
                        }
                        const std::vector<std::uint16_t> sc(qn / 32, f2h(0.3f / 64.0f));
                        std::vector<int> idt(static_cast<std::size_t>(L / wk::kKvPage + 1));
                        std::iota(idt.begin(), idt.end(), 0);
                        q8k = Buf(qk);
                        q8v = Buf(qv);
                        q8ks = Buf(sc);
                        q8vs = Buf(sc);
                        q8pt = Buf(idt);
                        qa.k = q8k.p();
                        qa.v = q8v.p();
                        qa.ks = q8ks.p();
                        qa.vs = q8vs.p();
                        qa.ptab = q8pt.p();
                    }
                    auto goCopy = [&] {
                        hip::launch(fDq, {static_cast<unsigned>(cdiv(static_cast<long long>(L) * rel, 2048)), 1, 1}, {256, 1, 1}, 0, c.s, qa, dk.p(), dv.p(), 0, L,
                                    rel);
                    };
                    std::printf("   SXSUSCFG %d/%d n %d L %d seg_s %.1f gap_s %.1f rounds %d clock %s A %s B %s%s\n", heads, nkv, n, L, sus.seg_s, sus.gap_s,
                                rounds, fClk ? "probe_clock" : "none", nameA.c_str(), arm.kernel.c_str(), fDq ? " copy kv_dq_rows_r" : "");
                    for (int rd = 0; rd < rounds; ++rd)
                        for (int k = 0; k < 4; ++k) {
                            const char side = sxarm::sustainArm(rd, k);
                            std::fflush(stdout);
                            std::this_thread::sleep_for(std::chrono::duration<double>(sus.gap_s));  // GPU idle, as between server cells
                            const auto s0 = std::chrono::steady_clock::now();
                            int calls = 0;
                            double sum = 0;
                            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count() < sus.seg_s) {
                                const double cus = fDq ? timed(goCopy) : -1.0;  // round 9: the copy right before the call, own events
                                const double us = side == 'A' ? timed(goA) : timed(goB);
                                const double tms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bench0).count();
                                const double mhz = mhzNow();
                                if (fDq)
                                    std::printf("   SXSUS %d/%d n %d L %d round %d seg %d arm %c call %d t_ms %.1f us %.1f mhz %.0f copy_us %.1f\n", heads, nkv, n,
                                                L, rd + 1, k + 1, side, calls, tms, us, mhz, cus);
                                else
                                    std::printf("   SXSUS %d/%d n %d L %d round %d seg %d arm %c call %d t_ms %.1f us %.1f mhz %.0f\n", heads, nkv, n, L, rd + 1,
                                                k + 1, side, calls, tms, us, mhz);
                                sum += us;
                                ++calls;
                            }
                            std::printf("   SXSEG %d/%d n %d L %d round %d seg %d arm %c calls %d mean_us %.1f\n", heads, nkv, n, L, rd + 1, k + 1, side, calls,
                                        calls ? sum / calls : 0.0);
                        }
                    std::fflush(stdout);
                    continue;
                }
                for (int rd = 0; rd < rounds; ++rd) {
                    double ta = 0, tb = 0;
                    if (rd % 2 == 0) {  // A B B A
                        ta += timed(goA);
                        tb += timed(goB);
                        tb += timed(goB);
                        ta += timed(goA);
                    } else {  // B A A B
                        tb += timed(goB);
                        ta += timed(goA);
                        ta += timed(goA);
                        tb += timed(goB);
                    }
                    std::printf("   SXAB %d/%d n %d L %d round %d A %.1f B %.1f ratio %.4f\n", heads, nkv, n, L, rd + 1, ta / 2, tb / 2, ta / tb);
                    std::fflush(stdout);
                }
            }
        }
    }
}

void benchAttn(Ctx& c) {
    c.rep.family = "attnbench";
    if (std::getenv("WHIRL_KT_BENCH_SX")) {  // v0252-strixc2
        benchSx1151(c);
        return;
    }
    if (std::getenv("WHIRL_KT_BENCH_PREFILL")) {
        if (!c.fnOpt("attn_kg6") && c.fnOpt("attn_prefill_wmma_q8")) {
            benchPrefill1151(c);
            return;
        }
        benchPrefill(c);
        return;
    }
    struct Shape {
        int heads, nkv;
    };
    const int hd = 256, qstride = 2 * hd;
    const float scale = 1.0f / 16.0f;
    const char* env_l = std::getenv("WHIRL_KT_BENCH_L");
    std::vector<int> lens = {65536, 131072};
    if (env_l) lens = {std::atoi(env_l)};
    const char* env_s = std::getenv("WHIRL_KT_BENCH_SPLITS");
    for (const Shape sh : {Shape{16, 2}, Shape{24, 4}}) {
        for (const int L : lens) {
            const int pages = (L + wk::kKvPage - 1) / wk::kKvPage;
            const std::size_t rows = static_cast<std::size_t>(pages) * wk::kKvPage, nel = rows * sh.nkv * hd;
            std::vector<int> pt(static_cast<std::size_t>(pages));
            std::iota(pt.begin(), pt.end(), 0);
            std::shuffle(pt.begin(), pt.end(), c.rng);
            Buf dpt(pt);
            // q4: random nibbles, scales 0.02..0.1; f16: N(0, 0.5)
            std::vector<std::uint8_t> k4(nel / 2), v4(nel / 2);
            for (auto& x : k4) x = static_cast<std::uint8_t>(c.rng());
            for (auto& x : v4) x = static_cast<std::uint8_t>(c.rng());
            std::vector<std::uint16_t> ks(nel / 32), vs(nel / 32);
            {
                const auto a = c.randu(nel / 32, 0.02f, 0.1f), b = c.randu(nel / 32, 0.02f, 0.1f);
                for (std::size_t i = 0; i < ks.size(); ++i) {
                    ks[i] = f2h(a[i]);
                    vs[i] = f2h(b[i]);
                }
            }
            Buf dk4(k4), dv4(v4), dks(ks), dvs(vs);
            Buf dk16(nel * 2), dv16(nel * 2);
            dk16.fill(0x30);  // 0x3030 = 0.1318 (f16); timing only
            dv16.fill(0x30);
            // WHIRL_KT_BENCH_NQ: verify rows of one sequence (positions L - nq .. L - 1; attn_dq4 one row
            // per group, attn_wsplit1 up to 16 / grp rows per group)
            const int nq = std::getenv("WHIRL_KT_BENCH_NQ") ? std::max(1, std::min(16, std::atoi(std::getenv("WHIRL_KT_BENCH_NQ")))) : 1;
            const std::vector<float> qp = c.randn(static_cast<std::size_t>(nq) * sh.heads * qstride);
            std::vector<int> posv(static_cast<std::size_t>(nq));
            for (int i = 0; i < nq; ++i) posv[static_cast<std::size_t>(i)] = L - nq + i;
            Buf dq(qp), dpos(posv);
            int ns = std::min(256, static_cast<int>(cdiv(L, wk::kFdChunk)));
            if (env_s) ns = std::atoi(env_s);
            Buf ml(static_cast<std::size_t>(nq) * ns * sh.heads * 2 * 4), acc(static_cast<std::size_t>(nq) * ns * sh.heads * hd * 4);
            const std::size_t on = static_cast<std::size_t>(sh.heads) * hd;
            wk::AwGroups g1{}, gw{};
            int ng1 = 0;  // attn_dq4: one row per group
            for (; ng1 < nq; ++ng1) {
                g1.first[ng1] = ng1;
                g1.count[ng1] = 1;
            }
            int ngw = 0;
            for (int i = 0, per = std::max(1, 16 / (sh.heads / sh.nkv)); i < nq; i += per, ++ngw) {
                gw.first[ngw] = i;
                gw.count[ngw] = std::min(per, nq - i);
            }
            std::vector<float> out_ref;
            for (const char* name : {"attn_wsplit1", "attn_wsplit1_q4", "attn_dq4"}) {
                const auto f = c.fnOpt(name);
                if (!f) {
                    std::printf("   %s: not in this code object\n", name);
                    continue;
                }
                const bool q4 = std::string(name) != "attn_wsplit1";
                const unsigned threads = std::string(name) == "attn_dq4" ? 256 : 128;
                wk::KvArgs a{};
                a.k = q4 ? dk4.p() : dk16.p();
                a.v = q4 ? dv4.p() : dv16.p();
                a.ks = q4 ? dks.p() : 0;
                a.vs = q4 ? dvs.p() : 0;
                a.ptab = dpt.p();
                const bool one = std::string(name) == "attn_dq4";
                auto launch = [&]() {
                    hip::launch(f, {static_cast<unsigned>(sh.nkv), static_cast<unsigned>(ns), static_cast<unsigned>(one ? ng1 : ngw)}, {threads, 1, 1}, 0,
                                c.s, dq.p(), a, ml.p(), acc.p(), sh.heads, sh.nkv, qstride, dpos.p(), scale, DevPtr{0}, one ? g1 : gw);
                };
                for (int i = 0; i < 3; ++i) launch();
                c.sync();
                hip::Event e0 = hip::eventCreate(true), e1 = hip::eventCreate(true);
                const int iters = 20;
                hip::eventRecord(e0, c.s);
                for (int i = 0; i < iters; ++i) launch();
                hip::eventRecord(e1, c.s);
                hip::eventSync(e1);
                const double us = 1000.0 * hip::eventElapsedMs(e0, e1) / iters;
                hip::eventDestroy(e0);
                hip::eventDestroy(e1);
                const double bytes = static_cast<double>(L) * sh.nkv * (q4 ? (hd / 2 + hd / 32 * 2) * 2 : hd * 2 * 2);
                std::printf("   %-16s heads %d/%d L %6d splits %3d rows %d: %8.1f us  %6.1f GB/s (one pass)\n", name, sh.heads, sh.nkv, L, ns, nq, us,
                            bytes / us / 1e3);
                if (q4) {
                    Buf out(on * 4);
                    launch();
                    hip::launch(c.k.attn_combine, {static_cast<unsigned>(sh.heads), 1, 1}, {256, 1, 1}, 0, c.s, ml.p(), acc.p(), dq.p(), out.p(),
                                sh.heads, hd, qstride, ns);
                    c.sync();
                    const auto o = out.down<float>(on);
                    if (out_ref.empty()) {
                        out_ref = o;
                    } else {
                        double md = 0, mr = 0;
                        for (std::size_t i = 0; i < on; ++i) {
                            md = std::max(md, static_cast<double>(std::fabs(o[i] - out_ref[i])));
                            mr = std::max(mr, static_cast<double>(std::fabs(out_ref[i])));
                        }
                        std::printf("   %-16s max |diff| vs attn_wsplit1_q4 %.3g (max |out| %.3g)\n", name, md, mr);
                    }
                }
            }
        }
    }
}

}  // namespace kt
