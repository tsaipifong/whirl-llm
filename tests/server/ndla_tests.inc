// v0252-ndla (PLAN V1-154): the no-draft lookahead (WHIRL_NDLA=1, EngineOptions::ndla). With drafting off (no MTP, no DFlash2)
// every decode cycle is a one-row verify; the E1 one-cycle lookahead (SpecCycle::aheadCycle / aheadBuild) then submits token
// n + 1's verify from the accept kernel's words of token n (CHOSEN = the GPU argmax, NPOS) before the host reads token n.
// Included by server_tests.cpp after e1_swift_tests.inc (it uses e1test:: and the e1ahead:: helpers). The mock model runs every
// call at once, so token n + 1 has always finished when the host reads token n (a wrong ring entry changes the text).
//   ndla_equal     NDLA on vs off, replay mode and snapshot mode with the select mode (the 8060S Ornith path), exact and with
//                  relaxacc on (fast mode: inert without drafts): per request the same text (= the greedy reference), tokens
//                  and finish reason; the lookahead ran (ring cycles, cycles submitted ahead); verify calls and rows = the off
//                  arm's + one per discarded cycle; the proof line "decode: WHIRL_NDLA=1" once, none with NDLA off
//   ndla_end       the end of a request at end-of-turn / a stop string inside the window, then follow-ups that extend the reply
//                  and that are exactly prompt + reply: same texts, same cached tokens as NDLA off (the gen-end checkpoint keeps
//                  its logits row: NDLA copies it per cycle; the KV / DeltaNet state of the request = the off run's), the
//                  snapshot-mode state given back at every discard; a client that goes away mid-request
//   ndla_excluded  every condition that keeps today's path falls back to it: drafting on (MTP: NDLA says it has nothing to act
//                  on, the cycles are the MTP ones), a sampled request (temperature > 0), two requests at once, a max_tokens that
//                  ends within two tokens (budget drain), a model without the E1 path; replies = NDLA off
//   ndla_env       WHIRL_NDLA=0|1 parser, the env table (release.cpp) and docs/usage.md, server_main's reader and warning
// SPDX-License-Identifier: Apache-2.0

namespace ndla {

// one slot, drafting off (baseSetup(false): the mock has no MTP block and the engine none either)
ServerSetup setup(bool on, bool snap) {
    ServerSetup su = baseSetup(false);
    su.mc.parallel = 1;
    su.mc.pool_tokens = 131072;
    if (snap) {
        su.mc.replay = false;
        su.mc.snap_select = true;
        su.mc.snap_sets = 0;  // no drafts: whirl-server allocates no snapshot set (startup "0 snapshot sets")
    }
    su.eo.ngram = true;  // (the n-gram drafter runs only beside MTP / DFlash2: it must not end the lookahead)
    su.eo.ndla = on;
    return su;
}

struct Arm {
    std::vector<e1test::ReqOut> out;
    std::vector<std::string> fin;
    std::uint64_t verifies = 0, rows = 0;
    Engine::Stats es{};
    MockModel::SelCounts sc{};
};

}  // namespace ndla

void testNdlaEqual() {
    struct Case {
        const char* name;
        bool snap, relax;
        double eos_rate;
    };
    const Case cases[] = {{"replay", false, false, 0.0},      {"replay eos", false, false, 0.03}, {"snapshot+select", true, false, 0.0},
                          {"snapshot+select eos", true, false, 0.03}, {"snapshot+select relaxacc eos", true, true, 0.03}};
    for (const Case& c : cases) {
        ndla::Arm arms[2];
        for (std::uint32_t arm = 0; arm < 2; ++arm) {
            ServerSetup su = ndla::setup(arm == 1, c.snap);
            su.mc.eos_rate = c.eos_rate;
            if (c.relax) su.eo.relax.on = true;
            g_log.clear();
            TestServer srv(su);
            ndla::Arm& a = arms[arm];
            const std::vector<std::uint32_t> p0 = makePrompt(300, 1901), p1 = makePrompt(420, 1902), p2 = makePrompt(260, 1903);
            const std::pair<const std::vector<std::uint32_t>*, std::uint32_t> reqs[] = {{&p0, 120}, {&p1, 90}, {&p2, 9}, {&p0, 120}, {&p2, 3}, {&p1, 200}};
            const bool ign = c.eos_rate == 0.0;
            for (const auto& [p, mt] : reqs) {
                const HttpResult r = srv.post("/v1/completions", e1test::greedyBody(*p, mt, ign));
                CHECK_EQ(r.status, 200);
                const e1test::ReqOut o = e1test::reqOut(r);
                const std::vector<std::uint32_t> ref = srv.model().greedyReference(*p, mt, ign);
                if (o.text != decode(ref)) std::printf("  ndla_equal %s NDLA=%u: a reply differs from the greedy reference\n", c.name, arm);
                CHECK_EQ(o.text, decode(ref));
                CHECK_EQ(o.tokens, static_cast<std::int64_t>(ref.size()));
                a.out.push_back(o);
                a.fin.push_back(finishReason(r));
            }
            CHECK(waitIdle(srv, 5.0));
            a.verifies = srv.model().verifyCalls();
            a.rows = srv.model().rowsRun();
            a.es = srv.engine().stats();
            a.sc = srv.model().selCounts();
            CHECK_EQ(srv.model().poison(), 0u);
            CHECK_EQ(srv.model().e1Counts().disagree, 0u);
            CHECK_EQ(a.es.acc_fallback, 0u);
            CHECK_EQ(a.sc.bad_settles, 0u);
            std::printf("  ndla_equal %s NDLA=%u: ring %llu ahead %llu discard %llu | verifies %llu rows %llu | selects %llu given back %llu\n", c.name, arm,
                        static_cast<unsigned long long>(a.es.acc_ring), static_cast<unsigned long long>(a.es.acc_ahead),
                        static_cast<unsigned long long>(a.es.acc_discard), static_cast<unsigned long long>(a.verifies),
                        static_cast<unsigned long long>(a.rows), static_cast<unsigned long long>(a.sc.selects),
                        static_cast<unsigned long long>(a.sc.given_back));
            if (arm == 0) {
                CHECK(a.es.acc_ring == 0 && a.es.acc_ahead == 0 && a.es.acc_discard == 0);
                CHECK_EQ(g_log.count("decode: WHIRL_NDLA=1"), 0u);
                CHECK_EQ(g_log.count("decode: WHIRL_E1="), 0u);
            } else {
                CHECK_EQ(g_log.count("decode: WHIRL_NDLA=1 (drafting off:"), 1u);
                CHECK_EQ(g_log.count("decode: WHIRL_E1="), 0u);  // (the NDLA line replaces the draft-cycle lookahead's line)
                CHECK(a.es.acc_ring > 20);
                CHECK(a.es.acc_ahead > 20);
                CHECK(a.es.acc_ring + a.es.acc_discard > a.es.acc_ahead);
                if (ign) CHECK_EQ(a.es.acc_discard, 0u);  // max_tokens ends: the budget rule drained first
                if (c.snap) {
                    CHECK_EQ(a.sc.selects, a.es.acc_ahead);
                    CHECK_EQ(a.sc.settles, a.es.acc_ahead);
                    CHECK_EQ(a.sc.given_back, a.es.acc_discard);
                }
                if (c.relax) CHECK_EQ(g_log.count("E1 with relaxacc decided on the GPU"), 0u);  // (no drafts: relaxacc is inert)
            }
        }
        CHECK(arms[0].out == arms[1].out);
        CHECK(arms[0].fin == arms[1].fin);
        // the same verify cycles, plus one per token submitted ahead and dropped at the end of a request (one row each)
        CHECK_EQ(arms[1].verifies, arms[0].verifies + arms[1].es.acc_discard);
        CHECK_EQ(arms[1].rows, arms[0].rows + arms[1].es.acc_discard);
    }
}

void testNdlaEnd() {
    std::uint64_t discards = 0;
    for (const bool snap : {false, true}) {
        for (const bool by_stop : {false, true}) {
            for (const std::uint32_t seed : {1911u, 1912u, 1913u, 1914u}) {
                struct Out {
                    std::string t1, t2, t3, fr1;
                    std::uint64_t n1 = 0, c2 = 0, c3 = 0;
                };
                Out o[2];
                for (std::uint32_t arm = 0; arm < 2; ++arm) {
                    ServerSetup su = ndla::setup(arm == 1, snap);
                    su.mc.eos_rate = by_stop ? 0.0 : 0.03;
                    TestServer srv(su);
                    const std::vector<std::uint32_t> p = makePrompt(300, seed);
                    const std::vector<std::uint32_t> ref = srv.model().greedyReference(p, 200, by_stop);
                    std::vector<std::uint32_t> kept = ref;
                    HttpResult r1;
                    if (by_stop) {
                        const std::string full = decode(ref);
                        const std::string stop = full.substr(full.size() / 2, 5);
                        const std::size_t end = full.find(stop) + stop.size();
                        std::size_t want = 0;
                        while (want < ref.size() && decode(std::span<const std::uint32_t>(ref.data(), want)).size() < end) ++want;
                        kept.resize(want);
                        r1 = srv.post("/v1/completions", e1ahead::stopBody(p, 200, stop));
                        CHECK_EQ(usageCompletion(r1), static_cast<std::uint64_t>(want));
                    } else {
                        r1 = srv.post("/v1/completions", e1test::greedyBody(p, 200, false));
                        CHECK_EQ(completionText(r1), decode(ref));
                    }
                    CHECK_EQ(r1.status, 200);
                    o[arm].t1 = completionText(r1);
                    o[arm].fr1 = finishReason(r1);
                    o[arm].n1 = usageCompletion(r1);
                    // R3 (first): exactly prompt + reply - it resumes from R1's gen-end checkpoint, whose logits row gives its
                    // first token; R2: prompt + reply + eight more tokens
                    std::vector<std::uint32_t> p2 = p;
                    p2.insert(p2.end(), kept.begin(), kept.end());
                    const std::vector<std::uint32_t> p3 = p2;
                    const std::vector<std::uint32_t> more = makePrompt(8, seed + 50);
                    p2.insert(p2.end(), more.begin(), more.end());
                    const HttpResult r3 = srv.post("/v1/completions", completionBody(p3, 24));
                    CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(p3, 24, true)));
                    o[arm].t3 = completionText(r3);
                    o[arm].c3 = cachedTokens(r3);
                    const HttpResult r2 = srv.post("/v1/completions", completionBody(p2, 40));
                    CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2, 40, true)));
                    o[arm].t2 = completionText(r2);
                    o[arm].c2 = cachedTokens(r2);
                    CHECK_EQ(srv.model().poison(), 0u);
                    CHECK_EQ(srv.model().e1Counts().disagree, 0u);
                    const Engine::Stats es = srv.engine().stats();
                    CHECK_EQ(es.acc_fallback, 0u);
                    if (arm == 1) {
                        discards += es.acc_discard;
                        CHECK(es.acc_ring > 0);
                        if (snap) CHECK_EQ(srv.model().selCounts().given_back, es.acc_discard);
                    }
                }
                CHECK_EQ(o[0].t1, o[1].t1);
                CHECK_EQ(o[0].fr1, o[1].fr1);
                CHECK_EQ(o[0].n1, o[1].n1);  // nothing after the end token / stop string is emitted
                CHECK_EQ(o[0].t2, o[1].t2);
                CHECK_EQ(o[0].t3, o[1].t3);
                // the cache tiers as without NDLA: the follow-ups resume at the same positions (the gen-end checkpoint of a
                // request that ended inside the window sits at the same KV length and keeps its logits row)
                if (o[0].c2 != o[1].c2 || o[0].c3 != o[1].c3)
                    std::printf("  ndla_end snap %d stop %d seed %u: cached R2 %llu vs %llu, R3 %llu vs %llu\n", snap, by_stop, seed,
                                static_cast<unsigned long long>(o[0].c2), static_cast<unsigned long long>(o[1].c2),
                                static_cast<unsigned long long>(o[0].c3), static_cast<unsigned long long>(o[1].c3));
                std::printf("  ndla_end snap %d stop %d seed %u: R1 %llu tokens, cached R2 %llu / R3 %llu (NDLA off and on)\n", snap, by_stop, seed,
                            static_cast<unsigned long long>(o[0].n1), static_cast<unsigned long long>(o[0].c2), static_cast<unsigned long long>(o[0].c3));
                CHECK_EQ(o[0].c2, o[1].c2);
                CHECK_EQ(o[0].c3, o[1].c3);
            }
        }
    }
    std::printf("  ndla_end: tokens submitted ahead and dropped at the end of a request: %llu\n", static_cast<unsigned long long>(discards));
    CHECK(discards >= 4);
    // ---- the client goes away mid-request (a token in flight), then the prompt and a continuation come again
    for (const bool snap : {false, true}) {
        ServerSetup su = ndla::setup(true, snap);
        su.mc.cycle_us = 1000;
        TestServer srv(su);
        g_log.clear();
        const std::vector<std::uint32_t> p = makePrompt(64, 1921);
        const auto a = test::rawConnect("127.0.0.1", srv.port());
        test::rawSend(a, rawPost(srv.port(), completionBody(p, 6000, false)));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        test::rawClose(a);
        CHECK(waitIdle(srv, 5.0));
        CHECK(g_log.count("client disconnected") >= 1);
        const std::vector<std::uint32_t> ref = srv.model().greedyReference(p, 60, true);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p, 60))), decode(ref));
        std::vector<std::uint32_t> p2 = p;
        p2.insert(p2.end(), ref.begin(), ref.begin() + 30);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p2, 30))), decode(srv.model().greedyReference(p2, 30, true)));
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().e1Counts().disagree, 0u);
        CHECK(srv.engine().stats().acc_ring > 0);
    }
}

void testNdlaExcluded() {
    // ---- drafting on: NDLA has nothing to act on (said once); the cycles and replies are the MTP ones, NDLA on or off
    {
        std::string text[2];
        Engine::Stats es[2];
        std::uint64_t vf[2] = {}, rows[2] = {};
        for (std::uint32_t arm = 0; arm < 2; ++arm) {
            ServerSetup su = e1ahead::setup(0, 2);
            su.eo.ndla = arm == 1;
            g_log.clear();
            TestServer srv(su);
            const std::vector<std::uint32_t> p = makePrompt(300, 1931);
            text[arm] = completionText(srv.post("/v1/completions", completionBody(p, 80)));
            CHECK_EQ(text[arm], decode(srv.model().greedyReference(p, 80, true)));
            es[arm] = srv.engine().stats();
            vf[arm] = srv.model().verifyCalls();
            rows[arm] = srv.model().rowsRun();
            CHECK_EQ(g_log.count("decode: WHIRL_NDLA=1 (drafting off:"), 0u);
            CHECK_EQ(g_log.count("WHIRL_NDLA=1 has nothing to act on"), arm == 1 ? 1u : 0u);
            CHECK_EQ(es[arm].acc_ring, 0u);
        }
        CHECK_EQ(text[0], text[1]);
        CHECK_EQ(vf[0], vf[1]);
        CHECK_EQ(rows[0], rows[1]);
        CHECK_EQ(es[0].acc_dev, es[1].acc_dev);
    }
    // ---- a sampled request, two requests at once, a max_tokens within two tokens: no ring cycle for them, same replies
    for (const bool snap : {false, true}) {
        std::string sampled[2], two[2][2], tiny[2];
        std::uint64_t ring[3][2] = {};
        for (std::uint32_t arm = 0; arm < 2; ++arm) {
            ServerSetup su = ndla::setup(arm == 1, snap);
            su.mc.parallel = 2;
            su.mc.cycle_us = 300;
            TestServer srv(su);
            const std::vector<std::uint32_t> p = makePrompt(200, 1941), q = makePrompt(230, 1942);
            std::uint64_t r0 = srv.engine().stats().acc_ring;
            sampled[arm] = completionText(srv.post("/v1/completions",
                                                   std::format("{{\"prompt\":{},\"max_tokens\":60,\"temperature\":0.8,\"seed\":7,\"ignore_eos\":true}}", idsJson(p))));
            ring[0][arm] = srv.engine().stats().acc_ring - r0;
            r0 = srv.engine().stats().acc_ring;
            {
                HttpResult ra, rb;
                std::thread ta([&] { ra = srv.post("/v1/completions", e1test::greedyBody(p, 150, true)); });
                std::thread tb([&] { rb = srv.post("/v1/completions", e1test::greedyBody(q, 150, true)); });
                ta.join();
                tb.join();
                two[arm][0] = completionText(ra);
                two[arm][1] = completionText(rb);
                CHECK_EQ(two[arm][0], decode(srv.model().greedyReference(p, 150, true)));
                CHECK_EQ(two[arm][1], decode(srv.model().greedyReference(q, 150, true)));
            }
            r0 = srv.engine().stats().acc_ring;
            tiny[arm] = completionText(srv.post("/v1/completions", e1test::greedyBody(q, 2, true)));
            CHECK_EQ(tiny[arm], decode(srv.model().greedyReference(q, 2, true)));
            ring[2][arm] = srv.engine().stats().acc_ring - r0;
            CHECK_EQ(srv.model().poison(), 0u);
            CHECK_EQ(srv.model().e1Counts().disagree, 0u);
            CHECK_EQ(srv.engine().stats().acc_discard, 0u);
        }
        CHECK_EQ(sampled[0], sampled[1]);
        CHECK_EQ(ring[0][1], 0u);  // a sampled request: every cycle the ordinary way
        CHECK_EQ(two[0][0], two[1][0]);
        CHECK_EQ(two[0][1], two[1][1]);
        CHECK_EQ(tiny[0], tiny[1]);
        CHECK_EQ(ring[2][1], 0u);  // max_tokens 2: the budget drain rule keeps the last tokens synchronous
    }
    // ---- a model without the E1 path (snapshot mode without the select kernels): NDLA off with a warning, same reply
    {
        ServerSetup su = ndla::setup(true, true);
        su.mc.snap_select = false;
        g_log.clear();
        TestServer srv(su);
        const std::vector<std::uint32_t> p = makePrompt(200, 1951);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p, 50))), decode(srv.model().greedyReference(p, 50, true)));
        CHECK_EQ(g_log.count("WHIRL_NDLA=1: the model has no E1 path"), 1u);
        CHECK_EQ(g_log.count("decode: WHIRL_NDLA=1 (drafting off:"), 0u);
        CHECK_EQ(srv.engine().stats().acc_ring, 0u);
    }
}

void testNdlaEnv() {
    for (const auto& [s, v] : {std::pair<const char*, bool>{"0", false}, {"1", true}, {" 1 ", true}, {"\t0", false}}) {
        const std::optional<bool> r = parseNdla(s);
        CHECK(r.has_value() && *r == v);
    }
    for (const char* s : {"", "2", "on", "true", "01", "1x", "-1"}) CHECK(!parseNdla(s).has_value());
    EngineOptions o;
    CHECK(!o.ndla && !ndlaSite(o));  // default off
    o.ndla = true;
    CHECK(ndlaSite(o));
    o.use_mtp = true;
    CHECK(!ndlaSite(o));
    o.use_mtp = false;
    o.use_dflash = true;
    CHECK(!ndlaSite(o));
#ifdef WHIRL_SOURCE_DIR
    auto slurp = [](const char* rel) {
        std::ifstream in(std::string(WHIRL_SOURCE_DIR) + rel, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    const std::string rel = slurp("/src/release/release.cpp"), doc = slurp("/docs/usage.md"), sm = slurp("/src/server/server_main.cpp");
    CHECK(rel.find("\"NDLA=0|1\"") != std::string::npos);
    CHECK(doc.find("`WHIRL_NDLA=0\\|1`") != std::string::npos);
    CHECK(sm.find("settings::ndla()") != std::string::npos);
    CHECK(sm.find("WHIRL_NDLA={} is not 0 or 1; using 0") != std::string::npos);
#else
    CHECK(false);
#endif
}
