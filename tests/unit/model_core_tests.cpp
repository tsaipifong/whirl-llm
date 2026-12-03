// WHIRL unit tests of module model.core (arch025 N7: moved verbatim from the single tests/unit/unit_tests.cpp; one file
// per module, built alone as whirl-unit-model-core-tests and together in whirl-tests).
// SPDX-License-Identifier: Apache-2.0

#include "../test_check.h"
#include "../test_env.h"
#include "whirl/value_scope.h"
#include "whirl/dflash_policy.h"
#include "whirl/dspine_policy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <new>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>  // K32GetProcessMemoryInfo (arch025-surv testPlatformProcSurvivors)
#endif

using namespace whirl;
using whirl::test::g_fail;
using whirl::test::g_pass;
using whirl::test::throws;

namespace {
// ---------------------------------------------------------------------------
// DFlash2 host policy (whirl/dflash_policy.h): draft-source choice, environment, capture /
// ring sizing, draft limit, the server slot's context range and ingest plan
void testDflashPolicy() {
    namespace d = whirl::dflash;
    // --draft parsing
    CHECK(d::parseSource("mtp") == d::Source::mtp);
    CHECK(d::parseSource("dflash") == d::Source::dflash);
    CHECK(!d::parseSource("DFlash") && !d::parseSource("") && !d::parseSource("eagle"));
    CHECK_EQ(std::string(d::sourceName(d::Source::dflash)), std::string("dflash"));
    // choice: mtp stays mtp (a set WHIRL_DRAFT_MODEL is reported, not loaded)
    const std::optional<std::string> dm = std::string("D:/m/dflash2-q8_0.gguf"), none;
    {
        const d::Choice c = d::choose(d::Source::mtp, none, "", true);
        CHECK(c.source == d::Source::mtp && c.warning.empty());
        const d::Choice c2 = d::choose(d::Source::mtp, dm, "", true);
        CHECK(c2.source == d::Source::mtp && c2.warning.find("not loaded") != std::string::npos);
    }
    // dflash: every fallback is mtp with a reason; all conditions met -> dflash, silent
    CHECK(d::choose(d::Source::dflash, dm, "", true).source == d::Source::dflash);
    CHECK(d::choose(d::Source::dflash, dm, "", true).warning.empty());
    {
        const d::Choice c = d::choose(d::Source::dflash, none, "", true);
        CHECK(c.source == d::Source::mtp && c.warning.find("WHIRL_DRAFT_MODEL") != std::string::npos);
        const d::Choice c2 = d::choose(d::Source::dflash, dm, "hidden size 2048 != target 5120", true);
        CHECK(c2.source == d::Source::mtp && c2.warning.find("hidden size 2048") != std::string::npos &&
              c2.warning.find("dflash2-q8_0.gguf") != std::string::npos);
        const d::Choice c3 = d::choose(d::Source::dflash, dm, "", false);
        CHECK(c3.source == d::Source::mtp && c3.warning.find("dflash_") != std::string::npos);
        // an incompatible drafter is reported before missing kernels
        CHECK(d::choose(d::Source::dflash, dm, "x", false).warning.find("does not fit") != std::string::npos);
    }
    // --draft-model FILE vs WHIRL_DRAFT_MODEL: the command line wins, the environment is the fallback
    // (a debug override when no --draft-model is given); empty = not set (REVIEW-RC4-C P3-8)
    {
        const std::optional<std::string> cli = std::string("a.gguf"), env = std::string("b.gguf"), empty = std::string();
        CHECK(*d::resolveDraftModel(cli, none) == "a.gguf");
        CHECK(*d::resolveDraftModel(none, env) == "b.gguf");
        CHECK(*d::resolveDraftModel(cli, env) == "a.gguf");
        CHECK(*d::resolveDraftModel(cli, empty) == "a.gguf");
        CHECK(!d::resolveDraftModel(none, none) && !d::resolveDraftModel(empty, empty) && !d::resolveDraftModel(none, empty));
        // the log line names the source
        CHECK(d::draftModelNote(cli, env).find("WHIRL_DRAFT_MODEL=b.gguf ignored") != std::string::npos);
        CHECK(d::draftModelNote(none, env).find("from WHIRL_DRAFT_MODEL") != std::string::npos);
        CHECK(d::draftModelNote(cli, none).empty() && d::draftModelNote(none, none).empty() && d::draftModelNote(cli, cli).empty());
    }
    // relaxacc: MTP drafts only (DFlash2 keeps exact acceptance in fast mode)
    CHECK(d::relaxApplies(d::Source::mtp, true) && !d::relaxApplies(d::Source::mtp, false));
    CHECK(!d::relaxApplies(d::Source::dflash, true) && !d::relaxApplies(d::Source::dflash, false));
    // FR-DFL P2-3: the engine's per-slot rule (draft source codes 0 MTP, 1 n-gram, 2 DFlash2)
    CHECK(d::relaxAppliesTo(d::DraftKind::mtp, true) && !d::relaxAppliesTo(d::DraftKind::mtp, false));
    CHECK(!d::relaxAppliesTo(d::DraftKind::ngram, true) && !d::relaxAppliesTo(d::DraftKind::dflash, true));
    CHECK(static_cast<int>(d::DraftKind::mtp) == 0 && static_cast<int>(d::DraftKind::ngram) == 1 && static_cast<int>(d::DraftKind::dflash) == 2);
    // environment
    {
        std::map<std::string, std::string> envm;
        auto env = [&](const char* n) -> std::optional<std::string> {
            auto it = envm.find(n);
            if (it == envm.end()) return std::nullopt;
            return it->second;
        };
        std::vector<std::string> w;
        d::Params p = d::parseParams(env, w);
        CHECK(w.empty() && p.p_min == 0.0f && p.n_min == 0 && p.warm == 64 && !p.capture_rows);
        envm = {{"DFLASH_PMIN", "0.25"}, {"DFLASH_NMIN", "2"}, {"DFLASH_WARM", "0"}, {"DFLASH_CAPTURE_ROWS", "512"}};
        p = d::parseParams(env, w);
        CHECK(w.empty() && std::fabs(p.p_min - 0.25f) < 1e-7f && p.n_min == 2 && p.warm == 0 && p.capture_rows && *p.capture_rows == 512);
        envm = {{"DFLASH_PMIN", "1.5"}, {"DFLASH_NMIN", "-1"}, {"DFLASH_WARM", "6x"}, {"DFLASH_CAPTURE_ROWS", "0"}};
        p = d::parseParams(env, w);
        CHECK_EQ(w.size(), std::size_t{4});
        CHECK(p.p_min == 0.0f && p.n_min == 0 && p.warm == 64 && !p.capture_rows);
        w.clear();
        // FR-DFL P2-2: fewer capture rows than one verify of a full block (16) are refused
        for (const char* bad : {"4", "7", "15"}) {
            envm = {{"DFLASH_CAPTURE_ROWS", bad}};
            p = d::parseParams(env, w);
            CHECK(!p.capture_rows);
            CHECK(w.size() == 1 && w[0].find(">= 16") != std::string::npos);
            w.clear();
        }
        envm = {{"DFLASH_CAPTURE_ROWS", "16"}};
        p = d::parseParams(env, w);
        CHECK(w.empty() && p.capture_rows && *p.capture_rows == d::kMinCaptureRows);
        w.clear();
        envm = {{"DFLASH_PMIN", "1"}, {"DFLASH_NMIN", "99999999999"}, {"DFLASH_PMIN_X", "z"}};
        p = d::parseParams(env, w);
        CHECK(p.p_min == 1.0f && w.size() == 1 && w[0].find("DFLASH_NMIN") != std::string::npos);
        w.clear();
        envm = {{"DFLASH_PMIN", ".5"}};
        CHECK(d::parseParams(env, w).p_min == 0.5f && w.empty());
        envm = {{"DFLASH_PMIN", "."}};
        CHECK(d::parseParams(env, w).p_min == 0.0f && w.size() == 1);
        w.clear();
        envm = {{"DFLASH_PMIN", "0.1.2"}};
        CHECK(d::parseParams(env, w).p_min == 0.0f && w.size() == 1);
        w.clear();
        // v0252-dspine-p7: WHIRL_DFLASH_WIDTH = the most drafts per cycle (0 / unset = no cap; 0 or a non-number is refused)
        // (the map still held DFLASH_PMIN=0.1.2 from the case above: every call added its warning - start from an empty map)
        envm.clear();
        CHECK(d::parseParams(env, w).width == 0 && w.empty());
        envm = {{"DFLASH_WIDTH", "6"}};
        CHECK(d::parseParams(env, w).width == 6 && !d::parseParams(env, w).width_auto && w.empty());
        envm = {{"DFLASH_WIDTH", "auto"}};
        CHECK(d::parseParams(env, w).width_auto && d::parseParams(env, w).width == 0 && w.empty());
        envm.clear();
        CHECK(!d::parseParams(env, w).width_auto);
        for (const char* bad : {"0", "-2", "x", ""}) {
            envm = {{"DFLASH_WIDTH", bad}};
            CHECK(d::parseParams(env, w).width == 0);
            CHECK(w.size() == 1 && w[0].find("WHIRL_DFLASH_WIDTH") != std::string::npos);
            w.clear();
        }
        // the cap on the engine's per-slot draft limit
        CHECK_EQ(d::capDraftWidth(15, 0), 15u);
        CHECK_EQ(d::capDraftWidth(15, 6), 6u);
        CHECK_EQ(d::capDraftWidth(4, 6), 4u);
        CHECK_EQ(d::capDraftWidth(0, 6), 0u);
        CHECK_EQ(d::capDraftWidth(15, 1), 1u);
    }
    // capture rows / ring: the window (2048 without one), the batch caps the capture
    {
        d::Params p;
        CHECK_EQ(d::captureRows(p, 2048, 4096), 2048u);
        CHECK_EQ(d::captureRows(p, 0, 4096), 2048u);
        CHECK_EQ(d::captureRows(p, 4096, 1024), 1024u);
        p.capture_rows = 300;
        CHECK_EQ(d::captureRows(p, 2048, 4096), 300u);
        CHECK_EQ(d::ringRows(0), 2048u);
        CHECK_EQ(d::ringRows(4096), 4096u);
    }
    // ring pieces: wrap at the end, never more than the ring
    {
        d::RingPieces r = d::ringPieces(10, 5, 2048);
        CHECK(r.start == 10 && r.first == 5 && r.second == 0);
        r = d::ringPieces(2046, 5, 2048);
        CHECK(r.start == 2046 && r.first == 2 && r.second == 3);
        r = d::ringPieces(4096, 7, 2048);
        CHECK(r.start == 0 && r.first == 7 && r.second == 0);
        r = d::ringPieces(5, 3000, 2048);
        CHECK(r.start == 5 && r.first == 2043 && r.second == 5 && r.first + r.second == 2048);
        r = d::ringPieces(5, 0, 2048);
        CHECK(r.first == 0 && r.second == 0);
    }
    // draft limit: block 8 -> 7 drafts solo; shared verify rows / snapshots per slot; unfused 1
    {
        CHECK_EQ(d::draftLimit(8, 15, 15, 16, 1, true), 7u);
        CHECK_EQ(d::draftLimit(16, 15, 15, 16, 1, true), 15u);
        CHECK_EQ(d::draftLimit(8, 15, 15, 16, 2, true), 7u);
        CHECK_EQ(d::draftLimit(8, 15, 15, 16, 4, true), 3u);   // 16 rows / 4 slots - own row
        CHECK_EQ(d::draftLimit(8, 15, 15, 32, 4, true), 3u);   // snapshots 15 / 4
        CHECK_EQ(d::draftLimit(8, 15, 32, 32, 4, true), 7u);   // replay: snap_cap = vrows
        CHECK_EQ(d::draftLimit(8, 15, 15, 16, 1, false), 1u);
        CHECK_EQ(d::draftLimit(1, 15, 15, 16, 1, true), 0u);   // no drafter
        CHECK_EQ(d::draftLimit(8, 15, 15, 16, 0, true), 0u);
        CHECK_EQ(d::draftLimit(8, 15, 15, 16, 17, true), 0u);
    }
    // slot range + ingest plan (Engine::dflIngest / dflReady)
    {
        d::Range r;
        // prefill 0..99 in one forward, all captured
        d::Ingest g = d::planIngest(r, 100, 100, 0, 100, 0);
        CHECK(g.any && g.cap_row == 0 && g.n == 100 && g.pos == 0 && g.gap == 0 && r.lo == 0 && r.hi == 100);
        CHECK(d::ready(r, 100, 64) && !d::ready(r, 101, 64));
        // verify of 8 rows (slot rows 0..7), kept 3: positions 100..102
        g = d::planIngest(r, 8, 8, 0, 3, 100);
        CHECK(g.any && g.cap_row == 0 && g.n == 3 && g.pos == 100 && r.hi == 103 && r.lo == 0);
        // batched verify: this slot is rows 8..15 of 24, the capture holds the last 16 rows (8..23)
        g = d::planIngest(r, 16, 24, 8, 2, 103);
        CHECK(g.any && g.cap_row == 0 && g.n == 2 && g.pos == 103 && r.hi == 105);
        // capture of only the last 4 rows of a 2048-row chunk: a gap, the run restarts
        g = d::planIngest(r, 4, 2048, 0, 2048, 105);
        CHECK(g.any && g.cap_row == 0 && g.n == 4 && g.pos == 105 + 2044 && g.gap == 2044 && r.lo == 2149 && r.hi == 2153);
        CHECK(!d::ready(r, 2153, 64) && d::ready(r, 2153, 4) && d::ready(r, 2153, 0));
        // rows entirely outside the capture: gap counted, range untouched
        const d::Range before = r;
        g = d::planIngest(r, 4, 16, 0, 8, 2153);
        CHECK(!g.any && g.gap == 8 && r.lo == before.lo && r.hi == before.hi);
        // restore point (dflReset at 500): ready after warm rows
        r = d::Range{500, 500};
        CHECK(!d::ready(r, 500, 64));
        g = d::planIngest(r, 64, 64, 0, 64, 500);
        CHECK(d::ready(r, 564, 64) && r.lo == 500);
        d::Range r0{0, 10};
        CHECK(d::ready(r0, 10, 64));  // short prompt: min(pos, warm)
        CHECK_EQ(d::planIngest(r0, 8, 8, 0, 0, 10).n, 0u);
    }
    // FR-DFL P3-3: prefix reuse trims the run to positions < reuse that the ring still holds
    {
        d::Trim t = d::trimForReuse(d::Range{0, 5000}, 2000, 2048);  // ring holds 2952..4999: nothing below 2000
        CHECK(t.reset && t.r.lo == 2000 && t.r.hi == 2000);
        t = d::trimForReuse(d::Range{0, 3000}, 2000, 2048);  // ring holds 952..2999: [952, 2000) stays
        CHECK(!t.reset && t.r.lo == 952 && t.r.hi == 2000);
        t = d::trimForReuse(d::Range{0, 1500}, 2000, 2048);  // all in the ring, below reuse: unchanged
        CHECK(!t.reset && t.r.lo == 0 && t.r.hi == 1500);
        t = d::trimForReuse(d::Range{100, 5000}, 4000, 0);  // no ring limit: the old rule
        CHECK(!t.reset && t.r.lo == 100 && t.r.hi == 4000);
        t = d::trimForReuse(d::Range{3500, 5000}, 3000, 2048);  // run started after reuse: nothing left
        CHECK(t.reset && t.r.lo == 3000 && t.r.hi == 3000);
        t = d::trimForReuse(d::Range{0, 0}, 500, 2048);  // empty run: no reset (the next ingest counts the gap)
        CHECK(!t.reset && t.r.lo == 0 && t.r.hi == 0);
    }
    // FR-DFL P2-2: whirl chat's ingest after a verify (verifyIngest): capture rows < verify rows never
    // index before the capture buffer (was cap_n - (nd + 1): 4 - 8 wrapped to 4294967292)
    {
        d::Ingest g = d::verifyIngest(8, 8, 3, 100);  // full capture: rows 0..2 kept
        CHECK(g.any && g.cap_row == 0 && g.n == 3 && g.pos == 100 && g.gap == 0);
        g = d::verifyIngest(4, 8, 8, 100);  // capture holds verify rows 4..7, all kept
        CHECK(g.any && g.cap_row == 0 && g.n == 4 && g.pos == 104 && g.gap == 4 && g.cap_row + g.n <= 4);
        g = d::verifyIngest(4, 8, 6, 100);  // kept rows 0..5: rows 4, 5 are capture rows 0, 1
        CHECK(g.any && g.cap_row == 0 && g.n == 2 && g.pos == 104);
        g = d::verifyIngest(4, 8, 2, 100);  // kept rows 0..1 are not in the capture
        CHECK(!g.any && g.n == 0);
        g = d::verifyIngest(2048, 8, 8, 7);  // capture larger than the verify (cap_n = rows of the last forward)
        CHECK(g.any && g.cap_row == 0 && g.n == 8 && g.pos == 7);
    }
}


// OVH-C1: the MTP draft window (Model::attn_win) must be restored when the draft attention throws,
// otherwise the next request's trunk attention would inherit the window and drop keys.
void testValueScope() {
    std::int32_t win = 0;
    {
        whirl::ValueScope<std::int32_t> s(win, 0x4005);
        CHECK_EQ(win, 0x4005);
    }
    CHECK_EQ(win, 0);
    bool threw = false;
    try {
        whirl::ValueScope<std::int32_t> s(win, 0x4005);
        throw std::runtime_error("attnBlock failed");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(win, 0);  // restored by the destructor during unwinding
    win = 7;           // a nested scope restores the previous value, not blindly 0
    {
        whirl::ValueScope<std::int32_t> s(win, 9);
        CHECK_EQ(win, 9);
    }
    CHECK_EQ(win, 7);
}

// v0252-dspine-p2 (PLAN V1-151 U8 / U9): the DSpine tail rules of whirl/dspine_policy.h (the kernels dspine_cand /
// dspine_chain follow them; tests/kernels/test_dspine.cpp compares GPU == these on the GPU)
void testDSpinePolicy() {
    namespace d = whirl::dspine;
    // width -> block rows: width + 1, capped at the trained block; 0 = whole block; degenerate blocks unchanged
    CHECK_EQ(d::blockRows(0, 16), 16u);
    CHECK_EQ(d::blockRows(15, 16), 16u);
    CHECK_EQ(d::blockRows(40, 16), 16u);
    CHECK_EQ(d::blockRows(3, 16), 4u);
    CHECK_EQ(d::blockRows(1, 16), 2u);
    CHECK_EQ(d::blockRows(0, 1), 1u);
    // v0252-dspine-p6: the tiled attention kernel only with the kernel present, head size 128 and no WHIRL_DSPINE_ATTN_OLD;
    // its grid covers the block rows in groups of 16
    CHECK(d::tileAttn(true, 128, false));
    CHECK(!d::tileAttn(true, 128, true));
    CHECK(!d::tileAttn(false, 128, false));
    CHECK(!d::tileAttn(true, 256, false));
    CHECK(!d::tileAttn(true, 64, false));
    CHECK_EQ(d::tileAttnRowBlocks(16), 1u);
    CHECK_EQ(d::tileAttnRowBlocks(2), 1u);
    CHECK_EQ(d::tileAttnRowBlocks(17), 2u);
    CHECK_EQ(d::tileAttnRowBlocks(32), 2u);
    // candidate ordering: ascending ids per row (key order in, as dflash_topk writes it), senders = anchor row, then rows i-1
    {
        const int n = 3, K = 4;
        const std::int32_t key[n * K] = {50, 7, 900, 8, 3, 2, 1, 0, 248319, 10, 248070, 11};
        std::int32_t cand[n * K], sid[n * K];
        d::orderCandidates(key, n, K, 4242, cand, sid);
        const std::int32_t want_c[n * K] = {7, 8, 50, 900, 0, 1, 2, 3, 10, 11, 248070, 248319};
        const std::int32_t want_s[n * K] = {4242, 4242, 4242, 4242, 7, 8, 50, 900, 0, 1, 2, 3};
        bool ok_c = true, ok_s = true;
        for (int i = 0; i < n * K; ++i) {
            ok_c = ok_c && cand[i] == want_c[i];
            ok_s = ok_s && sid[i] == want_s[i];
        }
        CHECK(ok_c);
        CHECK(ok_s);
        // already sorted rows stay as they are; one row: senders are all the anchor
        std::int32_t c1[K], s1[K];
        const std::int32_t sorted[K] = {1, 2, 3, 4};
        d::orderCandidates(sorted, 1, K, 9, c1, s1);
        CHECK(c1[0] == 1 && c1[1] == 2 && c1[2] == 3 && c1[3] == 4 && s1[0] == 9 && s1[3] == 9);
    }
    // chain walk: sender 0 first, the pick becomes the next sender, first maximum on ties, p_min stop, n_min drop
    {
        const int n = 3, K = 3;
        // table[i][sender][c]
        const float t[n * K * K] = {
            // row 0: sender 0 -> lane 2
            0.f, 1.f, 5.f, /* sender 1 */ 9.f, 0.f, 0.f, /* sender 2 */ 9.f, 0.f, 0.f,
            // row 1: sender 2 -> lanes 0 and 1 tie at 4 -> lane 0 (first maximum)
            0.f, 9.f, 0.f, /* sender 1 */ 0.f, 0.f, 9.f, /* sender 2 */ 4.f, 4.f, 1.f,
            // row 2: sender 0 -> lane 1, flat-ish (prob of the max ~0.39)
            1.f, 1.2f, 0.9f, /* sender 1 */ 0.f, 0.f, 0.f, /* sender 2 */ 0.f, 0.f, 0.f};
        const std::int32_t cand[n * K] = {10, 11, 12, 20, 21, 22, 30, 31, 32};
        const std::vector<std::int32_t> a = d::chainWalk(t, cand, n, K, 0.f, 0);
        CHECK(a.size() == 3 && a[0] == 12 && a[1] == 20 && a[2] == 31);
        // p_min 0.45: row 0 (~0.98) and row 1 (tie, max prob ~0.49) pass, row 2 (~0.39) stops the chain
        const std::vector<std::int32_t> b = d::chainWalk(t, cand, n, K, 0.45f, 0);
        CHECK(b.size() == 2 && b[0] == 12 && b[1] == 20);
        // p_min 0.6: the tie row stops it after one draft; n_min 2 then drops everything
        CHECK(d::chainWalk(t, cand, n, K, 0.6f, 0).size() == 1);
        CHECK(d::chainWalk(t, cand, n, K, 0.6f, 2).empty());
        CHECK(d::chainWalk(t, cand, n, K, 0.f, 3).size() == 3);
        CHECK(d::chainWalk(t, cand, n, K, 0.f, 4).empty());
        // n = 0: nothing
        CHECK(d::chainWalk(t, cand, 0, K, 0.f, 0).empty());
    }
    // v0252-dspine-p3 (U10): --draft dspine is the block-drafter path (Source::dflash) and needs a DSpine file; --draft dflash
    // takes either drafter by its arch
    {
        namespace f = whirl::dflash;
        CHECK(f::parseSource("dspine") == f::Source::dflash);
        CHECK(!f::parseSource("DSpine") && !f::parseSource("dspine2"));
        CHECK(f::archMismatch("dspine", "dspine").empty());
        CHECK(f::archMismatch("dflash", "dspine").empty());
        CHECK(f::archMismatch("dflash", "dflash").empty());
        CHECK(f::archMismatch("mtp", "dflash").empty());
        const std::string why = f::archMismatch("dspine", "dflash");
        CHECK(why.find("--draft dspine") != std::string::npos && why.find("'dflash'") != std::string::npos);
        const f::Choice ch = f::choose(f::Source::dflash, std::string("dflash2.gguf"), why, true);
        CHECK(ch.source == f::Source::mtp && ch.warning.find("using MTP drafts") != std::string::npos);
    }
    // v0252-dspine-p3 (U10): the DSpine VRAM estimate, every Model::dspineSetup allocation counted once (hand sum below)
    {
        d::MemInput in;
        in.weights = 1000;
        in.n_layer = 1, in.n_embd = 4, in.n_head = 2, in.n_head_kv = 1, in.head_dim = 2, in.n_ff = 6;
        in.block = 3, in.window = 0, in.code_size = 2, in.rank = 1, in.head_topk = 2;
        in.n_target_layers = 2, in.target_embd = 4, in.vocab = 10, in.capture_rows = 8, in.slots = 1;
        in.snap_sets = 3, in.snap_set_bytes = 100;
        const whirl::dflash::Mem m = d::memory(in);
        CHECK_EQ(m.weights, 1000u);
        CHECK_EQ(m.capture, 2u * 8 * 4 * 4);                 // target layers x capture rows x target embd x f32
        CHECK_EQ(m.rings, 1u * (1 * 2 * 2048 * 2 * 4 + 2048 * 4));  // window 0 -> ring 2048; K and V per layer + positions
        // block rows B = 3: ids, pos (2); x, xin, h, o, nrm, delta, raw (7 E = 28); q, att (2 qw = 8); kb, vb (2 kvw = 4);
        // g, u (2 F = 12); rms (1); proj, z (2 C = 4); packed (3 R = 3); msg (R = 1) -> 63 floats a row = 756 B; anchor code
        // C = 8 B. Tail, n K = 2 x 2 = 4: logits 2 x 10 (80 B), ckey / cval / cand / sid (64), ecb (32), gv (32), mgv (16),
        // dref / refn / hrows (192), table (32), out 3 (12) = 460 B. Ingest rows min(8, 2048) = 8: 8 x (E 4 + 2 kvw 4 + 1) x 4 = 288.
        CHECK_EQ(m.scratch, 756u + 8 + 460 + 8 * (4 + 2 * 2 + 1) * 4);
        CHECK_EQ(m.snapshots, 300u);
        CHECK_EQ(m.total(), m.weights + m.capture + m.rings + m.scratch + m.snapshots);
        // the real DSpine-b16 on the 27B: rings 5 layers x K, V x 8192 rows x 8 x 128 f32 + positions = 335,577,088 B a slot
        d::MemInput r;
        r.n_layer = 5, r.n_embd = 5120, r.n_head = 32, r.n_head_kv = 8, r.head_dim = 128, r.n_ff = 17408;
        r.block = 16, r.window = 8192, r.code_size = 1024, r.rank = 512, r.head_topk = 16;
        r.n_target_layers = 5, r.target_embd = 5120, r.vocab = 248320, r.capture_rows = 2048, r.slots = 2;
        CHECK_EQ(d::memory(r).rings, 2ull * 335577088ull);
    }
}

}  // namespace

// the old main()'s calls of this module, in their order (tests/unit/unit_tests.cpp ORDER lists all modules)
const whirl::test::Suite& unitSuite_model_core() {
    static const whirl::test::Suite s{"model.core",
                                      {
                                          {"testValueScope", [] { testValueScope(); }},
                                          {"testDflashPolicy", [] { testDflashPolicy(); }},
                                          {"testDSpinePolicy", [] { testDSpinePolicy(); }},
                                      },
                                      nullptr};
    return s;
}

#ifndef WHIRL_UNIT_ALL  // this module's own program (cmake/unit.cmake whirl-unit-*-tests, or an isolated build of this file)
int main(int argc, char** argv) {
    return whirl::test::runSuites({&unitSuite_model_core()}, argc, argv, [] { whirl::test::clearWhirlEnv(); });
}
#endif
