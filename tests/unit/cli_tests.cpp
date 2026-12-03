// WHIRL unit tests of module cli (arch025 N7: moved verbatim from the single tests/unit/unit_tests.cpp; one file
// per module, built alone as whirl-unit-cli-tests and together in whirl-tests).
// SPDX-License-Identifier: Apache-2.0

#include "../test_check.h"
#include "../test_env.h"
#include "cli/dflash_dump.h"
#include "cli/dspine_check.h"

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
// arch025-gaptests G19 (X4 report): bug-emptyrootpaths (37ad538) (c), an empty WHIRL_DFLASH_DUMP means no dump. The
// dump itself runs only in a GPU whirl chat --draft dflash, so the rule cmd_chat.cpp applies is pinned here.
static void testDFlashDumpDir() {
    using OS = std::optional<std::string>;
    CHECK(!cli::dflashDumpDir(std::nullopt));         // unset: no dump
    CHECK(!cli::dflashDumpDir(OS("")));               // set but empty: no dump (before: "" -> create_directories("") threw)
    CHECK(cli::dflashDumpDir(OS("D:\\dump")) == OS("D:\\dump"));  // a folder: that folder, unchanged
    CHECK(cli::dflashDumpDir(OS(" ")) == OS(" "));    // only the empty string is "no dump" (as --kv-ssd-dir "")
    CHECK(cli::dflashDumpDir(OS(".")) == OS("."));
}

// v0252-dspine-p3 (PLAN V1-151 U11 / U13): the comparison rules of whirl dspine-check (src/cli/dspine_check.h)
static void testDSpineCheckRules() {
    namespace d = cli::dspine_check;
    // rel. L2: exact 0, a known ratio, size mismatch = inf
    const std::vector<float> ref = {3.f, 4.f}, same = {3.f, 4.f}, off = {3.f, 4.5f}, shorter = {3.f};
    CHECK(d::relL2(same, ref) == 0.0);
    CHECK(std::fabs(d::relL2(off, ref) - 0.1) < 1e-12);  // |(0, 0.5)| / |(3, 4)| = 0.5 / 5
    CHECK(std::isinf(d::relL2(shorter, ref)));
    // table rows: row i needs cand[i] and cand[i - 1] equal (the predecessor's candidates are row i's senders)
    const std::size_t P = 5, K = 2;
    std::vector<std::int32_t> wc(P * K);
    for (std::size_t i = 0; i < wc.size(); ++i) wc[i] = static_cast<std::int32_t>(i);
    auto rowsWith = [&](std::initializer_list<std::size_t> bad) {
        std::vector<std::int32_t> rc = wc;
        for (std::size_t i : bad) rc[i * K] += 100;
        return d::tableRows(wc, rc, P, K);
    };
    CHECK((rowsWith({}) == std::vector<std::size_t>{0, 1, 2, 3, 4}));
    CHECK((rowsWith({2}) == std::vector<std::size_t>{0, 1, 4}));   // row 3 reads row 2's candidates as senders
    CHECK((rowsWith({0}) == std::vector<std::size_t>{2, 3, 4}));
    CHECK((rowsWith({4}) == std::vector<std::size_t>{0, 1, 2, 3}));
    CHECK((rowsWith({1, 3}) == std::vector<std::size_t>{0}));
    CHECK(d::tableRows(wc, std::vector<std::int32_t>(3), P, K).empty());  // short input: nothing comparable
    {
        std::vector<std::int32_t> rc = wc;
        rc[2 * K + 1] += 1;
        CHECK_EQ(d::sameCandRows(wc, rc, P, K), 4u);
    }
    // drafts: common prefix
    const std::vector<std::int32_t> a = {5, 6, 7, 8}, b = {5, 6, 9}, e;
    CHECK_EQ(d::commonPrefix(a, b), 2u);
    CHECK_EQ(d::commonPrefix(a, a), 4u);
    CHECK_EQ(d::commonPrefix(a, e), 0u);
    // context rows: positions both hold, in the order of the first list
    const std::vector<std::int32_t> wp = {10, 11, 12, 13}, rp = {12, 13, 14, 10};
    const auto cr = d::commonRows(wp, rp);
    CHECK(cr.size() == 3 && cr[0] == std::make_pair(std::size_t{0}, std::size_t{3}) && cr[1] == std::make_pair(std::size_t{2}, std::size_t{0}) &&
          cr[2] == std::make_pair(std::size_t{3}, std::size_t{1}));
    // shared top logits: only ids both rows list, matched by id (key order may differ)
    const std::vector<std::int32_t> wid = {7, 9, 1, 2}, rid = {9, 8, 2, 1};
    const std::vector<float> wv = {1.f, 2.f, 3.f, 4.f}, rv = {2.5f, 0.f, 4.5f, 3.5f};
    const auto sh = d::sharedTopLogits(wid, wv, rid, rv, 2, 2);
    CHECK((sh.first == std::vector<float>{2.f, 3.f, 4.f}));
    CHECK((sh.second == std::vector<float>{2.5f, 3.5f, 4.5f}));
}

}  // namespace

// the old main()'s calls of this module, in their order (tests/unit/unit_tests.cpp ORDER lists all modules)
const whirl::test::Suite& unitSuite_cli() {
    static const whirl::test::Suite s{"cli",
                                      {
                                          {"testDFlashDumpDir", [] { testDFlashDumpDir(); }},
                                          {"testDSpineCheckRules", [] { testDSpineCheckRules(); }},
                                      },
                                      nullptr};
    return s;
}

#ifndef WHIRL_UNIT_ALL  // this module's own program (cmake/unit.cmake whirl-unit-*-tests, or an isolated build of this file)
int main(int argc, char** argv) {
    return whirl::test::runSuites({&unitSuite_cli()}, argc, argv, [] { whirl::test::clearWhirlEnv(); });
}
#endif
