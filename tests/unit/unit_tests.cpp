// whirl-tests: every module's host-side unit tests in one program (no GPU, no model files needed).
// arch025 N7: the tests live in one file per module, tests/unit/<module>_tests.cpp, each also built alone as
// whirl-unit-<module>-tests (CMakeLists.txt whirl_unit_test; release_gate cpu_unit_<module>). This program runs them all
// in the order of the old single main() and fails setup (exit 2) when a module's case is missing from ORDER or ORDER
// names a case no module has, so a test cannot drop out of whirl-tests unnoticed.
//   whirl-tests [--list] [--only NAME[,NAME...]]      last line "unit tests: N passed, M failed"
// SPDX-License-Identifier: Apache-2.0

#include "../test_check.h"
#include "../test_env.h"

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

const whirl::test::Suite& unitSuite_release();
const whirl::test::Suite& unitSuite_accept_policy();
const whirl::test::Suite& unitSuite_json();
const whirl::test::Suite& unitSuite_tokenizer();
const whirl::test::Suite& unitSuite_gguf();
const whirl::test::Suite& unitSuite_chat();
const whirl::test::Suite& unitSuite_mem_fit();
const whirl::test::Suite& unitSuite_server_kv_fit();  // arch025-iso4: split off mem_fit_tests.cpp
const whirl::test::Suite& unitSuite_contract();
const whirl::test::Suite& unitSuite_kernels_gemm();
const whirl::test::Suite& unitSuite_kernels_moe();  // v0251-a7port (feat026-moep schedule replay)
const whirl::test::Suite& unitSuite_kernels_sample();  // v0252-f1arg (multi-block verify argmax keys / rank model)
const whirl::test::Suite& unitSuite_model_core();
const whirl::test::Suite& unitSuite_hip_runtime();
const whirl::test::Suite& unitSuite_platform_paths();
const whirl::test::Suite& unitSuite_cli();
const whirl::test::Suite& unitSuite_platform_env();
const whirl::test::Suite& unitSuite_platform_console();
const whirl::test::Suite& unitSuite_platform_proc();
const whirl::test::Suite& unitSuite_hip_leak();
const whirl::test::Suite& unitSuite_spec_sample();
const whirl::test::Suite& unitSuite_hip_mem();
const whirl::test::Suite& unitSuite_mem_wddm_watch();
const whirl::test::Suite& unitSuite_mem_governor();
const whirl::test::Suite& unitSuite_gpu_select();
const whirl::test::Suite& unitSuite_platform_fs();

namespace {

struct OrderRow {
    const char* module;
    const char* name;
};

// the old main()'s calls, in order, with its #if conditions
const OrderRow kOrder[] = {
#if WHIRL_TEST_DLL_DEPS
    {"release", "testDllDeps"},
#endif
    {"release", "testSharedHelpersN6"},
    {"accept_policy", "testRelaxAccept"},
    {"accept_policy", "testRelaxRank"},  // v0252-f1
    {"accept_policy", "testSpecAccept"},  // v0252-e1p1 (feat026-acc port: kernels/spec_accept.h vs the host accept path)
    {"json", "testJson"},
    {"tokenizer", "testUnicode"},
    {"gguf", "testGguf"},
    {"gguf", "testGgufHardening"},
    {"tokenizer", "testTokenizerByteTokens"},
    {"tokenizer", "testTokenizerQwen4IgnoreMerges"},  // v0252-qwen4-tok
    {"tokenizer", "testTokenizerQwen4Vectors"},       // v0252-qwen4-tok (GGUF parts: WHIRL_TEST_QWEN4_GGUF / _QWEN35_GGUF)
    {"chat", "testChat"},
    {"chat", "testJsonFields"},
    {"chat", "testChatQwen4"},                         // v0252-qwen4-tok
    {"chat", "testChatQwen4Vectors"},                  // v0252-qwen4-tok (vs the GGUF template via llama.cpp b12969 Jinja)
    {"mem.fit", "testVramLimit"},
    {"mem.fit", "testCardDefaults"},
    {"contract", "testNumerics"},
    {"contract", "testNumericsPlan"},
    {"contract", "testKvChoice"},
    {"contract", "testKvEstimateCaps"},
    {"kernels.gemm", "testMxInject"},  // v0251-a3port (feat026-fdq: between testKvEstimateCaps and testKernelFetchBounds)
    {"kernels.gemm", "testKernelFetchBounds"},
    {"kernels.gemm", "testFqRaster"},  // v0252-8sbal
    {"kernels.gemm", "testGemvhDirectMap"},  // v0252-c2port (feat026-gemvh: right after testKernelFetchBounds)
    {"kernels.gemm", "testGemvhTuneDefault"},  // v0252-c2acc (gfx1201 precise gemvh default = m1_q1)
    {"kernels.moe", "testMoepSchedule"},  // v0251-a7port
    {"kernels.moe", "testMoeSkipRef"},  // v0252-f5 (moeskip host reference)
    {"kernels.moe", "testMoepDhsMap"},  // v0252-8smoe2 (C: coalesced f16 epilogue maps)
    {"kernels.moe", "testMoepFqMap"},   // v0252-8smoe2 (E: fused-dequant fetch map)
    {"kernels.moe", "testMoepFixSum"},  // v0252-8sdet (COMB 6: order-independent fixed-point combine)
    {"kernels.moe", "testMoepFixReuse"},  // v0252-8sdet round 4 (the region left zero: reuse without a clear)
    {"kernels.sample", "testArgmaxKeys"},       // v0252-f1arg (feat026-argmax's key check)
    {"kernels.sample", "testArgmaxRankModel"},  // v0252-f1arg
    {"model.core", "testValueScope"},
    {"hip.runtime", "testLaunchDigest"},
    {"hip.runtime", "testLaunchDigestLayout"},
    {"hip.runtime", "testLaunchDigestZeroAndAdjacent"},
    {"hip.runtime", "testLaunchRawCap"},
    {"hip.runtime", "testAllocLog"},
    {"hip.runtime", "testLogNamesUnique"},
    {"platform.paths", "testPlatformPaths"},
    {"cli", "testDFlashDumpDir"},
#if defined(_WIN32)
    {"platform.paths", "testLocalAppDataChild"},
#endif
    {"platform.paths", "testTune5Name"},  // PATH-256 P2
#if defined(_WIN32)
    {"platform.paths", "testLocalAppDataBudget"},  // PATH-256 P3
#endif
#if defined(_WIN32)
    {"hip.runtime", "testEnvPathsChild"},
#endif
    {"platform.env", "testPlatformEnv"},
    {"hip.runtime", "testPl1bEnvReads"},
    {"hip.runtime", "testLogFolderEmpty"},
    {"platform.console", "testPlatformConsoleTime"},
    {"platform.proc", "testPlatformProc"},
#if defined(_WIN32)
    {"platform.proc", "testPlatformProcSurvivors"},
#endif
    {"hip.leak", "testLeakCount"},
    {"hip.leak", "testLeakSwitch"},
    {"spec.sample", "testSpecSample"},
    {"model.core", "testDflashPolicy"},
    {"hip.mem", "testLocalMemTaken"},
    {"hip.mem", "testUmaCheck"},
    {"mem.wddm_watch", "testWddmWatch"},
    {"server.kv_fit", "testPoolBudget"},
    {"server.kv_fit", "testPoolMargin"},
    {"server.kv_fit", "testStartupFit"},
    {"server.kv_fit", "testB0SizingFollowUps"},
    {"server.kv_fit", "testVisionPoolReserve"},
    {"server.kv_fit", "testKvRoom"},
    {"server.kv_fit", "testSlotFixed"},
    {"server.kv_fit", "testPreloadAdjust"},
    {"server.kv_fit", "testUmaFixed"},
    {"mem.governor", "testMemGovernor"},
    {"mem.governor", "testMemGovernorGrowOvershoot"},
    {"gpu_select", "testGpuSelect"},
    {"platform.fs", "testFsMappedOpen"},
    {"platform.fs", "testPathLengthNote"},  // PATH-256 2c #5
#if WHIRL_WITH_HIP && defined(_WIN32)
    {"gpu_select", "testProbeChild"},
#endif
};

}  // namespace

int main(int argc, char** argv) {
    const std::vector<const whirl::test::Suite*> suites = {
        &unitSuite_release(),
        &unitSuite_accept_policy(),
        &unitSuite_json(),
        &unitSuite_tokenizer(),
        &unitSuite_gguf(),
        &unitSuite_chat(),
        &unitSuite_mem_fit(),
        &unitSuite_server_kv_fit(),
        &unitSuite_contract(),
        &unitSuite_kernels_gemm(),
        &unitSuite_kernels_moe(),
        &unitSuite_kernels_sample(),
        &unitSuite_model_core(),
        &unitSuite_hip_runtime(),
        &unitSuite_platform_paths(),
        &unitSuite_cli(),
        &unitSuite_platform_env(),
        &unitSuite_platform_console(),
        &unitSuite_platform_proc(),
        &unitSuite_hip_leak(),
        &unitSuite_spec_sample(),
        &unitSuite_hip_mem(),
        &unitSuite_mem_wddm_watch(),
        &unitSuite_mem_governor(),
        &unitSuite_gpu_select(),
        &unitSuite_platform_fs(),
    };
    const int child_rc = whirl::test::runChildModes(suites, argc, argv);  // helper modes (the tests run this program as a child)
    if (child_rc >= 0) return child_rc;
    bool list = false;
    std::set<std::string> only;
    if (!whirl::test::parseArgs(argc, argv, &list, &only)) return 2;
    // every case of every suite exactly once in kOrder, and nothing else
    std::map<std::pair<std::string, std::string>, const whirl::test::Case*> cases;
    for (const whirl::test::Suite* s : suites)
        for (const whirl::test::Case& c : s->cases) cases[{s->module, c.name}] = &c;
    std::set<std::pair<std::string, std::string>> seen;
    int bad = 0;
    for (const OrderRow& r : kOrder) {
        const std::pair<std::string, std::string> k{r.module, r.name};
        if (!cases.count(k) || !seen.insert(k).second) {
            std::printf("unit tests: ORDER row %s %s has no case (or is listed twice)\n", r.module, r.name);
            ++bad;
        }
    }
    for (const auto& [k, c] : cases)
        if (!seen.count(k)) {
            std::printf("unit tests: case %s %s is not in ORDER\n", k.first.c_str(), k.second.c_str());
            ++bad;
        }
    if (bad) return 2;
    for (const std::string& n : only) {
        bool found = false;
        for (const OrderRow& r : kOrder) found = found || n == r.name;
        if (!found) {
            std::fprintf(stderr, "unknown test '%s' (--list)\n", n.c_str());
            return 2;
        }
    }
    if (list) {
        for (const OrderRow& r : kOrder) std::printf("%s %s\n", r.module, r.name);
        return 0;
    }
    whirl::test::clearWhirlEnv();  // FR-TEST P3-11
    std::map<std::string, std::pair<int, int>> per;  // module -> passed, failed
    for (const OrderRow& r : kOrder) {
        if (!only.empty() && !only.count(r.name)) continue;
        const int p0 = whirl::test::g_pass, f0 = whirl::test::g_fail;
        whirl::test::runCase(*cases[{r.module, r.name}]);
        per[r.module].first += whirl::test::g_pass - p0;
        per[r.module].second += whirl::test::g_fail - f0;
    }
    for (const whirl::test::Suite* s : suites)
        if (per.count(s->module)) std::printf("%s tests: %d passed, %d failed\n", s->module, per[s->module].first, per[s->module].second);
    std::printf("unit tests: %d passed, %d failed\n", whirl::test::g_pass, whirl::test::g_fail);
    return whirl::test::g_fail ? 1 : 0;
}
