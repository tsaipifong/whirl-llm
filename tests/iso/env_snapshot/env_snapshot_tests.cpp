// whirl-iso-env-snapshot-tests: src/config/env_snapshot.cpp built alone with the platform environment layer
// (ARCH-1 8.5 isolation, arch025-lane2 D2.2). The full table test (every name against the model's readers) stays in
// whirl-model-tests (testEnvSnapshot*, tests/model/env_table.expected.txt); this program checks the module's own rules.
// SPDX-License-Identifier: Apache-2.0
#include "iso/iso_test.h"
#include "config/env_get.h"
#include "config/env_snapshot.h"
#include "platform/env.h"

#include <optional>
#include <set>
#include <string_view>
#include <stdexcept>
#include <string>

namespace {

using whirl::config::EnvSnapshot;

void testEnvGetFlag() {
    whirl::platform::env::set("WHIRL_ISO_ENVSNAP_T", "");
    ISO_CHECK(!whirl::envGet("ISO_ENVSNAP_T"));  // _putenv_s with "" removes the variable
    ISO_CHECK(!whirl::envFlag("ISO_ENVSNAP_T"));
    ISO_CHECK(whirl::envFlag("ISO_ENVSNAP_T", true));
    whirl::platform::env::set("WHIRL_ISO_ENVSNAP_T", "0");
    ISO_CHECK(whirl::envGet("ISO_ENVSNAP_T") == std::string("0"));
    ISO_CHECK(!whirl::envFlag("ISO_ENVSNAP_T", true));
    whirl::platform::env::set("WHIRL_ISO_ENVSNAP_T", "auto");
    ISO_CHECK(whirl::envFlag("ISO_ENVSNAP_T"));
    whirl::platform::env::set("WHIRL_ISO_ENVSNAP_T", "");
}

void testNamesUnique() {
    const auto& n = EnvSnapshot::names();
    std::set<std::string> names;
    for (const auto& e : n) names.insert(e.name);
    ISO_CHECK(names.size() == EnvSnapshot::n_names);
    std::size_t same_field = 0;  // member pointers have no order: pairwise
    for (std::size_t i = 0; i < n.size(); ++i)
        for (std::size_t j = i + 1; j < n.size(); ++j) same_field += n[i].field == n[j].field ? 1 : 0;
    ISO_CHECK(same_field == 0);
}

void testFromValuesAndGet() {
    const EnvSnapshot s = EnvSnapshot::fromValues({{"FP8", std::string("1")}, {"KV", std::string("q8h")}});
    ISO_CHECK(s.fp8 == std::string("1"));
    ISO_CHECK(s.get("KV") == std::string("q8h"));
    ISO_CHECK(!s.get("GDN_WMMA"));
    // v0252-f1arg3: WHIRL_ARGMAX_MB (the gfx1201 multi-block verify argmax switch) is read once with the load's snapshot
    const EnvSnapshot am = EnvSnapshot::fromValues({{"ARGMAX_MB", std::string("2")}});
    ISO_CHECK(am.argmax_mb == std::string("2") && am.get("ARGMAX_MB") == std::string("2"));
    bool threw = false;
    try {
        (void)EnvSnapshot::fromValues({{"NOT_A_NAME", std::string("1")}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    ISO_CHECK(threw);
    threw = false;
    try {
        (void)s.get("NOT_A_NAME");
    } catch (const std::logic_error&) {
        threw = true;
    }
    ISO_CHECK(threw);
}

void testCaptureReadsEnv() {
    whirl::platform::env::set("WHIRL_FP8", "0");
    const EnvSnapshot s = EnvSnapshot::capture();
    ISO_CHECK(s.fp8 == std::string("0"));
    whirl::platform::env::set("WHIRL_FP8", "");
    ISO_CHECK(!EnvSnapshot::capture().fp8);
}

void testFlagAndForwardEnv() {
    ISO_CHECK(!EnvSnapshot::flag(std::nullopt));
    ISO_CHECK(EnvSnapshot::flag(std::nullopt, true));
    ISO_CHECK(EnvSnapshot::flag(std::string("")));
    ISO_CHECK(!EnvSnapshot::flag(std::string("0"), true));
    const auto f = whirl::config::forwardEnv(EnvSnapshot::fromValues({{"PREC_GEMVH", std::string("0x")}, {"PREC_GS", std::string("abc")}}));
    ISO_CHECK(!f.head_gemvx && !f.prec_gemvh && f.prec_gs == 0);
    const auto d = whirl::config::forwardEnv(EnvSnapshot::fromValues({}));
    ISO_CHECK(!d.head_gemvx && d.prec_gemvh && d.prec_gs == -1);
    // v0252-pp2k2: WHIRL_GEMM_TAIL (the GEMM token-tail split): unset / "" -> -1 (the device profile's default), "0" -> 0
    // (off), anything else -> 1 (on for any family)
    using whirl::config::gemmTailEnv;
    ISO_CHECK(gemmTailEnv(EnvSnapshot::fromValues({})) == -1);
    ISO_CHECK(gemmTailEnv(EnvSnapshot::fromValues({{"GEMM_TAIL", std::string("")}})) == -1);
    ISO_CHECK(gemmTailEnv(EnvSnapshot::fromValues({{"GEMM_TAIL", std::string("0")}})) == 0);
    ISO_CHECK(gemmTailEnv(EnvSnapshot::fromValues({{"GEMM_TAIL", std::string("1")}})) == 1);
    ISO_CHECK(gemmTailEnv(EnvSnapshot::fromValues({{"GEMM_TAIL", std::string("on")}})) == 1);
    ISO_CHECK(EnvSnapshot::fromValues({{"GEMM_TAIL", std::string("0")}}).get("GEMM_TAIL") == std::string("0"));
    // v0252-gemm8s3 (PLAN V1-53): WHIRL_GDN_SX_NT=1 (opt-in, default off) = gdn_sx_scan's output with non-temporal stores
    // (gfx1151 kernel gdn_sx_scan_nt; same bits): only "1" turns it on
    using whirl::config::gdnSxNtEnv;
    ISO_CHECK(!gdnSxNtEnv(EnvSnapshot::fromValues({})));
    ISO_CHECK(!gdnSxNtEnv(EnvSnapshot::fromValues({{"GDN_SX_NT", std::string("")}})));
    ISO_CHECK(!gdnSxNtEnv(EnvSnapshot::fromValues({{"GDN_SX_NT", std::string("0")}})));
    ISO_CHECK(gdnSxNtEnv(EnvSnapshot::fromValues({{"GDN_SX_NT", std::string("1")}})));
    ISO_CHECK(!gdnSxNtEnv(EnvSnapshot::fromValues({{"GDN_SX_NT", std::string("on")}})));
}

// arch025-N6 (lane 1 leg 11): whirl::envGet / envFlag are config.settings' functions (one definition), and they read
// what both old bodies read (src/config/env_snapshot.cpp and src/config/run_settings.cpp before leg 11, verbatim)
std::optional<std::string> oldSnapGet(std::string_view name) {
    const std::string key = std::string("WHIRL_") + std::string(name);
    return whirl::platform::env::getUtf8(key);
}
bool oldSnapFlag(std::string_view name, bool def) {
    auto v = oldSnapGet(name);
    if (!v) return def;
    return *v != "0";
}
std::optional<std::string> oldSetGet(std::string_view name) {
    return whirl::platform::env::getUtf8(std::string("WHIRL_") + std::string(name));
}
bool oldSetFlag(std::string_view name, bool def) {
    if (auto v = oldSetGet(name)) return *v != "0";
    return def;
}

void testEnvGetOneCopy() {
    using GetFn = std::optional<std::string> (*)(std::string_view);
    using FlagFn = bool (*)(std::string_view, bool);
    ISO_CHECK(static_cast<GetFn>(&whirl::envGet) == static_cast<GetFn>(&whirl::settings::envGet));
    ISO_CHECK(static_cast<FlagFn>(&whirl::envFlag) == static_cast<FlagFn>(&whirl::settings::envFlag));
    const char* vals[] = {nullptr, "", "0", "1", "00", "0 ", " 0", "auto", "yes", "-1", "\xC3\xA9"};
    for (const char* v : vals) {
        whirl::platform::env::set("WHIRL_ISO_ENVSNAP_N6", v == nullptr ? "" : v);
        const auto want = oldSnapGet("ISO_ENVSNAP_N6");
        ISO_CHECK(oldSetGet("ISO_ENVSNAP_N6") == want);
        ISO_CHECK(whirl::envGet("ISO_ENVSNAP_N6") == want);
        for (bool def : {false, true}) {
            const bool f = oldSnapFlag("ISO_ENVSNAP_N6", def);
            ISO_CHECK(oldSetFlag("ISO_ENVSNAP_N6", def) == f);
            ISO_CHECK(whirl::envFlag("ISO_ENVSNAP_N6", def) == f);
        }
        ISO_CHECK(whirl::envFlag("ISO_ENVSNAP_N6") == oldSnapFlag("ISO_ENVSNAP_N6", false));
    }
    whirl::platform::env::set("WHIRL_ISO_ENVSNAP_N6", "");
}

}  // namespace

int main(int argc, char** argv) {
    return iso::run("env_snapshot",
                    {{"env_get_flag", testEnvGetFlag},
                     {"env_get_one_copy", testEnvGetOneCopy},
                     {"names_unique", testNamesUnique},
                     {"from_values_get", testFromValuesAndGet},
                     {"capture_reads_env", testCaptureReadsEnv},
                     {"flag_forward_env", testFlagAndForwardEnv}},
                    argc, argv);
}
