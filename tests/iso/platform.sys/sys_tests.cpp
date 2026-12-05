// whirl-iso-platform-sys-tests: src/platform/sys_win.cpp built alone (ARCH-1 8.5 isolation, arch025-isoall).
// SPDX-License-Identifier: Apache-2.0
#include "iso/iso_test.h"
#include "platform/sys.h"

#include <cstdint>
#include <vector>

namespace {

void testMemoryStatus() {
    std::uint64_t total = 0, avail = 0;
    ISO_CHECK(whirl::platform::sys::memoryStatus(&total, &avail));
    ISO_CHECK(total > (1ull << 30));  // more than 1 GiB of physical RAM
    ISO_CHECK(avail > 0 && avail <= total);
}

// v0252-qwen4-ngram: prefetch merges page-adjacent ranges (as llama_prefetch) and never changes memory contents
void testPrefetch() {
    namespace sys = whirl::platform::sys;
    ISO_CHECK(sys::prefetch({}) == 0);
    std::vector<std::uint8_t> buf(1 << 20, 0x5a);
    const std::uintptr_t base = (reinterpret_cast<std::uintptr_t>(buf.data()) + 65535) / 65536 * 65536;  // 64 KiB aligned inside
    const auto* p = reinterpret_cast<const std::uint8_t*>(base);
    // three ranges: two in the same page (one range), one far away (a second range); a null / empty range is skipped
    const sys::MemRange r[] = {{p + 100, 50}, {p + 3000, 64}, {p + 8 * 65536, 128}, {nullptr, 10}, {p, 0}};
    ISO_CHECK(sys::prefetch(r) == 2);
    // a range crossing into the next pages merges with one that starts there
    const sys::MemRange r2[] = {{p + 4000, 200}, {p + 4096 + 10, 10}};
    ISO_CHECK(sys::prefetch(r2) == 1);
    bool same = true;
    for (std::uint8_t x : buf) same = same && x == 0x5a;
    ISO_CHECK(same);
}

}  // namespace

int main(int argc, char** argv) {
    return iso::run("platform.sys", {{"memory_status", testMemoryStatus}, {"prefetch", testPrefetch}}, argc, argv);
}
