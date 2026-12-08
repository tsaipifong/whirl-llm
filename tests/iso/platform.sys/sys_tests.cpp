// whirl-iso-platform-sys-tests: src/platform/sys_win.cpp built alone (ARCH-1 8.5 isolation, arch025-isoall).
// SPDX-License-Identifier: Apache-2.0
#include "iso/iso_test.h"
#include "platform/sys.h"

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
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

// v0252-qwen4-pleov: parallelFor runs every index exactly once (on the OS pool), n = 0 / 1 on the caller, rethrows the
// first item's exception after all items ran
void testParallelFor() {
    namespace sys = whirl::platform::sys;
    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{64}, std::size_t{1000}}) {
        std::vector<std::atomic<int>> hit(n);
        sys::parallelFor(n, [&](std::size_t i) { hit[i].fetch_add(1); });
        bool once = true;
        for (auto& h : hit) once = once && h.load() == 1;
        ISO_CHECK(once);
    }
    std::atomic<int> ran{0};
    bool caught = false;
    try {
        sys::parallelFor(16, [&](std::size_t i) {
            ran.fetch_add(1);
            if (i == 5 || i == 9) throw std::runtime_error(i == 5 ? "five" : "nine");
        });
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "five";
    }
    ISO_CHECK(caught && ran.load() == 16);
}

}  // namespace

int main(int argc, char** argv) {
    return iso::run("platform.sys", {{"memory_status", testMemoryStatus}, {"prefetch", testPrefetch}, {"parallel_for", testParallelFor}}, argc, argv);
}
