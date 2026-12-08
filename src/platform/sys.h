// Platform layer: machine facts (arch025 PL4). See docs/dev/platform.md.
// SPDX-License-Identifier: Apache-2.0
//
// Rules of every src/platform header (ADR-0004 Decision 5): no Windows / CRT-platform header here (checked by
// src/platform/headers_win.cpp at compile time and by tools/gates/platform_check.ps1); plain C++ types only; the
// Windows implementation is sys_win.cpp, chosen by cmake/platform.cmake. No virtual interface.
// The command-line conversion of wmain (UTF-16 <-> UTF-8) is platform/args.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <vector>

namespace whirl::platform::sys {

// GlobalMemoryStatusEx (dwLength = sizeof): ullTotalPhys / ullAvailPhys in bytes; false when the call fails (outputs
// untouched). The server's RAM-tier sizing (src/server/server_main.cpp -> tier::RamTierInput, src/tier/ram_size.h).
bool memoryStatus(std::uint64_t* total_phys, std::uint64_t* avail_phys);

// v0252-qwen4-ngram: ask the OS to read these ranges of a mapped file into memory ahead of use (PrefetchVirtualMemory,
// asynchronous; as llama.cpp's llama_prefetch, llama-mmap.cpp:1063-1110: sorted, widened to whole pages, adjacent pages
// merged). Returns the number of merged ranges handed to the OS; 0 when there was nothing to do, the call is missing
// (resolved at run time) or it failed. Never changes memory contents.
struct MemRange {
    const void* addr = nullptr;
    std::size_t size = 0;
};
std::size_t prefetch(std::span<const MemRange> ranges);

// v0252-qwen4-pleov: run fn(ctx, i) once for every i in [0, n) on the process's OS thread pool (Windows: one TP_WORK
// object submitted n - 1 times; the calling thread takes items too) and return when every item has finished. The pool's
// threads are made and kept by the OS, never started per call. n <= 1 runs on the calling thread. fn must not throw
// (parallelFor below catches for it).
void runOnPool(std::size_t n, void (*fn)(void* ctx, std::size_t i), void* ctx);

// runOnPool for a callable f(i); the first exception (by item index) is rethrown on the calling thread after all items ran
template <class F>
void parallelFor(std::size_t n, F&& f) {
    struct Ctx {
        F* f;
        std::vector<std::exception_ptr> err;
    } c{&f, std::vector<std::exception_ptr>(n)};
    runOnPool(
        n,
        [](void* p, std::size_t i) {
            Ctx& x = *static_cast<Ctx*>(p);
            try {
                (*x.f)(i);
            } catch (...) {
                x.err[i] = std::current_exception();
            }
        },
        &c);
    for (const std::exception_ptr& e : c.err)
        if (e) std::rethrow_exception(e);
}

}  // namespace whirl::platform::sys
