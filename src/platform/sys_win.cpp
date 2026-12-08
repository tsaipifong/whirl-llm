// Platform layer, machine facts: the Windows implementation of platform/sys.h.
// SPDX-License-Identifier: Apache-2.0
//
// arch025 PL4: the GlobalMemoryStatusEx call of src/server/server_main.cpp (RAM-tier sizing), arguments as in v0.2.4.

#include "platform/sys.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <vector>

namespace whirl::platform::sys {

bool memoryStatus(std::uint64_t* total_phys, std::uint64_t* avail_phys) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    *total_phys = ms.ullTotalPhys;
    *avail_phys = ms.ullAvailPhys;
    return true;
}

std::size_t prefetch(std::span<const MemRange> ranges) {
    using Fn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const Fn fn = reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory")));
    static const std::uintptr_t page = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return static_cast<std::uintptr_t>(si.dwPageSize > 0 ? si.dwPageSize : 4096);
    }();
    if (fn == nullptr || ranges.empty()) return 0;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> pg;  // [first, last) page-aligned
    pg.reserve(ranges.size());
    for (const MemRange& r : ranges) {
        if (r.addr == nullptr || r.size == 0) continue;
        const auto a = reinterpret_cast<std::uintptr_t>(r.addr);
        pg.emplace_back(a / page * page, (a + r.size + page - 1) / page * page);
    }
    std::sort(pg.begin(), pg.end());
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e;
    for (const auto& [b, x] : pg) {
        if (!e.empty()) {
            auto& l = e.back();
            const auto end = reinterpret_cast<std::uintptr_t>(l.VirtualAddress) + l.NumberOfBytes;
            if (b <= end) {
                if (x > end) l.NumberOfBytes = static_cast<SIZE_T>(x - reinterpret_cast<std::uintptr_t>(l.VirtualAddress));
                continue;
            }
        }
        e.push_back({reinterpret_cast<PVOID>(b), static_cast<SIZE_T>(x - b)});
    }
    if (e.empty()) return 0;
    if (!fn(GetCurrentProcess(), static_cast<ULONG_PTR>(e.size()), e.data(), 0)) return 0;
    return e.size();
}

namespace {

struct PoolJob {
    void (*fn)(void*, std::size_t);
    void* ctx;
    std::size_t n;
    std::atomic<std::size_t> next{0};
    void drain() {
        for (std::size_t i = next.fetch_add(1, std::memory_order_relaxed); i < n; i = next.fetch_add(1, std::memory_order_relaxed)) fn(ctx, i);
    }
};

void CALLBACK poolWork(PTP_CALLBACK_INSTANCE, PVOID p, PTP_WORK) { static_cast<PoolJob*>(p)->drain(); }

}  // namespace

void runOnPool(std::size_t n, void (*fn)(void* ctx, std::size_t i), void* ctx) {
    PoolJob job;
    job.fn = fn;
    job.ctx = ctx;
    job.n = n;
    PTP_WORK w = n > 1 ? CreateThreadpoolWork(poolWork, &job, nullptr) : nullptr;
    if (w != nullptr)
        for (std::size_t i = 1; i < n; ++i) SubmitThreadpoolWork(w);
    job.drain();  // the calling thread takes items too (all of them when the work object could not be made)
    if (w != nullptr) {
        WaitForThreadpoolWorkCallbacks(w, FALSE);
        CloseThreadpoolWork(w);
    }
}

}  // namespace whirl::platform::sys
