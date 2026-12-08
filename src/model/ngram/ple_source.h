// The n-gram table as the PLE forward's row source (v0252-qwen4-ple, PLAN V1-161): ple::RowSource over ngram::rowsAt and
// ngram::Table (prefetch, then fetch), so the forward (src/model/qwen35/forward/ple.cpp) never links the table module. The
// loader (V1-165) keeps one next to the Table it opened with ngram::choose and sets Context::ple_src to it.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "model/ngram/ngram.h"
#include "whirl/ple.h"

namespace whirl::ngram {

class TableSource final : public ple::RowSource {
public:
    // t must outlive this object; threads: host threads of a large fetch (v0252-qwen4-pleov, parseThreads; 1 = one thread)
    TableSource(const HashParams& p, const Table& t, std::uint32_t threads = 1) : p_(p), t_(t), threads_(threads) {}
    std::uint32_t heads() const override { return p_.heads(); }
    std::uint32_t dim() const override { return p_.dim; }
    void rowsAt(std::int64_t tok, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) const override {
        ngram::rowsAt(p_, tok, prev, out);
    }
    void fetch(std::span<const std::uint32_t> rows, std::span<float> out) const override {
        // v0252-qwen4-pleov: WHIRL_PLE_THREADS > 1 splits a large fetch (a prefill block) over the OS thread pool
        const std::uint32_t parts = fetchParts(rows.size(), threads_);
        if (parts > 1) return t_.fetchParallel(rows, out, parts);
        t_.prefetch(rows);
        t_.fetch(rows, out);
    }

private:
    HashParams p_;
    const Table& t_;
    std::uint32_t threads_ = 1;
};

}  // namespace whirl::ngram
