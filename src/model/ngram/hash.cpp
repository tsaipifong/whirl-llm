// Qwen4 PLE n-gram row hash (v0252-qwen4-ngram, PLAN V1-158). The formula is llama.cpp b12969
// src/models/qwen4exp.cpp:1311-1373 (llm_graph_input_qwen4exp_ple::set_input); see ngram.h.
// SPDX-License-Identifier: Apache-2.0

#include "model/ngram/ngram.h"

#include <algorithm>
#include <format>

namespace whirl::ngram {

std::uint64_t HashParams::rowsNeeded() const {
    std::uint64_t r = 0;
    for (std::uint32_t h = 0; h < heads() && h < kMaxHeads; ++h) r = std::max<std::uint64_t>(r, std::uint64_t{off[h]} + vocab[h]);
    return r;
}

void HashParams::validate() const {
    if (ngram < 2 || ngram > kMaxNgram) throw Error(Error::Kind::bad_file, std::format("n-gram size {} is out of range (2..{})", ngram, kMaxNgram));
    if (heads_per_ngram == 0 || heads() > kMaxHeads)
        throw Error(Error::Kind::bad_file, std::format("n-gram head count {} is out of range (1..{})", heads(), kMaxHeads));
    for (std::uint32_t h = 0; h < heads(); ++h)
        if (vocab[h] == 0) throw Error(Error::Kind::bad_file, std::format("n-gram head {} has an empty row range", h));
}

void rowsAt(const HashParams& p, std::int64_t tok, std::span<const std::int64_t> prev, std::span<std::uint32_t> out) {
    const std::uint32_t n_gram = p.ngram, per = p.heads_per_ngram;
    const std::int64_t eos = p.eos, img = p.imageId();
    // ctx[0] = the token itself (an image position = the image id); ctx[s] = s back, cut at a missing one or an EOS
    std::int64_t ctx[kMaxNgram] = {};
    ctx[0] = tok == kImageToken ? img : tok;
    bool cut = false;
    for (std::uint32_t s = 1; s < n_gram; ++s) {
        std::int64_t t = kNoToken;
        if (!cut && s - 1 < prev.size()) t = prev[s - 1] == kImageToken ? img : prev[s - 1];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (std::uint32_t n = 2; n <= n_gram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * p.mult[0];
        for (std::uint32_t j = 1; j < n; ++j) mixed ^= static_cast<std::uint64_t>(ctx[j]) * p.mult[j];
        const std::uint32_t base = (n - 2) * per;
        for (std::uint32_t g = 0; g < per; ++g) {
            const std::uint32_t h = base + g;
            out[h] = static_cast<std::uint32_t>(mixed % p.vocab[h] + p.off[h]);
        }
    }
}

std::vector<std::uint32_t> rowsOf(const HashParams& p, std::span<const std::int64_t> tokens, std::span<const std::int64_t> before) {
    p.validate();
    const std::uint32_t H = p.heads(), n_prev = p.ngram - 1;
    std::vector<std::uint32_t> out(tokens.size() * H);
    std::int64_t prev[kMaxNgram] = {};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        // predecessors nearest first: from this run, then from `before` (its end is the nearest), else none
        for (std::uint32_t s = 1; s <= n_prev; ++s) {
            if (i >= s) prev[s - 1] = tokens[i - s];
            else if (const std::size_t back = s - i; back <= before.size()) prev[s - 1] = before[before.size() - back];
            else prev[s - 1] = kNoToken;
        }
        rowsAt(p, tokens[i], std::span<const std::int64_t>(prev, n_prev), std::span<std::uint32_t>(out.data() + i * H, H));
    }
    return out;
}

}  // namespace whirl::ngram
