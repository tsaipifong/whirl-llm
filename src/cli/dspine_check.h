// whirl dspine-check (src/cli/cmd_dspine_check.cpp, v0252-dspine-p3, PLAN V1-151 U11): the comparison rules of a DSpine
// drafter forward against reference values in the same file layout (progress/dspine.PORT_SPEC.md section 5).
// SPDX-License-Identifier: Apache-2.0
//
// Header-only and GPU-free, so the CPU unit tests pin the rules (tests/unit/cli_tests.cpp testDSpineCheckRules). The same
// rules as scratch/v0252_dspine/dspine_ref/compare_dspine_dump.py (rel. L2 per tensor, limit 3e-2 = the dflash-check
// limit; the refinement table only on rows whose own and predecessor candidates agree); the near-tie judgement of
// candidate ids and drafts stays in that script (it needs the reference logits), dspine-check reports them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace cli::dspine_check {

// per-tensor limit: relative L2 error of the WHIRL tensor against the reference (cmd_dflash_check.cpp: 3e-2)
inline constexpr double kLimit = 3e-2;

// ||got - ref|| / ||ref|| in double; +inf when the sizes differ (a layout error is never "close")
inline double relL2(std::span<const float> got, std::span<const float> ref) {
    if (got.size() != ref.size()) return std::numeric_limits<double>::infinity();
    double num = 0, den = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-60));
}

// Rows of the refinement table [P][K][K] whose every input id agrees: row i reads the head rows of its own candidates
// cand[i] and, through the sender ids sid[i] = cand[i - 1] (row 0: the anchor), the candidates of row i - 1
// (kernels/dspine.hip dspine_cand; tencent/dspine propose.py:202-207). A row whose predecessor candidates differ has other
// senders, so its table is a different quantity and is not compared.
inline std::vector<std::size_t> tableRows(std::span<const std::int32_t> wc, std::span<const std::int32_t> rc, std::size_t P, std::size_t K) {
    std::vector<std::size_t> rows;
    if (wc.size() < P * K || rc.size() < P * K) return rows;
    std::vector<bool> same(P);
    for (std::size_t i = 0; i < P; ++i) same[i] = std::equal(wc.begin() + i * K, wc.begin() + (i + 1) * K, rc.begin() + i * K);
    for (std::size_t i = 0; i < P; ++i)
        if (same[i] && (i == 0 || same[i - 1])) rows.push_back(i);
    return rows;
}

// Rows of the candidate list [P][K] that are identical in both
inline std::size_t sameCandRows(std::span<const std::int32_t> wc, std::span<const std::int32_t> rc, std::size_t P, std::size_t K) {
    std::size_t n = 0;
    if (wc.size() < P * K || rc.size() < P * K) return 0;
    for (std::size_t i = 0; i < P; ++i) n += std::equal(wc.begin() + i * K, wc.begin() + (i + 1) * K, rc.begin() + i * K) ? 1 : 0;
    return n;
}

// Length of the common prefix of two draft lists
inline std::size_t commonPrefix(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    std::size_t k = 0;
    while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
    return k;
}

// Context rows both sides hold: (index in wpos, index in rpos) for every position in both lists (each list holds a
// position at most once; order of wpos)
inline std::vector<std::pair<std::size_t, std::size_t>> commonRows(std::span<const std::int32_t> wpos, std::span<const std::int32_t> rpos) {
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::size_t i = 0; i < wpos.size(); ++i)
        for (std::size_t j = 0; j < rpos.size(); ++j)
            if (wpos[i] == rpos[j]) {
                out.push_back({i, j});
                break;
            }
    return out;
}

// The top-K logits both sides list for the same id, per row: (WHIRL value, reference value) pairs gathered over all rows
// (top ids [P][K], values [P][K]); an id in only one list (crossed the 16 / 17 boundary) is left out
inline std::pair<std::vector<float>, std::vector<float>> sharedTopLogits(std::span<const std::int32_t> wid, std::span<const float> wval,
                                                                        std::span<const std::int32_t> rid, std::span<const float> rval,
                                                                        std::size_t P, std::size_t K) {
    std::pair<std::vector<float>, std::vector<float>> out;
    if (wid.size() < P * K || rid.size() < P * K || wval.size() < P * K || rval.size() < P * K) return out;
    for (std::size_t i = 0; i < P; ++i)
        for (std::size_t a = 0; a < K; ++a)
            for (std::size_t b = 0; b < K; ++b)
                if (wid[i * K + a] == rid[i * K + b]) {
                    out.first.push_back(wval[i * K + a]);
                    out.second.push_back(rval[i * K + b]);
                    break;
                }
    return out;
}

}  // namespace cli::dspine_check
