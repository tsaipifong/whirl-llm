// DSpine drafter host policy (v0252-dspine-p2, PLAN V1-151 U8 / U9): the rules of the refinement tail that the GPU kernels
// kernels/dspine.hip dspine_cand / dspine_chain follow, written once on the host so they can be unit-tested without a GPU
// (tests/unit/model_core_tests.cpp) and compared with the kernels bit for bit (tests/kernels/test_dspine.cpp), and the
// block-row rule of the width argument of Model::dspineDraft.
// SPDX-License-Identifier: Apache-2.0
// Source: tencent/dspine (Apache-2.0) dspine_mlx/dspine_mlx/propose.py:14-16 (_topk_ids_full: top-k ids sorted ascending),
// :102-111 (_chain: j = argmax table[0, 0, :]; then j = argmax table[i, j, :]), :202-207 (the predecessor ids: the anchor
// for row 0, the candidates of row i - 1 for row i); written from the formulas, no code copied.
//
// Header-only, no HIP.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace whirl::dspine {

// Block rows one draft runs for `width` drafts: width + 1 (the anchor row and one row per draft), at most the trained block;
// width 0 = the whole block (block - 1 drafts). Row t of a DSpine block depends only on rows <= t (block-causal attention and
// the shift-by-one bridge write, PORT_SPEC 1.3), so the first rows of a narrower block are the full block's first rows.
inline std::uint32_t blockRows(std::uint32_t width, std::uint32_t block) {
    if (block < 2) return block;
    const std::uint32_t w = width == 0 ? block - 1 : std::min(width, block - 1);
    return w + 1;
}

// Candidate ordering of the refinement tail. key_ids [n][K] = the top-K ids of each draft row in key order (dflash_topk:
// larger logit first, ties -> smaller id); cand [n][K] = the same ids per row sorted ascending (propose.py:16); sid [n][K] =
// the predecessor (sender) ids of row i: the anchor for i = 0 (all K lanes), cand[i - 1] for i >= 1 (propose.py:202-207).
inline void orderCandidates(const std::int32_t* key_ids, int n, int K, std::int32_t anchor, std::int32_t* cand, std::int32_t* sid) {
    for (int i = 0; i < n; ++i) {
        std::int32_t* row = cand + static_cast<std::size_t>(i) * K;
        for (int j = 0; j < K; ++j) row[j] = key_ids[static_cast<std::size_t>(i) * K + j];
        // insertion sort (the kernel runs the same loop; K <= 64)
        for (int a = 1; a < K; ++a) {
            const std::int32_t v = row[a];
            int b = a - 1;
            while (b >= 0 && row[b] > v) {
                row[b + 1] = row[b];
                --b;
            }
            row[b + 1] = v;
        }
    }
    for (int x = 0; x < n * K; ++x) sid[x] = x < K ? anchor : cand[x - K];
}

// Greedy serial chain over the refinement table [n][K sender][K candidate]: sender 0 at row 0, at each row the first maximum
// of table[i][sender][:] (strict >, so ties -> lower lane, = argmax), the pick becomes the next row's sender. p_min > 0: stop
// before a row whose pick has softmax probability (over the row's K scores) below p_min; fewer than n_min drafts -> none.
// Returns the draft tokens cand[i][pick].
inline std::vector<std::int32_t> chainWalk(const float* table, const std::int32_t* cand, int n, int K, float p_min, int n_min) {
    std::vector<std::int32_t> out;
    int sender = 0;
    for (int i = 0; i < n; ++i) {
        const float* s = table + (static_cast<std::size_t>(i) * K + sender) * K;
        int jb = 0;
        for (int j = 1; j < K; ++j)
            if (s[j] > s[jb]) jb = j;
        if (p_min > 0.f) {
            float sum = 0.f;
            for (int j = 0; j < K; ++j) sum += std::exp(s[j] - s[jb]);
            if (1.f / sum < p_min) break;
        }
        out.push_back(cand[static_cast<std::size_t>(i) * K + jb]);
        sender = jb;
    }
    if (static_cast<int>(out.size()) < n_min) out.clear();
    return out;
}

}  // namespace whirl::dspine
