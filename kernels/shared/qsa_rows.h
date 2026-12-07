// WHIRL v0252-qwen4-sparse (PLAN V1-166): the per-row math of the qwen4exp QSA kernels (kernels/gfx1151/qsa.hip:
// qsa_kstore, qsa_kpool, qsa_score, qsa_topk, qsa_attn_*), shared by the device kernels and the host twins the unit tests
// run (tests/model/qwen4_qsa_tests.inc, section 8). SPDX-License-Identifier: Apache-2.0
//
// Formulas = the CPU reference include/whirl/qsa.h (llama.cpp b12969 src/models/qwen4exp.cpp build_qsa_sel):
//   rope angle    theta_i = pos * base^(-2 i / n_rot)        (NEOX pairs i, i + n_rot / 2; the reference's float form)
//   pooled key    rope(rmsnorm(mean of the c raw keys) * k_norm, first cell's position)
//   score         sum_h max(q_h . k, 0) * (1 / sqrt(D))      (heads in order, dims in order)
//   selection     the budget largest block scores, ties to the lower block (as qsa::selectBlocks), as a threshold:
//                 the largest order key v with count(key >= v) >= budget (binary lifting over the 32 key bits), then
//                 every block above v and the first (budget - count(> v)) blocks equal to v, ascending (strata qsa.cu
//                 topk_kernel, progress/v0252-qwen4-sparse.PRIOR_ART.md section 2)
// The device kernels keep the reference's operation order except the norm's sum of squares (a fixed LDS tree): the tests
// state the tolerance for it.
#pragma once

#if !defined(__HIP_DEVICE_COMPILE__)
#include <math.h>
#include <stdint.h>
#include <string.h>
#endif

#if defined(__HIP__) || defined(__HIPCC__)
#define QSR_HD __host__ __device__
#else
#define QSR_HD
#endif

QSR_HD inline float qsr_theta(int pos, int i, int n_rot, float base) {
    return static_cast<float>(pos) * powf(base, -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
}

// the sum of the c raw keys of a block in cell order, times 1 / c (row stride `stride` floats)
QSR_HD inline float qsr_pool_mean(const float* raw, long long stride, int c, int e) {
    float v = raw[e];
    for (int k = 1; k < c; ++k) v += raw[static_cast<long long>(k) * stride + e];
    return v * (1.0f / static_cast<float>(c));
}

QSR_HD inline float qsr_norm_scale(float ss, int D, float eps) { return 1.0f / sqrtf(ss / static_cast<float>(D) + eps); }

// one head's partial score: max(q . k, 0) / sqrt(D), dims in order
QSR_HD inline float qsr_head_score(const float* q, const float* k, int D) {
    float d = 0.0f;
    for (int e = 0; e < D; ++e) d += q[e] * k[e];
    return (d > 0.0f ? d : 0.0f) * (1.0f / sqrtf(static_cast<float>(D)));
}

// total order of a non-NaN f32 as an unsigned key (strata order_key; -0 and +0 equal, NaN lowest)
QSR_HD inline uint32_t qsr_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// selected cell count of a query at position pos: all of them up to the budget, else budget blocks + the tail
QSR_HD inline int qsr_n_sel(int pos, int c, int budget) {
    const int nv = (pos + 1) / c;
    if (nv <= budget) return pos + 1;
    return budget * c + (pos + 1) % c;
}

// Host twin of qsa_topk (serial): blocks [0, nv) with scores s, budget > 0 -> ascending selected cells into out (the
// tail after the blocks), returns the count. Same threshold and emission rule as the kernel.
#if !defined(__HIP_DEVICE_COMPILE__)
inline int qsr_select_host(const float* s, int pos, int c, int budget, int* out) {
    const int nv = (pos + 1) / c;
    if (nv <= budget) {
        for (int j = 0; j <= pos; ++j) out[j] = j;
        return pos + 1;
    }
    uint32_t v = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = v | (1u << bit);
        int cnt = 0;
        for (int j = 0; j < nv; ++j) cnt += qsr_order_key(s[j]) >= cand;
        if (cnt >= budget) v = cand;
    }
    int gt = 0;
    for (int j = 0; j < nv; ++j) gt += qsr_order_key(s[j]) > v;
    int eq_left = budget - gt, w = 0;
    for (int j = 0; j < nv; ++j) {
        const uint32_t k = qsr_order_key(s[j]);
        if (k > v || (k == v && eq_left-- > 0))
            for (int q = 0; q < c; ++q) out[w++] = j * c + q;
    }
    for (int p = (pos + 1) / c * c; p <= pos; ++p) out[w++] = p;
    return w;
}
#endif
