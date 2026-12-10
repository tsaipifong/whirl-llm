// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-pledev (PLAN V1-175) the qwen4exp PLE injection kernels ple_gate_x /
// ple_conv_inject in the gfx1151 code object - the same source as the gfx1201 set (kernels/shared/ple_rows_kernels.h, math
// kernels/shared/ple_rows.h); host launches in src/model/qwen35/forward/ple.cpp. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); family kernels.norm.

#include "shared/ple_rows.h"
#include "shared/ple_rows_kernels.h"

// v0252-qwen4-pleg (PLAN V1-169): ple_gate_x with one 256-thread block per (row, stream) - balance / fast prefill only
// (numerics flag ple_gatep; another summation order, precise keeps ple_gate_x). Math and order: gfx1151/ple_gatep.h.
// grid n hc, block 256; E % 4 == 0 and E <= 4096 (plegpFits; the host checks it).
#include "ple_gatep.h"
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "ple_gate_xp assumes wave32 (the butterfly below and PLEGP_WAVES)"
#endif
extern "C" __global__ void __launch_bounds__(PLEGP_THREADS)
    ple_gate_xp(float *key_x, const float *val, const float *res, const float *nk, const float *nq, const float *nc, float *gate,
                int n, int E, int hc, float eps, float inv) {
    PLER_NOFMA
    __shared__ float red[PLEGP_WAVES][4];
    const int idx = blockIdx.x;
    if (idx >= n * hc) return;
    const int t = idx / hc, s = idx - t * hc, tid = threadIdx.x, E4 = E >> 2;
    const long long row = static_cast<long long>(idx) * E, so = static_cast<long long>(s) * E;
    float4 *k4 = reinterpret_cast<float4 *>(key_x + row);
    const float4 *r4 = reinterpret_cast<const float4 *>(res + row);
    const float4 *v4 = reinterpret_cast<const float4 *>(val + static_cast<long long>(t) * E);
    const float4 *nk4 = reinterpret_cast<const float4 *>(nk + so);
    const float4 *nq4 = reinterpret_cast<const float4 *>(nq + so);
    const float4 *nc4 = reinterpret_cast<const float4 *>(nc + so);
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 vk[PLEGP_V];
#pragma unroll
    for (int j = 0; j < PLEGP_V; ++j) {
        const int e4 = tid + j * PLEGP_THREADS;
        if (e4 < E4) {
            const float4 kq = k4[e4], rq = r4[e4], vq = v4[e4], aq = nk4[e4], bq = nq4[e4];
            vk[j] = vq;
            const float kk[4] = {kq.x, kq.y, kq.z, kq.w}, rr[4] = {rq.x, rq.y, rq.z, rq.w}, vv[4] = {vq.x, vq.y, vq.z, vq.w};
            const float na[4] = {aq.x, aq.y, aq.z, aq.w}, nb[4] = {bq.x, bq.y, bq.z, bq.w};
            plegp_acc(a, kk, rr, vv, na, nb);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        for (int off = 16; off >= 1; off >>= 1) a[c] = a[c] + __shfl_xor(a[c], off, 32);
    const int w = tid >> 5;
    if ((tid & 31) == 0)
        for (int c = 0; c < 4; ++c) red[w][c] = a[c];
    __syncthreads();
    float S[4];
    for (int c = 0; c < 4; ++c) {
        float x = red[0][c];
        for (int q = 1; q < PLEGP_WAVES; ++q) x = x + red[q][c];
        S[c] = x;
    }
    float g, cs;
    plegp_finish(S, E, eps, inv, &g, &cs);
    if (tid == 0) gate[idx] = g;
#pragma unroll
    for (int j = 0; j < PLEGP_V; ++j) {
        const int e4 = tid + j * PLEGP_THREADS;
        if (e4 < E4) {
            const float4 cq = nc4[e4];
            float4 o;
            o.x = plegp_x(vk[j].x, g, cs, cq.x);
            o.y = plegp_x(vk[j].y, g, cs, cq.y);
            o.z = plegp_x(vk[j].z, g, cs, cq.z);
            o.w = plegp_x(vk[j].w, g, cs, cq.w);
            k4[e4] = o;
        }
    }
}
