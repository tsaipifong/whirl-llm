// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-pledev (PLAN V1-175) the qwen4exp PLE injection kernels ple_gate_x /
// ple_conv_inject in the gfx1201 code object - the same source as the gfx1151 set (kernels/shared/ple_rows_kernels.h, math
// kernels/shared/ple_rows.h); host launches in src/model/qwen35/forward/ple.cpp. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves); family kernels.norm.

#include "shared/ple_rows.h"
#include "shared/ple_rows_kernels.h"

// v0252-qwen4-r97pleg (PLAN V1-169): ple_gate_xp, the parallel ple_gate_x of the balance / fast prefill (numerics flag
// ple_gatep; tree sums), the same source as the gfx1151 set
#include "shared/ple_gatep_kernels.h"

// v0252-qwen4-r97pleg (PLAN V1-169): ple_gate_xs, ple_gate_x's bits with coalesced loads (numerics flag ple_gates, every
// mode). Math and the argument that the bits are equal: shared/ple_gates.h. grid ceil(n hc / PLEGS_ITEMS), block
// PLEGS_THREADS; E % PLEGS_T == 0 (plegsFits; the host checks it). Owner lane i < PLEGS_ITEMS of wave 0 owns item
// idx0 + i; every thread loads (loader q = tid + PLEGS_THREADS m: item q / (PLEGS_T / 4), float4 column q % (PLEGS_T / 4),
// so 16 consecutive lanes read one item's 256 contiguous bytes). The next tile's loads are issued into registers before
// the owners add the current tile.
#include "shared/ple_gates.h"
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "ple_gate_xs assumes wave32 (PLEGS_ITEMS owners = wave 0)"
#endif
extern "C" __global__ void __launch_bounds__(PLEGS_THREADS)
    ple_gate_xs(float *key_x, const float *val, const float *res, const float *nk, const float *nq, const float *nc, float *gate,
                int n, int E, int hc, float eps, float inv) {
    PLER_NOFMA
    __shared__ float ta[PLEGS_ITEMS * PLEGS_LD];
    __shared__ float tb[PLEGS_ITEMS * PLEGS_LD];
    __shared__ float s_a[PLEGS_ITEMS], s_b[PLEGS_ITEMS];
    constexpr int C4 = PLEGS_T / 4;
    const int N = n * hc, idx0 = blockIdx.x * PLEGS_ITEMS, tid = threadIdx.x;
    const int nit = min(PLEGS_ITEMS, N - idx0);
    const bool own = tid < nit;
    int li[PLEGS_Q4], c4[PLEGS_Q4];
#pragma unroll
    for (int m = 0; m < PLEGS_Q4; ++m) {
        const int q = tid + m * PLEGS_THREADS;
        li[m] = q / C4;
        c4[m] = q - li[m] * C4;
    }
    float4 pa[PLEGS_Q4], pb[PLEGS_Q4], pc[PLEGS_Q4], pd[PLEGS_Q4];
    // ---- pass 1: sum k^2 and sum r^2 (pler_ss twice; two independent chains, each in element order)
    auto load1 = [&](int e0) {
#pragma unroll
        for (int m = 0; m < PLEGS_Q4; ++m)
            if (li[m] < nit) {
                const long long o = static_cast<long long>(idx0 + li[m]) * E + e0 + c4[m] * 4;
                pa[m] = *reinterpret_cast<const float4 *>(key_x + o);
                pb[m] = *reinterpret_cast<const float4 *>(res + o);
            }
    };
    float s1 = 0.0f, s2 = 0.0f;
    load1(0);
    for (int e0 = 0; e0 < E; e0 += PLEGS_T) {
#pragma unroll
        for (int m = 0; m < PLEGS_Q4; ++m)
            if (li[m] < nit) {
                float *da = ta + li[m] * PLEGS_LD + c4[m] * 4, *db = tb + li[m] * PLEGS_LD + c4[m] * 4;
                da[0] = plegs_tsq(pa[m].x); da[1] = plegs_tsq(pa[m].y); da[2] = plegs_tsq(pa[m].z); da[3] = plegs_tsq(pa[m].w);
                db[0] = plegs_tsq(pb[m].x); db[1] = plegs_tsq(pb[m].y); db[2] = plegs_tsq(pb[m].z); db[3] = plegs_tsq(pb[m].w);
            }
        __syncthreads();
        if (e0 + PLEGS_T < E) load1(e0 + PLEGS_T);
        if (own) {
            const float *a = ta + tid * PLEGS_LD, *b = tb + tid * PLEGS_LD;
#pragma unroll 16
            for (int j = 0; j < PLEGS_T; ++j) {
                s1 = plegs_add(s1, a[j]);
                s2 = plegs_add(s2, b[j]);
            }
        }
        __syncthreads();
    }
    if (own) {
        s_a[tid] = pler_scale(s1, E, eps);  // sk
        s_b[tid] = pler_scale(s2, E, eps);  // sq
    }
    __syncthreads();
    // ---- pass 2: the dot sum ((k sk) nk)((r sq) nq) (pler_gate's loop)
    auto load2 = [&](int e0) {
#pragma unroll
        for (int m = 0; m < PLEGS_Q4; ++m)
            if (li[m] < nit) {
                const int idx = idx0 + li[m], s = idx % hc;
                const long long o = static_cast<long long>(idx) * E + e0 + c4[m] * 4;
                const long long os = static_cast<long long>(s) * E + e0 + c4[m] * 4;
                pa[m] = *reinterpret_cast<const float4 *>(key_x + o);
                pb[m] = *reinterpret_cast<const float4 *>(res + o);
                pc[m] = *reinterpret_cast<const float4 *>(nk + os);
                pd[m] = *reinterpret_cast<const float4 *>(nq + os);
            }
    };
    s1 = 0.0f;
    load2(0);
    for (int e0 = 0; e0 < E; e0 += PLEGS_T) {
#pragma unroll
        for (int m = 0; m < PLEGS_Q4; ++m)
            if (li[m] < nit) {
                const float sk = s_a[li[m]], sq = s_b[li[m]];
                float *da = ta + li[m] * PLEGS_LD + c4[m] * 4;
                da[0] = plegs_tdot(pa[m].x, sk, pc[m].x, pb[m].x, sq, pd[m].x);
                da[1] = plegs_tdot(pa[m].y, sk, pc[m].y, pb[m].y, sq, pd[m].y);
                da[2] = plegs_tdot(pa[m].z, sk, pc[m].z, pb[m].z, sq, pd[m].z);
                da[3] = plegs_tdot(pa[m].w, sk, pc[m].w, pb[m].w, sq, pd[m].w);
            }
        __syncthreads();
        if (e0 + PLEGS_T < E) load2(e0 + PLEGS_T);
        if (own) {
            const float *a = ta + tid * PLEGS_LD;
#pragma unroll 16
            for (int j = 0; j < PLEGS_T; ++j) s1 = plegs_add(s1, a[j]);
        }
        __syncthreads();
    }
    if (own) {
        const float g = plegs_gate(s1, inv);
        gate[idx0 + tid] = g;
        s_a[tid] = g;
    }
    __syncthreads();
    // ---- pass 3: sum (v g)^2 (pler_gx's first loop)
    auto load3 = [&](int e0) {
#pragma unroll
        for (int m = 0; m < PLEGS_Q4; ++m)
            if (li[m] < nit) {
                const int t = (idx0 + li[m]) / hc;
                pa[m] = *reinterpret_cast<const float4 *>(val + static_cast<long long>(t) * E + e0 + c4[m] * 4);
            }
    };
    s1 = 0.0f;
    load3(0);
    for (int e0 = 0; e0 < E; e0 += PLEGS_T) {
#pragma unroll
        for (int m = 0; m < PLEGS_Q4; ++m)
            if (li[m] < nit) {
                const float g = s_a[li[m]];
                float *da = ta + li[m] * PLEGS_LD + c4[m] * 4;
                da[0] = plegs_tgx(pa[m].x, g); da[1] = plegs_tgx(pa[m].y, g); da[2] = plegs_tgx(pa[m].z, g); da[3] = plegs_tgx(pa[m].w, g);
            }
        __syncthreads();
        if (e0 + PLEGS_T < E) load3(e0 + PLEGS_T);
        if (own) {
            const float *a = ta + tid * PLEGS_LD;
#pragma unroll 16
            for (int j = 0; j < PLEGS_T; ++j) s1 = plegs_add(s1, a[j]);
        }
        __syncthreads();
    }
    if (own) s_b[tid] = pler_scale(s1, E, eps);  // sc
    __syncthreads();
    // ---- pass 4: x = ((v g) sc) nc into key_x (elementwise, every thread, coalesced; this block's items only)
    const int E4 = E >> 2;
    const int tot = nit * E4;
    for (int q = tid; q < tot; q += PLEGS_THREADS) {
        const int i = q / E4, e4 = q - i * E4;
        const int idx = idx0 + i, t = idx / hc, s = idx - t * hc;
        const float g = s_a[i], sc = s_b[i];
        const float4 v = reinterpret_cast<const float4 *>(val + static_cast<long long>(t) * E)[e4];
        const float4 c = reinterpret_cast<const float4 *>(nc + static_cast<long long>(s) * E)[e4];
        float4 o;
        o.x = plegs_x(v.x, g, sc, c.x);
        o.y = plegs_x(v.y, g, sc, c.y);
        o.z = plegs_x(v.z, g, sc, c.z);
        o.w = plegs_x(v.w, g, sc, c.w);
        reinterpret_cast<float4 *>(key_x + static_cast<long long>(idx) * E)[e4] = o;
    }
}
