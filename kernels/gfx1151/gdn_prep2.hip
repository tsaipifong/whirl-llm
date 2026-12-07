// WHIRL device code (gfx1151 / RDNA 3.5): gdn_chunk_prep_s16, the f32 chunked DeltaNet prep (kernels/gfx1151/gdn.hip
// gdn_chunk_prep, the precise prefill path) with another thread -> output map in its two dot-product stages
// (v0252-qwen4-gdnpf, PLAN V1-175; opt-in WHIRL_GDN_PREP16). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (GCH, GDK, WARP from the set).
//
// Why: in gdn_chunk_prep's B = K K^T and M = Q K^T stages thread tid owns columns s4 .. s4 + 3 with s4 = (tid & 15) * 4,
// so the 16 lanes of a half-wave read Ks rows 0, 4, .., 60 at the same d: row stride 132 floats -> addresses 528 i + d,
// only 2 distinct LDS banks of 32 (an 8-way conflict on half of the stage's LDS reads). Here lane (tid & 15) owns columns
// s = (tid & 15) + 16 f (f = 0..3): 16 consecutive rows, 4 r + d -> 8 banks (2-way). Bitwise == gdn_chunk_prep: every
// output element runs the same f32 operations in the same order (the d loop, the 4 x 4 register accumulation per element,
// the same epilogue expressions); only which thread computes it changes. The inverse, W and Ut stages are gdn_chunk_prep's
// text. Gate: kt gdn (bitwise vs gdn_chunk_prep) and the precise prefill logits.

// GDNPF_PROBE (limiter probes, scratch code objects only, never set by the build: 0 = the product kernel): bit 1 skips the
// inverse sweep, 2 the K K^T / Q K^T d loops, 4 the W / Ut sI loops, 8 reads q from LDS (K) instead of global in the Q K^T
// stage of gdn_chunk_prep_s16 (wrong outputs, timing only).
#ifndef GDNPF_PROBE
#define GDNPF_PROBE 0
#endif
extern "C" __global__ void __launch_bounds__(256)
    gdn_chunk_prep_s16(const float *qkv, const float *gl, const float *beta, float *Wout, float *Uout, float *Mout,
                       float *Gout, int n_tok, int n_k_heads, int n_v_heads, int qkv_stride) {
    const int c = blockIdx.x, h = blockIdx.y, kh = h % n_k_heads;
    const int t0 = c * GCH;
    const int tid = threadIdx.x;
    __shared__ float Ks[GCH][GDK + 4];   // K, later V
    __shared__ float Ts[GCH][GCH + 1];   // B, then T
    __shared__ float G[GCH], Bt[GCH], Av[GCH];
    for (int i = tid; i < GCH * GDK / 4; i += blockDim.x) {
        const int t = i / (GDK / 4), d4 = (i % (GDK / 4)) * 4, tok = t0 + t;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < n_tok) v = *(const float4 *)(qkv + (size_t)tok * qkv_stride + (size_t)n_k_heads * GDK + (size_t)kh * GDK + d4);
        *(float4 *)&Ks[t][d4] = v;
    }
#include "shared/gdn_gscan.h"  // G = inclusive scan of g, Bt = beta of the chunk (ADR-0005)
    __syncthreads();
    if (tid < GCH) Av[tid] = __expf(G[tid]);
    // rows t4 .. t4 + 3 (as gdn_chunk_prep), columns s0 + 16 f (gdn_chunk_prep: s4 .. s4 + 3)
    const int t4 = (tid >> 4) * 4, s0 = tid & 15;
    {
        float acc[4][4] = {};
        for (int d = 0; d < ((GDNPF_PROBE & 2) ? 0 : GDK); ++d) {
            float kt[4], ks[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                kt[e] = Ks[t4 + e][d];
                ks[e] = Ks[s0 + 16 * e][d];
            }
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[e][f] += kt[e] * ks[f];
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int t = t4 + e, sI = s0 + 16 * f;
                Ts[t][sI] = (sI < t) ? Bt[t] * __expf(G[t] - G[sI]) * acc[e][f] : 0.f;
            }
    }
    // M = e^{G_t-G_s} q_t.k_s (s <= t); q rows straight from global (4 rows/thread)
    {
        float acc[4][4] = {};
        const float *qr[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) qr[e] = qkv + (size_t)min(t0 + t4 + e, n_tok - 1) * qkv_stride + (size_t)kh * GDK;
        for (int d = 0; d < ((GDNPF_PROBE & 2) ? 0 : GDK); d += 4) {
            float4 q4[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) q4[e] = (GDNPF_PROBE & 8) ? *(const float4 *)&Ks[t4 + e][d] : *(const float4 *)(qr[e] + d);
#pragma unroll
            for (int dd = 0; dd < 4; ++dd) {
                float ks[4];
#pragma unroll
                for (int f = 0; f < 4; ++f) ks[f] = Ks[s0 + 16 * f][d + dd];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float qv = dd == 0 ? q4[e].x : dd == 1 ? q4[e].y : dd == 2 ? q4[e].z : q4[e].w;
#pragma unroll
                    for (int f = 0; f < 4; ++f) acc[e][f] += qv * ks[f];
                }
            }
        }
        const size_t ch = (size_t)c * n_v_heads + h;
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int t = t4 + e, sI = s0 + 16 * f;
                Mout[ch * GCH * GCH + (size_t)t * GCH + sI] =
                    (sI <= t && t0 + t < n_tok) ? __expf(G[t] - G[sI]) * acc[e][f] : 0.f;
            }
    }
    __syncthreads();
    // T = (I + B)^-1 by column sweep (gdn_chunk_prep's text)
    for (int i = tid; i < GCH * GCH; i += blockDim.x) Ts[i / GCH][i % GCH] = -Ts[i / GCH][i % GCH];
    __syncthreads();
    for (int r = 1; r < ((GDNPF_PROBE & 1) ? 1 : GCH - 1); ++r) {
        const int rows = GCH - 1 - r;
        for (int i = tid; i < rows * r; i += blockDim.x) {
            const int t = r + 1 + i / r, sI = i % r;
            Ts[t][sI] += Ts[t][r] * Ts[r][sI];
        }
        __syncthreads();
    }
    const size_t ch = (size_t)c * n_v_heads + h;
    // W = T diag(beta A) K : thread -> rows t4.., 8 dims d8.. (gdn_chunk_prep's text)
    {
        const int d8 = (tid & 15) * 8;
        float acc[4][8];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; ++f) acc[e][f] = (t4 + e < GCH) ? Bt[t4 + e] * Av[t4 + e] * Ks[t4 + e][d8 + f] : 0.f;
        for (int sI = 0; sI < ((GDNPF_PROBE & 4) ? 0 : t4 + 3); ++sI) {
            const float cs = Bt[sI] * Av[sI];
            float kv[8];
#pragma unroll
            for (int f = 0; f < 8; ++f) kv[f] = cs * Ks[sI][d8 + f];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float tv = (sI < t4 + e) ? Ts[t4 + e][sI] : 0.f;
#pragma unroll
                for (int f = 0; f < 8; ++f) acc[e][f] += tv * kv[f];
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; f += 4)
                *(float4 *)(Wout + ch * GCH * GDK + (size_t)(t4 + e) * GDK + d8 + f) =
                    make_float4(acc[e][f], acc[e][f + 1], acc[e][f + 2], acc[e][f + 3]);
    }
    __syncthreads();
    for (int i = tid; i < GCH * GDK / 4; i += blockDim.x) {
        const int t = i / (GDK / 4), d4 = (i % (GDK / 4)) * 4, tok = t0 + t;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < n_tok) v = *(const float4 *)(qkv + (size_t)tok * qkv_stride + (size_t)2 * n_k_heads * GDK + (size_t)h * GDK + d4);
        *(float4 *)&Ks[t][d4] = v;
    }
    __syncthreads();
    // Ut = T diag(beta) V (gdn_chunk_prep's text)
    {
        const int d8 = (tid & 15) * 8;
        float acc[4][8];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; ++f) acc[e][f] = Bt[t4 + e] * Ks[t4 + e][d8 + f];
        for (int sI = 0; sI < ((GDNPF_PROBE & 4) ? 0 : t4 + 3); ++sI) {
            const float cs = Bt[sI];
            float vv[8];
#pragma unroll
            for (int f = 0; f < 8; ++f) vv[f] = cs * Ks[sI][d8 + f];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float tv = (sI < t4 + e) ? Ts[t4 + e][sI] : 0.f;
#pragma unroll
                for (int f = 0; f < 8; ++f) acc[e][f] += tv * vv[f];
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; f += 4)
                *(float4 *)(Uout + ch * GCH * GDK + (size_t)(t4 + e) * GDK + d8 + f) =
                    make_float4(acc[e][f], acc[e][f + 1], acc[e][f + 2], acc[e][f + 3]);
    }
    if (tid < GCH) Gout[ch * GCH + tid] = G[tid];
}

// gdn_chunk_prep_t (v0252-qwen4-gdnpf c6, opt-in WHIRL_GDN_PREP16=2): gdn_chunk_prep with the Q K^T stage reading q from
// LDS instead of global memory. gdn_chunk_prep loads each q row straight from global inside the d loop (the 16 threads that
// share 4 rows load the same 2 KB each). Limiter probes (8060s_precise_*_gdnprof_prb*.err, per 1k rows): prep 50.5; without
// the two dot stages 37.0; with q read from LDS as float4 (probe 8) 36.6. Here the stage runs FIRST, while the T buffer is
// still free: q is staged there in two halves of 64 dims at row stride GCH + 4 (float4 stores and float4 reads; c5 staged it
// at stride GCH + 1 with scalar accesses and gained only 1.5 ms), then K K^T runs and writes B into the buffer at
// gdn_chunk_prep's stride GCH + 1. Bitwise == gdn_chunk_prep: same thread -> element map (t4, s4), the same f32 operations in
// the same order (d ascending, the e / f loops), the same rows (q row min(t, n_tok - 1)), the same epilogue expressions; the
// B / inverse / W / Ut text is gdn_chunk_prep's. (Slower earlier tries: c3 32-dim LDS tiles 52.1 -> 66.5, c4 K transposed in
// LDS 53.7 -> 60.4; texts in scratch/qwen4_gdnpf.) Gate: kt gdn (bitwise vs gdn_chunk_prep), precise logits.
extern "C" __global__ void __launch_bounds__(256)
    gdn_chunk_prep_t(const float *qkv, const float *gl, const float *beta, float *Wout, float *Uout, float *Mout,
                     float *Gout, int n_tok, int n_k_heads, int n_v_heads, int qkv_stride) {
    const int c = blockIdx.x, h = blockIdx.y, kh = h % n_k_heads;
    const int t0 = c * GCH;
    const int tid = threadIdx.x;
    __shared__ float Ks[GCH][GDK + 4];  // K, later V
    __shared__ __attribute__((aligned(16))) union {
        float t[GCH][GCH + 1];  // B, then T (gdn_chunk_prep's Ts)
        float q[GCH][GCH + 4];  // first: q, one 64-dim half at a time
    } TQ;
#define Ts TQ.t
#define Qs TQ.q
    __shared__ float G[GCH], Bt[GCH], Av[GCH];
    for (int i = tid; i < GCH * GDK / 4; i += blockDim.x) {
        const int t = i / (GDK / 4), d4 = (i % (GDK / 4)) * 4, tok = t0 + t;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < n_tok) v = *(const float4 *)(qkv + (size_t)tok * qkv_stride + (size_t)n_k_heads * GDK + (size_t)kh * GDK + d4);
        *(float4 *)&Ks[t][d4] = v;
    }
#include "shared/gdn_gscan.h"  // G = inclusive scan of g, Bt = beta of the chunk (ADR-0005)
    __syncthreads();
    if (tid < GCH) Av[tid] = __expf(G[tid]);
    // 4x4 register tiles: thread -> rows t4*4.., cols s4*4.. (gdn_chunk_prep's map)
    const int t4 = (tid >> 4) * 4, s4 = (tid & 15) * 4;
    const size_t ch = (size_t)c * n_v_heads + h;
    {  // M = e^{G_t-G_s} q_t.k_s (s <= t); q rows (row min(t, n_tok - 1), as gdn_chunk_prep) staged in Qs, 64 dims at a time
        float acc[4][4] = {};
        for (int half = 0; half < GDK; half += GCH) {
            __syncthreads();
            for (int i = tid; i < GCH * GCH / 4; i += blockDim.x) {
                const int t = i / (GCH / 4), d4 = (i % (GCH / 4)) * 4;
                *(float4 *)&Qs[t][d4] = *(const float4 *)(qkv + (size_t)min(t0 + t, n_tok - 1) * qkv_stride + (size_t)kh * GDK + half + d4);
            }
            __syncthreads();
            for (int d = 0; d < GCH; d += 4) {
                float4 q4[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) q4[e] = *(const float4 *)&Qs[t4 + e][d];
#pragma unroll
                for (int dd = 0; dd < 4; ++dd) {
                    float ks[4];
#pragma unroll
                    for (int f = 0; f < 4; ++f) ks[f] = Ks[s4 + f][half + d + dd];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float qv = dd == 0 ? q4[e].x : dd == 1 ? q4[e].y : dd == 2 ? q4[e].z : q4[e].w;
#pragma unroll
                        for (int f = 0; f < 4; ++f) acc[e][f] += qv * ks[f];
                    }
                }
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int t = t4 + e, sI = s4 + f;
                Mout[ch * GCH * GCH + (size_t)t * GCH + sI] = (sI <= t && t0 + t < n_tok) ? __expf(G[t] - G[sI]) * acc[e][f] : 0.f;
            }
    }
    {  // B = K K^T (gdn_chunk_prep's text)
        float acc[4][4] = {};
        for (int d = 0; d < GDK; ++d) {
            float kt[4], ks[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                kt[e] = Ks[t4 + e][d];
                ks[e] = Ks[s4 + e][d];
            }
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[e][f] += kt[e] * ks[f];
        }
        __syncthreads();  // every thread done reading q from Ts
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int t = t4 + e, sI = s4 + f;
                Ts[t][sI] = (sI < t) ? Bt[t] * __expf(G[t] - G[sI]) * acc[e][f] : 0.f;
            }
    }
    __syncthreads();
    // T = (I + B)^-1 by column sweep (gdn_chunk_prep's text)
    for (int i = tid; i < GCH * GCH; i += blockDim.x) Ts[i / GCH][i % GCH] = -Ts[i / GCH][i % GCH];
    __syncthreads();
    for (int r = 1; r < GCH - 1; ++r) {
        const int rows = GCH - 1 - r;
        for (int i = tid; i < rows * r; i += blockDim.x) {
            const int t = r + 1 + i / r, sI = i % r;
            Ts[t][sI] += Ts[t][r] * Ts[r][sI];
        }
        __syncthreads();
    }
    // W = T diag(beta A) K : thread -> rows t4.., 8 dims d8.. (gdn_chunk_prep's text)
    {
        const int d8 = (tid & 15) * 8;
        float acc[4][8];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; ++f) acc[e][f] = (t4 + e < GCH) ? Bt[t4 + e] * Av[t4 + e] * Ks[t4 + e][d8 + f] : 0.f;
        for (int sI = 0; sI < t4 + 3; ++sI) {
            const float cs = Bt[sI] * Av[sI];
            float kv[8];
#pragma unroll
            for (int f = 0; f < 8; ++f) kv[f] = cs * Ks[sI][d8 + f];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float tv = (sI < t4 + e) ? Ts[t4 + e][sI] : 0.f;
#pragma unroll
                for (int f = 0; f < 8; ++f) acc[e][f] += tv * kv[f];
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; f += 4)
                *(float4 *)(Wout + ch * GCH * GDK + (size_t)(t4 + e) * GDK + d8 + f) =
                    make_float4(acc[e][f], acc[e][f + 1], acc[e][f + 2], acc[e][f + 3]);
    }
    __syncthreads();
    for (int i = tid; i < GCH * GDK / 4; i += blockDim.x) {
        const int t = i / (GDK / 4), d4 = (i % (GDK / 4)) * 4, tok = t0 + t;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < n_tok) v = *(const float4 *)(qkv + (size_t)tok * qkv_stride + (size_t)2 * n_k_heads * GDK + (size_t)h * GDK + d4);
        *(float4 *)&Ks[t][d4] = v;
    }
    __syncthreads();
    // Ut = T diag(beta) V (gdn_chunk_prep's text)
    {
        const int d8 = (tid & 15) * 8;
        float acc[4][8];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; ++f) acc[e][f] = Bt[t4 + e] * Ks[t4 + e][d8 + f];
        for (int sI = 0; sI < t4 + 3; ++sI) {
            const float cs = Bt[sI];
            float vv[8];
#pragma unroll
            for (int f = 0; f < 8; ++f) vv[f] = cs * Ks[sI][d8 + f];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float tv = (sI < t4 + e) ? Ts[t4 + e][sI] : 0.f;
#pragma unroll
                for (int f = 0; f < 8; ++f) acc[e][f] += tv * vv[f];
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 8; f += 4)
                *(float4 *)(Uout + ch * GCH * GDK + (size_t)(t4 + e) * GDK + d8 + f) =
                    make_float4(acc[e][f], acc[e][f + 1], acc[e][f + 2], acc[e][f + 3]);
    }
    if (tid < GCH) Gout[ch * GCH + tid] = G[tid];
#undef Ts
#undef Qs
}
