// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-hcgpu (PLAN V1-166) the hyper-connection (HC) kernels of qwen4exp
// (Qwen4-35B-A3B): the residual streams stay on the device for the whole forward; per sub-block the host launches
// hc_comb_norm (the previous combine + this mixer's grouped RMSNorm, one launch), the down(/inject) matmul, hc_lo, the up
// matmul and hc_gate_mean - no copy, no sync (src/model/qwen35/forward/hc.cpp). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); family
// kernels.norm. The math is kernels/shared/hc_rows.h (also the host twins of the unit tests); written for any wave size
// (block_sum), so the gfx1201 set can include this same file when qwen4exp loads there. Prior art:
// progress/v0252-qwen4-hcgpu.PRIOR_ART.md (llama.cpp dsv4_hc_pre_gated / dsv4_hc_post, gufo HcCombineKernel).

#include "shared/hc_rows.h"

// grid (n tokens, hc streams), block 256; one block owns stream s of token t ([t][s][E] at (t hc + s) E).
// op 0: res unchanged; 1: res += x[t] * 2 sigmoid(inj[t][s]) (the combine); 2: res = x[t] (the residual's start).
// gamma != null: then xn = grouped RMSNorm of the (updated) stream * gamma[s] (the next mixer's norm).
extern "C" __global__ void __launch_bounds__(256)
    hc_comb_norm(float *res, const float *x, const float *inj, const float *gamma, float *xn, int E, int hc, int op, float eps) {
    const int t = blockIdx.x, s = blockIdx.y;
    const size_t row = ((size_t)t * hc + s) * E;
    float *r = res + row;
    const float *xr = x + (size_t)t * E;
    if (op == 1) {
        const float w = hcr_comb_w(inj[(size_t)t * hc + s]);
        for (int i = threadIdx.x; i < E; i += blockDim.x) r[i] = hcr_comb(r[i], xr[i], w);
    } else if (op == 2) {
        for (int i = threadIdx.x; i < E; i += blockDim.x) r[i] = xr[i];
    }
    if (gamma == nullptr) return;
    // each thread reads back only the elements it wrote above (same stride): no barrier needed before the sum
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) ss += r[i] * r[i];
    ss = block_sum(ss);
    const float sc = hcr_norm_scale(ss, E, eps);
    const float *g = gamma + (size_t)s * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) xn[row + i] = hcr_norm(r[i], sc, g[i]);
}

// v0252-qwen4-prefill (PLAN V1-175): hc_comb_norm that also stores the norm as f16 into xh ((_Float16)v, the rounding of
// f32_to_f16): the down / inject GEMM of the mixer then reads xh (Context::x16, registered for hcb.xn) and the f32_to_f16
// pass over [n][hc E] goes away. Same arithmetic as hc_comb_norm for res / xn (bit for bit); prefill forwards only.
extern "C" __global__ void __launch_bounds__(256)
    hc_comb_norm_h(float *res, const float *x, const float *inj, const float *gamma, float *xn, _Float16 *xh, int E, int hc, int op,
                   float eps) {
    const int t = blockIdx.x, s = blockIdx.y;
    const size_t row = ((size_t)t * hc + s) * E;
    float *r = res + row;
    const float *xr = x + (size_t)t * E;
    if (op == 1) {
        const float w = hcr_comb_w(inj[(size_t)t * hc + s]);
        for (int i = threadIdx.x; i < E; i += blockDim.x) r[i] = hcr_comb(r[i], xr[i], w);
    } else if (op == 2) {
        for (int i = threadIdx.x; i < E; i += blockDim.x) r[i] = xr[i];
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) ss += r[i] * r[i];
    ss = block_sum(ss);
    const float sc = hcr_norm_scale(ss, E, eps);
    const float *g = gamma + (size_t)s * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float v = hcr_norm(r[i], sc, g[i]);
        // keep the f32 value opaque: without it the compiler folds the last multiply and the (_Float16) cast into one
        // mixed-precision FMA (v_fma_mix, one rounding, -0 * g + 0 = +0), which is not f32_to_f16's rounding of the stored
        // xn (measured: about 1e-4 of the values one f16 ulp apart; HCXH diagnostic 2026-12-07)
        __asm__ volatile("" : "+v"(v));
        xn[row + i] = v;
        xh[row + i] = (_Float16)v;
    }
}

// grid n, block 256: loa[t][0, rank) = silu(lo[t][i] / hc) (lo row stride nlo); inj != null: inj[t][s] = inj_src[t][s] / hc
// (row stride inj_stride; inj_src null: zeros - a layer mixer without scatter weights)
extern "C" __global__ void __launch_bounds__(256)
    hc_lo(const float *lo, float *loa, const float *inj_src, float *inj, int nlo, int rank, int hc, int inj_stride) {
    const int t = blockIdx.x;
    const float *l = lo + (size_t)t * nlo;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) loa[(size_t)t * rank + i] = hcr_lo(l[i], hc);
    if (inj != nullptr && (int)threadIdx.x < hc)
        inj[(size_t)t * hc + threadIdx.x] = inj_src != nullptr ? hcr_inj(inj_src[(size_t)t * inj_stride + threadIdx.x], hc) : 0.f;
}

// grid (ceil(E / 256), n), block 256: out[t][e] = mean over the streams of xn[t][s][e] * sigmoid(gate[t][s][e])
extern "C" __global__ void __launch_bounds__(256)
    hc_gate_mean(const float *xn, const float *gate, float *out, int E, int hc) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= E) return;
    const size_t base = (size_t)t * hc * E;
    out[(size_t)t * E + e] = hcr_gate_mean(xn + base, gate + base, hc, E, e);
}

// v0252-qwen4-prefill (PLAN V1-175, change c4): the HC mixer's up GEMM with hc_gate_mean as its epilogue (Q8_0 up weights,
// hc = 4 streams). out[t][e] = mean_s xn[t][s][e] * sigmoid(gate[t][s][e]), gate[t][s][e] = sum_k W[s E + e][k] X[t][k],
// without the [n][hc E] f32 gate going through memory. The GEMM is gemm_wmma_impl's (same f16 weights in LDS - dec_group_h
// is bitwise dec_group + (_Float16) - and the same WMMA chain over k from 0 in steps of 16), so gate is bit for bit what any
// tuned prefill choice stores; the epilogue is hcr_gate_mean on the same four values in the same order. Block tile: 16 e x
// 4 streams (WMMA row tile mi = stream s) x 64 tokens, BK 64; 8 waves, 2 token tiles each. Requires ncols % 64 == 0,
// E % 16 == 0. grid (E / 16, ceil(n / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                  float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    constexpr int HCN = 4, BM = 64, BN = 64, BK = 64, LD = BK + 8, GPR = BK / 8, EJ = BM / HCN;
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    __shared__ float Cs[BN][BM + 1];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EJ, t0 = blockIdx.y * BN;
    float8 acc[2];
    acc[0] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    const int mi = wid % HCN;  // the stream of this wave's row tile
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        __syncthreads();
        for (int i = threadIdx.x; i < BM * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            const size_t wrow = (size_t)(r / EJ) * E + e0 + (r % EJ);
            *(half8 *)&As[r][gg * 8] = dec_group_h<QT_Q8_0>(W + wrow * row_bytes, k0 / 8 + gg);
        }
        for (int i = threadIdx.x; i < BN * GPR; i += 256) {
            const int t = i / GPR, gg = i % GPR;
            half8 h;
            if (t0 + t < n_tok) {
                h = *(const half8 *)(X + (size_t)(t0 + t) * ncols + k0 + gg * 8);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = (_Float16)0.f;
            }
            *(half8 *)&Bs[t][gg * 8] = h;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const half16 a = ld_frag16(&As[mi * 16 + lane % 16][kk]);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ni = (wid / HCN) * 2 + p;
                const half16 b = ld_frag16(&Bs[ni * 16 + lane % 16][kk]);
                acc[p] = WMMA16(a, b, acc[p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int ni = (wid / HCN) * 2 + p;
#pragma unroll
        for (int v = 0; v < 8; ++v) Cs[ni * 16 + lane % 16][mi * 16 + CROW(lane, v)] = acc[p][v];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < BN * EJ; i += 256) {
        const int t = i / EJ, j = i % EJ;
        if (t0 + t >= n_tok) continue;
        const size_t base = (size_t)(t0 + t) * HCN * E + e0 + j;
        float xv[HCN], gv[HCN];
#pragma unroll
        for (int s = 0; s < HCN; ++s) {
            xv[s] = xn[base + (size_t)s * E];
            gv[s] = Cs[t][s * EJ + j];
        }
        // hc (= 4) as a runtime value, as hc_gate_mean has it: a constant trip count let the compiler fold the mean differently
        // (measured 2026-12-07: the gate values were bit-equal, the means were not until hc came from the arguments)
        out[(size_t)(t0 + t) * E + e0 + j] = hcr_gate_mean(xv, gv, hc, 1, 0);
    }
}
