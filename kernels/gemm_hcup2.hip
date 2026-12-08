// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-hcfuse (PLAN V1-175, change c4) the qwen4exp HC mixer's up GEMM with the
// gate-mean epilogue in registers, hc_up_gm2_q8_0 - the gfx1201 twin of kernels/gfx1151/gemm_hcup2.hip (same tiling and arguments;
// RDNA 4 WMMA fragments: half8 per lane, k half 8 (lane / 16), output rows 8 (lane / 16) + v). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves). Family kernels.gemm (dec_group_h of
// kernels/shared/gemm_prefill_wmma_entry.h; hcr_gate_mean of kernels/shared/hc_rows.h from hc_rows.hip earlier in the unit).
//
// On gfx1201 the up GEMM of a prefill is otherwise the tuned GEMM + hc_gate_mean (no hc_up_gm_q8_0): this kernel's WMMA chain
// (k from 0 in steps of 16 per output tile) need not be the tuned plan's, so the host takes it for a balance / fast prefill
// only (forward/hc.cpp). Requires ncols % 64 == 0, E % 64 == 0. grid (E / 64, ceil(n / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    constexpr int HCN = 4, EB = 64, BM = HCN * EB, TT = 2, BN = 2 * 16 * TT, BK = 64, LD = BK + 8, GPR = BK / 8;
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;
    float8 acc[HCN][TT];
#pragma unroll
    for (int s = 0; s < HCN; ++s)
#pragma unroll
        for (int p = 0; p < TT; ++p) acc[s][p] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        __syncthreads();
        for (int i = threadIdx.x; i < BM * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            const size_t wrow = (size_t)(r / EB) * E + e0 + (r % EB);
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
            const int ko = kk + 8 * (lane / 16);
            half8 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = *(const half8 *)&Bs[(tg + p) * 16 + lane % 16][ko];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half8 a = *(const half8 *)&As[s * EB + eg * 16 + lane % 16][ko];
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[p], acc[s][p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        const int t = t0 + (tg + p) * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int e = e0 + eg * 16 + 8 * (lane / 16) + v;
            const size_t base = (size_t)t * HCN * E + e;
            float xv[HCN], gv[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                xv[s] = xn[base + (size_t)s * E];
                gv[s] = acc[s][p][v];
            }
            out[(size_t)t * E + e] = hcr_gate_mean(xv, gv, hc, 1, 0);
        }
    }
}

// v0252-qwen4-hcmm (PLAN V1-175): hc_up_gm3_q8_0, the weight-stationary form of hc_up_gm2_q8_0. hc_up_gm2_q8_0 decodes its 256
// weight rows x 64 k (Q8_0 -> f16 into LDS) again for every 64 tokens, behind two barriers per k step, with one block per CU
// (46 KB LDS). Here a block owns 16 e x 4 streams = 64 weight rows with the WHOLE K (ncols <= 256) decoded ONCE into LDS
// (34 KB), then 8 waves x 2 token tiles x 16 = 256 tokens; the f16 X fragments come straight from global memory (16 bytes per
// lane, no LDS, no barrier in the k loop). Bits: the same dec_group_h f16 weights, the same f16 X, the same WMMA chain (k from 0
// in steps of 16, one accumulator per output tile) and the same epilogue as hc_up_gm2_q8_0, so the output is hc_up_gm2_q8_0's
// bit for bit (checked by scratch/qwen4_hcmm/hcbench2.cpp). Host: forward/hc.cpp, a balance / fast prefill (as gm2).
// Requires ncols % 16 == 0, ncols <= 256, E % 16 == 0. grid (E / 16, ceil(n / 256)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm3_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    constexpr int HCN = 4, EB = 16, BM = HCN * EB, KMAX = 256, LD = KMAX + 8, TT = 2, BN = 8 * TT * 16;
    __shared__ _Float16 As[BM][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int gpr = ncols / 8;
    for (int i = threadIdx.x; i < BM * gpr; i += 256) {
        const int r = i / gpr, gg = i % gpr;
        const size_t wrow = (size_t)(r / EB) * E + e0 + (r % EB);
        *(half8 *)&As[r][gg * 8] = dec_group_h<QT_Q8_0>(W + wrow * row_bytes, gg);
    }
    __syncthreads();
    int tl[TT];
    bool ok[TT];
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        tl[p] = t0 + (wid * TT + p) * 16 + lane % 16;
        ok[p] = tl[p] < n_tok;
    }
    float8 acc[HCN][TT];
#pragma unroll
    for (int s = 0; s < HCN; ++s)
#pragma unroll
        for (int p = 0; p < TT; ++p) acc[s][p] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
    for (int kk = 0; kk < ncols; kk += 16) {
        const int ko = kk + 8 * (lane / 16);
        half8 b[TT];
#pragma unroll
        for (int p = 0; p < TT; ++p) {
            if (ok[p]) {
                b[p] = *(const half8 *)(X + (size_t)tl[p] * ncols + ko);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) b[p][e] = (_Float16)0.f;
            }
        }
#pragma unroll
        for (int s = 0; s < HCN; ++s) {
            const half8 a = *(const half8 *)&As[s * EB + lane % 16][ko];
#pragma unroll
            for (int p = 0; p < TT; ++p) acc[s][p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[p], acc[s][p]);
        }
    }
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        if (!ok[p]) continue;
        const int t = tl[p];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int e = e0 + 8 * (lane / 16) + v;
            const size_t base = (size_t)t * HCN * E + e;
            float xv[HCN], gv[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                xv[s] = xn[base + (size_t)s * E];
                gv[s] = acc[s][p][v];
            }
            out[(size_t)t * E + e] = hcr_gate_mean(xv, gv, hc, 1, 0);
        }
    }
}
