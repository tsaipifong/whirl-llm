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
