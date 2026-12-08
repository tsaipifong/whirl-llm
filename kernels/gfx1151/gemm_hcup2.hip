// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-hcfuse (PLAN V1-175, change c4) a retiled hc_up_gm_q8_0: the qwen4exp HC
// mixer's up GEMM with the gate-mean epilogue in registers, hc_up_gm2_q8_0 (64 tokens per block) / hc_up_gm2b_q8_0 (128).
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (after gemm_hcdn.hip; no existing kernel
// moves). Family kernels.gemm (gemm helpers dec_group_h / ld_frag16 / WMMA16 / CROW; hcr_gate_mean of kernels/shared/hc_rows.h
// comes from hc_rows.hip earlier in the translation unit - no #include, no new include edge).
//
// Why (progress/v0252-qwen4-hcfuse.HANDOFF.md): hc_up_gm_q8_0 (gemm_hcup.hip) runs at about 9 TF/s / 90 GB/s on the 8060S. Its
// block is 16 e x 4 streams x 64 tokens with K = rank = 256, so every block re-reads its 64 tokens' f16 X ([n][256]) - E / 16 =
// 128 times over the grid - and goes through an f32 LDS tile (Cs) for the epilogue. Here a block owns 64 e x 4 streams (256
// weight rows) x BN tokens; wave w owns e group w % 4 (16 e) with all 4 stream row tiles x TT token tiles, so the 4 gate
// values of one (token, e) sit in the same lane (acc[s][..][v]) and the gate mean is done in registers.
//
// Bits: the same f16 weights in LDS (dec_group_h), the same f16 X, the same WMMA chain over k from 0 in steps of 16 per
// output tile as hc_up_gm_q8_0 / gemm_wmma_impl, so gate is bit for bit the same; the epilogue is hcr_gate_mean on the same
// four values in the same order with hc a runtime value (see gemm_hcup.hip). So the output equals hc_up_gm_q8_0's in every mode.
// Requires ncols % 64 == 0, E % 64 == 0. grid (E / 64, ceil(n / BN)), block 256.
template <int TT>
__device__ __forceinline__ void hc_up_gm2_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                               const float *__restrict__ xn, float *__restrict__ out, int ncols, int E, int n_tok,
                                               int hc) {
    constexpr int HCN = 4, EB = 64, BM = HCN * EB, BN = 2 * 16 * TT, BK = 64, LD = BK + 8, GPR = BK / 8;
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;  // this wave: e group eg (16 e), token tiles tg .. tg + TT - 1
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
            half16 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = ld_frag16(&Bs[(tg + p) * 16 + lane % 16][kk]);
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half16 a = ld_frag16(&As[s * EB + eg * 16 + lane % 16][kk]);
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = WMMA16(a, b[p], acc[s][p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        const int t = t0 + (tg + p) * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int e = e0 + eg * 16 + CROW(lane, v);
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

extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gm2_body<2>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}

extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2b_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gm2_body<4>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
