// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-prefill (PLAN V1-175, change c4) the qwen4exp HC mixer's up GEMM with
// the gate-mean epilogue, hc_up_gm_q8_0. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included by kernels/gfx1151/whirl_kernels_gfx1151.hip right after hc_rows.hip (the place it had at the end
// of hc_rows.hip before v0252-qwen4-pfmerge moved it: the kernel order of the code object is unchanged). Family kernels.gemm
// (it uses the gemm helpers dec_group_h / ld_frag16 / WMMA16 / CROW; kernels.norm may not depend on kernels.gemm, the
// reverse edge exists - tools/gates/kernel_iso_check.py). The epilogue math hcr_gate_mean (kernels/shared/hc_rows.h) comes
// from hc_rows.hip, the kernels.norm fragment before this one (kernels.gemm declares kernels.norm in kernels/families.json);
// no #include here, so no new module include edge (layering). gfx1151 only: gfx11 WMMA fragments; on gfx1201 the host keeps
// the tuned up GEMM + hc_gate_mean (forward/hc.cpp null check).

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
