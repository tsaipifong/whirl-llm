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
