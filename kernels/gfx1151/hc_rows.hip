// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-hcgpu (PLAN V1-166) the hyper-connection (HC) kernels of qwen4exp
// (Qwen4-35B-A3B): the residual streams stay on the device for the whole forward; per sub-block the host launches
// hc_comb_norm (the previous combine + this mixer's grouped RMSNorm, one launch), the down(/inject) matmul, hc_lo, the up
// matmul and hc_gate_mean - no copy, no sync (src/model/qwen35/forward/hc.cpp). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); family
// kernels.norm. The math is kernels/shared/hc_rows.h (also the host twins of the unit tests); written for any wave size
// (block_sum), so the gfx1201 set can include this same file when qwen4exp loads there. Prior art:
// progress/v0252-qwen4-hcgpu.PRIOR_ART.md (llama.cpp dsv4_hc_pre_gated / dsv4_hc_post, gufo HcCombineKernel).

#include "shared/hc_rows.h"
#include "shared/hc_rows_kernels.h"  // the kernels (shared with the gfx1201 set, v0252-qwen4-r97up)

// v0252-qwen4-prefill (PLAN V1-175), merged into int0252 after v0252-qwen4-r97up (v0252-qwen4-pfmerge): hc_comb_norm_h below
// stays in the gfx1151 set only (opt-in, WHIRL_HC_XH=1) - the gfx1201 object is unchanged and the host takes hc_comb_norm there
// (src/model/qwen35/forward/hc.cpp: null check). The c4 kernel hc_up_gm_q8_0 is a GEMM (dec_group_h, WMMA): it lives in the
// gemm family, kernels/gfx1151/gemm_hcup.hip, included right after this file (same place in the translation unit).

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
