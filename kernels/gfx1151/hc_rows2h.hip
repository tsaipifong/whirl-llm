// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-xnh8s (PLAN V1-169) hc_comb_norm_v4xh for the 8060S: hc_comb_norm_v4 whose
// grouped norm goes ONLY to xh as f16 ((_Float16) of the same f32 value; no f32 xn write); res as hc_comb_norm_v4.
// SPDX-License-Identifier: Apache-2.0. Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing
// kernel moves); family kernels.norm; block_sum and shared/hc_rows.h (hcr_comb_w / hcr_comb / hcr_norm_scale / hcr_norm) and HCR_V4
// come from hc_rows.hip / hc_rows2.hip earlier in the translation unit.
// The gfx1201 twin is kernels/hc_rows2.hip (447d4929); it is kept there unchanged so the gfx1201 code object stays bit-identical.
// Host: WHIRL_HC_XNH=1 (forward/hc.cpp hcNormLaunch); the down(/inject) GEMM reads xh as its registered x16 input and
// hc_up_gm_q8_0h (kernels/gfx1151/gemm_hcuph.hip) reads it in place of the f32 xn. Balance / fast prefill only (xn kept as an f16
// intermediate). Same requirements as hc_comb_norm_v4 plus an 8-byte aligned xh. grid (n, hc), block 256.
#ifndef HCX_HALF4_DEFINED
#define HCX_HALF4_DEFINED
typedef _Float16 hcx_half4 __attribute__((ext_vector_type(4)));
#endif
extern "C" __global__ void __launch_bounds__(256)
    hc_comb_norm_v4xh(float *res, const float *x, const float *inj, const float *gamma, _Float16 *xh, int E, int hc, int op, float eps) {
    const int t = blockIdx.x, s = blockIdx.y;
    const size_t row = ((size_t)t * hc + s) * E;
    float4 *r = (float4 *)(res + row);
    const float4 *xr = (const float4 *)(x + (size_t)t * E);
    const int E4 = E / 4;
    float4 v[HCR_V4];
    const float w = op == 1 ? hcr_comb_w(inj[(size_t)t * hc + s]) : 0.f;
#pragma unroll
    for (int j = 0; j < HCR_V4; ++j) {
        const int i = threadIdx.x + j * 256;
        v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < E4) {
            float4 a = r[i];
            if (op == 1) {
                const float4 b = xr[i];
                a.x = hcr_comb(a.x, b.x, w);
                a.y = hcr_comb(a.y, b.y, w);
                a.z = hcr_comb(a.z, b.z, w);
                a.w = hcr_comb(a.w, b.w, w);
                r[i] = a;
            } else if (op == 2) {
                a = xr[i];
                r[i] = a;
            }
            v[j] = a;
        }
    }
    if (gamma == nullptr) return;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < HCR_V4; ++j) ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    ss = block_sum(ss);
    const float sc = hcr_norm_scale(ss, E, eps);
    const float4 *g = (const float4 *)(gamma + (size_t)s * E);
    hcx_half4 *o = (hcx_half4 *)(xh + row);
#pragma unroll
    for (int j = 0; j < HCR_V4; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < E4) {
            const float4 gg = g[i];
            hcx_half4 h;
            h.x = (_Float16)hcr_norm(v[j].x, sc, gg.x);
            h.y = (_Float16)hcr_norm(v[j].y, sc, gg.y);
            h.z = (_Float16)hcr_norm(v[j].z, sc, gg.z);
            h.w = (_Float16)hcr_norm(v[j].w, sc, gg.w);
            o[i] = h;
        }
    }
}
