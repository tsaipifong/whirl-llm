// WHIRL v0252-qwen4-hcfuse (PLAN V1-175): hc_comb_norm_v4, hc_comb_norm with float4 accesses (shared by both kernel sets:
// kernels/gfx1151/hc_rows2.hip, kernels/hc_rows2.hip; included LAST there, no existing kernel moves). SPDX-License-Identifier:
// Apache-2.0. Not self-contained: the includer provides block_sum and shared/hc_rows.h.
//
// Why: the fused combine + next grouped norm (hc_comb_norm op 1 with gamma) runs at 144 GB/s on the 8060S, 70 % of the copy
// limit (scratch/qwen4_hcf/hcbench.cpp, n 4096). Each thread here owns float4 groups i4 = threadIdx.x + j * 256 (elements 4 i4 ..
// 4 i4 + 3), so a thread's elements differ from hc_comb_norm's (stride 256): the per-element combine / norm expressions are the
// same, but the sum of squares adds the elements in another order (other xn bits): balance / fast prefill only (the host keeps
// hc_comb_norm for precise and for every decode / verify step). Requires E % 4 == 0, E <= 256 * 4 * HCR_V4, 16-byte aligned rows.
#ifndef HCR_V4
#define HCR_V4 2
#endif
extern "C" __global__ void __launch_bounds__(256)
    hc_comb_norm_v4(float *res, const float *x, const float *inj, const float *gamma, float *xn, int E, int hc, int op, float eps) {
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
    float4 *o = (float4 *)(xn + row);
#pragma unroll
    for (int j = 0; j < HCR_V4; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < E4) {
            const float4 gg = g[i];
            o[i] = make_float4(hcr_norm(v[j].x, sc, gg.x), hcr_norm(v[j].y, sc, gg.y), hcr_norm(v[j].z, sc, gg.z), hcr_norm(v[j].w, sc, gg.w));
        }
    }
}
