// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-8hcn (PLAN V1-169) hc_comb_norm_v4xt, the token-major twin of hc_comb_norm_v4xh.
// SPDX-License-Identifier: Apache-2.0. Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing
// kernel moves); family kernels.norm; block_sum's WARP / warp_sum, shared/hc_rows.h, HCR_V4 and hcx_half4 (hc_rows2h.hip) come
// earlier in the translation unit.
// v0252-qwen4-8hcn (PLAN V1-169): hc_comb_norm_v4xt = hc_comb_norm_v4xh token-major: one 256-thread block per token t handles
// its 4 streams (grid (n), block 256), so the token's x row is read once (hc_comb_norm_v4xh's grid (n, hc) dispatches t fastest:
// the 4 blocks of one x row are n blocks apart and x came from DRAM up to 4 times; 184.5 MB minimum per call at n 2048, 1145 us
// = 161 GB/s, progress/v0252-qwen4-8hcn.PRIOR_ART.md; layout as llama.cpp dsv4_hc_post_f32). Bit-identical to hc_comb_norm_v4xh:
// each thread owns the same float4 groups i = threadIdx.x + j * 256 of every stream, the per-thread sum of squares is the same
// expression, and the block reduction of each stream is block_sum's tree (warp_sum per wave, one LDS slot per wave, warp_sum of
// the wave sums by wave 0) run on 4 independent values. Requires hc == HCX_T (host: HC == 4) and hc_comb_norm_v4xh's
// requirements (E % 4 == 0, E <= 256 * 4 * HCR_V4, 16-byte aligned rows, 8-byte aligned xh). Host: WHIRL_HC_XNT (forward/hc.cpp).
#define HCX_T 4
extern "C" __global__ void __launch_bounds__(256)
    hc_comb_norm_v4xt(float *res, const float *x, const float *inj, const float *gamma, _Float16 *xh, int E, int hc, int op, float eps) {
    const int t = blockIdx.x;
    const int E4 = E / 4;
    const float4 *xr = (const float4 *)(x + (size_t)t * E);
    float4 xb[HCR_V4];  // the token's x row, loaded once for its 4 streams (op 1 / 2)
#pragma unroll
    for (int j = 0; j < HCR_V4; ++j) {
        const int i = threadIdx.x + j * 256;
        xb[j] = (op == 1 || op == 2) && i < E4 ? xr[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 v[HCX_T][HCR_V4];
#pragma unroll
    for (int s = 0; s < HCX_T; ++s) {
        float4 *r = (float4 *)(res + ((size_t)t * hc + s) * E);
        const float w = op == 1 ? hcr_comb_w(inj[(size_t)t * hc + s]) : 0.f;
#pragma unroll
        for (int j = 0; j < HCR_V4; ++j) {
            const int i = threadIdx.x + j * 256;
            v[s][j] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < E4) {
                float4 a = r[i];
                if (op == 1) {
                    const float4 b = xb[j];
                    a.x = hcr_comb(a.x, b.x, w);
                    a.y = hcr_comb(a.y, b.y, w);
                    a.z = hcr_comb(a.z, b.z, w);
                    a.w = hcr_comb(a.w, b.w, w);
                    r[i] = a;
                } else if (op == 2) {
                    a = xb[j];
                    r[i] = a;
                }
                v[s][j] = a;
            }
        }
    }
    if (gamma == nullptr) return;
    // block_sum (kernels/shared/block_sum.h) on HCX_T values at once: the same tree per value
    __shared__ float sh[HCX_T][32];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    float ss[HCX_T];
#pragma unroll
    for (int s = 0; s < HCX_T; ++s) {
        float q = 0.f;
#pragma unroll
        for (int j = 0; j < HCR_V4; ++j) q += v[s][j].x * v[s][j].x + v[s][j].y * v[s][j].y + v[s][j].z * v[s][j].z + v[s][j].w * v[s][j].w;
        ss[s] = warp_sum(q);
    }
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < HCX_T; ++s) sh[s][wid] = ss[s];
    }
    __syncthreads();
    const int nw = (blockDim.x + WARP - 1) / WARP;
    if (wid == 0) {
#pragma unroll
        for (int s = 0; s < HCX_T; ++s) {
            float q = (threadIdx.x < nw) ? sh[s][threadIdx.x] : 0.0f;
            q = warp_sum(q);
            ss[s] = q;
        }
    }
    __syncthreads();  // every wave has read its sh slots before wave 0 overwrites sh[s][0]
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < HCX_T; ++s) sh[s][0] = ss[s];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < HCX_T; ++s) {
        const float sc = hcr_norm_scale(sh[s][0], E, eps);
        const float4 *g = (const float4 *)(gamma + (size_t)s * E);
        hcx_half4 *o = (hcx_half4 *)(xh + ((size_t)t * hc + s) * E);
#pragma unroll
        for (int j = 0; j < HCR_V4; ++j) {
            const int i = threadIdx.x + j * 256;
            if (i < E4) {
                const float4 gg = g[i];
                hcx_half4 h;
                h.x = (_Float16)hcr_norm(v[s][j].x, sc, gg.x);
                h.y = (_Float16)hcr_norm(v[s][j].y, sc, gg.y);
                h.z = (_Float16)hcr_norm(v[s][j].z, sc, gg.z);
                h.w = (_Float16)hcr_norm(v[s][j].w, sc, gg.w);
                o[i] = h;
            }
        }
    }
}
