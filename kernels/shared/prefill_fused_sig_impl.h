// WHIRL v0252-qwen4-r97up: the qwen4exp sigmoid-gate twins gated_norm_x16_sg / gated_norm_x16h_sg (moved here from
// kernels/gfx1151/prefill_fused_sig.hip, v0252-qwen4-gdn), shared by both kernel sets. SPDX-License-Identifier: Apache-2.0
// Not self-contained: the includer provides warp_sum, block_max, fp8_of, x8t_off and GN_HPW (prefill_fused.hip).

// gated_norm_x_impl with the sigmoid gate (private copy)
template <bool FP8, typename ZT = float, bool TL = false>
__device__ void gated_norm_sg_impl(const float *o, const ZT *z, const float *w, uint8_t *q, float *sx, int n_heads, float eps) {
    int dv = 128;
    asm volatile("" : "+s"(dv));  // runtime divisor like gdn_gated_norm (ss / dv)
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int row = n_heads * 128;
    const float *orow = o + (size_t)blockIdx.x * row;
    const ZT *zrow = z + (size_t)blockIdx.x * row;
    float y[GN_HPW][4];
    float m = 0.f;
#pragma unroll
    for (int hh = 0; hh < GN_HPW; ++hh) {
        const int h = wid + 8 * hh;
        if (h < n_heads) {
            float s[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                y[hh][k] = orow[h * 128 + 32 * k + lane];
                float sq = y[hh][k] * y[hh][k];
                asm volatile("" : "+v"(sq));  // no fma into the first butterfly add (block_sum sums rounded squares)
                s[k] = warp_sum(sq);
            }
            // second level exactly as block_sum does it: wave 0 lanes 0..3 hold s0..s3, warp_sum, lane 0
            float t4 = lane == 0 ? s[0] : lane == 1 ? s[1] : lane == 2 ? s[2] : lane == 3 ? s[3] : 0.f;
            t4 = warp_sum(t4);
            const float ss = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, t4)));  // uniform: the norm factor goes through the scalar unit as in gdn_gated_norm
            const float r = rsqrtf(ss / dv + eps);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = 32 * k + lane;
                const float zz = (float)zrow[h * 128 + i];
                y[hh][k] = y[hh][k] * r * w[i] * (1.f / (1.f + __expf(-zz)));
                asm volatile("" : "+v"(y[hh][k]));
                m = fmaxf(m, fabsf(y[hh][k]));
            }
        }
    }
    if (FP8) {
        m = block_max(m);
        const float inv = m > 0.f ? 448.f / m : 0.f;
        if (tid == 0) sx[blockIdx.x] = m > 0.f ? m / 448.f : 0.f;
        uint8_t *qr = q + (size_t)blockIdx.x * row;
#pragma unroll
        for (int hh = 0; hh < GN_HPW; ++hh) {
            const int h = wid + 8 * hh;
            if (h < n_heads)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (TL) q[x8t_off(blockIdx.x, h * 128 + 32 * k + lane, row)] = fp8_of(y[hh][k], inv);
                    else qr[h * 128 + 32 * k + lane] = fp8_of(y[hh][k], inv);
                }
        }
    } else {
        _Float16 *qr = (_Float16 *)q + (size_t)blockIdx.x * row;
#pragma unroll
        for (int hh = 0; hh < GN_HPW; ++hh) {
            const int h = wid + 8 * hh;
            if (h < n_heads)
#pragma unroll
                for (int k = 0; k < 4; ++k) qr[h * 128 + 32 * k + lane] = (_Float16)y[hh][k];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) gated_norm_x16_sg(const float *o, const float *z, const float *w, uint8_t *q, float *sx, int n_heads, float eps) {
    gated_norm_sg_impl<false>(o, z, w, q, sx, n_heads, eps);
}
extern "C" __global__ void __launch_bounds__(256) gated_norm_x16h_sg(const float *o, const _Float16 *z, const float *w, uint8_t *q, float *sx, int n_heads, float eps) {
    gated_norm_sg_impl<false, _Float16>(o, z, w, q, sx, n_heads, eps);
}
