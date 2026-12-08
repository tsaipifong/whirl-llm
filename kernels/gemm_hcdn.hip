// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-hcfuse (PLAN V1-175) the qwen4exp HC mixer's down(/inject) GEMM of a balance /
// fast prefill, hc_down_ps_q8_0, and hc_lo_ps over its partial sums - the gfx1201 twin of kernels/gfx1151/gemm_hcdn.hip (same
// tiling, same arguments, same results; RDNA 4 WMMA fragments: half8 per lane, k half 8 (lane / 16), output rows 8 (lane / 16) + v).
// SPDX-License-Identifier: Apache-2.0. Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves).
// Family kernels.gemm (dec_group_h of kernels/shared/gemm_prefill_wmma_entry.h; hcr_lo / hcr_inj of kernels/shared/hc_rows.h from
// hc_rows.hip, a kernels.norm fragment earlier in the translation unit). Why and the measured alternatives: the gfx1151 file.
//
// grid (ceil(n / 64), S), block 256 (8 waves); nrows <= 272, ncols % (32 S) == 0, kslice = ncols / S; P[s] at P + s * p_stride,
// row-major [n][nrows]. Wave w: weight row tiles 2w, 2w + 1 x the 4 token tiles; row tile 16 (inject rows 256 ..) x token tile w
// for waves 0 .. 3 when nrows > 256.
extern "C" __global__ void __launch_bounds__(256)
    hc_down_ps_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn, float *__restrict__ P, int ncols,
                    int nrows, int n_tok, int kslice, uint64_t p_stride) {
    constexpr int BT = 64, BK = 32, LD = BK + 8, RT = 17, GPR = BK / 8;
    __shared__ _Float16 As[RT * 16][LD];
    __shared__ _Float16 Bs[BT][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int t0 = blockIdx.x * BT, s = blockIdx.y;
    const int kb = s * kslice, ke = kb + kslice;
    const bool inj = nrows > 256 && wid < 4;
    float8 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float8 acc_i = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    const int arows = nrows > 256 ? RT * 16 : 256;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        __syncthreads();
#pragma nounroll
        for (int i = threadIdx.x; i < arows * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            half8 h;
            if (r < nrows) {
                h = dec_group_h<QT_Q8_0>(W + (size_t)r * row_bytes, k0 / 8 + gg);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = (_Float16)0.f;
            }
            *(half8 *)&As[r][gg * 8] = h;
        }
#pragma nounroll
        for (int i = threadIdx.x; i < BT * (BK / 4); i += 256) {
            const int t = i / (BK / 4), c = i % (BK / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + t < n_tok) v = *(const float4 *)(xn + (size_t)(t0 + t) * ncols + k0 + c * 4);
            _Float16 *d = &Bs[t][c * 4];
            d[0] = (_Float16)v.x;
            d[1] = (_Float16)v.y;
            d[2] = (_Float16)v.z;
            d[3] = (_Float16)v.w;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ko = kk + 8 * (lane / 16);
            const half8 a0 = *(const half8 *)&As[(2 * wid) * 16 + lane % 16][ko];
            const half8 a1 = *(const half8 *)&As[(2 * wid + 1) * 16 + lane % 16][ko];
            half8 ai;
            if (inj) ai = *(const half8 *)&As[256 + lane % 16][ko];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const half8 b = *(const half8 *)&Bs[p * 16 + lane % 16][ko];
                acc[p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[p]);
                acc[4 + p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[4 + p]);
                if (inj && p == wid) acc_i = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ai, b, acc_i);
            }
        }
    }
    float *Ps = P + (size_t)s * p_stride;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int t = t0 + p * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            Ps[(size_t)t * nrows + (2 * wid) * 16 + 8 * (lane / 16) + v] = acc[p][v];
            Ps[(size_t)t * nrows + (2 * wid + 1) * 16 + 8 * (lane / 16) + v] = acc[4 + p][v];
        }
    }
    if (inj) {
        const int t = t0 + wid * 16 + lane % 16;
        if (t < n_tok) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = 256 + 8 * (lane / 16) + v;
                if (j < nrows) Ps[(size_t)t * nrows + j] = acc_i[v];
            }
        }
    }
}

// hc_lo over the S partials: as kernels/gfx1151/gemm_hcdn.hip hc_lo_ps (the same source)
extern "C" __global__ void __launch_bounds__(256)
    hc_lo_ps(const float *P, int S, uint64_t p_stride, float *loa, const float *inj_src, float *inj, int nlo, int rank, int hc,
             int inj_stride) {
    const int t = blockIdx.x;
    const float *l = P + (size_t)t * nlo;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        float v = l[i];
        for (int s = 1; s < S; ++s) v += l[(size_t)s * p_stride + i];
        loa[(size_t)t * rank + i] = hcr_lo(v, hc);
    }
    if (inj != nullptr && (int)threadIdx.x < hc) {
        float v = 0.f;
        if (inj_src != nullptr) {
            v = hcr_inj(inj_src[(size_t)t * inj_stride + threadIdx.x], hc);
        } else if (nlo > rank) {
            float a = l[rank + threadIdx.x];
            for (int s = 1; s < S; ++s) a += l[(size_t)s * p_stride + rank + threadIdx.x];
            v = hcr_inj(a, hc);
        }
        inj[(size_t)t * hc + threadIdx.x] = v;
    }
}
