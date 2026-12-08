// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-hcfuse (PLAN V1-175) the qwen4exp HC mixer's down(/inject) GEMM for a
// prefill, hc_down_ps_q8_0, and the lo step that reduces its partial sums, hc_lo_ps. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves). Family
// kernels.gemm (gemm helpers dec_group_h / ld_frag16 / WMMA16 / CROW; the lo math hcr_lo / hcr_inj of kernels/shared/hc_rows.h
// comes from hc_rows.hip, a kernels.norm fragment earlier in the translation unit - no #include, no new include edge).
//
// Why (progress/v0252-qwen4-hcfuse.HANDOFF.md, profile table): the down matrix is [nlo = 260 (256 + 4 inject)] x [K = hc E =
// 8192]: K long, output narrow. The tuned prefill GEMM runs it at about 10-11 TF/s on the 8060S after an f32_to_f16 pass (the
// measured in-forward numbers; an early 6.7 TF/s estimate assumed 4096-row chunks). Here (prior art: vLLM mhc split-K, progress/v0252-qwen4-hcfuse.PRIOR_ART.md
// section 5): one block owns 64 tokens and ALL nlo outputs, so each activation is read once, as f32 straight from xn and
// rounded to f16 in the LDS staging ((_Float16) = f32_to_f16's rounding); K is split into S slices (gridDim.y), each writing
// its partial sums P[s][t][j]; hc_lo_ps adds the S partials in the fixed order s = 0 .. S-1 (reproducible run to run), then
// the hc_lo math. The sum order differs from the one WMMA chain over all K of the tuned GEMM: balance / fast only (the host
// keeps precise on the tuned GEMM, forward/hc.cpp).
//
// hc_down_ps_q8_0: grid (ceil(n / 64), S), block 256 (8 waves). Requires nrows <= 272, ncols % (32 S) == 0; kslice = ncols / S.
// Waves: wave w owns weight row tiles 2w, 2w + 1 (rows 0 .. 255) x the 4 token tiles; row tile 16 (rows 256 .. 271, the inject
// rows) x token tile w is done by waves 0 .. 3 when nrows > 256. P[s] at P + s * p_stride, row-major [n][nrows].
template <int TT>
__device__ __forceinline__ void hc_down_ps_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn,
                                                float *__restrict__ P, int ncols, int nrows, int n_tok, int kslice, uint64_t p_stride) {
    constexpr int BT = TT * 16, BK = 32, LD = BK + 8, RT = 17, GPR = BK / 8, IT = TT / 4;
    __shared__ _Float16 As[RT * 16][LD];
    __shared__ _Float16 Bs[BT][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int t0 = blockIdx.x * BT, s = blockIdx.y;
    const int kb = s * kslice, ke = kb + kslice;
    const bool inj = nrows > 256 && wid < 4;
    float8 acc[2 * TT];
#pragma unroll
    for (int i = 0; i < 2 * TT; ++i) acc[i] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float8 acc_i[IT];
#pragma unroll
    for (int i = 0; i < IT; ++i) acc_i[i] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    const int arows = nrows > 256 ? RT * 16 : 256;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        __syncthreads();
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
            const half16 a0 = ld_frag16(&As[(2 * wid) * 16 + lane % 16][kk]);
            const half16 a1 = ld_frag16(&As[(2 * wid + 1) * 16 + lane % 16][kk]);
            half16 ai;
            if (inj) ai = ld_frag16(&As[256 + lane % 16][kk]);
#pragma unroll
            for (int p = 0; p < TT; ++p) {
                const half16 b = ld_frag16(&Bs[p * 16 + lane % 16][kk]);
                acc[p] = WMMA16(a0, b, acc[p]);
                acc[TT + p] = WMMA16(a1, b, acc[TT + p]);
                if (inj && p % 4 == wid) acc_i[p / 4] = WMMA16(ai, b, acc_i[p / 4]);
            }
        }
    }
    float *Ps = P + (size_t)s * p_stride;
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        const int t = t0 + p * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            Ps[(size_t)t * nrows + (2 * wid) * 16 + CROW(lane, v)] = acc[p][v];
            Ps[(size_t)t * nrows + (2 * wid + 1) * 16 + CROW(lane, v)] = acc[TT + p][v];
        }
    }
    if (inj) {
#pragma unroll
        for (int q = 0; q < IT; ++q) {
            const int t = t0 + (q * 4 + wid) * 16 + lane % 16;
            if (t >= n_tok) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = 256 + CROW(lane, v);
                if (j < nrows) Ps[(size_t)t * nrows + j] = acc_i[q][v];
            }
        }
    }
}

// Measured alternatives (8060S, n 4096, S 4; scratch/qwen4_hcf/bench_s8_n4096_dn*.txt): 128 tokens per block 11.4 ms (register
// spills); a pre-decoded f16 weight copy 2.26 ms (no faster: not the Q8_0 decode); BK 64 with register prefetch 11.3 ms (256
// VGPRs, 448 spilled). This one: 2.17 ms.
extern "C" __global__ void __launch_bounds__(256)
    hc_down_ps_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn, float *__restrict__ P, int ncols,
                    int nrows, int n_tok, int kslice, uint64_t p_stride) {
    hc_down_ps_body<4>(W, row_bytes, xn, P, ncols, nrows, n_tok, kslice, p_stride);
}

// hc_down_ps16_q8_0: the same tile with 16 waves (block 512): wave w owns weight row tile w x the 4 token tiles (4 accumulators
// instead of 8: fewer VGPRs, twice the waves per block to cover the load latency); row tile 16 x token tile w for waves 0 .. 3.
// Same arguments and results as hc_down_ps_q8_0 (same WMMA chain per output tile). grid (ceil(n / 64), S), block 512.
template <int TT>
__device__ __forceinline__ void hc_down_ps16_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn,
                                                  float *__restrict__ P, int ncols, int nrows, int n_tok, int kslice, uint64_t p_stride) {
    constexpr int BT = TT * 16, BK = 32, LD = BK + 8, RT = 17, GPR = BK / 8, NT = 512;
    __shared__ _Float16 As[RT * 16][LD];
    __shared__ _Float16 Bs[BT][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int t0 = blockIdx.x * BT, s = blockIdx.y;
    const int kb = s * kslice, ke = kb + kslice;
    const bool inj = nrows > 256 && wid < TT;
    float8 acc[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) acc[i] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float8 acc_i = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    const int arows = nrows > 256 ? RT * 16 : 256;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        __syncthreads();
        for (int i = threadIdx.x; i < arows * GPR; i += NT) {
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
        for (int i = threadIdx.x; i < BT * (BK / 4); i += NT) {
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
            const half16 a0 = ld_frag16(&As[wid * 16 + lane % 16][kk]);
            half16 ai;
            if (inj) ai = ld_frag16(&As[256 + lane % 16][kk]);
#pragma unroll
            for (int p = 0; p < TT; ++p) {
                const half16 b = ld_frag16(&Bs[p * 16 + lane % 16][kk]);
                acc[p] = WMMA16(a0, b, acc[p]);
                if (inj && p == wid) acc_i = WMMA16(ai, b, acc_i);
            }
        }
    }
    float *Ps = P + (size_t)s * p_stride;
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        const int t = t0 + p * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) Ps[(size_t)t * nrows + wid * 16 + CROW(lane, v)] = acc[p][v];
    }
    if (inj) {
        const int t = t0 + wid * 16 + lane % 16;
        if (t < n_tok) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = 256 + CROW(lane, v);
                if (j < nrows) Ps[(size_t)t * nrows + j] = acc_i[v];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512)
    hc_down_ps16_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn, float *__restrict__ P, int ncols,
                      int nrows, int n_tok, int kslice, uint64_t p_stride) {
    hc_down_ps16_body<4>(W, row_bytes, xn, P, ncols, nrows, n_tok, kslice, p_stride);
}
// 128 tokens per block (8 token tiles; grid ceil(n / 128)): half the weight decode / reads per token
extern "C" __global__ void __launch_bounds__(512)
    hc_down_ps16b_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn, float *__restrict__ P, int ncols,
                       int nrows, int n_tok, int kslice, uint64_t p_stride) {
    hc_down_ps16_body<8>(W, row_bytes, xn, P, ncols, nrows, n_tok, kslice, p_stride);
}

// hc_lo over the S partials of hc_down_ps_q8_0: grid n, block 256. lo[t][i] = P[0][t][i] + P[1][t][i] + ... (s ascending);
// loa[t][0, rank) = silu(lo / hc); inj != null: inj[t][s'] = (inj_src != null ? inj_src[t][s'] (row stride inj_stride) : the
// summed lo[t][rank + s'] when nlo > rank, else 0) / hc - the arguments and the outputs of hc_lo, with P / S / p_stride for lo.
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
