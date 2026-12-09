// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-hcfuse (PLAN V1-175, change c4) the qwen4exp HC mixer's up GEMM with the
// gate-mean epilogue in registers, hc_up_gm2_q8_0 - the gfx1201 twin of kernels/gfx1151/gemm_hcup2.hip (same tiling and arguments;
// RDNA 4 WMMA fragments: half8 per lane, k half 8 (lane / 16), output rows 8 (lane / 16) + v). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves). Family kernels.gemm (dec_group_h of
// kernels/shared/gemm_prefill_wmma_entry.h; hcr_gate_mean of kernels/shared/hc_rows.h from hc_rows.hip earlier in the unit).
//
// On gfx1201 the up GEMM of a prefill is otherwise the tuned GEMM + hc_gate_mean (no hc_up_gm_q8_0): this kernel's WMMA chain
// (k from 0 in steps of 16 per output tile) need not be the tuned plan's, so the host takes it for a balance / fast prefill
// only (forward/hc.cpp). Requires ncols % 64 == 0, E % 64 == 0. grid (E / 64, ceil(n / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    constexpr int HCN = 4, EB = 64, BM = HCN * EB, TT = 2, BN = 2 * 16 * TT, BK = 64, LD = BK + 8, GPR = BK / 8;
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;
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
            const int ko = kk + 8 * (lane / 16);
            half8 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = *(const half8 *)&Bs[(tg + p) * 16 + lane % 16][ko];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half8 a = *(const half8 *)&As[s * EB + eg * 16 + lane % 16][ko];
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[p], acc[s][p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        const int t = t0 + (tg + p) * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int e = e0 + eg * 16 + 8 * (lane / 16) + v;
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

// v0252-qwen4-r97hcup (PLAN V1-175): hc_up_gm2v_q8_0 = hc_up_gm2_q8_0 with a coalesced gate-mean epilogue (WHIRL_HC_UPEPI=1,
// forward/hc.cpp; default off = hc_up_gm2_q8_0). Same tiling, same WMMA chain, same hcr_gate_mean per element (same s order):
// only where the values go through differs. After the k loop the gates of one token group p (32 tokens x 64 e x 4 streams,
// [4][32][68] f32 = 34,816 B) are staged in the As space, then each thread takes 4 consecutive e of one token row: xn and out
// are read / written as float4 (16 threads = 256 contiguous bytes per row) instead of scalar f32 with lanes 4 E floats apart.
// The xn float4s of p = 0 are issued at the start of the last k step and those of p = 1 before p = 0's epilogue (xn does not
// depend on the GEMM). Requires ncols % 64 == 0, E % 64 == 0, xn / out 16-byte aligned. grid (E / 64, ceil(n / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2v_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    constexpr int HCN = 4, EB = 64, BM = HCN * EB, TT = 2, BN = 2 * 16 * TT, BK = 64, LD = BK + 8, GPR = BK / 8;
    constexpr int GR = 32, GLD = EB + 4;  // staged gate rows per p (2 wave halves x 16 tokens), padded row length (f32)
    static_assert(HCN * GR * GLD * 4 <= BM * LD * 2, "gate stage must fit in As");
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;
    // epilogue mapping: thread -> (row er of a 16-row pass, 4 e at ec); pass q holds wave half q's tokens
    const int er = threadIdx.x / 16, ec = (threadIdx.x % 16) * 4;
    float8 acc[HCN][TT];
#pragma unroll
    for (int s = 0; s < HCN; ++s)
#pragma unroll
        for (int p = 0; p < TT; ++p) acc[s][p] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float4 xa[2][HCN], xb[2][HCN];
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if (k0 + BK >= ncols) {  // last k step: issue p = 0's xn now (no dependence on the GEMM)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int t = t0 + (2 * q) * 16 + er;
#pragma unroll
                for (int s = 0; s < HCN; ++s)
                    xa[q][s] = t < n_tok ? *(const float4 *)(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec) : z4;
            }
        }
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
            const int ko = kk + 8 * (lane / 16);
            half8 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = *(const half8 *)&Bs[(tg + p) * 16 + lane % 16][ko];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half8 a = *(const half8 *)&As[s * EB + eg * 16 + lane % 16][ko];
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[p], acc[s][p]);
            }
        }
    }
    float *G = (float *)&As[0][0];  // [HCN][GR][GLD]
    const int gr = (wid / 4) * 16 + lane % 16, gc = eg * 16 + 8 * (lane / 16);
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        __syncthreads();  // p = 0: the last k step's As / Bs reads are done; p = 1: p = 0's gate reads are done
#pragma unroll
        for (int s = 0; s < HCN; ++s) {
            float *g = G + (s * GR + gr) * GLD + gc;
            *(float4 *)g = make_float4(acc[s][p][0], acc[s][p][1], acc[s][p][2], acc[s][p][3]);
            *(float4 *)(g + 4) = make_float4(acc[s][p][4], acc[s][p][5], acc[s][p][6], acc[s][p][7]);
        }
        __syncthreads();
        if (p == 0) {  // issue p = 1's xn before p = 0's epilogue math
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int t = t0 + (2 * q + 1) * 16 + er;
#pragma unroll
                for (int s = 0; s < HCN; ++s)
                    xb[q][s] = t < n_tok ? *(const float4 *)(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec) : z4;
            }
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = t0 + (2 * q + p) * 16 + er;
            if (t >= n_tok) continue;
            float4 gs[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) gs[s] = *(const float4 *)(G + (s * GR + q * 16 + er) * GLD + ec);
            float r4[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float xv[HCN], gv[HCN];
#pragma unroll
                for (int s = 0; s < HCN; ++s) {
                    const float4 xs = p == 0 ? xa[q][s] : xb[q][s];
                    xv[s] = c == 0 ? xs.x : c == 1 ? xs.y : c == 2 ? xs.z : xs.w;
                    gv[s] = c == 0 ? gs[s].x : c == 1 ? gs[s].y : c == 2 ? gs[s].z : gs[s].w;
                }
                r4[c] = hcr_gate_mean(xv, gv, hc, 1, 0);
            }
            *(float4 *)(out + (size_t)t * E + e0 + ec) = make_float4(r4[0], r4[1], r4[2], r4[3]);
        }
    }
}

// v0252-qwen4-r97up16 (PLAN V1-169): hc_up_gm2vh_q8_0 = hc_up_gm2v_q8_0 reading xn as f16 (xh, written by hc_comb_norm_v4xh in
// place of the f32 xn; WHIRL_HC_XNH=1, forward/hc.cpp, balance / fast prefill only). Every line below is hc_up_gm2v_q8_0's
// except the xn loads: 8-byte half4 per (token, stream, 4 e), widened to float. Requires xh 8-byte and out 16-byte aligned.
#ifndef HCX_HALF4_DEFINED
#define HCX_HALF4_DEFINED
typedef _Float16 hcx_half4 __attribute__((ext_vector_type(4)));
#endif
static __device__ __forceinline__ float4 hcx_ld4h(const _Float16 *p) {
    const hcx_half4 h = *(const hcx_half4 *)p;
    return make_float4((float)h.x, (float)h.y, (float)h.z, (float)h.w);
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2vh_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    constexpr int HCN = 4, EB = 64, BM = HCN * EB, TT = 2, BN = 2 * 16 * TT, BK = 64, LD = BK + 8, GPR = BK / 8;
    constexpr int GR = 32, GLD = EB + 4;  // staged gate rows per p (2 wave halves x 16 tokens), padded row length (f32)
    static_assert(HCN * GR * GLD * 4 <= BM * LD * 2, "gate stage must fit in As");
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;
    // epilogue mapping: thread -> (row er of a 16-row pass, 4 e at ec); pass q holds wave half q's tokens
    const int er = threadIdx.x / 16, ec = (threadIdx.x % 16) * 4;
    float8 acc[HCN][TT];
#pragma unroll
    for (int s = 0; s < HCN; ++s)
#pragma unroll
        for (int p = 0; p < TT; ++p) acc[s][p] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float4 xa[2][HCN], xb[2][HCN];
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if (k0 + BK >= ncols) {  // last k step: issue p = 0's xn now (no dependence on the GEMM)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int t = t0 + (2 * q) * 16 + er;
#pragma unroll
                for (int s = 0; s < HCN; ++s)
                    xa[q][s] = t < n_tok ? hcx_ld4h(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec) : z4;
            }
        }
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
            const int ko = kk + 8 * (lane / 16);
            half8 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = *(const half8 *)&Bs[(tg + p) * 16 + lane % 16][ko];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half8 a = *(const half8 *)&As[s * EB + eg * 16 + lane % 16][ko];
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[p], acc[s][p]);
            }
        }
    }
    float *G = (float *)&As[0][0];  // [HCN][GR][GLD]
    const int gr = (wid / 4) * 16 + lane % 16, gc = eg * 16 + 8 * (lane / 16);
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        __syncthreads();  // p = 0: the last k step's As / Bs reads are done; p = 1: p = 0's gate reads are done
#pragma unroll
        for (int s = 0; s < HCN; ++s) {
            float *g = G + (s * GR + gr) * GLD + gc;
            *(float4 *)g = make_float4(acc[s][p][0], acc[s][p][1], acc[s][p][2], acc[s][p][3]);
            *(float4 *)(g + 4) = make_float4(acc[s][p][4], acc[s][p][5], acc[s][p][6], acc[s][p][7]);
        }
        __syncthreads();
        if (p == 0) {  // issue p = 1's xn before p = 0's epilogue math
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int t = t0 + (2 * q + 1) * 16 + er;
#pragma unroll
                for (int s = 0; s < HCN; ++s)
                    xb[q][s] = t < n_tok ? hcx_ld4h(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec) : z4;
            }
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = t0 + (2 * q + p) * 16 + er;
            if (t >= n_tok) continue;
            float4 gs[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) gs[s] = *(const float4 *)(G + (s * GR + q * 16 + er) * GLD + ec);
            float r4[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float xv[HCN], gv[HCN];
#pragma unroll
                for (int s = 0; s < HCN; ++s) {
                    const float4 xs = p == 0 ? xa[q][s] : xb[q][s];
                    xv[s] = c == 0 ? xs.x : c == 1 ? xs.y : c == 2 ? xs.z : xs.w;
                    gv[s] = c == 0 ? gs[s].x : c == 1 ? gs[s].y : c == 2 ? gs[s].z : gs[s].w;
                }
                r4[c] = hcr_gate_mean(xv, gv, hc, 1, 0);
            }
            *(float4 *)(out + (size_t)t * E + e0 + ec) = make_float4(r4[0], r4[1], r4[2], r4[3]);
        }
    }
}
