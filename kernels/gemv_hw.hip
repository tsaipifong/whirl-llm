// WHIRL device code (gfx1201 / RDNA 4): gemvhw, the multi-wave precise decode / verify matmul (v0252-qwen4-r97dec).
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST in the gfx1201 block of whirl_kernels.hip (after gemv_h.hip; no existing kernel
// moves). Uses dec_group_h<T>, t2_sbb<T>, half8 / float8, t2_u32x4, WARP (common.hip / gemm_prefill.hip /
// gemm_small.hip) and gemm_small_addr.h (gemms_stage_chunks / gemms_chunk_needed).
//
// Why (progress/v0252-qwen4-r97dec.PRIOR_ART.md): gemvh_<T> runs ONE wave per 16 weight rows, and that wave both
// loads its rows (one or two 256-k stages in flight) and runs the WMMA chain. A matrix with few rows and a long k
// (Qwen4 hc_*_down_inject: 260 rows x 8192 k = 17 waves on 64 CUs) is then latency bound: 40 us for 2.26 MB on the
// R9700 (56 GB/s). The k chain of a row cannot be split (precise = the same reduction order), so the parallelism
// added here is in the LOADS: a block of NW waves owns one 16-row tile; waves 1..NW-1 copy G 256-k stages per round
// into LDS (coalesced 16-byte chunks, the next round's loads in flight while wave 0 multiplies), wave 0 runs exactly
// gemvh_impl's chain: acc = wmma(dec_group_h<T>(row, 2 * kk + lane / 16), x16 half8, acc) over k in increasing
// 16-steps from zero, tokens past n_tok zero columns, then y (+)= acc. Same A fragment bytes (the stage copy keeps
// every row's global alignment mod 16, as gemvh_impl / gemms_impl), same B, same WMMA order: bitwise == gemvh_<T>
// == gemm_c0 for every n_tok (kt gemvhbench check B == A, kt gemvh family).
#include "gemm_small_addr.h"

template <int T, int TN, int G, int NW>
__device__ __forceinline__ void gemvhw_impl(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                            float *__restrict__ Y, int ncols, int nrows, int n_tok, int accumulate) {
    constexpr int SB = t2_sbb<T>();             // bytes of one 256-k stage of one row
    constexpr int CH = gemms_stage_chunks(SB);  // 16-byte chunks per row stage (covers the misaligned start)
    constexpr int SLOT = CH * 16;
    constexpr int RCH = G * 16 * CH;            // chunks per round (G stages x 16 rows)
    constexpr int LT = (NW - 1) * WARP;         // loader threads
    constexpr int PER = (RCH + LT - 1) / LT;
    __shared__ __attribute__((aligned(16))) uint8_t Ws[G * 16 * SLOT];
    const int m0 = blockIdx.x * 16;
    if (m0 >= nrows) return;
    const int nst = ncols / 256;
    const int nr = (nst + G - 1) / G;
    const bool loader = threadIdx.x >= WARP;
    if (loader) {
        const int lt = threadIdx.x - WARP;
        t2_u32x4 rw[PER];
        size_t rbase[PER];
        int sidx[PER], cidx[PER], loff[PER];
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            const int idx = min(lt + e * LT, RCH - 1);
            const int i = idx / (16 * CH), rem = idx % (16 * CH);
            sidx[e] = i;
            cidx[e] = rem % CH;
            rbase[e] = (size_t)min(m0 + rem / CH, nrows - 1) * row_bytes;
            loff[e] = (i * 16 + rem / CH) * SLOT + (rem % CH) * 16;
        }
        auto fetch = [&](int r) {
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                const int idx = lt + e * LT;
                const int s = r * G + sidx[e];
                if ((RCH % LT == 0 || idx < RCH) && s < nst) {
                    const size_t st = rbase[e] + (size_t)s * SB;
                    rw[e] = gemms_chunk_needed(st, cidx[e], SB) ? *(const t2_u32x4 *)(W + (st & ~(size_t)15) + cidx[e] * 16)
                                                                : (t2_u32x4){0, 0, 0, 0};
                }
            }
        };
        fetch(0);
        for (int r = 0; r < nr; ++r) {
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                const int idx = lt + e * LT;
                if ((RCH % LT == 0 || idx < RCH) && r * G + sidx[e] < nst) *(t2_u32x4 *)&Ws[loff[e]] = rw[e];
            }
            __syncthreads();
            if (r + 1 < nr) fetch(r + 1);
            __syncthreads();
        }
        return;
    }
    // wave 0: gemvh_impl's chain
    const int lane = threadIdx.x;
    const int g0 = lane / 16;
    const int rl = lane % 16;
    const int row = min(m0 + rl, nrows - 1);
    float8 acc[TN];
    const _Float16 *xr[TN];
    bool xv[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        acc[j] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
        const int t = j * 16 + lane % 16;
        xv[j] = t < n_tok;
        xr[j] = X + (size_t)min(t, n_tok - 1) * ncols + 8 * g0;
    }
    const size_t rowb = (size_t)row * row_bytes;
    for (int r = 0; r < nr; ++r) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int js = r * G + i;
            if (js < nst) {
                const uint8_t *wp = Ws + (i * 16 + rl) * SLOT + (int)((rowb + (size_t)js * SB) & 15);
#pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const half8 a = dec_group_h<T>(wp, 2 * kk + g0);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        half8 b = *(const half8 *)(xr[j] + js * 256 + kk * 16);
                        if (!xv[j]) b = (half8){0, 0, 0, 0, 0, 0, 0, 0};
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[j]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = j * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = m0 + 8 * g0 + v;
            if (r < nrows) {
                float *dst = Y + (size_t)t * nrows + r;
                *dst = accumulate ? *dst + acc[j][v] : acc[j][v];
            }
        }
    }
}

// production entries: gemvhw_<type> (n_tok <= 16) / gemvhw2_<type> (n_tok <= 32); block NW x 32, grid ceil(rows / 16)
#ifndef WHIRL_GVHW_G
#define WHIRL_GVHW_G 8
#endif
#ifndef WHIRL_GVHW_NW
#define WHIRL_GVHW_NW 8
#endif
#define GEMVHW_TYPE(SUF, T)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(WHIRL_GVHW_NW * 32) gemvhw_##SUF(const uint8_t *W, uint64_t row_bytes,           \
                                                                                   const _Float16 *X, float *Y, int ncols,       \
                                                                                   int nrows, int n_tok, int accumulate) {      \
        gemvhw_impl<T, 1, WHIRL_GVHW_G, WHIRL_GVHW_NW>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate);                      \
    }                                                                                                                             \
    extern "C" __global__ void __launch_bounds__(WHIRL_GVHW_NW * 32) gemvhw2_##SUF(const uint8_t *W, uint64_t row_bytes,          \
                                                                                    const _Float16 *X, float *Y, int ncols,      \
                                                                                    int nrows, int n_tok, int accumulate) {     \
        gemvhw_impl<T, 2, WHIRL_GVHW_G, WHIRL_GVHW_NW>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate);                      \
    }
GEMVHW_TYPE(q8_0, QT_Q8_0)

#if defined(WHIRL_GVHW_DEV)
// development exports gvhw_g<G>w<NW>_<type> (n_tok <= 16: TN = 1 only) for whirl-kernel-test --only gemvhbench
// (WHIRL_KT_GEMVH_HSACO / WHIRL_KT_GEMVH_VARS=gvhw_g<G>w<NW>:16:<NW * 32>)
#define GVHW_DEV(G, NW)                                                                                                           \
    extern "C" __global__ void __launch_bounds__(NW * 32) gvhw_g##G##w##NW##_q8_0(const uint8_t *W, uint64_t row_bytes,           \
                                                                                   const _Float16 *X, float *Y, int ncols,       \
                                                                                   int nrows, int n_tok, int accumulate) {      \
        gemvhw_impl<QT_Q8_0, 1, G, NW>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate);                                      \
    }
GVHW_DEV(4, 4)
GVHW_DEV(4, 8)
GVHW_DEV(8, 4)
GVHW_DEV(8, 8)
GVHW_DEV(12, 8)
GVHW_DEV(12, 16)
#endif
