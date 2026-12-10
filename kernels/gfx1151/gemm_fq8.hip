// gfx1151 (Radeon 8060S) fused-dequant Q8_0 prefill GEMM gemmfq8_<v>_q8_0 (v0252-qwen4-gdnpf, PLAN V1-175): the
// gemmfq_<v>_mxfp4 main loop (kernels/gfx1151/gemm_fq.hip) on Q8_0 weights, for the Qwen4-35B-A3B DeltaNet projections
// (attn_qkv_gate 2048 -> 12288 and ssm_out 4096 -> 2048 are Q8_0 in the C5 file; Ornith's are MXFP4 and run gemmfq).
// SPDX-License-Identifier: Apache-2.0
//
// A fragment of the gfx1151 translation unit (kernels/gfx1151/whirl_kernels_gfx1151.hip includes it LAST, so no
// existing kernel moves): it uses the set's helpers (half8 / half16, ld_frag16, WMMA16, CROW, WARP). Family
// kernels.gemm.
//
// Bitwise == dequant_f16_q8_0 + gemm_c<i>_f16 and every Q8_0 gemm_c<i> / gemms<i> (the tuned choices): the LDS tile holds
// the same f16 weights - (_Float16)(d * (float)q), dec_group_h<QT_Q8_0>'s expression - and the WMMAs run in the same k
// order with the same operands (a = weights, b = tokens). Like gemmfq, the registers carry the RAW Q8_0 block of the
// next K chunk (the f16 scale + 32 int8 values) across the WMMA loop and decode it at the top of the next iteration
// (one lane per 32-value block: no two lanes load the same bytes); rows / tokens past the end are clamped, not branched.
// Geometry: c2 = 256 x 128 WAVES_M 4 (2 blocks per lane per K chunk), t2 = 128 x 256 WAVES_M 2 (1 block per lane),
// 4 x 4 WMMA tiles per wave, 256 threads, BK 64. Requires ncols % 64 == 0 (whole K chunks of two Q8_0 blocks).
// Selection (ops::chooseGemmF16, GemmFlags::fq8): only inside the DeltaNet projections and only with WHIRL_GDN_FQ8 set;
// the same bits in every mode, so the gate is the bitwise kernel test (tests/kernels test_gemm.cpp).

#include "fq_raster.h"  // v0252-qwen4-gdnproj: fq_group_tile (the g8 twins below; #pragma once, gemm_fq.hip has it too)

// v0252-qwen4-8sfq8 (PLAN V1-169) knobs, all 0 = the shipped kernels (their code unchanged):
//   SP  1 = s_setprio 1 around the WMMA loop, 2 = around the decode + LDS store (barrier) phase (hipfire gfx1100 gate/up)
//   OFF 1 = 32-bit per-lane byte offsets on a uniform base advanced by k0 (SGPR saddr loads) instead of 64-bit pointers
//   FP  fetch of the next K chunk: 0 = after the 2nd barrier, 1 = after the WMMA loop, 2 = at kk 32
//   ADB 1 = a-fragment double buffer in source order (load a[i + 1] before the WMMAs of row i)
// None of them changes a WMMA operand or the k order of any output: bitwise == the shipped twins.
template <int BM, int BN, int WAVES_M, int GRP = 0, int SP = 0, int OFF = 0, int FP = 0, int ADB = 0>
__device__ void gemmfq8_impl(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                             float *__restrict__ Y, int ncols, int nrows, int n_tok, int accumulate) {
    constexpr int NTH = 256, BK = 64;
    constexpr int WAVES_N = NTH / 32 / WAVES_M;
    constexpr int TM = BM / 16 / WAVES_M, TN = BN / 16 / WAVES_N;
    constexpr int LD = BK + 8;
    constexpr int GPR = BK / 8;
    constexpr int A_SB = BM * (BK / 32) / NTH;  // Q8_0 blocks per lane per K chunk
    constexpr int B_PER = BN * GPR / NTH;
    static_assert(A_SB >= 1 && BM * (BK / 32) % NTH == 0 && BN * GPR % NTH == 0, "tile/threads");
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];

    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int wm = wid % WAVES_M, wn = wid / WAVES_M;
    int m0, t0;
    if constexpr (GRP == 0) {
        m0 = blockIdx.y * BM;
        t0 = blockIdx.x * BN;
    } else {  // v0252-qwen4-gdnproj: block -> (row tile, token tile) in groups of GRP row tiles (fq_raster.h, gemmfq's g8)
        unsigned rt, tt;
        fq_group_tile(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, GRP, &rt, &tt);
        m0 = static_cast<int>(rt) * BM;
        t0 = static_cast<int>(tt) * BN;
    }

    float8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (float8){0, 0, 0, 0, 0, 0, 0, 0};

    // lane slot s = threadIdx.x + e * NTH: row s / 2, block s % 2 of the chunk (adjacent lanes: one row's 68 bytes)
    const uint8_t *arow[A_SB];
    uint32_t aoff[A_SB];  // OFF: byte offset from W (a GDN projection matrix is far below 4 GiB)
#pragma unroll
    for (int e = 0; e < A_SB; ++e) {
        const int s = threadIdx.x + e * NTH;
        const size_t o = (size_t)min(m0 + s / 2, nrows - 1) * row_bytes + (size_t)(s & 1) * 34;
        arow[e] = W + o;
        aoff[e] = (uint32_t)o;
    }
    const _Float16 *brow[B_PER];
    uint32_t boff[B_PER];  // OFF: byte offset from X
#pragma unroll
    for (int e = 0; e < B_PER; ++e) {
        const int i = threadIdx.x + e * NTH;
        const size_t o = (size_t)min(t0 + i / GPR, n_tok - 1) * ncols + (i % GPR) * 8;
        brow[e] = X + o;
        boff[e] = (uint32_t)(o * 2);
    }
    uint32_t qw[A_SB][8];
    uint16_t qd[A_SB];
    half8 rb[B_PER];
    // a Q8_0 block is 34 bytes (f16 d, 32 x int8), so its start is 2-byte aligned only: 2-aligned loads (ld32a2's form)
#define GEMMFQ8_FETCH(k0_)                                                                          \
    do {                                                                                            \
        _Pragma("unroll") for (int e = 0; e < A_SB; ++e) {                                          \
            const uint8_t *blk = arow[e] + (size_t)((k0_) >> 5) * 34;                               \
            __builtin_memcpy(&qd[e], __builtin_assume_aligned(blk, 2), 2);                          \
            __builtin_memcpy(qw[e], __builtin_assume_aligned(blk + 2, 2), 32);                      \
        }                                                                                           \
        _Pragma("unroll") for (int e = 0; e < B_PER; ++e) rb[e] = *(const half8 *)(brow[e] + (k0_)); \
    } while (0)
    // OFF: the k0 term is uniform (SGPR base), the per-lane part a constant 32-bit offset
    auto fetch_off = [&](int k0_) {
        const uint8_t *wk = W + (size_t)(k0_ >> 5) * 34;
        const uint8_t *xk = (const uint8_t *)(X + k0_);
#pragma unroll
        for (int e = 0; e < A_SB; ++e) {
            const uint8_t *blk = wk + aoff[e];
            __builtin_memcpy(&qd[e], __builtin_assume_aligned(blk, 2), 2);
            __builtin_memcpy(qw[e], __builtin_assume_aligned(blk + 2, 2), 32);
        }
#pragma unroll
        for (int e = 0; e < B_PER; ++e) rb[e] = *(const half8 *)(xk + boff[e]);
    };
    auto next = [&](int k0_) {
        if constexpr (OFF) fetch_off(k0_);
        else GEMMFQ8_FETCH(k0_);
    };

    next(0);
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if constexpr (SP == 2) __builtin_amdgcn_s_setprio(1);
        half8 ra[A_SB][4];
#pragma unroll
        for (int e = 0; e < A_SB; ++e) {
            const float d = (float)__builtin_bit_cast(_Float16, qd[e]);  // = h2f(b) of dec_group_h<QT_Q8_0>
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    ra[e][j][i] = (_Float16)(d * (float)(int8_t)(qw[e][2 * j + (i >> 2)] >> (8 * (i & 3))));
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < A_SB; ++e) {
            const int s = threadIdx.x + e * NTH;
#pragma unroll
            for (int j = 0; j < 4; ++j) *(half8 *)&As[s / 2][(s & 1) * 32 + j * 8] = ra[e][j];
        }
#pragma unroll
        for (int e = 0; e < B_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            *(half8 *)&Bs[i / GPR][(i % GPR) * 8] = rb[e];
        }
        __syncthreads();
        if constexpr (SP == 2) __builtin_amdgcn_s_setprio(0);
        if constexpr (FP == 0) {
            if (k0 + BK < ncols) next(k0 + BK);
        }
        if constexpr (SP == 1) __builtin_amdgcn_s_setprio(1);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (FP == 2) {
                if (kk == 32 && k0 + BK < ncols) next(k0 + BK);
            }
            if constexpr (ADB) {
                half16 b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    b[j] = ld_frag16(&Bs[(wn * TN + j) * 16 + lane % 16][kk]);
                half16 a0 = ld_frag16(&As[(wm * TM) * 16 + lane % 16][kk]), a1 = a0;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (i + 1 < TM) a1 = ld_frag16(&As[(wm * TM + i + 1) * 16 + lane % 16][kk]);
#pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] = WMMA16(a0, b[j], acc[i][j]);
                    a0 = a1;
                }
                continue;
            }
            half16 a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                a[i] = ld_frag16(&As[(wm * TM + i) * 16 + lane % 16][kk]);
#pragma unroll
            for (int j = 0; j < TN; ++j)
                b[j] = ld_frag16(&Bs[(wn * TN + j) * 16 + lane % 16][kk]);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = WMMA16(a[i], b[j], acc[i][j]);
        }
        if constexpr (SP == 1) __builtin_amdgcn_s_setprio(0);
        if constexpr (FP == 1) {
            if (k0 + BK < ncols) next(k0 + BK);
        }
    }
#undef GEMMFQ8_FETCH
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int t = t0 + (wn * TN + j) * 16 + lane % 16;
            if (t >= n_tok) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = m0 + (wm * TM + i) * 16 + CROW(lane, v);
                if (row < nrows) {
                    float *dst = Y + (size_t)t * nrows + row;
                    *dst = accumulate ? *dst + acc[i][j][v] : acc[i][j][v];
                }
            }
        }
    }
}

// Entry points (host: MatmulKernels::gemmfq8, the kernels::kGemmFqCfgs geometry / kGemmFqNames; selector
// ops::chooseGemmF16 with GemmFlags::fq8). Same ABI as gemm_c* / gemmfq_*.
//   gemmfq8_c2_q8_0   256 x 128 WAVES_M 4   (slot 1)
//   gemmfq8_t2_q8_0   128 x 256 WAVES_M 2   (slot 2)
extern "C" __global__ void __launch_bounds__(256) gemmfq8_c2_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *Y, int ncols, int nrows, int n_tok, int accumulate) { gemmfq8_impl<256, 128, 4>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate); }
extern "C" __global__ void __launch_bounds__(256) gemmfq8_t2_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *Y, int ncols, int nrows, int n_tok, int accumulate) { gemmfq8_impl<128, 256, 2>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate); }

// v0252-qwen4-gdnproj (PLAN V1-169): the grouped-raster twins gemmfq8_<v>g8_q8_0 (kernels::kGemmFqGrpG row tiles per
// group; MatmulKernels::gemmfq8_grp, GemmFlags::fq8_grp). Same tile, ABI, grid and WMMA chain per output as their slot:
// bitwise equal. The plain token-fastest order re-reads the whole activation matrix every ~40 / (n / BN) row tiles,
// so its cost per row grows with n (8060S probe: qkv t2 381 -> 444 us per 256 tokens from 2027 to 4096 rows; c2g8
// 320 -> 319). Appended LAST: no existing kernel moves.
extern "C" __global__ void __launch_bounds__(256) gemmfq8_c2g8_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *Y, int ncols, int nrows, int n_tok, int accumulate) { gemmfq8_impl<256, 128, 4, 8>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate); }
extern "C" __global__ void __launch_bounds__(256) gemmfq8_t2g8_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *Y, int ncols, int nrows, int n_tok, int accumulate) { gemmfq8_impl<128, 256, 2, 8>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate); }

// v0252-qwen4-8sfq8 (PLAN V1-169): gemmfq8_c2g8x_q8_0 = gemmfq8_c2g8_q8_0 with the probe winner 'sp2' (SP 2, OFF 0,
// FP 0, ADB 0; scratch/qwen4_8sfq8/probe/pick_*.txt). Same tile, ABI, grid and WMMA chain: bitwise equal.
// MatmulKernels::gemmfq8_x, GemmFlags::fq8_x (WHIRL_GDN_FQ8=c2g8x). Appended LAST: no existing kernel moves.
extern "C" __global__ void __launch_bounds__(256) gemmfq8_c2g8x_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *Y, int ncols, int nrows, int n_tok, int accumulate) { gemmfq8_impl<256, 128, 4, 8, 2, 0, 0, 0>(W, row_bytes, X, Y, ncols, nrows, n_tok, accumulate); }
