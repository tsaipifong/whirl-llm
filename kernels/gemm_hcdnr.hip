// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-r97hcdn (PLAN V1-169) the qwen4exp HC mixer's down(/inject) GEMM of a balance /
// fast prefill as a split-K twin of gemmh_f16 / gemmhq_q8_0. The tuned plan (dequant_f16 + gemmh_f16, 128 rows x 256 tokens) has
// only ceil(n / 256) x ceil(260 / 128) = 24 workgroups at n 2048 for 64 CUs (one workgroup per CU at its VGPR count): 20 % of the
// kernel's limit (scratch/qwen4_r97prof/table_r9700_2k_limits.tsv). Here blockIdx.z picks a K slice [z kslice, (z + 1) kslice) and
// the block writes its partial sums to P + z p_stride ([n][nrows] f32); hc_lo_ps (kernels/gemm_hcdn.hip) adds the S partials in
// the fixed order s = 0 .. S - 1 (deterministic; another sum order than the tuned GEMM's one WMMA chain over K: balance / fast only,
// never precise). The main loop is gemmh_impl's (kernels/shared/gemmh_impl.h, gfx1201 path: register prefetch, fragment-order
// LDS slabs, the same WMMA order within the slice), only the K range, the BM tile and the output differ.
// SPDX-License-Identifier: Apache-2.0. Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves);
// uses g8t_lds_barrier (gemm_fp8t.hip), dec_group_h / QT_Q8_0 (gemm family). Prior art: progress/v0252-qwen4-r97hcdn.PRIOR_ART.md.
//
// Arguments (all entries): W (T < 0: f16 rows of row_bytes; T >= 0: GGML rows dequantized in the fetch), X f16 [n_tok][ncols],
// P f32, ncols (= X row stride = full K), nrows, n_tok, kslice (% 32 == 0), p_stride (floats between partials).
// grid (ceil(n_tok / 256), ceil(nrows / BM), S), block 256.
template <int BM, int T>
__device__ __forceinline__ void hc_dnr_impl(const uint8_t *__restrict__ Wb, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                            float *__restrict__ P, int ncols, int nrows, int n_tok, int kslice, uint64_t p_stride) {
    constexpr int BN = 256, BK = 32, WAVES_M = 4, NTH = 256, TG = 4;
    constexpr int WAVES_N = NTH / 32 / WAVES_M;
    constexpr int TM = BM / 16 / WAVES_M, TN = BN / 16 / WAVES_N;
    constexpr int KSPS = BK / 16, GPR = BK / 8;
    constexpr int A_PER = BM * GPR / NTH, B_PER = BN * GPR / NTH;
    constexpr int ABUF = BM * BK;
    static_assert(TM >= 1 && A_PER >= 1, "hc_dnr_impl: BM 64 or 128");
    __shared__ __attribute__((aligned(16))) _Float16 S[ABUF + BN * BK];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int wm = wid % WAVES_M, wn = wid / WAVES_M;
    int bx, by;
    {
        const int gx = gridDim.x, gy = gridDim.y, bid = blockIdx.y * gx + blockIdx.x;
        const int per = TG * gy, g = bid / per, rem = bid % per;
        const int tg = min(TG, gx - g * TG);
        bx = g * TG + rem % tg;
        by = rem / tg;
    }
    const int m0 = by * BM, t0 = bx * BN;
    const int kz = blockIdx.z * kslice;
    float8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    half8 ra[A_PER], rb[B_PER];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int e = 0; e < A_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            const int r = i % BM, gg = i / BM;
            int gr = m0 + r;
            gr = gr < nrows ? gr : nrows - 1;  // clamped: never stored
            if constexpr (T < 0) ra[e] = *(const half8 *)(Wb + (size_t)gr * row_bytes + (size_t)(k0 + gg * 8) * 2);
            else ra[e] = dec_group_h<T>(Wb + (size_t)gr * row_bytes, k0 / 8 + gg);
        }
#pragma unroll
        for (int e = 0; e < B_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            const int t = i % BN, gg = i / BN;
            int gt = t0 + t;
            gt = gt < n_tok ? gt : n_tok - 1;  // clamped: never stored
            rb[e] = *(const half8 *)(X + (size_t)gt * ncols + k0 + gg * 8);
        }
    };
    auto store = [&]() {
        _Float16 *sb = S + ABUF;
#pragma unroll
        for (int e = 0; e < A_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            const int r = i % BM, gg = i / BM;
            *(half8 *)(S + (((r >> 4) * KSPS + (gg >> 1)) * 32 + (r & 15) + 16 * (gg & 1)) * 8) = ra[e];
        }
#pragma unroll
        for (int e = 0; e < B_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            const int t = i % BN, gg = i / BN;
            *(half8 *)(sb + (((t >> 4) * KSPS + (gg >> 1)) * 32 + (t & 15) + 16 * (gg & 1)) * 8) = rb[e];
        }
    };
    auto compute = [&]() {
        const _Float16 *sb = S + ABUF;
#pragma unroll
        for (int st = 0; st < KSPS; ++st) {
            half8 a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = *(const half8 *)(S + (((wm * TM + i) * KSPS + st) * 32 + lane) * 8);
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = *(const half8 *)(sb + (((wn * TN + j) * KSPS + st) * 32 + lane) * 8);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
    };
    const int nslabs = kslice / BK;
    fetch(kz);
    for (int s = 0; s < nslabs; ++s) {
        if (s > 0) g8t_lds_barrier();
        store();
        g8t_lds_barrier();
        if (s + 1 < nslabs) fetch(kz + (s + 1) * BK);
        compute();
    }
    float *Y = P + (size_t)blockIdx.z * p_stride;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = t0 + (wn * TN + j) * 16 + lane % 16;
        if (t >= n_tok) continue;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row0 = m0 + (wm * TM + i) * 16 + 8 * (lane / 16);
            float *dst = Y + (size_t)t * nrows + row0;
            if ((nrows & 3) == 0 && row0 + 8 <= nrows) {
                const float4 y0 = {acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]};
                const float4 y1 = {acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]};
                *(float4 *)dst = y0;
                *(float4 *)(dst + 4) = y1;
            } else {
#pragma unroll
                for (int v = 0; v < 8; ++v)
                    if (row0 + v < nrows) dst[v] = acc[i][j][v];
            }
        }
    }
}
// product entries (forward/hc.cpp WHIRL_HC_DNR): Q8_0 weights dequantized in the fetch (as gemmhq_q8_0), BM 128 / 64
extern "C" __global__ void __launch_bounds__(256) hc_dnr_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *P, int ncols,
                                                              int nrows, int n_tok, int kslice, uint64_t p_stride) {
    hc_dnr_impl<128, QT_Q8_0>(W, row_bytes, X, P, ncols, nrows, n_tok, kslice, p_stride);
}
extern "C" __global__ void __launch_bounds__(256) hc_dnr64_q8_0(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *P,
                                                                int ncols, int nrows, int n_tok, int kslice, uint64_t p_stride) {
    hc_dnr_impl<64, QT_Q8_0>(W, row_bytes, X, P, ncols, nrows, n_tok, kslice, p_stride);
}
// twin on f16 weights (after dequant_f16, as the tuned gemmh_f16 plan); v0252-qwen4-r97hcgap binds it (WHIRL_HC_DNR "<S>f"): in the
// forward state (x16 cold after the norm) dequant_f16 + hc_dnr_f16 S 2 + hc_lo_ps took 251 us vs 299 us for hc_dnr_q8_0 S 2
// (scratch/qwen4_r97hcgap/seqtab_cap2.tsv)
extern "C" __global__ void __launch_bounds__(256) hc_dnr_f16(const uint8_t *W, uint64_t row_bytes, const _Float16 *X, float *P, int ncols,
                                                             int nrows, int n_tok, int kslice, uint64_t p_stride) {
    hc_dnr_impl<128, -1>(W, row_bytes, X, P, ncols, nrows, n_tok, kslice, p_stride);
}
