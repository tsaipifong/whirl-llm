// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-hcmm (PLAN V1-175) the qwen4exp HC mixer's down(/inject) GEMM of a
// balance / fast prefill as one split-K pass over f32 xn, hc_down_sk_q8_0. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves). Family
// kernels.gemm (gemm helpers dec_group_h / ld_frag16 / WMMA16 / CROW of this set; no #include, no new include edge). Its partial
// sums are reduced by hc_lo_ps (kernels/gfx1151/gemm_hcdn.hip), exactly as hc_down_ps_q8_0's.
//
// Why (RGP of int0252 a57856b8, 8060S 2k balance prefill, scratch/qwen4_hcmm/table_8060s_2k.tsv): the default path is
// f32_to_f16 over xn [n][8192] (613 us per call at n 2048, 164 GB/s) + dequant_f16_q8_0 + the tuned gemm_c2_f16 (815 us):
// the 256 x 128 tile puts the 260 output rows in TWO row blocks (the second holds 4 rows: half the WMMA work is padding, and
// x is read twice) and the grid is only 32 workgroups for 40 CUs (8192 threads, 25 % occupancy) - about 11 TF/s useful
// against a 0.16 ms limit. hc_down_ps_q8_0 (c1, the same split-K idea) lost because it had no register prefetch (BK 32, load ->
// barrier -> compute with nothing in flight), not because of the idea.
// Here: one block owns ALL output rows (18 row tiles = 288 >= nrows, 10 % padding) x 64 tokens x one K slice, so xn is read
// once in total, as f32 straight from memory (no f32_to_f16 pass: (_Float16) is f32_to_f16's rounding), and the Q8_0 weights
// are decoded in the register prefetch of the next 64-k chunk while the WMMAs of this chunk run (gemm3_impl's main loop
// order: fetch k+1 into registers, multiply k from LDS). 8 waves: wave (wm, wn) = row tiles 9 wm .. 9 wm + 8 x token tile wn.
// Fetch (SOP step 5, 2026-12-09): rows >= nrows read row nrows - 1 instead of a branch that wrote zeros (only output rows
// >= nrows see them, and those are never stored, so the stored partials keep their bits); the 9 weight loads per chunk are one
// branch-free block. With the per-row branch every load waited (s_waitcnt vmcnt(0)) before the next one was issued: 9 serial
// memory round trips per 64-k chunk (scratch/qwen4_hcmm/hc_down_sk_q8_0.gfx1151.s).
// Bits: each partial is one WMMA chain over its K slice in k order; hc_lo_ps adds the S partials in s order: another sum
// order than the tuned GEMM's one chain over all K, so balance / fast only (the host keeps precise and every decode / verify
// step on the tuned GEMM: forward/hc.cpp hcDsk), reproducible run to run.
// grid (ceil(n / 64), S), block 256. Requires nrows <= 288, ncols % 64 == 0, kslice % 64 == 0 (the last slice may be short or
// empty: its partials are still written, zeros where it has no k). P[s] at P + s * p_stride, row-major [n][nrows].
extern "C" __global__ void __launch_bounds__(256)
    hc_down_sk_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const float *__restrict__ xn, float *__restrict__ P, int ncols,
                    int nrows, int n_tok, int kslice, uint64_t p_stride) {
    constexpr int NTH = 256, BM = 288, BN = 64, BK = 64, WAVES_M = 2, TM = BM / 16 / WAVES_M, LD = BK + 8, GPR = BK / 8;
    constexpr int A_PER = BM * GPR / NTH, B_PER = BN * (BK / 4) / NTH;
    static_assert(BM * GPR % NTH == 0 && BN * (BK / 4) % NTH == 0 && NTH / 32 / WAVES_M == BN / 16, "tile/threads");
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int wm = wid % WAVES_M, wn = wid / WAVES_M;
    const int t0 = blockIdx.x * BN, s = blockIdx.y;
    const int kb = s * kslice, ke = min(kb + kslice, ncols);
    float8 acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    // fix2 (SOP step 5, 12-09 02:4x): the fetch keeps the raw Q8_0 bytes (f16 d + 8 x int8) in registers and the decode runs
    // at the LDS store (llama.cpp mmq / gemm_fq8.hip's order). With the decode in the fetch the compiler put the vmcnt waits
    // + decode right after the loads and BEFORE this chunk's WMMAs (hc_down_sk_q8_0.fix1.gfx1151.s lines 734-878), so the
    // load latency was exposed once per 64-k chunk. Same expression as dec_group_h<QT_Q8_0> ((_Float16)(d * q)): same bits.
    uint2 rq[A_PER];
    uint16_t rd[A_PER];
    float4 rb[B_PER];
#define HDSK_FETCH(k0_)                                                                              \
    do {                                                                                             \
        _Pragma("unroll") for (int e = 0; e < A_PER; ++e) {                                          \
            const int i = threadIdx.x + e * NTH;                                                     \
            const int r = i / GPR, g = (k0_) / 8 + i % GPR;                                          \
            const uint8_t *blk = W + (size_t)min(r, nrows - 1) * row_bytes + (size_t)(g >> 2) * 34;  \
            __builtin_memcpy(&rd[e], __builtin_assume_aligned(blk, 2), 2);                           \
            __builtin_memcpy(&rq[e], __builtin_assume_aligned(blk + 2 + (g & 3) * 8, 2), 8);         \
        }                                                                                            \
        _Pragma("unroll") for (int e = 0; e < B_PER; ++e) {                                          \
            const int i = threadIdx.x + e * NTH;                                                     \
            const int t = i / (BK / 4), c = i % (BK / 4);                                            \
            rb[e] = t0 + t < n_tok ? *(const float4 *)(xn + (size_t)(t0 + t) * ncols + (k0_) + c * 4) \
                                   : make_float4(0.f, 0.f, 0.f, 0.f);                                \
        }                                                                                            \
    } while (0)
    if (kb < ke) HDSK_FETCH(kb);
    for (int k0 = kb; k0 < ke; k0 += BK) {
        __syncthreads();
#pragma unroll
        for (int e = 0; e < A_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            const float d = (float)__builtin_bit_cast(_Float16, rd[e]);  // = h2f of dec_group_h<QT_Q8_0>
            half8 h;
#pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = (_Float16)(d * (float)(int8_t)((j < 4 ? rq[e].x : rq[e].y) >> (8 * (j & 3))));
            *(half8 *)&As[i / GPR][(i % GPR) * 8] = h;
        }
#pragma unroll
        for (int e = 0; e < B_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            _Float16 *d = &Bs[i / (BK / 4)][(i % (BK / 4)) * 4];
            d[0] = (_Float16)rb[e].x;
            d[1] = (_Float16)rb[e].y;
            d[2] = (_Float16)rb[e].z;
            d[3] = (_Float16)rb[e].w;
        }
        __syncthreads();
        if (k0 + BK < ke) HDSK_FETCH(k0 + BK);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const half16 b = ld_frag16(&Bs[wn * 16 + lane % 16][kk]);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const half16 a = ld_frag16(&As[(wm * TM + i) * 16 + lane % 16][kk]);
                acc[i] = WMMA16(a, b, acc[i]);
            }
        }
    }
#undef HDSK_FETCH
    const int t = t0 + wn * 16 + lane % 16;
    if (t >= n_tok) return;
    float *dst = P + (size_t)s * p_stride + (size_t)t * nrows;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = (wm * TM + i) * 16 + CROW(lane, v);
            if (row < nrows) dst[row] = acc[i][v];
        }
    }
}
