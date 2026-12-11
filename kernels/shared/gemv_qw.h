// WHIRL device code, shared by both kernel sets (gfx1201 kernels/gemv_qw.hip, gfx1151 kernels/gfx1151/gemv_qw.hip):
// gemvqw<v>_q8_0, one-token Q8_0 int8 decode GEMV variants with more memory-level parallelism (v0252-qwen4-gemvq).
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: needs WARP, dp4, warp_sum, GvArgs / gv_sel / GV_PARAMS (gemv_q.hip of the set) and GQW_XS(b), the
// activation scale of 32-block b (gfx1201 xd[b], gfx1151 xdv(xd + b)), defined by the includer.
//
// Why (progress/v0252-qwen4-gemvq.PRIOR_ART.md): gemvq_impl<QT_Q8_0> keeps ONE 272-byte stage (8 Q8_0 blocks) in flight per
// wave and runs one wave per row, so few-row long-k matrices (Qwen4 hc down inject 260 x 8192) and every shape on the
// 8060S stay below the bandwidth roof. Host contract: ncols % 256 == 0, row_bytes % 16 == 0, W 16-byte aligned.
//   gqu<U>        one wave per row as gemvq_impl, U stages' loads issued before their terms: bitwise == gemvq_q8_0.
//   gqw<NW,R,S>   NW waves stage S stages of R rows into LDS with 16-byte loads (the next round in flight), wave w < R runs
//                 gemvq_impl's lane chain from LDS: bitwise == gemvq_q8_0. R < NW = several waves load one row.
//   gqk<NW>       llama.cpp mmvq style (RDNA3/4 nwarps 8, rows 1): NW waves split k of one row, LDS sum of the wave sums
//                 in wave order. Summation order differs from gemvq_q8_0 (balance / fast only).
// Term of every variant = QD<QT_Q8_0>::dot: d * xs * dp4(w1, x.y, dp4(w0, x.x, 0)), acc += term in increasing unit order.

typedef uint32_t gqw_u32a2 __attribute__((aligned(2)));
typedef uint16_t gqw_u16a2 __attribute__((aligned(2)));

struct GqwUnit {
    uint32_t dh, w0, w1;
};
__device__ __forceinline__ GqwUnit gqw_load(const uint8_t *blk, int qq) {  // blk: a 34-byte Q8_0 block (2-byte aligned)
    GqwUnit c;
    c.dh = *(const gqw_u16a2 *)blk;
    c.w0 = *(const gqw_u32a2 *)(blk + 2 + 8 * qq);
    c.w1 = *(const gqw_u32a2 *)(blk + 6 + 8 * qq);
    return c;
}
__device__ __forceinline__ float gqw_term(const GqwUnit &c, int2 xv, float xs) {
    const float d = __half2float(__ushort_as_half((uint16_t)c.dh));
    return d * xs * dp4((int)c.w1, xv.y, dp4((int)c.w0, xv.x, 0));
}

template <int U>
__device__ __forceinline__ void gqu_impl(const uint8_t *__restrict__ W, uint64_t row_bytes, const int8_t *__restrict__ xq,
                                         const float *__restrict__ xd, float *__restrict__ y, int ncols, int nrows, int accumulate,
                                         const int *__restrict__ skip, int bid) {
    if (skip != nullptr && *skip) return;
    const int lane = threadIdx.x % WARP;
    const int row = bid * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= nrows) return;
    const uint8_t *wr = W + (size_t)row * row_bytes;
    const int nit = ncols / 256;
    const int qq = lane & 3, bl = lane >> 2;
    float acc = 0.f;
    int i = 0;
    for (; i + U <= nit; i += U) {
        GqwUnit c[U];
        int2 xv[U];
        float xs[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const int b = (i + k) * 8 + bl;
            c[k] = gqw_load(wr + (size_t)b * 34, qq);
            xv[k] = *(const int2 *)(xq + b * 32 + 8 * qq);
            xs[k] = GQW_XS(b);
        }
#pragma unroll
        for (int k = 0; k < U; ++k) acc += gqw_term(c[k], xv[k], xs[k]);
    }
    for (; i < nit; ++i) {
        const int b = i * 8 + bl;
        acc += gqw_term(gqw_load(wr + (size_t)b * 34, qq), *(const int2 *)(xq + b * 32 + 8 * qq), GQW_XS(b));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = accumulate ? y[row] + acc : acc;
}

template <int NW, int R, int S>
__device__ __forceinline__ void gqw_impl(const uint8_t *__restrict__ W, uint64_t row_bytes, const int8_t *__restrict__ xq,
                                         const float *__restrict__ xd, float *__restrict__ y, int ncols, int nrows, int accumulate,
                                         const int *__restrict__ skip, int bid) {
    constexpr int SB = S * 272;  // bytes of one row's round (S stages of 8 blocks)
    constexpr int CR = S * 17;   // 16-byte chunks of it
    constexpr int C = R * CR;
    constexpr int NT = NW * WARP;
    constexpr int PER = (C + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) uint8_t Ws[R * SB];
    if (skip != nullptr && *skip) return;
    const int row0 = bid * R;
    if (row0 >= nrows) return;  // uniform over the block
    const int tid = threadIdx.x;
    const int nit = ncols / 256;
    const int nr = (nit + S - 1) / S;
    uint4 rw[PER];
    const uint8_t *src[PER];
    int loff[PER], cst[PER];
    bool act[PER];
#pragma unroll
    for (int e = 0; e < PER; ++e) {
        const int c = tid + e * NT;
        act[e] = (C % NT == 0) || c < C;
        const int cc = min(c, C - 1);
        const int rr = cc / CR, ch = cc % CR;
        src[e] = W + (size_t)min(row0 + rr, nrows - 1) * row_bytes + ch * 16;
        loff[e] = rr * SB + ch * 16;
        cst[e] = ch / 17;
        rw[e] = make_uint4(0, 0, 0, 0);
    }
    auto fetch = [&](int r) {
#pragma unroll
        for (int e = 0; e < PER; ++e)
            if (act[e] && r * S + cst[e] < nit) rw[e] = *(const uint4 *)(src[e] + (size_t)r * SB);
    };
    const int w = tid / WARP, lane = tid % WARP, qq = lane & 3, bl = lane >> 2;
    const int row = row0 + w;
    const bool comp = w < R && row < nrows;
    float acc = 0.f;
    fetch(0);
    for (int r = 0; r < nr; ++r) {
#pragma unroll
        for (int e = 0; e < PER; ++e)
            if (act[e] && r * S + cst[e] < nit) *(uint4 *)&Ws[loff[e]] = rw[e];
        __syncthreads();
        if (r + 1 < nr) fetch(r + 1);
        if (comp) {
#pragma unroll
            for (int i = 0; i < S; ++i) {
                const int it = r * S + i;
                if (it < nit) {
                    const int b = it * 8 + bl;
                    acc += gqw_term(gqw_load(Ws + w * SB + i * 272 + bl * 34, qq), *(const int2 *)(xq + b * 32 + 8 * qq), GQW_XS(b));
                }
            }
        }
        __syncthreads();
    }
    if (comp) {
        acc = warp_sum(acc);
        if (lane == 0) y[row] = accumulate ? y[row] + acc : acc;
    }
}

template <int NW, int U>
__device__ __forceinline__ void gqk_impl(const uint8_t *__restrict__ W, uint64_t row_bytes, const int8_t *__restrict__ xq,
                                         const float *__restrict__ xd, float *__restrict__ y, int ncols, int nrows, int accumulate,
                                         const int *__restrict__ skip, int bid) {
    constexpr int NT = NW * WARP;
    __shared__ float part[NW];
    if (skip != nullptr && *skip) return;
    const int row = bid;
    if (row >= nrows) return;
    const int tid = threadIdx.x, lane = tid % WARP, w = tid / WARP;
    const uint8_t *wr = W + (size_t)row * row_bytes;
    const int nu = ncols / 8;  // units of 8 weights
    float acc = 0.f;
    int u0 = 0;
    for (; u0 + U * NT <= nu; u0 += U * NT) {
        GqwUnit c[U];
        int2 xv[U];
        float xs[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const int u = u0 + k * NT + tid, b = u >> 2, qq = u & 3;
            c[k] = gqw_load(wr + (size_t)b * 34, qq);
            xv[k] = *(const int2 *)(xq + b * 32 + 8 * qq);
            xs[k] = GQW_XS(b);
        }
#pragma unroll
        for (int k = 0; k < U; ++k) acc += gqw_term(c[k], xv[k], xs[k]);
    }
    for (int u = u0 + tid; u < nu; u += NT) {
        const int b = u >> 2, qq = u & 3;
        acc += gqw_term(gqw_load(wr + (size_t)b * 34, qq), *(const int2 *)(xq + b * 32 + 8 * qq), GQW_XS(b));
    }
    acc = warp_sum(acc);
    if (lane == 0) part[w] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = part[0];
#pragma unroll
        for (int k = 1; k < NW; ++k) s += part[k];
        y[row] = accumulate ? y[row] + s : s;
    }
}

// Production variants (host table kernels::kGemvqwRows / kGemvqwThreads, ids 1..8; 0 = gemvq_q8_0):
//   1 gqu U4 (8 rows, 256)   2 gqu U8 (8 rows, 256)   3 gqw NW8 R8 S2 (8 rows, 256)   4 gqw NW8 R2 S8 (2 rows, 256)
//   5 gqw NW8 R1 S16 (1 row, 256)   6 gqw NW4 R1 S8 (1 row, 128)   7 gqk NW8 U2 (1 row, 256)   8 gqk NW4 U2 (1 row, 128)
#define GEMVQW_ENTRY(V, NTH, IMPL)                                                                                         \
    extern "C" __global__ void __launch_bounds__(NTH) gemvqw##V##_q8_0(GV_PARAMS) {                                         \
        const GvSel gs = gv_sel(g);                                                                                        \
        IMPL(gs.W, gs.rb, xq, xd, gs.y, ncols, gs.nrows, accumulate, skip, gs.b);                                          \
    }
GEMVQW_ENTRY(1, 256, gqu_impl<4>)
GEMVQW_ENTRY(2, 256, gqu_impl<8>)
#define GQW_C(a, b, c) gqw_impl<a, b, c>
GEMVQW_ENTRY(3, 256, (GQW_C(8, 8, 2)))
GEMVQW_ENTRY(4, 256, (GQW_C(8, 2, 8)))
GEMVQW_ENTRY(5, 256, (GQW_C(8, 1, 16)))
GEMVQW_ENTRY(6, 128, (GQW_C(4, 1, 8)))
#undef GQW_C
#define GQK_C(a, b) gqk_impl<a, b>
GEMVQW_ENTRY(7, 256, (GQK_C(8, 2)))
GEMVQW_ENTRY(8, 128, (GQK_C(4, 2)))
#undef GQK_C
#undef GEMVQW_ENTRY
