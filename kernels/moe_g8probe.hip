// WHIRL device code (gfx1201 / RDNA 4), MEASUREMENT ONLY (v0252-qwen4-r97moe): timing-only probe twins of the balance /
// fast MoE expert GEMM gemm8r_moeh (gemm8_moe_impl<128, 64, 128, 2, OH, RBF, SKIP> with kernels/shared/gemm8_mainloop.h).
// Compiled only with -DWHIRL_G8_PROBES into a scratch code object (WHIRL_CODE_OBJECT); the product object never has them.
// Same arguments and grid as gemm8r_moeh; outputs are garbage for PRB != 0 (the host points Y1 / Y2 at a scratch buffer).
// PRB bits: 1 no weight decode (e2m1 nibbles written to LDS as they are), 2 no WMMA (and so no LDS fragment reads),
// 32 no __syncthreads, 64 activations of tile 0 for every block (L2-hot), 128 weights of expert 0 for every block (L2-hot).
// PRB 0 is the product body token for token (a sanity arm: it must time as gemm8r_moeh).
template <int PRB, bool OH>
__device__ void gemm8p_impl(const uint8_t *__restrict__ W1, const uint8_t *__restrict__ W2, uint64_t row_bytes,
                            const uint8_t *__restrict__ ref1, const uint8_t *__restrict__ ref2, int rows_e,
                            const uint8_t *__restrict__ X8a, const float *__restrict__ sxa, float *__restrict__ Y1,
                            float *__restrict__ Y2, int ncols, const int4 *__restrict__ tiles, const int *__restrict__ n_tiles) {
    constexpr int BM = 128, BN = 64, BK = 128, WAVES_M = 2, NTH = 256;
    const int nby = (rows_e + BM - 1) / BM;
    const int nbt = W2 != nullptr ? 2 * nby : nby;
    const int tix = (int)blockIdx.x / nbt;
    int by = (int)blockIdx.x - tix * nbt;
    if (tix >= *n_tiles) return;
    const int4 tl = tiles[tix];
    const bool second = by >= nby;
    if (second) by -= nby;
    const int ex = (PRB & 128) ? 0 : tl.x;
    const int xr = (PRB & 64) ? tiles[0].y : tl.y;
    const uint8_t *__restrict__ W = (second ? W2 : W1) + (size_t)ex * rows_e * row_bytes;
    const uint8_t *__restrict__ wref = (second ? ref2 : ref1) + (size_t)ex * rows_e;
    const uint8_t *__restrict__ X8 = X8a + (size_t)xr * ncols;
    const float *__restrict__ sx = sxa + tl.y;
    const int nrows = rows_e, n_tok = tl.z;

    constexpr int WAVES_N = NTH / 32 / WAVES_M;
    constexpr int TM = BM / 16 / WAVES_M, TN = BN / 16 / WAVES_N;
    constexpr int LD = BK + 16;
    constexpr int UPR = BK / 32;
    constexpr int A_UNITS = BM * UPR;
    constexpr int A_PER = (A_UNITS + NTH - 1) / NTH;
    constexpr int CPR = BK / 16;
    constexpr int B_PER = BN * CPR / NTH;
    __shared__ __attribute__((aligned(16))) uint8_t As[BM * LD];
    __shared__ __attribute__((aligned(16))) uint8_t Bs[BN * LD];
    __shared__ uint32_t tab[16][2];
    if (threadIdx.x < 32) tab[threadIdx.x >> 1][threadIdx.x & 1] = k_fp8tab[threadIdx.x >> 1][threadIdx.x & 1];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int wm = wid % WAVES_M, wn = wid / WAVES_M;
    const int m0 = by * BM;
    float8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    uint4 rq[A_PER];
    uint32_t re[A_PER];
    int rref[A_PER];
    uint4 rb[B_PER];
#pragma unroll
    for (int e = 0; e < A_PER; ++e) {
        const int r = (threadIdx.x + e * NTH) / UPR;
        rref[e] = (r < BM && m0 + r < nrows) ? wref[m0 + r] : 0;
    }
#define G8P_FETCH(k0_)                                                                                     \
    do {                                                                                                   \
        _Pragma("unroll") for (int e = 0; e < A_PER; ++e) {                                                \
            const int i = threadIdx.x + e * NTH;                                                           \
            const int r = i / UPR, u = i % UPR;                                                            \
            const int k = (k0_) + u * 32;                                                                  \
            if (i < A_UNITS && m0 + r < nrows) {                                                           \
                const uint8_t *sb = W + (size_t)(m0 + r) * row_bytes + (size_t)(k >> 8) * 136;             \
                rq[e] = *(const uint4 *)(sb + 8 + ((k & 255) >> 5) * 16);                                  \
                re[e] = sb[(k & 255) >> 5];                                                                \
            } else {                                                                                       \
                rq[e] = make_uint4(0, 0, 0, 0);                                                            \
                re[e] = 0;                                                                                 \
            }                                                                                              \
        }                                                                                                  \
        _Pragma("unroll") for (int e = 0; e < B_PER; ++e) {                                                \
            const int i = threadIdx.x + e * NTH;                                                           \
            const int t = i / CPR, c = i % CPR;                                                            \
            rb[e] = t < n_tok ? *(const uint4 *)(X8 + (size_t)t * ncols + (k0_) + c * 16) : make_uint4(0, 0, 0, 0); \
        }                                                                                                  \
    } while (0)
    G8P_FETCH(0);
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if (!(PRB & 32)) __syncthreads();
#pragma unroll
        for (int e = 0; e < A_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            if (i >= A_UNITS) break;
            const int r = i / UPR, u = i % UPR;
            uint4 lo, hi;
            if (PRB & 1) {
                lo.x = (rq[e].x & 0x0F0F0F0Fu) ^ re[e] ^ (uint32_t)rref[e];
                lo.y = rq[e].y & 0x0F0F0F0Fu;
                lo.z = rq[e].z & 0x0F0F0F0Fu;
                lo.w = rq[e].w & 0x0F0F0F0Fu;
                hi.x = (rq[e].x >> 4) & 0x0F0F0F0Fu;
                hi.y = (rq[e].y >> 4) & 0x0F0F0F0Fu;
                hi.z = (rq[e].z >> 4) & 0x0F0F0F0Fu;
                hi.w = (rq[e].w >> 4) & 0x0F0F0F0Fu;
            } else {
                int d = rref[e] - (int)re[e];
                d = d < 0 ? 0 : (d > 15 ? 15 : d);
                const uint32_t ta = tab[d][0], tb = tab[d][1];
                lo.x = mx_fp8x4(rq[e].x & 0x0F0F0F0Fu, ta, tb);
                lo.y = mx_fp8x4(rq[e].y & 0x0F0F0F0Fu, ta, tb);
                lo.z = mx_fp8x4(rq[e].z & 0x0F0F0F0Fu, ta, tb);
                lo.w = mx_fp8x4(rq[e].w & 0x0F0F0F0Fu, ta, tb);
                hi.x = mx_fp8x4((rq[e].x >> 4) & 0x0F0F0F0Fu, ta, tb);
                hi.y = mx_fp8x4((rq[e].y >> 4) & 0x0F0F0F0Fu, ta, tb);
                hi.z = mx_fp8x4((rq[e].z >> 4) & 0x0F0F0F0Fu, ta, tb);
                hi.w = mx_fp8x4((rq[e].w >> 4) & 0x0F0F0F0Fu, ta, tb);
            }
            *(uint4 *)&As[r * LD + u * 32] = lo;
            *(uint4 *)&As[r * LD + u * 32 + 16] = hi;
        }
#pragma unroll
        for (int e = 0; e < B_PER; ++e) {
            const int i = threadIdx.x + e * NTH;
            *(uint4 *)&Bs[(i / CPR) * LD + (i % CPR) * 16] = rb[e];
        }
        if (!(PRB & 32)) __syncthreads();
        if (k0 + BK < ncols) G8P_FETCH(k0 + BK);
        if (!(PRB & 2)) {
#pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                fp8x8 a[TM], b[TN];
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    a[i] = *(const fp8x8 *)&As[((wm * TM + i) * 16 + lane % 16) * LD + kk + 8 * (lane / 16)];
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    b[j] = *(const fp8x8 *)&Bs[((wn * TN + j) * 16 + lane % 16) * LD + kk + 8 * (lane / 16)];
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j)
                        if ((wn * TN + j) * 16 < n_tok) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a[i], b[j], acc[i][j]);
            }
        }
    }
#undef G8P_FETCH
    if (PRB & 2) {
        // keep the staged LDS bytes and the fetched registers live: one LDS read per lane folded into acc
        const uint32_t v = *(const uint32_t *)&As[(threadIdx.x % BM) * LD] ^ *(const uint32_t *)&Bs[(threadIdx.x % BN) * LD];
        acc[0][0][0] += (float)(v & 1u);
    }
    // epilogue as gemm8_moe_impl with OH (f16 out)
    float *__restrict__ Yb = second ? Y2 : Y1;
    const bool vec = (nrows & 7) == 0;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = (wn * TN + j) * 16 + lane % 16;
        if (t >= n_tok) continue;
        const float st = sx[t];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row0 = m0 + (wm * TM + i) * 16 + 8 * (lane / 16);
            float y[8];
#pragma unroll
            for (int v = 0; v < 8; ++v) y[v] = row0 + v < nrows ? acc[i][j][v] * ldexpf(st, (int)wref[row0 + v] - 127) : 0.f;
            if (OH) {
                _Float16 *dh = (_Float16 *)Yb + ((size_t)tl.y + t) * nrows + row0;
                if (vec && row0 + 8 <= nrows) {
                    half8 hv;
#pragma unroll
                    for (int v = 0; v < 8; ++v) hv[v] = (_Float16)y[v];
                    *(half8 *)dh = hv;
                } else {
#pragma unroll
                    for (int v = 0; v < 8; ++v)
                        if (row0 + v < nrows) dh[v] = (_Float16)y[v];
                }
            } else {
                float *df = Yb + ((size_t)tl.y + t) * nrows + row0;
                if (vec && row0 + 8 <= nrows) {
                    *(float4 *)df = make_float4(y[0], y[1], y[2], y[3]);
                    *(float4 *)(df + 4) = make_float4(y[4], y[5], y[6], y[7]);
                } else {
#pragma unroll
                    for (int v = 0; v < 8; ++v)
                        if (row0 + v < nrows) df[v] = y[v];
                }
            }
        }
    }
}

// g8prb_<P>: f16 output (gemm8r_moeh twin); g8prbf_<P>: f32 output (gemm8r_moe twin, the balance down projection)
#define G8P_ENTRY(P, NAME, OH)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256)                                                              \
        NAME##P(const uint8_t *W1, const uint8_t *W2, uint64_t row_bytes, const uint8_t *ref1, const uint8_t *ref2,  \
                int rows_e, const uint8_t *X8, const float *sx, float *Y1, float *Y2, int ncols, const int4 *tiles,    \
                const int *n_tiles) {                                                                              \
        gemm8p_impl<P, OH>(W1, W2, row_bytes, ref1, ref2, rows_e, X8, sx, Y1, Y2, ncols, tiles, n_tiles);          \
    }
G8P_ENTRY(0, g8prb_, true)
G8P_ENTRY(1, g8prb_, true)
G8P_ENTRY(2, g8prb_, true)
G8P_ENTRY(3, g8prb_, true)
G8P_ENTRY(35, g8prb_, true)
G8P_ENTRY(192, g8prb_, true)
G8P_ENTRY(195, g8prb_, true)
G8P_ENTRY(0, g8prbf_, false)
G8P_ENTRY(1, g8prbf_, false)
G8P_ENTRY(2, g8prbf_, false)
G8P_ENTRY(3, g8prbf_, false)
G8P_ENTRY(35, g8prbf_, false)
G8P_ENTRY(192, g8prbf_, false)
G8P_ENTRY(195, g8prbf_, false)
#undef G8P_ENTRY
