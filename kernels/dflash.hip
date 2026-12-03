// DFlash2 block-diffusion drafter: the kernels it needs beyond the trunk's
// (the math follows llama.cpp's src/models/dflash.cpp and z-lab/dflash, both
// MIT; written from the formulas, no code copied):
//   dflash_conv    grouped dynamic causal convolution inside one draft block
//   dflash_topk    deterministic top-k per logits row (ties: smaller index)
//   dflash_lattice selector scores for each predecessor x candidate pair
//   dflash_walk    greedy walk over the lattice (p-min / n-min) -> draft tokens
// Correctness first: none of these is on a bandwidth-critical path (8-row
// draft blocks; the vocabulary pass of dflash_topk is the only large read).

// Dynamic convolution of one side (0: on the norm output before the projection,
// 1: on the attention / FFN output before the residual add), x / y [T][C]:
//   y[t, c] = sum_{tap < min(K, T), tap <= t} (base[side][tap][c] + dyn[t][g(c) + G (tap + K side)]) x[t - tap, c]
// with g(c) = c / group and G = C / group (the projection's output layout); the
// window never reaches before the block start. grid (ceil(C / 256), T), block 256.
extern "C" __global__ void __launch_bounds__(256)
    dflash_conv(const float *x, const float *dyn, const float *base, float *y, int T, int C, int K, int group, int side,
                int dyn_stride) {
#pragma clang fp contract(off)
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (c >= C || t >= T) return;
    const int G = C / group;
    float acc = 0.f;
    for (int tap = 0; tap < K && tap <= t; ++tap) {
        const float w = base[(size_t)(side * K + tap) * C + c] + dyn[(size_t)t * dyn_stride + c / group + G * (tap + K * side)];
        acc += w * x[(size_t)(t - tap) * C + c];
    }
    y[(size_t)t * C + c] = acc;
}

// Ordering of (value, index) keys: larger value first, then smaller index; NaN
// counts as -inf so it never wins over a number.
__device__ __forceinline__ bool dflash_better(float va, int ia, float vb, int ib) {
    if (va != va) va = -INFINITY;
    if (vb != vb) vb = -INFINITY;
    return va > vb || (va == vb && ia < ib);
}

// Top-k (k <= 64) of each logits row, in key order (deterministic, unlike a
// radix select): round r takes the best key below round r-1's. One block of
// 1024 per row; ids / vals [row][k]. grid (rows), block 1024.
extern "C" __global__ void __launch_bounds__(1024)
    dflash_topk(const float *x, int n, int ld, int k, int *ids, float *vals) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float *row = x + (size_t)blockIdx.x * ld;
    float pv = INFINITY;  // previous key: (+inf, -1) is above every key
    int pi = -1;
    for (int r = 0; r < k; ++r) {
        float best = -INFINITY;
        int idx = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = row[i];
            if (dflash_better(pv, pi, v, i) && dflash_better(v, i, best, idx)) {
                best = v;
                idx = i;
            }
        }
        bv[threadIdx.x] = best;
        bi[threadIdx.x] = idx;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s && dflash_better(bv[threadIdx.x + s], bi[threadIdx.x + s], bv[threadIdx.x], bi[threadIdx.x])) {
                bv[threadIdx.x] = bv[threadIdx.x + s];
                bi[threadIdx.x] = bi[threadIdx.x + s];
            }
            __syncthreads();
        }
        pv = bv[0];
        pi = bi[0];
        if (threadIdx.x == 0) {
            ids[blockIdx.x * k + r] = pi;
            vals[blockIdx.x * k + r] = pv;
        }
        __syncthreads();
    }
}

// Codebook row element: f32 (q8 = 0) or Q8_0 (q8 = 1: 34-byte blocks of 32).
__device__ __forceinline__ float dflash_cb(const uint8_t *cb, uint64_t rb, int row, int j, int q8) {
    const uint8_t *r = cb + (size_t)row * rb;
    if (!q8) return ((const float *)r)[j];
    const uint8_t *b = r + (size_t)(j / 32) * 34;
    return h2f(b) * (float)((const int8_t *)(b + 2))[j % 32];
}

// Selector lattice for draft positions p = 0 .. P-1 (block rows 1 .. P):
//   lat[p][i][j] = sum_r Prev[pred_i][r] * gate[p][r] * Next[cand[p][j]][r] + unary[p][j]
// pred_i = cand[p-1][i], or the anchor token for p = 0 (all K rows the same).
// cand / unary [P][K], gate [P][R], lat [P][K][K]. grid (P, K), block 32 * K
// (wave j: candidate j).
extern "C" __global__ void __launch_bounds__(512)
    dflash_lattice(const int *cand, const float *unary, const float *gate, const uint8_t *prev_cb, const uint8_t *next_cb,
                   uint64_t cb_rb, int q8, int R, int K, int anchor, float *lat) {
#pragma clang fp contract(off)
    const int p = blockIdx.x, i = blockIdx.y, lane = threadIdx.x % WARP, j = threadIdx.x / WARP;
    if (j >= K) return;
    const int pred = p == 0 ? anchor : cand[(p - 1) * K + i];
    const int nx = cand[p * K + j];
    float s = 0.f;
    for (int r = lane; r < R; r += WARP)
        s += dflash_cb(prev_cb, cb_rb, pred, r, q8) * gate[(size_t)p * R + r] * dflash_cb(next_cb, cb_rb, nx, r, q8);
    s = warp_sum(s);
    if (lane == 0) lat[((size_t)p * K + i) * K + j] = s + unary[p * K + j];
}

// Greedy walk (llama.cpp's DFlash2 walk): start at predecessor 0, take the first
// maximum of row pred at each position; stop when its softmax probability over
// the K scores is below p_min (p_min > 0); drop everything if fewer than n_min.
// out[0] = number of drafts, out[1 ..] = tokens. One thread (P x K is tiny).
extern "C" __global__ void dflash_walk(const float *lat, const int *cand, int P, int K, float p_min, int n_min, int *out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n = 0, pred = 0;
    for (int p = 0; p < P; ++p) {
        const float *s = lat + ((size_t)p * K + pred) * K;
        int jb = 0;
        for (int j = 1; j < K; ++j)
            if (s[j] > s[jb]) jb = j;
        if (p_min > 0.f) {
            float sum = 0.f;
            for (int j = 0; j < K; ++j) sum += __expf(s[j] - s[jb]);
            if (1.f / sum < p_min) break;
        }
        out[1 + n] = cand[p * K + jb];
        n += 1;
        pred = jb;
    }
    out[0] = n < n_min ? 0 : n;
}

// Drafter attention, non-causal over the context ring plus the block's own rows.
// q [B][nh][hd], kb / vb [B][nkv][hd] (the block), kc / vc [W][nkv][hd] (context
// ring, f32), cpos [W] = position of each ring row (-1 empty). Query row t sits at
// qpos + t; a context key is visible iff 0 <= cpos < qpos and (window == 0 or
// qpos + t - cpos < window); every block key is visible. out [B][nh][hd].
// grid (nh, B), block hd (one thread per dimension; hd <= 256, W + B <= 2304).
// Longer rings (W + B > DF_MAXK, e.g. a 4096-row window with 16-row blocks) use
// dflash_attn_long below; this kernel stays as it is for every drafter that fits.
#define DF_MAXK 2304  // = kernels::kDFlashAttnKeys
#define DF_BC 0
#define DF_BC_PARAM
#define DF_ATTN dflash_attn
#define DF_ATTN_LONG dflash_attn_long
#include "shared/dflash_attn_impl.h"  // dflash_attn, dflash_attn_long (DFlash2; unchanged)
#undef DF_BC
#undef DF_BC_PARAM
#undef DF_ATTN
#undef DF_ATTN_LONG

// v0252-dspine-p1 (PLAN V1-151 U4): the same two kernels with a block-causal flag (DSpine): one more argument,
// int causal, after out. causal == 0: every block key visible (the DFlash2 visibility; kt: == dflash_attn /
// dflash_attn_long bit for bit); causal != 0: block key j visible to query row t iff j <= t. The DFlash2 drafter
// keeps launching dflash_attn / dflash_attn_long (no argument change); only the DSpine drafter uses these.
#define DF_BC 1
#define DF_BC_PARAM , int causal
#define DF_ATTN dflash_attn_bc
#define DF_ATTN_LONG dflash_attn_long_bc
#include "shared/dflash_attn_impl.h"  // dflash_attn_bc, dflash_attn_long_bc (DSpine)
#undef DF_BC
#undef DF_BC_PARAM
#undef DF_ATTN
#undef DF_ATTN_LONG

// v0252-dspine-p6 (PLAN V1-151): the DSpine drafter attention as a tiled kernel. Same arguments, visibility and result
// (to f32 rounding) as dflash_attn_long_bc, a different launch: grid (nh, ceil(B / 16)), block 256, hd == 128 only (the host
// keeps dflash_attn_long_bc for any other head size and under WHIRL_DSPINE_ATTN_OLD). One block = one q head x 16 query rows;
// 8 wave32 waves, wave w owns rows 2w, 2w + 1. Keys go in tiles of 32: K / V rows loaded coalesced (float4) into LDS once
// per block and shared by the 16 rows (dflash_attn_long_bc: one block per (head, row), one thread per key, K read
// element by element from global memory, V by a dependent per-key load). Per tile and wave: lane j scores key j for the
// wave's two rows (128-dim dot from LDS), the row max / sum over the 32 lanes (warp_max / warp_sum), online softmax
// (m' = max(m, tile max), l = l e^(m - m') + sum p, o likewise), then lane d accumulates output dims 4d .. 4d + 3 from the
// 32 probabilities (v_readlane) and the V tile. Two block barriers per tile. Tiles with no key visible to the block's
// first row (whose window reaches furthest back) are skipped from one pass over cpos at the start (llama.cpp
// get_n_kv: only the used rows; PRIOR_ART progress/v0252-dspine-p6.PRIOR_ART.md). A row past B (B not a multiple of 16)
// sees no key and is not written.
// dflash_attn_tile_bc: load a tile, then compute it (kept for the kt A/B); dflash_attn_tile_pf_bc (the one DSpine launches,
// ~20 % faster on the 8060S, kt dfattn 20261203-2046): the next visible tile's K / V are fetched into registers while the
// current one is computed. Same arithmetic: kt checks tile_pf == tile bit for bit.
#define DFT_ROWS 16
#define DFT_TK 32
#define DFT_HD 128
#define DFT_KS (DFT_HD + 4)  // LDS K row stride in floats: lanes read rows 132 floats apart (no 32-way bank conflict)
#define DFT_MAXT 2050        // tiles of 32 keys: kDFlashMaxKeys 65536 / 32 = 2048, + the block's partial tile

template <bool PF>
__device__ __forceinline__ void dflash_attn_tile_body(const float *q, const float *kb, const float *vb, const float *kc,
                                                      const float *vc, const int *cpos, int W, int B, int nh, int nkv,
                                                      int qpos, int window, float scale, float *out, int causal) {
    __shared__ float4 qs[DFT_ROWS * 32];
    __shared__ float ks[DFT_TK * DFT_KS];
    __shared__ float4 vs[DFT_TK * 32];
    __shared__ unsigned char tfl[DFT_MAXT];
    const int h = blockIdx.x, t0 = blockIdx.y * DFT_ROWS, g = h / (nh / nkv), tid = threadIdx.x;
    const int lane = tid & 31, r0 = 2 * (tid >> 5), r1 = r0 + 1, ta = t0 + r0, tb = t0 + r1;
    const int nk = W + B, ntile = (nk + DFT_TK - 1) / DFT_TK;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = tid; i < ntile; i += 256) tfl[i] = i * DFT_TK + DFT_TK - 1 >= W ? 1 : 0;  // tiles with block keys
    for (int i = tid; i < DFT_ROWS * 32; i += 256) {
        const int t = t0 + (i >> 5);
        qs[i] = t < B ? reinterpret_cast<const float4 *>(q + ((size_t)t * nh + h) * DFT_HD)[i & 31] : z4;
    }
    __syncthreads();
    // context tiles with a key visible to row t0 (any later row sees a subset); 8 independent cpos loads in flight per thread
    for (int kk = tid; kk < W; kk += 256 * 8) {
        int p[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) p[u] = kk + 256 * u < W ? cpos[kk + 256 * u] : -1;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            if (p[u] >= 0 && p[u] < qpos && (window == 0 || qpos + t0 - p[u] < window)) tfl[(kk + 256 * u) / DFT_TK] = 1;
    }
    __syncthreads();
    float4 kr[4], vr[4];
    int pc = 0;
    auto fetch = [&](int i) {  // tile i: 32 keys x 32 float4 of K and of V, 4 + 4 per thread; the lane's key's cpos
        const int k0 = i * DFT_TK;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int idx = tid + 256 * m, k = k0 + (idx >> 5), c = idx & 31;
            if (k < W) {
                kr[m] = reinterpret_cast<const float4 *>(kc + ((size_t)k * nkv + g) * DFT_HD)[c];
                vr[m] = reinterpret_cast<const float4 *>(vc + ((size_t)k * nkv + g) * DFT_HD)[c];
            } else if (k < nk) {
                kr[m] = reinterpret_cast<const float4 *>(kb + ((size_t)(k - W) * nkv + g) * DFT_HD)[c];
                vr[m] = reinterpret_cast<const float4 *>(vb + ((size_t)(k - W) * nkv + g) * DFT_HD)[c];
            } else {
                kr[m] = z4;
                vr[m] = z4;
            }
        }
        const int k = k0 + lane;
        pc = k < W ? cpos[k] : 0;
    };
    auto stash = [&]() {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int idx = tid + 256 * m, j = idx >> 5, c = idx & 31;
            reinterpret_cast<float4 *>(ks + j * DFT_KS)[c] = kr[m];
            vs[j * 32 + c] = vr[m];
        }
    };
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    float4 oa = z4, ob = z4;
    auto compute = [&](int i, int p) {
        const int k = i * DFT_TK + lane;
        const float4 *kp = reinterpret_cast<const float4 *>(ks + lane * DFT_KS);
        float sa = 0.f, sb = 0.f;
#pragma unroll 8
        for (int c = 0; c < 32; ++c) {
            const float4 kv = kp[c], qa = qs[r0 * 32 + c], qb = qs[r1 * 32 + c];
            sa = fmaf(qa.x, kv.x, sa);
            sa = fmaf(qa.y, kv.y, sa);
            sa = fmaf(qa.z, kv.z, sa);
            sa = fmaf(qa.w, kv.w, sa);
            sb = fmaf(qb.x, kv.x, sb);
            sb = fmaf(qb.y, kv.y, sb);
            sb = fmaf(qb.z, kv.z, sb);
            sb = fmaf(qb.w, kv.w, sb);
        }
        bool va, vbv;
        if (k < W) {
            const bool ok = p >= 0 && p < qpos;
            va = ok && (window == 0 || qpos + ta - p < window);
            vbv = ok && (window == 0 || qpos + tb - p < window);
        } else if (k < nk) {
            va = !causal || k - W <= ta;  // DSpine block-causal: block key k - W visible to row t iff k - W <= t
            vbv = !causal || k - W <= tb;
        } else {
            va = vbv = false;
        }
        sa = va && ta < B ? sa * scale : -INFINITY;
        sb = vbv && tb < B ? sb * scale : -INFINITY;
        const float mna = fmaxf(ma, warp_max(sa)), mnb = fmaxf(mb, warp_max(sb));  // uniform over the wave
        float pa = 0.f, pb = 0.f, aa = 1.f, ab = 1.f;
        if (mna != -INFINITY) {
            pa = __expf(sa - mna);  // sa = -inf: 0
            aa = __expf(ma - mna);  // ma = -inf: 0 (oa, la are 0)
        }
        if (mnb != -INFINITY) {
            pb = __expf(sb - mnb);
            ab = __expf(mb - mnb);
        }
        la = la * aa + warp_sum(pa);
        lb = lb * ab + warp_sum(pb);
        ma = mna;
        mb = mnb;
        oa.x *= aa, oa.y *= aa, oa.z *= aa, oa.w *= aa;
        ob.x *= ab, ob.y *= ab, ob.z *= ab, ob.w *= ab;
#pragma unroll
        for (int j = 0; j < DFT_TK; ++j) {
            const float qa = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pa), j));
            const float qb = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pb), j));
            const float4 v = vs[j * 32 + lane];
            oa.x = fmaf(qa, v.x, oa.x);
            oa.y = fmaf(qa, v.y, oa.y);
            oa.z = fmaf(qa, v.z, oa.z);
            oa.w = fmaf(qa, v.w, oa.w);
            ob.x = fmaf(qb, v.x, ob.x);
            ob.y = fmaf(qb, v.y, ob.y);
            ob.z = fmaf(qb, v.z, ob.z);
            ob.w = fmaf(qb, v.w, ob.w);
        }
    };
    auto next = [&](int i) {  // first visible tile >= i (tfl is uniform: every thread walks the same list)
        while (i < ntile && !tfl[i]) ++i;
        return i;
    };
    if (PF) {
        int i = next(0);
        if (i < ntile) fetch(i);
        while (i < ntile) {
            stash();
            const int pcur = pc;
            __syncthreads();
            const int nx = next(i + 1);
            if (nx < ntile) fetch(nx);  // in flight while tile i is computed
            compute(i, pcur);
            __syncthreads();  // every wave has read ks / vs before the next stash
            i = nx;
        }
    } else {
        for (int i = next(0); i < ntile; i = next(i + 1)) {
            fetch(i);
            stash();
            __syncthreads();
            compute(i, pc);
            __syncthreads();
        }
    }
    if (ta < B) reinterpret_cast<float4 *>(out + ((size_t)ta * nh + h) * DFT_HD)[lane] = make_float4(oa.x / la, oa.y / la, oa.z / la, oa.w / la);
    if (tb < B) reinterpret_cast<float4 *>(out + ((size_t)tb * nh + h) * DFT_HD)[lane] = make_float4(ob.x / lb, ob.y / lb, ob.z / lb, ob.w / lb);
}

extern "C" __global__ void __launch_bounds__(256)
    dflash_attn_tile_bc(const float *q, const float *kb, const float *vb, const float *kc, const float *vc, const int *cpos, int W,
                        int B, int nh, int nkv, int hd, int qpos, int window, float scale, float *out, int causal) {
    if (hd != DFT_HD) return;  // the host launches it only for hd 128 (whirl::dspine::tileAttn)
    dflash_attn_tile_body<false>(q, kb, vb, kc, vc, cpos, W, B, nh, nkv, qpos, window, scale, out, causal);
}

extern "C" __global__ void __launch_bounds__(256)
    dflash_attn_tile_pf_bc(const float *q, const float *kb, const float *vb, const float *kc, const float *vc, const int *cpos, int W,
                           int B, int nh, int nkv, int hd, int qpos, int window, float scale, float *out, int causal) {
    if (hd != DFT_HD) return;
    dflash_attn_tile_body<true>(q, kb, vb, kc, vc, cpos, W, B, nh, nkv, qpos, window, scale, out, causal);
}
