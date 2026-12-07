// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-sparse (PLAN V1-166) the Qwen Sparse Attention (QSA) kernels of
// qwen4exp (Qwen4-35B-A3B) for a sequence longer than the dense limit (2051 tokens): the indexer cache rows of the
// forward's rows (qsa_kstore, qsa_kpool), the lightning-indexer block scores (qsa_score), the top-512 block selection
// plus the partial tail block (qsa_topk) and the block-sparse attention over the selected cells of the paged KV cache
// (qsa_attn_*; its partials are merged and gated by the existing attn_combine). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); uses the
// paged-KV helpers of kernels/shared/attn_kv_page.h (kv_tb, kv_row, kv_ld8, kv_ld1). Every launch has a fixed shape and
// reads its lengths from the device (pos), so the decode graph can capture it. Math: kernels/shared/qsa_rows.h (host
// twins in tests/model/qwen4_qsa_tests.inc). Prior art: progress/v0252-qwen4-sparse.PRIOR_ART.md.

#include "shared/qsa_rows.h"

// grid n rows, block >= 32: cache row pos[t] [0, D) <- kraw row t (stride ks floats). rows: the cache's row count.
extern "C" __global__ void __launch_bounds__(256)
    qsa_kstore(const float *kraw, int ks, const int *pos, float *cache, int D, int rows) {
    const int t = blockIdx.x, p = pos[t];
    if (p < 0 || p >= rows) return;
    float *row = cache + (size_t)p * 2 * D;
    for (int e = threadIdx.x; e < D; e += blockDim.x) row[e] = kraw[(size_t)t * ks + e];
}

// grid n rows, block 256 (D <= 256): a row that completes a block (pos + 1 multiple of c) writes the block's pooled key
// into the second half of its own cache row (after qsa_kstore wrote every row of the forward).
extern "C" __global__ void __launch_bounds__(256)
    qsa_kpool(float *cache, const int *pos, const float *k_norm, int D, int c, int rows, float eps, int n_rot, float base) {
    const int t = blockIdx.x, p = pos[t];
    if (p < 0 || p >= rows || (p + 1) % c != 0) return;
    const int first = p + 1 - c, e = threadIdx.x;
    __shared__ float v[256];
    __shared__ float scl;
    if (e < D) v[e] = qsr_pool_mean(cache + (size_t)first * 2 * D, 2 * D, c, e);
    __syncthreads();
    if (e == 0) {
        float ss = 0.f;
        for (int i = 0; i < D; ++i) ss += v[i] * v[i];  // the reference's sequential order
        scl = qsr_norm_scale(ss, D, eps);
    }
    __syncthreads();
    float x = 0.f;
    if (e < D) x = v[e] * scl * k_norm[e];
    __syncthreads();
    if (e < D) v[e] = x;
    __syncthreads();
    const int half = n_rot / 2;
    float *out = cache + (size_t)p * 2 * D + D;
    if (e < half) {
        const float th = qsr_theta(first, e, n_rot, base), cs = cosf(th), sn = sinf(th);
        const float a = v[e], b = v[e + half];
        out[e] = a * cs - b * sn;
        out[e + half] = a * sn + b * cs;
    } else if (e >= n_rot && e < D) {
        out[e] = v[e];
    }
}

// grid (ceil(max_blocks / 256), n rows), block 256: scores[t][b] for the visible complete blocks b < (pos[t] + 1) / c of
// row t; the query is the raw q_proj row [H][D], normed and rotated here (each block recomputes it: 2 KB of LDS).
#define QSA_SC_MAXQ 1024
extern "C" __global__ void __launch_bounds__(256)
    qsa_score(const float *qraw, const float *q_norm, const int *pos, const float *cache, float *scores, int max_blocks, int H, int D, int c,
              float eps, int n_rot, float base) {
    const int t = blockIdx.y, p = pos[t], nv = (p + 1) / c;
    const int b0 = blockIdx.x * blockDim.x;
    if (b0 >= nv) return;
    __shared__ float qs[QSA_SC_MAXQ];
    __shared__ float scl[8];
    const int HD = H * D;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) qs[i] = qraw[(size_t)t * HD + i];
    __syncthreads();
    if ((int)threadIdx.x < H) {
        float ss = 0.f;
        for (int i = 0; i < D; ++i) ss += qs[threadIdx.x * D + i] * qs[threadIdx.x * D + i];
        scl[threadIdx.x] = qsr_norm_scale(ss, D, eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HD; i += blockDim.x) qs[i] = qs[i] * scl[i / D] * q_norm[i % D];
    __syncthreads();
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < H * half; i += blockDim.x) {
        const int h = i / half, j = i % half;
        const float th = qsr_theta(p, j, n_rot, base), cs = cosf(th), sn = sinf(th);
        const float a = qs[h * D + j], b = qs[h * D + j + half];
        qs[h * D + j] = a * cs - b * sn;
        qs[h * D + j + half] = a * sn + b * cs;
    }
    __syncthreads();
    const int b = b0 + threadIdx.x;
    if (b >= nv) return;
    const float *k = cache + (size_t)(b * c + c - 1) * 2 * D + D;
    float s = 0.f;
    for (int h = 0; h < H; ++h) s += qsr_head_score(qs + h * D, k, D);
    scores[(size_t)t * max_blocks + b] = s;
}

// grid n rows, block 256: row t's selected cells, ascending, into sel[t][0, nsel[t]) (sel row stride sel_stride >=
// budget * c + c - 1): every cell 0 .. pos when the visible blocks fit the budget, else the budget best blocks (ties to
// the lower block) and the tail cells. The keys stay in LDS up to QSA_TOPK_LDS visible blocks (49152 tokens), else they
// are re-read from the scores (L2).
#define QSA_TOPK_T 256
#define QSA_TOPK_LDS 12288
extern "C" __global__ void __launch_bounds__(QSA_TOPK_T)
    qsa_topk(const float *scores, const int *pos, int *sel, int *nsel, int max_blocks, int budget, int c, int sel_stride) {
    const int t = blockIdx.x, p = pos[t], nv = (p + 1) / c, tid = threadIdx.x;
    int *out = sel + (size_t)t * sel_stride;
    if (nv <= budget) {
        for (int j = tid; j <= p; j += blockDim.x) out[j] = j;
        if (tid == 0) nsel[t] = p + 1;
        return;
    }
    __shared__ uint32_t kk[QSA_TOPK_LDS];
    __shared__ int s_a[QSA_TOPK_T], s_b[QSA_TOPK_T];
    __shared__ int s_cgt;
    const float *sr = scores + (size_t)t * max_blocks;
    const bool inl = nv <= QSA_TOPK_LDS;
    if (inl)
        for (int j = tid; j < nv; j += QSA_TOPK_T) kk[j] = qsr_order_key(sr[j]);
    __syncthreads();
    const int chunk = (nv + QSA_TOPK_T - 1) / QSA_TOPK_T, lo = min(nv, tid * chunk), hi = min(nv, lo + chunk);
    uint32_t v = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = v | (1u << bit);
        int cnt = 0;
        for (int j = lo; j < hi; ++j) cnt += (inl ? kk[j] : qsr_order_key(sr[j])) >= cand;
        s_a[tid] = cnt;
        __syncthreads();
        for (int s = QSA_TOPK_T / 2; s > 0; s >>= 1) {
            if (tid < s) s_a[tid] += s_a[tid + s];
            __syncthreads();
        }
        const int tot = s_a[0];
        __syncthreads();
        if (tot >= budget) v = cand;
    }
    int gt = 0, eq = 0;
    for (int j = lo; j < hi; ++j) {
        const uint32_t k = inl ? kk[j] : qsr_order_key(sr[j]);
        gt += k > v;
        eq += k == v;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < QSA_TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ae;  // s_a: equal blocks before this chunk
            ag += g;
            ae += e;
        }
        s_cgt = ag;
    }
    __syncthreads();
    const int eq_budget = budget - s_cgt;
    int n_mine = 0;
    {
        int e = s_a[tid];
        for (int j = lo; j < hi; ++j) {
            const uint32_t k = inl ? kk[j] : qsr_order_key(sr[j]);
            if (k > v) ++n_mine;
            else if (k == v && e < eq_budget) {
                ++n_mine;
                ++e;
            }
        }
    }
    const int off_eq = s_a[tid];
    __syncthreads();
    s_b[tid] = n_mine;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < QSA_TOPK_T; ++i) {
            const int cc = s_b[i];
            s_b[i] = a;
            a += cc;
        }
    }
    __syncthreads();
    int w = s_b[tid], e = off_eq;
    for (int j = lo; j < hi; ++j) {
        const uint32_t k = inl ? kk[j] : qsr_order_key(sr[j]);
        bool take = k > v;
        if (!take && k == v && e < eq_budget) {
            take = true;
            ++e;
        }
        if (take) {
            for (int q = 0; q < c; ++q) out[w * c + q] = j * c + q;
            ++w;
        }
    }
    const int full = (p + 1) / c * c, tail = p + 1 - full;
    if (tid < tail) out[budget * c + tid] = full + tid;
    if (tid == 0) nsel[t] = budget * c + tail;
}

// grid (n_kv, n_split, n rows), block 256 (head_dim 256, GQA group <= 8): the block-sparse attention of row t over its
// selected cells, split into n_split contiguous ranges of the selection; per split the online-softmax partials {m, l}
// and the unnormalized accumulator in the layout of attn_split (NQ = 1), merged and gated by attn_combine. Chunks of 32
// cells: thread (cell, head) computes one score over the 256 dims in order; thread d accumulates column d.
#define QSA_AT_CH 32
template <int Q8>
__device__ __forceinline__ void qsa_attn_impl(const float *q, const KvArgs &kv, const int *sel, const int *nsel, int sel_stride, int row0,
                                              float *part_ml, float *part_acc, int n_head, int n_kv, int head_dim, int q_stride, float scale) {
    const int g = blockIdx.x, split = blockIdx.y, ns = gridDim.y, t = blockIdx.z, tid = threadIdx.x;
    const int grp = n_head / n_kv;
    const int tb = kv_tb(kv, row0 + t);
    const int cnt = nsel[t];
    const int *cells = sel + (size_t)t * sel_stride;
    part_ml += (size_t)t * ns * n_head * 2;
    part_acc += (size_t)t * ns * n_head * head_dim;
    const int per = (cnt + ns - 1) / ns, j0 = split * per, j1 = min(cnt, j0 + per);
    if (j0 >= j1) {
        if (tid < grp) {
            part_ml[((size_t)split * n_head + g * grp + tid) * 2 + 0] = -INFINITY;
            part_ml[((size_t)split * n_head + g * grp + tid) * 2 + 1] = 0.f;
        }
        return;
    }
    __shared__ __align__(16) float qs[8][256];
    __shared__ float sc[8][QSA_AT_CH];
    __shared__ int rw[QSA_AT_CH];
    __shared__ float mrun[8], lrun[8], fac[8];
    for (int i = tid; i < grp * head_dim; i += blockDim.x) {
        const int hh = i / head_dim, d = i % head_dim;
        qs[hh][d] = q[(size_t)t * n_head * q_stride + (size_t)(g * grp + hh) * q_stride + d];
    }
    if (tid < 8) {
        mrun[tid] = -INFINITY;
        lrun[tid] = 0.f;
    }
    float acc[8];
#pragma unroll
    for (int hh = 0; hh < 8; ++hh) acc[hh] = 0.f;
    const int d = tid;
    __syncthreads();
    for (int c0 = j0; c0 < j1; c0 += QSA_AT_CH) {
        const int m = min(QSA_AT_CH, j1 - c0);
        if (tid < QSA_AT_CH) rw[tid] = tid < m ? kv_row(kv, tb, cells[c0 + tid]) : 0;
        __syncthreads();
        {
            const int ci = tid % QSA_AT_CH, hh = tid / QSA_AT_CH;
            if (hh < grp) {
                float s = -INFINITY;
                if (ci < m) {
                    const size_t kb = ((size_t)rw[ci] * n_kv + g) * head_dim;
                    float dot = 0.f;
                    for (int e8 = 0; e8 < head_dim / 8; ++e8) {
                        const half8 k8 = kv_ld8<kv_kf(Q8)>(kv.k, kv.ks, kb + 8 * e8);
#pragma unroll
                        for (int e = 0; e < 8; ++e) dot += qs[hh][8 * e8 + e] * (float)k8[e];
                    }
                    s = dot * scale;
                }
                sc[hh][ci] = s;
            }
        }
        __syncthreads();
        if (tid < grp) {
            const int hh = tid;
            float mx = mrun[hh];
            for (int ci = 0; ci < m; ++ci) mx = fmaxf(mx, sc[hh][ci]);
            const float f = mrun[hh] == -INFINITY ? 0.f : __expf(mrun[hh] - mx);
            float l = lrun[hh] * f;
            for (int ci = 0; ci < m; ++ci) {
                const float pe = __expf(sc[hh][ci] - mx);
                sc[hh][ci] = pe;
                l += pe;
            }
            mrun[hh] = mx;
            lrun[hh] = l;
            fac[hh] = f;
        }
        __syncthreads();
        if (d < head_dim) {
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
                if (hh < grp) acc[hh] *= fac[hh];
            for (int ci = 0; ci < m; ++ci) {
                const float vv = kv_ld1<kv_vf(Q8)>(kv.v, kv.vs, ((size_t)rw[ci] * n_kv + g) * head_dim + d);
#pragma unroll
                for (int hh = 0; hh < 8; ++hh)
                    if (hh < grp) acc[hh] += sc[hh][ci] * vv;
            }
        }
        __syncthreads();
    }
    if (tid < grp) {
        part_ml[((size_t)split * n_head + g * grp + tid) * 2 + 0] = mrun[tid];
        part_ml[((size_t)split * n_head + g * grp + tid) * 2 + 1] = lrun[tid];
    }
    if (d < head_dim) {
#pragma unroll
        for (int hh = 0; hh < 8; ++hh)
            if (hh < grp) part_acc[((size_t)split * n_head + g * grp + hh) * head_dim + d] = acc[hh];
    }
}

#define QSA_ATTN_ENTRY(NAME, Q8)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                                                                 \
        NAME(const float *q, KvArgs kv, const int *sel, const int *nsel, int sel_stride, int row0, float *part_ml, float *part_acc,   \
             int n_head, int n_kv, int head_dim, int q_stride, float scale) {                                                         \
        qsa_attn_impl<Q8>(q, kv, sel, nsel, sel_stride, row0, part_ml, part_acc, n_head, n_kv, head_dim, q_stride, scale);           \
    }
QSA_ATTN_ENTRY(qsa_attn, 0)
QSA_ATTN_ENTRY(qsa_attn_q8, 1)
QSA_ATTN_ENTRY(qsa_attn_q8v, 2)
QSA_ATTN_ENTRY(qsa_attn_q4, 3)

// ---------------------------------------------------------------------------
// v0252-qwen4-qsagpu (PLAN V1-175, progress/v0252-qwen4-qsagpu.PRIOR_ART.md): the WMMA form of the sparse prefill attention,
// balance / fast only (f16 P, another accumulation order than qsa_attn_*; precise keeps qsa_attn_*). The llama.cpp form
// (src/models/qwen4exp.cpp build_qsa_sel: a dense -inf mask of the unselected cells under ordinary flash attention): qsa_vis
// turns each row's selected cells (qsa_topk's sel / nsel, the same exact top-k as precise) into a bit row, and qsa_sxm<NP> is
// attn_sx<NP> (kernels/gfx1151/attn_sx.hip, sxn form) with those bits as its mask; a 32-key step no token of the 64-column
// tile sees is skipped (strix mask_classify class 1).

// grid rn rows, block 256: vis[(row0 + t) * vis_words + w], w < vis_words: bit k % 32 of word k / 32 = cell k is selected
// for row t (cells > pos are never selected, so the causal mask is in the bits). vis_words <= QSA_VIS_MAXW.
#define QSA_VIS_MAXW 4096
extern "C" __global__ void __launch_bounds__(256)
    qsa_vis(const int *sel, const int *nsel, int sel_stride, uint32_t *vis, int vis_words, int row0) {
    const int t = blockIdx.x;
    __shared__ uint32_t bits[QSA_VIS_MAXW];
    for (int w = threadIdx.x; w < vis_words; w += blockDim.x) bits[w] = 0u;
    __syncthreads();
    const int cnt = nsel[t];
    const int *cells = sel + (size_t)t * sel_stride;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
        const int c = cells[j];
        atomicOr(&bits[c >> 5], 1u << (c & 31));
    }
    __syncthreads();
    uint32_t *out = vis + (size_t)(row0 + t) * vis_words;
    for (int w = threadIdx.x; w < vis_words; w += blockDim.x) out[w] = bits[w];
}

// qsa_sxm<NP>: attn_sx_impl<256, NP, f16, PRB 5 (the attn_sxn load form), SPV>; same arguments and grid as attn_sx<NP> plus the
// bit rows (row t = token t of the launch, positions pos[0] + t).
#define WHIRL_QSA_SXM_ENTRY(NAME, NC2)                                                                                 \
    extern "C" __global__ void __launch_bounds__(fattn_rdna35::cfg<256>::NTHR, 1)                                      \
        NAME(const float *q, KvArgs kv, float *out, int n_head, int n_kv, int q_stride, const int *pos, int n_tok,   \
             float scale, int h0, const uint32_t *vis, int vis_words) {                                              \
        fattn_rdna35::attn_sx_impl<256, NC2, false, 5, true>(q, kv, out, n_head, n_kv, q_stride, pos, n_tok, scale, h0, \
                                                              vis, vis_words);                                       \
    }
WHIRL_QSA_SXM_ENTRY(qsa_sxm2, 2)
WHIRL_QSA_SXM_ENTRY(qsa_sxm4, 4)
WHIRL_QSA_SXM_ENTRY(qsa_sxm8, 8)
#undef WHIRL_QSA_SXM_ENTRY
