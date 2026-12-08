// WHIRL device code (both kernel sets): v0252-qwen4-r97qsa (PLAN V1-169) the plain-HIP Qwen Sparse Attention kernels of
// qwen4exp - qsa_kstore, qsa_kpool, qsa_score, qsa_topk, qsa_attn{,_q8,_q8v,_q4}, qsa_vis - moved verbatim out of
// kernels/gfx1151/qsa.hip (v0252-qwen4-sparse / -qsagpu) so the gfx1201 set (kernels/qsa.hip) compiles the same source.
// No WMMA, no wave-size assumption (every reduction goes through LDS). SPDX-License-Identifier: Apache-2.0
// Not self-contained: the includer provides shared/qsa_rows.h and the paged-KV helpers of shared/attn_kv_page.h
// (kv_tb, kv_row, kv_ld8, kv_ld1, KvArgs, half8).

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
// v0252-qwen4-qsaunion: qsa_score_rows = qsa_score for QSA_SC2_R rows per block (qsa_score with rt > 1: grid (ceil(max_blocks / 256), ceil(n / R)),
// block 256, the indexer key width D == 128): each thread holds its block's pooled key in registers once and scores it for
// every row of the tile (qsa_score re-read the 512-byte key from L2 for every row and head, 4 KB apart between lanes).
// Every score is the same arithmetic in the same order as qsa_score (the q norm / RoPE expressions and the per-head dot
// d += q[e] * k[e], e ascending; heads in order): identical scores, so the selection and every mode's bits stay the same.
#define QSA_SC2_R 8
#define QSA_SC2_D 128
__device__ __forceinline__ void
    qsa_score_rows(const float *qraw, const float *q_norm, const int *pos, const float *cache, float *scores, int max_blocks, int H, int D, int c,
               float eps, int n_rot, float base, int n) {
    const int r0 = blockIdx.y * QSA_SC2_R, rn = min(QSA_SC2_R, n - r0), tid = threadIdx.x;
    const int b0 = blockIdx.x * blockDim.x, b = b0 + tid;
    int nvmax = 0;
    for (int r = 0; r < rn; ++r) nvmax = max(nvmax, (pos[r0 + r] + 1) / c);
    if (b0 >= nvmax) return;
    __shared__ float qs[QSA_SC2_R][QSA_SC_MAXQ / 2];  // H * D <= 512 (H <= 4 at D = 128)
    __shared__ float scl[QSA_SC2_R][8];
    const int HD = H * D;
    for (int i = tid; i < rn * HD; i += blockDim.x) qs[i / HD][i % HD] = qraw[(size_t)(r0 + i / HD) * HD + i % HD];
    __syncthreads();
    if (tid < rn * H) {
        const int r = tid / H, h = tid % H;
        float ss = 0.f;
        for (int i = 0; i < D; ++i) ss += qs[r][h * D + i] * qs[r][h * D + i];
        scl[r][h] = qsr_norm_scale(ss, D, eps);
    }
    __syncthreads();
    for (int i = tid; i < rn * HD; i += blockDim.x) {
        const int r = i / HD, j = i % HD;
        qs[r][j] = qs[r][j] * scl[r][j / D] * q_norm[j % D];
    }
    __syncthreads();
    const int half = n_rot / 2;
    for (int i = tid; i < rn * H * half; i += blockDim.x) {
        const int r = i / (H * half), h = (i / half) % H, j = i % half;
        const float th = qsr_theta(pos[r0 + r], j, n_rot, base), cs = cosf(th), sn = sinf(th);
        const float a = qs[r][h * D + j], bb = qs[r][h * D + j + half];
        qs[r][h * D + j] = a * cs - bb * sn;
        qs[r][h * D + j + half] = a * sn + bb * cs;
    }
    __syncthreads();
    if (b >= nvmax) return;
    float kr[QSA_SC2_D];
    const float4 *k4 = (const float4 *)(cache + (size_t)(b * c + c - 1) * 2 * D + D);
#pragma unroll
    for (int e = 0; e < QSA_SC2_D / 4; ++e) {
        const float4 v = k4[e];
        kr[4 * e + 0] = v.x;
        kr[4 * e + 1] = v.y;
        kr[4 * e + 2] = v.z;
        kr[4 * e + 3] = v.w;
    }
    for (int r = 0; r < rn; ++r) {
        if (b >= (pos[r0 + r] + 1) / c) continue;
        float s = 0.f;
        for (int h = 0; h < H; ++h) {
            const float *q = &qs[r][h * D];
            float d = 0.0f;
#pragma unroll
            for (int e = 0; e < QSA_SC2_D; ++e) d += q[e] * kr[e];
            s += (d > 0.0f ? d : 0.0f) * (1.0f / sqrtf(static_cast<float>(D)));
        }
        scores[(size_t)(r0 + r) * max_blocks + b] = s;
    }
}

// rt <= 1: one row per grid row (grid y = n); rt > 1 (rt == QSA_SC2_R, D == QSA_SC2_D, H * D <= 512): qsa_score_rows.
extern "C" __global__ void __launch_bounds__(256)
    qsa_score(const float *qraw, const float *q_norm, const int *pos, const float *cache, float *scores, int max_blocks, int H, int D, int c,
              float eps, int n_rot, float base, int n, int rt) {
    if (rt > 1) {
        qsa_score_rows(qraw, q_norm, pos, cache, scores, max_blocks, H, D, c, eps, n_rot, base, n);
        return;
    }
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
#define QSA_TOPK_NW (QSA_TOPK_T / 32)
// v0252-qwen4-qsaunion: block-wide exclusive prefix (thread order) of x and the block total, scanned in 32-lane groups
// (wave32, or the halves of a wave64) plus one LDS word per group; wsum >= QSA_TOPK_NW words. Ends on a barrier.
__device__ __forceinline__ int qsa_bscan(int x, int *wsum, int *total) {
    const int tid = threadIdx.x, lane = tid & 31, g = tid >> 5;
    int incl = x;
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(incl, off, 32);
        if (lane >= off) incl += y;
    }
    if (lane == 31) wsum[g] = incl;
    __syncthreads();
    int before = incl - x, tot = 0;
    for (int i = 0; i < QSA_TOPK_NW; ++i) {
        const int s = wsum[i];
        if (i < g) before += s;
        tot += s;
    }
    __syncthreads();
    *total = tot;
    return before;
}
// alg 0: the threshold by 32 one-bit passes (each a 256-wide tree sum, 10 barriers). v0252-qwen4-qsaunion alg 1: the same
// threshold (the budget-th largest key) by four 8-bit radix passes (an LDS histogram each, as gufo SelectMarkKernel) and
// the same ascending compaction with scanned offsets instead of thread 0's serial loops. Both select exactly the same
// cells in the same order (exact top-k, ties to the lower block): identical sel / nsel, every mode.
extern "C" __global__ void __launch_bounds__(QSA_TOPK_T)
    qsa_topk(const float *scores, const int *pos, int *sel, int *nsel, int max_blocks, int budget, int c, int sel_stride, int alg) {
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
    if (alg == 1) {
        __shared__ int s_w[QSA_TOPK_NW];
        __shared__ int s_bin, s_rem;
        uint32_t pre = 0u;  // the threshold's bits above the current digit
        int rem = budget;   // keys still wanted among those whose high bits equal pre
        for (int sh = 24; sh >= 0; sh -= 8) {
            s_a[tid] = 0;
            __syncthreads();
            const uint32_t hm = sh == 24 ? 0u : ~0u << (sh + 8);
            for (int j = tid; j < nv; j += QSA_TOPK_T) {
                const uint32_t k = inl ? kk[j] : qsr_order_key(sr[j]);
                if ((k & hm) == pre) atomicAdd(&s_a[(k >> sh) & 255u], 1);
            }
            __syncthreads();
            const int bin = 255 - tid, cnt = s_a[bin];  // thread order = descending digit
            int tot;
            const int above = qsa_bscan(cnt, s_w, &tot);
            if (above < rem && above + cnt >= rem) {
                s_bin = bin;
                s_rem = rem - above;
            }
            __syncthreads();
            pre |= uint32_t(s_bin) << sh;
            rem = s_rem;
        }
        const uint32_t v = pre;  // the budget-th largest key; rem = how many keys equal to it are taken (lowest blocks first)
        int gt = 0, eq = 0;
        for (int j = lo; j < hi; ++j) {
            const uint32_t k = inl ? kk[j] : qsr_order_key(sr[j]);
            gt += k > v;
            eq += k == v;
        }
        int tot;
        int e = qsa_bscan(eq, s_w, &tot);  // equal keys in the chunks before this one
        const int te = min(max(rem - e, 0), eq);
        int w = qsa_bscan(gt + te, s_w, &tot);
        for (int j = lo; j < hi; ++j) {
            const uint32_t k = inl ? kk[j] : qsr_order_key(sr[j]);
            bool take = k > v;
            if (!take && k == v && e < rem) {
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
        return;
    }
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

