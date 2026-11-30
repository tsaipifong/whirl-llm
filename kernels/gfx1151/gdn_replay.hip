// WHIRL device code (gfx1151 / RDNA 3.5): v0252-gdnrep (PLAN V1-136) the DeltaNet REPLAY mode of the MTP verify, as entries of
// its own. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves).
//
// Replay instead of per-row f32 snapshots (zynfer item E, the gfx1201 default; ReplaySSM): a verify records each row's inputs
// in the sequence's pend buffer and leaves the state alone; the next verify (or commitSeq) first applies the npend rows the
// last verify kept, then its own rows. One state write per verify instead of one snapshot per row (Swift 27B: 4 x 3.146 MB per
// GDN layer -> 1; progress\v0252-dec8s.HANDOFF.md section 3). Segment layout = kernels/fused_decode.hip (gfx1201 replay mode):
// pend != 0 -> replay; npend >= 0 by value, npend < 0 = the count at snap[0] (the sequence's NPEND word, E1); snapshot stores
// and the final state write only without pend. pend rows: conv = xin row (ch floats); delta rule = per head k[128] | v[128] |
// decay | beta (PW = 258 floats).
//
// As in gdn_select.hip (v0252-e1s8 round 2), the shipping entries gdn_conv_l2 / gdn_abconv_<T> / gdn_step_norm are untouched and
// the bodies here are PRIVATE copies (gr_*), not new instantiations of the shipping helpers (v0252-8sws: one more instantiation
// of a shared helper changed the shipping entries' code). Every row's arithmetic is token for token the gfx1151 shipping one
// (kernels/gfx1151/fused_decode.hip), and the replay prologue repeats that row update, so a replay verify is bit for bit the
// snapshot verify from the kept row's snapshot (kt family "gdnrep"). The host launches these entries only for a replay segment
// table (Context::isReplayTwin) and commitSeq (Context::replayCommitFns), with WHIRL_GDN_REPLAY=1 (kernels::gdnReplayUsable).
//
// whirl_cap_gdn_replay_twins   this code object has gdn_conv_l2_rep, gdn_abconv_rep_<T>, gdn_step_norm_rep (Caps::gdn_replay_twins)

extern "C" __global__ void whirl_cap_gdn_replay_twins() {}

// the replay count of a segment (a copy of kernels/fused_decode.hip gdn_npend): 0 without pend; by value; or the device word
// at snap[0], clamped to [0, 16]
__device__ __forceinline__ int gr_npend(const GdnSeg &sg) {
    if (sg.pend == nullptr) return 0;
    if (sg.npend >= 0) return sg.npend;
    const int v = *(const int *)sg.snap[0];
    return v < 0 ? 0 : (v > 16 ? 16 : v);
}

// conv step + SiLU + L2 norm with the replay prologue (gfx1151 fused_decode.hip gdn_conv_l2_impl + the gfx1201 replay mode)
__device__ __forceinline__ void gr_conv_l2_impl(const float *xin, const float *w, float *out, int ch, int n_qk_heads, float eps,
                                                const GdnSegs &segs, int cb, int seg, bool act) {
    const GdnSeg &sg = segs.s[seg];
    float *state = sg.state;
    const int r0 = sg.row0, n_tok = sg.nrows;
    const int c = cb * 128 + (act ? (int)threadIdx.x : 0);
    float h0 = 0.f, h1 = 0.f, h2 = 0.f;
    float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
    float *pend = sg.pend;
    const int npend = gr_npend(sg);
    if (act) {
        h0 = state[c];
        h1 = state[(size_t)ch + c];
        h2 = state[(size_t)2 * ch + c];
        wv = *(const float4 *)(w + (size_t)c * 4);
        if (pend != nullptr && npend > 0) {
            for (int t = 0; t < npend; ++t) {
                h0 = h1;
                h1 = h2;
                h2 = pend[(size_t)t * ch + c];
            }
            state[c] = h0;
            state[(size_t)ch + c] = h1;
            state[(size_t)2 * ch + c] = h2;
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        float v = 0.f;
        if (act) {
            const float xn = xin[(size_t)(r0 + t) * ch + c];
            if (pend != nullptr) pend[(size_t)t * ch + c] = xn;
            // explicit fmas = the contraction of the shipping kernel (bitwise the same)
            const float acc = __builtin_fmaf(xn, wv.w, __builtin_fmaf(h2, wv.z, __builtin_fmaf(h1, wv.y, h0 * wv.x)));
            h0 = h1;
            h1 = h2;
            h2 = xn;
            float *sp = t < GDN_MAX_SNAP && pend == nullptr ? sg.snap[t] : nullptr;  // snapshots only without pend
            if (sp != nullptr) {
                sp[c] = h0;
                sp[(size_t)ch + c] = h1;
                sp[(size_t)2 * ch + c] = h2;
            }
            v = acc / (1.f + __expf(-acc));
        }
        if (cb < n_qk_heads) {
            const float ss = block_sum(v * v);
            v *= rsqrtf(ss + eps);
        }
        if (act) out[(size_t)(r0 + t) * ch + c] = v;
    }
    if (act && pend == nullptr) {
        state[c] = h0;
        state[(size_t)ch + c] = h1;
        state[(size_t)2 * ch + c] = h2;
    }
}

extern "C" __global__ void __launch_bounds__(128)
    gdn_conv_l2_rep(const float *xin, const float *w, float *out, int ch, int n_qk_heads, float eps, GdnSegs segs) {
    gr_conv_l2_impl(xin, w, out, ch, n_qk_heads, eps, segs, blockIdx.x, blockIdx.y, true);
}

// beta / alpha projection (a copy of shared/fused_decode_rmsnorm_q8.h gdn_ab_impl)
template <int T>
__device__ void gr_ab_impl(const uint8_t *Wb, const uint8_t *Wa, uint64_t row_bytes, const int8_t *xq, const float *xd, float *beta,
                           float *g, const float *dt, const float *A, int ncols, int nh, int blk) {
    const int lane = threadIdx.x % WARP;
    const int row = blk * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= 2 * nh) return;
    const bool is_b = row < nh;
    const int h = is_b ? row : row - nh;
    const uint8_t *wr = (is_b ? Wb : Wa) + (size_t)h * row_bytes;
    const int nu = ncols / QD<T>::sb * QD<T>::per_sb;
    float acc = 0.f;
    for (int u = lane; u < nu; u += WARP) acc += QD<T>::dot(wr, u, xq, xd);
    acc = warp_sum(acc);
    if (lane == 0) {
        if (is_b) {
            beta[h] = 1.f / (1.f + __expf(-acc));
        } else {
            const float z = acc + dt[h];
            g[h] = (z > 20.f ? z : log1pf(__expf(z))) * A[h];
        }
    }
}

// gdn_ab + the replay conv step in one launch (a copy of shared/gdn_ab_entries.h gdn_abconv_impl)
template <int T>
__device__ void gr_abconv_impl(const uint8_t *Wb, const uint8_t *Wa, uint64_t row_bytes, const int8_t *xq, const float *xd, float *beta,
                               float *g, const float *dt, const float *A, int ncols, int nh, int n_ab, const float *xin, const float *w,
                               float *out, int ch, int n_qk_heads, float eps, const GdnSegs &segs) {
    const int ab_blocks = (2 * nh + 7) / 8;
    int b = blockIdx.x;
    if (b < n_ab * ab_blocks) {
        const int t = b / ab_blocks;
        gr_ab_impl<T>(Wb, Wa, row_bytes, xq + (size_t)t * ncols, xd + (size_t)t * (ncols / 32), beta + (size_t)t * nh, g + (size_t)t * nh,
                      dt, A, ncols, nh, b % ab_blocks);
        return;
    }
    b -= n_ab * ab_blocks;
    const int nblk = ch / 128;
    gr_conv_l2_impl(xin, w, out, ch, n_qk_heads, eps, segs, b % nblk, b / nblk, threadIdx.x < 128);
}
#define GDN_ABCONV_REP_ENTRY(SUF, T)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256)                                                                            \
        gdn_abconv_rep_##SUF(const uint8_t *Wb, const uint8_t *Wa, uint64_t row_bytes, const int8_t *xq, const float *xd,        \
                             float *beta, float *g, const float *dt, const float *A, int ncols, int nh, int n_ab, const float *xin, \
                             const float *w, float *out, int ch, int n_qk_heads, float eps, GdnSegs segs) {                       \
        gr_abconv_impl<T>(Wb, Wa, row_bytes, xq, xd, beta, g, dt, A, ncols, nh, n_ab, xin, w, out, ch, n_qk_heads, eps, segs);  \
    }
GDN_ABCONV_REP_ENTRY(q8_0, QT_Q8_0)
GDN_ABCONV_REP_ENTRY(q4_k, QT_Q4_K)
GDN_ABCONV_REP_ENTRY(q5_k, QT_Q5_K)
GDN_ABCONV_REP_ENTRY(q6_k, QT_Q6_K)
GDN_ABCONV_REP_ENTRY(iq4_xs, QT_IQ4_XS)
GDN_ABCONV_REP_ENTRY(mxfp4, QT_MXFP4)
GDN_ABCONV_REP_ENTRY(iq4_nl, QT_IQ4_NL)
GDN_ABCONV_REP_ENTRY(q3_k, QT_Q3_K)
GDN_ABCONV_REP_ENTRY(iq3_s, QT_IQ3_S)
#undef GDN_ABCONV_REP_ENTRY

// delta rule step + gated RMSNorm + int8 quantization with the replay prologue: the gfx1151 shipping gdn_step_norm (per row,
// kernels/gfx1151/fused_decode.hip) + the replay mode of the gfx1201 per-row version (kernels/fused_decode.hip gdn_step_norm_v0)
extern "C" __global__ void __launch_bounds__(512)
    gdn_step_norm_rep(const float *qkv, const float *g, const float *beta, const float *z, const float *wn, float *out, int8_t *xq,
                      float *xd, int n_k_heads, float scale, float eps, int n_v_heads, int qkv_stride, GdnSegs segs) {
    constexpr int DK = 128, DV = 128, QI = 4, PER = DK / QI;
    constexpr int PW = DK + DV + 2;  // pend row width per head
    const GdnSeg &sgm = segs.s[blockIdx.y];
    const int r0 = sgm.row0, n_tok = sgm.nrows;
    const int h = blockIdx.x;
    const int j = threadIdx.x % DV, qi = threadIdx.x / DV;
    const int kh = h % n_k_heads;
    const int d_inner = n_v_heads * DV;
    __shared__ float ks[DK], qs[DK];
    __shared__ float red[QI][DV];
    __shared__ float ov[DV];
    float *Sg = sgm.state + (size_t)h * DK * DV;
    float S[PER];
#pragma unroll
    for (int e = 0; e < PER; ++e) S[e] = Sg[(size_t)(qi * PER + e) * DV + j];
    float *pend = sgm.pend;
    const int npend = gr_npend(sgm);
    if (npend > 0) {
        // the rows the previous verify kept: the same state update as below
        for (int tl = 0; tl < npend; ++tl) {
            const float *pr = pend + ((size_t)tl * n_v_heads + h) * PW;
            __syncthreads();
            if (threadIdx.x < DK) ks[threadIdx.x] = pr[threadIdx.x];
            __syncthreads();
            const float decay = pr[DK + DV];
            float sk = 0.f;
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                S[e] *= decay;
                sk += S[e] * ks[qi * PER + e];
            }
            red[qi][j] = sk;
            __syncthreads();
            sk = red[0][j] + red[1][j] + red[2][j] + red[3][j];
            const float v = pr[DK + j];
            const float delta = (v - sk) * pr[DK + DV + 1];
#pragma unroll
            for (int e = 0; e < PER; ++e) S[e] += ks[qi * PER + e] * delta;
        }
#pragma unroll
        for (int e = 0; e < PER; ++e) Sg[(size_t)(qi * PER + e) * DV + j] = S[e];
    }
    for (int tl = 0; tl < n_tok; ++tl) {
        const int t = r0 + tl;
        const float *row = qkv + (size_t)t * qkv_stride;
        __syncthreads();
        if (threadIdx.x < DK) {
            qs[threadIdx.x] = row[(size_t)kh * DK + threadIdx.x];
            ks[threadIdx.x] = row[(size_t)n_k_heads * DK + (size_t)kh * DK + threadIdx.x];
        }
        __syncthreads();
        const float decay = __expf(g[(size_t)t * n_v_heads + h]);
        float sk = 0.f;
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            S[e] *= decay;
            sk += S[e] * ks[qi * PER + e];
        }
        red[qi][j] = sk;
        __syncthreads();
        sk = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        const float v = row[(size_t)2 * n_k_heads * DK + (size_t)h * DV + j];
        const float bt = beta[(size_t)t * n_v_heads + h];
        const float delta = (v - sk) * bt;
        if (pend != nullptr) {
            // this row's inputs, for the replay in the next verify (pend was read above)
            float *pr = pend + ((size_t)tl * n_v_heads + h) * PW;
            if (qi == 0) {
                pr[j] = ks[j];
                pr[DK + j] = v;
            }
            if (threadIdx.x == 0) {
                pr[DK + DV] = decay;
                pr[DK + DV + 1] = bt;
            }
        }
        float o = 0.f;
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            S[e] += ks[qi * PER + e] * delta;
            o += S[e] * qs[qi * PER + e];
        }
        float *sp = tl < GDN_MAX_SNAP && pend == nullptr ? sgm.snap[tl] : nullptr;  // snapshots only without pend
        if (sp != nullptr) {
            float *Ss = sp + (size_t)h * DK * DV;
#pragma unroll
            for (int e = 0; e < PER; ++e) Ss[(size_t)(qi * PER + e) * DV + j] = S[e];
        }
        __syncthreads();
        red[qi][j] = o;
        __syncthreads();
        if (qi == 0) ov[j] = (red[0][j] + red[1][j] + red[2][j] + red[3][j]) * scale;
        __syncthreads();
        float y = 0.f;
        if (threadIdx.x < DV) y = ov[threadIdx.x];
        const float ss = block_sum(threadIdx.x < DV ? y * y : 0.f);
        if (threadIdx.x < DV) {
            const float r = rsqrtf(ss / DV + eps);
            const float zz = z[(size_t)t * d_inner + (size_t)h * DV + threadIdx.x];
            y = y * r * wn[threadIdx.x] * (zz / (1.f + __expf(-zz)));
            out[(size_t)t * d_inner + (size_t)h * DV + threadIdx.x] = y;
            wave_q8(y, xq + (size_t)t * d_inner, xd + (size_t)t * (d_inner / 32), (h * DV + threadIdx.x) >> 5);
        }
    }
    if (pend == nullptr) {
#pragma unroll
        for (int e = 0; e < PER; ++e) Sg[(size_t)(qi * PER + e) * DV + j] = S[e];
    }
}
