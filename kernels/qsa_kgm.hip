// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-r97qsa (PLAN V1-169) the WMMA form of the qwen4exp sparse prefill
// attention on gfx1201, balance / fast only (WHIRL_QSA_WMMA=1, Context::qsaWmmaPick; precise keeps qsa_attn_*).
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST in the gfx1201 block of whirl_kernels.hip (after attn_kgv.hip: uses FA_K / FA_D,
// WARP, kg_ld_tr, kv_delta, half8 / float8; no existing kernel moves).
//
// qsa_kgm<NP> = a private copy of attn_kgv_impl<NP, SPL = false> (kernels/attn_kgv.hip, the gfx12 WMMA dense prefill
// attention) with the causal mask replaced by the selection bit rows of qsa_vis (llama.cpp build_qsa_sel's form: dense
// flash attention under a -inf mask of the unselected cells; the gfx1151 twin is qsa_sxm<NP> on attn_sx). Changes:
//   * key k of query row t is visible iff bit k % 32 of vis[t * vis_words + k / 32] is set (qsa_vis sets only selected
//     cells <= pos, so the causal mask is in the bits); a 32-key tile is exactly one word per query row;
//   * a tile none of the block's 16 query rows sees is skipped (the block's waves hold the same 16 rows, so the ballot
//     is block-uniform and no barrier is divergent); the P^T double buffer parity advances only on processed tiles;
//   * a row that has seen no key yet keeps m = -inf: alpha = 1 and p = 0 instead of exp2(-inf - -inf) = NaN.
// Not bitwise qsa_attn_* (f16 P, WMMA order, f16 K / V): balance item "f16 intermediates"; never precise.
// Same arguments as qsa_sxm<NP>; grid (ceil(n_tok / 16), heads / NP), block 64 * NP; NP even, divides n_head / n_kv.
// ---------------------------------------------------------------------------
template <int NP>
__device__ __forceinline__ void qsa_kgm_impl(const float *q, const KvArgs &kv, float *out, int n_head, int n_kv, int q_stride,
                                             const int *pos, int n_tok, float scale, int h0, const uint32_t *vis, int vis_words) {
    static_assert(NP % 2 == 0, "qsa_kgm: head pairs");
    const int tb = kv.tab0;
    __shared__ float8 Sx[2][NP * 2][32];
    __shared__ half8 Pb[2][NP][2][32];  // [tile parity][head of the block][key half][lane]
    __shared__ float Ab[2][NP][32];     // [tile parity][head of the block][lane]: alpha of that tile
    __shared__ float Lb[NP][32];        // final l per head
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int w = wid & 1;
    const int hl = wid >> 1;
    const int pr = wid >> 2, qd = wid & 3;
    const int jo = hl & 1;
    const int h = blockIdx.y * NP + hl + h0;
    const int q0 = blockIdx.x * 16;
    const int kvh = h / (n_head / n_kv);
    const int pos0 = pos[0];
    const int my_q = q0 + lane % 16;
    const int my_qc = min(my_q, n_tok - 1);
    const uint32_t *vrow = vis + (size_t)my_qc * vis_words;
    half8 qf[FA_D / 16];
    {
        const float *qr = q + ((size_t)my_qc * n_head + h) * q_stride;
#pragma unroll
        for (int st = 0; st < FA_D / 16; ++st) {
            const float4 a = *(const float4 *)(qr + 16 * st + 8 * (lane / 16));
            const float4 b = *(const float4 *)(qr + 16 * st + 8 * (lane / 16) + 4);
            qf[st] = (half8){(_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                             (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
        }
    }
    constexpr int DQT = FA_D / 64;
    float8 o[2][DQT];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int dt = 0; dt < DQT; ++dt) o[j][dt] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.f;
    const int n_keys = pos0 + min(q0 + 16, n_tok);
    const _Float16 *Kc = (const _Float16 *)kv.k + (size_t)kvh * FA_D;
    const int rs = n_kv * FA_D;
    const int krow = w * 16 + lane % 16;
    const int kcol = 8 * (lane / 16);
    const float cexp = scale * 1.44269504088896340736f;
    const _Float16 *Vc = (const _Float16 *)kv.v + (size_t)kvh * FA_D;
    const int vkey = 8 * (lane / 16) + (lane % 8);
    const int vdim = qd * (FA_D / 4) + 8 * ((lane >> 3) & 1);
    int kp = -1;
    auto pv = [&](int K0, int PB) {
        const int dl_ = kv_delta(kv, tb, K0);
        half8 pt2[2][2];
        float al[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            pt2[j][0] = Pb[PB][pr * 2 + j][0][lane];
            pt2[j][1] = Pb[PB][pr * 2 + j][1][lane];
            al[j] = Ab[PB][pr * 2 + j][lane];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (__builtin_amdgcn_ballot_w32(al[j] != 1.f)) {
#pragma unroll
                for (int dt = 0; dt < DQT; ++dt)
#pragma unroll
                    for (int v = 0; v < 8; ++v) o[j][dt][v] *= al[j];
            }
        const _Float16 *vb0 = Vc + (size_t)(min(K0 + vkey, n_keys - 1) + dl_) * rs + vdim;
        const _Float16 *vb1 = Vc + (size_t)(min(K0 + 16 + vkey, n_keys - 1) + dl_) * rs + vdim;
#pragma unroll
        for (int dt = 0; dt < DQT; ++dt) {
            const half8 a0 = kg_ld_tr(vb0 + dt * 16);
            const half8 a1 = kg_ld_tr(vb1 + dt * 16);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                o[j][dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, pt2[j][0], o[j][dt]);
                o[j][dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, pt2[j][1], o[j][dt]);
            }
        }
    };
    int par = 0;
    for (int k0 = 0; k0 < n_keys; k0 += FA_K) {
        const uint32_t wq = my_q < n_tok ? vrow[k0 / 32] : 0u;
        if (__builtin_amdgcn_ballot_w32(wq != 0u) == 0) continue;  // no row of the block sees a key of this tile
        const int dl = kv_delta(kv, tb, k0);
        float8 own = (float8){0, 0, 0, 0, 0, 0, 0, 0};
        {
            const _Float16 *kr = Kc + (size_t)(min(k0 + krow, n_keys - 1) + dl) * rs + kcol;
#pragma unroll
            for (int st = 0; st < FA_D / 16; ++st) {
                const half8 a = *(const half8 *)(kr + 16 * st);
                own = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, qf[st], own);
            }
        }
        Sx[par][wid][lane] = own;
        __syncthreads();  // publishes S^T of this tile and P^T / alpha of the previous processed one
        if (kp >= 0) pv(kp, par ^ 1);
        float8 sc[FA_K / 16];
        sc[0] = Sx[par][wid & ~1][lane];
        sc[1] = Sx[par][wid | 1][lane];
        float mx = -INFINITY;
#pragma unroll
        for (int kt = 0; kt < FA_K / 16; ++kt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int bit = kt * 16 + 8 * (lane / 16) + v;
                const float x = ((wq >> bit) & 1u) ? sc[kt][v] : -INFINITY;
                sc[kt][v] = x;
                mx = fmaxf(mx, x);
            }
        mx = fmaxf(mx, __shfl_xor(mx, 16, WARP));
        const float m_new = fmaxf(m, mx);
        const float alpha = m == -INFINITY ? 1.f : __builtin_amdgcn_exp2f((m - m_new) * cexp);
        const float mref = m_new == -INFINITY ? 0.f : m_new;
        float rsum = 0.f;
        half8 pt[FA_K / 16];
#pragma unroll
        for (int kt = 0; kt < FA_K / 16; ++kt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float p = __builtin_amdgcn_exp2f((sc[kt][v] - mref) * cexp);
                rsum += p;
                pt[kt][v] = (_Float16)p;
            }
        rsum += __shfl_xor(rsum, 16, WARP);
        l = l * alpha + rsum;
        m = m_new;
        if (w == 0) {
            Pb[par][hl][0][lane] = pt[0];
            Pb[par][hl][1][lane] = pt[1];
            Ab[par][hl][lane] = alpha;
        }
        kp = k0;
        par ^= 1;
    }
    if (w == 0) Lb[hl][lane] = l;
    __syncthreads();  // the last tile's P^T / alpha and every head's l
    if (kp >= 0) pv(kp, par ^ 1);
    if (my_q >= n_tok) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int hj = blockIdx.y * NP + pr * 2 + j + h0;
        const float lj = j == jo ? l : Lb[pr * 2 + j][lane];
        const float inv = 1.f / lj;
        const float *gate = q + ((size_t)my_q * n_head + hj) * q_stride + FA_D;
        float *orow = out + (size_t)my_q * n_head * FA_D + (size_t)hj * FA_D;
#pragma unroll
        for (int dt = 0; dt < DQT; ++dt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int d = qd * (FA_D / 4) + dt * 16 + 8 * (lane / 16) + v;
                orow[d] = o[j][dt][v] * inv / (1.f + __expf(-gate[d]));
            }
    }
}
#define QSA_KGM_ENTRY(NAME, NP)                                                                                          \
    extern "C" __global__ void __launch_bounds__(64 * NP) __attribute__((amdgpu_waves_per_eu(6)))                        \
        NAME(const float *q, KvArgs kv, float *out, int n_head, int n_kv, int q_stride, const int *pos, int n_tok,         \
             float scale, int h0, const uint32_t *vis, int vis_words) {                                                  \
        qsa_kgm_impl<NP>(q, kv, out, n_head, n_kv, q_stride, pos, n_tok, scale, h0, vis, vis_words);                     \
    }
QSA_KGM_ENTRY(qsa_kgm4, 4)
QSA_KGM_ENTRY(qsa_kgm2, 2)
#undef QSA_KGM_ENTRY
