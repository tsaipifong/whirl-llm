// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-8shcup (PLAN V1-169) hc_up_gmv_q8_0 / hc_up_gmv_q8_0h, the gfx1201
// hc_up_gm2v_q8_0 epilogue ported to gfx1151 on the 128-token tile of hc_up_gm2b_q8_0 (WHIRL_HC_UPEPI, forward/hc.cpp; in place of
// hc_up_gm_q8_0 (gemm_hcup.hip) / hc_up_gm_q8_0h (gemm_hcuph.hip)). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves). Family kernels.gemm
// (gemm helpers dec_group_h / ld_frag16 / WMMA16 / CROW; hcr_gate_mean of kernels/shared/hc_rows.h from hc_rows.hip earlier in the
// translation unit - no #include, no new include edge).
//
// Block: 64 e x 4 streams (256 weight rows) x 128 tokens, BK 64; wave w owns e group w % 4 with the 4 stream row tiles x 4 token
// tiles (hc_up_gm2_body<4> of gemm_hcup2.hip, the same LDS tiles and WMMA chain over k from 0 in steps of 16 per output tile as
// hc_up_gm_q8_0, so gate is bit for bit the same). Epilogue: per token group p (32 tokens) the gates are staged in the As space
// ([4][32][68] f32), then 16 threads per token row read xn as float4 (f16 xn: 8 bytes) and write out as float4: 256 contiguous
// bytes per row and stream; every element is the same hcr_gate_mean on the same four values in the same s order. Output equals
// hc_up_gm_q8_0's (_h: hc_up_gm_q8_0h's) bit for bit, in every mode (hcbench8: all values SAME, max abs 0).
// Why not hc_up_gm_q8_0's own 16-e tile with a float4 epilogue (bench-only hc_up_gm16v* below): on the 8060S that was 1.43-1.48x
// slower (more 32 KB-apart xn rows in flight per wave); xn issued before the last k step was slower too (the barrier's
// s_waitcnt vmcnt(0) stalls it), so xn is read after the staging here.
// Requires ncols % 64 == 0, E % 64 == 0, xn / out 16-byte aligned (_h: xn 8-byte aligned). grid (E / 64, ceil(n / 128)), block 256.
typedef _Float16 hcv_half4 __attribute__((ext_vector_type(4)));

template <typename XT>
__device__ __forceinline__ float4 hcv_load_xn4(const XT *__restrict__ p);
template <>
__device__ __forceinline__ float4 hcv_load_xn4<float>(const float *__restrict__ p) {
    return *(const float4 *)p;
}
template <>
__device__ __forceinline__ float4 hcv_load_xn4<_Float16>(const _Float16 *__restrict__ p) {
    const hcv_half4 h = *(const hcv_half4 *)p;
    return make_float4((float)h[0], (float)h[1], (float)h[2], (float)h[3]);
}

template <int TT, bool EARLY, typename XT>
__device__ __forceinline__ void hc_up_gmv_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                                 const XT *__restrict__ xn, float *__restrict__ out, int ncols, int E, int n_tok,
                                                 int hc) {
    constexpr int HCN = 4, EB = 64, BM = HCN * EB, BN = 2 * 16 * TT, BK = 64, LD = BK + 8, GPR = BK / 8;
    constexpr int GR = 32, GLD = EB + 4;
    static_assert(HCN * GR * GLD * 4 <= BM * LD * 2, "gate stage must fit in As");
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;
    const int er = threadIdx.x / 16, ec = (threadIdx.x % 16) * 4;
    float8 acc[HCN][TT];
#pragma unroll
    for (int s = 0; s < HCN; ++s)
#pragma unroll
        for (int p = 0; p < TT; ++p) acc[s][p] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float4 xa[2][HCN];
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if (EARLY && k0 + BK >= ncols) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int t = t0 + (q * TT) * 16 + er;
#pragma unroll
                for (int s = 0; s < HCN; ++s)
                    xa[q][s] = t < n_tok ? hcv_load_xn4<XT>(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec) : z4;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < BM * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            const size_t wrow = (size_t)(r / EB) * E + e0 + (r % EB);
            *(half8 *)&As[r][gg * 8] = dec_group_h<QT_Q8_0>(W + wrow * row_bytes, k0 / 8 + gg);
        }
        for (int i = threadIdx.x; i < BN * GPR; i += 256) {
            const int t = i / GPR, gg = i % GPR;
            half8 h;
            if (t0 + t < n_tok) {
                h = *(const half8 *)(X + (size_t)(t0 + t) * ncols + k0 + gg * 8);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = (_Float16)0.f;
            }
            *(half8 *)&Bs[t][gg * 8] = h;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            half16 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = ld_frag16(&Bs[(tg + p) * 16 + lane % 16][kk]);
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half16 a = ld_frag16(&As[s * EB + eg * 16 + lane % 16][kk]);
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = WMMA16(a, b[p], acc[s][p]);
            }
        }
    }
    float *G = (float *)&As[0][0];  // [HCN][GR][GLD]
    const int gr = (wid / 4) * 16 + lane % 16;
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        __syncthreads();
#pragma unroll
        for (int s = 0; s < HCN; ++s)
#pragma unroll
            for (int v = 0; v < 8; ++v) G[(s * GR + gr) * GLD + eg * 16 + CROW(lane, v)] = acc[s][p][v];
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = t0 + (q * TT + p) * 16 + er;
            if (t >= n_tok) continue;
            float4 xs4[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                if (EARLY && p == 0) xs4[s] = xa[q][s];
                else xs4[s] = hcv_load_xn4<XT>(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec);
            }
            float4 gs[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) gs[s] = *(const float4 *)(G + (s * GR + q * 16 + er) * GLD + ec);
            float r4[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float xv[HCN], gv[HCN];
#pragma unroll
                for (int s = 0; s < HCN; ++s) {
                    xv[s] = c == 0 ? xs4[s].x : c == 1 ? xs4[s].y : c == 2 ? xs4[s].z : xs4[s].w;
                    gv[s] = c == 0 ? gs[s].x : c == 1 ? gs[s].y : c == 2 ? gs[s].z : gs[s].w;
                }
                r4[c] = hcr_gate_mean(xv, gv, hc, 1, 0);
            }
            *(float4 *)(out + (size_t)t * E + e0 + ec) = make_float4(r4[0], r4[1], r4[2], r4[3]);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gmv_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmv_body<4, false, float>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}

extern "C" __global__ void __launch_bounds__(256)
    hc_up_gmv_q8_0h(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmv_body<4, false, _Float16>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}

// v0252-qwen4-8shcupo (PLAN V1-175; WHIRL_HC_UPOCC8S): hc_up_gmv_q8_0h with a smaller LDS footprint so more workgroups fit a
// WGP (128 KB LDS). hc_up_gmv_q8_0h: As [256][72] + Bs [128][72] f16 = 55296 B -> 2 workgroups per WGP (4 waves / SIMD, 25 %).
// Here BK 32 (As [256][40] + Bs [128][40] = 30720 B) and the gate stage G [4][32][64] f32 = 32768 B shares the same buffer;
// SWZ: G's column is XORed with 4 x (row % 16) (a permutation of the 16 float4 slots of a row, so the float4 reads stay contiguous
// and the 16 rows a wave writes per column land in different banks without the +4 padding). Same block (64 e x 4 streams x 128
// tokens), same waves (8; wave w: e group w % 4, 4 stream row tiles x 4 token tiles), the same WMMA chain over k from 0 in steps of
// 16 per output tile (BK only moves where the barriers fall), the same hcr_gate_mean on the same four values: bit for bit
// hc_up_gmv_q8_0h. NV: amdgpu_num_vgpr cap (256 = none; 192 lets 4 workgroups fit by VGPR as well; amdgpu_waves_per_eu(8)
// was not honored: 196 VGPRs).
template <int BK, bool SWZ, typename XT>
__device__ __forceinline__ void hc_up_gmo_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                               const XT *__restrict__ xn, float *__restrict__ out, int ncols, int E, int n_tok,
                                               int hc) {
    constexpr int TT = 4, HCN = 4, EB = 64, BM = HCN * EB, BN = 2 * 16 * TT, LD = BK + 8, GPR = BK / 8;
    constexpr int GR = 32, GLD = SWZ ? EB : EB + 4;
    constexpr int AB = (BM + BN) * LD * 2, GB = HCN * GR * GLD * 4, SB = AB > GB ? AB : GB;
    __shared__ __attribute__((aligned(16))) unsigned char smem[SB];
    _Float16(*As)[LD] = (_Float16(*)[LD])smem;
    _Float16(*Bs)[LD] = (_Float16(*)[LD])(smem + BM * LD * 2);
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EB, t0 = blockIdx.y * BN;
    const int eg = wid % 4, tg = (wid / 4) * TT;
    const int er = threadIdx.x / 16, ec = (threadIdx.x % 16) * 4;
    float8 acc[HCN][TT];
#pragma unroll
    for (int s = 0; s < HCN; ++s)
#pragma unroll
        for (int p = 0; p < TT; ++p) acc[s][p] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        __syncthreads();
        for (int i = threadIdx.x; i < BM * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            const size_t wrow = (size_t)(r / EB) * E + e0 + (r % EB);
            *(half8 *)&As[r][gg * 8] = dec_group_h<QT_Q8_0>(W + wrow * row_bytes, k0 / 8 + gg);
        }
        for (int i = threadIdx.x; i < BN * GPR; i += 256) {
            const int t = i / GPR, gg = i % GPR;
            half8 h;
            if (t0 + t < n_tok) {
                h = *(const half8 *)(X + (size_t)(t0 + t) * ncols + k0 + gg * 8);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = (_Float16)0.f;
            }
            *(half8 *)&Bs[t][gg * 8] = h;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            half16 b[TT];
#pragma unroll
            for (int p = 0; p < TT; ++p) b[p] = ld_frag16(&Bs[(tg + p) * 16 + lane % 16][kk]);
#pragma unroll
            for (int s = 0; s < HCN; ++s) {
                const half16 a = ld_frag16(&As[s * EB + eg * 16 + lane % 16][kk]);
#pragma unroll
                for (int p = 0; p < TT; ++p) acc[s][p] = WMMA16(a, b[p], acc[s][p]);
            }
        }
    }
    float *G = (float *)smem;  // [HCN][GR][GLD], column swizzled when SWZ
    const int gr = (wid / 4) * 16 + lane % 16;
#pragma unroll
    for (int p = 0; p < TT; ++p) {
        __syncthreads();
#pragma unroll
        for (int s = 0; s < HCN; ++s)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int c = eg * 16 + CROW(lane, v);
                G[(s * GR + gr) * GLD + (SWZ ? c ^ ((gr & 15) << 2) : c)] = acc[s][p][v];
            }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = t0 + (q * TT + p) * 16 + er;
            if (t >= n_tok) continue;
            float4 xs4[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) xs4[s] = hcv_load_xn4<XT>(xn + (size_t)t * HCN * E + (size_t)s * E + e0 + ec);
            const int grow = q * 16 + er;
            const int gc = SWZ ? ec ^ ((grow & 15) << 2) : ec;
            float4 gs[HCN];
#pragma unroll
            for (int s = 0; s < HCN; ++s) gs[s] = *(const float4 *)(G + (s * GR + grow) * GLD + gc);
            float r4[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float xv[HCN], gv[HCN];
#pragma unroll
                for (int s = 0; s < HCN; ++s) {
                    xv[s] = c == 0 ? xs4[s].x : c == 1 ? xs4[s].y : c == 2 ? xs4[s].z : xs4[s].w;
                    gv[s] = c == 0 ? gs[s].x : c == 1 ? gs[s].y : c == 2 ? gs[s].z : gs[s].w;
                }
                r4[c] = hcr_gate_mean(xv, gv, hc, 1, 0);
            }
            *(float4 *)(out + (size_t)t * E + e0 + ec) = make_float4(r4[0], r4[1], r4[2], r4[3]);
        }
    }
}
#define HC_UPO_K(NAME, BK, SWZ, NV)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(NV)))                                   \
        NAME(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,  \
             float *__restrict__ out, int ncols, int E, int n_tok, int hc) {                                                     \
        hc_up_gmo_body<BK, SWZ, _Float16>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);                                         \
    }
// o1: BK 32, swizzled G (32768 B LDS: 4 workgroups by LDS); o2: o1 capped at 192 VGPRs (8 waves / SIMD); o3: BK 32,
// padded G (34816 B: 3 workgroups); o4: BK 64, swizzled G (55296 B, LDS as today: control for the swizzle / union alone)
HC_UPO_K(hc_up_gmo1_q8_0h, 32, true, 256)
HC_UPO_K(hc_up_gmo2_q8_0h, 32, true, 192)
HC_UPO_K(hc_up_gmo3_q8_0h, 32, false, 256)
HC_UPO_K(hc_up_gmo4_q8_0h, 64, true, 256)

#if defined(HCV_BENCH_VARIANTS)  // v0252-qwen4-8shcup microbenchmark only (scratch/qwen4_8shcup/mini_tu.hip): the arms that lost or
// were not chosen on the 8060S (bench_8s_n*.v*.txt): hc_up_gm_q8_0's 16-e tile with a float4 epilogue (gm16v: xn early, gm16vl: late,
// gmp: scalar layout, xn early) and the 64-token staged epilogue (gm2v8 late / gm2v8e early / gm2v8h)
template <typename XT, bool EARLY = true>
__device__ __forceinline__ void hc_up_gm16v_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                               const XT *__restrict__ xn, float *__restrict__ out, int ncols, int E, int n_tok,
                                               int hc) {
    constexpr int HCN = 4, BM = 64, BN = 64, BK = 64, LD = BK + 8, GPR = BK / 8, EJ = BM / HCN;
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    __shared__ float Cs[BN][BM + 1];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EJ, t0 = blockIdx.y * BN;
    const int et = threadIdx.x / 4, ec = (threadIdx.x % 4) * 4;  // epilogue: token row et, e ec .. ec + 3
    const bool tok_ok = t0 + et < n_tok;
    float8 acc[2];
    acc[0] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float4 xv4[HCN];
    const int mi = wid % HCN;  // the stream of this wave's row tile
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if (EARLY && k0 + BK >= ncols) {  // last k step: issue the epilogue's xn now (no dependence on the GEMM)
            const size_t base = (size_t)(t0 + et) * HCN * E + e0 + ec;
#pragma unroll
            for (int s = 0; s < HCN; ++s) xv4[s] = tok_ok ? hcv_load_xn4<XT>(xn + base + (size_t)s * E) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < BM * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            const size_t wrow = (size_t)(r / EJ) * E + e0 + (r % EJ);
            *(half8 *)&As[r][gg * 8] = dec_group_h<QT_Q8_0>(W + wrow * row_bytes, k0 / 8 + gg);
        }
        for (int i = threadIdx.x; i < BN * GPR; i += 256) {
            const int t = i / GPR, gg = i % GPR;
            half8 h;
            if (t0 + t < n_tok) {
                h = *(const half8 *)(X + (size_t)(t0 + t) * ncols + k0 + gg * 8);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = (_Float16)0.f;
            }
            *(half8 *)&Bs[t][gg * 8] = h;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const half16 a = ld_frag16(&As[mi * 16 + lane % 16][kk]);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ni = (wid / HCN) * 2 + p;
                const half16 b = ld_frag16(&Bs[ni * 16 + lane % 16][kk]);
                acc[p] = WMMA16(a, b, acc[p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int ni = (wid / HCN) * 2 + p;
#pragma unroll
        for (int v = 0; v < 8; ++v) Cs[ni * 16 + lane % 16][mi * 16 + CROW(lane, v)] = acc[p][v];
    }
    __syncthreads();
    if (!tok_ok) return;
    if (!EARLY) {
        const size_t base = (size_t)(t0 + et) * HCN * E + e0 + ec;
#pragma unroll
        for (int s = 0; s < HCN; ++s) xv4[s] = hcv_load_xn4<XT>(xn + base + (size_t)s * E);
    }
    float r4[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float xv[HCN], gv[HCN];
#pragma unroll
        for (int s = 0; s < HCN; ++s) {
            xv[s] = c == 0 ? xv4[s].x : c == 1 ? xv4[s].y : c == 2 ? xv4[s].z : xv4[s].w;
            gv[s] = Cs[et][s * EJ + ec + c];
        }
        // hc (= 4) as a runtime value, as in hc_up_gm_q8_0 (a constant trip count changes how the mean folds)
        r4[c] = hcr_gate_mean(xv, gv, hc, 1, 0);
    }
    *(float4 *)(out + (size_t)(t0 + et) * E + e0 + ec) = make_float4(r4[0], r4[1], r4[2], r4[3]);
}

extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm16v_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gm16v_body<float>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}

extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm16v_q8_0h(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gm16v_body<_Float16>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm16vl_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gm16v_body<float, false>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm16vl_q8_0h(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,
                     float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gm16v_body<_Float16, false>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}

// hc_up_gm_q8_0's own epilogue layout (scalar, 16 lanes x 64 B,
// four passes) with all 16 xn values of a thread issued before the last k step (no float4)
template <typename XT>
__device__ __forceinline__ void hc_up_gmp_body(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X,
                                               const XT *__restrict__ xn, float *__restrict__ out, int ncols, int E, int n_tok,
                                               int hc) {
    constexpr int HCN = 4, BM = 64, BN = 64, BK = 64, LD = BK + 8, GPR = BK / 8, EJ = BM / HCN, NP = BN * EJ / 256;
    __shared__ _Float16 As[BM][LD];
    __shared__ _Float16 Bs[BN][LD];
    __shared__ float Cs[BN][BM + 1];
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    const int e0 = blockIdx.x * EJ, t0 = blockIdx.y * BN;
    float8 acc[2];
    acc[0] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = (float8){0, 0, 0, 0, 0, 0, 0, 0};
    float xq[NP][HCN];
    const int mi = wid % HCN;
    for (int k0 = 0; k0 < ncols; k0 += BK) {
        if (k0 + BK >= ncols) {
#pragma unroll
            for (int q = 0; q < NP; ++q) {
                const int i = threadIdx.x + q * 256, t = i / EJ, j = i % EJ;
                const size_t base = (size_t)(t0 + t) * HCN * E + e0 + j;
#pragma unroll
                for (int s = 0; s < HCN; ++s) xq[q][s] = t0 + t < n_tok ? (float)xn[base + (size_t)s * E] : 0.f;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < BM * GPR; i += 256) {
            const int r = i / GPR, gg = i % GPR;
            const size_t wrow = (size_t)(r / EJ) * E + e0 + (r % EJ);
            *(half8 *)&As[r][gg * 8] = dec_group_h<QT_Q8_0>(W + wrow * row_bytes, k0 / 8 + gg);
        }
        for (int i = threadIdx.x; i < BN * GPR; i += 256) {
            const int t = i / GPR, gg = i % GPR;
            half8 h;
            if (t0 + t < n_tok) {
                h = *(const half8 *)(X + (size_t)(t0 + t) * ncols + k0 + gg * 8);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) h[e] = (_Float16)0.f;
            }
            *(half8 *)&Bs[t][gg * 8] = h;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const half16 a = ld_frag16(&As[mi * 16 + lane % 16][kk]);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ni = (wid / HCN) * 2 + p;
                const half16 b = ld_frag16(&Bs[ni * 16 + lane % 16][kk]);
                acc[p] = WMMA16(a, b, acc[p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int ni = (wid / HCN) * 2 + p;
#pragma unroll
        for (int v = 0; v < 8; ++v) Cs[ni * 16 + lane % 16][mi * 16 + CROW(lane, v)] = acc[p][v];
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NP; ++q) {
        const int i = threadIdx.x + q * 256, t = i / EJ, j = i % EJ;
        if (t0 + t >= n_tok) continue;
        float gv[HCN];
#pragma unroll
        for (int s = 0; s < HCN; ++s) gv[s] = Cs[t][s * EJ + j];
        out[(size_t)(t0 + t) * E + e0 + j] = hcr_gate_mean(xq[q], gv, hc, 1, 0);
    }
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gmp_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                   float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmp_body<float>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gmp_q8_0h(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,
                    float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmp_body<_Float16>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}

// the 64-token staged epilogue (hc_up_gmv_body<2, ...>): hc_up_gm2v8 0.9668-0.9745 of hc_up_gm_q8_0, early xn 1.016
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2v8_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                     float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmv_body<2, false, float>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2v8e_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const float *__restrict__ xn,
                      float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmv_body<2, true, float>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
extern "C" __global__ void __launch_bounds__(256)
    hc_up_gm2v8h_q8_0(const uint8_t *__restrict__ W, uint64_t row_bytes, const _Float16 *__restrict__ X, const _Float16 *__restrict__ xn,
                      float *__restrict__ out, int ncols, int E, int n_tok, int hc) {
    hc_up_gmv_body<2, false, _Float16>(W, row_bytes, X, xn, out, ncols, E, n_tok, hc);
}
#endif
