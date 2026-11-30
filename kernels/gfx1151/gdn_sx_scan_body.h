// WHIRL device code (gfx1151 set): the GDN-8S chunk scan body, included twice - by gdn_strix.hip as gdn_sx_scan (the shipped
// kernel, plain stores) and by gdn_strix_nt.hip (included LAST in whirl_kernels_gfx1151.hip: no existing kernel moves) as
// gdn_sx_scan_nt (v0252-gemm8s3, PLAN V1-53, WHIRL_GDN_SX_NT=1: the out stores with the non-temporal hint, same arithmetic,
// same bits). The includer defines GDN_SX_SCAN_NAME and GDN_SX_OUT_STORE(ptr, value) and has GDN_SX_CL, GDNC_WMMA and the
// gdnc_* helpers of gdn_strix.hip in scope. Not self-contained, no include guard (on purpose: two instantiations).
// SPDX-License-Identifier: Apache-2.0 (strix-llama.cpp-derived body: MIT, see gdn_strix.hip)
extern "C" __global__ void __launch_bounds__(256, 6)
GDN_SX_SCAN_NAME(const _Float16 * __restrict__ Qh, const _Float16 * __restrict__ Kh, const _Float16 * __restrict__ Vh,
        const float * __restrict__ curr_state, float * __restrict__ dst, float * __restrict__ state,
        const _Float16 * __restrict__ Tb, const _Float16 * __restrict__ Pb, const float2 * __restrict__ Gb,
        const int H, const int Hk, const int n_tokens, const int nch, const float scale,
        const float * __restrict__ on_w, const float * __restrict__ on_z, float * __restrict__ on_out, uint16_t * __restrict__ on_out16,
        const float on_eps, const bool on_silu) {
    constexpr int CL = GDN_SX_CL;
    constexpr int NT  = CL / 16;
    constexpr int SQ  = 136;
    constexpr int ST  = CL + 8;
    constexpr int NQK = CL * 32 / 256;            // 4-half groups of q (and of k) per thread per chunk
    constexpr int NTP = 2 * CL * CL / 8 / 256;         // uint4 of T'/P per thread per chunk
    static_assert(NTP * 256 == 2 * CL * CL / 8, "T'/P staging must divide evenly");
    __shared__ __align__(16) _Float16 Qs[CL * SQ];
    __shared__ __align__(16) _Float16 Ks[CL * SQ];
    __shared__ __align__(16) _Float16 KTs[128 * ST];
    __shared__ __align__(16) _Float16 Ts[CL * ST];
    __shared__ __align__(16) _Float16 Ps[CL * ST];
    __shared__ float2 Gs[CL];
    __shared__ float  red[CL][9];   // fused gated norm: per-row partial sums of squares of the 8 waves
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int hk = h % Hk;
    const int cl = lane & 15, rh = lane >> 4, col = wave * 16 + cl;

    const float * s_in = curr_state + (int64_t) h * 128 * 128;
    gdnc_v8f S[8];
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) S[it][e] = s_in[(it * 16 + 2 * e + rh) * 128 + col];

    const _Float16 * kh = Kh + (int64_t) hk * n_tokens * 128;   // prep's fp16 rows: normalized q / k, v
    const _Float16 * qh = Qh + (int64_t) hk * n_tokens * 128;
    const _Float16 * vh = Vh + (int64_t) h * n_tokens * 128 + col;

    uint2 pk[NQK], pq[NQK];
    uint4  ptp[NTP];
    float2 pg = make_float2(0.0f, 0.0f);
    float  pv[NT][8];
    float  pz[NT][8];   // fused output norm: the gate z of this lane's rows / column, prefetched with v
    const float * zh = on_z ? on_z + (int64_t) h * 128 + col : nullptr;
    auto prefetch = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
            const int64_t o = (int64_t) min(t0 + r, n_tokens - 1) * 128 + i;
            pk[j] = *(const uint2 *) (kh + o);
            pq[j] = *(const uint2 *) (qh + o);
        }
        const _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
        const _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            // 2 CL^2 / 8 is a multiple of 256 for CL = 32 / 64: no guard (a divergent guard forces vmcnt(0) at the join)
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8);
            ptp[j] = *(const uint4 *) ((idx < CL * CL / 8 ? Tp : Pp) + w * 8);
        }
        pg = Gb[((int64_t) h * nch + ch) * CL + (tid % CL)];
    };
    // v / z of a chunk: issued right after the previous chunk consumed its own (one register copy each)
    auto prefetch_v = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pv[rt][e] = (float) vh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * 128];
    };
    auto prefetch_z = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pz[rt][e] = zh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * H * 128];
    };
    prefetch(0);
    prefetch_v(0);
    if (zh) prefetch_z(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int t0 = ch * CL;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
            *(uint2 *) (Ks + r * SQ + i) = pk[j];
            *(uint2 *) (Qs + r * SQ + i) = pq[j];
            _Float16 kk4[4];
            __builtin_memcpy(kk4, &pk[j], 8);
            KTs[(i + 0) * ST + r] = kk4[0]; KTs[(i + 1) * ST + r] = kk4[1];
            KTs[(i + 2) * ST + r] = kk4[2]; KTs[(i + 3) * ST + r] = kk4[3];
        }
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8), r = w / (CL / 8), c8 = (w % (CL / 8)) * 8;
            *(uint4 *) ((idx < CL * CL / 8 ? Ts : Ps) + r * ST + c8) = ptp[j];
        }
        if (tid < CL) Gs[tid] = pg;
        __syncthreads();
        // unconditional (clamped): a branch here makes the compiler drain the prefetch before the compute
        prefetch(min(ch + 1, nch - 1));

        // K S0, Q S0
        gdnc_v8f ks[NT], qs[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) { ks[rt] = gdnc_v8f{}; qs[rt] = gdnc_v8f{}; }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const gdnc_v16h sb = gdnc_acc_to_frag(S[it], lane);
#pragma unroll
            for (int rt = 0; rt < NT; ++rt) {
                ks[rt] = GDNC_WMMA(gdnc_frag(Ks, SQ, rt * 16, it * 16, lane), sb, ks[rt]);
                qs[rt] = GDNC_WMMA(gdnc_frag(Qs, SQ, rt * 16, it * 16, lane), sb, qs[rt]);
            }
        }
        // U = T' (V - diag(e^G) K S0)
        gdnc_v16h YB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f y;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] = fmaf(-Gs[rt * 16 + 2 * e + rh].x, ks[rt][e], pv[rt][e]);
            YB[rt] = gdnc_acc_to_frag(y, lane);
        }
        prefetch_v(min(ch + 1, nch - 1));
        gdnc_v8f U[NT];
        gdnc_v16h UB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f u = {};
#pragma unroll
            for (int st = 0; st <= rt; ++st) u = GDNC_WMMA(gdnc_frag(Ts, ST, rt * 16, st * 16, lane), YB[st], u);
            U[rt]  = u;
            UB[rt] = gdnc_acc_to_frag(u, lane);
        }
        // S1 = e^{G_L} S0 + K^T diag(e^{G_L - G}) U
        gdnc_v16h UB2[NT];
#pragma unroll
        for (int st = 0; st < NT; ++st) {
            gdnc_v8f u;
#pragma unroll
            for (int e = 0; e < 8; ++e) u[e] = U[st][e] * Gs[st * 16 + 2 * e + rh].y;
            UB2[st] = gdnc_acc_to_frag(u, lane);
        }
        const float eGL = Gs[CL - 1].x;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            gdnc_v8f acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = S[it][e] * eGL;
#pragma unroll
            for (int st = 0; st < NT; ++st) acc = GDNC_WMMA(gdnc_frag(KTs, ST, it * 16, st * 16, lane), UB2[st], acc);
            S[it] = acc;
        }
        // O = scale diag(e^G) Q S0 + P U
        gdnc_v8f O[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f o;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = qs[rt][e] * (Gs[rt * 16 + 2 * e + rh].x * scale);
#pragma unroll
            for (int st = 0; st <= rt; ++st) o = GDNC_WMMA(gdnc_frag(Ps, ST, rt * 16, st * 16, lane), UB[st], o);
            O[rt] = o;
        }
        if (on_z == nullptr) {
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = t0 + rt * 16 + 2 * e + rh;
                    if (t < n_tokens) GDN_SX_OUT_STORE(dst + ((int64_t) t * H + h) * 128 + col, O[rt][e]);
                }
        } else {
            // fused gated RMS norm (rms_rows_f32<1/2>): v = rsqrt(mean(o^2) + eps) * o * w * sigmoid(z), or silu(z) * ...
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float p = O[rt][e] * O[rt][e];
                    p += __shfl_xor(p, 1, 32); p += __shfl_xor(p, 2, 32); p += __shfl_xor(p, 4, 32); p += __shfl_xor(p, 8, 32);
                    if (cl == 0) red[rt * 16 + 2 * e + rh][wave] = p;
                }
            __syncthreads();
            const float wc = on_w[col];
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = rt * 16 + 2 * e + rh, t = t0 + r;
                    float ss = 0.0f;
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) ss += red[r][w8];
                    if (t < n_tokens) {
                        const int64_t oi = ((int64_t) t * H + h) * 128 + col;
                        const float sc = rsqrtf(ss / 128.0f + on_eps);
                        const float t  = sc * O[rt][e] * wc;
                        const float v  = on_silu ? ggml_cuda_op_silu_single(pz[rt][e]) * t : t * (1.0f / (1.0f + expf(-pz[rt][e])));
                        if (on_out) on_out[oi] = v;
                        if (on_out16) on_out16[oi] = ggml_cuda_f32_to_bf16_rne(v);
                    }
                }
            prefetch_z(min(ch + 1, nch - 1));
        }
    }

    float * s_out = state + (int64_t) h * 128 * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_out[(it * 16 + 2 * e + rh) * 128 + col] = S[it][e];
}
