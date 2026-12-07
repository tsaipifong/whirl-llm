// WHIRL v0252-qwen4-pledev (PLAN V1-175): the per-element math of the qwen4exp PLE n-gram injection kernels
// (kernels/shared/ple_rows_kernels.h: ple_gate_x, ple_conv_inject), shared by the device kernels and the host twins the unit
// tests run (tests/model/qwen4_ple_tests.inc testQwen4PleKernels). SPDX-License-Identifier: Apache-2.0
//
// Formulas = the CPU reference include/whirl/ple.h (llama.cpp b12969 src/models/qwen4exp.cpp build_ple), in the reference's
// operation order, sums sequential (no reduction tree), no fused multiply-add: the precise form must give the host
// reference's bits. The one function the two sides cannot share is exp (the host reference calls the C runtime's expf, the
// device has its own): pler_expf computes exp in double with IEEE operations only (Cody-Waite reduction, a degree-13
// polynomial, exact scaling) and rounds once to float; tests/model/qwen4_ple_tests.inc checks it against std::exp(float)
// on a sweep, and scratch/qwen4_ple/expchk checked every float of |x| in [2^-30, 200] (see the HANDOFF).
#pragma once

#if !defined(__HIP_DEVICE_COMPILE__)
#include <math.h>
#endif

#if defined(__HIP__) || defined(__HIPCC__)
#define PLER_HD __host__ __device__
#else
#define PLER_HD
#endif

// no contraction of a * b + c into one rounding, on either compiler (MSVC /fp:precise without /arch:AVX2 does not contract;
// clang device code would, by default)
#if defined(__clang__)
#define PLER_NOFMA _Pragma("clang fp contract(off)")
#else
#define PLER_NOFMA
#endif

#include "ple_exp_fix.h"

#if defined(__HIP_DEVICE_COMPILE__)
// '/' and sqrtf are correctly rounded in HIP device code by default (-fhip-fp32-correctly-rounded-divide-sqrt). Not the HIP
// "round-to-nearest" sqrt intrinsic: without OCML_BASIC_ROUNDED_OPERATIONS it is the OCML hardware sqrt (bare v_sqrt_f32, up
// to an ulp off; the 12-07 GPU bit-compare failed on both cards with it). testQwen4PleKernels rejects such intrinsics here.
#define PLER_DIV(a, b) ((a) / (b))
#define PLER_SQRT(a) sqrtf(a)
PLER_HD inline unsigned int pler_bits(float f) { return __float_as_uint(f); }
PLER_HD inline float pler_float(unsigned int u) { return __uint_as_float(u); }
#else
#include <string.h>
#define PLER_DIV(a, b) ((a) / (b))
#define PLER_SQRT(a) sqrtf(a)
inline unsigned int pler_bits(float f) { unsigned int u; memcpy(&u, &f, 4); return u; }
inline float pler_float(unsigned int u) { float f; memcpy(&f, &u, 4); return f; }
#endif

// exp(x) in double (before the one rounding to float), from IEEE double operations only (bit-identical on the host and the
// device); x finite with |x| <= 200.
PLER_HD inline double pler_exp_d(float xf) {
    PLER_NOFMA
    const double x = static_cast<double>(xf);
    const double inv_ln2 = 1.4426950408889634;
    const double ln2_hi = 6.93147180369123816490e-01;  // fdlibm: k * ln2_hi is exact for |k| < 2^20
    const double ln2_lo = 1.90821492927058770002e-10;
    const double kd = floor(x * inv_ln2 + 0.5);
    const double r = (x - kd * ln2_hi) - kd * ln2_lo;  // |r| <= 0.347
    // p = sum_{n=2..13} r^(n-2) / n!
    double p = 1.0 / 6227020800.0;     // 1/13!
    p = p * r + 1.0 / 479001600.0;     // 1/12!
    p = p * r + 1.0 / 39916800.0;      // 1/11!
    p = p * r + 1.0 / 3628800.0;       // 1/10!
    p = p * r + 1.0 / 362880.0;        // 1/9!
    p = p * r + 1.0 / 40320.0;         // 1/8!
    p = p * r + 1.0 / 5040.0;          // 1/7!
    p = p * r + 1.0 / 720.0;           // 1/6!
    p = p * r + 1.0 / 120.0;           // 1/5!
    p = p * r + 1.0 / 24.0;            // 1/4!
    p = p * r + 1.0 / 6.0;             // 1/3!
    p = p * r + 0.5;                   // 1/2!
    const double e = 1.0 + (r + (r * r) * p);
    return ldexp(e, static_cast<int>(kd));
}

// exp(x) correctly rounded to float (the double value rounded once).
PLER_HD inline float pler_expf_cr(float xf) {
    if (xf != xf) return xf;
    if (xf > 200.0f) return pler_float(0x7f800000u);  // +inf
    if (xf < -200.0f) return 0.0f;
    return static_cast<float>(pler_exp_d(xf));
}

// exp(x) as the Windows UCRT expf gives it: the correctly rounded value, one ulp lower (toward 0) at the PLER_EXP_FIX_N inputs
// of pler_exp_fix. Those inputs all lie within 5.9e-4 ulp of a rounding midpoint (scratch/qwen4_ple/expchk/expchk2.out), so the
// table is searched only when the double value is within 1e-3 ulp of a midpoint (about 0.05% of the inputs) or the result is
// below FLT_MIN.
PLER_HD inline float pler_expf(float xf) {
    PLER_NOFMA
    if (xf != xf) return xf;
    if (xf > 200.0f) return pler_float(0x7f800000u);
    if (xf < -200.0f) return 0.0f;
    const double e = pler_exp_d(xf);
    const float f = static_cast<float>(e);
    bool look;
    if (pler_bits(f) == 0x7f800000u) {
        look = false;  // inf
    } else if (f < 1.17549435e-38f || pler_bits(f) == 0x7f7fffffu) {
        look = true;   // denormal or zero result (x < -87.3), or FLT_MAX (no upper neighbour): always look up (rare)
    } else {
        const unsigned int b = pler_bits(f);
        const double fd = static_cast<double>(f);
        const double fu = static_cast<double>(pler_float(b + 1u));
        const double fl = static_cast<double>(pler_float(b - 1u));
        const double mu = (fd + fu) * 0.5, ml = (fd + fl) * 0.5;
        const double du = e > mu ? e - mu : mu - e, dl = e > ml ? e - ml : ml - e;
        const double dm = du < dl ? du : dl;
        look = dm < 1e-3 * (fu - fd);
    }
    if (!look) return f;
    const unsigned int xb = pler_bits(xf);
    int lo = 0, hi = PLER_EXP_FIX_N;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (pler_exp_fix[mid] < xb) lo = mid + 1; else hi = mid;
    }
    if (lo < PLER_EXP_FIX_N && pler_exp_fix[lo] == xb && f > 0.0f) return pler_float(pler_bits(f) - 1u);
    return f;
}

// the reference's hc::sigmoid / hc::silu
PLER_HD inline float pler_sigmoid(float v) { return PLER_DIV(1.0f, 1.0f + pler_expf(-v)); }
PLER_HD inline float pler_silu(float v) { return PLER_DIV(v, 1.0f + pler_expf(-v)); }

// one stream's sum of squares, sequential (hc::normGrouped)
PLER_HD inline float pler_ss(const float* r, int E) {
    PLER_NOFMA
    float ss = 0.0f;
    for (int e = 0; e < E; ++e) ss += r[e] * r[e];
    return ss;
}
PLER_HD inline float pler_scale(float ss, int E, float eps) { return PLER_DIV(1.0f, PLER_SQRT(PLER_DIV(ss, static_cast<float>(E)) + eps)); }

// gate of one stream s of one row (ple::gate): k, r = the row's key / residual stream s [E], nk, nq = the norms of stream s,
// inv = 1 / sqrt(E) (as the reference computes it)
PLER_HD inline float pler_gate(const float* k, const float* r, const float* nk, const float* nq, int E, float eps, float inv) {
    PLER_NOFMA
    const float sk = pler_scale(pler_ss(k, E), E, eps);
    const float sq = pler_scale(pler_ss(r, E), E, eps);
    float a = 0.0f;
    for (int e = 0; e < E; ++e) a += (k[e] * sk * nk[e]) * (r[e] * sq * nq[e]);
    const float sc = a * inv;
    const float mag = PLER_SQRT(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    return pler_sigmoid(sgn * mag);
}

// the conv input of stream s of one row (ple::gatedValue, then hc::normGrouped with norm_conv): v = the row's value [E]
PLER_HD inline void pler_gx(const float* v, float gate, const float* nc, int E, float eps, float* x) {
    PLER_NOFMA
    float ss = 0.0f;
    for (int e = 0; e < E; ++e) {
        const float g = v[e] * gate;
        ss += g * g;
    }
    const float sc = pler_scale(ss, E, eps);
    for (int e = 0; e < E; ++e) x[e] = (v[e] * gate) * sc * nc[e];
}

// the injection (ple::inject): res + (g + c), g = value[e] * gate[s]
PLER_HD inline float pler_inject(float r, float v, float gate, float c) {
    PLER_NOFMA
    return r + (v * gate + c);
}

// One thread of ple_gate_x (the host twin of the unit tests runs this same function): row t = idx / hc, stream s = idx % hc.
// key_x [n][hc][E]: the key in, the conv input x out (the whole key stream is read before x is written); gate [n][hc].
PLER_HD inline void pler_gate_x_one(int idx, float* key_x, const float* val, const float* res, const float* nk, const float* nq,
                                    const float* nc, float* gate, int E, int hc, float eps, float inv) {
    const int t = idx / hc, s = idx - t * hc;
    const long long row = static_cast<long long>(idx) * E;
    float* k = key_x + row;
    const long long so = static_cast<long long>(s) * E;
    const float g = pler_gate(k, res + row, nk + so, nq + so, E, eps, inv);
    gate[idx] = g;
    pler_gx(val + static_cast<long long>(t) * E, g, nc + so, E, eps, k);
}

// One thread of ple_conv_inject: channel i (< W = hc E) of row t. x [n][W] (ple_gate_x's output), xh [hist][W] the conv input
// rows of the hist positions before row 0 (row j = position pos0 - hist + j; bit j of hmask = present), conv [W][K] (channel
// i's K taps, tap k = the input (K-1-k) dil rows back; a missing row is skipped, as ple::convRow skips a null tap).
// res[t][i] = res + (value[t][i % E] * gate[t][i / E] + silu(sum_k conv[i][k] tap_k)) (ple::convRow, then ple::inject).
PLER_HD inline void pler_conv_inject_one(int i, int t, float* res, const float* x, const float* xh, const float* val,
                                         const float* gate, const float* conv, int E, int hc, int K, int dil, int hist,
                                         unsigned int hmask) {
    PLER_NOFMA
    const int W = hc * E;
    const float* w = conv + static_cast<long long>(i) * K;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int j = t - (K - 1 - k) * dil;
        if (j >= 0) {
            a += w[k] * x[static_cast<long long>(j) * W + i];
        } else {
            const int jh = hist + j;
            if (jh >= 0 && ((hmask >> jh) & 1u) != 0u) a += w[k] * xh[static_cast<long long>(jh) * W + i];
        }
    }
    const float c = pler_silu(a);
    const int s = i / E, e = i - s * E;
    const long long o = static_cast<long long>(t) * W + i;
    res[o] = pler_inject(res[o], val[static_cast<long long>(t) * E + e], gate[static_cast<long long>(t) * hc + s], c);
}
