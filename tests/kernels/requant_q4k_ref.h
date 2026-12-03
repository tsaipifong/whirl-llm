// Host reference of the Q6_K / Q8_0 -> Q4_K requantizer (kernels/shared/misc_probe_requant_requant_q6k_q4k.h,
// requant_q6k_q4k / requant_q80_q4k) and of the two block formats it touches. No HIP: used by whirl-kernel-test
// (test_misc.cpp: the GPU requant == this, bitwise) and by whirl-headq-ref-tests (CPU: layout + error bound).
// v0252-headq (PLAN V1-143): moved out of the lambda in tests/kernels/test_misc.cpp (same fit, same rounding), plus the
// Q6_K / Q4_K block decoders (ggml layout, ggml-quants.c dequantize_row_q6_K / dequantize_row_q4_K) and the error bound.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace rq {

// IEEE f32 -> f16, round to nearest even (the device's (_Float16) cast), subnormals and overflow included
inline std::uint16_t f2h(float f) {
    const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return static_cast<std::uint16_t>(sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (ax >= 0x477ff000u) return static_cast<std::uint16_t>(sign | 0x7c00u);  // >= 65520: rounds to infinity
    if (ax < 0x38800000u) {  // below 2^-14: a subnormal half, round(|f| * 2^24) (exact scaling, RNE)
        const float af = std::bit_cast<float>(ax);
        return static_cast<std::uint16_t>(sign | static_cast<std::uint32_t>(std::nearbyint(af * 16777216.0f)));
    }
    std::uint32_t h = (((ax >> 23) - 112u) << 10) | ((ax & 0x7fffffu) >> 13);
    const std::uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<std::uint16_t>(sign | h);
}
inline float h2f(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) {
        const float v = static_cast<float>(m) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (e == 31) return std::bit_cast<float>(sign | 0x7f800000u | (m << 13));
    return std::bit_cast<float>(sign | ((e + 112u) << 23) | (m << 13));
}

constexpr int kQ6kBytes = 210, kQ4kBytes = 144;

// the fit of one 256-value superblock (what the requantizer decided; the bytes are a packing of it)
struct Q4kFit {
    std::uint16_t dh = 0, dmh = 0;  // f16 super-scale of the scales / of the mins
    int sc[8]{}, m[8]{};           // 6-bit sub-block scale / min codes
    std::uint8_t q[256]{};         // 4-bit codes
};

// The requantizer of requant_q4k_impl: per 32 values mn = min(0, min x), scale (max - mn) / 15, min -mn; super-scales
// max / 63 rounded to f16; codes ceil(v / super - 1e-4) capped at 63; q = rint((x + off) / step) clamped to 0..15.
inline Q4kFit fitQ4kBlock(const float* x) {
    Q4kFit f;
    float scl[8], mnl[8];
    for (int j = 0; j < 8; ++j) {
        float mn = x[32 * j], mx = x[32 * j];
        for (int i = 0; i < 32; ++i) {
            mn = std::min(mn, x[32 * j + i]);
            mx = std::max(mx, x[32 * j + i]);
        }
        mn = std::min(0.f, mn);
        scl[j] = (mx - mn) / 15.f;
        mnl[j] = -mn;
    }
    float ms = 0, mm = 0;
    for (int j = 0; j < 8; ++j) {
        ms = std::max(ms, scl[j]);
        mm = std::max(mm, mnl[j]);
    }
    f.dh = f2h(ms / 63.f);
    f.dmh = f2h(mm / 63.f);
    const float df = h2f(f.dh), dmf = h2f(f.dmh);
    for (int j = 0; j < 8; ++j) {
        f.sc[j] = df > 0.f ? std::min(63, static_cast<int>(std::ceil(scl[j] / df - 1e-4f))) : 0;
        f.m[j] = dmf > 0.f ? std::min(63, static_cast<int>(std::ceil(mnl[j] / dmf - 1e-4f))) : 0;
        const float step = df * f.sc[j], off = dmf * f.m[j];
        for (int i = 0; i < 32; ++i) {
            const int q = step > 0.f ? static_cast<int>(std::nearbyint((x[32 * j + i] + off) / step)) : 0;
            f.q[32 * j + i] = static_cast<std::uint8_t>(std::max(0, std::min(15, q)));
        }
    }
    return f;
}

// the 144-byte Q4_K block of a fit (ggml block_q4_K: d, dmin, scales[12] in get_scale_min_k4 order, qs[128])
inline void packQ4kBlock(const Q4kFit& f, std::uint8_t* o) {
    std::memcpy(o, &f.dh, 2);
    std::memcpy(o + 2, &f.dmh, 2);
    for (int i = 0; i < 4; ++i) {
        o[4 + i] = static_cast<std::uint8_t>(f.sc[i] | ((f.sc[i + 4] >> 4) << 6));
        o[8 + i] = static_cast<std::uint8_t>(f.m[i] | ((f.m[i + 4] >> 4) << 6));
    }
    for (int i = 4; i < 8; ++i) o[8 + i] = static_cast<std::uint8_t>((f.sc[i] & 0xF) | ((f.m[i] & 0xF) << 4));
    for (int t = 0; t < 128; ++t) {
        const int j64 = t >> 5, l = t & 31;
        o[16 + t] = static_cast<std::uint8_t>(f.q[64 * j64 + l] | (f.q[64 * j64 + 32 + l] << 4));
    }
}

// one row of nc values (nc % 256 == 0) -> nc / 256 Q4_K blocks (the old test_misc.cpp q4kRow lambda)
inline void requantQ4kRow(const float* v, int nc, std::uint8_t* orow) {
    for (int sb = 0; sb < nc / 256; ++sb) packQ4kBlock(fitQ4kBlock(v + 256 * sb), orow + static_cast<std::size_t>(sb) * kQ4kBytes);
}

// ggml get_scale_min_k4 + dequantize_row_q4_K for one block (independent of the packer: reads the bytes only)
inline Q4kFit unpackQ4kBlock(const std::uint8_t* b) {
    Q4kFit f;
    std::memcpy(&f.dh, b, 2);
    std::memcpy(&f.dmh, b + 2, 2);
    const std::uint8_t* s = b + 4;
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            f.sc[j] = s[j] & 63;
            f.m[j] = s[j + 4] & 63;
        } else {
            f.sc[j] = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
            f.m[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        }
    }
    for (int t = 0; t < 128; ++t) {
        const int j64 = t >> 5, l = t & 31;
        f.q[64 * j64 + l] = b[16 + t] & 0xF;
        f.q[64 * j64 + 32 + l] = b[16 + t] >> 4;
    }
    return f;
}
inline void dequantQ4kBlock(const std::uint8_t* b, float* y) {
    const Q4kFit f = unpackQ4kBlock(b);
    const float d = h2f(f.dh), dmin = h2f(f.dmh);
    for (int j = 0; j < 8; ++j) {
        const float d1 = d * static_cast<float>(f.sc[j]), m1 = dmin * static_cast<float>(f.m[j]);
        for (int i = 0; i < 32; ++i) y[32 * j + i] = d1 * static_cast<float>(f.q[32 * j + i]) - m1;
    }
}

// ggml dequantize_row_q6_K for one 210-byte block (ql[128], qh[64], scales[16] int8, d f16)
inline void dequantQ6kBlock(const std::uint8_t* b, float* y) {
    const std::uint8_t* ql = b;
    const std::uint8_t* qh = b + 128;
    const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192);
    std::uint16_t dh;
    std::memcpy(&dh, b + 208, 2);
    const float d = h2f(dh);
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// The stated per-value error bound of the fit against the source values x of its superblock (derivation in
// progress\v0252-headq.HANDOFF.md section 3): with step = d * sc_j and off = dmin * m_j of sub-block j,
//   |y - x| <= step / 2 + dmin + 15 * max(0, scl_j - step) + max(0, mnl_j - off) + 1e-6 * (|x| + 15 * max_scl + max_mnl)
// (step / 2: rounding inside the 16 levels; dmin: the ceil of the min code; the two max(0, ...) terms: a scale or min code
// capped at 63 or rounded below its target by the f16 super-scale; the last term: f32 arithmetic).
inline float boundQ4k(const float* x, const Q4kFit& f, int j, float xv) {
    float mn = x[32 * j], mx = x[32 * j];
    for (int i = 0; i < 32; ++i) {
        mn = std::min(mn, x[32 * j + i]);
        mx = std::max(mx, x[32 * j + i]);
    }
    mn = std::min(0.f, mn);
    float ms = 0, mm = 0;
    for (int k = 0; k < 8; ++k) {
        float a = x[32 * k], b = x[32 * k];
        for (int i = 0; i < 32; ++i) {
            a = std::min(a, x[32 * k + i]);
            b = std::max(b, x[32 * k + i]);
        }
        a = std::min(0.f, a);
        ms = std::max(ms, (b - a) / 15.f);
        mm = std::max(mm, -a);
    }
    const float scl = (mx - mn) / 15.f, mnl = -mn;
    const float step = h2f(f.dh) * static_cast<float>(f.sc[j]), off = h2f(f.dmh) * static_cast<float>(f.m[j]);
    return 0.5f * step + h2f(f.dmh) + 15.f * std::max(0.f, scl - step) + std::max(0.f, mnl - off) + 1e-6f * (std::fabs(xv) + 15.f * ms + mm);
}

}  // namespace rq
