// whirl-headq-ref-tests (CPU only, v0252-headq / PLAN V1-143): the Q6_K -> Q4_K requantizer behind the fast item headq (the
// Q4_K copy of the output head, requant_q6k_q4k at load) emulated on the host (tests/kernels/requant_q4k_ref.h, the same
// function whirl-kernel-test compares the GPU kernel with, bitwise) on a small synthetic Q6_K head:
//   R1 f16 rounding of the emulation = round to nearest even (every half round-trips, ties go to the even code)
//   R2 the Q4_K block layout: the packed bytes decode (ggml get_scale_min_k4 order) to exactly the fit; codes in range
//   R3 the stated error bound (requant_q4k_ref.h boundQ4k) holds for every value of every block against the f32 values of
//      the Q6_K source; edge blocks: all zero, all positive, all negative, constant, one outlier
//   R4 the size of the copy: 144 bytes per 256 values (Swift head 715161600 bytes)
// It prints the measured RMS / max error relative to the source RMS (information for the HANDOFF; not a pass condition:
// the fast mode is judged by task accuracy, never by equal output). No HIP.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../requant_q4k_ref.h"

namespace {

int g_fail = 0, g_pass = 0;
#define HQCHECK(cond, ...)                   \
    do {                                     \
        if (cond) {                          \
            ++g_pass;                        \
        } else {                             \
            ++g_fail;                        \
            std::printf("FAIL: " __VA_ARGS__); \
            std::printf("\n");               \
        }                                    \
    } while (0)

void testF16() {
    std::size_t bad = 0;
    for (std::uint32_t h = 0; h < 0x10000u; ++h) {
        const std::uint16_t hh = static_cast<std::uint16_t>(h);
        if (((hh >> 10) & 0x1f) == 0x1f) continue;  // inf / nan
        if (rq::f2h(rq::h2f(hh)) != hh && !(hh == 0x8000u)) ++bad;
    }
    HQCHECK(bad == 0, "R1 %zu finite halves do not round-trip", bad);
    // ties: 1 + 2^-11 lies between 1 (0x3c00, even) and 1 + 2^-10 (0x3c01): goes to 0x3c00; 1 + 3 * 2^-11 -> 0x3c02
    HQCHECK(rq::f2h(1.0f + std::ldexp(1.0f, -11)) == 0x3c00u, "R1 tie to even (down)");
    HQCHECK(rq::f2h(1.0f + 3.0f * std::ldexp(1.0f, -11)) == 0x3c02u, "R1 tie to even (up)");
    HQCHECK(rq::f2h(65520.0f) == 0x7c00u && rq::f2h(65519.0f) == 0x7bffu, "R1 overflow edge");
    HQCHECK(rq::f2h(std::ldexp(1.0f, -25)) == 0x0000u && rq::f2h(std::ldexp(3.0f, -25)) == 0x0002u, "R1 subnormal ties");
}

// a random Q6_K block with the magnitudes of a real output head (|w| up to ~0.08)
void randomQ6k(std::mt19937_64& g, std::uint8_t* b) {
    std::uniform_int_distribution<int> byte(0, 255), sc(-127, 127);
    std::uniform_real_distribution<float> dd(2e-6f, 2e-5f);
    for (int i = 0; i < 192; ++i) b[i] = static_cast<std::uint8_t>(byte(g));
    for (int i = 0; i < 16; ++i) b[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(sc(g)));
    const std::uint16_t d = rq::f2h(dd(g));
    std::memcpy(b + 208, &d, 2);
}

struct Err {
    double se = 0, sx = 0, maxr = 0;
    std::size_t n = 0, over = 0;
};

// R2 + R3 for one superblock of source values x
void checkBlock(const float* x, Err& e, const char* what) {
    const rq::Q4kFit f = rq::fitQ4kBlock(x);
    std::uint8_t b[rq::kQ4kBytes];
    rq::packQ4kBlock(f, b);
    const rq::Q4kFit u = rq::unpackQ4kBlock(b);
    bool same = u.dh == f.dh && u.dmh == f.dmh;
    for (int j = 0; j < 8; ++j) same = same && u.sc[j] == f.sc[j] && u.m[j] == f.m[j] && f.sc[j] >= 0 && f.sc[j] <= 63 && f.m[j] >= 0 && f.m[j] <= 63;
    for (int i = 0; i < 256; ++i) same = same && u.q[i] == f.q[i] && f.q[i] <= 15;
    HQCHECK(same, "R2 %s: the packed block does not decode to its fit", what);
    float y[256];
    rq::dequantQ4kBlock(b, y);
    std::size_t over = 0;
    for (int i = 0; i < 256; ++i) {
        const float err = std::fabs(y[i] - x[i]);
        const float bnd = rq::boundQ4k(x, f, i / 32, x[i]);
        if (!(err <= bnd)) {
            if (over == 0) std::printf("  %s value %d: x %.9g y %.9g |err| %.3g > bound %.3g\n", what, i, x[i], y[i], err, bnd);
            ++over;
        }
        e.se += static_cast<double>(err) * err;
        e.sx += static_cast<double>(x[i]) * x[i];
        e.maxr = std::max(e.maxr, static_cast<double>(err));
        ++e.n;
    }
    e.over += over;
}

void testSyntheticHead() {
    std::mt19937_64 g(0x6865616471ull);  // "headq"
    constexpr int rows = 64, ncols = 5120, nsb = ncols / 256;
    std::vector<std::uint8_t> q6(static_cast<std::size_t>(rows) * nsb * rq::kQ6kBytes);
    for (std::size_t b = 0; b < q6.size() / rq::kQ6kBytes; ++b) randomQ6k(g, q6.data() + b * rq::kQ6kBytes);
    Err e;
    std::vector<float> x(256);
    for (std::size_t b = 0; b < q6.size() / rq::kQ6kBytes; ++b) {
        rq::dequantQ6kBlock(q6.data() + b * rq::kQ6kBytes, x.data());
        checkBlock(x.data(), e, "random head block");
    }
    HQCHECK(e.over == 0, "R3 %zu of %zu values outside the stated bound", e.over, e.n);
    std::printf("  synthetic head %d x %d (Q6_K -> Q4_K): relative RMS error %.4f, max |err| %.3g (source RMS %.3g)\n", rows, ncols,
                std::sqrt(e.se / e.sx), e.maxr, std::sqrt(e.sx / static_cast<double>(e.n)));
    // the row API is the block API laid end to end
    std::vector<float> row(ncols);
    for (int sb = 0; sb < nsb; ++sb) rq::dequantQ6kBlock(q6.data() + static_cast<std::size_t>(sb) * rq::kQ6kBytes, row.data() + 256 * sb);
    std::vector<std::uint8_t> r4(static_cast<std::size_t>(nsb) * rq::kQ4kBytes), b4(rq::kQ4kBytes);
    rq::requantQ4kRow(row.data(), ncols, r4.data());
    bool rows_same = true;
    for (int sb = 0; sb < nsb; ++sb) {
        rq::packQ4kBlock(rq::fitQ4kBlock(row.data() + 256 * sb), b4.data());
        rows_same = rows_same && std::memcmp(b4.data(), r4.data() + static_cast<std::size_t>(sb) * rq::kQ4kBytes, rq::kQ4kBytes) == 0;
    }
    HQCHECK(rows_same, "R2 requantQ4kRow != its blocks");
}

void testEdgeBlocks() {
    float x[256];
    Err e;
    for (float& v : x) v = 0.f;
    checkBlock(x, e, "all zero");
    {
        const rq::Q4kFit f = rq::fitQ4kBlock(x);
        float y[256];
        std::uint8_t b[rq::kQ4kBytes];
        rq::packQ4kBlock(f, b);
        rq::dequantQ4kBlock(b, y);
        bool zero = true;
        for (float v : y) zero = zero && v == 0.f;
        HQCHECK(zero, "R3 an all-zero block must stay exactly zero");
    }
    for (int i = 0; i < 256; ++i) x[i] = 0.01f + 0.0001f * static_cast<float>(i);
    checkBlock(x, e, "all positive");
    for (int i = 0; i < 256; ++i) x[i] = -0.02f - 0.00005f * static_cast<float>(i % 37);
    checkBlock(x, e, "all negative");
    for (float& v : x) v = 0.0375f;
    checkBlock(x, e, "constant");
    for (int i = 0; i < 256; ++i) x[i] = 0.001f * std::sin(static_cast<float>(i));
    x[77] = 0.5f;
    checkBlock(x, e, "one outlier");
    HQCHECK(e.over == 0, "R3 edge blocks: %zu values outside the bound", e.over);
}

void testBytes() {
    // R4: a Q4_K row of nc values is nc / 256 x 144 bytes; the Swift head copy (248320 x 5120)
    HQCHECK(static_cast<std::uint64_t>(248320) * (5120 / 256) * rq::kQ4kBytes == 715161600ull, "R4 Swift head copy bytes");
    HQCHECK(static_cast<std::uint64_t>(248320) * (5120 / 256) * rq::kQ6kBytes == 1042944000ull, "R4 Swift Q6_K head bytes");
}

}  // namespace

int main() {
    testF16();
    testSyntheticHead();
    testEdgeBlocks();
    testBytes();
    std::printf("whirl-headq-ref-tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
