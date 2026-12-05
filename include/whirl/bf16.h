// BF16 -> F32 (v0252-qwen4-qsa, PLAN V1-159): the exact widening a BF16 GGUF tensor gets when WeightLoader uploads it as
// F32 (Qwen4's indexer q / k projections are BF16; there is no BF16 GEMV). A bfloat16 is the high half of an IEEE f32, so
// the f32 bits are the 16 bits shifted up by 16: every value - zero, subnormal, normal, inf, NaN with its payload - maps
// to itself bit for bit (ggml's ggml_compute_bf16_to_fp32, ggml-impl.h:709-716, does the same).
// Unit tests: tests/model/qwen4_qsa_tests.inc (every one of the 65536 patterns against an arithmetic decode).
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace whirl::bf16 {

inline std::uint32_t toF32Bits(std::uint16_t h) { return static_cast<std::uint32_t>(h) << 16; }

inline float toF32(std::uint16_t h) {
    const std::uint32_t b = toF32Bits(h);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// n little-endian BF16 values at src (any alignment) -> n f32 at dst.
inline void toF32Row(const void* src, float* dst, std::size_t n) {
    const unsigned char* p = static_cast<const unsigned char*>(src);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint16_t h = static_cast<std::uint16_t>(p[2 * i] | (p[2 * i + 1] << 8));
        dst[i] = toF32(h);
    }
}

}  // namespace whirl::bf16
