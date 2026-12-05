// The Gated DeltaNet output gate (v0252-qwen4-gdn, PLAN V1-171, ADR-0028 amendment 1): qwen4exp (Qwen4-35B-A3B) gates the
// RMS-normed recurrence output with sigmoid(z), qwen35 / qwen35moe with silu(z) - the one numerical difference of the
// DeltaNet layer (llama.cpp b12969 src/models/qwen4exp.cpp:714-724 build_norm_gated vs qwen35.cpp:278-287 / qwen35moe.cpp:
// 262-271; progress\v0252-qwen4-gdn.PRIOR_ART.md section 2). Here: the selection from the config, the CPU reference of the
// gated norm, and the kernel-table switch the loader applies (the sigmoid twins of kernels/gfx1151/gdn_sig.hip replace the
// silu entries; a silu config leaves the table untouched). Unit tests: tests/model/qwen4_gdn_gate_tests.inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "whirl/model_types.h"

#include <cmath>
#include <cstdint>

namespace whirl::gdn_gate {

enum class Gate : std::uint8_t { silu, sigmoid };

// qwen4exp (q4.hc is set for every qwen4exp file and only for it; Config::archName) -> sigmoid; qwen35 / qwen35moe -> silu.
// Upstream decides by architecture alone (no gate-type metadata is read), so does WHIRL.
inline Gate gateOf(const qwen35::Config& c) { return c.q4.hc ? Gate::sigmoid : Gate::silu; }

// The gate value in the kernels' form: silu = z / (1 + e^-z), sigmoid = 1 / (1 + e^-z).
inline float act(Gate g, float z) {
    const float d = 1.0f + std::exp(-z);
    return g == Gate::sigmoid ? 1.0f / d : z / d;
}

// out[h dv + j] = o[h dv + j] * r_h * w[j] * act(z[h dv + j]), r_h = 1 / sqrt(sum_j o[h dv + j]^2 / dv + eps) (sequential sum).
inline void gatedNorm(Gate g, const float* o, const float* z, const float* w, std::uint32_t n_heads, std::uint32_t dv, float eps,
                      float* out) {
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        const float* oh = o + static_cast<std::size_t>(h) * dv;
        const float* zh = z + static_cast<std::size_t>(h) * dv;
        float ss = 0.0f;
        for (std::uint32_t j = 0; j < dv; ++j) ss += oh[j] * oh[j];
        const float r = 1.0f / std::sqrt(ss / static_cast<float>(dv) + eps);
        for (std::uint32_t j = 0; j < dv; ++j) out[static_cast<std::size_t>(h) * dv + j] = oh[j] * r * w[j] * act(g, zh[j]);
    }
}

// The code object has every sigmoid twin the 8060S paths launch: the unfused gated norm (prefill fallback) and the three
// decode / verify step entries' twins that exist for the shipping entries present (select / replay twins are optional).
template <class K>
bool sigmoidTwinsComplete(const K& k) {
    return k.gdn_gated_norm_sg != nullptr && k.gdn_step_norm_sg != nullptr &&
           (k.gdn_step_norm_sel == nullptr || k.gdn_step_norm_sel_sg != nullptr) &&
           (k.gdn_step_norm_rep == nullptr || k.gdn_step_norm_rep_sg != nullptr) &&
           (k.gated_norm_x16 == nullptr || k.gated_norm_x16_sg != nullptr) &&
           (k.gated_norm_x16h == nullptr || k.gated_norm_x16h_sg != nullptr);
}

// The loader's switch (once per load, right after the table is loaded). silu: nothing changes. sigmoid: every entry that
// applies the output gate is replaced by its sigmoid twin, and the fp8 fused gated norms (no twins; gfx1201 / fp8 paths)
// are cleared so ops::chooseGdnGatedNorm / gdnFusable fall back to the twin of gdn_gated_norm.
template <class K>
void applyTo(K& k, Gate g) {
    if (g != Gate::sigmoid) return;
    k.gdn_gated_norm = k.gdn_gated_norm_sg;
    k.gdn_step_norm = k.gdn_step_norm_sg;
    k.gdn_step_norm_sel = k.gdn_step_norm_sel_sg;
    k.gdn_step_norm_rep = k.gdn_step_norm_rep_sg;
    k.gated_norm_x16 = k.gated_norm_x16_sg;
    k.gated_norm_x16h = k.gated_norm_x16h_sg;
    k.gated_norm_x8 = {};
    k.gated_norm_x8h = {};
    k.gated_norm_x8t = {};
    k.gated_norm_x8ht = {};
}

}  // namespace whirl::gdn_gate
