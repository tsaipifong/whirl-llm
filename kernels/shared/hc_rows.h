// WHIRL v0252-qwen4-hcgpu (PLAN V1-166): the per-element math of the qwen4exp hyper-connection (HC) kernels
// (kernels/gfx1151/hc_rows.hip: hc_comb_norm, hc_lo, hc_gate_mean), shared by the device kernels and the host twins the
// unit tests run (tests/model/qwen4_hc_tests.inc testQwen4HcKernels). SPDX-License-Identifier: Apache-2.0
//
// Formulas = the CPU reference include/whirl/hc.h (llama.cpp b12969 src/models/qwen4exp.cpp build_hc_mix / build_hc_combine;
// fused as ggml_dsv4_hc_pre_gated / ggml_dsv4_hc_post, and the combine + next grouped norm as gufo HcCombine):
//   combine:   res[s][e] = res[s][e] + x[e] * (sigmoid(inj[s]) * 2)
//   norm:      xn[s][e]  = res[s][e] * (1 / sqrt(ss / E + eps)) * gamma[s][e]   (ss: the stream's sum of squares)
//   lo:        loa[i]    = silu(lo[i] * (1 / hc)), i < rank;  inj[s] = lo[rank + s] * (1 / hc)
//   gate mean: mixed[e]  = (sum_{s = 0 .. hc - 1} xn[s][e] * sigmoid(gate[s][e])) * (1 / hc)
// Every expression is written in the reference's operation order; the only order the device changes is the sum of squares
// of the norm (a block reduction instead of a sequential loop) - the tests state the tolerance for it.
#pragma once

#if !defined(__HIP_DEVICE_COMPILE__)
#include <math.h>
#endif

#if defined(__HIP__) || defined(__HIPCC__)
#define HCR_HD __host__ __device__
#else
#define HCR_HD
#endif

HCR_HD inline float hcr_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
HCR_HD inline float hcr_silu(float v) { return v / (1.0f + expf(-v)); }
// the combine weight of one stream: 2 sigmoid(inject) (the reference's sigmoid(inject[s]) * 2.0f)
HCR_HD inline float hcr_comb_w(float inj) { return hcr_sigmoid(inj) * 2.0f; }
HCR_HD inline float hcr_comb(float r, float x, float w) { return r + x * w; }
// the norm scale of one stream from its sum of squares
HCR_HD inline float hcr_norm_scale(float ss, int E, float eps) { return 1.0f / sqrtf(ss / static_cast<float>(E) + eps); }
HCR_HD inline float hcr_norm(float r, float scale, float g) { return r * scale * g; }
// one value of the down part of lo (scaled, then silu) / of the inject part (scaled only)
HCR_HD inline float hcr_lo(float v, int hc) { return hcr_silu(v * (1.0f / static_cast<float>(hc))); }
HCR_HD inline float hcr_inj(float v, int hc) { return v * (1.0f / static_cast<float>(hc)); }
// the mixed value of element e of one token: xn, gate = the token's [hc][E] rows
HCR_HD inline float hcr_gate_mean(const float* xn, const float* gate, int hc, int E, int e) {
    float a = xn[e] * hcr_sigmoid(gate[e]);
    for (int s = 1; s < hc; ++s) a += xn[static_cast<long long>(s) * E + e] * hcr_sigmoid(gate[static_cast<long long>(s) * E + e]);
    return a * (1.0f / static_cast<float>(hc));
}
