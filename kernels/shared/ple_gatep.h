// WHIRL v0252-qwen4-pleg (PLAN V1-169): the per-thread math of ple_gate_xp (kernels/shared/ple_gatep_kernels.h, in both code
// objects since v0252-qwen4-r97pleg; moved here from kernels/gfx1151/), the parallel form of ple_gate_x for the balance /
// fast prefill, shared with its host twin (tests/model/qwen4_ple_tests.inc
// testQwen4PleGatep, which runs the same functions in the kernel's summation order and checks the twin against the serial
// pler_gate_x_one within a tolerance). SPDX-License-Identifier: Apache-2.0
//
// One 256-thread block per (row t, stream s): thread tid owns the float4 slots e4 = tid + j * 256 (j < PLEGP_V, so E <= 4096
// and E % 4 == 0 - the host checks it, plegpFits). One pass accumulates four partial sums per thread in slot order (k^2, r^2,
// (k nk)(r nq), v^2); a wave32 butterfly (x += shfl_xor(x, 16, 8, 4, 2, 1): every lane ends with the same bits) and one LDS
// stage (waves 0..7 added in order) give the block sums. Differences from the serial form (another float summation order,
// so balance / fast only, never precise): the dot is sum (k nk)(r nq) times sk sq instead of sum (k sk nk)(r sq nq), and the
// conv-input norm uses g^2 sum v^2 instead of sum (v g)^2. No contraction (PLER_NOFMA), so the twin is the device's bits.
// Not self-contained: the includer provides shared/ple_rows.h.
#pragma once

#define PLEGP_THREADS 256
#define PLEGP_WAVES (PLEGP_THREADS / 32)
#define PLEGP_V 4

// the host's eligibility check of ple_gate_xp for hidden width E
PLER_HD inline bool plegpFits(int E) { return E > 0 && (E % 4) == 0 && E <= 4 * PLEGP_THREADS * PLEGP_V; }

// one float4 slot into the four partial sums, components in order
PLER_HD inline void plegp_acc(float a[4], const float k[4], const float r[4], const float v[4], const float nk[4], const float nq[4]) {
    PLER_NOFMA
    for (int c = 0; c < 4; ++c) {
        a[0] += k[c] * k[c];
        a[1] += r[c] * r[c];
        a[2] += (k[c] * nk[c]) * (r[c] * nq[c]);
        a[3] += v[c] * v[c];
    }
}

// the block sums S [4] -> the gate g and the conv-input scale cs (as pler_gate / pler_gx compute them, see the header note)
PLER_HD inline void plegp_finish(const float S[4], int E, float eps, float inv, float* g_out, float* cs_out) {
    PLER_NOFMA
    const float sk = pler_scale(S[0], E, eps);
    const float sq = pler_scale(S[1], E, eps);
    const float sc = ((S[2] * sk) * sq) * inv;
    const float mag = PLER_SQRT(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float g = pler_sigmoid(sgn * mag);
    *g_out = g;
    *cs_out = pler_scale((g * g) * S[3], E, eps);
}

// one output element: x = (v g) cs nc (pler_gx's write)
PLER_HD inline float plegp_x(float v, float g, float cs, float nc) {
    PLER_NOFMA
    return (v * g) * cs * nc;
}
