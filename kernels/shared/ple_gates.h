// WHIRL v0252-qwen4-r97pleg (PLAN V1-169): the math of ple_gate_xs (kernels/ple_rows.hip, gfx1201 object only), the
// bit-identical form of ple_gate_x with coalesced loads. Shared with its host twin (tests/model/qwen4_ple_tests.inc
// testQwen4PleGates, which runs these functions in the kernel's order and checks the result BIT FOR BIT against
// pler_gate_x_one). SPDX-License-Identifier: Apache-2.0
//
// ple_gate_x keeps one thread per (row, stream) and walks the row serially (pler_gate / pler_gx): sum k^2, sum r^2, the dot
// sum ((k sk) nk)((r sq) nq), sum (v g)^2, then x = ((v g) sc) nc. Every sum is "s += term" with term one rounded product
// (no contraction). ple_gate_xs keeps exactly those chains: a block of PLEGS_THREADS threads owns PLEGS_ITEMS consecutive
// (row, stream) items; per tile of PLEGS_T elements all threads load the items' rows with consecutive lanes on consecutive
// addresses and write each element's TERM (plegs_t*) to LDS; owner lane i (< PLEGS_ITEMS) then adds its item's terms in
// element order to its running sum. A term is the same rounded product whoever computes it, and the add chain is the
// serial one, so the sums, the gate (plegs_gate: pler_gate's tail) and x (plegs_x) are ple_gate_x's bits.
// Not self-contained: the includer provides shared/ple_rows.h.
#pragma once

#define PLEGS_THREADS 256
#define PLEGS_ITEMS 32                                           // (row, stream) items per block = one owner wave
#define PLEGS_T 64                                               // elements per item per tile
#define PLEGS_LD (PLEGS_T + 1)                                   // LDS row stride (odd: the owners' reads are conflict-free)
#define PLEGS_Q4 (PLEGS_ITEMS * PLEGS_T / 4 / PLEGS_THREADS)     // float4 loads per thread per array per tile (2)

// the host's eligibility check of ple_gate_xs for hidden width E (whole tiles; float4 rows)
PLER_HD inline bool plegsFits(int E) { return E > 0 && (E % PLEGS_T) == 0; }

// the terms of the serial chains (pler_ss, pler_gate's dot, pler_gx's sum), one rounded product each
PLER_HD inline float plegs_tsq(float a) {
    PLER_NOFMA
    return a * a;
}
PLER_HD inline float plegs_tdot(float k, float sk, float nk, float r, float sq, float nq) {
    PLER_NOFMA
    return (k * sk * nk) * (r * sq * nq);
}
PLER_HD inline float plegs_tgx(float v, float g) {
    PLER_NOFMA
    const float x = v * g;
    return x * x;
}
// one step of a chain: s += term (the serial loops' add)
PLER_HD inline float plegs_add(float s, float term) {
    PLER_NOFMA
    return s + term;
}

// the gate from the dot sum a (pler_gate's tail, the same operations in the same order)
PLER_HD inline float plegs_gate(float a, float inv) {
    PLER_NOFMA
    const float sc = a * inv;
    const float mag = PLER_SQRT(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    return pler_sigmoid(sgn * mag);
}

// one output element (pler_gx's write): x = ((v g) sc) nc
PLER_HD inline float plegs_x(float v, float g, float sc, float nc) {
    PLER_NOFMA
    return (v * g) * sc * nc;
}
