// WHIRL v0252-qwen4-pledev (PLAN V1-175): the qwen4exp PLE n-gram injection kernels of the prefill, shared by both kernel sets:
// included by kernels/ple_rows.hip (gfx1201) and kernels/gfx1151/ple_rows.hip right after shared/ple_rows.h (no wave-size or
// LDS assumption). Host launches: src/model/qwen35/forward/ple.cpp (Context::pleBlock; default on, WHIRL_PLE_DEV=0 = the host path). The arithmetic is
// the host reference's (include/whirl/ple.h applyRows) in its order - sequential sums, no contraction, the UCRT-matching exp -
// so the output is the host path's bits in every mode. SPDX-License-Identifier: Apache-2.0
// Not self-contained: the includer provides shared/ple_rows.h.

// grid ceil(n hc / 64), block 64: one thread per (row, stream) (pler_gate_x_one).
extern "C" __global__ void __launch_bounds__(64)
    ple_gate_x(float *key_x, const float *val, const float *res, const float *nk, const float *nq, const float *nc, float *gate,
               int n, int E, int hc, float eps, float inv) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * hc) return;
    pler_gate_x_one(idx, key_x, val, res, nk, nq, nc, gate, E, hc, eps, inv);
}

// grid (ceil(W / 256), n), block 256, W = hc E: channel i of row t (pler_conv_inject_one).
extern "C" __global__ void __launch_bounds__(256)
    ple_conv_inject(float *res, const float *x, const float *xh, const float *val, const float *gate, const float *conv, int E,
                    int hc, int K, int dil, int hist, unsigned int hmask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * E) return;
    pler_conv_inject_one(i, blockIdx.y, res, x, xh, val, gate, conv, E, hc, K, dil, hist, hmask);
}
