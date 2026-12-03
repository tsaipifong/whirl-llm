extern "C" __global__ void __launch_bounds__(256)
    DF_ATTN(const float *q, const float *kb, const float *vb, const float *kc, const float *vc, const int *cpos, int W, int B,
                int nh, int nkv, int hd, int qpos, int window, float scale, float *out DF_BC_PARAM) {
    __shared__ float qs[256];
    __shared__ float sc[DF_MAXK];
    const int h = blockIdx.x, t = blockIdx.y, g = h / (nh / nkv), tid = threadIdx.x;
    const int my_pos = qpos + t, nk = W + B;
    if (tid < hd) qs[tid] = q[((size_t)t * nh + h) * hd + tid];
    __syncthreads();
    float mloc = -INFINITY;
    for (int k = tid; k < nk; k += blockDim.x) {
#include "shared/dflash_kscore.h"  // s = scaled q.k of key k, -inf if not visible (ADR-0005)
        sc[k] = s;
        mloc = fmaxf(mloc, s);
    }
    const float m = block_max(mloc);
    float lloc = 0.f;
    for (int k = tid; k < nk; k += blockDim.x) {
        const float e = sc[k] == -INFINITY ? 0.f : __expf(sc[k] - m);
        sc[k] = e;
        lloc += e;
    }
    const float l = block_sum(lloc);  // block_sum's barriers also publish sc[]
    if (tid < hd) {
        float o = 0.f;
        for (int k = 0; k < nk; ++k) {
            const float p = sc[k];
            if (p == 0.f) continue;
            const float *vr = k < W ? vc + ((size_t)k * nkv + g) * hd : vb + ((size_t)(k - W) * nkv + g) * hd;
            o += p * vr[tid];
        }
        out[((size_t)t * nh + h) * hd + tid] = o / l;
    }
}

// dflash_attn for W + B > DF_MAXK (C-52): the keys in chunks of DF_MAXK with the
// softmax combined online. Per chunk the same steps as dflash_attn (scores,
// block max, exp, block sum, the thread's output dimension); the chunks are
// merged with the running max: m' = max(m, m_c), l = l e^(m - m') + l_c e^(m_c - m'),
// o likewise; out = o / l. A chunk with no visible key is skipped (the block's own
// keys are always visible, so l > 0). The LDS use is that of dflash_attn
// (DF_MAXK + 256 floats); same grid / block, no limit on W.
extern "C" __global__ void __launch_bounds__(256)
    DF_ATTN_LONG(const float *q, const float *kb, const float *vb, const float *kc, const float *vc, const int *cpos, int W, int B,
                     int nh, int nkv, int hd, int qpos, int window, float scale, float *out DF_BC_PARAM) {
    __shared__ float qs[256];
    __shared__ float sc[DF_MAXK];
    const int h = blockIdx.x, t = blockIdx.y, g = h / (nh / nkv), tid = threadIdx.x;
    const int my_pos = qpos + t, nk = W + B;
    if (tid < hd) qs[tid] = q[((size_t)t * nh + h) * hd + tid];
    __syncthreads();
    float m_run = -INFINITY, l_run = 0.f, o_run = 0.f;
    for (int c0 = 0; c0 < nk; c0 += DF_MAXK) {
        const int nc = min(nk - c0, DF_MAXK);
        float mloc = -INFINITY;
        for (int j = tid; j < nc; j += blockDim.x) {
            const int k = c0 + j;
#include "shared/dflash_kscore.h"  // s = scaled q.k of key k, -inf if not visible (ADR-0005)
            sc[j] = s;
            mloc = fmaxf(mloc, s);
        }
        const float m = block_max(mloc);  // uniform across the block
        if (m == -INFINITY) continue;     // no visible key in this chunk (sc[] was not read: no barrier needed)
        float lloc = 0.f;
        for (int j = tid; j < nc; j += blockDim.x) {
            const float e = sc[j] == -INFINITY ? 0.f : __expf(sc[j] - m);
            sc[j] = e;
            lloc += e;
        }
        const float l = block_sum(lloc);  // block_sum's barriers also publish sc[]
        float o = 0.f;
        if (tid < hd) {
            for (int j = 0; j < nc; ++j) {
                const float p = sc[j];
                if (p == 0.f) continue;
                const int k = c0 + j;
                const float *vr = k < W ? vc + ((size_t)k * nkv + g) * hd : vb + ((size_t)(k - W) * nkv + g) * hd;
                o += p * vr[tid];
            }
        }
        const float mn = fmaxf(m_run, m);
        const float a = __expf(m_run - mn), b = __expf(m - mn);  // m_run = -inf: a = 0
        l_run = l_run * a + l * b;
        o_run = o_run * a + o * b;
        m_run = mn;
        __syncthreads();  // every thread has read sc[] before the next chunk writes it
    }
    if (tid < hd) out[((size_t)t * nh + h) * hd + tid] = o_run / l_run;
}
// kernels/shared/dflash_attn_impl.h -- the bodies of the DFlash draft attention kernels (kernels/dflash.hip), moved
// verbatim from dflash.hip (v0252-dspine-p1, PLAN V1-151 U4) so one source gives two kernel pairs:
//   DF_BC 0: dflash_attn / dflash_attn_long (DFlash2: every block key visible; the old symbols, same source tokens);
//   DF_BC 1: dflash_attn_bc / dflash_attn_long_bc with a trailing int causal: causal == 0 is the same visibility as
//            DF_BC 0, causal != 0 makes block key j visible to query row t only for j <= t (DSpine's block-causal
//            attention, tencent/dspine dspine_mlx model.py:83-99).
// The includer defines DF_ATTN, DF_ATTN_LONG, DF_BC_PARAM (empty or ", int causal") and DF_BC; shared/dflash_kscore.h
// reads DF_BC. Line 1 stays a code line and this comment stays at the end (clang -E -P whitespace, see gemmh_impl.h).
