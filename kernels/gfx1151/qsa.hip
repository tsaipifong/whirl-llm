// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-sparse (PLAN V1-166) the Qwen Sparse Attention (QSA) kernels of
// qwen4exp (Qwen4-35B-A3B) for a sequence longer than the dense limit (2051 tokens): the indexer cache rows of the
// forward's rows (qsa_kstore, qsa_kpool), the lightning-indexer block scores (qsa_score), the top-512 block selection
// plus the partial tail block (qsa_topk) and the block-sparse attention over the selected cells of the paged KV cache
// (qsa_attn_*; its partials are merged and gated by the existing attn_combine). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); uses the
// paged-KV helpers of kernels/shared/attn_kv_page.h (kv_tb, kv_row, kv_ld8, kv_ld1). Every launch has a fixed shape and
// reads its lengths from the device (pos), so the decode graph can capture it. Math: kernels/shared/qsa_rows.h (host
// twins in tests/model/qwen4_qsa_tests.inc). Prior art: progress/v0252-qwen4-sparse.PRIOR_ART.md.

#include "shared/qsa_rows.h"
#include "shared/qsa_kernels.h"  // the plain-HIP kernels (shared with the gfx1201 set, v0252-qwen4-r97qsa)

// qsa_sxm<NP>: attn_sx_impl<256, NP, f16, PRB 5 (the attn_sxn load form), SPV>; same arguments and grid as attn_sx<NP> plus the
// bit rows (row t = token t of the launch, positions pos[0] + t).
#define WHIRL_QSA_SXM_ENTRY(NAME, NC2)                                                                                 \
    extern "C" __global__ void __launch_bounds__(fattn_rdna35::cfg<256>::NTHR, 1)                                      \
        NAME(const float *q, KvArgs kv, float *out, int n_head, int n_kv, int q_stride, const int *pos, int n_tok,   \
             float scale, int h0, const uint32_t *vis, int vis_words) {                                              \
        fattn_rdna35::attn_sx_impl<256, NC2, false, 5, true>(q, kv, out, n_head, n_kv, q_stride, pos, n_tok, scale, h0, \
                                                              vis, vis_words);                                       \
    }
WHIRL_QSA_SXM_ENTRY(qsa_sxm2, 2)
WHIRL_QSA_SXM_ENTRY(qsa_sxm4, 4)
WHIRL_QSA_SXM_ENTRY(qsa_sxm8, 8)
#undef WHIRL_QSA_SXM_ENTRY
