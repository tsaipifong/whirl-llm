// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-r97qsa (PLAN V1-169) the Qwen Sparse Attention kernels of qwen4exp
// (Qwen4-35B-A3B) past the dense limit (2051 tokens) in the gfx1201 code object - qsa_kstore, qsa_kpool, qsa_score,
// qsa_topk, qsa_attn{,_q8,_q8v,_q4}, qsa_vis: the same source as the gfx1151 set (kernels/shared/qsa_kernels.h, math
// kernels/shared/qsa_rows.h); host launches in src/model/qwen35/forward/qsa.cpp. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves), after attn.hip (the paged-KV
// helpers of shared/attn_kv_page.h). Prior art: progress/v0252-qwen4-r97qsa.PRIOR_ART.md.

#include "shared/qsa_rows.h"
#include "shared/qsa_kernels.h"
