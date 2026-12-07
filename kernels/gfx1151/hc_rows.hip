// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-hcgpu (PLAN V1-166) the hyper-connection (HC) kernels of qwen4exp
// (Qwen4-35B-A3B): the residual streams stay on the device for the whole forward; per sub-block the host launches
// hc_comb_norm (the previous combine + this mixer's grouped RMSNorm, one launch), the down(/inject) matmul, hc_lo, the up
// matmul and hc_gate_mean - no copy, no sync (src/model/qwen35/forward/hc.cpp). SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); family
// kernels.norm. The math is kernels/shared/hc_rows.h (also the host twins of the unit tests); written for any wave size
// (block_sum), so the gfx1201 set can include this same file when qwen4exp loads there. Prior art:
// progress/v0252-qwen4-hcgpu.PRIOR_ART.md (llama.cpp dsv4_hc_pre_gated / dsv4_hc_post, gufo HcCombineKernel).

#include "shared/hc_rows.h"
#include "shared/hc_rows_kernels.h"  // the kernels (shared with the gfx1201 set, v0252-qwen4-r97up)
