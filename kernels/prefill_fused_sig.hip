// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-r97up (PLAN V1-169) the sigmoid-output-gate twins gated_norm_x16_sg /
// gated_norm_x16h_sg of the fused DeltaNet gated norms for qwen4exp - the same source as the gfx1151 set
// (kernels/shared/prefill_fused_sig_impl.h). The fp8 fused gated norms have no twins: whirl/gdn_gate.h applyTo clears them.
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves); family kernels.norm.

#include "shared/prefill_fused_sig_impl.h"
