// WHIRL device code (gfx1151 / RDNA 3.5): v0252-qwen4-pledev (PLAN V1-175) the qwen4exp PLE injection kernels ple_gate_x /
// ple_conv_inject in the gfx1151 code object - the same source as the gfx1201 set (kernels/shared/ple_rows_kernels.h, math
// kernels/shared/ple_rows.h); host launches in src/model/qwen35/forward/ple.cpp. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); family kernels.norm.

#include "shared/ple_rows.h"
#include "shared/ple_rows_kernels.h"


// v0252-qwen4-pleg (PLAN V1-169): ple_gate_xp, the parallel ple_gate_x of the balance / fast prefill (numerics flag ple_gatep).
// v0252-qwen4-r97pleg: moved token for token to kernels/shared/ple_gatep_kernels.h (the gfx1201 object has it too).
#include "shared/ple_gatep_kernels.h"
