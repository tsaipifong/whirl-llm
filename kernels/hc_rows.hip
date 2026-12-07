// WHIRL device code (gfx1201 / RDNA 4): v0252-qwen4-r97up (PLAN V1-169) the qwen4exp hyper-connection kernels hc_comb_norm /
// hc_lo / hc_gate_mean in the gfx1201 code object - the same source as the gfx1151 set (kernels/shared/hc_rows_kernels.h, math
// kernels/shared/hc_rows.h); host launches in src/model/qwen35/forward/hc.cpp. SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/whirl_kernels.hip (no existing kernel moves); family kernels.norm.

#include "shared/hc_rows.h"
#include "shared/hc_rows_kernels.h"
