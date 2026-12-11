// WHIRL device code (gfx1201 / RDNA 4): gemvqw<v>_q8_0, one-token Q8_0 int8 decode GEMV variants (v0252-qwen4-gemvq).
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST in the gfx1201 block of whirl_kernels.hip (no existing kernel moves); see shared/gemv_qw.h.
#define GQW_XS(b) xd[b]  // gfx1201: plain float scales
#include "shared/gemv_qw.h"
#undef GQW_XS
