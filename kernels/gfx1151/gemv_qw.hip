// WHIRL device code (gfx1151 / RDNA 3.5): gemvqw<v>_q8_0, one-token Q8_0 int8 decode GEMV variants (v0252-qwen4-gemvq).
// SPDX-License-Identifier: Apache-2.0
// Not self-contained: included LAST by kernels/gfx1151/whirl_kernels_gfx1151.hip (no existing kernel moves); see shared/gemv_qw.h.
#define GQW_XS(b) xdv(xd + (b))  // gfx1151: packed scale words
#include "shared/gemv_qw.h"
#undef GQW_XS
