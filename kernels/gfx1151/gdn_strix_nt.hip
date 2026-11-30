// WHIRL device code (gfx1151 set). v0252-gemm8s3 (PLAN V1-53): gdn_sx_scan_nt = the GDN-8S chunk scan of gdn_strix.hip with the
// non-temporal hint on its f32 output stores (__builtin_nontemporal_store -> global_store_b32 ... glc slc dlc): the same
// arithmetic and the same bits; the 50 MB output then does not sit dirty in L2 / MALL when the K 6144 ssm_out GEMM runs.
// Opt-in: WHIRL_GDN_SX_NT=1 (config::gdnSxNtEnv). Included LAST in whirl_kernels_gfx1151.hip, so no existing kernel moves.
// SPDX-License-Identifier: Apache-2.0
#define GDNC_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))  // = gdn_strix.hip:40 (undefined at its end)
#define GDN_SX_SCAN_NAME gdn_sx_scan_nt
#define GDN_SX_OUT_STORE(p, v) __builtin_nontemporal_store((v), (p))
#include "gdn_sx_scan_body.h"
#undef GDN_SX_SCAN_NAME
#undef GDN_SX_OUT_STORE
#undef GDNC_WMMA
