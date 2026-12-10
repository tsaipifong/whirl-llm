// whirl-iso-ops-matmul-tests: the module ops.matmul (the matmul / GEMV / GEMM path choice (src/ops/matmul.cpp)) built with its declared dependencies only and run (ARCH-1 8.5 isolation,
// arch025-n8b1). The cases are tests/ops/ops_matmul_cases.inc, the file whirl-ops-tests (tests/ops/ops_tests.cpp) includes.
// SPDX-License-Identifier: Apache-2.0
#include "iso/iso_test.h"

#include "../../ops/ops_fakes.h"
#include "../../ops/ops_mat.h"
#include "../../ops/ops_matmul_cases.inc"

int main(int argc, char** argv) {
    return iso::run("ops.matmul",
                    {{"bit_classes", testBitClasses},
                     {"precise_rule", testPreciseRule},
                     {"matmul_path", testMatmulPath},
                     {"gemv_tile", testGemvTile},
                     {"gemv_k", testGemvK},  // v0251-a6port (feat026-ggemv), the order of whirl-ops-tests
                     {"gemvqw_sel", testGemvqwSel},  // v0252-qwen4-gemvq
                     {"gemv_wide", testGemvWide},
                     {"gemm", testOpsGemm},
                     {"gemmfq", testOpsGemmFq},
                     {"gemvhf32", testGemvhF32},  // v0252-c3port
                     {"gemm_tail", testOpsGemmTail},  // v0252-pp2k2 (F1 GEMM tail split)
                     {"gemm_w4s", testOpsGemmW4s},  // v0252-w4a4k2 (W4A4 fake-quant weight half)
                     {"w4s_gains", testOpsW4sGains},  // v0252-w4a4k2 round 3 (least-squares gains)
                     {"w4a4_takes", testOpsW4a4Takes},  // v0252-w4a4p (product W4A4 iu4 GEMM selection)
                     {"w4a4_lut_takes", testOpsW4a4LutTakes},  // v0252-w4a4p round 2 (the LUT form)
                     {"headq", testHeadSrc}},  // v0252-headq (main-decode head source + its GEMV entry)
                    argc, argv);
}
