// WHIRL device code: the single translation unit compiled once per GPU
// architecture into an embedded code object.
// SPDX-License-Identifier: Apache-2.0
//
// The inference kernels are split by family into the files below. They are
// fragments of one translation unit (later files use helpers, templates and
// macros of earlier ones), so the include order matters and matches the
// order of the original single-file source; kernel names, argument ABIs and
// generated code are unchanged by the split. The host-side view (argument
// structs, kernel names, launch tables) is include/whirl/kernels_abi.h.
//
// gfx1201 (RDNA 4) carries the full set. The gfx1151 (RDNA 3.5) set lives in
// kernels/gfx1151/ (same kernel names and ABIs, gfx11 WMMA fragments, no fp8).

#include <hip/hip_runtime.h>

#include "smoke.hip"

#if !defined(__gfx1151__)
#include "common.hip"              // helpers, quant block decoders
#include "gemv_f.hip"              // f32-activation matvec
#include "gemm_prefill.hip"        // prefill GEMM (WMMA f16, configurations)
#include "gemv_q.hip"              // int8 decode GEMV, multi-token, grouped ABI
#include "gemv_mr.hip"             // multi-row multi-token GEMV
#include "gemv_w.hip"              // mid-batch WMMA GEMV
#include "gemv_wp.hip"             // pipelined mid-batch WMMA GEMV
#include "gemv_wx.hip"             // wide mid-batch WMMA GEMV (17..32 tokens)
#include "fused_decode.hip"        // decode fusions (norm+quant, fused DeltaNet)
#include "misc_rows_norm.hip"      // get_rows, norms, rope, elementwise
#include "attn.hip"                // paged KV + decode / split / prefill attention
#include "gdn_prefill.hip"         // Gated DeltaNet per-token and chunked f32
#include "gdn_prefill_wmma.hip"    // Gated DeltaNet chunked prefill on WMMA
#include "prefill_fused.hip"       // prefill activation fusions
#include "attn_prefill_kp.hip"     // prefill attention (key-split pairs)
#include "gdn_seq.hip"             // DeltaNet conv / state / sequential scan
#include "misc_kv_argmax.hip"      // kv_store, argmax
#include "misc_probe_requant.hip"  // WMMA probes, Q6_K -> Q4_K requant
#include "draft_d2.hip"            // 2-bit MTP draft head
#include "sample_pick.hip"         // token tables, greedy / draft picks
#include "gdn_ab.hip"              // GDN beta/alpha projection entries (gdn family; before moe.hip: code object unchanged)
#include "moe.hip"                 // mixture of experts
#include "sample_cand.hip"         // sampling candidates
#include "gemm_fp8.hip"            // MXFP4 x fp8 GEMM
#include "gemm_fp8t.hip"           // fragment-tiled fp8 / f16 GEMM
#include "gemm_small.hip"          // small-batch prefill GEMM
#include "gemv_h.hip"              // precise decode / verify matmul (f16 activations)
#include "moe_mxfp4.hip"           // MXFP4 routed experts (decode, fp8 grouped GEMM)
#include "moe_f.hip"               // precise MoE decode experts (f32 activations)
#include "attn_kgv.hip"            // prefill attention candidates attn_kgv / attn_kgk (v0252-c1port C1; LAST: no existing kernel moves)
#include "moe_router.hip"          // fused router logits + top-k (v0252-c5port: the R9700 default; last: no kernel moves)
#include "gemv_hv.hip"             // precise gemvh candidates + tune table (v0252-c2port; LAST: no existing kernel moves)
#include "gemv_hf.hip"             // precise gemvh on f32 input + the gemvh tile (v0252-c3port; after the shipped set)
#include "moe_fused.hip"           // precise MoE decode: routed + shared gate/up + SwiGLU in one launch (v0252-c3port; LAST)
#include "attn_ws4r.hip"           // 4-wave pipelined decode / verify attention == attn_wsplit1 / 2 (v0252-ws4r97; LAST: no kernel moves)
#include "moe_combine_h.hip"       // balance / fast MoE prefill: combine over f16 moe_yd (v0252-moedf16; LAST: no kernel moves)
#include "moe_silu_w.hip"          // silu_mul_x8h for short rows, one wave per row (v0252-silu; LAST: no existing kernel moves)
#include "moe_skip.hip"            // moeskip (fast): routing / grouping / combine / decode-expert twins (v0252-f5; after attn_kgv: LAST)
#include "sample_argmax_mb.hip"     // multi-block verify argmax + F1 rank twin (v0252-f1arg; LAST: no existing kernel moves)
#include "gdn_sig.hip"              // v0252-qwen4-r97up: sigmoid-gate twins gdn_gated_norm_sg / gdn_step_norm_sg for qwen4exp (LAST: no existing kernel moves)
#include "prefill_fused_sig.hip"    // v0252-qwen4-r97up: sigmoid-gate twins gated_norm_x16_sg / _x16h_sg for qwen4exp (LAST: no existing kernel moves)
#include "hc_rows.hip"              // v0252-qwen4-r97up: hyper-connection kernels hc_comb_norm / hc_lo / hc_gate_mean for qwen4exp (LAST)
#include "qsa.hip"                  // v0252-qwen4-r97qsa: QSA indexer pooling / scores / top-k / sparse attention / vis bits for qwen4exp (LAST)
#include "qsa_kgm.hip"              // v0252-qwen4-r97qsa: WMMA sparse prefill attention qsa_kgm2 / 4 (attn_kgv + vis mask; balance / fast; LAST)
#include "ple_rows.hip"             // v0252-qwen4-pledev: PLE injection kernels ple_gate_x / ple_conv_inject for qwen4exp prefill (LAST)
#include "gemm_hcdn.hip"            // v0252-qwen4-hcfuse: HC down split-K GEMM hc_down_ps_q8_0 + hc_lo_ps for a balance / fast qwen4exp prefill (gemm family; LAST)
#include "hc_rows2.hip"             // v0252-qwen4-hcfuse: hc_comb_norm_v4, float4 hc_comb_norm for a balance / fast prefill (norm family; LAST)
#include "gemm_hcup2.hip"           // v0252-qwen4-hcfuse c4: hc_up_gm2_q8_0, HC up GEMM + gate mean in registers (balance / fast prefill; WHIRL_HC_UPGM2; LAST)
#include "gemm_hcdnr.hip"           // v0252-qwen4-r97hcdn / -r97hcgap: hc_dnr_q8_0 / hc_dnr64_q8_0, split-K twin of gemmh for the HC down GEMM (balance / fast prefill; WHIRL_HC_DNR; LAST)
#include "gemv_hw.hip"              // v0252-qwen4-r97dec: gemvhw_q8_0 / gemvhw2_q8_0, multi-wave precise decode matmul (same bits as gemvh; LAST)
#include "gemv_qw.hip"              // v0252-qwen4-gemvq: gemvqw<v>_q8_0, one-token Q8_0 int8 GEMV variants (balance / fast decode; LAST)
#if defined(WHIRL_G8_PROBES)
#include "moe_g8probe.hip"          // v0252-qwen4-r97moe: timing-only gemm8r_moeh probe twins (scratch code object only; never in the product object)
#endif
#endif

#if defined(__gfx1151__)
#include "gfx1151/whirl_kernels_gfx1151.hip"  // RDNA 3.5 kernel set
#endif

#include "spec_sample.hip"           // speculative sampling of MTP drafts (both kernel sets)
#include "dflash.hip"                // DFlash2 drafter: dynamic conv, top-k, selector lattice / walk, attention
                                     // (both kernel sets: plain f32 code, h2f from either common.hip)
#include "spec_accept.hip"           // feat026-acc device accept decision (both kernel sets; v0252-e1p1: LAST, no kernel moves)
#include "e1_inputs.hip"             // E1 next-cycle inputs on the device: set_rows_dp, rmsnorm_q8_rows_dv (both kernel sets;
                                     // v0252-e1p1b: LAST, no kernel moves)
