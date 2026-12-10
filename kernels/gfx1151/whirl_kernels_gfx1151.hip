// WHIRL device code for gfx1151 (RDNA 3.5, Radeon 8060S): the kernel set of
// the gfx1151 code object, included by kernels/whirl_kernels.hip when the
// device compiler targets gfx1151.
// SPDX-License-Identifier: Apache-2.0
//
// Like the gfx1201 set, the files are fragments of one translation unit and
// the include order matters. Kernel names and argument ABIs match the gfx1201
// kernels (include/whirl/kernels_abi.h; gfx1151 adds the q4 KV format); families gfx1151 cannot run (fp8 /
// int8-dot WMMA, the WMMA mid-batch GEMV, the small-batch
// GEMM, vision) are simply absent, and the host picks the remaining paths
// from what the code object contains (KernelTable / kernels::Caps).

#include "common.hip"              // helpers, packed int8 scale words
#include "quant.hip"               // quant block decoders
#include "gemv_f.hip"              // f32-activation matvec
#include "gemm_prefill.hip"        // prefill GEMM (WMMA f16, configurations)
#include "gemm_small.hip"          // small-batch prefill GEMM (raw quantized stages)
#include "gemv_h.hip"              // precise decode / verify matmul (f16 activations)
#include "gemv_q.hip"              // int8 decode GEMV, multi-token, grouped ABI
#include "gemv_mr.hip"             // multi-row multi-token GEMV
#include "gemv_wunit.hip"          // Q4_K / Q5_K / IQ4_XS / MXFP4 GEMV units
#include "gemv_q6.hip"             // Q6_K GEMV family
#include "gemv_gk.hip"             // K-balanced MXFP4 multi-token GEMV (feat026-ggemv, WHIRL_GEMV_K)
#include "fused_decode.hip"        // decode fusions (norm+quant, fused DeltaNet)
#include "misc_rows_norm.hip"      // norms, rope, elementwise
#include "attn.hip"                // paged KV + decode / split / prefill attention
#include "attn_ws4.hip"            // 4-wave pipelined split-K decode attention (attn_ws4)
#include "gdn.hip"                 // Gated DeltaNet
#include "misc_kv_argmax.hip"      // kv_store, argmax (attn family; right after gdn.hip: code object unchanged)
#include "gdn_strix.hip"           // chunked DeltaNet prefill on f16 WMMA (strix-llama.cpp, MIT; GDN-8S opt-in)
#include "misc_probe_requant.hip"  // WMMA probes, Q6_K / Q8_0 -> Q4_K requant
#include "draft_pick.hip"          // 2-bit MTP draft head, token tables, picks
#include "gdn_ab.hip"              // GDN beta/alpha projection entries (gdn family; before moe.hip: code object unchanged)
#include "moe.hip"                 // mixture of experts (incl. MXFP4 generic entries)
#include "moe_prefill_mt.hip"      // feat026-moep: multi-fragment expert GEMMs, fused combine (v0251-a7port: gfx1151 default)
#include "sample_cand.hip"         // sampling candidates
#include "prefill_fused.hip"       // prefill activation fusions (f16)
#include "../moe_f.hip"            // precise MoE decode experts (f32 activations; shared with gfx1201)
#include "gemm_fq.hip"             // fused-dequant MXFP4 prefill GEMM gemmfq_c2 / _t2 (gemm family; v0251-a3port, LAST: no existing kernel moves)
#include "moe_router.hip"         // feat026-router: fused router logits + top-k (v0251-a11port: the 8060S default)
#include "moe_skip.hip"           // moeskip (fast): routing / grouping / combine / decode-expert twins (v0252-f5; LAST: no existing kernel moves)
#include "attn_sx.hip"             // v0252-strixc2: balance prefill attention from strix-llama.cpp fattn-rdna35 (MIT; LAST: no existing kernel moves)
#include "gemv_hg.hip"             // v0252-8sdec: grouped precise gemvh (gemvhg_<T>; LAST: no existing kernel moves)
#include "moe_prefill_fq.hip"       // v0252-8smoe2: moep twins - coalesced f16 down epilogue (C), fused-dequant expert GEMMs (E); opt-in (LAST: no existing kernel moves)
#include "moe_prefill_fx.hip"       // v0252-8sdet: COMB 6 order-independent fixed-point combine (gemm_moepdi_*, moe_fix_zero); opt-in (LAST: no existing kernel moves)
#include "gdn_select.hip"           // v0252-e1s8: capability marker whirl_cap_gdn_select of the DeltaNet select mode (LAST: no existing kernel moves)
#include "spec_accept_relax.hip"     // v0252-e1fast: spec_accept_relax_rows, the relaxacc accept decision on the device (LAST: no existing kernel moves)
#include "gdn_replay.hip"            // v0252-gdnrep: DeltaNet replay-mode twins gdn_conv_l2_rep / gdn_abconv_rep_<T> / gdn_step_norm_rep, opt-in (LAST: no existing kernel moves)
#include "gemm_w4a4p.hip"            // v0252-w4a4: W4A4 speed probe, bench-only w4a4p_* entries (no product path; LAST: no existing kernel moves)
#include "gemm_w4a4s.hip"            // v0252-w4a4k2: W4A4 fake-quant arm w4s_* (fast research switch WHIRL_W4A4_SIM, default off; LAST: no existing kernel moves)
#include "gemm_w4a4q.hip"            // v0252-w4a4p: PRODUCT W4A4 iu4 GEMM w4q_* (fast opt-in WHIRL_W4A4=1, default off; LAST: no existing kernel moves)
#include "gdn_sig.hip"               // v0252-qwen4-gdn: sigmoid-output-gate twins *_sg of the DeltaNet gated norm / step entries for qwen4exp (LAST: no existing kernel moves)
#include "prefill_fused_sig.hip"       // v0252-qwen4-gdn: sigmoid-output-gate twins gated_norm_x16_sg / _x16h_sg of the fused DeltaNet gated norms for qwen4exp (LAST: no existing kernel moves)
#include "hc_rows.hip"               // v0252-qwen4-hcgpu: hyper-connection kernels hc_comb_norm / hc_lo / hc_gate_mean for qwen4exp (LAST: no existing kernel moves)
#include "gemm_hcup.hip"             // v0252-qwen4-prefill c4: HC up GEMM + gate-mean epilogue hc_up_gm_q8_0 (gemm family; right after hc_rows.hip, where it was)
#include "qsa.hip"                   // v0252-qwen4-sparse: QSA indexer pooling / scores / top-k / block-sparse attention for qwen4exp past 2051 tokens (LAST: no existing kernel moves)
#include "ple_rows.hip"              // v0252-qwen4-pledev: PLE injection kernels ple_gate_x / ple_conv_inject for qwen4exp prefill (LAST: no existing kernel moves)
#include "gemm_fq8.hip"              // v0252-qwen4-gdnpf: fused-dequant Q8_0 prefill GEMM gemmfq8_<v>_q8_0 (gemm family; opt-in WHIRL_GDN_FQ8; LAST: no existing kernel moves)
#include "gdn_prep2.hip"             // v0252-qwen4-gdnpf c2: gdn_chunk_prep_s16, gdn_chunk_prep with a 2-way LDS bank map (gdn family; opt-in WHIRL_GDN_PREP16; LAST: no existing kernel moves)
#include "gemm_hcdn.hip"             // v0252-qwen4-hcfuse: HC down GEMM hc_down_ps_q8_0 (split-K partials, f32 xn read directly) + hc_lo_ps (gemm family; balance / fast prefill, WHIRL_HC_DNK; LAST: no existing kernel moves)
#include "hc_rows2.hip"              // v0252-qwen4-hcfuse: hc_comb_norm_v4, float4 hc_comb_norm for a balance / fast prefill (WHIRL_HC_CNV; LAST: no existing kernel moves)
#include "gemm_hcup2.hip"             // v0252-qwen4-hcfuse c4: hc_up_gm2_q8_0 / hc_up_gm2b_q8_0, hc_up_gm_q8_0 retiled (64 e x 4 streams per block, gate mean in registers; same bits; WHIRL_HC_UPGM2; LAST: no existing kernel moves)
#include "hc_rows2h.hip"             // v0252-qwen4-xnh8s: hc_comb_norm_v4xh, the norm writes res + the f16 xn only (norm family; WHIRL_HC_XNH; LAST: no existing kernel moves)
#include "gemm_hcuph.hip"            // v0252-qwen4-xnh8s: hc_up_gm_q8_0h, hc_up_gm_q8_0 reading the f16 xn (gemm family; WHIRL_HC_XNH; LAST: no existing kernel moves)
#include "gemm_hcupv.hip"            // v0252-qwen4-8shcup: hc_up_gmv_q8_0 / hc_up_gmv_q8_0h, hc_up_gm_q8_0 / _h with a float4 epilogue + early xn (same bits; WHIRL_HC_UPEPI; LAST: no existing kernel moves)
#include "hc_rows2t.hip"             // v0252-qwen4-8hcn: hc_comb_norm_v4xt, hc_comb_norm_v4xh token-major (one block per token, x read once; same bits; WHIRL_HC_XNT; LAST: no existing kernel moves)
#include "gemv_qw.hip"               // v0252-qwen4-gemvq: gemvqw<v>_q8_0, one-token Q8_0 int8 GEMV variants (gemv family; WHIRL_GEMVQW; LAST: no existing kernel moves)
