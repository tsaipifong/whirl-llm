// arch025-i6vis (rule I6, X4 K4): every WHIRL_* name the source reads that the SSD tier fingerprint DOES hash.
// tests/cache/cache_tests.cpp testFingerprintEnvClassified() scans src/ and include/ for WHIRL_* names; each one must be
// either skipped by fingerprintEnvKept() (src/cache/fingerprint.cpp: test / debug / dump / size / path switches that
// change no kernel and no KV format) or listed here (it can change what is computed or stored, so a cache written
// without it must not be restored with it). A new name in neither place fails the test: decide which, in the same
// commit (I6). A name here that the source no longer reads also fails (the list cannot go stale).
// SPDX-License-Identifier: Apache-2.0
#pragma once

static const char* const k_fp_hashed[] = {
    "WHIRL_ACT_FUSE",  // src/common/numerics.cpp
    "WHIRL_ARGMAX_MB",  // src/config/env_snapshot.cpp (v0252-f1arg3: other kernels, same bits; hashed as MOE_FUSE)
    "WHIRL_ATTN_DQ4",  // src/common/numerics.cpp
    "WHIRL_ATTN_DQF",  // src/common/numerics.cpp
    "WHIRL_ATTN_I4PF",  // src/common/numerics.cpp (v0252-8sattn3: other kernels, same bits as the int4 form; hashed as DQ4_ORDER)
    "WHIRL_ATTN_I4QK",  // src/common/numerics.cpp (v0252-8sfp: fast int4 Q.K^T prefill attention off when "0")
    "WHIRL_W4A4_SIM",  // src/common/numerics.cpp (v0252-w4a4k2: fast W4A4 fake-quant prefill GEMM arm, other bits)
    "WHIRL_W4A4",  // src/common/numerics.cpp (v0252-w4a4p: fast product W4A4 iu4 prefill GEMM, other bits)
    "WHIRL_ATTN_KG",  // src/common/numerics.cpp
    "WHIRL_ATTN_KGVAR",  // src/common/numerics.cpp (feat026-attnkg97, v0252-c1port)
    "WHIRL_ATTN_KX",  // src/common/numerics.cpp
    "WHIRL_ATTN_LSPLIT",  // src/common/numerics.cpp (v0252-l2split: another split partition in balance / fast, other bits)
    "WHIRL_ATTN_PFX",  // src/common/numerics.cpp (v0252-attnlat: another kernel, same bits as attn_prefill_wmma; hashed like ATTN_WS4R)
    "WHIRL_ATTN_SEG",  // src/common/numerics.cpp
    "WHIRL_ATTN_SX",  // src/common/numerics.cpp (v0252-strixc2: balance attn_sx off when "0")
    "WHIRL_ATTN_SXN",  // src/common/numerics.cpp (v0252-attnsx: another kernel, same bits as attn_sx<NP>; hashed like ATTN_PFX)
    "WHIRL_ATTN_WIDE",  // src/common/numerics.cpp
    "WHIRL_ATTN_WS4",  // src/common/numerics.cpp
    "WHIRL_ATTN_WS4R",  // src/common/numerics.cpp (v0252-ws4r97b: other kernels, same bits; hashed like ATTN_KGVAR)
    "WHIRL_BENCH_MAX_BATCH",  // src/cli/cmd_bench.cpp
    "WHIRL_CODE_OBJECT",  // src/config/env_snapshot.cpp
    "WHIRL_DBG",  // src/common/numerics.cpp
    "WHIRL_DEVICE",  // src/config/env_snapshot.cpp
    "WHIRL_DFLASH_CAPTURE_ROWS",  // include/whirl/dflash_policy.h
    "WHIRL_DFLASH_NMIN",  // include/whirl/dflash_policy.h
    "WHIRL_DFLASH_PMIN",  // include/whirl/dflash_policy.h
    "WHIRL_DFLASH_WARM",  // include/whirl/dflash_policy.h
    "WHIRL_DQ4_DYN",  // src/common/numerics.cpp
    "WHIRL_DQ4_MINKEYS",  // src/common/numerics.cpp (v0252-8sq4 F8 split: another q4 decode partition in fast; hashed like FD_SPLITS)
    "WHIRL_DQ4_ORDER",  // src/common/numerics.cpp (v0252-8sq4 F8 order: attn_dq4o, same partials; hashed like DQ4_DYN)
    "WHIRL_DQ4_SPLITS",  // src/common/numerics.cpp (v0252-8sq5: the q4 decode split count, another partition in fast; hashed like DQ4_MINKEYS)
    "WHIRL_DQ_FULL",  // src/model/loader.cpp (v0252-kvlong2: =0 the FFN-sized prefill dequant copy; q8h may take other kernels)
    "WHIRL_DRAFT_HEAD",  // src/cli/cmd_bench.cpp
    "WHIRL_DRAFT_MODEL",  // src/cli/build_model.cpp
    "WHIRL_DRAFT_VOCAB",  // src/cli/build_model.cpp
    "WHIRL_DRAFT_WINDOW",  // src/common/numerics.cpp
    "WHIRL_DRAFT_WINDOW_MIN",  // src/common/numerics.cpp
    "WHIRL_E1",  // src/config/run_settings.h (v0252-e1p1b, E1 device inputs: hashed like WHIRL_SPEC_ACC - conservative; the reply does not depend on it)
    "WHIRL_E1_GROW",  // src/config/run_settings.h (v0252-swe1 round 2: how the E1 lookahead's draft count grows - hashed like WHIRL_E1, conservative; greedy precise / balance replies do not depend on it, fast ones may)
    "WHIRL_FAST_KVQ8H",  // src/config/env_snapshot.cpp (v0252-8sq4 fallback: fast MoE KV format q8h instead of q4)
    "WHIRL_FDQ8S",  // src/config/env_snapshot.cpp (v0251-a3port: gemmfq slot; bitwise-equal, hashed like ACT_FUSE / GEMMH)
    "WHIRL_FDQ8S_MIN",  // src/config/env_snapshot.cpp (v0251-a3port: gemmfq row threshold)
    "WHIRL_FD_SPLITS",  // src/config/env_snapshot.cpp
    "WHIRL_FFN_H16",  // src/common/numerics.cpp
    "WHIRL_FLOAT_GEMV",  // src/common/numerics.cpp
    "WHIRL_FP8",  // src/common/numerics.cpp
    "WHIRL_FP8_MASK",  // src/common/numerics.cpp
    "WHIRL_FQ_RASTER",  // src/kernels_host/kernels_abi.cpp (v0252-8sbal: gemmfq grouped-raster prototype per slot; bitwise-equal, hashed like FDQ8S)
    "WHIRL_G8T",  // src/common/numerics.cpp
    "WHIRL_GDN_BA",  // src/common/numerics.cpp
    "WHIRL_GDN_IN2",  // src/common/numerics.cpp
    "WHIRL_GDN_REPLAY",  // src/cli/cmd_golden.cpp
    "WHIRL_GDN_SEQ",  // src/common/numerics.cpp
    "WHIRL_GDN_STRIX",  // src/common/numerics.cpp
    "WHIRL_GDN_STRIX_MIN",  // src/common/numerics.cpp
    "WHIRL_GDN_V0",  // src/common/numerics.cpp
    "WHIRL_GDN_WMMA",  // src/common/numerics.cpp
    "WHIRL_GEMMH",  // src/common/numerics.cpp
    "WHIRL_GEMMHQ",  // src/common/numerics.cpp
    "WHIRL_GEMM_TAIL",  // src/config/env_snapshot.cpp (v0252-pp2k2: GEMM token-tail split; bitwise-equal, hashed like FDQ8S / GEMMH)
    "WHIRL_GEMVHW",  // src/kernels_host/kernels_abi.cpp (v0252-qwen4-r97dec: multi-wave gemvh tile limit, same bits)
    "WHIRL_GEMVH_F32",  // src/common/numerics.cpp (feat026-moedec, v0252-c3port: other kernels, same bits)
    "WHIRL_GEMVH_GRP",  // src/common/numerics.cpp (v0252-8sdec: grouped gemvh launch, same bits)
    "WHIRL_GEMVH_WAVES",  // src/kernels_host/kernels_abi.cpp
    "WHIRL_GEMVQW",  // src/kernels_host/kernels_abi.cpp (v0252-qwen4-gemvq: one-token Q8_0 int8 GEMV variant; gqu / gqw same bits, gqk balance / fast order)
    "WHIRL_GEMVX_VARIANT",  // src/kernels_host/kernels_abi.cpp
    "WHIRL_GEMV_BITWISE_FLOAT",  // src/config/env_snapshot.cpp
    "WHIRL_GEMV_K",  // src/config/env_snapshot.cpp (v0251-a6port)
    "WHIRL_GEMV_MAX",  // src/common/numerics.cpp
    "WHIRL_GEMV_R",  // src/config/env_snapshot.cpp
    "WHIRL_GEMV_W",  // src/config/env_snapshot.cpp
    "WHIRL_GEMV_WH",  // src/config/env_snapshot.cpp
    "WHIRL_GOV_HOLD_S",  // src/server/server_main.cpp
    "WHIRL_GOV_RECOVER_S",  // src/server/server_main.cpp
    "WHIRL_GPU_RESTRICT",  // src/hip/gpu_restrict.cpp
    "WHIRL_GV_GROUP",  // src/common/numerics.cpp
    "WHIRL_GV_NMAX",  // src/common/numerics.cpp
    "WHIRL_HEADQ",  // src/common/numerics.cpp (v0252-headq: Q4_K copy of the output head in fast, other logits)
    "WHIRL_HEAD_CHUNK",  // src/common/numerics.cpp
    "WHIRL_HEAD_GEMVX",  // src/config/env_snapshot.cpp
    "WHIRL_HIP_DEVICE",  // src/cli/build_model.cpp
    "WHIRL_KV",  // src/common/numerics.cpp
    "WHIRL_KV_IDLE_FLUSH_MS",  // src/server/server_main.cpp
    "WHIRL_KV_SSD_DEDUP",  // src/server/server_main.cpp
    "WHIRL_KV_SSD_EXPIRE_S",  // src/server/server_main.cpp
    "WHIRL_KV_SSD_MODE",  // src/server/server_main.cpp
    "WHIRL_KV_SUPERSEDE",  // src/server/server_main.cpp
    "WHIRL_MAX_CTX",  // src/cli/cmd_chat.cpp
    "WHIRL_MMPROJ",  // src/server/server_main.cpp
    "WHIRL_MODE",  // src/cli/build_model.cpp
    "WHIRL_MOE_BN",  // src/common/numerics.cpp
    "WHIRL_MOE_FP8",  // src/common/numerics.cpp
    "WHIRL_MOE_MXW",  // src/common/numerics.cpp
    "WHIRL_MOE_RBF",  // src/common/numerics.cpp
    "WHIRL_MOEP_GU",    // src/common/numerics.cpp (feat026-moep, v0251-a7port)
    "WHIRL_MOEP_DN",    // src/common/numerics.cpp
    "WHIRL_MOEP_COMB",  // src/common/numerics.cpp
    "WHIRL_MOEP_GUW",   // src/common/numerics.cpp (v0252-8smoe: routing-aware wide moep gate + up tile; same bits, hashed like MOEP_GU)
    "WHIRL_MOEP_DHS",   // src/common/numerics.cpp (v0252-8smoe2 C: coalesced f16 down epilogue; same bits, hashed like MOEP_GU)
    "WHIRL_MOEP_DNA",   // src/common/numerics.cpp (v0252-8smoe2 D: COMB 5 atomic down variant; hashed like MOEP_COMB)
    "WHIRL_MOEP_FQ",    // src/common/numerics.cpp (v0252-8smoe2 E: fused-dequant moep twins; same bits, hashed like MOEP_GU)
    "WHIRL_MOER_Q8",  // src/model/qwen35/forward/ffn.cpp (v0252-qwen4-shared c1: gfx1201 gemmr Q8_0 twins for Q8_0 expert layers; same values)
    "WHIRL_MOEP_Q8",  // src/model/qwen35/forward/ffn.cpp (v0252-qwen4-prefill c5: moep for Q8_0 expert layers, opt-in; balance COMB changes bits)
    "WHIRL_FAST_EXPMX",  // src/config/env_snapshot.cpp (v0252-qwen4-fastmx: fast Q8_0 routed experts requantized to MXFP4 at load, other bits; fast only)
    "WHIRL_FASTDMX",  // src/config/env_snapshot.cpp (v0252-qwen4-fastdmx: fast qwen4exp dense Q8_0 matrices requantized to MXFP4 at load, other bits; fast only)
    "WHIRL_MOEP_MIXED",  // src/config/env_snapshot.cpp (v0252-qwen4-prefill c1: moep plan for mixed Q8_0 / MXFP4 expert files; balance COMB changes bits)
    "WHIRL_MOE_RFUSE",  // src/common/numerics.cpp (feat026-router, v0251-a11port)
    "WHIRL_MOE_FUSE",   // src/common/numerics.cpp (feat026-moedec, v0252-c3port: other kernels, same bits; hashed as MOE_RFUSE)
    "WHIRL_MOESKIP",  // src/common/numerics.cpp (feat027 moeskip, v0252-f5: fast-only, drops routed MoE experts)
    "WHIRL_MOE_WIDE",  // src/common/numerics.cpp
    "WHIRL_MTP",  // src/cli/cmd_bench.cpp
    "WHIRL_MTP_ADAPT",  // src/cli/decode.cpp
    "WHIRL_MTP_BATCH_DRAFTS",  // src/server/server_main.cpp
    "WHIRL_MTP_DRAFTS",  // src/cli/decode.cpp
    "WHIRL_MTP_FULLHEAD",  // src/cli/cmd_bench.cpp
    "WHIRL_MTP_NMIN",  // src/cli/decode.cpp
    "WHIRL_MTP_PMIN",  // src/cli/decode.cpp
    "WHIRL_MTP_Q4",  // src/cli/cmd_bench.cpp
    "WHIRL_NAIVE_ATTN",  // src/common/numerics.cpp
    "WHIRL_NDLA",  // src/config/run_settings.h (v0252-ndla: no-draft lookahead on the E1 ring - hashed like WHIRL_E1, conservative; the reply does not depend on it)
    "WHIRL_NGRAM",  // src/cli/decode.cpp
    "WHIRL_NGRAM_FORCE",  // src/cli/decode.cpp
    "WHIRL_NGRAM_MAX",  // src/cli/decode.cpp
    "WHIRL_NGRAM_MIN",  // src/cli/decode.cpp
    "WHIRL_NGRAM_SLOPE",  // src/cli/decode.cpp
    "WHIRL_NO_FUSE",  // src/common/numerics.cpp
    "WHIRL_NO_GRAPH",  // src/common/numerics.cpp
    "WHIRL_POOL_BUDGET_MARGIN_MB",  // src/server/server_main.cpp
    "WHIRL_POOL_RESERVE_MB",  // src/server/server_main.cpp
    "WHIRL_PREC_GEMVH",  // src/config/env_snapshot.cpp
    "WHIRL_PREC_GS",  // src/config/env_snapshot.cpp
    "WHIRL_PREFILL_BATCH",  // src/cli/build_model.cpp
    "WHIRL_PREFILL_CHUNK",  // src/cli/common.cpp
    "WHIRL_Q3K_U16",  // src/kernels_host/kernels_abi.cpp
    "WHIRL_Q4_RELAXED",  // src/common/numerics.cpp
    "WHIRL_G8P_PROBE",  // src/model/qwen35/forward/q4prof.h (v0252-qwen4-r97moe: R9700 fp8 MoE prefill probe arms skip decode / WMMA, other bits; measurement only)
    "WHIRL_Q4PROF",  // src/model/qwen35/forward/q4prof.h (v0252-qwen4-prof: the unfused qwen4exp combine / norm path, other bits in balance / fast)
    "WHIRL_Q4MTP_KVONLY",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-mtppf: the MTP KV-only pass, same MTP KV bits; hashed to be safe)
    "WHIRL_HC_TUNE",  // src/config/env_snapshot.cpp (v0252-qwen4-prefill c2: HC mixer GEMMs in the prefill tune; same bits, hashed to be safe)
    "WHIRL_HC_UPGM",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-prefill c4: up GEMM + gate-mean epilogue; same bits, hashed to be safe)
    "WHIRL_DENSE_FQ8",  // src/config/env_snapshot.cpp (v0252-qwen4-8sdfq8: fused-dequant Q8_0 GEMM for the dense Q8_0 dequant plans; same bits, hashed like GDN_FQ8)
    "WHIRL_GDN_FQ8",  // src/model/qwen35/forward/gdn.cpp (v0252-qwen4-gdnpf: fused-dequant Q8_0 GEMM for the DeltaNet projections; same bits, hashed to be safe)
    "WHIRL_GDN_PREP16",  // src/model/qwen35/forward/gdn.cpp (v0252-qwen4-gdnpf c2: gdn_chunk_prep_s16 for the precise f32 chunk prep; same bits, hashed to be safe)
    "WHIRL_HC_XH",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-prefill c3: f16 norm copy, opt-in; same bits, hashed to be safe)
    "WHIRL_HC_XNT",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-8hcn: token-major f16-xn norm, default on; same bits, hashed to be safe)
    "WHIRL_HC_DNK",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-hcfuse: split-K HC down GEMM of a balance / fast prefill; other sum order, other bits)
    "WHIRL_HC_DNR",  // src/common/numerics.cpp (v0252-qwen4-r97hcdn / -r97hcgap / -hcdnrdef: plan flag hc_dnr, split-K gemmh twin for the HC down GEMM of a gfx1201 balance / fast prefill, default gfx1201 balance "2f"; other sum order, other bits, in bitsKey)
    "WHIRL_HC_CNV",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-hcfuse c3: float4 combine + grouped norm of a balance / fast prefill, default on gfx1151; other sum order, other bits)
    "WHIRL_HC_UPEPI",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-r97hcup: float4 gate-mean epilogue of hc_up_gm2_q8_0 on gfx1201, balance / fast prefill; same per-element math, hashed to be safe)
    "WHIRL_HC_XNH",  // src/common/numerics.cpp (v0252-qwen4-r97up16 / -xnhdef: plan flag hc_xnh, the HC norm keeps xn only as f16 in a balance / fast prefill; other bits, in bitsKey)
    "WHIRL_HC_UPGM2",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-hcfuse c4: HC up GEMM + gate mean in registers; gfx1151 same bits, gfx1201 balance / fast other bits)
    "WHIRL_Q4VPOOL",  // src/model/qwen35/forward/hc.cpp (v0252-qwen4-mtppf: where a verify's QSA indexer rows are pooled, same cache bits; hashed to be safe)
    "WHIRL_PLE_DEV",  // src/model/qwen35/forward/ple.cpp (v0252-qwen4-pledev: the prefill PLE injection on the device; same bits as the host path, hashed to be safe)
    "WHIRL_PLE_EARLY",    // src/model/qwen35/forward/ple.cpp (v0252-qwen4-pleov: a prefill block's PLE table read before the embedding; host work moved in time, same bits)
    "WHIRL_PLE_THREADS",  // src/config/env_snapshot.cpp (v0252-qwen4-pleov: host threads of a prefill's n-gram row fetch, default 8, =1 one thread; same bits)
    "WHIRL_PLE_WARM",     // src/model/qwen35/forward/ple.cpp (v0252-qwen4-pleov: the PLE host state at load instead of the first block; same bits)
    "WHIRL_QSA_SCORE8",  // src/model/qwen35/forward/qsa.cpp (v0252-qwen4-qsaunion: 8-row indexer score tiles, the same scores; hashed to be safe)
    "WHIRL_QSA_SPARSE",  // src/config/env_snapshot.cpp (v0252-qwen4-sparse: qwen4exp block-sparse QSA past 2051 tokens, other attention and indexer-cache contents)
    "WHIRL_GEMMH16",  // src/common/numerics.cpp (v0252-qwen4-r97gemmo: plan flag gemmh16, the 16-wave gemmh twins; same bits, hashed to be safe)
    "WHIRL_HC_UPOCC8S",  // src/common/numerics.cpp + src/model/qwen35/forward/hc.cpp (v0252-qwen4-8shcupo: plan flag hc_upocc8s, the less-LDS gfx1151 HC up GEMM; same bits, hashed to be safe)
    "WHIRL_GDN_SCSPLIT",  // src/common/numerics.cpp + src/model/qwen35/forward/gdn.cpp (v0252-qwen4-8sgdnsc: plan flag gdn_scsplit, the column-split strix scan; same bits, hashed to be safe)
    "WHIRL_PLE_GATEP",  // src/common/numerics.cpp + src/model/qwen35/forward/ple.cpp (v0252-qwen4-pleg: plan flag ple_gatep, parallel PLE gate kernel of a balance / fast prefill, gfx1151 only; other gate / norm bits, in bitsKey)
    "WHIRL_PLE_GATES",  // src/common/numerics.cpp + src/model/qwen35/forward/ple.cpp (v0252-qwen4-r97pleg: plan flag ple_gates, ple_gate_xs; same bits, hashed to be safe)
    "WHIRL_QSA_PFDEV",  // src/common/numerics.cpp + src/model/qwen35/forward/qsa.cpp (v0252-qwen4-r97c0: plan flag qsa_pfdev, device-written QSA prefill cache rows in balance / fast, default gfx1201 on; other pooled-key bits, in bitsKey)
    "WHIRL_QSA_CHUNK",  // src/model/qwen35/forward/qsa.cpp (v0252-qwen4-qsaunion: rows per QSA score / top-k launch; same bits, hashed to be safe)
    "WHIRL_QSA_TOPK",  // src/model/qwen35/forward/qsa.cpp (v0252-qwen4-qsaunion: radix top-k, the same selection; hashed to be safe)
    "WHIRL_QSA_WMMA",  // src/model/qwen35/forward/qsa.cpp (v0252-qwen4-qsagpu: the WMMA sparse prefill attention, other bits in balance / fast)
    "WHIRL_Q8DEC",  // src/common/numerics.cpp
    "WHIRL_RELAX",  // src/common/numerics.cpp
    "WHIRL_RELAX_ALPHA",  // src/common/numerics.cpp
    "WHIRL_RELAX_DELTA",  // src/common/numerics.cpp
    "WHIRL_RELAX_EPS",  // src/common/numerics.cpp
    "WHIRL_RELAX_K",  // src/common/numerics.cpp
    "WHIRL_SERVE_CKPTS",  // src/server/server_main.cpp
    "WHIRL_SLOT_DRAFTS",  // src/server/server_main.cpp
    "WHIRL_SNAP_SETS",  // src/server/server_main.cpp
    "WHIRL_SPEC_ACC",  // src/config/run_settings.h (v0252-e1p1, feat026-acc: hashed, as in feat026-acc-r1 - conservative; the reply does not depend on it)
    "WHIRL_SPEC_SAMPLE",  // src/common/numerics.cpp
    "WHIRL_SYS_CKPTS",  // src/server/server_main.cpp
    "WHIRL_SYS_MIN",  // src/cli/common.cpp
    "WHIRL_TAIL_CK",  // src/cli/common.cpp
    "WHIRL_TAIL_CK_IN_FWD",  // src/config/run_settings.h (v0252-tailck8s: the in-forward TAIL-CK A/B switch; same bits, hashed like WHIRL_TAIL_CK - conservative)
    "WHIRL_THINK",  // src/cli/common.cpp
    "WHIRL_TUNE_COLD",  // src/cli/build_model.cpp
    "WHIRL_TUNE_MASK",  // src/cli/build_model.cpp
    "WHIRL_VIS_CACHE_MB",  // src/server/server_main.cpp
    "WHIRL_VIS_CKPT_MIN",  // src/cli/common.cpp
    "WHIRL_VIS_IDLE_S",  // src/server/server_main.cpp
    "WHIRL_VIS_MODE",  // src/cli/cmd_chat.cpp
    "WHIRL_VIS_PRE",  // src/vision/vis_cli.cpp
    "WHIRL_VRAM_HEADROOM_MB",  // src/server/server_main.cpp
    "WHIRL_VRAM_LIMIT_MB",  // src/common/vram_limit.cpp
    "WHIRL_WIDE_VERIFY",  // src/common/numerics.cpp
    // pre-0.2.5 diagnostics that are still hashed, as before this change (moving one to the skip list changes the
    // fingerprint of a user who sets it: one cache miss). Follow-up candidates for the skip list, not changed here.
    "WHIRL_DFLASH_DUMP",  // src/cli/cmd_chat.cpp
    "WHIRL_DFLASH_PROF",  // src/config/env_snapshot.cpp
    "WHIRL_DUMP_AT",  // src/cli/cmd_chat.cpp
    "WHIRL_DUMP_FROM",  // src/cli/cmd_chat.cpp
    "WHIRL_DUMP_LOGITS",  // src/cli/cmd_chat.cpp
    "WHIRL_DUMP_MOE",  // src/cli/cmd_chat.cpp
    "WHIRL_DUMP_ROWS",  // src/cli/cmd_chat.cpp
    "WHIRL_FAKE_DEDICATED_GB",  // src/hip/uma_mem.cpp
    "WHIRL_LOAD_DEBUG",  // src/cli/build_model.cpp
    "WHIRL_NGRAM_DEBUG",  // src/cli/decode.cpp
    "WHIRL_PRINT_IDS",  // src/cli/cmd_chat.cpp
    "WHIRL_TOKENIZE_ONLY",  // src/cli/cmd_chat.cpp
    "WHIRL_TRACE_TPS",  // src/cli/cmd_chat.cpp
    "WHIRL_UMA_CHECK",  // src/hip/uma_mem.cpp
    "WHIRL_VIS_DUMP",  // src/cli/cmd_chat.cpp
    "WHIRL_VIS_DUMP_RGB",  // src/vision/vis_cli.cpp
    "WHIRL_VIS_PROF",  // src/vision/vis_cli.cpp
    // arch025-lane1 leg 5 (N10): server_main read these through its local envOn() wrapper, a call form the scanner
    // does not match, so the check never saw them. fingerprintEnv() hashed every one of them before and after N10
    // (it hashes every set WHIRL_* outside the skip list); listed here as hashed, i.e. the fingerprint is unchanged.
    "WHIRL_CKPT_HOST",  // src/server/server_main.cpp
    "WHIRL_COLD_RESUME",  // src/server/server_main.cpp
    "WHIRL_EMBD_HOST",  // src/server/server_main.cpp
    "WHIRL_FIT_CHECK",  // src/server/server_main.cpp
    "WHIRL_GOVERNOR",  // src/server/server_main.cpp
    "WHIRL_HIP_CACHE_LIMIT",  // src/server/server_main.cpp
    "WHIRL_NO_PREFIX_CACHE",  // src/server/server_main.cpp
    "WHIRL_SEG_PREFILL",  // src/server/server_main.cpp
    "WHIRL_SYS_LCP",  // src/server/server_main.cpp
    "WHIRL_TIMING_RESET",  // src/server/server_main.cpp
};
