// qwen35::Context (arch025-lane2 N9 S3/S4): the execution state of a loaded Qwen3.5-family model and every forward
// function (src/model/qwen35/forward/*.cpp, context.cpp): the weights, KV pool, sequence table, activations and tune
// table (its bases), the forward's switches, recurrent-state views, MTP / draft-head / capture / vision state, and
// the device-memory ledger (alloc / allocZero / freeAlloc). class Model (include/whirl/model.h) derives from it and
// adds loading, the DFlash2 drafter, the KV pool management, autotune and the self-checks; callers keep writing
// m.forward(...), m.cfg, m.stream. The declarations moved verbatim from include/whirl/model.h (same order within
// each class); the forward sources include this header only (forward_internal.h), never whirl/model.h.
// Like llama.cpp's llama_context (state + graph execution) beside llama_model (load), see progress/arch025-lane2.PRIOR_ART.md.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device/handles.h"  // src/: RAII owners of the device / pinned buffers, events and streams (arch024 S11)
#include "model/qwen35/weights.h"  // src/: Mat, Layer, ..., qwen35::Weights (arch025-M1)
#include "model/qwen35/kv.h"  // src/: qwen35::KvPool, SeqTable, Seq, kvArrays (arch025-M2)
#include "model/qwen35/scratch.h"  // src/: qwen35::Scratch (arch025-M3)
#include "model/qwen35/tune_table.h"  // src/: qwen35::TuneTable, GemvR / GemvW (arch025-M3)
#include "spec/policy.h"  // src/: the MTP / n-gram draft policy, mtpDefaults, the draft vocabulary choice (arch025-M4)
#include "whirl/gguf.h"
#include "whirl/model_types.h"
#include "whirl/device_profile.h"
#include "whirl/hip.h"
#include "whirl/kernels_abi.h"
#include "whirl/ops/act.h"
#include "whirl/ops/attention.h"
#include "whirl/ops/matmul.h"
#include "whirl/ops/moe.h"
#include "whirl/ops/mtp.h"
#include "whirl/numerics.h"
#include "whirl/relax_accept.h"
#include "whirl/value_scope.h"
#include "whirl/spec_sample.h"
#include "whirl/vismap.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// ModelError: src/model/qwen35/model_error.h; DFlashW (the capture reads dflash->cfg), LoadStats: load_types.h
#include "model/qwen35/load_types.h"
#include "model/qwen35/model_error.h"

namespace whirl::ple {
class RowSource;  // v0252-qwen4-ple: the n-gram table side of the PLE block (whirl/ple.h)
}  // namespace whirl::ple

namespace whirl::ops {
struct GdnDecodePlan;  // whirl/ops/gdn.h (v0252-e1s8 round 2: Context::gdnDecodeFns; only forward/gdn.cpp needs the body)
}  // namespace whirl::ops

namespace whirl::qwen35 {

// ---------------------------------------------------------------------------
// constants (shared with the kernels; see kernels_abi.h)

// n_types (> every GgmlType used): src/model/qwen35/weights.h
// max_batch_default .. ctl_words, Config, VSeg / PSeg / PRows / MSeg / BatchPlan: whirl/model_types.h (arch025-M3;
// the server core includes only that header); DraftAccept, DraftTiming, pickDrafts .. NgramPolicy: src/spec/policy.h
// (arch025-M4)

// Prefill GEMM autotune buckets (n_tune: src/model/qwen35/weights.h).
constexpr std::uint32_t tune_small_max = 1024;
constexpr std::array<std::uint32_t, n_tune> tune_sizes = {512, 4096, 128, 32, 48, 64, 96, 192, 256, 384, 1024};
std::size_t tuneBucket(std::uint32_t n);

using GemmCfg = kernels::GemmCfg;
inline constexpr const auto& gemm_cfgs = kernels::kGemmCfgs;
inline constexpr const auto& gemms_cfgs = kernels::kGemmsCfgs;
inline constexpr const auto& gemm8_cfgs = kernels::kGemm8Cfgs;
inline constexpr const auto& gemm8t_cfgs = kernels::kGemm8tCfgs;
// n_choices (distinct prefill GEMM choices): src/model/qwen35/tune_table.h (arch025-lane2: tune_table.cpp checks it)

// Multi-token GEMV tables.
constexpr std::uint32_t n_gemvw = kernels::kNGemvw;
inline constexpr const auto& gemvw_rows = kernels::kGemvwRows;
// GemvR, GemvW, defaultGemvR / W / WHead: src/model/qwen35/tune_table.h (arch025-M3)

// ---------------------------------------------------------------------------
// kernel-argument structs and kernel table: the single definition lives in
// whirl/kernels_abi.h (kernels area); the model uses them under these names.

using GdnSeg = kernels::GdnSeg;
using GdnSegs = kernels::GdnSegs;
using GvArgs = kernels::GvArgs;
using KvArgs = kernels::KvArgs;
using Tok16 = kernels::Tok16;
using RowTab = kernels::RowTab;
using RowIdx = kernels::RowIdx;
using AwGroups = kernels::AwGroups;
static_assert(kv_page == kernels::kKvPage && gdn_max_seg == kernels::kGdnMaxSeg && gdn_max_snap == kernels::kGdnMaxSnap &&
              max_small_batch == kernels::kMaxSmallBatch && max_drafts == kernels::kMaxDrafts && n_types == kernels::kNTypes &&
              max_verify_rows == kernels::kMaxVerifyRows);
static_assert(ctl_rows == kernels::kCtlRows && ctl_drafts == kernels::kCtlDrafts && ctl_probs == kernels::kCtlProbs &&
              ctl_nd == kernels::kCtlNd && ctl_stop == kernels::kCtlStop && ctl_words == kernels::kCtlWords);
// ---------------------------------------------------------------------------
// configuration and weights


// Mat, AttnW, GdnW, MoeW, MtpW, Layer, MatList, rowsContiguous, concatRows: src/model/qwen35/weights.h (arch025-M1)

// ---------------------------------------------------------------------------
// load-time options (set before Model::load)

using Kernels = kernels::KernelTable;

// ---------------------------------------------------------------------------
// profiling (WHIRL_PROFILE=1)

enum class OpClass { embed, norm, quant, matmul, attn, gdn_prep, gdn_rec, gdn_norm, misc, head };
constexpr std::size_t n_classes = 10;
const char* opClassName(OpClass c);

struct Profile {
    std::array<double, n_classes> ms{};
    std::uint64_t matmul_bytes = 0;
    std::vector<device::EventH> events;  // timing events, made on first use (adopted from hip::eventCreate())
    std::vector<OpClass> classes;
    std::size_t count = 0;
    static constexpr std::size_t cap = 2048;

    Profile();
    ~Profile();
    Profile(const Profile&) = delete;
    Profile& operator=(const Profile&) = delete;
    void record(hip::Stream stream, OpClass cls);
    void flush();
    void reset();
};

// ---------------------------------------------------------------------------
// sequences and batched steps

// (Seq, one sequence / server slot: src/model/qwen35/kv.h since arch025-M2)

// ---------------------------------------------------------------------------
// the execution context

// KvArgs::win for the MTP draft attention window (moved from include/whirl/model.h): W / 64 (rounded up, <= 65535) in
// the low 16 bits, the context threshold / 1024 in the high bits; 0 (off) for W = 0.
inline std::int32_t draftWindowArg(std::uint32_t w, std::uint32_t min_ctx) {
    if (w == 0) return 0;
    const std::uint32_t lo = std::min<std::uint32_t>((w + 63) / 64, 0xffffu);
    const std::uint32_t hi = std::min<std::uint32_t>(min_ctx / 1024, 0x7fffu);
    return static_cast<std::int32_t>(lo | hi << 16);
}

// Context derives from Weights (tok_embd, embd_host, output, output_norm, layers, mtp, type_bytes, mx_fold_lossy;
// src/model/qwen35/weights.h, bound by WeightLoader in Model::load / loadDrafter, arch025-M1), KvPool and SeqTable
// (src/model/qwen35/kv.h, arch025-M2), and from Scratch and TuneTable (src/model/qwen35/scratch.h / tune_table.h,
// arch025-M3: scratch() / tuneTable(); protected so Model's members reach them, as before when they were Model's
// private bases). The launch internals are protected for the same reason (tune.cpp / dflash.cpp are Model members).
// v0252-e1grp (PLAN V1-93): the interval {lo, hi} of row 0's position of a device-position verify segment (VSeg::pos_n);
// {-1, -1} when it gives none (host rows, pos_n 0, a bound below pos_n)
inline std::array<std::int32_t, 2> e1Row0Interval(const VSeg& sg) {
    if (!sg.dev || sg.pos_n == 0 || sg.pos + 1 < sg.pos_n) return {-1, -1};
    return {static_cast<std::int32_t>(sg.pos + 1 - sg.pos_n), static_cast<std::int32_t>(sg.pos)};
}

class Context : public Weights, public KvPool, public SeqTable, protected Scratch, protected TuneTable {
public:
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    // ---- configuration
    Config cfg;
    std::uint32_t max_ctx = 0;
    std::uint32_t max_batch = max_batch_default;
    hip::Arch arch = device::k_default_arch;
    std::vector<std::int32_t> host_ids;
    Kernels k;
    std::vector<device::DevBuf> allocations;  // owners of alloc(); bytes() is each one's size
    std::uint64_t alloc_total = 0;  // bytes live through alloc() (sizing self-check in load; freeAlloc subtracts)
    Profile* prof = nullptr;
    hip::Stream stream = nullptr;  // the work stream (owned by stream_own; every kernel call reads this value)
    // v0252-f1arg3 (PLAN V1-63 / V1-64; progress/v0252-f1arg2.HANDOFF.md section 6): the multi-block verify argmax twins.
    // argmax_mb: 0 off, 1 on, 2 on + the workspace tripwire (setArgmaxMb, once per load: device::Profile::argmax_mb_dense /
    // _moe in fast mode, WHIRL_ARGMAX_MB). am_ws: THIS Context's workspace (one per stream: only argmaxMbEnqueue launches with it, always on
    // `stream`), allocated by allocCtl directly before the control words in the same allocation, zeroed once; every
    // launch leaves it zeroed (the last block of each row resets its row)
    int argmax_mb = 0;
    DevPtr am_ws = 0;
    std::unique_ptr<hip::Graph> decode_graph;
    bool head_phase = false;
    std::uint32_t row_n = 0;
    std::array<std::int32_t, max_verify_rows> row_pos{};
    std::array<std::int32_t, max_verify_rows> row_base{};
    // most rows the GEMV / decode-fusion paths take in the current forward: max_small_batch,
    // raised to max_verify_rows inside a wide batched verify / MTP step (see wideOk())
    std::uint32_t small_max = max_small_batch;
    // research switches WHIRL_HEAD_GEMVX / PREC_GEMVH / PREC_GS (arch025-F7: config::forwardEnv of the load's
    // snapshot, set by Model::load; the defaults = not set). head_gemvx: the output head may take gemvx in a wide
    // verify; prec_gemvh false: precise rows skip gemvh; prec_gs >= 0: forced precise gemms slot.
    bool head_gemvx = false;
    bool prec_gemvh = true;
    int prec_gs = -1;
    // fused-dequant MXFP4 prefill GEMM (gemmfq, v0251-a3port): WHIRL_FDQ8S / WHIRL_FDQ8S_MIN of the load's snapshot
    // (qwen35::fdqEnv, set by Model::load); gemmFlags reads them. fdq: -1 = the device default
    // (device::Profile::fdq_default), 0 = the old dequant + f16 GEMM, 1 / 2 = slot c2 / t2 (kernels::kGemmFqNames)
    int fdq = -1;
    std::uint32_t fdq_min = 1025;
    // v0252-pp2k2 (F1 GEMM tail split): WHIRL_GEMM_TAIL of the load's snapshot (config::gemmTailEnv, set by Model::load);
    // gemmFlags reads it. -1 = the device default (device::Profile::gemm_tail), 0 = off, 1 = on
    int gemm_tail = -1;
    // v0252-qwen4-8sdfq8 (PLAN V1-174): WHIRL_DENSE_FQ8 of the load's snapshot (ops::denseFq8Mode, set by Model::load); gemmFlags
    // reads it. -1 = the device default (device::Profile::dense_fq8), 0 = off, 1..5 = a gdnFq8Mode kernel for ops::GemmFlags::fq8_dense
    int dense_fq8 = -1;
    // precise decode: the kernels every weight type of this model needs; "" = all present
    std::string precMissing() const;

    // ---- activations: qwen35::Scratch (src/model/qwen35/scratch.h, arch025-M3), a private base; outside the model
    // read them through scratch() (read-only view, like llama_context::get_logits)
    const Scratch& scratch() const { return *this; }
    // ---- prefill GEMM / GEMV tune table: qwen35::TuneTable (src/model/qwen35/tune_table.h, arch025-M3), a private base
    TuneTable& tuneTable() { return *this; }
    const TuneTable& tuneTable() const { return *this; }
    whirl::numerics::Plan num_plan;
    // arch025-N2b (R-5): the execution flags are the plan's (numerics::Flags, include/whirl/numerics.h; decided by
    // numerics::plan in loadOrTune, the front end's after-load knobs by numerics::applyFront; the five load-time ones also
    // by applyLoadFlags in Model::load, arch025-N2b-r2). Read them through nf().
    // The only other writers are the tune / selftest probes in tune.cpp (save, run a kernel, restore). Notes moved here
    // from the old members:
    //   attn_wide: verify attention: groups of up to 32 columns (attn_wsplit2) when that lets a sequence's rows share one K/V pass (WHIRL_ATTN_WIDE=0: <= 16 columns as before)
    //   attn_dq4: q4 KV decode / verify attention through attn_dq4 when the code object has it (fast mode on the 8060S; WHIRL_ATTN_DQ4=0: attn_wsplit1_q4 as before)
    //   dq4_dyn: gfx1151 attn_dq4: launch only as many splits as the rows' key partition uses (same bits as the fixed fd_splits grid, cheaper combine; FAST-8S-1; WHIRL_DQ4_DYN=0: the fixed grid)
    //   attn_ws4: gfx1151 f16 / int8 KV decode and verify attention through attn_ws4 (single-row groups) and attn_ws4g (multi-row verify groups, one KV read per split for up to 8 rows) when the code object has them; same partial bits as attn_wsplit1 one-query groups (DES-ATTN-8S T2 / T3). WHIRL_ATTN_WS4=0: the old attn_wsplit1 one-query groups (debug fallback, logged as override)
    //   wide_verify: batched verify of more than 16 rows (WHIRL_WIDE_VERIFY=0: at most 16 as before)
    //   moe_wide: wide verify on MoE models (balance / fast; WHIRL_MOE_WIDE=1): 17..32-row verify batches take the int8 decode experts, like a 1-token decode. Off by default: each extra row reads its own experts, and Ornith C=4 measured 1.7-2.4% slower with it (KG-2)
    //   head_chunk: output-head rows per range in a wide verify (two 16-token passes per range; WHIRL_HEAD_CHUNK)
    //   gv_group: Grouped same-input GEMV launches (WHIRL_GV_GROUP=0: off) and the largest token count that takes the grouped multi-token twins (WHIRL_GV_NMAX, 0: per type). Set by the CLI's applyRuntimeEnv after the load; the server keeps the defaults. (arch025-F7: were the process-wide qwen35::gv_group / gv_nmax, same initial values.)
    //   prec_dec: precise decode (numerics precise mode, P-8): no int8 activations anywhere in decode / verify / small batches. Every matmul of n <= gvMax() rows takes the f16-activation WMMA GEMM (f32 accumulation; the same kernels and per-element bits as the prefill GEMM, so a row's result does not depend on n, the batch's other rows or the tuned config), MoE experts the grouped f16 GEMM. WHIRL_Q8DEC=1 / =0 overrides.
    //   gdn_strix: GDN-8S (gfx1151, default on for dense and MXFP4 MoE models since rc6 / rc7; WHIRL_GDN_STRIX=0 turns it off): strix-llama.cpp's f16-WMMA chunked prefill (gdn_sx_prep / gdn_sx_scan) for runs of >= gdn_strix_min rows; same precision class and mode policy as gdn_wmma
    //   gdn_ba_on: n>16 GDN prefill: one [beta; alpha] GEMM + gdn_gates_ba (WHIRL_GDN_BA=0 off)
    //   gdn_in2_on: n>16 GDN prefill: one norm -> fp8 (qkv / gate) + f16 x16b ([beta; alpha]) (WHIRL_GDN_IN2=0 off)
    //   attn_dqf_on: q8 / q8h KV prefill attention: dequantize the sequence's keys into f16 rows in ffn_g / ffn_u, then the f16 attn_kg (bit-identical to attn_kg_q8; WHIRL_ATTN_DQF=0 off); dq_ptab: identity page table
    //   attn_seg: KG-3 (gfx1151): keys per range of the prefill attention key-range series (attn_prefill_wmma_s; 0 = one range when the keys fit the f16 scratch). WHIRL_ATTN_SEG (multiple of 256); f16 KV also walks its cache in ranges when set. Bit-identical either way.
    //   attn_kg_on: GQA-grouped prefill attention (f16 / q8 / q8h / q8v KV; WHIRL_ATTN_KG=0 off)
    //   attn_sx: v0252-strixc2 balance-only gfx1151 prefill attention attn_sx<NP> (strix-llama.cpp fattn-rdna35, not bitwise; device::Profile::attn_sx_balance + item h16; WHIRL_ATTN_SX=0 off)
    //   attn_i4qk: v0252-8sfp fast-only gfx1151 int4 Q.K^T prefill attention attn_prefill_wmma_i4 / _s_i4 on the KG-3 copy (iu4 WMMA, not bitwise; device::Profile::attn_i4qk_fast; WHIRL_ATTN_I4QK=0 off)
    //   attn_i4pf: v0252-8sattn3 its second form attn_prefill_wmma_i4p / _s_i4p (int4 Q codes in LDS + K / V prefetch, same bits; device::Profile::attn_i4_qlds_pf, opt-in; WHIRL_ATTN_I4PF)
    //   attn_sxn: v0252-attnsx attn_sxn<NP> in place of attn_sx<NP> (the key < kv_end select at the LDS store, not at the K / V load; same bits; balance only, with attn_sx; device::Profile::attn_sx_nosel, on in the gfx1151 row since round 5; WHIRL_ATTN_SXN=0 = attn_sx<NP>)
    //   attn_pfx: v0252-attnlat attn_pfx_f16r in place of attn_prefill_wmma (all 13 K / V loads of a key step in one clause, same bits; f16 cache in place and the one-range KG-3 copy; K / V array below 4 GiB, else attn_prefill_wmma kept and said once; device::Profile::attn_pfx_f16r, opt-in; WHIRL_ATTN_PFX)
    //   moep_dhs / moep_dna / moep_fq: v0252-8smoe2 gfx1151 MoE prefill, opt-in: C coalesced f16 down epilogue gemm_moepdhs (same bits), D the COMB 5 atomic down variant (kMoepDn index + 1, fast), E fused-dequant twins gemm_moepfq* (same bits); device::Profile moep_dhs / moep_dna / moep_fq, WHIRL_MOEP_DHS / _DNA / _FQ
    //   moep_guw: v0252-8smoe gfx1151 MoE prefill: the routing-aware wide gate + up tile (kMoepGu index + 1) a forward with >= its tile of tokens per expert runs (ops::moepGuFor; every variant the same bits; device::Profile::moep_guw in balance / fast; WHIRL_MOEP_GUW=0 off)
    //   h16_dq: KG-1: f16 outputs from quantized weights whatever the tuned choice (a fused quantized gemm_cN choice runs as dequant + gemm_chN, bitwise the same as gemm_cN), so whether a GEMM writes f16 never depends on autotune timings (dense non-MXFP4 models, R9700)
    //   draft_window: WHIRL_DRAFT_WINDOW / _MIN: MTP draft attention over the first 256 + the last W positions once the context reaches draft_window_min (W = 0: off); the trunk and verify always see everything
    //   moe_rbf: MXFP4 x fp8 grouped GEMM: row-block-fast gemm8r_* when present (WHIRL_MOE_RBF=0 -> gemm8_moe*)
    const whirl::numerics::Flags& nf() const { return num_plan.flags; }
    // numerics item relaxacc (fast): relaxed draft acceptance (from nf().relax_*)
    whirl::relax::Params relax() const { return {nf().relax_on, nf().relax_k, nf().relax_alpha, nf().relax_eps, nf().relax_delta}; }
    std::uint32_t fwd_pos0 = 0;
    static constexpr std::uint32_t kDqMaxKeys = ops::kDqMaxKeys;  // dq_ptab covers keys [0, kDqMaxKeys)
    bool out_h16 = false;
    // v0252-qwen4-gdnpf (PLAN V1-175): GemmFlags::fq8 while gdnLayer runs its qkv / z / out projections (forward/gdn.cpp), from
    // WHIRL_GDN_FQ8 read at the first DeltaNet layer (-1 = not read yet; "0" = 0 off, "c2" / "1" = 1 c2, "t2" = 2 t2 (the
    // 12-08 default), "t2g8" = 4, unset / other = 3 c2g8: v0252-qwen4-gdnproj grouped raster). fq8_slot = the gemmfq8 slot
    // (1 c2, 2 t2) while the projections run; modes 3 / 4 also set GemmFlags::fq8_grp (Context::gemmFlags)
    int fq8_slot = 0;
    int gdn_fq8_mode = -1;
    // v0252-qwen4-8sfq8: mode 5 ("c2g8x") = slot 1 + grouped raster + MatmulKernels::gemmfq8_x (same bits as mode 3)
    static int fq8Slot(int mode) { return mode == 1 || mode == 3 || mode == 5 ? 1 : mode == 2 || mode == 4 ? 2 : 0; }
    // v0252-qwen4-gdnpf c2: WHIRL_GDN_PREP16 (gdnChunked f32 path launches gdn_chunk_prep_s16, bitwise equal) read at the first
    // f32 chunked prep (-1 = not read yet, 0 off, 1 on; 2 = c6 gdn_chunk_prep_t, q staged in LDS)
    int gdn_prep16_mode = -1;

    // ---- per-layer state
    // (arch025-M2: kcache / vcache / kscale / vscale, mtp_kc / _vc / _ks / _vs, pool_pages and the KV format kv_fmt
    // (kv_choice.kv, fixed by Model::load through KvPool::fixFormat; read-only) are KvPool's, src/model/qwen35/kv.h)
    // flash-decoding split cap (part_ml / part_acc are sized for it): 64; q4 KV 256 (long-context
    // decode is latency bound at 64 splits, so the smaller K / V reads only pay off with more
    // blocks in flight). WHIRL_FD_SPLITS=N (64..256, multiple of 64) overrides.
    std::uint32_t fd_splits = 64;
    // (arch025-M2: seq_pages, ptab, state_tables, seqs, cur_seq, kv_off are SeqTable's, src/model/qwen35/kv.h)
    // per-layer recurrent state of the current sequence (views; swapping an
    // entry, e.g. restoreSnapshot, updates the selected Seq too)
    std::span<DevPtr> conv_state, ssm_state;
    std::array<std::vector<DevPtr>, gdn_max_snap> snap_conv, snap_ssm;
    std::uint32_t snap_sets = 0;
    // v0252-e1s8 (E1 in snapshot mode, kernels/gdn_select.h): the SPARE recurrent-state set a select verify writes its final
    // state into (per layer, 0 for attention layers; allocated by the first select verify, ensureSelectSpare)
    std::vector<DevPtr> e1_conv, e1_ssm;
    // v0252-e1s8 round 2 (C): the rows of the verify forward in flight when it is ONE sequence whose positions only the device
    // knows (an E1 verify of one slot: consecutive positions from its NPOS word); 0 otherwise (verifyBatchEnqueue sets and
    // clears it around its forward; attn.cpp gives it to ops::AttnDecodeProblem::rows_one_seq)
    std::uint32_t row_seq1 = 0;
    // v0252-e1grp (PLAN V1-93): with row_seq1, the interval of row 0's position (e1Row0Interval of the segment; -1 = none);
    // attn.cpp gives it to ops::AttnDecodeProblem::pos0_lo / pos0_hi
    std::int32_t row0_lo = -1, row0_hi = -1;
    DevPtr gate = 0;
    bool gdn_replay = false;
    bool gdn_replay_optin = false;  // v0252-gdnrep: WHIRL_GDN_REPLAY set explicitly (gfx1151 replays only then; gdnReplayUsable)
    std::vector<std::uint32_t> gdn_ord;
    std::uint32_t ctl_off = 0;
    DevPtr kvbase_buf = 0;
    const BatchPlan* bplan = nullptr;
    std::span<const PRows> psegs;
    DevPtr mtp_in = 0;
    bool mtp_batch = false;
    bool keep_hidden = false;
    bool all_logits = false;
    std::uint32_t snap_rows = 0;
    // v0252-n10 (TAIL-CK inside a forward, gfx1201): the state capture armed by setStateCapture for the next solo prefill
    // forward (0 = none): the conv / ssm state after its first ck_cap_row rows into ck_cap_conv[i] / ck_cap_ssm[i]
    std::uint32_t ck_cap_row = 0;
    std::vector<DevPtr> ck_cap_conv, ck_cap_ssm;
    std::uint32_t draft_vocab = 0;  // WHIRL_DRAFT_VOCAB=N: the first N rows only (old experiment)
    float draft_p_min = 0;
    std::uint32_t draft_n_min = 0;
    // relaxacc one-pass check of the next verify (setRelaxRank / takeRelaxRank, v0252-f1)
    DevPtr rr_stats = 0;
    std::uint32_t rr_mask = 0, rr_stride = 0;
    // speculative sampling of MTP drafts (numerics item specsample, server): per sequence; a
    // sequence with on = true gets draft_sample_rows after draft_pick_rows (q per draft step in
    // draft_qbuf: [seq][max_drafts][spec::q_words] i32)
    std::vector<spec::DraftSample> draft_samp;
    DevPtr draft_qbuf = 0;
    bool draftSampleOk() const { return k.draft_sample_rows != nullptr && draft_qbuf != 0; }
    std::optional<Mat> draft_head;
    std::optional<DevPtr> draft_d2;
    // v0252-headq: the model's Q6_K output head while `output` is its Q4_K copy (Model::applyHeadq), until the draft head is
    // built from it (Model::buildDraftHeadEx frees it then, unless it is the token embedding)
    std::optional<Mat> head_q6_src;
    // draft-head vocabulary subset (setDraftVocab): rows of draft_d2 and their token ids on the device
    std::uint32_t draft_rows = 0;
    std::optional<DevPtr> draft_map;
    std::int32_t attn_win = 0;  // KvArgs::win of the current attnBlock (set around the MTP calls only)
    // v0252-qwen4-mtppf: attnBlock stops after the K / V store (no attention core, no o-projection); set only around the
    // MTP KV-only pass (forward/hc.cpp mtpBodyHc), restored on every exit
    bool attn_kv_only = false;
    // The MTP draft attention (both MTP call sites, mtpEnqueue and mtpBatchStepEx): attnBlock of the
    // MTP layer with attn_win = the draft window, restored on every exit, also when attnBlock throws
    // (OVH-C1: the engine keeps serving after a failed step, the trunk must not inherit the window).
    void draftAttn(const AttnW& a, std::uint32_t n);
    // test seam (tests/model, no GPU): called first in attnBlock with the window it will use; may throw
    void (*attn_test_hook)(void* ctx, std::int32_t win) = nullptr;
    void* attn_test_ctx = nullptr;
    // DFlash2 drafter (loadDrafter) and the target hidden capture it needs. Capture slot j of
    // cap_buf holds x at the input of layer dflash->cfg.target_layers[j] for the last cap_n rows
    // of the latest run() (layer-major: [slot][cap_rows][n_embd] f32). Off unless enabled.
    std::unique_ptr<DFlashW> dflash;
    std::vector<std::int32_t> cap_slot;  // per layer input 0..n_layer: capture slot or -1
    DevPtr cap_buf = 0;
    std::uint32_t cap_rows = 0;
    std::uint32_t cap_n = 0;
    // run(): copy x (the input of layer li) for the last min(n, cap_rows) rows into its slot.
    void captureLayerInput(std::size_t li, std::uint32_t n);
    std::vector<std::int32_t>* moe_dump = nullptr;

    // ---- vision (image prompts; see whirl/vismap.h). Text-only sequences never take
    // these paths (bitwise unchanged).
    // image maps per sequence (server slots) and for the single sequence (CLI)
    std::array<const VisMap*, gdn_max_seg> vis_seq{};
    const VisMap* vis_single = nullptr;
    // this forward's attention rows use multi-section RoPE (attn_prep_m): rows from
    // rpos_buf when rpos_rows, else every position = pos_buf[row] - rdelta
    bool mrope_on = false;
    bool rpos_rows = false;
    std::int32_t rdelta = 0;
    // [max_batch][3] i32 (allocated on first image use, freed by visRelease) and its host staging
    DevPtr rpos_buf = 0;
    device::DevBuf rpos_own;  // owns rpos_buf (visEnsure / visRelease)
    std::vector<std::int32_t> rpos_host;
    // image rows injected into x after the embedding lookup of the next run() / MTP step
    struct Inj {
        std::uint32_t row = 0, n = 0;
        const float* src = nullptr;
    };
    static constexpr std::uint32_t max_inj = 256;
    std::array<Inj, max_inj> inj{};
    std::uint32_t n_inj = 0;
    // Prefill scratch buffers that hold nothing between forwards (the vision encoder
    // borrows them on the model stream): {ptr, bytes} pairs; returns the count.
    std::size_t lendScratch(std::span<std::array<std::uint64_t, 2>> out) const;
    // After borrowed scratch was overwritten: drop the cached activation copies.
    void scratchClobbered() {
        xq_src = 0;
        x16_src = 0;
    }
    // Free the RoPE row buffer when no sequence has an image map.
    void visRelease();

    // ---- sizes
    std::uint64_t convBytes() const;
    std::uint64_t ssmBytes() const;
    std::uint64_t pendLayerBytes() const;
    void selectSeq(std::uint32_t s);
    void commitSeq(std::uint32_t s);
    // (v0252-e1s8: in snapshot mode with a settled select verify in flight - Seq::held - the state of the cycle the host read
    // last is in the spare set: live and spare change places, so the dropped verify's outputs never become the state)
    void dropPending(std::uint32_t s) {
        if (s >= seqs.size()) return;
        Seq& sq = seqs[s];
        sq.npend = 0;
        if (sq.held && e1_conv.size() == sq.conv.size())
            for (std::size_t i = 0; i < sq.conv.size(); ++i) {
                if (sq.ssm[i] == 0) continue;
                std::swap(sq.conv[i], e1_conv[i]);
                std::swap(sq.ssm[i], e1_ssm[i]);
            }
        sq.held = false;
    }
    void ensureSnapshots(std::uint32_t n);
    // v0252-e1s8 (E1 in snapshot mode; ServerModel::settleSelect): the host read the accept of the verify a select verify
    // selected from (acc accepted drafts): rename the snapshot-set / live / spare tables of sequence s (gdn_sel_settle per
    // layer). ModelError "NothingToSettle" when the sequence's last verify did not select. selectOk: this model can run select
    // verifies (snapshot mode, fused decode, a code object with the select-mode kernels: Caps::gdn_select)
    void settleSelect(std::uint32_t s, std::uint32_t acc);
    bool selectOk() const;
    void ensureSelectSpare();
    // v0252-e1s8 round 2 (A): the select verify launches the code object's OWN select entries (kernels/gfx1151/
    // gdn_select.hip), never the shipping ones. selectTwinsOk: Caps::gdn_select and the conv / step twins are loaded;
    // isSelect: a snapshot-mode segment table with a select segment (pend != 0; replay tables carry pend and never select);
    // gdnDecodeFns: the conv launch (gdn_conv_l2, or the plan's gdn_abconv_<T>) and gdn_step_norm of one DeltaNet layer of a
    // fused decode / verify, or their twins when select (null: the object lacks the twin)
    struct GdnDecodeFns {
        hip::Function conv = nullptr, step = nullptr;
    };
    bool selectTwinsOk() const;
    bool isSelect(const GdnSegs& segs) const;
    // v0252-gdnrep: isReplayTwin = a replay segment table (pend != 0) on a code object whose shipping entries cannot replay
    // (gfx1151): it launches the replay twins (rep = true below); replayCommitFns = the conv / step of commitSeq (the shipping
    // entries on gfx1201, the twins on gfx1151)
    bool isReplayTwin(const GdnSegs& segs) const;
    GdnDecodeFns replayCommitFns() const;
    GdnDecodeFns gdnDecodeFns(const ops::GdnDecodePlan& dp, GgmlType beta_ty, bool select, bool rep = false) const;
    void reset();

    // ---- single-sequence forward
    void step(std::uint32_t token, std::uint32_t pos);
    void forward(std::span<const std::uint32_t> tokens, std::uint32_t pos0);
    void prefill(std::span<const std::uint32_t> tokens, std::uint32_t pos0);
    void prefillWithMtp(std::span<const std::uint32_t> tokens);
    void prefillMtpChunk(std::span<const std::uint32_t> tokens, std::uint32_t pos0, std::size_t off, std::size_t n,
                         std::optional<DevPtr> prev_hidden);
    bool canSegment() const;
    // v0252-n10 (server::ServerModel::stateCaptureOk / setStateCapture; forward/gdn.cpp): can the next solo prefill forward
    // of n rows write the recurrent state after its first `row` rows - the chunked DeltaNet scan on both sides of a
    // 64-aligned row, not the GDN-8S strix chunks, no verify snapshots, not segmented. setStateCapture arms it for that
    // forward only (forward / prefillMtpChunk clear it on every exit; forward throws BadStateCapture for a capture it
    // cannot take). The capture writes what a forward ending at `row` leaves: the conv rolling state through
    // gdn_conv_state(_h)'s snapshot argument, the f32 recurrent state of the scan launch that ends at `row`.
    bool stateCaptureOk(std::uint32_t n, std::uint32_t row) const;
    void setStateCapture(std::uint32_t row, std::span<const DevPtr> conv, std::span<const DevPtr> ssm);
    void prefillSegs(std::span<const PSeg> segs, bool with_mtp);
    void segLogitsToFront(std::uint32_t k);
    void decodeStep();
    std::uint32_t beginDecode(std::uint32_t n_past);
    std::uint32_t argmax();
    void readLogits(std::span<float> dst);

    // ---- speculative decoding
    std::uint32_t mtpForward(DevPtr hidden, std::span<const std::uint32_t> tokens, std::uint32_t pos0, bool want_draft);
    void mtpEnqueue(DevPtr hidden, std::span<const std::uint32_t> tokens, DevPtr dev_tok, std::uint32_t pos0,
                    std::optional<std::uint32_t> slot);
    DevPtr ctlSlot(std::uint32_t word) const;
    DevPtr draftSlot(std::uint32_t r) const { return ctlSlot(ctl_drafts + r); }
    // v0252-qwen4-mtp (PLAN V1-163): what the MTP block reads as its hidden rows. qwen35 / qwen35moe: the normed trunk rows hn
    // (n_embd wide); qwen4exp: the trunk's hc E residual hcb.res before the head mixer (llama.cpp t_h_nextn). A forward with
    // keep_hidden leaves them for all its rows; the caller copies the kept ones into mtp_h (mtpHidWidth floats per row).
    DevPtr mtpHidSrc() const { return mtp && mtp->q4 ? hcb.res : hn; }
    std::uint64_t mtpHidWidth() const { return mtp && mtp->q4 ? static_cast<std::uint64_t>(cfg.q4.hc_count) * cfg.n_embd : cfg.n_embd; }
    // the hidden a chained draft step (mtpEnqueue with dev_tok) reads: the previous step's head-normed MTP output h
    // (qwen35 / qwen35moe), or the previous step's MTP residual (qwen4exp, hcb.mchain; llama.cpp: the next draft step reads
    // this residual as its h)
    DevPtr draftChainHidden() const { return mtp && mtp->q4 ? hcb.mchain : h; }
    // v0252-e1p1b (E1): control word `word` of sequence s (any sequence, not only the selected one)
    DevPtr ctlWord(std::uint32_t s, std::uint32_t word) const { return out_tok + 4 * (static_cast<std::uint64_t>(s) * ctl_words + word); }
    // v0252-e1p1b (E1): the replay count of sequence s into a DeltaNet segment (replay mode): by value, or for npend_dev
    // (ServerModel::setPending with qwen35::npend_dev) npend = -1 with the sequence's ctl_npend word at snap[0]
    void replayCount(GdnSeg& g, std::uint32_t s) const;
    void verify(std::span<const std::uint32_t> tokens, std::uint32_t pos0, std::span<std::uint32_t> out);
    void verifyEnqueueEx(std::uint32_t next, std::uint32_t n_draft, std::optional<std::span<const std::uint32_t>> host_drafts,
                         std::uint32_t pos0);
    std::uint32_t verifyBatchEnqueue(std::span<const VSeg> segs);
    // relaxacc one-pass check (v0252-f1, fast mode only; DISCOVERY F1): the NEXT verify (verifyBatchEnqueue / verifyEnqueueEx)
    // picks its rows with argmax_rank_rows_to instead of argmax_rows(_to): the same argmax tokens plus, for every row of
    // a segment in seg_mask (bit k = segs[k]; verifyEnqueueEx: bit 0) that verifies an MTP draft from the control area,
    // [stride] int32 rank of that draft in the whole row (entries ahead of it, ties to the lower id), [stride] float row
    // max, [stride] float the draft's logit at stats (row index = verify row; whirl/relax_accept.h acceptRank). One-shot:
    // the verify takes and clears it (also when it throws). false: no such kernel (the caller keeps topk_rows).
    bool setRelaxRank(DevPtr stats, std::uint32_t seg_mask, std::uint32_t stride);
    struct RelaxRank {
        DevPtr stats = 0;
        std::uint32_t mask = 0, stride = 0;
    };
    RelaxRank takeRelaxRank();
    // the draft source of every verify row: segs[k] in mask with control-area drafts -> rows 0 .. nd - 1 read the
    // sequence's draft word seq * ctl_words + ctl_drafts + r; every other row (the bonus row, n-gram / host drafts,
    // segments not in mask, rows past the batch) -1
    static RowIdx relaxRankSrc(std::span<const VSeg> segs, std::uint32_t mask);
    // launches argmax_rank_rows_to over n rows (argmax into out[dst.v[b]], drafts out[src.v[b]]) when rr is set and some
    // row has a draft; false = nothing launched (the caller launches its plain argmax)
    bool relaxRankEnqueue(const RelaxRank& rr, std::uint32_t n, DevPtr out, const RowIdx& dst, const RowIdx& src);
    // v0252-f1arg3: the twins' switch. argmaxMbMode: the profile default, WHIRL_ARGMAX_MB overrides by the envFlag rule
    // ("0" off, any other value on), "2" = on + tripwire. setArgmaxMb keeps the mode only when the code object has both
    // twins (else 0); call it before allocCtl. argmaxMbOn: switched on and the workspace exists.
    // v0252-b5 round 3 (PLAN V1-117): the profile default = the row's value for the model class (argmax_mb_moe /
    // argmax_mb_dense), and only in fast mode (the measured gain: Ornith fast on the R9700); the override works in every
    // mode and class (the twins are bitwise the one-block kernels)
    static int argmaxMbMode(const device::Profile& prof, bool moe, bool fast, const std::optional<std::string>& env);
    void setArgmaxMb(int mode);
    bool argmaxMbOn() const { return argmax_mb != 0 && am_ws != 0; }
    // the control words (`bytes`, zeroed): with the switch on, one allocation of am_ws_bytes + bytes whose first
    // am_ws_bytes are this Context's workspace (am_ws); returns the address of the control words
    DevPtr allocCtl(std::uint64_t bytes);
    // argmax of n verify rows into out[dst.v[b]] (verifyBatchEnqueue): argmax_rows_to_mb when argmaxMbOn(), else argmax_rows_to
    void argmaxToEnqueue(std::uint32_t n, DevPtr out, const RowIdx& dst);
    // the tripwire: throws ModelError("ArgmaxWsDirty") when a word of a downloaded workspace is not zero
    static void checkAmWs(std::span<const std::int32_t> words);
    void mtpBatchStepEx(std::span<const MSeg> segs, std::uint32_t r, bool draft);
    void readCtl(std::span<std::int32_t> dst);
    struct Cycle {
        std::uint32_t nd = 0;  // drafts kept by the device-side p-min cutoff
        std::array<float, max_small_batch> probs{};
    };
    Cycle readCycle(std::span<std::uint32_t> out, std::span<std::uint32_t> drafts);
    void argmaxRows(std::uint32_t n, std::span<std::uint32_t> out);
    void restoreSnapshot(std::uint32_t keep);
    bool fusedDecode() const;
    // batched verify / MTP steps of up to max_verify_rows rows (dense, fused decode, replay)
    bool wideOk() const;
    // wideOk() before setupSeqs decides replay (which wide batches also need)
    bool wideCapable() const;
    std::uint32_t verifyRows() const { return wideOk() ? max_verify_rows : max_small_batch; }
    // v0252-precfix (PLAN V1-85): a prefill chunk joins a segmented forward (prefillSegs) only with more rows than this, so
    // its numerics are the same alone and joined: MoE models ops::moeSegJoinMin (precise: max_verify_rows, the decode
    // experts' bound), dense models max_small_batch
    std::uint32_t segJoinMin() const {
        return cfg.moe ? ops::moeSegJoinMin(nf().prec_dec, max_small_batch, max_verify_rows) : max_small_batch;
    }
    bool hasTiledFp8() const;  // the whole fragment-tiled fp8 set (numerics::Target::k_gemm8t)

    // ---- self-checks and microbenchmarks (bench / selftest)
    MatList layerMats(const Layer& L) const;

    // Device memory helpers (tracked in `allocations`, freed by the destructor).
    DevPtr alloc(std::uint64_t bytes);
    DevPtr allocZero(std::uint64_t bytes);
    void freeAlloc(DevPtr p);

    // v0252-w4a4vram (PLAN V1-144, dispatch.cpp): the bytes the W4A4 copy form (WHIRL_W4A4=1, w4qMatOf) would add for these
    // matrices (the ones ops::w4a4Takes accepts, numerics::w4a4CopyBytesOf each; 0 without the w4q kernels), and their
    // conversion at load when the memory rule took the copy form. false = an allocation failed: every copy made here is freed
    // again (the caller falls back to the LUT form)
    std::uint64_t w4qCopyBytes(const std::vector<const Mat*>& mats) const;
    bool w4qConvertAtLoad(const std::vector<const Mat*>& mats);

    // ---- matmul dispatch queries (public for tests/model: the dispatch tables, no GPU). The launch internals
    // (gemvLaunch, matmulGroup, matmul, gemmF16, gdnIn2, x16bOff, run) are private since arch025-M3.
    // The matmul problem / flags matmul() hands to ops::chooseMatmulPath and ops::chooseGemvTile (K-1; the
    // f32 / f16 dispatch of RC-R1 / PREFILL-R2 is checked there, tests/ops, no GPU).
    ops::MatShape matShape(const Mat& w) const;
    ops::MatmulFlags matmulFlags() const;
    ops::GemmFlags gemmFlags() const;
    // tokens per launch of the f32 / f16 multi-token GEMV loop: gemv_<T>_8 / _4 when present, else _1
    static std::uint32_t floatGemvStep(std::uint32_t left, bool has8, bool has4) {
        return left >= 8 && has8 ? 8 : left >= 4 && has4 ? 4 : 1;
    }

protected:

    // ---- launch internals (private since arch025-M3; were public "for tests", no caller outside the model)
    void gemvLaunch(std::span<const Mat> ws, DevPtr xin, std::span<const DevPtr> ys, std::uint32_t n, std::int32_t acc);
    void matmulGroup(std::span<const Mat> ws, DevPtr xin, std::span<const DevPtr> ys, std::uint32_t n);
    // v0252-8sdec: the precise grouped gemvh of matmulGroup (false = not grouped, nothing launched)
    bool matmulGroupGemvh(std::span<const Mat> ws, DevPtr xin, std::span<const DevPtr> ys, std::uint32_t n);
    void matmul(const Mat& w, DevPtr xin, DevPtr y, std::uint32_t n, bool accumulate);
    // w4s_w: v0252-w4a4k2, the W4A4 fake-quant weight half, 0 off / grid + 1 (ops::GemmFlags::w4s_w; only Context::matmul sets it)
    void gemmF16(const Mat& w, DevPtr x16in, DevPtr y, std::uint32_t n, std::int32_t acc, std::uint8_t w4s_w = 0, std::uint8_t w4s_gain = 0);
    // v0252-w4a4k2 round 3: the gain cache of the W4A4 fake-quant arm (dispatch.cpp w4sGainsOf); w4s_gain_cur = the gains of the
    // matrix gemmF16 is launching (0 = none)
    struct W4sGain {
        DevPtr w = 0;
        int grid = 0;
        std::uint8_t mode = 0;
        DevPtr gains = 0;
    };
    std::vector<W4sGain> w4s_gains;
    DevPtr w4s_gain_cur = 0, w4s_terms = 0;
    std::uint64_t w4s_terms_rows = 0;
    DevPtr w4sGainsOf(const Mat& w, int grid, std::uint8_t mode);
    // v0252-w4a4p (PLAN V1-144 round 1): the product W4A4 iu4 GEMM (dispatch.cpp w4qGemm): per matrix its int4 copy (wq: nrows x
    // ncols / 2 bytes, ws: nrows x ncols / 32 f32 scales with the tensor gain folded in), converted at the first use and kept for
    // the Context's life (~0.63 bytes per weight; WHIRL_W4A4=1 only); w4q_x = the packed activations of one call
    struct W4qMat {
        DevPtr w = 0, wq = 0, ws = 0;
    };
    std::vector<W4qMat> w4q_mats;
    DevPtr w4q_x = 0;
    std::uint64_t w4q_x_bytes = 0, w4q_bytes = 0;
    W4qMat w4qMatOf(const Mat& w);
    void w4qGemm(const Mat& w, DevPtr x16in, DevPtr y, std::uint32_t n, std::int32_t acc);
    // round 2 (WHIRL_W4A4=2 / 3, dispatch.cpp w4qGemmLut): the LUT form - no weight copy (the kernel reads the MXFP4 matrix and
    // the reference arm's gains); w4q_x holds the input packed in the MXFP4 order. w4q_grp: inside matmulGroup (the matrices of
    // one input); with reuse (=3) a call there skips the packing when w4q_xm_src / w4q_xm_count name the input already packed.
    // w4q_lut_n: matrices that took the LUT form (one stderr line each at the first use)
    DevPtr w4q_xm_src = 0;
    std::uint64_t w4q_xm_count = 0;
    bool w4q_grp = false;
    std::uint32_t w4q_lut_n = 0;
    // wide: w4q_gemm_m2 (round 2b); occ8: w4q_gemm_m8 (round 3, v0252-w4a4r3: the 192-VGPR kernel; ignored when wide);
    // rpipe: w4q_gemm_mp (v0252-w4a4lut: the level remap in the compute phase; ignored when wide or occ8)
    void w4qGemmLut(const Mat& w, DevPtr x16in, DevPtr y, std::uint32_t n, std::int32_t acc, bool reuse, bool wide, bool occ8 = false,
                    bool rpipe = false);
    void gemmPlanLaunch(const ops::GemmPlan& p, const Mat& w, DevPtr x16in, DevPtr y, std::uint32_t n, std::int32_t acc);
    bool gdnIn2(const GdnW& g, std::uint32_t n) const;
    // x16b: f16 sub-buffer of x16 past the fp8 rows (tiled fp8 pads to 16 rows), 256-aligned
    std::uint64_t x16bOff() const { return ((static_cast<std::uint64_t>((max_batch + 15) / 16 * 16) * cfg.n_embd) + 255) & ~std::uint64_t(255); }
    void run(std::uint32_t n);
    struct KvLayer {
        DevPtr k = 0, v = 0, ks = 0, vs = 0;
    };
    KvLayer kvLayer(std::size_t i) const { return {kcache[i], vcache[i], kscale[i], vscale[i]}; }
    KvLayer mtpKv() const { return {mtp_kc, mtp_vc, mtp_ks, mtp_vs}; }
    KvArgs kvArgs(const KvLayer& kv, DevPtr kvbase, std::uint32_t tab0) const;
    void mark(OpClass cls);
    hip::Function x8(hip::Function f, hip::Function ft) const { return nf().g8t ? ft : f; }
    void rmsnorm(DevPtr xin, DevPtr w, DevPtr out, std::uint32_t n, std::uint32_t count, std::uint32_t in_stride,
                 std::uint32_t out_stride);
    ops::DraftHeadProblem draftHeadProblem(const Mat& head) const;  // forward/mtp_verify.cpp (ops::chooseDraftHead)
    ops::H16Tune h16Tune() const;  // what the f16-output choice reads besides the matrix (h16Out, ops::chooseGdnH16)
    bool h16Out(const Mat& w, std::uint32_t n, std::uint8_t cls) const;
    std::optional<ops::ActIn> actCommon(std::span<const Mat> consumers, std::uint32_t n, std::uint8_t cls) const;
    void rmsnormIn(DevPtr xin, DevPtr w, DevPtr out, std::uint32_t n, std::span<const Mat> consumers, std::uint8_t cls);
    bool fused(std::uint32_t n) const;
    // most tokens of the int8 GEMV path in the current forward
    std::uint32_t gvMax() const { return small_max > max_small_batch ? small_max : nf().gemv_max; }
    void gemvKernels(std::span<const Mat> ws, std::span<const DevPtr> ys, std::uint32_t n, std::int32_t acc, DevPtr xqp, DevPtr xdp);
    void rmsnormQ8(DevPtr xin, DevPtr w, DevPtr out, std::uint32_t n);
    void elementwise(hip::Function f, DevPtr a, DevPtr b, std::uint32_t n);
    void decodeStepLaunches();
    void attnBlock(const AttnW& a, const KvLayer& lkv, std::uint32_t n);
    void prefillAttn(DevPtr q, const KvArgs& kva, DevPtr out, DevPtr pos, std::uint32_t n, std::uint32_t pos0, float scale);
    void ffnBlock(DevPtr post_norm, const Mat& gate_w, const Mat& up, const Mat& down, std::uint32_t n);
    void moeBlock(DevPtr post_norm, const Mat& sg, const Mat& su, const Mat& sd, const MoeW& mo, std::uint32_t n);
    void setTokensDev(DevPtr ids_dev, std::span<const std::uint32_t> host, DevPtr dev_src, std::uint32_t n_dev,
                      std::uint32_t pos0);
    void setTokens(DevPtr ids_dev, std::span<const std::uint32_t> tokens, std::uint32_t pos0);
    void draftHeadMatmul(const Mat& head, std::uint32_t n);
    void argmaxRowsEnqueue(std::uint32_t n);
    // v0252-f1arg3: THE launcher of both twins (no stream / workspace argument: this Context's own), grid
    // (AM_TILES(n_vocab), rows) x AM_THREADS; src == nullptr: argmax_rows_to_mb, else argmax_rank_rows_to_mb with
    // src / stats / stride. false = switched off (nothing launched; the caller launches its one-block kernel)
    bool argmaxMbEnqueue(std::uint32_t rows, DevPtr out, const RowIdx& dst, const RowIdx* src, DevPtr stats, std::uint32_t stride);
    GdnSegs gdnSegsSingle(std::size_t i, bool conv, std::uint32_t n) const;
    GdnSegs gdnSegsBatch(const BatchPlan& bp, std::size_t i, bool conv) const;
    std::uint64_t pendSsmOff() const;
    std::uint64_t pendPtr(const Seq& sq, std::size_t i, bool conv) const;
    void gdnChunked(std::size_t i, DevPtr conv_o, DevPtr alpha_b, DevPtr beta_b, DevPtr out, std::uint32_t n, float scale);
    void gdnScan(std::size_t i, DevPtr conv_o, DevPtr alpha_b, DevPtr beta_b, DevPtr out, std::uint32_t n, float scale);
    void gdnLayer(std::size_t i, const GdnW& g, std::uint32_t n, bool gdn_in2);  // forward/gdn.cpp (arch025-F3)
    // vision helpers (forward.cpp)
    bool visAny() const;
    const VisMap* visOf(std::uint32_t seq) const;
    std::int32_t lookupId(std::uint32_t t) const { return t < cfg.n_vocab ? static_cast<std::int32_t>(t) : 0; }
    void visBegin();
    void visEnsure();
    void visRow(const VisMap* vm, std::uint32_t r, std::uint32_t pos);
    void visCommit(std::uint32_t n);
    void visRowsCur(std::uint32_t n, std::uint32_t pos0);
    void injectRows();
    // ---- v0252-qwen4-hc (forward/hc.cpp): the hyper-connection residual of a qwen4exp model (hc::hcPath(cfg)). Device only
    // (v0252-qwen4-hcgpu, PLAN V1-166: no host copy of the streams between layers): res / xn / gate [max_batch][hc E] f32
    // (gate also holds a split inject's [n][hc]), lo [max_batch][rank + hc], loa [max_batch][rank] (silu(lo / hc), the up
    // GEMV input), inj [max_batch][hc] (the scatter weights / hc of the last layer mixer), zero [max_batch][E] zeros (x is
    // cleared from it before each block); allocated at the first runHc. Kernels: k.hc_comb_norm / hc_lo / hc_gate_mean.
    struct HcBufs {
        DevPtr res = 0, xn = 0, gate = 0, lo = 0, loa = 0, inj = 0, zero = 0;
        // v0252-qwen4-mtp: the MTP block's own residual [mrows][hc E] (the trunk's res stays for the caller's hidden copy),
        // and its last row for a chained draft step [hc E]; allocated at the first MTP step (mtpBodyHc)
        DevPtr mres = 0, mchain = 0;
        std::uint32_t mrows = 0;
        // v0252-qwen4-mtppf (PLAN V1-173): an MTP call without a draft slot (the prompt rows, an n-gram cycle's MTP KV rows)
        // stops after the MTP KV write (mtpBodyHc); -1: read WHIRL_Q4MTP_KVONLY at the first call ("0" = the whole block)
        std::int8_t kv_only = -1;
        // v0252-qwen4-mtppf: a verify forward leaves its QSA indexer rows for readCycle to pool (runHc); -1: read WHIRL_Q4VPOOL
        // at the first verify ("0" = pool at the end of the forward, as before)
        std::int8_t vpool_defer = -1;
        // v0252-qwen4-prefill (PLAN V1-175): -1 read WHIRL_HC_XH at the first prefill norm (opt-in: "1" = on, else off; the
        // paired screen 2026-12-07 was open, precise +0.57 % +- 0.72, balance +0.47 % +- 1.66): a prefill norm (rows >
        // small_max) then also writes its f16 copy into x16 (hc_comb_norm_h), registered as x16_src = xn for the down GEMM
        std::int8_t xh_mode = -1;
        // v0252-qwen4-8hcn (PLAN V1-169): -1 read WHIRL_HC_XNT at the first f16-xn prefill norm ("0" = hc_comb_norm_v4xh, else
        // hc_comb_norm_v4xt when the code object has it and hc == 4: one block per token, x read once, same bits)
        std::int8_t xnt_mode = -1;
        // v0252-qwen4-prefill c4: -1 read WHIRL_HC_UPGM at the first prefill mixer ("0" = off): the up GEMM and hc_gate_mean as
        // one kernel (hc_up_gm_q8_0) on a prefill (rows > 64, Q8_0 up, hc 4)
        std::int8_t upgm_mode = -1;
        // v0252-qwen4-hcfuse (PLAN V1-175): -1 read WHIRL_HC_DNK at the first prefill mixer (opt-in, "1" = on): a balance / fast prefill
        // (rows > small_max, not prec_dec) runs the down(/inject) GEMM as hc_down_ps_q8_0 (split-K partials into dnp, read from
        // f32 xn: no f32_to_f16 pass) + hc_lo_ps (adds the partials in a fixed order; another sum order than the tuned GEMM:
        // never precise). dnp: [hc_dnk_splits][max_batch][<= 272] f32, allocated by hcEnsure when the kernels exist.
        std::int8_t dnk_mode = -1;
        DevPtr dnp = 0;
        // v0252-qwen4-hcdnrdef: -1 read the numerics flag hc_dnr at hcEnsure (the plan's per-card per-mode default: gfx1201
        // balance "2f"; WHIRL_HC_DNR overrides it, numerics::parseHcDnr). Form of the value:
        // v0252-qwen4-r97hcdn / -r97hcgap (PLAN V1-169): -1 read WHIRL_HC_DNR at hcEnsure (opt-in; unset / "0" off; "2" / "4" / "8" /
        // "16" = that many K slices with hc_dnr_q8_0, a trailing "m" = hc_dnr64_q8_0): a balance / fast prefill (rows > small_max, not
        // prec_dec) runs the down(/inject) GEMM as split-K partials into dnrp + hc_lo_ps (another sum order: never precise; gfx1201
        // only). It reads the registered f16 xn in x16 (WHIRL_HC_XNH's norm, or one f32_to_f16). dnrp: [dnr_s][max_batch][<= 272] f32.
        std::int8_t dnr_mode = -1;
        std::uint8_t dnr_s = 0;
        bool dnr_m64 = false;
        bool dnr_f16 = false;  // v0252-qwen4-r97hcgap: "<S>f" = dequant_f16 into w16 + hc_dnr_f16
        DevPtr dnrp = 0;
        // v0252-qwen4-hcfuse c3: -1 read WHIRL_HC_CNV at the first norm launch (unset: on for the gfx1151 set; "0" off, "1" on): a
        // balance / fast prefill (rows > small_max,
        // not prec_dec) runs hc_comb_norm_v4 (float4; other sum-of-squares order than hc_comb_norm) for the combine / norm launches
        std::int8_t cnv_mode = -1;
        // v0252-qwen4-hcfuse c4: -1 read WHIRL_HC_UPGM2 at the first prefill mixer (unset: on only without hc_up_gm_q8_0 = gfx1201;
        // "1" on, "b" 128 tokens per block, other off): hc_up_gm2_q8_0 / hc_up_gm2b_q8_0 (gfx1151: the same bits as hc_up_gm_q8_0;
        // gfx1201: in place of the tuned up GEMM + hc_gate_mean, balance / fast prefill only)
        std::int8_t upgm2_mode = -1;
        // v0252-qwen4-r97hcup: -1 read WHIRL_HC_UPEPI at the first prefill mixer (unset / "1" / other on, "0" off; the default since
        // v0252-qwen4-r97hcupdef, speed_defaults.tsv hc-upepi-gfx1201): where hc_up_gm2_q8_0 runs
        // (64 tokens per block), hc_up_gm2v_q8_0 instead (gfx1201 only; float4 xn / out epilogue through LDS, same per-element math);
        // v0252-qwen4-8shcup: on gfx1151 hc_up_gmv_q8_0 / hc_up_gmv_q8_0h where hc_up_gm_q8_0 / hc_up_gm_q8_0h run (same bits)
        std::int8_t upepi_mode = -1;
        // v0252-qwen4-r97up16 (PLAN V1-169): -1 read the numerics flag hc_xnh at the first norm launch (v0252-qwen4-xnhdef: the
        // plan's per-card per-mode default, WHIRL_HC_XNH=1 / =0 force it): a balance / fast prefill norm (rows > small_max, not prec_dec) writes res + the f16 xn into x16 only (hc_comb_norm_v4xh, no
        // f32 xn), the down(/inject) GEMM reads it as its registered x16 input and hc_up_gm2vh_q8_0's epilogue reads it in place
        // of xn. xn_h: the last grouped norm went to x16 only (hcb.xn's f32 rows are stale until a norm writes them again)
        std::int8_t xnh_mode = -1;
        bool xn_h = false;
    };
    HcBufs hcb;
    // v0252-qwen4-prefill c5: the MoE kernel table a Q8_0-expert layer plans with (forward/ffn.cpp moeQ8View): moep_gu /
    // moep_dn / moep_dh = the _q8_0 twins, every other moep variant table (fused combine, atomic, fixed-point, coalesced,
    // fused-dequant) empty; -1 = not built yet (opt-in WHIRL_MOEP_Q8=1; otherwise the layer keeps the fused_gu plan)
    kernels::MoeKernels moe_q8v{};
    std::int8_t moe_q8v_on = -1;
    const kernels::MoeKernels& moeQ8View(GgmlType gate, GgmlType up, GgmlType down);
    // v0252-qwen4-prefill: the grouped norm launch of hcCombine / hcMixRows (hc_comb_norm, or hc_comb_norm_h on a prefill)
    // allow_h false: never the f16-only norm of WHIRL_HC_XNH (a mixer whose consumers need the f32 xn recomputes it)
    void hcNormLaunch(DevPtr res, DevPtr xin, DevPtr inj, DevPtr gamma, std::uint32_t n, int op, bool allow_h = true);
    void runHc(std::uint32_t n);
    void hcEnsure();
    // v0252-qwen4-hcfuse: the split-K HC down GEMM (forward/hc.cpp): splits of K and the most output rows it takes, and its rule
    static constexpr std::uint32_t hc_dnk_splits = 4, hc_dnk_rows = 272;
    bool hcDnk(const Mat& dw, std::uint32_t n);
    bool hcDnr(const Mat& dw, std::uint32_t n);  // v0252-qwen4-r97hcdn / -r97hcgap: WHIRL_HC_DNR split-K (forward/hc.cpp)
    // normed: hcb.xn already holds this mixer's grouped norm of rows [0, n) of res (the previous hcCombine / init did it)
    void hcMixRows(const HcMixW& w, DevPtr res, std::uint32_t n, DevPtr out, bool keep_inject, bool normed = false);
    // the combine of rows [0, n) (op 1) or the residual's start from x (op 2); next != null: also next's grouped norm into hcb.xn
    void hcCombine(std::uint32_t n, const HcMixW* next = nullptr, int op = 1);
    void hcToDev(DevPtr dst, const std::vector<float>& v, std::uint64_t count);
    // v0252-qwen4-mtp (forward/hc.cpp): the qwen4exp MTP block over n rows (n <= hcb.mrows) whose token embeddings are in x and
    // whose hidden rows ([n][hc E]) are at `hidden`: per stream enorm(e) | hnorm(h) -> eh_proj, the block's two mixers, its
    // full-attention layer (draft window, MTP KV) and MoE; the last row's residual into hcb.mchain; head: its head mixer
    // output (n_embd) into h, the draft head's input. mtpRowsHc: the rows one call may take (eh_proj runs n * hc rows).
    void mtpBodyHc(DevPtr hidden, std::uint32_t n, bool head);
    std::uint32_t mtpRowsHc();
    // a block input written straight into `in` (no norm in front: the hyper-connection mixer output): drop the conversion
    // caches and, when quant (the fused / int8 decode path), quantize it into xq / xd as rmsnormQ8 would have (forward/dispatch.cpp)
    void plainInput(DevPtr in, std::uint32_t n, bool quant);
    // ---- v0252-qwen4-ple (forward/ple.cpp): the PLE n-gram block of a qwen4exp model (ple::plePath(cfg)), run by runHc on
    // hcb.res before layer cfg.q4.ple_layer's mixers. ple_src: the table rows (set by the loader with the mode's table file,
    // V1-165; null = the block refuses with PleUnsupported); ple_st: the device buffers, the host copies of the norms / conv
    // weights and every sequence's history (whirl/ple.h History: conv input rows and tokens by position), made at the first
    // block. Host round trip for the elementwise steps until the PLE kernels exist (V1-166).
    const whirl::ple::RowSource* ple_src = nullptr;
    struct PleState;
    std::shared_ptr<PleState> ple_st;
    void pleBlock(std::uint32_t n);
    // v0252-qwen4-pleov: pleBlock's host part (state, ids / pos read back, row hashes, table rows into the host buffer);
    // pleEarly + pleEarlyRows run it for a prefill block around runHc's embedding launch (WHIRL_PLE_EARLY=1), so the table
    // read overlaps the GPU's embedding / hc init; pleBlock then skips it. Same host work on the same data, same order.
    // pleHost = pleRead (ids / pos read back, History bookkeeping; syncs the stream) + pleRows (row hashes, table read).
    // runHc calls pleEarly before it enqueues the embedding and pleEarlyRows right after (no-ops unless switched on).
    void pleState();
    void pleHostState();
    void pleWarm();  // v0252-qwen4-pleov: the state's host side at the end of a load (WHIRL_PLE_WARM=1)
    void pleHost(std::uint32_t n);
    void pleRead(std::uint32_t n);
    void pleRows(std::uint32_t n);
    void pleEarly(std::uint32_t n);
    void pleEarlyRows(std::uint32_t n);
    bool pleDevBlock(std::uint32_t n);  // v0252-qwen4-pledev: the prefill injection on the device (default; WHIRL_PLE_DEV=0 = host)
    // ---- v0252-qwen4-qsa (forward/qsa.cpp): Qwen Sparse Attention of a qwen4exp model, first version (whirl/qsa.h): kraw
    // [max_batch][D] f32 (the forward's raw indexer keys); per sequence slot the indexer cache [qsa layer][denseLimit][2 D]
    // f32 on the device + its host mirror; slot[i] = the qsa layer index of trunk layer i (-1: DeltaNet); h_pos / h_seq the
    // forward's row positions and sequences (qsaBegin). Allocated at the first QSA forward.
    struct QsaSeqCache {
        DevPtr dev = 0;
        std::vector<float> host;
        // v0252-qwen4-r97c0: positions [st_lo, st_hi] (empty when st_lo > st_hi) written only on the device by a
        // WHIRL_QSA_PFDEV prefill: the host mirror of those rows is stale until qsaHostRows fetches them
        std::uint32_t st_lo = 1, st_hi = 0;
    };
    struct QsaBufs {
        DevPtr kraw = 0;
        std::uint32_t n_slots = 0;
        std::vector<std::int32_t> slot;
        std::vector<QsaSeqCache> seqs;
        std::vector<std::vector<float>> h_knorm;
        std::vector<float> h_kraw;
        std::vector<std::int32_t> h_pos;
        std::vector<std::uint32_t> h_seq;
        // v0252-qwen4-dgraph: the deferred indexer rows of a captured decode token (one row): kd_* [n_slots][D] f32 raw keys,
        // pos_* the token's position (i32); cur = the latest replayed token, prev = the one before (the graph copies cur to
        // prev at its start). pend_*: the host pooling of that row is still owed (qsaDeferred); seq_*: its sequence.
        DevPtr kd_cur = 0, kd_prev = 0, pos_cur = 0, pos_prev = 0;
        bool pend_cur = false, pend_prev = false;
        std::uint32_t seq_cur = 0, seq_prev = 0;
        std::shared_ptr<void> pin;  // pinned staging of the deferred rows (qsaDeferEnsure)
        // v0252-qwen4-mtp: an eager forward of up to max_small_batch rows (an MTP verify) writes each QSA layer's raw keys
        // into kr [n_slots][max_small_batch][D] f32 and the host pools them once at the end of the forward (qsaRowsPool):
        // one stream sync instead of one per QSA layer; same writeRow per layer and row, so the same cache bits
        DevPtr kr = 0;
        std::shared_ptr<void> pin_rows;  // [n_slots][max_small_batch][D] keys down, [n_slots][max_small_batch][2 D] rows up
        std::uint32_t kr_n = 0;
        bool kr_pend = false;
        // v0252-qwen4-r97c0 (PLAN V1-169): WHIRL_QSA_PFDEV=1 (read once into pf_env): a prefill forward (one sequence, more
        // than max_small_batch rows) writes each QSA layer's cache rows on the device (qsaDevRows) instead of the per-layer
        // sync + download + host writeRow + upload; the host mirror of those rows is owed (pf_pend: pf_n rows of sequence
        // pf_seq, positions h_pos); at the next host step qsaPfPool marks them stale (PFDEV=1: qsaHostRows fetches the few
        // rows a later host pooling reads) or fills the mirror in full (PFDEV=2 / PFCHECK). Never precise (RoPE last bits).
        int pf_env = -1;
        int pf_check = -1;  // WHIRL_QSA_PFCHECK=1: qsaPfPool compares the device pooled keys with the host ones (stderr)
        int pf_time = 0;    // WHIRL_QSA_PFTIME=1: the host mirror fetch / fill times on stderr
        // try3: pf_tail [n_slots][c][2 D] f32 device gather of the incomplete block's rows [pf_tlo, pf_tlo + pf_tn) (qsaPfTail)
        DevPtr pf_tail = 0;
        std::uint32_t pf_tlo = 0, pf_tn = 0;
        bool pf_pend = false;
        std::uint32_t pf_n = 0, pf_seq = 0;
        std::vector<float> h_pf;
        // v0252-qwen4-sparse (PLAN V1-166): rows = the cache rows per layer (max_ctx rounded up to c, at least the dense limit);
        // sparse_fwd: this forward runs the block-sparse path (a row past the dense limit, WHIRL_QSA_SPARSE on). Device
        // scratch of qsaSparseAttn for up to kSpRows rows at a time: qidx [max_batch][H D] (the indexer query rows),
        // scores [kSpRows][max_blocks], sel [kSpRows][sel_stride] cells + nsel [kSpRows], the split partials pml / pacc.
        std::uint32_t rows = 0;
        bool sparse_fwd = false;
        int sparse_env = -1;  // WHIRL_QSA_SPARSE read once: 1 on, 0 off
        DevPtr qidx = 0, scores = 0, sel = 0, nsel = 0, pml = 0, pacc = 0;
        std::uint32_t max_blocks = 0, sel_stride = 0;
        // v0252-qwen4-qsagpu (PLAN V1-175): WHIRL_QSA_WMMA=1 (read once; balance / fast prefill only): vis [max_batch][vis_words]
        // selection bit rows of the forward's rows for qsa_sxm<NP> (allocated at the first such forward)
        int wmma_env = -1;
        DevPtr vis = 0;
        std::uint32_t vis_words = 0;
    };
    QsaBufs qsab;
    void qsaEnsure();
    QsaSeqCache& qsaSeq(std::uint32_t s);
    void qsaBegin(std::uint32_t n);
    void qsaAttn(std::size_t i, std::uint32_t n);
    // v0252-qwen4-sparse (forward/qsa.cpp): the cache rows per layer (from max_ctx), whether a forward whose last row
    // is at position top may run (dense up to the limit; the sparse path past it when it is available), and the sparse
    // attention of one QSA layer (indexer query, scores, top-k, block-sparse attention, combine, o projection).
    std::uint32_t qsaRows();
    bool qsaSparseReady();
    bool qsaSparseNeeded(std::uint64_t top);
    void qsaDevRows(std::size_t i, std::uint32_t n, DevPtr kraw, std::uint32_t ks);
    void qsaSparseAttn(std::size_t i, std::uint32_t n);
    int qsaWmmaPick(std::uint32_t n);  // v0252-qwen4-qsagpu: qsa_sxm index for this forward, -1 = the scalar qsa_attn_*
    void qsaDumpSel(std::size_t i, std::uint32_t r0, std::uint32_t rn);  // debug: WHIRL_QSA_DUMPSEL
    // ---- v0252-qwen4-dgraph (forward/hc.cpp decodeStepHc, PLAN V1-166 follow-up): the decode graph of a hyper-connection
    // model. A token has one host step (PLE: the table rows need the token, which only the device knows in pipelined
    // decode), so it is two graphs: a = the embedding up to the PLE layer, decode_graph = the rest + argmax; pleBlock runs
    // eagerly in between. QSA's indexer pooling (host, nothing reads the cache inside a forward yet) is deferred to the
    // next host step (qsaDeferred). capturing: runHc is being captured (QSA defers, PLE splits the capture); pos: the host
    // position of the next decodeStep (beginDecode sets it, any other forward clears it; < 0 = eager decode).
    struct HcGraph {
        std::unique_ptr<hip::Graph> a;
        bool capturing = false;
        std::int64_t pos = -1;
        bool sparse = false;  // v0252-qwen4-sparse: the captured graphs run the sparse QSA path (re-captured when it flips)
        std::uint32_t seq = 0;  // v0252-qwen4-sparse: the sequence the graphs were captured for (its indexer cache pointer)
    };
    HcGraph hcg;
    void decodeStepHc();
    bool hcGraphOk();
    void hcSplitPle(std::uint32_t n);
    void qsaDeferEnsure();
    void qsaDeferred(bool prev);  // pool one deferred row (prev or cur) into the host mirror + device cache
    void qsaFlush();              // pool every deferred row still owed (before an eager forward / a new capture)
    // v0252-qwen4-mtp: pool the small eager forward's rows (qsab.kr), once per forward; pf (v0252-qwen4-r97c0): also the
    // host mirror a WHIRL_QSA_PFDEV prefill left owed (false at the end of that forward itself: the next host step pools it)
    void qsaRowsPool(bool pf = true);
    bool qsaPfOn();    // v0252-qwen4-r97c0: WHIRL_QSA_PFDEV=1
    void qsaPfPool();  // v0252-qwen4-r97c0: the owed host mirror rows of a device-written prefill (one sync, no upload)
    void qsaHostRows(std::uint32_t s, std::uint32_t lo, std::uint32_t hi);  // v0252-qwen4-r97c0: fetch stale host mirror rows
    void qsaPfTail(std::size_t i, std::uint32_t n);  // v0252-qwen4-r97c0 try3: device gather of the tail rows of layer i
};

}  // namespace whirl::qwen35
