// The model operations the server engine needs, behind an interface so the
// engine (scheduling, prefix cache, shared prefix checkpoints, host tiers,
// sampling) can run against a host-memory mock in tests. The production
// implementation (src/model/qwen35/server_model.cpp) forwards to whirl::qwen35::Model
// (include/whirl/model.h, owned by the model area; this header and the server core see only
// whirl/model_types.h, arch025-M3); the semantics of every
// call are those of the Model member of the same name.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cache/cache_model.h"  // CacheModel: the calls of the cache side (arch025-lane2 D2.2)
#include "device/backend.h"
#include "model/qwen35/kv.h"  // qwen35::KvArray (arch025-M2)
#include "vision_iface.h"
#include "whirl/vision.h"  // vision::Vision (makeQwen35Vision); vision_iface.h only names the types (arch025-lane2 leg 5 S6)
#include "whirl/spec_sample.h"  // spec::DraftSample (was reached through model.h)
#include "whirl/model_types.h"  // not whirl/model.h: the server core sees the model types only (arch025-M3)

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// v0252-e1p1 (feat026-acc port): the device accept decision's argument and next-rows types (kernels/spec_accept.h, shared
// with the kernel spec_accept_rows); only names here - the engine's decode cycle and the backends include the header
struct SpecAccArgs;
struct SpecNextTab;
struct SpecRelaxArgs;  // v0252-e1fast (kernels/spec_accept_relax.h)

namespace whirl::server {

using device::DevPtr;
using qwen35::MSeg;
using qwen35::PSeg;
using qwen35::VSeg;

// One KV pool array (every attention layer, then the MTP layer): base
// address and bytes per token row. Page p of the array is at
// base + p * kv_page * row. (arch025-M2: the model's qwen35::KvArray, src/model/qwen35/kv.h; also declared by
// cache/cache_model.h)
using KvArr = qwen35::KvArray;

// cfg, stream, convState / ssmState, convBytes / ssmBytes, curSeq, seqPages, commitSeq, dropPending, mapPages:
// CacheModel (src/cache/cache_model.h, arch025-lane2 D2.2), the part the cache side (CkptStore, PagePool, TierBridge) sees.
class ServerModel : public CacheModel {
public:
    virtual ~ServerModel() = default;

    // ---- device buffers (see Model members of the same names)
    virtual DevPtr logits() const = 0;   // row r at logits + r * n_vocab * 4
    virtual DevPtr hn() const = 0;       // normed trunk hidden rows (n_embd f32 each)
    virtual DevPtr mtpH() const = 0;     // MTP hidden rows of the current sequence
    virtual DevPtr seqHid(std::uint32_t s) const = 0;

    // ---- sizes and switches
    virtual std::uint32_t poolPages() const = 0;
    virtual std::uint32_t maxBatch() const = 0;
    virtual std::uint32_t snapSets() const = 0;
    // DeltaNet snapshot sets for the verify without replay (at least n, at most gdn_max_snap)
    virtual void ensureSnapshots(std::uint32_t n) = 0;
    virtual bool gdnReplay() const = 0;
    virtual bool fusedDecode() const = 0;
    virtual bool canSegment() const = 0;
    virtual std::vector<KvArr> kvArrays() const = 0;
    // v0.2.2.2 memory governor: free the KV pool and allocate one of `tokens` tokens (whole pages) while no sequence
    // uses it (every slot idle; the engine re-runs initPool). false: not supported. On an allocation failure the
    // implementation allocates the previous size again and throws only if that fails too.
    virtual bool resizePool(std::uint32_t tokens) { (void)tokens; return false; }

    // ---- sequences
    virtual void selectSeq(std::uint32_t s) = 0;
    // rows == qwen35::npend_dev (v0252-e1p1b, E1): the count is the sequence's ctl_npend control word (e1InputsOk models)
    virtual void setPending(std::uint32_t s, std::uint32_t rows) = 0;
    virtual void restoreSeqSnapshot(std::uint32_t s, std::uint32_t set) = 0;
    virtual void reset() = 0;

    // ---- forward
    virtual void forward(std::span<const std::uint32_t> tokens, std::uint32_t pos0) = 0;
    virtual void prefillMtpChunk(std::span<const std::uint32_t> tokens, std::uint32_t pos0, std::size_t off,
                                 std::size_t n, std::optional<DevPtr> prev_hidden) = 0;
    virtual void prefillSegs(std::span<const PSeg> segs, bool with_mtp) = 0;
    virtual void segLogitsToFront(std::uint32_t k) = 0;
    virtual std::uint32_t argmax() = 0;
    // v0252-n10: the TAIL-CK checkpoint written inside a prefill forward (EngineOptions::tail_ck_in_forward, gfx1201).
    // stateCaptureOk: the next solo prefill forward of n rows (forward / prefillMtpChunk, not prefillSegs) can write the
    // recurrent state as it is after its first `row` rows - bitwise what a forward ending there leaves (Model: the
    // chunked DeltaNet scan split at that 64-aligned row, the conv rolling state through gdn_conv_state's snapshot).
    // setStateCapture: arm that for the next solo prefill forward only (per layer the conv / ssm destinations, laid out
    // as convState() / ssmState(), 0 for an attention layer); with MTP, prefillMtpChunk then runs the MTP row at `row`
    // on its own, as a forward ending there would (Model::prefillMtpChunk). Cleared by that forward, also when it throws.
    virtual bool stateCaptureOk(std::uint32_t n, std::uint32_t row) const { (void)n, (void)row; return false; }
    virtual void setStateCapture(std::uint32_t row, std::span<const DevPtr> conv, std::span<const DevPtr> ssm) {
        (void)row, (void)conv, (void)ssm;
    }

    // ---- speculative decoding
    virtual void setDraftCutoff(float p_min, std::uint32_t n_min) = 0;
    virtual void mtpBatchStepEx(std::span<const MSeg> segs, std::uint32_t r, bool draft) = 0;
    virtual std::uint32_t verifyBatchEnqueue(std::span<const VSeg> segs) = 0;
    // relaxacc one-pass check (v0252-f1, fast): the next verifyBatchEnqueue also writes, for the segments in seg_mask (bit k =
    // segs[k]) with MTP drafts, [stride] int32 draft rank, [stride] float row max, [stride] float draft logit at stats (row =
    // verify row; sampling::RelaxRows rank layout). One-shot. false: not supported (the engine keeps topkRows).
    virtual bool setRelaxRank(DevPtr stats, std::uint32_t seg_mask, std::uint32_t stride) { (void)stats, (void)seg_mask, (void)stride; return false; }
    virtual void readCtl(std::span<std::int32_t> dst) = 0;
    // ---- v0252-e1p1 (feat026-acc port; WHIRL_SPEC_ACC, kernels/spec_accept.h). readCtlPinned: dst is pinned host memory
    // (an async copy on the model stream + a stream sync instead of the staged pageable copy). specAccept: the accept
    // decision of the verify just enqueued, on the device, into the result words 50 .. 56 of each control area (and the
    // next cycle's rows); host != null (pinned host memory, readCtl's layout): the verify's control areas are written there
    // too, visible once the model stream is synced (device::Backend::streamSync(stream())). readSpecTab: the next cycle's
    // rows of the last specAccept (blocking; WHIRL_SPEC_ACC=check and tests; t untouched when there is none).
    // Defaults: no device accept (the engine keeps the host path; specAccept is never called when specAcceptOk() is false).
    virtual void readCtlPinned(std::span<std::int32_t> dst) { readCtl(dst); }
    virtual bool specAcceptOk() const { return false; }
    // ---- v0252-e1p1b (E1, WHIRL_E1; PLAN V1-93 P1b): the next cycle's inputs from the control words the accept kernel
    // wrote (qwen35::ctl_acc / ctl_chosen / ctl_npos / ctl_npend) instead of host values: VSeg::dev, MSeg::e1_rows,
    // setPending(s, qwen35::npend_dev) and SpecAccArgs::pos < 0. e1InputsOk: the model supports it (the device-input
    // kernels, the accept kernel, DeltaNet replay mode - or v0252-e1s8 snapshot mode with the select mode below). Default: no
    // (the engine never takes the E1 path then).
    virtual bool e1InputsOk() const { return false; }
    // ---- v0252-e1s8 (E1 in DeltaNet snapshot mode, gfx1151; kernels/gdn_select.h): in snapshot mode (gdnReplay() false)
    // setPending(s, qwen35::npend_dev) marks the sequence's NEXT verify as a select verify (its input state is chosen on the
    // device by the NPEND word the accept of the verify before it writes; its outputs go to buffers other than that input).
    // settleSelect(s, acc): the host has read that accept (acc accepted drafts, after the end-of-turn cut, = the device's
    // words): rename the state buffers; until the next verify, dropPending(s) gives the sequence the state after that
    // accepted cycle back (the select verify in flight is dropped). Called only for a model whose e1InputsOk() holds in
    // snapshot mode. Default: nothing (no such model).
    virtual void settleSelect(std::uint32_t s, std::uint32_t acc) { (void)s, (void)acc; }
    virtual void specAccept(const SpecAccArgs& /*a*/, std::int32_t* /*host*/) {}
    // ---- v0252-e1fast (PLAN V1-93 P3; kernels/spec_accept_relax.h): the relaxacc accept decision on the device, so a fast
    // cycle can be submitted one cycle ahead. specRelaxOk: the model has the kernel (spec_accept_relax_rows) and every greedy
    // relaxacc verify gets the one-pass rank words (setRelaxRank holds). setSpecRelax: one-shot arguments of the NEXT
    // specAccept, which then decides the sequences with r.on by the relaxed rule: rank = the stats buffer given to setRelaxRank
    // for that verify, hist = the per-slot history rings (pinned host memory, WHIRL_SR_HIST words per slot), rhost = pinned
    // host memory for a copy of the rank words (may be null). Defaults: no such kernel (fast cycles keep the host decision).
    virtual bool specRelaxOk() const { return false; }
    virtual void setSpecRelax(const SpecRelaxArgs& /*r*/, DevPtr /*rank*/, std::int32_t* /*hist*/, std::int32_t* /*rhost*/) {}
    virtual void readSpecTab(SpecNextTab& /*t*/) {}
    // speculative sampling of MTP drafts (numerics item specsample): per sequence, set before the
    // draft steps of a cycle. Race coupling (whirl/spec_sample.h): the device draws draft r as
    // argmin E/q and the host draws the target as argmin E/p with the same E, accepting on an exact
    // token match, so q is never read back (the device still writes it, for kernel tests only).
    // Not supported: drafts stay greedy (exact-match acceptance).
    virtual bool draftSampleOk() const { return false; }
    virtual void setDraftSample(std::uint32_t s, const spec::DraftSample& ds) { (void)s, (void)ds; }
    virtual void mtpEnqueue(DevPtr hidden, std::span<const std::uint32_t> tokens, std::uint32_t pos0) = 0;

    // ---- sampling: topk_rows over logits rows row0 .. row0 + rows - 1 into
    // ids [rows][k] i32, vals [rows][k] f32, stats [rows][2] {max, sum exp((x - max) * inv_t)}
    virtual void topkRows(std::uint32_t row0, std::uint32_t rows, std::uint32_t k, float inv_t, DevPtr ids,
                          DevPtr vals, DevPtr stats) = 0;

    // ---- vision (image prompts; see whirl/vismap.h). Defaults: no image support.
    // image map of sequence s for the following forwards (nullptr: text only)
    virtual void setVisMap(std::uint32_t s, const qwen35::VisMap* vm) { (void)s, (void)vm; }
    // the model has the multi-section RoPE attention prep (attn_prep_m)
    virtual bool hasMrope() const { return false; }
    // prefill scratch the encoder may borrow between forwards: {ptr, bytes}
    virtual std::size_t lendScratch(std::span<std::array<std::uint64_t, 2>> out) const { (void)out; return 0; }
    // the lent scratch was overwritten (drop cached activation copies)
    virtual void scratchClobbered() {}
    // free the RoPE row buffer when no sequence has an image map
    virtual void visRelease() {}
    // the RoPE row buffer is allocated
    virtual bool visRowsAllocated() const { return false; }

    // ---- optional profiling (WHIRL_PROFILE): per-op-class GPU times of the
    // MTP steps (which = 0) and the verify (which = 1) of decode cycles with
    // `slots` decoding slots
    static constexpr std::size_t n_prof_classes = 10;
    virtual void profileStart(int which, std::size_t slots) { (void)which, (void)slots; }
    virtual void profileStop() {}
    virtual void profileFlush(std::size_t slots) { (void)slots; }
    // accumulated ms per op class (and reset)
    virtual void profileTake(std::size_t slots, std::array<double, n_prof_classes>& mtp_ms,
                             std::array<double, n_prof_classes>& ver_ms) {
        (void)slots, (void)mtp_ms, (void)ver_ms;
    }
    virtual const char* profileClassName(std::size_t i) const { (void)i; return "?"; }
    // most rows of one batched verify / MTP step (qwen35::max_verify_rows with the wide GEMV path)
    virtual std::uint32_t verifyRows() const { return qwen35::max_small_batch; }
    // v0252-precfix (PLAN V1-85): a prefill chunk joins a segmented forward (prefillSegs) only with more rows than this
    // (qwen35: Context::segJoinMin, 32 for a MoE model in precise). Default: max_small_batch (the rule since v0.1.0)
    virtual std::uint32_t segJoinMin() const { return qwen35::max_small_batch; }

    // ---- DFlash2 drafter (--draft dflash; see Model::dflash*). Defaults: no drafter.
    // most drafts of one block (block - 1)
    virtual std::uint32_t dflashMaxDrafts() const { return 0; }
    // the latest forward / verify of n rows captured the target features of its last captureN()
    // rows: capture row c is row n - captureN() + c
    virtual std::uint32_t captureN() const { return 0; }
    // context rows of slot s at positions pos0 .. pos0 + n - 1 from capture rows row0 .. row0 + n - 1
    virtual void dflashIngest(std::uint32_t s, std::uint32_t row0, std::uint32_t n, std::uint32_t pos0) {
        (void)s, (void)row0, (void)n, (void)pos0;
    }
    // one block [anchor, MASK...] at pos .. against slot s's context: up to dflashMaxDrafts() drafts; width = the drafts the
    // engine can verify for this slot (v0252-dspine-p3: a DSpine drafter runs only width + 1 block rows, DFlash2 ignores it)
    virtual std::vector<std::uint32_t> dflashDraft(std::uint32_t s, std::uint32_t anchor, std::uint32_t pos, float p_min,
                                                   std::uint32_t n_min, std::uint32_t width) {
        (void)s, (void)anchor, (void)pos, (void)p_min, (void)n_min, (void)width;
        return {};
    }
    // forget slot s's context rows at positions >= keep
    virtual void dflashTrim(std::uint32_t s, std::uint32_t keep) { (void)s, (void)keep; }
    // rows of a slot's context ring (position p goes to row p % ring: an ingest overwrites the row of
    // position p - ring); 0 = no limit
    virtual std::uint32_t dflashRing() const { return 0; }
};

// Production backend over a loaded qwen35::Model (setupSeqs / allocKvPool done).
std::unique_ptr<ServerModel> makeQwen35Backend(qwen35::Model& m);

// Production image encoder for the server (vision::Vision on the model stream).
std::unique_ptr<ServerVision> makeQwen35Vision(vision::Vision& v, qwen35::Model& m);

}  // namespace whirl::server
