// Host-memory mock of the server's device and model interfaces, for testing
// the engine (scheduling, prefix cache, shared prefix checkpoints, host
// tiers, MTP / n-gram acceptance, sampling) without a GPU.
// SPDX-License-Identifier: Apache-2.0
//
// The mock model is a deterministic toy language model whose next-token
// distribution depends on the *whole* history as the engine hands it over:
//   - a recurrent hash H kept in every DeltaNet layer's conv / ssm state
//     buffers (each layer stores a layer-salted copy; inconsistent copies
//     "poison" the state),
//   - the KV rows of positions 0 .. p read back through the sequence's page
//     table (every attention layer and the MTP layer store (token, pos, H);
//     a row whose position field does not match "poisons" the output),
// so a wrong checkpoint, page table, page copy or tier restore changes the
// generated text, and every such inconsistency is counted (poison()).
// Verify follows the replay model (pending rows reach the state at the next
// verify / commitSeq). MTP drafts are the true continuation, corrupted with
// a deterministic probability, so acceptance varies but greedy output never
// depends on the drafts.

#pragma once

#include "server/backend.h"
#include "device/null_backend.h"
#include "whirl/tokenizer.h"
#include "../../kernels/spec_accept.h"  // v0252-e1p1: SpecAccArgs / SpecNextTab (MockModel::specAccept runs the header)
#include "../../kernels/spec_accept_relax.h"  // v0252-e1fast: the relaxed accept rule (MockModel::specAccept runs the header)

#include <atomic>
#include <cstdint>
#include <map>
#include <map>
#include <mutex>
#include <set>
#include <vector>

namespace whirl::test {

struct MockConfig {
    std::uint32_t n_layer = 8;     // attention every 4th layer
    std::uint32_t n_embd = 16;
    std::uint32_t parallel = 4;
    std::uint32_t slot_ctx = 16384;
    std::uint32_t pool_tokens = 65536;
    std::uint32_t max_batch = 4096;
    bool mtp = true;
    double draft_miss = 0.3;       // probability that a draft is wrong
    // arch025-mutgap2: a wrong MTP draft is the target row's runner-up (logit 8.65 vs 10: inside relaxacc's top-k / alpha 0.1
    // window, like dfl_miss_runner_up) instead of a random text token
    bool mtp_miss_runner_up = false;
    double eos_rate = 0.0;         // per-token probability that <|im_end|> is the argmax
    // simulated device time (busy wait; 0 = none): per prefill row, per verify cycle
    double prefill_us_per_row = 0;
    double cycle_us = 0;
    // > 0: the next token depends on the last token only, drawn from the first `markov` words
    // (greedy output cycles: n-gram drafts hit)
    std::uint32_t markov = 0;
    // > 0: chunk-schedule sensitivity (TAIL-CK bitwise guard): a prefill forward that starts at a
    // position that is not a multiple of sched_grid perturbs the recurrent state, like a GPU forward
    // split off the cold chunk schedule rounds differently; the greedy reference never splits, so
    // any off-grid prefill split shows up as a changed output
    std::uint32_t sched_grid = 0;
    // DFlash2 drafter (--draft dflash): block size, capture rows, probability that a draft is wrong
    bool dflash = false;
    std::uint32_t dfl_block = 8;
    std::uint32_t dfl_cap_rows = 2048;
    double dfl_miss = 0.3;
    // FR-DFL P2-3: a wrong draft is the target row's runner-up (logit 8.65 vs 10: p / p_max 0.26, inside
    // relaxacc's greedy top-k / alpha 0.1 window) instead of a random text token
    bool dfl_miss_runner_up = false;
    // FR-DFL P3-3: context ring rows (0 = unlimited map): an ingest of position p drops p - ring, p - 2 ring, ...
    // like the real ring; dfl_need_ctx > 0: a draft whose context lacks one of the min(pos, need) rows
    // before pos counts in dflHoles() (the engine called the slot ready with rows the ring no longer has)
    std::uint32_t dfl_ring = 0;
    std::uint32_t dfl_need_ctx = 0;
    // v0252-dspine-p3: a DSpine-like drafter (block-causal): a draft block of width w (> 0) runs only w + 1 rows and returns
    // at most w drafts, the first rows of the full block (Model::dspineDraft); false = DFlash2 (width ignored, whole block)
    bool dfl_causal = false;
    // FR-SRV P2-5: false = the DeltaNet verify keeps snapshot sets instead of replaying kept rows
    // (gfx1151 / Radeon 8060S, WHIRL_GDN_REPLAY=0): the state after a verify holds every row, and
    // restoreSeqSnapshot(s, j) rolls it back to snapshot set j. Sets are allocated lazily by a verify
    // that needs them (like Model::verifyBatchEnqueue) or up front by ensureSnapshots.
    bool replay = true;
    // arch025-mutgap: false = no fused decode (the engine limits the MTP draft count to 1, like a model without the fused kernels)
    bool fused = true;
    // arch024-S0a (KvArr copy pin, PLAN M3 / A1 / C8): extra pool arrays per attention layer (and MTP) after K and V,
    // with these row bytes, in kvArrays() order K, V, extra...: none = f16-shaped (K, V), two = q8h / q4-shaped (K, V,
    // K scales, V scales). The mock never reads them; the engine copies, spills and restores them like the real ones.
    std::vector<std::uint32_t> kv_extra_rows;
    // v0252-n10: the in-forward state capture (ServerModel::stateCaptureOk / setStateCapture) is available; false = a model
    // without it (the engine then keeps the TAIL-CK forward end)
    bool state_capture = true;
    // v0252-btl: most rows of one batched verify / MTP step (ServerModel::verifyRows; the real model: 16, or 32 with the
    // wide verify). A verify or an MTP step r = 0 with more rows throws BatchTooLarge, as Context::verifyBatchEnqueue /
    // mtpBatchStepEx do (src/model/qwen35/forward/mtp_verify.cpp:165 / :244).
    std::uint32_t verify_rows = qwen35::max_small_batch;
    // v0252-f1: the model supports the relaxacc one-pass check (setRelaxRank; the verify writes each MTP draft's full-row
    // rank / row max / logit like argmax_rank_rows_to); false = the engine keeps topkRows (as a model without the kernel)
    bool relax_rank = false;
    // v0252-precfix: ServerModel::segJoinMin (the real model: 16, or 32 for a MoE model in precise). A prefillSegs segment
    // of <= seg_join_min rows counts in segSmall() (the real Context::prefillSegs throws BadBatch for it after the fix)
    std::uint32_t seg_join_min = qwen35::max_small_batch;
    // v0252-e1p1 (feat026-acc port): the mock has the device accept kernel (specAccept runs kernels/spec_accept.h on the
    // host, as spec_accept_rows does on the GPU); false = a code object without spec_accept_rows
    bool spec_acc_kernel = true;
    // feat026-acc-r1: every Nth specAccept (0 = never) writes an out-of-range accept count (nd + 5) for its first
    // device-decided sequence, like a broken device result: modes 2/3 must fall back to the host, mode 4 must report it
    std::uint32_t spec_acc_corrupt = 0;
    // v0252-e1p1b (E1): the mock has the E1 device-input path (ServerModel::e1InputsOk, with replay and the accept kernel);
    // false = a code object without set_rows_dp / rmsnorm_q8_rows_dv
    bool e1_inputs = true;
    // v0252-e1p1c (E1 lookahead): every Nth specAccept (0 = never) decides ONE accepted draft fewer than the rule for its
    // first device-decided sequence with at least one accepted draft, and stores every word of that shorter decision
    // (ACC0 / ACC / CHOSEN / NPOS / NROW / NPEND): a device result that is in range and self-consistent but not the
    // host's. gpu / gpu-zc follow it (an exact prefix is still exact: same text); check mode reports it - and a lookahead
    // cycle that already consumed those words cannot be taken back (the engine fails the request)
    std::uint32_t spec_acc_short = 0;
    // v0252-e1s8 (E1 in snapshot mode, the gfx1151 select mode; kernels/gdn_select.h): with replay = false, true = the model
    // keeps its snapshot sets and a spare set as real buffers (pointer tables, like Context) and a verify of a sequence marked
    // by setPending(s, qwen35::npend_dev) selects its input on the "device" from the NPEND word: candidates = the snapshot
    // sets of the sequence's last verify + its live state, own snapshots into the candidates it did not take, final state
    // into the spare set. settleSelect renames the tables, dropPending gives the state back (end inside the window). false =
    // the value snapshots of FR-SRV P2-5 and no E1 path in snapshot mode (as before)
    bool snap_select = false;
    // v0252-e1s8: snapshot sets allocated by the constructor (whirl-server's startup ensureSnapshots; 0 = none up front)
    std::uint32_t snap_sets = 0;
    // v0252-e1fast (PLAN V1-93 P3): the model has spec_accept_relax_rows (ServerModel::specRelaxOk; also needs relax_rank and
    // spec_acc_kernel): specAccept after setSpecRelax runs kernels/spec_accept_relax.h on the host, with the history rings and
    // the rank words the engine gave it, as the kernel does on the GPU; false = a code object without it (gfx1201 today)
    bool relax_dev = false;
    // v0252-e1fast: with markov > 0, the runner-up (mtp_miss_runner_up) depends on the last token only too, so a relaxed keep
    // repeats with the text's cycle and the relaxacc repetition guard refuses keeps (false: the runner-up of the whole history)
    bool runner_up_markov = false;
};

class MockModel final : public server::ServerModel {
public:
    MockModel(device::Backend& ops, const Tokenizer& tok, const MockConfig& mc);
    ~MockModel() override;

    const qwen35::Config& cfg() const override { return cfg_; }
    device::Stream stream() const override { return stream_; }
    server::DevPtr logits() const override { return logits_; }
    server::DevPtr hn() const override { return hn_; }
    server::DevPtr mtpH() const override { return seqs_[cur_].hid; }
    server::DevPtr seqHid(std::uint32_t s) const override { return seqs_[s].hid; }
    std::span<const server::DevPtr> convState() const override { return seqs_[cur_].conv; }
    std::span<const server::DevPtr> ssmState() const override { return seqs_[cur_].ssm; }
    std::uint64_t convBytes() const override { return 32; }
    std::uint64_t ssmBytes() const override { return 64; }
    std::uint32_t curSeq() const override { return cur_; }
    std::uint32_t poolPages() const override { return pool_pages_; }
    std::uint32_t seqPages() const override { return seq_pages_; }
    std::uint32_t maxBatch() const override { return mc_.max_batch; }
    std::uint32_t snapSets() const override { return mc_.replay ? 0 : snap_sets_; }
    void ensureSnapshots(std::uint32_t n) override;
    bool gdnReplay() const override { return mc_.replay; }
    bool fusedDecode() const override { return mc_.fused; }
    bool canSegment() const override { return true; }
    std::vector<server::KvArr> kvArrays() const override;
    // v0.2.2.2 memory governor: new pool arrays (the old rows are gone: a stale page table or a restore into the old
    // arrays poisons the output); fail_resize: the next resize fails (keeps the size)
    bool resizePool(std::uint32_t tokens) override;
    std::uint32_t resizes() const { return resizes_.load(); }
    std::atomic<bool> fail_resize{false};

    void selectSeq(std::uint32_t s) override { cur_ = s; }
    void commitSeq(std::uint32_t s) override;
    void dropPending(std::uint32_t s) override;
    void setPending(std::uint32_t s, std::uint32_t rows) override {
        seqs_[s].npend = rows;
        seqs_[s].held = false;
    }
    void restoreSeqSnapshot(std::uint32_t, std::uint32_t) override;
    void settleSelect(std::uint32_t s, std::uint32_t acc) override;  // v0252-e1s8 (snap_select)
    void mapPages(std::uint32_t s, std::uint32_t first, std::span<const std::int32_t> phys) override;
    void reset() override;

    void forward(std::span<const std::uint32_t> tokens, std::uint32_t pos0) override;
    void prefillMtpChunk(std::span<const std::uint32_t> tokens, std::uint32_t pos0, std::size_t off, std::size_t n,
                         std::optional<server::DevPtr> prev_hidden) override;
    void prefillSegs(std::span<const server::PSeg> segs, bool with_mtp) override;
    void segLogitsToFront(std::uint32_t k) override;
    std::uint32_t argmax() override;
    // v0252-n10: the state capture, as the real model's contract says: the recurrent hash after the first `row` rows of
    // the next solo prefill forward (forward / prefillMtpChunk) written into the given buffers in writeH's layout. A
    // capture the contract does not allow (armed for a segmented forward, a row not inside the forward or not 64-aligned)
    // poisons the output; captures() counts the ones written.
    bool stateCaptureOk(std::uint32_t n, std::uint32_t row) const override;
    void setStateCapture(std::uint32_t row, std::span<const server::DevPtr> conv, std::span<const server::DevPtr> ssm) override;
    std::uint64_t captures() const { return captures_.load(); }
    // prefill forwards run so far (forward / prefillMtpChunk / prefillSegs each count one)
    std::uint64_t prefillForwards() const { return pf_forwards_.load(); }

    void setDraftCutoff(float, std::uint32_t) override {}
    void mtpBatchStepEx(std::span<const server::MSeg> segs, std::uint32_t r, bool draft) override;
    std::uint32_t verifyBatchEnqueue(std::span<const server::VSeg> segs) override;
    bool setRelaxRank(server::DevPtr stats, std::uint32_t seg_mask, std::uint32_t stride) override;
    void readCtl(std::span<std::int32_t> dst) override;
    void mtpEnqueue(server::DevPtr hidden, std::span<const std::uint32_t> tokens, std::uint32_t pos0) override;
    void topkRows(std::uint32_t row0, std::uint32_t rows, std::uint32_t k, float inv_t, server::DevPtr ids,
                  server::DevPtr vals, server::DevPtr stats) override;

    std::uint32_t verifyRows() const override { return mc_.verify_rows; }
    // v0252-precfix: the join bound, the prefillSegs calls so far, the segments of <= segJoinMin() rows among them, and the
    // smallest segment seen (0 = none)
    std::uint32_t segJoinMin() const override { return mc_.seg_join_min; }
    std::uint64_t segForwards() const { return seg_forwards_.load(); }
    std::uint64_t segSmall() const { return seg_small_.load(); }
    std::uint32_t minSegRows() const { return min_seg_rows_.load(); }
    // v0252-btl: the batched MTP step's contract, as the real model has it (Context::mtpBatchStepEx): r = 0 takes at most
    // verifyRows() pend rows in all (and max_small_batch per segment), else BatchTooLarge; a step r >= 1 reads, for its
    // segment kk, the head row kk the step just before it wrote for the same sequence at r - 1 (the model's h rows; any
    // other model call in between overwrites them): a mismatch counts in hidMismatch(). Per decode cycle (the MTP steps
    // up to the verify, or up to an MTP step that throws): the largest single step r = 0 and the largest cycle total of
    // step r = 0 rows (both counted before the limit check), the cycles with more than one step r = 0 (split) and the
    // cycles whose step r = 0 rows exceed verifyRows().
    std::uint32_t maxStepRows() const { return max_step_rows_.load(); }
    std::uint32_t maxCycleStepRows() const { return max_cycle_rows_.load(); }
    std::uint32_t splitCycles() const { return split_cycles_.load(); }
    std::uint32_t overCycles() const { return over_cycles_.load(); }

    std::uint32_t dflashMaxDrafts() const override { return mc_.dflash ? mc_.dfl_block - 1 : 0; }
    std::uint32_t captureN() const override;
    void dflashIngest(std::uint32_t s, std::uint32_t row0, std::uint32_t n, std::uint32_t pos0) override;
    std::vector<std::uint32_t> dflashDraft(std::uint32_t s, std::uint32_t anchor, std::uint32_t pos, float p_min,
                                           std::uint32_t n_min, std::uint32_t width) override;
    void dflashTrim(std::uint32_t s, std::uint32_t keep) override;
    std::uint32_t dflashRing() const override { return mc_.dfl_ring; }
    std::uint64_t dflHoles() const { return dfl_holes_; }
    // DFlash2: ingested rows that did not match the capture (wrong row / sequence / position),
    // context rows from another lineage seen by a draft, draft blocks run
    std::uint64_t dflBad() const { return dfl_bad_; }
    std::uint64_t dflStale() const { return dfl_stale_; }
    std::uint64_t dflBlocks() const { return dfl_blocks_; }
    // v0252-dspine-p3: the width argument of the draft blocks: blocks with width 0 (the engine gave no limit), with a width
    // above dflashMaxDrafts(), and the largest width seen
    std::uint64_t dflWidthZero() const { return dfl_width_zero_; }
    std::uint64_t dflWidthOver() const { return dfl_width_over_; }
    std::uint32_t dflWidthMax() const { return dfl_width_max_; }

    // Reference: greedy continuation of `prompt` computed from scratch
    // (independent of the engine), stopping at <|im_end|> / <|endoftext|>
    // unless ignore_eos, or after max_tokens.
    std::vector<std::uint32_t> greedyReference(std::span<const std::uint32_t> prompt, std::uint32_t max_tokens,
                                               bool ignore_eos) const;

    // Consistency violations seen (wrong state copies, page tables, KV rows).
    std::uint64_t poison() const { return poison_.load(); }
    // Hidden rows consumed with the wrong position (MTP bookkeeping).
    std::uint64_t hidMismatch() const { return hid_mismatch_.load(); }
    std::uint64_t rowsRun() const { return rows_run_; }
    // most rows of one prefill forward so far (like Model::forward, more than max_batch throws BatchTooLarge)
    std::uint32_t maxPrefillRows() const { return max_pf_rows_.load(); }
    // arch025-mutgap: most draft rows of one verify segment so far (the per-slot draft count the engine asked for)
    std::uint32_t maxSegDrafts() const { return max_seg_nd_.load(); }
    // v0252-f1: topkRows calls, verifies that wrote one-pass rank rows, rank rows written
    std::uint64_t topkCalls() const { return topk_calls_.load(); }
    std::uint64_t rankVerifies() const { return rank_verifies_.load(); }
    std::uint64_t rankRows() const { return rank_rows_.load(); }
    // v0252-e1p1 (feat026-acc port, WHIRL_SPEC_ACC): the device accept kernel, run on the host with the same code
    // (kernels/spec_accept.h): result words 50 .. 56 of each control area, the next-cycle rows, and (host != null) the
    // verify's control areas written into host (the gpu-zc zero-copy write). readCtlPinned: the pinned read (counted
    // apart from readCtl, so a test sees which read a cycle used; gpu-zc must use neither)
    void readCtlPinned(std::span<std::int32_t> dst) override;
    bool specAcceptOk() const override { return mc_.spec_acc_kernel; }
    void specAccept(const SpecAccArgs& a, std::int32_t* host) override;
    // v0252-e1fast
    bool specRelaxOk() const override { return mc_.relax_dev && mc_.relax_rank && mc_.spec_acc_kernel; }
    void setSpecRelax(const SpecRelaxArgs& r, server::DevPtr rank, std::int32_t* hist, std::int32_t* rhost) override;
    // relaxed launches (specAccept after setSpecRelax), sequences decided by the relaxed rule, drafts it kept by the relaxed
    // rule, relaxed keeps the repetition guard refused, setSpecRelax calls without a specAccept after them (never expected)
    struct RelaxCounts {
        std::uint64_t launches = 0, seqs = 0, relaxed = 0, guarded = 0, orphan = 0;
    };
    RelaxCounts relaxCounts() const;
    void readSpecTab(SpecNextTab& t) override;
    std::uint64_t specAccepts() const { return spec_accepts_.load(); }
    std::uint64_t specCorrupted() const { return spec_corrupted_.load(); }  // feat026-acc-r1 (MockConfig::spec_acc_corrupt)
    std::uint64_t specShorted() const { return spec_shorted_.load(); }      // v0252-e1p1c (MockConfig::spec_acc_short)
    std::uint64_t readCtlCalls() const { return readctl_calls_.load(); }
    std::uint64_t readCtlPinnedCalls() const { return readctl_pinned_calls_.load(); }

    // ---- v0252-e1p1b (E1 next-cycle inputs on the device; WHIRL_E1). The mock reads a device input the way the model's
    // kernels do: VSeg::dev -> row 0 = the CHOSEN word, position = the NPOS word (sg.next / sg.pos are only compared with
    // them: a host copy that differs counts in disagree - in the synchronous P1b cycle they must agree); MSeg::e1_rows -> step
    // 0's rows = the last verify's argmax words at pend_pos + j, the chain continues from row ACC (pend must be empty);
    // setPending(s, qwen35::npend_dev) -> the replay count is the NPEND word; SpecAccArgs::pos < 0 -> the NPOS word.
    // (v0252-e1s8: or snapshot mode with the select mode, MockConfig::snap_select)
    bool e1InputsOk() const override { return mc_.e1_inputs && (mc_.replay || mc_.snap_select) && mc_.spec_acc_kernel; }
    // v0252-e1s8: select verifies run, settles, given-back states (dropPending in the window), settles that found no select
    // verify to settle (a bookkeeping error: also poison)
    struct SelCounts {
        std::uint64_t selects = 0, settles = 0, given_back = 0, bad_settles = 0;
    };
    SelCounts selCounts() const;
    struct E1Counts {
        std::uint64_t verify_segs = 0;   // verify segments with dev
        std::uint64_t mtp_segs = 0;      // MTP step-0 segments with e1_rows
        std::uint64_t padded_rows = 0;   // step-0 rows past the accepted count (draft-area rows of a padded step 0)
        std::uint64_t npend_dev = 0;     // replays whose count came from the NPEND word
        std::uint64_t pos_dev = 0;       // accept sequences whose position came from the NPOS word
        std::uint64_t disagree = 0;      // a host copy (next, pos, pend) that differs from the control words
        // v0252-e1p1c (E1 lookahead, WHIRL_E1=2): verify segments of a cycle submitted before the host read the cycle
        // before it (VSeg::next == qwen35::tok_dev): the host's position is only an upper bound there - a device position
        // above it counts in disagree
        std::uint64_t ahead_segs = 0;
        // v0252-e1grp: device-position verify segments without an interval of row 0's position (VSeg::pos_n 0), with the
        // device position outside pos - pos_n + 1 .. pos, and the widest interval given; segments whose device position was
        // the interval's lowest / highest value (the interval is tight: both ends occur)
        std::uint64_t no_interval = 0, interval_out = 0, interval_max = 0, interval_lo_hits = 0, interval_hi_hits = 0;
    };
    E1Counts e1Counts() const;
    std::uint64_t verifyCalls() const { return verify_calls_.load(); }

private:
    std::atomic<std::uint64_t> e1_vsegs_{0}, e1_msegs_{0}, e1_padded_{0}, e1_npend_{0}, e1_pos_{0}, e1_disagree_{0}, verify_calls_{0};
    std::atomic<std::uint64_t> e1_ahead_{0}, spec_shorted_{0};  // v0252-e1p1c
    std::atomic<std::uint64_t> e1_no_iv_{0}, e1_iv_out_{0}, e1_iv_max_{0}, e1_iv_lo_{0}, e1_iv_hi_{0};  // v0252-e1grp
    SpecNextTab spec_tab_{};  // the next-cycle rows of the last specAccept (engine thread)
    // v0252-e1fast: the one-shot relaxed arguments (setSpecRelax) and the counters (engine thread writes, tests read after)
    bool rx_on_ = false;
    SpecRelaxArgs rx_{};
    server::DevPtr rx_rank_ = 0;
    std::int32_t* rx_hist_ = nullptr;
    std::int32_t* rx_rhost_ = nullptr;
    std::atomic<std::uint64_t> rx_launches_{0}, rx_seqs_{0}, rx_relaxed_{0}, rx_guarded_{0}, rx_orphan_{0};
    std::atomic<std::uint64_t> spec_accepts_{0}, spec_corrupted_{0}, readctl_calls_{0}, readctl_pinned_calls_{0};
    void prefillRows(std::size_t n);
    struct State {
        std::uint64_t h = 0;   // recurrent hash
        std::uint64_t kv = 0;  // fold of the KV rows 0 .. pos
        std::uint32_t pos = 0; // position of the last token folded in (+1), for hidden rows
    };
    struct PendRow {
        std::uint32_t tok, pos;
    };
    struct Seq {
        std::vector<server::DevPtr> conv, ssm;
        server::DevPtr hid = 0;
        std::vector<std::int32_t> ptab;
        std::vector<PendRow> pend;  // rows of the last verify
        std::uint32_t npend = 0;
        std::array<std::int32_t, qwen35::ctl_words> ctl{};
        State chain{};              // MTP draft chain
        std::uint32_t chain_pos = 0;
        // v0252-e1s8 (snap_select): drafts of the last verify (the next select verify's candidates m), the candidate count of
        // the last verify if it selected (else -1: nothing to settle), the spare holds the state of the cycle before
        std::uint32_t sel_m = 0;
        std::int32_t sel_cm = -1;
        bool held = false;
    };
    // v0252-e1s8 (snap_select): the snapshot sets and the spare set as pointer tables (per layer, 0 for attention layers)
    std::vector<std::vector<server::DevPtr>> pconv_, pssm_;
    std::vector<std::uint32_t> powner_;  // the sequence whose verify wrote the set last
    std::vector<server::DevPtr> spconv_, spssm_;
    std::atomic<std::uint64_t> sel_selects_{0}, sel_settles_{0}, sel_given_{0}, sel_bad_{0};
    bool physical() const { return !mc_.replay && mc_.snap_select; }
    std::vector<server::DevPtr> allocStateTable();
    std::uint64_t readHAt(std::span<const server::DevPtr> conv, std::span<const server::DevPtr> ssm) const;
    static std::uint64_t mix(std::uint64_t h, std::uint64_t a, std::uint64_t b);
    std::uint64_t readH(const Seq& s) const;
    void writeH(Seq& s, std::uint64_t h);
    void writeKv(Seq& s, std::uint32_t pos, std::uint32_t tok, std::uint64_t h);
    // fold of KV rows [0, pos) of sequence s (validated)
    std::uint64_t kvPrefix(const Seq& s, std::uint32_t pos) const;
    static std::uint64_t kvRow(std::uint32_t tok, std::uint32_t pos, std::uint64_t h);
    std::uint32_t nextToken(std::uint64_t h, std::uint64_t kv) const;
    std::uint32_t runnerUp(std::uint64_t h, std::uint64_t kv) const;
    void writeLogits(std::uint32_t row, std::uint64_t h, std::uint64_t kv);
    void writeHidden(server::DevPtr dst, const State& st) const;
    State readHidden(server::DevPtr src) const;
    // runs tokens through sequence s from its committed state, writing KV,
    // hidden rows (hn rows r0 ..), returns the state after the last token
    State runRows(Seq& s, std::span<const std::uint32_t> toks, std::uint32_t pos0, std::uint32_t r0, bool commit);
    void prefillOne(std::uint32_t s, std::span<const std::uint32_t> toks, std::uint32_t pos0, std::uint32_t r0,
                    std::uint32_t logits_row, std::optional<server::DevPtr> prev_hidden, bool mtp, std::uint32_t cap = 0);
    // v0252-n10: the capture armed by setStateCapture, taken (and cleared) by the next prefill forward
    std::uint32_t takeCapture(std::size_t n, bool solo);
    void writeHTo(std::span<const server::DevPtr> conv, std::span<const server::DevPtr> ssm, std::uint64_t h) const;
    std::uint32_t sc_row_ = 0;  // (engine thread only)
    std::vector<server::DevPtr> sc_conv_, sc_ssm_;
    std::atomic<std::uint64_t> captures_{0}, pf_forwards_{0};  // written by the engine thread, read by the test
    std::uint32_t corruptDraft(std::uint32_t truth, std::uint64_t key) const;
    std::uint64_t stepH(std::uint64_t h, std::uint32_t tok, std::uint32_t pos) const;
    struct CapRow {
        std::uint32_t seq, tok;
        State st;
    };
    void capRow(std::uint32_t seq, std::uint32_t tok, const State& st);
    std::vector<CapRow> cap_;
    std::vector<std::map<std::uint32_t, State>> dfl_ctx_;
    std::uint64_t dfl_bad_ = 0, dfl_stale_ = 0, dfl_blocks_ = 0, dfl_holes_ = 0;
    std::uint64_t dfl_width_zero_ = 0, dfl_width_over_ = 0;
    std::uint32_t dfl_width_max_ = 0;

    server::DevPtr rr_stats_ = 0;  // v0252-f1: the pending one-pass request (one-shot)
    std::uint32_t rr_mask_ = 0, rr_stride_ = 0;
    std::atomic<std::uint64_t> topk_calls_{0}, rank_verifies_{0}, rank_rows_{0};
    device::Backend& ops_;
    const Tokenizer& tok_;
    MockConfig mc_;
    qwen35::Config cfg_;
    device::Stream stream_ = nullptr;
    server::DevPtr logits_ = 0, hn_ = 0;
    std::vector<Seq> seqs_;
    std::uint32_t cur_ = 0;
    std::uint32_t pool_pages_ = 0, seq_pages_ = 0;
    std::vector<server::DevPtr> kc_, vc_;  // per attention layer + MTP (last)
    std::vector<std::uint32_t> xrow_;      // MockConfig::kv_extra_rows
    std::vector<server::DevPtr> xc_;       // extra arrays: [array * xrow_.size() + j]
    std::vector<std::uint32_t> attn_layers_;
    std::vector<std::uint32_t> text_ids_;
    std::uint32_t im_end_ = 0, eot_ = 0;
    mutable std::atomic<std::uint64_t> poison_{0};
    std::atomic<std::uint32_t> resizes_{0};
    std::atomic<std::uint32_t> max_pf_rows_{0};
    std::atomic<std::uint64_t> seg_forwards_{0}, seg_small_{0};  // v0252-precfix (engine thread writes, the test reads)
    std::atomic<std::uint32_t> min_seg_rows_{0};
    std::atomic<std::uint32_t> max_seg_nd_{0};
    // v0252-btl: the MTP step accounting of the current decode cycle (engine thread) and its results (read by the test)
    struct HeadRow {
        std::uint32_t seq = 0, r = 0;
        bool operator==(const HeadRow&) const = default;
    };
    std::vector<HeadRow> h_rows_;  // the head rows of the last MTP step with draft = true (empty: overwritten since)
    std::uint32_t cyc_rows_ = 0, cyc_calls_ = 0;
    void endMtpCycle();
    std::atomic<std::uint32_t> max_step_rows_{0}, max_cycle_rows_{0}, split_cycles_{0}, over_cycles_{0};
    mutable std::atomic<std::uint64_t> hid_mismatch_{0};
    std::uint64_t rows_run_ = 0;
    std::vector<std::uint32_t> seg_logits_rows_;
    // replay off: snapshot sets (sequence, recurrent hash after that verify row)
    struct Snap {
        std::uint32_t seq = ~0u;
        std::uint64_t h = 0;
    };
    std::vector<Snap> snaps_;
    std::uint32_t snap_sets_ = 0;
};

}  // namespace whirl::test
