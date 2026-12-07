// The qwen4exp (Qwen4-35B-A3B) load decisions of Model::load, as pure functions the CPU tests pin (v0252-qwen4-load,
// PLAN V1-165 prerequisite; progress/v0252-qwen4-load.PRIOR_ART.md):
//   - the n-gram table precision a mode reads (precise / balance: the Q8_0 table, fast: the 4-bit table;
//     numerics::ngram_prec_by_mode, Sir Pifeng 2026-12-05) and the file taken from --ngram / --ngram-fast;
//   - the table file's precision check (a 4-bit file as --ngram, a Q8_0 one as --ngram-fast);
//   - the context cap: this build's QSA is the dense first version, so a sequence holds at most qsa::denseLimit(cfg)
//     tokens (2051 for Qwen4-35B-A3B);
//   - DFlash2 drafting off (the hyper-connection model has no capture path; runHc refuses HcUnsupported). MTP drafting is on
//     since v0252-qwen4-mtp (V1-163: the file's blk.<n_layer> nextn block, forward/hc.cpp mtpBodyHc).
// Every refusal is a ModelError with one line a user can act on. qwen35 / qwen35moe: active() is false and none of this runs.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "model/ngram/ngram.h"
#include "model/qwen35/model_error.h"
#include "whirl/hc.h"
#include "whirl/model_types.h"
#include "whirl/numerics.h"
#include "whirl/qsa.h"

#include <cstddef>
#include <cstdint>
#include <format>
#include <string>

namespace whirl::qwen35::q4load {

// The model is a qwen4exp one this loader wires (hyper-connection trunk).
inline bool active(const Config& c) { return hc::hcPath(c); }

// The n-gram table precision the request reads: a plain mode by numerics::ngram_prec_by_mode, an explicit item list by
// its ngram4 item (the same rule as numerics::plan on a PLE model).
inline numerics::NgramPrec ngramWant(const numerics::Request& r) {
    if (r.custom) return r.has(numerics::Item::ngram4) ? numerics::NgramPrec::q4 : numerics::NgramPrec::q8;
    return numerics::ngram_prec_by_mode[static_cast<std::size_t>(r.mode)];
}

// The table file for this request (ngram::choose); a missing or wrong-kind file is ModelError("NgramTable", why).
inline ngram::Choice tableChoice(const numerics::Request& r, const ngram::Files& files) {
    try {
        return ngram::choose(ngramWant(r), files);
    } catch (const ngram::Error& e) {
        throw ModelError("NgramTable", e.what());
    }
}

// After ngram::Table::open: the file's type against the choice (ModelError("NgramTable", why) on a mismatch).
inline void tableCheck(const ngram::Choice& c, const ngram::TableInfo& t) {
    try {
        ngram::checkPrecision(c, t);
    } catch (const ngram::Error& e) {
        throw ModelError("NgramTable", e.what());
    }
}

// The context this build can run: requested tokens capped at qsa::denseLimit(cfg) on a QSA model (0 = the server's
// "allocate later" stays 0). note: set to a load-log line when the cap lowered the request.
// v0252-qwen4-sparse (PLAN V1-166): sparse = WHIRL_QSA_SPARSE=1, the block-sparse path past the limit: no cap.
inline std::uint32_t ctxCap(const Config& c, std::uint32_t req, std::string* note = nullptr, bool sparse = false) {
    if (!qsa::qsaPath(c) || req == 0 || sparse) return req;
    const std::uint32_t lim = qsa::denseLimit(c);
    if (req <= lim) return req;
    if (note)
        *note = std::format("note: qwen4exp: context {} -> {} tokens (this build runs the dense first version of the sparse "
                            "attention, at most {} tokens per sequence)\n",
                            req, lim, lim);
    return lim;
}

// DFlash2 drafting for this model: off on qwen4exp in this build (MTP drafting is on, v0252-qwen4-mtp).
inline bool draftingOff(const Config& c) { return active(c); }
// v0252-qwen4-mtppf (PLAN V1-173): the load note on MTP drafting. has_mtp: the file's nextn block was loaded. The loader does
// not read WHIRL_MTP (the env snapshot rule: no direct env read in loader.cpp); the CLI / server decide drafting from it, so
// the note says what loading means for both settings instead of claiming "drafting on" (it did even with WHIRL_MTP=0).
inline std::string mtpNote(bool has_mtp) {
    if (!has_mtp) return "note: qwen4exp: no MTP block in this file (plain decoding), DFlash2 drafting off\n";
    return "note: qwen4exp: MTP block loaded (the file's nextn block; MTP drafting unless WHIRL_MTP=0), DFlash2 drafting off\n";
}
// --draft dflash on a qwen4exp model: the refusal text ("" = allowed).
inline std::string dflashRefusal(const Config& c) {
    return draftingOff(c) ? std::string("qwen4exp: --draft dflash is not supported yet (no DFlash2 drafter for the hyper-connection model); "
                                        "run without --draft")
                          : std::string();
}

}  // namespace whirl::qwen35::q4load
