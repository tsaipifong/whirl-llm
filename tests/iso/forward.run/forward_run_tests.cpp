// whirl-iso-forward-run-tests: the module forward.run (src/model/qwen35/forward/run.cpp: Model::forward / step, the
// device-resident decode step, the layer loop run, lendScratch) built over the forward files it calls - mtp_verify (which calls
// run.cpp back: the cycle is declared with the REAL file, progress/arch025-n8b3.PRIOR_ART.md design 2), attn, ffn, gdn, dispatch,
// vision_rows - and forward.state, WITHOUT prefill.cpp (ARCH-1 8.5 isolation, arch025-n8b3, PLAN N8 batch 3): a call into
// prefill.cpp, class Model, the engine or the server log is LNK2019 here. Host-only cases (argument checks before any launch,
// the scratch list lent to the vision encoder) on tests/iso/fake_hip.cpp.
// SPDX-License-Identifier: Apache-2.0
#include "iso/iso_test.h"
#include "model/qwen35/context.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Link doubles for this test program only (as tests/iso/forward.state): Context's TuneTable member defaults (model.core).
namespace whirl::qwen35 {
GemvR defaultGemvR() { return {}; }
GemvW defaultGemvW() { return {}; }
GemvR defaultGemvWHead() { return {}; }
}  // namespace whirl::qwen35

// v0252-qwen4-hcgpu: the launch / allocation / copy recorders of the HIP link double (tests/iso/fake_hip.cpp)
namespace whirl::hip::isofake {
struct Launch {
    Function f;
    Dim3 grid, block;
};
struct Copies {
    long long uploads = 0, downloads = 0, syncs = 0, d2d = 0;
};
void recordAllocs(bool on);
void recordLaunches(bool on);
std::vector<Launch> recordedLaunches();
void recordCopies(bool on);
Copies recordedCopies();
}  // namespace whirl::hip::isofake

namespace {

namespace q = whirl::qwen35;

struct RunProbe : q::Context {
    using q::Context::attn_out;  // Scratch (a protected base of Context)
    using q::Context::ffn_g;
    using q::Context::ff_scratch;
    using q::Context::ffn_u;
    using q::Context::qf;
};

std::string codeOf(const std::function<void()>& f) {
    try {
        f();
    } catch (const q::ModelError& e) {
        return e.code();
    } catch (const std::logic_error&) {
        return "device";  // reached the HIP link double: the arguments were accepted
    }
    return "";
}

std::unique_ptr<RunProbe> probe() {
    auto c = std::make_unique<RunProbe>();
    c->max_batch = 8;
    c->max_ctx = 100;
    c->host_ids.assign(2 * 64, 0);
    return c;
}

void testForwardArgs() {
    auto c = probe();
    const std::vector<std::uint32_t> none, one(1, 3), full(8, 3), over(9, 3);
    ISO_CHECK(codeOf([&] { c->forward(none, 0); }) == "BatchTooLarge");
    ISO_CHECK(codeOf([&] { c->forward(over, 0); }) == "BatchTooLarge");
    ISO_CHECK(codeOf([&] { c->forward(full, 0); }) == "device");  // max_batch rows are allowed
    ISO_CHECK(codeOf([&] { c->forward(full, 92); }) == "device");  // ends exactly at max_ctx
    ISO_CHECK(codeOf([&] { c->forward(full, 93); }) == "ContextTooLong");
    ISO_CHECK(codeOf([&] { c->forward(one, 99); }) == "device");
}

void testStep() {
    auto c = probe();
    ISO_CHECK(codeOf([&] { c->step(3, 99); }) == "device");  // one token at the last position
    ISO_CHECK(codeOf([&] { c->step(3, 100); }) == "ContextTooLong");
}

void testLendScratch() {
    auto c = probe();
    c->cfg.n_embd = 16;
    c->cfg.n_ff = 32;
    c->cfg.n_head = 2;
    c->cfg.head_dim = 8;
    c->ff_scratch = 32;
    c->ffn_g = 0x1000;
    c->ffn_u = 0;  // not allocated: skipped
    c->qf = 0x3000;
    c->attn_out = 0x4000;
    std::array<std::array<std::uint64_t, 2>, 8> out{};
    const std::size_t n = c->lendScratch(out);
    ISO_CHECK(n == 3);
    ISO_CHECK(out[0][0] == 0x1000 && out[0][1] == 8ull * 32 * 4);         // ffn_g: B * ff_scratch f32
    ISO_CHECK(out[1][0] == 0x3000 && out[1][1] == 8ull * 2 * 8 * 2 * 4);  // qf: B * n_head * head_dim * 2 f32
    ISO_CHECK(out[2][0] == 0x4000 && out[2][1] == 8ull * 2 * 8 * 4);      // attn_out
    std::array<std::array<std::uint64_t, 2>, 2> two{};
    ISO_CHECK(c->lendScratch(two) == 2 && two[1][0] == 0x3000);  // at most out.size() regions
}

// v0252-qwen4-hcgpu (PLAN V1-166): a qwen4exp forward keeps its hyper-connection streams on the device - no upload,
// download or stream sync between the embedding and the logits (V1-160 read the streams back around every sub-block:
// 654 copies per decode token on the 8060S). A tiny hyper-connection Context (E 64, hc 4, rank 8, f32 weights at fake
// addresses, no trunk layer: the embedding, the stream init and the head mixer) and one direct layer sub-block (attention
// mixer + combine) run on the launch / allocation / copy recorders of tests/iso/fake_hip.cpp; red on the V1-160 tree.
struct HcProbe : q::Context {
    using q::Context::hcCombine;
    using q::Context::hcEnsure;
    using q::Context::hcMixRows;
    using q::Context::hcb;
    using q::Context::runHc;
    using q::Context::hcg;  // v0252-qwen4-dgraph
    using q::Context::h;    // v0252-qwen4-mtp
    using q::Context::hn;
    using q::Context::mtp;
    using q::Context::mtpBodyHc;
    using q::Context::mtpRowsHc;
    using q::Context::attn_kv_only;  // v0252-qwen4-mtppf
    using q::Context::draftAttn;
    using q::Context::qsab;
};

whirl::hip::Function hfn(std::uintptr_t i) { return reinterpret_cast<whirl::hip::Function>(i); }

q::Mat hcMat(std::uintptr_t ptr, std::uint32_t ncols, std::uint32_t nrows) {
    q::Mat m;
    m.ptr = ptr;
    m.ty = whirl::gguf::GgmlType::f32;
    m.ncols = ncols;
    m.nrows = nrows;
    m.row_bytes = static_cast<std::uint64_t>(ncols) * 4;
    return m;
}

std::unique_ptr<HcProbe> hcProbe() {
    auto c = std::make_unique<HcProbe>();
    c->max_batch = 8;
    c->max_ctx = 100;
    c->host_ids.assign(2 * 64, 0);
    c->cfg.n_embd = 64;
    c->cfg.n_vocab = 16;
    c->cfg.eps = 1e-6f;
    c->cfg.q4.hc = true;
    c->cfg.q4.hc_count = 4;
    c->cfg.q4.hc_rank = 8;
    c->tok_embd = hcMat(0xA0000, 64, 16);
    c->output = hcMat(0xB0000, 64, 16);
    const std::uint32_t W = 4 * 64;
    c->hc_head.norm = 0xC0000;
    c->hc_head.down = hcMat(0xC1000, W, 8);
    c->hc_head.up = hcMat(0xC2000, 8, W);
    whirl::kernels::KernelTable& k = c->k;
    k.get_rows[static_cast<std::size_t>(whirl::gguf::GgmlType::f32)] = hfn(0x10);
    k.gemv1[static_cast<std::size_t>(whirl::gguf::GgmlType::f32)] = hfn(0x20);
    k.rmsnorm = hfn(0x30);
    k.quantize_q8 = hfn(0x40);
    k.hc_comb_norm = hfn(0x50);
    k.hc_lo = hfn(0x60);
    k.hc_gate_mean = hfn(0x70);
    return c;
}

q::HcMixW hcLayerMixer() {
    q::HcMixW m;
    m.norm = 0xD0000;
    m.down_inject = hcMat(0xD1000, 4 * 64, 8 + 4);
    m.up = hcMat(0xD2000, 8, 4 * 64);
    return m;
}

void testHcNoHostCopy() {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    fake::recordAllocs(true);
    fake::recordLaunches(true);
    fake::recordCopies(true);
    std::string err;
    try {
        c->runHc(1);  // decode: one row
        c->runHc(3);  // prefill: three rows
        const q::HcMixW m = hcLayerMixer();
        c->hcMixRows(m, c->hcb.res, 1, 0xE0000, true);  // one layer sub-block: the attention mixer and its combine
        c->hcCombine(1);
    } catch (const std::exception& e) {
        err = e.what();
    }
    const fake::Copies cp = fake::recordedCopies();
    const std::size_t launches = fake::recordedLaunches().size();
    fake::recordCopies(false);
    fake::recordLaunches(false);
    fake::recordAllocs(false);
    if (!err.empty()) std::printf("  hc no-host-copy: threw %s\n", err.c_str());
    std::printf("  hc no-host-copy: uploads %lld downloads %lld syncs %lld d2d %lld launches %zu\n", cp.uploads, cp.downloads, cp.syncs, cp.d2d,
                launches);
    ISO_CHECK(err.empty());
    ISO_CHECK(launches > 0);
    ISO_CHECK(cp.uploads == 0);
    ISO_CHECK(cp.downloads == 0);
    ISO_CHECK(cp.syncs == 0);
}

// v0252-qwen4-dgraph: the decode step of a hyper-connection model is captured once the host knows its position
// (beginDecode), and runs eagerly (no capture) when it does not. The fake HIP refuses a capture with a message naming
// Graph::beginCapture, which proves the route; a refused capture must leave the eager state (hcg.capturing) untouched.
// Red on the int0252 tree: there a hyper-connection model was never captured (run.cpp decodeStep).
void testHcDecodeCaptured() {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    fake::recordAllocs(true);
    fake::recordLaunches(true);
    fake::recordCopies(true);
    std::string eager_err, cap_err;
    try {
        c->hcg.pos = -1;  // no beginDecode: eager
        c->decodeStep();
    } catch (const std::exception& e) {
        eager_err = e.what();
    }
    const std::size_t eager_launches = fake::recordedLaunches().size();
    try {
        c->hcg.pos = 5;  // as after beginDecode(5)
        c->decodeStep();
    } catch (const std::exception& e) {
        cap_err = e.what();
    }
    fake::recordCopies(false);
    fake::recordLaunches(false);
    fake::recordAllocs(false);
    std::printf("  hc decode captured: eager '%s' launches %zu; with a position '%s'\n", eager_err.c_str(), eager_launches, cap_err.c_str());
    ISO_CHECK(eager_err.empty());
    ISO_CHECK(eager_launches > 0);
    ISO_CHECK(cap_err.find("Graph::beginCapture") != std::string::npos);
    ISO_CHECK(!c->hcg.capturing);
}

// v0252-qwen4-mtp (PLAN V1-163): the MTP block of a hyper-connection model reads the trunk's hc E residual (llama.cpp
// t_h_nextn), not the head-mixed hn rows, and a chained draft step reads the previous step's MTP residual (hcb.mchain), not
// the head output h. qwen35 / qwen35moe keep hn / h, n_embd wide. Red before V1-163: the accessors did not exist (the CLI
// copied hn, n_embd floats per row, for every model).
q::MtpW hcMtp(bool q4) {
    q::MtpW w;
    w.q4 = q4;
    w.eh_proj = hcMat(0xF1000, 2 * 64, 64);
    w.enorm = 0xF2000;
    w.hnorm = 0xF3000;
    w.hc.attn = hcLayerMixer();
    w.hc.ffn = hcLayerMixer();
    w.hc_head.norm = 0xF4000;
    w.hc_head.down = hcMat(0xF5000, 4 * 64, 8);
    w.hc_head.up = hcMat(0xF6000, 8, 4 * 64);
    return w;
}

void testHcMtpHidden() {
    auto c = hcProbe();
    c->hn = 0x1100;
    c->h = 0x1200;
    c->hcb.res = 0x1300;
    c->hcb.mchain = 0x1400;
    ISO_CHECK(c->mtpHidWidth() == 64 && c->mtpHidSrc() == 0x1100 && c->draftChainHidden() == 0x1200);  // no MTP block
    c->mtp = hcMtp(false);
    ISO_CHECK(c->mtpHidWidth() == 64 && c->mtpHidSrc() == 0x1100 && c->draftChainHidden() == 0x1200);  // a qwen35 MTP block
    c->mtp = hcMtp(true);
    std::printf("  hc mtp hidden: width %llu src %llx chain %llx\n", static_cast<unsigned long long>(c->mtpHidWidth()),
                static_cast<unsigned long long>(c->mtpHidSrc()), static_cast<unsigned long long>(c->draftChainHidden()));
    ISO_CHECK(c->mtpHidWidth() == 4 * 64);
    ISO_CHECK(c->mtpHidSrc() == 0x1300);
    ISO_CHECK(c->draftChainHidden() == 0x1400);
}

// v0252-qwen4-mtp: mtpBodyHc runs the block on its own residual (hcb.mres) and gives the trunk's residual back on every
// exit (the ResSwap guard; the fake HIP runs the whole block here) - so the rows the caller copies
// into mtp_h after a verify are the trunk's; more rows than one call may take (eh_proj runs n * hc rows) are refused.
void testHcMtpResidualKept() {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    c->mtp = hcMtp(true);
    c->cfg.n_head = 2;  // the attention head split (a zero head count divides by zero)
    c->cfg.n_head_kv = 1;
    c->cfg.head_dim = 32;
    fake::recordAllocs(true);
    fake::recordLaunches(true);
    fake::recordCopies(true);
    std::string err, err_big;
    whirl::hip::DevPtr trunk = 0;
    try {
        c->hcEnsure();
        trunk = c->hcb.res;
        c->mtpBodyHc(0xF7000, 2, true);
    } catch (const std::exception& e) {
        err = e.what();
    }
    try {
        c->mtpBodyHc(0xF7000, c->mtpRowsHc() + 1, true);
    } catch (const q::ModelError& e) {
        err_big = e.code();
    } catch (const std::exception& e) {
        err_big = e.what();
    }
    const std::size_t launches = fake::recordedLaunches().size();
    fake::recordCopies(false);
    fake::recordLaunches(false);
    fake::recordAllocs(false);
    std::printf("  hc mtp residual kept: stopped '%s' launches %zu rows/call %u; too many rows '%s'\n", err.c_str(), launches, c->mtpRowsHc(),
                err_big.c_str());
    ISO_CHECK(trunk != 0);
    ISO_CHECK(c->hcb.res == trunk);
    ISO_CHECK(c->hcb.mres != 0 && c->hcb.mres != trunk && c->hcb.mrows == 2);  // max_batch 8 / hc 4
    ISO_CHECK(launches > 0);
    ISO_CHECK(err_big == "BatchTooLarge");
}

// v0252-qwen4-mtppf (PLAN V1-173): an MTP call without a draft slot (head = false: the prompt rows, an n-gram cycle's MTP
// KV rows) only has to fill the MTP KV - row r's K / V come from row r's own inputs, and the block output after the
// attention (the ffn mixer, MoE, both combines, hcb.mchain) is read only for a draft - so with hcb.kv_only it stops after
// the attention: fewer launches than the whole block, the trunk's residual given back; with a draft slot (head = true) the
// whole block runs either way. Red before V1-173: kv_only did not change the launches.
std::size_t mtpLaunches(int kv_only, bool head, std::string& err, bool& res_kept) {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    c->mtp = hcMtp(true);
    c->cfg.n_head = 2;
    c->cfg.n_head_kv = 1;
    c->cfg.head_dim = 32;
    c->hcb.kv_only = static_cast<std::int8_t>(kv_only);
    fake::recordAllocs(true);
    fake::recordLaunches(true);
    fake::recordCopies(true);
    whirl::hip::DevPtr trunk = 0;
    try {
        c->hcEnsure();
        trunk = c->hcb.res;
        (void)fake::recordedLaunches();
        fake::recordLaunches(false);
        fake::recordLaunches(true);  // count the MTP block's launches only
        c->mtpBodyHc(0xF7000, 2, head);
    } catch (const std::exception& e) {
        err = e.what();
    }
    const std::size_t launches = fake::recordedLaunches().size();
    fake::recordCopies(false);
    fake::recordLaunches(false);
    fake::recordAllocs(false);
    res_kept = trunk != 0 && c->hcb.res == trunk;
    return launches;
}

// the MTP layer's attention with attn_kv_only: the K / V store, then nothing (no attention core, no o-projection)
std::size_t attnLaunches(bool kv_only, std::string& err) {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    c->mtp = hcMtp(true);
    c->cfg.n_head = 2;
    c->cfg.n_head_kv = 1;
    c->cfg.head_dim = 32;
    fake::recordAllocs(true);
    fake::recordCopies(true);
    std::size_t launches = 0;
    try {
        c->hcEnsure();
        fake::recordLaunches(true);
        c->attn_kv_only = kv_only;
        c->draftAttn(c->mtp->attn, 2);
    } catch (const std::exception& e) {
        err = e.what();
    }
    launches = fake::recordedLaunches().size();
    fake::recordLaunches(false);
    fake::recordCopies(false);
    fake::recordAllocs(false);
    return launches;
}

void testHcMtpKvOnly() {
    std::string e_aon, e_aoff;
    const std::size_t a_on = attnLaunches(true, e_aon), a_off = attnLaunches(false, e_aoff);
    std::printf("  hc mtp kv only: attention with attn_kv_only %zu launches ('%s'), without %zu ('%s')\n", a_on, e_aon.c_str(), a_off, e_aoff.c_str());
    ISO_CHECK(e_aon.empty());
    ISO_CHECK(a_on > 0 && a_on < a_off);
    std::string e_full, e_kv, e_hfull, e_hkv;
    bool k_full = false, k_kv = false, k_hfull = false, k_hkv = false;
    const std::size_t full = mtpLaunches(0, false, e_full, k_full);
    const std::size_t kv = mtpLaunches(1, false, e_kv, k_kv);
    const std::size_t hfull = mtpLaunches(0, true, e_hfull, k_hfull);
    const std::size_t hkv = mtpLaunches(1, true, e_hkv, k_hkv);
    std::printf("  hc mtp kv only: no slot whole %zu ('%s') kv-only %zu ('%s'); with a slot whole %zu kv-only %zu\n", full, e_full.c_str(), kv,
                e_kv.c_str(), hfull, hkv);
    ISO_CHECK(e_kv.empty());  // the KV-only pass ends before the FFN (whose fake weights may stop the whole block)
    ISO_CHECK(kv > 0 && kv < full);
    ISO_CHECK(hkv == hfull && e_hkv == e_hfull);  // a draft step always runs the whole block
    ISO_CHECK(k_full && k_kv && k_hfull && k_hkv);
}

// v0252-qwen4-mtppf: a qwen4exp verify leaves its QSA indexer rows pending (runHc no longer syncs for them at the end of the
// forward); readCycle - which reads the cycle with its own sync - pools them. Red before V1-173: readCycle left them pending.
void testHcVerifyPoolInReadCycle() {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    fake::recordCopies(true);
    std::string err;
    c->qsab.kr_pend = true;  // as a verify forward leaves it (no rows: the probe has no QSA layers)
    c->qsab.kr_n = 0;
    try {
        std::array<std::uint32_t, 2> out{}, dr{};
        (void)c->readCycle(std::span<std::uint32_t>(out.data(), 1), std::span<std::uint32_t>(dr.data(), 0));
    } catch (const std::exception& e) {
        err = e.what();
    }
    const fake::Copies cp = fake::recordedCopies();
    fake::recordCopies(false);
    std::printf("  hc verify pool in readCycle: '%s' pending %d downloads %lld syncs %lld\n", err.c_str(), c->qsab.kr_pend ? 1 : 0, cp.downloads, cp.syncs);
    ISO_CHECK(err.empty());
    ISO_CHECK(!c->qsab.kr_pend);
}

// v0252-qwen4-mtppf: a verify that no readCycle followed (Context::verify, a batched verify) leaves its indexer rows
// pending; a decode graph replay must not read the indexer cache before they are pooled. Red before: decodeStepHc pooled
// them only on the capture path (qsaFlush), not before a replay.
void testHcReplayPoolsPending() {
    namespace fake = whirl::hip::isofake;
    auto c = hcProbe();
    fake::recordCopies(true);  // the pooling's download + sync
    std::string err;
    c->decode_graph = std::make_unique<whirl::hip::Graph>();  // as after a capture (the fake replay throws at launch)
    c->hcg.pos = 5;
    c->qsab.kr_pend = true;
    c->qsab.kr_n = 0;
    try {
        c->decodeStep();
    } catch (const std::exception& e) {
        err = e.what();
    }
    fake::recordCopies(false);
    std::printf("  hc replay pools pending rows: '%s' pending %d\n", err.c_str(), c->qsab.kr_pend ? 1 : 0);
    ISO_CHECK(err.find("Graph::launch") != std::string::npos);
    ISO_CHECK(!c->qsab.kr_pend);
}

}  // namespace

int main(int argc, char** argv) {
    return iso::run("forward.run", {{"forward_args", testForwardArgs}, {"step", testStep}, {"lend_scratch", testLendScratch}, {"hc_no_host_copy", testHcNoHostCopy},
                                         {"hc_decode_captured", testHcDecodeCaptured}, {"hc_mtp_hidden", testHcMtpHidden},
                                         {"hc_mtp_residual_kept", testHcMtpResidualKept}, {"hc_mtp_kv_only", testHcMtpKvOnly},
                                         {"hc_verify_pool_in_read_cycle", testHcVerifyPoolInReadCycle},
                                         {"hc_replay_pools_pending", testHcReplayPoolsPending}}, argc, argv);
}
