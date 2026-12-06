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

}  // namespace

int main(int argc, char** argv) {
    return iso::run("forward.run", {{"forward_args", testForwardArgs}, {"step", testStep}, {"lend_scratch", testLendScratch}, {"hc_no_host_copy", testHcNoHostCopy},
                                         {"hc_decode_captured", testHcDecodeCaptured}}, argc, argv);
}
