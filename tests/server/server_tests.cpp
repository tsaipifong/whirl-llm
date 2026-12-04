// Server tests: protocol / sampling unit tests and end-to-end HTTP tests of
// the engine against the host-memory mock model (no GPU).
// SPDX-License-Identifier: Apache-2.0
//
//   whirl-server-tests [--gguf TOKENIZER.gguf] [--only NAME[,NAME...]] [--verbose]
// The GGUF only provides the tokenizer (vocabulary + merges); default: the
// Qwen3.8-27B UD-Q4_K_M file of this machine, or WHIRL_TEST_GGUF.

#include "../test_env.h"
#define WHIRL_TEST_FAIL_STDERR 1  // this program printed its failures on stderr as "  FAIL ..."
#include "../test_check.h"
#include "http_client.h"
#include "mock_backend.h"
#include "platform/net.h"
#include "platform/net_fake.h"
#include "platform/proc.h"  // restoreCtrlC / addCtrlHandler (arch025-surv2 console_ctrl_arm)
#include "server/draft_caps.h"
#include "model/arch_registry.h"  // arch025-M5: findArch over a test table
#include "server/engine.h"
#include "server/engine_vision.h"  // ImageEmbeddings (arch025-N4b)
#include "server/engine_thread.h"
#include "server/http.h"
#include "server/log.h"
#include "server/prefix_store.h"
#include "server/server_args.h"  // arch025-C1a: parseServerArgs / resolveServerConfig / kHelpBody
#include "server/startup_steps.h"
#include "server/protocol.h"
#include "server/tier_bridge.h"
#include "whirl/chat_tokens.h"
#include "tier/kv_tier.h"
#include "tier/ram_size.h"
#include "whirl/vram_limit.h"
#include "whirl/gpu_select.h"
#include "whirl/startup_fit.h"
#include "whirl/mem_governor.h"
#include "whirl/pool_budget.h"
#include "whirl/common.h"
#include "whirl/gguf.h"
#include "whirl/json.h"
#include "whirl/tokenizer.h"
#include "whirl/vismap.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>  // v0252-e1p1: spec_acc_tests.inc reads the env table / docs / server_main sources
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <regex>  // v0252-e1p1b-fix: spec_acc_tests.inc reads the spec-acc stats line fields by their labels
#include <set>
#include <sstream>
#include <string>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>

// arch025-E1a: the pre-move sampling / acceptance code (verbatim copy, generated) and the fixed acceptance cases
namespace whirl::server {
#include "sampling_oldref.inc"
#include "sampling_cases.h"
}  // namespace whirl::server

using namespace whirl;
using namespace whirl::server;
using whirl::test::HttpResult;
using whirl::test::MockConfig;
using whirl::device::NullBackend;
namespace startup = whirl::server::startup;
using whirl::test::MockModel;

namespace {

using whirl::test::g_fail;
using whirl::test::g_pass;
// CHECK / CHECK_EQ / the counters: tests/test_check.h (arch025 N16)
bool g_verbose = false;



std::string g_gguf;
std::unique_ptr<gguf::File> g_file;
std::unique_ptr<Tokenizer> g_tok;

const Tokenizer& tok() { return *g_tok; }

std::string decode(std::span<const std::uint32_t> ids) {
    std::string s;
    for (std::uint32_t t : ids) s += tok().piece(static_cast<TokenId>(t), true);
    return s;
}

// ---------------------------------------------------------------------------
// test server (mock model + engine + HTTP on a free port)

struct ServerSetup {
    MockConfig mc;
    EngineOptions eo;
    bool tier = false;
    std::uint64_t tier_ram_mb = 256;
    std::optional<std::string> ssd_dir;
    std::uint32_t tier_min = 512;
    bool tier_shutdown = false;  // --kv-ssd-mode shutdown (default: always, delay 0)
    std::uint64_t fingerprint = 0x1234;
    // vision: attach a host mock encoder (image_url parts accepted)
    bool vision = false;
    bool allow_files = false;
    std::uint32_t vis_ck_min = 1024;
    HttpOptions http;
    // WDDM-LOG: injected video memory samples (Engine::setVramProbe), warn as on a discrete GPU
    std::function<whirl::wddmwatch::Sample()> vram_probe;
    std::optional<whirl::wddmwatch::Sample> vram_base;  // the sizing-time baseline (nullopt: the first sample)
    whirl::wddmwatch::Config vram_cfg;
    bool vram_startup_warned = false;
    std::function<std::optional<whirl::wddmwatch::Others>()> vram_others;
    // v0.2.2.1 startup fit: the "startup" JSON for /props and /health, and the context note
    std::string startup_json, ctx_note;
    // v0.2.2.2 memory governor (per_tok is filled in from the mock's pool arrays)
    std::optional<whirl::memgov::Config> gov;
    std::function<std::uint64_t(std::uint64_t)> gov_margin;
};

// vision: host mock encoder (real stb decode + preprocessing size rule, deterministic
// fake embeddings), counts encodes
class MockVision final : public ServerVision {
public:
    vision::Prepared prepare(std::span<const std::uint8_t> bytes) const override {
        const vision::Rgb src = vision::decodeImage(bytes);
        const auto ts = vision::targetSize(src.w, src.h, vision::SizeOpt{32, 8 * 1024, 4096 * 1024});
        vision::Prepared p;
        p.nx = ts[0] / 32;
        p.ny = ts[1] / 32;
        const std::span<const std::uint8_t> parts[1] = {src.px};
        p.hash = vision::sha256(parts);
        p.rgb = vision::resizePadCeil(src, ts[0], ts[1]);
        return p;
    }
    std::uint32_t projDim() const override { return 8; }
    vision::EncodeStats encode(const vision::Prepared& p, std::span<const vision::Region>, float* out, std::size_t n) override {
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p.hash[i % 32]) + static_cast<float>(i);
        encodes.fetch_add(1);
        loaded_ = true;
        vision::EncodeStats st;
        st.n_patches = p.nTokens() * 4;
        return st;
    }
    bool loaded() const override { return loaded_; }
    bool idleTick() override { return false; }
    std::uint32_t idleS() const override { return 60; }
    std::atomic<int> encodes{0};

private:
    bool loaded_ = false;
};

class TestServer {
public:
    explicit TestServer(const ServerSetup& su) : su_(su) {
        model_ = std::make_unique<MockModel>(ops_, tok(), su.mc);
        EngineOptions eo = su.eo;
        eo.parallel = su.mc.parallel;
        eo.ctx = su.mc.slot_ctx;
        if (eo.model_name.empty()) eo.model_name = "mock";
        eo.use_mtp = su.mc.mtp && eo.use_mtp;
        eo.use_dflash = su.mc.dflash && eo.use_dflash;
        engine_ = std::make_unique<Engine>(*model_, ops_, tok(), eo);
        engine_->allocState();
        engine_->initPool();
        if (su.vision) {
            vis_ = std::make_unique<MockVision>();
            VisionConfig vc;
            vc.vis = vis_.get();
            vc.allow_files = su.allow_files;
            vc.ck_min = su.vis_ck_min;
            const TokenId pad = tok().find("<|image_pad|>"), ve = tok().find("<|vision_end|>");
            vc.image_pad_id = static_cast<std::uint32_t>(pad);
            vc.vision_end_id = static_cast<std::uint32_t>(ve);
            engine_->attachVision(vc);
        }
        if (su.tier) {
            tier_ = tier::Tier::create(ops_, su.tier_ram_mb << 20, 42, 0);
            tier::Config tc;
            tc.ram_bytes = su.tier_ram_mb << 20;
            tc.ssd_dir = su.ssd_dir;
            tc.ssd_cap = 4ull << 30;
            tc.min_tokens = su.tier_min;
            tc.ssd_delay_ms = 0;
            tc.ssd_shutdown_only = su.tier_shutdown;
            tier::Layout lay;
            const auto& cfg = model_->cfg();
            std::uint64_t n_gdn = 0;
            for (auto p : model_->ssmState())
                if (p) ++n_gdn;
            lay.ck_bytes = n_gdn * (model_->convBytes() + model_->ssmBytes()) + static_cast<std::uint64_t>(cfg.n_embd) * 4 +
                           static_cast<std::uint64_t>(cfg.n_vocab) * 4;
            std::uint64_t per_tok = 0;
            for (const KvArr& a : model_->kvArrays()) per_tok += a.row;
            lay.page_bytes = per_tok * qwen35::kv_page;
            lay.page_tokens = qwen35::kv_page;
            lay.tok_cap = su.mc.slot_ctx;
            engine_->attachTier(tier_.get());
            tier_->start(tc, lay, su.fingerprint);
        }
        if (!su.startup_json.empty() || !su.ctx_note.empty()) engine_->setStartup(su.startup_json, su.ctx_note);
        if (su.vram_probe) engine_->setVramProbe(su.vram_probe, true, su.vram_base, su.vram_cfg, su.vram_startup_warned, su.vram_others);
        if (su.gov) {
            whirl::memgov::Config gc = *su.gov;
            gc.per_tok = 0;
            for (const KvArr& a : model_->kvArrays()) gc.per_tok += a.row;
            engine_->setGovernor(gc, su.gov_margin, su.tier ? su.tier_ram_mb : 0);
        }
        http_ = std::make_unique<HttpServer>(*engine_, su.http);
        http_->start("127.0.0.1", 0);
        loop_ = std::thread([this] { engine_->runLoop(); });
    }
    ~TestServer() { shutdown(); }
    // the engine loop stops (as after Ctrl+C) while the HTTP front end still accepts
    void stopEngine() {
        engine_->stop();
        if (loop_.joinable()) loop_.join();
    }
    void shutdown() {
        if (!engine_) return;
        engine_->stop();
        if (loop_.joinable()) loop_.join();
        http_->stop();
        http_.reset();
        // bug-server-exit-av: the product's order (server_main declares the tiers before the engine and stops the
        // tier IO thread first, TierIoStop): the IO thread stops (FR-CACHE P3-5: its wake callback calls into the
        // engine), then the engine goes (its spill fences are recorded on the tier stream), then the tier
        if (tier_) tier_->stopIo();
        engine_.reset();
        tier_.reset();
        model_.reset();
        // bug-tbrig-order: the order above left no event use on a destroyed stream (any TestServer test fails here
        // otherwise; srv_exit_event_stream reads the count after shutdown())
        CHECK_EQ(ops_.deadStreamEventUses(), 0u);
    }
    // arch024 S3: shutdown() with a callback before each step ("tier": the tier is destroyed next, "engine", "model",
    // "end"), so a test can watch what the destructors do
    void shutdownSteps(const std::function<void(const char*)>& at) {
        engine_->stop();
        if (loop_.joinable()) loop_.join();
        http_->stop();
        http_.reset();
        if (tier_) tier_->stopIo();  // shutdown()'s order (bug-server-exit-av)
        at("engine");
        engine_.reset();
        at("tier");
        tier_.reset();
        at("model");
        model_.reset();
        CHECK_EQ(ops_.deadStreamEventUses(), 0u);  // bug-tbrig-order, as in shutdown()
        at("end");
    }
    HttpResult post(const std::string& path, const std::string& body) {
        return test::httpRequest("127.0.0.1", http_->port(), "POST", path, body);
    }
    HttpResult get(const std::string& path) { return test::httpRequest("127.0.0.1", http_->port(), "GET", path); }
    MockModel& model() { return *model_; }
    MockVision* vision() { return vis_.get(); }
    Engine& engine() { return *engine_; }
    tier::Tier* tierp() { return tier_.get(); }
    // REVIEW-ARCH3 P2-1: the tier (entries, statistics) belongs to the engine thread, and the engine spills a slot
    // only after it sent the response. Read tier state through these: they run on the engine thread at the start of
    // its next loop iteration, i.e. after the last answered request's spill. Only while the engine loop runs.
    template <class F>
    void onEngine(F&& f) {
        engine_->runOnLoop(std::function<void()>(std::forward<F>(f)));
    }
    tier::Stats tierStats() {
        tier::Stats st;
        onEngine([&] { st = tier_->stats; });
        return st;
    }
    std::size_t ssdEntries() {
        std::size_t n = 0;
        onEngine([&] { n = tier_->ssdEntries(); });
        return n;
    }
    NullBackend& ops() { return ops_; }
    std::uint16_t port() const { return http_->port(); }

private:
    ServerSetup su_;
    NullBackend ops_;
    std::unique_ptr<MockVision> vis_;
    std::unique_ptr<MockModel> model_;
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<tier::Tier> tier_;
    std::unique_ptr<HttpServer> http_;
    std::thread loop_;
};

// Log capture (counts lines matching substrings).
struct LogCapture {
    std::mutex mu;
    std::vector<std::string> lines;
    static void hook(void* ctx, std::string_view l) {
        auto* c = static_cast<LogCapture*>(ctx);
        std::lock_guard<std::mutex> lk(c->mu);
        c->lines.emplace_back(l);
    }
    std::size_t count(std::string_view needle) {
        std::lock_guard<std::mutex> lk(mu);
        std::size_t n = 0;
        for (const auto& l : lines)
            if (l.find(needle) != std::string::npos) ++n;
        return n;
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        lines.clear();
    }
};
LogCapture g_log;

std::string idsJson(std::span<const std::uint32_t> ids) {
    std::string s = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(ids[i]);
    }
    return s + "]";
}

// deterministic token-id prompt
std::vector<std::uint32_t> makePrompt(std::uint32_t n, std::uint64_t seed, const std::vector<std::uint32_t>& prefix = {}) {
    std::vector<std::uint32_t> p = prefix;
    std::uint64_t z = seed * 0x9E3779B97F4A7C15ull + 1;
    while (p.size() < n) {
        z ^= z >> 33;
        z *= 0xff51afd7ed558ccdull;
        z ^= z >> 33;
        p.push_back(static_cast<std::uint32_t>(1000 + z % 20000));
    }
    return p;
}

std::string completionBody(std::span<const std::uint32_t> prompt, std::uint32_t max_tokens, bool stream = false,
                           const std::string& extra = "") {
    return std::format("{{\"prompt\":{},\"max_tokens\":{},\"temperature\":0,\"ignore_eos\":true,\"stream\":{}{}}}",
                       idsJson(prompt), max_tokens, stream ? "true" : "false", extra);
}

json::Value parseBody(const HttpResult& r) {
    try {
        return json::parse(r.body);
    } catch (const std::exception&) {
        return json::Value();
    }
}

std::string completionText(const HttpResult& r) {
    const json::Value v = parseBody(r);
    const json::Value* ch = v.get("choices");
    if (!ch || !ch->isArray() || ch->asArray().empty()) return "<no choices>";
    const json::Value* t = ch->asArray()[0].get("text");
    return t && t->isString() ? t->asString() : "<no text>";
}

std::uint64_t cachedTokens(const HttpResult& r) {
    const json::Value v = parseBody(r);
    const json::Value* u = v.get("usage");
    if (!u) return 0;
    const json::Value* d = u->get("prompt_tokens_details");
    if (!d) return 0;
    const json::Value* c = d->get("cached_tokens");
    return c ? static_cast<std::uint64_t>(c->asInt()) : 0;
}

// stream: concatenation of the text deltas
std::string streamText(const HttpResult& r, bool chat, std::string* finish = nullptr) {
    std::string out;
    for (const std::string& ev : test::sseEvents(r.body)) {
        if (ev == "[DONE]") continue;
        json::Value v;
        try {
            v = json::parse(ev);
        } catch (const std::exception&) {
            continue;
        }
        const json::Value* ch = v.get("choices");
        if (!ch || !ch->isArray() || ch->asArray().empty()) continue;
        const json::Value& c0 = ch->asArray()[0];
        if (finish) {
            const json::Value* fr = c0.get("finish_reason");
            if (fr && fr->isString()) *finish = fr->asString();
        }
        if (chat) {
            const json::Value* d = c0.get("delta");
            if (d) {
                const json::Value* c = d->get("content");
                if (c && c->isString()) out += c->asString();
            }
        } else {
            const json::Value* t = c0.get("text");
            if (t && t->isString()) out += t->asString();
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// unit tests

// CONC-8S: MTP draft caps under load with DeltaNet snapshot sets (gfx1151, no replay): with relaxacc
// the replay path's {8, 7, 4, 3} (literal drafts keep the old 8-set budget); exact acceptance: 8 / k
void testDraftCaps() {
    const std::array<std::uint32_t, qwen35::gdn_max_seg + 1> def = {0, 8, 7, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0};
    const SnapDraftCaps a = snapshotDraftCaps(def, 8, 4, false, std::nullopt, true);
    CHECK_EQ(a.caps[1], 8u);
    CHECK_EQ(a.caps[2], 7u);
    CHECK_EQ(a.caps[3], 4u);
    CHECK_EQ(a.caps[4], 3u);  // was 8 / 4 = 2: concurrent fast output != solo
    CHECK_EQ(a.caps[5], 2u);
    CHECK_EQ(a.sets, 14u);    // 2 slots x 7 drafts
    CHECK_EQ(a.lit_sets, 8u);  // what the old caps allocated (n-gram budget unchanged)
    for (std::uint32_t k = 1; k <= 4; ++k) CHECK(k * a.caps[k] <= qwen35::gdn_max_snap);
    // fixed 3 drafts: 3 per cycle at every load (old: 2 with 3-4 slots)
    const SnapDraftCaps b = snapshotDraftCaps(def, 3, 4, false, std::nullopt, true);
    CHECK_EQ(std::min(b.caps[4], 3u), 3u);
    CHECK_EQ(std::min(b.caps[3], 3u), 3u);
    CHECK_EQ(b.sets, 12u);
    CHECK_EQ(b.lit_sets, 8u);
    // one slot: nothing changes
    const SnapDraftCaps c = snapshotDraftCaps(def, 8, 1, false, std::nullopt, true);
    CHECK_EQ(c.sets, 8u);
    CHECK_EQ(c.lit_sets, 8u);
    // WHIRL_MTP_BATCH_DRAFTS: used as given, literal drafts may use all sets; WHIRL_SNAP_SETS raises both
    const SnapDraftCaps d = snapshotDraftCaps(def, 8, 4, true, std::nullopt, true);
    CHECK_EQ(d.caps[4], 3u);
    CHECK_EQ(d.lit_sets, 0u);
    const SnapDraftCaps e = snapshotDraftCaps(def, 8, 1, false, 12u, true);
    CHECK_EQ(e.sets, 12u);
    CHECK_EQ(e.lit_sets, 12u);
    // exact acceptance (precise / balance, fast with WHIRL_RELAX=0): the old 8 / k caps, all sets
    const SnapDraftCaps f = snapshotDraftCaps(def, 8, 4, false, std::nullopt, false);
    CHECK_EQ(f.caps[2], 4u);
    CHECK_EQ(f.caps[3], 2u);
    CHECK_EQ(f.caps[4], 2u);
    CHECK_EQ(f.sets, 8u);
    CHECK_EQ(f.lit_sets, 0u);
}

void testProtocol() {
    CHECK_EQ(partialHold("abc<to", "<tool_call>"), std::size_t(3));
    CHECK_EQ(partialHold("abc", "<tool_call>"), std::size_t(0));
    CHECK_EQ(partialHold("x</think", "</think>"), std::size_t(7));
    CHECK_EQ(validUtf8Prefix("ab\xE4\xB8"), std::size_t(2));
    CHECK_EQ(validUtf8Prefix("ab\xE4\xB8\xAD"), std::size_t(5));
    CHECK_EQ(validUtf8Prefix("a\x80" "b"), std::size_t(3));
    CHECK_EQ(sanitizeUtf8("a\xFF" "b"), std::string("a\xEF\xBF\xBD" "b"));
    CHECK_EQ(sanitizeUtf8("ok"), std::string("ok"));
    {
        std::string s;
        appendJsonStr(s, "a\"b\n\x01");
        CHECK_EQ(s, std::string("\"a\\\"b\\n\\u0001\""));
    }
    {
        std::string s;
        appendFloat(s, 12.5);
        appendFloat(s, std::nan(""));
        CHECK_EQ(s, std::string("12.5null"));
    }
    // Out.view: think-open chat
    {
        Out o;
        o.chat = true;
        o.think_open = true;
        o.text = "reasoning here</think>\n\nanswer";
        o.valid = o.text.size();
        auto v = o.view(false);
        CHECK_EQ(std::string(v.reason), std::string("reasoning here"));
        CHECK_EQ(std::string(v.content), std::string("answer"));
        o.text = "partial reason</thi";
        o.valid = o.text.size();
        v = o.view(false);
        CHECK_EQ(std::string(v.reason), std::string("partial reason"));
        CHECK(v.content.empty());
    }
    {
        Out o;
        o.chat = true;
        o.text = "  <thi";
        o.valid = o.text.size();
        auto v = o.view(false);
        CHECK(v.content.empty() && v.reason.empty());
        o.text = "  <think>r</think>c";
        o.valid = o.text.size();
        v = o.view(true);
        CHECK_EQ(std::string(v.reason), std::string("r"));
        CHECK_EQ(std::string(v.content), std::string("c"));
    }
    {
        Out o;
        o.chat = false;
        o.stops = {"STOP"};
        o.text = "hello ST";
        o.valid = o.text.size();
        auto v = o.view(false);
        CHECK_EQ(std::string(v.content), std::string("hello "));
        CHECK(!v.stopped);
        o.text = "hello STOP more";
        o.valid = o.text.size();
        v = o.view(false);
        CHECK_EQ(std::string(v.content), std::string("hello "));
        CHECK(v.stopped);
    }
    {
        Out o;
        o.chat = true;
        o.tools_on = true;
        o.text = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>";
        o.valid = o.text.size();
        auto v = o.view(true);
        CHECK_EQ(std::string(v.content), std::string("Let me check."));
        CHECK(v.tool.has_value());
        json::Array tools;
        tools.push_back(json::parse(
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}})"));
        auto calls = parseToolCalls(*v.tool, tools);
        CHECK(calls.has_value() && calls->size() == 1);
        if (calls && !calls->empty()) {
            CHECK_EQ((*calls)[0].name, std::string("get_weather"));
            CHECK_EQ((*calls)[0].args, std::string("{\"city\":\"Taipei\"}"));
        }
        auto c2 = parseToolCalls("<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>", tools);
        CHECK(c2 && (*c2)[0].args == "{\"city\":\"123\",\"days\":3}");
        auto c3 = parseToolCalls("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": [1, 2]}}</tool_call>", tools);
        CHECK(c3 && (*c3)[0].name == "f" && (*c3)[0].args == "{\"a\":[1,2]}");
        CHECK(!parseToolCalls("<tool_call>garbage</tool_call>", tools).has_value());
        CHECK(!parseToolCalls("<tool_call><function=></function></tool_call>", tools).has_value());
    }
    // parseParams
    {
        const json::Value v = json::parse(R"({"temperature":0,"top_k":5,"stop":["a",""],"max_tokens":7,"seed":-1,"stream":true,"stream_options":{"include_usage":true}})");
        const Params p = parseParams(v.asObject(), true, true);
        CHECK(p.temperature == 0.0f && p.top_k == 5 && p.stop.size() == 1 && p.max_tokens == 7u && p.stream && p.include_usage);
        CHECK(p.seed_given && p.seed == ~std::uint64_t(0));
        const Params q = parseParams(json::parse("{}").asObject(), false, true);
        CHECK(q.temperature == 0.7f && q.top_p == 0.8f);
        bool threw = false;
        try {
            parseParams(json::parse(R"({"top_p":0})").asObject(), true, true);
        } catch (const RequestError& e) {
            threw = std::string(e.what()) == "top_p must be in (0, 1]";
        }
        CHECK(threw);
        threw = false;
        try {
            parseParams(json::parse(R"({"n":2})").asObject(), true, true);
        } catch (const RequestError&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        Timings t;
        t.cache_n = 1;
        t.prompt_n = 2;
        t.prompt_ms = 4;
        t.predicted_n = 3;
        t.predicted_ms = 6;
        std::string s;
        t.write(s);
        CHECK_EQ(s, std::string("{\"cache_n\":1,\"prompt_n\":2,\"prompt_ms\":4,\"prompt_per_token_ms\":2,\"prompt_per_second\":500,"
                                "\"predicted_n\":3,\"predicted_ms\":6,\"predicted_per_token_ms\":2,\"predicted_per_second\":500,"
                                "\"draft_n\":0,\"draft_n_accepted\":0}"));
        const std::string e = errorResponse(404, "not found");
        CHECK(e.find("HTTP/1.1 404 Not Found\r\n") == 0);
        CHECK(e.find("{\"error\":{\"message\":\"not found\",\"type\":\"not_found_error\",\"code\":404}}") != std::string::npos);
    }
}

#include "../sampling/sampling_unit.inc"  // sampler, acceptor_* (arch025-X3: shared with whirl-sampling-tests)

void testChatTokens() {
    chat::ChatTokens ct(tok());
    CHECK(ct.im_start != chat::ChatTokens::none && ct.im_end != chat::ChatTokens::none && ct.think != chat::ChatTokens::none &&
          ct.nl != chat::ChatTokens::none && ct.system != chat::ChatTokens::none);
    auto enc = [](const std::string& s) {
        const auto ids = tok().encode(s, true);
        return std::vector<std::uint32_t>(ids.begin(), ids.end());
    };
    const auto p1 = enc("<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    CHECK_EQ(ct.thinkOpenSplit(p1), p1.size() - 1);
    const std::size_t b = ct.sysBoundary(p1);
    CHECK(b > 0 && b < p1.size() && p1[b - 2] == ct.im_end && p1[b - 1] == ct.nl && p1[b] == ct.im_start);
    // a system text that mentions <|im_end|> does not end the system message there
    const auto p1b = enc("<|im_start|>system\nA turn ends with <|im_end|> (not here).<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n");
    const std::size_t b1 = ct.sysBoundary(p1b);
    CHECK(b1 > 0 && p1b[b1] == ct.im_start && p1b[b1 + 1] != ct.system);
    const auto p2 = enc("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    CHECK_EQ(ct.thinkOpenSplit(p2), std::size_t(0));
    CHECK_EQ(ct.sysBoundary(p2), std::size_t(0));
    // the next turn re-renders "<think>\n\n</think>": "\n\n" is one token
    const auto p3 = enc("<think>\n\n</think>");
    CHECK(p3.size() == 3 && p3[0] == ct.think);
    const auto norm = chat::ChatTokens::crlfToLf(tok());
    const auto crlf = enc("\r\n");
    const auto lf = enc("\n");
    CHECK(crlf.size() == 1 && lf.size() == 1 && norm[crlf[0]] == lf[0]);
}

// arch025-N15c pin: whirl.exe's former token facts (src/cli/cli.h Tok at 44895be, copied verbatim below) == the
// shared chat::ChatTokens the CLI uses now, on the test GGUF's vocabulary. The CR LF map: the CLI built it over
// every token with piece(i, true) and returned an empty table when nothing maps (Ngram::nt reads an empty table
// as identity); the shared one keeps normal tokens only. Equal as maps = the n-gram drafts cannot change.
namespace cli_tok_44895be {
struct Facts {
    std::uint32_t im_end = 0xffffffffu, eot = 0xffffffffu, think_open = 0xffffffffu, newline = 0xffffffffu;
    std::uint32_t im_start = 0xffffffffu, system = 0xffffffffu, vision_end = 0xffffffffu;
};
Facts facts(const Tokenizer& t) {
    Facts r;
    auto id = [&](const char* s) {
        const TokenId i = t.find(s);
        return i < 0 ? 0xffffffffu : static_cast<std::uint32_t>(i);
    };
    r.im_end = id("<|im_end|>");
    r.eot = id("<|endoftext|>");
    r.think_open = id("<think>");
    const std::vector<TokenId> nl = t.encode("\n");
    if (nl.size() == 1) r.newline = static_cast<std::uint32_t>(nl[0]);
    r.im_start = id("<|im_start|>");
    const std::vector<TokenId> sy = t.encode("system", false);
    if (sy.size() == 1) r.system = static_cast<std::uint32_t>(sy[0]);
    r.vision_end = id("<|vision_end|>");
    return r;
}
std::size_t thinkOpenSplit(const Facts& f, std::span<const std::uint32_t> ids) {
    const std::size_t n = ids.size();
    if (n >= 2 && ids[n - 2] == f.think_open && ids[n - 1] == f.newline) return n - 1;
    return 0;
}
std::vector<std::uint32_t> crlfToLf(const Tokenizer& t) {
    const std::size_t n = t.size();
    std::unordered_map<std::string, std::uint32_t> by_piece;
    std::vector<std::string> pieces(n);
    for (std::size_t i = 0; i < n; ++i) {
        pieces[i] = t.piece(static_cast<TokenId>(i), true);
        by_piece.emplace(pieces[i], static_cast<std::uint32_t>(i));
    }
    std::vector<std::uint32_t> norm(n);
    bool any = false;
    for (std::size_t i = 0; i < n; ++i) {
        norm[i] = static_cast<std::uint32_t>(i);
        const std::string& p = pieces[i];
        if (p.find("\r\n") == std::string::npos) continue;
        std::string q;
        for (std::size_t j = 0; j < p.size(); ++j) {
            if (p[j] == '\r' && j + 1 < p.size() && p[j + 1] == '\n') continue;
            q.push_back(p[j]);
        }
        auto it = by_piece.find(q);
        if (it != by_piece.end()) {
            norm[i] = it->second;
            any = true;
        }
    }
    if (!any) norm.clear();
    return norm;
}
}  // namespace cli_tok_44895be

void testChatTokensCli() {
    const Tokenizer& t = tok();
    const cli_tok_44895be::Facts o = cli_tok_44895be::facts(t);
    const chat::ChatTokens ct(t);
    CHECK_EQ(ct.im_end, o.im_end);
    CHECK_EQ(ct.endoftext, o.eot);
    CHECK_EQ(ct.think, o.think_open);
    CHECK_EQ(ct.nl, o.newline);
    CHECK_EQ(ct.im_start, o.im_start);
    CHECK_EQ(ct.system, o.system);
    CHECK_EQ(ct.vision_end, o.vision_end);
    const std::vector<std::uint32_t> a = cli_tok_44895be::crlfToLf(t), b = chat::ChatTokens::crlfToLf(t);
    auto nt = [](const std::vector<std::uint32_t>& m, std::uint32_t i) { return i < m.size() ? m[i] : i; };
    std::size_t diff = 0, mapped = 0;
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(t.size()); ++i) {
        diff += nt(a, i) != nt(b, i);
        mapped += nt(b, i) != i;
    }
    CHECK_EQ(diff, std::size_t(0));
    CHECK(mapped > 0);  // the product vocabularies map 53 CR LF tokens (crlf_tables.py)
    auto enc = [&](const std::string& s) {
        const auto ids = t.encode(s, true);
        return std::vector<std::uint32_t>(ids.begin(), ids.end());
    };
    for (const char* s : {"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n",
                          "<think>", "\n", "", "<think>\n\n</think>\n\n"}) {
        const auto ids = enc(s);
        CHECK_EQ(ct.thinkOpenSplit(ids), cli_tok_44895be::thinkOpenSplit(o, ids));
    }
}

// ---------------------------------------------------------------------------
// end-to-end tests (mock model)

ServerSetup baseSetup(bool mtp = true) {
    ServerSetup su;
    su.mc.parallel = 4;
    su.mc.slot_ctx = 16384;
    su.mc.pool_tokens = 65536;
    su.mc.mtp = mtp;
    su.eo.use_mtp = mtp;
    su.eo.n_draft = 4;
    su.eo.mtp_auto = true;
    su.eo.batch_drafts = {0, 8, 7, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0};
    su.eo.n_ck = 2;
    su.eo.n_spe = 2;
    su.eo.sys_min = 2048;
    su.eo.gather_ms = 0;
    su.eo.seed = 1;
    return su;
}

// Read-only compatibility endpoints (GET /props, /version) and the quiet 404 of
// other server types' probe paths.
void testCompatEndpoints() {
    ServerSetup su = baseSetup();
    su.eo.model_name = "mock-alias";
    su.eo.model_file = "models/sub\\mock-Q4_K_M.gguf";  // directories must never reach the response
    TestServer srv(su);
    for (const char* p : {"/props", "/v1/props"}) {
        const auto r = srv.get(p);
        CHECK_EQ(r.status, 200);
        const json::Value v = parseBody(r);
        CHECK(v.isObject());
        if (!v.isObject()) continue;
        const json::Value* dg = v.get("default_generation_settings");
        CHECK(dg && dg->isObject());
        if (dg && dg->isObject()) {
            const json::Value* n_ctx = dg->get("n_ctx");
            CHECK(n_ctx && n_ctx->asInt() == static_cast<std::int64_t>(su.mc.slot_ctx));
            const json::Value* m = dg->get("model");
            CHECK(m && m->isString() && m->asString() == "mock-alias");
        }
        const json::Value* ts = v.get("total_slots");
        CHECK(ts && ts->asInt() == static_cast<std::int64_t>(su.mc.parallel));
        const json::Value* mp = v.get("model_path");
        CHECK(mp && mp->isString() && mp->asString() == "mock-Q4_K_M.gguf");
        const json::Value* al = v.get("model_alias");
        CHECK(al && al->isString() && al->asString() == "mock-alias");
        const json::Value* mod = v.get("modalities");
        CHECK(mod && mod->isObject() && mod->get("vision") && mod->get("vision")->isBool());
        const json::Value* bi = v.get("build_info");
        CHECK(bi && bi->isString() && bi->asString().starts_with("whirl "));
        CHECK(r.body.find("models/") == std::string::npos && r.body.find('\\') == std::string::npos);
    }
    CHECK_EQ(srv.post("/props", "{}").status, 405);
    const auto ver = srv.get("/version");
    CHECK_EQ(ver.status, 200);
    const json::Value vv = parseBody(ver);
    const json::Value* vs = vv.isObject() ? vv.get("version") : nullptr;
    const json::Value* vn = vv.isObject() ? vv.get("name") : nullptr;
    CHECK(vs && vs->isString() && !vs->asString().empty());
    CHECK(vn && vn->isString() && vn->asString() == "whirl");
    if (vs && vs->isString()) {
        const json::Value pv = parseBody(srv.get("/props"));
        const json::Value* bi = pv.isObject() ? pv.get("build_info") : nullptr;
        CHECK(bi && bi->isString() && bi->asString() == "whirl " + vs->asString());
    }
    // probes for LM Studio / Ollama: 404 without a warning line
    g_log.clear();
    for (int i = 0; i < 3; ++i) {
        CHECK_EQ(srv.get("/api/v1/models").status, 404);
        CHECK_EQ(srv.get("/api/tags").status, 404);
    }
    CHECK_EQ(g_log.count(" W GET /api/"), 0u);
    CHECK(g_log.count("GET /api/tags -> 404") <= 1);
    // an unknown path still warns
    CHECK_EQ(srv.get("/nope-compat").status, 404);
    CHECK_EQ(g_log.count(" W GET /nope-compat -> 404"), 1u);
    // reasoning effort: an unknown value is a warning, not a 400; aliases and the
    // "reasoning" object are accepted and logged as the canonical effort
    g_log.clear();
    const std::string q = R"({"messages":[{"role":"user","content":"q"}],"max_tokens":4,"temperature":0,)";
    CHECK_EQ(srv.post("/v1/chat/completions", q + R"("reasoning_effort":"turbo"})").status, 200);
    CHECK_EQ(g_log.count("unknown reasoning_effort \"turbo\" ignored"), 1u);
    CHECK_EQ(srv.post("/v1/chat/completions", q + R"("reasoning":{"effort":"ultra"}})").status, 200);
    CHECK_EQ(g_log.count("thinking on, reasoning_effort xhigh"), 1u);
    CHECK_EQ(srv.post("/v1/chat/completions", q + R"("reasoning":{"enabled":false}})").status, 200);
    CHECK_EQ(g_log.count("thinking off"), 1u);
}

// WDDM-LOG (issues #5 / #6): injected WDDM samples -> request-end vram line, spill warning, recovery
// line, /health "vram" object; model output is not affected (same text with and without a probe)
void testVramWatch() {
    auto waitFor = [](const std::function<bool()>& f, int ms) {
        for (int i = 0; i < ms / 10; ++i) {
            if (f()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return f();
    };
    std::mutex mu;
    whirl::wddmwatch::Sample cur;
    constexpr std::uint64_t MiB = 1ull << 20;
    cur.ok = true;
    cur.local_usage = 29000 * MiB;
    cur.local_budget = 31232 * MiB;
    cur.nonlocal_usage = 400 * MiB;
    auto set = [&](std::uint64_t used, std::uint64_t budget, std::uint64_t shared) {
        std::lock_guard<std::mutex> lk(mu);
        cur.local_usage = used * MiB;
        cur.local_budget = budget * MiB;
        cur.nonlocal_usage = shared * MiB;
    };
    const std::string q = R"({"messages":[{"role":"user","content":"q"}],"max_tokens":8,"temperature":0})";
    std::string plain_text;
    {
        TestServer plain(baseSetup());
        const auto r = plain.post("/v1/chat/completions", q);
        CHECK_EQ(r.status, 200);
        plain_text = r.body.substr(r.body.find("\"choices\""), r.body.find("\"usage\"") - r.body.find("\"choices\""));
        CHECK(plain.get("/health").body.find("\"vram\"") == std::string::npos);  // no probe: no object
    }
    g_log.clear();
    ServerSetup su = baseSetup();
    su.vram_probe = [&] {
        std::lock_guard<std::mutex> lk(mu);
        return cur;
    };
    TestServer srv(su);
    CHECK_EQ(g_log.count("vram watch: vram local 28.32 / budget 30.50 GiB, shared 400 MiB (+0 MiB since start)"), 1u);
    CHECK(srv.get("/health").body.find("\"vram\":{\"local_mib\":29000,\"budget_mib\":31232,\"shared_mib\":400,\"spill\":false}") !=
          std::string::npos);
    auto r1 = srv.post("/v1/chat/completions", q);
    CHECK_EQ(r1.status, 200);
    CHECK(r1.body.substr(r1.body.find("\"choices\""), r1.body.find("\"usage\"") - r1.body.find("\"choices\"")) == plain_text);
    // the request-end lines are logged after the response is sent
    CHECK(waitFor([&] { return g_log.count("| vram local 28.32 / budget 30.50 GiB, shared 400 MiB (+0 MiB since start)") >= 1; }, 5000));
    CHECK_EQ(g_log.count(" W GPU memory spill"), 0u);
    // another program takes VRAM: the budget drops under WHIRL's usage, Windows moves 600 MiB out
    set(29000, 28672, 1000);
    CHECK_EQ(srv.post("/v1/chat/completions", q).status, 200);
    CHECK(waitFor([&] {
        return g_log.count(" W GPU memory spill: WHIRL's GPU memory is 0.32 GiB over the Windows video memory (WDDM) budget, and "
                           "Windows has likely moved part of WHIRL's GPU buffers to system RAM (shared GPU memory +600 MiB since startup).") == 1;
    }, 5000));
    CHECK(waitFor([&] {
        return srv.get("/health").body.find("\"vram\":{\"local_mib\":29000,\"budget_mib\":28672,\"shared_mib\":1000,\"spill\":true}") !=
               std::string::npos;
    }, 5000));
    const std::size_t n_vram = g_log.count("| vram local 28.32 / budget 28.00 GiB");
    CHECK_EQ(srv.post("/v1/chat/completions", q).status, 200);  // still over, within the minute: no repeat
    CHECK(waitFor([&] { return g_log.count("| vram local 28.32 / budget 28.00 GiB") > n_vram; }, 5000));
    CHECK_EQ(g_log.count("GPU memory spill continues"), 0u);
    // the other program exits
    set(29000, 31232, 450);
    CHECK_EQ(srv.post("/v1/chat/completions", q).status, 200);
    CHECK(waitFor([&] { return g_log.count(" I GPU memory spill is over (it lasted ") == 1; }, 5000));
    CHECK(waitFor([&] { return srv.get("/health").body.find("\"spill\":false") != std::string::npos; }, 5000));

    // review P3-7: while idle the probe is still sampled (here every 0.2 s; the server: once a minute), so /health and
    // the spill lines follow without a request; P3-3: the pool size and other programs' VRAM are in the warning
    {
        g_log.clear();
        set(29000, 31232, 400);
        ServerSetup si = baseSetup();
        si.vram_probe = su.vram_probe;
        si.vram_cfg.idle_sample_s = 0.2;
        si.vram_cfg.pool_tokens = 334080;
        si.vram_others = [] { return std::optional<whirl::wddmwatch::Others>(whirl::wddmwatch::Others{3328 * MiB, 205 * MiB}); };
        TestServer idle(si);
        CHECK(idle.get("/health").body.find("\"spill\":false") != std::string::npos);
        set(29000, 28672, 1000);  // no request
        CHECK(waitFor([&] { return idle.get("/health").body.find("\"budget_mib\":28672,\"shared_mib\":1000,\"spill\":true") != std::string::npos; },
                      5000));
        CHECK(waitFor([&] { return g_log.count(" W GPU memory spill: ") == 1; }, 5000));
        CHECK_EQ(g_log.count("(the KV pool is now 334080 tokens)"), 1u);
        CHECK_EQ(g_log.count("Other programs use 3.25 GiB of VRAM on this GPU now (0.20 GiB when the server started)."), 1u);
        set(29000, 31232, 400);
        CHECK(waitFor([&] { return g_log.count(" I GPU memory spill is over (it lasted ") == 1; }, 5000));
        CHECK(waitFor([&] { return idle.get("/health").body.find("\"spill\":false") != std::string::npos; }, 5000));
    }
    // review P3-4: a spill already there at startup (against the sizing-time baseline) shows in /health at once; the
    // startup line already warned, so the watch does not repeat it
    {
        g_log.clear();
        set(29000, 31232, 1000);
        ServerSetup ss = baseSetup();
        ss.vram_probe = su.vram_probe;
        whirl::wddmwatch::Sample base0 = cur;
        base0.nonlocal_usage = 400 * MiB;  // the read the pool was sized from
        ss.vram_base = base0;
        ss.vram_startup_warned = true;
        TestServer st(ss);
        CHECK(st.get("/health").body.find("\"spill\":true") != std::string::npos);
        CHECK_EQ(g_log.count(" W GPU memory spill"), 0u);
        CHECK_EQ(g_log.count("(+600 MiB since start)"), 1u);  // the vram watch line, against the sizing baseline
        set(29000, 31232, 400);
    }
}

// v0.2.2.2 memory governor on the mock engine with injected budgets: the WDDM local usage is the mock's live device
// bytes, so freeing checkpoint buffers or re-allocating the pool lowers it as on the GPU. (1) nothing happens while the
// budget has room; (2) the budget drops while a long request runs: idle cache is freed, new requests queue, the running
// request's output is untouched and the pool is re-allocated smaller only once every slot is idle; (3) the budget
// recovers: after the hold the pool grows back to its startup size (hysteresis); every output equals the reference.
void testGovernor() {
    auto waitFor = [](const std::function<bool()>& f, int ms) {
        for (int i = 0; i < ms / 10; ++i) {
            if (f()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return f();
    };
    constexpr std::uint64_t MiB = 1ull << 20;
    std::atomic<std::uint64_t> budget{28000 * MiB + (1ull << 40)};  // room until the test sets it
    std::atomic<std::uint64_t> extra{0};  // usage outside the pool that grew after startup (R9700 S2: 0.19 GiB)
    std::atomic<NullBackend*> opsp{nullptr};
    const std::uint64_t fixed = 28000 * MiB;  // "the weights" (not allocated by the mock)
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.pool_tokens = 131072;
    su.mc.slot_ctx = 16384;
    su.mc.cycle_us = 2000;
    su.tier = true;
    su.tier_ram_mb = 256;
    su.vram_probe = [&] {
        whirl::wddmwatch::Sample x;
        NullBackend* o = opsp.load();
        x.ok = true;
        x.local_usage = fixed + extra.load() + (o ? o->deviceBytes() : 0);
        x.local_budget = budget.load();
        x.nonlocal_usage = 400 * MiB;
        return x;
    };
    su.vram_cfg.idle_sample_s = 0.2;
    su.vram_cfg.governor = true;
    whirl::memgov::Config gc;
    gc.page = qwen35::kv_page;
    gc.pool_start = 131072;
    gc.pool_min = 4096;
    gc.ctx = 16384;
    gc.recover_s = 0.4;
    gc.hold_s = 0.6;
    gc.settle_s = 0.5;
    su.gov = gc;
    std::uint64_t pool0 = 0;  // pool bytes at startup, set below
    su.gov_margin = [&](std::uint64_t) { return pool0 / 2; };
    g_log.clear();
    TestServer srv(su);
    for (const KvArr& a : srv.model().kvArrays()) pool0 += a.row * 131072;
    const std::uint64_t M = pool0 / 2;
    const std::uint64_t local0 = fixed + srv.ops().deviceBytes();
    budget = local0 + M;  // exactly the margin free, as the startup sizing leaves it: no action
    opsp = &srv.ops();
    const auto pA = makePrompt(3000, 71), pB = makePrompt(700, 72), pC = makePrompt(2600, 73);
    const std::uint32_t gA = 1500, gB = 8, gC = 16;
    const std::string refA = decode(srv.model().greedyReference(pA, gA, true));
    const std::string refB = decode(srv.model().greedyReference(pB, gB, true));
    const std::string refC = decode(srv.model().greedyReference(pC, gC, true));
    // (1) room: requests run, the governor stays quiet
    CHECK(completionText(srv.post("/v1/completions", completionBody(pB, gB))) == refB);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK_EQ(g_log.count("memory governor:"), 0u);
    CHECK(srv.get("/health").body.find("\"governor\":{\"on\":true,\"reduced\":false,\"pool_tokens\":131072,") != std::string::npos);
    // (2) a long request runs; the budget drops to a quarter of the margin free
    std::string gotA, gotC;
    std::thread ta([&] { gotA = completionText(srv.post("/v1/completions", completionBody(pA, gA))); });
    CHECK(waitFor([&] { return srv.get("/health").body.find("\"slots_busy\":1") != std::string::npos; }, 5000));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    budget = local0 + M / 4;
    // B ends while A runs: the request-end sample sees the drop (A busy): B's slot is parked, new requests queue
    CHECK(completionText(srv.post("/v1/completions", completionBody(pB, gB))) == refB);
    CHECK(waitFor([&] { return g_log.count(" W memory governor: new requests queue until the running request(s) finish") == 1; }, 3000));
    CHECK_EQ(g_log.count("memory governor: RAM tier kept at 256 MiB"), 1u);
    CHECK(waitFor([&] { return g_log.count("memory governor: freed reusable cache:") >= 1; }, 3000));
    CHECK(waitFor([&] { return srv.get("/health").body.find("\"admission_held\":true") != std::string::npos; }, 3000));
    std::thread tc([&] { gotC = completionText(srv.post("/v1/completions", completionBody(pC, gC))); });
    CHECK(waitFor([&] { return srv.get("/health").body.find("\"queued\":1") != std::string::npos; }, 3000));
    // the running request's KV is untouched: no re-allocation while it runs
    CHECK_EQ(srv.model().resizes(), 0u);
    CHECK(gotA.empty());
    ta.join();
    tc.join();
    CHECK(gotA == refA);
    CHECK(gotC == refC);
    CHECK_EQ(srv.model().resizes(), 1u);
    CHECK(srv.model().poolPages() * qwen35::kv_page < 131072u);
    CHECK_EQ(g_log.count(" W memory governor: KV pool re-allocated 131072 -> "), 1u);
    CHECK(g_log.count("memory governor: checkpoint buffers restored") >= 1);
    // after the shrink the full margin is free again (within a page and the parked buffers' rounding)
    const std::uint64_t local1 = fixed + srv.ops().deviceBytes();
    CHECK(budget.load() > local1 && budget.load() - local1 + qwen35::kv_page * 96 >= M);
    // the same prompt again: served from the RAM tier or recomputed, the output is the same
    CHECK(completionText(srv.post("/v1/completions", completionBody(pC, gC))) == refC);
    CHECK_EQ(srv.model().resizes(), 1u);  // stable: no second shrink
    // a prompt longer than the smaller context for new requests is rejected as too long (and logged why)
    CHECK(srv.get("/props").body.find("\"n_ctx\":16384") != std::string::npos);  // the pool still holds 16384
    // (3) the other program exits: the budget is back at its startup value (not more: REVIEW-GOV-1 P2-1, the real GPU never
    // gives more back), and usage outside the pool grew by M/8 meanwhile; after recover_s + hold the pool grows straight back
    // to its startup size when idle (one grow) and the episode ends
    budget = local0 + M;
    extra = M / 8;
    CHECK(waitFor([&] { return srv.model().resizes() == 2u; }, 6000));
    CHECK(waitFor([&] { return g_log.count("memory governor: back to the startup settings (KV pool 131072 tokens") == 1; }, 3000));
    CHECK_EQ(srv.model().poolPages() * qwen35::kv_page, 131072u);
    CHECK(waitFor([&] { return srv.get("/health").body.find("\"reduced\":false,\"pool_tokens\":131072,") != std::string::npos; }, 3000));
    CHECK(srv.get("/health").body.find("\"ctx_per_request\":16384,") != std::string::npos);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    CHECK_EQ(srv.model().resizes(), 2u);  // stable with 7/8 of the margin free: no shrink back
    CHECK(completionText(srv.post("/v1/completions", completionBody(pA, 64))) == decode(srv.model().greedyReference(pA, 64, true)));
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
    // the spill warning names the governor (the watch's advice), logged after the governor's own lines
    if (const std::size_t w = g_log.count(" W GPU memory spill"); w > 0) CHECK(g_log.count("WHIRL's memory governor frees cache") >= 1);

    // (4) a re-allocation that fails keeps the old pool (logged), and the server keeps serving
    {
        g_log.clear();
        srv.model().fail_resize = true;
        budget = local0 + M / 4;
        CHECK(waitFor([&] { return g_log.count("memory governor: the KV pool could not be re-allocated to ") >= 1; }, 3000));
        CHECK(completionText(srv.post("/v1/completions", completionBody(pB, gB))) == refB);
        budget = local0 + 3 * M;
    }

    // (5) arch025-n17 (D5.1, mutant d51-g5-freecache-keeps-pages): the prefix cache the governor frees is really gone. The
    // pool is already at its smallest size (pool_min = the startup pool), so the governor cannot shrink and only frees cache;
    // every slot is idle, so it frees without parking the checkpoint buffers (govApply: park only while requests run). No RAM
    // tier, so nothing comes back from it: B after the free is a cold prefill (0 cached tokens) with the reference output. A
    // govFreeCache that counts the pages as freed but keeps them leaves B's prefix cache in place (cached tokens > 0).
    {
        std::atomic<std::uint64_t> budget3{28000 * MiB + (1ull << 40)};
        std::atomic<NullBackend*> opsp3{nullptr};
        ServerSetup s3 = baseSetup();
        s3.mc.parallel = 2;
        s3.mc.pool_tokens = 131072;
        s3.mc.slot_ctx = 16384;
        s3.mc.cycle_us = 2000;
        s3.tier = false;
        s3.vram_probe = [&] {
            whirl::wddmwatch::Sample x;
            NullBackend* o = opsp3.load();
            x.ok = true;
            x.local_usage = fixed + (o ? o->deviceBytes() : 0);
            x.local_budget = budget3.load();
            x.nonlocal_usage = 400 * MiB;
            return x;
        };
        s3.vram_cfg.idle_sample_s = 0.2;
        s3.vram_cfg.governor = true;
        whirl::memgov::Config gc3 = gc;
        gc3.pool_min = 131072;
        s3.gov = gc3;
        std::uint64_t pool3 = 0;
        s3.gov_margin = [&](std::uint64_t) { return pool3 / 2; };
        g_log.clear();
        TestServer srv3(s3);
        for (const KvArr& a : srv3.model().kvArrays()) pool3 += a.row * 131072;
        const std::uint64_t M3 = pool3 / 2;
        const std::uint64_t local3 = fixed + srv3.ops().deviceBytes();
        budget3 = local3 + M3;
        opsp3 = &srv3.ops();
        CHECK(completionText(srv3.post("/v1/completions", completionBody(pB, gB))) == refB);
        const HttpResult warm = srv3.post("/v1/completions", completionBody(pB, gB));
        CHECK(completionText(warm) == refB);
        CHECK(cachedTokens(warm) > 0u);  // the setup really keeps B's prefix cache in a slot
        budget3 = local3 + M3 / 4;  // every slot idle: the next idle sample frees the cache
        // arch025-govfix: wait for THIS server's free, not for a log line: g_log is shared by every live server, and the
        // server of parts (1)-(4) is still running and can log its own "freed reusable cache" line after the clear above
        // (its request-end sample of part (4) saw the low budget; diag run scratch/a25_govfix/diag/r1/run_2), so a log
        // wait could return before srv3 freed anything and B then hit its cache. srv3's /health governor status is
        // published by govApply after govFreeCache on the engine thread (engine_gov.cpp govPublish), so once it names
        // the free, the next request sees the freed slots.
        CHECK(waitFor([&] { return srv3.get("/health").body.find("\"last_action\":\"freed cache: 1 slot(s), 0 shared,") != std::string::npos; }, 3000));
        CHECK(g_log.count("memory governor: freed reusable cache: prefix cache of 1 idle slot(s)") >= 1);
        const HttpResult again = srv3.post("/v1/completions", completionBody(pB, gB));
        CHECK(completionText(again) == refB);
        CHECK_EQ(cachedTokens(again), 0u);
        CHECK_EQ(srv3.model().resizes(), 0u);
        budget3 = local3 + 3 * M3;
    }
}

// arch025-x1m2 (mutant g2-tick-budget0): a video memory sample that reads ok but with a zero WDDM budget (no budget
// known) is no pressure signal: the governor does nothing (no line, no re-allocation) and requests run as usual
void testGovernorZeroBudget() {
    constexpr std::uint64_t MiB = 1ull << 20;
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.pool_tokens = 131072;
    su.mc.slot_ctx = 16384;
    su.tier = true;
    su.tier_ram_mb = 256;
    su.vram_probe = [] {
        whirl::wddmwatch::Sample x;
        x.ok = true;
        x.local_usage = 28000 * MiB;
        x.local_budget = 0;
        x.nonlocal_usage = 400 * MiB;
        return x;
    };
    su.vram_cfg.idle_sample_s = 0.2;
    su.vram_cfg.governor = true;
    whirl::memgov::Config gc;
    gc.page = qwen35::kv_page;
    gc.pool_start = 131072;
    gc.pool_min = 4096;
    gc.ctx = 16384;
    gc.recover_s = 0.4;
    gc.hold_s = 0.6;
    gc.settle_s = 0.5;
    su.gov = gc;
    su.gov_margin = [](std::uint64_t) { return 1024 * MiB; };
    g_log.clear();
    TestServer srv(su);
    const auto p = makePrompt(700, 74);
    const std::string ref = decode(srv.model().greedyReference(p, 8, true));
    CHECK(completionText(srv.post("/v1/completions", completionBody(p, 8))) == ref);
    std::this_thread::sleep_for(std::chrono::milliseconds(800));  // several idle samples
    CHECK(completionText(srv.post("/v1/completions", completionBody(p, 8))) == ref);
    // the governor's own lines (" W memory governor: " / " I memory governor: "); the WDDM watch's spill warning names them
    const std::size_t gov_lines = g_log.count(" W memory governor:") + g_log.count(" I memory governor:");
    CHECK_EQ(gov_lines, 0u);
    if (gov_lines != 0) {
        std::lock_guard<std::mutex> lk(g_log.mu);
        for (const auto& l : g_log.lines)
            if (l.find(" memory governor:") != std::string::npos) std::fprintf(stderr, "  (governor_zero_budget: %s)\n", l.c_str());
    }
    CHECK_EQ(srv.model().resizes(), 0u);
    CHECK(srv.get("/health").body.find("\"governor\":{\"on\":true,\"reduced\":false,\"pool_tokens\":131072,") != std::string::npos);

    // arch025-n17 (D5.1, mutant d51-g2-tick-budget0): a zero-budget sample DURING an episode changes nothing either. The
    // admission hold set while a long request runs stays (no "admitted again" line, /health admission_held) and nothing is
    // re-allocated. Without the local_budget == 0 guard in Engine::govTick, memgov::Governor::tick returns its no-op plan for
    // budget 0 (hold_admission false) and Engine::govApply lifts the hold at the next sample (A's request end).
    {
        auto waitFor = [](const std::function<bool()>& f, int ms) {
            for (int i = 0; i < ms / 10; ++i) {
                if (f()) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return f();
        };
        std::atomic<std::uint64_t> budget{28000 * MiB + (1ull << 40)};
        std::atomic<NullBackend*> opsp{nullptr};
        const std::uint64_t fixed = 28000 * MiB;
        ServerSetup s2 = baseSetup();
        s2.mc.parallel = 2;
        s2.mc.pool_tokens = 131072;
        s2.mc.slot_ctx = 16384;
        s2.mc.cycle_us = 2000;
        s2.tier = true;
        s2.tier_ram_mb = 256;
        s2.vram_probe = [&] {
            whirl::wddmwatch::Sample x;
            NullBackend* o = opsp.load();
            x.ok = true;
            x.local_usage = fixed + (o ? o->deviceBytes() : 0);
            x.local_budget = budget.load();
            x.nonlocal_usage = 400 * MiB;
            return x;
        };
        s2.vram_cfg.idle_sample_s = 0.2;
        s2.vram_cfg.governor = true;
        s2.gov = gc;
        std::uint64_t pool0 = 0;
        s2.gov_margin = [&](std::uint64_t) { return pool0 / 2; };
        g_log.clear();
        TestServer srv2(s2);
        for (const KvArr& a : srv2.model().kvArrays()) pool0 += a.row * 131072;
        const std::uint64_t M = pool0 / 2;
        const std::uint64_t local0 = fixed + srv2.ops().deviceBytes();
        budget = local0 + M;
        opsp = &srv2.ops();
        const auto pA = makePrompt(3000, 71), pB = makePrompt(700, 72), pC = makePrompt(2600, 73);
        const std::string refA = decode(srv2.model().greedyReference(pA, 1500, true));
        const std::string refB = decode(srv2.model().greedyReference(pB, 8, true));
        const std::string refC = decode(srv2.model().greedyReference(pC, 16, true));
        std::string gotA, gotC;
        std::thread ta([&] { gotA = completionText(srv2.post("/v1/completions", completionBody(pA, 1500))); });
        CHECK(waitFor([&] { return srv2.get("/health").body.find("\"slots_busy\":1") != std::string::npos; }, 5000));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        budget = local0 + M / 4;
        CHECK(completionText(srv2.post("/v1/completions", completionBody(pB, 8))) == refB);
        CHECK(waitFor([&] { return srv2.get("/health").body.find("\"admission_held\":true") != std::string::npos; }, 3000));
        std::thread tc([&] { gotC = completionText(srv2.post("/v1/completions", completionBody(pC, 16))); });
        CHECK(waitFor([&] { return srv2.get("/health").body.find("\"queued\":1") != std::string::npos; }, 3000));
        CHECK(gotA.empty());  // A still runs: its request-end sample is the first one that reads the zero budget
        budget = 0;
        ta.join();
        tc.join();
        CHECK(gotA == refA);
        CHECK(gotC == refC);
        std::this_thread::sleep_for(std::chrono::milliseconds(600));  // idle samples every 0.2 s, all with budget 0
        CHECK_EQ(g_log.count("memory governor: new requests are admitted again"), 0u);
        CHECK(srv2.get("/health").body.find("\"admission_held\":true") != std::string::npos);
        CHECK_EQ(srv2.model().resizes(), 0u);
    }
}

// REVIEW-GOV-1 P2-2: a checkpoint-buffer restore that fails part way (allocation error) frees what it got, the slot stays
// parked, the next sample tries again, and once it succeeds the device memory is exactly what it was before the episode
// (no leaked buffers). nth = 2: the parked slot's second checkpoint fails; nth = 4: the second shared prefix checkpoint.
void testGovernorRestore() {
    auto waitFor = [](const std::function<bool()>& f, int ms) {
        for (int i = 0; i < ms / 10; ++i) {
            if (f()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return f();
    };
    constexpr std::uint64_t MiB = 1ull << 20;
    for (const std::uint64_t nth : {2ull, 4ull}) {
        std::atomic<std::uint64_t> budget{28000 * MiB + (1ull << 40)};
        std::atomic<NullBackend*> opsp{nullptr};
        const std::uint64_t fixed = 28000 * MiB;
        ServerSetup su = baseSetup();
        su.mc.parallel = 2;
        su.mc.pool_tokens = 131072;
        su.mc.slot_ctx = 16384;
        su.mc.cycle_us = 2000;
        su.tier = true;
        su.tier_ram_mb = 256;
        su.vram_probe = [&] {
            whirl::wddmwatch::Sample x;
            NullBackend* o = opsp.load();
            x.ok = true;
            x.local_usage = fixed + (o ? o->deviceBytes() : 0);
            x.local_budget = budget.load();
            x.nonlocal_usage = 400 * MiB;
            return x;
        };
        su.vram_cfg.idle_sample_s = 0.2;
        su.vram_cfg.governor = true;
        whirl::memgov::Config gc;
        gc.page = qwen35::kv_page;
        gc.pool_start = 131072;
        gc.pool_min = 4096;
        gc.ctx = 16384;
        gc.recover_s = 0.4;
        gc.hold_s = 0.6;
        gc.settle_s = 0.5;
        su.gov = gc;
        std::uint64_t pool0 = 0;
        su.gov_margin = [&](std::uint64_t) { return pool0 / 2; };
        g_log.clear();
        TestServer srv(su);
        for (const KvArr& a : srv.model().kvArrays()) pool0 += a.row * 131072;
        const std::uint64_t M = pool0 / 2;
        const std::uint64_t dev0 = srv.ops().deviceBytes();
        const std::uint64_t local0 = fixed + dev0;
        budget = local0 + M;
        opsp = &srv.ops();
        const auto pA = makePrompt(3000, 81), pB = makePrompt(700, 82);
        const std::uint32_t gA = 1500, gB = 8;
        const std::string refA = decode(srv.model().greedyReference(pA, gA, true));
        const std::string refB = decode(srv.model().greedyReference(pB, gB, true));
        std::string gotA;
        std::thread ta([&] { gotA = completionText(srv.post("/v1/completions", completionBody(pA, gA))); });
        CHECK(waitFor([&] { return srv.get("/health").body.find("\"slots_busy\":1") != std::string::npos; }, 5000));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        budget = local0 + M / 4;
        // B ends while A runs: B's slot (and the shared checkpoints) are parked: their buffers are freed
        CHECK(completionText(srv.post("/v1/completions", completionBody(pB, gB))) == refB);
        CHECK(waitFor([&] { return g_log.count("MiB of checkpoint buffers freed now") >= 1; }, 3000));
        CHECK(srv.ops().deviceBytes() < dev0);
        // the budget has room again before A ends: the restore runs; its nth allocation fails once
        srv.ops().failMalloc(nth);
        budget = local0 + 3 * M;
        CHECK(waitFor([&] { return g_log.count("memory governor: restoring the checkpoint buffers failed") >= 1; }, 6000));
        CHECK(waitFor([&] { return g_log.count("memory governor: checkpoint buffers restored") >= 1; }, 6000));
        ta.join();
        CHECK(gotA == refA);
        CHECK(waitFor([&] { return srv.get("/health").body.find("\"reduced\":false,") != std::string::npos; }, 3000));
        CHECK_EQ(srv.model().resizes(), 0u);
        // exactly the buffers of before: nothing leaked by the failed try
        CHECK_EQ(srv.ops().deviceBytes(), dev0);
        CHECK(completionText(srv.post("/v1/completions", completionBody(pB, gB))) == refB);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK(srv.get("/health").body.find("\"parked_mib\":0,") != std::string::npos);
    }
}

// v0.2.2.1: effective values after the startup fit in /props and /health; a prompt over a context per request that
// startup lowered is rejected as usual, and the log says why
void testStartupAdjust() {
    ServerSetup su = baseSetup();
    su.startup_json = R"({"ctx_per_request":16384,"pool_tokens":65536,"parallel":4,"kv_ram_mb":0,"wddm_margin_mib":2048,)"
                      R"("other_processes_mib":3307,"display_attached":false,"adjusted":["--ctx-per-slot 131072 -> 16384"]})";
    su.ctx_note = "adjusted at startup to fit the GPU memory: --ctx-per-slot 131072 -> 16384";
    TestServer srv(su);
    const auto h = srv.get("/health");
    CHECK_EQ(h.status, 200);
    CHECK(h.body.find(",\"startup\":{\"ctx_per_request\":16384,") != std::string::npos);
    CHECK(h.body.find("\"adjusted\":[\"--ctx-per-slot 131072 -> 16384\"]") != std::string::npos);
    const auto pr = srv.get("/props");
    CHECK_EQ(pr.status, 200);
    CHECK(pr.body.find(",\"startup\":{\"ctx_per_request\":16384,") != std::string::npos);
    g_log.clear();
    const auto p = makePrompt(16400, 3);
    auto r = srv.post("/v1/completions", completionBody(p, 4));
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("prompt is too long for the context size") != std::string::npos);
    CHECK(g_log.count("does not fit the context per request of 16384 tokens (adjusted at startup to fit the GPU memory: "
                      "--ctx-per-slot 131072 -> 16384)") == 1);
    // without an adjustment: no startup object, no note
    TestServer plain(baseSetup());
    CHECK(plain.get("/health").body.find("\"startup\"") == std::string::npos);
    g_log.clear();
    CHECK_EQ(plain.post("/v1/completions", completionBody(p, 4)).status, 400);
    CHECK_EQ(g_log.count("does not fit the context per request"), 0u);
}

void testEndpoints() {
    TestServer srv(baseSetup());
    auto h = srv.get("/health");
    CHECK_EQ(h.status, 200);
    CHECK(h.body.find("\"status\":\"ok\"") != std::string::npos && h.body.find("\"slots\":4") != std::string::npos);
    auto m = srv.get("/v1/models");
    CHECK_EQ(m.status, 200);
    CHECK(m.body.find("\"id\":\"mock\"") != std::string::npos && m.body.find("\"mtp\":true") != std::string::npos);
    CHECK_EQ(srv.get("/nope").status, 404);
    CHECK_EQ(srv.get("/v1/chat/completions").status, 405);
    CHECK_EQ(srv.post("/health", "").status, 405);
    auto opt = test::httpRequest("127.0.0.1", srv.port(), "OPTIONS", "/v1/chat/completions", {}, 600,
                                 "Origin: http://localhost:3000\r\n");
    CHECK_EQ(opt.status, 204);
    CHECK(opt.headers.find("Access-Control-Allow-Methods: GET, POST, OPTIONS") != std::string::npos);
    auto bad = srv.post("/v1/chat/completions", "{not json");
    CHECK_EQ(bad.status, 400);
    CHECK(bad.body.find("request body is not valid JSON") != std::string::npos);
    CHECK(srv.post("/v1/chat/completions", "{}").body.find("'messages' is required") != std::string::npos);
    CHECK(srv.post("/v1/completions", R"({"prompt":[]})").body.find("'prompt' must not be empty") != std::string::npos);
    CHECK(srv.post("/v1/completions", R"({"prompt":[999999999]})").body.find("prompt token ids must be integers") !=
          std::string::npos);
    auto img = srv.post("/v1/chat/completions",
                        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:x"}}]}]})");
    CHECK_EQ(img.status, 400);
    // too long for the context
    {
        const auto p = makePrompt(16400, 3);
        auto r = srv.post("/v1/completions", completionBody(p, 4));
        CHECK_EQ(r.status, 400);
        CHECK(r.body.find("prompt is too long for the context size") != std::string::npos);
    }
    CHECK_EQ(srv.model().poison(), 0u);
}

// ---- connection handling (timeouts, connection cap, header / body limits)

bool hasHeader(const HttpResult& r, std::string_view line) { return r.headers.find(line) != std::string::npos; }

int rawStatus(const std::string& resp) {
    return resp.size() > 12 && resp.compare(0, 5, "HTTP/") == 0 ? std::atoi(resp.c_str() + 9) : 0;
}

// one raw request; the response status (0: closed without a response)
int rawRequestStatus(std::uint16_t port, const std::string& req) {
    const auto s = test::rawConnect("127.0.0.1", port);
    if (s == test::kNoSock) return -1;
    test::rawSend(s, req);
    const std::string resp = test::rawRecvAll(s, 5);
    test::rawClose(s);
    return rawStatus(resp);
}

void testHttpLimits() {
    ServerSetup su = baseSetup();
    su.http.recv_timeout_ms = 300;
    su.http.header_timeout_ms = 800;
    TestServer srv(su);
    const std::uint16_t port = srv.port();
    // an idle client (connects, sends nothing) is closed after the read timeout
    {
        const auto s = test::rawConnect("127.0.0.1", port);
        CHECK(s != test::kNoSock);
        const double t0 = nowSeconds();
        bool closed = false;
        const std::string resp = test::rawRecvAll(s, 5, &closed);
        const double dt = nowSeconds() - t0;
        test::rawClose(s);
        CHECK(closed);
        CHECK(resp.empty());
        CHECK(dt >= 0.2 && dt < 2.0);
        if (g_verbose) std::printf("  idle client closed after %.2f s\n", dt);
    }
    // a slow client (one header byte per 100 ms: every read in time, the whole
    // header not) gets 408 at the header deadline
    {
        const auto s = test::rawConnect("127.0.0.1", port);
        CHECK(test::rawSend(s, "GET /health HTTP/1.1\r\n"));
        std::atomic<bool> quit{false};
        std::thread drip([&] {
            for (int i = 0; i < 40 && !quit.load(); ++i) {
                if (!test::rawSend(s, "X")) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
        const double t0 = nowSeconds();
        bool closed = false;
        const std::string resp = test::rawRecvAll(s, 5, &closed);
        const double dt = nowSeconds() - t0;
        quit = true;
        drip.join();
        test::rawClose(s);
        CHECK_EQ(rawStatus(resp), 408);
        if (rawStatus(resp) != 408) std::printf("  slow client got %zu bytes: [%s]\n", resp.size(), resp.substr(0, 200).c_str());
        CHECK(dt >= 0.6 && dt < 2.5);
        if (g_verbose) std::printf("  slow client: 408 after %.2f s\n", dt);
    }
    // header limits: too many lines, too many bytes, one line too long
    {
        std::string many = "GET /health HTTP/1.1\r\n";
        for (int i = 0; i < 150; ++i) many += std::format("X-H{}: v\r\n", i);
        CHECK_EQ(rawRequestStatus(port, many + "\r\n"), 431);
        std::string big = "GET /health HTTP/1.1\r\n";
        for (int i = 0; i < 10; ++i) big += std::format("X-B{}: {}\r\n", i, std::string(8000, 'b'));
        CHECK_EQ(rawRequestStatus(port, big + "\r\n"), 431);
        CHECK_EQ(rawRequestStatus(port, "GET /health HTTP/1.1\r\nX-L: " + std::string(70000, 'l') + "\r\n\r\n"), 431);
        std::string ok = "GET /health HTTP/1.1\r\n";
        for (int i = 0; i < 20; ++i) ok += std::format("X-H{}: v\r\n", i);
        CHECK_EQ(rawRequestStatus(port, ok + "\r\n"), 200);
    }
    // Content-Length: overflow-safe, digits only, one value
    {
        auto withLen = [&](const std::string& h) {
            return rawRequestStatus(port, "POST /v1/completions HTTP/1.1\r\n" + h + "\r\n{}");
        };
        CHECK_EQ(withLen("Content-Length: 18446744073709551617\r\n"), 413);  // 2^64 + 1 (wrapped to 1 before)
        CHECK_EQ(withLen("Content-Length: 99999999999999999999999999999\r\n"), 413);
        CHECK_EQ(withLen("Content-Length: 67108865\r\n"), 413);  // 64 MiB + 1
        CHECK_EQ(withLen("Content-Length: 12a\r\n"), 400);
        CHECK_EQ(withLen("Content-Length: -1\r\n"), 400);
        CHECK_EQ(withLen("Content-Length: 2\r\nContent-Length: 3\r\n"), 400);
        CHECK_EQ(withLen("Content-Length: 2\r\n"), 400);  // "{}" -> 'prompt' is required
    }
    // a claimed 64 MiB body that never comes: closed after the read timeout
    {
        const auto s = test::rawConnect("127.0.0.1", port);
        test::rawSend(s, "POST /v1/completions HTTP/1.1\r\nContent-Length: 67108864\r\n\r\n{\"prompt\"");
        bool closed = false;
        const double t0 = nowSeconds();
        test::rawRecvAll(s, 5, &closed);
        test::rawClose(s);
        CHECK(closed && nowSeconds() - t0 < 2.0);
    }
    // REVIEW-ARCH3: this request once took 21 s and failed (1 of 10 full runs). Print what the client saw (a connect
    // timeout carries the local port and its TCP rows: the open CB-FLAKE lost-connect item), not only the status.
    const auto h = srv.get("/health");
    CHECK_EQ(h.status, 200);
    if (h.status != 200) std::fprintf(stderr, "  /health after the limit checks: status %d after %.0f ms: %s\n", h.status, h.ms, h.err.c_str());
}

void testHttpConnCap() {
    ServerSetup su = baseSetup();
    su.http.recv_timeout_ms = 10000;
    su.http.max_conn = 4;
    TestServer srv(su);
    std::vector<std::uintptr_t> idle;
    for (int i = 0; i < 4; ++i) idle.push_back(test::rawConnect("127.0.0.1", srv.port()));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto over = srv.get("/health");
    CHECK_EQ(over.status, 503);
    CHECK(over.body.find("too many open connections") != std::string::npos);
    for (auto s : idle) test::rawClose(s);
    int st = 0;
    for (int i = 0; i < 40 && st != 200; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        st = srv.get("/health").status;
    }
    CHECK_EQ(st, 200);
    // stop() does not wait for idle connections (their read timeout is 10 s here)
    idle.clear();
    for (int i = 0; i < 3; ++i) idle.push_back(test::rawConnect("127.0.0.1", srv.port()));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const double t0 = nowSeconds();
    srv.shutdown();
    const double dt = nowSeconds() - t0;
    CHECK(dt < 1.5);
    if (g_verbose) std::printf("  stop() with 3 idle connections: %.2f s\n", dt);
    for (auto s : idle) test::rawClose(s);
}

// A streaming client that stops reading (connection open) must not stall the
// engine: another request completes, and the stuck one is dropped after the send
// timeout with its slot freed.
void testHttpStuckReader() {
    ServerSetup su = baseSetup();
    su.mc.cycle_us = 2000;  // the stuck stream generates longer than the send timeout
    // the engine must not wait for the stuck client at all: the other request
    // finishes well inside the send timeout (a blocking send with only
    // SO_SNDTIMEO would hold every slot for up to 2 s)
    su.http.send_timeout_ms = 2000;
    su.http.sndbuf = 4096;
    TestServer srv(su);
    g_log.clear();
    const auto a = test::rawConnect("127.0.0.1", srv.port(), 1024);
    CHECK(a != test::kNoSock);
    const std::string body = completionBody(makePrompt(64, 71), 12000, true);
    CHECK(test::rawSend(a, std::format("POST /v1/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: "
                                       "{}\r\n\r\n{}",
                                       body.size(), body)));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto b = test::httpRequest("127.0.0.1", srv.port(), "POST", "/v1/completions",
                                     completionBody(makePrompt(64, 72), 16), 15);
    CHECK_EQ(b.status, 200);
    CHECK(b.ms < 1000);
    if (g_verbose) std::printf("  request beside a stuck reader: %.0f ms\n", b.ms);
    bool lost = false;
    for (int i = 0; i < 200 && !lost; ++i) {
        lost = g_log.count("client connection lost") > 0;
        if (!lost) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(lost);
    bool idle = false;
    for (int i = 0; i < 100 && !idle; ++i) {
        idle = srv.get("/health").body.find("\"slots_busy\":0") != std::string::npos;
        if (!idle) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(idle);
    test::rawClose(a);
    CHECK_EQ(srv.post("/v1/completions", completionBody(makePrompt(32, 73), 8)).status, 200);
}

// REVIEW-022 F2: an HTTP/1.0 request must not get Transfer-Encoding (RFC 9112 section 6.1). Since HTTP-DROP an
// SSE stream is chunked for HTTP/1.1; for HTTP/1.0 it goes out unframed and ends at the server's close, as
// before. Both streams carry the events and end with [DONE].
void testHttpStream10() {
    ServerSetup su = baseSetup();
    TestServer srv(su);
    const std::string body = completionBody(makePrompt(64, 91), 8, true);
    for (const char* ver : {"HTTP/1.0", "HTTP/1.1"}) {
        const auto s = test::rawConnect("127.0.0.1", srv.port());
        CHECK(s != test::kNoSock);
        if (s == test::kNoSock) continue;
        test::rawSend(s, std::string("POST /v1/completions ") + ver + "\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                             std::to_string(body.size()) + "\r\n\r\n" + body);
        bool closed = false;
        const std::string resp = test::rawRecvAll(s, 20, &closed);
        test::rawClose(s);
        const std::size_t he = resp.find("\r\n\r\n");
        std::string h = resp.substr(0, he == std::string::npos ? 0 : he + 2);
        for (auto& ch : h) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const bool te = h.find("\r\ntransfer-encoding: chunked\r\n") != std::string::npos;
        const std::string b = he == std::string::npos ? std::string() : resp.substr(he + 4);
        CHECK_EQ(rawStatus(resp), 200);
        CHECK(closed);
        CHECK(b.find("data: [DONE]") != std::string::npos);
        if (std::string_view(ver) == "HTTP/1.0") {
            CHECK(!te);
            CHECK(b.starts_with("data: "));  // no chunk-size line in front of the events
        } else {
            CHECK(te);
            CHECK(b.ends_with("0\r\n\r\n"));  // the last chunk
        }
        if (g_verbose) std::printf("  %s stream: %zu bytes, chunked %d\n", ver, resp.size(), te ? 1 : 0);
    }
}

// HTTP-DROP: a connect to the server that is never answered (WSAETIMEDOUT after 21 s, seen in the
// server gate about once per 200 requests). The server closed every connection first, so the server
// side of each finished connection sat in TIME_WAIT for 120 s; a new connection from the same client
// port (Windows hands ephemeral ports out again) whose SYN that TIME_WAIT does not accept -- after a
// request of tens of KB, as agent prompts are -- is silently dropped, and the client retries for 21 s.
// Here every request reuses the port of the previous one. A connect must be answered (or refused
// because the client's own TIME_WAIT holds the 4-tuple: the OS then picks another port) at once, never
// left waiting; and a finished request must leave no server-side TIME_WAIT behind.
void testHttpPortReuse() {
    ServerSetup su = baseSetup();
    TestServer srv(su);
    int n = 0, slow = 0, failed = 0, blocked = 0, srv_tw = 0;
    double worst = 0;
    const auto big = completionBody(makePrompt(12000, 81), 4);  // ~90 KB body, as the gate's chat requests
    const auto small = completionBody(makePrompt(64, 82), 4);
    const auto bigs = completionBody(makePrompt(12000, 83), 4, true);
    const int reps = std::getenv("WHIRL_TEST_REUSE_REPS") ? std::max(1, std::atoi(std::getenv("WHIRL_TEST_REUSE_REPS"))) : 12;
    std::uint16_t lp = test::freeLocalPort();
    CHECK(lp != 0);
    for (int i = 0; i < reps && failed == 0; ++i) {
        const std::string& body = i % 3 == 0 ? big : i % 3 == 1 ? small : bigs;
        auto r = test::httpRequestFrom(lp, "127.0.0.1", srv.port(), "POST", "/v1/completions", body, 60);
        ++n;
        if (r.status != 200 && r.err.find("WSA error 10048") != std::string::npos && r.ms < 1000) {
            ++blocked;  // the 4-tuple is in the client's own TIME_WAIT: refused at once, so take another port
            lp = test::freeLocalPort();
            r = test::httpRequestFrom(lp, "127.0.0.1", srv.port(), "POST", "/v1/completions", body, 60);
        }
        worst = std::max(worst, r.ms);
        if (r.status != 200) {
            ++failed;
            std::printf("  port reuse: request %d from local port %u failed after %.0f ms: %s\n", i, lp, r.ms, r.err.c_str());
        } else if (r.ms > 2000) {
            ++slow;
        }
        // the server side of the finished connection: no TIME_WAIT (the client closed first)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        srv_tw += test::tcpRowCount(srv.port(), lp, "TIME_WAIT");
    }
    std::printf("  port reuse: %d requests, %d failed, %d slower than 2 s, %d refused at once (client TIME_WAIT), "
                "%d server-side TIME_WAIT, worst %.0f ms\n",
                n, failed, slow, blocked, srv_tw, worst);
    CHECK_EQ(failed, 0);
    CHECK_EQ(slow, 0);
    CHECK_EQ(srv_tw, 0);
}

// ---- arch025 PL3: the socket layer (src/platform/net*) through FakeNet

namespace netf = whirl::platform::net::fake;

// The texts of the recorded calls of the given tags, in recording order ("-" = calls on no socket; WSAStartup
// left out when skip_startup: the server's call_once may or may not run inside a test).
std::vector<std::string> netSeq(const std::vector<netf::Call>& calls, std::initializer_list<const char*> tags,
                                bool skip_startup = true) {
    std::vector<std::string> out;
    for (const auto& c : calls) {
        bool want = false;
        for (const char* t : tags) want = want || c.tag == t;
        if (!want || (skip_startup && c.text.starts_with("WSAStartup"))) continue;
        out.push_back(c.text);
    }
    return out;
}

// One recorded call against one expected entry: the same tokens (split at ( , ) =), where an expected token "*"
// matches any token and "~N" any integer 1..N (a timeout that counts down).
bool netCallMatches(const std::string& got, const std::string& want) {
    auto toks = [](const std::string& s) {
        std::vector<std::string> t(1);
        for (char ch : s) {
            if (ch == '(' || ch == ',' || ch == ')' || ch == '=') {
                t.emplace_back(1, ch);
                t.emplace_back();
            } else {
                t.back() += ch;
            }
        }
        return t;
    };
    const auto g = toks(got), w = toks(want);
    if (g.size() != w.size()) return false;
    for (std::size_t i = 0; i < g.size(); ++i) {
        if (w[i] == "*") continue;
        if (w[i].size() > 1 && w[i][0] == '~') {
            const long long lim = std::atoll(w[i].c_str() + 1);
            char* e = nullptr;
            const long long v = std::strtoll(g[i].c_str(), &e, 10);
            if (g[i].empty() || *e != '\0' || v < 1 || v > lim) return false;
            continue;
        }
        if (g[i] != w[i]) return false;
    }
    return true;
}

// The whole sequence: an expected entry ending in "+" matches one or more calls in a row.
bool netSeqMatches(const std::vector<std::string>& got, const std::vector<std::string>& want, const char* what) {
    std::size_t gi = 0;
    bool ok = true;
    for (std::size_t wi = 0; wi < want.size() && ok; ++wi) {
        std::string w = want[wi];
        const bool many = w.ends_with("+");
        if (many) w.pop_back();
        if (gi >= got.size() || !netCallMatches(got[gi], w)) {
            ok = false;
            break;
        }
        ++gi;
        while (many && gi < got.size() && netCallMatches(got[gi], w)) ++gi;
    }
    ok = ok && gi == got.size();
    if (!ok) {
        std::fprintf(stderr, "  %s: call sequence differs from 0e35407\n    expected:", what);
        for (const auto& w : want) std::fprintf(stderr, " [%s]", w.c_str());
        std::fprintf(stderr, "\n    recorded:");
        for (const auto& g : got) std::fprintf(stderr, " [%s]", g.c_str());
        std::fprintf(stderr, "\n");
    }
    return ok;
}

// waits (at most ms) until a call with this tag and text was recorded
bool netWaitFor(const char* tag, const char* text, int ms = 3000) {
    for (int i = 0; i < ms / 10; ++i) {
        for (const auto& c : netf::snapshot())
            if (c.tag == tag && c.text == text) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

// The setsockopt arguments of v0.2.4 0e35407, written out as numbers (Winsock: SOL_SOCKET 0xffff,
// SO_EXCLUSIVEADDRUSE ~SO_REUSEADDR = -5, SO_RCVTIMEO 0x1006, SO_SNDTIMEO 0x1005, SO_SNDBUF 0x1001, SO_RCVBUF 0x1002;
// BOOL / DWORD / int values, 4 bytes each), and the call sequences of the server, the release pre-check and the
// connection they make, as 0e35407's http.cpp / release.cpp issue them.
void testNetCallTable() {
    namespace net = whirl::platform::net;
    // 1. every socket option setter of the layer: level, name, length, value
    {
        netInit();  // Winsock started (the server's call_once), as before any server socket
        netf::begin();
        const net::Addr* a = net::resolve("127.0.0.1", "0", net::Lookup::passive_numeric);
        CHECK(a != nullptr);
        if (!a) {
            netf::end();
            return;
        }
        const net::Socket s = net::open(a);
        CHECK(s != net::kInvalid);
        CHECK_EQ(net::setExclusiveAddrUse(s), 0);
        CHECK_EQ(net::setRecvTimeout(s, 300), 0);
        CHECK_EQ(net::setSendTimeout(s, 1000), 0);
        CHECK_EQ(net::setSendBuf(s, 4096), 0);
        CHECK_EQ(net::setRecvBuf(s, 1024), 0);
        CHECK_EQ(net::setNonBlocking(s, true), 0);
        CHECK_EQ(net::setNonBlocking(s, false), 0);
        net::close(s);
        net::freeAddr(a);
        const auto calls = netf::end();
        CHECK(netSeqMatches(netSeq(calls, {"-", "L1"}),
                            {"getaddrinfo(0,1,5)", "socket(*,1,*)", "setsockopt(65535,-5,4,1)", "setsockopt(65535,4102,4,300)",
                             "setsockopt(65535,4101,4,1000)", "setsockopt(65535,4097,4,4096)", "setsockopt(65535,4098,4,1024)",
                             "ioctlsocket(FIONBIO,1)", "ioctlsocket(FIONBIO,0)", "closesocket()", "freeaddrinfo()"},
                            "option table"));
    }
    // 2. the HTTP server: start(), one GET answered with Content-Length, the client closes first (HTTP-DROP)
    {
        ServerSetup su = baseSetup();
        su.http.recv_timeout_ms = 30000;
        su.http.header_timeout_ms = 60000;
        su.http.send_timeout_ms = 25000;
        su.http.sndbuf = 65536;
        su.http.close_wait_ms = 200;
        netf::begin();
        std::vector<netf::Call> calls;
        {
            TestServer srv(su);
            CHECK_EQ(srv.get("/health").status, 200);
            CHECK(netWaitFor("C1", "closesocket()"));
            calls = netf::end();
        }
        CHECK(netSeqMatches(netSeq(calls, {"-", "L1"}),
                            {"getaddrinfo(0,1,5)", "socket(*,1,*)", "setsockopt(65535,-5,4,1)", "bind()", "listen(2147483647)",
                             "freeaddrinfo()", "getsockname()", "accept()=C1"},
                            "server start + accept"));
        CHECK(netSeqMatches(netSeq(calls, {"C1"}),
                            {"setsockopt(65535,4102,4,30000)", "setsockopt(65535,4101,4,25000)", "setsockopt(65535,4097,4,65536)",
                             "recv(65536,0)+", "send(*,0)", "setsockopt(65535,4102,4,~200)", "recv(4096,0)", "shutdown(1)",
                             "closesocket()"},
                            "server connection"));
    }
    // 3. the release front-end's port pre-check (0e35407 release.cpp:148-178): a free port, a port in use, a bad host
    {
        const std::uint16_t fp = test::freeLocalPort();
        netf::begin();
        const net::ProbeResult r = net::probeListen("127.0.0.1", std::to_string(fp).c_str());
        const auto calls = netf::end();
        CHECK(r.stage == net::ProbeResult::Stage::done);
        CHECK_EQ(r.err, 0);
        CHECK(netSeqMatches(netSeq(calls, {"-", "L1"}, false),
                            {"WSAStartup(514)", "getaddrinfo(0,1,5)", "socket(*,1,*)", "setsockopt(65535,-5,4,1)", "bind()",
                             "listen(1)", "closesocket()", "freeaddrinfo()", "WSACleanup()"},
                            "pre-check, free port"));
    }
    {
        TestServer srv(baseSetup());
        netf::begin();
        const net::ProbeResult r = net::probeListen("127.0.0.1", std::to_string(srv.port()).c_str());
        const auto calls = netf::end();
        CHECK(r.stage == net::ProbeResult::Stage::done);
        CHECK(r.err == net::kErrAddrInUse || r.err == net::kErrAccess);
        CHECK(netSeqMatches(netSeq(calls, {"-", "L1"}, false),
                            {"WSAStartup(514)", "getaddrinfo(0,1,5)", "socket(*,1,*)", "setsockopt(65535,-5,4,1)", "bind()",
                             "WSAGetLastError()=*", "closesocket()", "freeaddrinfo()", "WSACleanup()"},
                            "pre-check, port in use"));
    }
    {
        netf::begin();
        const net::ProbeResult r = net::probeListen("not-a-host", "8080");
        const auto calls = netf::end();
        CHECK(r.stage == net::ProbeResult::Stage::bad_host);
        CHECK(netSeqMatches(netSeq(calls, {"-", "L1"}, false), {"WSAStartup(514)", "getaddrinfo(0,1,5)", "WSACleanup()"},
                            "pre-check, bad host"));
    }
}

// FakeNet: a recv error on an accepted connection closes that connection (no response) and the server goes on.
void testNetRecvError() {
    namespace net = whirl::platform::net;
    netf::begin();
    {
        ServerSetup su = baseSetup();
        TestServer srv(su);
        int i = 0;
        for (const int err : {net::kErrConnReset, net::kErrTimedOut}) {
            ++i;
            // arch025-lane2 leg 3: the injection hits the next recv on ANY tracked server connection. The previous
            // round's /health connection (C{2i-2}) still runs its graceful-close drain (recv(4096,0), then
            // closesocket(); see net_call_table) after the client already has the response, so arming before that
            // connection is closed sometimes let its drain recv take the failure and C{2i-1} was answered (gate s3
            // and int4: ~1 in 60 runs). Wait (bounded) until the server closed it.
            if (i > 1) {
                const std::string prev = std::format("C{}", 2 * i - 2);
                bool prev_closed = false;
                int polls = 0;
                for (const double tw = nowSeconds(); !prev_closed && nowSeconds() - tw < 2.0; ++polls) {
                    for (const auto& c : netf::snapshot()) prev_closed = prev_closed || (c.tag == prev && c.text == "closesocket()");
                    if (!prev_closed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                CHECK(prev_closed);
                if (g_verbose) std::printf("  %s closed by the server after %d poll(s)\n", prev.c_str(), polls);
            }
            netf::failRecv(1, err);
            const auto s = test::rawConnect("127.0.0.1", srv.port());
            CHECK(s != test::kNoSock);
            // (not checked: the server may already have closed after the injected error)
            test::rawSend(s, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
            bool closed = false;
            const double t0 = nowSeconds();
            const std::string resp = test::rawRecvAll(s, 5, &closed);
            const double dt = nowSeconds() - t0;
            test::rawClose(s);
            CHECK(closed);
            CHECK(resp.empty());
            CHECK(dt < 2.0);
            CHECK_EQ(netf::injectedLeft(), 0);
            const std::string tag = std::format("C{}", 2 * i - 1);
            bool seen = false;
            for (const auto& c : netf::snapshot()) seen = seen || (c.tag == tag && c.text == std::format("recv(65536,0)=fail({})", err));
            CHECK(seen);
            if (!seen)
                for (const auto& c : netf::snapshot())
                    if (c.text.find("=fail(") != std::string::npos) std::printf("  injected failure taken by %s: %s\n", c.tag.c_str(), c.text.c_str());
            // the next request (connection 2i) is answered
            const auto h = srv.get("/health");
            CHECK_EQ(h.status, 200);
            if (g_verbose) std::printf("  recv error %d: connection closed after %.2f s, next /health %d\n", err, dt, h.status);
        }
    }
    netf::end();
}

// FakeNet: accept errors are logged and the accept loop goes on.
void testNetAcceptError() {
    namespace net = whirl::platform::net;
    netf::begin();
    {
        TestServer srv(baseSetup());
        g_log.clear();
        // the accept thread waits in accept() already: the injection hits the calls after the next connection
        netf::failAccept(3, net::kErrNoBufs);
        CHECK_EQ(srv.get("/health").status, 200);
        CHECK_EQ(srv.get("/health").status, 200);
        CHECK_EQ(netf::injectedLeft(), 0);
        CHECK_EQ(g_log.count("accept failed: WSA error 10055"), 3u);
        int failed = 0;
        for (const auto& c : netf::snapshot()) failed += c.tag == "L1" && c.text == "accept()=fail(10055)";
        CHECK_EQ(failed, 3);
    }
    netf::end();
}

void testCors() {
    CHECK(isLoopbackOrigin("http://localhost"));
    CHECK(isLoopbackOrigin("http://localhost:5173"));
    CHECK(isLoopbackOrigin("https://127.0.0.1:8443"));
    CHECK(isLoopbackOrigin("http://[::1]:3000"));
    CHECK(isLoopbackOrigin("HTTP://LocalHost:80"));
    CHECK(!isLoopbackOrigin("null"));
    CHECK(!isLoopbackOrigin("http://localhost.evil.com"));
    CHECK(!isLoopbackOrigin("http://localhost:80/x"));
    CHECK(!isLoopbackOrigin("http://localhost:"));
    CHECK(!isLoopbackOrigin("http://127.0.0.1.nip.io"));
    CHECK(!isLoopbackOrigin("ftp://localhost"));
    CHECK(!isLoopbackOrigin("http://localhost:1234567"));
    CHECK(corsHeaders("http://localhost\r\nX: y", {}).empty());
    const std::string chat = R"({"messages":[{"role":"user","content":"q"}],"max_tokens":4,"temperature":0)";
    auto req = [](std::uint16_t port, const char* method, const char* path, const std::string& body, const std::string& origin) {
        return test::httpRequest("127.0.0.1", port, method, path, body, 30,
                                 origin.empty() ? std::string() : "Origin: " + origin + "\r\n");
    };
    {
        TestServer srv(baseSetup());
        const std::uint16_t p = srv.port();
        for (const char* o : {"http://localhost:5173", "http://127.0.0.1", "https://[::1]:8443"}) {
            const auto r = req(p, "GET", "/health", "", o);
            CHECK_EQ(r.status, 200);
            CHECK(hasHeader(r, std::string("Access-Control-Allow-Origin: ") + o + "\r\n"));
            CHECK(hasHeader(r, "Vary: Origin"));
        }
        for (const char* o : {"https://evil.example", "null", "http://localhost.evil.com", ""}) {
            const auto r = req(p, "GET", "/health", "", o);
            CHECK_EQ(r.status, 200);
            CHECK(!hasHeader(r, "Access-Control-"));
        }
        // engine-written responses (non-stream, stream, error) carry it too
        const std::string lo = "http://localhost:8000";
        const auto ns = req(p, "POST", "/v1/chat/completions", chat + "}", lo);
        CHECK_EQ(ns.status, 200);
        CHECK(hasHeader(ns, "Access-Control-Allow-Origin: http://localhost:8000"));
        const auto st = req(p, "POST", "/v1/chat/completions", chat + R"(,"stream":true})", lo);
        CHECK_EQ(st.status, 200);
        CHECK(hasHeader(st, "Content-Type: text/event-stream"));
        CHECK(hasHeader(st, "Access-Control-Allow-Origin: http://localhost:8000"));
        CHECK(test::sseEvents(st.body).size() >= 2);
        // FR-SRV P2-4: a POST from a disallowed Origin is refused (403), not run
        const auto st_evil = req(p, "POST", "/v1/chat/completions", chat + R"(,"stream":true})", "https://evil.example");
        CHECK_EQ(st_evil.status, 403);
        CHECK(!hasHeader(st_evil, "Access-Control-"));
        const auto bad = req(p, "POST", "/v1/chat/completions", "{not json", lo);
        CHECK_EQ(bad.status, 400);
        CHECK(hasHeader(bad, "Access-Control-Allow-Origin: http://localhost:8000"));
        // preflight
        const auto pf = req(p, "OPTIONS", "/v1/chat/completions", "", lo);
        CHECK_EQ(pf.status, 204);
        CHECK(hasHeader(pf, "Access-Control-Allow-Origin: http://localhost:8000"));
        CHECK(hasHeader(pf, "Access-Control-Allow-Methods: GET, POST, OPTIONS"));
        CHECK(hasHeader(pf, "Access-Control-Allow-Headers: *"));
        const auto pf_evil = req(p, "OPTIONS", "/v1/chat/completions", "", "https://evil.example");
        CHECK_EQ(pf_evil.status, 204);
        CHECK(!hasHeader(pf_evil, "Access-Control-"));
    }
    {
        ServerSetup su = baseSetup();
        su.http.cors_origins = {"https://App.Example.com/"};
        TestServer srv(su);
        const auto ok = req(srv.port(), "GET", "/health", "", "https://app.example.com");
        CHECK(hasHeader(ok, "Access-Control-Allow-Origin: https://app.example.com\r\n"));
        CHECK(hasHeader(req(srv.port(), "GET", "/health", "", "http://localhost:1"), "Access-Control-Allow-Origin: http://localhost:1"));
        CHECK(!hasHeader(req(srv.port(), "GET", "/health", "", "https://evil.example"), "Access-Control-"));
        const auto pf = req(srv.port(), "OPTIONS", "/v1/completions", "", "https://app.example.com");
        CHECK(hasHeader(pf, "Access-Control-Allow-Methods: GET, POST, OPTIONS"));
    }
    {
        ServerSetup su = baseSetup();
        su.http.cors_origins = {"*"};
        TestServer srv(su);
        for (const char* o : {"https://evil.example", "null", ""}) {
            const auto r = req(srv.port(), "GET", "/health", "", o);
            CHECK(hasHeader(r, "Access-Control-Allow-Origin: *\r\n"));
            CHECK(!hasHeader(r, "Vary: Origin"));
        }
        const auto st = req(srv.port(), "POST", "/v1/chat/completions", chat + R"(,"stream":true})", "https://evil.example");
        CHECK(hasHeader(st, "Access-Control-Allow-Origin: *"));
        const auto pf = req(srv.port(), "OPTIONS", "/v1/chat/completions", "", "");
        CHECK_EQ(pf.status, 204);
        CHECK(hasHeader(pf, "Access-Control-Allow-Origin: *"));
        CHECK(hasHeader(pf, "Access-Control-Allow-Methods: GET, POST, OPTIONS"));
    }
}

// greedy completions == the mock's own reference; MTP on and off
void testGreedyMatchesReference() {
    for (bool mtp : {true, false}) {
        TestServer srv(baseSetup(mtp));
        for (std::uint32_t n : {5u, 300u, 1500u}) {
            const auto p = makePrompt(n, n);
            const auto ref = srv.model().greedyReference(p, 80, true);
            auto r = srv.post("/v1/completions", completionBody(p, 80));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(completionText(r), decode(ref));
            const json::Value v = parseBody(r);
            CHECK(v.get("usage") && v.get("usage")->get("completion_tokens")->asInt() == 80);
        }
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
}

void testStreamEqualsNonStream() {
    TestServer srv(baseSetup());
    const auto p = makePrompt(700, 11);
    auto a = srv.post("/v1/completions", completionBody(p, 60, false));
    auto b = srv.post("/v1/completions", completionBody(p, 60, true, ",\"stream_options\":{\"include_usage\":true}"));
    CHECK_EQ(b.status, 200);
    CHECK(b.headers.find("text/event-stream") != std::string::npos);
    std::string fin;
    CHECK_EQ(streamText(b, false, &fin), completionText(a));
    CHECK_EQ(fin, std::string("length"));
    const auto evs = test::sseEvents(b.body);
    CHECK(!evs.empty() && evs.back() == "[DONE]");
    CHECK(evs.size() >= 3 && evs[evs.size() - 2].find("\"choices\":[]") != std::string::npos);
    // chat endpoint: stream vs non-stream content
    const std::string msgs = R"("messages":[{"role":"user","content":"Explain speculative decoding in one paragraph."}])";
    auto c1 = srv.post("/v1/chat/completions",
                       "{" + msgs + R"(,"max_tokens":40,"temperature":0,"ignore_eos":true,"chat_template_kwargs":{"enable_thinking":false}})");
    auto c2 = srv.post("/v1/chat/completions",
                       "{" + msgs + R"(,"max_tokens":40,"temperature":0,"ignore_eos":true,"stream":true,"chat_template_kwargs":{"enable_thinking":false}})");
    const json::Value v1 = parseBody(c1);
    std::string content1;
    if (const json::Value* ch = v1.get("choices"))
        if (const json::Value* msg = ch->asArray()[0].get("message"))
            if (const json::Value* c = msg->get("content"); c && c->isString()) content1 = c->asString();
    CHECK(!content1.empty());
    CHECK_EQ(streamText(c2, true), content1);
    CHECK(test::sseEvents(c2.body).front().find("{\"role\":\"assistant\",\"content\":null}") != std::string::npos);
    CHECK_EQ(srv.model().poison(), 0u);
}

// multi-turn: the second turn reuses the cache and equals a cold run
void testPrefixCacheMultiTurn() {
    ServerSetup su = baseSetup();
    ServerSetup su_nc = su;
    su_nc.eo.no_prefix_cache = true;
    TestServer srv(su);
    TestServer cold(su_nc);
    const auto p1 = makePrompt(3000, 21);
    auto r1 = srv.post("/v1/completions", completionBody(p1, 50));
    const auto out1 = srv.model().greedyReference(p1, 50, true);
    CHECK_EQ(completionText(r1), decode(out1));
    // turn 2 = turn 1 + its output + a new message
    std::vector<std::uint32_t> p2 = p1;
    p2.insert(p2.end(), out1.begin(), out1.end());
    const auto p2b = makePrompt(static_cast<std::uint32_t>(p2.size() + 400), 22, p2);
    auto r2 = srv.post("/v1/completions", completionBody(p2b, 50));
    auto r2c = cold.post("/v1/completions", completionBody(p2b, 50));
    CHECK_EQ(completionText(r2), completionText(r2c));
    CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2b, 50, true)));
    const std::uint64_t cached = cachedTokens(r2);
    CHECK(cached >= p1.size());  // gen-end checkpoint: the prompt and the generated tokens
    CHECK_EQ(cachedTokens(r2c), 0u);
    // identical prompt again: prompt-end checkpoint, nothing to prefill
    auto r3 = srv.post("/v1/completions", completionBody(p2b, 50));
    CHECK_EQ(completionText(r3), completionText(r2));
    CHECK_EQ(cachedTokens(r3), p2b.size());
    // cache_prompt=false: no reuse, same text
    auto r4 = srv.post("/v1/completions", completionBody(p2b, 50, false, ",\"cache_prompt\":false"));
    CHECK_EQ(completionText(r4), completionText(r2));
    CHECK_EQ(cachedTokens(r4), 0u);
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(cold.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
}

// TAIL-CK: the start of the last cold-schedule chunk of an n-token text prompt (no system / think /
// image splits), computed here independently of the engine: 1024-token chunks, the rest (<= 1024 +
// 256) merged into the last one
std::uint64_t coldTail(std::size_t n) {
    std::size_t pos = 0;
    while (n - pos > 1024 + 256) pos += 1024;
    return pos;
}

ServerSetup tailSetup(std::uint32_t np, std::size_t n_ck, bool tail = true) {
    ServerSetup su = baseSetup();
    su.mc.parallel = np;
    su.mc.slot_ctx = 32768;
    su.mc.pool_tokens = 98304;
    su.eo.n_ck = n_ck;
    su.eo.tail_ck = tail;
    return su;
}

// arch024-S5a: COLD-RESUME through the engine (the PrefixStore settings come from EngineOptions). Turn 2 = turn 1 +
// its output + a new message. balance resumes from turn 1's gen-end checkpoint; precise (cold_resume) may not (gen-end
// is not cold-exact, and turn 1's prompt-end at 3000 is off turn 2's schedule), so it resumes from the TAIL-CK 'prefix'
// checkpoint at the start of turn 1's last schedule chunk (2048; precise keeps one for every prompt). Both answers equal
// a cold run.
void testColdResumeEngine() {
    for (const bool precise : {false, true}) {
        ServerSetup su = baseSetup();
        su.eo.n_ck = 3;  // enough for the tail checkpoint (cache::ckpt_keep_prefix_min)
        su.eo.cold_resume = precise;
        ServerSetup su_nc = su;
        su_nc.eo.no_prefix_cache = true;
        TestServer srv(su);
        TestServer cold(su_nc);
        const auto p1 = makePrompt(3000, 31);
        auto r1 = srv.post("/v1/completions", completionBody(p1, 40));
        const auto out1 = srv.model().greedyReference(p1, 40, true);
        CHECK_EQ(completionText(r1), decode(out1));
        std::vector<std::uint32_t> p2 = p1;
        p2.insert(p2.end(), out1.begin(), out1.end());
        const auto p2b = makePrompt(static_cast<std::uint32_t>(p2.size() + 400), 32, p2);
        auto r2 = srv.post("/v1/completions", completionBody(p2b, 40));
        auto r2c = cold.post("/v1/completions", completionBody(p2b, 40));
        CHECK_EQ(completionText(r2), completionText(r2c));
        const std::uint64_t cached = cachedTokens(r2);
        if (precise) {
            CHECK_EQ(cached, coldTail(p1.size()));
            CHECK(g_log.count("keeping a tail checkpoint @2048") > 0);
        } else {
            CHECK(cached >= p1.size());
        }
        if (g_verbose) std::fprintf(stderr, "  cold_resume %d: turn 2 cached %llu\n", precise ? 1 : 0, static_cast<unsigned long long>(cached));
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
}

// v0252-n10: the TAIL-CK checkpoint written inside the prefill forward (EngineOptions::tail_ck_in_forward = the gfx1201
// device profile). The R9700 precise pp 2k cell (a 2058-token prompt) ran [0, 1024) + [1024, 2058) since 0.2.2, because
// COLD-RESUME keeps a tail checkpoint for every prompt and a checkpoint ended a forward (progress/v0252-a12.HANDOFF.md).
// Inside the forward: one 2058-row forward, the checkpoint state after its first 1024 rows, and the next turn still
// resumes from that checkpoint (@1024) with the cold run's answer. Off (the gfx1151 row): the 0.2.5.1 forwards.
// sched_grid 1024: a forward that starts off the 1024 grid perturbs the state, so a wrong split changes the text.
ServerSetup dflashSetup(bool ngram);  // (the DFlash2 tests below)
void testTailInsideForward() {
    for (const bool mtp : {false, true}) {
        for (const bool inside : {false, true}) {
            ServerSetup su = baseSetup(mtp);
            su.eo.n_ck = 3;  // enough for the tail checkpoint (cache::ckpt_keep_prefix_min)
            su.eo.cold_resume = true;
            su.eo.tail_ck_in_forward = inside;
            su.mc.sched_grid = 1024;
            ServerSetup su_nc = su;
            su_nc.eo.no_prefix_cache = true;
            TestServer srv(su);
            TestServer cold(su_nc);
            g_log.clear();
            const auto p1 = makePrompt(2058, 41);
            auto r1 = srv.post("/v1/completions", completionBody(p1, 40));
            const auto out1 = srv.model().greedyReference(p1, 40, true);
            CHECK_EQ(completionText(r1), decode(out1));
            CHECK(g_log.count("keeping a tail checkpoint @1024 (1034 tokens before the prompt end)") == 1);
            if (inside) {
                CHECK_EQ(srv.model().prefillForwards(), 1u);   // one forward instead of 1024 + 1034
                CHECK_EQ(srv.model().maxPrefillRows(), 2058u);
                CHECK_EQ(srv.model().captures(), 1u);
                CHECK(g_log.count("tail checkpoint @1024 written inside the 2058-row forward [0, 2058)") == 1);
            } else {
                CHECK_EQ(srv.model().prefillForwards(), 2u);   // 0.2.5.1 (gfx1151): the tail point ends a forward
                CHECK_EQ(srv.model().maxPrefillRows(), 1034u);
                CHECK_EQ(srv.model().captures(), 0u);
                CHECK(g_log.count("written inside the") == 0);
            }
            // turn 2 = turn 1 + its output + a new message: precise resumes from the tail checkpoint @1024 (gen-end and
            // prompt-end @2058 are not on turn 2's schedule), with the cold run's answer
            std::vector<std::uint32_t> p2 = p1;
            p2.insert(p2.end(), out1.begin(), out1.end());
            const auto p2b = makePrompt(static_cast<std::uint32_t>(p2.size() + 400), 42, p2);
            auto r2 = srv.post("/v1/completions", completionBody(p2b, 40));
            auto r2c = cold.post("/v1/completions", completionBody(p2b, 40));
            CHECK_EQ(completionText(r2), completionText(r2c));
            CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2b, 40, true)));
            CHECK_EQ(cachedTokens(r2), 1024u);
            CHECK_EQ(srv.model().poison(), 0u);
            CHECK_EQ(srv.model().hidMismatch(), 0u);
            if (g_verbose)
                std::fprintf(stderr, "  mtp %d inside %d: forwards %llu, max rows %u\n", mtp ? 1 : 0, inside ? 1 : 0,
                             static_cast<unsigned long long>(srv.model().prefillForwards()), srv.model().maxPrefillRows());
        }
    }
}

// v0252-n10, every mode: a prompt of >= 4096 tokens keeps the tail checkpoint (balance: no COLD-RESUME). 8200 tokens:
// 0.2.5.1 ran [0, 2048) [2048, 4096) [4096, 6144) [6144, 7168) [7168, 8200); inside the forward the last two are one
// forward [6144, 8200) with the checkpoint after row 1024 (@7168). Another question about the same document resumes
// there (cached 7168) with the reference answer, both ways.
void testTailInsideLongPrompt() {
    for (const bool inside : {false, true}) {
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 32768;
        su.mc.pool_tokens = 98304;
        su.eo.n_ck = 4;
        su.eo.tail_ck_in_forward = inside;
        su.mc.sched_grid = 1024;
        TestServer srv(su);
        g_log.clear();
        const auto doc = makePrompt(8100, 52);
        const auto q1 = makePrompt(8200, 53, doc);
        auto r1 = srv.post("/v1/completions", completionBody(q1, 24));
        CHECK_EQ(completionText(r1), decode(srv.model().greedyReference(q1, 24, true)));
        CHECK(g_log.count("keeping a tail checkpoint @7168 (1032 tokens before the prompt end)") == 1);
        CHECK_EQ(srv.model().prefillForwards(), inside ? 4u : 5u);
        CHECK_EQ(srv.model().maxPrefillRows(), inside ? 2056u : 2048u);
        CHECK_EQ(srv.model().captures(), inside ? 1u : 0u);
        CHECK(g_log.count("tail checkpoint @7168 written inside the 2056-row forward [6144, 8200)") == (inside ? 1u : 0u));
        const auto q2 = makePrompt(8210, 54, doc);
        auto r2 = srv.post("/v1/completions", completionBody(q2, 24));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(q2, 24, true)));
        CHECK_EQ(cachedTokens(r2), 7168u);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
}

// v0252-n10: where the capture does not apply, the 0.2.5.1 forward end stays (tail_ck_in_forward on): a model without the
// capture (MockConfig::state_capture false), DFlash2 drafts, WHIRL_CKPT_HOST (pinned host checkpoints; PrefillPhase::soloLen;
// v0252-ktrng pins the third as a CPU test). The answers and the resume point are the same either way.
void testTailInsideFallbacks() {
    enum class Why { no_capture, dflash, ckpt_host };
    for (const Why why : {Why::no_capture, Why::dflash, Why::ckpt_host}) {
        ServerSetup su = why == Why::dflash ? dflashSetup(false) : baseSetup();
        su.eo.n_ck = 3;
        su.eo.cold_resume = true;
        su.eo.tail_ck_in_forward = true;
        su.mc.sched_grid = 1024;
        if (why == Why::no_capture) su.mc.state_capture = false;
        if (why == Why::ckpt_host) su.eo.ckpt_host = true;  // v0252-ktrng: the N10 fallback pin (PrefillPhase::soloLen: !opt_.ckpt_host)
        TestServer srv(su);
        g_log.clear();
        const auto p1 = makePrompt(2058, 61);
        auto r1 = srv.post("/v1/completions", completionBody(p1, 32));
        const auto out1 = srv.model().greedyReference(p1, 32, true);
        CHECK_EQ(completionText(r1), decode(out1));
        CHECK_EQ(srv.model().prefillForwards(), 2u);
        CHECK_EQ(srv.model().captures(), 0u);
        CHECK(g_log.count("written inside the") == 0);
        std::vector<std::uint32_t> p2 = p1;
        p2.insert(p2.end(), out1.begin(), out1.end());
        const auto p2b = makePrompt(static_cast<std::uint32_t>(p2.size() + 300), 62, p2);
        auto r2 = srv.post("/v1/completions", completionBody(p2b, 32));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2b, 32, true)));
        CHECK_EQ(cachedTokens(r2), 1024u);
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// TAIL-CK (PREFIX-QA, REL3): the same long document with a different question, one message each.
// Before, the 2nd question re-prefilled the whole document (no checkpoint at or before the
// divergence on first sight; the LCP 'prefix' checkpoint only helped the 3rd). Now the tail
// checkpoint of the 1st request (start of its last schedule chunk) is reused. Server defaults:
// -np 1 -> 4 checkpoints per slot, -np 2..4 -> 3. With 2 (or WHIRL_TAIL_CK=0) no tail is taken
// and the behaviour is the old one. Every answer equals the greedy reference (= a cold run).
void testDocQa() {
    struct Case {
        std::uint32_t np;
        std::size_t n_ck;
        bool tail;
    };
    for (const Case c : {Case{1, 4, true}, Case{2, 3, true}, Case{4, 3, true}, Case{2, 2, true}, Case{1, 4, false}}) {
        TestServer srv(tailSetup(c.np, c.n_ck, c.tail));
        const auto doc = makePrompt(12000, 91);
        std::vector<std::uint64_t> cached;
        std::vector<std::size_t> lens;
        for (std::uint64_t q = 0; q < 3; ++q) {
            const auto p = makePrompt(static_cast<std::uint32_t>(doc.size() + 90 + 10 * q), 500 + q, doc);
            auto r = srv.post("/v1/completions", completionBody(p, 24));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 24, true)));
            cached.push_back(cachedTokens(r));
            lens.push_back(p.size());
        }
        if (g_verbose)
            std::printf("  doc_qa np %u n_ck %zu tail %d: doc %zu tok, cached q1 %llu, q2 %llu, q3 %llu\n", c.np, c.n_ck, c.tail ? 1 : 0,
                        doc.size(), (unsigned long long)cached[0], (unsigned long long)cached[1], (unsigned long long)cached[2]);
        CHECK_EQ(cached[0], 0u);
        CHECK(cached[2] + 1280 >= doc.size());  // 3rd question: LCP checkpoint or tail, as before
        const bool on = c.tail && c.n_ck >= 3;
        if (on) CHECK_EQ(cached[1], coldTail(lens[0]));  // 2nd question: the 1st one's tail checkpoint
        else CHECK_EQ(cached[1], 0u);                    // old behaviour (tail off): full prefill
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
    // a follow-up turn first (its prompt-end / gen-end fill the set), then a new conversation with
    // another question about the same document: the slot policy kept the first request's tail
    for (const Case c : {Case{1, 4, true}, Case{2, 3, true}}) {
        TestServer srv(tailSetup(c.np, c.n_ck, c.tail));
        const auto doc = makePrompt(12000, 95);
        const auto q1 = makePrompt(12100, 530, doc);
        auto r1 = srv.post("/v1/completions", completionBody(q1, 24));
        auto out1 = srv.model().greedyReference(q1, 24, true);
        CHECK_EQ(completionText(r1), decode(out1));
        std::vector<std::uint32_t> t2 = q1;
        t2.insert(t2.end(), out1.begin(), out1.end());
        t2 = makePrompt(static_cast<std::uint32_t>(t2.size() + 150), 531, t2);
        auto r2 = srv.post("/v1/completions", completionBody(t2, 24));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(t2, 24, true)));
        CHECK(cachedTokens(r2) >= q1.size());  // gen-end of turn 1
        const auto q2 = makePrompt(12090, 532, doc);
        auto r3 = srv.post("/v1/completions", completionBody(q2, 24));
        CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(q2, 24, true)));
        CHECK_EQ(cachedTokens(r3), coldTail(q1.size()));  // turn 1's tail, kept over its prompt-end
        if (g_verbose)
            std::printf("  doc_qa follow-up np %u: turn 2 cached %llu, new question cached %llu\n", c.np,
                        (unsigned long long)cachedTokens(r2), (unsigned long long)cachedTokens(r3));
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// TAIL-CK bitwise guard: the tail checkpoint must sit on the cold chunk schedule. The mock's
// sched_grid makes a prefill forward that starts off the 1024 grid change the state (as a GPU
// forward split elsewhere rounds differently), so a tail placed anywhere else (splitting the 1st
// request's forward there, and resuming the 2nd there) changes the text vs. the greedy reference.
void testTailCkOnSchedule() {
    for (std::uint32_t np : {1u, 2u}) {
        ServerSetup su = tailSetup(np, np == 1 ? 4 : 3);
        su.mc.sched_grid = 1024;
        TestServer srv(su);
        const auto doc = makePrompt(9000, 93);
        for (std::uint64_t q = 0; q < 2; ++q) {
            const auto p = makePrompt(static_cast<std::uint32_t>(doc.size() + 100 + 37 * q), 520 + q, doc);
            auto r = srv.post("/v1/completions", completionBody(p, 32));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 32, true)));
            if (q == 1) CHECK_EQ(cachedTokens(r), coldTail(doc.size() + 100));
        }
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// FIX-TEST-B: the shared cold prefill schedule (include/whirl/prefill_schedule.h, used by the engine
// and by whirl seqtest's GPU gate). Every forward the engine can run ends at a schedule point, a
// resume point is a schedule point, the tail checkpoint is 257..1280 rows before the end, and no
// forward crosses a kept checkpoint.
void testPrefillSchedule() {
    using namespace whirl::sched;
    const std::span<const std::uint32_t> noimg;
    std::uint64_t forwards = 0;
    for (std::size_t n : {1u, 64u, 1023u, 1024u, 1280u, 1281u, 2048u, 2304u, 2305u, 4000u, 4096u, 8232u, 9500u, 30001u, 131072u}) {
        for (std::size_t sys : {0u, 2500u}) {
            for (std::size_t th : {std::size_t{0}, n > 1 ? n - 1 : 0}) {
                if (sys >= n) continue;
                std::vector<std::size_t> pts;  // schedule points (chunk starts) + n
                for (std::size_t pos = 0; pos < n;) {
                    pts.push_back(pos);
                    const std::size_t len = prefillChunkLen(schedNext(n, sys, th, noimg, pos) - pos);
                    CHECK(len >= 1 && len <= prefill_chunk + prefill_merge);
                    pos += len;
                }
                pts.push_back(n);
                for (std::size_t a = 0; a <= n; a += (n > 5000 ? 509 : 1)) {
                    const bool on = std::find(pts.begin(), pts.end(), a) != pts.end();
                    if (on != onSchedule(n, sys, th, noimg, a) || (a < n && schedFloor(n, sys, th, noimg, a) > a)) {
                        CHECK(false);
                        break;
                    }
                }
                for (std::size_t p : pts) CHECK(onSchedule(n, sys, th, noimg, p));
                const std::size_t tail = tailPoint(n, sys, th, noimg);
                CHECK(onSchedule(n, sys, th, noimg, tail) && tail < n);
                if (n >= 4096 && th == 0) CHECK(n - tail >= prefill_merge + 1 && n - tail <= prefill_chunk + prefill_merge);
                for (std::size_t exec : {std::size_t{1024}, std::size_t{2048}, std::size_t{3072}}) {
                    for (std::size_t from : {std::size_t{0}, pts[pts.size() / 2], tail}) {
                        if (from >= n) continue;
                        const std::array<std::size_t, 2> stops = {tail, pts[pts.size() / 3]};
                        const std::vector<std::size_t> e = forwardEnds(n, sys, th, noimg, from, exec, stops);
                        CHECK(!e.empty() && e.back() == n);
                        std::size_t prev = from;
                        for (std::size_t x : e) {
                            forwards += 1;
                            CHECK(x > prev && x - prev <= std::max(exec, prefill_chunk) + prefill_merge);
                            CHECK(onSchedule(n, sys, th, noimg, x));
                            for (std::size_t st : stops) CHECK(!(st > prev && st < x));  // never across a kept checkpoint
                            if (sys > prev && sys < x) CHECK(false);                      // nor across a forced split
                            prev = x;
                        }
                    }
                }
            }
        }
    }
    CHECK(forwards > 1000);
    // no forced splits: chunk starts are the multiples of 1024 below the last chunk
    CHECK(onSchedule(9500, 0, 0, noimg, 8192) && !onSchedule(9500, 0, 0, noimg, 8192 + 64) && tailPoint(9500, 0, 0, noimg) == 9216);
    CHECK(tailPoint(8232, 0, 0, noimg) == 7168);  // 8232 = 7168 + 1064: the tail merges, 8192 is not a chunk start
    CHECK(!onSchedule(8232, 0, 0, noimg, 8192));
    CHECK_EQ(prefillExecFor(2048, 4096), std::size_t{2048});
    // SRV-PP (gfx1151, fill): exec may fill the batch; the forward is capped at the batch (max_rows), so a merged tail
    // that does not fit after 4 chunks runs as its own forward
    CHECK_EQ(prefillExecFor(16384, 4096), std::size_t{3072});  // gfx1201: unchanged
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1201, false), 4096), std::size_t{2048});
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1201, false), 2048), std::size_t{1024});
    // v0252-b4fix (PLAN V1-98): the two lines above are the non-fill form (gfx1201 before v0252-ch4k). Since ch4k the
    // gfx1201 profile fills (prefill_fill_batch) and MoE asks 4096 rows: the product's forward (sched::prefillExec ==
    // prefillExecFor(..., profile.prefill_fill_batch)) is 4096 at batch 4096; dense keeps 2048 (at batch 2048 too, fill).
    // This line said 2048 "unchanged" without the fill flag and failed on 18cd8e1 (got 3072).
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1201, true), 4096, whirl::device::k_profile_gfx1201.prefill_fill_batch), std::size_t{4096});  // gfx1201 MoE (ch4k)
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1201, false), 4096, whirl::device::k_profile_gfx1201.prefill_fill_batch), std::size_t{2048});  // gfx1201 dense
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1201, false), 2048, whirl::device::k_profile_gfx1201.prefill_fill_batch), std::size_t{2048});
    // SRV-PP-DENSE: gfx1151 dense keeps 2-chunk forwards (4096 lost 13% at 128k), MoE fills the batch
    CHECK_EQ(prefillExecDefault(whirl::device::k_profile_gfx1151, false), std::size_t{2048});
    CHECK_EQ(prefillExecDefault(whirl::device::k_profile_gfx1151, true), std::size_t{4096});
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1151, false), 4096, true), std::size_t{2048});
    CHECK_EQ(prefillExecFor(16384, 4096, true), std::size_t{4096});
    CHECK_EQ(prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1151, true), 4096, true), std::size_t{4096});
    CHECK_EQ(prefillExecFor(4096, 1280, true), std::size_t{1024});
    CHECK_EQ(prefillExecFor(4096, 4352, true), std::size_t{4096});
    for (std::size_t n : {std::size_t{4100}, std::size_t{8232}, std::size_t{9500}, std::size_t{32777}, std::size_t{131087}}) {
        for (std::uint32_t mb : {1280u, 2048u, 3000u, 4096u, 4352u, 8192u}) {
            for (bool moe : {false, true}) {
                const std::size_t ex = prefillExecFor(prefillExecDefault(whirl::device::k_profile_gfx1151, moe), mb, true);
                const std::array<std::size_t, 1> st = {tailPoint(n, 0, 0, noimg)};
                const std::vector<std::size_t> e = forwardEnds(n, 0, 0, noimg, 0, ex, st, mb);
                std::size_t prev = 0;
                for (std::size_t x : e) {
                    CHECK(x > prev && x - prev <= mb && onSchedule(n, 0, 0, noimg, x));
                    prev = x;
                }
                CHECK(!e.empty() && e.back() == n);
            }
        }
    }
    // 4096-row forwards, the tail (7168 .. 8232, 1064 rows) after them; without the cap 3 chunks + tail
    CHECK((forwardEnds(8232, 0, 0, noimg, 0, 4096, {}, 4096) == std::vector<std::size_t>{4096, 7168, 8232}));
    CHECK((forwardEnds(8232, 0, 0, noimg, 0, 4096, {}, 4352) == std::vector<std::size_t>{4096, 8232}));
    CHECK((forwardEnds(8232, 0, 0, noimg, 0, 4096, {}) == std::vector<std::size_t>{4096, 8232}));
}

// CLI-SCHED: the forced-split helpers the CLI shares with the engine (sysBoundary / sysSplit /
// imageSplits) and the solo forward ends the CLI runs (soloForwardEnds = forwardEnds + the TAIL-CK stop).
void testCliSchedHelpers() {
    using namespace whirl::sched;
    const std::uint32_t IS = 1, SY = 2, IE = 3, NL = 4, U = 5, VE = 6, IMG = 0x80000000u;
    // system boundary: after the first "<|im_end|>" "\n" followed by "<|im_start|>"
    std::vector<std::uint32_t> t = {IS, SY, NL, 7, 8, IE, NL, 9, IE, NL, IS, U, NL, 10};
    CHECK_EQ(sysBoundary(t, IS, SY, IE, NL), std::size_t{10});  // the "<|im_end|>" "\n" "9" inside is not the end
    t[1] = U;
    CHECK_EQ(sysBoundary(t, IS, SY, IE, NL), std::size_t{0});  // not a system message
    CHECK_EQ(sysBoundary(t, 0xffffffffu, SY, IE, NL), std::size_t{0});
    CHECK_EQ(sysSplit(2500, 9000, 2048), std::size_t{2500});
    CHECK_EQ(sysSplit(2000, 9000, 2048), std::size_t{0});  // shorter than sys_min
    CHECK_EQ(sysSplit(2500, 9000, 0), std::size_t{0});     // off
    CHECK_EQ(sysSplit(9000, 9000, 2048), std::size_t{0});  // not inside the prompt
    // image ends: after the <|vision_end|> that follows a run of image ids, >= ck_min, inside the prompt
    std::vector<std::uint32_t> v(3000, U);
    for (std::size_t i = 100; i < 1200; ++i) v[i] = IMG + static_cast<std::uint32_t>(i);
    v[1200] = VE;
    for (std::size_t i = 1500; i < 1600; ++i) v[i] = IMG + 7;
    const std::vector<std::uint32_t> im = imageSplits(v, IMG, VE, 1024);
    CHECK(im.size() == 2 && im[0] == 1201 && im[1] == 1600);
    CHECK(imageSplits(v, IMG, VE, 1300).size() == 1);
    CHECK(imageSplits(v, IMG, VE, 0).empty());
    // solo forward ends: the cold server forwards with the tail stop (n >= 4096 only)
    const std::span<const std::uint32_t> noimg;
    for (std::size_t n : {1u, 1000u, 2100u, 4000u, 4100u, 8232u, 9500u, 32800u}) {
        for (std::size_t th : {std::size_t{0}, n - 1}) {
            const std::size_t tail = tailPoint(n, 0, th, noimg);
            std::vector<std::size_t> st;
            if (n >= tail_ck_min_default && tail > 0 && tail != th) st.push_back(tail);
            CHECK(soloForwardEnds(n, 0, th, noimg, 0, 2048, tail_ck_min_default) == forwardEnds(n, 0, th, noimg, 0, 2048, st));
            CHECK(soloForwardEnds(n, 0, th, noimg, 0, 2048, 0) == forwardEnds(n, 0, th, noimg, 0, 2048, {}));
        }
    }
    // the lengths whose old CLI forwards (max_batch 4096) were off the schedule now end on it
    CHECK((soloForwardEnds(4100, 0, 0, noimg, 0, 2048, tail_ck_min_default) == std::vector<std::size_t>{2048, 3072, 4100}));
    CHECK((soloForwardEnds(8232, 0, 0, noimg, 0, 2048, tail_ck_min_default) == std::vector<std::size_t>{2048, 4096, 6144, 7168, 8232}));
    CHECK(!onSchedule(4100, 0, 0, noimg, 4096) && !onSchedule(8232, 0, 0, noimg, 8192));
    CHECK_EQ(sys_min_default, 2048u);
    CHECK_EQ(img_split_min_default, 1024u);
    CHECK_EQ(tail_ck_min_default, 4096u);
}

// TAIL-CK regression: run a request sequence with the tail checkpoint on and off (same server
// settings otherwise); every answer equals the greedy reference.
struct TailRun {
    std::vector<std::string> text;
    std::vector<std::uint64_t> cached;
};

// chain: each entry is new content appended to the history (last prompt + its answer), an empty
// entry regenerates the last prompt (chat / agent sessions); else each entry is a whole prompt
TailRun tailSeq(const ServerSetup& su, const std::vector<std::vector<std::uint32_t>>& reqs, bool chain, std::uint32_t gen) {
    TestServer srv(su);
    TailRun out;
    std::vector<std::uint32_t> hist, last;
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        std::vector<std::uint32_t> p = reqs[i];
        if (chain) {
            if (p.empty()) {
                p = last;
            } else {
                std::vector<std::uint32_t> h = hist;
                h.insert(h.end(), p.begin(), p.end());
                p = std::move(h);
            }
        }
        auto r = srv.post("/v1/completions", completionBody(p, gen));
        CHECK_EQ(r.status, 200);
        const auto ref = srv.model().greedyReference(p, gen, true);
        CHECK_EQ(completionText(r), decode(ref));
        out.text.push_back(completionText(r));
        out.cached.push_back(cachedTokens(r));
        last = p;
        hist = p;
        hist.insert(hist.end(), ref.begin(), ref.end());
    }
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
    return out;
}

void checkNoRegression(const char* name, const TailRun& on, const TailRun& off) {
    CHECK_EQ(on.text.size(), off.text.size());
    std::string a, b;
    for (std::size_t i = 0; i < on.text.size() && i < off.text.size(); ++i) {
        CHECK_EQ(on.text[i], off.text[i]);
        CHECK(on.cached[i] >= off.cached[i]);
        a += std::format(" {}", on.cached[i]);
        b += std::format(" {}", off.cached[i]);
    }
    if (g_verbose) std::printf("  %s cached: tail on%s | off%s\n", name, a.c_str(), b.c_str());
}

void testTailCkRegression() {
    for (std::uint32_t np : {1u, 2u}) {
        const std::size_t nck = np == 1 ? 4 : 3;
        // multi-turn chat with a long first message: history + answer + a new message each turn,
        // regenerates of the last turn in between (prompt-end), next turns resume from gen-end
        {
            const std::vector<std::vector<std::uint32_t>> turns = {makePrompt(6000, 601), makePrompt(300, 602), makePrompt(1800, 603),
                                                                   {},                    makePrompt(250, 604), {}};
            const TailRun on = tailSeq(tailSetup(np, nck, true), turns, true, 40);
            const TailRun off = tailSeq(tailSetup(np, nck, false), turns, true, 40);
            checkNoRegression("chat", on, off);
            for (std::size_t i = 1; i < turns.size(); ++i) CHECK_EQ(on.cached[i], off.cached[i]);
            CHECK(on.cached[3] > 0 && on.cached[5] > 0);  // regenerate: prompt-end, nothing to prefill
        }
        // agent session: a long system/tool preamble, then tool outputs of 1.5k..2.5k tokens each turn
        // (every turn takes a tail checkpoint), with a regenerate in the middle
        {
            std::vector<std::vector<std::uint32_t>> turns = {makePrompt(5000, 611)};
            for (std::uint64_t k = 0; k < 6; ++k) turns.push_back(makePrompt(static_cast<std::uint32_t>(1500 + 200 * k), 612 + k));
            turns.insert(turns.begin() + 4, std::vector<std::uint32_t>{});
            const TailRun on = tailSeq(tailSetup(np, nck, true), turns, true, 48);
            const TailRun off = tailSeq(tailSetup(np, nck, false), turns, true, 48);
            checkNoRegression("agent", on, off);
            for (std::size_t i = 1; i < turns.size(); ++i) CHECK_EQ(on.cached[i], off.cached[i]);
        }
        // regenerate of one long prompt (prompt-end each time), then another question about the same
        // document, then the first again: prompt-end reuse unchanged, the new question resumes at the tail
        {
            const auto doc = makePrompt(8000, 621);
            const auto q1 = makePrompt(8120, 622, doc), q2 = makePrompt(8200, 623, doc);
            const std::vector<std::vector<std::uint32_t>> reqs = {q1, q1, q1, q2, q1};
            const TailRun on = tailSeq(tailSetup(np, nck, true), reqs, false, 40);
            const TailRun off = tailSeq(tailSetup(np, nck, false), reqs, false, 40);
            // (q1 again after q2: with -np >= 2 and the tail off, q2 went to a free slot and q1's slot
            // kept its prompt-end; with the tail on, q2 resumes in q1's slot and q1 again resumes at
            // the tail: up to 1280 tokens to prefill there, against q2's whole document saved)
            const TailRun on_c{{on.text.begin(), on.text.begin() + 4}, {on.cached.begin(), on.cached.begin() + 4}};
            const TailRun off_c{{off.text.begin(), off.text.begin() + 4}, {off.cached.begin(), off.cached.begin() + 4}};
            checkNoRegression("regenerate", on_c, off_c);
            CHECK_EQ(on.text[4], off.text[4]);
            CHECK_EQ(on.cached[1], q1.size());
            CHECK_EQ(on.cached[2], q1.size());
            CHECK_EQ(on.cached[3], coldTail(q1.size()));  // tail off: 0
            CHECK(on.cached[4] >= coldTail(q1.size()));
            if (np == 1) CHECK_EQ(on.cached[4], off.cached[4]);
            CHECK(on.cached[3] + on.cached[4] >= off.cached[3] + off.cached[4]);
            if (g_verbose) std::printf("  regenerate q1 after q2: cached tail on %llu | off %llu\n", (unsigned long long)on.cached[4],
                                       (unsigned long long)off.cached[4]);
        }
    }
}

// --draft dflash: no MTP block, DFlash2 drafts (mock drafter: the true continuation from the
// context row before the anchor, wrong with probability dfl_miss)
ServerSetup dflashSetup(bool ngram) {
    ServerSetup su = baseSetup(false);
    su.mc.dflash = true;
    su.eo.use_dflash = true;
    su.eo.ngram = ngram;
    return su;
}

// v0252-dspine-p3 (PLAN V1-151 U13, dspine_greedy): a DSpine-like drafter (block 16, block-causal: a block of width w runs
// w + 1 rows) on the --draft dflash / dspine engine path. Correctness check of speculative verification, not a mode-quality
// bar: with greedy verification the output equals the plain decode (the mock's greedy reference) whatever the drafts are,
// right or wrong. Also: the engine always passes the drafter a width (never 0 = "whole block", never above
// dflashMaxDrafts()), so a DSpine drafter never runs rows nobody verifies.
void testDSpineGreedy() {
    for (double miss : {0.0, 0.3}) {
        ServerSetup su = dflashSetup(false);
        su.mc.dfl_block = 16;
        su.mc.dfl_causal = true;
        su.mc.dfl_miss = miss;
        TestServer srv(su);
        for (std::uint32_t n : {5u, 300u, 1500u}) {
            const auto p = makePrompt(n, 70 + n);
            const auto ref = srv.model().greedyReference(p, 120, true);
            auto r = srv.post("/v1/completions", completionBody(p, 120, n == 300));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(n == 300 ? streamText(r, false) : completionText(r), decode(ref));
        }
        const Engine::Stats st = srv.engine().stats();
        CHECK(st.dfl_cycles > 0);
        CHECK(st.dfl_drafted > 0);
        if (miss == 0.0) CHECK(st.dfl_accepted * 10 >= st.dfl_drafted * 9);
        if (miss > 0) CHECK(st.dfl_accepted > 0 && st.dfl_accepted < st.dfl_drafted);
        CHECK(srv.model().dflBlocks() > 0);
        CHECK_EQ(srv.model().dflWidthZero(), 0u);
        CHECK_EQ(srv.model().dflWidthOver(), 0u);
        CHECK(srv.model().dflWidthMax() >= 1 && srv.model().dflWidthMax() <= 15);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().dflBad(), 0u);
        CHECK_EQ(srv.model().dflStale(), 0u);
    }
}

// v0252-dspine-p7 (PLAN V1-153, dspine_width_cap): WHIRL_DFLASH_WIDTH=N (EngineOptions::dfl_width) caps the drafts per cycle,
// so a DSpine drafter runs at most N + 1 rows and the verify at most N + 1 rows. Correctness check of speculative
// verification, not a mode-quality bar: the output equals the plain decode (the mock's greedy reference) at every width.
void testDSpineWidthCap() {
    for (std::uint32_t cap : {1u, 4u, 8u, 15u, 40u}) {
        for (double miss : {0.0, 0.3}) {
            ServerSetup su = dflashSetup(false);
            su.mc.dfl_block = 16;
            su.mc.dfl_causal = true;
            su.mc.dfl_miss = miss;
            su.eo.dfl_width = cap;
            TestServer srv(su);
            for (std::uint32_t n : {5u, 700u}) {
                const auto p = makePrompt(n, 90 + n + cap);
                const auto ref = srv.model().greedyReference(p, 100, true);
                auto r = srv.post("/v1/completions", completionBody(p, 100, n == 700));
                CHECK_EQ(r.status, 200);
                CHECK_EQ(n == 700 ? streamText(r, false) : completionText(r), decode(ref));
            }
            const Engine::Stats st = srv.engine().stats();
            const std::uint32_t eff = std::min(cap, 15u);  // block 16: at most 15 drafts whatever the cap
            CHECK(st.dfl_cycles > 0);
            CHECK(st.dfl_drafted <= st.dfl_cycles * eff);
            CHECK_EQ(srv.model().dflWidthZero(), 0u);
            CHECK_EQ(srv.model().dflWidthOver(), 0u);
            CHECK(srv.model().dflWidthMax() >= 1 && srv.model().dflWidthMax() <= eff);
            if (miss == 0.0) CHECK_EQ(srv.model().dflWidthMax(), eff);  // the cap is reached (room for a whole block)
            CHECK_EQ(srv.model().poison(), 0u);
            CHECK_EQ(srv.model().dflBad(), 0u);
        }
    }
}

// v0252-dspine-p7 (PLAN V1-153, dspine_width_auto): WHIRL_DFLASH_WIDTH=auto (EngineOptions::dfl_width_auto) picks each
// slot's drafts per cycle with spec::pickDrafts on its DFlash acceptance and the measured DFlash cycle times.
// (a) the rule itself on DSpine-like numbers: acceptance 0.8 per position; a cycle cost that doubles from 1 to 15 drafts
//     picks a middle width, a flat cost picks the whole block, a steep one a short width.
// (b) the engine: output equals the plain decode (greedy reference) - a correctness check of speculative verification, not a
//     mode-quality bar - and every width stays in 1 .. 15.
void testDSpineWidthAuto() {
    {
        qwen35::DraftAccept acc;
        for (auto& a : acc.alpha) a = 0.8f;
        const qwen35::DraftAccept* accs[1] = {&acc};
        auto pickWith = [&](float slope) {
            qwen35::DraftTiming tm;
            for (std::uint32_t w = 1; w <= 15; ++w) tm.update(w, 80.0f + slope * static_cast<float>(w));
            return qwen35::pickDrafts(accs, tm, 15, 0, 0);
        };
        const std::uint32_t mid = pickWith(84.0f / 15.0f), flat = pickWith(0.0f), steep = pickWith(40.0f);
        CHECK(mid >= 5 && mid <= 10);
        CHECK_EQ(flat, 15u);
        CHECK(steep >= 1 && steep < mid);
        if (g_verbose) std::printf("  dspine_width_auto: picks mid %u flat %u steep %u\n", mid, flat, steep);
    }
    // v0252-dspine-p8: spec::dflashWidth = the auto width. A full acceptance is censored (the run may go on past the
    // width), so it widens instead of trusting pickDrafts' never-observed positions: first DFlash cycle of a request ->
    // min(max, 8); a cycle that accepted all of its w >= 4 offered drafts -> min(max, 2 w); otherwise pickDrafts unchanged
    // (scratch/v0252_dspine/p8/sim_rule2.txt: rule g2s8m4).
    {
        qwen35::DraftAccept acc;
        for (auto& a : acc.alpha) a = 0.8f;
        const qwen35::DraftAccept* accs[1] = {&acc};
        qwen35::DraftTiming tm;
        for (std::uint32_t w = 1; w <= 15; ++w) tm.update(w, 63.0f + 6.3f * static_cast<float>(w + 1));
        const std::uint32_t base = qwen35::pickDrafts(accs, tm, 15, 5, 6);
        CHECK(base >= 2 && base <= 10);
        // first cycle: 8, capped by the slot's room; no timing needed
        qwen35::DraftTiming empty;
        CHECK_EQ(qwen35::dflashWidth(accs, empty, 15, 0, 0, 0, 0), 8u);
        CHECK_EQ(qwen35::dflashWidth(accs, empty, 5, 0, 0, 0, 0), 5u);
        CHECK_EQ(qwen35::dflashWidth(accs, empty, 1, 0, 0, 0, 0), 1u);
        // full acceptance of >= 4 drafts: double, up to max
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 4, 4, 4), 8u);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 6, 6, 6), 12u);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 8, 8, 8), 15u);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 15, 15, 15), 15u);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 10, 5, 8, 8, 8), 10u);
        // short full acceptance (< 4), a miss, or no DFlash drafts last cycle: pickDrafts as is
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 6, 3, 3), base);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 6, 12, 11), base);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 6, 0, 0), base);
        CHECK_EQ(qwen35::dflashWidth(accs, tm, 15, 5, 6, 8, 0), base);
        // every draft accepted from the first cycle: 8 -> 15 and it stays at 15
        qwen35::DraftAccept all;
        const qwen35::DraftAccept* accs_all[1] = {&all};
        std::uint32_t w = 0, prev = 0, last = 0, last_acc = 0;
        std::vector<std::uint32_t> seq;
        for (std::uint32_t c = 0; c < 12; ++c) {
            w = qwen35::dflashWidth(accs_all, tm, 15, c, prev, last, last_acc);
            seq.push_back(w);
            all.update(w, w);
            prev = last = last_acc = w;
        }
        CHECK_EQ(seq[0], 8u);
        CHECK_EQ(seq[1], 15u);
        for (std::size_t i = 1; i < seq.size(); ++i) CHECK_EQ(seq[i], 15u);
    }
    // v0252-dspine-p8b: the n-gram / DFlash arbitration under auto (job 9840, repeated word: auto 28.5 tok/s at 1.12 drafts per
    // cycle, 100 % acceptance - n-gram cycles of one draft won every cycle and the DFlash state never moved again).
    // Cause: the warm-up's single DFlash cycle at width 8 (125 ms) is the only dtiming point, so the default one-point prior
    // (slope 0.12, floor 0.25) prices a 1-draft cycle at 31 ms (measured ~75), and the DFlash alternative was scored at
    // round(dfl_nd) (~14 after one cycle) with the untrained acceptance. Fix: auto's DFlash timing uses the measured line's
    // relative slope (63 + 6.3 rows ms: 0.05 per draft at width 8) and the alternative is scored at the width auto will
    // verify, with a full acceptance counted as at least that run again (dflashAltTokens).
    {
        qwen35::DraftTiming d_def;
        d_def.update(8, 125.0f);
        qwen35::DraftTiming d_auto = qwen35::dflashTiming(true);
        d_auto.update(8, 125.0f);
        CHECK(*d_def.estimate(1) < 0.3f * 125.0f);   // the trap: 31 ms
        CHECK(*d_auto.estimate(1) > 0.6f * 125.0f);  // ~81 ms (the line: 75.6)
        CHECK(*d_auto.estimate(15) < 1.45f * 125.0f && *d_auto.estimate(15) > 1.25f * 125.0f);  // ~169 ms (the line: 163.8)
        CHECK_EQ(qwen35::dflashTiming(false).prior_slope, qwen35::DraftTiming{}.prior_slope);  // default unchanged
        qwen35::DraftAccept fresh;
        CHECK_EQ(qwen35::dflashAltTokens(fresh, 8, 0, 0), fresh.expected(8));  // no DFlash cycle yet: the model
        CHECK_EQ(qwen35::dflashAltTokens(fresh, 15, 8, 3), fresh.expected(15));  // a miss: the model
        CHECK_EQ(qwen35::dflashAltTokens(fresh, 15, 8, 8), 9.0f);  // 8 of 8 accepted: at least 9 tokens again
        CHECK_EQ(qwen35::dflashAltTokens(fresh, 4, 8, 8), 5.0f);   // capped by the width verified
        CHECK_EQ(qwen35::dflashAltTokens(fresh, 15, 3, 3), fresh.expected(15));  // short full acceptance: the model
        qwen35::NgramPolicy ng;
        ng.verify_slope = 0.12f;  // the 8060S dense prior (mtpDefaults)
        ng.reset();
        // request start (cycle 0, width 8, fresh acceptance) against a one-draft n-gram proposal, short match (bucket 0)
        const float alt_def = fresh.expected(15) / *d_def.estimate(15);  // the old score: round(dfl_nd) = 15
        const float alt_auto = qwen35::dflashAltTokens(fresh, 8, 0, 0) / *d_auto.estimate(8);
        CHECK(ng.choose(15, 3, alt_def, d_def) > 0u);  // the measured trap: n-gram wins
        CHECK_EQ(ng.choose(15, 3, alt_auto, d_auto), 0u);  // DFlash
        // after a fully accepted DFlash cycle of 8 (auto widens to 15), even a long n-gram match (bucket 2) loses
        const float alt_full = qwen35::dflashAltTokens(fresh, 15, 8, 8) / *d_auto.estimate(15);
        CHECK_EQ(ng.choose(15, 30, alt_full, d_auto), 0u);
    }
    // v0252-dspine-p8b: also with n-gram drafts on (the shipped setting; they compete with DFlash every cycle)
    for (const bool ngram : {false, true})
    for (double miss : {0.0, 0.3}) {
        ServerSetup su = dflashSetup(ngram);
        su.mc.dfl_block = 16;
        su.mc.dfl_causal = true;
        su.mc.dfl_miss = miss;
        su.eo.dfl_width_auto = true;
        TestServer srv(su);
        for (std::uint32_t n : {5u, 700u, 1500u}) {
            const auto p = makePrompt(n, 130 + n);
            const auto ref = srv.model().greedyReference(p, 120, true);
            auto r = srv.post("/v1/completions", completionBody(p, 120, n == 700));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(n == 700 ? streamText(r, false) : completionText(r), decode(ref));
        }
        const Engine::Stats st = srv.engine().stats();
        CHECK(st.dfl_cycles > 0);
        CHECK(st.dfl_drafted > 0);
        CHECK_EQ(srv.model().dflWidthZero(), 0u);
        CHECK_EQ(srv.model().dflWidthOver(), 0u);
        CHECK(srv.model().dflWidthMax() >= 1 && srv.model().dflWidthMax() <= 15);
        // v0252-dspine-p8: without wrong drafts every draft is accepted, so the width reaches the whole block
        if (miss == 0.0) CHECK_EQ(srv.model().dflWidthMax(), 15u);
        // p8b: and DFlash drafts carry most of the 3 x 120 generated tokens (job 9840: one-draft n-gram cycles took them all)
        if (miss == 0.0) CHECK(st.dfl_accepted >= 240);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().dflBad(), 0u);
        CHECK_EQ(srv.model().dflStale(), 0u);
    }
}

// DFlash2 drafts: outputs == the greedy reference, the drafter context only ever holds the
// sequence's own rows, drafts are used and mostly accepted
void testDFlashGreedy() {
    for (double miss : {0.0, 0.3}) {
        ServerSetup su = dflashSetup(false);
        su.mc.dfl_miss = miss;
        TestServer srv(su);
        for (std::uint32_t n : {5u, 300u, 1500u, 5000u}) {
            const auto p = makePrompt(n, 40 + n);
            const auto ref = srv.model().greedyReference(p, 120, true);
            auto r = srv.post("/v1/completions", completionBody(p, 120, n == 300));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(n == 300 ? streamText(r, false) : completionText(r), decode(ref));
        }
        const Engine::Stats st = srv.engine().stats();
        CHECK(st.dfl_cycles > 0);
        CHECK(st.dfl_drafted > 0);
        // without wrong drafts every draft of a block is accepted (up to the max_tokens budget)
        if (miss == 0.0) CHECK(st.dfl_accepted * 10 >= st.dfl_drafted * 9);
        // the context follows every cycle (no cold slot): DFlash2 drafts carry most of the
        // 4 x 120 generated tokens
        if (miss == 0.0) CHECK(st.dfl_accepted >= 300);
        CHECK_EQ(st.dfl_cold, 0u);
        if (miss > 0) CHECK(st.dfl_accepted > 0 && st.dfl_accepted < st.dfl_drafted);
        CHECK_EQ(st.dfl_gap, 0u);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().dflBad(), 0u);
        CHECK_EQ(srv.model().dflStale(), 0u);
    }
    // sampling (temperature > 0): a deterministic draft is accepted iff it is the sampled token,
    // so a seeded request gives the same text with and without DFlash2 drafts
    {
        TestServer a(dflashSetup(false));
        ServerSetup su_plain = baseSetup(false);
        su_plain.eo.ngram = false;
        TestServer b(su_plain);
        const auto p = makePrompt(400, 77);
        const std::string body = std::format("{{\"prompt\":{},\"max_tokens\":60,\"temperature\":0.8,\"seed\":5,\"ignore_eos\":true}}", idsJson(p));
        auto ra = a.post("/v1/completions", body);
        auto rb = b.post("/v1/completions", body);
        CHECK_EQ(ra.status, 200);
        CHECK_EQ(completionText(ra), completionText(rb));
        CHECK(a.engine().stats().dfl_cycles > 0);
    }
}

// fast mode's relaxacc relaxes MTP drafts only: DFlash2 drafts keep exact acceptance even with the
// item on in the engine (whirl-server also turns it off for --draft dflash), so the output is the
// greedy reference whatever the drafter proposes
void testDFlashRelaxExact() {
    // FR-DFL P2-3: the wrong drafts must be ones relaxacc WOULD keep (random tokens never fell inside
    // its top-k / alpha window, so applying relaxacc to DFlash2 drafts went unnoticed): runner_up makes
    // every wrong draft the row's second-best token at p / p_max = 0.26 >= alpha 0.1
    for (bool runner_up : {false, true}) {
        ServerSetup su = dflashSetup(false);
        su.mc.dfl_miss = 0.3;
        su.mc.dfl_miss_runner_up = runner_up;
        su.eo.relax.on = true;
        TestServer srv(su);
        g_log.clear();
        for (std::uint32_t n : {7u, 600u}) {
            const auto p = makePrompt(n, 90 + n);
            const auto ref = srv.model().greedyReference(p, 100, true);
            auto r = srv.post("/v1/completions", completionBody(p, 100, false));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(completionText(r), decode(ref));
        }
        const Engine::Stats st = srv.engine().stats();
        CHECK(st.dfl_cycles > 0 && st.dfl_accepted > 0 && st.dfl_accepted < st.dfl_drafted);
        CHECK_EQ(srv.model().dflBad(), 0u);
        // the per-request relaxacc log (written when each request finishes)
        for (int i = 0; i < 500 && g_log.count("relaxacc: ") < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK_EQ(g_log.count("relaxacc: 0 of"), 2u);  // the per-request log: no draft kept by the relaxed rule
    }
    // sampling: relaxacc's typical acceptance must not touch DFlash2 drafts either (seeded text ==
    // plain decoding of the same seed)
    {
        ServerSetup su = dflashSetup(false);
        su.mc.dfl_miss = 0.3;
        su.mc.dfl_miss_runner_up = true;
        su.eo.relax.on = true;
        TestServer a(su);
        ServerSetup su_plain = baseSetup(false);
        su_plain.eo.ngram = false;
        TestServer b(su_plain);
        const auto p = makePrompt(400, 78);
        const std::string body = std::format("{{\"prompt\":{},\"max_tokens\":60,\"temperature\":0.8,\"seed\":9,\"ignore_eos\":true}}", idsJson(p));
        auto ra = a.post("/v1/completions", body);
        auto rb = b.post("/v1/completions", body);
        CHECK_EQ(ra.status, 200);
        CHECK_EQ(completionText(ra), completionText(rb));
        CHECK(a.engine().stats().dfl_cycles > 0);
    }
}

// arch025-mutgap2 (mutant e2-accept-rk): relaxacc must really relax MTP drafts in the engine. A wrong MTP draft is the
// row's runner-up (p / p_max 0.26, rank 1: inside top-4 / alpha 0.1), so the relaxed rule keeps it and the text leaves
// the greedy reference; with relaxacc off the same drafts are rejected and the text is the reference. The rows the
// acceptor reads are the cycle's top-k rows (stride k = Engine::Cycle::rk): reading them with stride 0 keeps nothing.
void testRelaxMtpRunnerUp() {
    const auto p = makePrompt(300, 931);
    constexpr std::uint32_t G = 200;
    for (bool relax : {false, true}) {
        ServerSetup su = baseSetup();
        su.mc.mtp_miss_runner_up = true;
        su.mc.draft_miss = 0.4;
        su.eo.ngram = false;
        su.eo.relax.on = relax;
        TestServer srv(su);
        g_log.clear();
        const auto ref = srv.model().greedyReference(p, G, true);
        auto r = srv.post("/v1/completions", completionBody(p, G));
        CHECK_EQ(r.status, 200);
        for (int i = 0; i < 500 && g_log.count("MTP: drafted") < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!relax) {
            CHECK_EQ(completionText(r), decode(ref));
            CHECK_EQ(g_log.count("relaxacc: "), 0u);
        } else {
            for (int i = 0; i < 500 && g_log.count("relaxacc: ") < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            CHECK_EQ(g_log.count("relaxacc: "), 1u);
            CHECK_EQ(g_log.count("relaxacc: 0 of"), 0u);  // some drafts were kept by the relaxed rule (not the exact one)
            // a kept runner-up is not the argmax: the text is no longer the greedy reference
            CHECK(completionText(r) != decode(ref));
        }
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// v0252-f1 (relaxacc one-pass check, DISCOVERY F1): with a model that supports it (MockConfig::relax_rank, like the real
// model with argmax_rank_rows_to), greedy relaxacc requests never call topkRows: the verify itself writes each MTP draft's
// full-row rank / row max / logit and the acceptor reads that layout. The mock's rows have no tie at the K-th place, so
// the text equals the topk_rows path's. Concurrent slots: every slot's rows are found (mask bit = the slot's verify
// segment; a slot outside the mask reads rank INT32_MAX and keeps no relaxed draft). Sampled requests keep topkRows.
void testRelaxOnePass() {
    const auto p = makePrompt(300, 931);
    constexpr std::uint32_t G = 200;
    std::string text[2];
    std::uint64_t topk[2] = {0, 0}, rankv[2] = {0, 0};
    for (int one : {0, 1}) {
        ServerSetup su = baseSetup();
        su.mc.mtp_miss_runner_up = true;
        su.mc.draft_miss = 0.4;
        su.mc.relax_rank = one == 1;
        su.eo.ngram = false;
        su.eo.relax.on = true;
        TestServer srv(su);
        g_log.clear();
        auto r = srv.post("/v1/completions", completionBody(p, G));
        CHECK_EQ(r.status, 200);
        text[one] = completionText(r);
        for (int i = 0; i < 500 && g_log.count("relaxacc: ") < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK_EQ(g_log.count("relaxacc: "), 1u);
        CHECK_EQ(g_log.count("relaxacc: 0 of"), 0u);  // the relaxed rule kept runner-up drafts on both paths
        topk[one] = srv.model().topkCalls();
        rankv[one] = srv.model().rankVerifies();
        CHECK_EQ(srv.model().poison(), 0u);
    }
    CHECK_EQ(text[0], text[1]);
    CHECK(topk[0] > 0 && rankv[0] == 0);   // the model without the one-pass kernel: topk_rows, as v0.2.5.1
    CHECK(topk[1] == 0 && rankv[1] > 0);   // one pass: no topk_rows launch for greedy relaxacc
    // several greedy slots in one verify batch
    {
        ServerSetup su = baseSetup();
        su.mc.mtp_miss_runner_up = true;
        su.mc.draft_miss = 0.4;
        su.mc.relax_rank = true;
        su.mc.cycle_us = 2000;  // slow cycles: the requests share verify batches
        su.eo.ngram = false;
        su.eo.relax.on = true;
        TestServer srv(su);
        g_log.clear();
        std::vector<std::thread> th;
        std::vector<int> st(3, 0);
        for (int i = 0; i < 3; ++i)
            th.emplace_back([&, i] { st[i] = srv.post("/v1/completions", completionBody(makePrompt(200 + 50 * i, 960 + i), 150)).status; });
        for (auto& t : th) t.join();
        for (int i = 0; i < 3; ++i) CHECK_EQ(st[i], 200);
        for (int i = 0; i < 500 && g_log.count("relaxacc: ") < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK_EQ(g_log.count("relaxacc: "), 3u);
        CHECK_EQ(g_log.count("relaxacc: 0 of"), 0u);  // every slot found its rows
        CHECK(srv.model().topkCalls() == 0 && srv.model().rankVerifies() > 0);
        CHECK(srv.model().maxSegDrafts() > 0);
        CHECK_EQ(srv.model().poison(), 0u);
    }
    // a sampled request (temperature > 0: typical acceptance) still prepares its rows with topkRows
    {
        ServerSetup su = baseSetup();
        su.mc.relax_rank = true;
        su.eo.ngram = false;
        su.eo.relax.on = true;
        TestServer srv(su);
        const std::string body = std::format("{{\"prompt\":{},\"max_tokens\":40,\"temperature\":0.8,\"seed\":3,\"ignore_eos\":true}}", idsJson(p));
        auto r = srv.post("/v1/completions", body);
        CHECK_EQ(r.status, 200);
        CHECK(srv.model().topkCalls() > 0 && srv.model().rankVerifies() == 0);
    }
}

// arch025-mutgap2 (mutant e2-verify-rows): a verify of more rows than the DFlash2 capture holds. The capture keeps the
// last dfl_cap_rows rows of the verify batch; with two slots decoding a full block each (2 x 8 rows) against a capture of
// 12 rows, the first slot's kept rows lie before the capture (a gap, counted, the run restarts), the second slot's rows are
// ingested from the capture row that holds them. Rows are located from the verify's row count (run_rows - captured): with
// a wrong count the ingest takes another slot's rows (dflBad) and no gap is seen.
void testDFlashShortCapture() {
    ServerSetup su = dflashSetup(false);
    su.mc.dfl_cap_rows = 12;
    su.mc.dfl_miss = 0.0;
    su.mc.cycle_us = 3000;
    su.eo.dfl_warm = 1;
    TestServer srv(su);
    std::vector<std::vector<std::uint32_t>> ps;
    for (std::uint32_t i = 0; i < 2; ++i) ps.push_back(makePrompt(6, 940 + i));  // prefill fits the capture
    std::vector<std::string> got(2);
    std::vector<std::thread> th;
    for (std::size_t i = 0; i < ps.size(); ++i)
        th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(ps[i], 200))); });
    for (auto& t : th) t.join();
    for (std::size_t i = 0; i < ps.size(); ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(ps[i], 200, true)));
    const Engine::Stats st = srv.engine().stats();
    CHECK(st.dfl_drafted > 0);
    CHECK(st.dfl_gap > 0);  // 16 verify rows against a 12-row capture: the rows before it are a gap
    CHECK_EQ(srv.model().dflBad(), 0u);
    CHECK_EQ(srv.model().dflStale(), 0u);
    CHECK_EQ(srv.model().poison(), 0u);
}

// n-gram and DFlash2 drafts in the same requests (a repetitive toy model: the output cycles, so
// n-gram matches appear and the cost model switches between the two); several slots at once
void testDFlashNgram() {
    ServerSetup su = dflashSetup(true);
    su.mc.markov = 24;
    su.mc.dfl_miss = 0.5;
    su.eo.trace_nd = true;
    TestServer srv(su);
    g_log.clear();
    std::vector<std::vector<std::uint32_t>> prompts;
    for (std::uint32_t i = 0; i < 6; ++i) prompts.push_back(makePrompt(300 + 211 * i, 500 + i));
    std::vector<std::string> got(prompts.size());
    std::vector<std::thread> th;
    for (std::size_t i = 0; i < prompts.size(); ++i)
        th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(prompts[i], 300))); });
    for (auto& t : th) t.join();
    for (std::size_t i = 0; i < prompts.size(); ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(prompts[i], 300, true)));
    const Engine::Stats st = srv.engine().stats();
    CHECK(st.dfl_cycles > 0);
    // cycles with n-gram drafts and cycles with DFlash2 drafts both occurred
    const std::size_t cyc = g_log.count("trace | cycle");
    CHECK(cyc > 0 && g_log.count("| n-gram 0 |") < cyc);
    CHECK(g_log.count("| dflash 0 |") < cyc);
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().dflBad(), 0u);
    CHECK_EQ(srv.model().dflStale(), 0u);
}

// rollback and restore: prefix reuse in the same slot keeps the drafter rows below the reused
// length (rows past it go), a shared prefix checkpoint / host tier restore brings no drafter rows
// (the slot warms up again); every output still equals the cold reference
void testDFlashRollback() {
    ServerSetup su = dflashSetup(false);
    su.mc.parallel = 2;
    su.eo.dfl_warm = 32;
    TestServer srv(su);
    // multi-turn in one slot: turn 2 = turn 1 + output + new text; then a branch that rewinds into turn 1
    const auto p1 = makePrompt(2500, 61);
    auto r1 = srv.post("/v1/completions", completionBody(p1, 80));
    const auto o1 = srv.model().greedyReference(p1, 80, true);
    CHECK_EQ(completionText(r1), decode(o1));
    std::vector<std::uint32_t> p2 = p1;
    p2.insert(p2.end(), o1.begin(), o1.end());
    const auto p2b = makePrompt(static_cast<std::uint32_t>(p2.size() + 300), 62, p2);
    auto r2 = srv.post("/v1/completions", completionBody(p2b, 80));
    CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2b, 80, true)));
    CHECK(cachedTokens(r2) >= p1.size());
    const std::vector<std::uint32_t> p3(p1.begin(), p1.begin() + 1800);
    const auto p3b = makePrompt(2100, 63, p3);
    auto r3 = srv.post("/v1/completions", completionBody(p3b, 80));
    CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(p3b, 80, true)));
    // the same long system prompt from several requests: shared prefix checkpoints
    const auto sys = makePrompt(3000, 64);
    std::vector<std::string> got(3);
    std::vector<std::vector<std::uint32_t>> ps;
    for (std::uint32_t i = 0; i < 3; ++i) ps.push_back(makePrompt(3000 + 100 + 50 * i, 70 + i, sys));
    for (std::uint32_t i = 0; i < 3; ++i) got[i] = completionText(srv.post("/v1/completions", completionBody(ps[i], 60)));
    for (std::uint32_t i = 0; i < 3; ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(ps[i], 60, true)));
    const Engine::Stats st = srv.engine().stats();
    CHECK(st.spe_hits >= 1);
    CHECK(st.dfl_cycles > 0);
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().dflBad(), 0u);
    CHECK_EQ(srv.model().dflStale(), 0u);
    {
        // a shared checkpoint brings no drafter rows: with a warm-up longer than the new text the
        // slot verifies without DFlash2 drafts (cold cycles) and still matches the reference
        ServerSetup sw = dflashSetup(false);
        sw.eo.dfl_warm = 2000;  // the shared checkpoint is @2048, ~1150 rows follow it
        TestServer w(sw);
        std::vector<std::string> g(3);
        for (std::uint32_t i = 0; i < 3; ++i) g[i] = completionText(w.post("/v1/completions", completionBody(ps[i], 60)));
        for (std::uint32_t i = 0; i < 3; ++i) CHECK_EQ(g[i], decode(w.model().greedyReference(ps[i], 60, true)));
        CHECK(w.engine().stats().spe_hits >= 1);
        CHECK(w.engine().stats().dfl_cold > 0);
        CHECK_EQ(w.model().dflStale(), 0u);
    }
}

// FR-DFL P3-3: prefix reuse into a slot whose context ring was overwritten long ago (ring 512, the
// slot ran to ~3060, the next request reuses 2048 positions): no context row below the reuse point
// survives, so the slot restarts cold at the reuse point (warm-up counted in dfl_cold) instead of
// drafting at once against rows the ring no longer holds (dflHoles: a draft missing one of the
// warm rows before it). Outputs equal the reference either way.
void testDFlashTrimRing() {
    ServerSetup su = dflashSetup(false);
    su.mc.parallel = 1;
    su.eo.tail_ck_min = 2048;
    su.eo.n_ck = 4;
    su.mc.dfl_ring = 512;
    su.mc.dfl_need_ctx = 400;
    su.eo.dfl_warm = 400;
    TestServer srv(su);
    const auto p1 = makePrompt(3000, 81);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p1, 60))), decode(srv.model().greedyReference(p1, 60, true)));
    const Engine::Stats s1 = srv.engine().stats();
    CHECK_EQ(srv.model().dflHoles(), 0u);
    // (TAIL-CK: p1's slot checkpoint at the start of its last schedule chunk, 2048)
    const std::vector<std::uint32_t> pre(p1.begin(), p1.begin() + 2100);
    const auto p2 = makePrompt(2130, 82, pre);
    auto r2 = srv.post("/v1/completions", completionBody(p2, 60));
    CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2, 60, true)));
    const std::uint64_t reused = cachedTokens(r2);
    CHECK(reused >= 1024 && reused <= 2100);
    const Engine::Stats s2 = srv.engine().stats();
    CHECK_EQ(srv.model().dflHoles(), 0u);       // never drafted against rows the ring lost
    CHECK(s2.dfl_cold > s1.dfl_cold);           // the warm-up after the reset is counted
    CHECK_EQ(srv.model().dflBad(), 0u);
    CHECK_EQ(srv.model().dflStale(), 0u);
    CHECK_EQ(srv.model().poison(), 0u);
}

// host tier restore with DFlash2: the restored session has KV and state but no drafter rows (reset
// at the restore point); outputs equal the reference and no stale row reaches a draft
void testDFlashTier() {
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_dflash_ssd").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = dflashSetup(false);
    su.mc.parallel = 1;  // B runs in A's slot: its drafter rows must not survive A's restore
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    const auto pa = makePrompt(3000, 601);
    const auto pb = makePrompt(3200, 602);
    {
        TestServer srv(su);
        g_log.clear();
        const auto outa = srv.model().greedyReference(pa, 40, true);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
        std::vector<std::uint32_t> pa2 = pa;
        pa2.insert(pa2.end(), outa.begin(), outa.end());
        pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 603, pa2);
        auto r3 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(srv.tierStats().restores_ram >= 1);
        CHECK(srv.engine().stats().dfl_cycles > 0);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().dflBad(), 0u);
        CHECK_EQ(srv.model().dflStale(), 0u);
    }
    std::filesystem::remove_all(dir, ec);
}

// concurrent requests (more than slots): every output equals its reference
void testConcurrency(std::uint32_t parallel, std::uint32_t n_req, bool mtp, double floor_tps = 0, std::uint32_t slot_drafts = 0) {
    ServerSetup su = baseSetup(mtp);
    su.eo.decode_min_tps = floor_tps;
    su.eo.slot_drafts = slot_drafts;
    su.mc.parallel = parallel;
    su.mc.pool_tokens = 131072;
    TestServer srv(su);
    std::vector<std::vector<std::uint32_t>> prompts;
    for (std::uint32_t i = 0; i < n_req; ++i) prompts.push_back(makePrompt(200 + 377 * i % 2500, 100 + i));
    std::vector<std::string> got(n_req);
    std::vector<std::thread> th;
    for (std::uint32_t i = 0; i < n_req; ++i)
        th.emplace_back([&, i] {
            const bool stream = i % 3 == 0;
            auto r = srv.post("/v1/completions", completionBody(prompts[i], 64, stream));
            got[i] = stream ? streamText(r, false) : completionText(r);
        });
    for (auto& t : th) t.join();
    std::uint32_t ok = 0;
    for (std::uint32_t i = 0; i < n_req; ++i)
        if (got[i] == decode(srv.model().greedyReference(prompts[i], 64, true))) ++ok;
    CHECK_EQ(ok, n_req);
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
    const auto h = srv.get("/health");
    CHECK(h.body.find("\"busy\":false") != std::string::npos);
}

// v0252-btl (PLAN V1-50): a request that finishes its prefill joins the next decode cycle while the slots already decoding
// still carry the pend rows their last verify kept (acc + 1 each, sized by that cycle's per-slot caps for FEWER slots).
// Field: R9700 np 4 task-accuracy runs 2026-11-07 / 08, 'failed: BatchTooLarge' right after a slot's 'prefill:' line and
// every request of the batch answered HTTP 500 (scratch\feat027\gpu2\r9700\20261108-0454\orn_k4a10d2\server.log:309; KB
// v0252-fjudge:f2-t1-batchtoolarge), in the shipped 0.2.5.1 too. Here two requests decode together with 7 exact MTP drafts
// each (verify 2 x 8 = 16 rows = the mock's verifyRows(); every draft kept: 8 + 8 pend rows); then a third request joins,
// so its first cycle has 8 + 8 + 1 = 17 pend rows for the MTP step r = 0, more than one batched MTP step takes
// (Context::mtpBatchStepEx; the mock enforces the same limit). Every request must still answer 200 with its greedy
// reference, no MTP step may exceed the model's rows, and a cycle's MTP step may be split only when its pend rows exceed
// them (no extra MTP steps when nothing overflows).
void testMtpStepJoinRows() {
    ServerSetup su = baseSetup(true);
    su.mc.parallel = 3;
    su.mc.draft_miss = 0.0;  // every MTP draft is the true continuation: every verify keeps all its drafts
    su.mc.cycle_us = 1500;   // a decode cycle takes >= 1.5 ms: the third request joins while the first two decode
    su.eo.n_draft = 7;
    su.eo.mtp_auto = false;  // the draft count is the cap for A slots: A 1 -> 7, A 2 -> 7 (2 x 8 = 16 rows), A 3 -> 4
    su.eo.ngram = false;
    su.eo.trace_nd = true;
    TestServer srv(su);
    g_log.clear();
    const std::vector<std::vector<std::uint32_t>> prompts = {makePrompt(200, 501), makePrompt(230, 502), makePrompt(120, 503)};
    const std::uint32_t max_tok = 1200;
    std::vector<HttpResult> res(3);
    std::vector<std::thread> th;
    for (std::size_t i = 0; i < 2; ++i)
        th.emplace_back([&, i] { res[i] = srv.post("/v1/completions", completionBody(prompts[i], max_tok)); });
    // the third request once both are decoding (a slot logs 'prefill:' just before it joins its first decode cycle)
    const auto t0 = std::chrono::steady_clock::now();
    while (g_log.count(" | prefill: ") < 2 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    th.emplace_back([&] { res[2] = srv.post("/v1/completions", completionBody(prompts[2], max_tok)); });
    for (auto& t : th) t.join();
    // the scenario happened: one cycle had more step r = 0 rows than the model takes (else this test proves nothing)
    CHECK(srv.model().maxCycleStepRows() > qwen35::max_small_batch);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK_EQ(res[i].status, 200);
        CHECK_EQ(completionText(res[i]), decode(srv.model().greedyReference(prompts[i], max_tok, true)));
    }
    CHECK_EQ(g_log.count("BatchTooLarge"), 0u);
    CHECK(srv.model().maxStepRows() <= qwen35::max_small_batch);       // no MTP step over the model's rows
    CHECK_EQ(srv.model().splitCycles(), srv.model().overCycles());     // split only the cycles that need it
    // (fix commit) every split cycle is logged once: the evidence a GPU run of the fixed server shows
    CHECK_EQ(g_log.count("MTP step r = 0 split into"), static_cast<std::size_t>(srv.model().splitCycles()));
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
    const auto h = srv.get("/health");
    CHECK(h.body.find("\"busy\":false") != std::string::npos);
}

// v0252-precfix (PLAN V1-85; KB v0252-precconc:moe-segjoin-window): a prefill chunk joins a segmented forward only with more
// rows than the model's ServerModel::segJoinMin() (32 for a MoE model in precise, whose 17..32-row forwards take the f32
// decode experts and > 32-row ones the f16 grouped GEMM; R9700 2026-11-11: Ornith precise "5 concurrent == each alone"
// FAILED because 24-row chunks were joined). One long request A prefills slowly (one busy forward); two 24-token requests
// B, C arrive during it, so both are prefilling at once: with a bound of 32 they must never share a forward (the engine
// before the fix joins them: chunks > 16 rows), every text is still its greedy reference. Then 40-token prompts (> 32)
// still join: the rule only closes the 17..32 window, segmented prefill stays on.
void testSegJoinMin() {
    for (const std::uint32_t len : {24u, 40u}) {
        ServerSetup su = baseSetup(true);
        su.mc.parallel = 4;
        su.mc.seg_join_min = 32;
        su.mc.prefill_us_per_row = 300;  // A's 3000 rows: ~0.9 s of prefill forward
        TestServer srv(su);
        const auto pA = makePrompt(3000, 611);
        const std::vector<std::vector<std::uint32_t>> pBC = {makePrompt(len, 612), makePrompt(len, 613)};
        std::string gotA;
        std::vector<std::string> got(2);
        std::thread ta([&] { gotA = completionText(srv.post("/v1/completions", completionBody(pA, 8))); });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));  // A's forward is running
        std::vector<std::thread> th;
        for (std::size_t i = 0; i < 2; ++i)
            th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(pBC[i], 8))); });
        for (auto& t : th) t.join();
        ta.join();
        CHECK_EQ(gotA, decode(srv.model().greedyReference(pA, 8, true)));
        for (std::size_t i = 0; i < 2; ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(pBC[i], 8, true)));
        CHECK_EQ(srv.model().segSmall(), 0u);  // no segment of <= segJoinMin() rows (the fix)
        if (len == 40) {
            CHECK(srv.model().segForwards() >= 1);   // the scenario: B and C prefilled together (else this proves nothing)
            CHECK(srv.model().minSegRows() > 32);
        }
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// WHIRL_SLOT_DRAFTS=2 planner (planSlotDrafts / qwen35::allocDrafts): pure, synthetic cycle times
// T = 20 + 0.8 R + 2.5 S + 3 [R > 16] + 0.002 sum(rows_i ctx_i)
float planTrueMs(const qwen35::CycleFeat& x) {
    return 20.0f + 0.8f * x.rows + 2.5f * x.steps + (x.rows > 16 ? 3.0f : 0.0f) + 0.002f * x.row_ctx;
}

qwen35::CycleFeat planFeat(std::span<const DraftPlanSlot> ps, std::span<const std::uint32_t> d) {
    qwen35::CycleFeat x;
    std::size_t i = 0;
    for (const DraftPlanSlot& s : ps) {
        const std::uint32_t r = s.ng_rows > 0 ? s.ng_rows : d[i] + 1;
        if (s.ng_rows == 0) x.steps = std::max(x.steps, static_cast<float>(d[i++]));
        x.rows += static_cast<float>(r);
        x.row_ctx += static_cast<float>(r) * static_cast<float>(s.pos) / 1024.0f;
    }
    return x;
}

void testSlotDraftPlan() {
    qwen35::CycleCost cc;
    std::uint64_t st = 0x9E3779B97F4A7C15ull;
    const auto rnd = [&st](std::uint32_t lo, std::uint32_t hi) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        return lo + static_cast<std::uint32_t>(st >> 33) % (hi - lo + 1);
    };
    for (int i = 0; i < 64; ++i) {
        qwen35::CycleFeat x;
        const std::uint32_t n = rnd(1, 4);
        for (std::uint32_t k = 0; k < n; ++k) {
            const std::uint32_t d = rnd(0, 6);
            x.rows += static_cast<float>(d + 1);
            x.steps = std::max(x.steps, static_cast<float>(d));
            x.row_ctx += static_cast<float>(d + 1) * static_cast<float>(rnd(1, 64));
        }
        cc.observe(x, planTrueMs(x));
    }
    const qwen35::DraftAccept hi(0.92f), lo(0.3f);
    std::vector<DraftPlanSlot> ps(2);
    ps[0].acc = &hi;
    ps[1].acc = &lo;
    ps[0].pos = ps[1].pos = 8192;
    const std::uint32_t U = 3, cap = 8;
    const auto d = planSlotDrafts(ps, cc, U, cap, 16, 15);
    CHECK(d.size() == 2 && d[0] > d[1]);                                     // uneven: more to the high-acceptance slot
    CHECK(d[0] >= 1 && d[1] >= 1 && d[0] <= cap && d[1] <= cap);             // 1 <= d_i <= cap
    CHECK(d[0] + d[1] + 2 <= 16);                                            // verify rows
    const std::vector<std::uint32_t> u = {U, U};
    const float tu = cc.predict(planFeat(ps, u)), td = cc.predict(planFeat(ps, d));
    CHECK(hi.expected(d[0]) / td >= 0.97f * hi.expected(U) / tu - 1e-6f);    // throughput floor, both slots
    CHECK(lo.expected(d[1]) / td >= 0.97f * lo.expected(U) / tu - 1e-6f);
    const auto ds = planSlotDrafts(ps, cc, U, cap, 16, 5);                    // 5 snapshot sets
    CHECK(ds[0] + ds[1] <= 5 && ds[1] >= 1);
    // one slot: the uniform count, exactly as without the planner
    const auto d1 = planSlotDrafts(std::span<const DraftPlanSlot>(ps.data(), 1), cc, U, cap, 16, 15);
    CHECK(d1.size() == 1 && d1[0] == U);
    // an n-gram slot keeps its rows and is skipped in the result
    std::vector<DraftPlanSlot> mix = {ps[0], ps[1], DraftPlanSlot{}};
    mix[2].ng_rows = 6;
    mix[2].ng_e = 3.0f;
    mix[2].pos = 4096;
    const auto dm = planSlotDrafts(mix, cc, 2, cap, 16, 15);
    CHECK(dm.size() == 2 && dm[0] + dm[1] + 2 + 6 <= 16 && dm[0] >= 1 && dm[1] >= 1);
}

// WHIRL_SLOT_DRAFTS=1 marginal-gain swaps (splitDraftsByGain = the body of Engine::splitDrafts, src/spec/slot_drafts.cpp
// since arch025-E1b): exact allocations, derived independently by scratch\a25_e1b\split_sim.py (a Python port of the
// 5e3d082 loop with float32 rounding). nd_m starts at nd for every slot, as Engine::splitDrafts fills it.
void testSlotDraftSplit() {
    struct Case {
        std::vector<float> a;
        std::uint32_t nd, rows, cap;
        std::vector<std::uint32_t> want;
    };
    const std::vector<Case> cases = {
        {{0.92f, 0.3f}, 3, 6, 8, {6, 0}},         // no spare row: drafts move from the low- to the high-acceptance slot
        {{0.92f, 0.3f}, 3, 16, 8, {8, 3}},        // spare rows: the high slot grows to the cap
        {{0.75f, 0.75f}, 3, 6, 8, {3, 3}},        // equal acceptance: a swap never pays (concave E), stays uniform
        {{0.95f, 0.6f, 0.2f}, 2, 6, 3, {3, 2, 1}},  // the cap binds the receiver
        {{0.95f, 0.6f, 0.2f}, 2, 12, 8, {8, 3, 1}},
        {{0.3f, 0.3f}, 2, 16, 8, {2, 2}},         // spare rows but every next draft is below the 0.35 bar
        // arch025-mutgap: the 0.35 bar of a spare row, from both sides (next marginal a^2 for nd 1; split_sim.py)
        {{0.55f, 0.55f}, 1, 16, 8, {1, 1}},       // 0.3025 < 0.35: no spare row
        {{0.59f, 0.59f}, 1, 16, 8, {1, 1}},       // 0.3481 < 0.35: still none
        {{0.6f, 0.6f}, 1, 16, 8, {2, 2}},         // 0.36 > 0.35: both grow into the spare rows
        {{0.6f, 0.3f}, 1, 16, 8, {2, 1}},         // only the slot whose next draft clears the bar
    };
    for (const Case& c : cases) {
        std::vector<qwen35::DraftAccept> acc;
        for (float a : c.a) acc.emplace_back(a);
        std::vector<const qwen35::DraftAccept*> ap;
        for (const auto& x : acc) ap.push_back(&x);
        std::vector<std::uint32_t> nd_m(acc.size(), c.nd);
        splitDraftsByGain(ap, c.nd, c.rows, c.cap, nd_m);
        CHECK(nd_m == c.want);
        if (nd_m != c.want) {
            std::fprintf(stderr, "  slot_draft_split: a0 %.2f nd %u rows %u cap %u ->", c.a[0], c.nd, c.rows, c.cap);
            for (auto x : nd_m) std::fprintf(stderr, " %u", x);
            std::fprintf(stderr, "\n");
        }
        std::uint32_t used = 0;
        for (auto x : nd_m) {
            used += x;
            CHECK(x <= c.cap);
        }
        CHECK(used <= std::max(c.rows, c.nd * static_cast<std::uint32_t>(acc.size())));  // rows only grow into spare rows
    }
}

// the draft cap for A decoding slots (slotDraftCap = the body of Engine::draftCap; pickDrafts' first lines since
// arch025-E1b): batch_drafts capped by n_draft, 1 without the fused decode, lowered until A * (nd + 1) verify rows fit
// and, without DeltaNet replay, A * nd <= gdn_max_snap (15)
void testSlotDraftCap() {
    CHECK_EQ(slotDraftCap(5, 3, true, true, 1, 16), 3u);    // n_draft caps the batch setting
    CHECK_EQ(slotDraftCap(2, 3, true, true, 1, 16), 2u);    // the batch setting caps n_draft
    CHECK_EQ(slotDraftCap(5, 3, false, true, 1, 16), 1u);   // no fused decode: one draft
    CHECK_EQ(slotDraftCap(0, 3, true, true, 4, 64), 0u);    // batch setting 0: no drafts
    CHECK_EQ(slotDraftCap(3, 3, true, true, 4, 16), 3u);    // 4 x 4 rows == 16
    CHECK_EQ(slotDraftCap(3, 3, true, true, 4, 15), 2u);    // 4 x 4 > 15 -> 4 x 3
    CHECK_EQ(slotDraftCap(3, 3, true, true, 16, 16), 0u);   // 16 x 2 > 16
    CHECK_EQ(slotDraftCap(3, 3, true, false, 4, 64), 3u);   // no replay: 4 x 3 = 12 snapshot sets <= 15
    CHECK_EQ(slotDraftCap(3, 3, true, false, 6, 64), 2u);   // 6 x 3 = 18 > 15 -> 6 x 2 = 12
    CHECK_EQ(slotDraftCap(3, 3, true, true, 6, 64), 3u);    // the same with replay: no snapshot limit
    CHECK_EQ(slotDraftCap(3, 3, true, false, 16, 64), 0u);  // 16 x 1 > 15
    CHECK_EQ(slotDraftCap(10, 10, true, true, 1, 11), 10u); // the most drafts: 11 verify rows
    CHECK_EQ(slotDraftCap(10, 10, true, true, 1, 10), 9u);
}

// arch025-mutgap: the engine's use of the draft cap (Engine::draftCap / pickDrafts / splitDrafts), observed through the
// mock's largest verify segment (maxSegDrafts) and the "trace | cycle .. | slots A | nd N" lines.
// (fused decode, replay) -> fixed MTP draft count with n_draft 4 and batch_drafts[1] 8: (yes, no) 4 (A * nd <= 15 holds);
// (no, yes) 1 (no fused decode: one draft); (yes, yes) 4. The swapped arguments of draftCap, or a pickDrafts without the
// shared clamp, give 1 / 4 / 4 or 4 / 4 / 4 instead.
void testSlotDraftEngineCaps() {
    const auto traceMax = [](const char* key) {
        std::uint32_t mx = 0;
        std::lock_guard<std::mutex> lk(g_log.mu);
        for (const auto& l : g_log.lines) {
            if (l.find("trace | cycle") == std::string::npos) continue;
            const std::size_t a = l.find(key);
            if (a != std::string::npos) mx = std::max(mx, static_cast<std::uint32_t>(std::strtoul(l.c_str() + a + std::strlen(key), nullptr, 10)));
        }
        return mx;
    };
    struct C {
        bool fused, replay;
        std::uint32_t want;
    };
    for (const C c : {C{true, false, 4}, C{false, true, 1}, C{true, true, 4}}) {
        ServerSetup su = baseSetup(true);
        su.mc.parallel = 1;
        su.mc.fused = c.fused;
        su.mc.replay = c.replay;
        su.eo.mtp_auto = false;
        su.eo.ngram = false;
        su.eo.trace_nd = true;
        TestServer srv(su);
        g_log.clear();
        // without replay the engine drafts only into snapshot sets that exist (snap_cap = min(15, snapSets()), engine.cpp:1392); the
        // server allocates them at start-up (server_main), the mock lazily: allocate them here, else this case has 0 drafts
        if (!c.replay) srv.model().ensureSnapshots(qwen35::gdn_max_snap);
        const auto p = makePrompt(300, 77);
        auto r = srv.post("/v1/completions", completionBody(p, 96));
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 96, true)));
        CHECK_EQ(traceMax("| nd "), c.want);
        CHECK_EQ(srv.model().maxSegDrafts(), c.want);
        CHECK_EQ(srv.model().poison(), 0u);
    }
    // WHIRL_SLOT_DRAFTS=1 (marginal-gain swaps), two slots with perfect drafts, --draft-max 2: spare verify rows are
    // plentiful, but no slot may be given more than n_draft drafts
    {
        ServerSetup su = baseSetup(true);
        su.mc.parallel = 2;
        su.mc.draft_miss = 0.0;
        su.eo.n_draft = 2;
        su.eo.slot_drafts = 1;
        su.eo.mtp_auto = true;
        su.eo.ngram = false;
        su.eo.trace_nd = true;
        TestServer srv(su);
        g_log.clear();
        std::vector<std::vector<std::uint32_t>> prompts = {makePrompt(300, 91), makePrompt(300, 92)};
        std::vector<std::string> got(2);
        std::vector<std::thread> th;
        for (std::size_t i = 0; i < 2; ++i)
            th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(prompts[i], 200))); });
        for (auto& t : th) t.join();
        for (std::size_t i = 0; i < 2; ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(prompts[i], 200, true)));
        CHECK_EQ(traceMax("| slots "), 2u);  // the two slots really decoded together (else the split never ran)
        CHECK(srv.model().maxSegDrafts() >= 1);
        CHECK(srv.model().maxSegDrafts() <= 2);
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// WHIRL_SLOT_DRAFTS=2 with one decoding slot: the same draft count every cycle as without it
// (fixed draft count, no n-gram: the automatic choices depend on measured wall-clock times)
void testSlotDraftsOneSlot() {
    std::vector<std::string> nds[2];
    std::string text[2];
    const auto p = makePrompt(700, 42);
    for (int m = 0; m < 2; ++m) {
        ServerSetup su = baseSetup(true);
        su.mc.parallel = 1;
        su.eo.slot_drafts = m == 0 ? 0 : 2;
        su.eo.mtp_auto = false;
        su.eo.ngram = false;
        su.eo.trace_nd = true;
        TestServer srv(su);
        g_log.clear();
        auto r = srv.post("/v1/completions", completionBody(p, 96));
        text[m] = completionText(r);
        std::lock_guard<std::mutex> lk(g_log.mu);
        for (const auto& l : g_log.lines) {
            const std::size_t a = l.find("| nd ");
            if (l.find("trace | cycle") != std::string::npos && a != std::string::npos)
                nds[m].push_back(l.substr(a, l.find(" |", a + 5) - a));
        }
        CHECK_EQ(text[m], decode(srv.model().greedyReference(p, 96, true)));
        CHECK_EQ(srv.model().poison(), 0u);
    }
    CHECK(!nds[0].empty() && nds[0] == nds[1]);
}

// decode floor bookkeeping (DecodeFloor): pure math on given times
void testDecodeFloorMath() {
    using ST = DecodeFloor::SlotTok;
    {
        DecodeFloor f(0);
        CHECK(!f.on());
        const ST d[1] = {{0, 7, 0}};
        f.startPeriod(0, d);
        CHECK(f.prefillAllowed(10, d));
        CHECK_EQ(f.plan(1024, 4096).rows, std::size_t{4096});  // off: the whole prefill batch
    }
    {
        DecodeFloor f(20);
        CHECK(f.on());
        // no period yet / no decoding slot: prefill always allowed
        const ST d0[1] = {{0, 7, 0}};
        CHECK(f.prefillAllowed(0, d0));
        CHECK(f.prefillAllowed(0, {}));
        f.startPeriod(0, d0);
        // 400 ms later 2 tokens: 20 tok/s needs 8 -> decode first
        const ST d1[1] = {{0, 7, 2}};
        CHECK(!f.prefillAllowed(400, d1));
        // 500 ms: 10 tokens = 20 tok/s -> prefill may run
        const ST d2[1] = {{0, 7, 10}};
        CHECK(f.prefillAllowed(500, d2));
        // a second slot that starts decoding mid-period is accounted from then
        f.startPeriod(500, d2);
        const ST d3[2] = {{0, 7, 30}, {2, 9, 1}};
        CHECK(f.prefillAllowed(900, d3));   // slot 2 first seen now: owes nothing yet
        const ST d4[2] = {{0, 7, 30}, {2, 9, 1}};
        CHECK(!f.prefillAllowed(1000, d4));  // 100 ms, 0 new tokens -> owes 2
        const ST d5[2] = {{0, 7, 30}, {2, 9, 4}};
        CHECK(f.prefillAllowed(1000, d5));
        // a new request in slot 0 restarts its accounting
        const ST d6[2] = {{0, 8, 0}, {2, 9, 12}};
        CHECK(f.prefillAllowed(1100, d6));
        const ST d7[2] = {{0, 8, 0}, {2, 9, 12}};
        CHECK(!f.prefillAllowed(1300, d7));
    }
    {
        // starvation guard: decode-only time per period <= 4 x its prefill time
        DecodeFloor f(20);
        const ST d0[1] = {{1, 3, 0}};
        f.startPeriod(0, d0);
        f.notePrefill(1024, 400);
        const ST d1[1] = {{1, 3, 1}};
        CHECK(!f.prefillAllowed(1500, d1));  // 1100 ms decode-only < 1600
        CHECK(f.prefillAllowed(2001, d1));   // >= 1600: prefill runs although below the floor
    }
    {
        // plan: row budget from the prefill rate (stall ~ gap_tokens at the floor rate), and cycles
        DecodeFloor f(20);
        const ST d0[1] = {{0, 1, 0}};
        f.startPeriod(0, d0);
        CHECK_EQ(f.plan(1024, 4096).rows, std::size_t{1024});  // no measurement yet: the oldest chunk only
        f.notePrefill(2700, 1000);                              // 2.7 rows/ms
        for (int i = 0; i < 20; ++i) {
            const ST d[1] = {{0, 1, static_cast<std::uint64_t>(5 * (i + 1))}};
            f.noteCycle(40, false, d);                          // 40 ms cycles, 5 tok/cycle
        }
        const DecodeFloor::Plan p = f.plan(1024, 4096);
        CHECK_EQ(p.rows, std::size_t{1350});                    // 2.7 rows/ms * 500 ms
        CHECK(p.reachable);
        // k * 5 >= 20 * (0.5 + k * 0.04) -> k >= 10 / 4.2 -> 3
        CHECK_EQ(p.cycles, 3u);
        CHECK_EQ(f.plan(2048, 4096).rows, std::size_t{2048});   // the oldest chunk always fits
        CHECK_EQ(f.plan(1024, 1200).rows, std::size_t{1200});   // never more than the prefill batch
        DecodeFloor g(10);
        g.startPeriod(0, d0);
        g.notePrefill(2700, 1000);
        CHECK_EQ(g.plan(1024, 4096).rows, std::size_t{2700});  // lower floor: longer forwards allowed
    }
    {
        // floor out of reach (1 tok/cycle at 100 ms < 20 tok/s): flagged, cycles capped
        DecodeFloor f(20);
        const ST d0[1] = {{0, 1, 0}};
        f.startPeriod(0, d0);
        f.notePrefill(1024, 400);
        for (int i = 0; i < 10; ++i) {
            const ST d[1] = {{0, 1, static_cast<std::uint64_t>(i + 1)}};
            f.noteCycle(100, false, d);
        }
        const DecodeFloor::Plan p = f.plan(1024, 4096);
        CHECK(!p.reachable);
        CHECK(p.cycles > 0);
    }
}

// decode floor end to end (mock with simulated device time): a streaming-length
// request keeps decoding while three long prompts prefill; outputs stay exact
void testDecodeFloor() {
    struct Run {
        double main_end_ms = 0, last_other_end_ms = 0;
        bool exact = false;
    };
    // reverse: the 3 prompts arrive first and the main request 60 ms later (a conversation's
    // next turn while subagent prompts prefill): once decoding it is protected as well
    auto run = [](double floor_tps, bool reverse) {
        ServerSetup su = baseSetup();
        su.mc.parallel = 4;
        su.mc.slot_ctx = 16384;
        su.mc.pool_tokens = 131072;
        su.mc.prefill_us_per_row = 100;  // 1024-row chunk ~ 100 ms
        su.mc.cycle_us = 5000;  // ~600 tok/s alone
        su.eo.decode_min_tps = floor_tps;
        TestServer srv(su);
        const auto pm = makePrompt(300, 500);
        std::vector<std::vector<std::uint32_t>> po;
        // reverse: longer prompts, so that they still prefill for a while once the main request decodes
        for (std::uint32_t i = 0; i < 3; ++i) po.push_back(makePrompt(reverse ? 12288 : 6144, 600 + i));
        const std::uint32_t g_main = 250;
        Run r;
        std::string got_main;
        std::vector<std::string> got(3);
        const double t0 = nowSeconds();
        auto main_req = [&] {
            auto x = srv.post("/v1/completions", completionBody(pm, g_main, true));
            got_main = streamText(x, false);
            r.main_end_ms = (nowSeconds() - t0) * 1000.0;
        };
        std::thread tm;
        if (!reverse) {
            tm = std::thread(main_req);
            std::this_thread::sleep_for(std::chrono::milliseconds(60));  // main is decoding
        }
        std::vector<std::thread> th;
        std::vector<double> ends(3);
        for (std::uint32_t i = 0; i < 3; ++i)
            th.emplace_back([&, i] {
                auto x = srv.post("/v1/completions", completionBody(po[i], 4));
                got[i] = completionText(x);
                ends[i] = (nowSeconds() - t0) * 1000.0;
            });
        if (reverse) {
            std::this_thread::sleep_for(std::chrono::milliseconds(60));  // the prompts are prefilling
            tm = std::thread(main_req);
        }
        for (auto& t : th) t.join();
        tm.join();
        r.last_other_end_ms = *std::max_element(ends.begin(), ends.end());
        bool ok = got_main == decode(srv.model().greedyReference(pm, g_main, true));
        for (std::uint32_t i = 0; i < 3; ++i) ok = ok && got[i] == decode(srv.model().greedyReference(po[i], 4, true));
        r.exact = ok && srv.model().poison() == 0 && srv.model().hidMismatch() == 0;
        return r;
    };
    g_log.clear();
    const Run off = run(0, false);
    const Run on = run(150, false);
    CHECK(g_log.count("decode floor: ") >= 1);
    const Run rev_off = run(0, true);
    g_log.clear();
    const Run rev = run(150, true);
    CHECK(off.exact);
    CHECK(on.exact);
    CHECK(rev_off.exact);
    CHECK(rev.exact);
    // off: the main request advances one cycle per (up to 4096-row) forward and ends after
    // the prefills; on: >= 150 tok/s over the ~2 s of prefill finishes its 250 tokens first
    if (g_verbose)
        std::printf("    floor off: main %.0f ms, others %.0f ms; floor 150: main %.0f ms, others %.0f ms\n", off.main_end_ms,
                    off.last_other_end_ms, on.main_end_ms, on.last_other_end_ms);
    CHECK(off.main_end_ms > off.last_other_end_ms);
    CHECK(on.main_end_ms < on.last_other_end_ms);
    // reverse: the main request's prefill waits behind the older prompts' chunks; once it decodes,
    // the floor holds their prefill back (they finish later than without a floor)
    if (g_verbose)
        std::printf("    reverse order: floor off: main %.0f ms, others %.0f ms; floor 150: main %.0f ms, others %.0f ms\n",
                    rev_off.main_end_ms, rev_off.last_other_end_ms, rev.main_end_ms, rev.last_other_end_ms);
    CHECK(g_log.count("decode floor | 150 tok/s per decoding slot (1 decoding)") >= 1);
    CHECK(rev.last_other_end_ms > rev_off.last_other_end_ms + 100);
}

// arch025-mutgap2 (mutant e2-floor-flag): the floor measures its prefill rate. A prefill forward that ran under the floor's
// row budget (runPrefill marks it) is timed by noteFloor (rows/s, with the decode cycle estimate); the floor's line, printed
// at most every 10 s, then shows the measured rate ("prefill N rows/s") and the decode cycles to hold between forwards.
// Without the mark nothing is ever measured and every line says "not measured yet". The main request decodes one token per
// cycle (all drafts wrong, 200 tok/s at 5 ms) for 2600 tokens (> 12 s), two long prompts prefill next to it (2 x 12288 rows
// at 500 us/row ~ 12 s); the second line comes ~10 s after the first.
void testDecodeFloorMeasured() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 4;
    su.mc.slot_ctx = 16384;
    su.mc.pool_tokens = 65536;
    su.mc.prefill_us_per_row = 500;
    su.mc.cycle_us = 5000;
    su.mc.draft_miss = 1.0;  // every draft wrong: one token per cycle
    su.eo.ngram = false;
    su.eo.decode_min_tps = 150;
    TestServer srv(su);
    const auto pm = makePrompt(300, 960);
    std::vector<std::vector<std::uint32_t>> po;
    for (std::uint32_t i = 0; i < 2; ++i) po.push_back(makePrompt(12288, 970 + i));
    g_log.clear();
    std::string got_main;
    std::thread tm([&] { got_main = streamText(srv.post("/v1/completions", completionBody(pm, 2600, true)), false); });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));  // main is decoding
    std::vector<std::string> got(2);
    std::vector<std::thread> th;
    for (std::uint32_t i = 0; i < 2; ++i)
        th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(po[i], 4))); });
    for (auto& t : th) t.join();
    tm.join();
    CHECK_EQ(got_main, decode(srv.model().greedyReference(pm, 2600, true)));
    for (std::uint32_t i = 0; i < 2; ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(po[i], 4, true)));
    CHECK(g_log.count("decode floor | 150 tok/s per decoding slot (1 decoding)") >= 2);  // the first, and one 10 s later
    CHECK(g_log.count(" rows/s)") >= 1);                                                  // a measured prefill rate
    CHECK_EQ(srv.model().poison(), 0u);
}

// small KV pool: idle slots are evicted (LRU) and requests still match
void testPoolPressure() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 4;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 8192;  // 32 pages: two 3k sessions (12 pages each) + headroom
    TestServer srv(su);
    g_log.clear();
    std::vector<std::vector<std::uint32_t>> prompts;
    for (std::uint32_t i = 0; i < 6; ++i) prompts.push_back(makePrompt(3000, 300 + i));
    for (int round = 0; round < 2; ++round) {
        for (std::uint32_t i = 0; i < 6; ++i) {
            auto r = srv.post("/v1/completions", completionBody(prompts[i], 32));
            CHECK_EQ(completionText(r), decode(srv.model().greedyReference(prompts[i], 32, true)));
        }
    }
    // concurrently: two 3k sessions fit next to each other (idle slots are evicted)
    std::vector<std::thread> th;
    std::vector<int> st(2);
    for (int i = 0; i < 2; ++i)
        th.emplace_back([&, i] { st[i] = srv.post("/v1/completions", completionBody(prompts[i], 16)).status; });
    for (auto& t : th) t.join();
    for (int s : st) CHECK_EQ(s, 200);
    CHECK(srv.engine().stats().evictions > 0);
    CHECK(g_log.count("kv pool full: evicting idle slot") > 0);
    CHECK_EQ(srv.model().poison(), 0u);
}

// VRAM-01 / REVIEW-RC4-C P2-3, P3-2: a long prompt on the smallest prefill batch. The engine is sized as
// whirl-server sizes it for WHIRL_PREFILL_BATCH (max_batch, then prefill_exec = prefillExecFor), and
// the mock throws BatchTooLarge for a forward of more rows than max_batch (as Model::forward). 2300
// tokens = one 1024-row chunk + a 1276-row merged tail: the tail forward needs a batch of >= 1280.
void testPrefillBatchFloor() {
    for (const bool mtp : {true, false})
        for (const std::uint32_t env_batch : {512u, 1024u, 1280u}) {
            ServerSetup su = baseSetup(mtp);
            su.mc.max_batch = vram::prefillBatchFloor(env_batch);  // what whirl-server now does with WHIRL_PREFILL_BATCH
            su.eo.prefill_exec = server::prefillExecFor(2048, su.mc.max_batch);
            TestServer srv(su);
            const auto p = makePrompt(2300, 91);
            auto r = srv.post("/v1/completions", completionBody(p, 16));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 16, true)));
            CHECK(srv.model().maxPrefillRows() > server::prefill_chunk && srv.model().maxPrefillRows() <= su.mc.max_batch);
            CHECK_EQ(srv.model().poison(), 0u);
            if (r.status != 200) std::fprintf(stderr, "  (prefill_batch_floor: WHIRL_PREFILL_BATCH=%u, mtp %d, max_batch %u, status %d)\n", env_batch,
                                         mtp ? 1 : 0, su.mc.max_batch, r.status);
        }
}

// shared system-prompt checkpoint (item S): sessions with the same long
// system message reuse its checkpoint; outputs equal the cold result
void testSharedSystemPrompt() {
    ServerSetup su = baseSetup();
    su.eo.sys_min = 512;
    su.mc.pool_tokens = 131072;
    TestServer srv(su);
    g_log.clear();
    std::string sys = "You are a careful assistant. ";
    for (int i = 0; i < 160; ++i) sys += std::format("Rule {}: answer precisely and cite the step number. ", i);
    auto body = [&](const std::string& user) {
        std::string b = R"({"messages":[{"role":"system","content":)";
        appendJsonStr(b, sys);
        b += R"(},{"role":"user","content":)";
        appendJsonStr(b, user);
        b += R"(}],"max_tokens":24,"temperature":0,"ignore_eos":true,"chat_template_kwargs":{"enable_thinking":false}})";
        return b;
    };
    // reference texts from an engine without prefix cache
    ServerSetup su_nc = su;
    su_nc.eo.no_prefix_cache = true;
    std::vector<std::string> users = {"What is 2+2?", "Name a prime number.", "Say hello.", "Count to three.",
                                      "Describe the sky.", "What is a slot?"};
    std::vector<std::string> ref;
    {
        TestServer cold(su_nc);
        for (const auto& u : users) ref.push_back(cold.post("/v1/chat/completions", body(u)).body);
    }
    auto content = [](const std::string& b) {
        try {
            const json::Value v = json::parse(b);
            return v.get("choices")->asArray()[0].get("message")->get("content")->asString();
        } catch (const std::exception&) {
            return std::string("<bad>");
        }
    };
    // first one alone (creates the system checkpoint), then the rest concurrently
    CHECK_EQ(content(srv.post("/v1/chat/completions", body(users[0])).body), content(ref[0]));
    std::vector<std::string> got(users.size());
    std::vector<std::thread> th;
    for (std::size_t i = 1; i < users.size(); ++i)
        th.emplace_back([&, i] { got[i] = srv.post("/v1/chat/completions", body(users[i])).body; });
    for (auto& t : th) t.join();
    for (std::size_t i = 1; i < users.size(); ++i) CHECK_EQ(content(got[i]), content(ref[i]));
    const auto s = srv.engine().stats();
    CHECK(s.spe_new >= 1);
    CHECK(s.spe_hits >= users.size() - 1);
    CHECK(g_log.count("shared prefix: kept system checkpoint") >= 1);
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
}

// host tiers: an evicted session is restored from RAM, then (new engine on
// the same SSD directory) from SSD; outputs equal the cold result
void testTiers() {
    // this test uses <base>\server_test_ssd
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_ssd").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;  // one 3k session (+ growth) at a time in VRAM
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    su.eo.n_ck = 2;
    const auto pa = makePrompt(3000, 501);
    const auto pb = makePrompt(3200, 502);
    const auto outa = [&] {
        TestServer probe(baseSetup());
        return probe.model().greedyReference(pa, 40, true);
    }();
    std::vector<std::uint32_t> pa2 = pa;
    pa2.insert(pa2.end(), outa.begin(), outa.end());
    pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 503, pa2);
    {
        TestServer srv(su);
        g_log.clear();
        auto r1 = srv.post("/v1/completions", completionBody(pa, 40));
        CHECK_EQ(completionText(r1), decode(outa));
        // B evicts A's pages (pool of 16 pages)
        auto r2 = srv.post("/v1/completions", completionBody(pb, 40));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pb, 40, true)));
        // A's next turn: restored from the RAM tier
        auto r3 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(cachedTokens(r3) >= pa.size());
        CHECK(srv.tierStats().restores_ram >= 1);
        CHECK(g_log.count("kv tier: restored") >= 1);
        // let the SSD writes finish (delay 0). A was reused (restored) and is written; B is a one-shot
        // prompt and, with the seen-once filter, is not
        for (int i = 0; i < 400 && srv.ssdEntries() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(srv.ssdEntries() >= 1);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
    {
        // restart: the SSD index brings the entries back; A's turn restores from SSD
        TestServer srv(su);
        g_log.clear();
        CHECK(srv.ssdEntries() >= 1);
        auto r = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(srv.tierStats().restores_ssd >= 1);
        CHECK(cachedTokens(r) >= pa.size());
        CHECK_EQ(srv.model().poison(), 0u);
    }
    {
        // a different fingerprint: nothing restored (entries are foreign)
        ServerSetup su2 = su;
        su2.fingerprint = 0x9999;
        TestServer srv(su2);
        auto r = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK_EQ(srv.tierStats().restores_ssd + srv.tierStats().restores_ram, 0u);
        CHECK_EQ(cachedTokens(r), 0u);
    }
    std::filesystem::remove_all(dir, ec);
}

// arch025-k2warn (bug:k2-8060s-p1): the restart server's RAM tier (sized once at startup from the RAM available
// then; 512 MiB on the 8060S vs an 801 MiB entry) is smaller than the SSD entry: the restore cannot start
// (Tier::ensureBlocks "missing > n_blocks_" -> beginRestore nullptr -> startRestore false -> cold prefill). The
// fallback is right; it must be logged (one W line naming both sizes), not silent. Fails before the fix: no line.
void testTierRestoreTooBig() {
    const std::filesystem::path base = whirl::test::testTmpBase();
    const std::string dir = narrow((base / L"server_test_ssd_toobig").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    su.eo.n_ck = 2;
    const auto pa = makePrompt(3000, 511);
    const auto pb = makePrompt(3200, 512);
    const auto outa = [&] {
        TestServer probe(baseSetup());
        return probe.model().greedyReference(pa, 40, true);
    }();
    std::vector<std::uint32_t> pa2 = pa;
    pa2.insert(pa2.end(), outa.begin(), outa.end());
    pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 513, pa2);
    {
        // as testTiers: A restored from RAM once (reused), then written to SSD
        TestServer srv(su);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
        srv.post("/v1/completions", completionBody(pb, 40));
        auto r3 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(srv.tierStats().restores_ram >= 1);
        for (int i = 0; i < 400 && srv.ssdEntries() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(srv.ssdEntries() >= 1);
    }
    // precondition: the largest SSD file is larger than the 2 MiB RAM tier of the restart
    std::uintmax_t max_file = 0;
    for (const auto& f : std::filesystem::directory_iterator(dir, ec))
        if (f.is_regular_file()) max_file = std::max(max_file, f.file_size());
    CHECK(max_file > (2ull << 20));
    {
        ServerSetup su2 = su;
        su2.tier_ram_mb = 2;  // one 2 MiB arena block
        TestServer srv(su2);
        g_log.clear();
        CHECK(srv.ssdEntries() >= 1);
        auto r = srv.post("/v1/completions", completionBody(pa2, 40));
        // the cold fallback: same output, nothing restored, nothing reused
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK_EQ(srv.tierStats().restores_ssd + srv.tierStats().restores_ram, 0u);
        CHECK_EQ(cachedTokens(r), 0u);
        // ... and it is said, once, at warning level, with both sizes (MiB) and the consequence
        CHECK_EQ(g_log.count("| kv tier: SSD entry of "), 1u);
        CHECK_EQ(g_log.count("MiB) is larger than the RAM tier (2.0 MiB) and cannot be read back; prefilling from scratch"), 1u);
        CHECK([] {  // that line is a warning ("... W req N | slot N | kv tier: ...")
            std::lock_guard<std::mutex> lk(g_log.mu);
            for (const auto& l : g_log.lines)
                if (l.find("| kv tier: SSD entry of ") != std::string::npos) return l.find(" W req ") != std::string::npos;
            return false;
        }());
        CHECK_EQ(g_log.count("kv tier: restoring "), 0u);
        CHECK_EQ(srv.model().poison(), 0u);
    }
    std::filesystem::remove_all(dir, ec);
}


// FR-CACHE revert-check (engine.cpp spillSlot's tier_pages clamp): in-place spill after a same-slot
// regenerate (reuse < the entry's length), then eviction and a restore of the regenerated branch: the
// entry's pages past the divergence must have been re-copied (without the clamp the restore returns the
// old branch's KV and the output differs; the rest of this suite passed with the clamp removed).
void testTierInPlaceRegen() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;
    su.tier = true;
    su.tier_min = 512;
    su.eo.n_ck = 4;
    const auto pa = makePrompt(3000, 801);
    const auto pb = makePrompt(3200, 802);
    TestServer srv(su);
    g_log.clear();
    const auto outa = srv.model().greedyReference(pa, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
    std::vector<std::uint32_t> base = pa;
    base.insert(base.end(), outa.begin(), outa.end());
    const auto p2 = makePrompt(static_cast<std::uint32_t>(base.size() + 300), 803, base);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p2, 40))), decode(srv.model().greedyReference(p2, 40, true)));
    // regenerate turn 2 with another user message: resumes at the gen-end checkpoint of turn 1
    const auto p3 = makePrompt(static_cast<std::uint32_t>(base.size() + 300), 804, base);
    const auto out3 = srv.model().greedyReference(p3, 40, true);
    auto r3 = srv.post("/v1/completions", completionBody(p3, 40));
    CHECK_EQ(completionText(r3), decode(out3));
    srv.onEngine([] {});  // r3's spill (logged after its response) is done
    const std::size_t inplace = g_log.count("in place");
    CHECK(inplace >= 1);
    // B evicts the slot
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
    std::vector<std::uint32_t> p4 = p3;
    p4.insert(p4.end(), out3.begin(), out3.end());
    p4 = makePrompt(static_cast<std::uint32_t>(p4.size() + 200), 805, p4);
    auto r4 = srv.post("/v1/completions", completionBody(p4, 40));
    CHECK_EQ(completionText(r4), decode(srv.model().greedyReference(p4, 40, true)));
    CHECK(srv.tierStats().restores_ram >= 1);
    CHECK(cachedTokens(r4) > base.size());
    CHECK_EQ(srv.model().poison(), 0u);
    std::fprintf(stderr, "  (tier_inplace: in-place spills %zu, restores_ram %llu, cached %u)\n", inplace,
                 static_cast<unsigned long long>(srv.tierStats().restores_ram), static_cast<unsigned>(cachedTokens(r4)));
}

// bug-s5a-cachemiss (R9700 srv_cache_precise tier p4, 2026-10-24): in precise (COLD-RESUME) a session's next turn
// can never resume at its gen-end checkpoint, so the RAM restore picks the session's own tail checkpoint (kind
// 'prefix'). The restore then treated the entry as a shared prefix entry (item S: checkpoint kind >= 4): the slot
// lost the lineage, the turn's spill made a NEW entry next to the old one (two entries per session, about twice the
// RAM tier), the new entry was not marked reused (not written to SSD at shutdown), and under a smaller RAM tier the
// copy pushed another session's entry out (gate: E turn 2 cached 0, 4 SSD files for 5 sessions). Balance resumes at
// gen-end and updates the entry in place. Expected in both modes: one entry per session lineage, extended in place,
// marked reused. Guard: another question about the same document (diverging inside the entry) is still a branch
// that leaves the entry as it was.
void testTierPreciseContinuation() {
    for (const bool precise : {false, true}) {
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 4096;  // B evicts A
        su.tier = true;
        su.tier_min = 512;
        su.eo.n_ck = 3;  // room for the tail checkpoint
        su.eo.cold_resume = precise;
        TestServer srv(su);
        g_log.clear();
        const auto pa = makePrompt(3000, 821);
        const auto pb = makePrompt(3200, 822);
        const auto outa = srv.model().greedyReference(pa, 40, true);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
        std::vector<std::uint32_t> pa2 = pa;
        pa2.insert(pa2.end(), outa.begin(), outa.end());
        pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 823, pa2);
        auto r2 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(srv.tierStats().restores_ram >= 1);
        if (precise) CHECK_EQ(cachedTokens(r2), coldTail(pa.size()));
        else CHECK(cachedTokens(r2) >= pa.size());
        // the entries of A's lineage (they start with A's first 2048 tokens)
        struct Lin {
            std::size_t n = 0;
            std::uint32_t max_tok = 0;
            std::uint64_t id = 0;
            bool reused = false;
        };
        const auto lineage = [&] {
            Lin l;
            srv.onEngine([&] {
                for (const tier::Entry* e : srv.tierp()->entries) {
                    if (e->n_tok < 2048 || e->tokens.size() < 2048) continue;
                    if (!std::equal(pa.begin(), pa.begin() + 2048, e->tokens.begin())) continue;
                    l.n += 1;
                    if (e->n_tok > l.max_tok) {
                        l.max_tok = e->n_tok;
                        l.id = e->id;
                        l.reused = e->reused;
                    }
                }
            });
            return l;
        };
        const Lin a = lineage();
        std::fprintf(stderr, "  (tier_precise_cont precise %d: A entries %zu, longest %u tok, reused %d, cached %u)\n", precise ? 1 : 0,
                     a.n, a.max_tok, a.reused ? 1 : 0, static_cast<unsigned>(cachedTokens(r2)));
        CHECK_EQ(a.n, std::size_t{1});              // turn 2 extended turn 1's entry (no second copy)
        CHECK(a.max_tok >= pa2.size());             // ... up to turn 2's end
        CHECK(a.reused);                            // a multi-turn session: written to SSD at shutdown
        CHECK(g_log.count("(in place") >= 1);
        // guard: another question about the same document (diverges at 2900, inside the entry) is a branch
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
        const std::vector<std::uint32_t> doc(pa.begin(), pa.begin() + 2900);
        const auto q = makePrompt(3100, 824, doc);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(q, 40))), decode(srv.model().greedyReference(q, 40, true)));
        bool kept = false;
        srv.onEngine([&] {
            if (const tier::Entry* e = srv.tierp()->find(a.id)) kept = e->n_tok == a.max_tok;
        });
        CHECK(kept);  // the branch left A's entry as it was
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
}

// bug-s5a-cachemiss review F4: a slot that lost the lineage (here: the RAM restore of A's turn 1 fails, so turn 2
// is prefilled cold) spills a fresh entry that holds A's turn-1 entry whole. Like llama.cpp's server_prompt_cache
// (drop cached prompts fully contained in the new one), the old copy is replaced -- fix-r21: only when the new entry
// keeps a restore point as deep as the old one's deepest; otherwise the old one stays, demoted. Both modes.
void testTierDropContained() {
    for (const bool precise : {false, true}) {
        // fix-r21 R3-1: an SSD tier in shutdown mode (written only at close), to count the session's SSD files
        const std::filesystem::path base = whirl::test::testTmpBase();
        const std::string dir = narrow((base / (precise ? L"server_test_drop_contained_p" : L"server_test_drop_contained_b")).wstring());
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 4096;
        su.tier = true;
        su.tier_min = 512;
        su.ssd_dir = dir;
        su.tier_shutdown = true;
        su.eo.kv_idle_flush_ms = 0;
        su.eo.n_ck = 3;
        su.eo.cold_resume = precise;
        TestServer srv(su);
        g_log.clear();
        const auto pa = makePrompt(3000, 841);
        const auto pb = makePrompt(3200, 842);
        const auto outa = srv.model().greedyReference(pa, 40, true);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
        std::vector<std::uint32_t> pa2 = pa;
        pa2.insert(pa2.end(), outa.begin(), outa.end());
        pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 843, pa2);
        srv.ops().failHostToDevCopy(1);
        auto r2 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK(!srv.ops().hostCopyFailArmed());  // the restore failed
        srv.ops().failHostToDevCopy(0);
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pa2, 40, true)));
        srv.onEngine([] {});
        std::size_t na = 0, nd = 0;
        std::uint32_t longest = 0;
        for (int i = 0; i < 300; ++i) {
            bool busy = false;
            srv.onEngine([&] {
                na = 0;
                nd = 0;
                longest = 0;
                for (const tier::Entry* e : srv.tierp()->entries) {
                    busy = busy || e->io_busy || e->loading || e->pin > 0;
                    if (e->n_tok < 2048 || e->tokens.size() < 2048) continue;
                    if (!std::equal(pa.begin(), pa.begin() + 2048, e->tokens.begin())) continue;
                    // a shared prefix entry (one checkpoint at its end; the cold prefill keeps an LCP checkpoint
                    // with the old entry, which is right: the lineage was lost) is not a session entry
                    if (e->nck == 1 && e->ck[0].valid != 0 && e->ck[0].kind >= 4 && e->ck[0].pos == e->n_tok) continue;
                    na += 1;
                    nd += e->demoted ? 1 : 0;
                    longest = std::max(longest, e->n_tok);
                }
            });
            if (!busy) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::fprintf(stderr, "  (tier_drop_contained precise %d: A entries %zu, longest %u tok)\n", precise ? 1 : 0, na,
                     static_cast<unsigned>(longest));
        // fix-r21 (review R2-1): balance -- the cold-prefill entry holds A's turn 1 whole but not its gen-end 3039
        // (its deepest restore point), so turn 1's entry stays, demoted (first eviction victim). R3-1: precise
        // resumes only at system / prefix checkpoints (turn 1's prompt-end 3000 is never on the cold schedule of a
        // longer request), and the new entry keeps turn 1's 2048 one, so turn 1's entry is replaced
        CHECK_EQ(na, (precise ? std::size_t{1} : std::size_t{2}));
        CHECK_EQ(nd, (precise ? std::size_t{0} : std::size_t{1}));
        CHECK(longest >= pa2.size());
        if (precise) CHECK(g_log.count("tok): replaced") >= 1);
        else CHECK_EQ(g_log.count("tok): replaced"), 0u);
        CHECK_EQ(g_log.count("holds a deeper restore point"), (precise ? std::size_t{0} : std::size_t{1}));
        CHECK_EQ(srv.model().poison(), 0u);
        // R3-1 / R4-1 (lead decision: restore points after a restart over one file per session): precise writes
        // one session file (the replaced entry's 2048 point lives in the shared prefix entry, which inherits
        // 'reused' and is written too); balance also writes the kept entry -- it alone holds the gen-end 3039
        srv.stopEngine();
        std::size_t na_ssd = 0;
        for (const tier::Entry* e : srv.tierp()->entries) {
            if (e->n_tok < 2048 || e->tokens.size() < 2048) continue;
            if (!std::equal(pa.begin(), pa.begin() + 2048, e->tokens.begin())) continue;
            if (e->nck == 1 && e->ck[0].valid != 0 && e->ck[0].kind >= 4 && e->ck[0].pos == e->n_tok) continue;
            na_ssd += e->ssd.has_value() ? 1 : 0;
        }
        std::fprintf(stderr, "  (tier_drop_contained precise %d: A session entries on SSD after close %zu)\n", precise ? 1 : 0, na_ssd);
        CHECK_EQ(na_ssd, (precise ? std::size_t{1} : std::size_t{2}));
        std::filesystem::remove_all(dir, ec);
    }
    // fix-r21: the drop path -- a retry of exactly turn 1's history whose restore fails: the cold prefill keeps a
    // checkpoint at its prompt end, as deep as the old entry's deepest, so the old entry is replaced (balance)
    {
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 4096;
        su.tier = true;
        su.tier_min = 512;
        su.eo.n_ck = 3;
        TestServer srv(su);
        g_log.clear();
        const auto pa = makePrompt(3000, 851);
        const auto pb = makePrompt(3200, 852);
        const auto outa = srv.model().greedyReference(pa, 40, true);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
        std::vector<std::uint32_t> pr = pa;
        pr.insert(pr.end(), outa.begin(), outa.end() - 1);  // turn 1's entry holds pa + outa minus the last token
        srv.ops().failHostToDevCopy(1);
        auto r2 = srv.post("/v1/completions", completionBody(pr, 40));
        srv.ops().failHostToDevCopy(0);
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pr, 40, true)));
        srv.onEngine([] {});
        std::fprintf(stderr, "  (tier_drop_contained retry: replaced %zu, kept %zu)\n", g_log.count("tok): replaced"),
                     g_log.count("holds a deeper restore point"));
        CHECK(g_log.count("tok): replaced") >= 1);
        CHECK_EQ(g_log.count("holds a deeper restore point"), 0u);
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// FIX-CACHE P2-3 (FR-CACHE): more prefix checkpoints per slot than a tier entry holds (WHIRL_SERVE_CKPTS=12).
// Before: tier::Entry::ck, Slot::rs_map / rs_tail and beginRestore's `chosen` (max_ck = 8) were read and
// written out of bounds. Now the count is clamped to max_ck (warning); spill / restore stay exact.
void testServeCkptsClamp() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;
    su.tier = true;
    su.tier_min = 512;
    su.eo.n_ck = 12;
    const auto pa = makePrompt(3000, 811);
    const auto pb = makePrompt(3200, 812);
    g_log.clear();
    TestServer srv(su);
    CHECK(g_log.count("above the maximum") >= 1);
    const auto outa = srv.model().greedyReference(pa, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
    std::vector<std::uint32_t> pa2 = pa;
    pa2.insert(pa2.end(), outa.begin(), outa.end());
    pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 813, pa2);
    auto r = srv.post("/v1/completions", completionBody(pa2, 40));
    CHECK_EQ(completionText(r), decode(srv.model().greedyReference(pa2, 40, true)));
    CHECK(srv.tierStats().restores_ram >= 1);
    CHECK(cachedTokens(r) >= pa.size());
    std::size_t over = 0, n_entries = 0;
    srv.onEngine([&] {
        for (const tier::Entry* e : srv.tierp()->entries) over += e->nck > tier::max_ck ? 1 : 0;
        n_entries = srv.tierp()->entries.size();
    });
    CHECK_EQ(over, 0u);
    CHECK(n_entries > 0);
    CHECK_EQ(srv.model().poison(), 0u);
}

// Chat-shaped token prompts (ChatML special tokens + random body ids) for the supersede / branch tests.
struct ChatBuild {
    chat::ChatTokens ct;
    std::uint32_t user = 0, assistant = 0;
    ChatBuild() : ct(tok()) {
        user = static_cast<std::uint32_t>(tok().encode("user", false).at(0));
        assistant = static_cast<std::uint32_t>(tok().encode("assistant", false).at(0));
    }
    // "<|im_start|>" role "\n" body "<|im_end|>" "\n"
    void turn(std::vector<std::uint32_t>& v, std::uint32_t role, std::uint32_t n, std::uint64_t seed) const {
        v.push_back(ct.im_start);
        v.push_back(role);
        v.push_back(ct.nl);
        const auto b = makePrompt(n, seed);
        v.insert(v.end(), b.begin(), b.end());
        v.push_back(ct.im_end);
        v.push_back(ct.nl);
    }
    void genPrompt(std::vector<std::uint32_t>& v) const {
        v.push_back(ct.im_start);
        v.push_back(assistant);
        v.push_back(ct.nl);
    }
    // system + user turns (bodies n_i) + generation prompt
    std::vector<std::uint32_t> conv(std::uint32_t sys_n, std::uint64_t sys_seed, std::initializer_list<std::pair<std::uint32_t, std::uint64_t>> users) const {
        std::vector<std::uint32_t> v;
        turn(v, ct.system, sys_n, sys_seed);
        for (const auto& u : users) turn(v, user, u.first, u.second);
        genPrompt(v);
        return v;
    }
    // previous prompt + its completion + "<|im_end|>" + newline + a new user turn + generation prompt
    std::vector<std::uint32_t> next(const std::vector<std::uint32_t>& prev, const std::vector<std::uint32_t>& out, std::uint32_t n,
                                    std::uint64_t seed) const {
        std::vector<std::uint32_t> v = prev;
        v.insert(v.end(), out.begin(), out.end());
        v.push_back(ct.im_end);
        v.push_back(ct.nl);
        turn(v, user, n, seed);
        genPrompt(v);
        return v;
    }
};

// TIER-EVICT (INT-RC4F, 8060S srv_cache_precise sys 53/54): `--kv-ssd-mode shutdown` with a RAM tier too small
// for the system checkpoint plus the sessions. Requests sharing a long system message attach its checkpoint from
// VRAM (no tier restore), so before the fix its RAM tier entry was never marked reused and, in shutdown mode,
// an entry pushed out of RAM was dropped: the restart found no system checkpoint. Now the attach marks the
// entry reused and RAM pressure writes it to SSD (async) instead of dropping it; one-shot sessions are still
// never written while running, and with enough RAM nothing is written while running.
void testShutdownEvictSys() {
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_ssd_evict").wstring());
    const ChatBuild cb;
    const std::uint64_t ram_small = []() -> std::uint64_t {
        if (const char* e = std::getenv("WHIRL_TEST_EVICT_RAM_MB"); e && *e) return std::strtoull(e, nullptr, 10);
        return 12;
    }();
    for (int mode = 0; mode < 2; ++mode) {  // 0: RAM pressure, 1: RAM tier large enough
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 8192;
        su.tier = true;
        su.ssd_dir = dir;
        su.tier_min = 512;
        su.tier_shutdown = true;
        su.tier_ram_mb = mode == 0 ? ram_small : 256;
        su.eo.sys_min = 512;
        su.eo.n_ck = 2;
        std::uint32_t sys_n = 0;
        std::uint64_t sys_id = 0;
        {
            TestServer srv(su);
            g_log.clear();
            for (int i = 0; i < 6; ++i) {
                const auto p = cb.conv(2000, 951, {{300, 960 + static_cast<std::uint64_t>(i)}});
                auto r = srv.post("/v1/completions", completionBody(p, 16));
                CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 16, true)));
            }
            tier::Tier* t = srv.tierp();
            for (int i = 0; i < 400; ++i) {
                const tier::Stats st = srv.tierStats();
                if (st.ssd_writes >= st.evict_writes) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.engine().stats().spe_hits >= 5);
            srv.onEngine([&] {
            // writes while running: only the eviction writes of reused entries
            CHECK_EQ(t->stats.ssd_writes, t->stats.evict_writes);
            if (mode == 0) {
                CHECK(t->stats.ram_evictions >= 1);
                CHECK(t->stats.evict_writes >= 1);
                CHECK(g_log.count("evicted from RAM: written to SSD") >= 1);
                for (const tier::Entry* e : t->entries) {
                    if (e->nck >= 1 && e->ck[0].kind == 4 && e->ck[0].pos == e->n_tok) {  // the system checkpoint
                        sys_n = e->n_tok;
                        sys_id = e->id;
                        CHECK(e->reused);
                        CHECK(e->ssd.has_value());
                    }
                }
                CHECK(sys_id != 0);
            } else {
                CHECK_EQ(t->stats.ram_evictions, 0u);
                CHECK_EQ(t->stats.ssd_writes, 0u);
            }
            std::fprintf(stderr, "  (shutdown_evict_sys mode %d: RAM %llu MiB, RAM evictions %llu, eviction writes %llu, dropped %llu, entries %zu)\n",
                         mode, static_cast<unsigned long long>(su.tier_ram_mb), static_cast<unsigned long long>(t->stats.ram_evictions),
                         static_cast<unsigned long long>(t->stats.evict_writes), static_cast<unsigned long long>(t->stats.dropped),
                         t->entries.size());
            });
            CHECK_EQ(srv.model().poison(), 0u);
        }
        if (mode == 0 && sys_id != 0) {
            // restart: the system checkpoint is on the SSD; a new conversation with the same system message reuses it
            TestServer srv(su);
            g_log.clear();
            bool found = false;
            srv.onEngine([&] { found = srv.tierp()->find(sys_id) != nullptr; });
            CHECK(found);
            const auto p = cb.conv(2000, 951, {{300, 990}});
            auto r = srv.post("/v1/completions", completionBody(p, 16));
            CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 16, true)));
            CHECK(cachedTokens(r) >= sys_n);
            CHECK(srv.tierStats().restores_ssd >= 1);
            CHECK(g_log.count("checkpoint 'system'") >= 1);
            CHECK_EQ(srv.model().poison(), 0u);
        }
        std::filesystem::remove_all(dir, ec);
    }
}

// TIER-IDLE end to end (mock engine, --kv-ssd-mode shutdown, idle delay overridden to 300 ms): after the server
// sits idle, the reused session (resumed once) is written to SSD in the background; the one-shot prompt is not;
// staying idle writes nothing more; a request arriving while an idle write runs (writes slowed by a WriteSim)
// is answered bit-exactly and stops the pass; a restart restores the idle-written session from SSD.
class SlowWriteSim final : public tier::WriteSim {
public:
    std::atomic<int> delay_ms{0};
    std::atomic<int> writes{0};
    bool write(void* fh, const std::uint8_t* buf, std::uint64_t len, std::uint64_t off) override {
        writes.fetch_add(1);
        if (const int d = delay_ms.load(); d > 0) std::this_thread::sleep_for(std::chrono::milliseconds(d));
        std::uint64_t done = 0;
        while (done < len) {
            const DWORD n = static_cast<DWORD>(std::min<std::uint64_t>(len - done, 64ull << 20));
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off + done);
            ov.OffsetHigh = static_cast<DWORD>((off + done) >> 32);
            DWORD w = 0;
            if (WriteFile(static_cast<HANDLE>(fh), buf + done, n, &w, &ov) == 0 || w == 0) return false;
            done += w;
        }
        return true;
    }
    bool flush(void* fh) override { return FlushFileBuffers(static_cast<HANDLE>(fh)) != 0; }
    bool dead() const override { return false; }
};

void testIdleWrite() {
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_ssd_idle").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 8192;
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    su.tier_shutdown = true;
    su.tier_ram_mb = 256;
    su.eo.kv_idle_flush_ms = 300;
    auto waitFor = [](const std::function<bool()>& f, int ms) {
        for (int i = 0; i < ms / 10; ++i) {
            if (f()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return f();
    };
    auto ask = [](TestServer& srv, const std::vector<std::uint32_t>& p, double* ms = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        auto r = srv.post("/v1/completions", completionBody(p, 16));
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 16, true)));
        return r;
    };
    const auto p0 = makePrompt(3000, 601);  // one-shot
    const auto p1 = makePrompt(3000, 602);  // a session: turn 1 ...
    const auto p2 = makePrompt(3300, 603, p1);  // ... turn 2 resumes it (reused)
    const auto p3 = makePrompt(3600, 604, p2);  // turn 3 (changes the entry after its idle write)
    std::uint64_t sess_id = 0;
    {
        TestServer srv(su);
        tier::Tier* t = srv.tierp();
        g_log.clear();
        ask(srv, p0);
        ask(srv, p1);
        ask(srv, p2);
        // the idle write: the session only
        CHECK(waitFor([&] {
            bool done = false;
            srv.onEngine([&] { done = t->stats.idle_writes >= 1 && !t->idleWriting(); });
            return done;
        }, 10000));
        CHECK(g_log.count("idle write done") >= 1);
        srv.onEngine([&] {
        const tier::Entry* sess = nullptr;
        const tier::Entry* one = nullptr;
        for (const tier::Entry* e : t->entries) {
            if (e->tokens.size() >= p2.size() && std::equal(p2.begin(), p2.end(), e->tokens.begin())) sess = e;
            if (e->tokens.size() >= p0.size() && std::equal(p0.begin(), p0.end(), e->tokens.begin())) one = e;
        }
        CHECK(sess != nullptr && one != nullptr);
        if (sess) {
            CHECK(sess->reused && sess->ssd.has_value() && !sess->hasDirty());
            sess_id = sess->id;
        }
        if (one) CHECK(!one->reused && !one->ssd.has_value());  // one-shot: never written while running
        CHECK_EQ(t->stats.idle_writes, 1u);
        CHECK_EQ(t->stats.ssd_writes, t->stats.idle_writes);  // nothing else written while running
        });
        // staying idle (5 idle delays): no second pass, no write
        const tier::Stats st0 = srv.tierStats();
        const std::uint64_t passes = st0.idle_passes, writes = st0.ssd_writes;
        const std::size_t fired = g_log.count("idle for ");
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        const tier::Stats st1 = srv.tierStats();
        CHECK_EQ(st1.idle_passes, passes);
        CHECK_EQ(st1.ssd_writes, writes);
        CHECK_EQ(g_log.count("idle for "), fired);
        // baseline latency of a fresh request with no idle write running
        double ms_base = 0, ms_mid = 0;
        ask(srv, makePrompt(2500, 605), &ms_base);
        // turn 3 changes the session; then, while its idle write runs (slowed), a new request arrives
        SlowWriteSim sim;
        sim.delay_ms = 250;
        tier::g_write_sim.store(&sim);
        ask(srv, p3);
        const std::size_t fired3 = g_log.count("idle for ");
        CHECK(waitFor([&] { return g_log.count("idle for ") > fired3; }, 10000));
        const auto q = makePrompt(2500, 606);
        ask(srv, q, &ms_mid);
        CHECK(sim.writes.load() >= 1);
        CHECK(g_log.count("idle write stopped by a request") >= 1);
        // the write that was running completes; nothing else was started for the one-shot prompts
        CHECK(waitFor([&] {
            bool idle = true;
            srv.onEngine([&] {
                for (const tier::Entry* e : t->entries)
                    if (e->io_busy) idle = false;
            });
            return idle;
        }, 20000));
        tier::g_write_sim.store(nullptr);
        srv.onEngine([&] {
        CHECK_EQ(t->stats.ssd_writes, t->stats.idle_writes);
        if (const tier::Entry* s = t->find(sess_id)) CHECK(s->ssd.has_value() && s->ssd->n_tok >= p3.size() - 64);
        for (const tier::Entry* e : t->entries)
            if (!e->reused) CHECK(!e->ssd.has_value());
        std::fprintf(stderr, "  (idle_write: request latency %.1f ms with no idle write, %.1f ms while one ran; idle writes %llu, passes %llu)\n",
                     ms_base, ms_mid, static_cast<unsigned long long>(t->stats.idle_writes),
                     static_cast<unsigned long long>(t->stats.idle_passes));
        });
        CHECK(ms_mid < ms_base + 2000.0);  // not held behind the slowed write
        CHECK_EQ(srv.model().poison(), 0u);
        // the close flush below does not rewrite it (clean)
    }
    {
        TestServer srv(su);
        g_log.clear();
        bool found = false;
        srv.onEngine([&] { found = srv.tierp()->find(sess_id) != nullptr; });
        CHECK(found);
        const auto p4 = makePrompt(3900, 607, p3);
        auto r = ask(srv, p4);
        CHECK(cachedTokens(r) >= p2.size());
        CHECK(srv.tierStats().restores_ssd >= 1);
        CHECK_EQ(srv.model().poison(), 0u);
    }
    std::filesystem::remove_all(dir, ec);
}

// CLOSE-REUSED (owner decision): in --kv-ssd-mode shutdown the flush when WHIRL is closed (graceful stop) writes
// only reused entries, like the RAM-eviction and idle writes: a one-shot prompt never reaches the SSD. Mock engine
// end to end: one one-shot prompt + a 2-turn session, idle write off; on the graceful stop only the session is
// written; the restart restores it from SSD and the one-shot prompt is a cold prefill (exact output both times).
void testCloseReused() {
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_ssd_close").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 8192;
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    su.tier_shutdown = true;
    su.tier_ram_mb = 256;
    su.eo.kv_idle_flush_ms = 0;  // no idle write: only the close flush writes
    auto ask = [](TestServer& srv, const std::vector<std::uint32_t>& p) {
        auto r = srv.post("/v1/completions", completionBody(p, 16));
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 16, true)));
        return r;
    };
    const auto p0 = makePrompt(3000, 701);      // one-shot
    const auto p1 = makePrompt(3000, 702);      // a session: turn 1 ...
    const auto p2 = makePrompt(3300, 703, p1);  // ... turn 2 resumes it (reused)
    std::uint64_t sess_id = 0, one_id = 0;
    {
        TestServer srv(su);
        tier::Tier* t = srv.tierp();
        g_log.clear();
        ask(srv, p0);
        ask(srv, p1);
        ask(srv, p2);
        std::uint64_t writes = 0;
        srv.onEngine([&] {  // after p2's spill (REVIEW-ARCH3 P2-1: the response comes first)
            for (const tier::Entry* e : t->entries) {
                if (e->tokens.size() >= p2.size() && std::equal(p2.begin(), p2.end(), e->tokens.begin())) sess_id = e->id;
                if (e->tokens.size() >= p0.size() && std::equal(p0.begin(), p0.end(), e->tokens.begin())) one_id = e->id;
            }
            writes = t->stats.ssd_writes;
        });
        CHECK(sess_id != 0 && one_id != 0);
        CHECK_EQ(writes, 0u);  // nothing while running
        srv.stopEngine();                   // graceful stop: Engine::flushTierOnStop
        const tier::Entry* sess = t->find(sess_id);
        const tier::Entry* one = t->find(one_id);
        CHECK(sess != nullptr && one != nullptr);
        if (sess) CHECK(sess->reused && sess->ssd.has_value() && !sess->hasDirty());
        if (one) CHECK(!one->reused && !one->ssd.has_value());  // the one-shot prompt is not written at close
        for (const tier::Entry* e : t->entries)
            if (!e->reused) CHECK(!e->ssd.has_value());
        CHECK_EQ(t->stats.ssd_writes, 1u);
        CHECK_EQ(t->ssdEntries(), 1u);
        CHECK(g_log.count("shutdown: tier writes done") >= 1);
    }
    {
        TestServer srv(su);
        tier::Tier* t = srv.tierp();
        g_log.clear();
        srv.onEngine([&] {
            CHECK_EQ(t->ssdEntries(), 1u);
            CHECK(t->find(sess_id) != nullptr);
            CHECK(t->find(one_id) == nullptr);
        });
        const auto p3 = makePrompt(3600, 704, p2);
        auto r = ask(srv, p3);
        CHECK(cachedTokens(r) >= p2.size());  // the reused session comes back from SSD
        CHECK(srv.tierStats().restores_ssd >= 1);
        auto r0 = ask(srv, p0);  // the one-shot prompt: cold, same output
        CHECK_EQ(cachedTokens(r0), 0u);
        CHECK_EQ(srv.model().poison(), 0u);
    }
    std::filesystem::remove_all(dir, ec);
}

// FIX-CACHE P2-4 (FR-CACHE), the agent pattern on one slot: the main agent's long session goes idle while a
// subagent with the same system prompt (another task) runs two turns; then the main agent resumes.
// supersede 1: before, the subagent's second turn cut the idle main entry to the system prompt (verified:
// resumed with 2505 cached of 8513); now it is only demoted and restored whole (exact output).
// supersede 0 (WHIRL_KV_SUPERSEDE=0): the baseline the demotion must match.
void testAgentIdleMain(bool supersede) {
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 16384;
    su.mc.pool_tokens = 16384;
    su.tier = true;
    su.tier_min = 512;
    su.eo.kv_supersede = supersede;
    const ChatBuild cb;
    const auto main1 = cb.conv(2500, 901, {{6000, 902}});
    const auto sub1 = cb.conv(2500, 901, {{500, 903}});
    TestServer srv(su);
    g_log.clear();
    const auto out_m1 = srv.model().greedyReference(main1, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(main1, 40))), decode(out_m1));
    const auto out_s1 = srv.model().greedyReference(sub1, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(sub1, 40))), decode(out_s1));
    const auto sub2 = cb.next(sub1, out_s1, 200, 904);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(sub2, 40))), decode(srv.model().greedyReference(sub2, 40, true)));
    if (supersede) CHECK(g_log.count("looks superseded") >= 1);  // the rule still marks it (system prompt shared)
    const auto main2 = cb.next(main1, out_m1, 200, 905);
    auto r = srv.post("/v1/completions", completionBody(main2, 40));
    CHECK_EQ(completionText(r), decode(srv.model().greedyReference(main2, 40, true)));
    std::fprintf(stderr, "  (agent supersede=%d: main resumed with %llu cached of %zu, restores_ram %llu, superseded %llu, demoted %llu)" "\n",
                 supersede ? 1 : 0, static_cast<unsigned long long>(cachedTokens(r)), main1.size(),
                 static_cast<unsigned long long>(srv.tierStats().restores_ram), static_cast<unsigned long long>(srv.tierStats().superseded),
                 static_cast<unsigned long long>(srv.tierStats().demoted));
    CHECK(cachedTokens(r) >= main1.size());
    CHECK(srv.tierStats().restores_ram >= 1);
    CHECK_EQ(srv.tierStats().superseded, 0u);
    if (supersede) CHECK(srv.tierStats().demoted >= 1);
    CHECK_EQ(srv.model().poison(), 0u);
}
void testAgentIdleMainNoSupersede() { testAgentIdleMain(false); }
void testAgentIdleMainSupersede() { testAgentIdleMain(true); }

// FIX-CACHE P3-3 (FR-CACHE): a branch from an earlier turn (edit an earlier message) restores a long
// session's inner checkpoint and takes the entry over (owner). Before: its spill updated the entry in place
// from the branch point, so the original later turns were gone from the tiers. Now the branch gets a new
// entry and the original session is restored whole when it resumes.
void testBranchFromEarlierTurn() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 16384;
    su.mc.pool_tokens = 16384;
    su.tier = true;
    su.tier_min = 512;
    su.eo.n_ck = 4;
    const ChatBuild cb;
    const auto t1 = cb.conv(2500, 921, {{3000, 922}});
    TestServer srv(su);
    g_log.clear();
    const auto o1 = srv.model().greedyReference(t1, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(t1, 40))), decode(o1));
    const auto t2 = cb.next(t1, o1, 6000, 923);
    const auto o2 = srv.model().greedyReference(t2, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(t2, 40))), decode(o2));
    // another conversation takes the slot (the session goes to the RAM tier)
    const auto u = makePrompt(3000, 924);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(u, 40))), decode(srv.model().greedyReference(u, 40, true)));
    // the branch: turn 2 edited (shares turn 1 only)
    const auto b2 = cb.next(t1, o1, 300, 925);
    auto rb = srv.post("/v1/completions", completionBody(b2, 40));
    CHECK_EQ(completionText(rb), decode(srv.model().greedyReference(b2, 40, true)));
    const std::uint64_t restores_b = srv.tierStats().restores_ram;
    // the original session resumes
    const auto t3 = cb.next(t2, o2, 200, 926);
    auto r = srv.post("/v1/completions", completionBody(t3, 40));
    CHECK_EQ(completionText(r), decode(srv.model().greedyReference(t3, 40, true)));
    std::fprintf(stderr, "  (branch: branch cached %llu, restores after branch %llu; original resumed with %llu cached of %zu)\n",
                 static_cast<unsigned long long>(cachedTokens(rb)), static_cast<unsigned long long>(restores_b),
                 static_cast<unsigned long long>(cachedTokens(r)), t2.size());
    CHECK(restores_b >= 1);                 // the branch did restore turn 1 from the tier
    CHECK(cachedTokens(rb) >= t1.size());
    CHECK(cachedTokens(r) >= t2.size());    // the original later turn survived
    CHECK_EQ(srv.model().poison(), 0u);
}

// FIX-CACHE P2-4: an agent's compress (same system prompt and first task message, the middle history
// dropped, a short summary) still cuts the old session to the shared part (same task lineage).
void testSupersedeCompressCuts() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 1;
    su.mc.slot_ctx = 16384;
    su.mc.pool_tokens = 16384;
    su.tier = true;
    su.tier_min = 512;
    const ChatBuild cb;
    const auto old1 = cb.conv(2500, 911, {{500, 912}, {8000, 913}});
    auto c1 = cb.conv(2500, 911, {{500, 912}, {300, 914}});
    TestServer srv(su);
    g_log.clear();
    const auto out_o = srv.model().greedyReference(old1, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(old1, 40))), decode(out_o));
    const auto out_c1 = srv.model().greedyReference(c1, 40, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(c1, 40))), decode(out_c1));
    const auto c2 = cb.next(c1, out_c1, 200, 915);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(c2, 40))), decode(srv.model().greedyReference(c2, 40, true)));
    srv.onEngine([] {});  // c2's spill (which applies the cut) runs after its response (REVIEW-ARCH3 P2-1)
    CHECK(g_log.count("superseded (compact / compress): cut") >= 1);
    CHECK(srv.tierStats().superseded >= 1);
    CHECK_EQ(srv.model().poison(), 0u);
}

// FIX-RC4-A P2-1 (RESTORE-EXC): a device copy throwing while a restore is under way -- in the first pump
// inside Tier::beginRestore (RAM restore: every piece is copied there) or in a later pump (SSD restore) --
// fails the restore cleanly through the engine: the request is prefilled cold (same output), no entry
// stays pinned, nothing stays loading / busy, and the entry restores again afterwards.
void testRestoreThrows() {
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_ssd_throw").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    su.eo.n_ck = 2;
    const auto pa = makePrompt(3000, 701);
    const auto pb = makePrompt(3200, 702);
    const auto outa = [&] {
        TestServer probe(baseSetup());
        return probe.model().greedyReference(pa, 40, true);
    }();
    std::vector<std::uint32_t> pa2 = pa;
    pa2.insert(pa2.end(), outa.begin(), outa.end());
    pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 703, pa2);
    const auto settled = [](TestServer& srv) {
        // the tier is touched by the engine thread only; wait until it is quiet, then look
        for (int i = 0; i < 300; ++i) {
            bool busy = false;
            srv.onEngine([&] {
                for (const tier::Entry* e : srv.tierp()->entries) busy = busy || e->io_busy || e->loading || e->pin > 0;
            });
            if (!busy) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    };
    {
        TestServer srv(su);
        auto r1 = srv.post("/v1/completions", completionBody(pa, 40));
        CHECK_EQ(completionText(r1), decode(outa));
        auto r2 = srv.post("/v1/completions", completionBody(pb, 40));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pb, 40, true)));
        // A's next turn would restore from RAM: its first restore copy throws (inside Tier::beginRestore)
        g_log.clear();
        srv.ops().failHostToDevCopy(1);
        auto r3 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK(!srv.ops().hostCopyFailArmed());  // the injected failure happened
        srv.ops().failHostToDevCopy(0);
        CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(settled(srv));  // the restore target is not left pinned (it could never be evicted again)
        CHECK_EQ(srv.tierStats().restores_ram, 0u);
        for (int i = 0; i < 400 && srv.ssdEntries() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK_EQ(srv.model().poison(), 0u);
    }
    {
        // restart: A's turn restores from SSD; a later restore copy throws (first pump or pollRestores)
        TestServer srv(su);
        CHECK(srv.ssdEntries() >= 1);
        g_log.clear();
        srv.ops().failHostToDevCopy(3);
        auto r = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK(!srv.ops().hostCopyFailArmed());
        srv.ops().failHostToDevCopy(0);
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(settled(srv));
        CHECK_EQ(srv.model().poison(), 0u);
        // nothing is stuck: the same prompt restores now (from RAM or SSD) and gives the same output
        auto r2 = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(settled(srv));
    }
    std::filesystem::remove_all(dir, ec);
}

// concurrent requests on the same evicted prefix: one restore (delay hit)
void testRestoreConcurrent() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 4;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 16384;
    su.tier = true;
    su.tier_min = 512;
    TestServer srv(su);
    const auto base = makePrompt(3000, 601);
    srv.post("/v1/completions", completionBody(base, 8));
    // fill the pool with other sessions so the base is evicted from VRAM
    for (std::uint32_t i = 0; i < 4; ++i) srv.post("/v1/completions", completionBody(makePrompt(3500, 610 + i), 8));
    g_log.clear();
    std::vector<std::vector<std::uint32_t>> ps;
    for (std::uint32_t i = 0; i < 3; ++i) ps.push_back(makePrompt(3000 + 8 + 200, 620 + i, [&] {
        auto b = base;
        auto o = srv.model().greedyReference(base, 8, true);
        b.insert(b.end(), o.begin(), o.end());
        return b;
    }()));
    std::vector<std::string> got(3);
    std::vector<std::thread> th;
    for (std::uint32_t i = 0; i < 3; ++i)
        th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(ps[i], 16))); });
    for (auto& t : th) t.join();
    for (std::uint32_t i = 0; i < 3; ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(ps[i], 16, true)));
    const auto st = srv.tierStats();
    if (g_verbose) std::fprintf(stderr, "  restores ram %llu ssd %llu, waits %zu\n", static_cast<unsigned long long>(st.restores_ram),
                                static_cast<unsigned long long>(st.restores_ssd), g_log.count("waiting for the restore"));
    CHECK(st.restores_ram >= 1);
    CHECK_EQ(srv.model().poison(), 0u);
    CHECK_EQ(srv.model().hidMismatch(), 0u);
}

// arch025-mutgap2 (mutant e2-requeue-active): item T3. Three requests on the same evicted prefix reach the engine in ONE
// loop iteration (the loop is held while they queue up): the first starts the restore, the other two are admitted with
// it, find a restore of their prefix in progress and go back to the queue (startAdmitted). A request that goes back is
// not active: /health "active" counts only running requests, so once everything is answered it is 0 again (a requeue that
// kept the admit's count would leave the server "busy" for ever: here 2 too many).
void testRestoreRequeueActive() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 4;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 16384;
    su.tier = true;
    su.tier_min = 512;
    TestServer srv(su);
    const auto base = makePrompt(3000, 601);
    srv.post("/v1/completions", completionBody(base, 8));
    for (std::uint32_t i = 0; i < 4; ++i) srv.post("/v1/completions", completionBody(makePrompt(3500, 610 + i), 8));  // base evicted from VRAM
    auto b = base;
    {
        const auto o = srv.model().greedyReference(base, 8, true);
        b.insert(b.end(), o.begin(), o.end());
    }
    std::vector<std::vector<std::uint32_t>> ps;
    for (std::uint32_t i = 0; i < 3; ++i) ps.push_back(makePrompt(3000 + 8 + 200, 620 + i, b));
    g_log.clear();
    // hold the engine loop (a call on the loop thread) until the three requests are queued
    std::atomic<bool> entered{false}, release{false};
    std::thread holder([&] {
        srv.onEngine([&] {
            entered = true;
            for (int i = 0; i < 5000 && !release.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    });
    for (int i = 0; i < 2000 && !entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(entered.load());
    std::vector<std::string> got(3);
    std::vector<std::thread> th;
    for (std::uint32_t i = 0; i < 3; ++i)
        th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", completionBody(ps[i], 16))); });
    for (int i = 0; i < 2000 && srv.engine().health().queued < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK_EQ(srv.engine().health().queued, static_cast<std::size_t>(3));
    release = true;
    holder.join();
    for (auto& t : th) t.join();
    for (std::uint32_t i = 0; i < 3; ++i) CHECK_EQ(got[i], decode(srv.model().greedyReference(ps[i], 16, true)));
    CHECK(g_log.count("waiting for the restore") >= 1);  // the two followers went back to the queue
    CHECK(srv.tierStats().restores_ram >= 1);
    for (int i = 0; i < 500 && (srv.engine().health().active != 0 || srv.engine().health().queued != 0); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK_EQ(srv.engine().health().active, 0u);
    CHECK_EQ(srv.engine().health().queued, static_cast<std::size_t>(0));
    CHECK_EQ(srv.model().poison(), 0u);
}

// arch025-mutgap2 (mutant e2-idle-stop): the idle engine is stopped (Ctrl+C while nothing runs). idleWait flushes the
// tier once and ends runLoop; a loop that went on one more iteration would flush (and print the tier line) a second time.
void testIdleStopFlushOnce() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 16384;
    su.tier = true;
    su.tier_min = 512;
    TestServer srv(su);
    const auto p = makePrompt(3000, 951);
    g_log.clear();
    auto r = srv.post("/v1/completions", completionBody(p, 8));
    CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 8, true)));
    for (int i = 0; i < 500 && (srv.engine().health().active != 0 || srv.engine().health().queued != 0); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK_EQ(srv.engine().health().active, 0u);
    // the idle engine polls the tier and prints its line once when the tier work is done; wait until that settled
    std::size_t n0 = g_log.count("kv tier | RAM");
    for (int i = 0, stable = 0; i < 100 && stable < 10; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const std::size_t n = g_log.count("kv tier | RAM");
        stable = n == n0 ? stable + 1 : 0;
        n0 = n;
    }
    CHECK(n0 >= 1);
    srv.stopEngine();  // the engine sits in idleWait: stop() ends it there
    CHECK_EQ(g_log.count("kv tier | RAM"), n0 + 1);  // exactly one flush, one tier line
}

// sampling: seeded requests reproduce (alone and under load), seeds differ
void testSampling() {
    TestServer srv(baseSetup());
    const auto p = makePrompt(400, 701);
    auto body = [&](int seed) {
        return std::format("{{\"prompt\":{},\"max_tokens\":40,\"temperature\":1.0,\"top_k\":8,\"top_p\":0.95,\"seed\":{},\"ignore_eos\":true}}",
                           idsJson(p), seed);
    };
    const std::string a = completionText(srv.post("/v1/completions", body(5)));
    const std::string b = completionText(srv.post("/v1/completions", body(5)));
    const std::string c = completionText(srv.post("/v1/completions", body(6)));
    CHECK_EQ(a, b);
    CHECK(a != c);
    // under load: 4 concurrent seeded requests
    std::vector<std::string> got(4);
    std::vector<std::thread> th;
    for (int i = 0; i < 4; ++i) th.emplace_back([&, i] { got[i] = completionText(srv.post("/v1/completions", body(5))); });
    for (auto& t : th) t.join();
    for (const auto& g : got) CHECK_EQ(g, a);
    CHECK_EQ(srv.model().poison(), 0u);
}

// v0252-e1p1 (PLAN V1-93 P1a): WHIRL_SPEC_ACC, the device accept decision (port of feat026-acc / feat026-acc-r1)
#include "spec_acc_tests.inc"
// v0252-e1p1b (PLAN V1-93 P1b): WHIRL_E1, the next cycle's inputs on the device (synchronous cycle)
#include "e1_inputs_tests.inc"

// stop strings and end-of-turn
void testStopAndEos() {
    ServerSetup su = baseSetup();
    su.mc.eos_rate = 0.03;
    TestServer srv(su);
    const auto p = makePrompt(500, 801);
    const auto ref = srv.model().greedyReference(p, 400, false);
    auto r = srv.post("/v1/completions",
                      std::format("{{\"prompt\":{},\"max_tokens\":400,\"temperature\":0}}", idsJson(p)));
    const json::Value v = parseBody(r);
    CHECK_EQ(completionText(r), decode(ref));
    const std::string fr = v.get("choices")->asArray()[0].get("finish_reason")->asString();
    CHECK_EQ(fr, std::string(ref.size() < 400 ? "stop" : "length"));
    // a stop string inside the reference text
    const std::string full = decode(ref);
    if (full.size() > 30) {
        const std::string stop = full.substr(full.size() / 2, 6);
        auto r2 = srv.post("/v1/completions", std::format("{{\"prompt\":{},\"max_tokens\":400,\"temperature\":0,\"stop\":[{}]}}",
                                                          idsJson(p), [&] {
                                                              std::string s;
                                                              appendJsonStr(s, stop);
                                                              return s;
                                                          }()));
        const std::string t2 = completionText(r2);
        CHECK_EQ(t2, full.substr(0, full.find(stop)));
        CHECK(parseBody(r2).get("choices")->asArray()[0].get("finish_reason")->asString() == "stop");
    }
    CHECK_EQ(srv.model().poison(), 0u);
}

// ---------------------------------------------------------------------------
// vision (image_url parts) against the mock encoder

// 24-bit BMP (bottom-up rows, 4-byte padded) of a w x h image with a pattern from seed
std::string makeBmp(int w, int h, int seed) {
    const int row = (w * 3 + 3) / 4 * 4;
    const int size = 54 + row * h;
    std::string b(static_cast<std::size_t>(size), '\0');
    auto put32 = [&](int at, std::uint32_t v) {
        for (int i = 0; i < 4; ++i) b[static_cast<std::size_t>(at + i)] = static_cast<char>((v >> (8 * i)) & 0xff);
    };
    b[0] = 'B';
    b[1] = 'M';
    put32(2, static_cast<std::uint32_t>(size));
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<std::uint32_t>(w));
    put32(22, static_cast<std::uint32_t>(h));
    b[26] = 1;
    b[28] = 24;
    put32(34, static_cast<std::uint32_t>(row * h));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                b[static_cast<std::size_t>(54 + y * row + x * 3 + c)] = static_cast<char>((x * 7 + y * 13 + c * 50 + seed * 31) & 0xff);
    return b;
}

std::string b64enc(const std::string& s) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    std::size_t i = 0;
    for (; i + 2 < s.size(); i += 3) {
        const std::uint32_t v = (static_cast<std::uint8_t>(s[i]) << 16) | (static_cast<std::uint8_t>(s[i + 1]) << 8) | static_cast<std::uint8_t>(s[i + 2]);
        o += T[v >> 18];
        o += T[(v >> 12) & 63];
        o += T[(v >> 6) & 63];
        o += T[v & 63];
    }
    if (i + 1 == s.size()) {
        const std::uint32_t v = static_cast<std::uint8_t>(s[i]) << 16;
        o += T[v >> 18];
        o += T[(v >> 12) & 63];
        o += "==";
    } else if (i + 2 == s.size()) {
        const std::uint32_t v = (static_cast<std::uint8_t>(s[i]) << 16) | (static_cast<std::uint8_t>(s[i + 1]) << 8);
        o += T[v >> 18];
        o += T[(v >> 12) & 63];
        o += T[(v >> 6) & 63];
        o += '=';
    }
    return o;
}

std::string imagePart(const std::string& url) { return R"({"type":"image_url","image_url":{"url":")" + url + R"("}})"; }

std::string visBody(const std::vector<std::string>& parts, const std::string& q, int max_tokens = 16, const std::string& extra = "") {
    std::string c = "[";
    for (const auto& p : parts) c += p + ",";
    std::string qs;
    appendJsonStr(qs, q);
    c += R"({"type":"text","text":)" + qs + "}]";
    return R"({"messages":[{"role":"user","content":)" + c + "}]" +
           std::format(R"(,"max_tokens":{},"temperature":0,"ignore_eos":true,"chat_template_kwargs":{{"enable_thinking":false}}{}}})", max_tokens, extra);
}

std::string chatContent(const HttpResult& r) {
    const json::Value v = parseBody(r);
    const json::Value* ch = v.get("choices");
    if (!ch || !ch->isArray() || ch->asArray().empty()) return "<no choices>";
    const json::Value* m = ch->asArray()[0].get("message");
    const json::Value* t = m ? m->get("content") : nullptr;
    return t && t->isString() ? t->asString() : "<no content>";
}

std::int64_t promptTokens(const HttpResult& r) {
    const json::Value v = parseBody(r);
    const json::Value* u = v.get("usage");
    const json::Value* p = u ? u->get("prompt_tokens") : nullptr;
    return p ? p->asInt() : -1;
}

void testVision() {
    // base64 decoder (prototype semantics: padded when len % 4 == 0, else unpadded; zero leftover bits)
    {
        std::vector<std::uint8_t> o;
        CHECK(base64Decode("aGVsbG8=", o) && std::string(o.begin(), o.end()) == "hello");
        CHECK(base64Decode("aGVsbG8", o) && std::string(o.begin(), o.end()) == "hello");
        CHECK(base64Decode("", o) && o.empty());
        CHECK(!base64Decode("aGVsbG9", o));  // non-zero leftover bits
        CHECK(!base64Decode("aGV=bG8=", o));
        CHECK(!base64Decode("aGVsbG8*", o));
        CHECK(!base64Decode("aGVsbA=", o));  // padding without a multiple of 4
    }
    // no mmproj: the prototype's message
    {
        ServerSetup su;
        TestServer srv(su);
        auto r = srv.post("/v1/chat/completions", visBody({imagePart("data:image/bmp;base64," + b64enc(makeBmp(64, 48, 1)))}, "What is this?"));
        CHECK_EQ(r.status, 400);
        CHECK(r.body.find("image content needs an mmproj") != std::string::npos);
    }
    ServerSetup su;
    su.vision = true;
    su.mc.slot_ctx = 16384;
    TestServer srv(su);
    MockVision& mv = *srv.vision();
    const std::string img1 = "data:image/bmp;base64," + b64enc(makeBmp(300, 200, 1));
    const std::string img2 = "data:image/bmp;base64," + b64enc(makeBmp(300, 200, 2));
    // 300 x 200 -> 288 x 192 (smart resize, multiple of 32) -> 9 x 6 = 54 image tokens
    auto text_only = srv.post("/v1/chat/completions", visBody({}, "What is this?"));
    CHECK_EQ(text_only.status, 200);
    const std::int64_t n_text = promptTokens(text_only);
    auto a = srv.post("/v1/chat/completions", visBody({imagePart(img1)}, "What is this?"));
    CHECK_EQ(a.status, 200);
    // the placeholder (vision_start, image_pad, vision_end = 3 tokens) replaced by 54 image tokens + start / end
    CHECK_EQ(promptTokens(a), n_text + 3 - 1 + 54);
    CHECK_EQ(mv.encodes.load(), 1);
    CHECK_EQ(srv.engine().stats().vis_enc, 1u);
    // same prompt again: fully reused (no embeddings needed)
    auto a2 = srv.post("/v1/chat/completions", visBody({imagePart(img1)}, "What is this?"));
    CHECK_EQ(chatContent(a2), chatContent(a));
    CHECK(static_cast<std::int64_t>(cachedTokens(a2)) >= promptTokens(a2) - 1);
    CHECK_EQ(mv.encodes.load(), 1);
    // same image, different question: the embeddings come from the cache
    auto b = srv.post("/v1/chat/completions", visBody({imagePart(img1)}, "Describe the colors."));
    CHECK_EQ(b.status, 200);
    CHECK_EQ(mv.encodes.load(), 1);
    CHECK_EQ(srv.engine().stats().vis_hit, 1u);
    // a different image: new ids (no reuse of the first image), one more encode
    auto c = srv.post("/v1/chat/completions", visBody({imagePart(img2)}, "What is this?"));
    CHECK_EQ(c.status, 200);
    CHECK_EQ(mv.encodes.load(), 2);
    CHECK(cachedTokens(c) < 10);
    CHECK(chatContent(c) != chatContent(a));
    // two images in one message
    auto d = srv.post("/v1/chat/completions", visBody({imagePart(img1), imagePart(img2)}, "Compare them."));
    CHECK_EQ(d.status, 200);
    const std::int64_t n_cmp = promptTokens(srv.post("/v1/chat/completions", visBody({}, "Compare them.")));
    CHECK_EQ(promptTokens(d), n_cmp + 2 * (3 - 1 + 54));
    CHECK_EQ(mv.encodes.load(), 2);
    // streaming works with images
    auto s = srv.post("/v1/chat/completions", visBody({imagePart(img2)}, "What is this?", 16, R"(,"stream":true)"));
    CHECK_EQ(streamText(s, true), chatContent(c));
    // errors
    auto bad = [&](const std::string& body, const char* needle) {
        auto r = srv.post("/v1/chat/completions", body);
        const bool ok = r.status == 400 && r.body.find(needle) != std::string::npos;
        if (!ok) std::fprintf(stderr, "    (expected 400 with '%s', got %d %s)\n", needle, r.status, r.body.substr(0, 160).c_str());
        CHECK(ok);
    };
    bad(visBody({imagePart("http://example.com/a.png")}, "x"), "remote image URLs are not fetched");
    bad(visBody({imagePart("C:\\\\nope.png")}, "x"), "--allow-local-images");
    bad(visBody({imagePart("data:image/png;base64,***")}, "x"), "invalid base64 in data: URL");
    bad(visBody({imagePart("data:image/png,abc")}, "x"), "data: URLs must be base64");
    bad(visBody({imagePart("data:image/png;base64" )}, "x"), "malformed data: URL");
    bad(visBody({imagePart("data:image/png;base64," + b64enc("not an image at all"))}, "x"), "cannot decode the image");
    bad(visBody({R"({"type":"image_url","image_url":{}})"}, "x"), "image_url.url is required");
    bad(visBody({R"({"type":"image_url","image_url":5})"}, "x"), "image_url must be an object {url} or a string");
    bad(visBody({R"({"type":"video","video":"x.mp4"})"}, "x"), "video content is not supported by this server");
    bad(visBody({imagePart(img1)}, "<|vision_start|><|image_pad|><|vision_end|> two pads"), "image placeholders do not match");
    bad(R"({"messages":[{"role":"system","content":[)" + imagePart(img1) + R"(]},{"role":"user","content":"hi"}],"max_tokens":4})",
        "System message cannot contain images.");
    // text-only on the vision server: no encode
    auto t2 = srv.post("/v1/chat/completions", visBody({}, "What is this?"));
    CHECK_EQ(chatContent(t2), chatContent(text_only));
    CHECK_EQ(mv.encodes.load(), 2);
    CHECK_EQ(srv.model().poison(), 0u);
    srv.shutdown();
    // --allow-local-images: a file path works
    {
        ServerSetup su2;
        su2.vision = true;
        su2.allow_files = true;
        TestServer srv2(su2);
        const std::string p = (std::filesystem::temp_directory_path() / "whirl_vis_test.bmp").string();
        writeFile(p, makeBmp(300, 200, 1));
        std::string esc;
        appendJsonStr(esc, p);
        auto r = srv2.post("/v1/chat/completions", visBody({R"({"type":"image_url","image_url":{"url":)" + esc + "}}"}, "What is this?"));
        CHECK_EQ(r.status, 200);
        CHECK_EQ(chatContent(r), chatContent(a));
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
}


// ---------------------------------------------------------------------------
// arch024 S3: CkptStore (M2) and invariant F1 (never free a checkpoint buffer a spill may still read), on NullBackend's
// tracking mode (stream order). A spill is modelled the way Tier::copyOut + Tier::fence do it: copies that read the
// checkpoint buffers on a tier stream, then the slot's spill_ev recorded on that stream.

std::uint64_t al256(std::uint64_t x) { return (x + 255) / 256 * 256; }

// ---------------------------------------------------------------------------
// arch024-S4 PagePool (M3). Modeled on vLLM tests/v1/core/test_prefix_caching.py (shared-prefix ref counts, free
// queue order, eviction order) and llama.cpp's "a failed find_slot changes nothing" (progress/arch024-S4.PRIOR_ART.md).

struct PpRig {
    NullBackend nb;
    std::unique_ptr<MockModel> model;
    std::unique_ptr<PagePool> pool;
    device::Stream ts = nullptr;  // the tier stream (quarantine events)
    std::vector<KvArr> arrs;
    explicit PpRig(std::uint32_t pages = 8, std::vector<std::uint32_t> extra = {}) {
        MockConfig mc;
        mc.parallel = 2;
        mc.pool_tokens = pages * kv_page;
        mc.kv_extra_rows = std::move(extra);
        model = std::make_unique<MockModel>(nb, tok(), mc);
        pool = std::make_unique<PagePool>(nb, *model);
        arrs = model->kvArrays();
        pool->init(model->poolPages(), arrs);
        ts = nb.streamCreateNonBlocking();
    }
    ~PpRig() { nb.streamDestroy(ts); }
    // holders of every page counted once per holder: free + quarantined + held == pages (no page lost or doubled)
    std::size_t refSum() const {
        std::size_t n = 0;
        for (std::uint32_t p = 0; p < pool->pages(); ++p) n += pool->refCount(static_cast<std::int32_t>(p));
        return n;
    }
    // work on the tier stream that the next event there covers (a spill still reading)
    void spillWork() {
        static std::uint8_t buf[64];
        nb.copyAsync(reinterpret_cast<DevPtr>(buf), reinterpret_cast<DevPtr>(buf + 32), 16, ts);
    }
};

// scripted evictor: each call frees the next holder's pages (unref), false when none is left
struct ListEvictor final : PagePool::Evictor {
    PagePool& pool;
    std::vector<std::vector<std::int32_t>*> victims;
    std::size_t calls = 0;
    explicit ListEvictor(PagePool& p) : pool(p) {}
    bool evictOne() override {
        ++calls;
        for (auto* v : victims) {
            if (v->empty()) continue;
            pool.unref(*v);
            v->clear();
            return true;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// arch024-S5a: PrefixStore (M4) driven directly: the chunk schedule, the COLD-RESUME table, cacheMatch / pickSlot,
// the shared prefix table (match / eviction) and the TAIL-CK point. Synthetic chat ids, no model.

namespace ps_test {
constexpr std::uint32_t kImStart = 1, kImEnd = 2, kNl = 3, kSystem = 4, kThink = 5, kVisEnd = 6;

chat::ChatTokens chatIds() {
    chat::ChatTokens ct;
    ct.im_start = kImStart;
    ct.im_end = kImEnd;
    ct.nl = kNl;
    ct.system = kSystem;
    ct.think = kThink;
    return ct;
}

// n tokens: filler 1000 + i (seed shifts it, so two seeds share nothing); sys > 0: a leading system message whose
// boundary (the next <|im_start|>) is at sys; think: ends with "<think>" "\n"
std::vector<std::uint32_t> prompt(std::size_t n, std::size_t sys = 0, bool think = false, std::uint32_t seed = 0) {
    std::vector<std::uint32_t> t(n);
    for (std::size_t i = 0; i < n; ++i) t[i] = 1000 + seed * 1000000 + static_cast<std::uint32_t>(i);
    if (sys > 0) {
        t[0] = kImStart;
        t[1] = kSystem;
        t[sys - 2] = kImEnd;
        t[sys - 1] = kNl;
        t[sys] = kImStart;
    }
    if (think) {
        t[n - 2] = kThink;
        t[n - 1] = kNl;
    }
    return t;
}

PrefixStore::Config cfgFor(bool precise) {
    PrefixStore::Config c;
    c.cold_resume = precise;  // --precise turns COLD-RESUME on; balance / fast leave it off
    c.sys_min = sched::sys_min_default;
    c.kv_page = kv_page;
    return c;
}

void setCk(Ckpt& c, std::uint32_t pos, const char* kind, std::uint64_t seq) {
    c.valid = true;
    c.pos = pos;
    c.kind = kind;
    c.seq = seq;
    c.has_logits = true;
}

struct TSlot : SlotPrefix {
    bool idle = true;
};
}  // namespace ps_test

void testPrefixStore() {
    using namespace ps_test;
    const chat::ChatTokens ct = chatIds();
    // ---- the chunk schedule: the store's functions are the prefill_schedule.h ones over the prompt's splits
    {
        PrefixStore st(ct, cfgFor(false));
        const auto a = prompt(9500, 3000);
        CHECK_EQ(ct.sysBoundary(a), std::size_t{3000});
        CHECK_EQ(st.sysSplit(a), 3000u);
        CHECK_EQ(st.sysSplit(prompt(9500, 1000)), 0u);  // shorter than sys_min (2048): no split
        CHECK_EQ(st.sysSplit(prompt(9500)), 0u);        // no system message
        PrefixStore::Config off = cfgFor(false);
        off.sys_min = 0;  // WHIRL_SYS_MIN=0
        CHECK_EQ(PrefixStore(ct, off).sysSplit(a), 0u);
        CHECK(st.imgSplits(a).empty());  // no mmproj
        const std::vector<std::uint32_t> noimg;
        bool same = true;
        const std::vector<std::vector<std::uint32_t>> ps = {prompt(9500), prompt(9500, 3000), prompt(9500, 0, true),
                                                            prompt(20000, 2500, true)};
        for (const auto& p : ps) {
            const std::size_t sys = sched::sysSplit(ct.sysBoundary(p), p.size(), sched::sys_min_default);
            const std::size_t th = ct.thinkOpenSplit(p);
            for (std::size_t x = 0; x <= p.size(); x += 37) {
                same = same && st.onSchedule(p, x) == sched::onSchedule(p.size(), sys, th, noimg, x);
                same = same && st.schedFloor(p, x) == sched::schedFloor(p.size(), sys, th, noimg, x);
            }
        }
        CHECK(same);
        // known points (no system message, 9500 tokens): 1024-token chunks, the 1308-token tail split at 9216
        const auto b = prompt(9500);
        CHECK(st.onSchedule(b, 0) && st.onSchedule(b, 4096) && st.onSchedule(b, 8192) && st.onSchedule(b, 9216));
        CHECK(!st.onSchedule(b, 4100) && !st.onSchedule(b, 8256));
        CHECK(st.onSchedule(a, 3000) && st.onSchedule(a, 4024) && !st.onSchedule(a, 3072));  // chunks restart at sys
        // vision: image ends at >= ck_min are splits once an mmproj is attached
        std::vector<std::uint32_t> v = prompt(6000);
        for (std::size_t i = 1500; i < 2100; ++i) v[i] = qwen35::image_id_base + 7;
        v[2100] = kVisEnd;
        st.setVision({true, kVisEnd, sched::img_split_min_default});
        CHECK(st.imgSplits(v) == (std::vector<std::uint32_t>{2101}));
        CHECK(st.onSchedule(v, 2101) && !st.onSchedule(v, 2048));
        st.setVision({true, kVisEnd, 4000});  // the image ends below ck_min: no split
        CHECK(st.imgSplits(v).empty());
        st.setVision({});
        CHECK(st.imgSplits(v).empty());
    }
    // ---- COLD-RESUME table: precise / balance x checkpoint kind x on / off the schedule of the new prompt
    {
        struct Row {
            bool precise;
            const char* kind;
            bool on;
            bool ok;
        };
        const Row rows[] = {
            {false, "prompt-end", true, true}, {false, "prompt-end", false, true},
            {false, "think-open", true, true}, {false, "think-open", false, true},
            {false, "gen-end", true, true},    {false, "gen-end", false, true},
            {false, "system", true, true},     {false, "system", false, true},
            {false, "prefix", true, true},     {false, "prefix", false, true},
            {false, "restored", true, true},   {false, "restored", false, true},
            {true, "prompt-end", true, true},  {true, "prompt-end", false, false},
            {true, "think-open", true, true},  {true, "think-open", false, false},
            {true, "gen-end", true, false},    {true, "gen-end", false, false},
            {true, "system", true, true},      {true, "system", false, false},
            {true, "prefix", true, true},      {true, "prefix", false, false},
            {true, "restored", true, true},    {true, "restored", false, false},
        };
        const auto toks = prompt(10000);  // schedule 0, 1024, ..., 8192, 9216, 10000
        const std::uint32_t pos_on = 4096, pos_off = 4100;
        int bad = 0;
        for (const Row& r : rows) {
            PrefixStore st(ct, cfgFor(r.precise));
            const std::uint32_t pos = r.on ? pos_on : pos_off;
            if (st.resumeOk(toks, pos, ckKindCode(r.kind)) != r.ok) {
                ++bad;
                std::fprintf(stderr, "  resumeOk %s %s %s: expected %d\n", r.precise ? "precise" : "balance", r.kind,
                             r.on ? "on" : "off", r.ok ? 1 : 0);
            }
            // the same rule through cacheMatch: one checkpoint of that kind at pos in a slot that cached the prompt
            TSlot sl;
            sl.cache_tokens = toks;
            sl.ckpts.resize(3);
            setCk(sl.ckpts[1], pos, r.kind, 1);
            const PrefixStore::Match m = st.cacheMatch(sl, toks);
            const bool used = m.ck == &sl.ckpts[1] && m.reuse == pos && m.lcp == toks.size();
            const bool none = m.ck == nullptr && m.reuse == 0 && m.lcp == toks.size();
            if (r.ok ? !used : !none) {
                ++bad;
                std::fprintf(stderr, "  cacheMatch %s %s %s: reuse %u\n", r.precise ? "precise" : "balance", r.kind,
                             r.on ? "on" : "off", m.reuse);
            }
            // the slot's checkpoints are untouched (the filter works on a copy)
            if (!sl.ckpts[1].valid) ++bad;
        }
        CHECK_EQ(bad, 0);
        CHECK_EQ(int{ckKindCode("gen-end")}, 3);
        CHECK_EQ(std::string(ckKindStr(ckKindCode("prefix"))), std::string("prefix"));
        CHECK_EQ(std::string(ckKindStr(0)), std::string("restored"));
        // an older turn's gen-end (9000) and a cold 'prefix' (8192): balance resumes at the longer, precise at the cold
        TSlot sl;
        sl.cache_tokens = toks;
        sl.ckpts.resize(3);
        setCk(sl.ckpts[0], 9000, "gen-end", 2);
        setCk(sl.ckpts[2], 8192, "prefix", 1);
        const auto more = prompt(10500);  // the same prefix, 500 tokens more
        CHECK_EQ(PrefixStore(ct, cfgFor(false)).cacheMatch(sl, more).reuse, 9000u);
        const PrefixStore::Match mp = PrefixStore(ct, cfgFor(true)).cacheMatch(sl, more);
        CHECK(mp.ck == &sl.ckpts[2] && mp.reuse == 8192 && mp.lcp == 10000);
        // a checkpoint past the common prefix is never used
        CHECK_EQ(PrefixStore(ct, cfgFor(false)).cacheMatch(sl, prompt(10000, 0, false, 1)).reuse, 0u);
        // --no-prefix-cache: nothing matches
        PrefixStore::Config dis = cfgFor(false);
        dis.enabled = false;
        CHECK_EQ(PrefixStore(ct, dis).cacheMatch(sl, more).reuse, 0u);
    }
    // ---- shared prefix checkpoints: match (prefix, on the schedule, longest) and the replacement victim
    {
        PrefixStore st(ct, cfgFor(false));
        auto& sp = st.spes();
        sp.resize(3);
        const auto a = prompt(9500, 3000);
        auto keep = [&](Spe& s, std::size_t n, const char* kind, std::uint64_t used) {
            s.valid = true;
            s.n = static_cast<std::uint32_t>(n);
            s.kind = kind;
            s.tokens.assign(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n));
            s.last_used = used;
        };
        CHECK(st.speMatch(a) == nullptr);
        keep(sp[0], 3000, "system", 5);
        CHECK(st.speMatch(a) == &sp[0]);
        CHECK(st.speMatch(prompt(9500, 3000, false, 1)) == nullptr);  // another system message
        CHECK(st.speMatch(std::span<const std::uint32_t>(a).subspan(0, 3000)) == nullptr);  // n must be < the prompt
        keep(sp[1], 5048, "prefix", 6);  // longer and on the schedule (3000 + 2 x 1024)
        CHECK(st.speMatch(a) == &sp[1]);
        keep(sp[2], 7000, "prefix", 7);  // longer but off the new prompt's schedule
        CHECK(st.onSchedule(a, 5048) && !st.onSchedule(a, 7000));
        CHECK(st.speMatch(a) == &sp[1]);
        // victim: a free entry first, else the least recently used one that is not pinned
        sp[2].valid = false;
        CHECK_EQ(st.cache().sharedVictim(sp), 2);
        keep(sp[2], 7000, "prefix", 7);
        CHECK_EQ(st.cache().sharedVictim(sp), 0);
        sp[0].pin = true;
        CHECK_EQ(st.cache().sharedVictim(sp), 1);
        sp[1].pin = sp[2].pin = true;
        CHECK_EQ(st.cache().sharedVictim(sp), -1);
        sp[0].pin = sp[1].pin = sp[2].pin = false;
        CHECK_EQ(st.cache().findShared(sp, std::span<const std::uint32_t>(a).subspan(0, 5048)), 1);
        CHECK_EQ(st.cache().findShared(sp, std::span<const std::uint32_t>(a).subspan(0, 5000)), -1);
        // pickSlot: the shared entry counts for every free slot, so the tie goes to the least recently used slot;
        // a slot whose own checkpoint resumes further wins; a busy slot is never picked
        std::vector<TSlot> slots(3);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i].ckpts.resize(3);
            slots[i].last_used = 10 + i;
        }
        auto avail = [](const TSlot& s) { return s.idle; };
        CHECK(st.pickSlot(std::span<TSlot>(slots), a, avail) == &slots[0]);
        slots[2].cache_tokens = a;
        setCk(slots[2].ckpts[0], 8192, "prompt-end", 1);
        CHECK(st.pickSlot(std::span<TSlot>(slots), a, avail) == &slots[2]);
        slots[2].idle = false;
        CHECK(st.pickSlot(std::span<TSlot>(slots), a, avail) == &slots[0]);
        slots[0].last_used = 20;
        CHECK(st.pickSlot(std::span<TSlot>(slots), a, avail) == &slots[1]);
        for (TSlot& s : slots) s.idle = false;
        CHECK(st.pickSlot(std::span<TSlot>(slots), a, avail) == nullptr);
        // no shared entry and no own checkpoint: plain LRU over the free slots (llama.cpp's fallback too)
        for (Spe& s : sp) s.valid = false;
        slots[0].idle = slots[1].idle = true;
        CHECK(st.pickSlot(std::span<TSlot>(slots), prompt(4000, 0, false, 2), avail) == &slots[1]);
    }
    // ---- TAIL-CK: the slot checkpoint at the start of the prompt's last schedule chunk
    {
        const PrefixStore bal(ct, cfgFor(false)), pre(ct, cfgFor(true));
        auto slotFor = [](std::size_t n_ck) {
            TSlot s;
            s.ckpts.resize(n_ck);
            s.on_sched = true;
            return s;
        };
        TSlot s = slotFor(3);
        const auto big = prompt(9500);
        CHECK_EQ(bal.tailCk(s, big), 9216u);
        CHECK_EQ(pre.tailCk(s, big), 9216u);
        const auto small = prompt(4000);  // below tail_ck_min (4096): balance keeps none, precise always keeps one
        CHECK_EQ(bal.tailCk(s, small), 0u);
        CHECK_EQ(pre.tailCk(s, small), 3072u);
        CHECK_EQ(bal.tailCk(slotFor(2), big), 0u);  // fewer than ckpt_keep_prefix_min checkpoints
        TSlot off = slotFor(3);
        off.on_sched = false;  // resumed off the cold schedule
        CHECK_EQ(bal.tailCk(off, big), 0u);
        PrefixStore::Config nt = cfgFor(false);
        nt.tail_ck = false;  // WHIRL_TAIL_CK=0
        CHECK_EQ(PrefixStore(ct, nt).tailCk(s, big), 0u);
        s.reuse = 9216;  // resumes there already
        CHECK_EQ(bal.tailCk(s, big), 0u);
        s.reuse = 0;
        std::uint32_t SlotPrefix::* const others[] = {&SlotPrefix::sys_split, &SlotPrefix::lcp_ck, &SlotPrefix::img_ck};
        for (std::uint32_t SlotPrefix::* f : others) {
            TSlot t = slotFor(3);
            t.*f = 9216;  // another checkpoint is kept there
            CHECK_EQ(bal.tailCk(t, big), 0u);
        }
        // think-open prompt (9500, the split at 9499): balance drops the tail (it is the think-open split itself),
        // precise moves it one schedule point earlier (the think-open split moves with the conversation)
        const auto th = prompt(9500, 0, true);
        TSlot t = slotFor(3);
        t.pf_split = static_cast<std::uint32_t>(ct.thinkOpenSplit(th));
        CHECK_EQ(t.pf_split, 9499u);
        CHECK_EQ(bal.tailCk(t, th), 0u);
        CHECK_EQ(pre.tailCk(t, th), 9216u);
        // with a system message the chunks restart at it: 3000 + 6 x 1024 = 9144, tail 356 tokens
        CHECK_EQ(bal.tailCk(s, prompt(9500, 3000)), 9144u);
    }
}

// arch024-S5a: the image-end split through the engine (attachVision passes the vision splits to the PrefixStore).
// With WHIRL_VIS_CKPT_MIN low enough for the mock's 54-token image, the first request keeps a shared 'prefix'
// checkpoint at the end of the image; the default (1024) keeps none for it.
void testVisionSplitEngine() {
    const std::string img = "data:image/bmp;base64," + b64enc(makeBmp(300, 200, 3));
    for (const std::uint32_t ck_min : {16u, 1024u}) {
        ServerSetup su;
        su.vision = true;
        su.mc.slot_ctx = 16384;
        su.vis_ck_min = ck_min;
        TestServer srv(su);
        const std::size_t before = g_log.count("at the end of the image @");
        auto a = srv.post("/v1/chat/completions", visBody({imagePart(img)}, "What is this?"));
        CHECK_EQ(a.status, 200);
        const std::size_t kept = g_log.count("at the end of the image @") - before;
        if (ck_min == 16) {
            CHECK_EQ(kept, 1u);
            CHECK(srv.engine().stats().spe_new >= 1);
        } else {
            CHECK_EQ(kept, 0u);
        }
    }
}

void testPagePool() {
    // ---- init and the free order: increasing page ids, then LIFO reuse (free stack like vLLM's free queue tail)
    {
        PpRig r(8);
        CHECK_EQ(r.pool->pages(), 8u);
        CHECK_EQ(r.pool->freeCount(), 8u);
        CHECK_EQ(r.refSum(), 0u);
        std::vector<std::int32_t> got;
        for (int i = 0; i < 3; ++i) got.push_back(*r.pool->takeFree());
        CHECK(got == (std::vector<std::int32_t>{0, 1, 2}));
        CHECK_EQ(r.pool->refCount(1), 1u);
        const std::int32_t one[] = {1};
        r.pool->unref(one);
        CHECK_EQ(r.pool->refCount(1), 0u);
        CHECK_EQ(r.pool->takeFree(), std::optional<std::int32_t>(1));  // the page just freed comes back first
        CHECK_EQ(r.pool->takeFree(), std::optional<std::int32_t>(3));
        CHECK_EQ(r.pool->freeCount(), 4u);
        CHECK_EQ(r.pool->reclaimable(), 4u);
        CHECK_EQ(PagePool::pagesFor(0), 0u);
        CHECK_EQ(PagePool::pagesFor(1), 1u);
        CHECK_EQ(PagePool::pagesFor(kv_page), 1u);
        CHECK_EQ(PagePool::pagesFor(kv_page + 1), 2u);
        // init again (govResize): every page free, no holder
        r.pool->init(5, r.arrs);
        CHECK_EQ(r.pool->freeCount(), 5u);
        CHECK_EQ(r.refSum(), 0u);
        CHECK_EQ(r.pool->takeFree(), std::optional<std::int32_t>(0));
    }
    // ---- shared prefix: ref counts (vLLM test_prefill: two requests on one prefix -> ref_cnt 2)
    {
        PpRig r(8);
        ListEvictor ev(*r.pool);
        std::vector<std::int32_t> a, b;
        CHECK(r.pool->ensure(a, 0, 3 * kv_page, ev));
        CHECK(a == (std::vector<std::int32_t>{0, 1, 2}));
        // b shares a's first two pages (attachSpe / createSpe: ref + push)
        for (std::size_t i = 0; i < 2; ++i) {
            r.pool->ref(a[i]);
            b.push_back(a[i]);
        }
        CHECK_EQ(r.pool->refCount(0), 2u);
        CHECK_EQ(r.pool->refCount(1), 2u);
        CHECK_EQ(r.pool->refCount(2), 1u);
        CHECK(r.pool->sharedFrom(a, 0));
        CHECK(r.pool->sharedFrom(a, kv_page + 1));       // keep 1: page 1 still shared
        CHECK(!r.pool->sharedFrom(a, 2 * kv_page + 1));  // keep 2: only page 2 from there, own
        CHECK(!r.pool->sharedFrom(a, 3 * kv_page + 1));  // keep past the list
        CHECK_EQ(r.pool->soleOwned(a), 1u);
        CHECK_EQ(r.pool->soleOwned(b), 0u);
        // b goes: nothing freed (a still holds them)
        r.pool->unref(b);
        b.clear();
        CHECK_EQ(r.pool->freeCount(), 5u);
        CHECK_EQ(r.pool->refCount(0), 1u);
        CHECK(!r.pool->sharedFrom(a, 0));
        r.pool->unref(a);
        a.clear();
        CHECK_EQ(r.pool->freeCount(), 8u);
        CHECK_EQ(r.refSum(), 0u);
        CHECK_EQ(ev.calls, 0u);
    }
    // ---- copy: every pool array, page length kv_page * row, at the page offsets (f16 K/V and q8h / q4 shaped K, V,
    // K scales, V scales)
    for (const auto& extra : {std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{8, 8}, std::vector<std::uint32_t>{4, 12}}) {
        PpRig r(4, extra);
        for (const KvArr& x : r.arrs) {
            auto* p = reinterpret_cast<std::uint8_t*>(x.base);
            const std::uint64_t len = static_cast<std::uint64_t>(kv_page) * x.row;
            for (std::uint64_t i = 0; i < len; ++i) p[1 * len + i] = static_cast<std::uint8_t>(i * 7 + x.row);
        }
        const std::uint64_t c0 = r.nb.copyCalls(), b0 = r.nb.copiedBytes();
        r.pool->copy(3, 1);
        CHECK_EQ(r.nb.copyCalls() - c0, r.arrs.size());
        std::uint64_t bytes = 0;
        bool same = true, others = true;
        for (const KvArr& x : r.arrs) {
            auto* p = reinterpret_cast<const std::uint8_t*>(x.base);
            const std::uint64_t len = static_cast<std::uint64_t>(kv_page) * x.row;
            bytes += len;
            for (std::uint64_t i = 0; i < len; ++i) {
                same = same && p[3 * len + i] == p[1 * len + i];
                others = others && p[0 * len + i] == 0 && p[2 * len + i] == 0;
            }
        }
        CHECK(same);
        CHECK(others);
        CHECK_EQ(r.nb.copiedBytes() - b0, bytes);
    }
    // ---- COW (cowPages): reuse > 0 copies the boundary page, releases the rest; spill quarantines them
    {
        PpRig r(8);
        ListEvictor ev(*r.pool);
        std::vector<std::int32_t> a, b;
        CHECK(r.pool->ensure(a, 0, 3 * kv_page, ev));
        for (std::int32_t p : a) {
            r.pool->ref(p);
            b.push_back(p);
        }
        const std::uint64_t c0 = r.nb.copyCalls();
        CHECK(r.pool->cow(a, 0, kv_page + 10, false, ev) == PagePool::Cow::done);  // keep 1
        CHECK_EQ(a.size(), 2u);
        CHECK_EQ(a[0], 0);
        CHECK_EQ(a[1], 3);  // the next free page, a copy of page 1
        CHECK_EQ(r.nb.copyCalls() - c0, r.arrs.size());
        CHECK_EQ(r.pool->refCount(0), 2u);
        CHECK_EQ(r.pool->refCount(1), 1u);  // only b now
        CHECK_EQ(r.pool->refCount(2), 1u);
        CHECK_EQ(r.pool->refCount(3), 1u);
        CHECK_EQ(r.pool->stats().cow_pages, 0u);  // counted for spills only
        CHECK(!r.pool->sharedFrom(a, kv_page + 10));
        // keep past the list: unchanged, no copy
        const std::uint64_t c1 = r.nb.copyCalls();
        CHECK(r.pool->cow(a, 0, 2 * kv_page + 1, false, ev) == PagePool::Cow::unchanged);
        CHECK_EQ(r.nb.copyCalls(), c1);
        // reuse 0: every page released, no copy
        CHECK(r.pool->cow(b, 1, 0, false, ev) == PagePool::Cow::done);
        CHECK(b.empty());
        CHECK_EQ(r.nb.copyCalls(), c1);
        CHECK_EQ(r.pool->refCount(0), 1u);
        CHECK_EQ(r.pool->freeCount() + r.refSum(), 8u);
        // spill: the released pages are quarantined (held until the spill's event), counted in cow_pages
        r.pool->setQuarantineStream(r.ts);
        CHECK(r.pool->cow(a, 0, 0, true, ev) == PagePool::Cow::done);
        CHECK(a.empty());
        CHECK_EQ(r.pool->batches(), 1u);
        CHECK_EQ(r.pool->stats().cow_pages, 2u);
        r.pool->reclaim(false);  // tracking off: every event done
        CHECK(r.pool->quarantineEmpty());
        CHECK_EQ(r.pool->freeCount(), 8u);
        // no page for the copy: no_page, the list and the counts untouched
        std::vector<std::int32_t> c, d;
        CHECK(r.pool->ensure(c, 0, 8 * kv_page, ev));
        for (std::int32_t p : c) {
            r.pool->ref(p);
            d.push_back(p);
        }
        const std::size_t refs = r.refSum();
        const std::uint64_t c2 = r.nb.copyCalls();
        CHECK(r.pool->cow(c, 0, kv_page + 1, false, ev) == PagePool::Cow::no_page);
        CHECK_EQ(c.size(), 8u);
        CHECK_EQ(r.refSum(), refs);
        CHECK_EQ(r.nb.copyCalls(), c2);
    }
    // ---- quarantine: reclaimed only after its event (tracking mode); reclaim(force) orders the model stream instead
    {
        PpRig r(4);
        ListEvictor ev(*r.pool);
        std::vector<std::int32_t> a;
        CHECK(r.pool->ensure(a, 0, 2 * kv_page, ev));
        // no tier: quarantine throws NoTier and keeps nothing
        bool threw = false;
        try {
            r.pool->quarantine(a);
        } catch (const std::runtime_error& ex) {
            threw = std::string(ex.what()) == "NoTier";
        }
        CHECK(threw);
        CHECK(r.pool->quarantineEmpty());
        r.pool->setQuarantineStream(r.ts);
        r.nb.trackPending(true);
        r.spillWork();
        r.pool->quarantine(a);  // freePages of a slot whose spill still reads them
        a.clear();
        CHECK_EQ(r.pool->batches(), 1u);
        CHECK_EQ(r.pool->freeCount(), 2u);
        CHECK_EQ(r.pool->reclaimable(), 4u);
        r.pool->reclaim(false);
        CHECK_EQ(r.pool->batches(), 1u);  // event pending: still held
        CHECK_EQ(r.pool->refCount(0), 1u);
        r.nb.completeAll();
        r.pool->reclaim(false);
        CHECK(r.pool->quarantineEmpty());
        CHECK_EQ(r.pool->freeCount(), 4u);
        CHECK_EQ(r.pool->stats().q_waits, 0u);
        // two batches, the first done, the second pending: reclaim(false) takes the first only
        std::vector<std::int32_t> x, y;
        CHECK(r.pool->ensure(x, 0, kv_page, ev));
        CHECK(r.pool->ensure(y, 1, kv_page, ev));
        r.spillWork();
        r.pool->quarantine(x);
        r.nb.completeAll();
        r.spillWork();
        r.pool->quarantine(y);
        r.pool->reclaim(false);
        CHECK_EQ(r.pool->batches(), 1u);
        CHECK_EQ(r.pool->refCount(x[0]), 0u);
        CHECK_EQ(r.pool->refCount(y[0]), 1u);
        // force: the pending one back without a host wait (stream order on the GPU), counted in q_waits
        const std::uint64_t s0 = r.nb.syncCalls();
        r.pool->reclaim(true);
        CHECK(r.pool->quarantineEmpty());
        CHECK_EQ(r.pool->refCount(y[0]), 0u);
        CHECK_EQ(r.pool->stats().q_waits, 1u);
        CHECK_EQ(r.nb.syncCalls(), s0);
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        r.nb.completeAll();
        r.nb.trackPending(false);
    }
    // ---- take: free first; then the done quarantine; then the evictor (in its order); then the pending quarantine
    {
        PpRig r(4);
        r.pool->setQuarantineStream(r.ts);
        ListEvictor ev(*r.pool);
        std::vector<std::int32_t> v1, v2, q;
        CHECK(r.pool->ensure(v1, 0, kv_page, ev));      // page 0
        CHECK(r.pool->ensure(v2, 1, 2 * kv_page, ev));  // pages 1, 2
        CHECK(r.pool->ensure(q, 0, kv_page, ev));       // page 3
        CHECK_EQ(r.pool->freeCount(), 0u);
        CHECK_EQ(ev.calls, 0u);
        r.nb.trackPending(true);
        r.spillWork();
        r.pool->quarantine(q);  // pending
        ev.victims = {&v2, &v1};
        auto p = r.pool->take(ev);
        CHECK(p.has_value());
        CHECK_EQ(ev.calls, 1u);  // the evictor before the pending quarantine
        CHECK_EQ(*p, 2);         // v2 freed 1 then 2: LIFO
        CHECK(v2.empty() && !v1.empty());
        CHECK_EQ(r.pool->batches(), 1u);
        CHECK_EQ(r.pool->take(ev), std::optional<std::int32_t>(1));
        CHECK_EQ(ev.calls, 1u);  // a free page: no evictor call
        CHECK_EQ(r.pool->take(ev), std::optional<std::int32_t>(0));
        CHECK_EQ(ev.calls, 2u);  // v1 next
        // nothing left to evict: the pending quarantine with the model stream ordered after it
        CHECK_EQ(r.pool->take(ev), std::optional<std::int32_t>(3));
        CHECK_EQ(ev.calls, 3u);
        CHECK_EQ(r.pool->stats().q_waits, 1u);
        // done quarantine: taken back before the evictor is asked
        std::vector<std::int32_t> back = {3};
        r.pool->quarantine(back);
        r.nb.completeAll();
        CHECK_EQ(r.pool->take(ev), std::optional<std::int32_t>(3));
        CHECK_EQ(ev.calls, 3u);
        // all held, nothing to evict, no quarantine: nullopt, counts unchanged
        const std::size_t refs = r.refSum();
        CHECK(!r.pool->take(ev).has_value());
        CHECK_EQ(ev.calls, 4u);
        CHECK_EQ(r.refSum(), refs);
        CHECK_EQ(r.pool->freeCount(), 0u);
        r.nb.trackPending(false);
    }
    // ---- ensure at the per-sequence limit (arch025-x1m2, mutant p2-ensure-seqpages-ge): exactly seqPages() pages fit,
    // one more does not (and takes nothing)
    {
        const std::uint32_t sp = PpRig(4).model->seqPages();
        PpRig r(sp + 1);
        ListEvictor ev(*r.pool);
        std::vector<std::int32_t> a;
        CHECK(sp > 0);
        CHECK(r.pool->ensure(a, 0, static_cast<std::uint64_t>(sp) * kv_page, ev));
        CHECK_EQ(a.size(), static_cast<std::size_t>(sp));
        std::vector<std::int32_t> b;
        CHECK(!r.pool->ensure(b, 1, static_cast<std::uint64_t>(sp + 1) * kv_page, ev));
        CHECK(b.empty());
        CHECK_EQ(r.pool->freeCount(), 1u);
    }
    // ---- ensure: already enough (no change); more than one sequence may hold (false, nothing taken); failure keeps the
    // pages taken so far (WHIRL's partial grow; the caller throws KvPoolFull / waits) and loses none
    {
        PpRig r(4);
        ListEvictor ev(*r.pool);
        std::vector<std::int32_t> a;
        CHECK(r.pool->ensure(a, 0, 0, ev));
        CHECK(a.empty());
        CHECK(r.pool->ensure(a, 0, kv_page, ev));
        CHECK(r.pool->ensure(a, 0, kv_page - 5, ev));
        CHECK_EQ(a.size(), 1u);
        std::vector<std::int32_t> big;
        CHECK(!r.pool->ensure(big, 1, static_cast<std::uint64_t>(r.model->seqPages() + 1) * kv_page, ev));
        CHECK(big.empty());
        CHECK_EQ(r.pool->freeCount(), 3u);
        CHECK_EQ(ev.calls, 0u);
        std::vector<std::int32_t> b;
        CHECK(!r.pool->ensure(b, 1, 6 * kv_page, ev));
        CHECK_EQ(b.size(), 3u);  // partial
        CHECK_EQ(r.pool->freeCount(), 0u);
        CHECK_EQ(r.refSum(), 4u);
        CHECK_EQ(ev.calls, 1u);
        // the evictor frees a: the retry grows b by those pages
        ev.victims = {&a};
        CHECK(!r.pool->ensure(b, 1, 6 * kv_page, ev));
        CHECK_EQ(b.size(), 4u);
        CHECK_EQ(r.refSum(), 4u);
        CHECK(r.pool->ensure(b, 1, 4 * kv_page, ev));
    }
}

struct CkRig {
    NullBackend nb;
    std::unique_ptr<MockModel> model;
    std::unique_ptr<CkptStore> cs;
    device::Stream ts = nullptr;  // the tier stream
    void* dst = nullptr;          // the RAM tier block the spill writes
    std::size_t live0 = 0;
    std::uint64_t dev0 = 0;
    explicit CkRig(bool ckpt_host = false) {
        MockConfig mc;
        mc.parallel = 2;
        mc.pool_tokens = 4096;
        model = std::make_unique<MockModel>(nb, tok(), mc);
        cs = std::make_unique<CkptStore>(nb, *model, CkptStore::Layout{model->convBytes(), model->ssmBytes(), ckpt_host});
        ts = nb.streamCreateNonBlocking();
        dst = nb.hostMalloc(1 << 20);
        live0 = nb.liveAllocations();
        dev0 = nb.deviceBytes();
        nb.trackPending(true);
    }
    static DevPtr base(const Ckpt& c) { return c.dev ? c.dev.get() : c.host.addr(); }
    // spill of these checkpoints, fenced by ev (made if empty)
    void spill(std::span<const Ckpt> cks, device::EventH& ev) {
        for (const Ckpt& c : cks) nb.copyAsync(reinterpret_cast<DevPtr>(dst), base(c), 64, ts);
        if (!ev) ev = device::EventH::create(nb);
        nb.eventRecord(ev.get(), ts);
    }
    void spill(Slot& sl) { spill(sl.ckpts, sl.spill_ev); }
    Slot slot(std::size_t n = 2) {
        Slot sl;
        sl.ckpts.resize(n);
        cs->unpark(sl.ckpts, true);
        return sl;
    }
    // the rest of the teardown is not under test; true when nothing leaked
    bool finish() {
        nb.completeAll();
        nb.hostFree(dst);
        nb.streamDestroy(ts);
        cs.reset();
        model.reset();
        return nb.clean();
    }
};

// arch025-N4a: the engine's sampling buffers as one component (SampleBuffers, src/server/engine_sampling.*; were
// Engine members samp_dev_ .. ctl_host_ and Engine::SampleRows). Sizes == the 14ec7d7 Engine::allocState formulas;
// the row reads (top-k_small, the k_big escalation, the full row, one logit) == a host reference on the mock's
// logits. The end-to-end sampling / acceptance tests (sampling, specsample, relaxacc ...) pin the engine's use of it.
void testSampleBuffers() {
    NullBackend nb;
    MockConfig mc;
    mc.parallel = 3;
    mc.pool_tokens = 4096;
    MockModel model(nb, tok(), mc);
    const std::uint32_t V = model.cfg().n_vocab;
    CHECK_EQ(SampleBuffers::sampBytes(), static_cast<std::size_t>(max_rows) * k_small * 8 + max_rows * 8);
    for (const std::uint32_t topk : {0u, 4u}) {
        SampleBuffers sb(model, nb);
        sb.alloc(3, topk > 0, topk);
        CHECK_EQ(sb.sampHost().size(), SampleBuffers::sampBytes());
        CHECK(sb.sampDev() != 0);
        CHECK_EQ(sb.rowHost().size(), static_cast<std::size_t>(V));
        CHECK_EQ(sb.cands()->size(), std::max<std::size_t>(V, k_big));
        CHECK_EQ(sb.ctlHost().size(), static_cast<std::size_t>(3) * qwen35::ctl_words);
        const std::uint64_t rb = topk ? static_cast<std::uint64_t>(max_rows) * topk * 8 + max_rows * 8 : 0;
        CHECK_EQ(static_cast<std::uint64_t>(sb.relaxHost().size()), rb);
        CHECK_EQ(sb.relaxDev() != 0, topk > 0);
        CHECK_EQ(sb.nVocab(), V);
        CHECK_EQ(sb.logitsRow(5), model.logits() + static_cast<std::uint64_t>(5) * V * 4);
        CHECK(sb.inCands() != nullptr);
    }
    // row reads on known logits: rows 0..2 (row 1 flat -> the top-k_small set stays open and escalates)
    SampleBuffers sb(model, nb);
    sb.alloc(3, false, 0);
    auto* lg = reinterpret_cast<float*>(model.logits());
    for (std::uint32_t r = 0; r < 3; ++r)
        for (std::uint32_t j = 0; j < V; ++j)
            lg[static_cast<std::size_t>(r) * V + j] = r == 1 ? 0.0f : static_cast<float>((j * 7919u + r * 31u) % 1000u) * 0.01f;
    CHECK_EQ(sb.logitAt(2, 17), lg[2 * static_cast<std::size_t>(V) + 17]);
    const float* full = sb.loadFullRow(2);
    CHECK(std::equal(full, full + V, lg + 2 * static_cast<std::size_t>(V)));
    for (std::uint32_t r = 0; r < 3; ++r) {
        Sampler s;
        s.cands = sb.cands();
        s.temp = 1.0;
        s.inv_t = 1.0f;
        s.top_p = 0.9;
        sb.fetchCands(s, 3);
        CHECK_EQ(s.row_base, 0u);
        sb.prepareRow(s, r);
        CHECK_EQ(s.row, r);
        const float* x = lg + static_cast<std::size_t>(r) * V;
        CHECK_EQ(s.m, *std::max_element(x, x + V));
        CHECK(s.n > 0);
        CHECK(s.big_used <= 1 && s.full_used <= s.big_used);  // escalation: at most once each, full only after big
        if (r != 1) CHECK_EQ((*s.cands)[0].id, static_cast<std::uint32_t>(std::max_element(x, x + V) - x));
    }
}

// arch025-N4b: the engine's image embeddings as one component (ImageEmbeddings, src/server/engine_vision.*; were
// Engine members vis_cfg_ .. vis_rel_pending_ and Engine::embGet / embUnpin / embEvict / visPrepare / visDone /
// visIdle / visWakeNeeded). Cache by content hash (hit = same entry, no encode), LRU eviction of unpinned entries down
// to cache_bytes, pins through prepare / done, wakeNeeded; vision::lendRegions == the loop both callers had. The
// end-to-end vision tests (vision, vis_*) pin the engine's use of it.
void testImageEmbeddings() {
    // vision::lendRegions: the CLI's and the engine's former loop ({raw[i][0], raw[i][1]} for i < n)
    {
        std::array<std::array<std::uint64_t, 2>, 16> raw{};
        raw[0] = {0x1000, 64};
        raw[1] = {0x2000, 128};
        raw[2] = {0x3000, 256};
        const std::vector<vision::Region> r = vision::lendRegions(raw, 2);
        CHECK_EQ(r.size(), 2u);
        CHECK_EQ(r[0].ptr, DevPtr{0x1000});
        CHECK_EQ(r[0].len, 64u);
        CHECK_EQ(r[1].ptr, DevPtr{0x2000});
        CHECK_EQ(r[1].len, 128u);
        CHECK(vision::lendRegions(raw, 0).empty());
    }
    NullBackend nb;
    MockConfig mc;
    MockModel model(nb, tok(), mc);
    {
        ImageEmbeddings none(model, nb);
        none.attach(VisionConfig{});
        CHECK(!none.wakeNeeded());
        CHECK(none.config().vis == nullptr);
    }
    MockVision mv;
    VisionConfig vc;
    vc.vis = &mv;
    vc.cache_bytes = 256;  // two 2x2-token images (4 tokens x projDim 8 x 4 bytes = 128 bytes each)
    ImageEmbeddings ie(model, nb);
    ie.attach(vc);
    CHECK(ie.config().vis == &mv);
    auto img = [](std::uint8_t h) {
        vision::Prepared p;
        p.nx = 2;
        p.ny = 2;
        p.hash[0] = h;
        return p;
    };
    const vision::Prepared a = img(1), b = img(2), c = img(3);
    EmbEntry* ea = ie.get(a, 1, 0);
    CHECK_EQ(ea->data.size(), 32u);
    CHECK_EQ(ea->pins, 1u);
    CHECK_EQ(ie.encoded(), 1u);
    CHECK_EQ(ie.bytes(), 128u);
    CHECK(ie.get(a, 2, 1) == ea);  // hit
    CHECK_EQ(ie.hits(), 1u);
    CHECK_EQ(ie.encoded(), 1u);
    CHECK_EQ(ea->pins, 2u);
    CHECK_EQ(mv.encodes.load(), 1);
    CHECK(ie.wakeNeeded());  // the mock encoder is loaded after its first encode
    ie.unpin(ea);
    ie.unpin(ea);
    CHECK_EQ(ea->pins, 0u);
    EmbEntry* eb = ie.get(b, 3, 0);
    EmbEntry* ec = ie.get(c, 4, 1);  // 384 > 256: the unpinned a (least recently used) goes
    CHECK_EQ(ie.bytes(), 256u);
    CHECK_EQ(ie.encoded(), 3u);
    CHECK(ie.get(a, 5, 2) != nullptr);  // re-encoded; every entry pinned -> nothing evicted
    CHECK_EQ(ie.encoded(), 4u);
    CHECK_EQ(ie.bytes(), 384u);
    // a request's spans: prepare pins the entry (hit) and points the span at it, done releases the pins
    JobVis jv;
    jv.preps.push_back(b);
    jv.spans.resize(1);
    jv.spans[0].start = 0;
    jv.spans[0].n = 4;
    jv.ents.resize(1, nullptr);
    const std::uint32_t pins_b = eb->pins;
    ie.prepare(0, &jv, 9, 0);
    CHECK(jv.ents[0] == eb);
    CHECK(jv.spans[0].emb == eb->data.data());
    CHECK_EQ(eb->pins, pins_b + 1);
    CHECK_EQ(ie.hits(), 2u);
    ie.prepare(0, &jv, 9, 4);  // span already before `from`: no embeddings needed
    CHECK(jv.spans[0].emb == nullptr);
    ie.done(0, &jv);
    CHECK(jv.ents[0] == nullptr);
    CHECK_EQ(eb->pins, pins_b);
    ie.prepare(0, nullptr, 9, 0);  // no images: the slot's map is cleared, nothing else
    ie.done(0, nullptr);
    CHECK_EQ(ie.encoded(), 4u);
    (void)ec;
    ie.idle();  // the mock's idleTick never releases: no state change
    CHECK_EQ(ie.bytes(), 384u);
}

// arch025-x1m2 (mutant c4-align-off-by-one): CkptStore's 256-byte rounding of each part at exact multiples of 256 and
// just above them. The mock's own parts (32 / 64 / 64 bytes) never hit a multiple; real conv / ssm / hidden sizes do.
void testCkptAlign() {
    NullBackend nb;
    MockConfig mc;
    mc.parallel = 2;
    mc.pool_tokens = 4096;
    mc.n_embd = 64;  // hidden row: 256 bytes, already aligned
    MockModel model(nb, tok(), mc);
    std::uint64_t n_gdn = 0;
    for (auto p : model.ssmState())
        if (p) ++n_gdn;
    CHECK(n_gdn > 0);
    const std::uint64_t v4 = static_cast<std::uint64_t>(model.cfg().n_vocab) * 4;
    // {conv bytes, ssm bytes, conv rounded, ssm rounded}
    const std::array<std::uint64_t, 4> cases[] = {{256, 512, 256, 512}, {257, 511, 512, 512}, {1, 256, 256, 256}};
    for (const auto& k : cases) {
        CkptStore cs(nb, model, CkptStore::Layout{k[0], k[1], false});
        const std::uint64_t parts = n_gdn * (k[2] + k[3]);
        CHECK_EQ(cs.bytes(false), parts + 256 + v4);
        Ckpt c;
        cs.init(c, false);
        CHECK_EQ(c.dev.bytes(), parts + 256 + v4);
        std::size_t first = 0;
        while (first < c.ssm.size() && c.ssm[first] == 0) ++first;
        CHECK(first < c.ssm.size());
        if (first < c.ssm.size()) {
            CHECK_EQ(c.conv[first], c.dev.get());
            CHECK_EQ(c.ssm[first] - c.conv[first], k[2]);
        }
        CHECK_EQ(c.hid, c.dev.get() + parts);
        CHECK_EQ(c.logits, c.hid + 256);
        cs.release(c, {});
        CHECK(!c.dev);
    }
}

void testCkptStore() {
    // ---- host_ok branch and sizes (the formula of Engine::initCkpt / ckptVram before arch024 S3)
    for (const bool ckpt_host : {false, true}) {
        CkRig r(ckpt_host);
        const auto& cfg = r.model->cfg();
        std::uint64_t n_gdn = 0;
        for (auto p : r.model->ssmState())
            if (p) ++n_gdn;
        CHECK(n_gdn > 0);
        const std::uint64_t parts = n_gdn * (al256(32) + al256(64));
        const std::uint64_t hid = al256(static_cast<std::uint64_t>(cfg.n_embd) * 4);
        const std::uint64_t full = parts + hid + static_cast<std::uint64_t>(cfg.n_vocab) * 4;
        CHECK_EQ(r.cs->bytes(false), full);
        CHECK_EQ(r.cs->bytes(true), ckpt_host ? hid : full);
        Ckpt a, b;
        const long host0 = r.nb.liveHost();
        r.cs->init(a, true);   // a per-slot checkpoint
        r.cs->init(b, false);  // a shared prefix checkpoint: always VRAM
        if (ckpt_host) {
            CHECK(static_cast<bool>(a.host) && static_cast<bool>(a.hid_buf) && !a.dev);
            CHECK_EQ(a.host.bytes(), parts + static_cast<std::uint64_t>(cfg.n_vocab) * 4);
            CHECK_EQ(a.hid_buf.bytes(), static_cast<std::uint64_t>(cfg.n_embd) * 4);
            CHECK_EQ(a.hid, a.hid_buf.get());
            CHECK_EQ(a.logits, a.host.addr() + parts);
            CHECK_EQ(r.nb.liveHost(), host0 + 1);
            CHECK_EQ(r.nb.liveAllocations(), r.live0 + 3);
        } else {
            CHECK(static_cast<bool>(a.dev) && !a.host && !a.hid_buf);
            CHECK_EQ(a.dev.bytes(), full);
            CHECK_EQ(a.hid, a.dev.get() + parts);
            CHECK_EQ(a.logits, a.dev.get() + parts + hid);
            CHECK_EQ(r.nb.liveHost(), host0);
            CHECK_EQ(r.nb.liveAllocations(), r.live0 + 2);
        }
        CHECK(static_cast<bool>(b.dev) && !b.host);
        CHECK_EQ(b.dev.bytes(), full);
        CHECK_EQ(r.nb.deviceBytes(), r.dev0 + (ckpt_host ? a.hid_buf.bytes() : full) + full);
        // conv / ssm slices exactly on the DeltaNet layers, in layer order, 256-byte aligned parts
        std::uint64_t at = CkRig::base(a);
        bool slices = a.conv.size() == cfg.n_layer && a.ssm.size() == cfg.n_layer;
        for (std::uint32_t li = 0; slices && li < cfg.n_layer; ++li) {
            if (r.model->ssmState()[li] == 0) {
                slices = a.conv[li] == 0 && a.ssm[li] == 0;
                continue;
            }
            slices = a.conv[li] == at && a.ssm[li] == at + al256(32);
            at += al256(32) + al256(64);
        }
        CHECK(slices);
        // park -> unpark: live counts and device bytes back to the same
        const std::size_t live1 = r.nb.liveAllocations();
        const std::uint64_t dev1 = r.nb.deviceBytes();
        std::vector<Ckpt> v(1);
        v[0] = std::move(a);
        r.cs->park(v, {});
        CHECK(v[0].conv.empty() && v[0].hid == 0 && v[0].logits == 0 && !v[0].dev && !v[0].host && !v[0].hid_buf);
        CHECK(r.nb.liveAllocations() < live1);
        r.cs->unpark(v, true);
        CHECK_EQ(r.nb.liveAllocations(), live1);
        CHECK_EQ(r.nb.deviceBytes(), dev1);
        r.cs->release(v[0], {});
        r.cs->release(b, {});
        CHECK_EQ(r.nb.liveAllocations(), r.live0);
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        CHECK(r.finish());
    }
    // ---- save / load: the copies between the current sequence's state and the checkpoint
    {
        CkRig r;
        Ckpt c;
        r.cs->init(c, true);
        r.nb.trackPending(false);
        std::uint64_t n_gdn = 0;
        for (auto p : r.model->ssmState())
            if (p) ++n_gdn;
        const std::uint64_t n0 = r.nb.copyCalls();
        r.cs->save(c, std::nullopt, r.model->logits());
        CHECK_EQ(r.nb.copyCalls() - n0, 2 * n_gdn + 1);
        CHECK(c.has_logits);
        const std::uint64_t n1 = r.nb.copyCalls();
        r.cs->save(c, r.model->mtpH(), std::nullopt);
        CHECK_EQ(r.nb.copyCalls() - n1, 2 * n_gdn + 1);
        CHECK(!c.has_logits);
        const std::uint64_t n2 = r.nb.copyCalls();
        r.cs->load(c);
        CHECK_EQ(r.nb.copyCalls() - n2, 2 * n_gdn);
        r.cs->release(c, {});
        CHECK(r.finish());
    }
}

// F1: every way a slot / shared checkpoint can go away with a spill pending waits first (0 violations, a sync ran);
// freeing past the fence is caught (the harness is not blind)
void testCkptF1() {
    static_assert(std::is_nothrow_move_constructible_v<Slot> && std::is_nothrow_move_assignable_v<Slot>);
    static_assert(std::is_nothrow_move_constructible_v<Spe> && std::is_nothrow_move_assignable_v<Spe>);
    static_assert(!std::is_copy_constructible_v<Slot> && !std::is_copy_assignable_v<Slot>);
    static_assert(!std::is_copy_constructible_v<Spe> && !std::is_copy_assignable_v<Spe>);
    auto pass = [](CkRig& r, std::uint64_t syncs0, const char* what) {
        const bool ok = r.nb.pendingFreeViolations() == 0 && r.nb.syncCalls() > syncs0;
        if (!ok)
            std::fprintf(stderr, "  F1 %s: violations %zu, syncs %llu -> %llu\n", what, r.nb.pendingFreeViolations(),
                         static_cast<unsigned long long>(syncs0), static_cast<unsigned long long>(r.nb.syncCalls()));
        CHECK(ok);
    };
    {  // vector clear
        CkRig r;
        std::vector<Slot> v;
        v.push_back(r.slot());
        v.push_back(r.slot());
        r.spill(v[0]);
        r.spill(v[1]);
        const auto s0 = r.nb.syncCalls();
        v.clear();
        pass(r, s0, "clear");
        CHECK(r.finish());
    }
    {  // vector growth (moves free nothing, need no wait), then resize smaller
        CkRig r;
        std::vector<Slot> v;
        v.push_back(r.slot());
        r.spill(v[0]);
        const auto sg = r.nb.syncCalls();
        for (int i = 0; i < 8; ++i) v.push_back(r.slot());  // reallocations move v[0] with its spill pending
        CHECK_EQ(r.nb.syncCalls(), sg);
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        r.spill(v[8]);
        const auto s0 = r.nb.syncCalls();
        v.resize(8);
        pass(r, s0, "resize");
        v.clear();
        CHECK(r.finish());
    }
    {  // exception unwinding
        CkRig r;
        const auto s0 = r.nb.syncCalls();
        try {
            Slot sl = r.slot();
            r.spill(sl);
            throw std::runtime_error("restore failed");
        } catch (const std::runtime_error&) {
        }
        pass(r, s0, "unwind");
        CHECK(r.finish());
    }
    {  // move-assign over a slot whose spill is pending
        CkRig r;
        Slot a = r.slot();
        Slot b = r.slot();
        const DevPtr b_dev = b.ckpts[0].dev.get();
        r.spill(a);
        const auto s0 = r.nb.syncCalls();
        a = std::move(b);
        pass(r, s0, "move-assign");
        CHECK(a.ckpts.size() == 2 && a.ckpts[0].dev.get() == b_dev);
        CHECK(b.ckpts.empty() && !b.spill_ev);
        CHECK_EQ(r.nb.liveAllocations(), r.live0 + 2);
        a = Slot{};
        CHECK(r.finish());
    }
    {  // governor park (govFreeCache's call: parkSlotCkpts passes the slot's spill fence)
        CkRig r;
        Slot sl = r.slot();
        r.spill(sl);
        const auto s0 = r.nb.syncCalls();
        const std::uint64_t freed = parkSlotCkpts(*r.cs, sl);
        pass(r, s0, "park");
        CHECK_EQ(freed, 2 * r.cs->bytes(true));
        CHECK(sl.parked && sl.ckpts.empty());
        CHECK_EQ(r.nb.liveAllocations(), r.live0);
        sl.spill_ev.reset();
        CHECK(r.finish());
    }
    {  // shared prefix checkpoints: spill (reads ck) and ready (a copy into ck on another stream)
        CkRig r;
        device::Stream s2 = r.nb.streamCreateNonBlocking();
        std::vector<Spe> v(2);
        for (Spe& sp : v) r.cs->init(sp.ck, false);
        r.spill(std::span<const Ckpt>(&v[0].ck, 1), v[0].spill_ev);
        r.nb.copyAsync(v[1].ck.dev.get(), reinterpret_cast<DevPtr>(r.dst), 64, s2);
        v[1].ready_ev = device::EventH::create(r.nb);
        r.nb.eventRecord(v[1].ready_ev.get(), s2);
        const auto s0 = r.nb.syncCalls();
        v.clear();
        pass(r, s0, "spe clear");
        CHECK(r.nb.syncCalls() >= s0 + 2);
        // release with the fences passed (govFreeCache's shared part)
        Spe sp;
        r.cs->init(sp.ck, false);
        r.spill(std::span<const Ckpt>(&sp.ck, 1), sp.spill_ev);
        const auto s1 = r.nb.syncCalls();
        r.cs->release(sp.ck, {sp.spill_ev.get(), sp.ready_ev.get()});
        pass(r, s1, "spe release");
        sp = Spe{};
        r.nb.streamDestroy(s2);
        CHECK(r.finish());
    }
    {  // the harness catches a free past the fence: release without the fence, with a spill pending
        CkRig r;
        Slot sl = r.slot(1);
        r.spill(sl);
        r.cs->release(sl.ckpts[0], {});
        CHECK_EQ(r.nb.pendingFreeViolations(), 1u);
        sl = Slot{};
        CHECK(r.finish());
    }
}

// arch024-S9 (M7, F1): the governor parks the shared prefix checkpoints through PrefixStore. A pending spill (reads
// ck) and a pending ready copy (writes ck) must be waited for before the buffers go: waitSpeFences syncs both, and
// parkSpes alone (no wait first) still syncs through the fences it passes to CkptStore::release (0 violations either
// way). unparkSpes gives every entry fresh buffers; a failure part way frees what it got and rethrows (no leak, table
// empty, retry works).
void testGovParkSpes() {
    using namespace ps_test;
    const chat::ChatTokens ct = chatIds();
    auto fill = [](CkRig& r, PrefixStore& ps, device::Stream s2) {
        ps.spes().resize(2);
        for (Spe& sp : ps.spes()) r.cs->init(sp.ck, false);
        r.spill(std::span<const Ckpt>(&ps.spes()[0].ck, 1), ps.spes()[0].spill_ev);
        r.nb.copyAsync(ps.spes()[1].ck.dev.get(), reinterpret_cast<DevPtr>(r.dst), 64, s2);
        ps.spes()[1].ready_ev = device::EventH::create(r.nb);
        r.nb.eventRecord(ps.spes()[1].ready_ev.get(), s2);
    };
    for (const bool wait_first : {true, false}) {
        CkRig r;
        PrefixStore ps(ct, cfgFor(false));
        device::Stream s2 = r.nb.streamCreateNonBlocking();
        fill(r, ps, s2);
        CHECK(r.nb.liveAllocations() > r.live0);
        const auto s0 = r.nb.syncCalls();
        if (wait_first) {
            ps.waitSpeFences();
            CHECK(r.nb.syncCalls() >= s0 + 2);  // the spill and the ready fence
        }
        const std::uint64_t b = ps.parkSpes(*r.cs);
        CHECK(r.nb.syncCalls() >= s0 + 2);      // without the wait first, release syncs the fences itself
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        CHECK_EQ(b, 2 * r.cs->bytes(false));
        CHECK(ps.spes().empty());
        CHECK_EQ(r.nb.liveAllocations(), r.live0);
        r.nb.streamDestroy(s2);
        CHECK(r.finish());
    }
    {  // unpark: fresh buffers for every entry; then a failure part way (the 2nd allocation) frees the first
        CkRig r;
        PrefixStore ps(ct, cfgFor(false));
        const std::size_t live = r.nb.liveAllocations();
        const std::uint64_t dev = r.nb.deviceBytes();
        CHECK_EQ(ps.unparkSpes(*r.cs, 3), 3 * r.cs->bytes(false));
        CHECK_EQ(ps.spes().size(), 3u);
        CHECK(r.nb.liveAllocations() > live);
        CHECK_EQ(r.nb.deviceBytes() - dev, 3 * r.cs->bytes(false));
        CHECK_EQ(ps.parkSpes(*r.cs), 3 * r.cs->bytes(false));
        CHECK_EQ(r.nb.liveAllocations(), live);
        r.nb.failMalloc(2);
        bool threw = false;
        try {
            (void)ps.unparkSpes(*r.cs, 3);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(ps.spes().empty());
        CHECK_EQ(r.nb.liveAllocations(), live);
        CHECK_EQ(r.nb.deviceBytes(), dev);
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        CHECK_EQ(ps.unparkSpes(*r.cs, 2), 2 * r.cs->bytes(false));  // the next try starts clean
        CHECK_EQ(ps.parkSpes(*r.cs), 2 * r.cs->bytes(false));
        CHECK(r.finish());
    }
}

// arch024-S9 C-3: server_main.cpp reads other processes' VRAM and its pinned host memory through device::Backend.
// (1) the NullBackend fakes and their thread record; (2) the startup margin input (poolbudget::MarginIn as
// server_main's budgetMargin builds it from others0) follows the backend's value; (3) the spill warning path as
// server_main wires it (the probe's pinned from pinnedHostBytes, the others lambda from gpuOthers): pinned growth is
// not a spill, other growth is, and the warning names the other programs' VRAM now and at startup.
void testBackendOthersPinned() {
    constexpr std::uint64_t MiB = 1ull << 20;
    {  // (1)
        NullBackend nb;
        CHECK(!nb.gpuOthers(0).ok);
        CHECK_EQ(nb.pinnedHostBytes(), 0u);
        nb.mem.others.ok = true;
        nb.mem.others.others = 3 * 1024 * MiB;
        nb.mem.pinned = 17 * 1024 * MiB;
        nb.recordThreads(true);
        CHECK(nb.gpuOthers(1).ok);
        CHECK_EQ(nb.gpuOthers(1).others, 3 * 1024 * MiB);
        CHECK_EQ(nb.pinnedHostBytes(), 17 * 1024 * MiB);
        const auto calls = nb.callThreads();
        CHECK_EQ(calls.size(), 3u);
        if (calls.size() == 3) {
            CHECK(std::string(NullBackend::callName(calls[0].first)) == "gpuOthers");
            CHECK(std::string(NullBackend::callName(calls[2].first)) == "pinnedHostBytes");
        }
        nb.recordThreads(false);
    }
    {  // (2)
        NullBackend nb;
        device::Backend& be = nb;
        auto margin = [&] {
            const hip::GpuOthers o = be.gpuOthers(0);
            poolbudget::MarginIn mi;
            mi.local_budget = 30000 * MiB;
            mi.budget_start = 30000 * MiB;
            mi.others_known = o.ok;
            mi.others = o.others;
            mi.display = o.display_known && o.display;
            return poolbudget::defaultMargin(mi).bytes;
        };
        const std::uint64_t unknown = margin();
        nb.mem.others.ok = true;
        nb.mem.others.others = 0;
        const std::uint64_t none = margin();
        nb.mem.others.others = 4096 * MiB;
        nb.mem.others.display_known = nb.mem.others.display = true;
        const std::uint64_t busy = margin();
        CHECK(unknown > 0 && none > 0);
        CHECK(busy > none);  // the margin grows with what other programs use (and a monitor on the card)
    }
    {  // (3)
        auto waitFor = [](const std::function<bool()>& f, int ms) {
            for (int i = 0; i < ms / 10; ++i) {
                if (f()) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return f();
        };
        std::mutex mu;
        std::uint64_t shared = 400 * MiB;
        std::atomic<NullBackend*> opsp{nullptr};
        ServerSetup su = baseSetup();
        su.vram_probe = [&] {
            std::lock_guard<std::mutex> lk(mu);
            whirl::wddmwatch::Sample x;
            x.ok = true;
            x.local_usage = 29000 * MiB;
            x.local_budget = 31232 * MiB;
            x.nonlocal_usage = shared;
            NullBackend* o = opsp.load();
            x.pinned = o ? o->pinnedHostBytes() : 0;  // server_main: s.pinned = be->pinnedHostBytes()
            return x;
        };
        su.vram_cfg.idle_sample_s = 0.2;
        const hip::GpuOthers o0{true, 0, 0, 205 * MiB, false, false, 0};  // others0, read at startup
        su.vram_others = [&opsp, o0]() -> std::optional<whirl::wddmwatch::Others> {
            NullBackend* o = opsp.load();
            if (!o) return std::nullopt;
            const hip::GpuOthers g = o->gpuOthers(0);  // server_main: be->gpuOthers(dev)
            if (!g.ok) return std::nullopt;
            return whirl::wddmwatch::Others{g.others, o0.ok ? std::optional<std::uint64_t>(o0.others) : std::nullopt};
        };
        g_log.clear();
        TestServer srv(su);
        {
            std::lock_guard<std::mutex> lk(mu);
            srv.ops().mem.others.ok = true;
            srv.ops().mem.others.others = 3328 * MiB;
            opsp = &srv.ops();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        // 600 MiB more non-local, all of it pinned host memory WHIRL allocated: not a spill
        {
            std::lock_guard<std::mutex> lk(mu);
            srv.ops().mem.pinned = 600 * MiB;
            shared = 1000 * MiB;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        CHECK_EQ(g_log.count(" W GPU memory spill"), 0u);
        CHECK(srv.get("/health").body.find("\"spill\":false") != std::string::npos);
        // 600 MiB more that is not pinned: a spill; the warning names the other programs' VRAM (gpuOthers)
        {
            std::lock_guard<std::mutex> lk(mu);
            shared = 1600 * MiB;
        }
        CHECK(waitFor([&] { return g_log.count(" W GPU memory spill: ") == 1; }, 5000));
        CHECK_EQ(g_log.count("Other programs use 3.25 GiB of VRAM on this GPU now (0.20 GiB when the server started)."), 1u);
        CHECK(waitFor([&] { return srv.get("/health").body.find("\"spill\":true") != std::string::npos; }, 5000));
        opsp = nullptr;
    }
}

// govRestoreCache's failure cleanup passes {}: the buffers it frees were just allocated, so no spill has read them;
// another slot's spill still pending on the tier stream does not count against them (0 violations, no sync needed)
void testCkptRestoreFail() {
    for (const std::uint64_t nth : {1ull, 2ull}) {
        CkRig r;
        Slot busy = r.slot();
        r.spill(busy);  // pending all through the restore
        Slot sl = r.slot();
        r.spill(sl);
        parkSlotCkpts(*r.cs, sl);  // the slot was parked after its spill
        const std::size_t live_parked = r.nb.liveAllocations();
        const auto s0 = r.nb.syncCalls();
        r.nb.failMalloc(nth);
        bool threw = false;
        try {
            sl.ckpts.clear();
            sl.ckpts.resize(2);
            r.cs->unpark(sl.ckpts, true);
        } catch (const std::exception&) {
            threw = true;
            r.cs->park(sl.ckpts, {});
            sl.ckpts.clear();
        }
        CHECK(threw);
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        CHECK_EQ(r.nb.syncCalls(), s0);
        CHECK_EQ(r.nb.liveAllocations(), live_parked);
        // the shared prefix checkpoints' cleanup the same way
        std::vector<Spe> spes(2);
        r.nb.failMalloc(2);
        threw = false;
        try {
            for (Spe& sp : spes) r.cs->init(sp.ck, false);
        } catch (const std::exception&) {
            threw = true;
            for (Spe& sp : spes) r.cs->release(sp.ck, {});
            spes.clear();
        }
        CHECK(threw);
        CHECK_EQ(r.nb.pendingFreeViolations(), 0u);
        CHECK_EQ(r.nb.liveAllocations(), live_parked);
        r.nb.failMalloc(0);
        busy = Slot{};
        sl = Slot{};
        CHECK(r.finish());
    }
}

// arch024 S6a: the tier IO thread through the server -- every Backend call it makes is setDevice or eventSync,
// including what the engine's wake callback (Engine::attachTier's setWake lambda, run on the IO thread after each
// job) does. Spills and SSD writes on one server, an SSD restore (a read job with a fence) after a restart.
void testTierIoThreadCalls() {
    using Call = NullBackend::Call;
    const std::filesystem::path base = whirl::test::testTmpBase();  // WHIRL_TEST_TMP, else %TEMP%\whirl-tests\<pid>
    const std::string dir = narrow((base / L"server_test_ssd_io").wstring());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 4096;
    su.tier = true;
    su.ssd_dir = dir;
    su.tier_min = 512;
    su.eo.n_ck = 2;
    const auto pa = makePrompt(3000, 511);
    const auto pb = makePrompt(3200, 512);
    std::vector<std::uint32_t> pa2;
    std::size_t io_calls = 0, io_sync = 0, io_other = 0, io_dev = 0;
    auto tally = [&](TestServer& srv, std::thread::id io) {
        for (const auto& [c, th] : srv.ops().callThreads()) {
            if (th != io) continue;
            ++io_calls;
            if (c == Call::event_sync) {
                ++io_sync;
            } else if (c == Call::set_device) {
                ++io_dev;
            } else {
                ++io_other;
                std::printf("  tier_io_thread_calls: the IO thread called %s\n", NullBackend::callName(c));
            }
        }
    };
    {
        TestServer srv(su);
        const std::thread::id io = srv.tierp()->ioThreadId();
        CHECK(io != std::thread::id{});
        srv.ops().recordThreads(true);
        const auto outa = srv.model().greedyReference(pa, 40, true);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
        pa2 = pa;
        pa2.insert(pa2.end(), outa.begin(), outa.end());
        pa2 = makePrompt(static_cast<std::uint32_t>(pa2.size() + 300), 513, pa2);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa2, 40))), decode(srv.model().greedyReference(pa2, 40, true)));
        for (int i = 0; i < 400 && srv.ssdEntries() < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(srv.ssdEntries() >= 1);
        srv.shutdown();
        tally(srv, io);
    }
    const std::size_t calls_first = io_calls;
    {
        TestServer srv(su);
        const std::thread::id io = srv.tierp()->ioThreadId();
        srv.ops().recordThreads(true);
        CHECK(srv.ssdEntries() >= 1);
        auto r = srv.post("/v1/completions", completionBody(pa2, 40));
        CHECK_EQ(completionText(r), decode(srv.model().greedyReference(pa2, 40, true)));
        CHECK(srv.tierStats().restores_ssd >= 1);
        srv.shutdown();
        tally(srv, io);
    }
    std::printf("  tier_io_thread_calls: IO-thread calls %zu (first server %zu): eventSync %zu, setDevice %zu, other %zu\n", io_calls,
                calls_first, io_sync, io_dev, io_other);
    CHECK_EQ(io_other, 0u);
    CHECK(io_sync >= 1);  // the SSD restore's read waited for its fence on the IO thread (the test is not blind)
    std::filesystem::remove_all(dir, ec);
}

// ~Engine with the tier attached, tracking on from before the last request (its request-end spill and the stop's
// flush are tracked): walks the server's teardown order once (tier, then engine, then model) and reports whether a
// slot's spill was still pending when ~Engine ran (the Slot destructor's wait); ~Engine frees nothing past a fence
// arch024-S14 (PLAN c-3): the CPU part of the environment matrix, as tables over the pure functions the server and
// --list-devices call (no re-implementation of server_main's glue; the GPU cells are tools/gates/env_matrix.ps1).
// The machine is the owner's: R9700 (gfx1201, 31.9 GiB, USB4 eGPU at pci:71:0) and the Radeon 8060S (gfx1151, BIOS
// carve-out 96 GB = 95.8 GiB dedicated, pci:196:0) in a 128 GB ROG Flow Z13 (Windows sees 33981464576 bytes at 96 GB).
//   E1 one vs two GPUs visible: the default and --device in both enumeration orders; the RAM tier's pinned room with
//      one and with two HIP GPUs (a pinned buffer is charged on each: s8-719); "another program pins memory" (v3 C-b2):
//      the room shrinks by what that program pins (startup inputs' adapter_shared / pinned_max), never grows.
//   E2 (selection part) the default GPU follows the carve-out: at 16 GB the R9700 has more memory and is the default.
//   E3 R9700 hidden (HIP_VISIBLE_DEVICES): the default is the 8060S, --device pci:71:0 / r9700 fail with a text that
//      lists the GPU that is there.
//   E4 a program holding VRAM (vram_hog) raises the startup margin; one holding pinned memory lowers the room.
//   E5 the automatic RAM tier at 32 / 64 / 128 GB of system RAM, then the 20480 MiB cap first (v0.2.2.2 order).
//   E6 (CPU part) the eGPU replugged on another port gets another bus number: pci:71:0 then fails, r9700 still works.
void testEnvMatrix() {
    using namespace whirl::gpusel;
    constexpr std::uint64_t MiB = 1ull << 20;
    const auto r9700 = [](int index, int bus) {
        GpuRecord g;
        g.index = index;
        g.name = "AMD Radeon AI PRO R9700";
        g.arch = "gfx1201";
        g.pci_bus = bus;
        g.total_mib = g.fit_mib = 32624;
        g.compute_units = 64;
        g.supported = true;
        return g;
    };
    const auto s8060 = [](int index, std::uint64_t carve_mib) {
        GpuRecord g;
        g.index = index;
        g.name = "AMD Radeon(TM) 8060S Graphics";
        g.arch = "gfx1151";
        g.pci_bus = 196;
        g.fit_mib = carve_mib;
        g.total_mib = carve_mib + 16204;
        g.compute_units = 40;
        g.integrated = g.supported = true;
        return g;
    };
    const auto nameOf = [](const std::vector<GpuRecord>& v, const std::vector<int>& sel) {
        return sel.size() == 1 ? v[static_cast<std::size_t>(sel[0])].name : std::string("?");
    };
    const auto errorOf = [](const std::vector<GpuRecord>& v, std::string_view spec) {
        try {
            (void)selectGpus(v, spec);
        } catch (const SelectError& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    // ---- E1: both visible, both enumeration orders (the HIP order is the runtime's; the choice must not depend on it)
    for (int order = 0; order < 2; ++order) {
        const std::vector<GpuRecord> both =
            order == 0 ? std::vector<GpuRecord>{r9700(0, 71), s8060(1, 98099)} : std::vector<GpuRecord>{s8060(0, 98099), r9700(1, 71)};
        CHECK(nameOf(both, selectGpus(both, "")).find("8060S") != std::string::npos);  // most GPU memory (owner 2026-10-23)
        CHECK(defaultGpu(both).reason.find("most GPU memory") == 0);
        CHECK(nameOf(both, selectGpus(both, "pci:71:0")).find("R9700") != std::string::npos);
        CHECK(nameOf(both, selectGpus(both, "pci:196:0")).find("8060S") != std::string::npos);
        CHECK(nameOf(both, selectGpus(both, "r9700")).find("R9700") != std::string::npos);
        CHECK(nameOf(both, selectGpus(both, "8060s")).find("8060S") != std::string::npos);
        // the listing marks exactly one [default], the 8060S
        const std::string lt = listingText(both, autoPick(both));
        CHECK(lt.find("[default]") != std::string::npos && lt.find("[default]") == lt.rfind("[default]"));
        const std::size_t dp = lt.find("[default]"), ls = lt.rfind(static_cast<char>(10), dp);
        CHECK(dp != std::string::npos && lt.substr(ls == std::string::npos ? 0 : ls + 1, dp - (ls == std::string::npos ? 0 : ls + 1)).find("8060S") != std::string::npos);
        // E2 selection part: a 16 GB carve-out (15.8 GiB) makes the R9700 the default
        const std::vector<GpuRecord> small =
            order == 0 ? std::vector<GpuRecord>{r9700(0, 71), s8060(1, 16179)} : std::vector<GpuRecord>{s8060(0, 16179), r9700(1, 71)};
        CHECK(nameOf(small, selectGpus(small, "")).find("R9700") != std::string::npos);
        CHECK(selectGpus(both, "") != selectGpus(both, "pci:71:0"));
        // two GPUs, one asked for: the startup line names it and how to choose the other
        const std::vector<int> pick = selectGpus(both, "pci:71:0");
        CHECK(restrictionNote(both, pick, "").find("GPU pci:71:0 (AMD Radeon AI PRO R9700): chosen with --device") == 0);
    }
    // E1 one visible (HIP_VISIBLE_DEVICES=<the R9700's ordinal>: the runtime renumbers it to 0)
    {
        const std::vector<GpuRecord> one = {r9700(0, 71)};
        CHECK(nameOf(one, selectGpus(one, "")).find("R9700") != std::string::npos);
        CHECK(nameOf(one, selectGpus(one, "pci:71:0")).find("R9700") != std::string::npos);
        CHECK(restrictionNote(one, selectGpus(one, ""), "").find(": the only GPU") != std::string::npos);
        // the user's variable is reported, never overridden
        const std::string var = userVisibilityVar([](const char* k) { return std::string_view(k) == "HIP_VISIBLE_DEVICES" ? "1" : nullptr; });
        CHECK(var == "HIP_VISIBLE_DEVICES");
        CHECK(userVarNote(var, "1").find("HIP_VISIBLE_DEVICES=1 is set, so WHIRL leaves the GPU visibility as given") == 5);
    }
    // ---- E3: the eGPU is not there (hidden, or unplugged before the start)
    {
        const std::vector<GpuRecord> igpu = {s8060(0, 98099)};
        CHECK(nameOf(igpu, selectGpus(igpu, "")).find("8060S") != std::string::npos);
        for (const char* spec : {"pci:71:0", "r9700"}) {
            const std::string e = errorOf(igpu, spec);
            if (e.empty()) std::printf("  E3: --device %s did not fail with only the 8060S\n", spec);
            CHECK(!e.empty());
            // clear: it names what was asked, lists the GPU that is there and says how to choose
            CHECK(e.find(spec) != std::string::npos);
            CHECK(e.find("GPUs in this computer:") != std::string::npos && e.find("8060S Graphics (gfx1151), pci:196:0") != std::string::npos);
            CHECK(e.find("Choose one with --device") != std::string::npos);
            CHECK(e.find("hip") == std::string::npos);  // a selection text, not a runtime error
        }
        CHECK(!errorOf(igpu, "1").empty());  // an index that is not there
    }
    // ---- E6 (CPU part): replugged on another port, the R9700 comes back with bus 72
    {
        const std::vector<GpuRecord> moved = {s8060(0, 98099), r9700(1, 72)};
        const std::string e = errorOf(moved, "pci:71:0");
        CHECK(!e.empty() && e.find("R9700 (gfx1201), pci:72:0") != std::string::npos);
        CHECK(nameOf(moved, selectGpus(moved, "r9700")).find("R9700") != std::string::npos);
        CHECK(listingText(moved, autoPick(moved)).find("check again after replugging it") != std::string::npos);
    }
    // ---- E1 / E4: the RAM tier's pinned room (startfit::pinnedRoomMb, the "startup inputs:" pin.* fields)
    // 8060S at 96 GB: SharedSystemMemory 16991223808, this process 1448083456 pinned (embedding), every program 1575485440
    // (tests/pins/startup_table.txt s8060_explicit_17346); the R9700's non-local budget 16185819136.
    const std::uint64_t ram = 33981464576ull;
    const auto igpuState = [&](std::uint64_t hog) {
        startfit::PinnedState s;
        s.total_phys = ram;
        s.pinned_max = 1575485440ull + hog;
        s.gpus.push_back({0, 1448083456ull, 16991223808ull, 1575485440ull + hog});
        return s;
    };
    const auto bothState = [&](std::uint64_t hog) {
        startfit::PinnedState s = igpuState(hog);
        s.gpus.push_back({16185819136ull, 1448083456ull, 16991223808ull, 1575485440ull + hog});  // the R9700 maps it too
        return s;
    };
    const std::uint64_t room1 = startfit::pinnedRoomMb(igpuState(0));
    const std::uint64_t room2 = startfit::pinnedRoomMb(bothState(0));
    CHECK_EQ(room1, 12288u);  // min(16204 - 1502 - 2048, 16203 - 1502 - 2048) = 12653 -> whole 512 MiB
    CHECK_EQ(room2, 4096u);   // the R9700's 15435 MiB budget / 2 GPUs - 1502 - 2048 = 4167 (s8-719: 4096 worked, 8192 failed)
    CHECK(room2 >= 4096 && room2 < 8192);
    // golden's explicit 8192 MiB tier: as given with one HIP GPU (the s8-719 root fix), clamped with two (not off)
    const auto fit = [](std::uint64_t mb, std::uint64_t room, bool expl) {
        return startfit::ramTierFit(mb, 24696061952ull, 0, expl, room, 9216);
    };
    CHECK(!fit(8192, room1, true).has_value() || fit(8192, room1, true)->mb == 8192);
    CHECK(fit(8192, room2, true).has_value() && fit(8192, room2, true)->mb == room2 && fit(8192, room2, true)->pinned);
    // another program pins memory (v3 C-b2): the room follows it down, by about what it pins, and never goes up
    std::uint64_t prev = room1;
    for (const std::uint64_t hog_mb : {0ull, 512ull, 2048ull, 4096ull, 8192ull, 12288ull}) {
        const std::uint64_t r = startfit::pinnedRoomMb(igpuState(hog_mb * MiB));
        CHECK(r <= prev);
        CHECK(r + hog_mb + 512 > room1 && r + hog_mb <= room1 + 512);  // whole 512 MiB steps (or 0 at the end)
        prev = r;
        const std::uint64_t r2 = startfit::pinnedRoomMb(bothState(hog_mb * MiB));
        CHECK(r2 <= r);  // two HIP GPUs never have more room than one
    }
    CHECK_EQ(startfit::pinnedRoomMb(igpuState(12288 * MiB)), 0u);  // 12288 MiB pinned elsewhere: no room left
    // the same on the R9700 alone in a 128 GB machine: half the RAM is far away, so only the adapter's own count (every
    // program's pinned memory on it, PDH adapter_shared; REVIEW-S8-719 C3) can lower the room
    const auto r97State = [&](std::uint64_t hog) {
        startfit::PinnedState s;
        s.total_phys = (128ull << 30) - 378273792ull;
        s.pinned_max = 950009856ull + hog;
        s.gpus.push_back({16185819136ull, 1048576000ull, 16991223808ull, 950009856ull + hog});
        return s;
    };
    CHECK_EQ(startfit::pinnedRoomMb(r97State(0)), 12288u);           // 15436 - 1000 (this process) - 2048 = 12388
    CHECK_EQ(startfit::pinnedRoomMb(r97State(4096 * MiB)), 8192u);   // 15436 - 5002 (906 + 4096 of the other program) - 2048
    // the automatic tier the room turns off is reported as off, with a reason that no log scanner reads as a failure
    const std::optional<startfit::RamFit> off = fit(8192, startfit::pinnedRoomMb(igpuState(8192 * MiB)), false);  // room 4096 < entry
    CHECK(off.has_value() && off->mb == 0 && off->below_entry);
    const std::string why = startfit::pinnedWhy(4096, 2) + startfit::pinnedOffWhy(true, 9216);
    CHECK(why.find("hipError") == std::string::npos && why.find("| failed:") == std::string::npos && why.find("PAL failed") == std::string::npos);
    // ---- E4: a program holding VRAM (vram_hog) on the card: the startup margin grows (through device::Backend)
    {
        NullBackend nb;
        device::Backend& be = nb;
        nb.mem.others.ok = true;
        std::uint64_t last = 0;
        for (const std::uint64_t hog_mb : {0ull, 2048ull, 4096ull, 8192ull}) {
            nb.mem.others.others = hog_mb * MiB;
            const hip::GpuOthers o = be.gpuOthers(0);
            poolbudget::MarginIn mi;
            mi.local_budget = mi.budget_start = 30000 * MiB;
            mi.others_known = o.ok;
            mi.others = o.others;
            const std::uint64_t m = poolbudget::defaultMargin(mi).bytes;
            CHECK(m >= last);
            last = m;
        }
    }
    // ---- E5: the automatic RAM tier by system RAM (discrete GPU), then the startup fit with the 20480 MiB cap first
    struct E5 {
        std::uint64_t gb, auto_mb, fit_mb;
        bool safe;
    };
    for (const E5& r : {E5{32, 8192, 8192, false}, E5{64, 16384, 16384, false}, E5{128, 32768, 20480, true}}) {
        tier::RamTierInput in;
        in.total_phys = (r.gb << 30) - 378273792ull;  // what Windows reports (33981464576 on the 32 GB R9700 box: measured)
        in.avail_phys = in.total_phys * 3 / 4;
        in.entry_mb = 9216;
        const tier::RamTierSize sz = tier::ramTierSize(in);
        if (sz.mb != r.auto_mb) std::printf("  E5 %llu GB: auto %llu MiB (%s)\n", static_cast<unsigned long long>(r.gb),
                                            static_cast<unsigned long long>(sz.mb), sz.reason.c_str());
        CHECK_EQ(sz.mb, r.auto_mb);
        const std::optional<startfit::RamFit> f = startfit::ramTierFit(sz.mb, in.avail_phys, sz.mb, false);
        CHECK_EQ(f ? f->mb : sz.mb, r.fit_mb);
        CHECK((f && f->safe) == r.safe);
    }
    // explicit sizes: the cap first, so asking for more never gives less (0.2.2.1 gave 22528 -> 20480 but 24064 -> 16384)
    std::uint64_t last = 0;
    for (const std::uint64_t ask : {8192ull, 16384ull, 20480ull, 22528ull, 24064ull, 32768ull}) {
        const std::optional<startfit::RamFit> f = startfit::ramTierFit(ask, 64ull << 30, 0, true);
        const std::uint64_t got = f ? f->mb : ask;
        CHECK(got >= last && got <= startfit::ram_tier_safe_mb);
        last = got;
    }
    CHECK_EQ(last, 20480u);
}

void testCkptEngineTeardown() {
    ServerSetup su = baseSetup(false);
    su.mc.parallel = 2;
    su.tier = true;
    su.tier_min = 512;
    TestServer srv(su);
    const auto p1 = makePrompt(1500, 301), p2 = makePrompt(1500, 302);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p1, 8))), decode(srv.model().greedyReference(p1, 8, true)));
    srv.ops().trackPending(true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p2, 8))), decode(srv.model().greedyReference(p2, 8, true)));
    std::uint64_t syncs_engine = 0, syncs_after = 0;
    std::size_t viol_tier = 0, viol_engine = 0, viol_after = 0;
    srv.shutdownSteps([&](const char* step) {
        const std::string s = step;
        if (s == "tier") viol_tier = srv.ops().pendingFreeViolations();
        if (s == "engine") {
            syncs_engine = srv.ops().syncCalls();
            viol_engine = srv.ops().pendingFreeViolations();
        }
        if (s == "model") {
            syncs_after = srv.ops().syncCalls();
            viol_after = srv.ops().pendingFreeViolations();
        }
    });
    // bug-server-exit-av order: "engine" (~Engine runs next), "tier" (~Tier next), "model"
    CHECK_EQ(viol_tier, viol_engine);  // ~Engine freed nothing past a fence
    CHECK_EQ(viol_after, viol_tier);   // ~Tier freed nothing past a fence
    for (const auto& v : srv.ops().violations())
        std::printf("  ckpt_engine_teardown: violation: stream %llu work %llu release #%llu %s\n", static_cast<unsigned long long>(v.stream),
                    static_cast<unsigned long long>(v.seq), static_cast<unsigned long long>(v.order), v.host ? "hostFree" : "free");
    // the number of syncs in ~Engine varies run to run (1 or 2: how many slots' spills were still unsynced); print only
    // whether one ran
    std::printf("  ckpt_engine_teardown: violations before ~Engine %zu, before ~Tier %zu, after %zu; %s\n", viol_engine, viol_tier,
                viol_after,
                syncs_after > syncs_engine ? "a spill was pending at ~Engine: the Slot / Spe wait ran"
                                           : "no spill pending at ~Engine");
    srv.ops().completeAll();
}

// bug-server-exit-av: whirl-server died after "server stopped" with an access violation in amdhip64_7.dll (+0x8f725 on
// 10.0.3679.0: ihipEventQuery -> checkEventCaptureRestrictions reads event->captureStream_ without an isValid check).
// The slot / shared-prefix spill fences are recorded on the tier's stream; the server destroyed the tier (and its stream)
// before the engine, whose ~Slot / ~Spe then query those fences: a use of a destroyed stream through an event. The
// NullBackend counts such uses (deadStreamEventUses); the shutdown order of the product (TestServer::shutdown mirrors
// server_main) must leave it at 0. Failed (count > 0) with the tier-first order.
void testShutdownEventStream() {
    ServerSetup su = baseSetup(false);
    su.mc.parallel = 2;
    su.tier = true;
    su.tier_min = 512;
    TestServer srv(su);
    const auto p1 = makePrompt(1500, 311), p2 = makePrompt(1500, 312);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p1, 8))), decode(srv.model().greedyReference(p1, 8, true)));
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p2, 8))), decode(srv.model().greedyReference(p2, 8, true)));
    const tier::Stats st = srv.tierStats();
    CHECK(st.spills >= 1);  // the fences under test exist only after a spill
    CHECK_EQ(srv.ops().deadStreamEventUses(), 0u);  // nothing destroyed a stream while serving
    srv.shutdown();
    const std::uint64_t dead = srv.ops().deadStreamEventUses();
    std::printf("  srv_exit_event_stream: spills %llu, event uses on a destroyed stream at shutdown %llu\n",
                static_cast<unsigned long long>(st.spills), static_cast<unsigned long long>(dead));
    CHECK_EQ(dead, 0u);
}

}  // namespace

// ---------------------------------------------------------------------------
// FIX-SRV: regression tests for the FR-SRV review findings (each failed before its fix)

std::uint64_t usageCompletion(const HttpResult& r) {
    const json::Value v = parseBody(r);
    const json::Value* u = v.get("usage");
    const json::Value* c = u ? u->get("completion_tokens") : nullptr;
    return c ? static_cast<std::uint64_t>(c->asInt()) : ~0ull;
}

std::string finishReason(const HttpResult& r) {
    const json::Value v = parseBody(r);
    const json::Value* ch = v.get("choices");
    if (!ch || !ch->isArray() || ch->asArray().empty()) return "<none>";
    const json::Value* f = ch->asArray()[0].get("finish_reason");
    return f && f->isString() ? f->asString() : "<none>";
}

bool waitIdle(TestServer& srv, double max_s) {
    const double t0 = nowSeconds();
    while (nowSeconds() - t0 < max_s) {
        const auto h = srv.get("/health");
        if (h.body.find("\"slots_busy\":0") != std::string::npos && h.body.find("\"queued\":0") != std::string::npos) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}

std::string rawPost(std::uint16_t port, const std::string& body) {
    return std::format("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                       port, body.size(), body);
}

// P2-1: a tool call cut by max_tokens / a stop string is never returned as a complete call
void testFrToolTruncated() {
    json::Array tools;
    tools.push_back(json::parse(
        R"({"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}})"));
    // parser: a parameter without </parameter>, a call without </tool_call> / </function>
    CHECK(!parseToolCalls("<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhello wor", tools));
    CHECK(!parseToolCalls("<tool_call>\n<function=run>\n<parameter=cmd>\nrm -rf build", tools));
    CHECK(!parseToolCalls("<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n", tools));
    CHECK(!parseToolCalls("<tool_call>\n<function=write_file", tools));
    CHECK(!parseToolCalls("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": 1}}", tools));  // JSON without </tool_call>
    // complete calls still parse (closed by </function> without </tool_call>: e.g. a stop string there)
    CHECK(parseToolCalls("<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>", tools));
    CHECK(parseToolCalls("<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>", tools));
    // the finish decision (StreamState::finish): finish_reason length keeps the text, no tool_calls
    Out o;
    o.chat = true;
    o.tools_on = true;
    o.text = "Writing.\n<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhello wor";
    o.valid = o.text.size();
    const ToolResolution a = resolveTools(o.view(true), "length", tools);
    CHECK(!a.calls);
    CHECK_EQ(a.reason, std::string("length"));
    CHECK(a.content.find("hello wor") != std::string::npos);
    // even a complete first call: the generation was cut (a later call is missing) -> text + length
    Out o2 = o;
    o2.text = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<fun";
    o2.valid = o2.text.size();
    const ToolResolution b = resolveTools(o2.view(true), "length", tools);
    CHECK(!b.calls);
    CHECK_EQ(b.reason, std::string("length"));
    // FIX-TEST-A (FR-TEST P3-2): the length rule on its own. max_tokens reached right after a complete,
    // well-formed call (</tool_call> written): the text parses, but the generation was still cut, so
    // finish stays length and there are no tool_calls (mutation M3 -- parse on length too -- passed every
    // case above because each was also syntactically incomplete).
    Out o4 = o;
    o4.text = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
    o4.valid = o4.text.size();
    const Out::View v4 = o4.view(true);
    CHECK(v4.tool.has_value() && parseToolCalls(*v4.tool, tools).has_value());  // the region itself is a valid call
    const ToolResolution d = resolveTools(v4, "length", tools);
    CHECK(!d.calls);
    CHECK_EQ(d.reason, std::string("length"));
    CHECK(d.content.find("</tool_call>") != std::string::npos);
    // a generation that ended normally with a complete call: tool_calls as before
    Out o3 = o;
    o3.text = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
    o3.valid = o3.text.size();
    const ToolResolution c = resolveTools(o3.view(true), "stop", tools);
    CHECK(c.calls.has_value());
    CHECK_EQ(c.reason, std::string("tool_calls"));
}

// P2-2: a non-streaming request whose client disconnects frees its slot (decoding, prefilling, queued)
void testFrNonStreamDisconnect() {
    {  // decoding
        ServerSetup su = baseSetup();
        su.mc.cycle_us = 1000;
        TestServer srv(su);
        g_log.clear();
        const auto a = test::rawConnect("127.0.0.1", srv.port());
        test::rawSend(a, rawPost(srv.port(), completionBody(makePrompt(64, 81), 6000, false)));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        test::rawClose(a);
        const double t0 = nowSeconds();
        CHECK(waitIdle(srv, 5.0));
        CHECK(nowSeconds() - t0 < 1.0);
        CHECK(g_log.count("client disconnected") >= 1);
    }
    {  // prefilling (2.4 s of prefill)
        ServerSetup su = baseSetup();
        su.mc.prefill_us_per_row = 300;
        TestServer srv(su);
        const auto a = test::rawConnect("127.0.0.1", srv.port());
        test::rawSend(a, rawPost(srv.port(), completionBody(makePrompt(8000, 82), 64, false)));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        test::rawClose(a);
        const double t0 = nowSeconds();
        CHECK(waitIdle(srv, 10.0));
        CHECK(nowSeconds() - t0 < 1.0);
    }
    {  // queued behind a busy slot: never started
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.cycle_us = 1000;
        TestServer srv(su);
        g_log.clear();
        auto send = [&](std::uint64_t seed) {
            const auto s = test::rawConnect("127.0.0.1", srv.port());
            test::rawSend(s, rawPost(srv.port(), completionBody(makePrompt(64, seed), 4000, false)));
            return s;
        };
        const auto a = send(83);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto b = send(84);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        test::rawClose(b);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        test::rawClose(a);
        const double t0 = nowSeconds();
        CHECK(waitIdle(srv, 10.0));
        CHECK(nowSeconds() - t0 < 1.0);
        CHECK_EQ(g_log.count("starting after"), std::size_t(0));  // b never took the slot
    }
}

// P2-3: KV pool too small for concurrent long prompts: they queue (all 200), never 500
void testFrPoolPrefill() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 8192;
    TestServer srv(su);
    std::vector<std::thread> th;
    std::vector<HttpResult> rs(3);
    for (int i = 0; i < 3; ++i)
        th.emplace_back([&, i] { rs[i] = srv.post("/v1/completions", completionBody(makePrompt(6000 - 500 * i, 90 + i), 16)); });
    for (auto& t : th) t.join();
    for (int i = 0; i < 3; ++i) {
        CHECK_EQ(rs[i].status, 200);
        CHECK_EQ(completionText(rs[i]), decode(srv.model().greedyReference(makePrompt(6000 - 500 * i, 90 + i), 16, true)));
    }
    CHECK_EQ(srv.model().poison(), 0u);
    // the residual path (a prefill that still runs out of pages) answers 503 + Retry-After
    const std::string e503 = errorResponse(503, "full", "Retry-After: 5\r\n");
    CHECK(e503.starts_with("HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Type: application/json"));
}

// P3-8 (with P2-3): decode-time pool exhaustion is not a silent "length"
void testFrPoolDecode() {
    ServerSetup su = baseSetup();
    su.mc.parallel = 2;
    su.mc.slot_ctx = 8192;
    su.mc.pool_tokens = 8192;
    TestServer srv(su);
    std::vector<std::thread> th;
    std::vector<HttpResult> rs(2);
    const std::uint32_t pn[2] = {500, 3000}, mt[2] = {7000, 4500};
    for (int i = 0; i < 2; ++i)
        th.emplace_back([&, i] { rs[i] = srv.post("/v1/completions", completionBody(makePrompt(pn[i], 95 + i), mt[i])); });
    for (auto& t : th) t.join();
    int cut = 0;
    for (int i = 0; i < 2; ++i) {
        CHECK_EQ(rs[i].status, 200);
        if (usageCompletion(rs[i]) < mt[i]) {
            ++cut;
            CHECK_EQ(finishReason(rs[i]), std::string("length"));
            CHECK(rs[i].body.find("\"finish_cause\":\"kv_pool_exhausted\"") != std::string::npos);
        } else {
            CHECK(rs[i].body.find("finish_cause") == std::string::npos);
        }
    }
    CHECK(cut >= 1);
}

// P2-4: disallowed Origin -> 403 for POST (also text/plain simple requests); Host allow-list (DNS rebinding)
void testFrCrossOrigin() {
    const std::string chat = R"({"messages":[{"role":"user","content":"q"}],"max_tokens":4,"temperature":0})";
    CHECK(hostAllowed("192.168.1.5:8080", {}, "0.0.0.0"));
    CHECK(hostAllowed("[fe80::1]:80", {}, "::"));
    CHECK(!hostAllowed("evil.example", {}, "0.0.0.0"));
    CHECK(hostAllowed("192.168.1.5", {}, "192.168.1.5"));
    CHECK(!hostAllowed("192.168.1.6", {}, "192.168.1.5"));
    CHECK(hostAllowed("[fe80::1]:8080", {}, "fe80::1"));
    CHECK(hostAllowed("localhost.:8080", {}, "127.0.0.1"));
    CHECK(!hostAllowed("localhost:80x", {}, "127.0.0.1"));
    CHECK(!hostAllowed("127.0.0.1.nip.io", {}, "127.0.0.1"));
    CHECK(hostAllowed("anything.example", {"*"}, "127.0.0.1"));
    CHECK(hostAllowed("", {}, "127.0.0.1"));  // no Host header (HTTP/1.0 tools)
    {
        ServerSetup su = baseSetup();
        TestServer srv(su);
        const std::uint16_t p = srv.port();
        g_log.clear();
        const auto r = test::httpRequest("127.0.0.1", p, "POST", "/v1/completions", completionBody(makePrompt(32, 82), 8), 30,
                                         "Origin: http://evil.example\r\nContent-Type: text/plain\r\n");
        CHECK_EQ(r.status, 403);
        CHECK_EQ(g_log.count("POST /v1/completions | stream"), std::size_t(0));  // never built / run
        CHECK_EQ(test::httpRequest("127.0.0.1", p, "POST", "/v1/chat/completions", chat, 30, "Origin: null\r\n").status, 403);
        CHECK_EQ(test::httpRequest("127.0.0.1", p, "POST", "/v1/chat/completions", chat, 30, "Origin: http://localhost:3000\r\n").status, 200);
        CHECK_EQ(test::httpRequest("127.0.0.1", p, "POST", "/v1/chat/completions", chat, 30).status, 200);  // no Origin (SDK, curl)
        // GET endpoints stay answerable (without CORS headers) for other origins: no state change
        CHECK_EQ(test::httpRequest("127.0.0.1", p, "GET", "/health", "", 30, "Origin: http://evil.example\r\n").status, 200);
        // DNS rebinding: Host must be loopback (or the bound address / --allow-host)
        auto rawReq = [&](const std::string& req) {
            const auto s = test::rawConnect("127.0.0.1", p);
            test::rawSend(s, req);
            const std::string resp = test::rawRecvAll(s, 10);
            test::rawClose(s);
            return resp;
        };
        const std::string b = completionBody(makePrompt(16, 83), 4);
        auto post = [&](const std::string& host) {
            return rawReq(std::format("POST /v1/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                                      host, b.size(), b));
        };
        CHECK(post("evil.example").starts_with("HTTP/1.1 403"));
        CHECK(post(std::format("evil.example:{}", p)).starts_with("HTTP/1.1 403"));
        CHECK(rawReq("GET /props HTTP/1.1\r\nHost: rebind.evil.example\r\n\r\n").starts_with("HTTP/1.1 403"));
        CHECK(post(std::format("localhost:{}", p)).starts_with("HTTP/1.1 200"));
        CHECK(post(std::format("127.0.0.1:{}", p)).starts_with("HTTP/1.1 200"));
        CHECK(post(std::format("[::1]:{}", p)).starts_with("HTTP/1.1 200"));
        CHECK(post("LOCALHOST").starts_with("HTTP/1.1 200"));
    }
    {  // --allow-host extends the Host list; --cors-origin extends the Origin list
        ServerSetup su = baseSetup();
        su.http.allowed_hosts = {"myhost.lan"};
        su.http.cors_origins = {"https://app.example.com"};
        TestServer srv(su);
        const std::uint16_t p = srv.port();
        const auto s = test::rawConnect("127.0.0.1", p);
        test::rawSend(s, std::format("GET /health HTTP/1.1\r\nHost: myhost.lan:{}\r\n\r\n", p));
        CHECK(test::rawRecvAll(s, 10).starts_with("HTTP/1.1 200"));
        test::rawClose(s);
        CHECK_EQ(test::httpRequest("127.0.0.1", p, "POST", "/v1/chat/completions", chat, 30, "Origin: https://app.example.com\r\n").status, 200);
        CHECK_EQ(test::httpRequest("127.0.0.1", p, "POST", "/v1/chat/completions", chat, 30, "Origin: https://evil.example\r\n").status, 403);
    }
    {  // --allow-local-images: never for a web page (an Origin that is not a loopback page), even with --cors-origin *
        ServerSetup su = baseSetup();
        su.vision = true;
        su.allow_files = true;
        su.http.cors_origins = {"*"};
        TestServer srv(su);
        const std::string img = (std::filesystem::temp_directory_path() / "whirl_fr_srv_img.bmp").string();
        {
            FILE* f = std::fopen(img.c_str(), "wb");
            const std::string bmp = makeBmp(64, 64, 7);
            if (f) {
                std::fwrite(bmp.data(), 1, bmp.size(), f);
                std::fclose(f);
            }
        }
        std::string esc;
        appendJsonStr(esc, img);
        const std::string body = R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":)" + esc +
                                 R"(}},{"type":"text","text":"what"}]}],"max_tokens":4,"temperature":0})";
        const auto web = test::httpRequest("127.0.0.1", srv.port(), "POST", "/v1/chat/completions", body, 30, "Origin: https://evil.example\r\n");
        CHECK_EQ(web.status, 400);
        CHECK(web.body.find("local image") != std::string::npos);
        CHECK_EQ(test::httpRequest("127.0.0.1", srv.port(), "POST", "/v1/chat/completions", body, 30).status, 200);  // no Origin: allowed
        std::filesystem::remove(img);
    }
}

// P2-5: --draft dflash without DeltaNet replay (gfx1151 / 8060S): drafts are produced, output unchanged
void testFrDFlashNoReplay() {
    // FR-DFL P3-4: the decision server_main makes before sizing the KV pool (dflashSnapSets)
    CHECK_EQ(dflashSnapSets(false, true, false, 8, false, std::nullopt), 7u);   // block 8: one full block
    CHECK_EQ(dflashSnapSets(false, true, false, 16, false, std::nullopt), 15u);
    CHECK_EQ(dflashSnapSets(false, true, false, 8, true, std::nullopt), std::min<std::uint32_t>(qwen35::max_ng_drafts, qwen35::gdn_max_snap));
    CHECK_EQ(dflashSnapSets(false, true, false, 8, false, 12u), 12u);           // WHIRL_SNAP_SETS raises it
    CHECK_EQ(dflashSnapSets(false, true, true, 8, true, std::nullopt), 0u);     // replay: none
    CHECK_EQ(dflashSnapSets(true, false, false, 8, true, std::nullopt), 0u);    // MTP: the MTP caps decide
    CHECK_EQ(dflashSnapSets(false, false, false, 8, true, std::nullopt), 0u);
    // ... and server_main makes it after the DFlash2 setup, before the KV pool is allocated: startup_order_slots
    // (arch025-C0) runs serveMain's own code for that on a recording model
    CHECK_EQ(literalSnapSets(15, std::nullopt), 15u);
    CHECK_EQ(literalSnapSets(7, 10u), 10u);
    CHECK_EQ(literalSnapSets(7, 99u), qwen35::gdn_max_snap);
    CHECK_EQ(literalSnapSets(0, std::nullopt), 1u);
    for (bool ngram : {false, true}) {
        ServerSetup su = dflashSetup(ngram);
        su.mc.replay = false;
        su.mc.dfl_miss = 0.3;
        if (ngram) su.mc.markov = 40;
        TestServer srv(su);
        g_log.clear();
        for (std::uint32_t n : {5u, 300u, 1500u}) {
            const auto p = makePrompt(n, 140 + n);
            const auto ref = srv.model().greedyReference(p, 120, true);
            auto r = srv.post("/v1/completions", completionBody(p, 120, n == 300));
            CHECK_EQ(r.status, 200);
            CHECK_EQ(n == 300 ? streamText(r, false) : completionText(r), decode(ref));
        }
        const Engine::Stats st = srv.engine().stats();
        CHECK(st.dfl_drafted > 0);
        CHECK(st.dfl_accepted > 0);
        CHECK(srv.model().snapSets() > 0);
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK(waitIdle(srv, 5.0));
        CHECK(g_log.count("literal drafts/cycle (DFlash2 / n-gram)") >= 1);  // the batch log shows them
    }
    {  // MTP without replay still matches the reference (snapshot rollback path of the mock)
        ServerSetup su = baseSetup();
        su.mc.replay = false;
        TestServer srv(su);
        const auto p = makePrompt(700, 150);
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p, 100))), decode(srv.model().greedyReference(p, 100, true)));
        CHECK_EQ(srv.model().poison(), 0u);
    }
}

// v0252-dspine-p3 (PLAN V1-151 U10): the VRAM fit check counts a DSpine drafter by its own config (dspineFitBytes ->
// dspine::memory): Qwen3.8-27B-DSpine-b16 Q8_0 (2.4 GB weights), 2048 capture rows, 2 slots of an 8192-row ring
void testDSpineFit() {
    constexpr std::uint64_t MiB = 1ull << 20;
    qwen35::DSpineConfig sc;
    sc.n_layer = 5, sc.n_embd = 5120, sc.n_head = 32, sc.n_head_kv = 8, sc.head_dim = 128, sc.n_ff = 17408;
    sc.block = 16, sc.window = 8192, sc.code_size = 1024, sc.rank = 512, sc.head_topk = 16;
    sc.target_layers = {2, 17, 32, 47, 62};
    qwen35::Config t;
    t.n_embd = 5120;
    t.n_vocab = 248320;
    const std::uint64_t w = 2400 * MiB;
    const whirl::dflash::Mem m = dspineFitBytes(sc, w, t, 2048, 2, 15, 150 * MiB);
    CHECK_EQ(m.weights, w);
    CHECK_EQ(m.capture, 200 * MiB);                          // 5 target layers x 2048 rows x 5120 x f32
    CHECK_EQ(m.rings, 2 * (320 * MiB + 8192 * 4));           // per slot: 5 layers x K,V x 8192 rows x 8 x 128 x f32 + positions
    // dspineSetup: block rows 5,443,776 B (16 rows x 84,995 f32 + the anchor code) + tail 32,121,664 B (15 x 248,320 logits,
    // 240 refinement rows) + 2048 ingest rows x (5120 + 2 x 1024 + 1) x 4 = 58,728,448 B
    CHECK_EQ(m.scratch, 96293888u);
    CHECK_EQ(m.snapshots, 15 * 150 * MiB);
    // every field of the config reaches the formula: a rank / code-size swap or a missing target layer changes the bytes
    qwen35::DSpineConfig s2 = sc;
    std::swap(s2.code_size, s2.rank);
    CHECK(dspineFitBytes(s2, w, t, 2048, 2, 15, 150 * MiB).scratch != m.scratch);
    s2 = sc;
    s2.target_layers.pop_back();
    CHECK(dspineFitBytes(s2, w, t, 2048, 2, 15, 150 * MiB).capture != m.capture);
}

// FR-DFL P3-1: the VRAM fit check counts the DFlash2 drafter (official 27B drafter: weights ~1.9 GiB,
// capture 200 MiB, 80 MiB of context ring per slot, ~65 MiB scratch, snapshot sets without replay)
void testDFlashFit() {
    constexpr std::uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
    qwen35::DFlashConfig dc;
    dc.n_layer = 5, dc.n_embd = 5120, dc.n_head = 32, dc.n_head_kv = 8, dc.head_dim = 128, dc.n_ff = 17408;
    dc.block = 8, dc.window = 2048, dc.conv_k = 2, dc.conv_group = 16, dc.sel_topk = 16, dc.sel_rank = 256;
    dc.target_layers = {6, 20, 34, 48, 62};
    qwen35::Config t;
    t.n_embd = 5120;
    t.n_vocab = 248320;
    const std::uint64_t w = 1961 * MiB;
    const whirl::dflash::Mem m = dflashFitBytes(dc, w, t, 2048, 4, 0, 0);
    CHECK_EQ(m.weights, w);
    CHECK_EQ(m.capture, 200 * MiB);                    // 5 target layers x 2048 rows x 5120 x f32
    CHECK_EQ(m.rings, 4 * (80 * MiB + 2048 * 4));      // per slot: 5 layers x K,V x 2048 rows x 8 x 128 x f32 + positions
    CHECK_EQ(m.scratch, 67998688u);                    // dflashSetup's draft block + 2048 ingest rows
    CHECK_EQ(m.snapshots, 0u);
    CHECK(m.total() > 2 * GiB + 400 * MiB && m.total() < 2 * GiB + 500 * MiB);
    const whirl::dflash::Mem ms = dflashFitBytes(dc, w, t, 2048, 1, 15, 150 * MiB);  // replay-less: 15 sets
    CHECK_EQ(ms.snapshots, 15 * 150 * MiB);
    CHECK_EQ(ms.rings, 80 * MiB + 2048 * 4);
    // a fit that has room without the drafter is reduced once the drafter is counted
    vram::FitInput fi;
    fi.weights = 15 * GiB;
    fi.fixed = 512 * MiB;
    fi.buf_per_row = 576 * 1024;
    fi.buf_fixed = 64 * MiB;
    fi.ckpt_bytes = 150 * MiB;
    fi.parallel = 1;
    fi.kv_per_token = 64 * 1024;
    fi.pool_min_tokens = 32768;
    fi.batch = 4096;
    fi.n_ck = 4;
    fi.n_spe = 2;
    fi.avail = vram::fixedNeed(fi, 4096, 4, 2) + 40000ull * fi.kv_per_token;
    const vram::FitPlan pa = vram::planFit(fi);
    CHECK(!pa.reduced && pa.fits && pa.pool_tokens >= 39000);
    vram::FitInput fd = fi;
    fd.fixed += m.total();
    const vram::FitPlan pb = vram::planFit(fd);
    CHECK(pb.reduced);
    CHECK(pb.batch < 4096 || pb.n_ck < 4);
    // server_main adds it to the fit input before planFit, and decides --draft dflash before that: startup_order_fit
    // (arch025-C0) runs serveMain's own code for that over a recording sizing module
}

// arch025-N10c (lane 1 leg 5): ServerRun::planSlots computed the per-slot replay rows itself (2d166f4 server_main.cpp:
// 958-959); it now takes model::slotStateBytes(sizing, cfg).pend1. The old expression, verbatim, must equal it.
static void testSlotReplayRows() {
    using namespace whirl;
    for (std::uint32_t msb : {16u, 32u}) {
        model::ArchSizing s;
        s.max_small_batch = msb;
        qwen35::Config cfg;
        cfg.n_layer = 64;
        cfg.interval = 4;
        cfg.d_conv = 4;
        cfg.n_k_heads = 16;
        cfg.n_v_heads = 48;
        cfg.d_state = 128;
        cfg.d_inner = 6144;
        std::uint64_t ng = 0;
        for (std::uint32_t li = 0; li < cfg.n_layer; ++li)
            if (!cfg.isAttn(li)) ++ng;
        const std::uint64_t pend = ng * (static_cast<std::uint64_t>(msb) * cfg.convCh() * 4 +
                                         static_cast<std::uint64_t>(msb) * cfg.n_v_heads * (cfg.d_state + cfg.headV() + 2) * 4);
        CHECK(pend > 0);
        CHECK_EQ(model::slotStateBytes(s, cfg).pend1, pend);
    }
}

// arch025-M5 (PLAN X-16, hipfire-arch-toy): a FAKE architecture table, never the product's. findArch finds the toy
// family by its GGUF name, its config reader and sizing interface feed the server's dGPU fit input (the same
// model::slotStateBytes and sizing calls server_main makes, in its order) and vram::planFit plans the KV pool. The
// toy's functions return made-up sizes, so every number below can only come through the module. What does NOT go
// through the module in 0.2.5: Model::load and the code after it (server_main holds a qwen35::Model; C1a / C1b).
namespace toy_arch {
constexpr std::uint64_t MiB = 1ull << 20;
qwen35::Config fromGguf(const gguf::File& f) {
    qwen35::Config c;
    c.n_layer = static_cast<std::uint32_t>(f.getUintOr("whirl-toy.block_count", 0));
    c.interval = 4, c.d_conv = 4, c.d_state = 128, c.n_k_heads = 2, c.n_v_heads = 4, c.d_inner = 512;
    c.n_embd = 64, c.n_vocab = 1000;
    return c;
}
qwen35::LoadEstimate estimateLoad(const gguf::File&, const qwen35::Config& cfg, bool embd_on_host, bool no_mtp) {
    qwen35::LoadEstimate e;
    e.weights = 3000 * MiB + cfg.n_layer * MiB;
    e.state = 7 * MiB;
    e.ffs = 1024, e.max_elems = 4096;
    e.embd_on_host = embd_on_host;
    e.has_mtp = !no_mtp;
    e.kv_f16 = 4096, e.kv_q8v = 3072, e.kv_q8h = 2560, e.kv_q4 = 1536;
    return e;
}
std::uint64_t bufferBytes(const qwen35::Config&, std::uint32_t B, std::uint64_t ffs, std::uint64_t, std::uint32_t fd_splits) {
    return 100 * MiB + B * (ffs + fd_splits);
}
std::uint32_t fdSplits(KvFormat kv) { return kv == KvFormat::q4 ? 256 : 64; }
std::uint64_t dflashBytes(const gguf::File&) { return 0; }
qwen35::MtpDefaults mtp(bool, hip::Arch) { return {2, 0.0f, 0, false}; }
// arch025-lane2 leg 6 (X-16): the toy's load entry. No qwen35 model: the engine's interface straight away, a host-memory
// MockModel on the toy's own NullBackend, shaped from the GGUF (block_count) and the load options (max_batch), so its
// shape can only come through the load entry. The deleter is the toy's (model::Owned).
NullBackend& ops() {
    static NullBackend nb;
    return nb;
}
int g_loads = 0;
std::uint32_t g_load_ctx = 1;
void freeServerModel(server::ServerModel* m) { delete m; }
model::Loaded load(const gguf::File& f, std::uint32_t max_ctx, qwen35::LoadStats& stats, const qwen35::LoadOptions& lo) {
    ++g_loads;
    g_load_ctx = max_ctx;
    test::MockConfig mc;
    mc.n_layer = static_cast<std::uint32_t>(f.getUintOr("whirl-toy.block_count", 0));
    mc.max_batch = lo.max_batch;
    mc.parallel = 2;
    mc.slot_ctx = 8192;
    mc.pool_tokens = 4096;  // a placeholder pool: the server's pool step resizes it
    stats.tensors = 1;
    model::Loaded r;
    r.server = model::Owned<server::ServerModel>(new test::MockModel(ops(), tok(), mc), &freeServerModel);
    return r;
}
constexpr model::ArchName names[] = {{"whirl-toy", false}};
constexpr model::ArchModule rows[] = {
    {"toy", names, &fromGguf, nullptr, {&estimateLoad, &bufferBytes, &fdSplits, &dflashBytes, 8, &mtp}, &load}};

// The server's slot and KV pool steps (startup::setupSlots / allocKvPool: the model type is a template parameter;
// whirl-server passes qwen35::Model) over the toy's ServerModel: every member those steps name, each answered by the
// ServerModel interface where it has one (snapshot sets, replay, state bytes, the pool) and recorded where it has none
// (setupSeqs: the ServerModel's slots exist from its load; dflashSetup: no drafter).
struct PoolModel {
    struct Dfr {
        std::uint32_t block = 0, ring = 0;
    };
    server::ServerModel& sm;
    std::uint64_t per_token = 0;  // the toy's KV bytes per token (its sizing's estimate)
    std::vector<std::string> calls;
    std::unique_ptr<Dfr> dfr;
    std::uint32_t cap_rows = 0;
    bool gdn_replay = sm.gdnReplay();
    std::vector<std::uint32_t> gdn_ord = std::vector<std::uint32_t>(sm.cfg().n_layer, 1);
    std::vector<std::uint64_t> ssm_state = std::vector<std::uint64_t>(sm.cfg().n_layer, 0);
    std::uint32_t snap_sets = sm.snapSets();
    whirl::relax::Params relax() const { return {}; }
    std::uint64_t pendLayerBytes() const { return 0; }
    std::uint64_t convBytes() const { return sm.convBytes(); }
    std::uint64_t ssmBytes() const { return sm.ssmBytes(); }
    std::uint64_t kvBytesPerToken() const { return per_token; }
    void setupSeqs(std::uint32_t n, std::uint32_t ctx) { calls.push_back(std::format("setupSeqs({},{})", n, ctx)); }
    void dflashSetup(std::uint32_t, std::uint32_t) { calls.push_back("dflashSetup"); }
    void ensureSnapshots(std::uint32_t n) {
        sm.ensureSnapshots(n);
        snap_sets = sm.snapSets();
        calls.push_back(std::format("ensureSnapshots({})", n));
    }
    void allocKvPool(std::uint32_t tokens) {
        calls.push_back(std::format("allocKvPool({}) -> {}", tokens, sm.resizePool(tokens) ? "resized" : "refused"));
    }
};
}  // namespace toy_arch

// a GGUF header of the toy family (no tensors): general.architecture = whirl-toy, 8 blocks
std::vector<std::uint8_t> toyGgufImage() {
    std::vector<std::uint8_t> img;
    const auto u32 = [&](std::uint32_t x) { for (int i = 0; i < 4; ++i) img.push_back(static_cast<std::uint8_t>(x >> (8 * i))); };
    const auto u64 = [&](std::uint64_t x) { for (int i = 0; i < 8; ++i) img.push_back(static_cast<std::uint8_t>(x >> (8 * i))); };
    const auto str = [&](std::string_view s) { u64(s.size()); img.insert(img.end(), s.begin(), s.end()); };
    u32(0x46554747), u32(3), u64(0), u64(2);  // "GGUF" v3, no tensors, 2 keys
    str("general.architecture"), u32(8), str("whirl-toy");
    str("whirl-toy.block_count"), u32(4), u32(8);
    while (img.size() % 32) img.push_back(0);  // data section alignment (no tensor data)
    return img;
}

void testFakeArchFit() {
    const model::ArchTable table{toy_arch::rows};
    // File::parse keeps views into the bytes (gguf.h: `bytes` must outlive the File): the image is a named local
    const std::vector<std::uint8_t> img = toyGgufImage();
    const gguf::File f = gguf::File::parse(img);
    // the lookup server_main does
    const std::string_view arch_name = f.getStringOr("general.architecture", "");
    const model::ArchModule* const am = model::findArch(arch_name, table);
    CHECK(am == &toy_arch::rows[0]);
    CHECK(model::findArch("qwen35", table) == nullptr);
    CHECK_EQ(model::unsupportedArchText("qwen35", table), std::string("general.architecture = 'qwen35' (WHIRL supports whirl-toy only)"));
    if (!am) return;
    const qwen35::Config cfg = am->fromGguf(f);
    CHECK_EQ(cfg.n_layer, 8u);
    // server_main's dGPU fit (arch025-C0: its own code, startup::dgpuFit: estimate, slot state, KV estimate -> splits,
    // buffers at 2048 / 4096, planFit)
    const std::uint32_t parallel = 2;
    startup::DgpuFitIn in;
    in.parallel = parallel;
    in.embd_on_host = true;
    in.nreq.mode = numerics::Mode::fast;  // a forced 4-bit KV format is fast-only (chooseKv)
    in.kv_req = KvFormat::q4;
    in.pool_min_tokens = 32768;
    in.max_batch = 4096;
    in.n_ck = 4;
    in.n_spe = 2;
    const startup::DgpuFit r0 = startup::dgpuFit(am->sizing, f, cfg, in);
    const qwen35::LoadEstimate& est = r0.est;
    CHECK_EQ(est.weights, 3008 * toy_arch::MiB);
    CHECK(est.has_mtp && est.embd_on_host);
    const model::SlotStateBytes& ssb = r0.ssb;
    const std::uint64_t conv_ch = 2 * 2 * 128 + 512, head_v = 512 / 4;
    CHECK_EQ(ssb.st1, 6 * (3 * conv_ch * 4 + 4ull * 128 * head_v * 4));            // 6 DeltaNet layers of 8
    CHECK_EQ(ssb.pend1, 6 * (8 * conv_ch * 4 + 8ull * 4 * (128 + head_v + 2) * 4));  // the toy's 8 replay rows
    std::uint64_t fixed = est.state + parallel * (ssb.st1 + ssb.pend1) + 65536ull * cfg.n_embd * 5 / 16 + (256ull << 20);
    fixed += (est.weights + fixed) / 25;
    CHECK_EQ(r0.fi.fixed, fixed);
    CHECK(!r0.dflash_mem);
    CHECK_EQ(r0.fi.buf_per_row, 1024u + 256u);  // q4 KV: the toy's 256 splits
    CHECK_EQ(r0.fi.buf_fixed, 100 * toy_arch::MiB);
    CHECK_EQ(r0.fi.ckpt_bytes, ssb.st1 + static_cast<std::uint64_t>(cfg.n_embd) * 4 + static_cast<std::uint64_t>(cfg.n_vocab) * 4);
    CHECK_EQ(r0.fi.kv_per_token, 1536u);
    CHECK_EQ(r0.fi.parallel, parallel);
    CHECK(r0.fi.pool_min_tokens == 32768u && r0.fi.batch == 4096u && r0.fi.n_ck == 4u && r0.fi.n_spe == 2u);
    // room for 50000 tokens with the requested batch / checkpoints: nothing is reduced, the pool gets them
    in.avail = vram::fixedNeed(r0.fi, 4096, 4, 2) + 50000ull * r0.fi.kv_per_token;
    const startup::DgpuFit r1 = startup::dgpuFit(am->sizing, f, cfg, in);
    CHECK(r1.plan.fits && !r1.plan.reduced);
    CHECK_EQ(r1.plan.pool_tokens, 50000u);
    // 10000 tokens short of the wanted pool: the planner lowers the batch / checkpoints from the toy's own sizes
    in.avail = vram::fixedNeed(r0.fi, 4096, 4, 2) + 22768ull * r0.fi.kv_per_token;
    const startup::DgpuFit r2 = startup::dgpuFit(am->sizing, f, cfg, in);
    CHECK(r2.plan.reduced && r2.plan.pool_tokens > 22768u);
    // the UMA check's snapshot sets (server_main: mtpDefaults(moe, gfx1151).drafts x st1) come from the module too
    CHECK_EQ(std::max<std::uint32_t>(1, am->sizing.mtpDefaults(cfg.moe, hip::Arch::gfx1151).drafts) * ssb.st1, 2 * ssb.st1);

    // arch025-lane2 leg 6 (X-16): the toy is LOADED through the registry (model::loadArch -> the row's load entry, as
    // whirl-server's model::loadServerModel calls it), with the batch the fit planned, and its ServerModel goes
    // through the server's pool steps: slots (startup::setupSlots), the pool sized from the VRAM left
    // (numerics::serverPoolFit, planPool's call), startup::allocKvPool. What stays qwen35-bound: whirl-server itself
    // refuses a family whose load gives no qwen35 model (loadServerModel; tests/model testArchRegistry).
    qwen35::LoadStats stats;
    qwen35::LoadOptions lo;
    lo.max_batch = r2.plan.batch;
    toy_arch::g_loads = 0;
    model::Loaded ld = model::loadArch(*am, f, 0, stats, lo);
    CHECK_EQ(toy_arch::g_loads, 1);
    CHECK_EQ(toy_arch::g_load_ctx, 0u);
    CHECK_EQ(stats.tensors, 1u);
    CHECK(!ld.qwen35);
    CHECK(ld.server != nullptr);
    if (!ld.server) return;
    server::ServerModel& sm = *ld.server;
    CHECK_EQ(sm.cfg().n_layer, cfg.n_layer);  // the toy's GGUF reached the model through its load
    CHECK_EQ(sm.maxBatch(), r2.plan.batch);   // and so did the planned batch (r2: reduced from 4096)
    CHECK(r2.plan.batch < 4096u || r2.plan.n_ck < 4u);
    toy_arch::PoolModel pm{sm, r1.fi.kv_per_token};
    startup::SlotSetupIn sin;
    sin.parallel = parallel;
    sin.slot_ctx = 8192;
    sin.n_layer = cfg.n_layer;
    const startup::SlotSetup slots = startup::setupSlots(pm, toy_arch::ops(), sin, startup::BatchDrafts{});
    // planPool: the pool from the VRAM left (here: exactly 50000 tokens of the toy's KV after nothing else) and the
    // toy's bytes per token, in pages of kv_page
    const std::uint64_t avail = 50000ull * pm.kvBytesPerToken();
    const numerics::PoolFit pf =
        numerics::serverPoolFit(avail, pm.kvBytesPerToken(), std::nullopt, false, sin.slot_ctx, false, kv_page, 8 * 50000u);
    CHECK_EQ(pf.pool, 50000u / kv_page * kv_page);
    CHECK_EQ(pf.slot_ctx, sin.slot_ctx);
    startup::allocKvPool(pm, pf.pool, slots);
    CHECK_EQ(pm.calls.size(), std::size_t{2});
    if (pm.calls.size() == 2) {
        CHECK_EQ(pm.calls[0], std::string("setupSeqs(2,8192)"));
        CHECK_EQ(pm.calls[1], std::format("allocKvPool({}) -> resized", pf.pool));
    }
    CHECK_EQ(sm.poolPages(), pf.pool / kv_page);  // the toy's own pool, through the ServerModel interface
    // a row without a load entry (the GGUF-name tables) loads nothing
    constexpr model::ArchModule no_load[] = {{"toy", toy_arch::names}};
    const model::Loaded none = model::loadArch(no_load[0], f, 0, stats, lo);
    CHECK(!none.qwen35 && !none.server);
    CHECK_EQ(toy_arch::g_loads, 1);
}

// arch025-C0 (replaces FR-DFL P3-1's check on positions in server_main.cpp's text): serveMain's dGPU fit
// (startup::dgpuFit) over a sizing module that records its calls. With --draft dflash the estimate leaves the MTP block
// out (the choice comes first: serveMain passes its result in), the drafter is added to the fit input before the 4%
// slack, and the plan is planFit of the finished input.
namespace c0_rec {
std::vector<std::string> g_calls;
qwen35::LoadEstimate estimateLoad(const gguf::File& f, const qwen35::Config& cfg, bool embd_on_host, bool no_mtp) {
    g_calls.push_back(std::format("estimateLoad(no_mtp={})", no_mtp ? 1 : 0));
    return toy_arch::estimateLoad(f, cfg, embd_on_host, no_mtp);
}
std::uint64_t bufferBytes(const qwen35::Config& cfg, std::uint32_t B, std::uint64_t ffs, std::uint64_t me, std::uint32_t fd_splits) {
    g_calls.push_back(std::format("bufferBytes({})", B));
    return toy_arch::bufferBytes(cfg, B, ffs, me, fd_splits);
}
std::uint32_t fdSplits(KvFormat kv) {
    g_calls.push_back("resolveFdSplits");
    return toy_arch::fdSplits(kv);
}
std::uint64_t dflashBytes(const gguf::File&) {
    g_calls.push_back("dflashWeightBytes");
    return 1961 * toy_arch::MiB;
}
std::string calls() {
    std::string s;
    for (const std::string& c : g_calls) s += (s.empty() ? "" : " ") + c;
    return s;
}
}  // namespace c0_rec

void testStartupOrderFit() {
    const model::ArchSizing rec{&c0_rec::estimateLoad, &c0_rec::bufferBytes, &c0_rec::fdSplits, &c0_rec::dflashBytes, 8, &toy_arch::mtp};
    // File::parse keeps views into the bytes (gguf.h: `bytes` must outlive the File): the image is a named local
    const std::vector<std::uint8_t> img = toyGgufImage();
    const gguf::File f = gguf::File::parse(img);
    const qwen35::Config cfg = toy_arch::fromGguf(f);
    const std::vector<std::uint8_t> img_d = toyGgufImage();
    const gguf::File drafter = gguf::File::parse(img_d);  // only its address reaches the recording sizing
    startup::DflashFitIn d;
    d.dc.n_layer = 5, d.dc.n_embd = 5120, d.dc.n_head = 32, d.dc.n_head_kv = 8, d.dc.head_dim = 128, d.dc.n_ff = 17408;
    d.dc.block = 8, d.dc.window = 2048, d.dc.conv_k = 2, d.dc.conv_group = 16, d.dc.sel_topk = 16, d.dc.sel_rank = 256;
    d.dc.target_layers = {6, 20, 34, 48, 62};
    d.file = &drafter;
    d.gdn_replay = false;  // replay-less: the drafter's snapshot sets are counted too
    d.ngram = false;  // the block decides the sets (block - 1)
    startup::DgpuFitIn in;
    in.parallel = 2;
    in.kv_req = KvFormat::q8h;
    in.pool_min_tokens = 32768;
    in.max_batch = 4096;
    in.n_ck = 4;
    in.n_spe = 2;
    // the pool's room depends on the fixed part (weights + 6 GiB: not every request fits, nothing is capped)
    in.avail = 3008 * toy_arch::MiB + (6ull << 30);
    for (bool dfl : {false, true}) {
        in.dflash.reset();
        if (dfl) in.dflash = d;
        c0_rec::g_calls.clear();
        const startup::DgpuFit r = startup::dgpuFit(rec, f, cfg, in);
        // the calls, in order (the estimate first, without the MTP block when the drafter is used)
        CHECK_EQ(c0_rec::calls(), std::string(dfl ? "estimateLoad(no_mtp=1) dflashWeightBytes resolveFdSplits bufferBytes(2048) bufferBytes(4096)"
                                                  : "estimateLoad(no_mtp=0) resolveFdSplits bufferBytes(2048) bufferBytes(4096)"));
        // the fixed part, computed here from the toy's sizes: drafter added before the 4% slack
        const qwen35::LoadEstimate est = toy_arch::estimateLoad(f, cfg, false, dfl);
        CHECK_EQ(r.est.weights, est.weights);
        CHECK_EQ(r.est.has_mtp, !dfl);
        const model::SlotStateBytes ssb = model::slotStateBytes(rec, cfg);
        std::uint64_t fixed = est.state + in.parallel * (ssb.st1 + ssb.pend1) + (dfl ? 0 : 65536ull * cfg.n_embd * 5 / 16) + (256ull << 20);
        std::uint64_t dm_total = 0;
        if (dfl) {
            const std::uint32_t sets = dflashSnapSets(false, true, false, d.dc.block, false, std::nullopt);
            CHECK_EQ(sets, 7u);
            const whirl::dflash::Mem dm = dflashFitBytes(d.dc, 1961 * toy_arch::MiB, cfg, whirl::dflash::captureRows(d.params, d.dc.window, 4096),
                                                         in.parallel, sets, ssb.st1);
            dm_total = dm.total();
            CHECK(r.dflash_mem.has_value());
            if (r.dflash_mem) CHECK_EQ(r.dflash_mem->total(), dm_total);
            CHECK(dm_total > 2ull << 30);  // the drafter's ~2 GiB
        } else {
            CHECK(!r.dflash_mem);
        }
        fixed += dm_total;
        fixed += (est.weights + fixed) / 25;
        CHECK_EQ(r.fi.fixed, fixed);
        // the plan is planFit of the finished input (not of a part of it)
        const vram::FitPlan again = vram::planFit(r.fi);
        CHECK_EQ(r.plan.need_fixed, again.need_fixed);
        CHECK_EQ(r.plan.pool_tokens, again.pool_tokens);
        CHECK(r.plan.batch == again.batch && r.plan.n_ck == again.n_ck && r.plan.n_spe == again.n_spe);
        CHECK(r.plan.reduced == again.reduced && r.plan.fits == again.fits && r.plan.note == again.note);
        // and a plan of the input without the drafter would give the pool its ~2 GiB more
        if (dfl) {
            vram::FitInput less = r.fi;
            less.fixed -= dm_total;
            CHECK(vram::planFit(less).pool_tokens > r.plan.pool_tokens);
        }
    }
}

// arch025-C0 (replaces FR-DFL P3-4's check on positions in server_main.cpp's text): serveMain's slot setup
// (startup::setupSlots) and KV pool allocation (startup::allocKvPool, which needs setupSlots' result) on a model that
// records its calls: the DFlash2 rings / scratch, then the snapshot sets (sized from the drafter's block), then the pool.
namespace c0_rec {
struct OrderModel {
    struct Dfr {
        std::uint32_t block = 0, ring = 0;
    };
    std::vector<std::string> calls;
    std::unique_ptr<Dfr> dfr;  // made by dflashSetup, as Model::dflashSetup does (src/model/dflash.cpp)
    std::uint32_t dfl_block = 8;
    std::uint32_t cap_rows = 2048;
    bool gdn_replay = false;
    std::vector<std::uint32_t> gdn_ord;
    std::vector<std::uint64_t> ssm_state;
    std::uint32_t snap_sets = 0;
    whirl::relax::Params relax() const { return {}; }
    std::uint64_t pendLayerBytes() const { return 1 << 20; }
    std::uint64_t convBytes() const { return 1 << 20; }
    std::uint64_t ssmBytes() const { return 1 << 20; }
    void setupSeqs(std::uint32_t n, std::uint32_t ctx) { calls.push_back(std::format("setupSeqs({},{})", n, ctx)); }
    void dflashSetup(std::uint32_t slots, std::uint32_t rows) {
        dfr = std::make_unique<Dfr>(Dfr{dfl_block, 2048});
        calls.push_back(std::format("dflashSetup({},{})", slots, rows));
    }
    void ensureSnapshots(std::uint32_t n) {
        snap_sets = std::max(snap_sets, n);
        calls.push_back(std::format("ensureSnapshots({})", n));
    }
    void allocKvPool(std::uint32_t tokens) { calls.push_back(std::format("allocKvPool({})", tokens)); }
    std::string trace() const {
        std::string s;
        for (const std::string& c : calls) s += (s.empty() ? "" : " ") + c;
        return s;
    }
};
}  // namespace c0_rec

// ---- arch025-C1a: whirl-server's argument table (src/server/server_args.cpp, moved out of serveMain). Defaults pinned to
// v0.2.4 (0e35407 server_main.cpp struct Options, identical text); every flag -> its Options field, in both the "--f V" and
// "--f=V" forms; the messages die() prints ("<program>: error: <message>", exit code 2); the numerics request; the help
// option list byte-identical to the 0e35407 release exe's --help (whirl-0.2.4-windows-x64\whirl-server.exe: 16913 B,
// sha256 62ed8e43...; the 6669-byte option list between the usage line and the environment variables, CRLF -> LF).
namespace c1a_args {
// vision::parseMode's three names (the server passes vision::parseMode itself; whirl_vision is not linked here)
bool visOk(std::string_view s) { return s == "auto" || s == "resident" || s == "stream"; }
struct Parsed {
    std::optional<Options> opt;
    std::string err;
};
Parsed parse(const std::vector<std::string>& a) {
    try {
        return {parseServerArgs(a, visOk), ""};
    } catch (const ArgError& e) {
        return {std::nullopt, e.what()};
    }
}
Options ok(const std::vector<std::string>& a) {
    Parsed p = parse(a);
    if (!p.opt) {
        std::fprintf(stderr, "  FAIL server_args_table: unexpected error '%s'\n", p.err.c_str());
        ++g_fail;
        return Options{};
    }
    return *p.opt;
}
std::string err(const std::vector<std::string>& a) {
    Parsed p = parse(a);
    return p.opt ? std::string("<no error>") : p.err;
}
std::string resolveErr(Options o, std::optional<std::string> env) {
    try {
        (void)resolveServerConfig(std::move(o), std::move(env));
        return "<no error>";
    } catch (const ArgError& e) {
        return e.what();
    }
}
std::uint64_t fnv1a(std::string_view s) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 0x100000001b3ull;
    }
    return h;
}
}  // namespace c1a_args

void testServerArgsTable() {
    using namespace c1a_args;
    using OU32 = std::optional<std::uint32_t>;
    using OU64 = std::optional<std::uint64_t>;
    using OS = std::optional<std::string>;
    // 1. defaults (0e35407: struct Options member initializers)
    {
        const Options o = ok({"m.gguf"});
        CHECK_EQ(o.path, std::string("m.gguf"));
        CHECK_EQ(o.host, std::string("127.0.0.1"));
        CHECK_EQ(o.port, std::uint16_t{8080});
        CHECK(!o.ctx);
        CHECK_EQ(o.parallel, 4u);
        CHECK(!o.parallel_given);
        CHECK(!o.ctx_per_slot);
        CHECK(!o.mtp_drafts);
        CHECK_EQ(o.draft, std::string("mtp"));
        CHECK(o.draft_model.empty());
        CHECK(!o.decode_min_tps);
        CHECK(!o.log_file);
        CHECK(!o.alias);
        CHECK(!o.kv_ram_mb);
        CHECK(!o.kv_ssd_dir);
        CHECK(!o.kv_ssd_gb);
        CHECK(!o.kv_ssd_mode);
        CHECK(!o.kv_ssd_delay);
        CHECK(o.device.empty());
        CHECK(!o.mmproj);
        CHECK_EQ(o.vis_idle_s, 60u);
        CHECK_EQ(o.vis_mode, std::string("auto"));
        CHECK_EQ(o.vis_cache_mb, std::uint64_t{1024});
        CHECK(!o.allow_local_images);
        CHECK(o.cors_origins.empty());
        CHECK(o.allowed_hosts.empty());
        CHECK(!o.mode_spec);
        CHECK(Options{}.path.empty());  // the model path has no default
    }
    // 2. every flag -> its field ("--f V" and "--f=V"); the model path may come anywhere
    {
        const Options o = ok({"--host", "0.0.0.0", "--port", "9000", "--ctx", "65536", "m.gguf", "--parallel", "2", "--ctx-per-slot",
                              "32768", "--mtp-drafts", "3", "--draft", "dflash", "--draft-model", "d.gguf", "--decode-min-tps", "0",
                              "--log-file", "x.log", "--alias", "swift", "--kv-ram-mb", "4096", "--kv-ssd-dir", "D:\\kv", "--kv-ssd-gb",
                              "0", "--kv-ssd-mode", "always", "--kv-ssd-delay", "30", "--device", "pci:71:0", "--mmproj", "v.gguf",
                              "--vis-idle-s", "5", "--vis-mode", "stream", "--vis-cache-mb", "0", "--allow-local-images",
                              "--cors-origin", "https://a.example", "--cors-origin", "*", "--allow-host", "myhost.lan", "--allow-host",
                              "*", "--fast"});
        CHECK_EQ(o.path, std::string("m.gguf"));
        CHECK_EQ(o.host, std::string("0.0.0.0"));
        CHECK_EQ(o.port, std::uint16_t{9000});
        CHECK_EQ(o.ctx, OU32(65536));
        CHECK_EQ(o.parallel, 2u);
        CHECK(o.parallel_given);
        CHECK_EQ(o.ctx_per_slot, OU32(32768));
        CHECK_EQ(o.mtp_drafts, OU32(3));
        CHECK_EQ(o.draft, std::string("dflash"));
        CHECK_EQ(o.draft_model, std::string("d.gguf"));
        CHECK_EQ(o.decode_min_tps, OU32(0));
        CHECK_EQ(o.log_file, OS("x.log"));
        CHECK_EQ(o.alias, OS("swift"));
        CHECK_EQ(o.kv_ram_mb, OU64(4096));
        CHECK_EQ(o.kv_ssd_dir, OS("D:\\kv"));
        CHECK_EQ(o.kv_ssd_gb, OU64(0));
        CHECK_EQ(o.kv_ssd_mode, OS("always"));
        CHECK_EQ(o.kv_ssd_delay, OU64(30));
        CHECK_EQ(o.device, std::string("pci:71:0"));
        CHECK_EQ(o.mmproj, OS("v.gguf"));
        CHECK_EQ(o.vis_idle_s, 5u);
        CHECK_EQ(o.vis_mode, std::string("stream"));
        CHECK_EQ(o.vis_cache_mb, std::uint64_t{0});
        CHECK(o.allow_local_images);
        CHECK(o.cors_origins == (std::vector<std::string>{"https://a.example", "*"}));
        CHECK(o.allowed_hosts == (std::vector<std::string>{"myhost.lan", "*"}));
        CHECK_EQ(o.mode_spec, OS("fast"));
    }
    {
        const Options o = ok({"--host=h", "--port=1", "-c=2048", "-np=3", "--ctx-per-slot=4096", "--mtp-drafts=99", "--draft=mtp",
                              "--draft-model=e.gguf", "--decode-min-tps=7", "--log-file=l", "--alias=a", "--kv-ram-mb=1",
                              "--kv-ssd-dir=s", "--kv-ssd-gb=2", "--kv-ssd-mode=off", "--kv-ssd-delay=3", "-dev=r9700", "--mmproj=p",
                              "--vis-idle-s=4", "--vis-mode=resident", "--vis-cache-mb=5", "--cors-origin=http://b", "--allow-host=h2",
                              "--balance=fp8,kvq8", "m.gguf"});
        CHECK_EQ(o.host, std::string("h"));
        CHECK_EQ(o.port, std::uint16_t{1});
        CHECK_EQ(o.ctx, OU32(2048));
        CHECK_EQ(o.parallel, 3u);
        CHECK(o.parallel_given);
        CHECK_EQ(o.ctx_per_slot, OU32(4096));
        CHECK_EQ(o.mtp_drafts, OU32(10));  // clamped to 1..qwen35::max_drafts
        CHECK_EQ(o.draft, std::string("mtp"));
        CHECK_EQ(o.draft_model, std::string("e.gguf"));
        CHECK_EQ(o.decode_min_tps, OU32(7));
        CHECK_EQ(o.log_file, OS("l"));
        CHECK_EQ(o.alias, OS("a"));
        CHECK_EQ(o.kv_ram_mb, OU64(1));
        CHECK_EQ(o.kv_ssd_dir, OS("s"));
        CHECK_EQ(o.kv_ssd_gb, OU64(2));
        CHECK_EQ(o.kv_ssd_mode, OS("off"));
        CHECK_EQ(o.kv_ssd_delay, OU64(3));
        CHECK_EQ(o.device, std::string("r9700"));
        CHECK_EQ(o.mmproj, OS("p"));
        CHECK_EQ(o.vis_idle_s, 4u);
        CHECK_EQ(o.vis_mode, std::string("resident"));
        CHECK_EQ(o.vis_cache_mb, std::uint64_t{5});
        CHECK(o.cors_origins == (std::vector<std::string>{"http://b"}));
        CHECK(o.allowed_hosts == (std::vector<std::string>{"h2"}));
        CHECK_EQ(o.mode_spec, OS("balance:fp8,kvq8"));
    }
    CHECK_EQ(ok({"m", "--mtp-drafts", "0"}).mtp_drafts, OU32(1));  // clamp low end
    CHECK_EQ(ok({"m", "--kv-ssd-mode", "shutdown"}).kv_ssd_mode, OS("shutdown"));
    CHECK_EQ(ok({"--precise", "m"}).mode_spec, OS("precise"));
    CHECK_EQ(ok({"--mode", "fast", "m"}).mode_spec, OS("fast"));
    CHECK_EQ(ok({"--mode=precise", "m"}).mode_spec, OS("precise"));
    CHECK_EQ(ok({"--balanced", "m"}).mode_spec, OS("balanced"));
    CHECK_EQ(ok({"-dev", "8060s", "m"}).device, std::string("8060s"));
    CHECK_EQ(ok({"-c", "1024", "m"}).ctx, OU32(1024));
    CHECK_EQ(ok({"m", "--ctx", "5", "--ctx", "6"}).ctx, OU32(6));  // a repeated value flag: the last one
    CHECK_EQ(ok({"m", "--port", "65535"}).port, std::uint16_t{65535});
    CHECK(!ok({"m", "--parallel", "4"}).ctx);  // --parallel is not --ctx; "--ctx-per-slot" is not "--ctx"
    CHECK(!ok({"m", "--ctx-per-slot", "8192"}).ctx);
    CHECK_EQ(ok({"m", "--draft-model", "x"}).draft, std::string("mtp"));  // "--draft-model" is not "--draft"
    // 3. the messages die() prints (0e35407 texts; the empty --kv-ssd-dir one is bug-emptyrootpaths, after 0e35407)
    CHECK_EQ(err({}), std::string("missing MODEL.gguf"));
    CHECK_EQ(err({"--host", "h"}), std::string("missing MODEL.gguf"));
    CHECK_EQ(err({"a.gguf", "b.gguf"}), std::string("unexpected argument b.gguf"));
    CHECK_EQ(err({"m", "--bogus"}), std::string("unknown option --bogus"));
    CHECK_EQ(err({"m", "--port"}), std::string("unknown option --port"));  // a value flag without its value
    CHECK_EQ(err({"m", "--port", "65536"}), std::string("invalid --port 65536"));
    CHECK_EQ(err({"m", "--port", "80x"}), std::string("invalid --port 80x"));
    CHECK_EQ(err({"m", "--port", "-1"}), std::string("invalid --port -1"));
    CHECK_EQ(err({"m", "-c", "x"}), std::string("invalid --ctx x"));
    CHECK_EQ(err({"m", "-np", "4294967296"}), std::string("invalid --parallel 4294967296"));
    CHECK_EQ(err({"m", "--mtp-drafts", ""}), std::string("invalid --mtp-drafts "));
    CHECK_EQ(err({"m", "--decode-min-tps", "q"}), std::string("invalid --decode-min-tps q"));
    CHECK_EQ(err({"m", "--ctx-per-slot", "q"}), std::string("invalid --ctx-per-slot q"));
    CHECK_EQ(err({"m", "--kv-ram-mb", "q"}), std::string("invalid --kv-ram-mb q"));
    CHECK_EQ(err({"m", "--kv-ssd-gb", "q"}), std::string("invalid --kv-ssd-gb q"));
    CHECK_EQ(err({"m", "--kv-ssd-delay", "q"}), std::string("invalid --kv-ssd-delay q"));
    CHECK_EQ(err({"m", "--vis-idle-s", "q"}), std::string("invalid --vis-idle-s q"));
    CHECK_EQ(err({"m", "--vis-cache-mb", "q"}), std::string("invalid --vis-cache-mb q"));
    CHECK_EQ(err({"m", "--draft", "x"}), std::string("invalid --draft x (mtp, dflash or dspine)"));
    CHECK_EQ(err({"m", "--kv-ssd-dir", ""}),
             std::string("--kv-ssd-dir is empty (give a folder; to turn the SSD tier off use --kv-ssd-gb 0 or --kv-ssd-mode off)"));
    CHECK_EQ(err({"m", "--kv-ssd-mode", "never"}), std::string("invalid --kv-ssd-mode never (expected always, shutdown or off)"));
    CHECK_EQ(err({"m", "--device", "a", "-dev", "b"}), std::string("give --device only once"));
    CHECK_EQ(err({"m", "-dev", "a", "--device=b"}), std::string("give --device only once"));
    CHECK_EQ(err({"m", "--vis-mode", "fast"}), std::string("invalid --vis-mode fast"));
    CHECK_EQ(err({"m", "--cors-origin", "a.example"}),
             std::string("invalid --cors-origin a.example (give an origin such as https://app.example.com, or *)"));
    CHECK_EQ(err({"m", "--allow-host", "a/b"}), std::string("invalid --allow-host a/b (give a host name such as myhost.lan, or *)"));
    CHECK_EQ(err({"m", "--allow-host="}), std::string("invalid --allow-host  (give a host name such as myhost.lan, or *)"));
    CHECK_EQ(err({"m", "--mode"}), std::string("missing value for --mode"));
    CHECK_EQ(err({"m", "--precise", "--fast"}), std::string("give one numerics mode (--precise, --balance, --fast or --mode M)"));
    {
        const std::string e = err({"m", "--mode", "turbo"});  // numerics::parseMode's own message
        CHECK(e != "<no error>" && !e.empty());
        CHECK(err({"m", "--fast=nosuchitem"}) != "<no error>");
    }
    // the first bad argument wins (the loop stops there)
    CHECK_EQ(err({"m", "--port", "x", "--bogus"}), std::string("invalid --port x"));
    // 4. resolveServerConfig: numerics::resolve (flag, else WHIRL_MODE, else balance), then --parallel 1..16
    {
        const ResolvedConfig d = resolveServerConfig(ok({"m"}), std::nullopt);
        CHECK(d.nreq.mode == numerics::Mode::balance);
        CHECK_EQ(d.nreq.source, std::string("default"));
        CHECK_EQ(d.opt.path, std::string("m"));
        const ResolvedConfig e = resolveServerConfig(ok({"m"}), OS("precise"));
        CHECK(e.nreq.mode == numerics::Mode::precise);
        CHECK_EQ(e.nreq.source, std::string("WHIRL_MODE"));
        const ResolvedConfig blank = resolveServerConfig(ok({"m"}), OS("  "));
        CHECK(blank.nreq.mode == numerics::Mode::balance);
        CHECK_EQ(blank.nreq.source, std::string("default"));
        const ResolvedConfig f = resolveServerConfig(ok({"m", "--fast"}), OS("precise"));  // the flag wins
        CHECK(f.nreq.mode == numerics::Mode::fast);
        CHECK_EQ(f.nreq.source, std::string("command line"));
        CHECK(resolveErr(ok({"m"}), OS("turbo")) != "<no error>");
        CHECK_EQ(resolveServerConfig(ok({"m", "-np", "16"}), std::nullopt).opt.parallel, 16u);
        CHECK_EQ(resolveServerConfig(ok({"m", "-np", "1"}), std::nullopt).opt.parallel, 1u);
        CHECK_EQ(resolveErr(ok({"m", "-np", "0"}), std::nullopt), std::string("--parallel must be 1..16"));
        CHECK_EQ(resolveErr(ok({"m", "--parallel", "17"}), std::nullopt), std::string("--parallel must be 1..16"));
        // a bad WHIRL_MODE is reported before the --parallel range (resolve runs first, as in serveMain)
        CHECK(resolveErr(ok({"m", "-np", "0"}), OS("turbo")) != std::string("--parallel must be 1..16"));
    }
    // 5. v0252-dspine-p4: WHIRL_DRAFT = --draft (the abscreen arms are environment sets on one exe; llama.cpp --spec-type /
    // LLAMA_ARG_SPEC_TYPE): unset or empty = no change, the --draft flag wins, a bad value is refused like the flag
    {
        const auto drafted = [](Options o, std::optional<std::string> env) {
            try {
                applyDraftEnv(o, env);
                return o.draft;
            } catch (const ArgError& e) {
                return std::string("error: ") + e.what();
            }
        };
        CHECK(!ok({"m"}).draft_given);
        CHECK(ok({"m", "--draft", "mtp"}).draft_given);
        CHECK_EQ(drafted(ok({"m"}), std::nullopt), std::string("mtp"));
        CHECK_EQ(drafted(ok({"m"}), OS("")), std::string("mtp"));
        CHECK_EQ(drafted(ok({"m"}), OS("dspine")), std::string("dspine"));
        CHECK_EQ(drafted(ok({"m"}), OS("dflash")), std::string("dflash"));
        CHECK_EQ(drafted(ok({"m"}), OS("mtp")), std::string("mtp"));
        CHECK_EQ(drafted(ok({"m", "--draft", "mtp"}), OS("dspine")), std::string("mtp"));  // the flag wins
        CHECK_EQ(drafted(ok({"m", "--draft=dspine"}), OS("mtp")), std::string("dspine"));
        CHECK_EQ(drafted(ok({"m"}), OS("x")), std::string("error: invalid WHIRL_DRAFT x (mtp, dflash or dspine)"));
        CHECK_EQ(drafted(ok({"m", "--draft", "mtp"}), OS("x")), std::string("mtp"));  // not read when the flag is given
    }
}

// arch025-gaptests G18 (X4 report): the WHIRL_KV_SSD_DIR= startup refusal of bug-emptyrootpaths (37ad538), which no
// gate test pinned. checkKvSsdDirEnv is the check serveMain runs after resolveServerConfig; the whole path (the env
// read in a child process, exit code 2) is the release_gate step cpu_emptyroot (tools/repro/emptyroot_paths.ps1).
void testServerKvSsdDirEnv() {
    using namespace c1a_args;
    using OS = std::optional<std::string>;
    const auto envErr = [](const Options& o, const OS& v) -> std::string {
        try {
            checkKvSsdDirEnv(o, v);
            return "<no error>";
        } catch (const ArgError& e) {
            return e.what();
        }
    };
    const std::string refused =
        "WHIRL_KV_SSD_DIR is empty (give a folder or remove the variable; to turn the SSD tier off use --kv-ssd-gb 0 or --kv-ssd-mode off)";
    // set but empty, no --kv-ssd-dir: refused (before 37ad538: accepted -> \whirl.lock / \<fp>.wkv at the drive root)
    CHECK_EQ(envErr(ok({"m"}), OS("")), refused);
    // even with the SSD tier switched off by the other flags: the message names those flags, the value is still wrong
    CHECK_EQ(envErr(ok({"m", "--kv-ssd-gb", "0"}), OS("")), refused);
    // unset, or a folder: accepted
    CHECK_EQ(envErr(ok({"m"}), std::nullopt), std::string("<no error>"));
    CHECK_EQ(envErr(ok({"m"}), OS("D:\\kv")), std::string("<no error>"));
    CHECK_EQ(envErr(ok({"m"}), OS(" ")), std::string("<no error>"));  // only the empty string (as --kv-ssd-dir)
    // --kv-ssd-dir given: it wins, the variable is not looked at (as the tier setup: opt.kv_ssd_dir, else the env)
    CHECK_EQ(envErr(ok({"m", "--kv-ssd-dir", "D:\\kv"}), OS("")), std::string("<no error>"));
    CHECK_EQ(envErr(ok({"m", "--kv-ssd-dir=D:\\kv"}), OS("")), std::string("<no error>"));
}

void testServerHelpBody() {
    using namespace c1a_args;
    const std::string_view body(kHelpBody);
    // v0252-ornkv2 (2026-11-12): "MoE f16 KV" -> "MoE f16 KV (8060S: q8h)" in the mode help (+13 bytes; int8 KV for MoE
    // models in balance on the Radeon 8060S). Was 6669 / 0xf3f8420410023c7a; the new values are computed from the literal
    // (scratch\v0252_ornkv2\helppin.py, which gives the old pair on the old text).
    // v0252-dspine-p3 (2026-12-03): + the --draft dspine lines and "DFlash2 / DSpine drafter GGUF for --draft dflash / dspine"
    // (+216 bytes). Was 6682 / 0x8ab608283875d8dd; new pair from scratch\v0252_dspine\p3\helppin_p3.py (old pair on the old text).
    CHECK_EQ(body.size(), std::size_t{6898});
    CHECK_EQ(fnv1a(body), 0x4f881af561c4bb8dull);
    CHECK(body.find("decode activations; MoE f16 KV (8060S: q8h); --precise: f16/f32 activations,\n") != std::string_view::npos);
    CHECK(body.starts_with("Loads a qwen35 / qwen35moe GGUF model on the GPU"));
    CHECK(body.ends_with("  -V, --version            show the version\n"));
}

void testStartupOrderSlots() {
    NullBackend nb;
    const auto run = [&](bool use_mtp, bool use_dflash, bool replay, std::optional<std::string> snap_env, std::uint32_t block = 8, bool ngram = false) {
        c0_rec::OrderModel m;
        m.dfl_block = block;
        m.gdn_replay = replay;
        m.gdn_ord.assign(8, 6);
        m.ssm_state = {0, 0, 0, 1, 0, 0, 0, 1};
        startup::SlotSetupIn in;
        in.parallel = 2;
        in.slot_ctx = 8192;
        in.n_layer = 8;
        in.use_mtp = use_mtp;
        in.use_dflash = use_dflash;
        in.drafts = 3;
        in.ngram = ngram;
        in.snap_sets_env = std::move(snap_env);
        startup::BatchDrafts bd{};
        bd.fill(3);
        const startup::SlotSetup slots = startup::setupSlots(m, nb, in, bd);
        startup::allocKvPool(m, 65536, slots);
        return m.trace();
    };
    // --draft dflash without replay: rings / scratch, then the block's 7 snapshot sets, then the pool
    CHECK_EQ(run(false, true, false, std::nullopt), std::string("setupSeqs(2,8192) dflashSetup(2,2048) ensureSnapshots(7) allocKvPool(65536)"));
    CHECK_EQ(run(false, true, false, std::nullopt, 16), std::string("setupSeqs(2,8192) dflashSetup(2,2048) ensureSnapshots(15) allocKvPool(65536)"));
    CHECK_EQ(run(false, true, false, std::string("12")), std::string("setupSeqs(2,8192) dflashSetup(2,2048) ensureSnapshots(12) allocKvPool(65536)"));
    CHECK_EQ(run(false, true, false, std::nullopt, 8, true), std::format("setupSeqs(2,8192) dflashSetup(2,2048) ensureSnapshots({}) allocKvPool(65536)",
             dflashSnapSets(false, true, false, 8, true, std::nullopt)));  // n-gram drafts too
    // with replay: no snapshot sets
    CHECK_EQ(run(false, true, true, std::nullopt), std::string("setupSeqs(2,8192) dflashSetup(2,2048) allocKvPool(65536)"));
    // MTP without replay: the MTP caps' sets, no DFlash2 setup; plain decoding: slots and pool only
    const std::string mtp = run(true, false, false, std::nullopt);
    CHECK(mtp.starts_with("setupSeqs(2,8192) ensureSnapshots(") && mtp.ends_with(") allocKvPool(65536)"));
    CHECK(mtp.find("dflashSetup") == std::string::npos);
    CHECK_EQ(run(false, false, false, std::nullopt), std::string("setupSeqs(2,8192) allocKvPool(65536)"));
}

// P3-1: a request arriving after the engine loop has stopped gets 503 at once (no hang)
// REVIEW-ARCH4 P3-5: a runOnLoop call that times out is cancelled: when the loop later runs its queued calls, the
// timed-out closure (which may capture the caller's locals by reference) must not run.
void testRunOnLoopTimeoutCancels() {
    ServerSetup su = baseSetup();
    TestServer srv(su);
    srv.stopEngine();  // the loop has returned: nothing runs the queued call
    auto ran = std::make_shared<std::atomic<bool>>(false);
    bool threw = false;
    try {
        srv.engine().runOnLoop([ran] { ran->store(true); }, std::chrono::milliseconds(50));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    srv.engine().runLoop();  // stop_ is set: runs the queued calls once and returns
    CHECK(!ran->load());
    // (the claimed path, a call the running loop executes, is what every onEngine() reader in this file uses)
}

void testFrShutdown503() {
    ServerSetup su = baseSetup();
    TestServer srv(su);
    srv.stopEngine();
    const double t0 = nowSeconds();
    const auto r = test::httpRequest("127.0.0.1", srv.port(), "POST", "/v1/completions", completionBody(makePrompt(16, 160), 4), 5);
    CHECK_EQ(r.status, 503);
    CHECK(nowSeconds() - t0 < 2.0);
}

// P3-3, P3-4, P3-6: protocol details
void testFrProtocol() {
    // P3-3: what is streamed is always a prefix of the final (sanitized) text
    const std::vector<std::string> cases = {std::string("ab\xE0" "bc\xF0\x9F\x98\x80" "d\xC3"),
                                            std::string("\xED\xA0\x80x\xC3\xA9\xF4\x90\x80\x80y"), std::string("\x80\xBFq\xE2\x82"),
                                            std::string("ok \xE4\xBD\xA0\xE5\xA5\xBD"), std::string("\xC0\xAF" "a\xF0\x9F" "b")};
    for (const std::string& bytes : cases) {
        Out o;
        std::vector<std::string> streamed;
        for (char c : bytes) {
            o.text.push_back(c);
            o.valid = sanitizeUtf8Prefix(o.text, o.valid);
            streamed.emplace_back(o.text.substr(0, o.valid));
        }
        const std::string fin = sanitizeUtf8(o.text);
        CHECK(isValidUtf8(fin));
        for (const std::string& s : streamed) CHECK(fin.starts_with(s));
    }
    CHECK_EQ(sanitizeUtf8("ab\xE0" "bc"), std::string("ab\xEF\xBF\xBD" "bc"));
    // P3-4: a tiny positive temperature is greedy; > 100 has a correct message
    {
        const Params p = parseParams(json::parse(R"({"temperature":1e-40})").asObject(), true, true);
        CHECK(p.temperature == 0.0f);
        const Params q = parseParams(json::parse(R"({"temperature":0.0005})").asObject(), true, true);
        CHECK(q.temperature == 0.0f);
        const Params r = parseParams(json::parse(R"({"temperature":0.01})").asObject(), true, true);
        CHECK(r.temperature > 0.0f);
        std::string msg;
        try {
            parseParams(json::parse(R"({"temperature":150})").asObject(), true, true);
        } catch (const RequestError& e) {
            msg = e.what();
        }
        CHECK_EQ(msg, std::string("temperature must be in [0, 100]"));
    }
    // P3-6: stop strings: at most 16, each at most 256 bytes
    {
        auto threw = [](const std::string& js) {
            try {
                parseParams(json::parse(js).asObject(), true, true);
            } catch (const RequestError&) {
                return true;
            }
            return false;
        };
        auto list = [](int n) {
            std::string s = R"({"stop":[)";
            for (int i = 0; i < n; ++i) s += std::format("{}\"s{}\"", i ? "," : "", i);
            return s + "]}";
        };
        CHECK(threw(list(17)));
        CHECK(!threw(list(16)));
        CHECK(threw("{\"stop\":\"" + std::string(257, 'x') + "\"}"));
        CHECK(!threw("{\"stop\":\"" + std::string(256, 'x') + "\"}"));
    }
}

// P3-7: completion_tokens counts the tokens up to the one that completes the stop string
void testFrStopTokens() {
    ServerSetup su = baseSetup();  // MTP: several tokens per cycle
    TestServer srv(su);
    const auto p = makePrompt(500, 170);
    const auto ref = srv.model().greedyReference(p, 300, true);
    const std::string full = decode(ref);
    for (std::size_t at : {std::size_t(40), full.size() / 2}) {
        const std::string stop = full.substr(at, 5);
        const std::size_t end = full.find(stop) + stop.size();
        std::uint64_t want = 0;
        while (want < ref.size() && decode(std::span<const std::uint32_t>(ref.data(), want)).size() < end) ++want;
        std::string js;
        appendJsonStr(js, stop);
        auto r = srv.post("/v1/completions",
                          std::format("{{\"prompt\":{},\"max_tokens\":300,\"temperature\":0,\"ignore_eos\":true,\"stop\":[{}]}}", idsJson(p), js));
        CHECK_EQ(finishReason(r), std::string("stop"));
        CHECK_EQ(usageCompletion(r), want);
    }
    // arch025-x1m2 (mutant r3-stop-count-gt): a stop string that ends exactly where a token's piece starts; a token
    // generated in the same cycle that starts at the stop's end is after the stop (not counted). Several boundaries, so
    // some of them fall inside one MTP cycle.
    std::size_t n_cases = 0;
    for (std::size_t k = 24; k < 120 && k < ref.size(); k += 7) {
        const std::size_t end = decode(std::span<const std::uint32_t>(ref.data(), k)).size();
        if (end < 6 || decode(std::span<const std::uint32_t>(ref.data(), k - 1)).size() >= end) continue;
        const std::string stop = full.substr(end - 5, 5);
        if (full.find(stop) + stop.size() != end) continue;  // first match elsewhere: not this boundary
        std::string js;
        appendJsonStr(js, stop);
        auto r = srv.post("/v1/completions",
                          std::format("{{\"prompt\":{},\"max_tokens\":300,\"temperature\":0,\"ignore_eos\":true,\"stop\":[{}]}}", idsJson(p), js));
        CHECK_EQ(finishReason(r), std::string("stop"));
        CHECK_EQ(usageCompletion(r), static_cast<std::uint64_t>(k));
        ++n_cases;
    }
    CHECK(n_cases >= 4);
}

// P3-12: a follow-up with a few new tokens on a cached prefix is not held behind a long prefill
void testFrShortFollowUp() {
    ServerSetup su = baseSetup();
    su.mc.prefill_us_per_row = 250;  // 12000 rows: 3 s of prefill
    TestServer srv(su);
    const auto p1 = makePrompt(400, 180);
    const auto o1 = srv.model().greedyReference(p1, 16, true);
    CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(p1, 16))), decode(o1));
    std::vector<std::uint32_t> p2 = p1;
    p2.insert(p2.end(), o1.begin(), o1.end());
    for (std::uint32_t t : makePrompt(6, 181)) p2.push_back(t);
    HttpResult rl;
    std::thread longer([&] { rl = srv.post("/v1/completions", completionBody(makePrompt(12000, 182), 4)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));  // the long prefill is running
    const double t0 = nowSeconds();
    const auto r2 = srv.post("/v1/completions", completionBody(p2, 1));  // done when its prefill is
    const double dt = nowSeconds() - t0;
    longer.join();
    CHECK_EQ(r2.status, 200);
    CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(p2, 1, true)));
    CHECK(cachedTokens(r2) >= p1.size());  // the follow-up reused its prefix (a short chunk)
    CHECK(dt < 1.5);                       // one 2048-row chunk of the long prefill (~0.5 s), not all of it (3 s)
    CHECK_EQ(rl.status, 200);
    CHECK_EQ(srv.model().poison(), 0u);
}

// P3-11: control characters in a request path are escaped in the log
void testFrLogInjection() {
    TestServer srv(baseSetup());
    g_log.clear();
    const auto s = test::rawConnect("127.0.0.1", srv.port());
    test::rawSend(s, "GET /x\x1b[2Jy\x07 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(test::rawRecvAll(s, 10).starts_with("HTTP/1.1 404"));
    test::rawClose(s);
    CHECK_EQ(g_log.count("/x\\x1b[2Jy\\x07 -> 404"), std::size_t(1));
    CHECK_EQ(g_log.count("\x1b"), std::size_t(0));
}

namespace {

// ---------------------------------------------------------------------------
// arch024-S6b: TierBridge (M5, spill half) driven directly. MockModel + NullBackend (host memory) and a real RAM-only
// tier::Tier as the tier (no SSD directory, so its IO thread copies nothing): the spans are checked against the
// model's pool arrays and checkpoint buffers, and the arena against the sources (Tier::verifySpans).

struct TbRig {
    NullBackend nb;
    std::unique_ptr<MockModel> model;
    std::vector<KvArr> kv;
    std::unique_ptr<chat::ChatTokens> ct;
    std::unique_ptr<PrefixStore> ps;
    std::unique_ptr<CkptStore> cs;
    std::unique_ptr<tier::Tier> tier;
    std::unique_ptr<TierBridge> tb;
    std::uint32_t n_gdn = 0;
    explicit TbRig(std::vector<std::uint32_t> extra_rows = {}, const TierBridge::Config& tc = {}, std::uint32_t min_tok = 64) {
        MockConfig mc;
        mc.parallel = 2;
        mc.slot_ctx = 16384;
        mc.pool_tokens = 131072;  // 512 pages of the mock's KV page
        mc.mtp = false;
        mc.kv_extra_rows = std::move(extra_rows);
        model = std::make_unique<MockModel>(nb, tok(), mc);
        kv = model->kvArrays();
        ct = std::make_unique<chat::ChatTokens>(tok());
        ps = std::make_unique<PrefixStore>(*ct, PrefixStore::Config{});
        cs = std::make_unique<CkptStore>(nb, *model, CkptStore::Layout{model->convBytes(), model->ssmBytes(), false});
        tier = tier::Tier::create(nb, 64ull << 20, 42, 0);
        tier::Config c;
        c.ram_bytes = 64ull << 20;
        c.min_tokens = min_tok;
        c.ssd_delay_ms = 0;
        tier::Layout lay;
        const auto& cfg = model->cfg();
        for (auto p : model->ssmState())
            if (p) ++n_gdn;
        lay.ck_bytes = n_gdn * (model->convBytes() + model->ssmBytes()) + static_cast<std::uint64_t>(cfg.n_embd) * 4 +
                       static_cast<std::uint64_t>(cfg.n_vocab) * 4;
        std::uint64_t per_tok = 0;
        for (const KvArr& a : kv) per_tok += a.row;
        lay.page_bytes = per_tok * qwen35::kv_page;
        lay.page_tokens = qwen35::kv_page;
        lay.tok_cap = mc.slot_ctx;
        tb = std::make_unique<TierBridge>(nb, *model, *ct, *ps, kv, tc);
        tb->attach(tier.get());
        ps->attachTier(tier.get());
        tier->start(c, lay, 7);
    }
    std::uint64_t* dead_out = nullptr;  // bug-tbrig-order: ~TbRig stores deadStreamEventUses() here when set
    ~TbRig() {
        // bug-tbrig-order: the product's teardown order (bug-server-exit-av: server_main's TierIoStop, then ~Engine,
        // then ~Tier; TestServer::shutdown): the tier IO thread stops and the tier stream drains (Tier::stopIo), the
        // engine-side owners go next (~Spe / ~SlotTier query spill fences recorded on the tier stream), the tier and its
        // stream last. Nothing is detached first (the product does not detach either).
        tier->stopIo();
        tb.reset();
        ps.reset();
        cs.reset();
        tier.reset();
        // bug-tbrig-order: no event use on a destroyed stream (NullBackend counts eventDone / eventSync of an event whose
        // stream is gone; HIP reads that stream through the event: bug-server-exit-av). A rig torn down in the wrong
        // order fails here, in whichever test used it.
        const std::uint64_t dead = nb.deadStreamEventUses();
        if (dead_out) *dead_out = dead;
        CHECK_EQ(dead, 0u);
    }
    // a slot holding toks with n checkpoints (seq order given), pages first_page.. (enough for the tokens)
    struct S {
        SlotPrefix sp;
        SlotTier st;
    };
    std::unique_ptr<S> slot(const std::vector<std::uint32_t>& toks, std::vector<std::uint32_t> ck_pos,
                            std::vector<std::uint64_t> ck_seq, std::int32_t first_page) {
        auto s = std::make_unique<S>();
        s->sp.cache_tokens = toks;
        s->sp.ckpts.resize(ck_pos.size());
        for (std::size_t j = 0; j < ck_pos.size(); ++j) {
            Ckpt& c = s->sp.ckpts[j];
            cs->init(c, true);
            // distinct bytes per checkpoint, so a swapped source shows in the arena
            std::vector<std::uint8_t> fill(static_cast<std::size_t>(cs->bytes(true)), static_cast<std::uint8_t>(0x10 + j));
            std::memcpy(reinterpret_cast<void*>(c.dev.get()), fill.data(), fill.size());
            c.valid = ck_pos[j] > 0;
            c.pos = ck_pos[j];
            c.seq = ck_seq[j];
            c.kind = "prompt-end";
        }
        const std::size_t np = (toks.size() + qwen35::kv_page - 1) / qwen35::kv_page;
        for (std::size_t p = 0; p < np; ++p) s->sp.pages.push_back(first_page + static_cast<std::int32_t>(p));
        s->sp.ckpt_seq = 10;
        return s;
    }
    // "kv<a>:p<page>" or "ck<j>.<part>" for a span source, "?" when it is neither
    std::string where(DevPtr p, const S& s) const {
        const std::uint64_t pool_pages = model->poolPages();
        for (std::size_t a = 0; a < kv.size(); ++a) {
            const std::uint64_t len = static_cast<std::uint64_t>(qwen35::kv_page) * kv[a].row;
            if (p >= kv[a].base && p < kv[a].base + pool_pages * len) {
                if ((p - kv[a].base) % len != 0) return "kv" + std::to_string(a) + ":unaligned";
                return "kv" + std::to_string(a) + ":p" + std::to_string((p - kv[a].base) / len);
            }
        }
        for (std::size_t j = 0; j < s.sp.ckpts.size(); ++j) {
            const Ckpt& c = s.sp.ckpts[j];
            if (p == c.hid) return "ck" + std::to_string(j) + ".hid";
            if (p == c.logits) return "ck" + std::to_string(j) + ".logits";
            for (std::size_t l = 0; l < c.conv.size(); ++l) {
                if (c.conv[l] != 0 && p == c.conv[l]) return "ck" + std::to_string(j) + ".conv" + std::to_string(l);
                if (c.ssm[l] != 0 && p == c.ssm[l]) return "ck" + std::to_string(j) + ".ssm" + std::to_string(l);
            }
        }
        return "?";
    }
    std::string spanText(const S& s) const {
        std::string t;
        for (const tier::Span& sp : tb->spans())
            t += where(sp.dev, s) + " @" + std::to_string(sp.off) + " n" + std::to_string(sp.len) + " t" + std::to_string(sp.ck) + "\n";
        return t;
    }
};

std::uint64_t fnvText(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

std::vector<std::uint32_t> tbTokens(std::size_t n, std::uint32_t salt) {
    std::vector<std::uint32_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint32_t>(1000 + (i * 7 + salt) % 5000);
    return v;
}

void testTierBridgeSpill() {
    // spill span sequence, three KV formats (pool arrays: f16 = K, V; q8h / q4 = K, V, K scales, V scales; the
    // extra row sizes are the S0a pin's). Snapshot hashes recorded on arch024-s6b (after the move; the move itself is
    // pinned by whirl-pins engine --tier, recorded on 906e367 before it).
    struct Fmt {
        const char* name;
        std::vector<std::uint32_t> extra;
        std::uint64_t fresh_hash, inplace_hash;
    };
    const std::vector<Fmt> fmts = {
        {"f16", {}, 0x83168f9bf3c62e8aull, 0x68a026a3b2084d92ull},
        {"q8h", {4, 6}, 0x7f632464c775016dull, 0x05b94f8ef68bce42ull},
        {"q4", {2, 10}, 0x3572179c3aa3f550ull, 0x9ebc20c1243b0759ull},
    };
    for (const Fmt& f : fmts) {
        TbRig r(f.extra);
        const std::size_t arrs = r.kv.size();
        CHECK(arrs > 0);
        CHECK_EQ(arrs % (f.extra.empty() ? 2 : 4), static_cast<std::size_t>(0));
        // P1 = 3 pages - 20 tokens, 3 checkpoints at KP - 50 / P1 / 2 KP with seq 3 / 1 / 2 (the spill writes older ones
        // first); pages 5, 6, 7
        constexpr std::uint32_t KP = qwen35::kv_page;
        const std::uint32_t P1 = 3 * KP - 20, P2 = 5 * KP - 10;
        const auto toks = tbTokens(P1, 1);
        auto s = r.slot(toks, {KP - 50, P1, 2 * KP}, {3, 1, 2}, 5);
        const std::uint64_t spills0 = r.tier->stats.spills;
        // not idle: nothing
        r.tb->spillSlot(0, false, s->sp, s->st);
        CHECK_EQ(r.tier->stats.spills, spills0);
        CHECK_EQ(s->st.tier_id, static_cast<std::uint64_t>(0));
        // idle: a new entry
        g_log.clear();
        r.tb->spillSlot(0, true, s->sp, s->st);
        CHECK_EQ(r.tier->stats.spills, spills0 + 1);
        CHECK(s->st.tier_id != 0);
        CHECK(s->st.spill_busy);
        CHECK_EQ(s->st.spill_upto, P1);
        CHECK_EQ(s->st.tier_pages, P1 / KP);
        CHECK_EQ(g_log.count("kv tier: spill " + std::to_string(P1) + " tok to RAM (new entry, pages 0..3"), static_cast<std::size_t>(1));
        const std::string t1 = r.spanText(*s);
        // structure: checkpoints in seq order (ck1, ck2, ck0), each 2 * n_gdn + 2 pieces, contiguous from j * stride;
        // then 3 pages, each one piece per pool array in kvArrays() order, contiguous from kv_off + page * page_bytes
        const tier::Layout lay = r.tier->lay;
        tier::Entry* x = r.tier->find(s->st.tier_id);
        CHECK(x != nullptr);
        const auto& sp = r.tb->spans();
        const std::size_t per_ck = 2 * r.n_gdn + 2;
        CHECK_EQ(sp.size(), 3 * per_ck + 3 * arrs);
        bool ck_ok = sp.size() == 3 * per_ck + 3 * arrs;
        const std::size_t ck_order[3] = {1, 2, 0};
        for (std::size_t k = 0; ck_ok && k < 3; ++k) {
            std::uint64_t off = ck_order[k] * lay.ckStride();
            for (std::size_t i = 0; i < per_ck; ++i) {
                const tier::Span& a = sp[k * per_ck + i];
                const std::string w = r.where(a.dev, *s);
                ck_ok = ck_ok && a.off == off && w.rfind("ck" + std::to_string(ck_order[k]) + ".", 0) == 0;
                off += a.len;
            }
            ck_ok = ck_ok && off - ck_order[k] * lay.ckStride() == lay.ck_bytes;
        }
        CHECK(ck_ok);
        bool pg_ok = x != nullptr;
        for (std::size_t pg = 0; pg_ok && pg < 3; ++pg) {
            std::uint64_t off = x->kvOff(lay) + pg * lay.page_bytes;
            for (std::size_t a = 0; a < arrs; ++a) {
                const tier::Span& e = sp[3 * per_ck + pg * arrs + a];
                pg_ok = pg_ok && e.off == off && r.where(e.dev, *s) == "kv" + std::to_string(a) + ":p" + std::to_string(5 + pg) &&
                        e.ck == 0xff;
                off += e.len;
            }
            pg_ok = pg_ok && off - (x->kvOff(lay) + pg * lay.page_bytes) == lay.page_bytes;
        }
        CHECK(pg_ok);
        // the arena holds the sources (NullBackend copies at once)
        r.nb.eventSync(s->st.spill_ev.get());
        if (x) CHECK_EQ(r.tier->verifySpans(x, sp).bad, static_cast<std::uint64_t>(0));
        // in place: the slot went on to P2 (5 pages - 10), one new checkpoint at P2 replaced the oldest (ck1, seq 1 -> 4);
        // only it and pages 2.. are written (vp = min(tier_pages 2, n_tok / KP 2))
        const auto toks2 = tbTokens(P2, 1);
        s->sp.cache_tokens = toks2;
        s->sp.pages.push_back(10);
        s->sp.pages.push_back(11);
        s->sp.ckpts[1].pos = P2;
        s->sp.ckpts[1].seq = 4;
        const std::uint64_t id1 = s->st.tier_id;
        g_log.clear();
        r.tb->spillSlot(0, true, s->sp, s->st);
        CHECK_EQ(s->st.tier_id, id1);
        CHECK_EQ(g_log.count("kv tier: spill " + std::to_string(P2) + " tok to RAM (in place, pages 2..5"), static_cast<std::size_t>(1));
        CHECK_EQ(r.tb->spans().size(), per_ck + 3 * arrs);
        const std::string t2 = r.spanText(*s);
        r.nb.eventSync(s->st.spill_ev.get());
        if (x) CHECK_EQ(r.tier->verifySpans(x, r.tb->spans()).bad, static_cast<std::uint64_t>(0));
        // below the tier's minimum: nothing
        auto small = r.slot(tbTokens(40, 2), {40}, {1}, 100);
        const std::uint64_t spills1 = r.tier->stats.spills;
        r.tb->spillSlot(1, true, small->sp, small->st);
        CHECK_EQ(r.tier->stats.spills, spills1);
        const std::uint64_t h1 = fnvText(t1), h2 = fnvText(t2);
        if (g_verbose || f.fresh_hash == 0)
            std::printf("  tier_bridge %s: fresh spans %zu fnv %016llx, in place fnv %016llx\n", f.name, 3 * per_ck + 3 * arrs,
                        static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2));
        if (g_verbose) std::printf("%s", t1.c_str());
        if (f.fresh_hash != 0) {
            CHECK_EQ(h1, f.fresh_hash);
            CHECK_EQ(h2, f.inplace_hash);
        }
        s.reset();
        small.reset();
    }
    // a shared prefix checkpoint: its checkpoint (one piece set at 0) then its pages; once
    {
        TbRig r;
        Spe e;
        r.cs->init(e.ck, false);
        e.valid = true;
        e.n = 128;
        e.kind = "system";
        e.tokens = tbTokens(128, 3);
        e.pages = {40, 41};
        r.tb->spillSpe(e);
        CHECK(e.tier_id != 0);
        CHECK(e.spill_busy);
        CHECK(static_cast<bool>(e.ready_ev));
        CHECK_EQ(r.tb->spans().size(), (2 * r.n_gdn + 2) + 2 * r.kv.size());
        CHECK_EQ(r.tb->spans().front().off, static_cast<std::uint64_t>(0));
        const std::uint64_t spills = r.tier->stats.spills;
        Spe e2;
        e2.valid = true;
        e2.n = 128;
        e2.tokens = e.tokens;
        r.tb->spillSpe(e2);  // already in the tier: no copy, the same entry
        CHECK_EQ(r.tier->stats.spills, spills);
        CHECK_EQ(e2.tier_id, e.tier_id);
        r.nb.eventSync(e.spill_ev.get());
    }
    // arch025-x1m2 (mutant b1-spillshared-min-le): a shared prefix of exactly the tier's min_tokens is spilled, one
    // token fewer is not
    for (const std::uint32_t n : {128u, 127u}) {
        TbRig r({}, {}, 128);
        Spe e;
        r.cs->init(e.ck, false);
        e.valid = true;
        e.n = n;
        e.kind = "system";
        e.tokens = tbTokens(n, 3);
        e.pages = {40};
        r.tb->spillSpe(e);
        CHECK((e.tier_id != 0) == (n == 128u));
        CHECK_EQ(r.tier->stats.spills, static_cast<std::uint64_t>(n == 128u ? 1 : 0));
        if (e.spill_ev) r.nb.eventSync(e.spill_ev.get());
    }
}

// bug-tbrig-order: the rig's PrefixStore owns a spilled shared prefix entry (as the Engine's spes_ do), so ~Spe queries
// its spill fence, recorded on the tier stream, during the rig's teardown. The product's order (bug-server-exit-av:
// stop the tier IO, destroy the engine-side owners, then the tier) leaves NullBackend::deadStreamEventUses() at 0;
// ~TbRig checks it. Failed with the old tier-first ~TbRig.
void testTierBridgeTeardownOrder() {
    std::uint64_t dead = ~0ull;
    {
        TbRig r;
        r.dead_out = &dead;
        Spe e;
        r.cs->init(e.ck, false);
        e.valid = true;
        e.n = 128;
        e.kind = "system";
        e.tokens = tbTokens(128, 5);
        e.pages = {40, 41};
        r.tb->spillSpe(e);
        CHECK(e.tier_id != 0);
        CHECK(static_cast<bool>(e.spill_ev));  // the fence under test
        r.ps->spes().push_back(std::move(e));
        CHECK_EQ(r.ps->spes().size(), static_cast<std::size_t>(1));
        CHECK_EQ(r.nb.deadStreamEventUses(), 0u);  // nothing destroyed a stream yet
    }
    std::printf("  tb_teardown_order: event uses on a destroyed stream at rig teardown %llu\n", static_cast<unsigned long long>(dead));
    CHECK_EQ(dead, 0u);
}

// a chat prompt: system, first user message, then the tail (assistant turns) as filler tokens
std::vector<std::uint32_t> tbChat(const std::string& user, std::size_t total, std::uint32_t salt) {
    const std::string head = "<|im_start|>system\nYou are a careful coding assistant.<|im_end|>\n<|im_start|>user\n" + user +
                             "<|im_end|>\n<|im_start|>assistant\n";
    const auto ids = tok().encode(head, true);
    std::vector<std::uint32_t> v(ids.begin(), ids.end());
    const auto fill = tbTokens(total > v.size() ? total - v.size() : 0, salt);
    v.insert(v.end(), fill.begin(), fill.end());
    return v;
}

void testTierBridgeSupersede() {
    // CACHE-1 through TierBridge: the old session (slot 0, 6400 tokens) and a compacted one (slot 1, same system prompt
    // and first user message, 1200 tokens). Its first spill (a new entry) marks the old entry; its second (in place)
    // cuts it to the shared prefix -- unless the old entry was used again in between.
    for (int variant = 0; variant < 4; ++variant) {
        // 0: mark -> apply cuts; 1: the old entry updated between mark and apply (not cut); 2: only the system prompt
        // shared (demoted, not cut); 3: supersede off (no mark)
        TierBridge::Config tc;
        tc.supersede = variant != 3;
        TbRig r({}, tc);
        const auto old_t = tbChat("Refactor the tier code.", 6400, 11);
        // a checkpoint inside the shared prefix (a cut keeps the entry) and two after it (their RAM blocks are what a cut
        // frees: the mock's KV pages are too small to fill a tier block)
        auto a = r.slot(old_t, {16, 3000, 6400}, {1, 2, 3}, 0);
        r.tb->spillSlot(0, true, a->sp, a->st);
        tier::Entry* eo = r.tier->find(a->st.tier_id);
        CHECK(eo != nullptr);
        if (!eo) continue;
        const std::uint32_t old_n = eo->n_tok;
        CHECK_EQ(old_n, 6400u);
        const std::string user = variant == 2 ? "Write the release notes." : "Refactor the tier code.";
        auto new_t = tbChat(user, 1200, 99);
        auto b = r.slot(new_t, {1200}, {1}, 200);
        r.nb.eventSync(a->st.spill_ev.get());
        g_log.clear();
        r.tb->spillSlot(1, true, b->sp, b->st);  // first spill: mark (before apply: the old entry is untouched)
        CHECK_EQ(r.tb->supersedePending(), static_cast<std::size_t>(variant == 3 ? 0 : 1));
        CHECK_EQ(g_log.count("looks superseded by this conversation"), static_cast<std::size_t>(variant == 3 ? 0 : 1));
        CHECK_EQ(eo->n_tok, old_n);
        CHECK_EQ(r.tier->stats.superseded, static_cast<std::uint64_t>(0));
        if (variant == 1) {
            // the old session goes on (in place): its stamp changes, the mark no longer applies
            auto more = tbChat("Refactor the tier code.", 6400 + qwen35::kv_page, 11);
            a->sp.cache_tokens = more;
            a->sp.pages.push_back(150);
            a->sp.ckpts[2].pos = 6400 + qwen35::kv_page;
            a->sp.ckpts[2].seq = 4;
            r.tb->spillSlot(0, true, a->sp, a->st);
            CHECK_EQ(a->st.tier_id, eo->id);
            CHECK_EQ(eo->n_tok, 6400u + qwen35::kv_page);
            r.nb.eventSync(a->st.spill_ev.get());
        }
        const std::uint32_t before_apply = eo->n_tok;
        // second spill of the new conversation (it went on, in place): apply
        auto nt2 = new_t;
        const auto tail = tbTokens(100, 5);
        nt2.insert(nt2.end(), tail.begin(), tail.end());
        b->sp.cache_tokens = nt2;
        b->sp.pages.push_back(230);
        b->sp.pages.push_back(231);
        b->sp.ckpts[0].pos = 1300;
        b->sp.ckpts[0].seq = 2;
        r.nb.eventSync(b->st.spill_ev.get());
        g_log.clear();
        r.tb->spillSlot(1, true, b->sp, b->st);
        CHECK_EQ(g_log.count("kv tier: spill 1300 tok to RAM (in place"), static_cast<std::size_t>(1));
        CHECK_EQ(r.tb->supersedePending(), static_cast<std::size_t>(0));
        tier::Entry* e2 = r.tier->find(eo->id);
        if (variant == 0) {
            // cut to the checkpoint inside the shared prefix (the "cut to" line needs freed RAM blocks; the mock's
            // entries fit in the same blocks before and after, so the counter is the check here)
            CHECK_EQ(r.tier->stats.superseded, static_cast<std::uint64_t>(1));
            CHECK(e2 != nullptr && e2->n_tok < old_n);
            CHECK(e2 != nullptr && e2->n_tok <= cache::lcpLen(old_t, new_t));
            CHECK(e2 != nullptr && e2->n_tok == 16u);
        } else if (variant == 2) {
            CHECK_EQ(g_log.count("kept, evicted first under RAM / SSD pressure"), static_cast<std::size_t>(1));
            CHECK(e2 != nullptr && e2->n_tok == old_n);
            CHECK_EQ(r.tier->stats.demoted, static_cast<std::uint64_t>(1));
        } else {
            CHECK_EQ(g_log.count("superseded (compact / compress)"), static_cast<std::size_t>(0));
            CHECK(e2 != nullptr && e2->n_tok == before_apply);
        }
        r.nb.eventSync(b->st.spill_ev.get());
        a.reset();
        b.reset();
    }
}

void testTierBridgeFlush() {
    // the shutdown flush is bounded: a tick that stays busy returns "pending" once the bound passed (not after the
    // tick gives up at ~2000 calls); during it the SSD delay is 0 and the tier is flushing, after it both are back
    for (const bool shutdown_mode : {false, true}) {
        TierBridge::Config tc;
        tc.flush_ms = 150;
        tc.flush_long_ms = 450;
        TbRig r({}, tc);
        r.tier->cfg.ssd_delay_ms = 1234;
        r.tier->cfg.ssd_shutdown_only = shutdown_mode;
        int calls = 0;
        bool seen_flush = true;
        const double t0 = nowSeconds();
        const bool pending = r.tb->flushOnStop([&] {
            ++calls;
            seen_flush = seen_flush && r.tier->flushing && r.tier->cfg.ssd_delay_ms == 0;
            return calls < 2000;
        });
        const double ms = (nowSeconds() - t0) * 1000.0;
        const double bound = shutdown_mode ? 450.0 : 150.0;
        CHECK(pending);
        CHECK(seen_flush);
        CHECK(ms >= bound);
        CHECK(ms < bound + 2000.0);
        CHECK(calls < 2000);
        CHECK_EQ(r.tier->cfg.ssd_delay_ms, static_cast<std::uint64_t>(1234));
        CHECK(!r.tier->flushing);
    }
    {
        // nothing pending: one tick, returns at once
        TbRig r;
        int calls = 0;
        const bool pending = r.tb->flushOnStop([&] {
            ++calls;
            return false;
        });
        CHECK(!pending);
        CHECK_EQ(calls, 1);
    }
    {
        // no tier: no tick
        TbRig r;
        r.tb->attach(nullptr);
        int calls = 0;
        CHECK(!r.tb->flushOnStop([&] { return ++calls > 0; }));
        CHECK_EQ(calls, 0);
        r.tb->attach(r.tier.get());
    }
}

// ---------------------------------------------------------------------------
// fix-k2 (review s15 K2, mt-p3 probe): dropContained's transitive drop. RAM entries of one history, each a prefix of
// x (the new entry), restore points of kind 1 (prompt-end; balance config, no COLD-RESUME filter). Bug: in one
// dropContained(x) pass o vouched for e (o holds a point in [deep_e, e.n_tok]) and was then dropped itself (x covers
// deep_o), so e's restore range was lost -- depending on the t->entries order. Invariant checked here for EVERY
// permutation of the creation order (t->entries order): x stays; every original entry's deepest restore point range
// [deep, n_tok] still holds a point in some remaining entry (no restore depth lost); the kept set is the expected
// minimal one (by role, the same in every order: order-independent, no extra RAM).
namespace {
struct K2Spec {
    char role;
    std::uint32_t n;
    std::vector<std::uint32_t> pts;
};

// runs dropContained on one creation order; returns the roles still present (sorted) and checks the invariant
std::string k2Run(const std::vector<K2Spec>& specs, const std::vector<std::size_t>& order, std::uint32_t x_n,
                  const std::vector<std::uint32_t>& x_pts, std::string& lost) {
    TbRig r;
    const std::vector<std::uint32_t> xt = tbTokens(x_n, 11);
    auto mk = [&](std::uint32_t n, const std::vector<std::uint32_t>& pts) {
        tier::Entry* en = r.tier->newEntry(static_cast<std::uint32_t>(pts.size()));
        en->tokens.assign(xt.begin(), xt.begin() + n);
        en->n_tok = n;
        en->pages = static_cast<std::uint32_t>((n + qwen35::kv_page - 1) / qwen35::kv_page);
        for (std::size_t j = 0; j < pts.size(); ++j) {
            en->ck[j].pos = pts[j];
            en->ck[j].valid = 1;
            en->ck[j].kind = 1;
            en->ck[j].seq = static_cast<std::uint32_t>(j + 1);
        }
        return en;
    };
    std::vector<std::pair<char, std::uint64_t>> ids;
    tier::Entry* x = nullptr;
    for (std::size_t i : order) {
        if (i == specs.size()) {
            x = mk(x_n, x_pts);
            ids.push_back({'x', x->id});
        } else {
            ids.push_back({specs[i].role, mk(specs[i].n, specs[i].pts)->id});
        }
    }
    CHECK(r.tier->entries.size() == specs.size() + 1);
    r.tb->dropContained(0, x);
    std::string kept;
    for (const auto& [role, id] : ids)
        if (r.tier->find(id)) kept.push_back(role);
    std::sort(kept.begin(), kept.end());
    lost.clear();
    for (const K2Spec& s : specs) {
        const std::uint32_t deep = *std::max_element(s.pts.begin(), s.pts.end());
        bool held = false;
        for (const tier::Entry* en : r.tier->entries)
            for (std::uint32_t j = 0; j < tier::max_ck && !held; ++j) {
                const tier::CkMeta& c = en->ck[j];
                held = c.valid != 0 && c.pos >= deep && c.pos <= s.n && c.pos <= en->n_tok;  // all entries share xt's prefix
            }
        if (!held) lost += std::string(1, s.role) + "[" + std::to_string(deep) + "," + std::to_string(s.n) + "] ";
    }
    return kept;
}

void k2AllOrders(const char* name, const std::vector<K2Spec>& specs, std::uint32_t x_n, const std::vector<std::uint32_t>& x_pts,
                 const std::string& want_kept) {
    std::vector<std::size_t> order(specs.size() + 1);
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::size_t n_orders = 0, n_bad = 0;
    do {
        std::string lost;
        const std::string kept = k2Run(specs, order, x_n, x_pts, lost);
        ++n_orders;
        const bool ok = kept == want_kept && lost.empty();
        if (!ok) {
            ++n_bad;
            std::string os;
            for (std::size_t i : order) os.push_back(i == specs.size() ? 'x' : specs[i].role);
            std::fprintf(stderr, "  (tier_drop_k2 %s order %s: kept %s (want %s), restore range lost: %s)\n", name, os.c_str(),
                         kept.c_str(), want_kept.c_str(), lost.empty() ? "none" : lost.c_str());
        }
        CHECK_EQ(kept, want_kept);
        CHECK(lost.empty());
    } while (std::next_permutation(order.begin(), order.end()));
    std::fprintf(stderr, "  (tier_drop_k2 %s: %zu orders, %zu wrong)\n", name, n_orders, n_bad);
}
}  // namespace

void testTierDropK2() {
    // A (the review's case): e (1000, @900) ⊂ o (2000, @950 @2000) ⊂ x (3000, @2000 @3000). x covers o; only e (or o)
    // holds a point in [900,1000]; keeping e (1000 tok) instead of o (2000) is the smaller set.
    k2AllOrders("A", {{'e', 1000, {900}}, {'o', 2000, {950, 2000}}}, 3000, {2000, 3000}, "ex");
    // B (chain of two vouchers): e (1000, @900), o (2000, @950 @1500), q (2500, @1800 @2500), x (3000, @3000).
    // q is not covered (kept, demoted); q covers o (@1800 in [1500,2000]) -> o goes; then nothing remaining holds
    // a point in [900,1000] but e itself -> e stays.
    k2AllOrders("B", {{'e', 1000, {900}}, {'o', 2000, {950, 1500}}, {'q', 2500, {1800, 2500}}}, 3000, {3000}, "eqx");
    // C (shorter voucher, no extra RAM): e (1000, @900), s (950, @950), x (3000, @3000). s is kept (nothing holds 950);
    // s covers e (@950 in [900,1000]) -> e goes.
    k2AllOrders("C", {{'e', 1000, {900}}, {'s', 950, {950}}}, 3000, {3000}, "sx");
    // D (all covered by x directly): e (1000, @900), o (2000, @1500), x (3000, @1000 @2000 @3000) -> both go.
    k2AllOrders("D", {{'e', 1000, {900}}, {'o', 2000, {1500}}}, 3000, {1000, 2000, 3000}, "x");
    // E (arch025-x1m2, mutant b2-contained-order: the pass must run longest first): e (1000, @900) ⊂ o (2000, @950 @1800)
    // ⊂ p (2500, @1900 @2500) ⊂ x (3000, @2500 @3000). x covers p (@2500); only p holds a point in [1800,2000] for o, so
    // once p goes o stays (demoted); o then covers e (@950 in [900,1000]) -> e goes. Shortest first, e would be judged
    // while o was still marked for removal and kept as well (one extra entry in RAM).
    k2AllOrders("E", {{'e', 1000, {900}}, {'o', 2000, {950, 1800}}, {'p', 2500, {1900, 2500}}}, 3000, {2500, 3000}, "ox");
}

// ---------------------------------------------------------------------------
// arch024-S7: TierBridge restore half driven directly (TbRig: MockModel + NullBackend + a RAM-only tier::Tier).
// The engine-level versions (restore_conc, restore_throws, tier_inplace) stay; these call TierBridge itself:
// restoreMatch / startRestore / pumpRestore / restoreDone / restoreFailed / finishTail / cutTail / queuedReuse.

namespace {

// fill a slot's KV pages with a pattern (per array, page and byte), so a restore that reads the wrong place shows
void tbFillPages(TbRig& r, const std::vector<std::int32_t>& pages, std::uint8_t salt) {
    for (std::size_t a = 0; a < r.kv.size(); ++a) {
        const std::uint64_t len = static_cast<std::uint64_t>(qwen35::kv_page) * r.kv[a].row;
        for (std::size_t i = 0; i < pages.size(); ++i) {
            auto* p = reinterpret_cast<std::uint8_t*>(r.kv[a].base + static_cast<std::uint64_t>(pages[i]) * len);
            for (std::uint64_t b = 0; b < len; ++b) p[b] = static_cast<std::uint8_t>(salt + a * 31 + i * 7 + b);
        }
    }
}

// pages src[i] and dst[i] hold the same bytes in every pool array (the first n of them)
bool tbSamePages(TbRig& r, const std::vector<std::int32_t>& src, const std::vector<std::int32_t>& dst, std::size_t n) {
    for (std::size_t a = 0; a < r.kv.size(); ++a) {
        const std::uint64_t len = static_cast<std::uint64_t>(qwen35::kv_page) * r.kv[a].row;
        for (std::size_t i = 0; i < n; ++i) {
            const auto* p = reinterpret_cast<const void*>(r.kv[a].base + static_cast<std::uint64_t>(src[i]) * len);
            const auto* q = reinterpret_cast<const void*>(r.kv[a].base + static_cast<std::uint64_t>(dst[i]) * len);
            if (std::memcmp(p, q, len) != 0) return false;
        }
    }
    return true;
}

bool tbSameCk(TbRig& r, const Ckpt& a, const Ckpt& b) {
    const std::size_t n = static_cast<std::size_t>(r.cs->bytes(true));
    return std::memcmp(reinterpret_cast<const void*>(a.dev.get()), reinterpret_cast<const void*>(b.dev.get()), n) == 0;
}

// the steps the engine passes, recorded in call order
struct TbSteps {
    std::vector<std::string> calls;
    TierBridge::RestoreSteps steps(SlotPrefix& sp) {
        TierBridge::RestoreSteps s;
        s.drop_cache = [this, &sp] {
            calls.push_back("drop");
            for (Ckpt& c : sp.ckpts) c.valid = false;
            sp.cache_tokens.clear();
        };
        s.drafter_reset = [this](std::uint32_t n) { calls.push_back("dfl" + std::to_string(n)); };
        s.share = [this](Ckpt&, std::uint64_t) { calls.push_back("share"); };
        return s;
    }
};

}  // namespace

void testTierBridgeRestore() {
    constexpr std::uint32_t KP = qwen35::kv_page;
    // a session of N tokens (19 pages - 16), checkpoints at 600 / 1100 / N (seq 1 / 2 / 3), spilled from pages 5..
    const std::uint32_t N = 19 * KP - 16;
    for (const std::vector<std::uint32_t>& extra : {std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{4, 6}}) {
        TierBridge::Config tc;
        tc.verify = true;
        TbRig r(extra, tc);
        const auto toks = tbTokens(N, 5);
        auto src = r.slot(toks, {600, 1100, N}, {1, 2, 3}, 5);
        tbFillPages(r, src->sp.pages, 0x21);
        r.tb->spillSlot(0, true, src->sp, src->st);
        r.nb.eventSync(src->st.spill_ev.get());
        const std::uint64_t eid = src->st.tier_id;
        CHECK(eid != 0);
        tier::Entry* x = r.tier->find(eid);
        CHECK(x != nullptr);
        if (!x) return;
        // the next turn: the session plus 300 tokens
        std::vector<std::uint32_t> next = toks;
        const auto more = tbTokens(300, 9);
        next.insert(next.end(), more.begin(), more.end());

        // (1) restoreMatch: an empty slot gets the entry (reuse N: the last checkpoint); a slot already holding the
        // session does not (no gain); a short prompt (gain under min_gain) does not
        auto dst = r.slot({}, {0, 0, 0}, {0, 0, 0}, 0);
        dst->sp.pages.clear();
        dst->sp.ckpt_seq = 0;
        const auto mt = r.tb->restoreMatch(dst->sp, next);
        CHECK(mt.has_value());
        if (!mt) return;
        CHECK_EQ(mt->e, x);
        CHECK_EQ(mt->reuse, N);
        CHECK(!r.tb->restoreMatch(src->sp, next).has_value());
        CHECK(!r.tb->restoreMatch(dst->sp, tbTokens(400, 5)).has_value());

        // (2) startRestore into pages 100.. (the scheduler gave them), main part = matched checkpoint + pages
        for (std::uint32_t p = 0; p < x->pages; ++p) dst->sp.pages.push_back(100 + static_cast<std::int32_t>(p));
        g_log.clear();
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(r.tb->startRestore(7, 1, next, dst->sp, dst->st, *mt, t0));
        CHECK(dst->st.restore != nullptr);
        CHECK(!dst->st.rs_shared);
        CHECK_EQ(x->owner, 1u);
        CHECK_EQ(g_log.count("req 7 | slot 1 | kv tier: restoring " + std::to_string(N) + " tok from RAM (checkpoint 'prompt-end' @" +
                             std::to_string(N)),
                 static_cast<std::size_t>(1));
        // matched checkpoint (entry k of pos N) -> slot checkpoint 0, the others follow by position as the tail
        std::size_t k_main = mt->ck, n_tail = 0;
        for (std::size_t k = 0; k < x->nck; ++k) n_tail += dst->st.rs_tail[k] ? 1 : 0;
        CHECK_EQ(n_tail, static_cast<std::size_t>(2));
        CHECK(!dst->st.rs_tail[k_main]);
        CHECK(dst->st.rs_map[k_main] >= 0);
        // span order: checkpoint pieces, then one piece per pool array per page, then the tail checkpoints
        const std::size_t per_ck = 2 * r.n_gdn + 2;
        CHECK_EQ(r.tb->spans().size(), 3 * per_ck + x->pages * r.kv.size());
        // queuedReuse: a queued request on the same session sees the restore's prefix; a slot not restoring: 0
        CHECK_EQ(r.tb->queuedReuse(dst->st, next), N);
        CHECK_EQ(r.tb->queuedReuse(src->st, next), 0u);
        CHECK_EQ(r.tb->queuedReuse(dst->st, tbTokens(N, 77)), 0u);

        // (3) pump until restored, then restoreDone: tokens, checkpoints (main valid, tail not yet), tier entry
        TierBridge::Pump p = TierBridge::Pump::pending;
        for (int i = 0; i < 1000 && p == TierBridge::Pump::pending; ++i) p = r.tb->pumpRestore(dst->st);
        CHECK(p == TierBridge::Pump::restored);
        TbSteps ts;
        g_log.clear();
        r.tb->restoreDone(7, 1, dst->sp, dst->st, ts.steps(dst->sp));
        CHECK_EQ(ts.calls.size(), static_cast<std::size_t>(1));
        if (!ts.calls.empty()) CHECK_EQ(ts.calls[0], "dfl" + std::to_string(N));
        CHECK(dst->sp.cache_tokens == toks);
        CHECK_EQ(dst->st.tier_id, eid);
        CHECK_EQ(dst->st.tier_pages, N / KP);
        CHECK_EQ(dst->sp.ckpt_seq, static_cast<std::uint64_t>(3));
        const Ckpt& m0 = dst->sp.ckpts[static_cast<std::size_t>(dst->st.rs_map[k_main])];
        CHECK(m0.valid);
        CHECK_EQ(m0.pos, N);
        CHECK(tbSameCk(r, m0, src->sp.ckpts[2]));
        CHECK(tbSamePages(r, src->sp.pages, dst->sp.pages, x->pages));
        CHECK_EQ(g_log.count("kv tier verify: restore of " + std::to_string(N) + " tok byte-identical"), static_cast<std::size_t>(1));
        CHECK_EQ(g_log.count("kv tier: restored " + std::to_string(N) + " tok from RAM"), static_cast<std::size_t>(1));
        CHECK_EQ(r.tier->stats.restores_ram, static_cast<std::uint64_t>(1));
        std::size_t valid = 0;
        for (const Ckpt& c : dst->sp.ckpts) valid += c.valid ? 1 : 0;
        CHECK_EQ(valid, static_cast<std::size_t>(1));

        // (4) finishTail: the tail checkpoints become valid (pos <= reuse) with their bytes, the restore ends
        dst->sp.reuse = N;
        g_log.clear();
        r.tb->finishTail(1, dst->sp, dst->st, true);
        CHECK(dst->st.restore == nullptr);
        CHECK_EQ(x->pin, 0u);
        valid = 0;
        for (const Ckpt& c : dst->sp.ckpts) valid += c.valid ? 1 : 0;
        CHECK_EQ(valid, static_cast<std::size_t>(3));
        for (std::size_t k = 0; k < x->nck; ++k) {
            const std::int32_t j = dst->st.rs_map[k];
            if (j < 0) continue;
            const Ckpt& c = dst->sp.ckpts[static_cast<std::size_t>(j)];
            // source checkpoint of the same position
            for (const Ckpt& s : src->sp.ckpts)
                if (s.pos == c.pos) CHECK(tbSameCk(r, c, s));
        }
        CHECK_EQ(g_log.count("kv tier verify: restore tail byte-identical (" ), static_cast<std::size_t>(1));
        CHECK(std::none_of(dst->st.rs_tail.begin(), dst->st.rs_tail.end(), [](bool b) { return b; }));

        // (5) in-place regeneration: the restored slot goes on 200 tokens, its next spill updates the same entry in place
        dst->sp.cache_tokens.insert(dst->sp.cache_tokens.end(), more.begin(), more.begin() + 200);
        dst->sp.pages.push_back(200);
        dst->sp.pages.push_back(201);
        dst->sp.ckpts[0].pos = N + 200;
        dst->sp.ckpts[0].seq = 4;
        g_log.clear();
        r.tb->spillSlot(1, true, dst->sp, dst->st);
        CHECK_EQ(dst->st.tier_id, eid);
        CHECK_EQ(g_log.count("kv tier: spill " + std::to_string(N + 200) + " tok to RAM (in place"), static_cast<std::size_t>(1));
        r.nb.eventSync(dst->st.spill_ev.get());
        CHECK_EQ(r.tier->verifySpans(x, r.tb->spans()).bad, static_cast<std::uint64_t>(0));

        g_log.clear();  // (the verify lines of the two restores below are counted)
        // (6) concurrent: two slots restore the same entry; the second starts while the first's tail is still open
        auto a = r.slot({}, {0, 0}, {0, 0}, 0);
        auto b = r.slot({}, {0, 0}, {0, 0}, 0);
        a->sp.pages.clear();
        b->sp.pages.clear();
        const auto mt2 = r.tb->restoreMatch(a->sp, next);
        CHECK(mt2.has_value());
        if (mt2) {
            for (std::uint32_t q = 0; q < mt2->e->pages; ++q) {
                a->sp.pages.push_back(300 + static_cast<std::int32_t>(q));
                b->sp.pages.push_back(360 + static_cast<std::int32_t>(q));
            }
            CHECK(r.tb->startRestore(8, 2, next, a->sp, a->st, *mt2, t0));
            const auto mt3 = r.tb->restoreMatch(b->sp, next);
            CHECK(mt3.has_value());
            if (mt3) CHECK(r.tb->startRestore(9, 3, next, b->sp, b->st, *mt3, t0));
            CHECK_EQ(r.tb->queuedReuse(a->st, next), mt2->reuse);
            TbSteps sa, sb;
            for (auto* s : {a.get(), b.get()}) {
                if (!s->st.restore) continue;
                TierBridge::Pump q = TierBridge::Pump::pending;
                for (int i = 0; i < 1000 && q == TierBridge::Pump::pending; ++i) q = r.tb->pumpRestore(s->st);
                CHECK(q == TierBridge::Pump::restored);
                r.tb->restoreDone(9, 3, s->sp, s->st, (s == a.get() ? sa : sb).steps(s->sp));
                s->sp.reuse = mt2->reuse;
                r.tb->cutTail(3, s->sp, s->st);  // saveCkpt: the tail is cut (what is in counts)
                r.tb->finishTail(3, s->sp, s->st, true);
                CHECK(s->st.restore == nullptr);
            }
            CHECK(tbSamePages(r, a->sp.pages, b->sp.pages, mt2->e->pages));
            CHECK(a->sp.cache_tokens == b->sp.cache_tokens);
            CHECK_EQ(x->pin, 0u);
            CHECK_EQ(r.tier->stats.restores_ram, static_cast<std::uint64_t>(3));
            // arch025-mutgap2 (mutants tier-verify-restore-skipped, tier-verify-tail-throws): EVERY restore is verified (the 2nd and 3rd
            // restore of the entry too), none reports a difference or an error
            CHECK_EQ(g_log.count("kv tier verify: restore of " + std::to_string(mt2->e->n_tok) + " tok byte-identical"), static_cast<std::size_t>(2));
            CHECK_EQ(g_log.count("kv tier verify: restore tail: "), static_cast<std::size_t>(0));  // tail: error / differ
            CHECK_EQ(g_log.count("tok: error (") + g_log.count("pieces differ from the entry"), static_cast<std::size_t>(0));
        }

        // (7) a restore copy throws (F1 path): the restore fails cleanly (fence, drop_cache, end), the entry is not
        // left pinned, and the same entry restores afterwards
        auto f = r.slot({}, {0, 0}, {0, 0}, 0);
        f->sp.pages.clear();
        f->sp.cache_tokens = tbTokens(100, 3);
        const auto mt4 = r.tb->restoreMatch(f->sp, next);
        CHECK(mt4.has_value());
        if (mt4) {
            for (std::uint32_t q = 0; q < mt4->e->pages; ++q) f->sp.pages.push_back(420 + static_cast<std::int32_t>(q));
            r.nb.failHostToDevCopy(2);
            bool threw = false, started = false;
            try {
                started = r.tb->startRestore(10, 4, next, f->sp, f->st, *mt4, t0);
            } catch (const std::exception&) {
                threw = true;  // Engine::tryRestore logs "restore failed to start" and prefills cold
            }
            TbSteps sf;
            if (started) {
                TierBridge::Pump q = TierBridge::Pump::pending;
                for (int i = 0; i < 1000 && q == TierBridge::Pump::pending; ++i) q = r.tb->pumpRestore(f->st);
                CHECK(q == TierBridge::Pump::failed);
                g_log.clear();
                r.tb->restoreFailed(10, 4, f->st, sf.steps(f->sp));
                CHECK_EQ(g_log.count("req 10 | slot 4 | kv tier: restore failed; prefilling from scratch"), static_cast<std::size_t>(1));
                CHECK_EQ(sf.calls.size(), static_cast<std::size_t>(1));
                if (!sf.calls.empty()) CHECK_EQ(sf.calls[0], std::string("drop"));
                CHECK(f->sp.cache_tokens.empty());
                CHECK(f->st.restore == nullptr);
                CHECK(std::none_of(f->st.rs_tail.begin(), f->st.rs_tail.end(), [](bool v) { return v; }));
            }
            CHECK(threw || started);
            CHECK(!r.nb.hostCopyFailArmed());
            r.nb.failHostToDevCopy(0);
            CHECK_EQ(x->pin, 0u);
            CHECK_EQ(r.tier->stats.restores_ram, static_cast<std::uint64_t>(3));
            // again, no failure: restores
            auto g = r.slot({}, {0, 0}, {0, 0}, 0);
            g->sp.pages.clear();
            const auto mt5 = r.tb->restoreMatch(g->sp, next);
            CHECK(mt5.has_value());
            if (mt5) {
                for (std::uint32_t q = 0; q < mt5->e->pages; ++q) g->sp.pages.push_back(450 + static_cast<std::int32_t>(q));
                CHECK(r.tb->startRestore(11, 5, next, g->sp, g->st, *mt5, t0));
                TierBridge::Pump q = TierBridge::Pump::pending;
                for (int i = 0; i < 1000 && q == TierBridge::Pump::pending; ++i) q = r.tb->pumpRestore(g->st);
                CHECK(q == TierBridge::Pump::restored);
                TbSteps sg;
                r.tb->restoreDone(11, 5, g->sp, g->st, sg.steps(g->sp));
                r.tb->finishTail(5, g->sp, g->st, true);
                CHECK(tbSamePages(r, a->sp.pages, g->sp.pages, mt5->e->pages));
                CHECK_EQ(x->pin, 0u);
            }
        }
        src.reset();
    }
}

}  // namespace

#include "e1_ahead_tests.inc"  // v0252-e1p1c (E1 one-cycle lookahead, WHIRL_E1=2); after the helpers it uses
#include "e1_snap_tests.inc"   // v0252-e1s8 (the lookahead in DeltaNet snapshot mode, gfx1151); after e1_ahead_tests.inc
#include "e1_fast_tests.inc"   // v0252-e1fast (the lookahead in fast mode: relaxacc decided on the device); after e1_snap_tests.inc
#include "e1_swift_tests.inc"  // v0252-swe1 (the lookahead for dense models: clamp instead of drain); after e1_fast_tests.inc

// arch024 S10 (M8): thread ownership. FakeLoop is a thread that owns an EngineThread the way runLoop does (enter at the
// start, leave at the end) and runs the calls given to it.
int g_owner_expected = 0;  // violations a test causes on purpose (main compares each test's count with it)

struct FakeLoop {
    EngineThread& o;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> job;
    bool quit = false;
    std::exception_ptr err;
    explicit FakeLoop(EngineThread& t) : o(t) {
        std::promise<void> up;
        auto f = up.get_future();
        th = std::thread([this, &up] {
            o.enter();
            up.set_value();
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv.wait(lk, [&] { return quit || job; });
                if (job) {
                    try {
                        job();
                    } catch (...) {
                        err = std::current_exception();
                    }
                    job = nullptr;
                    cv.notify_all();
                    continue;
                }
                break;
            }
            o.leave();
        });
        f.wait();
    }
    // fn on the owner thread; rethrows what it threw
    void run(std::function<void()> fn) {
        std::unique_lock<std::mutex> lk(mu);
        job = std::move(fn);
        err = nullptr;
        cv.notify_all();
        cv.wait(lk, [&] { return !job; });
        if (err) std::rethrow_exception(err);
    }
    void stop() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        th.join();
    }
    ~FakeLoop() { stop(); }
};

// fn from a thread that is not the owner: must throw std::logic_error (throwing mode) and count one violation
bool blocked(const std::function<void()>& fn) {
    const std::uint64_t v0 = EngineThread::violations();
    bool threw = false;
    try {
        fn();
    } catch (const std::logic_error& e) {
        threw = std::string_view(e.what()).starts_with("owner check: ");
    }
    g_owner_expected += 1;
    return threw && EngineThread::violations() == v0 + 1;
}

// fn without a violation (the owner thread, or no owner)
bool allowed(const std::function<void()>& fn) {
    const std::uint64_t v0 = EngineThread::violations();
    try {
        fn();
    } catch (const std::logic_error&) {
        return false;
    }
    return EngineThread::violations() == v0;
}

void testOwnerCheck() {
    CHECK(EngineThread::throwing());  // main: test programs run in throwing mode (PLAN M8 "test build")
    // ---- PagePool (M3): startup (no owner) allowed; a call from another thread while the owner runs is blocked
    //      before anything changes; the same calls on the owner thread pass
    {
        EngineThread own;  // before the rig: the modules keep a pointer to it until the rig is gone
        PpRig r(8);
        r.pool->setOwner(&own);
        CHECK(!own.running());
        CHECK(allowed([&] { r.pool->init(r.model->poolPages(), r.arrs); }));  // startup (initPool before runLoop)
        CHECK(allowed([&] { (void)r.pool->takeFree(); }));
        {
            FakeLoop L(own);
            CHECK(own.running());
            const std::size_t free0 = r.pool->freeCount();
            std::vector<std::int32_t> pages;
            struct NoEvict final : PagePool::Evictor {
                bool evictOne() override { return false; }
            } ev;
            const std::int32_t one[] = {0};
            CHECK(blocked([&] { (void)r.pool->takeFree(); }));
            CHECK(blocked([&] { (void)r.pool->take(ev); }));
            CHECK(blocked([&] { r.pool->ref(0); }));
            CHECK(blocked([&] { r.pool->unref(one); }));
            CHECK(blocked([&] { (void)r.pool->ensure(pages, 0, 100, ev); }));
            CHECK(blocked([&] { (void)r.pool->cow(pages, 0, 1, false, ev); }));
            CHECK(blocked([&] { r.pool->copy(1, 0); }));
            CHECK(blocked([&] { r.pool->quarantine(one); }));
            CHECK(blocked([&] { r.pool->reclaim(true); }));
            CHECK(blocked([&] { r.pool->setQuarantineStream(r.ts); }));
            CHECK(blocked([&] { r.pool->init(4, r.arrs); }));
            CHECK_EQ(r.pool->freeCount(), free0);  // nothing changed
            CHECK_EQ(r.pool->refCount(0), 1u);
            // the owner thread (runOnLoop / a Job): no violation
            CHECK(allowed([&] {
                L.run([&] {
                    auto p = r.pool->takeFree();
                    r.pool->ref(*p);
                    const std::int32_t pp[] = {*p, *p};
                    r.pool->unref(pp);
                    (void)r.pool->ensure(pages, 0, 100, ev);
                    r.pool->unref(pages);
                    r.pool->reclaim(false);
                });
            }));
            CHECK_EQ(r.pool->freeCount(), free0);
        }
        CHECK(!own.running());  // the loop returned: allowed again
        CHECK(allowed([&] { (void)r.pool->takeFree(); }));
    }
    // ---- CkptStore (M2), PrefixStore (M4), TierBridge (M5)
    {
        EngineThread own;
        TbRig r;
        r.cs->setOwner(&own);
        r.ps->setOwner(&own);
        r.tb->setOwner(&own);
        Ckpt c;
        CHECK(allowed([&] { r.cs->init(c, false); }));  // startup (allocState)
        const std::vector<std::uint32_t> toks(200, 7u);
        {
            FakeLoop L(own);
            SlotTier st;
            CHECK(blocked([&] { r.cs->release(c, {}); }));
            CHECK(blocked([&] { r.cs->save(c, std::nullopt, std::nullopt); }));
            CHECK(blocked([&] { r.cs->load(c); }));
            CHECK(blocked([&] { Ckpt d; r.cs->init(d, false); }));
            CHECK(blocked([&] { r.ps->waitSpeFences(); }));
            CHECK(blocked([&] { (void)r.ps->speMatch(toks); }));
            CHECK(blocked([&] { r.ps->setVision(PrefixStore::Vision{}); }));
            CHECK(blocked([&] { r.ps->attachTier(r.tier.get()); }));
            CHECK(blocked([&] { (void)r.tb->tick(); }));
            CHECK(blocked([&] { r.tb->waitSpill(st); }));
            CHECK(blocked([&] { r.tb->idleActivity(); }));
            CHECK(blocked([&] { r.tb->countSpillWait(); }));
            CHECK(blocked([&] { r.tb->attach(r.tier.get()); }));
            CHECK(blocked([&] { r.tb->pageSpans(0, 0); }));
            CHECK(c.dev);  // release was blocked before it freed anything
            CHECK(allowed([&] {
                L.run([&] {
                    (void)r.ps->speMatch(toks);
                    r.ps->waitSpeFences();
                    (void)r.tb->tick();
                    r.tb->waitSpill(st);
                    r.tb->idleActivity();
                    r.cs->release(c, {});
                });
            }));
            CHECK(!c.dev);
        }
    }
    // ---- release mode (the product): no exception, the call goes on, one "E owner check:" line per call site, every
    //      violation counted
    {
        EngineThread own;
        PpRig r(8);
        r.pool->setOwner(&own);
        FakeLoop L(own);
        EngineThread::setThrowing(false);
        EngineThread::resetLoggedForTests();
        g_log.clear();
        const std::uint64_t v0 = EngineThread::violations();
        std::optional<std::int32_t> a, b;
        bool threw = false;
        std::ostringstream id;
        id << std::this_thread::get_id();
        std::size_t lines_after_first = 0;  // arch025-x1m2 (mutant t1-log-not-first): the FIRST violation logs
        try {
            a = r.pool->takeFree();
            lines_after_first = g_log.count("E owner check: PagePool::takeFree called on thread " + id.str());
            b = r.pool->takeFree();
        } catch (...) {
            threw = true;
        }
        EngineThread::setThrowing(true);
        g_owner_expected += 2;
        CHECK(!threw);
        CHECK(a && b && *a != *b);  // both calls did their work, as before S10
        CHECK_EQ(EngineThread::violations(), v0 + 2);
        CHECK_EQ(lines_after_first, 1u);
        CHECK_EQ(g_log.count("E owner check: PagePool::takeFree called on thread " + id.str()), 1u);
        CHECK_EQ(g_log.count("owner check:"), 1u);
    }
    // ---- Engine: runLoop owns, runOnLoop runs on it (no throw), the governor glue (M7) is checked, startup allowed
    {
        ServerSetup su = baseSetup();
        TestServer srv(su);
        Engine& e = srv.engine();
        std::thread::id inside;
        bool ran = false;
        CHECK(allowed([&] {
            e.runOnLoop([&] {
                inside = std::this_thread::get_id();
                e.owner().check("test::runOnLoop");
                e.setVramProbe(nullptr, false);  // M7 entry point on the owner thread
                ran = true;
            });
        }));
        CHECK(ran);
        CHECK(e.owner().running());
        CHECK(inside == e.owner().owner());
        CHECK(inside != std::this_thread::get_id());
        CHECK(blocked([&] { e.setVramProbe(nullptr, false); }));
        CHECK(blocked([&] { e.setGovernor(whirl::memgov::Config{}, nullptr, 0); }));
        // the engine's modules are wired to its owner: an Engine entry point that goes straight to them is blocked there
        CHECK(e.modulesOwned());
        CHECK(blocked([&] { e.attachTier(nullptr); }));  // TierBridge::attach, before anything is detached
        // an HTTP request after the blocked calls still works (nothing was left half done)
        const auto res = test::httpRequest("127.0.0.1", srv.port(), "POST", "/v1/completions", completionBody(makePrompt(8, 40), 4), 30);
        CHECK_EQ(res.status, 200);
        srv.stopEngine();
        CHECK(!e.owner().running());
        CHECK(allowed([&] { e.setVramProbe(nullptr, false); }));  // no loop: allowed
    }
}

// ---------------------------------------------------------------------------
// arch024-S8: the HTTP front end against a fake EngineApi (M6). No Engine, no model: the fake answers each job
// through the real response writer (StreamState over a ResponseCtx), so the endpoints, /props, /health, the error
// paths and stream == non-stream are checked on http.cpp + stream.cpp alone.

class FakeApi final : public EngineApi {
public:
    FakeApi() : ids_(7), rcx_{"fake-model", tok(), ids_} {
        f_.model_name = "fake-model";
        f_.model_file = "C:\\models\\fake-file.gguf";
        f_.tmpl = chat::TemplateKind::a;
        f_.tok = &tok();
        f_.use_mtp = true;
        f_.numerics_json = "{\"mode\":\"fake\"}";
        f_.startup_json = "{\"slots\":3}";
        f_.kv_ssd_mode = "always";
        f_.arch = "qwen35";
        f_.n_vocab = static_cast<std::uint32_t>(tok().size());
        f_.n_embd = 64;
        f_.n_layer = 4;
    }
    std::uint64_t nextJobId() override { return next_id_.fetch_add(1); }
    void submitAndWait(Job& job) override {
        building_.fetch_sub(1);  // as Engine::submitAndWait: the queued job is no longer being built
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_.push_back({job.kind, job.tokens, job.params.stream, job.think, job.endpoint});
        }
        // the reply: one token per push, as the decode cycle does; a thinking chat starts inside <think>
        const std::string reply = job.think ? "Short reasoning here.</think>\n\nThe answer is 42, said the fake engine."
                                            : "The answer is 42, said the fake engine.";
        const auto ids = tok().encode(reply, true);
        Out out;
        out.chat = job.kind == JobKind::chat;
        out.think_open = job.kind == JobKind::chat && job.think;
        out.stops = job.params.stop;
        StreamState st;
        st.job = &job;
        st.cx = &rcx_;
        st.begin();
        std::uint32_t n = 0;
        bool stopped = false, cut = false;
        for (TokenId t : ids) {
            if (job.params.max_tokens && n >= *job.params.max_tokens) {
                cut = true;
                break;
            }
            const std::uint32_t u = static_cast<std::uint32_t>(t);
            ++n;
            if (st.push(out, std::span<const std::uint32_t>(&u, 1))) {
                stopped = true;
                break;
            }
        }
        const Final f = st.finish(out, cut && !stopped ? "length" : "stop");
        Timings tim;
        tim.prompt_n = static_cast<std::uint32_t>(job.tokens.size());
        tim.predicted_n = n;
        st.end(out, f, tim, static_cast<std::uint32_t>(job.tokens.size()));
    }
    void beginBuilding() override { building_.fetch_add(1); }
    void endBuilding() override { building_.fetch_sub(1); }
    Health health() override {
        Health h;
        h.active = 1;
        h.queued = 2;
        h.slots = 3;
        h.vram_ok = true;
        h.vram_local = 5ull << 20;
        h.vram_budget = 7ull << 20;
        return h;
    }
    Stats statsShared() const override {
        Stats s;
        s.ssd_written = 11;
        s.ssd_entries = 2;
        return s;
    }
    std::string governorJson() override { return "{\"fake_governor\":true}"; }
    std::uint32_t ctxPublished() const override { return ctx_.load(); }
    EngineFacts facts() const override {
        ++facts_calls_;
        return f_;
    }
    struct Seen {
        JobKind kind;
        std::vector<std::uint32_t> tokens;
        bool stream, think;
        std::string endpoint;
    };
    std::vector<Seen> jobs() {
        std::lock_guard<std::mutex> lk(mu_);
        return jobs_;
    }
    EngineFacts f_;
    std::atomic<std::uint32_t> ctx_{4096};
    std::atomic<int> building_{0};
    mutable std::atomic<int> facts_calls_{0};

private:
    IdGen ids_;
    ResponseCtx rcx_;
    std::atomic<std::uint64_t> next_id_{1};
    std::mutex mu_;
    std::vector<Seen> jobs_;
};

void testHttpFakeEngine() {
    FakeApi api;
    auto http = std::make_unique<HttpServer>(api);
    http->start("127.0.0.1", 0);
    const std::uint16_t port = http->port();
    auto get = [&](const char* p) { return test::httpRequest("127.0.0.1", port, "GET", p, {}); };
    auto post = [&](const char* p, const std::string& b) { return test::httpRequest("127.0.0.1", port, "POST", p, b); };
    // facts: taken once, when the HttpServer was built; later changes of the source are not seen
    CHECK_EQ(api.facts_calls_.load(), 1);
    api.f_.model_name = "changed-after-start";
    // /health: health() + the startup / governor JSON
    {
        const auto h = get("/health");
        CHECK_EQ(h.status, 200);
        const std::string want = "{\"status\":\"ok\",\"busy\":true,\"slots_busy\":1,\"slots\":3,\"queued\":2,\"vram\":{\"local_mib\":5,"
                                 "\"budget_mib\":7,\"shared_mib\":0,\"spill\":false},\"startup\":{\"slots\":3},\"governor\":{\"fake_governor\":true}}";
        CHECK(h.body == want);
        if (h.body != want) std::fprintf(stderr, "  health: %s\n", h.body.c_str());
        CHECK_EQ(get("/v1/health").status, 200);
        CHECK_EQ(post("/health", "").status, 405);
    }
    // /v1/models: facts (id, arch, n_vocab, n_embd, n_layer, mtp) + the published context
    {
        const auto m = get("/v1/models");
        CHECK_EQ(m.status, 200);
        CHECK(m.body.find("\"id\":\"fake-model\"") != std::string::npos);
        CHECK(m.body.find(std::format("\"meta\":{{\"arch\":\"qwen35\",\"n_ctx\":4096,\"n_vocab\":{},\"n_embd\":64,\"n_layer\":4,\"mtp\":true}}",
                                      tok().size())) != std::string::npos);
        CHECK_EQ(get("/models").status, 200);
    }
    // /props: facts + the live context (ctxPublished is a call, not a fact) + stats + governor
    {
        api.ctx_ = 2048;
        const auto p = get("/props");
        CHECK_EQ(p.status, 200);
        // (build_info carries the version: compared up to "whirl " and from the closing quote on)
        const std::string pre = "{\"default_generation_settings\":{\"id\":0,\"n_ctx\":2048,\"model\":\"fake-model\",\"speculative\":true,"
                                "\"is_processing\":true},\"total_slots\":3,\"model_path\":\"fake-file.gguf\",\"model_alias\":\"fake-model\","
                                "\"modalities\":{\"vision\":false,\"audio\":false},\"build_info\":\"whirl ";
        const std::string post_ = "\",\"numerics\":{\"mode\":\"fake\"},\"startup\":{\"slots\":3},\"governor\":{\"fake_governor\":true},"
                                  "\"kv_ssd\":{\"mode\":\"always\",\"bytes_written\":11,\"bytes_shared\":0,\"bytes_used\":0,\"entries\":2,\"superseded\":0}}";
        const bool ok = p.body.starts_with(pre) && p.body.ends_with(post_) && p.body.size() > pre.size() + post_.size() &&
                        p.body.find('"', pre.size()) == p.body.size() - post_.size();
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  props: %s\n", p.body.c_str());
        CHECK_EQ(get("/v1/props").status, 200);
        CHECK(get("/version").body.find("\"name\":\"whirl\"") != std::string::npos);
    }
    CHECK_EQ(api.facts_calls_.load(), 1);
    // error paths: answered by the HTTP layer, never queued (submitAndWait not called)
    {
        CHECK_EQ(get("/nope").status, 404);
        CHECK_EQ(get("/api/tags").status, 404);  // known probe
        CHECK_EQ(get("/v1/chat/completions").status, 405);
        const auto bad = post("/v1/chat/completions", "{not json");
        CHECK_EQ(bad.status, 400);
        CHECK(bad.body.find("request body is not valid JSON") != std::string::npos);
        CHECK(post("/v1/chat/completions", "[1]").body.find("request body must be a JSON object") != std::string::npos);
        CHECK(post("/v1/chat/completions", "{}").body.find("'messages' is required") != std::string::npos);
        CHECK(post("/v1/completions", "{}").body.find("'prompt' is required") != std::string::npos);
        CHECK(post("/v1/completions", R"({"prompt":[]})").body.find("'prompt' must not be empty") != std::string::npos);
        CHECK(post("/v1/completions", R"({"prompt":["a","b"]})").body.find("only one prompt per request") != std::string::npos);
        CHECK(post("/v1/completions", R"({"prompt":true})").body.find("'prompt' must be a string") != std::string::npos);
        // n_vocab comes from the facts: the first id past it is refused
        CHECK(post("/v1/completions", std::format("{{\"prompt\":[{}]}}", tok().size())).body.find("prompt token ids must be integers") !=
              std::string::npos);
        CHECK(post("/v1/completions", R"({"prompt":""})").body.find("the prompt is empty") != std::string::npos);
        const auto img = post("/v1/chat/completions",
                              R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:x"}}]}]})");
        CHECK_EQ(img.status, 400);
        CHECK(img.body.find("image content needs an mmproj") != std::string::npos);
        CHECK(post("/v1/chat/completions", R"({"messages":[{"role":"user","content":[{"type":"video","video":"x"}]}]})")
                  .body.find("video content is not supported") != std::string::npos);
        CHECK(api.jobs().empty());
    }
    // completions: stream == non-stream; the job's tokens are the product's completionTokens
    {
        const auto a = post("/v1/completions", R"({"prompt":"def quicksort(xs):\n    ","max_tokens":64})");
        const auto b = post("/v1/completions",
                            R"({"prompt":"def quicksort(xs):\n    ","max_tokens":64,"stream":true,"stream_options":{"include_usage":true}})");
        CHECK_EQ(a.status, 200);
        CHECK_EQ(b.status, 200);
        CHECK(b.headers.find("text/event-stream") != std::string::npos);
        std::string fin;
        CHECK_EQ(streamText(b, false, &fin), completionText(a));
        CHECK_EQ(completionText(a), std::string("The answer is 42, said the fake engine."));
        CHECK_EQ(fin, std::string("stop"));
        const auto evs = test::sseEvents(b.body);
        CHECK(!evs.empty() && evs.back() == "[DONE]");
        CHECK(evs.size() >= 3 && evs[evs.size() - 2].find("\"choices\":[]") != std::string::npos);
        const auto js = api.jobs();
        CHECK_EQ(js.size(), std::size_t(2));
        if (js.size() == 2) {
            const auto want = tok().encode("def quicksort(xs):\n    ", true);
            CHECK(js[0].kind == JobKind::completion && !js[0].stream && js[1].stream);
            CHECK(js[0].tokens == std::vector<std::uint32_t>(want.begin(), want.end()));
            CHECK(js[1].tokens == js[0].tokens);
        }
        // a max_tokens cut: finish_reason length in both
        const auto c = post("/v1/completions", R"({"prompt":"x","max_tokens":3})");
        const auto d = post("/v1/completions", R"({"prompt":"x","max_tokens":3,"stream":true})");
        std::string fin2;
        CHECK_EQ(streamText(d, false, &fin2), completionText(c));
        CHECK_EQ(fin2, std::string("length"));
        CHECK(c.body.find("\"finish_reason\":\"length\"") != std::string::npos);
    }
    // chat: stream == non-stream (content and reasoning), the first chunk is the role delta; tokens = chatPrompt
    {
        const std::string msgs = R"("messages":[{"role":"user","content":"What is 6 x 7?"}])";
        for (bool think : {false, true}) {
            const std::string kw = think ? R"("chat_template_kwargs":{"enable_thinking":true})" : R"("chat_template_kwargs":{"enable_thinking":false})";
            const auto n0 = api.jobs().size();
            const auto c1 = post("/v1/chat/completions", "{" + msgs + ",\"max_tokens\":64," + kw + "}");
            const auto c2 = post("/v1/chat/completions", "{" + msgs + ",\"max_tokens\":64,\"stream\":true," + kw + "}");
            CHECK_EQ(c1.status, 200);
            const json::Value v1 = parseBody(c1);
            std::string content1, reason1;
            if (const json::Value* ch = v1.get("choices"))
                if (const json::Value* m = ch->asArray()[0].get("message")) {
                    if (const json::Value* c = m->get("content"); c && c->isString()) content1 = c->asString();
                    if (const json::Value* r = m->get("reasoning_content"); r && r->isString()) reason1 = r->asString();
                }
            CHECK_EQ(content1, std::string("The answer is 42, said the fake engine."));
            CHECK_EQ(streamText(c2, true), content1);
            CHECK_EQ(reason1, std::string(think ? "Short reasoning here." : ""));
            std::string reason2;
            for (const std::string& ev : test::sseEvents(c2.body)) {
                if (ev == "[DONE]") continue;
                const json::Value v = json::parse(ev);
                const json::Value* ch = v.get("choices");
                if (!ch || ch->asArray().empty()) continue;
                if (const json::Value* dl = ch->asArray()[0].get("delta"))
                    if (const json::Value* r = dl->get("reasoning_content"); r && r->isString()) reason2 += r->asString();
            }
            CHECK_EQ(reason2, reason1);
            CHECK(test::sseEvents(c2.body).front().find("{\"role\":\"assistant\",\"content\":null}") != std::string::npos);
            const auto js = api.jobs();
            CHECK_EQ(js.size(), n0 + 2);
            if (js.size() == n0 + 2) {
                chat::ChatRequest req = chat::parseChatRequest(json::parse("{" + msgs + "," + kw + "}"));
                const ChatPrompt cp = chatPrompt(tok(), chat::TemplateKind::a, req, false);
                CHECK(js[n0].kind == JobKind::chat && js[n0].think == think);
                CHECK(js[n0].tokens == std::vector<std::uint32_t>(cp.ids.begin(), cp.ids.end()));
                CHECK(js[n0 + 1].tokens == js[n0].tokens);
            }
        }
    }
    // ids: the chatcmpl- prefix from the IdGen; the same seed gives the same sequence
    {
        IdGen a(7), b(7);
        CHECK_EQ(a.id("x-", 24), b.id("x-", 24));
        CHECK_EQ(a.next(), b.next());
        const json::Value v = parseBody(post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})"));
        const json::Value* id = v.get("id");
        CHECK(id && id->isString() && id->asString().starts_with("chatcmpl-") && id->asString().size() == 9 + 24);
    }
    http->stop();
    http.reset();
    CHECK_EQ(api.building_.load(), 0);  // every connection's beginBuilding has its endBuilding
}

// arch024-S11c (F-7, S11b mutant C1): the startup's checkpoint VRAM ("VRAM use: ... checkpoints X GiB") is
// memInfo before and after allocState; allocStateMeasured must read memInfo first, allocate, then read it again
// (C1 = allocState before the first read: the checkpoints show 0 GiB and "other" absorbs them).
void testAllocStateMeasured() {
    using Call = NullBackend::Call;
    NullBackend ops;
    ServerSetup su;
    MockModel model(ops, tok(), su.mc);
    EngineOptions eo = su.eo;
    eo.parallel = su.mc.parallel;
    eo.ctx = su.mc.slot_ctx;
    eo.model_name = "mock";
    eo.use_mtp = su.mc.mtp && eo.use_mtp;
    eo.use_dflash = false;
    Engine e(model, ops, tok(), eo);
    ops.recordThreads(true);
    const Engine::StateMem r = e.allocStateMeasured();
    ops.recordThreads(false);
    const auto calls = ops.callThreads();
    std::size_t mallocs = 0, infos = 0;
    for (const auto& c : calls) {
        mallocs += c.first == Call::malloc || c.first == Call::host_malloc;
        infos += c.first == Call::mem_info;
    }
    CHECK(eo.n_ck > 0 && mallocs > 0);  // the checkpoint buffers are allocated through the Backend
    CHECK_EQ(infos, std::size_t{2});
    CHECK(!calls.empty() && calls.front().first == Call::mem_info);
    CHECK(!calls.empty() && calls.back().first == Call::mem_info);
    CHECK(r.before.total == ops.mem.info.total && r.after.total == ops.mem.info.total);
}

// arch024-S11c: test scratch folders are private to the process unless WHIRL_TEST_TMP names one
// (%TEMP%\whirl-tests was shared: concurrent agents' test runs collided)
void testTestTmpBase() {
    const std::filesystem::path b = whirl::test::testTmpBase();
    CHECK(b == whirl::test::testTmpBase());  // one folder per process
    if (const char* t = std::getenv("WHIRL_TEST_TMP"); t && *t) {
        CHECK(b == std::filesystem::path(widen(t)));
    } else {
        CHECK_EQ(b.filename().wstring(), std::to_wstring(GetCurrentProcessId()));
        CHECK_EQ(b.parent_path().filename().wstring(), std::wstring(L"whirl-tests"));
        CHECK(std::filesystem::is_directory(b));
    }
}


// ---------------------------------------------------------------------------
// review/s5a-cachemiss: independent test, written from the symptom description only (not from tier_precise_cont).
// Symptom: in precise (COLD-RESUME) a session's next turn resumes at its own tail checkpoint (kind 'prefix'); the
// restore was taken as a shared-prefix restore, so the next spill made a NEW RAM entry instead of updating the
// session's entry in place: two entries per session, the new one not reused and not written to SSD at shutdown.
// Expected: one entry per session, in place, reused, one SSD file per session; a true shared system entry and
// another question on the same document unchanged. Every answer equals the cold greedy reference (bitwise).
namespace rev5a {

// entries of the tier whose tokens start with `pre`
std::vector<const tier::Entry*> withPrefix(tier::Tier* t, std::span<const std::uint32_t> pre) {
    std::vector<const tier::Entry*> v;
    for (const tier::Entry* e : t->entries) {
        if (e->n_tok < pre.size() || e->tokens.size() < pre.size()) continue;
        if (std::equal(pre.begin(), pre.end(), e->tokens.begin())) v.push_back(e);
    }
    return v;
}

// a shared prefix entry (spillSpe: one checkpoint of a shared kind at the entry's end)
bool isSpeEntry(const tier::Entry* e) { return e->nck == 1 && e->ck[0].kind >= 4 && e->ck[0].pos == e->n_tok; }

// the session's own (lineage) entries among withPrefix
std::vector<const tier::Entry*> lineage(tier::Tier* t, std::span<const std::uint32_t> pre) {
    std::vector<const tier::Entry*> v;
    for (const tier::Entry* e : withPrefix(t, pre))
        if (!isSpeEntry(e)) v.push_back(e);
    return v;
}

std::vector<std::uint32_t> next(const std::vector<std::uint32_t>& p, const std::vector<std::uint32_t>& out, std::uint32_t add,
                                std::uint64_t seed) {
    std::vector<std::uint32_t> v = p;
    v.insert(v.end(), out.begin(), out.end());
    return makePrompt(static_cast<std::uint32_t>(v.size() + add), seed, v);
}

}  // namespace rev5a

void testRevS5aSessions() {
    using namespace rev5a;
    const std::filesystem::path base = whirl::test::testTmpBase();
    const std::string dir = narrow((base / L"server_test_rev5a").wstring());
    for (const bool precise : {false, true}) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 4096;  // one session in VRAM: the other one is spilled / restored every turn
        su.tier = true;
        su.ssd_dir = dir;
        su.tier_min = 512;
        su.tier_shutdown = true;  // --kv-ssd-mode shutdown: only reused entries reach the SSD (at close)
        su.eo.n_ck = 3;           // room for the tail checkpoint
        su.eo.cold_resume = precise;
        const auto a1 = makePrompt(3000, 7101);
        const auto b1 = makePrompt(3200, 7102);
        const std::span<const std::uint32_t> a_key(a1.data(), 1024), b_key(b1.data(), 1024);
        std::vector<std::uint32_t> a4;
        std::size_t a3_len = 0;
        {
            TestServer srv(su);
            g_log.clear();
            auto turn = [&](const std::vector<std::uint32_t>& p) {
                const auto ref = srv.model().greedyReference(p, 40, true);
                auto r = srv.post("/v1/completions", completionBody(p, 40));
                CHECK_EQ(completionText(r), decode(ref));
                srv.onEngine([] {});  // the spill after the response is done
                return std::make_pair(ref, cachedTokens(r));
            };
            const auto [oa1, ca1] = turn(a1);
            const auto [ob1, cb1] = turn(b1);
            const auto a2 = next(a1, oa1, 300, 7103);
            const auto [oa2, ca2] = turn(a2);  // restored from RAM (precise: at A's own tail checkpoint)
            CHECK(ca2 >= 2048);
            const auto b2 = next(b1, ob1, 300, 7104);
            const auto [ob2, cb2] = turn(b2);  // evicts A after its turn 2 spill
            CHECK(cb2 >= 2048);
            const std::size_t inplace_after_b2 = g_log.count("in place");
            const auto a3 = next(a2, oa2, 300, 7105);
            a3_len = a3.size();
            const auto [oa3, ca3] = turn(a3);
            CHECK(ca3 > a2.size() - 1300);  // turn 2's own KV came back (past turn 1)
            CHECK(ca3 > a1.size() + oa1.size());
            std::size_t na = 0, nb = 0, n_all = 0;
            bool a_reused = false, b_reused = false;
            srv.onEngine([&] {
                const auto ea = lineage(srv.tierp(), a_key), eb = lineage(srv.tierp(), b_key);
                na = ea.size();
                nb = eb.size();
                n_all = srv.tierp()->entries.size();
                a_reused = na == 1 && ea[0]->reused;
                b_reused = nb == 1 && eb[0]->reused;
            });
            std::fprintf(stderr, "  (rev5a precise %d: A entries %zu reused %d, B entries %zu reused %d, all %zu, in place %zu/%zu, cached a2 %llu a3 %llu)\n",
                         precise ? 1 : 0, na, a_reused ? 1 : 0, nb, b_reused ? 1 : 0, n_all, inplace_after_b2, g_log.count("in place"),
                         static_cast<unsigned long long>(ca2), static_cast<unsigned long long>(ca3));
            CHECK_EQ(na, 1u);
            CHECK_EQ(nb, 1u);
            CHECK(a_reused);
            CHECK(b_reused);
            CHECK(inplace_after_b2 >= 2);  // A turn 2 and B turn 2 updated their entries in place
            a4 = next(a3, oa3, 200, 7106);
            CHECK_EQ(srv.model().poison(), 0u);
            CHECK_EQ(srv.model().hidMismatch(), 0u);
        }  // close: shutdown mode writes the reused entries
        {
            TestServer srv(su);
            g_log.clear();
            std::size_t na = 0, nb = 0, nssd = 0;
            srv.onEngine([&] {
                na = lineage(srv.tierp(), a_key).size();
                nb = lineage(srv.tierp(), b_key).size();
                nssd = srv.tierp()->ssdEntries();
            });
            std::fprintf(stderr, "  (rev5a precise %d restart: SSD entries %zu, A %zu, B %zu)\n", precise ? 1 : 0, nssd, na, nb);
            CHECK_EQ(na, 1u);
            CHECK_EQ(nb, 1u);
            const auto ref = srv.model().greedyReference(a4, 40, true);
            auto r = srv.post("/v1/completions", completionBody(a4, 40));
            CHECK_EQ(completionText(r), decode(ref));
            CHECK(srv.tierStats().restores_ssd >= 1);
            CHECK(cachedTokens(r) > a3_len - 1300);  // A's newest turn (3) came back from the SSD
            CHECK_EQ(srv.model().poison(), 0u);
        }
        std::filesystem::remove_all(dir, ec);
    }
}

// guards: (1) two sessions sharing a long system message, then diverging (tail > the near-end threshold): the shared
// system entry is never extended / owned, each session keeps exactly one entry; (2) another question on the same
// document (lcp < n_tok of the first question's entry): the first entry is left as it was, the second is its own.
void testRevS5aGuards() {
    using namespace rev5a;
    const ChatBuild cb;
    for (const bool precise : {false, true}) {
        {
            ServerSetup su = baseSetup();
            su.mc.parallel = 1;
            su.mc.slot_ctx = 8192;
            su.mc.pool_tokens = 8192;
            su.tier = true;
            su.tier_min = 512;
            su.eo.sys_min = 512;
            su.eo.n_ck = 3;
            su.eo.cold_resume = precise;
            TestServer srv(su);
            g_log.clear();
            const auto s1 = cb.conv(2000, 7201, {{4500, 7202}});
            const auto s2 = cb.conv(2000, 7201, {{4500, 7203}});
            std::vector<std::uint32_t> sys_toks;
            std::uint32_t sys_n = 0;
            std::uint64_t sys_id = 0;
            auto turn = [&](const std::vector<std::uint32_t>& p) {
                const auto ref = srv.model().greedyReference(p, 24, true);
                auto r = srv.post("/v1/completions", completionBody(p, 24));
                CHECK_EQ(completionText(r), decode(ref));
                srv.onEngine([] {});
                return std::make_pair(ref, cachedTokens(r));
            };
            const auto [o11, c11] = turn(s1);
            const auto [o21, c21] = turn(s2);
            CHECK(c21 >= 2000);
            const auto s1b = next(s1, o11, 200, 7204);
            const auto [o12, c12] = turn(s1b);
            CHECK(c12 > 2100);
            const auto s2b = next(s2, o21, 200, 7205);
            const auto [o22, c22] = turn(s2b);
            CHECK(c22 > 2100);
            const auto s1c = next(s1b, o12, 200, 7206);
            const auto [o13, c13] = turn(s1c);
            CHECK(c13 >= (precise ? 6101u : s1.size()));  // precise: s1c's own tail (schedule 2005 + k * 1024)
            const std::span<const std::uint32_t> k1(s1.data(), 2600), k2(s2.data(), 2600);
            std::size_t n1 = 0, n2 = 0, nsys = 0, sys_owned = 0, all = 0;
            srv.onEngine([&] {
                n1 = lineage(srv.tierp(), k1).size();
                n2 = lineage(srv.tierp(), k2).size();
                all = srv.tierp()->entries.size();
                for (const tier::Entry* e : srv.tierp()->entries)
                    if (e->nck >= 1 && e->ck[0].kind == 4 && e->ck[0].pos == e->n_tok) {
                        ++nsys;
                        sys_n = e->n_tok;
                        sys_id = e->id;
                        if (e->owner) ++sys_owned;
                    }
            });
            std::fprintf(stderr, "  (rev5a guard sys precise %d: S1 %zu, S2 %zu, sys entries %zu (n %u, owned %zu), all %zu; cached %llu %llu %llu %llu)\n",
                         precise ? 1 : 0, n1, n2, nsys, sys_n, sys_owned, all, (unsigned long long)c21, (unsigned long long)c12,
                         (unsigned long long)c22, (unsigned long long)c13);
            CHECK_EQ(n1, 1u);
            CHECK_EQ(n2, 1u);
            CHECK(nsys <= 1);
            CHECK_EQ(sys_owned, 0u);
            CHECK_EQ(srv.model().poison(), 0u);
            (void)sys_id;
        }
        {
            ServerSetup su = baseSetup();
            su.mc.parallel = 1;
            su.mc.slot_ctx = 8192;
            su.mc.pool_tokens = 8192;
            su.tier = true;
            su.tier_min = 512;
            su.eo.n_ck = 3;
            su.eo.cold_resume = precise;
            TestServer srv(su);
            g_log.clear();
            const auto doc = makePrompt(6000, 7301);
            const auto q1 = makePrompt(6090, 7302, doc);
            const auto q2 = makePrompt(6100, 7303, doc);
            const auto other = makePrompt(7000, 7304);
            auto turn = [&](const std::vector<std::uint32_t>& p) {
                const auto ref = srv.model().greedyReference(p, 24, true);
                auto r = srv.post("/v1/completions", completionBody(p, 24));
                CHECK_EQ(completionText(r), decode(ref));
                srv.onEngine([] {});
                return std::make_pair(ref, cachedTokens(r));
            };
            const auto [oq1, cq1] = turn(q1);
            std::vector<std::uint32_t> q1_toks;
            std::uint32_t q1_n = 0;
            std::uint64_t q1_id = 0;
            srv.onEngine([&] {
                for (const tier::Entry* e : withPrefix(srv.tierp(), q1)) {
                    q1_id = e->id;
                    q1_n = e->n_tok;
                    q1_toks.assign(e->tokens.begin(), e->tokens.begin() + e->n_tok);
                }
            });
            const auto [oo, co] = turn(other);  // evicts the document
            const auto [oq2, cq2] = turn(q2);   // restored from q1's entry, diverges inside it
            CHECK(cq2 >= 4096);
            const auto [oo2, co2] = turn(other);  // evicts again: q2 spilled
            bool q1_same = false;
            std::size_t nq2 = 0, ndoc = 0;
            srv.onEngine([&] {
                if (const tier::Entry* e = srv.tierp()->find(q1_id))
                    q1_same = e->n_tok == q1_n && std::equal(q1_toks.begin(), q1_toks.end(), e->tokens.begin());
                nq2 = withPrefix(srv.tierp(), q2).size();
                ndoc = withPrefix(srv.tierp(), doc).size();
            });
            std::fprintf(stderr, "  (rev5a guard doc precise %d: q1 entry %016llx n %u unchanged %d, q2 entries %zu, doc entries %zu, cached q2 %llu)\n",
                         precise ? 1 : 0, (unsigned long long)q1_id, q1_n, q1_same ? 1 : 0, nq2, ndoc, (unsigned long long)cq2);
            CHECK(q1_id != 0);
            CHECK(q1_same);
            CHECK_EQ(nq2, 1u);
            CHECK_EQ(srv.model().poison(), 0u);
        }
    }
}

// probe (reported, not a pass condition): precise turn 2 after a long answer (tail past the near-end threshold of
// spillSlot): does the session still end with one entry?
void testRevS5aLongAnswerProbe() {
    using namespace rev5a;
    for (const bool precise : {false, true}) {
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 16384;
        su.mc.pool_tokens = 12288;
        su.tier = true;
        su.tier_min = 512;
        su.eo.n_ck = 3;
        su.eo.cold_resume = precise;
        TestServer srv(su);
        g_log.clear();
        const auto a1 = makePrompt(3000, 7401);
        const auto b1 = makePrompt(11000, 7402);
        const auto oa1 = srv.model().greedyReference(a1, 4800, true);
        auto r1 = srv.post("/v1/completions", completionBody(a1, 4800));
        CHECK_EQ(completionText(r1), decode(oa1));
        srv.onEngine([] {});
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(b1, 16))), decode(srv.model().greedyReference(b1, 16, true)));
        srv.onEngine([] {});
        const auto a2 = next(a1, oa1, 300, 7403);
        const auto ref2 = srv.model().greedyReference(a2, 24, true);
        auto r2 = srv.post("/v1/completions", completionBody(a2, 24));
        CHECK_EQ(completionText(r2), decode(ref2));
        srv.onEngine([] {});
        CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(b1, 16))), decode(srv.model().greedyReference(b1, 16, true)));
        srv.onEngine([] {});
        std::size_t na = 0, nre = 0;
        srv.onEngine([&] {
            for (const tier::Entry* e : lineage(srv.tierp(), std::span<const std::uint32_t>(a1.data(), 1024))) {
                ++na;
                nre += e->reused ? 1 : 0;
            }
        });
        std::fprintf(stderr, "  (rev5a long-answer probe precise %d: A turn-1 entry %zu tok answer, cached a2 %llu, A entries %zu (reused %zu), in place %zu)\n",
                     precise ? 1 : 0, oa1.size(), (unsigned long long)cachedTokens(r2), na, nre, g_log.count("in place"));
        // bug-s5a-cachemiss review F1 (hard since the F1 fix): a long answer leaves one reused entry per session
        CHECK_EQ(na, std::size_t{1});
        CHECK_EQ(nre, std::size_t{1});
        CHECK_EQ(srv.model().poison(), 0u);
    }
}


// probe (reported): precise, two sessions alternating 4 turns each on one slot. Does a session's own earlier turn
// become a "shared prefix" (lcpTarget counts the session's own tier entry) and does a later turn then restore from
// that shared copy (restoreIsShared: pos == n_tok -> shared -> lineage lost again)?
void testRevS5aTurnsProbe() {
    using namespace rev5a;
    for (const bool precise : {false, true}) {
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 4096;
        su.tier = true;
        su.tier_min = 512;
        su.eo.n_ck = 3;
        su.eo.cold_resume = precise;
        TestServer srv(su);
        g_log.clear();
        std::vector<std::uint32_t> pa = makePrompt(3000, 7501), pb = makePrompt(3200, 7502);
        const std::span<const std::uint32_t> ka(pa.data(), 1024);
        const std::vector<std::uint32_t> kb_v(pb.begin(), pb.begin() + 1024);
        const std::vector<std::uint32_t> ka_v(pa.begin(), pa.begin() + 1024);
        (void)ka;
        std::string trace;
        for (int t = 0; t < 3; ++t) {  // (a 4th B turn exceeds slot_ctx)
            for (int s = 0; s < 2; ++s) {
                std::vector<std::uint32_t>& p = s == 0 ? pa : pb;
                const auto ref = srv.model().greedyReference(p, 40, true);
                auto r = srv.post("/v1/completions", completionBody(p, 40));
                CHECK_EQ(completionText(r), decode(ref));
                srv.onEngine([] {});
                std::size_t nl = 0, ns = 0;
                srv.onEngine([&] {
                    for (const tier::Entry* e : withPrefix(srv.tierp(), s == 0 ? ka_v : kb_v)) (isSpeEntry(e) ? ns : nl) += 1;
                });
                trace += std::format(" {}{}:c{}/L{}/S{}", s == 0 ? 'A' : 'B', t + 1, cachedTokens(r), nl, ns);
                // bug-s5a-cachemiss review F2 (hard since the F2 fix): every turn keeps one lineage entry and no shared
                // copy of the session's own earlier turn (A and B share no prefix)
                CHECK_EQ(nl, std::size_t{1});
                CHECK_EQ(ns, std::size_t{0});
                if (t > 0) CHECK(cachedTokens(r) >= 2048);  // turns 2, 3 resume from the session's own entry
                p = next(p, ref, 300, 7510 + static_cast<std::uint64_t>(t * 2 + s));
            }
        }
        std::fprintf(stderr, "  (rev5a turns probe precise %d:%s; in place %zu, new entry %zu, shared spills %zu)\n", precise ? 1 : 0,
                     trace.c_str(), g_log.count("(in place"), g_log.count("(new entry"), g_log.count("shared prefix: spill"));
        CHECK_EQ(srv.model().poison(), 0u);
        CHECK_EQ(srv.model().hidMismatch(), 0u);
    }
}


// review round 2 probes (print only): (a) dropContained after a lost lineage (failed restore), then the same
// conversation's turn 2 is regenerated with another last message: which entry / checkpoint serves it?
// (b) two different sessions on one slot with the same long document: is the shared LCP copy still made?
void testRevS5aR2Probe() {
    using namespace rev5a;
    for (const bool precise : {false, true}) {
        {
            ServerSetup su = baseSetup();
            su.mc.parallel = 1;
            su.mc.slot_ctx = 8192;
            su.mc.pool_tokens = 4096;
            su.tier = true;
            su.tier_min = 512;
            su.eo.n_ck = 3;
            su.eo.cold_resume = precise;
            TestServer srv(su);
            g_log.clear();
            const auto pa = makePrompt(3000, 7601), pb = makePrompt(3200, 7602);
            const auto outa = srv.model().greedyReference(pa, 40, true);
            CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
            CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
            const auto pa2 = next(pa, outa, 300, 7603);
            srv.ops().failHostToDevCopy(1);
            auto r2 = srv.post("/v1/completions", completionBody(pa2, 40));
            srv.ops().failHostToDevCopy(0);
            CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pa2, 40, true)));
            srv.onEngine([] {});
            CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
            srv.onEngine([] {});
            // regenerate turn 2 with another last user message (diverges right after turn 1's answer)
            const auto pa2b = next(pa, outa, 300, 7604);
            auto r3 = srv.post("/v1/completions", completionBody(pa2b, 40));
            CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(pa2b, 40, true)));
            std::fprintf(stderr, "  (rev5a r2 regen-after-lost-lineage precise %d: turn-1 len %zu, regen cached %llu, contained-drops %zu)\n",
                         precise ? 1 : 0, pa.size() + outa.size(), static_cast<unsigned long long>(cachedTokens(r3)),
                         g_log.count("is contained in the new entry"));
            // fix-r21 (review R2-1): the cold-prefill entry of turn 2 holds turn 1 whole but not its gen-end
            // checkpoint, so turn 1's entry must stay (demoted): the regenerated turn 2 resumes at turn 1's gen-end
            // in balance (as before fix v2: 3039 of 3040), and precise keeps its 2048 (cold schedule) restore
            const std::size_t len1 = pa.size() + outa.size();
            if (precise) CHECK(cachedTokens(r3) >= 2048);
            else CHECK(cachedTokens(r3) + 1 >= len1);
            if (!precise) CHECK_EQ(g_log.count("tok): replaced"), 0u);
            CHECK_EQ(srv.model().poison(), 0u);
        }
        {
            ServerSetup su = baseSetup();
            su.mc.parallel = 1;
            su.mc.slot_ctx = 8192;
            su.mc.pool_tokens = 8192;
            su.tier = true;
            su.tier_min = 512;
            su.eo.n_ck = 3;
            su.eo.cold_resume = precise;
            TestServer srv(su);
            g_log.clear();
            const auto doc = makePrompt(6000, 7701);
            std::string cs;
            for (std::uint64_t q = 0; q < 3; ++q) {
                const auto p = makePrompt(static_cast<std::uint32_t>(6090 + 10 * q), 7702 + q, doc);
                auto r = srv.post("/v1/completions", completionBody(p, 24));
                CHECK_EQ(completionText(r), decode(srv.model().greedyReference(p, 24, true)));
                srv.onEngine([] {});
                cs += std::format(" q{}:{}", q + 1, cachedTokens(r));
            }
            std::fprintf(stderr, "  (rev5a r2 same-doc sessions precise %d:%s; 'common prefix with an earlier session' %zu, shared spills %zu)\n",
                         precise ? 1 : 0, cs.c_str(), g_log.count("common prefix with an earlier session"), g_log.count("shared prefix: spill"));
            CHECK_EQ(srv.model().poison(), 0u);
        }
    }
}


// review round 4 probe (print only): lost lineage (failed restore) in --kv-ssd-mode shutdown, close, restart, then
// regenerate turn 2 (diverges right after turn 1's answer): which restore point survived the restart?
void testRevS5aR4RestartProbe() {
    using namespace rev5a;
    const std::filesystem::path base = whirl::test::testTmpBase();
    const std::string dir = narrow((base / L"server_test_rev5a_r4").wstring());
    for (const bool precise : {false, true}) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        ServerSetup su = baseSetup();
        su.mc.parallel = 1;
        su.mc.slot_ctx = 8192;
        su.mc.pool_tokens = 4096;
        su.tier = true;
        su.ssd_dir = dir;
        su.tier_min = 512;
        su.tier_shutdown = true;
        su.eo.n_ck = 3;
        su.eo.cold_resume = precise;
        const auto pa = makePrompt(3000, 7601), pb = makePrompt(3200, 7602);
        std::vector<std::uint32_t> outa;
        std::uint64_t pre_cached = 0;
        std::size_t n_before = 0;
        {
            TestServer srv(su);
            g_log.clear();
            outa = srv.model().greedyReference(pa, 40, true);
            CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pa, 40))), decode(outa));
            CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
            const auto pa2 = next(pa, outa, 300, 7603);
            srv.ops().failHostToDevCopy(1);
            auto r2 = srv.post("/v1/completions", completionBody(pa2, 40));
            srv.ops().failHostToDevCopy(0);
            CHECK_EQ(completionText(r2), decode(srv.model().greedyReference(pa2, 40, true)));
            srv.onEngine([] {});
            CHECK_EQ(completionText(srv.post("/v1/completions", completionBody(pb, 40))), decode(srv.model().greedyReference(pb, 40, true)));
            srv.onEngine([] {});
            srv.onEngine([&] { n_before = withPrefix(srv.tierp(), std::span<const std::uint32_t>(pa.data(), 1024)).size(); });
            (void)pre_cached;
        }
        {
            TestServer srv(su);
            g_log.clear();
            std::size_t na = 0, nssd = 0;
            srv.onEngine([&] {
                na = withPrefix(srv.tierp(), std::span<const std::uint32_t>(pa.data(), 1024)).size();
                nssd = srv.tierp()->ssdEntries();
            });
            const auto pa2b = next(pa, outa, 300, 7604);
            auto r3 = srv.post("/v1/completions", completionBody(pa2b, 40));
            CHECK_EQ(completionText(r3), decode(srv.model().greedyReference(pa2b, 40, true)));
            std::fprintf(stderr, "  (rev5a r4 restart precise %d: A entries before close %zu, SSD entries %zu, A after restart %zu, regen cached %llu)\n",
                         precise ? 1 : 0, n_before, nssd, na, static_cast<unsigned long long>(cachedTokens(r3)));
            // fix-r21 R4-1 / R4-2: the restore point of turn 1 survives the restart -- balance its gen-end (kept
            // entry stays reused, so the close flush writes it), precise the 2048 prefix checkpoint (the entry that
            // covers it inherits 'reused'); as on 28f21a3
            CHECK_EQ(cachedTokens(r3), (precise ? std::uint64_t{2048} : std::uint64_t{pa.size() + outa.size() - 1}));
            CHECK_EQ(srv.model().poison(), 0u);
        }
        std::filesystem::remove_all(dir, ec);
    }
}

// arch025-surv (mutation survivor pl4-ctrl-restore, progress\arch025.MUTATION.md class C): runServer's last step
// before runLoop, restoreCtrlC then addCtrlHandler, clears an inherited "ignore Ctrl+C" attribute before it registers the
// handler, so a Ctrl+C reaches onConsoleCtrl. arch025-surv2: runServer keeps its two direct calls (machine code identical
// to ec958cb); this child runs the same two calls, and whirl-model-tests testServerCtrlOrder pins runServer's source to
// them (both present, in this order). The child (this program, --child-ctrl-arm, its own hidden console so the event
// reaches no other process) sets the attribute itself (what a parent started with CREATE_NEW_PROCESS_GROUP or
// SetConsoleCtrlHandler(nullptr, TRUE) passes on), arms, sends CTRL_C_EVENT to its console. Exit code 1 = handled.
static std::atomic<int> g_child_ctrl_c{0};
static bool childCtrlOn(int type) {
    if (type == whirl::platform::proc::kCtrlC) g_child_ctrl_c.store(1);
    return true;
}
static int childCtrlArm() {
    if (!SetConsoleCtrlHandler(nullptr, TRUE)) return 10;  // the inherited "ignore Ctrl+C" attribute
    whirl::platform::proc::restoreCtrlC();  // as runServer (src/server/server_main.cpp)
    whirl::platform::proc::addCtrlHandler(childCtrlOn);
    if (!GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0)) return 12;
    for (int i = 0; i < 300 && !g_child_ctrl_c.load(); ++i) Sleep(10);
    return g_child_ctrl_c.load();
}
void testConsoleCtrlArm() {
    std::vector<wchar_t> b(32768);
    const DWORD n = GetModuleFileNameW(nullptr, b.data(), static_cast<DWORD>(b.size()));
    CHECK(n > 0 && n < b.size());
    if (n == 0 || n >= b.size()) return;
    const std::wstring self(b.data(), n);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + self + L"\" --child-ctrl-arm";
    const bool started = CreateProcessW(self.c_str(), cmd.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE, nullptr, nullptr, &si, &pi) != 0;
    CHECK(started);
    if (!started) return;
    if (WaitForSingleObject(pi.hProcess, 20000) != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 99);
        WaitForSingleObject(pi.hProcess, 5000);  // arch025-surv2: TerminateProcess is asynchronous
    }
    DWORD code = ~0u;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CHECK_EQ(code, static_cast<DWORD>(1));  // 0 = the Ctrl+C was ignored (restoreCtrlC not called)
}

// arch025-R12cli route B: the shared speculative-decoding rules (src/spec/spec_rules.h), CLI and server side
#include "spec_rules_tests.inc"

// arch025-t915 (PLAN 9.15): a hidden case (runs only when named with --only) that never returns, to prove the per-case
// watchdog: with WHIRL_TEST_CASE_TIMEOUT_S small the run must end with "FAIL <name>: TIMEOUT" and exit 124, not hang.
// tools/gates/server_watchdog_test.py runs it under an outer timeout.
static void testWatchdogSelfcheckHang() {
    for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
}

// arch025-t915 (PLAN 9.15) per-case watchdog. WHIRL_TEST_CASE_TIMEOUT_S=N (N > 0) arms it: a case that runs longer than N s
// prints "FAIL <case>: TIMEOUT after N s" and the program ends with exit code 124 (a stuck test thread cannot be unwound, so
// the whole program ends; the caller, e.g. tools/impact/mutate.py, records the verdict and goes on). Unset or 0 = off (today's
// behaviour: the longest legitimate case is not known to be under any fixed bound, so there is no default limit).
static std::atomic<const char*> g_wd_case{nullptr};
static std::atomic<long long> g_wd_deadline_ms{0};
static double g_wd_limit_s = 0;

static long long steadyMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void startCaseWatchdog() {
    std::thread([] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const char* c = g_wd_case.load();
            if (c && steadyMs() > g_wd_deadline_ms.load()) {
                std::fprintf(stderr, "  FAIL %s: TIMEOUT after %g s (WHIRL_TEST_CASE_TIMEOUT_S)\n", c, g_wd_limit_s);
                std::printf("server tests: TIMEOUT in case %s: the program ends with exit code 124\n", c);
                std::fflush(stdout);
                std::fflush(stderr);
                std::_Exit(124);
            }
        }
    }).detach();
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--child-ctrl-arm") return childCtrlArm();  // arch025-surv helper mode
    // arch025-t915: read before clearWhirlEnv wipes the WHIRL_ variables
    if (const char* e = std::getenv("WHIRL_TEST_CASE_TIMEOUT_S")) {
        char* end = nullptr;
        g_wd_limit_s = std::strtod(e, &end);
        if (end == e || *end != 0 || g_wd_limit_s < 0) {
            std::fprintf(stderr, "whirl-server-tests: WHIRL_TEST_CASE_TIMEOUT_S=\"%s\" is not a number of seconds\n", e);
            return 2;
        }
    }
    whirl::test::clearWhirlEnv();  // FR-TEST P3-11
    if (g_wd_limit_s > 0) startCaseWatchdog();
    // arch024 M8: the test program is the "test build": an owner check violation throws std::logic_error; every test
    // must end with no violation other than the ones it causes on purpose (g_owner_expected)
    EngineThread::setThrowing(true);
    std::set<std::string> only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) g_gguf = argv[++i];
        else if (a == "--only" && i + 1 < argc) {
            std::string s = argv[++i];
            std::size_t p = 0;
            while (p <= s.size()) {
                std::size_t e = s.find(',', p);
                if (e == std::string::npos) e = s.size();
                only.insert(s.substr(p, e - p));
                p = e + 1;
            }
        } else if (a == "--verbose") g_verbose = true;
    }
    if (g_gguf.empty()) {
        if (const char* e = std::getenv("WHIRL_TEST_GGUF")) g_gguf = e;
    }
    if (g_gguf.empty()) {
        std::fprintf(stderr,
                     "whirl-server-tests needs a qwen35 GGUF for its tokenizer (the model itself is mocked):\n"
                     "  whirl-server-tests --gguf MODEL.gguf [--only NAME,...] [--verbose]   (or set WHIRL_TEST_GGUF)\n");
        return 2;
    }
    Log::setConsole(g_verbose);
    Log::setHook(&LogCapture::hook, &g_log);
    try {
        g_file = std::make_unique<gguf::File>(gguf::File::open(g_gguf));
        g_tok = std::make_unique<Tokenizer>(Tokenizer::fromGguf(*g_file));
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "cannot load the tokenizer from %s: %s\n", g_gguf.c_str(), ex.what());
        return 2;
    }
    struct T {
        const char* name;
        std::function<void()> fn;
        bool hidden = false;  // runs only when named with --only (self-checks of the harness)
    };
    const std::vector<T> tests = {
        {"watchdog_selfcheck_hang", testWatchdogSelfcheckHang, true},  // arch025-t915
        {"vision", testVision},
        {"console_ctrl_arm", testConsoleCtrlArm},  // arch025-surv
        {"draft_caps", testDraftCaps},
        {"protocol", testProtocol},
        {"sampler", testSampler},
        {"sample_buffers", testSampleBuffers},  // arch025-N4a
        {"image_embeddings", testImageEmbeddings},  // arch025-N4b
        {"slot_replay_rows", testSlotReplayRows},  // arch025-N10c
        {"acceptor_fixed", testAcceptorFixed},
        {"acceptor_rules", testAcceptorRules},
        {"acceptor_random", testAcceptorRandom},
        {"acceptor_rank_layout", testAcceptorRankLayout},       // v0252-f1
        {"acceptor_rank_tie_overflow", testAcceptorRankTieOverflow},  // v0252-f1
        {"chat_tokens", testChatTokens},
        {"chat_tokens_cli", testChatTokensCli},  // arch025-N15c
        {"endpoints", testEndpoints},
        {"http_fake_engine", testHttpFakeEngine},
        {"vram_watch", testVramWatch},
        {"startup_adjust", testStartupAdjust},
        {"governor", testGovernor},
        {"governor_restore", testGovernorRestore},
        {"ckpt_store", testCkptStore},
        {"ckpt_align", testCkptAlign},
        {"governor_zero_budget", testGovernorZeroBudget},
        {"ckpt_f1", testCkptF1},
        {"ckpt_restore_fail", testCkptRestoreFail},
        {"gov_park_spes", testGovParkSpes},
        {"backend_others_pinned", testBackendOthersPinned},
        {"env_matrix", testEnvMatrix},
        {"ckpt_engine_teardown", testCkptEngineTeardown},
        {"srv_exit_event_stream", testShutdownEventStream},
        {"tier_io_thread_calls", testTierIoThreadCalls},
        {"alloc_state_measured", testAllocStateMeasured},
        {"test_tmp_base", testTestTmpBase},
        {"page_pool", testPagePool},
        {"tier_bridge_spill", testTierBridgeSpill},
        {"tb_teardown_order", testTierBridgeTeardownOrder},
        {"tier_bridge_supersede", testTierBridgeSupersede},
        {"tier_bridge_flush", testTierBridgeFlush},
        {"tier_drop_k2", testTierDropK2},
        {"tier_bridge_restore", testTierBridgeRestore},
        {"prefix_store", testPrefixStore},
        {"cold_resume_engine", testColdResumeEngine},
        {"tail_inside_forward", testTailInsideForward},
        {"tail_inside_long", testTailInsideLongPrompt},
        {"tail_inside_fallbacks", testTailInsideFallbacks},
        {"rev5a_sessions", testRevS5aSessions},
        {"rev5a_guards", testRevS5aGuards},
        {"rev5a_long_probe", testRevS5aLongAnswerProbe},
        {"rev5a_turns_probe", testRevS5aTurnsProbe},
        {"rev5a_r2_probe", testRevS5aR2Probe},
        {"rev5a_r4_restart", testRevS5aR4RestartProbe},
        {"vision_split_engine", testVisionSplitEngine},
        {"compat_endpoints", testCompatEndpoints},
        {"http_limits", testHttpLimits},
        {"http_conn_cap", testHttpConnCap},
        {"http_stuck_reader", testHttpStuckReader},
        {"http_port_reuse", testHttpPortReuse},
        {"http_stream10", testHttpStream10},
        {"net_call_table", testNetCallTable},
        {"net_recv_error", testNetRecvError},
        {"net_accept_error", testNetAcceptError},
        {"cors", testCors},
        {"greedy_reference", testGreedyMatchesReference},
        {"stream", testStreamEqualsNonStream},
        {"prefix_cache", testPrefixCacheMultiTurn},
        {"dflash_trim_ring", testDFlashTrimRing},
        {"doc_qa", testDocQa},
        {"tail_ck_sched", testTailCkOnSchedule},
        {"prefill_sched", testPrefillSchedule},
        {"cli_sched_helpers", testCliSchedHelpers},
        {"tail_ck_regress", testTailCkRegression},
        {"concurrency", [] { testConcurrency(4, 12, true); }},
        {"concurrency16", [] { testConcurrency(16, 24, true); }},
        {"concurrency_nomtp", [] { testConcurrency(4, 8, false); }},
        {"mtp_step_join_rows", testMtpStepJoinRows},  // v0252-btl
        {"seg_join_min", testSegJoinMin},  // v0252-precfix
        {"dflash_greedy", testDFlashGreedy},
        {"dspine_greedy", testDSpineGreedy},  // v0252-dspine-p3
        {"dspine_width_cap", testDSpineWidthCap},  // v0252-dspine-p7
        {"dspine_width_auto", testDSpineWidthAuto},  // v0252-dspine-p7
        {"dflash_relax_exact", testDFlashRelaxExact},
        {"relax_mtp_runner_up", testRelaxMtpRunnerUp},  // arch025-mutgap2
        {"relax_one_pass", testRelaxOnePass},  // v0252-f1
        {"dflash_short_capture", testDFlashShortCapture},
        {"dflash_ngram", testDFlashNgram},
        {"dflash_rollback", testDFlashRollback},
        {"dflash_tier", testDFlashTier},
        {"concurrency_floor", [] { testConcurrency(4, 12, true, 20); }},
        {"prefill_batch_floor", testPrefillBatchFloor},
        {"slot_draft_plan", testSlotDraftPlan},
        {"slot_draft_split", testSlotDraftSplit},
        {"slot_draft_cap", testSlotDraftCap},
        {"spec_rules_d1_server", r12b::testRulesD1Server},
        {"spec_rules_d1_cli", r12b::testRulesD1Cli},
        {"spec_rules_d2_server", r12b::testRulesD2Server},
        {"spec_rules_d2_cli", r12b::testRulesD2Cli},
        {"spec_rules_d3", r12b::testRulesD3},
        {"spec_rules_d4", r12b::testRulesD4},
        {"spec_rules_d6", r12b::testRulesD6},
        {"spec_rules_d8", r12b::testRulesD8},
        {"spec_rules_ahead", r12b::testRulesAhead},  // v0252-e1p1c
        {"spec_draft_positions", r12b::testDraftPositions},  // v0252-dspine-p4
        {"spec_rules_d14", r12b::testRulesD14},
        {"spec_rules_d16", r12b::testRulesD16},  // arch025-lane1
        {"spec_rules_d17", r12b::testRulesD17},
        {"slot_draft_engine_caps", testSlotDraftEngineCaps},  // arch025-mutgap
        {"slot_drafts_one_slot", testSlotDraftsOneSlot},
        {"concurrency_slot2", [] { testConcurrency(4, 12, true, 0, 2); }},
        {"concurrency_slot2_c2", [] { testConcurrency(2, 8, true, 0, 2); }},
        {"concurrency16_slot2", [] { testConcurrency(16, 24, true, 0, 2); }},
        {"decode_floor_math", testDecodeFloorMath},
        {"decode_floor", testDecodeFloor},
        {"decode_floor_measured", testDecodeFloorMeasured},
        {"pool", testPoolPressure},
        {"sys_prompt", testSharedSystemPrompt},
        {"tiers", testTiers},
        {"tier_restore_too_big", testTierRestoreTooBig},
        {"shutdown_evict_sys", testShutdownEvictSys},
        {"idle_write", testIdleWrite},
        {"close_reused", testCloseReused},
        {"restore_conc", testRestoreConcurrent},
        {"restore_requeue_active", testRestoreRequeueActive},
        {"idle_stop_flush_once", testIdleStopFlushOnce},
        {"restore_throws", testRestoreThrows},
        {"tier_inplace", testTierInPlaceRegen},
        {"tier_precise_cont", testTierPreciseContinuation},
        {"tier_drop_contained", testTierDropContained},
        {"ckpts_clamp", testServeCkptsClamp},
        {"branch_turn", testBranchFromEarlierTurn},
        {"agent_idle_main", testAgentIdleMainNoSupersede},
        {"agent_idle_main_sup", testAgentIdleMainSupersede},
        {"supersede_compress", testSupersedeCompressCuts},
        {"sampling", testSampling},
        {"stop_eos", testStopAndEos},
        {"spec_acc_modes", testSpecAccModes},  // v0252-e1p1 (feat026-acc port)
        {"spec_acc_reads", testSpecAccReads},
        {"spec_acc_r1_counters", testSpecAccR1Counters},
        {"spec_acc_r1_env", testSpecAccR1Env},
        {"e1_inputs_sync", testE1InputsSync},  // v0252-e1p1b (E1 device inputs)
        {"e1_inputs_fallback", testE1InputsFallback},
        {"e1_inputs_env", testE1InputsEnv},
        {"e1_ahead_equal", testE1AheadEqual},  // v0252-e1p1c (E1 one-cycle lookahead)
        {"e1_ahead_end", testE1AheadEnd},
        {"e1_ahead_order", testE1AheadOrder},
        {"e1_ahead_drain", testE1AheadDrain},
        {"e1_ahead_fallback", testE1AheadFallback},
        {"e1_ahead_env", testE1AheadEnv},
        {"e1_ahead_len", testE1AheadLen},  // v0252-e1len (the length-aware default)
        {"e1_snap_rule", testE1SnapRule},  // v0252-e1s8 (the lookahead in DeltaNet snapshot mode)
        {"e1_snap_ahead", testE1SnapAhead},
        {"e1_snap_gate", testE1SnapGate},
        {"e1_fast_rule", testE1FastRule},  // v0252-e1fast (PLAN V1-93 P3)
        {"e1_fast_ahead", testE1FastAhead},
        {"e1_fast_gate", testE1FastGate},
        {"e1_swift_rule", testE1SwiftRule},  // v0252-swe1 (PLAN V1-93 / V1-136)
        {"e1_swift_ahead", testE1SwiftAhead},
        {"e1_swift_log", testE1SwiftLog},
        {"e1_swift_grow_env", testE1SwiftGrowEnv},  // v0252-swe1 round 2 (WHIRL_E1_GROW)
        {"fr_tool_truncated", testFrToolTruncated},
        {"fr_nonstream_disconnect", testFrNonStreamDisconnect},
        {"fr_pool_prefill", testFrPoolPrefill},
        {"fr_pool_decode", testFrPoolDecode},
        {"fr_cross_origin", testFrCrossOrigin},
        {"fr_dflash_noreplay", testFrDFlashNoReplay},
        {"dflash_fit", testDFlashFit},
        {"dspine_fit", testDSpineFit},  // v0252-dspine-p3
        {"fake_arch_fit", testFakeArchFit},  // arch025-M5
        {"startup_order_fit", testStartupOrderFit},      // arch025-C0
        {"startup_order_slots", testStartupOrderSlots},  // arch025-C0
        {"server_args_table", testServerArgsTable},      // arch025-C1a
        {"server_kv_ssd_dir_env", testServerKvSsdDirEnv},  // arch025-gaptests G18
        {"server_help_body", testServerHelpBody},        // arch025-C1a
        {"fr_shutdown_503", testFrShutdown503},
        {"run_on_loop_timeout_cancels", testRunOnLoopTimeoutCancels},
        {"fr_protocol", testFrProtocol},
        {"fr_stop_tokens", testFrStopTokens},
        {"fr_log_injection", testFrLogInjection},
        {"fr_short_followup", testFrShortFollowUp},
        {"owner_check", testOwnerCheck},
    };
    // FIX-TEST-A (FR-TEST P3-3): an --only name that matches no test, or a run with 0 checks, is a usage
    // error (exit 2), never "0 passed, 0 failed" with exit 0
    for (const std::string& n : only) {
        bool known = false;
        for (const T& t : tests) known = known || n == t.name;
        if (!known) {
            std::fprintf(stderr, "whirl-server-tests: --only: no test named \"%s\"\n", n.c_str());
            Log::setHook(nullptr, nullptr);
            return 2;
        }
    }
    for (const T& t : tests) {
        if (!only.empty() && !only.count(t.name)) continue;
        if (only.empty() && t.hidden) continue;
        const int f0 = g_fail, p0 = g_pass;
        const double t0 = nowSeconds();
        const std::uint64_t ov0 = EngineThread::violations();
        const int oe0 = g_owner_expected;
        if (g_wd_limit_s > 0) {
            g_wd_deadline_ms.store(steadyMs() + static_cast<long long>(g_wd_limit_s * 1000));
            g_wd_case.store(t.name);
        }
        try {
            t.fn();
        } catch (const std::exception& ex) {
            ++g_fail;
            std::fprintf(stderr, "  FAIL %s: exception %s\n", t.name, ex.what());
        }
        g_wd_case.store(nullptr);
        // arch024 M8: a violation on an HTTP thread may be turned into a 500 by the handler: count them, not only throws
        if (EngineThread::violations() - ov0 != static_cast<std::uint64_t>(g_owner_expected - oe0)) {
            ++g_fail;
            std::fprintf(stderr, "  FAIL %s: %llu owner check violation(s), %d expected\n", t.name,
                         static_cast<unsigned long long>(EngineThread::violations() - ov0), g_owner_expected - oe0);
        }
        std::printf("%-18s %s (%d checks, %.1f s)\n", t.name, g_fail == f0 ? "ok" : "FAILED", g_pass - p0 + g_fail - f0,
                    nowSeconds() - t0);
        std::fflush(stdout);
    }
    std::printf("server tests: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("server tests: owner check violations %llu (%d caused on purpose by owner_check)\n",
                static_cast<unsigned long long>(EngineThread::violations()), g_owner_expected);
    Log::setHook(nullptr, nullptr);
    if (g_pass + g_fail == 0) {
        std::printf("server tests: 0 checks ran: refusing to report success\n");
        return 2;
    }
    return g_fail ? 1 : 0;
}
