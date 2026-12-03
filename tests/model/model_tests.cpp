// Host-only unit tests of the model library (no GPU work): architecture
// whitelist, load-time hyper-parameter / tensor shape validation, tune buckets, GEMV tables, draft-count cost model, n-gram drafter, per-slot
// draft allocation (cycle cost, slot acceptance, allocDrafts).
// SPDX-License-Identifier: Apache-2.0

#include "../kernels/kt_ggemv_widths.h"  // v0251-a6port: the ggemv bench width table
#include "../test_env.h"
#include "../test_check.h"
#include "config/env_snapshot.h"
#include "whirl/device_profile.h"
#include "whirl/dflash_policy.h"
#include "whirl/dump.h"
#include "model/exec_dump.h"  // arch025-lane2 N3: execDump moved out of whirl/dump.h
#include "whirl/gguf.h"
#include "whirl/kernels_abi.h"
#include "whirl/kv_layout.h"
#include "whirl/model.h"
#include "device/null_backend.h"
#include "model/qwen35/weight_loader.h"
#include "model/arch_registry.h"  // arch025-M5
#include "model/qwen35/arch_names.h"  // arch025-lane2 leg 5
#include "platform/paths.h"  // v0251-a3key testTuneCacheKey: the tune cache read paths
#include "whirl/common.h"  // widen / narrow (bug-envpaths child test)
#include "whirl/gpu_select.h"  // arch025-surv testLockGpuAbandoned
#include "model/device_lock.h"  // arch025-surv testLockGpuAbandoned
#include "platform/proc.h"  // arch025-surv testLockGpuAbandoned
#include "model/tune_cache.h"         // PATH-256 P2 testTuneCache*
#include "model/qwen35/tune_table.h"  // PATH-256 P2 (applyTuneText on a tune5 file)
#include "platform/path_budget.h"     // PATH-256 P2
#include "platform/paths.h"           // PATH-256 P2 (tune5Name)

#include <algorithm>
#include <chrono>
#include <thread>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <fstream>
#include <functional>
#include <format>
#include <iterator>
#include <regex>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace whirl;
namespace q = whirl::qwen35;

namespace {

using whirl::test::check;  // message form: "FAIL: <what>" (tests/test_check.h)
using whirl::test::g_fail;
using whirl::test::g_pass;
// CHECK / CHECK_EQ / the counters: tests/test_check.h (arch025 N16)


// Minimal GGUF v3 image builder.
struct GgufImage {
    std::vector<std::uint8_t> b;
    std::uint64_t n_kv = 0;
    std::vector<std::uint8_t> kv;
    void u32(std::vector<std::uint8_t>& v, std::uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>(x >> (8 * i)));
    }
    void u64(std::vector<std::uint8_t>& v, std::uint64_t x) {
        for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>(x >> (8 * i)));
    }
    void str(std::vector<std::uint8_t>& v, const std::string& s) {
        u64(v, s.size());
        v.insert(v.end(), s.begin(), s.end());
    }
    void kvString(const std::string& k, const std::string& val) {
        str(kv, k);
        u32(kv, 8);
        str(kv, val);
        ++n_kv;
    }
    void kvU32(const std::string& k, std::uint32_t val) {
        str(kv, k);
        u32(kv, 4);
        u32(kv, val);
        ++n_kv;
    }
    void kvF32(const std::string& k, float val) {
        str(kv, k);
        u32(kv, 6);
        std::uint32_t bits;
        std::memcpy(&bits, &val, 4);
        u32(kv, bits);
        ++n_kv;
    }
    void kvI32Array(const std::string& k, const std::vector<std::int32_t>& vals) {
        str(kv, k);
        u32(kv, 9);  // array
        u32(kv, 5);  // of i32
        u64(kv, vals.size());
        for (std::int32_t v : vals) u32(kv, static_cast<std::uint32_t>(v));
        ++n_kv;
    }
    // FIX-DFL: a tensor of up to 4 dimensions (type f32 = 0 by default, nbytes of payload)
    void tensorN(const std::string& name, const std::vector<std::uint64_t>& ne, std::uint32_t type = 0, std::uint64_t nbytes = 0) {
        str(ti, name);
        u32(ti, static_cast<std::uint32_t>(ne.size()));
        for (std::uint64_t x : ne) u64(ti, x);
        u32(ti, type);
        u64(ti, 0);
        ++n_t;
        data_bytes = std::max(data_bytes, nbytes);
    }
    // v0252-dspine-p1: a tensor at its own offset (32-byte aligned, back to back), so every tensor has its own bytes
    std::uint64_t next_off = 0;
    void tensorPacked(const std::string& name, const std::vector<std::uint64_t>& ne, std::uint32_t type, std::uint64_t nbytes) {
        str(ti, name);
        u32(ti, static_cast<std::uint32_t>(ne.size()));
        for (std::uint64_t x : ne) u64(ti, x);
        u32(ti, type);
        u64(ti, next_off);
        ++n_t;
        next_off += (nbytes + 31) / 32 * 32;
        data_bytes = std::max(data_bytes, next_off);
    }
    // tensor infos only (an unknown type: no payload needed, shapes still readable)
    std::uint64_t n_t = 0;
    std::vector<std::uint8_t> ti;
    // a known type needs its payload inside the file: data_bytes zero bytes follow the header
    // (every tensor at offset 0; only the bounds are checked by File::parse)
    std::uint64_t data_bytes = 0;
    void tensor(const std::string& name, std::uint64_t ne0, std::uint64_t ne1, std::uint32_t type = 1000, std::uint64_t nbytes = 0) {
        str(ti, name);
        u32(ti, 2);
        u64(ti, ne0);
        u64(ti, ne1);
        u32(ti, type);  // 1000: unknown type
        u64(ti, 0);
        ++n_t;
        data_bytes = std::max(data_bytes, nbytes);
    }
    std::vector<std::uint8_t> build() {
        std::vector<std::uint8_t> out;
        u32(out, 0x46554747);  // "GGUF"
        u32(out, 3);
        u64(out, n_t);  // tensors
        u64(out, n_kv);
        out.insert(out.end(), kv.begin(), kv.end());
        out.insert(out.end(), ti.begin(), ti.end());
        while (out.size() % 32) out.push_back(0);
        out.insert(out.end(), data_bytes, 0);
        return out;
    }
};

void testArchWhitelist() {
    for (const char* arch : {"llama", "qwen3", "qwen2", "gemma3", "deepseek2"}) {
        GgufImage g;
        g.kvString("general.architecture", arch);
        g.kvU32(std::string(arch) + ".block_count", 4);
        const std::vector<std::uint8_t> img = g.build();
        const gguf::File f = gguf::File::parse(img);
        bool rejected = false;
        try {
            (void)q::Config::fromGguf(f);
        } catch (const q::ModelError& e) {
            rejected = e.code() == "UnsupportedArch";
        }
        check(rejected, (std::string("UnsupportedArch for ") + arch).c_str());
    }
    {
        // qwen35 passes the whitelist (then fails on the missing tensor)
        GgufImage g;
        g.kvString("general.architecture", "qwen35");
        g.kvU32("qwen35.block_count", 4);
        const std::vector<std::uint8_t> img = g.build();
        const gguf::File f = gguf::File::parse(img);
        std::string code;
        try {
            (void)q::Config::fromGguf(f);
        } catch (const q::ModelError& e) {
            code = e.code();
        }
        check(code == "MissingTensor", "qwen35 accepted by the whitelist");
    }
}

// Tiny synthetic qwen35 / qwen35moe model (all f32, zero payload) for the
// load-time validation (review SR-1 N1): hyper-parameters and tensor shapes.
struct TinyModel {
    bool moe = false;
    std::map<std::string, std::uint64_t> hp = {
        {"block_count", 3},  // 2 trunk layers (0: DeltaNet, 1: attention) + 1 MTP block
        {"nextn_predict_layers", 1},
        {"embedding_length", 256},
        {"feed_forward_length", 256},
        {"attention.head_count", 2},
        {"attention.head_count_kv", 1},
        {"attention.key_length", 32},
        {"attention.value_length", 32},
        {"rope.dimension_count", 16},
        {"full_attention_interval", 2},
        {"ssm.conv_kernel", 4},
        {"ssm.state_size", 128},  // the only state width the DeltaNet kernels implement
        {"ssm.group_count", 1},
        {"ssm.time_step_rank", 2},
        {"ssm.inner_size", 256},  // headV 128
    };
    std::uint64_t vocab = 16;
    // tensor name -> ne (overrides / removals applied by the tests)
    std::map<std::string, std::vector<std::uint64_t>> tensors;
    std::map<std::string, std::uint32_t> types;  // default f32

    std::uint64_t H(const char* k) const { return hp.at(k); }

    void makeTensors() {
        tensors.clear();
        const std::uint64_t E = H("embedding_length"), F = moe ? H("expert_shared_feed_forward_length") : H("feed_forward_length");
        const std::uint64_t HD = H("attention.key_length"), NH = H("attention.head_count"), NKV = H("attention.head_count_kv");
        const std::uint64_t DS = H("ssm.state_size"), NK = H("ssm.group_count"), NV = H("ssm.time_step_rank"), DI = H("ssm.inner_size");
        const std::uint64_t CH = 2 * NK * DS + DI;
        const std::uint64_t n_all = H("block_count"), n_layer = n_all - H("nextn_predict_layers");
        tensors["token_embd.weight"] = {E, vocab};
        tensors["output.weight"] = {E, vocab};
        tensors["output_norm.weight"] = {E};
        auto bn = [](std::uint64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
        auto ffn = [&](std::uint64_t l) {
            if (moe) {
                const std::uint64_t FE = H("expert_feed_forward_length"), NE = H("expert_count");
                tensors[bn(l, "ffn_gate_shexp.weight")] = {E, F};
                tensors[bn(l, "ffn_up_shexp.weight")] = {E, F};
                tensors[bn(l, "ffn_down_shexp.weight")] = {F, E};
                tensors[bn(l, "ffn_gate_inp.weight")] = {E, NE};
                tensors[bn(l, "ffn_gate_inp_shexp.weight")] = {E};
                tensors[bn(l, "ffn_gate_exps.weight")] = {E, FE, NE};
                tensors[bn(l, "ffn_up_exps.weight")] = {E, FE, NE};
                tensors[bn(l, "ffn_down_exps.weight")] = {FE, E, NE};
            } else {
                tensors[bn(l, "ffn_gate.weight")] = {E, F};
                tensors[bn(l, "ffn_up.weight")] = {E, F};
                tensors[bn(l, "ffn_down.weight")] = {F, E};
            }
        };
        auto attn = [&](std::uint64_t l) {
            tensors[bn(l, "attn_q.weight")] = {E, 2 * NH * HD};
            tensors[bn(l, "attn_k.weight")] = {E, NKV * HD};
            tensors[bn(l, "attn_v.weight")] = {E, NKV * HD};
            tensors[bn(l, "attn_output.weight")] = {NH * HD, E};
            tensors[bn(l, "attn_q_norm.weight")] = {HD};
            tensors[bn(l, "attn_k_norm.weight")] = {HD};
        };
        for (std::uint64_t l = 0; l < n_layer; ++l) {
            tensors[bn(l, "attn_norm.weight")] = {E};
            tensors[bn(l, "post_attention_norm.weight")] = {E};
            ffn(l);
            if ((l + 1) % H("full_attention_interval") == 0) {
                attn(l);
            } else {
                tensors[bn(l, "attn_qkv.weight")] = {E, CH};
                tensors[bn(l, "attn_gate.weight")] = {E, DI};
                tensors[bn(l, "ssm_beta.weight")] = {E, NV};
                tensors[bn(l, "ssm_alpha.weight")] = {E, NV};
                tensors[bn(l, "ssm_out.weight")] = {DI, E};
                tensors[bn(l, "ssm_conv1d.weight")] = {H("ssm.conv_kernel"), CH};
                tensors[bn(l, "ssm_dt.bias")] = {NV};
                tensors[bn(l, "ssm_a")] = {NV};
                tensors[bn(l, "ssm_norm.weight")] = {DI / NV};
            }
        }
        for (std::uint64_t l = n_layer; l < n_all; ++l) {
            attn(l);
            tensors[bn(l, "attn_norm.weight")] = {E};
            tensors[bn(l, "post_attention_norm.weight")] = {E};
            ffn(l);
            tensors[bn(l, "nextn.eh_proj.weight")] = {2 * E, E};
            tensors[bn(l, "nextn.enorm.weight")] = {E};
            tensors[bn(l, "nextn.hnorm.weight")] = {E};
            tensors[bn(l, "nextn.shared_head_norm.weight")] = {E};
        }
    }

    TinyModel(bool is_moe = false) : moe(is_moe) {
        if (moe) {
            hp["expert_count"] = 4;
            hp["expert_used_count"] = 2;
            hp["expert_feed_forward_length"] = 256;
            hp["expert_shared_feed_forward_length"] = 256;
            hp.erase("feed_forward_length");
        }
        makeTensors();
    }

    std::vector<std::uint8_t> build() const {
        GgufImage g;
        const std::string arch = moe ? "qwen35moe" : "qwen35";
        g.kvString("general.architecture", arch);
        for (const auto& [k, v] : hp) g.kvU32(arch + "." + k, static_cast<std::uint32_t>(v));
        auto kvF32 = [&](const std::string& k, float v) {
            g.str(g.kv, k);
            g.u32(g.kv, 6);
            std::uint32_t bits;
            std::memcpy(&bits, &v, 4);
            g.u32(g.kv, bits);
            ++g.n_kv;
        };
        kvF32(arch + ".rope.freq_base", 1e7f);
        kvF32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
        std::vector<std::uint8_t> out;
        g.u32(out, 0x46554747);
        g.u32(out, 3);
        g.u64(out, tensors.size());
        g.u64(out, g.n_kv);
        out.insert(out.end(), g.kv.begin(), g.kv.end());
        std::uint64_t off = 0;
        for (const auto& [name, ne] : tensors) {
            g.str(out, name);
            g.u32(out, static_cast<std::uint32_t>(ne.size()));
            std::uint64_t n = 1;
            for (std::uint64_t d : ne) g.u64(out, d), n *= d;
            const auto it = types.find(name);
            g.u32(out, it == types.end() ? 0 : it->second);
            g.u64(out, off);
            off += (n * 4 + 31) / 32 * 32;
        }
        while (out.size() % 32) out.push_back(0);
        out.resize(out.size() + off, 0);
        return out;
    }
};

// error code of Config::fromGguf + validateTensors on the image, "" if accepted
std::string loadCheck(const std::vector<std::uint8_t>& img, std::string* detail = nullptr) {
    try {
        const gguf::File f = gguf::File::parse(img);
        const q::Config cfg = q::Config::fromGguf(f);
        cfg.validateTensors(f);
    } catch (const q::ModelError& e) {
        if (detail) *detail = e.what();
        return e.code();
    } catch (const std::exception& e) {
        if (detail) *detail = e.what();
        return std::string("other: ") + e.what();
    }
    return "";
}

void testLoadValidation() {
    for (bool moe : {false, true}) {
        const char* tag = moe ? " (moe)" : " (dense)";
        auto expectCode = [&](const TinyModel& m, const char* code, const char* what) {
            std::string detail;
            const std::string got = loadCheck(m.build(), &detail);
            const bool ok = got == code;
            if (!ok) std::printf("  %s%s: got '%s' (%s)\n", what, tag, got.c_str(), detail.c_str());
            check(ok, (std::string(what) + tag).c_str());
        };
        {
            const TinyModel m(moe);
            expectCode(m, "", "tiny valid model accepted");
            const std::vector<std::uint8_t> img = m.build();
            const gguf::File f = gguf::File::parse(img);
            const q::Config c = q::Config::fromGguf(f);
            check(c.n_layer == 2 && c.n_nextn == 1 && c.n_vocab == 16 && c.head_dim == 32 && c.moe == moe, (std::string("tiny config values") + tag).c_str());
        }
        {
            TinyModel m(moe);  // no MTP block, no output.weight (tied embeddings)
            m.hp["nextn_predict_layers"] = 0;
            m.hp["block_count"] = 2;
            m.makeTensors();
            m.tensors.erase("output.weight");
            expectCode(m, "", "tiny model without MTP / output.weight accepted");
        }
        {
            TinyModel m(moe);
            m.hp["nextn_predict_layers"] = 3;  // == block_count: n_layer would be 0
            expectCode(m, "UnsupportedConfig", "nextn_predict_layers == block_count rejected");
            m.hp["nextn_predict_layers"] = 5;  // > block_count: n_layer would wrap to ~4e9
            expectCode(m, "UnsupportedConfig", "nextn_predict_layers > block_count rejected");
        }
        {
            TinyModel m(moe);
            m.hp["attention.key_length"] = 64;  // metadata head_dim no longer matches the tensors
            m.hp["attention.value_length"] = 64;
            expectCode(m, "UnsupportedTensorShape", "head_dim metadata vs attn tensors rejected");
        }
        {
            TinyModel m(moe);
            m.tensors["blk.1.attn_k.weight"] = {256, 64};  // one KV projection with the wrong head count / dim
            expectCode(m, "UnsupportedTensorShape", "mismatched attn_k shape rejected");
        }
        {
            TinyModel m(moe);
            m.hp["attention.key_length"] = 512;
            m.hp["attention.value_length"] = 512;
            m.makeTensors();  // consistent tensors, but head_dim beyond the kernels' 256
            expectCode(m, "UnsupportedConfig", "head_dim 512 rejected");
        }
        {
            TinyModel m(moe);
            m.hp["attention.value_length"] = 64;
            expectCode(m, "UnsupportedConfig", "value_length != key_length rejected");
        }
        {
            TinyModel m(moe);
            m.hp["attention.head_count_kv"] = 3;  // 2 % 3
            expectCode(m, "UnsupportedConfig", "head_count_kv not dividing head_count rejected");
        }
        {
            TinyModel m(moe);
            m.hp["full_attention_interval"] = 0;  // isAttn() would divide by zero
            expectCode(m, "UnsupportedConfig", "full_attention_interval 0 rejected");
        }
        {
            TinyModel m(moe);
            m.hp["ssm.conv_kernel"] = 0;  // d_conv - 1 would wrap
            expectCode(m, "UnsupportedConfig", "ssm.conv_kernel 0 rejected");
        }
        {
            // MAIN-002: shapes the DeltaNet kernels do not implement are rejected before any GPU work
            for (std::uint64_t conv : {2, 3, 5, 16}) {
                TinyModel m(moe);
                m.hp["ssm.conv_kernel"] = conv;
                m.makeTensors();
                expectCode(m, "UnsupportedConfig", ("ssm.conv_kernel " + std::to_string(conv) + " rejected").c_str());
            }
            for (std::uint64_t st : {1, 32, 64, 256}) {
                TinyModel m(moe);
                m.hp["ssm.state_size"] = st;
                m.makeTensors();
                expectCode(m, "UnsupportedConfig", ("ssm.state_size " + std::to_string(st) + " rejected").c_str());
            }
            for (std::uint64_t hv : {1, 31, 33, 255}) {
                TinyModel m(moe);
                m.hp["ssm.inner_size"] = 2 * hv;  // time_step_rank 2
                m.makeTensors();
                expectCode(m, "UnsupportedConfig", ("headV " + std::to_string(hv) + " rejected").c_str());
            }
            for (std::uint64_t hv : {32, 64, 128, 256}) {  // multiples of 32 (up to 256) are accepted
                TinyModel m(moe);
                m.hp["ssm.inner_size"] = 2 * hv;
                m.makeTensors();
                expectCode(m, "", ("headV " + std::to_string(hv) + " accepted").c_str());
            }
        }
        {
            TinyModel m(moe);
            m.hp["embedding_length"] = 100;
            m.makeTensors();
            expectCode(m, "UnsupportedConfig", "embedding_length not a multiple of 256 rejected");
        }
        {
            TinyModel m(moe);
            m.tensors["output.weight"] = {256, 17};  // vocab differs from token_embd
            expectCode(m, "UnsupportedTensorShape", "output.weight vocab mismatch rejected");
        }
        {
            TinyModel m(moe);
            m.tensors["blk.0.ssm_conv1d.weight"] = {4, 128, 2};  // extra dimension
            expectCode(m, "UnsupportedTensorShape", "extra tensor dimension rejected");
        }
        {
            TinyModel m(moe);
            m.tensors.erase("blk.0.ssm_out.weight");
            expectCode(m, "MissingTensor", "missing trunk tensor rejected");
        }
        {
            TinyModel m(moe);
            m.tensors.erase("blk.2.attn_q.weight");  // MTP block present (eh_proj) but incomplete
            expectCode(m, "MissingTensor", "missing MTP tensor rejected");
        }
        {
            TinyModel m(moe);
            m.types["blk.1.attn_q.weight"] = 12;  // q4_K with a 256-wide row is fine...
            expectCode(m, "", "q4_K tensor with matching shape accepted");
            m.types["blk.1.attn_q_norm.weight"] = 12;  // ...but a 32-wide q4_K row is not a whole block
            expectCode(m, "UnsupportedTensorType", "partial-block tensor rejected");
        }
        if (moe) {
            TinyModel m(moe);
            m.tensors["blk.0.ffn_up_exps.weight"] = {256, 256, 5};  // expert count differs
            expectCode(m, "UnsupportedTensorShape", "expert tensor shape mismatch rejected");
            TinyModel m2(moe);
            m2.hp["expert_used_count"] = 8;  // > expert_count
            expectCode(m2, "UnsupportedConfig", "expert_used_count > expert_count rejected");
        }
    }
}

// Optional: WHIRL_TEST_GGUF="a.gguf;b.gguf" runs the load-time validation on
// real model files (header + tensor directory only; no GPU, no weight reads).
void testRealFiles() {
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "WHIRL_TEST_GGUF") != 0 || buf == nullptr) return;
    std::string list(buf);
    std::free(buf);
    std::size_t p = 0;
    while (p < list.size()) {
        std::size_t e = list.find(';', p);
        if (e == std::string::npos) e = list.size();
        const std::string path = list.substr(p, e - p);
        p = e + 1;
        if (path.empty()) continue;
        std::string err;
        try {
            const gguf::File f = gguf::File::open(path);
            const q::Config c = q::Config::fromGguf(f);
            c.validateTensors(f);
            std::printf("  real file OK: %s (%s, %u layers + %u MTP, embd %u, vocab %u, %zu tensors)\n", path.c_str(), c.archName(), c.n_layer, c.n_nextn,
                        c.n_embd, c.n_vocab, f.tensors().size());
            // pre-load VRAM estimate (Model::load fit check, server auto-shrink)
            const q::LoadEstimate est = q::estimateLoad(f, c, true);
            const double g = 1024.0 * 1024.0 * 1024.0;
            std::printf("    VRAM estimate: weights %.2f GiB (embedding %s), state %.1f MiB, buffers %.2f / %.2f / %.2f GiB at batch "
                        "4096 / 2048 / 1024; KV %.1f / %.1f / %.1f KiB per token (f16 / q8v / q8h)\n",
                        est.weights / g, est.embd_on_host ? "in host memory" : "in VRAM", est.state / 1048576.0,
                        q::bufferBytes(c, 4096, est.ffs, est.max_elems) / g, q::bufferBytes(c, 2048, est.ffs, est.max_elems) / g,
                        q::bufferBytes(c, 1024, est.ffs, est.max_elems) / g, est.kv_f16 / 1024.0, est.kv_q8v / 1024.0, est.kv_q8h / 1024.0);
        } catch (const std::exception& ex) {
            err = ex.what();
            std::printf("  real file REJECTED: %s: %s\n", path.c_str(), err.c_str());
        }
        check(err.empty(), ("real file passes load validation: " + path).c_str());
    }
}

void testTables() {
    check(q::tuneBucket(1) == 3 && q::tuneBucket(32) == 3 && q::tuneBucket(33) == 4 && q::tuneBucket(128) == 2 && q::tuneBucket(512) == 0 &&
              q::tuneBucket(1024) == 10 && q::tuneBucket(1025) == 1 && q::tuneBucket(4096) == 1,
          "tuneBucket boundaries");
    const q::GemvW w = q::defaultGemvW();
    const auto t = [](gguf::GgmlType ty) { return static_cast<std::size_t>(ty); };
    check(w[t(gguf::GgmlType::q4_k)][3] == 1 && w[t(gguf::GgmlType::q4_k)][4] == 6 && w[t(gguf::GgmlType::q4_k)][8] == 5, "GEMV-W Q4_K variants");
    check(w[t(gguf::GgmlType::mxfp4)][14] == 8 && w[t(gguf::GgmlType::q8_0)][16] == 0, "GEMV-W MXFP4 / Q8_0 variants");
    check(q::defaultGemvWHead()[5] == 0 && q::defaultGemvWHead()[6] == 2, "Q6_K head variants");
    check(q::n_choices == 56 && q::gemm_cfgs.size() == 24 && q::gemms_cfgs.size() == 8, "GEMM config counts");
    check(sizeof(q::GdnSeg) == 152 && sizeof(q::GdnSegs) == 152 * 16, "GdnSeg layout");
    check(sizeof(q::GvArgs) == 3 * 8 * 3 + 5 * 4 + 4, "GvArgs layout");
    check(sizeof(q::KvArgs) == 56 && sizeof(q::RowTab) == 384 && sizeof(q::AwGroups) == 256, "KvArgs / RowTab / AwGroups layout");
}

void testDraftModel() {
    q::DraftAccept a(0.5f);
    check(a.expected(0) == 1.0f && a.expected(2) == 1.75f, "DraftAccept::expected");
    a.update(3, 1);  // draft 0 accepted, draft 1 rejected
    check(a.alpha[0] > 0.5f && a.alpha[1] < 0.5f && a.alpha[2] == 0.5f, "DraftAccept::update");
    q::DraftTiming tm;
    check(!tm.estimate(3).has_value(), "DraftTiming empty");
    tm.update(2, 10.0f);
    check(std::fabs(*tm.estimate(4) - 10.0f * (1 + 0.12f * 2)) < 1e-4f, "DraftTiming one-point prior");
    {
        // MTP-01: a single measured point far from the asked draft count never extrapolates to <= 0
        q::DraftTiming far;
        far.update(15, 20.0f);
        const std::optional<float> e1 = far.estimate(1);
        check(e1.has_value() && *e1 >= 0.25f * 20.0f - 1e-4f && *e1 > 0, "DraftTiming one-point extrapolation floored");
        check(std::fabs(*far.estimate(14) - 20.0f * (1 - 0.12f)) < 1e-4f, "DraftTiming near point unchanged");
        check(std::fabs(*far.estimate(15) - 20.0f) < 1e-6f, "DraftTiming measured point exact");
        for (std::uint32_t nd = 0; nd <= q::max_ng_drafts; ++nd) check(*far.estimate(nd) > 0, "DraftTiming estimate positive for every draft count");
    }
    {
        // mutgap: the measured time is an EMA with weight 0.2 on the new sample (t = 0.8 t + 0.2 ms; the first sample is taken as is)
        q::DraftTiming e;
        e.update(3, 10.0f);
        check(*e.estimate(3) == 10.0f, "DraftTiming: the first sample is taken as is");
        e.update(3, 20.0f);
        check(std::fabs(*e.estimate(3) - (0.8f * 10.0f + 0.2f * 20.0f)) < 1e-5f, "DraftTiming: EMA, second sample (12.0)");
        e.update(3, 30.0f);
        check(std::fabs(*e.estimate(3) - (0.8f * 12.0f + 0.2f * 30.0f)) < 1e-5f, "DraftTiming: EMA, third sample (15.6)");
        // skip_first: the first sample of every draft count is dropped, the next one starts the average
        q::DraftTiming sk;
        sk.skip_first = true;
        sk.update(2, 99.0f);
        check(!sk.estimate(2).has_value(), "DraftTiming skip_first: first sample dropped");
        sk.update(2, 10.0f);
        sk.update(2, 20.0f);
        check(std::fabs(*sk.estimate(2) - 12.0f) < 1e-5f, "DraftTiming skip_first: EMA starts at the second sample");
    }
    tm.update(6, 14.0f);
    const float e4 = *tm.estimate(4);
    check(e4 > 11.5f && e4 < 12.5f, "DraftTiming linear fit");
    q::DraftAccept hi(0.95f);
    const q::DraftAccept* accs[1] = {&hi};
    const std::uint32_t nd = q::pickDrafts(accs, tm, 8, 0, 0);
    check(nd >= 4, "pickDrafts prefers long chains at high acceptance");
}

// mutgap: NgramPolicy. observe() scores the pending proposal into the bucket of its matched length with
// DraftAccept::updateRate(n, accepted, 0.2); choose() prices a draft count with the MTP 1-draft cycle time x
// (1 + verify_slope (k - 1)) until the n-gram cycles are timed, and returns the k with the best E(k) / t(k) (0: use the MTP head).
void testNgramPolicy() {
    {
        q::NgramPolicy p;
        p.reset();
        const std::vector<std::uint32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3};  // the suffix 1 2 3 occurred at 0..2
        std::array<std::uint32_t, 4> out{};
        const q::Ngram::Match m = p.propose(h, 3, out);
        check(m.n == 4 && m.mlen == 3 && out[0] == 4 && out[1] == 5 && out[2] == 6 && out[3] == 7, "NgramPolicy::propose: continuation after the earlier occurrence");
        // outcome: 4 5 accepted, the third draft (6) missed -> bucket 0 (matched length 3 < 8): alpha 0.35 -> 0.8 * 0.35 + 0.2
        // for positions 0, 1; position 2 (the miss) 0.8 * 0.35; position 3 was not reached
        std::vector<std::uint32_t> h2 = h;
        h2.insert(h2.end(), {4, 5, 9});
        p.observe(h2);
        check(std::fabs(p.acc[0].alpha[0] - 0.48f) < 1e-6f && std::fabs(p.acc[0].alpha[1] - 0.48f) < 1e-6f &&
                  std::fabs(p.acc[0].alpha[2] - 0.28f) < 1e-6f && p.acc[0].alpha[3] == 0.35f,
              "NgramPolicy::observe: the outcome updates the bucket of the matched length (rate 0.2)");
        check(p.acc[1].alpha[0] == 0.7f && p.acc[2].alpha[0] == 0.85f, "NgramPolicy::observe: other buckets untouched");
        p.observe(h2);  // scored once only
        check(std::fabs(p.acc[0].alpha[0] - 0.48f) < 1e-6f, "NgramPolicy::observe: a proposal is scored once");
    }
    // choose(): independent reference from the definition
    const auto ref = [](float a, float slope, std::uint32_t n, float mtp_score) {
        float e = 1, pr = 1, best = mtp_score;
        std::uint32_t best_k = 0;
        for (std::uint32_t k = 1; k <= n; ++k) {
            pr *= a;
            e += pr;
            const float s = e / (100.0f * (1 + slope * static_cast<float>(k - 1)));
            if (s > best) {
                best = s;
                best_k = k;
            }
        }
        return best_k;
    };
    q::DraftTiming mtp;
    mtp.update(1, 100.0f);  // a 1-draft MTP cycle of 100 ms
    struct C {
        std::uint32_t mlen;  // bucket 0 / 1 / 2 -> prior alpha 0.35 / 0.7 / 0.85
        float a, slope;
        std::uint32_t want;  // E(k) / (100 (1 + slope (k - 1))) maximised over k = 1..4 (python)
    };
    const C cs[] = {{3, 0.35f, 0.12f, 1}, {10, 0.7f, 0.12f, 3}, {30, 0.85f, 0.12f, 4}, {3, 0.35f, 0.015f, 3}, {10, 0.7f, 0.4f, 1}};
    for (const C& c : cs) {
        q::NgramPolicy p;
        p.verify_slope = c.slope;
        p.reset();
        const std::uint32_t got = p.choose(4, c.mlen, 0.0f, mtp);
        check(got == c.want && ref(c.a, c.slope, 4, 0.0f) == c.want, "NgramPolicy::choose: draft count from the MTP-priced extra verify rows");
    }
    {
        q::NgramPolicy p;
        p.verify_slope = 0.12f;
        p.reset();
        check(p.choose(4, 10, 1.0f, mtp) == 0, "NgramPolicy::choose: a better MTP score keeps the MTP head");
        const q::DraftTiming none;
        check(p.choose(4, 10, 0.0f, none) == 0, "NgramPolicy::choose: no timing at all -> 0");
    }
}

void testDraftVocab() {
    std::vector<std::uint32_t> full(100);
    for (std::uint32_t i = 0; i < 100; ++i) full[i] = i;
    std::uint32_t added = 7;
    const std::vector<std::uint32_t> req = {99, 0, 50};
    check(q::draftVocabIds(full, 100, req, &added) == full && added == 0, "draft vocab: the full vocabulary is the identity map");
    const std::vector<std::uint32_t> sub = {3, 10, 42}, req2 = {99, 0, 10, 99, 150};
    const auto s = q::draftVocabIds(sub, 100, req2, &added);
    check(s == std::vector<std::uint32_t>{0, 3, 10, 42, 99} && added == 2, "draft vocab: missing special ids added (sorted, out of range ignored)");
    check(s[2] == 10 && s[4] == 99, "draft vocab: map[row] = token id");
    bool threw = false;
    try {
        q::draftVocabIds(std::vector<std::uint32_t>{5, 3}, 100, {});
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "draft vocab: ids not ascending are rejected");
    threw = false;
    try {
        q::draftVocabIds(std::vector<std::uint32_t>{1, 100}, 100, {});
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "draft vocab: an id >= rows is rejected");
    const std::string d48 = (std::filesystem::path("D") / "draft_vocab" / "subset_48k.bin").string();
    check(!q::draftVocabFile("off", "D") && !q::draftVocabFile("150000", "D") && q::draftVocabFile("48k", "D") == d48 &&
              q::draftVocabFile("x/y.bin", "D") == std::string("x/y.bin"),
          "draft vocab: WHIRL_DRAFT_VOCAB values (off, N, 48k, path)");
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "whirl_draft_vocab_test.bin";
    {
        std::ofstream f(tmp, std::ios::binary);
        for (std::uint32_t v : s) {
            const unsigned char b[4] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
                                        static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
            f.write(reinterpret_cast<const char*>(b), 4);
        }
    }
    check(q::readDraftVocab(tmp.string()) == s, "draft vocab: file round trip (uint32 little-endian)");
    std::filesystem::remove(tmp);
    using DK = q::DraftVocabChoice::Kind;
    const q::DraftVocabChoice c0 = q::draftVocabChoice(std::nullopt, "D");
    check(c0.kind == DK::embedded_64k && c0.by_default, "draft vocab: unset = embedded 64k by default");
    const q::DraftVocabChoice c64 = q::draftVocabChoice(std::string("64k"), "D");
    check(c64.kind == DK::embedded_64k && !c64.by_default, "draft vocab: 64k = embedded, explicit");
    check(q::draftVocabChoice(std::string("off"), "D").kind == DK::full && q::draftVocabChoice(std::string("0"), "D").kind == DK::full,
          "draft vocab: off / 0 = full head");
    const q::DraftVocabChoice c48 = q::draftVocabChoice(std::string("48k"), "D");
    const q::DraftVocabChoice cn = q::draftVocabChoice(std::string("150000"), "D");
    check(c48.kind == DK::file && c48.file == d48 && cn.kind == DK::first_n && cn.n == 150000,
          "draft vocab: 48k = file next to the exe, N = first N rows");
    check(q::draftVocabDefaultFits(false, 248320) && !q::draftVocabDefaultFits(true, 248320) &&
              !q::draftVocabDefaultFits(false, 151936),
          "draft vocab: default only for dense qwen35 with the 248320-token vocabulary");
    // v0252-n2 (N1): the front ends' default decision with each family's profile row: MoE (Ornith) takes the embedded
    // subset on the R9700 (v0252-n2) and on the 8060S (v0252-8sdraft, PLAN V1-58); dense takes it on both
    {
        namespace dv = whirl::device;
        const bool r97 = dv::profile(whirl::hip::Arch::gfx1201).draft64k_moe, s8 = dv::profile(whirl::hip::Arch::gfx1151).draft64k_moe;
        check(q::draftVocabGate(c0, true, 248320, true, r97) == q::DraftVocabGate::subset &&
                  q::draftVocabGate(c0, true, 248320, true, s8) == q::DraftVocabGate::subset &&
                  q::draftVocabGate(c0, false, 248320, true, r97) == q::DraftVocabGate::subset &&
                  q::draftVocabGate(c0, false, 248320, true, s8) == q::DraftVocabGate::subset,
              "draft vocab: MoE default subset on gfx1201 and gfx1151, dense on both (v0252-n2, v0252-8sdraft)");
    }
    const std::vector<std::uint32_t> e64 = q::embeddedDraftVocab64k();
    bool asc = e64.size() == 65536;
    for (std::size_t i = 1; asc && i < e64.size(); ++i) asc = e64[i - 1] < e64[i];
    check(asc && e64.back() < 248320 && e64.front() == 0 && std::find(e64.begin(), e64.end(), 248044u) != e64.end(),
          "draft vocab: embedded 64k subset (65536 ascending ids < 248320, specials included)");
}

// FIX-DFL (FR-DFL P2-1): the drafter trunk of dflashImage (5 layers, 4 heads / 2 KV heads of 16, FFN 96,
// conv K 2 / group 16), every tensor f32 with its payload. g_trunk_edit (tests only) replaces one tensor's
// shape / type, or drops it, to build malformed drafters.
struct TrunkEdit {
    std::string name;
    std::vector<std::uint64_t> ne;  // empty: keep the shape
    std::uint32_t type = 0;
    bool drop = false;
};
const TrunkEdit* g_trunk_edit = nullptr;
void addDFlashTrunk(GgufImage& g, std::uint32_t embd, std::uint32_t rank) {
    const std::uint64_t E = embd, HD = 16, QW = 4 * HD, KW = 2 * HD, F = 96, K = 2, DS = 2 * K * (E / 16);
    auto add = [&](const std::string& name, std::vector<std::uint64_t> ne) {
        std::uint32_t ty = 0;
        if (g_trunk_edit && g_trunk_edit->name == name) {
            if (g_trunk_edit->drop) return;
            if (!g_trunk_edit->ne.empty()) ne = g_trunk_edit->ne;
            ty = g_trunk_edit->type;
        }
        std::uint64_t n = 1;
        for (std::uint64_t x : ne) n *= x;
        g.tensorN(name, ne, ty, ty == 0 ? 4 * n : ty == 1 ? 2 * n : ty == 8 ? n / 32 * 34 : 0);
    };
    add("enc.output_norm.weight", {E});
    add("output_norm.weight", {E});
    add("selector_hidden.weight", {E, rank});
    for (int il = 0; il < 5; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        add(b + "attn_norm.weight", {E});
        add(b + "ffn_norm.weight", {E});
        add(b + "attn_q_norm.weight", {HD});
        add(b + "attn_k_norm.weight", {HD});
        add(b + "attn_q.weight", {E, QW});
        add(b + "attn_k.weight", {E, KW});
        add(b + "attn_v.weight", {E, KW});
        add(b + "attn_output.weight", {QW, E});
        add(b + "ffn_gate.weight", {E, F});
        add(b + "ffn_up.weight", {E, F});
        add(b + "ffn_down.weight", {F, E});
        add(b + "attn_conv_proj.weight", {E, DS});
        add(b + "ffn_conv_proj.weight", {E, DS});
        add(b + "attn_conv_base", {E, K, 2});
        add(b + "ffn_conv_base", {E, K, 2});
    }
}

void testDraftWindowArg() {
    check(q::draftWindowArg(0, 65536) == 0, "draft window: W = 0 is off");
    check(q::draftWindowArg(8192, 65536) == (128 | 64 << 16), "draft window: W / 64 | threshold / 1024 << 16");
    check(q::draftWindowArg(100, 0) == 2, "draft window: W rounded up to 64");
    check((q::draftWindowArg(1u << 30, 1u << 30) & 0xffff) == 0xffff && (q::draftWindowArg(1u << 30, 1u << 30) >> 16) == 0x7fff,
          "draft window: fields clamped");
}

// DFlash2 drafter metadata (arch "dflash"): parsing and the checks against the target
// sel_ty: ggml type id of the two selector codebooks (0 f32, 1 f16, 8 Q8_0, 12 Q4_K, ...), sel_ty2 the successor's
// (-1: same as sel_ty); rank 8 for f32 / f16, 256 otherwise (one block row for every block size up to 256)
std::uint64_t selRowBytes(std::uint32_t ty, std::uint32_t rank) {
    switch (ty) {
        case 0: return rank * 4ull;
        case 1: return rank * 2ull;
        case 8: return rank / 32 * 34ull;
        case 12: return rank / 256 * 144ull;
        case 14: return rank / 256 * 210ull;
        default: return 0;
    }
}
GgufImage dflashImage(std::uint32_t embd, std::uint32_t vocab, bool mask = true, const char* arch = "dflash", std::uint32_t sel_ty = 0,
                      int sel_ty2 = -1) {
    GgufImage g;
    const std::string a = arch;
    g.kvString("general.architecture", a);
    g.kvU32(a + ".block_count", 5);
    g.kvU32(a + ".embedding_length", embd);
    g.kvU32(a + ".feed_forward_length", 96);
    g.kvU32(a + ".attention.head_count", 4);
    g.kvU32(a + ".attention.head_count_kv", 2);
    g.kvU32(a + ".attention.key_length", 16);
    g.kvF32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
    g.kvF32(a + ".rope.freq_base", 1e7f);
    g.kvU32(a + ".block_size", 8);
    g.kvU32(a + ".conv_kernel_size", 2);
    g.kvU32(a + ".conv_group_size", 16);
    const std::uint32_t ty2 = sel_ty2 < 0 ? sel_ty : static_cast<std::uint32_t>(sel_ty2);
    const std::uint32_t rank = (sel_ty <= 1 && ty2 <= 1) ? 8 : 256;
    g.kvU32(a + ".selector_rank", rank);
    g.kvU32(a + ".selector_top_k", 4);
    g.kvU32(a + ".attention.sliding_window", 2048);
    g.kvI32Array(a + ".target_layers", {2, 4, 6});
    if (mask) g.kvU32("tokenizer.ggml.mask_token_id", 95);
    if (g_trunk_edit && g_trunk_edit->name == "fc.weight") {  // FR-DFL P3-7: fc of another type (bytes by ggml type)
        const std::uint32_t ty = g_trunk_edit->type;
        const std::uint64_t n = 3ull * embd * embd;
        g.tensor("fc.weight", 3ull * embd, embd, ty, ty == 39 ? n / 32 * 17 : ty == 8 ? n / 32 * 34 : ty == 1 ? 2 * n : 0);
    } else {
        g.tensor("fc.weight", 3ull * embd, embd, 0, 3ull * embd * embd * 4);
    }
    addDFlashTrunk(g, embd, rank);
    g.tensor("selector_predecessor.weight", rank, vocab, sel_ty, selRowBytes(sel_ty, rank) * vocab);
    g.tensor("selector_successor.weight", rank, vocab, ty2, selRowBytes(ty2, rank) * vocab);
    return g;
}

// FIX-K97 (FR-K97 P2-3): gemmr_moe* step k by 64 with no tail; the host gate (ops::chooseMoe's gemmr rule) refuses other E / F
void testGemmrMoeShape() {
    namespace wk = whirl::kernels;
    check(wk::kGemmrMoeBk == 64, "gemmr_moe shape: k step 64");
    check(wk::gemmrMoeShapeOk(2048, 512), "gemmr_moe shape: Ornith 35B-A3B (E 2048, F 512) accepted");
    check(wk::gemmrMoeShapeOk(64, 64), "gemmr_moe shape: one k step accepted");
    check(!wk::gemmrMoeShapeOk(2048 + 32, 512), "gemmr_moe shape: E % 64 = 32 refused");
    check(!wk::gemmrMoeShapeOk(2048, 512 + 32), "gemmr_moe shape: F % 64 = 32 refused (down BK 64)");
    check(!wk::gemmrMoeShapeOk(2048, 520), "gemmr_moe shape: F % 64 = 8 refused");
    check(!wk::gemmrMoeShapeOk(0, 512) && !wk::gemmrMoeShapeOk(2048, 0), "gemmr_moe shape: empty refused");
    static_assert(wk::gemmrMoeShapeOk(4096, 1536), "constexpr");
}

void testDFlashConfig() {
    q::Config t;
    t.n_embd = 64;
    t.n_layer = 8;
    t.n_vocab = 100;
    const auto img = dflashImage(64, 100).build();
    const gguf::File f = gguf::File::parse(img);
    const q::DFlashConfig c = q::DFlashConfig::fromGguf(f);
    check(c.n_layer == 5 && c.n_embd == 64 && c.n_head == 4 && c.n_head_kv == 2 && c.head_dim == 16 && c.n_ff == 96 && c.block == 8 &&
              c.conv_k == 2 && c.conv_group == 16 && c.sel_rank == 8 && c.sel_topk == 4 && c.window == 2048 && c.mask_id == 95 &&
              c.target_layers == std::vector<std::uint32_t>{2, 4, 6} && std::fabs(c.rope_base - 1e7f) < 1.0f,
          "DFlash2 config: metadata");
    bool ok = true;
    try {
        c.validate(t, f);
    } catch (const q::ModelError&) {
        ok = false;
    }
    check(ok, "DFlash2 config: fits the target");
    auto code = [](const std::function<void()>& fn) {
        try {
            fn();
        } catch (const q::ModelError& e) {
            return e.code();
        }
        return std::string();
    };
    q::Config t2 = t;
    t2.n_embd = 128;
    check(code([&] { c.validate(t2, f); }) == "DraftModelMismatch", "DFlash2 config: hidden size mismatch rejected");
    q::Config t3 = t;
    t3.n_layer = 4;
    check(code([&] { c.validate(t3, f); }) == "DraftModelMismatch", "DFlash2 config: target layer beyond the target rejected");
    q::Config t4 = t;
    t4.n_vocab = 200;
    check(code([&] { c.validate(t4, f); }) == "DraftModelMismatch", "DFlash2 config: vocabulary mismatch rejected");
    const auto img_arch = dflashImage(64, 100, true, "qwen35").build();
    check(code([&] { (void)q::DFlashConfig::fromGguf(gguf::File::parse(img_arch)); }) == "UnsupportedArch", "DFlash2 config: arch whitelist");
    const auto img_mask = dflashImage(64, 100, false).build();
    check(code([&] { (void)q::DFlashConfig::fromGguf(gguf::File::parse(img_mask)); }) == "MissingKey", "DFlash2 config: mask token required");
    // kernel limits (C-52): attention keys = window (2048 without one) + block, head_dim, selector top-k
    auto limited = [&](auto edit) {
        q::DFlashConfig c2 = c;
        edit(c2);
        return code([&] { c2.validate(t, f); });
    };
    check(limited([](q::DFlashConfig& x) { x.window = 4096, x.block = 16; }).empty(), "DFlash2 config: Ornith's window 4096 + block 16 accepted");
    check(limited([](q::DFlashConfig& x) { x.window = 0; }).empty(), "DFlash2 config: no window (ring 2048) accepted");
    check(limited([](q::DFlashConfig& x) { x.window = whirl::kernels::kDFlashMaxKeys - 8; }).empty(),
          "DFlash2 config: window + block == the attention limit accepted");
    check(limited([](q::DFlashConfig& x) { x.window = whirl::kernels::kDFlashMaxKeys - 7; }) == "DraftModelMismatch",
          "DFlash2 config: window + block past the attention limit rejected");
    check(limited([](q::DFlashConfig& x) { x.head_dim = 512; }) == "DraftModelMismatch", "DFlash2 config: head_dim > 256 rejected");
    check(limited([](q::DFlashConfig& x) { x.sel_topk = 32; }) == "DraftModelMismatch", "DFlash2 config: selector top-k > 16 rejected");
    bool msg = false;
    try {
        q::DFlashConfig c2 = c;
        c2.window = 70000;
        c2.validate(t, f);
    } catch (const q::ModelError& e) {
        const std::string w = e.what();
        msg = w.find("70008") != std::string::npos && w.find(std::to_string(whirl::kernels::kDFlashMaxKeys)) != std::string::npos;
    }
    check(msg, "DFlash2 config: the refusal names the keys needed and the limit");
    // FIX-K97 (FR-K97 P2-1): dflash_lattice decodes f32 or Q8_0 codebooks with one type flag and one row size
    auto sel = [&](std::uint32_t ty, int ty2) {
        const auto im = dflashImage(64, 100, true, "dflash", ty, ty2).build();
        const gguf::File fs = gguf::File::parse(im);
        const q::DFlashConfig cs = q::DFlashConfig::fromGguf(fs);
        std::string what;
        const std::string cd = code([&] {
            try {
                cs.validate(t, fs);
            } catch (const q::ModelError& e) {
                what = e.what();
                throw;
            }
        });
        return std::make_pair(cd, what);
    };
    check(sel(0, -1).first.empty(), "DFlash2 config: f32 selector codebooks accepted");
    check(sel(8, -1).first.empty(), "DFlash2 config: Q8_0 selector codebooks accepted");
    const auto f16 = sel(1, -1);
    check(f16.first == "DraftModelMismatch" && f16.second.find("f32 or both Q8_0") != std::string::npos,
          "DFlash2 config: f16 selector codebooks rejected (" + f16.second + ")");
    check(sel(12, -1).first == "DraftModelMismatch", "DFlash2 config: Q4_K selector codebooks rejected");
    check(sel(14, -1).first == "DraftModelMismatch", "DFlash2 config: Q6_K selector codebooks rejected");
    check(sel(8, 0).first == "DraftModelMismatch", "DFlash2 config: Q8_0 predecessor + f32 successor rejected");
    check(sel(0, 8).first == "DraftModelMismatch", "DFlash2 config: f32 predecessor + Q8_0 successor rejected");
    check(sel(0, 1).first == "DraftModelMismatch", "DFlash2 config: f32 predecessor + f16 successor rejected");
}

// a target header (qwen35 / qwen35moe) for dflashIncompatible: metadata + token_embd only
GgufImage targetImage(const char* arch, std::uint32_t embd, std::uint32_t vocab, std::uint32_t layers) {
    GgufImage g;
    const std::string a = arch;
    const bool moe = a == "qwen35moe";
    g.kvString("general.architecture", a);
    g.kvU32(a + ".block_count", layers + 1);
    g.kvU32(a + ".nextn_predict_layers", 1);
    g.kvU32(a + ".embedding_length", embd);
    if (moe) {
        g.kvU32(a + ".expert_feed_forward_length", 256);  // kg3 load hardening: 256..65536
        g.kvU32(a + ".expert_count", 8);
        g.kvU32(a + ".expert_used_count", 2);
    } else {
        g.kvU32(a + ".feed_forward_length", 128);
    }
    g.kvU32(a + ".attention.head_count", 4);
    g.kvU32(a + ".attention.head_count_kv", 2);
    g.kvU32(a + ".attention.key_length", 32);  // kg3 load hardening: 32..256
    g.kvU32(a + ".rope.dimension_count", 32);
    g.kvF32(a + ".rope.freq_base", 1e7f);
    g.kvF32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
    g.kvU32(a + ".ssm.conv_kernel", 4);
    g.kvU32(a + ".ssm.state_size", 128);  // fix-review2 GDN-CFG: state 128 and headV (inner/rank) a multiple of 32
    g.kvU32(a + ".ssm.group_count", 2);
    g.kvU32(a + ".ssm.time_step_rank", 4);
    g.kvU32(a + ".ssm.inner_size", 512);
    g.tensor("token_embd.weight", embd, vocab);
    return g;
}

// FIX-DFL (FR-DFL P2-1): every drafter tensor must match the metadata (the forward sizes its scratch from
// the metadata and matmul writes w.nrows outputs: a larger tensor wrote past the scratch on the GPU)
void testDFlashTensors() {
    q::Config t;
    t.n_embd = 64;
    t.n_layer = 8;
    t.n_vocab = 100;
    auto why = [&](const TrunkEdit& e) {
        g_trunk_edit = &e;
        const auto img = dflashImage(64, 100).build();
        g_trunk_edit = nullptr;
        try {
            const gguf::File f = gguf::File::parse(img);
            q::DFlashConfig::fromGguf(f).validate(t, f);
        } catch (const q::ModelError& ex) {
            return ex.code() + ": " + ex.what();
        } catch (const std::exception& ex) {
            return std::string("other: ") + ex.what();
        }
        return std::string();
    };
    auto rejected = [&](const TrunkEdit& e, const char* what) {
        const std::string w = why(e);
        check(w.rfind("DraftModelMismatch", 0) == 0, std::string("DFlash2 tensors: ") + what + " rejected (" + w + ")");
    };
    check(why(TrunkEdit{}).empty(), "DFlash2 tensors: the well-formed drafter accepted (" + why(TrunkEdit{}) + ")");
    const std::uint64_t E = 64, DS = 2 * 2 * (64 / 16);
    rejected({"blk.0.attn_q.weight", {E, 80}}, "attn_q with more rows than n_head x head_dim");
    rejected({"blk.2.attn_k.weight", {E, 48}}, "attn_k with more rows than n_head_kv x head_dim");
    rejected({"blk.4.attn_v.weight", {E, 16}}, "attn_v with fewer rows");
    rejected({"blk.1.attn_output.weight", {E / 2, E}}, "attn_output with fewer columns than n_head x head_dim");
    rejected({"blk.0.ffn_up.weight", {E, 128}}, "ffn_up with more rows than feed_forward_length");
    rejected({"blk.3.ffn_gate.weight", {E, 128}}, "ffn_gate with more rows than feed_forward_length");
    rejected({"blk.2.ffn_down.weight", {128, E}}, "ffn_down with more columns than feed_forward_length");
    rejected({"blk.3.ffn_conv_proj.weight", {E, 2 * DS}}, "a later layer's ffn_conv_proj larger than layer 0's (dyn scratch)");
    rejected({"blk.1.attn_conv_proj.weight", {E, 2 * DS}}, "a later layer's attn_conv_proj larger than layer 0's");
    rejected({"blk.0.attn_conv_proj.weight", {E, DS / 2}}, "attn_conv_proj with fewer rows than 2 K (E / group)");
    rejected({"blk.0.attn_conv_base", {E, 2, 1}}, "attn_conv_base with one side");
    rejected({"blk.4.ffn_conv_base", {E / 2, 2, 2}}, "ffn_conv_base of half the channels");
    rejected({"selector_hidden.weight", {E, 16}}, "selector_hidden with rows != selector_rank");
    rejected({"enc.output_norm.weight", {E / 2}}, "enc.output_norm shorter than n_embd");
    rejected({"output_norm.weight", {E / 2}}, "output_norm shorter than n_embd");
    rejected({"blk.2.attn_norm.weight", {E / 2}}, "attn_norm shorter than n_embd");
    rejected({"blk.2.ffn_norm.weight", {E - 1}}, "ffn_norm shorter than n_embd");
    rejected({"blk.0.attn_q_norm.weight", {8}}, "attn_q_norm shorter than head_dim");
    rejected({"blk.0.attn_k_norm.weight", {8}}, "attn_k_norm shorter than head_dim");
    rejected({"blk.4.attn_v.weight", {}, 0, true}, "a missing layer tensor");
    rejected({"blk.1.attn_norm.weight", {}, 1}, "an f16 norm vector");
    rejected({"blk.1.attn_q.weight", {}, 1000}, "a matrix of an unknown type");
    // FR-DFL P3-7: fc is split into per-target-layer column blocks: MXFP4 (repacked, per-row reference) refused
    rejected({"fc.weight", {}, 39}, "an MXFP4 fc");
    check(why({"fc.weight", {}, 8}).empty(), "DFlash2 tensors: a Q8_0 fc accepted (" + why({"fc.weight", {}, 8}) + ")");
    check(why({"fc.weight", {}, 1}).empty(), "DFlash2 tensors: an f16 fc accepted");
    rejected({"fc.weight", {}, 1000}, "an fc of an unknown type");
    // block_count / head_dim limits (the metadata the shapes come from)
    const auto img = dflashImage(64, 100).build();
    const gguf::File f = gguf::File::parse(img);
    const q::DFlashConfig c = q::DFlashConfig::fromGguf(f);
    auto meta = [&](auto edit) {
        q::DFlashConfig c2 = c;
        edit(c2);
        try {
            c2.validate(t, f);
        } catch (const q::ModelError& ex) {
            return ex.code() + ": " + ex.what();
        }
        return std::string();
    };
    const std::string w0 = meta([](q::DFlashConfig& x) { x.n_layer = 0; });
    check(w0.find("block_count 0") != std::string::npos, "DFlash2 tensors: block_count 0 rejected (" + w0 + ")");
    const std::string wbig = meta([](q::DFlashConfig& x) { x.n_layer = q::kDFlashMaxLayers + 1; });
    check(wbig.find("block_count") != std::string::npos, "DFlash2 tensors: block_count past the limit rejected (" + wbig + ")");
    const std::string whd = meta([](q::DFlashConfig& x) { x.head_dim = 15; });
    check(whd.rfind("DraftModelMismatch", 0) == 0, "DFlash2 tensors: odd head_dim rejected (" + whd + ")");
    // the header-only fit check the server / CLI run before loading reports it (-> MTP drafts + warning)
    {
        TrunkEdit e{"blk.3.ffn_up.weight", {256, 192}};
        g_trunk_edit = &e;
        const auto draft = dflashImage(256, 100).build();
        g_trunk_edit = nullptr;
        const auto dense = targetImage("qwen35", 256, 100, 8).build();
        const std::string w = q::dflashIncompatible(gguf::File::parse(dense), gguf::File::parse(draft));
        check(w.find("blk.3.ffn_up.weight") != std::string::npos, "dflashIncompatible: a malformed drafter tensor named (" + w + ")");
    }
}

// FR-DFL P3-2: a --draft-model that cannot be opened / parsed is a reason (-> warning + MTP drafts), not
// an exception that stops whirl-server / whirl chat
void testDFlashDraftFile() {
    const auto dense = targetImage("qwen35", 256, 100, 8).build();
    const gguf::File tf = gguf::File::parse(dense);
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "whirl_fixdfl_p32";
    std::filesystem::create_directories(dir);
    std::string w;
    bool threw = false;
    try {
        w = q::dflashIncompatibleFile(tf, (dir / "no_such_drafter.gguf").string());
    } catch (...) {
        threw = true;
    }
    check(!threw && w.find("cannot open the drafter") != std::string::npos, "dflashIncompatibleFile: a missing file is a reason (" + w + ")");
    {
        std::ofstream(dir / "garbage.gguf", std::ios::binary) << "not a gguf file";
        threw = false;
        try {
            w = q::dflashIncompatibleFile(tf, (dir / "garbage.gguf").string());
        } catch (...) {
            threw = true;
        }
        check(!threw && w.find("cannot open the drafter") != std::string::npos, "dflashIncompatibleFile: an unparsable file is a reason (" + w + ")");
    }
    {
        const auto draft = dflashImage(256, 100).build();
        std::ofstream(dir / "ok.gguf", std::ios::binary).write(reinterpret_cast<const char*>(draft.data()), static_cast<std::streamsize>(draft.size()));
        std::optional<gguf::File> opened;
        w = q::dflashIncompatibleFile(tf, (dir / "ok.gguf").string(), &opened);
        check(w.empty() && opened.has_value(), "dflashIncompatibleFile: a fitting drafter file opens (" + w + ")");
    }
    // the caller turns the reason into the fall-back warning (whirl/dflash_policy.h choose)
    const auto ch = whirl::dflash::choose(whirl::dflash::Source::dflash, std::string("x.gguf"), "cannot open the drafter: x", true);
    check(ch.source == whirl::dflash::Source::mtp && ch.warning.find("using MTP drafts") != std::string::npos, "dflash choose: unopenable drafter -> MTP");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// --draft dflash: the header-only fit check before loading (a MoE target without a drafter of
// its size keeps MTP)
void testDFlashCompat() {
    // kg3 Config::fromGguf accepts embedding_length 256..65536 only (load hardening)
    const auto draft = dflashImage(256, 100).build();
    const gguf::File df = gguf::File::parse(draft);
    const auto dense = targetImage("qwen35", 256, 100, 8).build();
    const std::string why_dense = q::dflashIncompatible(gguf::File::parse(dense), df);
    check(why_dense.empty(), "dflashIncompatible: matching dense target (" + why_dense + ")");
    const auto moe = targetImage("qwen35moe", 512, 100, 8).build();
    const std::string why = q::dflashIncompatible(gguf::File::parse(moe), df);
    check(why.find("DraftModelMismatch") != std::string::npos, "dflashIncompatible: MoE target of another size rejected (" + why + ")");
    const auto shallow = targetImage("qwen35", 256, 100, 4).build();
    const std::string why_sh = q::dflashIncompatible(gguf::File::parse(shallow), df);
    check(why_sh.find("target layer id") != std::string::npos, "dflashIncompatible: target layers beyond the target rejected (" + why_sh + ")");
    const auto not_draft = dflashImage(256, 100, true, "qwen35").build();
    check(q::dflashIncompatible(gguf::File::parse(dense), gguf::File::parse(not_draft)).find("UnsupportedArch") != std::string::npos,
          "dflashIncompatible: a non-dflash draft file rejected");
}

void testNgram() {
    q::Ngram ng;
    // history: "1 2 3 4 5 6 7 8 9" then "... 1 2 3" -> drafts 4 5 6 ...
    std::vector<std::uint32_t> toks = {10, 11, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21, 1, 2, 3};
    std::uint32_t out[8];
    const q::Ngram::Match m = ng.lookup(toks, 3, out);
    check(m.n > 0 && out[0] == 4 && out[1] == 5 && out[2] == 6, "n-gram lookup continuation");
    check(m.mlen == 3, "n-gram matched length");
    toks.push_back(4);
    toks.push_back(5);
    const q::Ngram::Match m2 = ng.lookup(toks, 3, out);
    check(m2.n > 0 && out[0] == 6, "n-gram follows its source");
    q::Ngram ng2;
    std::vector<std::uint32_t> none = {1, 2, 3, 4, 5, 6, 7};
    check(ng2.lookup(none, 3, out).n == 0, "n-gram no match");
}


// ---- T4-1: cycle cost, per-slot acceptance, draft allocation

struct Lcg {
    std::uint64_t x = 0x9E3779B97F4A7C15ull;
    std::uint32_t next() {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>(x >> 33);
    }
    float uni() { return static_cast<float>(next()) / 2147483648.0f; }  // [0, 1)
    std::uint32_t range(std::uint32_t lo, std::uint32_t hi) { return lo + next() % (hi - lo + 1); }
};

// synthetic truth: T = 20 + 0.8 R + 2.5 S + 3 [R > 16] + 0.002 sum(rows_i ctx_i)
float trueCycle(const q::CycleFeat& x) {
    return 20.0f + 0.8f * x.rows + 2.5f * x.steps + (x.rows > 16 ? 3.0f : 0.0f) + 0.002f * x.row_ctx;
}

q::CycleFeat randomCycle(Lcg& g) {
    for (;;) {
        q::CycleFeat x;
        const std::uint32_t slots = g.range(1, 8);
        for (std::uint32_t i = 0; i < slots; ++i) {
            const std::uint32_t d = g.range(0, 7);
            const float ctx = static_cast<float>(g.range(1, 128));
            x.rows += static_cast<float>(d + 1);
            x.steps = std::max(x.steps, static_cast<float>(d));
            x.row_ctx += static_cast<float>(d + 1) * ctx;
        }
        if (x.rows <= 32) return x;
    }
}

q::CycleCost trainedCost(std::uint32_t n_obs) {
    q::CycleCost c;
    Lcg g;
    for (std::uint32_t i = 0; i < n_obs; ++i) {
        const q::CycleFeat x = randomCycle(g);
        c.observe(x, trueCycle(x) * (1.0f + 0.01f * (g.uni() - 0.5f)));  // +-0.5% noise
    }
    return c;
}

void testCycleCost() {
    const q::CycleCost c = trainedCost(300);
    Lcg g;
    g.x = 12345;
    float worst = 0;
    for (int i = 0; i < 200; ++i) {
        const q::CycleFeat x = randomCycle(g);
        worst = std::max(worst, std::fabs(c.predict(x) / trueCycle(x) - 1.0f));
    }
    check(worst < 0.02f, "CycleCost: synthetic fit within 2%");
    check(c.samples() == 300, "CycleCost: sample count");
    // prior from uniform timing points (4 slots, 1 and 3 drafts) reproduces those points
    q::DraftTiming tm;
    tm.update(1, 30.0f);
    tm.update(3, 40.0f);
    q::CycleCost p;
    p.prior(tm, 4);
    q::CycleFeat x1, x3;
    x1.rows = 8, x1.steps = 1;
    x3.rows = 16, x3.steps = 3;
    check(std::fabs(p.predict(x1) - 30.0f) < 1.5f && std::fabs(p.predict(x3) - 40.0f) < 1.5f, "CycleCost: prior from timing");
    check(p.samples() == 0, "CycleCost: a prior is not a sample");
}

void testSlotAccept() {
    q::SlotAccept s0(0.5f);
    s0.observe(1, 1);
    check(std::fabs(s0.a.alpha[0] - 0.6f) < 1e-6f, "SlotAccept: r = 0.2 in the first 16 cycles");
    // a broken chain pulls the never-observed positions to last x 0.95^k
    q::SlotAccept b(0.9f);
    for (int i = 0; i < 1500; ++i) b.observe(3, 2);  // positions 0, 1 hit, 2 missed
    check(b.a.alpha[1] > 0.95f && b.a.alpha[2] < 0.05f && b.a.alpha[5] < 0.05f, "SlotAccept: frozen positions follow a broken chain");
    // only position 0 is observed, half the chains complete (censored) and half break: the frozen
    // positions settle between alpha0 * 0.95^k and alpha0, non-increasing in k
    q::SlotAccept f(0.9f);
    std::array<float, 6> mid{};
    for (int i = 0; i < 2000; ++i) {
        f.observe(1, static_cast<std::uint32_t>(i % 2));
        if (i == 1799)
            for (std::size_t k = 0; k < 6; ++k) mid[k] = f.a.alpha[k];
    }
    const float a0 = f.a.alpha[0];
    bool conv = std::fabs(a0 - 0.5f) < 0.08f;
    for (std::uint32_t k = 1; k < 6; ++k) {
        conv = conv && f.a.alpha[k] <= f.a.alpha[k - 1] + 1e-6f && f.a.alpha[k] <= a0 + 0.03f &&
               f.a.alpha[k] >= a0 * std::pow(0.95f, static_cast<float>(k)) - 0.03f && std::fabs(f.a.alpha[k] - mid[k]) < 0.02f;
    }
    check(conv, "SlotAccept: unobserved positions settle in [alpha0 * 0.95^k, alpha0]");
    // mutgap: exact drift after ONE observation. alpha0 = 0.5 -> 0.4 (miss, r = 0.2); the chain broke at position 0, so
    // position k >= 1 drifts (rate 0.02) towards 0.4 * 0.95^k: alpha_k = 0.5 + 0.02 * (0.4 * 0.95^k - 0.5)
    {
        q::SlotAccept d(0.5f);
        d.observe(1, 0);
        bool ok = std::fabs(d.a.alpha[0] - 0.4f) < 1e-6f;
        for (std::uint32_t k = 1; k < q::max_ng_drafts; ++k) {
            const double want = 0.5 + 0.02 * (0.4 * std::pow(0.95, static_cast<double>(k)) - 0.5);
            ok = ok && std::fabs(d.a.alpha[k] - want) < 1e-6;
        }
        check(ok, "SlotAccept: a broken chain drifts the unobserved positions towards last x 0.95^k (exact)");
        // a fully accepted chain is censored: the target stays at the last observed rate (no 0.95 per position)
        q::SlotAccept g(0.5f);
        g.observe(2, 2);
        bool okf = std::fabs(g.a.alpha[0] - 0.6f) < 1e-6f && std::fabs(g.a.alpha[1] - 0.6f) < 1e-6f;
        for (std::uint32_t k = 2; k < q::max_ng_drafts; ++k) okf = okf && std::fabs(g.a.alpha[k] - (0.5f + 0.02f * (0.6f - 0.5f))) < 1e-6f;
        check(okf, "SlotAccept: a full chain drifts the unobserved positions to the last rate undecayed (exact)");
    }
    // whole chains accepted: censored, positions beyond are not pulled down
    q::SlotAccept c(0.5f);
    for (int i = 0; i < 500; ++i) c.observe(2, 2);
    check(c.a.alpha[1] > 0.95f && c.a.alpha[6] > 0.9f, "SlotAccept: full acceptance is censored, not a ceiling");
    // shrinkage towards the pool with few samples, count capped at 32
    q::SlotAccept few(0.75f);
    few.observe(1, 0);
    few.observe(1, 0);
    const q::DraftAccept pool(0.8f);
    const float raw = few.a.alpha[0];
    const float eff = few.effective(pool).alpha[0];
    check(few.n[0] == 2 && std::fabs(eff - (2 * raw + 4 * 0.8f) / 6) < 1e-6f && std::fabs(eff - 0.8f) < std::fabs(raw - 0.8f),
          "SlotAccept: few samples shrink towards the pool");
    for (int i = 0; i < 100; ++i) few.observe(1, 0);
    check(few.n[0] == 32 && few.n[1] == 0, "SlotAccept: count capped at 32, unobserved positions not counted");
}

// independent score / throughput of an allocation (same definitions as allocDrafts)
struct Score {
    float total = 0;
    std::vector<float> per;
};

Score scoreOf(std::span<const q::AllocSlot> slots, const q::CycleCost& c, const std::vector<std::uint32_t>& d) {
    q::CycleFeat x;
    std::vector<float> e(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const bool ng = slots[i].ng_rows > 0;
        const float rows = ng ? static_cast<float>(slots[i].ng_rows) : static_cast<float>(d[i] + 1);
        x.rows += rows;
        x.row_ctx += rows * slots[i].ctx_k;
        if (!ng) x.steps = std::max(x.steps, static_cast<float>(d[i]));
        e[i] = ng ? slots[i].ng_e : slots[i].acc->expected(d[i]);
    }
    const float t = c.predict(x);
    Score s;
    for (float v : e) {
        s.total += v / t;
        s.per.push_back(v / t);
    }
    return s;
}

void testAllocDrafts() {
    const q::CycleCost c = trainedCost(64);
    const q::DraftAccept hi(0.92f), lo(0.35f), mid(0.7f);
    std::vector<q::AllocSlot> slots(4);
    for (int i = 0; i < 4; ++i) {
        slots[i].acc = i < 2 ? &hi : &lo;
        slots[i].cap = 8;
        slots[i].ctx_k = 8;
    }
    const std::uint32_t U = 3;
    const std::vector<std::uint32_t> u(4, U);
    const q::AllocResult r = q::allocDrafts(slots, c, {32, 0xffffffffu}, U, {});
    std::uint32_t sum = 0;
    bool ge1 = true;
    for (std::uint32_t d : r.d) {
        sum += d;
        ge1 = ge1 && d >= 1 && d <= 8;
    }
    check(!r.uniform && r.d[0] > r.d[2] && r.d[1] > r.d[3], "allocDrafts: more drafts to the high-acceptance slots");
    check(sum <= 32 - 4 && ge1, "allocDrafts: sum(d) within the free rows, 1 <= d_i <= cap");
    const Score su = scoreOf(slots, c, u), sr = scoreOf(slots, c, r.d);
    bool floor = true;
    for (std::size_t i = 0; i < 4; ++i) floor = floor && sr.per[i] >= 0.97f * su.per[i] - 1e-6f;
    check(floor, "allocDrafts: every slot keeps >= 97% of its uniform throughput");
    check(sr.total > 1.01f * su.total && std::fabs(sr.total - r.score) < 1e-4f * sr.total, "allocDrafts: beats u by > 1%");
    check(r.rounds >= 1 && r.rounds <= 16, "allocDrafts: ends within 16 rounds");

    // tight budgets: 12 rows -> sum(d) <= 8; 9 snapshot sets -> sum(d) <= 9
    const q::AllocResult t1 = q::allocDrafts(slots, c, {12, 0xffffffffu}, 2, {});
    const q::AllocResult t2 = q::allocDrafts(slots, c, {32, 9}, 2, {});
    std::uint32_t s1 = 0, s2 = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        s1 += t1.d[i];
        s2 += t2.d[i];
    }
    check(s1 <= 8 && s2 <= 9, "allocDrafts: row and snapshot limits");

    // u is returned: one slot, few cost samples, near-equal acceptance
    const q::AllocResult one = q::allocDrafts(std::span<const q::AllocSlot>(slots.data(), 1), c, {32, 0xffffffffu}, 10, {});
    check(one.uniform && one.d.size() == 1 && one.d[0] == 8, "allocDrafts: A = 1 returns u (capped)");
    const q::CycleCost fresh;
    check(q::allocDrafts(slots, fresh, {32, 0xffffffffu}, U, {}).uniform, "allocDrafts: < 16 samples returns u");
    std::vector<q::AllocSlot> same = slots;
    for (q::AllocSlot& sl : same) sl.acc = &mid;
    const q::AllocResult rs = q::allocDrafts(same, c, {32, 0xffffffffu}, U, {});
    check(rs.uniform && rs.d == u, "allocDrafts: near-equal acceptance returns u");

    // hysteresis: an allowed previous allocation within 2% of the best is kept
    std::vector<std::uint32_t> prev = r.d;
    for (std::size_t i = 0; i < 2; ++i)
        if (prev[i] > 1) {
            prev[i] -= 1;
            prev[i + 2] += 1;
            break;
        }
    const q::AllocResult h = q::allocDrafts(slots, c, {32, 0xffffffffu}, U, prev);
    const Score sp = scoreOf(slots, c, prev);
    check(sp.total >= 0.98f * r.score ? h.d == prev : h.d == r.d, "allocDrafts: keeps prev within 2% of the best");
    check(q::allocDrafts(slots, c, {32, 0xffffffffu}, U, r.d).d == r.d, "allocDrafts: stable on its own result");

    // mutgap: the per-slot cap binds. The unconstrained search gives the high-acceptance slots 3 drafts (r.d = 3 3 2 2 at U = 3), more than the cap 2 used below
    // (checked, so the caps below are not vacuous); with cap 2 no slot may exceed its cap.
    check(r.d[0] > 2 && r.d[1] > 2, "allocDrafts: (setup) the uncapped optimum gives the high slots > 2 drafts");
    {
        std::vector<q::AllocSlot> capped = slots;
        for (q::AllocSlot& sl : capped) sl.cap = 2;
        const q::AllocResult rc = q::allocDrafts(capped, c, {32, 0xffffffffu}, U, {});
        bool within = true;
        for (std::size_t i = 0; i < 4; ++i) within = within && rc.d[i] >= 1 && rc.d[i] <= 2;
        check(within, "allocDrafts: no slot exceeds its cap (2)");
        // per-slot caps: slot 0 limited to 2, the others to 8
        std::vector<q::AllocSlot> mixcap = slots;
        mixcap[0].cap = 2;
        const q::AllocResult rm = q::allocDrafts(mixcap, c, {32, 0xffffffffu}, U, {});
        check(rm.d[0] <= 2 && rm.d[0] >= 1, "allocDrafts: a per-slot cap of 2 holds");
        // a previous allocation that breaks the new cap is never kept (r.d comes from cap 8)
        const q::AllocResult rp = q::allocDrafts(capped, c, {32, 0xffffffffu}, U, r.d);
        bool within2 = true;
        for (std::size_t i = 0; i < 4; ++i) within2 = within2 && rp.d[i] <= 2;
        check(within2 && rp.d != r.d, "allocDrafts: prev above the cap is dropped");
    }

    // an n-gram slot keeps its fixed rows and gets no MTP drafts
    std::vector<q::AllocSlot> mix = slots;
    mix[3].ng_rows = 6;
    mix[3].ng_e = 4.0f;
    const q::AllocResult m = q::allocDrafts(mix, c, {32, 0xffffffffu}, U, {});
    std::uint32_t rows = 6;
    for (std::size_t i = 0; i < 3; ++i) rows += m.d[i] + 1;
    check(m.d[3] == 0 && rows <= 32, "allocDrafts: n-gram slot rows count against the budget");
}
// ---------------------------------------------------------------------------
// N8: the MXFP4 load-time repack has one implementation (kernels::repackMxfp4Row,
// called by the loader's uploadMx with a per-tensor scratch). These frozen copies
// of the two pre-v0.1.4 implementations pin its output bytes, reference exponent
// and lossy count on random rows.
std::uint8_t oldLoaderRepack(std::uint8_t* row, std::uint64_t ncols, std::vector<std::uint8_t>& tmp, std::uint64_t& lossy) {
    const std::size_t nsb = static_cast<std::size_t>(ncols / 256);
    std::uint8_t emax = 0;
    for (std::size_t sb = 0; sb < nsb; ++sb)
        for (std::size_t i = 0; i < 8; ++i) {
            const std::uint8_t* blk = row + (sb * 8 + i) * 17;
            tmp[sb * 136 + i] = blk[0];
            std::memcpy(&tmp[sb * 136 + 8 + i * 16], blk + 1, 16);
            emax = std::max(emax, blk[0]);
        }
    for (std::size_t bi = 0; bi < nsb * 8; ++bi) {
        const std::uint8_t e = row[bi * 17];
        if (static_cast<std::uint32_t>(emax) - e > 8) {
            bool nz = false;
            for (std::size_t q = 0; q < 16; ++q) nz = nz || (row[bi * 17 + 1 + q] & 0x77) != 0;
            if (nz) lossy += 1;
        }
    }
    std::memcpy(row, tmp.data(), nsb * 136);
    return emax;
}

std::uint8_t oldAbiRepack(const std::uint8_t* src, std::uint8_t* dst, int ncols, std::uint64_t* lossy) {
    const int nsb = ncols / 256;
    std::vector<std::uint8_t> tmp(static_cast<std::size_t>(nsb) * 136);
    std::uint8_t emax = 0;
    for (int sb = 0; sb < nsb; ++sb) {
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t* blk = src + (static_cast<std::size_t>(sb) * 8 + i) * 17;
            tmp[static_cast<std::size_t>(sb) * 136 + i] = blk[0];
            std::memcpy(&tmp[static_cast<std::size_t>(sb) * 136 + 8 + i * 16], blk + 1, 16);
            emax = std::max(emax, blk[0]);
        }
    }
    if (lossy != nullptr) {
        for (int bi = 0; bi < nsb * 8; ++bi) {
            const std::uint8_t* blk = src + static_cast<std::size_t>(bi) * 17;
            if (static_cast<unsigned>(emax) - blk[0] > 8) {
                bool nz = false;
                for (int q = 1; q <= 16; ++q) nz = nz || (blk[q] & 0x77) != 0;
                if (nz) ++*lossy;
            }
        }
    }
    std::memcpy(dst, tmp.data(), tmp.size());
    return emax;
}

void testMxfp4Repack() {
    namespace wk = whirl::kernels;
    std::uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&] {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        return seed;
    };
    bool bytes_ok = true, emax_ok = true, lossy_ok = true, inplace_ok = true;
    std::uint64_t lossy_seen = 0;
    for (int ncols : {256, 512, 2048, 5120}) {
        const std::size_t rb = static_cast<std::size_t>(ncols) / 32 * 17;
        check(wk::rowBytes(wk::QType::mxfp4, ncols) == rb, "mxfp4 repack: row size unchanged");
        std::vector<std::uint8_t> scratch(rb), tmp(rb);
        for (int r = 0; r < 64; ++r) {
            std::vector<std::uint8_t> src(rb);
            for (auto& b : src) b = static_cast<std::uint8_t>(rnd());
            // exponents near 127 with a wide spread (some > 8 steps below the max), some zero code blocks
            for (std::size_t bi = 0; bi < rb / 17; ++bi) {
                src[bi * 17] = static_cast<std::uint8_t>(110 + rnd() % 30);
                if (rnd() % 7 == 0) std::memset(&src[bi * 17 + 1], static_cast<int>(rnd() % 2) * 0x88, 16);
            }
            if (r == 0) src[0] = 255, src[17] = 0;  // extreme exponents
            std::vector<std::uint8_t> a = src, b(rb), c(rb), d = src;
            std::uint64_t la = 0, lb = 0, lc = 0, ld = 0;
            const std::uint8_t ea = oldLoaderRepack(a.data(), static_cast<std::uint64_t>(ncols), tmp, la);
            const std::uint8_t eb = oldAbiRepack(src.data(), b.data(), ncols, &lb);
            const std::uint8_t ec = wk::repackMxfp4Row(src.data(), c.data(), ncols, &lc, scratch.data());
            const std::uint8_t ed = wk::repackMxfp4Row(d.data(), d.data(), ncols, &ld, scratch.data());  // loader: in place
            std::vector<std::uint8_t> e(rb);
            const std::uint8_t ee = wk::repackMxfp4Row(src.data(), e.data(), ncols, nullptr);
            bytes_ok = bytes_ok && a == b && b == c && e == c;
            inplace_ok = inplace_ok && d == a;
            emax_ok = emax_ok && ea == eb && eb == ec && ec == ed && ed == ee;
            lossy_ok = lossy_ok && la == lb && lb == lc && lc == ld;
            lossy_seen += la;
        }
    }
    check(bytes_ok, "mxfp4 repack: bytes identical to both previous implementations");
    check(inplace_ok, "mxfp4 repack: in-place (loader) form identical");
    check(emax_ok, "mxfp4 repack: reference exponent identical");
    check(lossy_ok, "mxfp4 repack: lossy count identical");
    check(lossy_seen > 0, "mxfp4 repack: random rows exercise the lossy count");
    std::vector<std::uint8_t> buf(17 * 8 * 2), sc(136 * 2);
    bool threw = false;
    try {
        (void)wk::repackMxfp4Row(buf.data(), buf.data(), 128, nullptr, sc.data());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "mxfp4 repack: ncols not a multiple of 256 rejected");
}

}  // namespace

// pre-load VRAM estimate (fit check / server auto-shrink)
void testLoadEstimate() {
    for (bool moe : {false, true}) {
        const std::string tag = moe ? " (moe)" : " (dense)";
        const TinyModel m(moe);
        const std::vector<std::uint8_t> img = m.build();
        const gguf::File f = gguf::File::parse(img);
        const q::Config cfg = q::Config::fromGguf(f);
        std::uint64_t all = 0, emb = 0, max_elems = 0, ffs = cfg.n_ff;
        for (const gguf::TensorInfo& t : f.tensors()) {
            all += t.nbytes();
            if (t.name == "token_embd.weight") emb = t.nbytes();
            const std::string n(t.name);
            if (t.n_dims == 2 && (n.rfind("blk.0.", 0) == 0 || n.rfind("blk.1.", 0) == 0) && n.find("norm") == std::string::npos &&
                n.find("conv1d") == std::string::npos && n.find("ffn_gate_inp") == std::string::npos &&
                n.find("_exps") == std::string::npos && n.find("ssm_a") == std::string::npos && n.find("ssm_dt") == std::string::npos) {
                max_elems = std::max<std::uint64_t>(max_elems, t.ne[0] * t.ne[1]);
                ffs = std::max<std::uint64_t>(ffs, std::max(t.ne[0], t.ne[1]));
            }
        }
        const q::LoadEstimate ev = q::estimateLoad(f, cfg, false);
        const q::LoadEstimate eh = q::estimateLoad(f, cfg, true);
        check(!ev.embd_on_host && ev.weights == all, ("estimate: all tensor bytes in VRAM" + tag).c_str());
        check(eh.embd_on_host && eh.weights == all - emb && emb > 0, ("estimate: host embedding not counted" + tag).c_str());
        check(ev.has_mtp, ("estimate: nextn layer seen" + tag).c_str());
        check(ev.max_elems == max_elems && ev.ffs == ffs, ("estimate: scratch sizes from the layer matrices" + tag).c_str());
        // one DeltaNet layer (layer 0): conv + ssm state
        const std::uint64_t st = static_cast<std::uint64_t>(cfg.d_conv - 1) * cfg.convCh() * 4 +
                                 static_cast<std::uint64_t>(cfg.n_v_heads) * cfg.d_state * cfg.headV() * 4;
        check(ev.state == st, ("estimate: recurrent state of the DeltaNet layer" + tag).c_str());
        // KV per token: 1 attention layer + MTP; f16 K and V, q8v = f16 K + int8 V, q8h = int8 K and V
        const std::uint64_t e = static_cast<std::uint64_t>(cfg.n_head_kv) * cfg.head_dim, q8 = e + e / 32 * 2;
        check(ev.kv_f16 == 2 * (4 * e) && ev.kv_q8v == 2 * (2 * e + q8) && ev.kv_q8h == 2 * (2 * q8), ("estimate: KV bytes per token" + tag).c_str());
        check(q::kvBytesPerTokenCfg(cfg, false, whirl::KvFormat::f16) == 4 * e, ("kvBytesPerTokenCfg without MTP" + tag).c_str());
        {
            // FR-DFL P3-1: --draft dflash skips the MTP block: no nextn weights, no MTP KV layer
            const q::LoadEstimate en = q::estimateLoad(f, cfg, false, true);
            const std::string pre = "blk." + std::to_string(cfg.n_layer) + ".";
            std::uint64_t nextn = 0;
            for (const gguf::TensorInfo& t : f.tensors())
                if (t.name.starts_with(pre)) nextn += t.nbytes();
            check(!en.has_mtp && nextn > 0 && en.weights == all - nextn && en.kv_f16 == 4 * e && en.state == ev.state,
                  ("estimate (no MTP block): nextn weights and the MTP KV layer not counted" + tag).c_str());
        }
        // buffers: linear in the batch for multiples of 64, growing with it
        const auto b = [&](std::uint32_t B) { return q::bufferBytes(cfg, B, ev.ffs, ev.max_elems); };
        check(b(4096) - b(2048) == 2 * (b(2048) - b(1024)) && b(1024) - b(512) == b(576) - b(64) && b(64) > 0,
              ("bufferBytes linear in the batch" + tag).c_str());
        check(b(4096) > b(2048) && b(2048) > b(1024), ("bufferBytes grows with the batch" + tag).c_str());
        // KV-FIT-ESTIMATE: q4 KV allocates 256 attention splits (part_ml + part_acc for max_verify_rows
        // rows), 192 more than the 64 the estimate used to assume
        {
            const std::uint64_t d = q::bufferBytes(cfg, 1024, ev.ffs, ev.max_elems, 256) - q::bufferBytes(cfg, 1024, ev.ffs, ev.max_elems, 64);
            const std::uint64_t want = static_cast<std::uint64_t>(q::max_verify_rows) * (256 - 64) * cfg.n_head * (2 + cfg.head_dim) * 4;
            check(d == want, ("bufferBytes: q4 KV attention splits counted" + tag).c_str());
            check(q::resolveFdSplits(whirl::KvFormat::q4) >= 64 && q::resolveFdSplits(whirl::KvFormat::f16) >= 64 && q::resolveFdSplits(whirl::KvFormat::q4) % 64 == 0,
                  ("resolveFdSplits multiples of 64" + tag).c_str());
            // the default parameter is the f16 / q8 KV split count
            check(q::bufferBytes(cfg, 1024, ev.ffs, ev.max_elems) == q::bufferBytes(cfg, 1024, ev.ffs, ev.max_elems, 64),
                  ("bufferBytes default splits" + tag).c_str());
            // dq_st_ml (n_head x 2 f32 per row) and the identity page table are part of the estimate
            check(b(2048) - b(1024) >= 1024ull * cfg.n_head * 2 * 4, ("bufferBytes counts dq_st_ml" + tag).c_str());
        }
        // part of the per-row cost that is easy to see: x, h, hn (3 x E f32), mtp_cat (2 x E f32), ffn_g / ffn_u (2 x ffs f32)
        check((b(2048) - b(1024)) / 1024 >= (5ull * cfg.n_embd + 2ull * ev.ffs) * 4, ("bufferBytes per-row lower bound" + tag).c_str());
    }
    {
        // tied embeddings (no output.weight): the embedding stays in VRAM even if host was asked
        TinyModel m(false);
        m.makeTensors();
        m.tensors.erase("output.weight");
        const std::vector<std::uint8_t> img = m.build();
        const gguf::File f = gguf::File::parse(img);
        const q::Config cfg = q::Config::fromGguf(f);
        std::uint64_t all = 0;
        for (const gguf::TensorInfo& t : f.tensors()) all += t.nbytes();
        const q::LoadEstimate e = q::estimateLoad(f, cfg, true);
        check(!e.embd_on_host && e.weights == all, "estimate: tied embedding counted in VRAM");
    }
    {
        // MoE buffers exceed the dense ones of the same trunk
        const TinyModel md(false), mm(true);
        const std::vector<std::uint8_t> id = md.build(), im = mm.build();
        const gguf::File fd = gguf::File::parse(id), fm = gguf::File::parse(im);
        const q::Config cd = q::Config::fromGguf(fd), cm = q::Config::fromGguf(fm);
        check(q::bufferBytes(cm, 1024, cm.n_ff, 0) > q::bufferBytes(cd, 1024, cm.n_ff, 0), "bufferBytes: MoE buffers added");
    }
}

// v0251-a6port: the 8060S gemvk default (device profile rows -> qwen35::defaultGemvK -> the load's TuneTable::gemv_k)
// and the WHIRL_GEMV_K override (replaces the table; "off" / "0" = all 0 = the 0.2.5 path; "" = not set), the
// server's applyGemvKEnv, and the route of the default row through the Model's own tables (fake kernels, no GPU).
void testGemvkDefault() {
    namespace kn = whirl::kernels;
    namespace dv = whirl::device;
    // v0252-b5 round 3 (PLAN V1-91): verify width 4 joined widths 5 / 6 on v7 (Swift balance chat decode +0.78 % +-0.48)
    q::GemvR swift{};
    swift[4] = swift[5] = swift[6] = 7;
    check(dv::profile(whirl::hip::Arch::gfx1151).gemvk_dense == swift, "gemvk: 8060S dense profile row = v7 at 4, 5 and 6 tokens only");
    check(q::defaultGemvK(whirl::hip::Arch::gfx1151, false) == swift, "gemvk: defaultGemvK(gfx1151, dense) = the dense row");
    check(q::defaultGemvK(whirl::hip::Arch::gfx1151, true) == q::GemvR{}, "gemvk: defaultGemvK(gfx1151, moe) = all 0 (Ornith not a default yet)");
    check(q::defaultGemvK(whirl::hip::Arch::gfx1201, false) == q::GemvR{} && q::defaultGemvK(whirl::hip::Arch::gfx1201, true) == q::GemvR{},
          "gemvk: defaultGemvK(gfx1201, *) = all 0 (R9700 never selects gemvk)");
    q::Model m;
    auto setDefault = [&] { m.tuneTable().gemv_k = swift; };
    struct C {
        const char* v;
        q::GemvR want;
    };
    q::GemvR o58{};
    o58[5] = 2;
    o58[6] = 8;
    q::GemvR a5{};
    a5[5] = whirl::ops::kGemvkAuto;
    // "5:7,6:7" = the row before round 3 (the A arm of a width-4 A/B: WHIRL_GEMV_K replaces the whole row, so "4:0" alone
    // also turns widths 5 / 6 off)
    q::GemvR old56{};
    old56[5] = old56[6] = 7;
    // v0252-gemvlds: v10 (LDS activation panel) is a variant now; 11 (= kNGemvk) is the first id past the table
    static_assert(whirl::kernels::kNGemvk == 11, "gemvk ids 1..10: update the out-of-range case below");
    q::GemvR lds456{};
    lds456[4] = lds456[5] = lds456[6] = 10;
    const C cs[] = {{"off", {}}, {"0", {}}, {"5:2,6:8", o58}, {"5", a5}, {"", swift}, {"9:2,1:3", {}}, {"5:11", {}}, {"5:7,6:7", old56}, {"4:0", {}},
                    {"4:10,5:10,6:10", lds456}};
    for (const C& c : cs) {
        setDefault();
        q::parseGemvK(m, c.v);
        check(m.tuneTable().gemv_k == c.want, std::string("gemvk: WHIRL_GEMV_K='") + c.v + "' on the dense default gives the expected table");
    }
    // the server's read (the load's snapshot)
    using whirl::config::EnvSnapshot;
    auto withSnap = [&](std::optional<std::string> v) {
        setDefault();
        m.env_snap = v ? std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues({{"GEMV_K", *v}})) : std::make_shared<const EnvSnapshot>();
        return q::applyGemvKEnv(m);
    };
    {
        const auto r = withSnap(std::string("off"));
        check(r && *r == "off" && m.tuneTable().gemv_k == q::GemvR{}, "gemvk: applyGemvKEnv(WHIRL_GEMV_K=off) -> \"off\", all 0");
    }
    {
        const auto r = withSnap(std::nullopt);
        check(!r && m.tuneTable().gemv_k == swift, "gemvk: applyGemvKEnv without WHIRL_GEMV_K -> nullopt, default kept");
    }
    {
        setDefault();
        m.env_snap = std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues({{"GEMV_K", std::string("5:2,6:8")}}));
        q::applyGemvEnv(m);
        check(m.tuneTable().gemv_k == o58, "gemvk: applyGemvEnv (CLI) reads WHIRL_GEMV_K=5:2,6:8");
        m.env_snap.reset();
    }
    // route of the dense default through the Model's tables (fake gemvk entries)
    static int fake[kn::kGemvkMaxNt + 1][kn::kNGemvk][2];
    for (int nt = 2; nt <= kn::kGemvkMaxNt; ++nt)
        for (int v = 1; v < kn::kNGemvk; ++v) {
            m.k.gemvk[v][nt - 2] = &fake[nt][v][0];
            m.k.gemvk_g[v][nt - 2] = &fake[nt][v][1];
        }
    q::Mat w;
    w.ty = gguf::GgmlType::mxfp4;
    w.nrows = 6144;
    w.ncols = 5120;
    const whirl::ops::MatShape s3[3] = {m.matShape(w), m.matShape(w), m.matShape(w)};
    setDefault();
    const auto& tt = m.tuneTable();
    const whirl::ops::GemvTune tn{&tt.gemv_r, &tt.gemv_w, &tt.gemv_w_head, 0, &tt.gemv_k};
    bool route = true;
    for (std::uint32_t n = 2; n <= 16; ++n) {
        const whirl::ops::GemvPlan p = whirl::ops::chooseGemvTile(s3, 3, n, m.k, tn);
        const bool on = n <= static_cast<std::uint32_t>(kn::kGemvkMaxNt) && p.f == &fake[n][7][1];
        route = route && (on == (n >= 4 && n <= 6));
    }
    check(route, "gemvk: the dense default routes exactly 4 / 5 / 6 tokens to ggemvk_nt<n>v7 (Model tables)");
    {  // v0252-gemvlds: the screen's B arm WHIRL_GEMV_K=4:10,5:10,6:10 routes those widths to the v10 twins, 16 rows
        q::parseGemvK(m, "4:10,5:10,6:10");
        bool r10 = true;
        for (std::uint32_t n = 2; n <= 16; ++n) {
            const whirl::ops::GemvPlan p = whirl::ops::chooseGemvTile(s3, 3, n, m.k, tn);
            const bool on = n <= static_cast<std::uint32_t>(kn::kGemvkMaxNt) && p.f == &fake[n][10][1];
            r10 = r10 && (on == (n >= 4 && n <= 6)) && (!on || p.rows_per_block == 16);
        }
        check(r10, "gemvk: WHIRL_GEMV_K=4:10,5:10,6:10 routes exactly 4 / 5 / 6 tokens to ggemvk_nt<n>v10, 16 rows per block");
    }
}

// v0251-a6bench (feat026-ggemv a1f3e35 / a4b700c, ported): the ggemv bench times every width WHIRL_GEMV_K can select
// (kt_ggemv_widths.h == 2..kGemvkMaxNt), every 8060S MTP verify width of Swift / Ornith with a gemvk kernel is in it,
// and --bench-nt accepts only subsets.
void testGgemvBenchWidths() {
    namespace kn = whirl::kernels;
    const std::vector<int> bench = kt::ggemvBenchNts();
    std::vector<int> runtime;
    for (int n = 2; n <= kn::kGemvkMaxNt; ++n) runtime.push_back(n);
    check(bench == runtime, "ggemv bench widths " + kt::joinNts(bench) + " == runtime gemvk widths " + kt::joinNts(runtime));
    for (const bool moe : {false, true}) {
        const q::MtpDefaults d = q::mtpDefaults(moe, whirl::hip::Arch::gfx1151);
        std::string missing;
        for (std::uint32_t nd = 1; nd <= d.drafts; ++nd) {
            const int rows = static_cast<int>(nd) + 1;
            if (rows <= kn::kGemvkMaxNt && std::find(bench.begin(), bench.end(), rows) == bench.end()) missing += " " + std::to_string(rows);
        }
        check(missing.empty(), std::string("ggemv bench: ") + (moe ? "Ornith" : "Swift") + " 8060S MTP verify widths timed (missing:" + missing + ")");
    }
    std::vector<int> sub;
    std::string err;
    check(kt::parseBenchNt("6,5", sub, err) && sub == std::vector<int>{5, 6}, "--bench-nt 6,5 -> 5,6 (table order) " + err);
    check(!kt::parseBenchNt(std::to_string(kn::kGemvkMaxNt + 1), sub, err), "--bench-nt kGemvkMaxNt + 1 refused (" + err + ")");
    check(!kt::parseBenchNt("1", sub, err) && !kt::parseBenchNt("5,5", sub, err) && !kt::parseBenchNt("", sub, err) &&
              !kt::parseBenchNt("x", sub, err),
          "--bench-nt 1 / 5,5 / empty / x refused");
}

// RC-R1 / PREFILL-R2: f32 / f16 matrices (no int8 GEMV) at n = 2..gvMax() rows take the multi-token
// GEMV loop, bitwise == n = 1 per token: up to 16 rows, up to 32 inside a wide verify (small_max 32),
// and only the n = 1 kernel is required (without gemv_<T>_4 / _8 the loop runs _1 per token).
// Host-only: ops::chooseMatmulPath on the Model's matShape / matmulFlags is the decision matmul() dispatches on
// (no GPU, no kernels loaded; K-1 moved it out of Model).
void testFloatGemvDispatch() {
    using MP = whirl::ops::MatmulPath;
    static int fake_kernel = 0;
    for (const gguf::GgmlType ty : {gguf::GgmlType::f16, gguf::GgmlType::f32}) {
        const std::string tag = ty == gguf::GgmlType::f16 ? " (f16)" : " (f32)";
        const std::size_t t = static_cast<std::size_t>(ty);
        q::Model m;
        auto path = [&m](const q::Mat& w, std::uint32_t n) { return whirl::ops::chooseMatmulPath(m.matShape(w), n, m.matmulFlags(), m.k); };
        m.k.gemv1[t] = &fake_kernel;  // only the n = 1 instance
        q::Mat w;
        w.ty = ty;
        w.nrows = 64;
        w.ncols = 64;
        check(path(w, 1) == MP::gemv1, "float dispatch: n = 1 -> gemv1" + tag);
        bool all = true;
        for (std::uint32_t n = 2; n <= 16; ++n) all = all && path(w, n) == MP::float_gemv;
        check(all, "float dispatch: n = 2..16 -> GEMV loop with only gemv_1" + tag);
        check(path(w, 17) == MP::gemm_f16, "float dispatch: n = 17 outside a wide verify -> f16 GEMM" + tag);
        m.small_max = 32;  // inside a wide verify / MTP step
        all = true;
        for (std::uint32_t n = 2; n <= 32; ++n) all = all && path(w, n) == MP::float_gemv;
        check(all, "float dispatch: wide verify n = 2..32 -> GEMV loop with only gemv_1 (RC-R1)" + tag);
        check(path(w, 33) == MP::gemm_f16, "float dispatch: n = 33 -> f16 GEMM" + tag);
        m.k.gemv4[t] = m.k.gemv8[t] = &fake_kernel;
        all = true;
        for (std::uint32_t n = 2; n <= 32; ++n) all = all && path(w, n) == MP::float_gemv;
        check(all, "float dispatch: wide verify n = 2..32 with gemv_4 / _8 -> GEMV loop" + tag);
        m.num_plan.flags.prec_dec = true;  // precise decode: every small batch on the f16 GEMM (unchanged by RC-R1)
        check(path(w, 1) == MP::gemm_f16 && path(w, 20) == MP::gemm_f16, "float dispatch: precise decode -> f16 GEMM" + tag);
        m.num_plan.flags.prec_dec = false;
        m.k.gemvq[t] = &fake_kernel;  // a type with the int8 GEMV keeps it
        check(path(w, 20) == MP::gemvq, "float dispatch: int8 GEMV present -> gemvq" + tag);
    }
    // the loop covers every token exactly once whatever instances the code object has
    bool cover = true;
    for (const bool h8 : {false, true})
        for (const bool h4 : {false, true})
            for (std::uint32_t n = 1; n <= 32; ++n) {
                std::uint32_t done = 0, launches = 0;
                while (done < n) {
                    const std::uint32_t st = q::Model::floatGemvStep(n - done, h8, h4);
                    cover = cover && st >= 1 && st <= n - done && (st == 1 || (st == 4 && h4) || (st == 8 && h8));
                    done += st;
                    ++launches;
                }
                cover = cover && done == n && (h8 || h4 || launches == n);
            }
    check(cover, "float dispatch: GEMV loop steps cover n tokens (8 / 4 / 1 by the instances present)");
}

#ifdef WHIRL_SOURCE_DIR
// The Model forward sources as one string: src/model/qwen35/forward/*.cpp in name order (arch025 R-7 split forward.cpp into
// forward/ in steps F1..F4; source checks read all of them). Empty when forward/ holds no readable .cpp.
std::string readSource(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string forwardSources() {
    const std::filesystem::path model = std::filesystem::path(WHIRL_SOURCE_DIR) / "src" / "model" / "qwen35";  // arch025-M5
    std::vector<std::filesystem::path> parts;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(model / "forward", ec))
        if (e.path().extension() == ".cpp") parts.push_back(e.path());
    std::sort(parts.begin(), parts.end());
    std::string all;
    for (const auto& p : parts) {
        const std::string s = readSource(p);
        if (s.empty()) return {};
        if (!all.empty()) all += "\n";
        all += s;
    }
    return all;
}
#endif

// OVH-C1: the MTP draft window (Model::attn_win) is set only around the MTP draft attention and restored
// when that attention throws. (a) Model::draftAttn, through the attnBlock test hook (throws before any
// GPU work): the hook sees the draft window, and attn_win is back to its previous value after the throw.
// (b) both MTP call sites in the forward sources (src/model/qwen35/forward/*.cpp, arch025 R-7 split)
// go through draftAttn and nothing else assigns attn_win (a call site reverted to
// "attn_win = ...; attnBlock(); attn_win = 0;" fails here).
void testDraftWindowRestore() {
    struct Seen {
        std::int32_t win = -1;
        int calls = 0;
    } seen;
    q::Model m;
    m.num_plan.flags.draft_window = 16384;
    m.num_plan.flags.draft_window_min = 65536;
    m.attn_test_ctx = &seen;
    m.attn_test_hook = [](void* ctx, std::int32_t win) {
        auto* s = static_cast<Seen*>(ctx);
        s->win = win;
        ++s->calls;
        throw q::ModelError("TestThrow", "attnBlock failed");
    };
    for (const std::int32_t before : {0, 7}) {
        m.attn_win = before;
        bool threw = false;
        try {
            m.draftAttn(q::AttnW{}, 1);
        } catch (const q::ModelError&) {
            threw = true;
        }
        check(threw && seen.win == q::draftWindowArg(16384, 65536) && seen.win != 0,
              "OVH-C1: draftAttn runs attnBlock with the draft window");
        check(m.attn_win == before, "OVH-C1: attn_win restored after the draft attention threw (before = " + std::to_string(before) + ")");
    }
    check(seen.calls == 2, "OVH-C1: test hook reached");
#ifdef WHIRL_SOURCE_DIR
    const std::string fw = forwardSources();
    check(!fw.empty(), "OVH-C1: src/model/qwen35/forward/*.cpp readable");
    std::size_t sites = 0, raw_mtp_attn = 0, assigns = 0;
    for (std::size_t p = fw.find("draftAttn(mw.attn, n)"); p != std::string::npos; p = fw.find("draftAttn(mw.attn, n)", p + 1)) ++sites;
    for (std::size_t p = fw.find("attnBlock(mw.attn"); p != std::string::npos; p = fw.find("attnBlock(mw.attn", p + 1)) ++raw_mtp_attn;
    const std::regex asg(R"(\battn_win\s*=[^=])");
    for (auto it = std::sregex_iterator(fw.begin(), fw.end(), asg); it != std::sregex_iterator(); ++it) ++assigns;
    check(sites == 2 && raw_mtp_attn == 0 && assigns == 0,
          std::format("OVH-C1: both MTP call sites use draftAttn ({} sites, {} raw MTP attnBlock calls, {} attn_win assignments)", sites,
                      raw_mtp_attn, assigns));
#endif
}

// arch025-F1 (R-7, PLAN C8): the matmul dispatch lives in src/model/qwen35/forward/dispatch.cpp (M5) and nowhere else, and
// the shared helpers ti / I / D in src/model/qwen35/forward_internal.h stay inside an anonymous namespace (internal linkage per
// forward TU, as when they were file-local to forward.cpp); no public header includes the internal header.
// arch025-F2: draftAttn / attnBlock / prefillAttn only in forward/attn.cpp, ffnBlock / moeBlock only in forward/ffn.cpp.
// arch025-F3: gdnLayer / gdnSegsBatch / gdnSegsSingle / gdnChunked / gdnScan only in forward/gdn.cpp, and Model::run
// calls gdnLayer exactly once (the extracted DeltaNet branch).
// arch025-F4: src/model/forward.cpp is gone; the drivers in forward/run.cpp, MTP / verify / commitSeq in
// forward/mtp_verify.cpp, the prefill drivers in forward/prefill.cpp, the vision rows in forward/vision_rows.cpp.
// Every forward function is defined in exactly one of the eight forward/*.cpp, its home below (as a qwen35::Context
// member since arch025-lane2 N9 S3).
void testForwardSplit() {
#ifdef WHIRL_SOURCE_DIR
    const std::filesystem::path root(WHIRL_SOURCE_DIR);
    check(!std::filesystem::exists(root / "src/model/forward.cpp"), "forward split: src/model/forward.cpp removed (F4)");
    const char* const names[] = {"run", "mtp_verify", "prefill", "vision_rows", "dispatch", "attn", "ffn", "gdn"};
    std::vector<std::string> src;
    for (const char* n : names) {
        src.push_back(readSource(root / "src/model/qwen35/forward" / (std::string(n) + ".cpp")));
        check(!src.back().empty(), std::string("forward split: forward/") + n + ".cpp readable");
        check(src.back().find("#include \"../forward_internal.h\"") != std::string::npos,
              std::string("forward split: forward/") + n + ".cpp includes forward_internal.h");
    }
    const std::string hdr = readSource(root / "src/model/qwen35/forward_internal.h");
    check(!hdr.empty(), "forward split: forward_internal.h readable");
    struct Home {
        const char* fn;
        std::size_t at;  // index into names
    };
    const Home homes[] = {
        // F4 run.cpp
        {"void Context::forward(", 0}, {"void Context::decodeStep(", 0}, {"void Context::decodeStepLaunches(", 0},
        {"u32 Context::beginDecode(", 0}, {"void Context::run(", 0}, {"std::size_t Context::lendScratch(", 0},
        // arch025-n8b3: Context::step moved verbatim from dispatch.cpp to run.cpp, next to Context::forward (its only
        // callee), so dispatch.cpp calls nothing in the other forward files and links alone (forward.dispatch manifest)
        {"void Context::step(", 0},
        // F4 mtp_verify.cpp
        {"void Context::setTokensDev(", 1}, {"DevPtr Context::ctlSlot(", 1}, {"void Context::setTokens(", 1},
        {"u32 Context::mtpForward(", 1}, {"void Context::mtpEnqueue(", 1}, {"void Context::captureLayerInput(", 1},
        {"void Context::commitSeq(", 1}, {"u32 Context::verifyBatchEnqueue(", 1}, {"void Context::mtpBatchStepEx(", 1},
        {"void Context::readCtl(", 1}, {"void Context::draftHeadMatmul(", 1}, {"void Context::argmaxRows(", 1},
        {"void Context::argmaxRowsEnqueue(", 1}, {"void Context::verifyEnqueueEx(", 1}, {"Context::Cycle Context::readCycle(", 1},
        {"void Context::verify(", 1}, {"void Context::restoreSnapshot(", 1},
        // F4 prefill.cpp
        {"void Context::prefillWithMtp(", 2}, {"void Context::prefillMtpChunk(", 2}, {"bool Context::canSegment(", 2},
        {"void Context::prefillSegs(", 2}, {"void Context::segLogitsToFront(", 2}, {"void Context::prefill(", 2},
        {"u32 Context::argmax(", 2}, {"void Context::readLogits(", 2},
        // F4 vision_rows.cpp
        {"bool Context::visAny(", 3}, {"const VisMap* Context::visOf(", 3}, {"void Context::visBegin(", 3}, {"void Context::visEnsure(", 3},
        {"void Context::visRelease(", 3}, {"void Context::visRow(", 3}, {"void Context::visCommit(", 3}, {"void Context::visRowsCur(", 3},
        {"void Context::injectRows(", 3},
        // F1 dispatch.cpp
        {"void Context::mark(", 4}, {"void Context::gemvLaunch(", 4}, {"void Context::matmul(", 4}, {"void Context::gemmF16(", 4},
        {"void Context::gemmPlanLaunch(", 4},  // v0252-pp2k2: one launch of a gemmF16 piece
        {"ops::GemmFlags Context::gemmFlags(", 4}, {"bool Context::fused(", 4},
        // F2 attn.cpp / ffn.cpp
        {"void Context::draftAttn(", 5}, {"void Context::attnBlock(", 5}, {"void Context::prefillAttn(", 5},
        {"void Context::ffnBlock(", 6}, {"void Context::moeBlock(", 6},
        // F3 gdn.cpp
        {"void Context::gdnLayer(", 7}, {"GdnSegs Context::gdnSegsBatch(", 7}, {"GdnSegs Context::gdnSegsSingle(", 7},
        {"void Context::gdnChunked(", 7}, {"void Context::gdnScan(", 7},
    };
    for (const Home& h : homes) {
        bool once = true;
        for (std::size_t i = 0; i < src.size(); ++i) {
            const std::size_t p = src[i].find(h.fn);
            once = once && ((p != std::string::npos) == (i == h.at)) && (p == std::string::npos || src[i].find(h.fn, p + 1) == std::string::npos);
        }
        check(once, std::string("forward split: ") + h.fn + " defined in forward/" + names[h.at] + ".cpp only");
    }
    {
        // arch025-F3: the DeltaNet branch of Model::run is the single gdnLayer call; F4: run.cpp holds no other copy of
        // the branch head (commitSeq's own `const GdnW& g = L.gdn;` moved to mtp_verify.cpp with it)
        const std::string& run = src[0];
        const std::size_t r = run.find("void Context::run(u32 n) {");
        const std::size_t c = run.find("gdnLayer(i, L.gdn, n, gdn_in2);");
        check(r != std::string::npos && c != std::string::npos && c > r && run.find("gdnLayer(") == c &&
                  run.find("gdnLayer(", c + 1) == std::string::npos && run.find("const GdnW& g = L.gdn;") == std::string::npos,
              "forward split: Model::run calls gdnLayer once (F3 extract-method)");
        check(src[1].find("const GdnW& g = L.gdn;") != std::string::npos, "forward split: commitSeq's DeltaNet state in mtp_verify.cpp (F4)");
    }
    const std::size_t anon = hdr.find("namespace {"), close = hdr.find("}  // namespace\n");
    bool inside = anon != std::string::npos && close != std::string::npos && anon < close;
    for (const char* h : {"constexpr std::size_t ti(", "inline i32 I(", "hip::Dim3 D("}) {
        const std::size_t p = hdr.find(h);
        inside = inside && p != std::string::npos && p > anon && p < close;
    }
    check(inside, "forward split: ti / I / D inside the anonymous namespace of forward_internal.h (C8)");
    bool leaked = false;
    std::error_code ec;
    for (const auto& e : std::filesystem::recursive_directory_iterator(root / "include", ec))
        if (e.is_regular_file() && readSource(e.path()).find("forward_internal.h") != std::string::npos) leaked = true;
    check(!leaked, "forward split: no public header includes forward_internal.h");
    // arch025-lane2 N9 S3: the forward functions are qwen35::Context members (src/model/qwen35/context.h) and the forward
    // sources never see class Model: neither forward_internal.h nor a forward/*.cpp includes whirl/model.h, none
    // names Model:: in its code (comments may still say "Model::run")
    check(hdr.find("#include \"model/qwen35/context.h\"") != std::string::npos && hdr.find("whirl/model.h\"") == std::string::npos,
          "forward split: forward_internal.h includes context.h, not whirl/model.h (N9 S3)");
    for (std::size_t i = 0; i < src.size(); ++i) {
        bool model_code = false;
        std::size_t p = 0;
        while (p < src[i].size()) {
            std::size_t e = src[i].find('\n', p);
            if (e == std::string::npos) e = src[i].size();
            const std::string code = src[i].substr(p, std::min(e, src[i].find("//", p)) - p);
            model_code = model_code || code.find("Model::") != std::string::npos;
            p = e + 1;
        }
        check(src[i].find("whirl/model.h\"") == std::string::npos && !model_code,
              std::string("forward split: forward/") + names[i] + ".cpp: no whirl/model.h, no Model:: in the code (N9 S3)");
    }
#endif
}

// arch024-S11c (F-6, S11b mutant Q2): the KV page layout of one layer per format (whirl/kv_layout.h, the rows of
// ServerModel::kvArrays) and the KV bytes the model sizes the pool with (Model::kvBytesPerTokenFmt) must agree: the
// server compares the two (server_main.cpp page_row == per_tok) and turns the RAM tier off silently when they differ.
void testKvLayout() {
    using whirl::kv::Part;
    const std::uint64_t e = 4ull * 256;  // Swift-1.5 27B: n_head_kv 4 x head_dim 256
    using F = whirl::KvFormat;
    struct Fmt {
        const char* name;
        F fmt;
        std::vector<std::pair<Part, std::uint64_t>> want;
    };
    // (arch025-N3: q8 added; the same rows as q8h, the rotation is not a layout property)
    const std::vector<Fmt> fmts = {
        {"f16", F::f16, {{Part::k, 2 * e}, {Part::v, 2 * e}}},
        {"q8", F::q8, {{Part::k, e}, {Part::v, e}, {Part::k_scale, e / 16}, {Part::v_scale, e / 16}}},
        {"q8h", F::q8h, {{Part::k, e}, {Part::v, e}, {Part::k_scale, e / 16}, {Part::v_scale, e / 16}}},
        {"q8v", F::q8v, {{Part::k, 2 * e}, {Part::v, e}, {Part::v_scale, e / 16}}},
        {"q4", F::q4, {{Part::k, e / 2}, {Part::v, e / 2}, {Part::k_scale, e / 16}, {Part::v_scale, e / 16}}},
    };
    for (const Fmt& f : fmts) {
        check(std::string(whirl::kvFormatName(f.fmt)) == f.name, std::format("kv layout {}: name", f.name));
        const whirl::kv::LayerRows L = whirl::kv::layerRows(e, f.fmt);
        bool same = L.n == f.want.size();
        for (std::size_t i = 0; same && i < L.n; ++i) same = L.a[i].part == f.want[i].first && L.a[i].bytes == f.want[i].second;
        check(same, std::format("kv layout {}: arrays and row bytes in page order", f.name));
        check(L.total() == whirl::kv::layerBytes(e, f.fmt),
              std::format("kv layout {}: page row {} == model KV bytes per token per layer {}", f.name, L.total(),
                          whirl::kv::layerBytes(e, f.fmt)));
    }
}

// arch025-N3-r1 (review A2, mutant n3-kvname-q8h): Model::kvName() is the KV part of the tier fingerprint
// (server_main.cpp tierFingerprint id.kv_name -> cache/fingerprint.cpp "kv {}"), not only log text: q8 and q8h have the
// same page bytes, so the name is what tells their tier entries apart. The full strings of the five formats (as at
// d062129 loader.cpp:813-817) and all five pairwise different. A host-only Model: kvName reads kv_fmt alone.
void testKvName() {
    using F = whirl::KvFormat;
    const std::pair<F, const char*> want[] = {
        {F::f16, "f16"},
        {F::q8, "q8 (int8 + f16 scale / 32)"},
        {F::q8h, "q8h (int8 + f16 scale / 32, Hadamard-rotated q/k)"},
        {F::q8v, "q8v (K f16, V int8 + f16 scale / 32)"},
        {F::q4, "q4 (4-bit + f16 scale / 32, Hadamard-rotated q/k)"},
    };
    std::vector<std::string> got;
    for (const auto& [fmt, name] : want) {
        q::Model m;
        m.fixFormat(fmt);  // (arch025-M2: the format is KvPool's, fixed once)
        got.emplace_back(m.kvName());
        check(got.back() == name, std::format("kv name {}: '{}' == '{}'", whirl::kvFormatName(fmt), got.back(), name));
    }
    for (std::size_t i = 0; i < got.size(); ++i)
        for (std::size_t j = i + 1; j < got.size(); ++j)
            check(got[i] != got[j], std::format("kv name: formats {} and {} print the same name '{}' (one tier fingerprint)", i, j, got[i]));
}

// arch025-N3-r1 (review C1): LoadEstimate::kvPerToken, the one map from the estimated KV format to the bytes per token
// the pre-load estimates size with (was the same ternary at loader.cpp's UMA check and the server's two estimates)
void testKvPerToken() {
    using F = whirl::KvFormat;
    q::LoadEstimate e;
    e.kv_f16 = 1001;
    e.kv_q8v = 1002;
    e.kv_q8h = 1003;
    e.kv_q4 = 1004;
    const std::pair<F, std::uint64_t> want[] = {{F::f16, 1001}, {F::q8, 1003}, {F::q8h, 1003}, {F::q8v, 1002}, {F::q4, 1004}};
    for (const auto& [fmt, bytes] : want)
        check(e.kvPerToken(fmt) == bytes, std::format("kv per token {}: {} == {}", whirl::kvFormatName(fmt), e.kvPerToken(fmt), bytes));
}

// arch024-S11c (F-8, S11b mutant D1): ~Model releases in the order of before arch024 S11 (graph, rpos, allocations in
// order, pinned embedding, stream), not in reverse declaration order (which frees the stream before the buffers).
// The handles carry their Backend (device/handles.h), so a recording Backend observes the order without a GPU.
class ReleaseLog final : public whirl::device::Backend {
    using DevPtr = whirl::device::DevPtr;
    using Stream = whirl::device::Stream;
    using Event = whirl::device::Event;

public:
    std::vector<std::string> log;
    void copyAsync(DevPtr, DevPtr, std::uint64_t, Stream) override {}
    void download(void*, DevPtr, std::uint64_t) override {}
    Stream streamCreateNonBlocking() override { return reinterpret_cast<Stream>(0x5100); }
    void streamDestroy(Stream s) override { log.push_back(std::format("stream {:x}", reinterpret_cast<std::uintptr_t>(s))); }
    void streamSync(Stream) override {}
    void streamWaitEvent(Stream, Event) override {}
    Event eventCreate() override { return reinterpret_cast<Event>(0x5200); }
    void eventDestroy(Event) override { log.push_back("event"); }
    void eventRecord(Event, Stream) override {}
    bool eventDone(Event) override { return true; }
    void eventSync(Event) override {}
    void* hostMalloc(std::uint64_t) override { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x7000 + 0x100 * host_++)); }
    void hostFree(void* p) override { log.push_back(std::format("host {:x}", reinterpret_cast<std::uintptr_t>(p))); }
    DevPtr malloc(std::uint64_t) override { return 0x1000 + 0x100 * dev_++; }
    void free(DevPtr p) override { log.push_back(std::format("dev {:x}", p)); }
    void setDevice(int) override {}
    const char* lastErrorString() const override { return "release log"; }
    whirl::hip::MemInfo memInfo() override { return {}; }
    whirl::hip::WddmMemInfo wddmMemInfo() override { return {}; }
    whirl::hip::LocalMemSnap localMemSnap() override { return {}; }
    whirl::hip::UmaMem umaMemory(int) override { return {}; }

private:
    int host_ = 0, dev_ = 0;
};

void testModelReleaseOrder() {
    namespace dv = whirl::device;
    ReleaseLog b;
    {
        q::Model m;
        m.embd_host = dv::PinnedBuf::alloc(b, 64);                                     // host 7000
        for (int i = 0; i < 3; ++i) m.allocations.push_back(dv::DevBuf::alloc(b, 64));  // dev 1000, 1100, 1200
        m.stream_own = dv::StreamH::adopt(b, reinterpret_cast<dv::Stream>(0x5100));
        m.rpos_own = dv::DevBuf::alloc(b, 64);  // dev 1300
    }
    const std::vector<std::string> want = {"dev 1300", "dev 1000", "dev 1100", "dev 1200", "host 7000", "stream 5100"};
    std::string got;
    for (const std::string& s : b.log) got += s + "; ";
    check(b.log == want, "~Model release order: rpos, allocations in order, pinned embedding, stream (got " + got + ")");
}

// arch025-S0a: the baseline dumps. execDump: one "D exec: key=value" line per member, deterministic, covering the
// numerics flags; kvLine: the chooseKv inputs and result on one line; switchOn (was envOn): unset / "" / "0" are off.
#define BCHECK(x) check((x), "baseline dumps: " #x)  // message form; CHECK (tests/test_check.h) prints file:line
void testBaselineDumps() {
    namespace nu = whirl::numerics;
    q::Model m;
    const std::string a = q::execDump(m);
    BCHECK(a == q::execDump(m));
    std::size_t lines = 0;
    for (std::size_t p = 0; p < a.size();) {
        const std::size_t e = a.find('\n', p);
        BCHECK(e != std::string::npos);
        BCHECK(a.compare(p, 8, "D exec: ") == 0);
        BCHECK(a.find('=', p) < e);
        ++lines;
        p = e + 1;
    }
    BCHECK(lines > 100);
    for (const char* k : {"D exec: kv_q8=1\n", "D exec: kv_q4=0\n", "D exec: prec_dec=0\n", "D exec: fd_splits=64\n",
                          "D exec: kv_mode=automatic\n", "D exec: gdn_strix_min=256\n", "D exec: relax.k=4\n", "D exec: arch=gfx1201\n",
                          "D exec: moe_rbf=1\n", "D exec: num_req.mode=precise\n", "D exec: kv_choice.kv=f16\n"})
        BCHECK(a.find(k) != std::string::npos);
    BCHECK(a.find("D exec: num_plan=numerics: ") != std::string::npos);
    BCHECK(a.find("D exec: tune=") != std::string::npos);
    // arch025-execdump-f7: the three F7 forward switches are in the dump (defaults: off, on, -1)
    for (const char* k : {"D exec: head_gemvx=0\n", "D exec: prec_gemvh=1\n", "D exec: prec_gs=-1\n"}) BCHECK(a.find(k) != std::string::npos);
    {
        q::Model m2;
        m2.head_gemvx = true;
        m2.prec_gemvh = false;
        m2.prec_gs = 2;
        const std::string d = q::execDump(m2);
        BCHECK(d.find("D exec: head_gemvx=1\n") != std::string::npos);
        BCHECK(d.find("D exec: prec_gemvh=0\n") != std::string::npos);
        BCHECK(d.find("D exec: prec_gs=2\n") != std::string::npos);
    }
    // v0251-a3port: the gemmfq switches are in the dump (defaults: -1 = the device default, 1025)
    for (const char* k : {"D exec: fdq=-1\n", "D exec: fdq_min=1025\n"}) BCHECK(a.find(k) != std::string::npos);
    {
        q::Model m3;
        m3.fdq = 0;
        m3.fdq_min = 2048;
        const std::string d = q::execDump(m3);
        BCHECK(d.find("D exec: fdq=0\n") != std::string::npos && d.find("D exec: fdq_min=2048\n") != std::string::npos);
    }
    m.fixFormat(whirl::KvFormat::q8h);  // one property changes one line (q8 -> q8h: the rotation)
    const std::string b = q::execDump(m);
    BCHECK(b != a);
    BCHECK(b.find("D exec: kv_rot=1\n") != std::string::npos);
    {
        std::size_t diff_lines = 0;
        for (std::size_t p = 0, r = 0; p < a.size() && r < b.size();) {
            const std::size_t e = a.find('\n', p), f = b.find('\n', r);
            diff_lines += a.compare(p, e - p, b, r, f - r) != 0 ? 1 : 0;
            p = e + 1;
            r = f + 1;
        }
        BCHECK(diff_lines == 1);
    }
    // the four KV keys are the properties of the format (arch025-N3: were four Model bools)
    for (const whirl::KvFormat f : {whirl::KvFormat::f16, whirl::KvFormat::q8, whirl::KvFormat::q8h, whirl::KvFormat::q8v, whirl::KvFormat::q4}) {
        q::Model mf;  // (arch025-M2: a fresh Model per format, the format is fixed once)
        mf.fixFormat(f);
        const std::string d = q::execDump(mf);
        const bool q8 = f != whirl::KvFormat::f16, rot = f == whirl::KvFormat::q8h || f == whirl::KvFormat::q4;
        BCHECK(d.find(std::format("D exec: kv_q8={}\nD exec: kv_rot={}\nD exec: kv_kf16={}\nD exec: kv_q4={}\n", q8 ? 1 : 0, rot ? 1 : 0,
                                 f == whirl::KvFormat::q8v ? 1 : 0, f == whirl::KvFormat::q4 ? 1 : 0)) != std::string::npos);
    }
    m.kv_req = whirl::KvFormat::q8v;
    BCHECK(q::execDump(m).find("D exec: kv_mode=q8v\n") != std::string::npos);
    const nu::Request r = nu::parseMode("balance", "test");
    const nu::KvCaps caps{true, false, true, false};
    const nu::KvChoice c = nu::chooseKv(r, false, caps, std::nullopt);
    const std::string l = whirl::dump::kvLine("loader.load", r, false, caps, std::nullopt, c);
    BCHECK(l.rfind("D kv: site=loader.load mode=balance items=0x", 0) == 0);
    BCHECK(l.find(" moe=0 caps=q8h:1,q8v:0,q4:1,fast_q8h:0 forced=none -> kv=") != std::string::npos);
    BCHECK(l.find(std::string("-> kv=") + whirl::kvFormatName(c.kv) + " debug=0 why=" + c.why) != std::string::npos);
    const nu::KvChoice cf = nu::chooseKv(r, true, caps, whirl::KvFormat::f16);
    const std::string lf = whirl::dump::kvLine("server.est_uma", r, true, caps, whirl::KvFormat::f16, cf);
    BCHECK(lf.find(" moe=1 ") != std::string::npos && lf.find(" forced=f16 -> kv=f16 debug=1 ") != std::string::npos);
    BCHECK(&whirl::dump::kv("x", r, false, caps, std::nullopt, c) == &c);  // passes the choice through
    _putenv_s("WHIRL_S0A_DUMP_T", "");
    BCHECK(!whirl::dump::switchOn("S0A_DUMP_T"));
    _putenv_s("WHIRL_S0A_DUMP_T", "0");
    BCHECK(!whirl::dump::switchOn("S0A_DUMP_T"));
    _putenv_s("WHIRL_S0A_DUMP_T", "1");
    BCHECK(whirl::dump::switchOn("S0A_DUMP_T"));
    // arch025 PL1b: switchOn (platform::env::get) == the removed envOn (_dupenv_s, copied verbatim) for each value,
    // read on every call (a change between two calls is seen); gemvhWavesEnv == the removed std::atoi(std::getenv)
    {
        auto envOnRef = [](const char* name) {
            const std::string key = std::string("WHIRL_") + name;
            char* v = nullptr;
            std::size_t n = 0;
            if (_dupenv_s(&v, &n, key.c_str()) != 0 || v == nullptr) return false;
            const std::string s(v);
            std::free(v);
            return !s.empty() && s != "0";
        };
        char* gw0 = nullptr;
        std::size_t gwn = 0;
        (void)_dupenv_s(&gw0, &gwn, "WHIRL_GEMVH_WAVES");
        const std::string gw_saved = gw0 ? gw0 : "";
        const bool gw_had = gw0 != nullptr;
        std::free(gw0);
        const char* vals[] = {nullptr, "0", "1", "00", "2", " 0", "0 ", "off", "8", "-3", "abc", "12x", " 7", "\xe4\xb8\xad"};
        int cells = 0;
        for (const char* v : vals) {
            _putenv_s("WHIRL_S0A_DUMP_T", v ? v : "");
            BCHECK(whirl::dump::switchOn("S0A_DUMP_T") == envOnRef("S0A_DUMP_T"));
            _putenv_s("WHIRL_GEMVH_WAVES", v ? v : "");
            const char* e = std::getenv("WHIRL_GEMVH_WAVES");
            BCHECK(whirl::kernels::gemvhWavesEnv() == (e ? std::atoi(e) : 0));
            ++cells;
        }
        BCHECK(cells == 14);
        _putenv_s("WHIRL_GEMVH_WAVES", gw_had ? gw_saved.c_str() : "");
    }
    _putenv_s("WHIRL_S0A_DUMP_T", "");
    BCHECK(!whirl::dump::dumpOnly());  // only the --dump-only argument sets it
    // bug-cli-dumponly: the commands that reach loadOrTune take --dump-only, the others refuse it (naming the command)
    for (const char* cmd : {"chat", "bench", "seqtest", "golden", "serve"}) BCHECK(whirl::dump::dumpOnlyRefusal(cmd).empty());
    for (const char* cmd : {"selftest", "devices", "dflash-check", "vis-encode"}) {
        const std::string why = whirl::dump::dumpOnlyRefusal(cmd);
        BCHECK(why.find("does not support --dump-only") != std::string::npos && why.find(cmd) != std::string::npos);
        BCHECK(why.find('\n') == std::string::npos);
    }
    BCHECK(!whirl::dump::dumpOnly());  // asking does not set it
}
#undef CHECK

// arch025-N1: environment -> Model field table (black box over the process environment, so the same test runs on the
// code before and after the EnvSnapshot change). Each case sets WHIRL_<name> variables, runs loadOrTune on a host-only
// Model (no layers, null kernels, an empty cached tune table in a private LOCALAPPDATA, so nothing reaches the GPU),
// applyGemvEnv, kvRequestFromEnv (was kvModeFromEnv) or resolveFdSplits, and records what changed against the same call with no variable set:
// the execDump lines (every scalar Model member, the numerics plan, the tune table), the loadOrTune log lines and an
// exception. The expected table tests/model/env_table.expected.txt was written by the code BEFORE N1 (eeb79c2):
// WHIRL_TEST_ENV_TABLE_WRITE=<file> writes the actual table instead of comparing. bug-fastonly re-pinned only the
// WHIRL_RELAX (!= 0) and WHIRL_KV=q4 rows (precise / balance refuse the fast-only items: the plan stays, a load-log
// note; checked by scratch/bug_fastonly/envtab_check.py); every other row is still the pre-N1 table.
namespace envtab {
namespace fs = std::filesystem;

struct Var {
    const char* name;   // without WHIRL_
    const char* value;  // nullptr = not set
};
struct Case {
    std::string id;
    int kind;  // model variant, see makeModel
    std::vector<Var> vars;
};

// _putenv_s(k, "") removes the variable (the CRT copy _dupenv_s reads), so "set to empty" cannot be made in-process;
// the empty-string rows are tested on EnvSnapshot values (testEnvSnapshot)
void setEnv(const char* name, const char* value) {
    const std::string k = std::string("WHIRL_") + name;
    _putenv_s(k.c_str(), value != nullptr ? value : "");
}

// 0 d1201: gfx1201 dense, no MXFP4, balance   1 mx1201: gfx1201 MXFP4 dense, balance   2 sx1151: gfx1151 dense with
// the strix DeltaNet kernels present (fake handles), balance   3 moe1201: gfx1201 MoE MXFP4, balance
// 4 pre1201: gfx1201 dense, precise
const char* const k_kind_names[] = {"d1201", "mx1201", "sx1151", "moe1201", "pre1201"};

std::unique_ptr<q::Model> makeModel(int kind) {
    namespace nu = whirl::numerics;
    auto m = std::make_unique<q::Model>();
    const bool moe = kind == 3;
    m->cfg.moe = moe;
    if (kind == 1 || kind == 3) m->type_bytes[static_cast<std::size_t>(gguf::GgmlType::mxfp4)] = 1;
    if (kind == 2) {
        static int fake = 0;
        m->arch = hip::Arch::gfx1151;
        m->k.gdn_sx_prep = &fake;  // only compared against nullptr by loadOrTune
        m->k.gdn_sx_scan = &fake;
        m->cfg.d_state = 128;
        m->cfg.n_k_heads = 1;
        m->cfg.n_v_heads = 1;
        m->cfg.d_inner = 128;
    }
    m->num_req = nu::forModel(nu::parseMode(kind == 4 ? "precise" : "balance", "test"), moe);
    return m;
}

std::vector<std::string> splitLines(const std::string& s) {
    std::vector<std::string> v;
    for (std::size_t p = 0; p < s.size();) {
        std::size_t e = s.find('\n', p);
        if (e == std::string::npos) e = s.size();
        v.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return v;
}

// Everything a loadOrTune call leaves behind, one line each.
// snap: the values as LoadOptions::env would give them (Model::env_snap); null = the process environment
std::string tuneOutput(int kind, const std::string& model_path, std::shared_ptr<const whirl::config::EnvSnapshot> snap = nullptr) {
    auto m = makeModel(kind);
    m->env_snap = std::move(snap);
    std::string log, err;
    try {
        q::loadOrTune(*m, model_path, log);
    } catch (const std::exception& e) {
        err = e.what();
    }
    std::string out = q::execDump(*m);
    for (const std::string& l : splitLines(log))
        if (l.find("prefill GEMM tune: cached (") == std::string::npos) out += "log: " + l + "\n";
    if (!err.empty()) out += "throw: " + err + "\n";
    return out;
}

std::string gemvOutput(std::shared_ptr<const whirl::config::EnvSnapshot> snap = nullptr) {
    auto m = makeModel(0);
    m->env_snap = std::move(snap);
    std::string err;
    try {
        q::applyGemvEnv(*m);
    } catch (const std::exception& e) {
        err = e.what();
    }
    std::string out = q::execDump(*m);
    if (!err.empty()) out += "throw: " + err + "\n";
    return out;
}

std::string kvOutput() {
    try {
        // arch025-N3: printed in the pre-N3 KvMode numbering (automatic 0, f16 1 .. q4 5) so the pinned table stays
        // byte-identical; since N3 "auto" and unset are the same request (nullopt), told apart here by the variable
        const auto k = q::kvRequestFromEnv();
        const auto raw = whirl::config::EnvSnapshot::capture().kv;
        if (k) return "kvModeFromEnv=" + std::to_string(1 + static_cast<int>(*k)) + "\n";
        return raw && *raw == "auto" ? "kvModeFromEnv=0\n" : "kvModeFromEnv=nullopt\n";
    } catch (const std::exception& e) {
        return std::string("throw: ") + e.what() + "\n";
    }
}

std::string fdOutput() {
    return "resolveFdSplits(q4)=" + std::to_string(q::resolveFdSplits(whirl::KvFormat::q4)) +
           " resolveFdSplits(f16)=" + std::to_string(q::resolveFdSplits(whirl::KvFormat::f16)) +
           "\n";
}

// lines of `got` not in `base` (+) and of `base` not in `got` (-), in order
std::string diff(const std::string& base, const std::string& got) {
    const std::vector<std::string> b = splitLines(base), g = splitLines(got);
    std::string d;
    for (const std::string& l : g)
        if (std::find(b.begin(), b.end(), l) == b.end()) d += "+" + l + "\n";
    for (const std::string& l : b)
        if (std::find(g.begin(), g.end(), l) == g.end()) d += "-" + l + "\n";
    return d.empty() ? "(no change)\n" : d;
}

std::vector<Case> cases() {
    std::vector<Case> cs;
    auto add = [&](const std::string& what, int kind, std::vector<Var> vars) {
        std::string id = what + " " + k_kind_names[kind];
        for (const Var& v : vars) id += std::string(" ") + v.name + "=" + v.value;
        cs.push_back({id, kind, std::move(vars)});
    };
    auto each = [&](const char* name, std::initializer_list<const char*> vals, std::initializer_list<int> kinds) {
        for (int k : kinds)
            for (const char* v : vals) add("tune", k, {{name, v}});
    };
    // tune.cpp loadOrTune: on / off switches (`*v != "0"`) and the numeric ones
    for (const char* n : {"ACT_FUSE", "GEMMH", "GEMMHQ", "ATTN_KX", "ATTN_KG", "ATTN_DQF", "GDN_BA", "GDN_IN2"}) each(n, {"0", "1", "auto"}, {0});
    each("ATTN_SEG", {"0", "1", "auto", "1000", "256", "300x"}, {0});
    // numerics A/B switches (nu::noteSwitches over k_numerics_switches)
    for (const char* n : {"FD_SPLITS", "GEMV_MAX", "GV_NMAX", "GV_GROUP", "NO_FUSE", "FLOAT_GEMV", "GDN_SEQ", "NAIVE_ATTN", "DBG", "ATTN_WIDE",
                          "ATTN_DQ4", "ATTN_WS4", "MOE_BN"})
        each(n, {"0", "1", "auto"}, {0});
    for (const char* n : {"GDN_WMMA", "FFN_H16", "Q4_RELAXED"}) each(n, {"0", "1", "auto"}, {0, 1, 2});
    each("GDN_STRIX", {"0", "1", "auto"}, {0, 2});
    each("GDN_STRIX_MIN", {"0", "1", "auto", "100", "500"}, {2});
    each("FP8", {"0", "1", "auto"}, {0, 1, 3});
    each("FP8_MASK", {"0", "1", "auto", "5", "0x3", "zz"}, {1});
    each("G8T", {"0", "1"}, {1});
    each("MOE_FP8", {"0", "1", "auto"}, {3});
    add("tune", 3, {{"FP8", "0"}, {"MOE_FP8", "1"}});
    add("tune", 3, {{"FP8", "1"}, {"MOE_FP8", "0"}});
    add("tune", 1, {{"Q4_RELAXED", "1"}, {"GDN_WMMA", "0"}});
    add("tune", 1, {{"Q4_RELAXED", "1"}, {"FFN_H16", "0"}});
    each("KV", {"0", "1", "auto", "f16", "q8", "q4", "q8h"}, {0, 3});
    each("Q8DEC", {"0", "1", "auto"}, {0, 4});
    each("RELAX", {"0", "1", "auto"}, {0});
    each("SPEC_SAMPLE", {"0", "1", "auto"}, {0});
    for (const char* n : {"RELAX_K", "RELAX_ALPHA", "RELAX_EPS", "RELAX_DELTA"}) {
        const char* v = n == std::string("RELAX_K") ? "6" : n == std::string("RELAX_ALPHA") ? "0.5" : n == std::string("RELAX_EPS") ? "0.25" : "0.75";
        add("tune", 0, {{n, v}});
        add("tune", 0, {{"RELAX", "1"}, {n, v}});
        add("tune", 0, {{"RELAX", "1"}, {n, "0"}});
    }
    add("tune", 0, {{"RELAX", "1"}, {"RELAX_K", "abc"}});
    // config.cpp applyGemvEnv
    for (const char* n : {"GEMV_R", "GEMV_W", "GEMV_WH"})
        for (const char* v : {"0", "1", "auto", "2", "1:4", "3:2,7:1", "5:9"}) add("gemv", 0, {{n, v}});
    // loader.cpp kvRequestFromEnv / resolveFdSplits
    for (const char* v : {"0", "1", "auto", "f16", "q8", "q8h", "q8v", "q4", "Q8"}) add("kv", 0, {{"KV", v}});
    for (const char* v : {"0", "1", "auto", "64", "128", "192", "256", "100", "320", "128x"}) add("fd", 0, {{"FD_SPLITS", v}});
    return cs;
}

std::string table(const std::string& model_path) {
    std::string base_tune[5];
    for (int k = 0; k < 5; ++k) base_tune[k] = tuneOutput(k, model_path);
    const std::string base_gemv = gemvOutput(), base_kv = kvOutput(), base_fd = fdOutput();
    std::string t = "# arch025-N1 env table (tests/model/model_tests.cpp envtab). Base rows: the output with no WHIRL_* set.\n";
    for (int k = 0; k < 5; ++k) {
        t += std::string("== base tune ") + k_kind_names[k] + "\n";
        for (const std::string& l : splitLines(base_tune[k]))
            if (l.rfind("log: ", 0) == 0 || l.rfind("throw: ", 0) == 0 || l.rfind("D exec: num_plan=", 0) == 0) t += l + "\n";
    }
    t += "== base kv\n" + base_kv + "== base fd\n" + base_fd;
    for (const Case& c : cases()) {
        for (const Var& v : c.vars) setEnv(v.name, v.value);
        std::string got, base;
        if (c.id.rfind("tune", 0) == 0) {
            got = tuneOutput(c.kind, model_path);
            base = base_tune[c.kind];
        } else if (c.id.rfind("gemv", 0) == 0) {
            got = gemvOutput();
            base = base_gemv;
        } else if (c.id.rfind("kv", 0) == 0) {
            got = kvOutput();
            base = base_kv;
        } else {
            got = fdOutput();
            base = base_fd;
        }
        for (const Var& v : c.vars) setEnv(v.name, nullptr);
        t += "== " + c.id + "\n" + diff(base, got);
    }
    return t;
}

// The names the table sets (the reflection test checks every EnvSnapshot name against the tables).
std::vector<std::string> namesCovered() {
    std::vector<std::string> n;
    for (const Case& c : cases())
        for (const Var& v : c.vars)
            if (std::find(n.begin(), n.end(), v.name) == n.end()) n.push_back(v.name);
    return n;
}

}  // namespace envtab

void testEnvTable() {
    namespace fs = std::filesystem;
    const fs::path dir = whirl::test::testTmpBase() / L"envtab";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / L"whirl", ec);
    const fs::path model = dir / L"m.gguf";
    {
        std::ofstream(model, std::ios::binary) << "not a gguf: only its name and size go into the tune cache file name";
    }
    const std::string fsz = std::to_string(fs::file_size(model));
    for (hip::Arch a : {hip::Arch::gfx1201, hip::Arch::gfx1151}) {
        const fs::path c = dir / L"whirl" / ("tune4-m.gguf-" + fsz + whirl::device::profile(a).tune_cache_suffix + ".txt");
        std::ofstream(c, std::ios::binary) << "";  // an empty table: readTune accepts it for a Model without layers
        check(fs::exists(c), "env table: cached tune table written (else loadOrTune would tune on the GPU)");
    }
    char* old = nullptr;
    std::size_t old_len = 0;
    _dupenv_s(&old, &old_len, "LOCALAPPDATA");
    const std::string old_lad = old != nullptr ? old : "";
    std::free(old);
    _putenv_s("LOCALAPPDATA", dir.string().c_str());
    const std::string got = envtab::table(model.string());
    _putenv_s("LOCALAPPDATA", old_lad.c_str());
    char* w = nullptr;
    std::size_t wl = 0;
    if (_dupenv_s(&w, &wl, "WHIRL_TEST_ENV_TABLE_WRITE") == 0 && w != nullptr) {
        std::ofstream(w, std::ios::binary) << got;
        std::printf("env table: written to %s (%zu bytes)\n", w, got.size());
        std::free(w);
        return;
    }
    const fs::path exp_path = fs::path(WHIRL_SOURCE_DIR) / "tests" / "model" / "env_table.expected.txt";
    std::ifstream in(exp_path, std::ios::binary);
    const std::string exp((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(!exp.empty(), "env table: tests/model/env_table.expected.txt present");
    if (got == exp) {
        check(true, "env table: every case equals the pre-N1 table");
        return;
    }
    const std::vector<std::string> g = envtab::splitLines(got), e = envtab::splitLines(exp);
    std::size_t i = 0;
    while (i < g.size() && i < e.size() && g[i] == e[i]) ++i;
    std::string ctx;
    for (std::size_t j = i; j-- > 0;)
        if (g[j].rfind("== ", 0) == 0) {
            ctx = g[j];
            break;
        }
    check(false, "env table: differs from the pre-N1 table at line " + std::to_string(i + 1) + " (" + ctx + "): got '" +
                     (i < g.size() ? g[i] : "<end>") + "' expected '" + (i < e.size() ? e[i] : "<end>") + "'");
}

// arch025-N1: EnvSnapshot itself. (1) name -> field for every name, through capture() (the process environment) and
// fromValues(), in the states "not set", "", "0", "auto" and a normal value (plan C6: the raw value, unparsed);
// (2) flag() = envFlag; (3) unknown names are refused; (4) every black-box case gives the same output when the values
// come from an injected snapshot (LoadOptions::env -> Model::env_snap) as from the process environment; (5) the empty
// string, which the process-env table cannot set in-process, against the rule the pre-N1 code gives at each site
// (file:line of eeb79c2); (6) reflection: every name of EnvSnapshot::names() is set by at least one test here.
void testEnvSnapshot() {
    namespace fs = std::filesystem;
    using whirl::config::EnvSnapshot;
    using V = EnvSnapshot::Value;
    const auto& names = EnvSnapshot::names();
    // (1) and (6): unique names, unique fields
    for (std::size_t i = 0; i < names.size(); ++i)
        for (std::size_t j = i + 1; j < names.size(); ++j) {
            check(std::string(names[i].name) != names[j].name, std::string("env snapshot: duplicate name ") + names[i].name);
            check(names[i].field != names[j].field, std::string("env snapshot: two names, one field: ") + names[i].name);
        }
    for (const char* state : {"", "0", "auto", "17", "q8h"}) {
        for (const auto& e : names) {
            const std::string k = std::string("WHIRL_") + e.name;
            _putenv_s(k.c_str(), state);  // "" removes it (CRT): the capture must then say "not set"
            const EnvSnapshot c = EnvSnapshot::capture();
            const V want = *state ? V(state) : V();
            check(c.*e.field == want, std::string("env snapshot: capture ") + k + "='" + state + "' -> its field");
            check(c.get(e.name) == want, std::string("env snapshot: get(") + e.name + ") = its field");
            for (const auto& o : names)
                if (o.field != e.field) check(!(c.*o.field), std::string("env snapshot: capture ") + k + " leaves " + o.name + " unset");
            _putenv_s(k.c_str(), "");
            const EnvSnapshot f = EnvSnapshot::fromValues({{e.name, V(state)}});  // here "" is a set, empty value
            check(f.*e.field == V(state), std::string("env snapshot: fromValues ") + e.name + "='" + state + "' -> its field");
            check(f.get(e.name).has_value() && *f.get(e.name) == state, std::string("env snapshot: raw value kept: ") + e.name);
        }
    }
    {
        const EnvSnapshot none = EnvSnapshot::capture();  // test_env cleared WHIRL_*
        for (const auto& e : names) check(!(none.*e.field), std::string("env snapshot: not set -> nullopt: ") + e.name);
        bool threw = false;
        try {
            (void)none.get("NOT_A_NAME");
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(threw, "env snapshot: get of a name without a field throws logic_error");
        threw = false;
        try {
            (void)EnvSnapshot::fromValues({{"NOT_A_NAME", V("1")}});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "env snapshot: fromValues of a name without a field throws invalid_argument");
    }
    // (2) flag() == envFlag (config.cpp:29-33 of eeb79c2): not set -> def, else != "0"
    for (bool def : {false, true}) {
        check(EnvSnapshot::flag(V(), def) == def, "env snapshot: flag(not set) = default");
        check(EnvSnapshot::flag(V(""), def), "env snapshot: flag('') = on (envFlag: != \"0\")");
        check(!EnvSnapshot::flag(V("0"), def), "env snapshot: flag('0') = off");
        check(EnvSnapshot::flag(V("1"), def) && EnvSnapshot::flag(V("auto"), def) && EnvSnapshot::flag(V("00"), def), "env snapshot: flag('1'/'auto'/'00') = on");
        for (const char* v : {"0", "1", "auto", "00"}) {
            _putenv_s("WHIRL_N1_FLAG_T", v);
            check(whirl::envFlag("N1_FLAG_T", def) == EnvSnapshot::flag(V(v), def), std::string("env snapshot: flag == envFlag for ") + v);
        }
        _putenv_s("WHIRL_N1_FLAG_T", "");
        check(whirl::envFlag("N1_FLAG_T", def) == def, "env snapshot: envFlag(not set) = default");
    }
    // (4) injected snapshot == process environment, every black-box case
    const fs::path dir = whirl::test::testTmpBase() / L"envtab";  // made by testEnvTable
    const fs::path model = dir / L"m.gguf";
    char* old = nullptr;
    std::size_t old_len = 0;
    _dupenv_s(&old, &old_len, "LOCALAPPDATA");
    const std::string old_lad = old != nullptr ? old : "";
    std::free(old);
    _putenv_s("LOCALAPPDATA", dir.string().c_str());
    std::size_t same = 0, n_cases = 0;
    for (const envtab::Case& c : envtab::cases()) {
        if (c.id.rfind("tune", 0) != 0 && c.id.rfind("gemv", 0) != 0) continue;
        std::vector<std::pair<std::string, V>> vals;
        for (const envtab::Var& v : c.vars) vals.push_back({v.name, V(v.value)});
        const auto snap = std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues(vals));
        for (const envtab::Var& v : c.vars) envtab::setEnv(v.name, v.value);
        const bool tune = c.id.rfind("tune", 0) == 0;
        const std::string a = tune ? envtab::tuneOutput(c.kind, model.string()) : envtab::gemvOutput();
        for (const envtab::Var& v : c.vars) envtab::setEnv(v.name, nullptr);
        const std::string b = tune ? envtab::tuneOutput(c.kind, model.string(), snap) : envtab::gemvOutput(snap);
        ++n_cases;
        if (a == b) ++same;
        else check(false, "env snapshot: injected snapshot != process environment: " + c.id);
    }
    check(n_cases > 150 && same == n_cases, "env snapshot: " + std::to_string(same) + "/" + std::to_string(n_cases) + " cases equal injected vs process env");
    // (5) the empty string (only reachable through inheritance from the parent process): the rule of each pre-N1 site
    //   Unset:  `v && !v->empty()` sites (tune.cpp:944 KV, :950-951 Q8DEC, :963 RELAX, :968-971 RELAX_*, :975 SPEC_SAMPLE,
    //           numerics.cpp:292 the A/B switches), strtoul("") == 0 (:878 ATTN_SEG -> 0 = the default; loader.cpp:331
    //           FD_SPLITS out of range), parseNtList("") applies nothing (config.cpp:283-293 GEMV_*)
    //   As(x):  `*v != "0"` sites behave as "1" (:872-880, :864 G8T, :902 GDN_STRIX); :906 GDN_STRIX_MIN max(32, 0) as "0";
    //           :851-855 FP8_MASK stoul("") throws -> 7 as "zz"
    //   Text(x): as "1" except the override note quotes the value ("FP8=" for "FP8=1"): FP8, GDN_WMMA, FFN_H16,
    //           Q4_RELAXED, MOE_FP8 (applyOverride, numerics.cpp:298-311)
    enum class Rule { unset, as, text };
    struct E {
        const char* name;
        int kind;
        Rule rule;
        const char* as;
    };
    const E rules[] = {
        {"KV", 0, Rule::unset, nullptr},          {"Q8DEC", 0, Rule::unset, nullptr},       {"RELAX", 0, Rule::unset, nullptr},
        {"RELAX_K", 0, Rule::unset, nullptr},     {"RELAX_ALPHA", 0, Rule::unset, nullptr}, {"RELAX_EPS", 0, Rule::unset, nullptr},
        {"RELAX_DELTA", 0, Rule::unset, nullptr}, {"SPEC_SAMPLE", 0, Rule::unset, nullptr}, {"ATTN_SEG", 0, Rule::unset, nullptr},
        {"ACT_FUSE", 0, Rule::as, "1"},           {"GEMMH", 0, Rule::as, "1"},              {"GEMMHQ", 0, Rule::as, "1"},
        {"ATTN_KX", 0, Rule::as, "1"},            {"ATTN_KG", 0, Rule::as, "1"},            {"ATTN_DQF", 0, Rule::as, "1"},
        {"GDN_BA", 0, Rule::as, "1"},             {"GDN_IN2", 0, Rule::as, "1"},            {"G8T", 1, Rule::as, "1"},
        {"GDN_STRIX", 2, Rule::as, "1"},          {"GDN_STRIX_MIN", 2, Rule::as, "0"},      {"FP8_MASK", 1, Rule::as, "zz"},
        {"FP8", 1, Rule::text, "1"},              {"FP8", 3, Rule::text, "1"},              {"GDN_WMMA", 1, Rule::text, "1"},
        {"FFN_H16", 0, Rule::text, "1"},          {"Q4_RELAXED", 2, Rule::text, "1"},       {"MOE_FP8", 3, Rule::text, "1"},
    };
    std::vector<std::string> empty_names;
    auto run = [&](const char* name, int kind, const char* value) {
        const auto snap = std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues({{name, V(value)}}));
        return envtab::tuneOutput(kind, model.string(), snap);
    };
    for (const E& r : rules) {
        const std::string got = run(r.name, r.kind, "");
        std::string want = r.rule == Rule::unset ? envtab::tuneOutput(r.kind, model.string()) : run(r.name, r.kind, r.as);
        if (r.rule == Rule::text)
            for (std::size_t p = 0; (p = want.find(std::string(r.name) + "=1", p)) != std::string::npos;) want.erase(p + std::strlen(r.name) + 1, 1);
        check(got == want, std::string("env snapshot: ") + r.name + "='' (" + envtab::k_kind_names[r.kind] + ") as the pre-N1 site rule");
        empty_names.push_back(r.name);
    }
    for (const char* sw : {"FD_SPLITS", "GEMV_MAX", "GV_NMAX", "GV_GROUP", "NO_FUSE", "FLOAT_GEMV", "GDN_SEQ", "NAIVE_ATTN", "DBG", "ATTN_WIDE",
                           "ATTN_DQ4", "ATTN_WS4", "MOE_BN"}) {
        check(run(sw, 0, "") == envtab::tuneOutput(0, model.string()), std::string("env snapshot: switch ") + sw + "='' = not set (numerics.cpp:292)");
        empty_names.push_back(sw);
    }
    for (const char* g : {"GEMV_R", "GEMV_W", "GEMV_WH", "GEMV_K"}) {  // GEMV_K: v0251-a6port
        const auto snap = std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues({{g, V("")}}));
        check(envtab::gemvOutput(snap) == envtab::gemvOutput(), std::string("env snapshot: ") + g + "='' applies nothing (config.cpp:283-293)");
        empty_names.push_back(g);
    }
    _putenv_s("LOCALAPPDATA", old_lad.c_str());
    // (6) reflection: every snapshot name is set by the process-env table, by (5), or (the sites that only run in a
    // GPU load / at static initialisation) named here with the test that covers its value: flag() above for the
    // envFlag sites (loader.cpp MOE_*), capture / fromValues above for the raw value of the others
    const std::vector<std::string> covered = envtab::namesCovered();
    const char* const load_only[] = {"GEMV_BITWISE_FLOAT", "CODE_OBJECT", "MOE_MXW", "MOE_WIDE", "MOE_RBF", "MOEP_GU", "MOEP_DN", "MOEP_COMB", "MOE_RFUSE", "MOE_FUSE", "GEMVH_F32", "GEMVH_GRP", "GPU_SHARE", "GPU_WAIT", "DEVICE", "DFLASH_PROF",
                                     "HEAD_GEMVX", "PREC_GEMVH", "PREC_GS",  // these three: Model::load -> forwardEnv (testForwardEnv)
                                     "FDQ8S", "FDQ8S_MIN",  // v0251-a3port: Model::load -> fdqEnv (testFdqEnv)
                                     "ATTN_KGVAR",  // v0252-c1port: numerics loadFlags, not in the exec dump (unit testKgVarFlag)
                                     "ATTN_WS4R",  // v0252-ws4r97b: numerics loadFlags, not in the exec dump (unit testWs4rFlag)
                                     "ATTN_LSPLIT",  // v0252-l2split: numerics loadFlags, not in the exec dump (unit testLsplitFlag)
                                     "MOESKIP",  // v0252-f5: numerics loadOverrides, not in the exec dump (unit testMoeSkipPlan)
                                     "ARGMAX_MB",  // v0252-f1arg3: Model::load -> Context::argmaxMbMode (iso forward.mtp_verify argmax_mb)
                                     "ATTN_SX",  // v0252-strixc2: numerics loadFlags, not in the exec dump (unit testAttnSxFlag)
                                     "ATTN_I4QK",  // v0252-8sfp: numerics loadFlags, not in the exec dump (unit testAttnI4qkFlag)
                                     "W4A4_SIM",  // v0252-w4a4k2: numerics loadFlags, not in the exec dump (unit testW4a4SimFlag)
                                     "W4A4",  // v0252-w4a4p: numerics loadFlags, not in the exec dump (unit testW4a4Flag)
                                     "ATTN_I4PF",  // v0252-8sattn3: numerics loadFlags, not in the exec dump (unit testAttnI4pfFlag)
                                     "ATTN_SXN",  // v0252-attnsx: numerics loadFlags, not in the exec dump (unit testAttnSxnFlag)
                                     "ATTN_PFX",  // v0252-attnlat: numerics loadFlags, not in the exec dump (unit testAttnPfxFlag)
                                     "MOEP_GUW",  // v0252-8smoe: numerics loadFlags, not in the exec dump (unit testMoepGuwFlag)
                                     "MOEP_DHS", "MOEP_DNA", "MOEP_FQ",  // v0252-8smoe2: numerics loadFlags (unit testMoep2Flags)
                                     "DQ4_ORDER", "DQ4_MINKEYS",  // v0252-8sq4: numerics loadFlags (unit testDq4F8Flags)
                                     "DQ4_SPLITS",  // v0252-8sq5: numerics loadFlags, not in the exec dump (unit testDq4SplitsFlag)
                                     "HEADQ",  // v0252-headq: numerics loadOverrides, not in the exec dump (unit testHeadqPlan)
                                     "FAST_KVQ8H",  // v0252-8sq4: Model::load -> numerics::fastKvQ8hMoe (contract testFastKvQ8hMoe)
                                     "DQ_FULL",  // v0252-kvlong2: Model::load -> allocScratch dq_ctx (iso model.scratch dq_copy_covers_context)
                                     "GEMM_TAIL"};  // v0252-pp2k2: Model::load -> config::gemmTailEnv (iso env_snapshot, forward.dispatch gemm_tail_launches)
    for (const auto& e : names) {
        const bool in_table = std::find(covered.begin(), covered.end(), e.name) != covered.end();
        const bool in_empty = std::find(empty_names.begin(), empty_names.end(), e.name) != empty_names.end();
        bool in_load = false;
        for (const char* n : load_only) in_load = in_load || std::string(n) == e.name;
        check(in_table || in_empty || in_load, std::string("env snapshot: name read by no test: ") + e.name);
    }
    // the reverse: the names the five files read are all fields (a get() of a missing name would throw at load)
    for (const char* sw : {"FD_SPLITS", "GEMV_MAX", "GV_NMAX", "GV_GROUP", "NO_FUSE", "FLOAT_GEMV", "GDN_SEQ", "NAIVE_ATTN", "DBG", "ATTN_WIDE",
                           "ATTN_DQ4", "ATTN_WS4", "MOE_BN"}) {
        bool ok = true;
        try {
            (void)EnvSnapshot().get(sw);
        } catch (...) {
            ok = false;
        }
        check(ok, std::string("env snapshot: numerics switch has a field: ") + sw);
    }
    // the five files read the environment only through the snapshot (env_read_check counts the rest of the tree)
    for (const char* f : {"src/model/tune.cpp", "src/model/loader.cpp", "src/model/config.cpp", "src/model/device.cpp", "src/model/dflash.cpp"}) {
        std::ifstream in(fs::path(WHIRL_SOURCE_DIR) / f, std::ios::binary);
        const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(!src.empty(), std::string("env snapshot: read ") + f);
        static const std::regex rd(R"(\b(?:getenv|_dupenv_s|_wgetenv|envGet|envFlag)\s*\()");
        std::size_t n = 0;
        for (auto it = std::sregex_iterator(src.begin(), src.end(), rd); it != std::sregex_iterator(); ++it) {
            const std::size_t at = static_cast<std::size_t>(it->position());
            const std::size_t ls = src.rfind('\n', at) + 1;
            const std::string line = src.substr(ls, src.find('\n', at) - ls);
            if (line.find("localAppData") != std::string::npos || line.find("\"LOCALAPPDATA\"") != std::string::npos) continue;  // PL1
            if (line.find("//") != std::string::npos && line.find("//") < at - ls) continue;
            ++n;
        }
        check(n == 0, std::string("env snapshot: no direct env read left in ") + f + " (" + std::to_string(n) + ")");
    }
}

// arch025-F7: the forward's research switches (HEAD_GEMVX, PREC_GEMVH, PREC_GS) and the GV pair are Model members
// read once per load. (1) config::forwardEnv against the pre-F7 site expressions copied verbatim (forward.cpp:56,
// :245-252 at arch025-base; F7-oracle), on snapshot values (the empty string included) and through the process
// environment + capture(); (2) a host-only Model's defaults = "not set" and the old globals' initial values;
// (3) grep: nothing in src/ or tests/ writes one of the three names in-process (so "read once" cannot differ from
// "read at every call / first call" for any caller here), and product code writes only non-WHIRL_ names;
// (4) the forward files read no environment (env_read_check blocks them too).
namespace f7 {
// F7-oracle: the old reads, verbatim except the getenv argument
bool oldHeadGemvx(const char* v) {  // envFlag("HEAD_GEMVX", false)
    std::optional<std::string> o = v ? std::optional<std::string>(v) : std::nullopt;
    if (!o) return false;
    return *o != "0";
}
bool oldPrecGemvh(const char* v) { return v == nullptr || *v != '0'; }
int oldPrecGs(const char* v) { return v != nullptr && *v != 0 ? std::atoi(v) : -1; }
}  // namespace f7

// v0252-8sbadopt (PLAN V1-53): the gemmfq kernel names the table loader asks for per slot (src/kernels_host/kernels_abi.cpp
// loadMatmul; a pure function of WHIRL_FQ_RASTER, kernels::gemmFqNames). Unset: the product kernel in the slot and its
// grouped-raster twin gemmfq_<slot>g8_mxfp4 in MatmulKernels::gemmfq_grp (run where GemmFlags::fq_grp has the slot's bit,
// testFdqEnv). Set (the development A/B of job 94, also "off"): the listed prototype replaces its slot and there is no
// twin, so an env A/B never mixes with the default.
void testGemmFqNames() {
    namespace kn = whirl::kernels;
    check(kn::kGemmFqGrpG == 8, "fq names: the twin raster group is 8 (job 61 PICK -G 8)");
    const kn::GemmFqNames d = kn::gemmFqNames(std::nullopt);
    check(d.slot[0] == "gemmfq_c2_mxfp4" && d.slot[1] == "gemmfq_t2_mxfp4", "fq names: unset -> the product kernels in the slots");
    check(d.grp[0] == "gemmfq_c2g8_mxfp4" && d.grp[1] == "gemmfq_t2g8_mxfp4", "fq names: unset -> the g8 twins");
    const kn::GemmFqNames t = kn::gemmFqNames(std::string("t2g8"));
    check(t.slot[0] == "gemmfq_c2_mxfp4" && t.slot[1] == "gemmfq_t2g8_mxfp4" && t.grp[0].empty() && t.grp[1].empty(),
          "fq names: WHIRL_FQ_RASTER=t2g8 -> t2 slot = gemmfq_t2g8_mxfp4, c2 product, no twin (job 94 arm B)");
    const kn::GemmFqNames c = kn::gemmFqNames(std::string("c2g16,t2g4"));
    check(c.slot[0] == "gemmfq_c2g16_mxfp4" && c.slot[1] == "gemmfq_t2g4_mxfp4" && c.grp[0].empty() && c.grp[1].empty(),
          "fq names: WHIRL_FQ_RASTER=c2g16,t2g4 -> both slots replaced, no twin");
    for (const char* off : {"", "off", "0", "none", "x2g8", "t2", "t2x8"}) {
        const kn::GemmFqNames o = kn::gemmFqNames(std::string(off));
        check(o.slot[0] == "gemmfq_c2_mxfp4" && o.slot[1] == "gemmfq_t2_mxfp4" && o.grp[0].empty() && o.grp[1].empty(),
              std::string("fq names: WHIRL_FQ_RASTER='") + off + "' -> the product kernels, no twin (the A arm / off)");
    }
}

// v0251-a3port: WHIRL_FDQ8S / WHIRL_FDQ8S_MIN (qwen35::fdqEnv at Model::load -> Context::fdq / fdq_min) and their use in
// Context::gemmFlags. Literal expectations (include/whirl/model.h FdqEnv): FDQ8S unset / "" -> -1 (the device default),
// "c2" / "1" -> slot 1, "t2" / "2" -> slot 2, anything else -> 0 (the old dequant + f16 GEMM; the screening-only probe
// names of feat026-fdq c2l / t2l / c2f included); FDQ8S_MIN unset / "" -> 1025, else strtoul.
void testFdqEnv() {
    using whirl::config::EnvSnapshot;
    using V = EnvSnapshot::Value;
    struct S {
        const char* v;
        int fdq;
    };
    const S slots[] = {{nullptr, -1}, {"", -1}, {"c2", 1}, {"t2", 2}, {"1", 1}, {"2", 2}, {"0", 0}, {"off", 0}, {"3", 0}, {"5", 0},
                       {"-1", 0}, {"c2l", 0}, {"t2l", 0}, {"c2f", 0}, {"T2", 0}, {"t2 ", 0}, {"abc", 0}, {"2x", 2}, {"2048", 0}};
    struct M {
        const char* v;
        std::uint32_t min;
    };
    const M mins[] = {{nullptr, 1025u}, {"", 1025u}, {"2048", 2048u}, {"1025", 1025u}, {"512", 512u}, {"0", 0u}, {"abc", 0u}, {"4096x", 4096u}};
    std::size_t n = 0;
    for (const S& s : slots)
        for (const M& mm : mins) {
            std::vector<std::pair<std::string, V>> in;
            if (s.v) in.push_back({"FDQ8S", V(s.v)});
            if (mm.v) in.push_back({"FDQ8S_MIN", V(mm.v)});
            const q::FdqEnv fe = q::fdqEnv(EnvSnapshot::fromValues(in));
            check(fe.fdq == s.fdq && fe.fdq_min == mm.min,
                  std::format("fdq env: FDQ8S={} FDQ8S_MIN={} -> slot {} min {} (got {} {})", s.v ? s.v : "(unset)", mm.v ? mm.v : "(unset)", s.fdq,
                              mm.min, fe.fdq, fe.fdq_min));
            ++n;
        }
    check(n == std::size(slots) * std::size(mins), "fdq env: table size");
    // through the process environment ("" removes the variable): capture -> fdqEnv
    _putenv_s("WHIRL_FDQ8S", "c2");
    _putenv_s("WHIRL_FDQ8S_MIN", "2048");
    {
        const q::FdqEnv fe = q::fdqEnv(EnvSnapshot::capture());
        check(fe.fdq == 1 && fe.fdq_min == 2048, "fdq env: process env WHIRL_FDQ8S=c2 WHIRL_FDQ8S_MIN=2048 -> slot 1 min 2048");
    }
    _putenv_s("WHIRL_FDQ8S", "");
    _putenv_s("WHIRL_FDQ8S_MIN", "");
    {
        const q::FdqEnv fe = q::fdqEnv(EnvSnapshot::capture());
        check(fe.fdq == -1 && fe.fdq_min == 1025, "fdq env: process env unset -> the device default, 1025");
    }
    // a Model's defaults = not set; Context::gemmFlags passes an explicit slot through and resolves -1 to the device
    // default (device::Profile::fdq_default: gfx1201 0 here; gfx1151 2 is pinned by tests/device testProfiles; the
    // gfx1151 row is not called here because gemmFlags then asks the HIP device for the gemvh cap)
    {
        q::Model m;
        check(m.fdq == -1 && m.fdq_min == 1025, "fdq: a Model's defaults = not set (-1, 1025)");
        check(m.arch == whirl::hip::Arch::gfx1201, "fdq: a fresh Model is the gfx1201 row");
        check(m.gemmFlags().fdq == 0 && m.gemmFlags().fdq_min == 1025, "fdq: gfx1201 default = off (slot 0), threshold 1025");
        m.fdq = 2;
        check(m.gemmFlags().fdq == 2, "fdq: WHIRL_FDQ8S=t2 reaches GemmFlags (gfx1201 has no gemmfq kernel: ops keeps the old plan)");
        m.fdq = 1;
        m.fdq_min = 2048;
        check(m.gemmFlags().fdq == 1 && m.gemmFlags().fdq_min == 2048, "fdq: WHIRL_FDQ8S=c2 WHIRL_FDQ8S_MIN=2048 reach GemmFlags");
        m.fdq = 0;
        check(m.gemmFlags().fdq == 0, "fdq: WHIRL_FDQ8S=0 -> off");
        check(m.gemmFlags().fdq_big == -1, "fdq: WHIRL_FDQ8S set -> one slot for every row count (fdq_big -1)");
        m.fdq = -1;
        // v0251-a3fix: unset -> the device's slot from 2305 rows (device::Profile::fdq_big: gfx1201 0; gfx1151 1 = c2
        // is pinned by tests/device testProfiles), so the bucket-1 tune (4096 rows) times the kernel that wins there
        check(m.gemmFlags().fdq_big == 0 && m.gemmFlags().fdq_big_min == 2305, "fdq: gfx1201 default from 2305 rows = off (fdq_big 0)");
        // v0252-8sbadopt: no grouped-raster twin on the gfx1201 row, dense or MoE
        check(m.gemmFlags().fq_grp == 0, "fq_grp: gfx1201 dense = 0");
        m.cfg.moe = true;
        check(m.gemmFlags().fq_grp == 0, "fq_grp: gfx1201 MoE = 0");
        m.cfg.moe = false;
    }
    // v0251-a3key (REVIEW-v0251-a3 C1): the gfx1151 row, so a miswired Context::gemmFlags (fdq_big from fdq_default, the
    // two swapped) fails on the CPU; before this only the gfx1201 row (0 == 0) and the Profile values were pinned.
    // kernels::gemvhCap() (include/whirl/kernels_abi.h) asks the HIP device only when WHIRL_GEMVH_WAVES is not > 0; it
    // is a function-local static, so the override is set before this process's first gfx1151 gemmFlags call (the
    // calls above are gfx1201, which does not reach gemvhCap).
    {
        char* gw0 = nullptr;
        std::size_t gwn = 0;
        (void)_dupenv_s(&gw0, &gwn, "WHIRL_GEMVH_WAVES");
        const std::string gw_saved = gw0 ? gw0 : "";
        const bool gw_had = gw0 != nullptr;
        std::free(gw0);
        _putenv_s("WHIRL_GEMVH_WAVES", "640");
        q::Model m;
        m.arch = whirl::hip::Arch::gfx1151;
        const whirl::device::Profile& p = whirl::device::profile(m.arch);
        const whirl::ops::GemmFlags f = m.gemmFlags();
        check(f.fdq == 2 && f.fdq == static_cast<int>(p.fdq_default), "fdq: gfx1151 default slot = Profile::fdq_default = 2 (t2)");
        check(f.fdq_big == 1 && f.fdq_big == static_cast<int>(p.fdq_big), "fdq: gfx1151 slot from 2305 rows = Profile::fdq_big = 1 (c2)");
        check(f.fdq_min == 1025 && f.fdq_big_min == 2305, "fdq: gfx1151 thresholds 1025 (fdq_min) / 2305 (fdq_big_min)");
        // v0252-8sbadopt: the grouped-raster twin per model class from the profile (a miswired gemmFlags - the two rows
        // swapped, or no class test - fails here): dense = t2 bit (2), MoE = c2 bit (1); WHIRL_FDQ8S does not change it
        check(!m.cfg.moe && f.fq_grp == 2 && f.fq_grp == p.fq_grp_dense, "fq_grp: gfx1151 dense = Profile::fq_grp_dense = 2 (t2 twin)");
        m.cfg.moe = true;
        check(m.gemmFlags().fq_grp == 1 && m.gemmFlags().fq_grp == p.fq_grp_moe, "fq_grp: gfx1151 MoE = Profile::fq_grp_moe = 1 (c2 twin)");
        m.fdq = 1;
        check(m.gemmFlags().fq_grp == 1, "fq_grp: gfx1151 MoE with WHIRL_FDQ8S=c2 keeps the c2 twin bit");
        m.fdq = -1;
        m.cfg.moe = false;
        m.fdq = 2;
        check(m.gemmFlags().fdq == 2 && m.gemmFlags().fdq_big == -1, "fdq: gfx1151 WHIRL_FDQ8S=t2 -> t2 at every row count (fdq_big -1)");
        m.fdq = 0;
        check(m.gemmFlags().fdq == 0 && m.gemmFlags().fdq_big == -1, "fdq: gfx1151 WHIRL_FDQ8S=0 -> off at every row count");
        m.fdq = 1;
        m.fdq_min = 2048;
        check(m.gemmFlags().fdq == 1 && m.gemmFlags().fdq_min == 2048 && m.gemmFlags().fdq_big == -1,
              "fdq: gfx1151 WHIRL_FDQ8S=c2 WHIRL_FDQ8S_MIN=2048 reach GemmFlags");
        _putenv_s("WHIRL_GEMVH_WAVES", gw_had ? gw_saved.c_str() : "");
    }
}

// v0251-tunetest: a tune_cache::Io over a map of files, no disk. opened = every path read, in order; copied = the targets
// of copy_no_replace; appended = "<path>|<line>"
struct TkFake {
    std::map<std::string, std::string> files;
    std::vector<std::string> opened, copied, appended;
    q::tune_cache::Io io() {
        q::tune_cache::Io i;
        i.read = [this](const std::string& p) -> std::optional<std::string> {
            opened.push_back(p);
            const auto it = files.find(p);
            if (it == files.end()) return std::nullopt;
            return it->second;
        };
        i.disk_name = [](const std::string&) { return std::optional<std::string>(); };  // the typed name
        i.copy_no_replace = [this](const std::string& from, const std::string& to) {
            const auto it = files.find(from);
            if (it == files.end() || files.count(to) != 0) return false;
            files[to] = it->second;
            copied.push_back(to);
            return true;
        };
        i.append = [this](const std::string& p, const std::string& line) {
            files[p] += line;
            appended.push_back(p + "|" + line);
            return true;
        };
        i.stamp = [](const std::string&) { return std::optional<q::tune_cache::Stamp>(); };
        return i;
    }
};

// v0251-a3key (REVIEW-v0251-a3 A1): the tune cache file's key (include/whirl/model.h tuneCandidateKey /
// tuneSelectionSuffix / tuneCacheStem; src/model/tune.cpp loadOrTune).
// (1) the candidate set of each family is pinned to its table revision (device::Profile::tune_cache_suffix) in an
//     APPEND-ONLY table: a change to what the tuner times without a new revision fails here. To change the candidate
//     set: give the family a new tune_cache_suffix and append a row with the printed key; never edit or remove a row
//     (the gfx1201 row keeps the plain file name of v0.2.x, so a gfx1201 change needs its first suffix).
// (2) WHIRL_FDQ8S / _MIN set at the load -> a separately keyed table (a tune with an override times that setting).
// (3) the old revision's file is never read, also not as the research prototype's tune3- / tune- fallback (old tables
//     are user files: never deleted, only no longer read).
// (4) loadOrTune reads the keyed file (host-only Model, empty tables: readTune accepts "" for a Model without layers).
void testTuneCacheKey() {
    namespace fs = std::filesystem;
    namespace d = whirl::device;
    using hip::Arch;
    const std::string common =
        "tunekey1 choices=56 buckets=512,4096,128,32,48,64,96,192,256,384,1024,"
        " gemm=128/256/512,128/256/256,256/128/256,64/128/256,64/128/256,64/128/256,64/128/256,64/128/256,64/128/256,"
        "128/256/512,128/256/512,256/128/512,256/128/512,128/128/512,128/128/512,128/128/512,128/128/512,128/128/512,"
        "128/128/512,64/256/512,64/256/512,64/256/512,256/256/512,128/512/512,"
        " gemms=64/32/128,128/32/256,128/48/256,128/64/256,128/16/256,64/64/256,64/96/256,64/128/256,"
        " gemmh_min=512";
    struct Rev {
        Arch arch;
        const char* suffix;
        std::string key;
    };
    const Rev hist[] = {
        {Arch::gfx1201, "", common + " fast=0 tie_bm=0 h16_cand=0 fdq=0/0"},
        // r2 (8s-c3, 51b20ad: gemms became candidates); key as at int0251 2421013, before A3 (no gemmfq slot)
        {Arch::gfx1151, "-gfx1151r2", common + " fast=1 reject=1.50@512 tie_bm=1 h16_cand=1 fdq=0/0"},
        // r3 (v0251-a3key): gemmfq in the dequant family, t2 up to 2304 rows (cee3dfe), c2 from 2305 (3e342e0)
        {Arch::gfx1151, "-gfx1151r3",
         common + " fast=1 reject=1.50@512 tie_bm=1 h16_cand=1 fdq=2/1 fdq_min=1025 fdq_big_min=2305 gemmfq=256/128/256,128/256/256, fq_names=c2,t2,"},
    };
    bool unique = true;
    for (std::size_t i = 0; i < std::size(hist); ++i)
        for (std::size_t j = i + 1; j < std::size(hist); ++j)
            if (hist[i].arch == hist[j].arch && std::string_view(hist[i].suffix) == hist[j].suffix) unique = false;
    check(unique, "tune key: one row per (family, table revision)");
    for (const Arch a : {Arch::gfx1201, Arch::gfx1151}) {
        const d::Profile& p = d::profile(a);
        const char* an = a == Arch::gfx1201 ? "gfx1201" : "gfx1151";
        const std::string live = q::tuneCandidateKey(p);
        std::printf("tune key %s (suffix '%s'): %s\n", an, p.tune_cache_suffix, live.c_str());
        const Rev* row = nullptr;
        for (const Rev& r : hist)
            if (r.arch == a && std::string_view(r.suffix) == p.tune_cache_suffix) row = &r;
        check(row != nullptr && row->key == live,
              std::format("tune key {}: the candidate set of table revision '{}' is unchanged (else give device::Profile::tune_cache_suffix "
                          "a new revision and append a row with the printed key){}",
                          an, p.tune_cache_suffix, row == nullptr ? " - no row for this suffix" : ""));
    }

    // (2) the selection part of the key
    struct Sel {
        int fdq;
        std::uint32_t min;
        bool has_fq;
        const char* want;
    };
    const Sel sels[] = {
        {-1, 1025, true, ""},             // unset: the shared table
        {-1, 1025, false, ""},            //
        {2, 1025, false, ""},             // no gemmfq kernel (gfx1201 object): the override changes nothing
        {0, 2048, false, ""},             //
        {0, 1025, true, "-fdq0"},         // WHIRL_FDQ8S=0 (the old dequant + f16 GEMM)
        {0, 2048, true, "-fdq0"},         // off: the threshold does not matter
        {2, 1025, true, "-fdq2-1025"},    // t2 (or "2")
        {1, 1025, true, "-fdq1-1025"},    // c2
        {2, 2048, true, "-fdq2-2048"},    //
        {-1, 2048, true, "-fdqd-2048"},   // only WHIRL_FDQ8S_MIN: the device's slots from 2048 rows
        {-1, 0, true, "-fdqd-0"},         //
    };
    for (const Sel& s : sels) {
        const std::string got = q::tuneSelectionSuffix(s.fdq, s.min, s.has_fq);
        check(got == s.want, std::format("tune key: selection fdq {} min {} gemmfq {} -> '{}' (got '{}')", s.fdq, s.min, s.has_fq, s.want, got));
    }

    // (3) the file stems and the read paths of the LIVE resolver: tune_cache::resolveKeyed, the call loadOrTune makes with
    // the profile's suffix and tuneSelectionSuffix (v0251-tunetest: was tuneCacheStem, which the product no longer calls).
    // A fake Io records every path the resolver reads; tests testTuneCacheSelection has the full key matrix.
    const std::string lad = "C:\\Users\\u\\AppData\\Local";
    {
        const auto reads = [&](Arch a, int fdq, bool has_fq) {
            TkFake fk;
            const q::tune_cache::Io io = fk.io();
            q::tune_cache::resolveKeyed(lad, "C:\\m\\m.gguf", 123, d::profile(a).tune_cache_suffix, q::tuneSelectionSuffix(fdq, 1025, has_fq), 11,
                                        [](const std::string&, std::size_t) { return false; }, io);
            return fk.opened;
        };
        const auto has = [](const std::vector<std::string>& v, const std::string& p) { return std::find(v.begin(), v.end(), p) != v.end(); };
        const std::string w = lad + "\\whirl\\tune4-", r = lad + "\\whirl-r9700\\tune4-";
        const auto o1201 = reads(Arch::gfx1201, -1, false);
        check(has(o1201, w + "m.gguf-123.txt") && has(o1201, r + "m.gguf-123.txt"), "tune key: gfx1201 reads the plain v0.2.x name");
        const auto o1201s = reads(Arch::gfx1201, 2, false);
        check(o1201s == o1201, "tune key: gfx1201 with WHIRL_FDQ8S=t2 (no gemmfq kernel) reads the same files");
        const auto o51 = reads(Arch::gfx1151, -1, true);
        check(has(o51, w + "m.gguf-123-gfx1151r3.txt") && has(o51, r + "m.gguf-123-gfx1151r3.txt"), "tune key: gfx1151 stem = table revision 3");
        bool old_rev = false;
        for (const std::string& x : o51) old_rev = old_rev || x.find("gfx1151r2") != std::string::npos || x.find("gfx1151.txt") != std::string::npos;
        check(o51.size() == 8 && !old_rev, "tune key: no read path (tune5, ledger, tune4 / 3 / -) names an older gfx1151 revision (r1, r2)");
        const auto o51s = reads(Arch::gfx1151, 2, true);
        check(has(o51s, w + "m.gguf-123-gfx1151r3-fdq2-1025.txt") && o51s.size() == 8,
              "tune key: gfx1151 with WHIRL_FDQ8S=t2 reads its own table (stem and tune5 name)");
        check(!o51s.empty() && !o51.empty() && o51s[0] != o51[0] && !has(o51s, w + "m.gguf-123-gfx1151r3.txt"),
              "tune key: gfx1151 WHIRL_FDQ8S=t2 reads neither the shared tune5 file nor the shared tune4 file");
    }

    // (4) loadOrTune reads the keyed file: the r2 table and the shared r3 table are both present
    const fs::path dir = whirl::test::testTmpBase() / L"a3key";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / L"whirl", ec);
    const fs::path model = dir / L"m.gguf";
    {
        std::ofstream(model, std::ios::binary) << "not a gguf: only its name and size go into the tune cache file name";
    }
    const std::string fsz = std::to_string(fs::file_size(model));
    for (const char* sfx : {"-gfx1151r2", "-gfx1151r3", "-gfx1151r3-fdq2-1025"})
        std::ofstream(dir / L"whirl" / ("tune4-m.gguf-" + fsz + sfx + ".txt"), std::ios::binary) << "";
    char* old = nullptr;
    std::size_t old_len = 0;
    _dupenv_s(&old, &old_len, "LOCALAPPDATA");
    const std::string old_lad = old != nullptr ? old : "";
    std::free(old);
    _putenv_s("LOCALAPPDATA", dir.string().c_str());
    static int fake_kernel2 = 0;
    for (const int fdq : {-1, 2}) {
        auto mp = envtab::makeModel(1);  // dense MXFP4, balance (the env table's model)
        q::Model& m = *mp;
        m.arch = Arch::gfx1151;
        m.fdq = fdq;
        if (fdq >= 0) m.k.gemmfq[1] = &fake_kernel2;
        std::string log, err;
        try {
            q::loadOrTune(m, model.string(), log);
        } catch (const std::exception& e) {
            err = e.what();
        }
        m.k.gemmfq[1] = nullptr;
        const std::string want = "tune4-m.gguf-" + fsz + (fdq < 0 ? "-gfx1151r3" : "-gfx1151r3-fdq2-1025") + ".txt)";
        check(err.empty() && log.find(want) != std::string::npos,
              std::format("tune key: loadOrTune gfx1151 fdq {} reads {} (error '{}')", fdq, want, err));
    }
    _putenv_s("LOCALAPPDATA", old_lad.c_str());
    fs::remove_all(dir, ec);
}

void testForwardEnv() {
    namespace fs = std::filesystem;
    using whirl::config::EnvSnapshot;
    using V = EnvSnapshot::Value;
    const char* const vals[] = {nullptr, "", "0", "1", "00", "0x", "01", "auto", "7", "-3", "abc", " 5", "3x", "+2", "0 ", "x0", "255"};
    std::size_t n = 0;
    for (const char* hv : vals)
        for (const char* gv : vals)
            for (const char* sv : vals) {
                std::vector<std::pair<std::string, V>> in;
                if (hv) in.push_back({"HEAD_GEMVX", V(hv)});
                if (gv) in.push_back({"PREC_GEMVH", V(gv)});
                if (sv) in.push_back({"PREC_GS", V(sv)});
                const auto fe = whirl::config::forwardEnv(EnvSnapshot::fromValues(in));
                const bool ok = fe.head_gemvx == f7::oldHeadGemvx(hv) && fe.prec_gemvh == f7::oldPrecGemvh(gv) && fe.prec_gs == f7::oldPrecGs(sv);
                check(ok, std::format("forward env: snapshot HEAD_GEMVX={} PREC_GEMVH={} PREC_GS={} = the pre-F7 reads", hv ? hv : "(unset)",
                                      gv ? gv : "(unset)", sv ? sv : "(unset)"));
                ++n;
            }
    check(n == 17 * 17 * 17, "forward env: snapshot table size");
    // through the process environment (non-empty values; "" removes the variable): capture -> forwardEnv == getenv -> old
    for (const char* v : vals) {
        if (v != nullptr && *v == 0) continue;
        for (const char* name : {"WHIRL_HEAD_GEMVX", "WHIRL_PREC_GEMVH", "WHIRL_PREC_GS"}) _putenv_s(name, v ? v : "");
        const auto fe = whirl::config::forwardEnv(EnvSnapshot::capture());
        const char* h = std::getenv("WHIRL_HEAD_GEMVX");
        const char* g = std::getenv("WHIRL_PREC_GEMVH");
        const char* s = std::getenv("WHIRL_PREC_GS");
        check(fe.head_gemvx == f7::oldHeadGemvx(h) && fe.prec_gemvh == f7::oldPrecGemvh(g) && fe.prec_gs == f7::oldPrecGs(s),
              std::format("forward env: process env all three = '{}' -> capture = the pre-F7 reads", v ? v : "(unset)"));
        for (const char* name : {"WHIRL_HEAD_GEMVX", "WHIRL_PREC_GEMVH", "WHIRL_PREC_GS"}) _putenv_s(name, "");
    }
    // (2) defaults
    {
        q::Model m;
        const auto fe = whirl::config::forwardEnv(EnvSnapshot());
        check(m.head_gemvx == fe.head_gemvx && m.prec_gemvh == fe.prec_gemvh && m.prec_gs == fe.prec_gs,
              "forward env: a Model's defaults = forwardEnv of an empty snapshot");
        check(!m.head_gemvx && m.prec_gemvh && m.prec_gs == -1, "forward env: defaults = not set (off, on, -1)");
        check(m.nf().gv_group && m.nf().gv_nmax == 0, "forward env: gv_group / gv_nmax defaults = the old globals' initial values (config.cpp:23-24)");
        q::Model m2;
        m.num_plan.flags.gv_group = false;
        m.num_plan.flags.gv_nmax = 5;
        check(m2.nf().gv_group && m2.nf().gv_nmax == 0, "forward env: gv_group / gv_nmax are per Model (no process-wide state)");
    }
    // (3) grep: in-process writes of the three names, and product writes of any WHIRL_ name
    {
        static const std::regex wr(R"(\b(?:_putenv_s|_putenv|_wputenv_s|_wputenv|SetEnvironmentVariable[AW]?|setenv)\s*\()");
        static const std::regex names3(R"(HEAD_GEMVX|PREC_GEMVH|PREC_GS)");
        std::size_t files = 0, writes = 0, named = 0, product_whirl = 0;
        std::vector<std::string> named_where;
        for (const char* top : {"src", "tests", "include"}) {
            for (const auto& de : fs::recursive_directory_iterator(fs::path(WHIRL_SOURCE_DIR) / top)) {
                if (!de.is_regular_file()) continue;
                const std::string ext = de.path().extension().string();
                if (ext != ".cpp" && ext != ".h" && ext != ".hpp" && ext != ".hip") continue;
                std::ifstream in(de.path(), std::ios::binary);
                const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                ++files;
                const std::string rel = fs::relative(de.path(), fs::path(WHIRL_SOURCE_DIR)).generic_string();
                std::size_t ls = 0, ln = 0;
                while (ls < src.size()) {
                    std::size_t le = src.find('\n', ls);
                    if (le == std::string::npos) le = src.size();
                    const std::string line = src.substr(ls, le - ls);
                    ++ln;
                    ls = le + 1;
                    std::smatch mw;
                    if (!std::regex_search(line, mw, wr)) continue;
                    const std::size_t cpos = line.find("//");
                    if (cpos != std::string::npos && cpos < static_cast<std::size_t>(mw.position())) continue;  // a comment
                    ++writes;
                    // this test's own writes carry the three names on purpose (set, read back, removed in the same loop)
                    const bool own = rel == "tests/model/model_tests.cpp" && line.find("for (const char* name : {\"WHIRL_HEAD_GEMVX\"") != std::string::npos;
                    if (std::regex_search(line, names3) && !own) {
                        ++named;
                        named_where.push_back(rel + ":" + std::to_string(ln));
                    }
                    if (rel.rfind("src/", 0) == 0 && line.find("WHIRL_") != std::string::npos) ++product_whirl;
                }
            }
        }
        check(files > 100, std::format("forward env: grep scanned the tree ({} files)", files));
        check(writes > 0, std::format("forward env: grep sees in-process env writes ({})", writes));
        std::string where;
        for (const auto& w : named_where) where += " " + w;
        check(named == 0, std::format("forward env: no in-process write of HEAD_GEMVX / PREC_GEMVH / PREC_GS ({}:{})", named, where));
        check(product_whirl == 0, std::format("forward env: product code writes no WHIRL_ variable in-process ({})", product_whirl));
    }
    // (4) the forward files: no direct environment read
    for (const auto& de : fs::directory_iterator(fs::path(WHIRL_SOURCE_DIR) / "src/model/qwen35/forward")) {
        std::ifstream in(de.path(), std::ios::binary);
        const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        static const std::regex rd(R"(\b(?:getenv|_dupenv_s|_wgetenv|envGet|envFlag)\s*\()");
        std::size_t k = 0;
        for (auto it = std::sregex_iterator(src.begin(), src.end(), rd); it != std::sregex_iterator(); ++it) {
            const std::size_t at = static_cast<std::size_t>(it->position());
            const std::size_t ls = src.rfind('\n', at) + 1;
            const std::string line = src.substr(ls, src.find('\n', at) - ls);
            if (line.find("//") != std::string::npos && line.find("//") < at - ls) continue;
            ++k;
        }
        check(k == 0, std::format("forward env: no env read in {} ({})", de.path().filename().string(), k));
    }
}

// arch025-N2a: numerics::plan decides the flags exactly as loadOrTune does, on CPU. For every "tune" case of the N1 env
// table (5 host-only model variants, 190+ WHIRL_* cases) and the 5 bases: loadOrTune on a host-only Model with the
// case's EnvSnapshot, and numerics::plan with the same values as Request fields (load_overrides) and the Model's
// Target; every Plan flag with a dump key, the log line, q8dec, lossy_override and the overrides must equal the
// Model's execDump. The loader's own assignments (loader.cpp:548-553, :743) do not run for a host-only Model; the test
// makes them on the Model first, copied from loader.cpp (the S0b-2 GPU cells in tests/unit pin the real loader).
// Also: every EnvSnapshot name is a plan field, or listed with the code that reads it (and why it is not a flag).
namespace n2a {
namespace nu = whirl::numerics;

nu::Target targetOf(const q::Model& m) {
    // tune.cpp:917-937, plus the N2a fields (tune.cpp:905-909 strix condition, forward.cpp:269-277 useTiledFp8)
    nu::Target t;
    const bool has_mx = m.type_bytes[static_cast<std::size_t>(gguf::GgmlType::mxfp4)] > 0;
    t.gfx1151 = whirl::device::profile(m.arch).numerics_8060s;
    t.has_mxfp4 = has_mx;
    t.moe = m.cfg.moe;
    for (const q::Layer& L : m.layers)
        if (L.moe) {
            t.moe_mxfp4 = L.moe->gate.ty == gguf::GgmlType::mxfp4 && L.moe->up.ty == gguf::GgmlType::mxfp4 &&
                          L.moe->down.ty == gguf::GgmlType::mxfp4;
            break;
        }
    t.k_gemm8 = m.k.gemm8[0] != nullptr;
    t.k_gemm8_moe = m.k.gemm8_moe != nullptr && m.k.gemm8_moe32 != nullptr && m.k.gemm8_moeh != nullptr && m.k.gemm8_moe32h != nullptr &&
                    m.k.moe_gather_fp8 != nullptr;
    t.k_gdn_wmma = m.k.gdn_wprep != nullptr;
    t.k_kv_q8v = m.k.caps.kv_q8v;
    t.k_kv_q8h = m.k.caps.kv_q8h;
    t.mtp = m.mtp.has_value();
    t.k_spec_sample = m.k.draft_sample_rows != nullptr;
    t.k_kv_q4 = m.k.caps.kv_q4;
    t.kv_explicit = m.kv_req.has_value();
    t.fast_kv_q8h = t.gfx1151 && t.k_kv_q8h;
    t.strix_profile = whirl::device::profile(m.arch).gdn_strix;
    t.k_gdn_sx = m.k.gdn_sx_prep != nullptr && m.k.gdn_sx_scan != nullptr;
    t.gdn_strix_shape = m.cfg.d_state == 128 && m.cfg.headV() == 128 && m.cfg.n_k_heads > 0 && m.cfg.n_v_heads % m.cfg.n_k_heads == 0 &&
                        m.cfg.n_v_heads / m.cfg.n_k_heads <= 4;
    bool tiled = true;
    for (std::size_t ci = 0; ci < m.k.gemm8t.size(); ++ci) tiled = tiled && m.k.gemm8t[ci] != nullptr && m.k.gemm8th[ci] != nullptr;
    t.k_gemm8t = tiled && m.k.qact_fp8t != nullptr && m.k.rmsnorm_x8t != nullptr && m.k.silu_mul_x8t != nullptr &&
                 m.k.silu_mul_x8ht != nullptr && m.k.gated_norm_x8t != nullptr && m.k.gated_norm_x8ht != nullptr;
    t.relax_moe_arm = nu::relaxMoeDefaultName(t.gfx1151);  // v0252-f2 (tune.cpp numericsTarget)
    t.relax_dense_arm = nu::relaxDenseDefaultName(t.gfx1151);  // v0252-b5 round 3 (e)
    t.k_relax_rank = whirl::device::profile(m.arch).relax_rank_check && m.k.argmax_rank_rows_to != nullptr;  // v0252-f2def(2)
    // v0252-f5 (moeskip): the routing entry points and the per-card fast default rule (tune.cpp numericsTarget)
    t.k_moe_skip = m.k.moe_topk_skip != nullptr && m.k.moe_skip_apply != nullptr && m.k.moe_route_skip != nullptr && m.k.moe_combine_skip != nullptr;
    t.moeskip_default = t.gfx1151 ? nu::moeskip_fast_default_8060s : nu::moeskip_fast_default_r9700;
    t.attn_sx_profile = whirl::device::profile(m.arch).attn_sx_balance;  // v0252-strixc2
    t.attn_sx_dense_profile = whirl::device::profile(m.arch).attn_sx_dense;  // v0252-swattn
    t.attn_i4qk_profile = whirl::device::profile(m.arch).attn_i4qk_fast;  // v0252-8sfp
    t.attn_i4pf_profile = whirl::device::profile(m.arch).attn_i4_qlds_pf;  // v0252-8sattn3
    t.w4a4_dense_fast_profile = whirl::device::profile(m.arch).w4a4_dense_fast;  // v0252-w4a4def
    t.w4a4_copy_profile = whirl::device::profile(m.arch).w4a4_dense_fast_copy;  // v0252-w4a4vram
    t.attn_pfx_profile = whirl::device::profile(m.arch).attn_pfx_f16r;  // v0252-attnlat
    t.attn_sxn_profile = whirl::device::profile(m.arch).attn_sx_nosel;  // v0252-attnsx
    t.moep_comb_fast_skip_profile = whirl::device::profile(m.arch).moep_comb_fast_skip;  // v0252-8smoe (A)
    t.moep_guw_profile = whirl::device::profile(m.arch).moep_guw;  // v0252-8smoe (B)
    t.moep_dhs_profile = whirl::device::profile(m.arch).moep_dhs;  // v0252-8smoe2 (C)
    t.moep_dna_profile = whirl::device::profile(m.arch).moep_dna;  // v0252-8smoe2 (D)
    t.moep_fq_profile = whirl::device::profile(m.arch).moep_fq;    // v0252-8smoe2 (E)
    t.gemvh_grp_profile = whirl::device::profile(m.arch).gemvh_group_dense;  // v0252-8sdec
    t.dq4_order_profile = whirl::device::profile(m.arch).attn_dq4_row_order;  // v0252-8sq4 (F8 order)
    t.dq4_min_keys_profile = whirl::device::profile(m.arch).dq4_min_keys;     // v0252-8sq4 (F8 split)
    return t;
}

nu::Request requestOf(const q::Model& m, const whirl::config::EnvSnapshot& env) {
    nu::Request r = m.num_req;
    r.load_overrides = true;
    for (const auto& e : nu::EnvValues::names()) r.env.*e.field = env.get(e.name);
    for (std::size_t i = 0; nu::k_numerics_switches[i] != nullptr; ++i) r.env.switches[i] = env.get(nu::k_numerics_switches[i]);
    return r;
}

std::map<std::string, std::string> dumpKv(const std::string& d) {
    std::map<std::string, std::string> o;
    for (const std::string& l : envtab::splitLines(d))
        if (l.rfind("D exec: ", 0) == 0) {
            const std::size_t eq = l.find('=');
            o[l.substr(8, eq - 8)] = l.substr(eq + 1);
        }
    return o;
}

}  // namespace n2a

// v0252-f2def: the shipped fast MoE relaxacc default as the loader builds it (q::numericsTarget, tune.cpp): the arm is
// relax_moe_default_r9700 = k4a10d2 on gfx1201 and relax_moe_default_8060s = k6a05 on gfx1151; k_relax_rank = F1's
// one-pass check (KernelTable::argmax_rank_rows_to) is in the code object AND the device profile enables it
// (v0252-f2def2: device::Profile::relax_rank_check, on for gfx1201 and, since v0252-f1flip / ADR-0015 Revision 1, for
// gfx1151), so both GPUs set k_relax_rank; the 8060S arm k6a05 does not need F1; the
// test's n2a::targetOf copy agrees; Ornith fast then plans the arm (2 MTP drafts on the R9700), precise / balance and a
// dense model do not; the user's draft count (--mtp-drafts / WHIRL_MTP_DRAFTS) still wins over the arm's (source pin
// on the two callers). Fails before f2def: both defaults "off" and numericsTarget never set k_relax_rank.
void testRelaxDefaultTarget() {
    namespace nu = whirl::numerics;
    static int fake = 0;
    for (const hip::Arch a : {hip::Arch::gfx1201, hip::Arch::gfx1151}) {
        const bool g51 = a == hip::Arch::gfx1151;
        const std::string_view want = g51 ? "k6a05" : "k4a10d2";
        for (const bool rank : {false, true}) {
            auto m = envtab::makeModel(3);  // MoE MXFP4 (Ornith-like), host-only
            m->arch = a;
            m->k.argmax_rank_rows_to = rank ? static_cast<void*>(&fake) : nullptr;
            const std::string cell = std::format("f2def {} rank {}", g51 ? "gfx1151" : "gfx1201", rank);
            nu::Target t = q::numericsTarget(*m);
            check(t.relax_moe_arm == want, std::format("{}: numericsTarget arm '{}' (want {})", cell, t.relax_moe_arm, want));
            const bool want_rank = rank;  // v0252-f1flip (ADR-0015 Rev 1): F1 on both GPUs (device profile relax_rank_check)
            check(t.k_relax_rank == want_rank, std::format("{}: numericsTarget k_relax_rank {} (want {})", cell, t.k_relax_rank, want_rank));
            const nu::Target tc = n2a::targetOf(*m);
            check(tc.relax_moe_arm == t.relax_moe_arm && tc.k_relax_rank == t.k_relax_rank, cell + ": n2a::targetOf differs from numericsTarget");
            t.mtp = true;  // (the host-only Model has no MTP block; the GPU load of Ornith does)
            const bool takes = g51 || rank;
            const nu::Plan pf = nu::plan(nu::forModel(nu::parseMode("fast", "test"), true), t);
            check(pf.flags.relax_on == takes, std::format("{}: Ornith fast relaxacc on {} (want {})", cell, pf.flags.relax_on, takes));
            if (takes) {
                check(pf.flags.relax_k == (g51 ? 6u : 4u) && pf.flags.relax_alpha == (g51 ? 0.05f : 0.1f) && pf.relax_drafts == (g51 ? 0u : 2u),
                      std::format("{}: k {} alpha {} drafts {}", cell, pf.flags.relax_k, pf.flags.relax_alpha, pf.relax_drafts));
                check(nu::mtpDraftsDefault(1, pf) == (g51 ? 1u : 2u), cell + ": MTP draft default");
            }
            for (const char* mode : {"precise", "balance"}) {
                nu::Target t0 = t;
                t0.relax_moe_arm = {};
                const nu::Plan a1 = nu::plan(nu::forModel(nu::parseMode(mode, "test"), true), t);
                const nu::Plan a0 = nu::plan(nu::forModel(nu::parseMode(mode, "test"), true), t0);
                check(a1.bitsKey() == a0.bitsKey() && nu::logLine(a1) == nu::logLine(a0) && !a1.flags.relax_on && a1.relax_drafts == 0,
                      cell + ": " + mode + " changed by the shipped arm");
            }
        }
    }
    // v0252-b5 round 3 (e) (PLAN V1-97): the dense (Swift) fast arm as the loader builds it: k8a02 (K 8, alpha 0.02) on
    // gfx1201, none on gfx1151 (k 4 / alpha 0.1 stay); precise / balance equal the plan with no arm. Fails to build before
    // the change (no Target::relax_dense_arm).
    for (const hip::Arch a : {hip::Arch::gfx1201, hip::Arch::gfx1151}) {
        const bool g51 = a == hip::Arch::gfx1151;
        auto m = envtab::makeModel(1);  // dense MXFP4 (Swift-like), host-only
        m->arch = a;
        const std::string cell = std::format("b5 dense relax {}", g51 ? "gfx1151" : "gfx1201");
        nu::Target t = q::numericsTarget(*m);
        // v0252-8sdec (PLAN V1-143): k8a02 on both cards
        check(t.relax_dense_arm == std::string_view("k8a02"), std::format("{}: numericsTarget dense arm '{}'", cell, t.relax_dense_arm));
        check(n2a::targetOf(*m).relax_dense_arm == t.relax_dense_arm, cell + ": n2a::targetOf differs from numericsTarget");
        t.mtp = true;  // (the host-only Model has no MTP block; the GPU load of Swift does)
        const nu::Plan pf = nu::plan(nu::forModel(nu::parseMode("fast", "test"), false), t);
        check(pf.flags.relax_on && pf.flags.relax_k == 8u && pf.flags.relax_alpha == 0.02f && pf.relax_drafts == 0u,
              std::format("{}: Swift fast k {} alpha {} drafts {}", cell, pf.flags.relax_k, pf.flags.relax_alpha, pf.relax_drafts));
        for (const char* mode : {"precise", "balance"}) {
            nu::Target t0 = t;
            t0.relax_dense_arm = {};
            const nu::Plan a1 = nu::plan(nu::forModel(nu::parseMode(mode, "test"), false), t);
            const nu::Plan a0 = nu::plan(nu::forModel(nu::parseMode(mode, "test"), false), t0);
            check(a1.bitsKey() == a0.bitsKey() && nu::logLine(a1) == nu::logLine(a0) && !a1.flags.relax_on, cell + ": " + mode + " changed by the dense arm");
        }
        // v0252-w4a4def (PLAN V1-144): the loader passes the device row's fast dense W4A4 default to the plan (gfx1151 3, gfx1201
        // 0): Swift fast on the 8060S plans the W4A4 iu4 GEMM (= WHIRL_W4A4=3) with no WHIRL_W4A4 set, the R9700 does not;
        // precise / balance equal the plan without the row. Fails to build before the change (no Target::w4a4_dense_fast_profile).
        check(t.w4a4_dense_fast_profile == (g51 ? 3u : 0u), std::format("{}: numericsTarget w4a4 default {}", cell, t.w4a4_dense_fast_profile));
        check(n2a::targetOf(*m).w4a4_dense_fast_profile == t.w4a4_dense_fast_profile, cell + ": n2a::targetOf w4a4 default differs from numericsTarget");
        check(pf.flags.w4a4_sim == (g51 ? *nu::parseW4a4("3") : 0u), std::format("{}: Swift fast w4a4_sim {:#x}", cell, pf.flags.w4a4_sim));
        // v0252-w4a4vram (PLAN V1-144): the loader passes the row's copy-form digit (gfx1151 1, gfx1201 0) and the room the server
        // measured (LoadOptions::w4a4_copy_room -> Model::w4a4_copy_room); a load without one (this one, the CLI) has no room, so
        // the LUT default above stands. Fails to build before the change (no Target::w4a4_copy_profile / _room).
        check(t.w4a4_copy_profile == (g51 ? 1u : 0u) && !t.w4a4_copy_room.has_value(),
              std::format("{}: numericsTarget w4a4 copy digit {} room {}", cell, t.w4a4_copy_profile, t.w4a4_copy_room.has_value()));
        check(n2a::targetOf(*m).w4a4_copy_profile == t.w4a4_copy_profile, cell + ": n2a::targetOf w4a4 copy digit differs from numericsTarget");
        for (const char* mode : {"precise", "balance"}) {
            nu::Target t0 = t;
            t0.w4a4_dense_fast_profile = 0;
            const nu::Plan a1 = nu::plan(nu::forModel(nu::parseMode(mode, "test"), false), t);
            const nu::Plan a0 = nu::plan(nu::forModel(nu::parseMode(mode, "test"), false), t0);
            check(a1.flags == a0.flags && a1.bitsKey() == a0.bitsKey() && nu::logLine(a1) == nu::logLine(a0), cell + ": " + mode + " changed by the w4a4 default");
        }
    }
#ifdef WHIRL_SOURCE_DIR
    // the user's draft count wins over the arm's (server and CLI)
    for (const auto& [rel, needle] : {std::pair<const char*, const char*>{"src/server/server_main.cpp", "drafts_user.value_or(whirl::numerics::mtpDraftsDefault("},
                                      std::pair<const char*, const char*>{"src/cli/decode.cpp", "dv.value_or(whirl::numerics::mtpDraftsDefault("}}) {
        std::ifstream in(std::filesystem::path(WHIRL_SOURCE_DIR) / rel, std::ios::binary);
        const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(src.find(needle) != std::string::npos, std::string("f2def: ") + rel + ": the user's MTP draft count no longer wins over the arm");
    }
#endif
    std::printf("  f2def: shipped relaxacc arms gfx1201 k4a10d2 / gfx1151 k6a05\n");
}

void testPlanVsLoadOrTune() {
    namespace fs = std::filesystem;
    namespace nu = whirl::numerics;
    using whirl::config::EnvSnapshot;
    const fs::path dir = whirl::test::testTmpBase() / L"n2a_plan";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / L"whirl", ec);
    const fs::path model = dir / L"m.gguf";
    {
        std::ofstream(model, std::ios::binary) << "not a gguf: only its name and size go into the tune cache file name";
    }
    const std::string fsz = std::to_string(fs::file_size(model));
    for (hip::Arch a : {hip::Arch::gfx1201, hip::Arch::gfx1151})
        std::ofstream(dir / L"whirl" / ("tune4-m.gguf-" + fsz + whirl::device::profile(a).tune_cache_suffix + ".txt"), std::ios::binary) << "";
    char* old = nullptr;
    std::size_t old_len = 0;
    _dupenv_s(&old, &old_len, "LOCALAPPDATA");
    const std::string old_lad = old != nullptr ? old : "";
    std::free(old);
    _putenv_s("LOCALAPPDATA", dir.string().c_str());

    std::vector<envtab::Case> cs;
    for (int k = 0; k < 5; ++k) cs.push_back({std::string("base ") + envtab::k_kind_names[k], k, {}});
    for (const envtab::Case& c : envtab::cases())
        if (c.id.rfind("tune", 0) == 0) cs.push_back(c);
    std::size_t n_cases = 0, n_fields = 0, n_precise_refused = 0;
    for (const envtab::Case& c : cs) {
        ++n_cases;
        std::vector<std::pair<std::string, EnvSnapshot::Value>> vals;
        for (const envtab::Var& v : c.vars) vals.emplace_back(v.name, EnvSnapshot::Value(v.value));
        const auto snap = std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues(vals));
        auto m = envtab::makeModel(c.kind);
        m->env_snap = snap;
        // (arch025-N2b: the loader's flag lines, copied here for N2a, are numerics::plan inside loadOrTune now)
        std::string log, err;
        try {
            q::loadOrTune(*m, model.string(), log);
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::optional<nu::Plan> p;
        std::string perr;
        try {
            p = nu::plan(n2a::requestOf(*m, *snap), n2a::targetOf(*m));
        } catch (const std::exception& e) {
            perr = e.what();
        }
        if (!err.empty()) {
            // PreciseKernels: the caller's refusal (plan reports prec_dec; the host-only Model has no kernels)
            if (err.find("PreciseKernels") != std::string::npos || err.find("precise mode") != std::string::npos ||
                err.find("f16 decode activations") != std::string::npos) {
                ++n_precise_refused;
                check(p.has_value() && p->flags.prec_dec, "n2a plan vs loadOrTune: " + c.id + ": refused for f16 decode, plan prec_dec");
            } else {
                check(!perr.empty(), "n2a plan vs loadOrTune: " + c.id + ": loadOrTune threw (" + err + "), plan did not");
            }
            continue;
        }
        check(perr.empty(), "n2a plan vs loadOrTune: " + c.id + ": plan threw " + perr);
        if (!p) continue;
        const auto d = n2a::dumpKv(q::execDump(*m));
        for (const nu::FlagInfo& fi : nu::flagTable()) {
            if (!*fi.dump_key) continue;
            ++n_fields;
            const auto it = d.find(fi.dump_key);
            check(it != d.end() && it->second == nu::flagValue(p->flags, fi),
                  "n2a plan vs loadOrTune: " + c.id + ": " + fi.dump_key + " plan " + nu::flagValue(p->flags, fi) + " model " +
                      (it == d.end() ? std::string("<none>") : it->second));
        }
        check(nu::logLine(*p) == nu::logLine(m->num_plan),
              "n2a plan vs loadOrTune: " + c.id + ": log line\n  plan  " + nu::logLine(*p) + "\n  model " + nu::logLine(m->num_plan));
        check(p->overrides == m->num_plan.overrides && p->q8dec == m->num_plan.q8dec && p->lossy_override == m->num_plan.lossy_override,
              "n2a plan vs loadOrTune: " + c.id + ": overrides / q8dec / lossy");
        for (std::size_t i = 0; i < nu::n_items; ++i)
            check(p->items[i].enabled == m->num_plan.items[i].enabled && p->items[i].note == m->num_plan.items[i].note,
                  "n2a plan vs loadOrTune: " + c.id + ": item " + nu::itemName(static_cast<nu::Item>(i)));
        n_fields += 4 + nu::n_items;
    }
    _putenv_s("LOCALAPPDATA", old_lad.c_str());
    check(n_cases > 150, "n2a plan vs loadOrTune: case count " + std::to_string(n_cases));
    std::printf("  n2a plan vs loadOrTune: %zu cases (%zu refused for f16 decode), %zu fields compared\n", n_cases, n_precise_refused, n_fields);

    // every EnvSnapshot name: a plan field (load-time value or A/B switch), or read by code that decides no flag
    static const std::map<std::string, std::string> not_plan = {
        {"GEMV_BITWISE_FLOAT", "checkGemvBitwise (tune.cpp): the bitwise check's warn / fail mode, not a flag"},
        {"CODE_OBJECT", "loader.cpp: which code object loads (the fingerprint's kernel_set)"},
        {"GEMV_R", "config.cpp applyGemvEnv: tune rows (needs the GPU dump)"},
        {"GEMV_W", "config.cpp applyGemvEnv: tune rows (needs the GPU dump)"},
        {"GEMV_WH", "config.cpp applyGemvEnv: tune rows (needs the GPU dump)"},
        {"GEMV_K", "config.cpp applyGemvEnv / applyGemvKEnv: the gfx1151 gemvk table (v0251-a6port; testGemvkDefault)"},
        {"GPU_SHARE", "device.cpp: GPU lock"},
        {"GPU_WAIT", "device.cpp: GPU lock"},
        {"DEVICE", "device.cpp: GPU selection"},
        {"DFLASH_PROF", "dflash.cpp: profiling print"},
        {"HEAD_GEMVX", "F7 forwardEnv -> Model member (removed by feat026-o6)"},
        {"PREC_GEMVH", "F7 forwardEnv -> Model member (removed by feat026-o6)"},
        {"PREC_GS", "F7 forwardEnv -> Model member (removed by feat026-o6)"},
        {"FDQ8S", "loader.cpp Model::load -> fdqEnv: bit-neutral gemmfq slot (v0251-a3port)"},
        {"FDQ8S_MIN", "loader.cpp Model::load -> fdqEnv: gemmfq row threshold (v0251-a3port)"},
        {"DQ_FULL", "loader.cpp Model::load -> allocScratch: WHIRL_DQ_FULL=0 keeps the q8 / q4 prefill dequant copy FFN-sized (v0252-kvlong2), no numerics flag"},
        {"ARGMAX_MB", "loader.cpp Model::load -> Context::argmaxMbMode / setArgmaxMb: the gfx1201 multi-block verify argmax twins, bitwise the one-block kernels, no numerics flag (v0252-f1arg3)"},
        // v0252-8sq4 (fallback): read in Model::load before the plan, as a KV-caps input (numerics::fastKvQ8hMoe -> KvCaps::fast_q8h_moe,
        // next to the code object's kernel caps and the device row), not a numerics flag: chooseKv sees it through the caps; the plan
        // only sees the KV format the load fixed (like CODE_OBJECT decides which kernels exist)
        {"FAST_KVQ8H", "loader.cpp Model::load -> numerics::fastKvQ8hMoe -> KvCaps::fast_q8h_moe: fast MoE KV format q8h instead of q4 at load (v0252-8sq4), no numerics flag"},
        {"GEMM_TAIL", "loader.cpp Model::load -> config::gemmTailEnv -> Context::gemm_tail: the f16 GEMM token-tail split (ops::planGemmF16), class f16_gemm = same bits, no numerics flag (v0252-pp2k2)"},
    };
    for (const auto& e : EnvSnapshot::names()) {
        nu::EnvValues v;
        const bool in_plan = v.find(e.name) != nullptr;
        check(in_plan != (not_plan.count(e.name) == 1),
              std::string("n2a: EnvSnapshot name ") + e.name + (in_plan ? " is a plan field and listed as not one" : " is neither a plan field nor listed"));
    }
    // and every plan load-time field comes from the snapshot (N2b fills Request::env from it)
    for (const auto& e : nu::EnvValues::names()) {
        bool found = false;
        for (const auto& s : EnvSnapshot::names()) found = found || std::string_view(s.name) == e.name;
        check(found, std::string("n2a: plan field ") + e.name + " has no EnvSnapshot field");
    }
}

// arch025-N2b-r2: the flags a load decides without loadOrTune (whirl selftest / dflash-check call Model::load only).
// Before N2b the loader set fp8_prefill / moe_fp8 / moe_mxw / moe_wide / moe_rbf on every load (loader.cpp:537-540,
// :730); N2b left them at the Flags defaults (fp8_prefill = moe_fp8 = true) until loadOrTune, so precise selftest ran
// the fp8 GEMM on the R9700. q::applyLoadFlags is the step Model::load runs; the expected values are the pre-N2b
// loader's rules, written out here (envFlag: not set -> default, else value != "0"); WHIRL_FP8 is not applied at load.
void testLoadFlagsWithoutTune() {
    namespace nu = whirl::numerics;
    using whirl::config::EnvSnapshot;
    using Vars = std::vector<std::pair<std::string, std::string>>;
    const auto envOn = [](const Vars& vs, const char* n, bool def) {
        for (const auto& [k, v] : vs)
            if (k == n) return v != "0";
        return def;
    };
    const std::vector<Vars> envs = {{},
                                    {{"MOE_FP8", "1"}},
                                    {{"MOE_FP8", "0"}},
                                    {{"MOE_FP8", ""}},
                                    {{"MOE_MXW", "0"}},
                                    {{"MOE_WIDE", "1"}},
                                    {{"MOE_RBF", "0"}},
                                    {{"FP8", "1"}},
                                    {{"FP8", "0"}},
                                    {{"FP8", "0"}, {"MOE_FP8", "1"}},
                                    {{"MOE_FP8", "auto"}, {"MOE_MXW", "1"}, {"MOE_WIDE", "0"}, {"MOE_RBF", "1"}}};
    std::size_t n = 0;
    for (const char* mode : {"precise", "balance", "fast"})
        for (const bool moe : {false, true})
            for (const Vars& vs : envs) {
                ++n;
                std::string id = std::string(mode) + (moe ? " moe" : " dense");
                for (const auto& [k, v] : vs) id += " WHIRL_" + k + "=" + v;
                auto m = envtab::makeModel(moe ? 3 : 1);
                m->num_req = nu::forModel(nu::parseMode(mode, "test"), moe);
                std::vector<std::pair<std::string, EnvSnapshot::Value>> vals;
                for (const auto& [k, v] : vs) vals.emplace_back(k, EnvSnapshot::Value(v));
                m->env_snap = std::make_shared<const EnvSnapshot>(EnvSnapshot::fromValues(vals));
                q::applyLoadFlags(*m);
                const nu::Flags& f = m->nf();
                const bool has_fp8 = m->num_req.has(nu::Item::fp8), has_moefp8 = m->num_req.has(nu::Item::moefp8);
                check(f.fp8_prefill == has_fp8, "n2b-r2 load flags: " + id + ": fp8_prefill == item fp8 (WHIRL_FP8 not applied at load)");
                check(f.moe_fp8 == envOn(vs, "MOE_FP8", has_moefp8), "n2b-r2 load flags: " + id + ": moe_fp8");
                check(f.moe_mxw == envOn(vs, "MOE_MXW", true), "n2b-r2 load flags: " + id + ": moe_mxw");
                check(f.moe_wide == envOn(vs, "MOE_WIDE", false), "n2b-r2 load flags: " + id + ": moe_wide");
                check(f.moe_rbf == envOn(vs, "MOE_RBF", true), "n2b-r2 load flags: " + id + ": moe_rbf");
                // precise requests no lossy item, so its load runs without fp8 GEMM / MoE fp8 unless WHIRL_MOE_FP8 asks
                const bool lossy = std::string_view(mode) != "precise";
                if (!lossy) check(!has_fp8 && !has_moefp8, "n2b-r2 load flags: " + id + ": precise has no item fp8 / moefp8");
                if (!lossy && vs.empty())
                    check(!f.fp8_prefill && !f.moe_fp8, "n2b-r2 load flags: " + id + ": precise load: fp8_prefill == false, moe_fp8 == false");
                // every other flag keeps its default (the load decides only these five)
                nu::Flags rest = f, dflt{};
                rest.fp8_prefill = dflt.fp8_prefill;
                rest.moe_fp8 = dflt.moe_fp8;
                rest.moe_mxw = dflt.moe_mxw;
                rest.moe_wide = dflt.moe_wide;
                rest.moe_rbf = dflt.moe_rbf;
                check(rest == dflt, "n2b-r2 load flags: " + id + ": no other flag set at load");
                // plan() starts from the same rules (loadFlags), before WHIRL_FP8 / its own overrides
                nu::Flags viaPlanRule{};
                nu::loaderFlags(q::numericsRequest(*m, *m->env_snap), viaPlanRule);
                check(viaPlanRule == f, "n2b-r2 load flags: " + id + ": numerics::loaderFlags == applyLoadFlags");
            }
    std::printf("  n2b-r2 load flags without loadOrTune: %zu cases\n", n);
}

// arch025-M1: qwen35::WeightLoader (src/model/qwen35/weights.cpp) on the CPU. Host memory stands behind the device
// pointers (NullBackend DevBufs, upload = memcpy), each tensor of a TinyModel file gets its own byte pattern, so the
// binding table checks name -> field by content, the Mat fields against the tensor, the allocation sizes in upload
// order (matPair = one allocation, MXFP4 = data then its row refs) and the counters; the error table checks the
// messages verbatim (the texts of loader.cpp's Loader before arch025-M1).
struct WeightRun {
    whirl::device::NullBackend nb;  // destroyed last: owns every buffer below
    std::vector<whirl::device::DevBuf> bufs;
    std::vector<std::uint64_t> sizes;  // device allocations in order
    q::Weights w;
    q::LoadStats stats;
    std::string err;                // what() of the ModelError, "" when the binding passed
    std::vector<std::uint8_t> img;  // the file image (patterned)
    std::unique_ptr<gguf::File> f;
};

struct WeightCase {
    bool moe = false, embd_on_host = false, mtp = true, from_memory = false;
    std::map<std::string, std::uint32_t> types;
    std::vector<std::string> erase;
    std::map<std::string, std::vector<std::uint64_t>> shapes;  // tensor ne overrides
    std::function<void(q::Config&)> cfg_edit;
    std::function<void(q::Kernels&)> k_edit;
};

// per-tensor bytes without a short period (a chunked read of the wrong offset must show; splitmix64 of name hash + index)
std::uint8_t wpat(std::string_view name, std::uint64_t i) {
    std::uint64_t h = 1469598103934665603ull;
    for (char c : name) h = (h ^ static_cast<std::uint8_t>(c)) * 1099511628211ull;
    std::uint64_t x = h + i * 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return static_cast<std::uint8_t>(x ^ (x >> 31));
}

std::unique_ptr<WeightRun> runWeights(const WeightCase& wc) {
    static int fake = 0;
    auto r = std::make_unique<WeightRun>();
    TinyModel tm(wc.moe);
    for (const auto& [n, t] : wc.types) tm.types[n] = t;
    for (const std::string& n : wc.erase) tm.tensors.erase(n);
    for (const auto& [n, ne] : wc.shapes) tm.tensors[n] = ne;
    r->img = tm.build();
    {
        const gguf::File f0 = gguf::File::parse(r->img);
        for (const gguf::TensorInfo& t : f0.tensors()) {
            const std::uint64_t at = f0.absOffset(t);
            for (std::uint64_t i = 0; i < t.nbytes(); ++i) r->img[static_cast<std::size_t>(at + i)] = wpat(t.name, i);
        }
    }
    static int file_no = 0;
    const std::filesystem::path p = std::filesystem::temp_directory_path() / std::format("whirl_m1_weights_{}.gguf", file_no++);
    {
        std::ofstream o(p, std::ios::binary);
        o.write(reinterpret_cast<const char*>(r->img.data()), static_cast<std::streamsize>(r->img.size()));
    }
    r->f = std::make_unique<gguf::File>(wc.from_memory ? gguf::File::parse(r->img) : gguf::File::open(p.string()));
    // the config of the unchanged model (Model::load has validated it by now): the loader's own checks are under test
    const std::vector<std::uint8_t> img0 = TinyModel(wc.moe).build();
    q::Config cfg = q::Config::fromGguf(gguf::File::parse(img0));
    if (wc.cfg_edit) wc.cfg_edit(cfg);
    q::Kernels k{};
    for (const gguf::GgmlType t : {gguf::GgmlType::f32, gguf::GgmlType::mxfp4}) {
        k.gemv1[static_cast<std::size_t>(t)] = &fake;
        k.moe_gu[static_cast<std::size_t>(t)] = &fake;
    }
    if (wc.k_edit) wc.k_edit(k);
    std::vector<std::uint8_t> staging(4096);  // small: the chunked reads (uploadTo, uploadMx rows) run several times
    WeightRun& R = *r;
    q::WeightLoader::Device dev{[&R](std::uint64_t n) {
                                    R.bufs.push_back(whirl::device::DevBuf::alloc(R.nb, n));
                                    R.sizes.push_back(n);
                                    return R.bufs.back().get();
                                },
                                [](q::DevPtr d, const void* s, std::size_t n) { std::memcpy(reinterpret_cast<void*>(d), s, n); }, &R.nb};
    try {
        q::WeightLoader ld(*r->f, cfg, k, r->w, r->stats, dev, staging.data(), staging.size());
        r->w.layers.resize(cfg.n_layer);
        ld.embeddings(wc.embd_on_host);
        for (std::uint32_t il = 0; il < cfg.n_layer; ++il) ld.layer(il);
        if (wc.mtp) r->w.mtp = ld.mtpBlock();
    } catch (const q::ModelError& e) {
        r->err = e.what();
    }
    r->f.reset();
    std::error_code ec;
    std::filesystem::remove(p, ec);
    return r;
}

void testWeightBinding() {
    using GT = gguf::GgmlType;
    const auto bytesOf = [](const WeightRun& r, const std::string& name) {
        const gguf::File f = gguf::File::parse(r.img);
        const gguf::TensorInfo* t = f.tensor(name);
        const std::uint64_t at = f.absOffset(*t);
        return std::vector<std::uint8_t>(r.img.begin() + static_cast<std::ptrdiff_t>(at), r.img.begin() + static_cast<std::ptrdiff_t>(at + t->nbytes()));
    };
    const auto at = [](q::DevPtr p, std::uint64_t n) {
        const auto* b = reinterpret_cast<const std::uint8_t*>(p);
        return std::vector<std::uint8_t>(b, b + n);
    };
    for (const bool moe : {false, true}) {
        for (const bool host : {false, true}) {
            WeightCase wc;
            wc.moe = moe;
            wc.embd_on_host = host;
            if (!moe) wc.types["blk.0.ffn_gate.weight"] = static_cast<std::uint32_t>(GT::mxfp4);  // one MXFP4 matrix (repack + row refs)
            // ssm_alpha with one row more than ssm_beta: a pair bound the wrong way round shows in nrows (matPair allows it)
            if (!host) wc.shapes["blk.0.ssm_alpha.weight"] = {256, 3};
            const std::unique_ptr<WeightRun> rp = runWeights(wc);
            const WeightRun& r = *rp;
            const std::string tag = std::format("weights ({}, embd {}): ", moe ? "moe" : "dense", host ? "host" : "device");
            check(r.err.empty(), tag + "binds (" + r.err + ")");
            if (!r.err.empty()) continue;
            const gguf::File f = gguf::File::parse(r.img);
            // the binding table: field <- tensor, in Model::load's upload order (pairs: one allocation)
            struct Row {
                std::string field;
                std::string name;
                const q::Mat* m;     // matrix field (else d)
                const q::DevPtr* d;  // vector field
                bool alloc;          // starts a device allocation
            };
            std::vector<Row> rows;
            const auto M = [&](std::string field, std::string name, const q::Mat& m, bool alloc = true) {
                rows.push_back({std::move(field), std::move(name), &m, nullptr, alloc});
            };
            const auto V = [&](std::string field, std::string name, const q::DevPtr& d) {
                rows.push_back({std::move(field), std::move(name), nullptr, &d, true});
            };
            const auto bn = [](std::uint32_t l, const char* s) { return q::WeightLoader::bn(l, s); };
            M("tok_embd", "token_embd.weight", r.w.tok_embd, !host);
            M("output", "output.weight", r.w.output);
            V("output_norm", "output_norm.weight", r.w.output_norm);
            const auto ffn = [&](const std::string& pre, std::uint32_t l, const q::Mat& g, const q::Mat& u, const q::Mat& d,
                                 const std::optional<q::MoeW>& mo) {
                const std::string sfx = moe ? "_shexp.weight" : ".weight";
                M(pre + "ffn_gate", bn(l, ("ffn_gate" + sfx).c_str()), g);
                M(pre + "ffn_up", bn(l, ("ffn_up" + sfx).c_str()), u);
                M(pre + "ffn_down", bn(l, ("ffn_down" + sfx).c_str()), d);
                if (moe) {
                    check(mo.has_value(), tag + pre + "moe bound");
                    if (!mo) return;
                    V(pre + "moe.router", bn(l, "ffn_gate_inp.weight"), mo->router.ptr);
                    V(pre + "moe.sh_gate", bn(l, "ffn_gate_inp_shexp.weight"), mo->sh_gate);
                    M(pre + "moe.gate", bn(l, "ffn_gate_exps.weight"), mo->gate);
                    M(pre + "moe.up", bn(l, "ffn_up_exps.weight"), mo->up);
                    M(pre + "moe.down", bn(l, "ffn_down_exps.weight"), mo->down);
                }
            };
            const auto attn = [&](const std::string& pre, std::uint32_t l, const q::AttnW& a) {
                M(pre + "attn.q", bn(l, "attn_q.weight"), a.q);
                M(pre + "attn.k", bn(l, "attn_k.weight"), a.k);
                M(pre + "attn.v", bn(l, "attn_v.weight"), a.v);
                M(pre + "attn.o", bn(l, "attn_output.weight"), a.o);
                V(pre + "attn.q_norm", bn(l, "attn_q_norm.weight"), a.q_norm);
                V(pre + "attn.k_norm", bn(l, "attn_k_norm.weight"), a.k_norm);
            };
            check(r.w.layers.size() == 2, tag + "two trunk layers");
            for (std::uint32_t l = 0; l < r.w.layers.size(); ++l) {
                const q::Layer& L = r.w.layers[l];
                const std::string pre = std::format("layers[{}].", l);
                V(pre + "attn_norm", bn(l, "attn_norm.weight"), L.attn_norm);
                V(pre + "post_norm", bn(l, "post_attention_norm.weight"), L.post_norm);
                ffn(pre, l, L.ffn_gate, L.ffn_up, L.ffn_down, L.moe);
                check(L.kind == (l == 1 ? q::LayerKind::attn : q::LayerKind::gdn), tag + pre + "kind");
                if (l == 1) {
                    attn(pre, l, L.attn);
                } else {
                    M(pre + "gdn.qkv", bn(l, "attn_qkv.weight"), L.gdn.qkv);
                    M(pre + "gdn.gate", bn(l, "attn_gate.weight"), L.gdn.gate);
                    M(pre + "gdn.beta", bn(l, "ssm_beta.weight"), L.gdn.beta);
                    M(pre + "gdn.alpha", bn(l, "ssm_alpha.weight"), L.gdn.alpha, false);  // after beta in one allocation
                    M(pre + "gdn.out", bn(l, "ssm_out.weight"), L.gdn.out);
                    V(pre + "gdn.conv", bn(l, "ssm_conv1d.weight"), L.gdn.conv);
                    V(pre + "gdn.dt", bn(l, "ssm_dt.bias"), L.gdn.dt);
                    V(pre + "gdn.a", bn(l, "ssm_a"), L.gdn.a);
                    V(pre + "gdn.norm", bn(l, "ssm_norm.weight"), L.gdn.norm);
                    check(q::rowsContiguous(L.gdn.beta, L.gdn.alpha), tag + "beta / alpha contiguous");
                }
            }
            check(r.stats.gdn_ba_contig == 1, tag + "gdn_ba_contig 1");
            check(r.w.mtp.has_value(), tag + "MTP block bound");
            if (r.w.mtp) {
                const q::MtpW& t = *r.w.mtp;
                attn("mtp.", 2, t.attn);
                V("mtp.attn_norm", bn(2, "attn_norm.weight"), t.attn_norm);
                V("mtp.post_norm", bn(2, "post_attention_norm.weight"), t.post_norm);
                ffn("mtp.", 2, t.ffn_gate, t.ffn_up, t.ffn_down, t.moe);
                M("mtp.eh_proj", bn(2, "nextn.eh_proj.weight"), t.eh_proj);
                V("mtp.enorm", bn(2, "nextn.enorm.weight"), t.enorm);
                V("mtp.hnorm", bn(2, "nextn.hnorm.weight"), t.hnorm);
                V("mtp.head_norm", bn(2, "nextn.shared_head_norm.weight"), t.head_norm);
            }
            // every field holds its tensor (MXFP4: the repacked rows), with the tensor's type and shape
            std::vector<std::uint64_t> want_sizes;
            std::uint64_t want_bytes = 0, want_lossy = 0;
            std::array<std::uint64_t, q::n_types> want_tb{};
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const Row& w = rows[i];
                const gguf::TensorInfo* t = f.tensor(w.name);
                check(t != nullptr, tag + w.field + ": tensor " + w.name);
                if (!t) continue;
                std::vector<std::uint8_t> want = bytesOf(r, w.name);
                const q::DevPtr p = w.m ? w.m->ptr : *w.d;
                if (t->type == GT::mxfp4) {
                    const std::uint64_t rb = t->rowBytes();
                    std::vector<std::uint8_t> tmp(static_cast<std::size_t>(rb)), refs;
                    for (std::uint64_t ri = 0; ri < t->rows(); ++ri) {
                        std::uint8_t* row = want.data() + ri * rb;
                        refs.push_back(whirl::kernels::repackMxfp4Row(row, row, static_cast<int>(t->ne[0]), &want_lossy, tmp.data()));
                    }
                    check(w.m && w.m->ref != 0 && at(w.m->ref, refs.size()) == refs, tag + w.field + ": MXFP4 row refs");
                    want_sizes.push_back(t->nbytes());
                    want_sizes.push_back(t->rows());
                } else if (w.alloc && !(host && w.field == "tok_embd")) {
                    // a pair's first matrix: one allocation of both (the next row is the pair's second)
                    const bool pair = i + 1 < rows.size() && !rows[i + 1].alloc;
                    want_sizes.push_back(t->nbytes() + (pair ? f.tensor(rows[i + 1].name)->nbytes() : 0));
                }
                check(p != 0 && at(p, t->nbytes()) == want, tag + w.field + " <- " + w.name + ": bytes");
                if (w.m) {
                    check(w.m->ty == t->type && w.m->ncols == t->ne[0] && w.m->nrows == t->rows() && w.m->row_bytes == t->rowBytes(),
                          tag + w.field + ": type and shape");
                }
                want_bytes += t->nbytes();
                if (!(host && w.field == "tok_embd")) want_tb[static_cast<std::size_t>(t->type)] += t->nbytes();
            }
            check(r.sizes == want_sizes,
                  tag + std::format("allocation sizes in upload order ({} allocations, want {})", r.sizes.size(), want_sizes.size()));
            check(r.stats.bytes == want_bytes && r.stats.tensors == rows.size(), tag + "LoadStats bytes / tensors");
            check(r.w.type_bytes == want_tb, tag + "type_bytes");
            check(r.w.mx_fold_lossy == want_lossy, tag + "mx_fold_lossy");
            check(host ? (r.w.embd_host.bytes() == f.tensor("token_embd.weight")->nbytes() &&
                          r.w.tok_embd.ptr == reinterpret_cast<std::uintptr_t>(r.w.embd_host.get()))
                       : !r.w.embd_host,
                  tag + "token_embd in pinned host memory only with embd_on_host");
            if (moe) {
                const q::MoeW& mo = *r.w.layers[0].moe;
                check(mo.router.ty == GT::f32 && mo.router.ncols == 256 && mo.router.nrows == 4 && mo.router.row_bytes == 1024,
                      tag + "router Mat");
            }
        }
    }
    {
        // tied output head, no shared head norm: embd_on_host needs an output head (token_embd stays on the device)
        WeightCase wc;
        wc.embd_on_host = true;
        wc.erase = {"output.weight", "blk.2.nextn.shared_head_norm.weight"};
        const std::unique_ptr<WeightRun> r = runWeights(wc);
        check(r->err.empty(), "weights (tied): binds (" + r->err + ")");
        check(!r->w.embd_host && r->w.tok_embd.ptr != 0 && r->w.output.ptr == r->w.tok_embd.ptr && r->w.output.nrows == r->w.tok_embd.nrows,
              "weights (tied): output = token_embd on the device");
        check(r->w.mtp && r->w.mtp->head_norm == r->w.output_norm, "weights (tied): MTP head_norm = output_norm without nextn.shared_head_norm");
        WeightCase wn;
        wn.mtp = false;
        const std::unique_ptr<WeightRun> n = runWeights(wn);
        check(n->err.empty() && !n->w.mtp, "weights (no MTP): no block bound");
    }
    // the error table (ModelError::what(), verbatim)
    struct Err {
        const char* what;
        WeightCase wc;
        std::string want;
    };
    const auto T = [](GT t) { return static_cast<std::uint32_t>(t); };
    std::vector<Err> errs;
    errs.push_back({"missing trunk vector", {.erase = {"blk.0.attn_norm.weight"}}, "MissingTensor: blk.0.attn_norm.weight"});
    errs.push_back({"missing token_embd", {.erase = {"token_embd.weight"}}, "MissingTensor: token_embd.weight"});
    errs.push_back({"missing MTP vector", {.erase = {"blk.2.nextn.enorm.weight"}}, "MissingTensor: blk.2.nextn.enorm.weight"});
    errs.push_back({"vector not f32", {.types = {{"output_norm.weight", T(GT::q8_0)}}},
                    "UnsupportedTensorType: output_norm.weight: expected f32, got q8_0"});
    errs.push_back({"matrix without a kernel", {.types = {{"blk.1.attn_q.weight", T(GT::q4_k)}}},
                    "UnsupportedTensorType: blk.1.attn_q.weight: no kernel for type q4_K"});
    errs.push_back({"MXFP4 row not a multiple of 256", {.types = {{"blk.1.attn_output.weight", T(GT::mxfp4)}}},
                    "UnsupportedTensorType: blk.1.attn_output.weight: MXFP4 row not a multiple of 256"});
    errs.push_back({"missing router", {.moe = true, .erase = {"blk.0.ffn_gate_inp.weight"}}, "MissingTensor: blk.0.ffn_gate_inp.weight"});
    errs.push_back({"router not f32", {.moe = true, .types = {{"blk.0.ffn_gate_inp.weight", T(GT::f16)}}},
                    "UnsupportedTensorType: blk.0.ffn_gate_inp.weight"});
    errs.push_back({"router shape", {.moe = true, .cfg_edit = [](q::Config& c) { c.n_expert = 8; }}, "UnsupportedTensorType: blk.0.ffn_gate_inp.weight"});
    errs.push_back({"experts without a MoE kernel", {.moe = true, .k_edit = [](q::Kernels& k) { k.moe_gu[0] = nullptr; }},
                    "UnsupportedTensorType: blk.0 ffn_gate_exps: no MoE kernel for type f32"});
    errs.push_back({"MoE shape", {.moe = true, .cfg_edit = [](q::Config& c) { c.n_expert_used = 65; }}, "UnsupportedMoeShape: blk.0"});
    errs.push_back({"file not openable", {.from_memory = true}, "OpenFailed"});
    for (const Err& e : errs) {
        const std::unique_ptr<WeightRun> r = runWeights(e.wc);
        check(r->err == e.want, std::format("weights error table: {}: got '{}', want '{}'", e.what, r->err, e.want));
    }
}


// arch025-M2 (R-8b): qwen35::KvPool / SeqTable / kvArrays (src/model/qwen35/kv.h) on the host. A fake device side
// (alloc_zero hands out distinct addresses and logs the size, free logs the address) stands for the Model's ledger.
// 1) the KV format is fixed once and read-only (compile time: kv_fmt is not assignable; run time: a second fixFormat,
//    or one after allocate, throws KvFormatFixed); unfixed = q8 (the former initializer);
// 2) allocate: every array size and the order (MTP layer first, then each attention layer; K, V, K scales, V scales)
//    against a table written from the format definitions (not from kv_layout.h), for each format x MTP x layer layout;
//    KvPoolAllocated on a second allocate; pool_pages = whole pages;
// 3) releaseArrays frees in the same order and zeroes every pointer;
// 4) kvArrays (the server's tier page layout; arch024 F-6 / mutant Q2): one entry per array in page order, each base
//    the address allocated for that layer and part, each row the table's bytes, the row sum == kvBytesPerToken;
// 5) SeqTable::mapPages: offset (kv_base + first) * 4 into ptab, ContextTooLong past seq_pages, nothing for no pages.
namespace kvt {
struct FakeDev {
    std::vector<std::uint64_t> sizes;
    std::vector<q::DevPtr> addrs, freed;
    long fail_at = -1;  // this allocation (0-based) throws
    q::KvPool::Device dev() {
        return {[this](std::uint64_t n) {
                    if (static_cast<long>(sizes.size()) == fail_at) throw std::runtime_error("kv test: out of memory");
                    sizes.push_back(n);
                    addrs.push_back(0x100000ull * (addrs.size() + 1));
                    return addrs.back();
                },
                [this](q::DevPtr p) { freed.push_back(p); }};
    }
};
// bytes per token row of each part per format (whirl/kv_format.h definitions; 0 = no such array). e = n_head_kv * head_dim
std::array<std::uint64_t, 4> rowsOf(whirl::KvFormat f, std::uint64_t e) {
    using F = whirl::KvFormat;
    switch (f) {
        case F::f16: return {2 * e, 2 * e, 0, 0};
        case F::q8: return {e, e, e / 16, e / 16};
        case F::q8h: return {e, e, e / 16, e / 16};
        case F::q8v: return {2 * e, e, 0, e / 16};
        case F::q4: return {e / 2, e / 2, e / 16, e / 16};
    }
    return {};
}
}  // namespace kvt

void testKvPool() {
    using F = whirl::KvFormat;
    // 1) the format
    static_assert(!std::is_assignable_v<decltype((std::declval<q::Model&>().kv_fmt)), F>, "kv_fmt must be read-only");
    static_assert(!std::is_copy_assignable_v<q::KvPool> && !std::is_copy_constructible_v<q::KvPool>);
    {
        q::Model m;
        check(m.kv_fmt == F::q8, "kv pool: an unfixed Model reads q8 (the former initializer)");
        m.fixFormat(F::q4);
        check(m.kv_fmt == F::q4, "kv pool: fixFormat sets the format");
        std::string code;
        try {
            m.fixFormat(F::f16);
        } catch (const q::ModelError& e) {
            code = e.code();
        }
        check(code == "KvFormatFixed" && m.kv_fmt == F::q4, "kv pool: a second fixFormat throws KvFormatFixed, format unchanged (got '" + code + "')");
    }
    const F fmts[] = {F::f16, F::q8, F::q8h, F::q8v, F::q4};
    struct Shape {
        std::uint32_t n_layer, interval, n_head_kv, head_dim;
    };
    const Shape shapes[] = {{8, 4, 4, 256}, {10, 4, 2, 256}, {6, 3, 8, 128}, {1, 1, 1, 64}};
    for (const Shape& sh : shapes)
        for (const F f : fmts)
            for (const bool has_mtp : {false, true})
                for (const std::uint32_t tokens : {1u, 256u, 257u, 4096u}) {
                    const std::string tag = std::format("kv pool {} L{}/{} kv{}x{} mtp{} tok{}", whirl::kvFormatName(f), sh.n_layer, sh.interval,
                                                        sh.n_head_kv, sh.head_dim, has_mtp ? 1 : 0, tokens);
                    q::Model m;
                    m.cfg.n_layer = sh.n_layer;
                    m.cfg.interval = sh.interval;
                    m.cfg.n_head_kv = sh.n_head_kv;
                    m.cfg.head_dim = sh.head_dim;
                    if (has_mtp) m.mtp.emplace();
                    m.kcache.assign(sh.n_layer, 0);
                    m.vcache.assign(sh.n_layer, 0);
                    m.kscale.assign(sh.n_layer, 0);
                    m.vscale.assign(sh.n_layer, 0);
                    m.fixFormat(f);
                    kvt::FakeDev d;
                    const std::uint32_t pages = m.allocate(m.cfg, has_mtp, tokens, d.dev());
                    const std::uint32_t want_pages = (tokens + q::kv_page - 1) / q::kv_page;
                    check(pages == want_pages && m.pool_pages == want_pages, tag + ": pages");
                    // 2) sizes and order
                    const std::uint64_t e = static_cast<std::uint64_t>(sh.n_head_kv) * sh.head_dim, rows = static_cast<std::uint64_t>(want_pages) * q::kv_page;
                    const std::array<std::uint64_t, 4> rb = kvt::rowsOf(f, e);
                    std::vector<std::uint64_t> want_sizes;
                    std::vector<std::pair<int, int>> owner;  // (layer or -1 = MTP, part)
                    auto layerWant = [&](int li) {
                        for (int p = 0; p < 4; ++p)
                            if (rb[p] != 0) {
                                want_sizes.push_back(rows * rb[p]);
                                owner.push_back({li, p});
                            }
                    };
                    if (has_mtp) layerWant(-1);
                    std::uint64_t per_tok = has_mtp ? rb[0] + rb[1] + rb[2] + rb[3] : 0;
                    for (std::uint32_t i = 0; i < sh.n_layer; ++i)
                        if ((i + 1) % sh.interval == 0) {
                            layerWant(static_cast<int>(i));
                            per_tok += rb[0] + rb[1] + rb[2] + rb[3];
                        }
                    check(d.sizes == want_sizes, tag + ": allocation sizes in order (MTP first; K, V, K scales, V scales)");
                    auto ptrOf = [&](int li, int p) -> q::DevPtr {
                        if (li < 0) return p == 0 ? m.mtp_kc : p == 1 ? m.mtp_vc : p == 2 ? m.mtp_ks : m.mtp_vs;
                        const std::size_t i = static_cast<std::size_t>(li);
                        return p == 0 ? m.kcache[i] : p == 1 ? m.vcache[i] : p == 2 ? m.kscale[i] : m.vscale[i];
                    };
                    bool bound = d.addrs.size() == owner.size();
                    for (std::size_t j = 0; bound && j < owner.size(); ++j) bound = ptrOf(owner[j].first, owner[j].second) == d.addrs[j];
                    check(bound, tag + ": each array holds its own allocation");
                    std::size_t nonzero = 0;
                    for (std::uint32_t i = 0; i < sh.n_layer; ++i)
                        nonzero += (m.kcache[i] != 0) + (m.vcache[i] != 0) + (m.kscale[i] != 0) + (m.vscale[i] != 0);
                    nonzero += (m.mtp_kc != 0) + (m.mtp_vc != 0) + (m.mtp_ks != 0) + (m.mtp_vs != 0);
                    check(nonzero == owner.size(), tag + ": no other array set");
                    // 4) kvArrays: page order, bases, rows, sum == the model's KV bytes per token
                    const std::vector<q::KvArray> ka = q::kvArrays(m, m.cfg, has_mtp);
                    std::vector<std::pair<int, int>> ka_owner;
                    for (std::uint32_t i = 0; i < sh.n_layer; ++i)
                        if ((i + 1) % sh.interval == 0)
                            for (int p = 0; p < 4; ++p)
                                if (rb[p] != 0) ka_owner.push_back({static_cast<int>(i), p});
                    if (has_mtp)
                        for (int p = 0; p < 4; ++p)
                            if (rb[p] != 0) ka_owner.push_back({-1, p});
                    bool kok = ka.size() == ka_owner.size();
                    std::uint64_t ka_sum = 0;
                    for (std::size_t j = 0; kok && j < ka.size(); ++j) {
                        kok = ka[j].base == ptrOf(ka_owner[j].first, ka_owner[j].second) && ka[j].row == rb[static_cast<std::size_t>(ka_owner[j].second)];
                        ka_sum += ka[j].row;
                    }
                    check(kok, tag + ": kvArrays = attention layers then MTP, K, V, K scales, V scales, rows per format");
                    check(ka_sum == per_tok && ka_sum == m.kvBytesPerToken(),
                          std::format("{}: kvArrays page row {} == table {} == kvBytesPerToken {}", tag, ka_sum, per_tok, m.kvBytesPerToken()));
                    // the format is fixed once the pool is allocated; a second allocate is refused
                    std::string c1, c2;
                    try {
                        m.allocate(m.cfg, has_mtp, tokens, d.dev());
                    } catch (const q::ModelError& x) {
                        c1 = x.code();
                    }
                    check(c1 == "KvPoolAllocated" && d.sizes.size() == want_sizes.size(), tag + ": second allocate -> KvPoolAllocated, nothing allocated");
                    // 3) release order = allocation order, pointers zeroed; pool_pages stays (Model::freeKvPool's)
                    m.releaseArrays(m.cfg, d.dev());
                    check(d.freed == d.addrs, tag + ": releaseArrays frees in allocation order");
                    std::size_t left = 0;
                    for (std::uint32_t i = 0; i < sh.n_layer; ++i)
                        left += (m.kcache[i] != 0) + (m.vcache[i] != 0) + (m.kscale[i] != 0) + (m.vscale[i] != 0);
                    left += (m.mtp_kc != 0) + (m.mtp_vc != 0) + (m.mtp_ks != 0) + (m.mtp_vs != 0);
                    check(left == 0 && m.pool_pages == want_pages, tag + ": pointers zeroed, pool_pages left to the caller");
                    m.releaseArrays(m.cfg, d.dev());
                    check(d.freed.size() == d.addrs.size(), tag + ": a second release frees nothing");
                    m.pool_pages = 0;
                    try {
                        m.fixFormat(F::f16);
                    } catch (const q::ModelError& x) {
                        c2 = x.code();
                    }
                    check(c2 == "KvFormatFixed" && m.kv_fmt == f, tag + ": the format stays fixed after allocate");
                }
    // an unfixed pool allocates as q8 (old default) and is fixed by it
    {
        q::Model m;
        m.cfg.n_layer = 4;
        m.cfg.interval = 4;
        m.cfg.n_head_kv = 4;
        m.cfg.head_dim = 256;
        m.kcache.assign(4, 0);
        m.vcache.assign(4, 0);
        m.kscale.assign(4, 0);
        m.vscale.assign(4, 0);
        kvt::FakeDev d;
        m.allocate(m.cfg, false, 256, d.dev());
        check(d.sizes == std::vector<std::uint64_t>{256 * 1024, 256 * 1024, 256 * 64, 256 * 64}, "kv pool: unfixed allocates q8");
        bool threw = false;
        m.pool_pages = 0;
        try {
            m.fixFormat(F::q4);
        } catch (const q::ModelError&) {
            threw = true;
        }
        check(threw, "kv pool: allocate fixes the format");
    }
    // an allocation that throws part way: pool_pages stays 0, the arrays allocated so far are set (the server's
    // resizePool then sets pool_pages = 1 and frees them)
    for (long fail = 0; fail < 4; ++fail) {
        q::Model m;
        m.cfg.n_layer = 4;
        m.cfg.interval = 2;
        m.cfg.n_head_kv = 4;
        m.cfg.head_dim = 256;
        m.kcache.assign(4, 0);
        m.vcache.assign(4, 0);
        m.kscale.assign(4, 0);
        m.vscale.assign(4, 0);
        m.fixFormat(F::q8);
        kvt::FakeDev d;
        d.fail_at = 2 + fail;
        bool threw = false;
        try {
            m.allocate(m.cfg, false, 512, d.dev());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw && m.pool_pages == 0 && d.addrs.size() == static_cast<std::size_t>(2 + fail),
              std::format("kv pool: allocation {} throws -> pool_pages 0, {} arrays kept for the caller to free", 2 + fail, 2 + fail));
        m.releaseArrays(m.cfg, d.dev());
        check(d.freed == d.addrs, "kv pool: the partial pool is released in order");
    }
}

void testSeqTableMapPages() {
    q::SeqTable t;
    t.seq_pages = 8;
    t.ptab = 0x40000;
    t.seqs.resize(3);
    t.seqs[0].kv_base = 0;
    t.seqs[1].kv_base = 8;
    t.seqs[2].kv_base = 16;
    struct Up {
        q::DevPtr dst;
        std::vector<std::int32_t> v;
    };
    std::vector<Up> ups;
    const auto up = [&](q::DevPtr dst, const void* src, std::size_t n) {
        const auto* p = static_cast<const std::int32_t*>(src);
        ups.push_back({dst, std::vector<std::int32_t>(p, p + n / 4)});
    };
    const std::int32_t ph[] = {5, 9, 2};
    t.mapPages(2, 3, ph, up);
    check(ups.size() == 1 && ups[0].dst == 0x40000 + (16 + 3) * 4 && ups[0].v == std::vector<std::int32_t>{5, 9, 2}, "seq table: mapPages offset (kv_base + first) * 4");
    t.mapPages(1, 7, std::span<const std::int32_t>(ph, 0), up);
    check(ups.size() == 1, "seq table: no pages, no upload");
    std::string code;
    try {
        t.mapPages(1, 6, ph, up);
    } catch (const q::ModelError& e) {
        code = e.code();
    }
    check(code == "ContextTooLong" && ups.size() == 1, "seq table: past seq_pages -> ContextTooLong, nothing written");
    t.mapPages(0, 5, ph, up);
    check(ups.size() == 2 && ups[1].dst == 0x40000 + 5 * 4, "seq table: the last pages of a sequence");
}

// ---- arch025-M3: Scratch / TuneTable private bases, the tune cache text, Model::LayerSubset

// Matrices of a layer in tuneMats order, written here from the definition (not by calling Model::tuneMats)
std::vector<q::Mat*> m3MatsOf(q::Layer& L) {
    std::vector<q::Mat*> v;
    if (L.kind == q::LayerKind::attn) v = {&L.attn.q, &L.attn.k, &L.attn.v, &L.attn.o};
    else v = {&L.gdn.qkv, &L.gdn.gate, &L.gdn.beta, &L.gdn.alpha, &L.gdn.out};
    v.push_back(&L.ffn_gate);
    v.push_back(&L.ffn_up);
    v.push_back(&L.ffn_down);
    return v;
}

// layers with a few shared shapes (the text has one line per distinct (bucket, type, rows, cols))
void m3Layers(q::Model& m, std::uint32_t seed, bool with_tune) {
    m.layers.assign(5, q::Layer{});
    std::uint32_t s = seed;
    auto rnd = [&s] { s = s * 1664525u + 1013904223u; return s >> 8; };
    const gguf::GgmlType tys[] = {gguf::GgmlType::q4_k, gguf::GgmlType::q6_k, gguf::GgmlType::mxfp4, gguf::GgmlType::f16};
    for (std::size_t il = 0; il < m.layers.size(); ++il) {
        q::Layer& L = m.layers[il];
        L.kind = (il + 1) % 4 == 0 ? q::LayerKind::attn : q::LayerKind::gdn;
        for (q::Mat* w : m3MatsOf(L)) {
            w->ty = tys[rnd() % 4];
            w->nrows = 256 * (1 + rnd() % 3);
            w->ncols = 512 * (1 + rnd() % 2);
        }
    }
    // a choice per (shape, bucket), as autotune writes them (matrices of one shape share their choices)
    if (with_tune)
        for (q::Layer& L : m.layers)
            for (q::Mat* w : m3MatsOf(L))
                for (std::size_t bb = 0; bb < q::n_tune; ++bb)
                    w->tune[bb] = static_cast<std::uint8_t>((seed * 131u + static_cast<std::uint32_t>(w->ty) * 31u + w->nrows * 7u + w->ncols + bb * 17u) % q::n_choices);
}

std::string m3ExpectedText(q::Model& m) {
    std::string out;
    std::set<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> seen;
    for (q::Layer& L : m.layers)
        for (q::Mat* w : m3MatsOf(L))
            for (std::uint32_t b = 0; b < q::n_tune; ++b)
                if (seen.insert({b, static_cast<std::uint32_t>(w->ty), w->nrows, w->ncols}).second)
                    out += std::format("{} {} {} {} {}\n", b, static_cast<std::uint32_t>(w->ty), w->nrows, w->ncols, w->tune[b]);
    return out;
}

std::vector<std::array<std::uint8_t, q::n_tune>> m3Tunes(q::Model& m) {
    std::vector<std::array<std::uint8_t, q::n_tune>> v;
    for (q::Layer& L : m.layers)
        for (q::Mat* w : m3MatsOf(L)) v.push_back(w->tune);
    return v;
}

void testTuneTable() {
    // the private bases: no conversion outside the model, read-only scratch view, named tune table
    static_assert(!std::is_convertible_v<q::Model*, q::Scratch*>, "Scratch is a private base of Model");
    static_assert(!std::is_convertible_v<q::Model*, q::TuneTable*>, "TuneTable is a private base of Model");
    static_assert(std::is_same_v<decltype(std::declval<const q::Model&>().scratch()), const q::Scratch&>);
    static_assert(std::is_same_v<decltype(std::declval<q::Model&>().tuneTable()), q::TuneTable&>);
    {
        const auto m_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
        q::Model& m = *m_heap;
        const q::TuneTable& t = m.tuneTable();
        check(t.tune_mask == ~0ull && !t.tune_cold, "tune table: defaults tune_mask ~0, tune_cold false");
        check(t.gemv_r == q::defaultGemvR() && t.gemv_w == q::defaultGemvW() && t.gemv_w_head == q::defaultGemvWHead(),
              "tune table: GEMV tables start at the defaults");
        const q::Scratch& s = m.scratch();
        check(s.x == 0 && s.logits == 0 && s.mm_class == 1 && s.ff_scratch == 0 && s.dq_rows == 0, "scratch: initial values");
    }
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        const auto a_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
        q::Model& a = *a_heap;
        m3Layers(a, seed, true);
        const std::string text = a.writeTune();
        check(text == m3ExpectedText(a), std::format("tune text: writeTune == the definition (seed {})", seed));
        std::vector<q::Mat*> mats;
        for (q::Layer& L : a.layers)
            for (q::Mat* w : m3MatsOf(L)) mats.push_back(w);
        check(q::tuneText(mats) == text, "tune text: tuneText over the layers' matrices == writeTune");
        // round trip into the same shapes
        const auto b_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
        q::Model& b = *b_heap;
        m3Layers(b, seed, false);
        check(b.readTune(text, q::n_tune) && m3Tunes(b) == m3Tunes(a), "tune text: readTune(writeTune) restores every choice");
        // buckets [0, 2) only (the old tune cache)
        const auto c_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
        q::Model& c = *c_heap;
        m3Layers(c, seed, false);
        bool ok2 = c.readTune(text, 2);
        bool only2 = true;
        auto ta = m3Tunes(a), tc = m3Tunes(c);
        for (std::size_t i = 0; i < ta.size(); ++i)
            for (std::size_t bb = 0; bb < q::n_tune; ++bb) only2 = only2 && tc[i][bb] == (bb < 2 ? ta[i][bb] : 0);
        check(ok2 && only2, "tune text: n_buckets 2 applies buckets 0 and 1 only");
        // CRLF line ends and blank lines read the same
        std::string crlf;
        for (char ch : text) crlf += ch == '\n' ? std::string("\r\n\r\n") : std::string(1, ch);
        const auto d_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
        q::Model& d = *d_heap;
        m3Layers(d, seed, false);
        check(d.readTune(crlf, q::n_tune) && m3Tunes(d) == ta, "tune text: CRLF and blank lines");
        // malformed: nothing applied
        for (const std::string bad : {text + "1 2 3\n", text + std::format("0 2 256 512 {}\n", q::n_choices)}) {
            const auto e_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
            q::Model& e = *e_heap;
            m3Layers(e, seed, false);
            const auto before = m3Tunes(e);
            check(!e.readTune(bad, q::n_tune) && m3Tunes(e) == before, "tune text: malformed line / choice >= n_choices -> false, nothing applied");
        }
        // stale cache: one shape missing -> false; the matrices before its first use (in order) took their choices
        {
            const std::size_t nl = text.find('\n', text.size() / 2);
            const std::size_t l0 = text.rfind('\n', nl - 1) + 1;
            const std::string line = text.substr(l0, nl - l0);
            std::uint32_t lb, lt, lr, lc, lv;
            std::sscanf(line.c_str(), "%u %u %u %u %u", &lb, &lt, &lr, &lc, &lv);
            const std::string stale = text.substr(0, l0) + text.substr(nl + 1);
            const auto f_heap = std::make_unique<q::Model>();  // heap: 7 Models in one frame overflow the 1 MiB stack under ASan (arch025-int3)
            q::Model& f = *f_heap;
            m3Layers(f, seed, false);
            const bool r = f.readTune(stale, q::n_tune);
            // expectation: walk the matrices in order; each takes buckets until (lb, lt, lr, lc) is asked for
            bool stop = false, same = true;
            std::vector<q::Mat*> fm;
            for (q::Layer& L : f.layers)
                for (q::Mat* w : m3MatsOf(L)) fm.push_back(w);
            for (std::size_t i = 0; i < mats.size(); ++i)
                for (std::uint32_t bb = 0; bb < q::n_tune; ++bb) {
                    const bool missing = bb == lb && static_cast<std::uint32_t>(mats[i]->ty) == lt && mats[i]->nrows == lr && mats[i]->ncols == lc;
                    if (missing) stop = true;
                    const std::uint8_t want = stop ? 0 : mats[i]->tune[bb];
                    same = same && fm[i]->tune[bb] == want;
                }
            check(!r && same, std::format("tune text: missing shape {} -> false, earlier matrices applied in order", line));
        }
    }
}

void testLayerSubset() {
    q::Model m;
    m.cfg.n_layer = 5;
    m.layers.assign(5, q::Layer{});
    for (std::size_t i = 0; i < 5; ++i) m.layers[i].attn_norm = 0x1000 + i;
    m.kcache = {0x10, 0x11, 0x12, 0x13, 0x14};
    m.vcache = {0x20, 0x21, 0x22, 0x23, 0x24};
    m.kscale = {0x30, 0x31, 0x32, 0x33, 0x34};
    m.vscale = {0x40, 0x41, 0x42, 0x43, 0x44};
    m.state_tables.emplace_back(std::vector<q::DevPtr>{0x50, 0x51, 0x52, 0x53, 0x54});
    m.conv_state = std::span<q::DevPtr>(m.state_tables.back());
    m.state_tables.emplace_back(std::vector<q::DevPtr>{0x60, 0x61, 0x62, 0x63, 0x64});
    m.ssm_state = std::span<q::DevPtr>(m.state_tables.back());
    const auto k0 = m.kcache, v0 = m.vcache, ks0 = m.kscale, vs0 = m.vscale;
    const q::DevPtr* conv_p = m.conv_state.data();
    const q::DevPtr* ssm_p = m.ssm_state.data();
    {
        q::Model::LayerSubset ls(m, {3, 0});
        check(m.layers.size() == 2 && m.layers[0].attn_norm == 0x1003 && m.layers[1].attn_norm == 0x1000, "layer subset: the selected layers in sel order");
        check(m.kcache == std::vector<q::DevPtr>{0x13, 0x10, 0, 0, 0} && m.vcache == std::vector<q::DevPtr>{0x23, 0x20, 0, 0, 0} &&
                  m.kscale == std::vector<q::DevPtr>{0x33, 0x30, 0, 0, 0} && m.vscale == std::vector<q::DevPtr>{0x43, 0x40, 0, 0, 0},
              "layer subset: KV arrays permuted, the rest 0, n_layer long");
        check(m.conv_state.size() == 5 && m.conv_state[0] == 0x53 && m.conv_state[1] == 0x50 && m.conv_state[2] == 0 &&
                  m.ssm_state[0] == 0x63 && m.ssm_state[1] == 0x60 && m.ssm_state[4] == 0 && m.conv_state.data() != conv_p,
              "layer subset: state views permuted (own storage)");
        check(m.decode_graph == nullptr, "layer subset: no decode graph");
    }
    check(m.layers.size() == 5 && m.layers[3].attn_norm == 0x1003 && m.kcache == k0 && m.vcache == v0 && m.kscale == ks0 && m.vscale == vs0 &&
              m.conv_state.data() == conv_p && m.ssm_state.data() == ssm_p && m.conv_state[3] == 0x53,
          "layer subset: everything put back by the destructor");
}

// arch025-M4: the per-device MTP defaults (mtpDefaults, src/spec/policy.cpp; moved from src/model/config.cpp) for both
// device profiles x dense / MoE, every field, and exeDirectory (the folder of this executable). Expected values are
// written from the definition (R9700 = reference prior; 8060S: verify rows cost more -> n-gram slope 0.12 for dense).
void testMtpDefaults() {
    struct Row {
        whirl::hip::Arch arch;
        bool moe;
        std::uint32_t drafts;
        bool automatic;
        float slope;
    };
    const Row rows[] = {
        {whirl::hip::Arch::gfx1201, false, 8, true, 0.015f},
        {whirl::hip::Arch::gfx1201, true, 1, false, 0.015f},
        {whirl::hip::Arch::gfx1151, false, 8, true, 0.12f},
        {whirl::hip::Arch::gfx1151, true, 1, false, 0.015f},
    };
    for (const Row& r : rows) {
        const q::MtpDefaults d = q::mtpDefaults(r.moe, r.arch);
        const std::string at = std::string(r.arch == whirl::hip::Arch::gfx1151 ? "gfx1151" : "gfx1201") + (r.moe ? " moe" : " dense");
        check(d.drafts == r.drafts, "mtpDefaults drafts: " + at);
        check(d.p_min == 0.0f, "mtpDefaults p_min: " + at);
        check(d.adapt == 0, "mtpDefaults adapt: " + at);
        check(d.automatic == r.automatic, "mtpDefaults automatic: " + at);
        check(d.ngram_min == 3, "mtpDefaults ngram_min: " + at);
        check(d.ngram_slope == r.slope, "mtpDefaults ngram_slope: " + at);
    }
    check(q::mtpDefaults(false).ngram_slope == 0.015f && q::mtpDefaults(false).drafts == 8, "mtpDefaults: the default arch is gfx1201");
    const std::string dir = q::exeDirectory();
    check(!dir.empty() && std::filesystem::exists(std::filesystem::path(dir) / "whirl-model-tests.exe"),
          "exeDirectory: the folder of the running executable (" + dir + ")");
}

// arch025-M5: the architecture registry (src/model/arch_registry.h) and the product table (src/model/qwen35/module.cpp).
// (a) the table: one qwen35 family serving qwen35 (dense) and qwen35moe (MoE), every name in exactly one row (hipfire's
//     carriers_are_disjoint), and the module's functions are the qwen35 ones the server called directly before M5;
// (b) lookups: known names, unknown and case-changed names, a test table (hipfire-arch-toy: never in the product table);
// (c) the UnsupportedArch message is byte-equal to v0.2.4 0e35407's literal (config.cpp:72 there), also through
//     Config::fromGguf; supportedArchs joins 1 / 2 / 3 names;
// (d) slotStateBytes == the server's per-slot formula (moved out of server_main.cpp's dGPU / UMA branches).
// arch025-lane2 leg 6: a toy load entry that records its call and loads nothing (testArchRegistry (e))
struct ToyLoad {
    static inline int calls = 0;
    static inline std::uint32_t ctx = 0;
    static inline std::uint32_t batch = 0;
    static whirl::model::Loaded load(const whirl::gguf::File&, std::uint32_t max_ctx, whirl::qwen35::LoadStats&,
                                     const whirl::qwen35::LoadOptions& lo) {
        ++calls, ctx = max_ctx, batch = lo.max_batch;
        return {};
    }
};

void testArchRegistry() {
    namespace m = whirl::model;
    const m::ArchTable& t = m::builtinArchs();
    check(t.size() == 1 && t[0].family == "qwen35", "arch table: one family, qwen35");
    check(t[0].names.size() == 2 && t[0].names[0].name == "qwen35" && !t[0].names[0].moe && t[0].names[1].name == "qwen35moe" &&
              t[0].names[1].moe,
          "arch table: qwen35 (dense), qwen35moe (MoE), in that order");
    std::set<std::string_view> seen;
    bool disjoint = true;
    for (const m::ArchModule& am : t)
        for (const m::ArchName& n : am.names) disjoint = seen.insert(n.name).second && disjoint;
    check(disjoint, "arch table: every GGUF name in exactly one row");
    // arch025-lane2 leg 5: Config::fromGguf (model.core) checks the family's names (arch_names.h), not builtinArchs();
    // the product row lists that same array, and with one family both tables give the same names and the same message
    check(t[0].names.data() == q::arch_names && t[0].names.size() == std::size(q::arch_names),
          "arch table: the qwen35 row lists the family's names (arch_names.h)");
    const m::ArchTable fam(q::arch_names_table);
    check(fam.size() == 1 && fam[0].names.data() == q::arch_names && fam[0].fromGguf == nullptr,
          "family names table: one row, the same names, no functions");
    check(m::supportedArchs(fam) == m::supportedArchs() && m::unsupportedArchText("llama", fam) == m::unsupportedArchText("llama"),
          "family names table: the product table's names and UnsupportedArch text (one family; a second one must revisit config.cpp)");
    const m::ArchModule& qm = t[0];
    check(qm.fromGguf == &q::Config::fromGguf && qm.validateTensors != nullptr, "arch table: qwen35 config reader + tensor check");
    check(qm.sizing.estimateLoad == &q::estimateLoad && qm.sizing.bufferBytes == &q::bufferBytes &&
              qm.sizing.resolveFdSplits == &q::resolveFdSplits && qm.sizing.dflashWeightBytes == &q::dflashWeightBytes &&
              qm.sizing.mtpDefaults == &q::mtpDefaults && qm.sizing.max_small_batch == q::max_small_batch,
          "arch table: the qwen35 sizing functions (the ones server_main called before M5)");
    check(m::findArch("qwen35") == &qm && m::findArch("qwen35moe") == &qm, "findArch: both names -> the qwen35 module");
    check(m::findArchName("qwen35moe") && m::findArchName("qwen35moe")->moe && m::findArchName("qwen35") && !m::findArchName("qwen35")->moe,
          "findArchName: the variant");
    for (const char* bad : {"", "llama", "qwen3", "QWEN35", "qwen35 ", "qwen35moe2", "dflash"})
        check(m::findArch(bad) == nullptr && m::findArchName(bad) == nullptr, std::string("findArch: unknown '") + bad + "'");
    // (b) a test-only table (never in builtinArchs)
    static constexpr m::ArchName toy_names[] = {{"whirl-toy", false}, {"whirl-toy-moe", true}};
    static constexpr m::ArchName one_name[] = {{"solo", false}};
    static constexpr m::ArchName three_names[] = {{"a", false}, {"b", false}, {"c", true}};
    static constexpr m::ArchModule toy_rows[] = {{"toy", toy_names, nullptr, nullptr, {}}};
    const m::ArchTable toy{toy_rows};
    check(m::findArch("whirl-toy", toy) == &toy_rows[0] && m::findArch("whirl-toy-moe", toy) == &toy_rows[0], "findArch: a test table");
    check(m::findArch("qwen35", toy) == nullptr && m::findArch("whirl-toy") == nullptr, "findArch: tables do not mix");
    // (c) the message (0e35407 src/model/config.cpp:72: "general.architecture = '" + arch + "' (WHIRL supports qwen35 and qwen35moe only)")
    check(m::supportedArchs() == "qwen35 and qwen35moe", "supportedArchs: product table");
    check(m::unsupportedArchText("llama") == "general.architecture = 'llama' (WHIRL supports qwen35 and qwen35moe only)",
          "unsupportedArchText == the v0.2.4 literal");
    check(m::unsupportedArchText("") == "general.architecture = '' (WHIRL supports qwen35 and qwen35moe only)", "unsupportedArchText: empty name");
    const m::ArchModule one_rows[] = {{"one", one_name, nullptr, nullptr, {}}};
    const m::ArchModule three_rows[] = {{"x", std::span<const m::ArchName>(three_names).first(2), nullptr, nullptr, {}},
                                        {"y", std::span<const m::ArchName>(three_names).subspan(2), nullptr, nullptr, {}}};
    check(m::supportedArchs(m::ArchTable(one_rows)) == "solo", "supportedArchs: one name");
    check(m::supportedArchs(m::ArchTable(three_rows)) == "a, b and c", "supportedArchs: three names over two rows");
    check(m::supportedArchs(m::ArchTable()) == "", "supportedArchs: empty table");
    check(m::unsupportedArchText("qwen35", toy) == "general.architecture = 'qwen35' (WHIRL supports whirl-toy and whirl-toy-moe only)",
          "unsupportedArchText: from the table it is given");
    for (const char* arch : {"llama", "deepseek2"}) {
        GgufImage g;
        g.kvString("general.architecture", arch);
        const std::vector<std::uint8_t> img = g.build();
        std::string what, code;
        try {
            (void)q::Config::fromGguf(gguf::File::parse(img));
        } catch (const q::ModelError& e) {
            what = e.what();
            code = e.code();
        }
        check(code == "UnsupportedArch" &&
                  what == std::string("UnsupportedArch: general.architecture = '") + arch + "' (WHIRL supports qwen35 and qwen35moe only)",
              std::string("Config::fromGguf UnsupportedArch text byte-equal to 0e35407: ") + what);
    }
    // (d) slotStateBytes: 8 trunk layers, attention every 4th -> 6 DeltaNet layers
    q::Config c;
    c.n_layer = 8;
    c.interval = 4;
    c.d_conv = 4;
    c.d_state = 128;
    c.n_k_heads = 2;
    c.n_v_heads = 4;
    c.d_inner = 512;
    const std::uint64_t conv_ch = 2 * 2 * 128 + 512, head_v = 512 / 4;
    const m::SlotStateBytes s = m::slotStateBytes(qm.sizing, c);
    check(s.st1 == 6 * (3 * conv_ch * 4 + 4ull * 128 * head_v * 4), "slotStateBytes: st1 (conv + DeltaNet state of 6 layers)");
    check(s.pend1 == 6 * (16 * conv_ch * 4 + 16ull * 4 * (128 + head_v + 2) * 4), "slotStateBytes: pend1 (16 replay rows)");
    m::ArchSizing s8 = qm.sizing;
    s8.max_small_batch = 8;
    check(m::slotStateBytes(s8, c).pend1 == 6 * (8 * conv_ch * 4 + 8ull * 4 * (128 + head_v + 2) * 4) && m::slotStateBytes(s8, c).st1 == s.st1,
          "slotStateBytes: replay rows follow the module's max_small_batch");
    // (e) arch025-lane2 leg 6 (X-16): the load entry. The qwen35 row has one (Model::load; run on the GPU by the golden /
    // server cases); the names-only table has none; whirl-server's loadServerModel calls the row's load once with its
    // arguments and refuses a family whose load gives no qwen35 model (whirl-server-tests fake_arch_fit loads the toy
    // family to its ServerModel and the server's pool steps)
    check(qm.load != nullptr && fam[0].load == nullptr, "arch table: the qwen35 row has a load entry, the names table none");
    static constexpr m::ArchModule toy_load[] = {{"toy", toy_names, nullptr, nullptr, {}, &ToyLoad::load}};
    GgufImage g0;
    g0.kvString("general.architecture", "whirl-toy");
    const std::vector<std::uint8_t> img0 = g0.build();
    const gguf::File f0 = gguf::File::parse(img0);
    q::LoadStats st0;
    q::LoadOptions lo0;
    lo0.max_batch = 1234;
    for (const m::ArchModule* row : {&toy_load[0], &toy_rows[0]}) {
        std::string what, code;
        try {
            (void)m::loadServerModel(*row, f0, 77, st0, lo0);
        } catch (const q::ModelError& e) {
            what = e.what();
            code = e.code();
        }
        check(code == "UnsupportedArch" &&
                  what == "UnsupportedArch: model family 'toy' (general.architecture = 'whirl-toy'): its load gives no model "
                          "whirl-server can run (the server runs the qwen35 family)",
              "loadServerModel: a family without a qwen35 model is refused: " + what);
    }
    check(ToyLoad::calls == 1 && ToyLoad::ctx == 77 && ToyLoad::batch == 1234,
          "loadServerModel: the row's load once, with its max_ctx and options (a row without a load: not called)");
}

// arch025-M6: the device layer's two named host defaults (include/whirl/device_profile.h) and the sites that read them
// since the arch check blocks: (a) the values (gfx1201 = the discrete reference row, gfx1151 = the UMA row);
// (b) hip::archFor gives k_default_arch to every gcn name that is not a gfx1151 (the code-object fallback) and
//     k_uma_estimate_arch to the gfx1151 names; (c) a Model that never went through load has arch k_default_arch and
//     the gfx1201 GEMV row (defaultGemvR; the load overwrites both); (d) mtpDefaults' default argument is
//     k_default_arch; the server's UMA snapshot count reads the 8060S row (dense 8, MoE 1 drafts).
void testDeviceDefaults() {
    namespace d = whirl::device;
    using whirl::hip::Arch;
    static_assert(d::k_default_arch == Arch::gfx1201 && d::k_uma_estimate_arch == Arch::gfx1151);
    check(d::profile(d::k_uma_estimate_arch).uma_no_vram_fit_check && !d::profile(d::k_default_arch).uma_no_vram_fit_check,
          "device defaults: UMA estimate row is UMA, default row is discrete");
    for (const char* n : {"gfx1201", "gfx1200", "gfx1100", "gfx1030", "gfx942:sramecc+:xnack-", ""})
        check(whirl::hip::archFor(n) == d::k_default_arch, std::string("archFor fallback is k_default_arch: '") + n + "'");
    for (const char* n : {"gfx1151", "gfx1151:xnack-"})
        check(whirl::hip::archFor(n) == d::k_uma_estimate_arch, std::string("archFor gfx1151 is the UMA row: '") + n + "'");
    check(std::string(whirl::hip::archName(d::k_default_arch)) == "gfx1201" &&
              std::string(whirl::hip::archName(d::k_uma_estimate_arch)) == "gfx1151",
          "device defaults: archName of the two rows");
    {
        q::Model m;
        check(m.arch == d::k_default_arch, "Model before load: arch is k_default_arch");
        const std::array<std::uint8_t, 17> r9 = {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        check(q::defaultGemvR() == r9 && q::defaultGemvR() == d::profile(d::k_default_arch).gemv_r,
              "defaultGemvR: the k_default_arch (gfx1201) row");
        check(m.tuneTable().gemv_r == q::defaultGemvR(), "Model before load: gemv_r = defaultGemvR");
    }
    for (const bool moe : {false, true}) {
        const q::MtpDefaults a = q::mtpDefaults(moe), b = q::mtpDefaults(moe, d::k_default_arch);
        check(a.drafts == b.drafts && a.automatic == b.automatic && a.ngram_slope == b.ngram_slope && a.p_min == b.p_min &&
                  a.adapt == b.adapt && a.ngram_min == b.ngram_min,
              std::string("mtpDefaults default argument is k_default_arch: ") + (moe ? "moe" : "dense"));
        check(q::mtpDefaults(moe, d::k_uma_estimate_arch).drafts == (moe ? 1u : 8u),
              std::string("UMA estimate snapshot drafts (8060S row): ") + (moe ? "moe 1" : "dense 8"));
    }
    check(q::mtpDefaults(false, d::k_uma_estimate_arch).ngram_slope == 0.12f && q::mtpDefaults(false).ngram_slope == 0.015f,
          "the two rows differ where the 8060S has its own value (dense n-gram slope)");
}

#ifdef _WIN32
namespace {
// bug-envpaths (2026-10-26): path-valued WHIRL_* read through envGet (the ANSI code page outside whirl.exe /
// whirl-server.exe, no UTF-8 manifest) and then widened, or opened through std::filesystem::path(std::string) (ANSI).
// The child is this program (--child-envpaths, before clearWhirlEnv in main) with a fixed environment. Classes:
//   A  envGet / EnvSnapshot (model layer and whirl-server's env()): WHIRL_KV_SSD_DIR (the --kv-ssd-dir env form;
//      kv_tier widens it), WHIRL_CODE_OBJECT (loader readWhole -> readFile, widen)
//   C  envGet value opened through std::filesystem::path(std::string): WHIRL_DRAFT_VOCAB=<file> (spec.cpp)
// Class B (WHIRL_ALLOC_LOG / WHIRL_LAUNCH_LOG) is testEnvPathsChild in tests/unit/unit_tests.cpp.
std::string envHex(const std::string& s) {
    std::string h;
    char b[3];
    for (unsigned char c : s) {
        std::snprintf(b, sizeof b, "%02x", c);
        h += b;
    }
    return h;
}

int childEnvPaths() {
    auto hexOpt = [](const std::optional<std::string>& v) { return v ? "set:" + envHex(*v) : std::string("unset:"); };
    const std::optional<std::string> kv = whirl::envGet("KV_SSD_DIR");
    std::printf("kv=%s", hexOpt(kv).c_str());
    if (kv && !kv->empty()) {
        std::error_code ec;
        bool made = false;
        try {
            std::filesystem::create_directories(std::filesystem::path(whirl::widen(*kv)), ec);
            made = !ec;
        } catch (...) {
        }
        std::printf(" kvmkdir=%d", made ? 1 : 0);
    }
    const whirl::config::EnvSnapshot snap = whirl::config::EnvSnapshot::capture();
    std::printf(" co=%s", hexOpt(snap.code_object).c_str());
    if (snap.code_object) {
        long long n = -1;
        try {
            n = static_cast<long long>(whirl::readFile(*snap.code_object).size());
        } catch (...) {
        }
        std::printf(" coread=%lld", n);
    }
    const q::DraftVocabChoice dv = q::draftVocabChoice(whirl::envGet("DRAFT_VOCAB"), q::exeDirectory());
    if (dv.kind == q::DraftVocabChoice::Kind::file) {
        long long n = -1;
        try {
            n = static_cast<long long>(q::readDraftVocab(dv.file).size());
        } catch (...) {
        }
        std::printf(" dv=%lld", n);
    }
    std::fflush(stdout);
    return 0;
}

struct EnvChild {
    bool started = false;
    DWORD exit_code = ~0u;
    std::string out;
};

EnvChild runEnvChild(const std::wstring& self, std::vector<std::pair<std::wstring, std::wstring>> vars, const std::filesystem::path& out_file) {
    EnvChild r;
    if (const wchar_t* v = _wgetenv(L"PATH")) vars.emplace_back(L"PATH", v);
    if (const wchar_t* v = _wgetenv(L"SystemRoot")) vars.emplace_back(L"SystemRoot", v);
    std::sort(vars.begin(), vars.end(), [](const auto& a, const auto& b) { return _wcsicmp(a.first.c_str(), b.first.c_str()) < 0; });
    std::wstring blk;
    for (const auto& [n, v] : vars) {
        blk += n;
        blk += L'=';
        blk += v;
        blk += L'\0';
    }
    blk += L'\0';
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE f = CreateFileW(out_file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return r;
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nullptr;
    si.hStdOutput = f;
    si.hStdError = f;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + self + L"\" --child-envpaths";
    r.started = CreateProcessW(self.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
                               blk.data(), nullptr, &si, &pi) != 0;
    CloseHandle(f);
    if (!r.started) return r;
    if (WaitForSingleObject(pi.hProcess, 20000) != WAIT_OBJECT_0) TerminateProcess(pi.hProcess, 99);
    GetExitCodeProcess(pi.hProcess, &r.exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    std::ifstream in(out_file, std::ios::binary);
    const std::string all{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    // arch025-int4: in a WHIRL_LEAKCHECK build (cpu_asan) the NullBackend ledger prints "LEAKCHECK: ..." on stderr at exit
    // (the fixed environment has no WHIRL_LEAKCHECK_QUIET), into the same file: those lines are not the child's answer.
    // A leak still shows as exit code 97, which every caller checks. The child's own answer has no newline, so the
    // ledger line can follow it on the same line: each "LEAKCHECK: " up to and including its newline is dropped.
    for (std::size_t p = 0; p < all.size();) {
        const std::size_t k = all.find("LEAKCHECK: ", p);
        if (k == std::string::npos) {
            r.out.append(all, p, std::string::npos);
            break;
        }
        r.out.append(all, p, k - p);
        const std::size_t e = all.find('\n', k);
        p = e == std::string::npos ? all.size() : e + 1;
    }
    return r;
}

void testEnvPathsModelChild() {
    namespace fs = std::filesystem;
    wchar_t self[1024];
    const DWORD n = GetModuleFileNameW(nullptr, self, 1024);
    check(n > 0 && n < 1024, "envpaths: own exe path");
    if (n == 0 || n >= 1024) return;
    const fs::path root = whirl::test::testTmpBase() / L"envpaths_model";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    const fs::path out_file = root / L"child_out.txt";
    // the bug-lappdata folder names (outside code page 950, and inside it) and an ASCII one (bytes must not change)
    for (const wchar_t* name : {L"u蔡é\U0001F600", L"測試", L"ascii dir"}) {
        const std::string label = whirl::narrow(name);
        const fs::path base = root / name;
        fs::create_directories(base, ec);
        const fs::path co = base / L"co.bin";
        const fs::path dvf = base / L"dv.bin";
        {
            std::ofstream o(co, std::ios::binary);
            o.write("12345678", 8);
            std::ofstream d(dvf, std::ios::binary);
            const unsigned char ids[12] = {1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0};
            d.write(reinterpret_cast<const char*>(ids), sizeof ids);
        }
        const fs::path kv = base / L"kv";
        const EnvChild c = runEnvChild(self,
                                       {{L"WHIRL_CODE_OBJECT", co.wstring()}, {L"WHIRL_DRAFT_VOCAB", dvf.wstring()}, {L"WHIRL_KV_SSD_DIR", kv.wstring()}},
                                       out_file);
        check(c.started && c.exit_code == 0, "envpaths: child ran (" + label + ")");
        // A: envGet / EnvSnapshot give the UTF-8 of the UTF-16 value; the folder / file it names is the real one
        const std::string want_a = "kv=set:" + envHex(whirl::narrow(kv.wstring())) + " kvmkdir=1 co=set:" + envHex(whirl::narrow(co.wstring())) +
                                   " coread=8";
        const bool a_ok = c.out.rfind(want_a, 0) == 0 && fs::is_directory(kv, ec);
        check(a_ok, "envpaths A (envGet: KV_SSD_DIR, CODE_OBJECT) " + label + ": " + c.out + " (want prefix " + want_a + ")");
        // C: the draft vocabulary file named by WHIRL_DRAFT_VOCAB is read
        check(c.out.find(" dv=3") != std::string::npos, "envpaths C (DRAFT_VOCAB file) " + label + ": " + c.out);
    }
    // exactly the three case folders and the child output exist under root (no mangled sibling)
    std::size_t entries = 0;
    for (const fs::directory_entry& e : fs::directory_iterator(root, ec)) {
        const std::wstring fn = e.path().filename().wstring();
        check(fn == L"child_out.txt" || fn == L"u蔡é\U0001F600" || fn == L"測試" || fn == L"ascii dir",
              "envpaths: no other entry under the test root: " + whirl::narrow(fn));
        ++entries;
    }
    check(entries == 4, "envpaths: four entries under the test root");
    // unset: envGet nullopt, no file read
    {
        const EnvChild c = runEnvChild(self, {}, out_file);
        check(c.started && c.exit_code == 0 && c.out == "kv=unset: co=unset:", "envpaths: unset: " + c.out);
    }
    fs::remove_all(root, ec);
}
}  // namespace
#endif

// arch025-surv (mutation survivor pl4-wait-abandoned, progress\arch025.MUTATION.md class C): lockGpu takes a GPU mutex
// whose owner ended without releasing it (WAIT_ABANDONED: a WHIRL process killed while it held the GPU) at once. Test-only
// mutex name (a uuid no real GPU has). GPU_WAIT=0: a lockGpu that does not take it reports a 30 s wait and throws
// GpuBusy at once (the wait itself returns immediately on an abandoned mutex), so the case costs no time either way.
void testLockGpuAbandoned() {
    namespace pproc = whirl::platform::proc;
    whirl::gpusel::GpuRecord g;
    g.uuid = "a25surv-test-" + std::to_string(pproc::currentId());
    const std::wstring name = whirl::gpusel::lockMutexName(g);
    check(name.find(L"a25surv-test-") != std::wstring::npos, "lockGpu test: the mutex name is the test uuid's");
    bool owned = false;
    std::thread([&] {
        pproc::Handle h = pproc::createMutex(name.c_str());
        owned = h != nullptr && pproc::wait(h, 0) == pproc::kWaitObject0;
        // the thread ends holding it: abandoned
    }).join();
    check(owned, "lockGpu test: a thread took the mutex and ended holding it");
    using V = whirl::config::EnvSnapshot::Value;
    const whirl::config::EnvSnapshot env = whirl::config::EnvSnapshot::fromValues({{"GPU_WAIT", V("0")}});
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        whirl::qwen35::lockGpu(g, env);
    } catch (const std::exception& e) {
        err = e.what();
    }
    const auto dt = std::chrono::steady_clock::now() - t0;
    check(err.empty(), "lockGpu takes an abandoned GPU mutex (got: " + err + ")");
    check(dt < std::chrono::seconds(10), "lockGpu returns at once on an abandoned GPU mutex");
}

#ifdef WHIRL_SOURCE_DIR
// arch025-surv (mutation survivor c1b-alloc-direct; C0-s4): server_main.cpp sizes the KV pool only through
// startup::allocKvPool (the pool size it returns is what setupSlots / the budget re-check use); a direct
// Model::allocKvPool there would allocate a second pool outside the startup plan. Model::allocKvPool stays public for the
// CLI, the loader and the governor, so the rule is checked on the server's source text.
void testServerPoolViaStartup() {
    const std::string s = readSource(std::filesystem::path(WHIRL_SOURCE_DIR) / "src" / "server" / "server_main.cpp");
    check(!s.empty(), "server_main.cpp readable");
    const std::string call = "allocKvPool(", via = "startup::";
    int good = 0, bad = 0;
    for (std::size_t pos = s.find(call); pos != std::string::npos; pos = s.find(call, pos + call.size())) {
        const bool ok = pos >= via.size() && s.compare(pos - via.size(), via.size(), via) == 0;
        ok ? ++good : ++bad;
    }
    check(bad == 0, "server_main.cpp: every allocKvPool( call is startup::allocKvPool (" + std::to_string(bad) + " other)");
    check(good >= 1, "server_main.cpp: startup::allocKvPool is called");
}

// The source text without comments; string and character literals are kept (a "//" inside "http://..." is not a
// comment) and blanked of braces, so a brace count over the result follows only the code's braces.
std::string codeOnly(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            const std::size_t e = s.find("*/", i + 2);
            i = e == std::string::npos ? s.size() : e + 2;
            o += ' ';
        } else if (c == '"' || c == '\'') {
            o += c;
            for (++i; i < s.size() && s[i] != c && s[i] != '\n'; ++i) {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    o += "  ";
                    ++i;
                    continue;
                }
                o += (s[i] == '{' || s[i] == '}') ? ' ' : s[i];
            }
            if (i < s.size()) o += s[i++];
        } else {
            o += c;
            ++i;
        }
    }
    return o;
}

// arch025-X8bfix (c2fu REVIEW C1): the five places that report "no GPU visible" use gpusel::noGpuTextHere /
// userVisibilityVarHere / the GpuHidden error, so a visibility variable that hides every GPU is named instead of the
// driver text. noGpuText itself is unit-tested (unit_tests testGpuSelect); these rules catch a revert of a call site
// on CPU (same kind of source-text rule as testServerPoolViaStartup). Each rule: in the code without comments and with
// whitespace runs collapsed, the snippet `need` is present and, when `before` is set, comes before `before`.
// Returns the failed rule names (empty = all hold).
// The source without comments, string / character literals kept verbatim (codeOnly blanks escapes and braces in them).
std::string withoutComments(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            const std::size_t e = s.find("*/", i + 2);
            i = e == std::string::npos ? s.size() : e + 2;
            o += ' ';
        } else if (c == '"' || c == '\'') {
            o += s[i++];
            for (; i < s.size() && s[i] != c && s[i] != '\n'; ++i) {
                if (s[i] == '\\' && i + 1 < s.size()) o += s[i++];
                o += s[i];
            }
            if (i < s.size()) o += s[i++];
        } else {
            o += c;
            ++i;
        }
    }
    return o;
}

std::string squashSpaces(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    bool sp = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            sp = true;
            continue;
        }
        if (sp && !o.empty()) o += ' ';
        sp = false;
        o += c;
    }
    return o;
}

struct NoGpuSiteRule {
    const char* name;
    const char* file;    // relative to the source root
    const char* need;    // squashed code snippet that must be present
    const char* before;  // squashed snippet `need` must come before ("" = none)
};

const std::vector<NoGpuSiteRule>& noGpuSiteRules() {
    static const std::vector<NoGpuSiteRule> r = {
        {"device.cpp pickDevice GpuHidden", "src/model/device.cpp",
         "if (!gpusel::userVisibilityVarHere().empty()) throw ModelError(\"GpuHidden\", gpusel::noGpuTextHere());",
         "throw ModelError(\"NoTargetGpu\", \"the AMD graphics driver reports no GPU\");"},
        {"release.cpp explainText GpuHidden", "src/release/release.cpp",
         "} else if (c == \"GpuHidden\") { code = exit_gpu; msg = \"no AMD GPU is visible to WHIRL: \" + (what.size() > "
         "c.size() + 2 ? what.substr(c.size() + 2) : what) + \".\\n\";",
         ""},
        {"cmd_devices.cpp cmdDevices", "src/cli/cmd_devices.cpp",
         "if (!whirl::gpusel::userVisibilityVarHere().empty()) { std::fputs((\"whirl: error: no AMD GPU is visible to "
         "WHIRL: \" + whirl::gpusel::noGpuTextHere() + \".\\n\").c_str(), stderr); return app::exit_gpu; }",
         "std::fputs(\"whirl: error: the AMD graphics driver reports no GPU.\\n\""},
        {"vis_cli.cpp vis-encode", "src/vision/vis_cli.cpp",
         "if (!gpusel::userVisibilityVarHere().empty()) std::printf(\"no GPU: %s\\n\", gpusel::noGpuTextHere().c_str());",
         "else std::printf(\"no GPU: the AMD graphics driver reports none\\n\");"},
        {"server_main.cpp --list-devices", "src/server/server_main.cpp",
         "if (devs.empty()) std::printf(\" (%s)\\n\", gpusel::noGpuTextHere().c_str());", ""},
    };
    return r;
}

std::vector<std::string> noGpuSiteFailures(const std::function<std::string(const char*)>& source_of) {
    std::vector<std::string> bad;
    for (const NoGpuSiteRule& r : noGpuSiteRules()) {
        const std::string s = squashSpaces(withoutComments(source_of(r.file)));
        const std::size_t at = s.find(r.need);
        bool ok = !s.empty() && at != std::string::npos;
        if (ok && r.before[0] != '\0') {
            const std::size_t b = s.find(r.before);
            ok = b != std::string::npos && at < b;
        }
        if (!ok) bad.push_back(r.name);
    }
    return bad;
}

void testNoGpuCallSites() {
    const std::filesystem::path root(WHIRL_SOURCE_DIR);
    std::map<std::string, std::string> src;
    for (const NoGpuSiteRule& r : noGpuSiteRules())
        if (!src.count(r.file)) src[r.file] = readSource(root / r.file);
    auto real = [&](const char* f) { return src.at(f); };
    const std::vector<std::string> bad = noGpuSiteFailures(real);
    std::string names;
    for (const std::string& b : bad) names += " [" + b + "]";
    check(bad.empty(), "no-GPU call sites: all 5 use noGpuTextHere / GpuHidden" + names);
    // negative controls: each revert a mutant would make is caught by its own rule (and only by it)
    struct Mut {
        const char* file;
        const char* from;
        const char* to;
        const char* rule;
    };
    const Mut muts[] = {
        {"src/model/device.cpp", "throw ModelError(\"GpuHidden\"", "throw ModelError(\"NoTargetGpu\"", "device.cpp pickDevice GpuHidden"},
        {"src/model/device.cpp", "if (!gpusel::userVisibilityVarHere().empty()) throw", "if (false) throw", "device.cpp pickDevice GpuHidden"},
        {"src/release/release.cpp", "c == \"GpuHidden\"", "c == \"GpuHiddenX\"", "release.cpp explainText GpuHidden"},
        {"src/cli/cmd_devices.cpp", "whirl::gpusel::noGpuTextHere()", "std::string(\"x\")", "cmd_devices.cpp cmdDevices"},
        {"src/vision/vis_cli.cpp", "gpusel::noGpuTextHere().c_str()", "\"none\"", "vis_cli.cpp vis-encode"},
        {"src/server/server_main.cpp", "gpusel::noGpuTextHere().c_str()", "\"the AMD graphics driver reports no GPU\"", "server_main.cpp --list-devices"},
    };
    for (const Mut& m : muts) {
        std::string mutated = src.at(m.file);
        const std::size_t p = mutated.find(m.from);
        check(p != std::string::npos, std::string("no-GPU call-site mutant applies: ") + m.rule);
        if (p == std::string::npos) continue;
        mutated.replace(p, std::strlen(m.from), m.to);
        auto mut = [&](const char* f) { return std::string(f) == m.file ? mutated : src.at(f); };
        const std::vector<std::string> mb = noGpuSiteFailures(mut);
        check(mb.size() == 1 && mb[0] == m.rule, std::string("no-GPU call-site mutant caught by its rule: ") + m.rule);
    }
}

// arch025-surv2 (mutation survivor pl4-ctrl-restore; REVIEW F1): runServer arms Ctrl+C with two direct calls, as on
// ec958cb (a helper changed MSVC's inlining of runServer, so the product keeps the calls in place and the rule pins them):
// in the body of ServerRun::runServer, without comments, restoreCtrlC() comes before addCtrlHandler(, each exactly once.
// whirl-server-tests console_ctrl_arm runs the same two calls in a child with an inherited "ignore Ctrl+C" attribute.
// Same kind of text rule as llama.cpp's code-style.yml model-naming check (progress\arch025-surv2.PRIOR_ART.md).
void testServerCtrlOrder() {
    const std::string s = codeOnly(readSource(std::filesystem::path(WHIRL_SOURCE_DIR) / "src" / "server" / "server_main.cpp"));
    check(!s.empty(), "server_main.cpp readable");
    const std::size_t head = s.find("int ServerRun::runServer() {");
    check(head != std::string::npos, "server_main.cpp: int ServerRun::runServer() { found");
    if (head == std::string::npos) return;
    std::size_t end = s.find('{', head), depth = 0;
    for (; end < s.size(); ++end) {
        if (s[end] == '{') ++depth;
        if (s[end] == '}' && --depth == 0) break;
    }
    check(end < s.size(), "server_main.cpp: the body of runServer ends");
    const std::string body = s.substr(head, end - head);
    const auto count = [&](const std::string& n) {
        int k = 0;
        for (std::size_t p = body.find(n); p != std::string::npos; p = body.find(n, p + n.size())) ++k;
        return k;
    };
    const std::string restore = "platform::proc::restoreCtrlC();", add = "platform::proc::addCtrlHandler(onConsoleCtrl);";
    check(count(restore) == 1, "runServer calls platform::proc::restoreCtrlC() once (" + std::to_string(count(restore)) + ")");
    check(count(add) == 1, "runServer calls platform::proc::addCtrlHandler(onConsoleCtrl) once (" + std::to_string(count(add)) + ")");
    check(body.find(restore) < body.find(add), "runServer calls restoreCtrlC before addCtrlHandler");
}

// arch025-lpath2 (review C2): the server's exe identity 0 guard of arch025-d7 (no SSD tier when this program's size / date
// cannot be read, since 0 is shared by every such build) is decided by server::ssdDirForExeId (tested in server-args
// ssd_dir_for_exe_id); server_main.cpp is linked into no CPU test, so the wiring is checked on its source text, the same
// kind of rule as testServerCtrlOrder: in the body of ServerRun::startTier, without comments, the tier config takes the
// directory first, then exactly one ssdDirForExeId call with tier::exeIdentity() replaces it and its warning is logged,
// all before the tier starts with that config.
void testServerSsdDirForExeId() {
    const std::string s = codeOnly(readSource(std::filesystem::path(WHIRL_SOURCE_DIR) / "src" / "server" / "server_main.cpp"));
    check(!s.empty(), "server_main.cpp readable");
    const std::size_t head = s.find("void ServerRun::startTier() {");
    check(head != std::string::npos, "server_main.cpp: void ServerRun::startTier() { found");
    if (head == std::string::npos) return;
    std::size_t end = s.find('{', head), depth = 0;
    for (; end < s.size(); ++end) {
        if (s[end] == '{') ++depth;
        if (s[end] == '}' && --depth == 0) break;
    }
    check(end < s.size(), "server_main.cpp: the body of startTier ends");
    const std::string body = s.substr(head, end - head);
    const auto count = [&](const std::string& n) {
        int k = 0;
        for (std::size_t p = body.find(n); p != std::string::npos; p = body.find(n, p + n.size())) ++k;
        return k;
    };
    const std::string take = "tc.ssd_dir = ssd_dir;";
    const std::string guard = "tc.ssd_dir = ssdDirForExeId(tc.ssd_dir, tier::exeIdentity(), narrow(platform::proc::exePath()), &exe_warn);";
    const std::string warn = "if (!exe_warn.empty()) logW(\"  \", exe_warn);";  // logW("{}", exe_warn): codeOnly blanks literal braces
    const std::string start = "tier_pre->start(tc, lay, fp);";
    check(count("ssdDirForExeId(") == 1, "startTier calls ssdDirForExeId once (" + std::to_string(count("ssdDirForExeId(")) + ")");
    check(count(guard) == 1, "startTier: " + guard);
    check(count(warn) == 1, "startTier logs the ssdDirForExeId warning: if (!exe_warn.empty()) logW(\"{}\", exe_warn);");
    check(count(take) == 1 && count(start) == 1, "startTier: tc.ssd_dir = ssd_dir; and tier_pre->start(tc, lay, fp); once each");
    const std::size_t p_take = body.find(take), p_guard = body.find(guard), p_warn = body.find(warn), p_start = body.find(start);
    check(p_take < p_guard && p_guard < p_warn && p_warn < p_start,
          "startTier: the directory is set, then ssdDirForExeId, then its warning, then the tier starts");
}
#endif

// ---- PATH-256 P2 (v0.2.5.1 PLAN V1-22): the tune5 cache and the copy-only import of older tables ----
// Written from progress/pathlen256.DISCOVERY.md v3.1 2b-1 and 2e-1 (a)-(h) (REVIEW-pathlen256-discovery-v3 F-1, C-b)
// before the implementation. tune_cache::resolve runs on real files in a private folder; accept() stands in for
// Model::readTune and records every table it is given (a table is accepted when its text starts with "TABLE" or with
// the tune5 header line), so nothing reaches the GPU.
namespace tc = whirl::qwen35::tune_cache;

std::string tcSlurp(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
void tcPut(const std::filesystem::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }
std::size_t tcLines(const std::filesystem::path& p) {
    const std::string s = tcSlurp(p);
    return static_cast<std::size_t>(std::count(s.begin(), s.end(), '\n'));
}

struct TcCase {
    std::filesystem::path root, lad, models;
    std::string lad8;
    std::vector<std::string> seen;  // texts given to accept()
    tc::Accept acc;
    TcCase() {
        namespace fs = std::filesystem;
        std::error_code ec;
        root = whirl::test::testTmpBase() / L"tune5";
        fs::remove_all(root, ec);
        lad = root / L"lad";
        models = root / L"m";
        fs::create_directories(lad / L"whirl", ec);
        fs::create_directories(lad / L"whirl-r9700", ec);
        fs::create_directories(models, ec);
        lad8 = whirl::narrow(lad.wstring());
        acc = [this](const std::string& text, std::size_t n) {
            seen.push_back(text + "|" + std::to_string(n));
            return text.rfind("TABLE", 0) == 0 || text.rfind("# model ", 0) == 0;
        };
    }
    ~TcCase() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};

void testTuneCacheImport() {
    namespace fs = std::filesystem;
    namespace pp = whirl::platform::paths;
    TcCase t;
    const fs::path model = t.models / L"Swift.gguf";
    tcPut(model, "0123456789");  // 10 bytes
    const std::string mp = whirl::narrow(model.wstring());
    const std::string sfx = "-gfx1151r2";
    const std::string n5 = pp::tune5Name("Swift.gguf", 10, sfx);
    const fs::path t5 = t.lad / L"whirl" / whirl::widen(n5);
    const fs::path t4w = t.lad / L"whirl" / L"tune4-Swift.gguf-10-gfx1151r2.txt";
    const fs::path t4r = t.lad / L"whirl-r9700" / L"tune4-Swift.gguf-10-gfx1151r2.txt";
    const fs::path t3r = t.lad / L"whirl-r9700" / L"tune3-Swift.gguf-10-gfx1151r2.txt";
    const fs::path ledger = t.lad / L"whirl" / L"tune5-imported.txt";
    const tc::Io io = tc::realIo();
    std::error_code ec;
    // (a) only a tune4: read, COPIED to tune5, the tune4 unchanged, one ledger line
    tcPut(t4w, "TABLE tune4 whirl\n");
    const auto t4_time = fs::last_write_time(t4w, ec);
    tc::Plan p = tc::resolve(t.lad8, mp, 10, sfx, 11, t.acc, io);
    check(p.found == tc::Found::full, "tune5 (a): a tune4 table is used");
    check(p.read_path == whirl::narrow(t4w.wstring()), "tune5 (a): read from the tune4 file");
    check(p.write_path == whirl::narrow(t5.wstring()), "tune5 (a): the cache file is the tune5 name");
    check(fs::exists(t5, ec) && tcSlurp(t5) == "TABLE tune4 whirl\n", "tune5 (a): tune4 copied to tune5");
    check(tcSlurp(t4w) == "TABLE tune4 whirl\n" && fs::last_write_time(t4w, ec) == t4_time, "tune5 (a): tune4 left as it was");
    check(tcLines(ledger) == 1 && tcSlurp(ledger).rfind(n5 + "\t", 0) == 0, "tune5 (a): one ledger line keyed by the tune5 name");
    check(tcSlurp(ledger).find("tune4-Swift.gguf-10-gfx1151r2.txt\t18\t") != std::string::npos, "tune5 (a): the ledger names the old file and its size");
    // (c) v0.2.5 on the same machine rewrites its tune4; tune5 exists: tune5 is used, nothing imported again
    tcPut(t4w, "TABLE tune4 whirl rewritten by 0.2.5\n");
    t.seen.clear();
    p = tc::resolve(t.lad8, mp, 10, sfx, 11, t.acc, io);
    check(p.found == tc::Found::full && p.read_path == whirl::narrow(t5.wstring()), "tune5 (c): tune5 is read first");
    check(t.seen.size() == 1 && t.seen[0] == "TABLE tune4 whirl\n|11", "tune5 (c): only tune5 parsed");
    check(tcLines(ledger) == 1 && tcSlurp(t5) == "TABLE tune4 whirl\n", "tune5 (c): no second import, tune5 unchanged");
    // (b) tune5 deleted: the model is in the ledger, no old table is read, everything is tuned again
    fs::remove(t5, ec);
    t.seen.clear();
    p = tc::resolve(t.lad8, mp, 10, sfx, 11, t.acc, io);
    check(p.found == tc::Found::none && t.seen.empty(), "tune5 (b): deleted tune5 -> tune again (no old table read)");
    check(p.write_path == whirl::narrow(t5.wstring()), "tune5 (b): the new table goes to the tune5 name");
    check(tcSlurp(t4w) == "TABLE tune4 whirl rewritten by 0.2.5\n", "tune5 (b): tune4 still untouched");
}

void testTuneCacheEdges() {
    namespace fs = std::filesystem;
    namespace pp = whirl::platform::paths;
    const std::string sfx = "-gfx1151r2";
    std::error_code ec;
    {  // (d) a stale tune5 (accept says no) and a good tune4: the copy refuses to overwrite, tune5 keeps its content
        TcCase t;
        const fs::path model = t.models / L"Swift.gguf";
        tcPut(model, "0123456789");
        const fs::path t5 = t.lad / L"whirl" / whirl::widen(pp::tune5Name("Swift.gguf", 10, sfx));
        tcPut(t5, "STALE\n");
        tcPut(t.lad / L"whirl" / L"tune4-Swift.gguf-10-gfx1151r2.txt", "TABLE good\n");
        const tc::Plan p = tc::resolve(t.lad8, whirl::narrow(model.wstring()), 10, sfx, 11, t.acc, tc::realIo());
        check(p.found == tc::Found::full && p.read_path.find("tune4-") != std::string::npos, "tune5 (d): the tune4 table is used");
        check(tcSlurp(t5) == "STALE\n", "tune5 (d): an existing tune5 is never overwritten by the import");
    }
    {  // (e) only a tune3 (buckets 0 / 1): those buckets, the rest tuned and written as tune5; tune3 untouched, no copy
        TcCase t;
        const fs::path model = t.models / L"Swift.gguf";
        tcPut(model, "0123456789");
        const fs::path t5 = t.lad / L"whirl" / whirl::widen(pp::tune5Name("Swift.gguf", 10, sfx));
        const fs::path t3 = t.lad / L"whirl-r9700" / L"tune3-Swift.gguf-10-gfx1151r2.txt";
        tcPut(t3, "TABLE three\n");
        const tc::Plan p = tc::resolve(t.lad8, whirl::narrow(model.wstring()), 10, sfx, 11, t.acc, tc::realIo());
        check(p.found == tc::Found::old_buckets01 && p.read_path == whirl::narrow(t3.wstring()), "tune5 (e): tune3 gives buckets 0 / 1");
        check(t.seen.size() == 1 && t.seen[0] == "TABLE three\n|2", "tune5 (e): tune3 applied for 2 buckets");
        check(!fs::exists(t5, ec) && p.write_path == whirl::narrow(t5.wstring()), "tune5 (e): no tune5 copied from an old-format table");
        check(tcSlurp(t3) == "TABLE three\n", "tune5 (e): tune3 untouched");
        check(tcLines(t.lad / L"whirl" / L"tune5-imported.txt") == 1, "tune5 (e): the import is in the ledger");
    }
    {  // (h) tune4 AND tune3 of one model: imported once from tune4; after deleting tune5 neither is read (REVIEW v3 F-1)
        TcCase t;
        const fs::path model = t.models / L"Swift.gguf";
        tcPut(model, "0123456789");
        const std::string mp = whirl::narrow(model.wstring());
        const fs::path t5 = t.lad / L"whirl" / whirl::widen(pp::tune5Name("Swift.gguf", 10, sfx));
        tcPut(t.lad / L"whirl-r9700" / L"tune4-Swift.gguf-10-gfx1151r2.txt", "TABLE four\n");
        tcPut(t.lad / L"whirl-r9700" / L"tune3-Swift.gguf-10-gfx1151r2.txt", "TABLE three\n");
        tcPut(t.lad / L"whirl" / L"tune-Swift.gguf-10-gfx1151r2.txt", "TABLE zero\n");
        tc::Plan p = tc::resolve(t.lad8, mp, 10, sfx, 11, t.acc, tc::realIo());
        check(p.found == tc::Found::full && p.read_path.find("whirl-r9700\\tune4-") != std::string::npos, "tune5 (h): first start imports the tune4");
        fs::remove(t5, ec);
        t.seen.clear();
        p = tc::resolve(t.lad8, mp, 10, sfx, 11, t.acc, tc::realIo());
        check(p.found == tc::Found::none && t.seen.empty(), "tune5 (h): after deleting tune5 every bucket is tuned again, tune3 / tune- not read");
    }
    {  // (g) the ledger cannot be written: a warning, this run as usual (the table is used and copied)
        TcCase t;
        const fs::path model = t.models / L"Swift.gguf";
        tcPut(model, "0123456789");
        fs::create_directories(t.lad / L"whirl" / L"tune5-imported.txt", ec);  // a folder: the append fails
        tcPut(t.lad / L"whirl" / L"tune4-Swift.gguf-10-gfx1151r2.txt", "TABLE good\n");
        const tc::Plan p = tc::resolve(t.lad8, whirl::narrow(model.wstring()), 10, sfx, 11, t.acc, tc::realIo());
        check(p.found == tc::Found::full, "tune5 (g): the run goes on");
        check(p.notes.size() == 1 && p.notes[0].find("tune5-imported.txt") != std::string::npos, "tune5 (g): one warning naming the ledger");
        check(fs::exists(t.lad / L"whirl" / whirl::widen(pp::tune5Name("Swift.gguf", 10, sfx)), ec), "tune5 (g): tune5 copied all the same");
    }
    {  // no LOCALAPPDATA: no cache at all, no file call
        int calls = 0;
        tc::Io io;
        io.read = [&](const std::string&) { ++calls; return std::optional<std::string>(); };
        io.disk_name = [&](const std::string&) { ++calls; return std::optional<std::string>(); };
        io.copy_no_replace = [&](const std::string&, const std::string&) { ++calls; return false; };
        io.append = [&](const std::string&, const std::string&) { ++calls; return false; };
        io.stamp = [&](const std::string&) { ++calls; return std::optional<tc::Stamp>(); };
        const tc::Plan p = tc::resolve("", "C:\\m\\x.gguf", 10, sfx, 11, [](const std::string&, std::size_t) { return true; }, io);
        check(p.found == tc::Found::none && p.write_path.empty() && calls == 0, "tune5: no LOCALAPPDATA -> no cache, no file call");
    }
}

// (f) the key is the name on disk: other spellings of the same file (case, 8.3) give the same tune5 file; C-b: when the
// file system cannot tell (FindFirstFileW fails), the typed name is used as in v0.2.5
void testTuneCacheDiskName() {
    namespace fs = std::filesystem;
    namespace pp = whirl::platform::paths;
    const std::string sfx = "";
    std::error_code ec;
    {  // injected name function: C:\m\Swift.gguf and c:\M\SWIFT.GGUF are one file
        std::vector<std::string> asked;
        tc::Io io;
        io.read = [](const std::string&) { return std::optional<std::string>(); };
        io.disk_name = [&](const std::string& p) { asked.push_back(p); return std::optional<std::string>("Swift.gguf"); };
        io.copy_no_replace = [](const std::string&, const std::string&) { return false; };
        io.append = [](const std::string&, const std::string&) { return true; };
        io.stamp = [](const std::string&) { return std::optional<tc::Stamp>(); };
        const auto no = [](const std::string&, std::size_t) { return false; };
        const tc::Plan a = tc::resolve("C:\\L", "C:\\m\\Swift.gguf", 7, sfx, 11, no, io);
        const tc::Plan b = tc::resolve("C:\\L", "c:\\M\\SWIFT.GGUF", 7, sfx, 11, no, io);
        check(a.write_path == "C:\\L\\whirl\\" + pp::tune5Name("Swift.gguf", 7, sfx), "tune5 (f): the key is the name on disk");
        check(a.write_path == b.write_path && b.name == "Swift.gguf", "tune5 (f): another spelling, the same tune5 file");
        check(asked.size() == 2 && asked[1] == "c:\\M\\SWIFT.GGUF", "tune5 (f): the name function gets the path as typed");
        // C-b: the name function fails -> the typed file name
        io.disk_name = [](const std::string&) { return std::optional<std::string>(); };
        const tc::Plan c = tc::resolve("C:\\L", "c:\\M\\SWIFT.GGUF", 7, sfx, 11, no, io);
        check(c.write_path == "C:\\L\\whirl\\" + pp::tune5Name("SWIFT.GGUF", 7, sfx) && c.name == "SWIFT.GGUF",
              "tune5 C-b: no name from the file system -> the typed name (v0.2.5 behaviour)");
    }
    {  // the real name function (FindFirstFileW) on a real file
        TcCase t;
        const fs::path model = t.models / L"Swift-Long-Name.gguf";
        tcPut(model, "0123456789");
        const tc::Io io = tc::realIo();
        const std::wstring up = (t.models / L"SWIFT-LONG-NAME.GGUF").wstring();
        check(io.disk_name(whirl::narrow(up)) == std::optional<std::string>("Swift-Long-Name.gguf"), "tune5 (f): FindFirstFileW gives the stored name");
        check(!io.disk_name(whirl::narrow((t.models / L"no-such.gguf").wstring())), "tune5 (f): a missing file has no name");
        check(!io.disk_name(whirl::narrow((t.models / L"Swift*.gguf").wstring())), "tune5 (f): a pattern is not a file name");
        const fs::path t5 = t.lad / L"whirl" / whirl::widen(pp::tune5Name("Swift-Long-Name.gguf", 10, sfx));
        tcPut(t5, "TABLE five\n");
        const tc::Plan p = tc::resolve(t.lad8, whirl::narrow(up), 10, sfx, 11, t.acc, io);
        check(p.found == tc::Found::full && p.read_path == whirl::narrow(t5.wstring()), "tune5 (f): typed in capitals, the cached table is found");
#ifdef _WIN32
        wchar_t sh[1024];
        const DWORD n = GetShortPathNameW(model.c_str(), sh, 1024);
        if (n > 0 && n < 1024 && fs::path(sh).filename() != model.filename()) {
            const tc::Plan s = tc::resolve(t.lad8, whirl::narrow(std::wstring(sh, n)), 10, sfx, 11, t.acc, io);
            check(s.found == tc::Found::full && s.read_path == whirl::narrow(t5.wstring()), "tune5 (f): the 8.3 name finds the same table");
        } else {
            std::printf("  (tune5 (f) 8.3 case not run: no short name on this volume)\n");
        }
#endif
    }
}

// the tune5 file text: header "# model <name> <size>", then the table; the real parser skips the header even for a
// name that starts with a digit (7b-model.gguf), and the bucket rows still apply
void testTuneCacheFileText() {
    const std::string table = "0 1 2 3 4\n";
    const std::string text = tc::fileText("7b-model.gguf", 12345, table);
    check(text == "# model 7b-model.gguf 12345\n0 1 2 3 4\n", "tune5: header line then the table");
    check(q::applyTuneText(text, 1, {}), "tune5: applyTuneText reads a tune5 file of 7b-model.gguf (header skipped)");
    check(!q::applyTuneText("7b-model.gguf 12345\n" + table, 1, {}), "tune5: without '#' the name would be a broken row (control)");
    // every device's suffix fits the budget of the name
    for (hip::Arch a : {hip::Arch::gfx1201, hip::Arch::gfx1151})
        check(std::string(whirl::device::profile(a).tune_cache_suffix).size() <= whirl::platform::path_budget::kTuneSuffixMax,
              "tune5: tune_cache_suffix within kTuneSuffixMax");
}

// 2c #7: an old table whose path is longer than kPathMax UTF-16 units is skipped (never opened); tune5 itself is read
void testTuneCacheLongOld() {
    std::vector<std::string> opened;
    tc::Io io;
    io.read = [&](const std::string& p) { opened.push_back(p); return std::optional<std::string>(); };
    io.disk_name = [](const std::string&) { return std::optional<std::string>(); };
    io.copy_no_replace = [](const std::string&, const std::string&) { return false; };
    io.append = [](const std::string&, const std::string&) { return true; };
    io.stamp = [](const std::string&) { return std::optional<tc::Stamp>(); };
    const std::string lad = "C:\\" + std::string(whirl::platform::path_budget::kLocalAppDataMax - 3, 'L');  // 187
    const std::string longname(100, 'n');
    tc::resolve(lad, "C:\\m\\" + longname, 7, "", 11, [](const std::string&, std::size_t) { return false; }, io);
    bool t5_read = false, over = false;
    for (const std::string& p : opened) {
        t5_read = t5_read || p.find("\\tune5-") != std::string::npos;
        over = over || whirl::platform::path_budget::utf16Units(p) > whirl::platform::path_budget::kPathMax;
    }
    check(t5_read, "tune5 2c#7: the tune5 path is read");
    check(!over, "tune5 2c#7: no path over 255 is opened (old names skipped)");
    // control: a short base reads tune5, the ledger, then the old names in the v0.2.5 order
    opened.clear();
    tc::resolve("C:\\L", "C:\\m\\x.gguf", 7, "", 11, [](const std::string&, std::size_t) { return false; }, io);
    const std::vector<std::string> want = {"C:\\L\\whirl\\" + whirl::platform::paths::tune5Name("x.gguf", 7, ""),
                                           "C:\\L\\whirl\\tune5-imported.txt",
                                           "C:\\L\\whirl\\tune4-x.gguf-7.txt",
                                           "C:\\L\\whirl-r9700\\tune4-x.gguf-7.txt",
                                           "C:\\L\\whirl\\tune3-x.gguf-7.txt",
                                           "C:\\L\\whirl-r9700\\tune3-x.gguf-7.txt",
                                           "C:\\L\\whirl\\tune-x.gguf-7.txt",
                                           "C:\\L\\whirl-r9700\\tune-x.gguf-7.txt"};
    check(opened == want, "tune5 2c#7 control: tune5, the ledger, then tune4 / tune3 / tune- in the v0.2.5 order");
}

// v0251-tunetest (REVIEW-v0251-int C-1): tune_cache::tune5KeyedName / resolveKeyed (the merge of v0251-path's tune5 cache and
// v0251-a3key's selection key), driven by a fake Io (no disk). Fails when: the selection stops changing the name; two
// selections share a name; the no-selection name differs from resolve() / tune5Name; a table of another suffix (the
// 0.2.5 r2 table) or another selection is read; a name leaves the kTune5NameMax budget; a ledger line of one key blocks
// another. Mutations: scratch/v0251_tunetest/*.patch (HANDOFF lists the failing CHECK of each).
void testTuneCacheSelection() {
    namespace pp = whirl::platform::paths;
    namespace pb = whirl::platform::path_budget;
    const std::string base = "C:\\L", mp = "C:\\m\\Swift.gguf", name = "Swift.gguf";
    const std::string r3 = "-gfx1151r3", r2 = "-gfx1151r2";
    const std::uint64_t size = 10;
    const std::string sels[] = {"-fdq0", "-fdq1-1025", "-fdq2-1025", "-fdq2-2048", "-fdqd-0", "-fdqd-2048"};
    const auto accept = [](const std::string& t, std::size_t) { return t.rfind("TABLE", 0) == 0; };

    // (K1-K4) the name
    const std::string plain = tc::tune5KeyedName(name, size, r3, "");
    check(plain == pp::tune5Name(name, size, r3), "tune sel K1: no selection -> tune5Name unchanged (v0251-path)");
    std::set<std::string> names{plain};
    const std::size_t h0 = plain.size() - 4 - r3.size() - 16;  // where h16 starts
    for (const std::string& s : sels) {
        const std::string n = tc::tune5KeyedName(name, size, r3, s);
        check(n != plain, "tune sel K2: selection '" + s + "' changes the tune5 name");
        check(names.insert(n).second, "tune sel K3: selection '" + s + "' has a name of its own (two selections never share a table)");
        check(n.size() == plain.size() && n.substr(0, h0) == plain.substr(0, h0) && n.substr(h0 + 16) == plain.substr(h0 + 16),
              "tune sel K4: selection '" + s + "' changes only the 16 hex digits (prefix, suffix, .txt stay): " + n);
        std::string key = name;
        key.push_back('\0');
        key += std::to_string(size);
        key.push_back('\0');
        key += s;
        char h16[17];
        std::snprintf(h16, sizeof h16, "%016llx", static_cast<unsigned long long>(pp::fnv1a64(key)));
        check(n.substr(h0, 16) == h16, "tune sel K5: h16 = fnv1a64(name NUL size NUL selection) for '" + s + "'");
    }
    // the key holds the name and the size as well
    check(tc::tune5KeyedName(name, size, r3, "-fdq0") != tc::tune5KeyedName(name, size + 1, r3, "-fdq0"), "tune sel K6: same selection, another size -> another name");
    check(tc::tune5KeyedName(name, size, r3, "-fdq0") != tc::tune5KeyedName("swift.gguf", size, r3, "-fdq0"), "tune sel K6: same selection, another name -> another name");
    // K7: the 61-character budget, whatever the name / size / suffix / selection
    for (const std::string& nm : {std::string("Swift.gguf"), std::string(5000, 'n'), std::string("\xE6\xA8\xA1\xE5\x9E\x8B-\xC3\xBC.gguf")})
        for (const std::uint64_t sz : {std::uint64_t(0), size, ~std::uint64_t(0)})
            for (const std::string& sf : {std::string(), r3})
                for (const std::string& s : {std::string(), sels[2], sels[3]}) {
                    const std::string n = tc::tune5KeyedName(nm, sz, sf, s);
                    check(n.size() <= pb::kTune5NameMax && n.size() == pp::tune5Name(nm, sz, sf).size(),
                          "tune sel K7: the tune5 name stays within kTune5NameMax (" + std::to_string(n.size()) + " chars, selection '" + s + "')");
                }

    // (K8) the reads of one resolve: tune5, the ledger, then the v0.2.5 names with the selection in the stem
    const auto reads_for = [&](const std::string& sf, const std::string& sel) {
        const std::string n5 = tc::tune5KeyedName(name, size, sf, sel);
        const std::string stem = name + "-" + std::to_string(size) + sf + sel + ".txt";
        return std::vector<std::string>{base + "\\whirl\\" + n5,
                                        base + "\\whirl\\tune5-imported.txt",
                                        base + "\\whirl\\tune4-" + stem,
                                        base + "\\whirl-r9700\\tune4-" + stem,
                                        base + "\\whirl\\tune3-" + stem,
                                        base + "\\whirl-r9700\\tune3-" + stem,
                                        base + "\\whirl\\tune-" + stem,
                                        base + "\\whirl-r9700\\tune-" + stem};
    };
    {
        TkFake a, b;
        const tc::Plan pa = tc::resolve(base, mp, size, r3, 11, accept, a.io());
        const tc::Plan pb2 = tc::resolveKeyed(base, mp, size, r3, "", 11, accept, b.io());
        check(a.opened == reads_for(r3, ""), "tune sel K8: no selection reads tune5, ledger, tune4 / 3 / - in the v0.2.5 order, plain stem");
        check(pa.write_path == base + "\\whirl\\" + pp::tune5Name(name, size, r3), "tune sel K8: no selection writes the tune5Name file (= resolve)");
        check(b.opened == a.opened && pb2.write_path == pa.write_path && pb2.found == pa.found && pb2.name == pa.name,
              "tune sel K8: resolveKeyed(.., \"\", ..) = resolve()");
        TkFake c;
        const tc::Plan ps = tc::resolveKeyed(base, mp, size, r3, "-fdq2-1025", 11, accept, c.io());
        check(c.opened == reads_for(r3, "-fdq2-1025"), "tune sel K9: selection -fdq2-1025 reads its own tune5 name and the stems with '-fdq2-1025'");
        check(ps.write_path == c.opened[0] && ps.write_path != pa.write_path, "tune sel K9: the table is written to the selection's own tune5 file");
    }

    // (K10) the matrix: a full set of files (tune5 + tune4 x2 + tune3 x2 + tune- x2) of ONE (suffix, selection) is read by
    // that key only, never by another suffix (the 0.2.5 r2 table; the plain gfx1201 name) or another selection
    const std::string sfxs[] = {"", r2, r3};
    const std::string sel_all[] = {"", "-fdq0", "-fdq2-1025", "-fdq2-2048"};
    for (const std::string& fs_ : sfxs)
        for (const std::string& fe : sel_all)
            for (const std::string& qs : sfxs)
                for (const std::string& qe : sel_all) {
                    TkFake f;
                    for (const std::string& p : reads_for(fs_, fe)) f.files[p] = "TABLE " + fs_ + fe + "\n";
                    f.files.erase(base + "\\whirl\\tune5-imported.txt");
                    const tc::Plan p = tc::resolveKeyed(base, mp, size, qs, qe, 11, accept, f.io());
                    const bool same = fs_ == qs && fe == qe;
                    const std::string what = "files of suffix '" + fs_ + "' selection '" + fe + "', load suffix '" + qs + "' selection '" + qe + "'";
                    if (same) {
                        check(p.found == tc::Found::full && p.read_path == p.write_path, "tune sel K10: the key's own tune5 table is read: " + what);
                    } else {
                        check(p.found == tc::Found::none && f.copied.empty() && f.appended.empty(),
                              "tune sel K10: another suffix / selection's tables are not read, copied or recorded: " + what);
                    }
                }

    // (K11) import of a selection's tune4: copied to the selection's tune5 name, ledger line keyed by it
    {
        TkFake f;
        const std::string sel = "-fdq2-1025";
        const auto rd = reads_for(r3, sel);
        f.files[rd[2]] = "TABLE four\n";
        const tc::Plan p = tc::resolveKeyed(base, mp, size, r3, sel, 11, accept, f.io());
        check(p.found == tc::Found::full && p.read_path == rd[2], "tune sel K11: the selection's tune4 is used");
        check(f.copied == std::vector<std::string>{rd[0]} && f.files[rd[0]] == "TABLE four\n", "tune sel K11: copied to the selection's tune5 name");
        const std::string led = f.files[rd[1]];
        const std::string n5 = rd[0].substr(rd[0].rfind('\\') + 1);
        check(led.rfind(n5 + "\t", 0) == 0, "tune sel K11: the ledger line starts with the selection's tune5 name");
        // K12 (F-1 per key): a ledger line of the shared name does not block this selection's import; its own line does
        TkFake g;
        g.files[rd[2]] = "TABLE four\n";
        g.files[rd[1]] = tc::tune5KeyedName(name, size, r3, "") + "\tSwift.gguf\t1\t2\n";
        const tc::Plan p2 = tc::resolveKeyed(base, mp, size, r3, sel, 11, accept, g.io());
        check(p2.found == tc::Found::full, "tune sel K12: the shared name's ledger line does not block the selection's import");
        g.files.erase(rd[0]);  // tune5 deleted, the selection's own ledger line is there now
        const tc::Plan p3 = tc::resolveKeyed(base, mp, size, r3, sel, 11, accept, g.io());
        check(p3.found == tc::Found::none, "tune sel K12: after the selection's own import, deleting its tune5 tunes again (no old table read)");
        // K13: tune3 of the selection -> buckets 0 / 1, nothing copied
        TkFake h;
        h.files[rd[4]] = "TABLE three\n";
        const tc::Plan p4 = tc::resolveKeyed(base, mp, size, r3, sel, 11, accept, h.io());
        check(p4.found == tc::Found::old_buckets01 && p4.read_path == rd[4] && h.copied.empty(), "tune sel K13: the selection's tune3 gives buckets 0 / 1");
    }
}

// ---- v0252-dspine-p1 (PLAN V1-151 U2 / U3): the DSpine drafter's config, tensor validation, weight binding and the
// refusal of a DSpine GGUF on today's --draft dflash path (no forward yet). Tiny drafter: E 256 (Config::fromGguf of
// the target needs >= 256), 4 / 2 heads of 16, F 96, 5 layers, code 32, rank 16, vocabulary 100, target layers 2 4 6.
struct DSpineEdit {
    std::string name;
    std::vector<std::uint64_t> ne;  // empty: keep the shape
    std::uint32_t type = 0;
    bool drop = false;
};
struct DSpineSpec {
    std::string arch = "dspine";
    std::uint32_t embd = 256;
    std::vector<DSpineEdit> edits;
    std::map<std::string, std::uint32_t> keys;  // u32 metadata overrides (name without "dspine.")
    std::set<std::string> drop_keys;            // metadata left out (name without "dspine.", or a full tokenizer key)
    std::vector<std::string> extra;             // extra f32 [16] tensors
};
std::uint64_t dsBytes(std::uint32_t ty, std::uint64_t n) {
    return ty == 0 ? 4 * n : ty == 1 ? 2 * n : ty == 8 ? n / 32 * 34 : ty == 39 ? n / 32 * 17 : 0;
}
std::vector<std::uint8_t> dspineImage(const DSpineSpec& s) {
    GgufImage g;
    const std::string a = s.arch;
    g.kvString("general.architecture", a);
    auto u = [&](const std::string& k, std::uint32_t v) {
        if (s.drop_keys.count(k)) return;
        const auto it = s.keys.find(k);
        g.kvU32(a + "." + k, it != s.keys.end() ? it->second : v);
    };
    auto fl = [&](const std::string& k, float v) {
        if (!s.drop_keys.count(k)) g.kvF32(a + "." + k, v);
    };
    u("block_count", 5);
    u("embedding_length", s.embd);
    u("feed_forward_length", 96);
    u("attention.head_count", 4);
    u("attention.head_count_kv", 2);
    u("attention.key_length", 16);
    u("attention.sliding_window", 8192);
    u("block_size", 16);
    fl("rope.freq_base", 1e7f);
    fl("attention.layer_norm_rms_epsilon", 1e-6f);
    u("spine.code_size", 32);
    u("spine.rank", 16);
    fl("spine.eps", 1e-6f);
    u("spine.head_topk", 16);
    u("spine.block_causal", 1);
    for (const char* k : q::DSpineConfig::kVersionKeys) u(k, 1);
    if (!s.drop_keys.count("target_layers")) g.kvI32Array(a + ".target_layers", {2, 4, 6});
    if (!s.drop_keys.count("tokenizer.ggml.mask_token_id")) g.kvU32("tokenizer.ggml.mask_token_id", 95);
    const std::uint64_t E = s.embd, HD = 16, QW = 64, KW = 32, F = 96, C = 32, R = 16, V = 100;
    auto add = [&](const std::string& name, std::vector<std::uint64_t> ne) {
        std::uint32_t ty = 0;
        for (const DSpineEdit& e : s.edits)
            if (e.name == name) {
                if (e.drop) return;
                if (!e.ne.empty()) ne = e.ne;
                ty = e.type;
            }
        std::uint64_t n = 1;
        for (std::uint64_t x : ne) n *= x;
        g.tensorPacked(name, ne, ty, dsBytes(ty, n));
    };
    add("fc.weight", {3 * E, E});
    add("enc.output_norm.weight", {E});
    add("output_norm.weight", {E});
    for (int il = 0; il < 5; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        add(b + "attn_norm.weight", {E});
        add(b + "ffn_norm.weight", {E});
        add(b + "attn_q_norm.weight", {HD});
        add(b + "attn_k_norm.weight", {HD});
        add(b + "attn_q.weight", {E, QW});
        add(b + "attn_k.weight", {E, KW});
        add(b + "attn_v.weight", {E, KW});
        add(b + "attn_output.weight", {QW, E});
        add(b + "ffn_gate.weight", {E, F});
        add(b + "ffn_up.weight", {E, F});
        add(b + "ffn_down.weight", {F, E});
        add(b + "spine_read.weight", {E, C});
        add(b + "spine_write.weight", {R, E});
    }
    add("spine.gate_q.weight", {C, R});
    add("spine.gate_q.bias", {R});
    add("spine.gate_p.weight", {C, R});
    add("spine.prev.weight", {C, R});
    add("spine.codebook.weight", {C, V});
    for (const std::string& x : s.extra) add(x, {16});
    return g.build();
}

// "" when the drafter validates against the dense tiny target, else "<code>: <what>"
std::string dspineWhy(const DSpineSpec& s) {
    const auto tgt = targetImage("qwen35", 256, 100, 8).build();
    const q::Config t = q::Config::fromGguf(gguf::File::parse(tgt));
    const auto img = dspineImage(s);
    try {
        const gguf::File f = gguf::File::parse(img);
        q::DSpineConfig::fromGguf(f).validate(t, f);
    } catch (const q::ModelError& ex) {
        return ex.code() + ": " + ex.what();
    } catch (const std::exception& ex) {
        return std::string("other: ") + ex.what();
    }
    return {};
}

void testDSpineConfig() {
    const auto img = dspineImage({});
    const gguf::File f = gguf::File::parse(img);
    const q::DSpineConfig c = q::DSpineConfig::fromGguf(f);
    check(c.n_layer == 5 && c.n_embd == 256 && c.n_head == 4 && c.n_head_kv == 2 && c.head_dim == 16 && c.n_ff == 96 && c.block == 16 &&
              c.window == 8192 && c.code_size == 32 && c.rank == 16 && c.head_topk == 16 && c.block_causal == 1 && c.mask_id == 95 &&
              c.target_layers == std::vector<std::uint32_t>{2, 4, 6} && std::fabs(c.rope_base - 1e7f) < 1.0f &&
              std::fabs(c.spine_eps - 1e-6f) < 1e-9f && c.versions[0] == 1 && c.versions[3] == 1,
          "DSpine config: metadata");
    check(dspineWhy({}).empty(), "DSpine config: the well-formed drafter fits the target (" + dspineWhy({}) + ")");
    auto code = [](const std::function<void()>& fn) {
        try {
            fn();
        } catch (const q::ModelError& e) {
            return e.code();
        }
        return std::string();
    };
    DSpineSpec wrong;
    wrong.arch = "dflash";
    const auto wimg = dspineImage(wrong);
    check(code([&] { (void)q::DSpineConfig::fromGguf(gguf::File::parse(wimg)); }) == "UnsupportedArch", "DSpine config: arch whitelist (dflash refused)");
    for (const char* k : {"spine.code_size", "spine.rank", "spine.head_topk", "spine.block_causal", "target_layers", "block_size",
                          "attention.sliding_window", "last_write_refine_version", "tokenizer.ggml.mask_token_id"}) {
        DSpineSpec s;
        s.drop_keys.insert(k);
        const auto im = dspineImage(s);
        check(code([&] { (void)q::DSpineConfig::fromGguf(gguf::File::parse(im)); }) == "MissingKey", std::string("DSpine config: missing key ") + k);
    }
    // the four version scalars must be 1: each refusal names its key
    for (const char* k : q::DSpineConfig::kVersionKeys) {
        DSpineSpec s;
        s.keys[k] = 2;
        const std::string w = dspineWhy(s);
        check(w.rfind("DraftModelMismatch", 0) == 0 && w.find(k) != std::string::npos, std::string("DSpine config: version ") + k + " = 2 refused (" + w + ")");
    }
    auto refusedKey = [&](const char* key, std::uint32_t v, const char* needle, const char* what) {
        DSpineSpec s;
        s.keys[key] = v;
        const std::string w = dspineWhy(s);
        check(w.rfind("DraftModelMismatch", 0) == 0 && w.find(needle) != std::string::npos, std::string("DSpine config: ") + what + " (" + w + ")");
    };
    refusedKey("spine.block_causal", 0, "block_causal", "non-block-causal refused");
    refusedKey("spine.head_topk", 12, "head_topk", "head_topk not a power of two refused");
    refusedKey("spine.head_topk", 128, "head_topk", "head_topk > 64 refused");
    refusedKey("embedding_length", 512, "hidden size", "hidden size != target refused");
    refusedKey("block_size", 17, "block size", "block 17 refused");
    refusedKey("attention.sliding_window", 70000, "keys", "window past the attention limit refused");
    refusedKey("attention.key_length", 15, "head_dim", "odd head_dim refused");
    refusedKey("spine.rank", 0, "rank", "rank 0 refused");
    DSpineSpec far;
    far.keys["block_count"] = q::kDFlashMaxLayers + 1;
    check(dspineWhy(far).find("block_count") != std::string::npos, "DSpine config: block_count past the limit refused");
    // target layer beyond the target / mask beyond the vocabulary
    {
        const auto tgt = targetImage("qwen35", 256, 100, 4).build();
        const q::Config t4 = q::Config::fromGguf(gguf::File::parse(tgt));
        std::string w;
        try {
            c.validate(t4, f);
        } catch (const q::ModelError& e) {
            w = e.what();
        }
        check(w.find("target layer id 6") != std::string::npos, "DSpine config: target layer beyond the target refused (" + w + ")");
        q::DSpineConfig c2 = c;
        c2.mask_id = 100;
        const q::Config t8 = q::Config::fromGguf(gguf::File::parse(targetImage("qwen35", 256, 100, 8).build()));
        check(code([&] { c2.validate(t8, f); }) == "DraftModelMismatch", "DSpine config: mask token >= vocabulary refused");
    }
}

void testDSpineTensors() {
    auto rejected = [](std::vector<DSpineEdit> e, const char* needle, const char* what) {
        DSpineSpec s;
        s.edits = std::move(e);
        const std::string w = dspineWhy(s);
        check(w.rfind("DraftModelMismatch", 0) == 0 && w.find(needle) != std::string::npos, std::string("DSpine tensors: ") + what + " refused (" + w + ")");
    };
    const std::uint64_t E = 256;
    rejected({{"spine.prev.weight", {}, 0, true}}, "missing tensor spine.prev.weight", "a missing bridge tensor");
    rejected({{"spine.codebook.weight", {}, 0, true}}, "spine.codebook.weight", "a missing codebook");
    rejected({{"blk.4.spine_write.weight", {}, 0, true}}, "blk.4.spine_write.weight", "a missing last-layer write");
    rejected({{"blk.2.spine_read.weight", {E, 64}}}, "blk.2.spine_read.weight", "spine_read with rows != code_size");
    rejected({{"blk.0.spine_write.weight", {32, E}}}, "blk.0.spine_write.weight", "spine_write with columns != rank");
    rejected({{"spine.gate_p.weight", {32, 8}}}, "spine.gate_p.weight", "gate_p with rows != rank");
    rejected({{"spine.gate_q.bias", {8}}}, "spine.gate_q.bias", "a short gate bias");
    rejected({{"spine.gate_q.bias", {}, 1}}, "spine.gate_q.bias", "an f16 gate bias");
    rejected({{"spine.codebook.weight", {32, 200}}}, "spine.codebook.weight", "a codebook of another vocabulary");
    rejected({{"spine.codebook.weight", {}, 39}}, "spine.codebook.weight", "an MXFP4 codebook");
    rejected({{"spine.prev.weight", {}, 1}}, "one type", "gate matrices of different types");
    rejected({{"blk.1.attn_k.weight", {E, 48}}}, "blk.1.attn_k.weight", "attn_k with more rows");
    rejected({{"blk.3.ffn_down.weight", {128, E}}}, "blk.3.ffn_down.weight", "ffn_down with more columns");
    rejected({{"blk.0.attn_norm.weight", {}, 1}}, "blk.0.attn_norm.weight", "an f16 norm");
    rejected({{"fc.weight", {}, 39}}, "MXFP4", "an MXFP4 fc");
    rejected({{"fc.weight", {2 * E, E}}}, "fc.weight", "fc for 2 of 3 target layers");
    {
        DSpineSpec s;
        s.extra = {"selector_hidden.weight"};
        const std::string w = dspineWhy(s);
        check(w.find("DFlash2 tensor selector_hidden.weight") != std::string::npos, "DSpine tensors: a DFlash2 selector tensor refused (" + w + ")");
        s.extra = {"blk.0.attn_conv_base"};
        const std::string w2 = dspineWhy(s);
        check(w2.find("DFlash2 tensor blk.0.attn_conv_base") != std::string::npos, "DSpine tensors: a DFlash2 convolution tensor refused (" + w2 + ")");
        s.extra = {"spine.out.weight"};
        const std::string w3 = dspineWhy(s);
        check(w3.find("unexpected tensor spine.out.weight") != std::string::npos, "DSpine tensors: an unknown tensor refused (" + w3 + ")");
    }
    // accepted variants: f16 bridge / codebook, Q8_0 codebook and backbone, f16 fc
    {
        DSpineSpec s;
        s.edits = {{"spine.gate_q.weight", {}, 1}, {"spine.gate_p.weight", {}, 1}, {"spine.prev.weight", {}, 1}, {"spine.codebook.weight", {}, 1},
                   {"blk.0.spine_read.weight", {}, 1}, {"blk.4.spine_write.weight", {}, 1}, {"fc.weight", {}, 8}, {"blk.2.ffn_up.weight", {}, 8}};
        check(dspineWhy(s).empty(), "DSpine tensors: f16 bridge + codebook, Q8_0 fc / backbone accepted (" + dspineWhy(s) + ")");
        s.edits = {{"spine.codebook.weight", {}, 8}};
        check(dspineWhy(s).empty(), "DSpine tensors: Q8_0 codebook accepted (" + dspineWhy(s) + ")");
    }
}

// the --draft dflash path: a DSpine GGUF is recognised by arch; v0252-dspine-p3 (U13 loader cases): a fitting one is accepted,
// a malformed one is refused with its defect (-> warning + MTP), --draft dspine refuses a DFlash2 file
void testDSpineRefusal() {
    const auto dense = targetImage("qwen35", 256, 100, 8).build();
    const gguf::File tf = gguf::File::parse(dense);
    const auto img = dspineImage({});
    const gguf::File df = gguf::File::parse(img);
    check(q::drafterArch(df) == "dspine", "DSpine refusal: drafterArch");
    const std::string why = q::dflashIncompatible(tf, df);
    check(why.empty(), "DSpine accept: a valid DSpine drafter fits the --draft dflash path (" + why + ")");
    const auto ch = whirl::dflash::choose(whirl::dflash::Source::dflash, std::string("dspine.gguf"), why, true);
    check(ch.source == whirl::dflash::Source::dflash && ch.warning.empty(), "DSpine accept: the drafter is used, no warning (" + ch.warning + ")");
    // --draft dspine: the DSpine file passes the arch rule, a DFlash2 file does not (warning + MTP)
    check(whirl::dflash::archMismatch("dspine", q::drafterArch(df)).empty(), "DSpine accept: --draft dspine takes the DSpine file");
    {
        const auto dimg = dflashImage(256, 100).build();
        const gguf::File dff = gguf::File::parse(dimg);
        const std::string wd = whirl::dflash::archMismatch("dspine", q::drafterArch(dff));
        const auto cd = whirl::dflash::choose(whirl::dflash::Source::dflash, std::string("dflash2.gguf"), wd, true);
        check(!wd.empty() && cd.source == whirl::dflash::Source::mtp && cd.warning.find("--draft dspine") != std::string::npos,
              "DSpine refusal: --draft dspine with a DFlash2 file falls back to MTP with the reason (" + cd.warning + ")");
    }
    // a malformed DSpine file: the specific defect is the reason (not the generic 'forward missing')
    DSpineSpec bad;
    bad.edits = {{"spine.gate_p.weight", {}, 0, true}};
    const auto bimg = dspineImage(bad);
    const std::string wb = q::dflashIncompatible(tf, gguf::File::parse(bimg));
    check(wb.find("spine.gate_p.weight") != std::string::npos,
          "DSpine refusal: a malformed DSpine drafter names its defect (" + wb + ")");
    DSpineSpec v2;
    v2.keys["terminal_disabled_version"] = 2;
    const auto vimg = dspineImage(v2);
    const std::string wv = q::dflashIncompatible(tf, gguf::File::parse(vimg));
    check(wv.find("terminal_disabled_version") != std::string::npos, "DSpine refusal: a version != 1 named (" + wv + ")");
    // the DFlash2 path is unchanged: a DFlash2 drafter still fits, a non-drafter arch is still UnsupportedArch
    const auto dfl = dflashImage(256, 100).build();
    check(q::dflashIncompatible(tf, gguf::File::parse(dfl)).empty(), "DSpine refusal: a DFlash2 drafter still fits");
    const auto other = dflashImage(256, 100, true, "qwen35").build();
    check(q::dflashIncompatible(tf, gguf::File::parse(other)).find("UnsupportedArch") != std::string::npos, "DSpine refusal: other arch unchanged");
}

// WeightLoader::dspine on the CPU (host memory behind the device pointers, as testWeightBinding): every field bound
// to its tensor by content, the gate pack = gate_q | gate_p | prev bytes in one allocation, the codebook by rows
struct DSpineRun {
    whirl::device::NullBackend nb;
    std::vector<whirl::device::DevBuf> bufs;
    std::vector<std::uint64_t> sizes;
    q::Weights w;
    q::LoadStats stats;
    std::unique_ptr<q::DSpineW> d;
    std::string err;
};
std::unique_ptr<DSpineRun> runDSpineLoader(const gguf::File& f, const q::Config& cfg, const q::DSpineConfig& dc, bool f16_gemv = true) {
    static int fake = 0;
    auto r = std::make_unique<DSpineRun>();
    q::Kernels k{};
    k.gemv1[static_cast<std::size_t>(gguf::GgmlType::f32)] = &fake;
    k.gemv1[static_cast<std::size_t>(gguf::GgmlType::q8_0)] = &fake;
    if (f16_gemv) k.gemv1[static_cast<std::size_t>(gguf::GgmlType::f16)] = &fake;
    std::vector<std::uint8_t> staging(64u << 10);
    DSpineRun& R = *r;
    q::WeightLoader::Device dev{[&R](std::uint64_t n) {
                                    R.bufs.push_back(whirl::device::DevBuf::alloc(R.nb, n));
                                    R.sizes.push_back(n);
                                    return R.bufs.back().get();
                                },
                                [](q::DevPtr d, const void* s, std::size_t n) { std::memcpy(reinterpret_cast<void*>(d), s, n); }, &R.nb};
    try {
        q::WeightLoader ld(f, cfg, k, r->w, r->stats, dev, staging.data(), staging.size());
        r->d = ld.dspine(dc);
    } catch (const q::ModelError& e) {
        r->err = e.what();
    }
    return r;
}

void testDSpineWeightLoader() {
    std::vector<std::uint8_t> img = dspineImage({});
    {
        const gguf::File f0 = gguf::File::parse(img);
        for (const gguf::TensorInfo& t : f0.tensors()) {
            const std::uint64_t at = f0.absOffset(t);
            for (std::uint64_t i = 0; i < t.nbytes(); ++i) img[static_cast<std::size_t>(at + i)] = wpat(t.name, i);
        }
    }
    const std::filesystem::path p = std::filesystem::temp_directory_path() / "whirl_dspine_p1_weights.gguf";
    {
        std::ofstream o(p, std::ios::binary);
        o.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    }
    {
        const gguf::File f = gguf::File::open(p.string());
        const q::Config cfg = q::Config::fromGguf(gguf::File::parse(targetImage("qwen35", 256, 100, 8).build()));
        const q::DSpineConfig dc = q::DSpineConfig::fromGguf(f);
        const auto rp = runDSpineLoader(f, cfg, dc);
        const DSpineRun& r = *rp;
        check(r.err.empty() && r.d, "DSpine weights: binds (" + r.err + ")");
        if (r.d) {
            const auto bytesOf = [&](const std::string& name) {
                const gguf::TensorInfo* t = f.tensor(name);
                const std::uint64_t at = f.absOffset(*t);
                return std::vector<std::uint8_t>(img.begin() + static_cast<std::ptrdiff_t>(at), img.begin() + static_cast<std::ptrdiff_t>(at + t->nbytes()));
            };
            const auto at = [](q::DevPtr ptr, std::uint64_t n) {
                const auto* b = reinterpret_cast<const std::uint8_t*>(ptr);
                return std::vector<std::uint8_t>(b, b + n);
            };
            const auto same = [&](q::DevPtr ptr, const std::string& name) {
                const std::vector<std::uint8_t> want = bytesOf(name);
                return ptr != 0 && at(ptr, want.size()) == want;
            };
            const q::DSpineW& d = *r.d;
            check(d.layers.size() == 5, "DSpine weights: five layers");
            check(same(d.fc.ptr, "fc.weight") && d.fc.ncols == 768 && d.fc.nrows == 256, "DSpine weights: fc");
            check(same(d.enc_norm, "enc.output_norm.weight") && same(d.out_norm, "output_norm.weight"), "DSpine weights: enc / output norms");
            bool layers_ok = true;
            for (std::uint32_t l = 0; l < d.layers.size(); ++l) {
                const q::DSpineLayerW& L = d.layers[l];
                const auto bn = [l](const char* s) { return q::WeightLoader::bn(l, s); };
                layers_ok = layers_ok && same(L.attn_norm, bn("attn_norm.weight")) && same(L.ffn_norm, bn("ffn_norm.weight")) &&
                            same(L.q_norm, bn("attn_q_norm.weight")) && same(L.k_norm, bn("attn_k_norm.weight")) && same(L.q.ptr, bn("attn_q.weight")) &&
                            same(L.k.ptr, bn("attn_k.weight")) && same(L.v.ptr, bn("attn_v.weight")) && same(L.o.ptr, bn("attn_output.weight")) &&
                            same(L.gate.ptr, bn("ffn_gate.weight")) && same(L.up.ptr, bn("ffn_up.weight")) && same(L.down.ptr, bn("ffn_down.weight")) &&
                            same(L.read.ptr, bn("spine_read.weight")) && same(L.write.ptr, bn("spine_write.weight")) && L.read.ncols == 256 &&
                            L.read.nrows == 32 && L.write.ncols == 16 && L.write.nrows == 256;
            }
            check(layers_ok, "DSpine weights: every layer field bound to its tensor (incl. spine read / write shapes)");
            std::vector<std::uint8_t> pack = bytesOf("spine.gate_q.weight");
            for (const char* n : {"spine.gate_p.weight", "spine.prev.weight"}) {
                const std::vector<std::uint8_t> b = bytesOf(n);
                pack.insert(pack.end(), b.begin(), b.end());
            }
            check(at(d.gate_pack.ptr, pack.size()) == pack && d.gate_pack.nrows == 48 && d.gate_pack.ncols == 32 &&
                      d.gate_pack.row_bytes == 32 * 4 && d.gate_pack.ty == gguf::GgmlType::f32,
                  "DSpine weights: gate pack = gate_q | gate_p | prev rows, [3 rank x code_size], one allocation");
            check(same(d.gate_bias, "spine.gate_q.bias"), "DSpine weights: gate bias");
            check(same(d.codebook.ptr, "spine.codebook.weight") && d.codebook.nrows == 100 && d.codebook.ncols == 32, "DSpine weights: codebook rows");
            std::uint64_t file_bytes = 0;
            for (const gguf::TensorInfo& t : f.tensors()) file_bytes += t.nbytes();
            check(r.stats.bytes == file_bytes && r.stats.tensors == f.tensors().size(), "DSpine weights: every tensor uploaded once (bytes / count)");
        }
        // no GEMV kernel for the gate type: a clear refusal, not a bad pack
        const auto r2 = runDSpineLoader(f, cfg, dc, false);
        check(r2->err.empty(), "DSpine weights: f32 gates need only the f32 GEMV (" + r2->err + ")");
    }
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

// Model::loadDrafter dispatch (U3; v0252-dspine-p3 U10): a DSpine GGUF goes to loadDSpine (validated in full there, then
// bound) before the DFlash2 path. Model::loadDrafter needs a loaded target, so the order is pinned in the source.
void testDSpineLoadDrafterDispatch() {
    const std::filesystem::path src = std::filesystem::path(WHIRL_SOURCE_DIR) / "src" / "model" / "loader.cpp";
    std::ifstream in(src);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::size_t at = text.find("u64 Model::loadDrafter(");
    const std::size_t dsp = text.find("if (drafterArch(f) == \"dspine\") {", at);
    const std::size_t bind = text.find("return loadDSpine(f, stats);", at);
    const std::size_t dfl = text.find("DFlashConfig dc = DFlashConfig::fromGguf(f);", at);
    check(at != std::string::npos && dsp < bind && bind < dfl && dfl != std::string::npos,
          "DSpine loadDrafter: arch dispatch -> loadDSpine, before the DFlash2 path (" + src.string() + ")");
    // loadDSpine validates the whole file before binding anything
    const std::size_t ld = text.find("u64 Model::loadDSpine(");
    const std::size_t val = text.find("dc.validate(cfg, f);", ld);
    const std::size_t wl = text.find("ld.dspine(dc)", ld);
    check(ld != std::string::npos && val < wl && wl != std::string::npos, "DSpine loadDSpine: validate before the weight binding");
}

// v0252-dspine-p3 (U10): every Model::dflash* entry point hands a DSpine drafter to its dspine* counterpart as its first
// statement (src/model/dflash.cpp), so the engine / CLI loops written for DFlash2 drive DSpine without a branch of their own;
// the DFlash2 body after it is unchanged. The forward needs a GPU, so the dispatch is pinned in the source.
void testDSpineDflashDispatch() {
    const std::filesystem::path src = std::filesystem::path(WHIRL_SOURCE_DIR) / "src" / "model" / "dflash.cpp";
    std::ifstream in(src);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::pair<const char*, const char*> entry[] = {
        {"std::string Model::dflashMissingKernel() const {", "    if (dspine) return dspineMissingKernel();"},
        {"void Model::dflashSetup(u32 slots, u32 ingest_rows, bool debug) {", "    if (dspine) return dspineSetup(slots, ingest_rows, debug);"},
        {"u64 Model::dflashSlotBytes() const {", "    if (dspine) return dspineSlotBytes();"},
        {"void Model::dflashIngest(u32 slot, DevPtr feats, u32 stride, u32 row0, u32 n, u32 pos0) {",
         "    if (dspine) return dspineIngest(slot, feats, stride, row0, n, pos0);"},
        {"void Model::dflashTrim(u32 slot, u32 keep) {", "    if (dspine) return dspineTrim(slot, keep);"},
        {"std::vector<u32> Model::dflashDraft(u32 slot, u32 anchor, u32 pos, float p_min, u32 n_min, u32 width) {",
         "    if (dspine) return dspineDraft(slot, anchor, pos, width, p_min, n_min);"},
    };
    for (const auto& [sig, first] : entry) {
        const std::size_t at = text.find(sig);
        const bool ok = at != std::string::npos && text.compare(at + std::strlen(sig) + 1, std::strlen(first), first) == 0;
        check(ok, std::string("DSpine dispatch: the first statement of ") + sig + " is '" + first + "' (" + src.string() + ")");
    }
}

// CPU-only check of a real converted drafter (model_tests --dspine-check DRAFTER.gguf TARGET.gguf): header validation
// against the target, the --draft dflash acceptance (v0252-dspine-p3), and the full WeightLoader::dspine binding into host memory.
int dspineCheckMain(const char* draft_path, const char* target_path) {
    try {
        const gguf::File tf = gguf::File::open(target_path);
        const gguf::File df = gguf::File::open(draft_path);
        const q::Config t = q::Config::fromGguf(tf);
        const q::DSpineConfig dc = q::DSpineConfig::fromGguf(df);
        dc.validate(t, df);
        std::printf("dspine-check: config ok: layers %u embd %u heads %u/%u hd %u ff %u block %u window %u code %u rank %u topk %u causal %u "
                    "mask %u target layers",
                    dc.n_layer, dc.n_embd, dc.n_head, dc.n_head_kv, dc.head_dim, dc.n_ff, dc.block, dc.window, dc.code_size, dc.rank, dc.head_topk,
                    dc.block_causal, dc.mask_id);
        for (std::uint32_t l : dc.target_layers) std::printf(" %u", l);
        std::printf("; tensors %zu\n", df.tensors().size());
        const std::string why = q::dflashIncompatible(tf, df);
        std::printf("dspine-check: --draft dflash reason: %s\n", why.empty() ? "(fits)" : why.c_str());
        if (!why.empty()) return 1;
        const auto r = runDSpineLoader(df, t, dc);
        if (!r->err.empty()) {
            std::printf("dspine-check: WeightLoader::dspine FAILED: %s\n", r->err.c_str());
            return 1;
        }
        std::printf("dspine-check: WeightLoader::dspine bound %u tensors, %llu bytes into host memory; gate pack %u x %u (%s), codebook %u x %u (%s)\n",
                    r->stats.tensors, static_cast<unsigned long long>(r->stats.bytes), r->d->gate_pack.nrows, r->d->gate_pack.ncols,
                    gguf::typeName(r->d->gate_pack.ty).c_str(), r->d->codebook.nrows, r->d->codebook.ncols, gguf::typeName(r->d->codebook.ty).c_str());
        std::printf("dspine-check: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("dspine-check: FAILED: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--dspine-check") return dspineCheckMain(argv[2], argv[3]);  // v0252-dspine-p1
#ifdef _WIN32
    if (argc == 2 && std::string(argv[1]) == "--child-envpaths") return childEnvPaths();  // bug-envpaths helper mode
#else
    (void)argc;
    (void)argv;
#endif
    whirl::test::clearWhirlEnv();  // FR-TEST P3-11
    testDeviceDefaults();  // arch025-M6
    testArchRegistry();  // arch025-M5
    testKvLayout();
    testKvPool();  // arch025-M2
    testSeqTableMapPages();  // arch025-M2
    testTuneTable();  // arch025-M3
    testLayerSubset();  // arch025-M3
    testWeightBinding();  // arch025-M1
    testKvName();
    testKvPerToken();
    testModelReleaseOrder();
    testDraftWindowRestore();
    testForwardSplit();
    testBaselineDumps();
    testEnvTable();
    testEnvSnapshot();
    testForwardEnv();
    testFdqEnv();  // v0251-a3port
    testGemmFqNames();  // v0252-8sbadopt
    testTuneCacheKey();  // v0251-a3key
    testPlanVsLoadOrTune();  // arch025-N2a
    testRelaxDefaultTarget();  // v0252-f2def
    testLoadFlagsWithoutTune();  // arch025-N2b-r2
    testFloatGemvDispatch();
    testGemvkDefault();  // v0251-a6port
    testGgemvBenchWidths();  // v0251-a6port (v0251-a6bench)
    testArchWhitelist();
    testLoadEstimate();
    testLoadValidation();
    testRealFiles();
    testTables();
    testDraftModel();
    testNgram();
    testDraftVocab();
    testDraftWindowArg();
    testDFlashConfig();
    testGemmrMoeShape();
    testDFlashCompat();
    testDFlashTensors();
    testDFlashDraftFile();
    testDSpineConfig();               // v0252-dspine-p1 U2
    testDSpineTensors();              // v0252-dspine-p1 U2
    testDSpineRefusal();              // v0252-dspine-p1 U3 (dflashIncompatible dispatch)
    testDSpineWeightLoader();         // v0252-dspine-p1 U3
    testDSpineLoadDrafterDispatch();  // v0252-dspine-p1 U3
    testDSpineDflashDispatch();       // v0252-dspine-p3 U10
    testCycleCost();
    testSlotAccept();
    testNgramPolicy();
    testAllocDrafts();
    testMtpDefaults();
    testMxfp4Repack();
    testLockGpuAbandoned();  // arch025-surv
    // PATH-256 P2 (v0.2.5.1 PLAN V1-22): tune5 cache + copy-only import
    testTuneCacheFileText();
    testTuneCacheLongOld();
    testTuneCacheDiskName();
    testTuneCacheImport();
    testTuneCacheEdges();
    testTuneCacheSelection();  // v0251-tunetest
#ifdef WHIRL_SOURCE_DIR
    testServerPoolViaStartup();  // arch025-surv
    testServerCtrlOrder();  // arch025-surv2
    testServerSsdDirForExeId();  // arch025-lpath2 (review C2)
    testNoGpuCallSites();  // arch025-X8bfix
#endif
#ifdef _WIN32
    testEnvPathsModelChild();  // bug-envpaths
#endif
    std::printf("model tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
