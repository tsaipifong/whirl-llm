// Config from GGUF metadata, constant tables, environment helpers.
// SPDX-License-Identifier: Apache-2.0
// Reimplements the WHIRL Zig research prototype's model/qwen35.zig (Config, tables, tuneBucket).

#include "model/arch_registry.h"  // findArchName, unsupportedArchText (arch025-M5)
#include "model/qwen35/arch_names.h"  // the family's GGUF names (arch025-lane2 leg 5)
#include "whirl/model.h"
#include "config/env_snapshot.h"
#include "whirl/ops/matmul.h"  // ops::kGemvkAuto (v0251-a6port)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace whirl {

// envGet / envFlag: src/config/env_snapshot.cpp (arch025-N1)

}  // namespace whirl

namespace whirl::qwen35 {

static_assert(n_choices == 2 * 24 + 8);

static_assert(std::tuple_size_v<GemvR> == std::tuple_size_v<decltype(device::Profile::gemv_r)>);
GemvR defaultGemvR() { return device::profile(device::k_default_arch).gemv_r; }

GemvW defaultGemvW() {
    GemvW t{};
    auto ti = [](GgmlType ty) { return static_cast<std::size_t>(ty); };
    for (std::uint32_t nt = 2; nt <= max_small_batch; ++nt) {
        t[ti(GgmlType::q4_k)][nt] = nt >= 8 ? 5 : nt >= 4 ? 6 : nt >= 3 ? 1 : 0;
        t[ti(GgmlType::q5_k)][nt] = nt >= 6 ? 5 : nt >= 3 ? 6 : 0;
        t[ti(GgmlType::iq4_xs)][nt] = nt >= 12 ? 8 : nt >= 6 ? 6 : nt >= 3 ? 1 : 0;
        t[ti(GgmlType::mxfp4)][nt] = nt >= 14 ? 8 : nt >= 4 ? 6 : nt >= 3 ? 1 : 0;
        t[ti(GgmlType::q3_k)][nt] = nt >= 5 ? 5 : 0;
        t[ti(GgmlType::iq3_s)][nt] = nt >= 12 ? 5 : 0;
        t[ti(GgmlType::q6_k)][nt] = nt >= 8 ? 7 : nt >= 6 ? 5 : 0;
        t[ti(GgmlType::iq4_nl)][nt] = nt >= 9 ? 4 : 0;
    }
    return t;
}

GemvR defaultGemvWHead() {
    GemvR t{};
    for (std::uint32_t nt = 6; nt <= max_small_batch; ++nt) t[nt] = 2;
    return t;
}

// v0252-qwen4-w1: the qwen4exp parts (defined after validateTensors)
static void readQwen4(const gguf::File& f, const std::string& arch, Config& c, std::uint32_t n_all);
using Qwen4TensorCheck = std::function<void(const std::string& name, std::array<std::uint64_t, 4> want)>;
static void validateQwen4Tensors(const Config& c, const gguf::File& f, const Qwen4TensorCheck& expect);

Config Config::fromGguf(const gguf::File& f) {
    const std::string arch(f.getStringOr("general.architecture", ""));
    // the GGUF names and their variant come from the qwen35 family's names (src/model/qwen35/arch_names.h, the same array
    // as the product table's row in module.cpp, arch025-M5; not builtinArchs(): that table is above the model core,
    // arch025-lane2 leg 5); the message lists the names ("qwen35 and qwen35moe", as v0.2.4)
    const model::ArchTable names(arch_names_table);
    const model::ArchName* const an = model::findArchName(arch, names);
    // v0252-qwen4-w1: qwen4exp is the family's third name, kept out of the product names (arch_names.h), so the text for
    // an unknown name stays the same bytes
    const model::ArchTable q4names(qwen4_arch_names_table);
    const bool qwen4 = !an && model::findArchName(arch, q4names) != nullptr;
    if (!an && !qwen4) throw ModelError("UnsupportedArch", model::unsupportedArchText(arch, names));
    auto K = [&](const char* s) { return arch + "." + s; };
    const bool moe = qwen4 ? f.has(K("expert_count")) : an->moe;
    auto u32 = [&](const char* s) { return static_cast<std::uint32_t>(f.getUint(K(s))); };
    auto u32or = [&](const char* s, std::uint64_t d) { return static_cast<std::uint32_t>(f.getUintOr(K(s), d)); };
    Config c;
    const std::uint32_t n_all = u32("block_count");
    const std::uint32_t n_nextn = u32or("nextn_predict_layers", 0);
    const gguf::TensorInfo* emb = f.tensor("token_embd.weight");
    if (!emb) throw ModelError("MissingTensor", "token_embd.weight");
    const std::uint32_t n_ff_exp = moe ? u32("expert_feed_forward_length") : 0;
    c.n_layer = n_all - n_nextn;
    c.n_embd = u32("embedding_length");
    c.n_ff = moe ? u32or("expert_shared_feed_forward_length", n_ff_exp) : u32("feed_forward_length");
    c.n_head = u32("attention.head_count");
    c.n_head_kv = u32("attention.head_count_kv");
    c.head_dim = u32("attention.key_length");
    c.n_rot = u32("rope.dimension_count");
    c.rope_base = static_cast<float>(f.getFloat(K("rope.freq_base")));
    c.eps = static_cast<float>(f.getFloat(K("attention.layer_norm_rms_epsilon")));
    c.interval = u32or("full_attention_interval", 4);
    c.d_conv = u32("ssm.conv_kernel");
    c.d_state = u32("ssm.state_size");
    c.n_k_heads = u32("ssm.group_count");
    c.n_v_heads = u32("ssm.time_step_rank");
    c.d_inner = u32("ssm.inner_size");
    c.n_vocab = static_cast<std::uint32_t>(emb->ne[1]);
    c.n_nextn = n_nextn;
    c.moe = moe;
    c.n_expert = moe ? u32("expert_count") : 0;
    c.n_expert_used = moe ? u32("expert_used_count") : 0;
    c.n_ff_exp = n_ff_exp;
    // vision: multi-section RoPE sections (image prompts only)
    if (const gguf::Value* v = f.find(K("rope.dimension_sections")); v != nullptr && v->type == gguf::ValueType::array &&
        (v->arr.elem == gguf::ValueType::i32 || v->arr.elem == gguf::ValueType::u32) && v->arr.len >= 3) {
        for (std::size_t i = 0; i < std::min<std::size_t>(4, v->arr.len); ++i) std::memcpy(&c.rope_sections[i], v->arr.raw.data() + i * 4, 4);
    }

    // hyper-parameter sanity: these values size buffers and kernel grids
    auto bad = [&](const std::string& what) { throw ModelError("UnsupportedConfig", arch + ": " + what); };
    auto inRange = [&](const char* name, std::uint64_t v, std::uint64_t lo, std::uint64_t hi) {
        if (v < lo || v > hi) bad(std::string(name) + " = " + std::to_string(v) + " (supported " + std::to_string(lo) + ".." + std::to_string(hi) + ")");
    };
    // the keys were narrowed to 32 bits above: a value >= 2^32 must not pass as its low bits
    for (const char* key : {"block_count", "nextn_predict_layers", "embedding_length", "feed_forward_length", "attention.head_count",
                            "attention.head_count_kv", "attention.key_length", "rope.dimension_count", "full_attention_interval", "ssm.conv_kernel",
                            "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size", "expert_feed_forward_length",
                            "expert_shared_feed_forward_length", "expert_count", "expert_used_count"})
        if (f.has(K(key)) && f.getUint(K(key)) > 0xFFFFFFFFull) bad(std::string(key) + " does not fit in 32 bits");
    if (n_nextn >= n_all) bad("nextn_predict_layers (" + std::to_string(n_nextn) + ") must be smaller than block_count (" + std::to_string(n_all) + ")");
    inRange("block_count - nextn_predict_layers", c.n_layer, 1, 1024);
    inRange("nextn_predict_layers", c.n_nextn, 0, 8);
    inRange("embedding_length", c.n_embd, 256, 65536);
    if (c.n_embd % 256 != 0) bad("embedding_length " + std::to_string(c.n_embd) + " is not a multiple of 256");
    inRange(moe ? "expert_shared_feed_forward_length" : "feed_forward_length", c.n_ff, 1, 1u << 20);
    inRange("attention.head_count", c.n_head, 1, 1024);
    inRange("attention.head_count_kv", c.n_head_kv, 1, c.n_head);
    // flash decoding keeps up to 8 query heads per KV head in shared memory
    if (c.n_head % c.n_head_kv != 0 || c.n_head / c.n_head_kv > 8)
        bad("attention.head_count / head_count_kv = " + std::to_string(c.n_head) + " / " + std::to_string(c.n_head_kv) +
            " (must divide evenly, at most 8 query heads per KV head)");
    // attention kernels keep one head (<= 256 values) per shared-memory row
    inRange("attention.key_length", c.head_dim, 32, 256);
    if (c.head_dim % 32 != 0) bad("attention.key_length " + std::to_string(c.head_dim) + " is not a multiple of 32");
    if (const std::uint64_t vl = f.getUintOr(K("attention.value_length"), c.head_dim); vl != c.head_dim)
        bad("attention.value_length " + std::to_string(vl) + " differs from key_length " + std::to_string(c.head_dim));
    inRange("rope.dimension_count", c.n_rot, 2, c.head_dim);
    if (c.n_rot % 2 != 0) bad("rope.dimension_count " + std::to_string(c.n_rot) + " is odd");
    inRange("full_attention_interval", c.interval, 1, 1024);
    inRange("ssm.conv_kernel", c.d_conv, 2, 16);
    inRange("ssm.state_size", c.d_state, 1, 256);
    inRange("ssm.group_count", c.n_k_heads, 1, 1024);
    inRange("ssm.time_step_rank", c.n_v_heads, 1, 1024);
    inRange("ssm.inner_size", c.d_inner, 1, 1u << 20);
    if (c.n_v_heads % c.n_k_heads != 0) bad("ssm.time_step_rank must be a multiple of ssm.group_count");
    if (c.d_inner % c.n_v_heads != 0) bad("ssm.inner_size must be a multiple of ssm.time_step_rank");
    if (c.headV() > 256) bad("ssm.inner_size / time_step_rank = " + std::to_string(c.headV()) + " (supported up to 256)");
    // fail closed on shapes the DeltaNet kernels do not implement (only models with DeltaNet layers)
    if (c.interval > 1 && !c.gdnShapeSupported())
        bad("DeltaNet layers need ssm.conv_kernel = 4, ssm.state_size = 128 and ssm.inner_size / time_step_rank a multiple of 32; got " +
            std::to_string(c.d_conv) + ", " + std::to_string(c.d_state) + ", " + std::to_string(c.headV()));
    if (emb->ne[1] < 1 || emb->ne[1] > (1u << 22))
        bad("vocabulary size " + std::to_string(emb->ne[1]) + " (token_embd.weight ne[1]; supported 1..4194304)");
    if (!(c.rope_base > 0.0f) || !(c.eps > 0.0f) || !std::isfinite(c.rope_base) || !std::isfinite(c.eps))
        bad("rope.freq_base and layer_norm_rms_epsilon must be positive");
    if (moe) {
        inRange("expert_count", c.n_expert, 1, 1024);
        inRange("expert_used_count", c.n_expert_used, 1, std::min<std::uint32_t>(64, c.n_expert));
        inRange("expert_feed_forward_length", c.n_ff_exp, 256, 65536);
        if (c.n_ff_exp % 256 != 0) bad("expert_feed_forward_length " + std::to_string(c.n_ff_exp) + " is not a multiple of 256");
    }
    if (qwen4) readQwen4(f, arch, c, n_all);
    return c;
}

// v0252-qwen4-w1 (ADR-0028 amendment 1): the qwen4exp keys, read and range-checked like upstream llama.cpp's
// llama_model_qwen4exp::load_arch_hparams (src/models/qwen4exp.cpp:26-169) plus WHIRL's limits; the differences and why:
// progress\v0252-qwen4-w1.PRIOR_ART.md §4. Called after the qwen35 checks (n_layer, interval, vocabulary are valid).
static void detectQwen4Names(const gguf::File& f, Config& c);

static void readQwen4(const gguf::File& f, const std::string& arch, Config& c, std::uint32_t n_all) {
    Qwen4Config& q = c.q4;
    auto K = [&](const char* s) { return arch + "." + s; };
    auto bad = [&](const std::string& what) { throw ModelError("UnsupportedConfig", arch + ": " + what); };
    auto inRange = [&](const std::string& name, std::uint64_t v, std::uint64_t lo, std::uint64_t hi) {
        if (v < lo || v > hi) bad(name + " = " + std::to_string(v) + " (supported " + std::to_string(lo) + ".." + std::to_string(hi) + ")");
    };
    auto need = [&](const char* s) {
        if (!f.has(K(s))) throw ModelError("MissingKey", K(s) + " (required for " + arch + ")");
    };
    auto u32k = [&](const char* s) -> std::uint32_t {
        need(s);
        std::uint64_t v = 0;
        try {
            v = f.getUint(K(s));
        } catch (const gguf::Error&) {
            bad(std::string(s) + " is not a non-negative integer");
        }
        if (v > 0xFFFFFFFFull) bad(std::string(s) + " does not fit in 32 bits");
        return static_cast<std::uint32_t>(v);
    };
    auto arr = [&](const char* s) -> std::vector<std::int64_t> {
        need(s);
        std::vector<std::int64_t> v;
        try {
            v = f.intArray(K(s));
        } catch (const gguf::Error&) {
            bad(std::string(s) + " is not an integer array");
        }
        return v;
    };
    const std::uint32_t n_layer = c.n_layer;
    const std::string n_all_s = std::to_string(n_all);
    q.hc = true;
    q.qsa = true;

    // layer pattern: attention.recurrent_layers (one flag per block) instead of full_attention_interval; WHIRL's isAttn is
    // periodic, so the array must be the pattern of one interval (upstream q4x:149-156)
    if (f.has(K("attention.recurrent_layers"))) {
        const std::vector<std::int64_t> r = arr("attention.recurrent_layers");
        if (r.size() != n_all) bad("attention.recurrent_layers has " + std::to_string(r.size()) + " entries, block_count is " + n_all_s);
        std::uint32_t iv = 0;
        for (std::uint32_t i = 0; i < n_layer && iv == 0; ++i)
            if (r[i] == 0) iv = i + 1;
        if (iv == 0) bad("attention.recurrent_layers marks every trunk layer recurrent (no attention layer)");
        for (std::uint32_t i = 0; i < n_layer; ++i)
            if ((r[i] != 0) != ((i + 1) % iv != 0))
                bad("attention.recurrent_layers is not periodic (layer " + std::to_string(i) + "; WHIRL supports one attention layer every N)");
        if (f.has(K("full_attention_interval")) && f.getUint(K("full_attention_interval")) != iv)
            bad("attention.recurrent_layers (every " + std::to_string(iv) + ") differs from full_attention_interval");
        c.interval = iv;
    }
    detectQwen4Names(f, c);

    // hyper-connections (q4x:44-54)
    q.hc_count = u32k("hyper_connection.count");
    inRange("hyper_connection.count", q.hc_count, 2, 16);
    q.hc_rank = u32k("hyper_connection.low_rank");
    inRange("hyper_connection.low_rank", q.hc_rank, 1, q.hcWidth(c.n_embd));

    // QSA indexer (q4x:56-79)
    q.idx_heads = u32k("attention.indexer.head_count");
    inRange("attention.indexer.head_count", q.idx_heads, 1, 64);
    q.idx_dim = u32k("attention.indexer.key_length");
    inRange("attention.indexer.key_length", q.idx_dim, 2, 256);
    if (q.idx_dim % 2 != 0) bad("attention.indexer.key_length " + std::to_string(q.idx_dim) + " is odd (RoPE rotates pairs)");
    q.idx_top_k = u32k("attention.indexer.top_k");
    inRange("attention.indexer.top_k", q.idx_top_k, 1, 1u << 20);
    // attention.compress_ratios: one value per block (0 on DeltaNet layers, one shared ratio on every attention layer and the
    // MTP block), or one scalar for all attention layers; required here (WHIRL refuses contexts the dense path cannot cover)
    need("attention.compress_ratios");
    if (f.find(K("attention.compress_ratios"))->type != gguf::ValueType::array) {
        q.compress = u32k("attention.compress_ratios");
    } else {
        const std::vector<std::int64_t> r = arr("attention.compress_ratios");
        if (r.size() != n_all) bad("attention.compress_ratios has " + std::to_string(r.size()) + " entries, block_count is " + n_all_s);
        for (std::uint32_t i = 0; i < n_all; ++i) {
            const bool attn = i >= n_layer || c.isAttn(i);
            const std::string at = "attention.compress_ratios[" + std::to_string(i) + "] = " + std::to_string(r[i]);
            if (!attn && r[i] != 0) bad(at + " on a DeltaNet layer (must be 0)");
            if (!attn) continue;
            if (r[i] <= 0) bad(at + " on an attention layer (must be the QSA ratio)");
            if (q.compress != 0 && static_cast<std::uint64_t>(r[i]) != q.compress)
                bad(at + ": the attention layers must share one ratio (" + std::to_string(q.compress) + ")");
            if (static_cast<std::uint64_t>(r[i]) > 0xFFFFFFFFull) bad(at + " does not fit in 32 bits");
            q.compress = static_cast<std::uint32_t>(r[i]);
        }
    }
    inRange("attention.compress_ratios", q.compress, 2, 64);
    if (q.idx_top_k % q.compress != 0)
        bad("attention.indexer.top_k " + std::to_string(q.idx_top_k) + " is not a multiple of attention.compress_ratios " + std::to_string(q.compress));

    // PLE n-gram hash embedding (q4x:85-146, 158-163); no ple.layers = no PLE (an MTP-only file, converter qwen4exp.py:91-96)
    if (!f.has(K("ple.layers"))) return;
    q.ple = true;
    const std::vector<std::int64_t> pl = arr("ple.layers");
    if (pl.size() != 1) bad("ple.layers lists " + std::to_string(pl.size()) + " layers (one PLE layer supported)");
    if (pl[0] < 0 || pl[0] >= static_cast<std::int64_t>(n_layer))
        bad("ple.layers = " + std::to_string(pl[0]) + " is not a trunk layer (0.." + std::to_string(n_layer - 1) + ")");
    q.ple_layer = static_cast<std::uint32_t>(pl[0]);
    if (c.isAttn(q.ple_layer)) bad("ple.layers = " + std::to_string(q.ple_layer) + " is an attention layer (PLE needs a DeltaNet layer)");
    q.ple_ngram = u32k("ple.ngram_size");
    inRange("ple.ngram_size", q.ple_ngram, 2, qwen4_max_ple_ngram);
    q.ple_heads_per_ngram = u32k("ple.heads_per_ngram");
    const std::uint64_t heads = static_cast<std::uint64_t>(q.ple_ngram - 1) * q.ple_heads_per_ngram;
    inRange("ple.heads_per_ngram x (ple.ngram_size - 1)", heads, 1, qwen4_max_ple_heads);
    q.ple_heads = static_cast<std::uint32_t>(heads);
    q.ple_conv = u32k("ple.conv_kernel");
    inRange("ple.conv_kernel", q.ple_conv, 1, 16);
    q.ple_eos = u32k("ple.eos_token_id");
    inRange("ple.eos_token_id", q.ple_eos, 0, c.n_vocab - 1);
    q.ple_image = q.ple_eos;  // optional: files written before the key fall back to EOS (q4x:110-111)
    if (f.has(K("ple.image_token_id"))) {
        q.ple_image = u32k("ple.image_token_id");
        inRange("ple.image_token_id", q.ple_image, 0, c.n_vocab - 1);
    }
    q.ple_dim = u32k("embedding_length_per_layer_input");
    inRange("embedding_length_per_layer_input", q.ple_dim, 1, c.n_embd);
    // ple_key reads the gathered rows as one n_embd-wide vector (q4x:267)
    if (static_cast<std::uint64_t>(q.ple_heads) * q.ple_dim != c.n_embd)
        bad("embedding_length_per_layer_input " + std::to_string(q.ple_dim) + " x " + std::to_string(q.ple_heads) +
            " PLE heads != embedding_length " + std::to_string(c.n_embd));
    const std::vector<std::int64_t> mult = arr("ple.layer_multipliers");
    if (mult.size() < q.ple_ngram)
        bad("ple.layer_multipliers has " + std::to_string(mult.size()) + " entries, ple.ngram_size needs " + std::to_string(q.ple_ngram));
    for (std::uint32_t j = 0; j < q.ple_ngram; ++j) {
        if (mult[j] < 0) bad("ple.layer_multipliers[" + std::to_string(j) + "] is negative");
        q.ple_mult[j] = static_cast<std::uint64_t>(mult[j]);
    }
    const std::vector<std::int64_t> off = arr("ple.head_offsets");
    const std::vector<std::int64_t> voc = arr("ple.head_vocab_sizes");
    if (off.size() < q.ple_heads) bad("ple.head_offsets has " + std::to_string(off.size()) + " entries, " + std::to_string(q.ple_heads) + " PLE heads");
    if (voc.size() < q.ple_heads) bad("ple.head_vocab_sizes has " + std::to_string(voc.size()) + " entries, " + std::to_string(q.ple_heads) + " PLE heads");
    constexpr std::int64_t i32max = 0x7FFFFFFF;
    for (std::uint32_t h = 0; h < q.ple_heads; ++h) {
        // the gather indexes rows with int32 (q4x:136-145)
        if (voc[h] <= 0 || off[h] < 0 || voc[h] > i32max || off[h] > i32max || off[h] + voc[h] > i32max)
            bad("ple.head_offsets / ple.head_vocab_sizes: head " + std::to_string(h) + " range " + std::to_string(off[h]) + " + " +
                std::to_string(voc[h]) + " does not fit the int32 row index (vocab size must be > 0)");
        q.ple_off[h] = static_cast<std::uint32_t>(off[h]);
        q.ple_vocab[h] = static_cast<std::uint32_t>(voc[h]);
        q.ple_rows = std::max<std::uint64_t>(q.ple_rows, static_cast<std::uint64_t>(off[h] + voc[h]));
    }
}

// v0252-qwen4-w1: the tensor-name form of a qwen4exp file, from the first layer of each kind (one form per file; the
// validation then requires it on every layer). Upstream tries the merged name first on every layer (llama-model.cpp:3829-3878,
// master qwen4exp.cpp create_merged).
static void detectQwen4Names(const gguf::File& f, Config& c) {
    auto bn = [](std::uint32_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    Qwen4Names& n = c.q4.merged;
    for (std::uint32_t l = 0; l < c.n_layer; ++l)
        if (!c.isAttn(l)) {
            n.gdn_qkv_gate = f.tensor(bn(l, "attn_qkv_gate.weight")) != nullptr;
            n.gdn_beta_alpha = f.tensor(bn(l, "ssm_beta_alpha.weight")) != nullptr;
            break;
        }
    for (std::uint32_t l = 0; l < c.n_layer; ++l)
        if (c.isAttn(l)) {
            n.attn_qkv = f.tensor(bn(l, "attn_qkv.weight")) != nullptr;
            break;
        }
    n.gate_up_exps = c.moe && f.tensor(bn(0, "ffn_gate_up_exps.weight")) != nullptr;
    n.hc_down_inject = f.tensor(bn(0, "hc_attn_down_inject.weight")) != nullptr;
}

static void validateQwen4Tensors(const Config& c, const gguf::File& f, const Qwen4TensorCheck& expect) {
    using u64 = std::uint64_t;
    using Shape = std::array<u64, 4>;
    const Qwen4Config& q = c.q4;
    const Qwen4Names& n = q.merged;
    const u64 E = c.n_embd, V = c.n_vocab, HD = c.head_dim, HC = q.hc_count, R = q.hc_rank, HCE = q.hcWidth(c.n_embd);
    auto bn = [](std::uint32_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    auto opt = [&](const std::string& name, Shape want) {
        if (f.tensor(name)) expect(name, want);
    };
    // per-stream gammas: [E, hc], or flat [E * hc] (upstream TENSOR_ALLOW_RESHAPE)
    auto gamma = [&](const std::string& name) {
        const gguf::TensorInfo* t = f.tensor(name);
        if (t && t->ne[0] == E * HC && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1)
            expect(name, {E * HC, 1, 1, 1});
        else
            expect(name, {E, HC, 1, 1});
    };
    // a hyper-connection mixer: norm, down (hc E -> rank), up (rank -> hc E), inject (hc E -> hc) or down|inject merged
    auto mixer = [&](std::uint32_t il, const char* m) {
        const std::string p = std::string("hc_") + m;
        gamma(bn(il, (p + "_norm.weight").c_str()));
        expect(bn(il, (p + "_up.weight").c_str()), {R, HCE, 1, 1});
        if (n.hc_down_inject) {
            expect(bn(il, (p + "_down_inject.weight").c_str()), {HCE, R + HC, 1, 1});
        } else {
            expect(bn(il, (p + "_down.weight").c_str()), {HCE, R, 1, 1});
            expect(bn(il, (p + "_inject.weight").c_str()), {HCE, HC, 1, 1});
        }
    };
    expect("token_embd.weight", {E, V, 1, 1});
    opt("output.weight", {E, V, 1, 1});
    // no output_norm: the head mixer carries it (q4x:184-188)
    gamma("output_hc_norm.weight");
    expect("output_hc_down.weight", {HCE, R, 1, 1});
    expect("output_hc_up.weight", {R, HCE, 1, 1});
    // the n-gram table: in its own file by default (ADR-0027); in the main file (llama.cpp's split 2/2) it must cover the
    // head ranges (q4x:196-215)
    if (q.ple)
        if (const gguf::TensorInfo* t = f.tensor("per_layer_token_embd.weight")) {
            if (t->ne[0] != q.ple_dim || t->ne[1] < q.ple_rows || t->ne[2] != 1 || t->ne[3] != 1)
                throw ModelError("UnsupportedTensorShape", "per_layer_token_embd.weight: shape [" + std::to_string(t->ne[0]) + ", " +
                                                               std::to_string(t->ne[1]) + "], expected [" + std::to_string(q.ple_dim) +
                                                               ", >= " + std::to_string(q.ple_rows) + "] from the PLE head ranges");
            if (t->nbytes() == 0) throw ModelError("UnsupportedTensorType", "per_layer_token_embd.weight: type " + gguf::typeName(t->type));
        }

    auto ffn = [&](std::uint32_t il) {
        const u64 F = c.n_ff;
        if (c.moe) {
            const u64 FE = c.n_ff_exp, NE = c.n_expert;
            expect(bn(il, "ffn_gate_shexp.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_up_shexp.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_down_shexp.weight"), {F, E, 1, 1});
            expect(bn(il, "ffn_gate_inp.weight"), {E, NE, 1, 1});
            expect(bn(il, "ffn_gate_inp_shexp.weight"), {E, 1, 1, 1});  // required upstream (q4x:279)
            if (n.gate_up_exps) {
                expect(bn(il, "ffn_gate_up_exps.weight"), {E, 2 * FE, NE, 1});
            } else {
                expect(bn(il, "ffn_gate_exps.weight"), {E, FE, NE, 1});
                expect(bn(il, "ffn_up_exps.weight"), {E, FE, NE, 1});
            }
            expect(bn(il, "ffn_down_exps.weight"), {FE, E, NE, 1});
        } else {
            expect(bn(il, "ffn_gate.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_up.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_down.weight"), {F, E, 1, 1});
        }
    };
    // QSA attention layer: gated attention (attn_q = [q | gate] per head) + the lightning indexer (q4x:241-253)
    auto attn = [&](std::uint32_t il) {
        const u64 QH = static_cast<u64>(c.n_head) * HD, KH = static_cast<u64>(c.n_head_kv) * HD, ID = q.idx_dim;
        if (n.attn_qkv) {
            expect(bn(il, "attn_qkv.weight"), {E, 2 * QH + 2 * KH, 1, 1});
        } else {
            expect(bn(il, "attn_q.weight"), {E, 2 * QH, 1, 1});
            expect(bn(il, "attn_k.weight"), {E, KH, 1, 1});
            expect(bn(il, "attn_v.weight"), {E, KH, 1, 1});
        }
        expect(bn(il, "attn_output.weight"), {QH, E, 1, 1});
        expect(bn(il, "attn_q_norm.weight"), {HD, 1, 1, 1});
        expect(bn(il, "attn_k_norm.weight"), {HD, 1, 1, 1});
        expect(bn(il, "indexer.q_proj.weight"), {E, static_cast<u64>(q.idx_heads) * ID, 1, 1});
        expect(bn(il, "indexer.k_proj.weight"), {E, ID, 1, 1});
        expect(bn(il, "indexer.q_norm.weight"), {ID, 1, 1, 1});
        expect(bn(il, "indexer.k_norm.weight"), {ID, 1, 1, 1});
    };
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
        mixer(il, "attn");
        mixer(il, "ffn");
        ffn(il);
        if (c.isAttn(il)) {
            attn(il);
        } else {
            const u64 CH = c.convCh(), DI = c.d_inner, NV = c.n_v_heads;
            if (n.gdn_qkv_gate) {
                expect(bn(il, "attn_qkv_gate.weight"), {E, CH + DI, 1, 1});
            } else {
                expect(bn(il, "attn_qkv.weight"), {E, CH, 1, 1});
                expect(bn(il, "attn_gate.weight"), {E, DI, 1, 1});
            }
            if (n.gdn_beta_alpha) {
                expect(bn(il, "ssm_beta_alpha.weight"), {E, 2 * NV, 1, 1});
            } else {
                expect(bn(il, "ssm_beta.weight"), {E, NV, 1, 1});
                expect(bn(il, "ssm_alpha.weight"), {E, NV, 1, 1});
            }
            expect(bn(il, "ssm_out.weight"), {DI, E, 1, 1});
            expect(bn(il, "ssm_conv1d.weight"), {c.d_conv, CH, 1, 1});
            expect(bn(il, "ssm_dt.bias"), {NV, 1, 1, 1});
            expect(bn(il, "ssm_a"), {NV, 1, 1, 1});
            expect(bn(il, "ssm_norm.weight"), {c.headV(), 1, 1, 1});
        }
        // the PLE layer (q4x:266-273)
        if (q.ple && il == q.ple_layer) {
            expect(bn(il, "ple_key.weight"), {E, HCE, 1, 1});
            expect(bn(il, "ple_value.weight"), {E, E, 1, 1});
            gamma(bn(il, "ple_norm_key.weight"));
            gamma(bn(il, "ple_norm_query.weight"));
            gamma(bn(il, "ple_norm_conv.weight"));
            expect(bn(il, "ple_conv1d.weight"), {q.ple_conv, HCE, 1, 1});
        }
    }
    // MTP block: one QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per stream, its own head mixer (q4x:289-301);
    // validated when its eh_proj is present (as for qwen35)
    if (c.n_nextn > 0 && f.tensor(bn(c.n_layer, "nextn.eh_proj.weight")) != nullptr) {
        const std::uint32_t il = c.n_layer;
        mixer(il, "attn");
        mixer(il, "ffn");
        attn(il);
        ffn(il);
        expect(bn(il, "nextn.eh_proj.weight"), {2 * E, E, 1, 1});
        expect(bn(il, "nextn.enorm.weight"), {E, 1, 1, 1});
        gamma(bn(il, "nextn.hnorm.weight"));
        gamma(bn(il, "nextn.hc_head_norm.weight"));
        expect(bn(il, "nextn.hc_head_down.weight"), {HCE, R, 1, 1});
        expect(bn(il, "nextn.hc_head_up.weight"), {R, HCE, 1, 1});
    }
}

void Config::validateTensors(const gguf::File& f) const {
    using u64 = std::uint64_t;
    using Shape = std::array<u64, 4>;
    const Config& c = *this;
    auto fmt = [](const Shape& s, std::uint32_t nd) {
        std::string r = "[";
        for (std::uint32_t d = 0; d < nd; ++d) r += (d ? ", " : "") + std::to_string(s[d]);
        return r + "]";
    };
    // ne[] padded with 1s, so [n] and [n, 1] are the same shape
    auto expect = [&](const std::string& name, Shape want) {
        const gguf::TensorInfo* t = f.tensor(name);
        if (!t) throw ModelError("MissingTensor", name);
        if (t->nbytes() == 0)
            throw ModelError("UnsupportedTensorType", name + ": type " + gguf::typeName(t->type) + " with row length " + std::to_string(t->ne[0]));
        const Shape got = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
        if (got != want) {
            std::uint32_t nd = 4;
            while (nd > 1 && want[nd - 1] == 1) --nd;
            throw ModelError("UnsupportedTensorShape", name + ": shape " + fmt(got, std::max<std::uint32_t>(t->n_dims, 1)) + ", expected " +
                                                           fmt(want, nd) + " from the model's hyper-parameters");
        }
    };
    auto opt = [&](const std::string& name, Shape want) {
        if (f.tensor(name)) expect(name, want);
    };
    // v0252-qwen4-w1: a qwen4exp file has its own table (no RMSNorm tensors); qwen35 / qwen35moe continue unchanged
    if (c.q4.hc) {
        validateQwen4Tensors(c, f, expect);
        return;
    }
    const u64 E = c.n_embd, V = c.n_vocab, HD = c.head_dim;
    expect("token_embd.weight", {E, V, 1, 1});
    opt("output.weight", {E, V, 1, 1});
    expect("output_norm.weight", {E, 1, 1, 1});

    auto bn = [](std::uint32_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    auto ffn = [&](std::uint32_t il) {
        const u64 F = c.n_ff;
        if (c.moe) {
            const u64 FE = c.n_ff_exp, NE = c.n_expert;
            expect(bn(il, "ffn_gate_shexp.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_up_shexp.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_down_shexp.weight"), {F, E, 1, 1});
            expect(bn(il, "ffn_gate_inp.weight"), {E, NE, 1, 1});
            opt(bn(il, "ffn_gate_inp_shexp.weight"), {E, 1, 1, 1});
            expect(bn(il, "ffn_gate_exps.weight"), {E, FE, NE, 1});
            expect(bn(il, "ffn_up_exps.weight"), {E, FE, NE, 1});
            expect(bn(il, "ffn_down_exps.weight"), {FE, E, NE, 1});
        } else {
            expect(bn(il, "ffn_gate.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_up.weight"), {E, F, 1, 1});
            expect(bn(il, "ffn_down.weight"), {F, E, 1, 1});
        }
    };
    // gated attention: attn_q holds each head's query and its gate
    auto attn = [&](std::uint32_t il) {
        const u64 QH = static_cast<u64>(c.n_head) * HD, KH = static_cast<u64>(c.n_head_kv) * HD;
        expect(bn(il, "attn_q.weight"), {E, 2 * QH, 1, 1});
        expect(bn(il, "attn_k.weight"), {E, KH, 1, 1});
        expect(bn(il, "attn_v.weight"), {E, KH, 1, 1});
        expect(bn(il, "attn_output.weight"), {QH, E, 1, 1});
        expect(bn(il, "attn_q_norm.weight"), {HD, 1, 1, 1});
        expect(bn(il, "attn_k_norm.weight"), {HD, 1, 1, 1});
    };
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
        expect(bn(il, "attn_norm.weight"), {E, 1, 1, 1});
        expect(bn(il, "post_attention_norm.weight"), {E, 1, 1, 1});
        ffn(il);
        if (c.isAttn(il)) {
            attn(il);
        } else {
            const u64 CH = c.convCh(), DI = c.d_inner, NV = c.n_v_heads;
            expect(bn(il, "attn_qkv.weight"), {E, CH, 1, 1});
            expect(bn(il, "attn_gate.weight"), {E, DI, 1, 1});
            expect(bn(il, "ssm_beta.weight"), {E, NV, 1, 1});
            expect(bn(il, "ssm_alpha.weight"), {E, NV, 1, 1});
            expect(bn(il, "ssm_out.weight"), {DI, E, 1, 1});
            expect(bn(il, "ssm_conv1d.weight"), {c.d_conv, CH, 1, 1});
            expect(bn(il, "ssm_dt.bias"), {NV, 1, 1, 1});
            expect(bn(il, "ssm_a"), {NV, 1, 1, 1});
            expect(bn(il, "ssm_norm.weight"), {c.headV(), 1, 1, 1});
        }
    }
    // MTP block: loaded only when its eh_proj is present (as in Model::load)
    if (c.n_nextn > 0 && f.tensor(bn(c.n_layer, "nextn.eh_proj.weight")) != nullptr) {
        const std::uint32_t il = c.n_layer;
        attn(il);
        expect(bn(il, "attn_norm.weight"), {E, 1, 1, 1});
        expect(bn(il, "post_attention_norm.weight"), {E, 1, 1, 1});
        ffn(il);
        expect(bn(il, "nextn.eh_proj.weight"), {2 * E, E, 1, 1});
        expect(bn(il, "nextn.enorm.weight"), {E, 1, 1, 1});
        expect(bn(il, "nextn.hnorm.weight"), {E, 1, 1, 1});
        opt(bn(il, "nextn.shared_head_norm.weight"), {E, 1, 1, 1});
    }
}

namespace {

// "nt:v,nt:v" items with 2 <= nt <= max_small_batch accepted by `ok`.
template <class Fn>
void parseNtList(std::string_view list, std::uint32_t def, Fn apply) {
    std::size_t p = 0;
    while (p < list.size()) {
        std::size_t e = list.find(',', p);
        if (e == std::string_view::npos) e = list.size();
        const std::string item(list.substr(p, e - p));
        p = e + 1;
        if (item.empty()) continue;
        const std::size_t c = item.find(':');
        const std::uint32_t nt = static_cast<std::uint32_t>(std::stoul(item.substr(0, c)));
        const std::uint32_t v = c == std::string::npos ? def : static_cast<std::uint32_t>(std::stoul(item.substr(c + 1)));
        if (nt >= 2 && nt <= max_small_batch) apply(nt, v);
    }
}

}  // namespace

void parseGemvR(Model& m, std::string_view list) {
    parseNtList(list, 1, [&](std::uint32_t nt, std::uint32_t r) {
        if (r == 1 || r == 2 || r == 4) m.tuneTable().gemv_r[nt] = static_cast<std::uint8_t>(r);
    });
}

void parseGemvW(Model& m, std::string_view list) {
    parseNtList(list, 0, [&](std::uint32_t nt, std::uint32_t v) {
        if (v < n_gemvw)
            for (auto& row : m.tuneTable().gemv_w) row[nt] = static_cast<std::uint8_t>(v);
    });
}

void parseGemvWHead(Model& m, std::string_view list) {
    parseNtList(list, 0, [&](std::uint32_t nt, std::uint32_t v) {
        if (v < n_gemvw) m.tuneTable().gemv_w_head[nt] = static_cast<std::uint8_t>(v);
    });
}

GemvR defaultGemvK(hip::Arch arch, bool moe) {
    const device::Profile& p = device::profile(arch);
    return moe ? p.gemvk_moe : p.gemvk_dense;
}

void parseGemvK(Model& m, std::string_view list) {
    if (list.empty()) return;  // '' = not set (as the other GEMV lists)
    GemvR t{};
    if (list != "off")
        parseNtList(list, ops::kGemvkAuto, [&](std::uint32_t nt, std::uint32_t v) {
            if (nt <= static_cast<std::uint32_t>(kernels::kGemvkMaxNt) && (v < static_cast<std::uint32_t>(kernels::kNGemvk) || v == ops::kGemvkAuto))
                t[nt] = static_cast<std::uint8_t>(v);
        });
    m.tuneTable().gemv_k = t;  // replaces the load's default row ("0" / "off": all 0)
}

std::optional<std::string> applyGemvKEnv(Model& m) {
    const auto env = whirl::config::snapshotOf(m);
    if (const auto& v = env->gemv_k) {
        parseGemvK(m, *v);
        return *v;
    }
    return std::nullopt;
}

void applyGemvEnv(Model& m) {
    const auto env = whirl::config::snapshotOf(m);  // the load's (arch025-N1)
    if (const auto& v = env->gemv_k) parseGemvK(m, *v);  // v0251-a6port
    if (const auto& v = env->gemv_r) parseGemvR(m, *v);
    if (const auto& v = env->gemv_w) parseGemvW(m, *v);
    if (const auto& v = env->gemv_wh) parseGemvWHead(m, *v);
}

// v0251-a3port: WHIRL_FDQ8S / _MIN (rules: model.h FdqEnv). The parse of feat026-fdq-p25 c15f51f (config.cpp fdqEnv),
// except that unset / "" now means the device default (-1) instead of off, and only the two ported slots exist.
FdqEnv fdqEnv(const whirl::config::EnvSnapshot& env) {
    FdqEnv r;
    if (const auto& s = env.fdq8s) {
        const char* v = s->c_str();
        if (*v != 0) {
            int slot = 0;
            for (std::size_t i = 0; i < kernels::kGemmFqNames.size() && slot == 0; ++i)
                if (std::strcmp(v, kernels::kGemmFqNames[i]) == 0) slot = static_cast<int>(i) + 1;
            if (slot == 0) {
                const int i = std::atoi(v);
                slot = i >= 1 && i <= static_cast<int>(kernels::kGemmFqNames.size()) ? i : 0;
            }
            r.fdq = slot;
        }
    }
    if (const auto& s = env.fdq8s_min)
        if (s->c_str()[0] != 0) r.fdq_min = static_cast<std::uint32_t>(std::strtoul(s->c_str(), nullptr, 10));
    return r;
}

// mtpDefaults: src/spec/policy.cpp (arch025-M4)

namespace {

// FIX-DFL (FR-DFL P2-1): the drafter forward (src/model/dflash.cpp) sizes its scratch, rings and kernel
// launches from the metadata (DFlashConfig), while WeightLoader::mat / vec upload whatever shape the file has
// and matmul writes w.nrows outputs per row. Any tensor that disagrees with the metadata would write past
// a scratch buffer or make a kernel read past a weight. So every tensor must have exactly the shape the
// metadata gives (like Config::validateTensors for the target), matrices a known type whose rows cut into
// whole blocks, vectors f32. Headers only: a mismatch is refused before anything is loaded and the caller
// keeps the MTP drafts (dflashIncompatible -> dflash::choose).
void validateDFlashTensors(const DFlashConfig& c, const gguf::File& f) {
    using u64 = std::uint64_t;
    using Shape = std::array<u64, 4>;
    auto bad = [](const std::string& what) { throw ModelError("DraftModelMismatch", what); };
    // block_count: at least one layer (dflashSetup reads layers[0]), at most kDFlashMaxLayers (the
    // official drafters have 5; a huge count would allocate rings for nothing)
    if (c.n_layer == 0 || c.n_layer > kDFlashMaxLayers)
        bad("block_count " + std::to_string(c.n_layer) + " (1.." + std::to_string(kDFlashMaxLayers) + " supported)");
    if (c.head_dim % 2 != 0) bad("head_dim " + std::to_string(c.head_dim) + " is odd (RoPE rotates pairs)");
    if (c.n_ff == 0) bad("feed_forward_length 0");
    auto fmt = [](const Shape& s) {
        std::uint32_t nd = 4;
        while (nd > 1 && s[nd - 1] == 1) --nd;
        std::string r = "[";
        for (std::uint32_t d = 0; d < nd; ++d) r += (d ? ", " : "") + std::to_string(s[d]);
        return r + "]";
    };
    auto shape = [&](const std::string& name, Shape want) -> const gguf::TensorInfo& {
        const gguf::TensorInfo* ti = f.tensor(name);
        if (!ti) bad("missing tensor " + name);
        const Shape got = {ti->ne[0], ti->ne[1], ti->ne[2], ti->ne[3]};
        if (got != want) bad(name + " is " + fmt(got) + ", expected " + fmt(want) + " from the drafter's metadata");
        return *ti;
    };
    auto mat = [&](const std::string& name, u64 ncols, u64 nrows) {
        const gguf::TensorInfo& ti = shape(name, {ncols, nrows, 1, 1});
        if (ti.nbytes() == 0) bad(name + ": type " + gguf::typeName(ti.type) + " with row length " + std::to_string(ncols));
    };
    auto vec = [&](const std::string& name, Shape want) {
        const gguf::TensorInfo& ti = shape(name, want);
        if (ti.type != GgmlType::f32) bad(name + ": type " + gguf::typeName(ti.type) + " (f32 expected)");
    };
    const u64 E = c.n_embd, HD = c.head_dim, QW = static_cast<u64>(c.n_head) * HD, KW = static_cast<u64>(c.n_head_kv) * HD;
    const u64 F = c.n_ff, K = c.conv_k, DS = 2 * K * (E / c.conv_group);
    // fc (shape checked by validate): the ingest splits it into n_target_layers column blocks of E values
    // (Model::dflashIngest: ptr + j * row_bytes / nl, ncols E), so each block must start on a whole quant
    // block; MXFP4 is refused: it is repacked per 256 values with one reference exponent per full row
    // (WeightLoader::uploadMx), which a column block does not have (FR-DFL P3-7; no MXFP4 drafter exists to test)
    if (const gguf::TensorInfo* fc = f.tensor("fc.weight")) {
        if (fc->type == GgmlType::mxfp4) bad("fc.weight is MXFP4 (the drafter splits fc into column blocks; use Q8_0 / f16 / f32)");
        const gguf::TypeTraits* tt = gguf::typeTraits(fc->type);
        if (!tt || fc->nbytes() == 0 || E % tt->block_size != 0)
            bad("fc.weight: type " + gguf::typeName(fc->type) + " cannot be split into column blocks of " + std::to_string(E));
    }
    vec("enc.output_norm.weight", {E, 1, 1, 1});
    vec("output_norm.weight", {E, 1, 1, 1});
    mat("selector_hidden.weight", E, c.sel_rank);
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
        auto n = [il](const char* s) { return "blk." + std::to_string(il) + "." + s; };
        vec(n("attn_norm.weight"), {E, 1, 1, 1});
        vec(n("ffn_norm.weight"), {E, 1, 1, 1});
        vec(n("attn_q_norm.weight"), {HD, 1, 1, 1});
        vec(n("attn_k_norm.weight"), {HD, 1, 1, 1});
        mat(n("attn_q.weight"), E, QW);
        mat(n("attn_k.weight"), E, KW);
        mat(n("attn_v.weight"), E, KW);
        mat(n("attn_output.weight"), QW, E);
        mat(n("ffn_gate.weight"), E, F);
        mat(n("ffn_up.weight"), E, F);
        mat(n("ffn_down.weight"), F, E);
        // dynamic convolution: projection rows = 2 sides x K taps x (E / group) channels (dflash_conv reads
        // dyn[t * ds + c / group + G (tap + K side)]; dflashSetup sizes dyn from layer 0), static kernels
        // [E][K][2] (base[(side K + tap) E + c])
        mat(n("attn_conv_proj.weight"), E, DS);
        mat(n("ffn_conv_proj.weight"), E, DS);
        vec(n("attn_conv_base"), {E, K, 2, 1});
        vec(n("ffn_conv_base"), {E, K, 2, 1});
    }
}

}  // namespace

DFlashConfig DFlashConfig::fromGguf(const gguf::File& f) {
    const std::string arch(f.getStringOr("general.architecture", ""));
    if (arch != "dflash") throw ModelError("UnsupportedArch", "draft model general.architecture = '" + arch + "' (expected dflash)");
    auto K = [&](const char* s) { return arch + "." + s; };
    auto u32 = [&](const char* s) { return static_cast<std::uint32_t>(f.getUint(K(s))); };
    auto u32or = [&](const char* s, std::uint64_t d) { return static_cast<std::uint32_t>(f.getUintOr(K(s), d)); };
    DFlashConfig c;
    c.n_layer = u32("block_count");
    c.n_embd = u32("embedding_length");
    c.n_head = u32("attention.head_count");
    c.n_head_kv = u32or("attention.head_count_kv", c.n_head);
    c.head_dim = u32or("attention.key_length", c.n_head ? c.n_embd / c.n_head : 0);
    c.n_ff = u32("feed_forward_length");
    c.block = u32or("block_size", 16);
    c.conv_k = u32or("conv_kernel_size", 0);
    c.conv_group = u32or("conv_group_size", 0);
    c.sel_rank = u32or("selector_rank", 0);
    c.sel_topk = u32or("selector_top_k", 0);
    c.window = u32or("attention.sliding_window", 0);
    c.rope_base = static_cast<float>(f.has(K("rope.freq_base")) ? f.getFloat(K("rope.freq_base")) : 10000.0);
    c.eps = static_cast<float>(f.getFloat(K("attention.layer_norm_rms_epsilon")));
    if (!f.has("tokenizer.ggml.mask_token_id")) throw ModelError("MissingKey", "tokenizer.ggml.mask_token_id");
    c.mask_id = static_cast<std::uint32_t>(f.getUint("tokenizer.ggml.mask_token_id"));
    if (!f.has(K("target_layers"))) throw ModelError("MissingKey", K("target_layers"));
    for (const std::int64_t v : f.intArray(K("target_layers"))) {
        if (v < 0) throw ModelError("BadKey", K("target_layers"));
        c.target_layers.push_back(static_cast<std::uint32_t>(v));
    }
    return c;
}

void DFlashConfig::validate(const Config& t, const gguf::File& f) const {
    auto bad = [](const std::string& what) { throw ModelError("DraftModelMismatch", what); };
    if (n_embd != t.n_embd) bad("hidden size " + std::to_string(n_embd) + " != target " + std::to_string(t.n_embd));
    if (target_layers.empty()) bad("no target layers");
    for (const std::uint32_t l : target_layers)
        if (l == 0 || l > t.n_layer) bad("target layer id " + std::to_string(l) + " outside 1.." + std::to_string(t.n_layer));
    if (sel_topk == 0 || sel_rank == 0) bad("not a DFlash2 drafter (no candidate selector)");
    if (block < 2 || block > 16) bad("block size " + std::to_string(block) + " (2..16 supported)");
    if (conv_k == 0 || conv_group == 0 || n_embd % conv_group != 0) bad("dynamic convolution parameters");
    if (n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim == 0) bad("attention heads");
    if (mask_id >= t.n_vocab) bad("mask token " + std::to_string(mask_id) + " >= vocabulary " + std::to_string(t.n_vocab));
    // kernel limits (kernels/dflash.hip): attention keys = context ring (the sliding window, 2048 without
    // one) + block, one thread per head dimension, the selector lattice has 32 x top-k threads per block
    const std::uint64_t keys = static_cast<std::uint64_t>(window > 0 ? window : 2048) + block;
    if (keys > static_cast<std::uint64_t>(kernels::kDFlashMaxKeys))
        bad("attention window " + std::to_string(window) + " + block " + std::to_string(block) + " = " + std::to_string(keys) +
            " keys > the drafter attention limit " + std::to_string(kernels::kDFlashMaxKeys));
    if (head_dim > 256) bad("head_dim " + std::to_string(head_dim) + " > 256 (one thread per dimension)");
    if (sel_topk > 16) bad("selector top-k " + std::to_string(sel_topk) + " > 16 (dflash_lattice: 32 x top-k threads <= 512)");
    validateDFlashTensors(*this, f);  // FIX-DFL (FR-DFL P2-1): every tensor's shape / type
    const gguf::TensorInfo* fc = f.tensor("fc.weight");
    if (!fc || fc->ne[0] != static_cast<std::uint64_t>(target_layers.size()) * n_embd || fc->ne[1] != n_embd)
        bad("fc.weight is not [" + std::to_string(target_layers.size() * n_embd) + ", " + std::to_string(n_embd) + "]");
    for (const char* name : {"selector_predecessor.weight", "selector_successor.weight"}) {
        const gguf::TensorInfo* sel = f.tensor(name);
        if (!sel || sel->ne[0] != sel_rank || sel->ne[1] != t.n_vocab)
            bad(std::string(name) + " is not [rank, target vocabulary " + std::to_string(t.n_vocab) + "]");
    }
    // FIX-K97 (FR-K97 P2-1): dflash_lattice decodes the two codebooks with one type flag (Q8_0 or f32) and one
    // row size, so any other type (f16, k-quants) would be read as f32 -> garbage lattice and reads past the
    // tensor. Require both to be f32 or both Q8_0 (same type, same shape -> same row bytes).
    const gguf::TensorInfo* sp = f.tensor("selector_predecessor.weight");
    const gguf::TensorInfo* ss = f.tensor("selector_successor.weight");
    auto cb_ok = [](GgmlType ty) { return ty == GgmlType::f32 || ty == GgmlType::q8_0; };
    if (!cb_ok(sp->type) || !cb_ok(ss->type) || sp->type != ss->type)
        bad("selector codebooks are " + gguf::typeName(sp->type) + " / " + gguf::typeName(ss->type) +
            "; the drafter lattice needs both f32 or both Q8_0");
}

std::string dflashIncompatible(const gguf::File& target, const gguf::File& draft) {
    try {
        const Config t = Config::fromGguf(target);
        DFlashConfig::fromGguf(draft).validate(t, draft);
    } catch (const std::exception& ex) {
        return ex.what();
    }
    return {};
}

// FR-DFL P3-2: --draft-model / WHIRL_DRAFT_MODEL that cannot be opened or parsed (a typo, a stale
// variable, a truncated download) is one more "no fitting drafter" case: the reason, the caller warns
// and keeps the MTP drafts (docs/usage.md), instead of the exception stopping whirl-server / whirl chat.
std::string dflashIncompatibleFile(const gguf::File& target, const std::string& draft_path, std::optional<gguf::File>* opened) {
    std::optional<gguf::File> df;
    try {
        df.emplace(gguf::File::open(draft_path));
    } catch (const std::exception& ex) {
        return std::string("cannot open the drafter: ") + ex.what();
    }
    std::string why = dflashIncompatible(target, *df);
    if (why.empty() && opened) *opened = std::move(df);
    return why;
}

}  // namespace whirl::qwen35
