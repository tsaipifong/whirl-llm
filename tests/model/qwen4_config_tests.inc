// v0252-qwen4-w1 (ADR-0028 amendment 1): the qwen4exp name inside the qwen35 family - Config::fromGguf reads and
// range-checks every qwen4exp metadata key, Config::validateTensors checks the Qwen4 tensor table (hyper-connections,
// QSA indexer, PLE n-gram layer, MTP block; merged and split tensor names). Host-only, on a synthetic GGUF image.
// Included by model_tests.cpp (uses its GgufImage helpers' byte writers, loadCheck and the check counters).
// SPDX-License-Identifier: Apache-2.0
//
// Upstream reference: llama.cpp src/models/qwen4exp.cpp load_arch_hparams / load_arch_tensors
// (progress\v0252-qwen4-w1.PRIOR_ART.md).

// A tiny qwen4exp model: 4 trunk layers (0..2 DeltaNet, 3 QSA attention) + 1 MTP block, hc 2 streams of 256,
// MoE 4 experts, PLE on layer 1 (3-grams, 2 heads per n-gram -> 4 heads x 64 = 256), all f32, zero payload.
struct Qwen4Tiny {
    bool moe = true;
    std::map<std::string, std::uint64_t> hp = {
        {"block_count", 5},
        {"nextn_predict_layers", 1},
        {"embedding_length", 256},
        {"attention.head_count", 2},
        {"attention.head_count_kv", 1},
        {"attention.key_length", 32},
        {"attention.value_length", 32},
        {"rope.dimension_count", 16},
        {"full_attention_interval", 4},
        {"ssm.conv_kernel", 4},
        {"ssm.state_size", 128},
        {"ssm.group_count", 1},
        {"ssm.time_step_rank", 2},
        {"ssm.inner_size", 256},
        {"expert_count", 4},
        {"expert_used_count", 2},
        {"expert_feed_forward_length", 256},
        {"expert_shared_feed_forward_length", 256},
        {"hyper_connection.count", 2},
        {"hyper_connection.low_rank", 32},
        {"attention.indexer.head_count", 2},
        {"attention.indexer.key_length", 32},
        {"attention.indexer.top_k", 8},
        {"ple.ngram_size", 3},
        {"ple.heads_per_ngram", 2},
        {"ple.conv_kernel", 4},
        {"ple.eos_token_id", 10},
        {"ple.image_token_id", 11},
        {"embedding_length_per_layer_input", 64},
    };
    // integer arrays: key -> (GGUF element type, values); 4 = u32, 6 = i32... (gguf ValueType ids: u32 4, i32 5, u64 10, i64 11, bool 7)
    struct Arr {
        std::uint32_t elem = 4;
        std::vector<std::uint64_t> v;
    };
    std::map<std::string, Arr> arrays = {
        {"attention.compress_ratios", {4, {0, 0, 0, 4, 4}}},
        {"ple.layers", {4, {1}}},
        {"ple.layer_multipliers", {11, {23703573157769ull, 20109073645365ull, 8052911324071ull}}},
        {"ple.head_offsets", {10, {0, 5, 10, 15}}},
        {"ple.head_vocab_sizes", {10, {5, 5, 5, 5}}},
    };
    std::uint64_t vocab = 16;
    std::map<std::string, std::vector<std::uint64_t>> tensors;
    std::map<std::string, std::uint32_t> types;  // default f32
    // tensor-name forms (upstream: merged names first, split as the fallback)
    bool m_attn_qkv = false, m_qkv_gate = false, m_beta_alpha = false, m_gate_up = false, m_down_inject = false;
    bool norm_1d = false;  // hc / PLE gammas stored flat [E * hc] (upstream TENSOR_ALLOW_RESHAPE)

    std::uint64_t H(const char* k) const { return hp.at(k); }

    void makeTensors() {
        tensors.clear();
        const std::uint64_t E = H("embedding_length"), HC = H("hyper_connection.count"), R = H("hyper_connection.low_rank");
        const std::uint64_t HCE = HC * E;
        const std::uint64_t HD = H("attention.key_length"), NH = H("attention.head_count"), NKV = H("attention.head_count_kv");
        const std::uint64_t DS = H("ssm.state_size"), NK = H("ssm.group_count"), NV = H("ssm.time_step_rank"), DI = H("ssm.inner_size");
        const std::uint64_t CH = 2 * NK * DS + DI;
        const std::uint64_t IH = H("attention.indexer.head_count"), ID = H("attention.indexer.key_length");
        const std::uint64_t n_all = H("block_count"), n_layer = n_all - H("nextn_predict_layers");
        auto bn = [](std::uint64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
        auto gam = [&](const std::string& name) {
            if (norm_1d)
                tensors[name] = {E * HC};
            else
                tensors[name] = {E, HC};
        };
        tensors["token_embd.weight"] = {E, vocab};
        tensors["output.weight"] = {E, vocab};
        gam("output_hc_norm.weight");
        tensors["output_hc_down.weight"] = {HCE, R};
        tensors["output_hc_up.weight"] = {R, HCE};
        auto block = [&](std::uint64_t l, bool attn) {
            for (const char* m : {"attn", "ffn"}) {
                const std::string p = std::string("hc_") + m;
                gam(bn(l, (p + "_norm.weight").c_str()));
                tensors[bn(l, (p + "_up.weight").c_str())] = {R, HCE};
                if (m_down_inject) {
                    tensors[bn(l, (p + "_down_inject.weight").c_str())] = {HCE, R + HC};
                } else {
                    tensors[bn(l, (p + "_down.weight").c_str())] = {HCE, R};
                    tensors[bn(l, (p + "_inject.weight").c_str())] = {HCE, HC};
                }
            }
            if (moe) {
                const std::uint64_t FE = H("expert_feed_forward_length"), NE = H("expert_count"), F = H("expert_shared_feed_forward_length");
                tensors[bn(l, "ffn_gate_shexp.weight")] = {E, F};
                tensors[bn(l, "ffn_up_shexp.weight")] = {E, F};
                tensors[bn(l, "ffn_down_shexp.weight")] = {F, E};
                tensors[bn(l, "ffn_gate_inp.weight")] = {E, NE};
                tensors[bn(l, "ffn_gate_inp_shexp.weight")] = {E};
                if (m_gate_up) {
                    tensors[bn(l, "ffn_gate_up_exps.weight")] = {E, 2 * FE, NE};
                } else {
                    tensors[bn(l, "ffn_gate_exps.weight")] = {E, FE, NE};
                    tensors[bn(l, "ffn_up_exps.weight")] = {E, FE, NE};
                }
                tensors[bn(l, "ffn_down_exps.weight")] = {FE, E, NE};
            } else {
                const std::uint64_t F = H("feed_forward_length");
                tensors[bn(l, "ffn_gate.weight")] = {E, F};
                tensors[bn(l, "ffn_up.weight")] = {E, F};
                tensors[bn(l, "ffn_down.weight")] = {F, E};
            }
            if (attn) {
                if (m_attn_qkv) {
                    tensors[bn(l, "attn_qkv.weight")] = {E, 2 * NH * HD + 2 * NKV * HD};
                } else {
                    tensors[bn(l, "attn_q.weight")] = {E, 2 * NH * HD};
                    tensors[bn(l, "attn_k.weight")] = {E, NKV * HD};
                    tensors[bn(l, "attn_v.weight")] = {E, NKV * HD};
                }
                tensors[bn(l, "attn_output.weight")] = {NH * HD, E};
                tensors[bn(l, "attn_q_norm.weight")] = {HD};
                tensors[bn(l, "attn_k_norm.weight")] = {HD};
                tensors[bn(l, "indexer.q_proj.weight")] = {E, IH * ID};
                tensors[bn(l, "indexer.k_proj.weight")] = {E, ID};
                tensors[bn(l, "indexer.q_norm.weight")] = {ID};
                tensors[bn(l, "indexer.k_norm.weight")] = {ID};
            } else {
                if (m_qkv_gate) {
                    tensors[bn(l, "attn_qkv_gate.weight")] = {E, CH + DI};
                } else {
                    tensors[bn(l, "attn_qkv.weight")] = {E, CH};
                    tensors[bn(l, "attn_gate.weight")] = {E, DI};
                }
                if (m_beta_alpha) {
                    tensors[bn(l, "ssm_beta_alpha.weight")] = {E, 2 * NV};
                } else {
                    tensors[bn(l, "ssm_beta.weight")] = {E, NV};
                    tensors[bn(l, "ssm_alpha.weight")] = {E, NV};
                }
                tensors[bn(l, "ssm_out.weight")] = {DI, E};
                tensors[bn(l, "ssm_conv1d.weight")] = {H("ssm.conv_kernel"), CH};
                tensors[bn(l, "ssm_dt.bias")] = {NV};
                tensors[bn(l, "ssm_a")] = {NV};
                tensors[bn(l, "ssm_norm.weight")] = {DI / NV};
            }
        };
        for (std::uint64_t l = 0; l < n_layer; ++l) block(l, (l + 1) % H("full_attention_interval") == 0);
        // PLE layer (arrays["ple.layers"][0], when present)
        if (const auto it = arrays.find("ple.layers"); it != arrays.end() && !it->second.v.empty()) {
            const std::uint64_t l = it->second.v[0];
            tensors[bn(l, "ple_key.weight")] = {E, HCE};
            tensors[bn(l, "ple_value.weight")] = {E, E};
            gam(bn(l, "ple_norm_key.weight"));
            gam(bn(l, "ple_norm_query.weight"));
            gam(bn(l, "ple_norm_conv.weight"));
            tensors[bn(l, "ple_conv1d.weight")] = {H("ple.conv_kernel"), HCE};
        }
        for (std::uint64_t l = n_layer; l < n_all; ++l) {
            block(l, true);
            tensors[bn(l, "nextn.eh_proj.weight")] = {2 * E, E};
            tensors[bn(l, "nextn.enorm.weight")] = {E};
            gam(bn(l, "nextn.hnorm.weight"));
            gam(bn(l, "nextn.hc_head_norm.weight"));
            tensors[bn(l, "nextn.hc_head_down.weight")] = {HCE, R};
            tensors[bn(l, "nextn.hc_head_up.weight")] = {R, HCE};
        }
    }

    Qwen4Tiny() { makeTensors(); }

    std::vector<std::uint8_t> build(const std::string& arch = "qwen4exp") const {
        GgufImage g;
        g.kvString("general.architecture", arch);
        for (const auto& [k, v] : hp) g.kvU32(arch + "." + k, static_cast<std::uint32_t>(v));
        for (const auto& [k, a] : arrays) {
            g.str(g.kv, arch + "." + k);
            g.u32(g.kv, 9);  // array
            g.u32(g.kv, a.elem);
            g.u64(g.kv, a.v.size());
            const bool wide = a.elem == 10 || a.elem == 11;
            for (std::uint64_t x : a.v) {
                if (a.elem == 7)
                    g.kv.push_back(static_cast<std::uint8_t>(x));
                else if (wide)
                    g.u64(g.kv, x);
                else
                    g.u32(g.kv, static_cast<std::uint32_t>(x));
            }
            ++g.n_kv;
        }
        g.kvF32(arch + ".rope.freq_base", 1e7f);
        g.kvF32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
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

void testQwen4Config() {
    // code + detail of Config::fromGguf + validateTensors on the image
    auto expect = [](const Qwen4Tiny& m, const char* code, const std::string& needle, const std::string& what) {
        std::string detail;
        const std::string got = loadCheck(m.build(), &detail);
        const bool ok = got == code && (needle.empty() || detail.find(needle) != std::string::npos);
        if (!ok) std::printf("  qwen4 %s: got '%s' (%s), want '%s' naming '%s'\n", what.c_str(), got.c_str(), detail.c_str(), code, needle.c_str());
        check(ok, ("qwen4 " + what).c_str());
    };
    // 1. the tiny file is accepted and every value lands in the config
    {
        const Qwen4Tiny m;
        expect(m, "", "", "tiny qwen4exp model accepted");
        const std::vector<std::uint8_t> img = m.build();
        const gguf::File f = gguf::File::parse(img);
        const q::Config c = q::Config::fromGguf(f);
        const q::Qwen4Config& k = c.q4;
        check(k.hc && k.qsa && k.ple && c.moe && c.n_layer == 4 && c.n_nextn == 1 && c.interval == 4, "qwen4 feature flags and trunk");
        check(std::string(c.archName()) == "qwen4exp", "qwen4 archName");
        check(k.hc_count == 2 && k.hc_rank == 32 && k.hcWidth(c.n_embd) == 512, "qwen4 hyper-connection values");
        check(k.idx_heads == 2 && k.idx_dim == 32 && k.idx_top_k == 8 && k.compress == 4, "qwen4 indexer values");
        check(k.ple_layer == 1 && k.ple_ngram == 3 && k.ple_heads_per_ngram == 2 && k.ple_heads == 4 && k.ple_dim == 64 && k.ple_conv == 4 &&
                  k.ple_eos == 10 && k.ple_image == 11 && k.ple_rows == 20,
              "qwen4 PLE values");
        check(k.ple_mult[0] == 23703573157769ull && k.ple_mult[2] == 8052911324071ull && k.ple_off[3] == 15 && k.ple_vocab[1] == 5,
              "qwen4 PLE hash constants (u64 / i64 arrays)");
        const q::Qwen4Names& n = k.merged;
        check(!n.attn_qkv && !n.gdn_qkv_gate && !n.gdn_beta_alpha && !n.gate_up_exps && !n.hc_down_inject, "qwen4 split names detected");
    }
    // 2. qwen35 / qwen35moe files are classified as before (no qwen4 flag, same name, the same UnsupportedArch text)
    for (bool moe : {false, true}) {
        const TinyModel t(moe);
        const std::vector<std::uint8_t> img = t.build();
        const gguf::File f = gguf::File::parse(img);
        const q::Config c = q::Config::fromGguf(f);
        c.validateTensors(f);
        check(!c.q4.hc && !c.q4.qsa && !c.q4.ple && c.q4.hc_count == 0 && std::string(c.archName()) == (moe ? "qwen35moe" : "qwen35"),
              moe ? "qwen4: qwen35moe file unchanged" : "qwen4: qwen35 file unchanged");
    }
    {
        GgufImage g;
        g.kvString("general.architecture", "qwen4");
        const std::vector<std::uint8_t> img = g.build();
        std::string detail;
        try {
            (void)q::Config::fromGguf(gguf::File::parse(img));
        } catch (const q::ModelError& e) {
            detail = e.what();
        }
        check(detail.find("general.architecture = 'qwen4' (WHIRL supports qwen35 and qwen35moe only)") != std::string::npos,
              "qwen4: UnsupportedArch text unchanged (qwen4exp not in the product table yet)");
        const whirl::model::ArchTable names(q::arch_names_table);
        check(whirl::model::supportedArchs(names) == "qwen35 and qwen35moe", "qwen4: the family's product names unchanged");
    }
    // 3. every required key: missing -> MissingKey naming it
    for (const char* key : {"hyper_connection.count", "hyper_connection.low_rank", "attention.indexer.head_count", "attention.indexer.key_length",
                            "attention.indexer.top_k", "ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel", "ple.eos_token_id",
                            "embedding_length_per_layer_input"}) {
        Qwen4Tiny m;
        m.hp.erase(key);
        expect(m, "MissingKey", std::string("qwen4exp.") + key, std::string("missing ") + key);
    }
    for (const char* key : {"attention.compress_ratios", "ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes"}) {
        Qwen4Tiny m;
        m.arrays.erase(key);
        expect(m, "MissingKey", std::string("qwen4exp.") + key, std::string("missing ") + key);
    }
    {
        Qwen4Tiny m;  // optional: image token falls back to EOS
        m.hp.erase("ple.image_token_id");
        const std::vector<std::uint8_t> img = m.build();
        const gguf::File f = gguf::File::parse(img);
        check(q::Config::fromGguf(f).q4.ple_image == 10, "qwen4 ple.image_token_id defaults to ple.eos_token_id");
    }
    {
        Qwen4Tiny m;  // no PLE group (an MTP-only file): accepted, PLE off, PLE tensors not required
        m.arrays.erase("ple.layers");
        for (const char* k : {"ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel", "ple.eos_token_id", "ple.image_token_id",
                              "embedding_length_per_layer_input"})
            m.hp.erase(k);
        for (const char* k : {"ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes"}) m.arrays.erase(k);
        m.makeTensors();
        expect(m, "", "", "file without the PLE group accepted");
        const std::vector<std::uint8_t> img = m.build();
        check(!q::Config::fromGguf(gguf::File::parse(img)).q4.ple, "qwen4 PLE off without ple.layers");
    }
    // 4. out-of-range values: UnsupportedConfig naming the key
    auto hpBad = [&](const char* key, std::uint64_t v, bool remake = false) {
        Qwen4Tiny m;
        m.hp[key] = v;
        if (remake) m.makeTensors();
        expect(m, "UnsupportedConfig", key, std::string(key) + " = " + std::to_string(v) + " rejected");
    };
    hpBad("hyper_connection.count", 1, true);
    hpBad("hyper_connection.count", 17, true);
    hpBad("hyper_connection.low_rank", 0, true);
    hpBad("attention.indexer.head_count", 0, true);
    hpBad("attention.indexer.head_count", 65, true);
    hpBad("attention.indexer.key_length", 0, true);
    hpBad("attention.indexer.key_length", 33, true);
    hpBad("attention.indexer.key_length", 512, true);
    hpBad("attention.indexer.top_k", 0);
    hpBad("attention.indexer.top_k", 6);  // not a multiple of the compress ratio 4
    hpBad("ple.ngram_size", 1);
    hpBad("ple.ngram_size", 9);
    hpBad("ple.heads_per_ngram", 0);
    hpBad("ple.heads_per_ngram", 40);  // (3 - 1) x 40 = 80 heads > 64
    hpBad("ple.conv_kernel", 0, true);
    hpBad("ple.conv_kernel", 17, true);
    hpBad("ple.eos_token_id", 16);  // == vocabulary
    hpBad("ple.image_token_id", 16);
    hpBad("embedding_length_per_layer_input", 32);  // 4 heads x 32 != embedding_length 256
    auto arrBad = [&](const char* key, Qwen4Tiny::Arr a, const std::string& what) {
        Qwen4Tiny m;
        m.arrays[key] = a;
        m.makeTensors();
        expect(m, "UnsupportedConfig", key, what + " rejected");
    };
    arrBad("attention.compress_ratios", {4, {0, 0, 0, 1, 1}}, "compress ratio 1");
    arrBad("attention.compress_ratios", {4, {0, 0, 0, 4, 8}}, "two compress ratios");
    arrBad("attention.compress_ratios", {4, {4, 0, 0, 4, 4}}, "compress ratio on a DeltaNet layer");
    arrBad("attention.compress_ratios", {4, {0, 0, 0, 0, 4}}, "attention layer without a compress ratio");
    arrBad("attention.compress_ratios", {4, {0, 0, 0, 4}}, "compress_ratios shorter than block_count");
    arrBad("attention.compress_ratios", {4, {0, 0, 0, 128, 128}}, "compress ratio 128");
    arrBad("ple.layers", {4, {1, 2}}, "two PLE layers");
    arrBad("ple.layers", {4, {3}}, "PLE on an attention layer");
    arrBad("ple.layers", {4, {4}}, "PLE on the MTP block");
    arrBad("ple.layers", {4, {9}}, "PLE layer out of range");
    arrBad("ple.layer_multipliers", {11, {1, 2}}, "too few multipliers");
    arrBad("ple.layer_multipliers", {11, {1, 0xFFFFFFFFFFFFFFFFull, 3}}, "negative multiplier");
    arrBad("ple.head_offsets", {10, {0, 5, 10}}, "too few head offsets");
    arrBad("ple.head_vocab_sizes", {10, {5, 5, 5}}, "too few head vocab sizes");
    arrBad("ple.head_vocab_sizes", {10, {5, 0, 5, 5}}, "zero head vocab size");
    arrBad("ple.head_offsets", {10, {0, 5, 10, 0x7FFFFFFFull}}, "head range past INT32_MAX");
    arrBad("ple.head_offsets", {10, {0, 5, 10, 0x100000000ull}}, "head offset past INT32_MAX");
    {
        Qwen4Tiny m;  // a float array is not an integer array
        m.arrays["ple.head_offsets"] = {6, {0, 0, 0, 0}};
        expect(m, "UnsupportedConfig", "ple.head_offsets", "ple.head_offsets of floats rejected");
    }
    // recurrent_layers: a periodic pattern is the interval; anything else is refused
    {
        Qwen4Tiny m;
        m.hp.erase("full_attention_interval");
        m.arrays["attention.recurrent_layers"] = {7, {1, 1, 1, 0, 0}};
        expect(m, "", "", "periodic recurrent_layers accepted");
        m.arrays["attention.recurrent_layers"] = {7, {1, 0, 0, 1, 0}};  // attention at 1 and 2: no single interval
        expect(m, "UnsupportedConfig", "attention.recurrent_layers", "non-periodic recurrent_layers rejected");
        m.arrays["attention.recurrent_layers"] = {7, {1, 1, 1, 0}};
        expect(m, "UnsupportedConfig", "attention.recurrent_layers", "short recurrent_layers rejected");
    }
    {
        Qwen4Tiny m;  // compress_ratios as one scalar for every attention layer (upstream get_key_or_arr)
        m.arrays.erase("attention.compress_ratios");
        m.hp["attention.compress_ratios"] = 4;
        expect(m, "", "", "scalar compress_ratios accepted");
        m.hp["attention.compress_ratios"] = 3;  // top_k 8 is not a multiple of 3
        expect(m, "UnsupportedConfig", "attention.indexer.top_k", "scalar compress_ratios not dividing top_k rejected");
    }
    // 5. tensor table: merged and split names, one form per file
    {
        Qwen4Tiny m;
        m.m_attn_qkv = m.m_qkv_gate = m.m_beta_alpha = m.m_gate_up = m.m_down_inject = true;
        m.makeTensors();
        expect(m, "", "", "merged tensor names accepted");
        const std::vector<std::uint8_t> img = m.build();
        const q::Qwen4Names n = q::Config::fromGguf(gguf::File::parse(img)).q4.merged;
        check(n.attn_qkv && n.gdn_qkv_gate && n.gdn_beta_alpha && n.gate_up_exps && n.hc_down_inject, "qwen4 merged names detected");
    }
    for (int which = 0; which < 5; ++which) {
        Qwen4Tiny m;  // each merged form alone
        (which == 0 ? m.m_attn_qkv : which == 1 ? m.m_qkv_gate : which == 2 ? m.m_beta_alpha : which == 3 ? m.m_gate_up : m.m_down_inject) = true;
        m.makeTensors();
        expect(m, "", "", "merged form " + std::to_string(which) + " accepted");
    }
    {
        Qwen4Tiny m;  // layer 0 merged, layer 1 split: one form per file
        m.m_qkv_gate = true;
        m.makeTensors();
        m.tensors.erase("blk.1.attn_qkv_gate.weight");
        m.tensors["blk.1.attn_qkv.weight"] = {256, 512};
        m.tensors["blk.1.attn_gate.weight"] = {256, 256};
        expect(m, "MissingTensor", "blk.1.attn_qkv_gate.weight", "mixed merged / split names rejected");
    }
    {
        Qwen4Tiny m;
        m.m_qkv_gate = true;
        m.makeTensors();
        m.tensors["blk.0.attn_qkv_gate.weight"] = {256, 512};  // merged width must be CH + DI
        expect(m, "UnsupportedTensorShape", "blk.0.attn_qkv_gate.weight", "merged attn_qkv_gate shape checked");
    }
    {
        Qwen4Tiny m;
        m.m_down_inject = true;
        m.makeTensors();
        m.tensors["blk.2.hc_ffn_down_inject.weight"] = {512, 32};  // R + hc expected
        expect(m, "UnsupportedTensorShape", "blk.2.hc_ffn_down_inject.weight", "merged hc down_inject shape checked");
    }
    // 6. the Qwen4 tensors themselves
    auto tBad = [&](const std::string& name, std::vector<std::uint64_t> ne, const char* code) {
        Qwen4Tiny m;
        if (ne.empty())
            m.tensors.erase(name);
        else
            m.tensors[name] = ne;
        expect(m, code, name, name + (ne.empty() ? " missing" : " bad shape") + " rejected");
    };
    tBad("output_hc_down.weight", {}, "MissingTensor");
    tBad("output_hc_up.weight", {512, 32}, "UnsupportedTensorShape");
    tBad("blk.0.hc_attn_norm.weight", {}, "MissingTensor");
    tBad("blk.0.hc_attn_inject.weight", {512, 3}, "UnsupportedTensorShape");
    tBad("blk.1.hc_ffn_up.weight", {}, "MissingTensor");
    tBad("blk.3.indexer.q_proj.weight", {}, "MissingTensor");
    tBad("blk.3.indexer.k_proj.weight", {256, 64}, "UnsupportedTensorShape");
    tBad("blk.3.indexer.k_norm.weight", {}, "MissingTensor");
    tBad("blk.1.ple_key.weight", {}, "MissingTensor");
    tBad("blk.1.ple_conv1d.weight", {3, 512}, "UnsupportedTensorShape");
    tBad("blk.1.ple_norm_conv.weight", {256, 3}, "UnsupportedTensorShape");
    tBad("blk.0.ffn_gate_inp_shexp.weight", {}, "MissingTensor");
    tBad("blk.4.nextn.hc_head_up.weight", {}, "MissingTensor");
    tBad("blk.4.nextn.hnorm.weight", {256}, "UnsupportedTensorShape");  // per stream: [E, hc]
    tBad("blk.4.indexer.q_proj.weight", {}, "MissingTensor");  // the MTP block is a QSA layer too
    tBad("per_layer_token_embd.weight", {64, 19}, "UnsupportedTensorShape");  // fewer rows than the head ranges
    tBad("per_layer_token_embd.weight", {32, 20}, "UnsupportedTensorShape");
    {
        Qwen4Tiny m;  // the n-gram table in the main file (upstream's split 2/2 layout) with spare rows
        m.tensors["per_layer_token_embd.weight"] = {64, 24};
        expect(m, "", "", "per_layer_token_embd in the main file accepted");
    }
    {
        Qwen4Tiny m;  // no output_norm in a qwen4exp file; flat [E * hc] gammas; BF16 indexer projections
        m.norm_1d = true;
        m.makeTensors();
        m.types["blk.3.indexer.q_proj.weight"] = 30;
        m.types["blk.3.indexer.k_proj.weight"] = 30;
        expect(m, "", "", "flat gammas and BF16 indexer accepted");
    }
    {
        Qwen4Tiny m;  // the MTP block is validated only when its eh_proj is there (as for qwen35)
        for (auto it = m.tensors.begin(); it != m.tensors.end();) it = it->first.rfind("blk.4.", 0) == 0 ? m.tensors.erase(it) : std::next(it);
        expect(m, "", "", "file without the MTP block tensors accepted");
    }
    {
        Qwen4Tiny m;  // a qwen35 tensor table under the qwen4exp name is refused (no hyper-connection tensors)
        TinyModel t(true);
        m.tensors = t.tensors;
        expect(m, "MissingTensor", "output_hc_norm.weight", "qwen35 tensor table under qwen4exp rejected");
    }
}
