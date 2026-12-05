// v0252-qwen4-run1 (PLAN V1-165): qwen35::WeightLoader on a qwen4exp file, in Model::load's order (embeddings, every trunk
// layer, hcTrunk, pleBlock, qsaTrunk), on the CPU (NullBackend: host memory behind the device pointers, upload = memcpy).
// The first GPU load stopped at MissingTensor output_norm.weight: a qwen4exp file has no output_norm / attn_norm /
// post_attention_norm (the hyper-connection mixers carry the norms) and stores the merged forms attn_qkv_gate /
// ssm_beta_alpha (upstream create_merged, llama.cpp b12969 src/models/qwen4exp.cpp:241-287; the parts are row ranges:
// qkv then z, beta then alpha, :687-697 / :1120-1128). Each tensor gets its own byte pattern (wpat), so a view bound to
// the wrong rows shows. qwen35 / qwen35moe binding is pinned unchanged by testWeightBinding.
// Included by model_tests.cpp after qwen4_load_tests.inc (uses Qwen4Tiny, WeightRun, wpat, check).
// SPDX-License-Identifier: Apache-2.0

struct Q4WeightRun {
    whirl::device::NullBackend nb;  // destroyed last: owns every buffer below
    std::vector<whirl::device::DevBuf> bufs;
    q::Weights w;
    q::LoadStats stats;
    q::Config cfg;
    std::string err;
    std::vector<std::uint8_t> img;
};

std::unique_ptr<Q4WeightRun> runQwen4Weights(const Qwen4Tiny& m) {
    static int fake = 0;
    auto r = std::make_unique<Q4WeightRun>();
    r->img = m.build();
    {
        const gguf::File f0 = gguf::File::parse(r->img);
        for (const gguf::TensorInfo& t : f0.tensors()) {
            const std::uint64_t at = f0.absOffset(t);
            for (std::uint64_t i = 0; i < t.nbytes(); ++i) r->img[static_cast<std::size_t>(at + i)] = wpat(t.name, i);
        }
    }
    static int file_no = 0;
    const std::filesystem::path p = std::filesystem::temp_directory_path() / std::format("whirl_q4run1_weights_{}.gguf", file_no++);
    {
        std::ofstream o(p, std::ios::binary);
        o.write(reinterpret_cast<const char*>(r->img.data()), static_cast<std::streamsize>(r->img.size()));
    }
    {
        const gguf::File f = gguf::File::open(p.string());
        Q4WeightRun& R = *r;
        try {
            R.cfg = q::Config::fromGguf(f);
            R.cfg.validateTensors(f);
            q::Kernels k{};
            k.gemv1[static_cast<std::size_t>(gguf::GgmlType::f32)] = &fake;
            k.moe_gu[static_cast<std::size_t>(gguf::GgmlType::f32)] = &fake;
            std::vector<std::uint8_t> staging(4096);
            q::WeightLoader::Device dev{[&R](std::uint64_t n) {
                                            R.bufs.push_back(whirl::device::DevBuf::alloc(R.nb, n));
                                            return R.bufs.back().get();
                                        },
                                        [](q::DevPtr d, const void* s, std::size_t n) { std::memcpy(reinterpret_cast<void*>(d), s, n); },
                                        &R.nb};
            q::WeightLoader ld(f, R.cfg, k, R.w, R.stats, dev, staging.data(), staging.size());
            R.w.layers.resize(R.cfg.n_layer);
            ld.embeddings(false);
            for (std::uint32_t il = 0; il < R.cfg.n_layer; ++il) ld.layer(il);
            ld.hcTrunk();
            ld.pleBlock();
            ld.qsaTrunk();
        } catch (const q::ModelError& e) {
            R.err = e.what();
        }
    }
    std::error_code ec;
    std::filesystem::remove(p, ec);
    return r;
}

void testQwen4Weights() {
    // bytes [r0, r0 + n) rows of tensor `name` in the file image against the device bytes of a bound matrix
    const auto rowsEq = [](const Q4WeightRun& r, const std::string& name, std::uint64_t r0, const q::Mat& m) {
        const gguf::File f = gguf::File::parse(r.img);
        const gguf::TensorInfo* t = f.tensor(name);
        if (!t || m.ptr == 0) return false;
        const std::uint64_t rb = t->rowBytes();
        if (m.row_bytes != rb || m.ncols != t->ne[0] || (r0 + m.nrows) > t->rows()) return false;
        const std::uint8_t* want = r.img.data() + f.absOffset(*t) + r0 * rb;
        return std::memcmp(reinterpret_cast<const void*>(m.ptr), want, static_cast<std::size_t>(m.nrows * rb)) == 0;
    };
    struct Form {
        const char* tag;
        bool qkv_gate, beta_alpha, attn_qkv, down_inject;
    };
    const Form forms[] = {{"split", false, false, false, false}, {"merged", true, true, true, true}, {"C5 file form", true, true, false, true}};
    for (const Form& fm : forms) {
        Qwen4Tiny m;
        m.m_qkv_gate = fm.qkv_gate;
        m.m_beta_alpha = fm.beta_alpha;
        m.m_attn_qkv = fm.attn_qkv;
        m.m_down_inject = fm.down_inject;
        m.makeTensors();
        const std::unique_ptr<Q4WeightRun> rp = runQwen4Weights(m);
        const Q4WeightRun& r = *rp;
        const std::string tag = std::string("qwen4 weights (") + fm.tag + "): ";
        if (!r.err.empty()) std::printf("  %s%s\n", tag.c_str(), r.err.c_str());
        check(r.err.empty(), tag + "binds in Model::load's order (" + r.err + ")");
        if (!r.err.empty()) continue;
        const q::Config& c = r.cfg;
        // 1. no output_norm / attn_norm / post_attention_norm: left unbound (the mixers carry the norms)
        check(r.w.output_norm == 0, tag + "output_norm unbound");
        bool norms0 = true;
        for (const q::Layer& L : r.w.layers) norms0 = norms0 && L.attn_norm == 0 && L.post_norm == 0;
        check(norms0, tag + "attn_norm / post_norm unbound on every layer");
        check(rowsEq(r, "token_embd.weight", 0, r.w.tok_embd) && rowsEq(r, "output.weight", 0, r.w.output), tag + "token_embd / output bytes");
        // 2. the DeltaNet and attention projections: the merged tensor's row ranges, the split tensors as before
        const std::uint32_t CH = c.convCh(), DI = c.d_inner, NV = c.n_v_heads;
        const std::uint32_t QR = 2 * c.n_head * c.head_dim, KR = c.n_head_kv * c.head_dim;
        for (std::uint32_t il = 0; il < c.n_layer; ++il) {
            const q::Layer& L = r.w.layers[il];
            const auto bn = [il](const char* s) { return q::WeightLoader::bn(il, s); };
            const std::string lt = tag + std::format("blk.{} ", il);
            if (c.isAttn(il)) {
                check(L.kind == q::LayerKind::attn, lt + "attention layer");
                if (fm.attn_qkv)
                    check(L.attn.q.nrows == QR && L.attn.k.nrows == KR && L.attn.v.nrows == KR && rowsEq(r, bn("attn_qkv.weight"), 0, L.attn.q) &&
                              rowsEq(r, bn("attn_qkv.weight"), QR, L.attn.k) && rowsEq(r, bn("attn_qkv.weight"), QR + KR, L.attn.v),
                          lt + "attn_qkv rows: q, k, v");
                else
                    check(rowsEq(r, bn("attn_q.weight"), 0, L.attn.q) && rowsEq(r, bn("attn_k.weight"), 0, L.attn.k) &&
                              rowsEq(r, bn("attn_v.weight"), 0, L.attn.v),
                          lt + "attn_q / attn_k / attn_v");
                check(rowsEq(r, bn("attn_output.weight"), 0, L.attn.o), lt + "attn_output");
                check(r.w.qsa_layers.size() == c.n_layer && r.w.qsa_layers[il].q_proj.ptr != 0 && r.w.qsa_layers[il].k_norm != 0, lt + "indexer bound");
            } else {
                check(L.kind == q::LayerKind::gdn, lt + "DeltaNet layer");
                if (fm.qkv_gate)
                    check(L.gdn.qkv.nrows == CH && L.gdn.gate.nrows == DI && rowsEq(r, bn("attn_qkv_gate.weight"), 0, L.gdn.qkv) &&
                              rowsEq(r, bn("attn_qkv_gate.weight"), CH, L.gdn.gate),
                          lt + "attn_qkv_gate rows: qkv then z (gate)");
                else
                    check(rowsEq(r, bn("attn_qkv.weight"), 0, L.gdn.qkv) && rowsEq(r, bn("attn_gate.weight"), 0, L.gdn.gate), lt + "attn_qkv / attn_gate");
                if (fm.beta_alpha)
                    check(L.gdn.beta.nrows == NV && L.gdn.alpha.nrows == NV && rowsEq(r, bn("ssm_beta_alpha.weight"), 0, L.gdn.beta) &&
                              rowsEq(r, bn("ssm_beta_alpha.weight"), NV, L.gdn.alpha) && q::rowsContiguous(L.gdn.beta, L.gdn.alpha),
                          lt + "ssm_beta_alpha rows: beta then alpha (contiguous)");
                else
                    check(rowsEq(r, bn("ssm_beta.weight"), 0, L.gdn.beta) && rowsEq(r, bn("ssm_alpha.weight"), 0, L.gdn.alpha), lt + "ssm_beta / ssm_alpha");
                check(rowsEq(r, bn("ssm_out.weight"), 0, L.gdn.out) && L.gdn.conv != 0 && L.gdn.norm != 0, lt + "ssm_out / conv / norm");
            }
            check(L.moe.has_value() && rowsEq(r, bn("ffn_down_exps.weight"), 0, L.moe->down), lt + "MoE bound");
        }
        // 3. the hyper-connection, PLE and head mixer groups
        check(r.w.hc_layers.size() == c.n_layer && r.w.hc_layers[0].attn.up.ptr != 0 && r.w.hc_head.up.ptr != 0 && r.w.hc_head.norm != 0,
              tag + "hyper-connection mixers bound");
        check(r.w.ple_w.key.ptr != 0 && r.w.ple_w.conv != 0, tag + "PLE block bound");
    }
}
