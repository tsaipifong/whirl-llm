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
    // v0252-qwen4-fastdmx2: allocations before WeightLoader::finishDenseMx, the copies' block, placeholder count seen before it
    std::size_t allocs_before_finish = 0;
    std::vector<std::uint64_t> sizes;  // every allocation's bytes, in order
    q::DevPtr dmx_block = 0;
    std::uint64_t dmx_block_bytes = 0;
    std::uint32_t placeholders_before_finish = 0;
};

// dmx (v0252-qwen4-fastdmx round 2): WeightLoader::setDenseMx(true) with every MXFP4 kernel denseMxKernels asks for present
std::unique_ptr<Q4WeightRun> runQwen4Weights(const Qwen4Tiny& m, bool dmx = false) {
    static int fake = 0;
    auto r = std::make_unique<Q4WeightRun>();
    r->img = m.build();
    {
        const gguf::File f0 = gguf::File::parse(r->img);
        for (const gguf::TensorInfo& t : f0.tensors()) {
            const std::uint64_t at = f0.absOffset(t);
            for (std::uint64_t i = 0; i < t.nbytes(); ++i) r->img[static_cast<std::size_t>(at + i)] = wpat(t.name, i);
            // a Q8_0 tensor (v0252-qwen4-fastdmx tests): every block's f16 scale 0.0625 (finite), the int8 quants as patterned
            if (t.type == gguf::GgmlType::q8_0)
                for (std::uint64_t b = 0; b + 34 <= t.nbytes(); b += 34) {
                    r->img[static_cast<std::size_t>(at + b)] = 0x00;
                    r->img[static_cast<std::size_t>(at + b + 1)] = 0x2C;
                }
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
            k.gemv1[static_cast<std::size_t>(gguf::GgmlType::q8_0)] = &fake;
            if (dmx) {
                const std::size_t mx = static_cast<std::size_t>(gguf::GgmlType::mxfp4);
                k.gemv1[mx] = &fake;
                k.gemvq[mx] = &fake;
                k.dequant_f16[mx] = &fake;
                for (auto& nt : k.gemvq_nt) nt[mx] = &fake;
            }
            std::vector<std::uint8_t> staging(4096);
            q::WeightLoader::Device dev{[&R](std::uint64_t n) {
                                            R.bufs.push_back(whirl::device::DevBuf::alloc(R.nb, n));
                                            R.sizes.push_back(n);
                                            return R.bufs.back().get();
                                        },
                                        [](q::DevPtr d, const void* s, std::size_t n) { std::memcpy(reinterpret_cast<void*>(d), s, n); },
                                        &R.nb};
            q::WeightLoader ld(f, R.cfg, k, R.w, R.stats, dev, staging.data(), staging.size());
            R.w.layers.resize(R.cfg.n_layer);
            ld.setDenseMx(dmx);
            ld.embeddings(false);
            for (std::uint32_t il = 0; il < R.cfg.n_layer; ++il) ld.layer(il);
            ld.hcTrunk();
            ld.pleBlock();
            ld.qsaTrunk();
            // v0252-qwen4-fastdmx2: before the finish, a dense matrix's copy is a placeholder (no device memory yet)
            if (dmx)
                for (const q::Layer& L : R.w.layers)
                    if (L.gdn.out.sx != 0) R.placeholders_before_finish += (L.gdn.out.sx & q::WeightLoader::k_dmx_tag) != 0 ? 1 : 0;
            R.allocs_before_finish = R.bufs.size();
            ld.finishDenseMx();
            R.dmx_block = ld.denseMxBlock();
            R.dmx_block_bytes = ld.denseMxBlockBytes();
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

// v0252-qwen4-fastdmx round 2 (PLAN V1-174): the dense MXFP4 copies on a qwen4exp file in the C5 form (merged attn_qkv_gate,
// ssm_beta_alpha, down_inject; split attn q / k / v) with the dense matrices Q8_0. Switch on: every matrix keeps its Q8_0
// bytes exactly as with the switch off (the prefill GEMMs read them), and exactly the dense matrices with rows of 256k values
// get a copy whose rows and reference exponents are the host requant of the matching file rows (merged tensors' views too);
// hc up (rows of R = 32 values), the router and the f32 tensors get none. Switch off (as precise / balance, which never turn
// it on: testFastDenseMx): no copy anywhere. The GEMV-range rule (useShadow / shadowView) and the fit-check bytes too.
void testFastDenseMxCopies() {
    using GT = gguf::GgmlType;
    Qwen4Tiny m;
    m.m_qkv_gate = true;
    m.m_beta_alpha = true;
    m.m_attn_qkv = false;
    m.m_down_inject = true;
    m.makeTensors();
    for (const auto& [name, ne] : m.tensors) {
        const std::string g = q::denseMxGroup(name);
        if (g == name && g.rfind("output_hc_", 0) != 0) continue;
        if (q::denseMxDecide(name, GT::q8_0, 256, true) != q::DenseMx::not_dense && ne.size() >= 2 && ne[0] % 32 == 0)
            m.types[name] = static_cast<std::uint32_t>(GT::q8_0);
    }
    const std::unique_ptr<Q4WeightRun> on_p = runQwen4Weights(m, true), off_p = runQwen4Weights(m, false);
    const Q4WeightRun &on = *on_p, &off = *off_p;
    check(on.err.empty() && off.err.empty(), "fast dmx copies: binds with the switch on and off (" + on.err + " / " + off.err + ")");
    if (!on.err.empty() || !off.err.empty()) return;
    const gguf::File f = gguf::File::parse(on.img);
    // the bound dense matrices, each with its tensor name and first row
    struct B {
        std::string name;
        std::uint64_t r0;
        const q::Mat* on;
        const q::Mat* off;
    };
    std::vector<B> bs;
    const q::Config& c = on.cfg;
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
        const q::Layer &a = on.w.layers[il], &b = off.w.layers[il];
        const auto bn = [il](const char* s) { return q::WeightLoader::bn(il, s); };
        if (c.isAttn(il)) {
            bs.push_back({bn("attn_q.weight"), 0, &a.attn.q, &b.attn.q});
            bs.push_back({bn("attn_k.weight"), 0, &a.attn.k, &b.attn.k});
            bs.push_back({bn("attn_v.weight"), 0, &a.attn.v, &b.attn.v});
            bs.push_back({bn("attn_output.weight"), 0, &a.attn.o, &b.attn.o});
        } else {
            bs.push_back({bn("attn_qkv_gate.weight"), 0, &a.gdn.qkv, &b.gdn.qkv});
            bs.push_back({bn("attn_qkv_gate.weight"), c.convCh(), &a.gdn.gate, &b.gdn.gate});
            bs.push_back({bn("ssm_out.weight"), 0, &a.gdn.out, &b.gdn.out});
        }
        const q::HcLayerW &ha = on.w.hc_layers[il], &hb = off.w.hc_layers[il];
        bs.push_back({bn("hc_attn_down_inject.weight"), 0, &ha.attn.down_inject, &hb.attn.down_inject});
        bs.push_back({bn("hc_attn_up.weight"), 0, &ha.attn.up, &hb.attn.up});
        bs.push_back({bn("hc_ffn_down_inject.weight"), 0, &ha.ffn.down_inject, &hb.ffn.down_inject});
        bs.push_back({bn("hc_ffn_up.weight"), 0, &ha.ffn.up, &hb.ffn.up});
    }
    bs.push_back({"output_hc_down.weight", 0, &on.w.hc_head.down, &off.w.hc_head.down});
    bs.push_back({"output_hc_up.weight", 0, &on.w.hc_head.up, &off.w.hc_head.up});
    std::uint32_t with_copy = 0;
    for (const B& b : bs) {
        const gguf::TensorInfo* t = f.tensor(b.name);
        const std::string tag = "fast dmx copies: " + b.name + std::format(" rows from {}: ", b.r0);
        if (t == nullptr || b.on->ptr == 0 || b.off->ptr == 0) {
            check(false, tag + "bound");
            continue;
        }
        const std::uint64_t ncols = t->ne[0], rb = t->rowBytes(), nr = b.on->nrows;
        check(t->type == GT::q8_0 && b.on->ty == GT::q8_0 && b.on->row_bytes == rb && b.off->sx == 0 && b.off->sx_ref == 0, tag + "Q8_0, no copy when off");
        const std::uint8_t* src = on.img.data() + f.absOffset(*t) + b.r0 * rb;
        check(std::memcmp(reinterpret_cast<const void*>(b.on->ptr), src, static_cast<std::size_t>(nr * rb)) == 0 &&
                  std::memcmp(reinterpret_cast<const void*>(b.off->ptr), src, static_cast<std::size_t>(nr * rb)) == 0,
              tag + "Q8_0 bytes kept, on and off");
        const bool want = ncols % 256 == 0;
        check((b.on->sx != 0) == want && (b.on->sx_ref != 0) == want, tag + (want ? "has an MXFP4 copy" : "no copy (rows not 256k values)"));
        if (!want || b.on->sx == 0) continue;
        if (b.r0 == 0) with_copy += 1;
        const std::uint64_t mrb = q::mxShadowRowBytes(static_cast<std::uint32_t>(ncols));
        std::vector<std::uint8_t> gg(static_cast<std::size_t>(mrb)), out(static_cast<std::size_t>(mrb));
        bool same = true;
        for (std::uint64_t r = 0; r < nr && same; ++r) {
            std::uint64_t lossy = 0;
            whirl::kernels::quantizeQ80RowMxfp4(src + r * rb, gg.data(), static_cast<int>(ncols));
            const std::uint8_t e = whirl::kernels::repackMxfp4Row(gg.data(), out.data(), static_cast<int>(ncols), &lossy);
            same = std::memcmp(reinterpret_cast<const void*>(b.on->sx + r * mrb), out.data(), static_cast<std::size_t>(mrb)) == 0 &&
                   reinterpret_cast<const std::uint8_t*>(b.on->sx_ref)[r] == e;
        }
        check(same, tag + "copy rows and reference exponents = the host requant of the file rows");
        // the GEMV range reads the copy, anything larger the Q8_0
        const q::Mat sv = q::shadowView(*b.on);
        check(q::useShadow(*b.on, 1, 16) && q::useShadow(*b.on, 16, 16) && !q::useShadow(*b.on, 17, 16) && !q::useShadow(*b.on, 512, 16) &&
                  !q::useShadow(*b.off, 1, 16),
              tag + "useShadow: n 1..gv_max only, and only with a copy");
        check(sv.ty == GT::mxfp4 && sv.ptr == b.on->sx && sv.ref == b.on->sx_ref && sv.row_bytes == mrb && sv.nrows == nr && sv.ncols == ncols &&
                  sv.sx == 0,
              tag + "shadowView: the copy as an MXFP4 matrix");
    }
    check(with_copy > 0 && on.w.dense_mx_shadows > 0 && off.w.dense_mx_shadows == 0, "fast dmx copies: counted on, none off");
    check(on.stats.tensors == off.stats.tensors, std::format("fast dmx copies: the copies are not tensors of their own ({} / {})", on.stats.tensors, off.stats.tensors));
    // non-dense matrices: no copy (router f32, beta / alpha f32 here, the embedding / head f32 here)
    bool none = on.w.output.sx == 0 && on.w.tok_embd.sx == 0;
    for (const q::Layer& L : on.w.layers) none = none && L.gdn.beta.sx == 0 && L.gdn.alpha.sx == 0 && (!L.moe || (L.moe->router.sx == 0 && L.moe->down.sx == 0));
    check(none, "fast dmx copies: none on non-dense matrices");
    // fit check bytes: the MXFP4 bytes uploaded for the copies plus one reference byte per row (rows: the merged tensors once;
    // the runner loads no MTP block, so its tensors blk.<n_layer>.* are left out of the list here)
    std::vector<gguf::TensorInfo> loaded;
    const std::string mtp_prefix = std::format("blk.{}.", c.n_layer);
    for (const gguf::TensorInfo& t : f.tensors())
        if (!std::string(t.name).starts_with(mtp_prefix)) loaded.push_back(t);
    std::uint64_t rows = 0;
    for (const gguf::TensorInfo& t : loaded)
        if (q::denseMxDecide(std::string(t.name), t.type, t.ne[0], true) == q::DenseMx::convert) rows += t.rows();
    const std::size_t mx = static_cast<std::size_t>(GT::mxfp4);
    const std::uint64_t cb = q::denseMxCopyBytes(loaded, true);
    check(rows > 0 && cb == on.w.type_bytes[mx] - off.w.type_bytes[mx] + rows && q::denseMxCopyBytes(loaded, false) == 0,
          std::format("fast dmx copies: denseMxCopyBytes = the uploaded copies + reference bytes ({} vs {} + {})", cb,
                      on.w.type_bytes[mx] - off.w.type_bytes[mx], rows));
    // v0252-qwen4-fastdmx2 (round 3): the copies are uploaded after every weight into ONE allocation. With the switch on the
    // allocations before WeightLoader::finishDenseMx are exactly those of the switch off (same count, same sizes, same order:
    // the Q8_0 weights keep their layout), then one more, the copies' block; before the finish a copy is only a placeholder;
    // every bound copy (views of merged tensors too) and its reference bytes lie inside that block, and no Mat keeps a
    // placeholder. Off: no block, finishDenseMx a no-op.
    {
        check(on.placeholders_before_finish > 0, "fast dmx copies: before finishDenseMx a copy is a placeholder address");
        check(off.dmx_block == 0 && off.dmx_block_bytes == 0 && off.allocs_before_finish == off.sizes.size(), "fast dmx copies: off: no copies' block");
        const bool same_allocs = on.allocs_before_finish == off.sizes.size() &&
                                 std::equal(off.sizes.begin(), off.sizes.end(), on.sizes.begin(), on.sizes.begin() + static_cast<std::ptrdiff_t>(on.allocs_before_finish));
        check(same_allocs && on.sizes.size() == off.sizes.size() + 1 && on.dmx_block != 0 && on.sizes.back() == on.dmx_block_bytes,
              std::format("fast dmx copies: on = the off allocations ({} / {}) then one block of {} bytes", on.allocs_before_finish, off.sizes.size(),
                          on.dmx_block_bytes));
        const auto inBlock = [&](q::DevPtr p, std::uint64_t n) { return p >= on.dmx_block && p + n <= on.dmx_block + on.dmx_block_bytes; };
        bool inside = true, aligned = true;
        for (const B& b : bs) {
            if (b.on->sx == 0) continue;
            inside = inside && inBlock(b.on->sx, b.on->nrows * q::mxShadowRowBytes(b.on->ncols)) && inBlock(b.on->sx_ref, b.on->nrows);
            if (b.r0 == 0) aligned = aligned && (b.on->sx - on.dmx_block) % 256 == 0 && (b.on->sx_ref - on.dmx_block) % 256 == 0;
        }
        check(inside && aligned, "fast dmx copies: every copy and its reference bytes inside the block, each tensor's copy 256-byte aligned");
        std::uint32_t tagged = 0, with = 0;
        q::forEachMat(on.w, [&](const q::Mat& mm) {
            if (mm.sx == 0) return;
            with += 1;
            tagged += ((mm.sx | mm.sx_ref) & (q::WeightLoader::k_dmx_tag | q::WeightLoader::k_dmx_ref_tag)) != 0 ? 1 : 0;
        });
        check(with > 0 && tagged == 0, std::format("fast dmx copies: no placeholder left after the finish ({} of {})", tagged, with));
        // the gate view of attn_qkv_gate: its copy starts convCh() rows into the tensor's copy
        bool views = true;
        for (const q::Layer& L : on.w.layers)
            if (L.kind == q::LayerKind::gdn && L.gdn.qkv.sx != 0)
                views = views && L.gdn.gate.sx == L.gdn.qkv.sx + std::uint64_t(c.convCh()) * q::mxShadowRowBytes(L.gdn.qkv.ncols) &&
                        L.gdn.gate.sx_ref == L.gdn.qkv.sx_ref + c.convCh();
        check(views, "fast dmx copies: merged-tensor views point into the copy at their row offset");
    }
    // rowView / rowsContiguous / concatRows keep the copy with the rows
    {
        q::Mat a;
        a.ptr = 0x10000;
        a.ty = GT::q8_0;
        a.ncols = 256;
        a.nrows = 8;
        a.row_bytes = 272;
        a.sx = 0x80000;
        a.sx_ref = 0x90000;
        const q::Mat v0 = q::rowView(a, 0, 3), v1 = q::rowView(a, 3, 5);
        check(v1.ptr == a.ptr + 3 * 272 && v1.sx == a.sx + 3 * 136 && v1.sx_ref == a.sx_ref + 3 && v1.nrows == 5, "fast dmx copies: rowView moves the copy");
        check(q::rowsContiguous(v0, v1) && q::concatRows(v0, v1).sx == a.sx, "fast dmx copies: views of one tensor stay contiguous with their copies");
        q::Mat w1 = v1;
        w1.sx += 136;  // a copy that does not follow
        q::Mat w0 = v0;
        w0.sx = 0;  // one with, one without a copy
        check(!q::rowsContiguous(v0, w1) && !q::rowsContiguous(w0, v1), "fast dmx copies: copies that do not follow are not contiguous");
        q::Mat p0 = v0, p1 = v1;
        p0.sx = p0.sx_ref = p1.sx = p1.sx_ref = 0;
        check(q::rowsContiguous(p0, p1), "fast dmx copies: no copies: contiguous as before");
    }
}
