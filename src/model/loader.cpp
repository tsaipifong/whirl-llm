// Model::load (weights through WeightLoader, src/model/qwen35/weights.cpp since arch025-M1) and buffer / KV-pool /
// sequence management.
// SPDX-License-Identifier: Apache-2.0
// Reimplements the WHIRL Zig research prototype's model/qwen35.zig (Model.load, Loader, allocKvPool,
// setupSeqs, snapshots, requantMtpQ4, buildDraftHeadEx).

#include "config/env_snapshot.h"
#include "whirl/ops/matmul.h"  // v0252-qwen4-8sdfq8: ops::denseFq8Mode
#include "whirl/dump.h"
#include "whirl/model.h"
#include "whirl/kv_layout.h"
#include "model/qwen35/weight_loader.h"
#include "model/qwen35/qwen4_load.h"  // v0252-qwen4-load: the qwen4exp load decisions
#include "model/ngram/ple_source.h"  // v0252-qwen4-load: ngram::Table + TableSource (Context::ple_src)
#include "whirl/ple.h"
#include "device/backend.h"
#include "whirl/vram_limit.h"
#include "whirl/uma_mem.h"
#include "whirl/gdn_gate.h"  // v0252-qwen4-gdn: the DeltaNet output gate of qwen4exp

#include "whirl/common.h"

#include <algorithm>
#include <format>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

namespace whirl::qwen35 {

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;

inline i32 I(u64 v) { return static_cast<i32>(v); }

// v0252-qwen4-load: the qwen4exp n-gram table and its row source, kept by Model::ple_table (the source refers to the table)
struct PleTable {
    ngram::Table table;
    ngram::TableSource source;
    // v0252-qwen4-pleov: threads = host threads of a prefill's row fetch (WHIRL_PLE_THREADS through the env snapshot; unset = 8, 1 = one)
    PleTable(ngram::Table&& t, const ngram::HashParams& p, std::uint32_t threads) : table(std::move(t)), source(p, table, threads) {}
};

}  // namespace

// ---------------------------------------------------------------------------

Model::~Model() {
    // the release order of before arch024 S11 (graph, rpos, allocations in order, pinned embedding, stream);
    // the members would otherwise be destroyed in reverse declaration order
    decode_graph.reset();
    rpos_own.reset();
    for (device::DevBuf& b : allocations) b.reset();
    allocations.clear();
    embd_host.reset();
    stream_own.reset();
}

namespace {

std::string readWhole(const std::string& path) { return readFile(path); }

}  // namespace

namespace {
// arch025-N1: the reads of kvRequestFromEnv / resolveFdSplits on a snapshot (Model::load passes the load's)
// WHIRL_KV: nullopt when unset or "auto" (the mode decides), else the forced format
std::optional<KvFormat> kvRequestOf(const whirl::config::EnvSnapshot& env) {
    const auto& v = env.kv;
    if (!v || *v == "auto") return std::nullopt;
    if (const std::optional<KvFormat> k = kvFormatFromName(*v)) return k;
    throw std::invalid_argument("WHIRL_KV must be auto, f16, q8, q8h, q8v or q4 (got '" + *v + "')");
}

u32 fdSplitsOf(KvFormat kv, const whirl::config::EnvSnapshot& env) {
    u32 splits = kvIs4bit(kv) ? 256 : 64;
    if (const auto& v = env.fd_splits) {
        const unsigned long s = std::strtoul(v->c_str(), nullptr, 10);
        if (s >= 64 && s <= 256 && s % 64 == 0) splits = static_cast<u32>(s);
    }
    return splits;
}

}  // namespace

std::optional<KvFormat> kvRequestFromEnv() { return kvRequestOf(whirl::config::EnvSnapshot::capture()); }

u32 resolveFdSplits(KvFormat kv) { return fdSplitsOf(kv, whirl::config::EnvSnapshot::capture()); }

// bufferBytes: src/model/qwen35/scratch.cpp (arch025-M3, next to the allocation list it mirrors)

u64 kvBytesPerTokenCfg(const Config& cfg, bool has_mtp, KvFormat kv) {
    u64 layers = has_mtp ? 1 : 0;
    for (u32 i = 0; i < cfg.n_layer; ++i)
        if (cfg.isAttn(i)) layers += 1;
    const u64 e = static_cast<u64>(cfg.n_head_kv) * cfg.head_dim;
    return layers * kv::layerBytes(e, kv);  // whirl/kv_layout.h (arch024-S11c F-6)
}

LoadEstimate estimateLoad(const gguf::File& f, const Config& cfg, bool embd_on_host, bool no_mtp) {
    LoadEstimate r;
    const gguf::TensorInfo* emb = f.tensor("token_embd.weight");
    r.embd_on_host = embd_on_host && emb != nullptr && f.tensor("output.weight") != nullptr && emb->type != GgmlType::mxfp4;
    r.has_mtp = !no_mtp && cfg.n_nextn > 0 && f.tensor(WeightLoader::bn(cfg.n_layer, "nextn.eh_proj.weight")) != nullptr;
    const std::string nextn_prefix = "blk." + std::to_string(cfg.n_layer) + ".";  // the MTP block (skipped with no_mtp)
    static constexpr std::string_view mats[] = {"attn_q.weight",  "attn_k.weight",    "attn_v.weight",   "attn_output.weight",
                                                "attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight",
                                                "ssm_out.weight", "ffn_gate.weight",  "ffn_up.weight",   "ffn_down.weight",
                                                "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
    r.ffs = cfg.n_ff;
    for (const gguf::TensorInfo& t : f.tensors()) {
        if (r.embd_on_host && t.name == "token_embd.weight") continue;
        if (no_mtp && cfg.n_nextn > 0 && t.name.starts_with(nextn_prefix)) continue;
        r.weights += t.nbytes();
        if (t.type == GgmlType::bf16) r.weights += t.nbytes();  // v0252-qwen4-qsa (V1-159): uploaded widened to F32 (2x)
        if (t.type == GgmlType::mxfp4) r.weights += t.rows();  // per-row reference exponents
        // layer matrices of the main blocks (not the nextn block): scratch sizes
        if (t.n_dims != 2 || t.name.rfind("blk.", 0) != 0) continue;
        const std::size_t dot = t.name.find('.', 4);
        if (dot == std::string_view::npos || dot == 4) continue;
        u32 il = 0;
        bool num = true;
        for (std::size_t i = 4; i < dot; ++i) {
            num = num && t.name[i] >= '0' && t.name[i] <= '9';
            il = il * 10 + static_cast<u32>(t.name[i] - '0');
        }
        if (!num || il >= cfg.n_layer) continue;
        const std::string_view suffix = t.name.substr(dot + 1);
        bool is_mat = false;
        for (std::string_view mn : mats) is_mat = is_mat || suffix == mn;
        if (!is_mat) continue;
        r.ffs = std::max<u64>(r.ffs, std::max(t.ne[0], t.ne[1]));
        r.max_elems = std::max<u64>(r.max_elems, t.ne[0] * t.ne[1]);
    }
    for (u32 il = 0; il < cfg.n_layer; ++il)
        if (!cfg.isAttn(il))
            r.state += static_cast<u64>(cfg.d_conv - 1) * cfg.convCh() * 4 + static_cast<u64>(cfg.n_v_heads) * cfg.d_state * cfg.headV() * 4;
    r.kv_f16 = kvBytesPerTokenCfg(cfg, r.has_mtp, KvFormat::f16);
    r.kv_q8v = kvBytesPerTokenCfg(cfg, r.has_mtp, KvFormat::q8v);
    r.kv_q8h = kvBytesPerTokenCfg(cfg, r.has_mtp, KvFormat::q8h);
    r.kv_q4 = kvBytesPerTokenCfg(cfg, r.has_mtp, KvFormat::q4);
    return r;
}

u64 dflashWeightBytes(const gguf::File& draft) {
    u64 b = 0;
    for (const gguf::TensorInfo& t : draft.tensors()) b += t.nbytes() + (t.type == GgmlType::mxfp4 ? t.rows() : 0);
    return b;
}

std::unique_ptr<Model> Model::load(const gguf::File& f, u32 max_ctx_req, LoadStats& stats, const LoadOptions& opt) {
    auto mp = std::make_unique<Model>();
    Model& m = *mp;
    // arch025-N1: this load's WHIRL_* environment, the caller's (LoadOptions::env) or read here, before the first
    // read below; kept on the Model for loadOrTune / applyGemvEnv / the selftest checks
    m.env_snap = opt.env ? opt.env : std::make_shared<const whirl::config::EnvSnapshot>(whirl::config::EnvSnapshot::capture());
    const whirl::config::EnvSnapshot& env = *m.env_snap;
    // arch025-F7: the forward's research switches, once per load (were read by forward at every call / first call)
    {
        const whirl::config::ForwardEnv fe = whirl::config::forwardEnv(env);
        m.head_gemvx = fe.head_gemvx;
        m.prec_gemvh = fe.prec_gemvh;
        m.prec_gs = fe.prec_gs;
        // v0251-a3port: the gemmfq switches, once per load (read by Context::gemmFlags)
        const FdqEnv fq = fdqEnv(env);
        m.fdq = fq.fdq;
        m.fdq_min = fq.fdq_min;
        // v0252-pp2k2: the GEMM token-tail split switch (read by Context::gemmFlags)
        m.gemm_tail = whirl::config::gemmTailEnv(env);
        // v0252-qwen4-8sdfq8: the dense Q8_0 fused-dequant GEMM switch (-1 = the device default; read by Context::gemmFlags)
        m.dense_fq8 = whirl::ops::denseFq8Mode(env.dense_fq8 ? env.dense_fq8->c_str() : nullptr);
    }
    m.cfg = Config::fromGguf(f);
    const Config& cfg = m.cfg;
    // every tensor's type and shape against cfg, before any GPU allocation
    cfg.validateTensors(f);
    // v0252-qwen4-load (V1-165; was the v0252-w1 refusal): a qwen4exp file runs the hyper-connection trunk (forward/hc.cpp),
    // the PLE block (forward/ple.cpp) with the mode's n-gram table file, and the dense first version of QSA (forward/qsa.cpp).
    // Decided here, before any GPU work (src/model/qwen35/qwen4_load.h): the table file by mode, opened (mapped, never uploaded)
    // and checked; the context capped at qsa::denseLimit; no MTP block and no DFlash2 drafter (V1-163 adds the qwen4exp MTP).
    // Not in this tree: the sigmoid output gate of Qwen4's DeltaNet layers (branch v0252-qwen4-gdn, merged before V1-165).
    const bool q4 = q4load::active(cfg);
    std::string q4_note;
    std::shared_ptr<PleTable> q4_table;
    if (q4) {
        if (opt.no_mtp) throw ModelError("DraftUnsupported", q4load::dflashRefusal(cfg));
        if (ple::plePath(cfg)) {
            const ngram::Choice ch = q4load::tableChoice(opt.numerics, ngram::Files{opt.ngram, opt.ngram_fast});
            const ngram::HashParams hp = ngram::hashParamsOf(cfg.q4);
            try {
                q4_table = std::make_shared<PleTable>(ngram::Table::open(ch.path, hp), hp, ngram::parseThreads(env.ple_threads));
            } catch (const ngram::Error& e) {
                throw ModelError("NgramTable", e.what());
            } catch (const std::exception& e) {
                throw ModelError("NgramTable", ch.path + ": " + e.what());
            }
            q4load::tableCheck(ch, q4_table->table.info());
            if (!ch.note.empty()) q4_note += "note: " + ch.note + "\n";
            q4_note += std::format("n-gram table: {} ({}, {} rows, read from the file by rows)\n", ch.path,
                                   gguf::typeName(q4_table->table.info().type), q4_table->table.info().rows);
        }
        std::string cap_note;
        max_ctx_req = q4load::ctxCap(cfg, max_ctx_req, &cap_note, env.qsa_sparse && *env.qsa_sparse == "1");  // v0252-qwen4-sparse
        q4_note += cap_note;
    }
    // integrated GPU (Radeon 8060S): the weights, buffers and a minimal KV cache must fit the BIOS
    // carve-out, checked before the first device-memory call (a tiny carve-out makes the runtime fail
    // with hipError 719 in hipModuleLoadData; UMA-1). Discrete GPUs: umaMemory reads nothing else.
    if (hip::umaCheckOn()) {
        const hip::UmaMem u = hip::umaMemory(hip::getDevice());
        if (u.integrated && u.known) {
            const LoadEstimate est = estimateLoad(f, cfg, opt.embd_on_host, opt.no_mtp);  // v0252-qwen4-mtp: qwen4exp loads its MTP block too
            // the KV format this load will choose below (numerics::chooseKv, same inputs; the 8060S code
            // object has every KV kernel), not f16: a balance / fast load with an explicit --ctx was refused
            // although its q8 / q4 cache fits (REVIEW-022 F6)
            const std::optional<KvFormat> kvm_est = opt.kv_req ? opt.kv_req : kvRequestOf(env);
            // (WHIRL_DUMP_KV: one "D kv: site=loader.uma_est" line, arch025-S0a)
            // v0252-8sq4: the fallback's decision with the same inputs as the load below (UMA = the 8060S row)
            const bool q8h_moe_est = numerics::fastKvQ8hMoe(device::profile(device::k_uma_estimate_arch).fast_kv_q8h_moe_ctx, env.fast_kvq8h,
                                                            opt.dq_ctx != 0 ? opt.dq_ctx : max_ctx_req);
            const KvFormat kv_est = numerics::kvEstimate(numerics::KvEstSite::loader_uma, opt.numerics, cfg.moe, kvm_est, q8h_moe_est);
            hip::UmaNeed n;
            n.weights = est.weights;
            n.fixed = est.weights + est.state +
                      bufferBytes(cfg, std::clamp<u32>(opt.max_batch, 1, max_batch_limit), est.ffs, est.max_elems, fdSplitsOf(KvFormat::q4, env)) +
                      (256ull << 20);
            n.kv_per_token = est.kvPerToken(kv_est);
            n.min_tokens = std::max<u32>(max_ctx_req, 4096);
            n.want_tokens = n.min_tokens;
            if (const std::string why = hip::umaRefusal(u, n, hip::describeDevice(hip::getDevice()).name); !why.empty())
                throw ModelError("UmaTooSmall", why);
        }
    }
    std::string co_path = opt.code_object;
    if (co_path.empty()) {
        if (const auto& v = env.code_object) co_path = *v;
    }
    if (!co_path.empty()) {
        // development override: an external code object built from the kernel sources
        static std::string image;  // must outlive the module
        image = readWhole(co_path);
        const hip::DeviceInfo d = hip::describeDevice(hip::getDevice());
        m.module = hip::Module::loadData(image.data(), hip::archFor(d.gcn_arch));
    } else {
        m.module = hip::Module::loadEmbedded();
    }
    m.arch = m.module.arch();
    m.stream_own = device::StreamH::adopt(device::hipBackend(), hip::streamCreate());  // blocking, as before
    m.stream = m.stream_own.get();
    m.max_ctx = max_ctx_req;
    m.max_batch = std::clamp<u32>(opt.max_batch, 1, max_batch_limit);
    const std::optional<KvFormat> kvm = opt.kv_req ? opt.kv_req : kvRequestOf(env);
    m.kv_req = kvm;
    {
        // KV format: fixed per mode x model type (numerics::chooseKv, shared by CLI and server;
        // WHIRL_KV is a debug override). Decided once, here, before the kernel table is loaded,
        // and never switched afterwards (no fallback to a lower-precision format when it does
        // not fit: the context shrinks or the load stops, below / in the server).
        const kernels::Caps caps = kernels::Caps::probe(m.module);
        // the device row gives fast_q8h and (v0252-ornkv2) moe_q8: int8 KV on MoE models in balance, gfx1151 only
        const bool row_8060s = device::profile(m.arch).numerics_8060s;
        // v0252-8sq4 (fallback): fast MoE q8h from the row's context threshold / WHIRL_FAST_KVQ8H and this load's per-request
        // context (the server's dq_ctx, else max_ctx_req); inert where fast_q8h is false (chooseKv)
        const bool q8h_moe = numerics::fastKvQ8hMoe(device::profile(m.arch).fast_kv_q8h_moe_ctx, env.fast_kvq8h,
                                                    opt.dq_ctx != 0 ? opt.dq_ctx : max_ctx_req);
        const numerics::KvCaps kv_caps{caps.kv_q8h, caps.kv_q8v, caps.kv_q4, row_8060s, row_8060s, q8h_moe};
        m.kv_choice = dump::kv("loader.load", opt.numerics, cfg.moe, kv_caps, kvm,
                               numerics::chooseKv(opt.numerics, cfg.moe, kv_caps, kvm));  // (WHIRL_DUMP_KV)
        m.fixFormat(m.kv_choice.kv);  // the KV pool's format, fixed here once (arch025-M2: KvPool, read-only after)
        // an explicit KV format the code object has no kernels for (gfx1201: q4)
        if (!caps.supports(m.kv_fmt))
            throw ModelError("UnsupportedKvFormat", std::string(kvFormatName(m.kv_fmt)) +
                                                        " KV needs kernels this GPU does not have; use WHIRL_KV=f16, q8 or auto");
    }
    m.k = loadKernels(m.module, m.kv_fmt);
    // v0252-qwen4-gdn (whirl/gdn_gate.h): qwen4exp gates the DeltaNet output with sigmoid(z) - its twins replace the silu
    // entries here, once per load; qwen35 / qwen35moe (silu) leave the table untouched
    if (whirl::gdn_gate::gateOf(cfg) == whirl::gdn_gate::Gate::sigmoid) {
        if (!whirl::gdn_gate::sigmoidTwinsComplete(m.k))
            throw ModelError("UnsupportedArch", "qwen4exp: this code object has no sigmoid-gate DeltaNet kernels (gdn_sig.hip)");
        whirl::gdn_gate::applyTo(m.k, whirl::gdn_gate::Gate::sigmoid);
    }
    // v0252-f1arg3 (PLAN V1-63 / V1-64): the multi-block verify argmax twins (device::Profile::argmax_mb_dense / _moe,
    // WHIRL_ARGMAX_MB from this load's snapshot), once per load and before allocScratch places the workspace
    // (Context::allocCtl). v0252-b5 round 3 (PLAN V1-117): the default is the model class's row value in fast mode only
    m.setArgmaxMb(Model::argmaxMbMode(device::profile(m.arch), cfg.moe, opt.numerics.mode == numerics::Mode::fast, env.argmax_mb));
    // MXFP4 routed experts: process-level switches (as WHIRL_KV), read by CLI and server alike
    // per-model-type request (numerics::forModel; MoE balance = dense balance items since MODES-MXFP4)
    m.num_req = numerics::forModel(opt.numerics, cfg.moe);
    // fp8_prefill / moe_fp8 / moe_mxw / moe_wide / moe_rbf on every load (arch025-N2b-r2: numerics::loaderFlags, the rules
    // that were here and at the fp8_prefill line below before N2b; WHIRL_MOE_FP8 / _MXW / _WIDE / _RBF from this load's
    // snapshot). selftest / dflash-check run with these; loadOrTune's plan sets every flag again (WHIRL_FP8 there).
    applyLoadFlags(m);
    m.layers.resize(cfg.n_layer);
    m.kcache.assign(cfg.n_layer, 0);
    m.vcache.assign(cfg.n_layer, 0);
    m.kscale.assign(cfg.n_layer, 0);
    m.vscale.assign(cfg.n_layer, 0);
    m.state_tables.emplace_back(cfg.n_layer, 0);
    m.conv_state = std::span<DevPtr>(m.state_tables.back());
    m.state_tables.emplace_back(cfg.n_layer, 0);
    m.ssm_state = std::span<DevPtr>(m.state_tables.back());
    m.gemv_r = device::profile(m.arch).gemv_r;
    m.tuneTable().gemv_k = defaultGemvK(m.arch, cfg.moe);  // v0251-a6port: the 8060S gemvk row (WHIRL_GEMV_K replaces it)

    const std::size_t staging_len = 64u << 20;
    const device::PinnedBuf staging_buf = device::PinnedBuf::alloc(device::hipBackend(), staging_len);
    auto* staging = static_cast<std::uint8_t*>(staging_buf.get());
    // the weights' device side: this Model's allocation ledger (Model::alloc, freed in order by ~Model), hip::upload
    WeightLoader ld(f, cfg, m.k, m, stats,
                    WeightLoader::Device{[&m](u64 n) { return m.alloc(n); },
                                         [](DevPtr dst, const void* src, std::size_t n) { hip::upload(dst, src, n); },
                                         &device::hipBackend()},
                    staging, staging_len);

    const bool dmx_on = q4 && numerics::fastDenseMx(opt.numerics.mode, env.fastdmx, device::profile(m.arch).fast_dmx);
    // fit check before any weight is uploaded: weights + state + buffers against the
    // free VRAM (the simulated card's under WHIRL_VRAM_LIMIT_MB); a load that cannot fit
    // fails here with the sizes instead of an out-of-memory error part way through
    // (not on the UMA iGPU, gfx1151, unless a limit is set: its free VRAM does not bound what it can allocate)
    if (!device::profile(m.arch).uma_no_vram_fit_check || vram::limitBytes() != 0) {
        LoadEstimate est = estimateLoad(f, cfg, opt.embd_on_host, false);  // (v0252-qwen4-mtp: qwen4exp loads blk.<n_layer> MTP too)
        if (dmx_on) est.weights += denseMxCopyBytes(f.tensors(), ld.denseMxKernels());  // v0252-qwen4-fastdmx round 2: the MXFP4 copies
        const u64 buf = bufferBytes(cfg, m.max_batch, est.ffs, est.max_elems, fdSplitsOf(m.kv_fmt, env));
        const u64 need = est.weights + est.state + buf;
        const hip::MemInfo mi = hip::memInfo();
        if (need > mi.free) {
            const double g = 1024.0 * 1024.0 * 1024.0;
            const std::string lim = vram::limitNote();
            throw ModelError("VramLimit",
                             std::format("needs about {:.2f} GiB of VRAM (weights {:.2f} GiB + buffers for prefill batch {} {:.2f} GiB + state "
                                         "{:.2f} GiB), {:.2f} GiB free of {:.2f} GiB{}",
                                         need / g, est.weights / g, m.max_batch, buf / g, est.state / g, mi.free / g, mi.total / g,
                                         lim.empty() ? std::string() : " (" + lim + ")"));
        }
    }

    // v0252-qwen4-fastmx (PLAN V1-169): fast mode loads Q8_0 routed experts as MXFP4 (WHIRL_FAST_EXPMX=0: as in the file)
    ld.setExpertMx(numerics::fastExpertMx(opt.numerics.mode, env.fast_expmx));
    // v0252-qwen4-fastdmx (PLAN V1-174) round 2: fast mode on a qwen4exp file adds an MXFP4 copy to each dense Q8_0 matrix when
    // WHIRL_FASTDMX=1 or the card's default (device::Profile::fast_dmx) is on; =0 / precise / balance: as in the file (dmx_on is
    // decided before the fit check, which counts the copies)
    ld.setDenseMx(dmx_on);
    const auto t0 = std::chrono::steady_clock::now();
    ld.embeddings(opt.embd_on_host);

    for (u32 il = 0; il < cfg.n_layer; ++il) {
        ld.layer(il);
        // a DeltaNet layer's recurrent state, right after its weights (the allocation order of before arch025-M1)
        if (!cfg.isAttn(il)) {
            m.conv_state[il] = m.allocZero(static_cast<u64>(cfg.d_conv - 1) * cfg.convCh() * 4);
            m.ssm_state[il] = m.allocZero(static_cast<u64>(cfg.n_v_heads) * cfg.d_state * cfg.headV() * 4);
        }
    }
    // v0252-qwen4-load: the hyper-connection mixers, the PLE block and the QSA indexer weights; the table's row source
    if (q4) {
        ld.hcTrunk();
        if (ple::plePath(cfg)) ld.pleBlock();
        if (qsa::qsaPath(cfg)) ld.qsaTrunk();
        m.ple_table = q4_table;
        m.ple_src = q4_table ? &q4_table->source : nullptr;
    }
    // --draft dflash: no MTP block, unless the drafter could not run (no dflash_* kernels)
    m.mtp_skipped = opt.no_mtp && m.dflashMissingKernel().empty();
    // v0252-qwen4-mtp (PLAN V1-163): qwen4exp loads its MTP block too (WeightLoader::mtpBlock, the hyper-connection form)
    if (!m.mtp_skipped && cfg.n_nextn > 0 && f.tensor(WeightLoader::bn(cfg.n_layer, "nextn.eh_proj.weight")) != nullptr)
        m.mtp = ld.mtpBlock();
    // v0252-qwen4-mtppf: the note names WHIRL_MTP=0 (the CLI's and the server's switch, config/run_settings.h settings::mtp)
    if (q4) q4_note += q4load::mtpNote(m.mtp.has_value());
    // v0252-qwen4-fastdmx2 (PLAN V1-174 round 3): the dense MXFP4 copies in one allocation after every weight (the Q8_0
    // weights keep the allocations of a load with the switch off), before the scratch / KV buffers; a no-op when off
    ld.finishDenseMx();
    const auto t1 = std::chrono::steady_clock::now();
    stats.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::string expmx_note;
    if (const WeightLoader::ExpertMxStats& xs = ld.expertMxStats(); xs.tensors > 0)
        expmx_note = std::format("routed experts: {} Q8_0 tensors requantized to MXFP4 at load ({:.1f} -> {:.1f} MB, {:.0f} ms; fast item, "
                                 "WHIRL_FAST_EXPMX=0 keeps them Q8_0)\n",
                                 xs.tensors, static_cast<double>(xs.src_bytes) / 1e6, static_cast<double>(xs.mx_bytes) / 1e6, xs.ms);
    // v0252-qwen4-fastdmx round 2: one line - tensors with an MXFP4 copy (Q8_0 bytes kept, the copies' added VRAM, host time),
    // then per group with a copy / without (reason)
    if (const WeightLoader::DenseMxStats& ds = ld.denseMxStats(); !ds.groups.empty()) {
        std::string conv, kept;
        for (const auto& [g, v] : ds.groups) {
            std::string& o = v.why == DenseMx::convert ? conv : kept;
            o += std::format("{}{} x{} {:.1f} MB", o.empty() ? "" : ", ", g, v.n, static_cast<double>(v.bytes) / 1e6);
        }
        expmx_note += std::format("dense Q8_0 + MXFP4 copy at load (fast item: decode / verify GEMVs read the copy, prefill the Q8_0; "
                                  "WHIRL_FASTDMX=0: no copy): {} tensors {:.1f} MB Q8_0 kept + {:.1f} MB MXFP4 VRAM, {:.0f} ms "
                                  "[{}]; no copy [{}]\n",
                                  ds.conv.tensors, static_cast<double>(ds.conv.src_bytes) / 1e6, static_cast<double>(ds.conv.mx_bytes) / 1e6,
                                  ds.conv.ms, conv.empty() ? "none" : conv, kept.empty() ? "none" : kept);
    }

    // the prefill / decode buffers (qwen35::Scratch) and the sizing self-check: Model::allocScratch
    // (src/model/qwen35/scratch.cpp, arch025-M3; the block moved verbatim, same allocation order)
    // v0252-kvlong2 (O1): q8 / q8h / q4 size the prefill dequant copy for one sequence's keys (the server: its
    // per-request context in LoadOptions::dq_ctx; the CLI: max_ctx_req)
    // WHIRL_DQ_FULL=0: the FFN-sized copy (the plan before O1)
    const bool dq_full = !(env.dq_full && *env.dq_full == "0");
    m.allocScratch(fdSplitsOf(m.kv_fmt, env), !dq_full ? 0u : opt.dq_ctx != 0 ? opt.dq_ctx : max_ctx_req);
    m.w4a4_copy_room = opt.w4a4_copy_room;  // v0252-w4a4vram: read by numericsTarget (loadOrTune)
    // KV pool for max_ctx tokens, one sequence with an identity page table (the
    // server loads with max_ctx 0 and allocates its shared pool later). The format chosen above
    // must fit next to what the CLI still allocates (MTP snapshot sets for 8 drafts, the 2-bit
    // draft head) plus a 768 MiB margin: else the context shrinks when it was not given, or the
    // load stops (never a lower-precision format). WHIRL_KV (debug): no check, as before.
    if (max_ctx_req > 0) {
        if (!m.kv_choice.debug) {
            const hip::MemInfo mi = hip::memInfo();
            u64 n_gdn = 0;
            for (u32 i = 0; i < cfg.n_layer; ++i)
                if (m.ssm_state[i] != 0) n_gdn += 1;
            const u64 later = 8 * n_gdn * (m.convBytes() + m.ssmBytes()) + static_cast<u64>(cfg.n_vocab) * cfg.n_embd * 5 / 16 + (768ull << 20);
            const numerics::CtxFit cf = numerics::cliCtxFit(max_ctx_req, opt.ctx_explicit, opt.min_ctx, mi.free, later, m.kvBytesPerToken(), kv_page,
                                                            numerics::kvFitLabel(opt.numerics, cfg.moe, m.kv_choice.kv, device::profile(m.arch).numerics_8060s));
            if (cf.refuse) throw ModelError("KvDoesNotFit", cf.msg);
            if (cf.shrunk) {
                max_ctx_req = cf.ctx;
                m.max_ctx = cf.ctx;
                m.load_note = "warning: " + cf.msg + "\n";
            }
        }
        m.allocKvPool(max_ctx_req);
    }
    if (q4) m.load_note = q4_note + m.load_note;  // v0252-qwen4-load
    m.load_note = expmx_note + m.load_note;  // v0252-qwen4-fastmx
    if (q4) m.pleWarm();  // v0252-qwen4-pleov: the PLE state's host side now, not in the first prefill (WHIRL_PLE_WARM=1)
    hip::sync();
    return mp;
}

// (arch025-M2: kvBytesPerTokenFmt, kvName, kvLayers, allocKvPool, freeKvPool, mapPages, kvArgs, reset, setupSeqs,
// pendLayerBytes / pendSsmOff / pendPtr, selectSeq, restoreSeqSnapshot: src/model/qwen35/kv.cpp)

u64 Model::loadDrafter(const gguf::File& f, LoadStats& stats) {
    DFlashConfig dc = DFlashConfig::fromGguf(f);
    dc.validate(cfg, f);
    const std::size_t staging_len = 64u << 20;
    const device::PinnedBuf staging_buf = device::PinnedBuf::alloc(device::hipBackend(), staging_len);
    auto* staging = static_cast<std::uint8_t*>(staging_buf.get());
    const u64 bytes0 = stats.bytes;
    WeightLoader ld(f, cfg, k, *this, stats,
                    WeightLoader::Device{[this](u64 n) { return alloc(n); },
                                         [](DevPtr dst, const void* src, std::size_t n) { hip::upload(dst, src, n); },
                                         &device::hipBackend()},
                    staging, staging_len);
    auto d = ld.dflash(dc);
    hip::sync();
    d->bytes = stats.bytes - bytes0;
    dflash = std::move(d);
    return dflash->bytes;
}

void Model::enableCapture(u32 rows) {
    if (dflash) enableCaptureLayers(dflash->cfg.target_layers, rows);
}

void Model::enableCaptureLayers(std::span<const u32> layer_ids, u32 rows) {
    disableCapture();
    if (layer_ids.empty() || rows == 0) return;
    cap_slot.assign(cfg.n_layer + 1, -1);
    for (std::size_t j = 0; j < layer_ids.size(); ++j)
        if (layer_ids[j] <= cfg.n_layer) cap_slot[layer_ids[j]] = static_cast<i32>(j);
    cap_rows = std::min(rows, max_batch);
    cap_buf = allocZero(static_cast<u64>(layer_ids.size()) * cap_rows * cfg.n_embd * 4);
}

void Model::disableCapture() {
    if (cap_buf) freeAlloc(cap_buf);
    cap_buf = 0;
    cap_rows = 0;
    cap_n = 0;
    cap_slot.clear();
}

Mat Model::requantQ4k(const Mat& w) {
    // Q6_K (Q4_K_M files) or Q8_0 (e.g. the Swift MXFP4 files' MTP block)
    const hip::Function f = w.ty == GgmlType::q6_k ? k.requant_q6k_q4k : w.ty == GgmlType::q8_0 ? k.requant_q80_q4k : nullptr;
    if (f == nullptr || w.ncols % 256 != 0) return w;
    const u64 rb = w.ncols / 256 * 144;
    const DevPtr p = alloc(rb * w.nrows);
    hip::launch(f, {w.nrows, w.ncols / 256, 1}, {256, 1, 1}, 0, stream, w.ptr, w.row_bytes, p, rb);
    Mat r;
    r.ptr = p;
    r.ty = GgmlType::q4_k;
    r.ncols = w.ncols;
    r.nrows = w.nrows;
    r.row_bytes = rb;
    return r;
}

void Model::requantMtpQ4() {
    if (!mtp) return;
    MtpW& mw = *mtp;
    if (mw.moe) return;
    Mat* mats[] = {&mw.attn.q, &mw.attn.o, &mw.ffn_gate, &mw.ffn_up, &mw.ffn_down, &mw.eh_proj};
    for (Mat* w : mats) {
        const Mat nw = requantQ4k(*w);
        if (nw.ptr == w->ptr) continue;
        Mat tuned = nw;
        for (const Layer& L : layers)
            for (const MatList lm = layerMats(L); const Mat& lw : lm.slice())
                if (lw.ty == GgmlType::q4_k && lw.nrows == nw.nrows && lw.ncols == nw.ncols) tuned.tune = lw.tune;
        const DevPtr old = w->ptr;
        *w = tuned;
        hip::sync();
        freeAlloc(old);
    }
    hip::sync();
}

void Model::buildDraftHeadEx(DraftHeadKind kind) {
    // v0252-headq: with the fast Q4_K head copy in `output`, the draft head is built from the model's Q6_K head (head_q6_src),
    // exactly as without the copy; then the Q6_K head is no longer read by anything and is freed
    const Mat w = head_q6_src ? *head_q6_src : output;
    // v0252-qwen4-mtp: qwen4exp's Q8_0 output head gets a Q4_K draft head (drafts only: the verify reads `output`, so precise
    // output does not change; qwen35 / qwen35moe keep the rule below)
    if (mtp && mtp->q4 && w.ty == GgmlType::q8_0 && w.ncols % 256 == 0 && !draft_head && !draft_d2 && k.requant_q80_q4k != nullptr &&
        k.gemvq[static_cast<std::size_t>(GgmlType::q4_k)] != nullptr) {
        draft_head = requantQ4k(w);
        hip::sync();
        return;
    }
    if (w.ty != GgmlType::q6_k || w.ncols % 256 != 0 || draft_head || draft_d2) return;
    if (kind == DraftHeadKind::d2 && k.requant_q6k_d2 != nullptr && k.gemv_d2[0] != nullptr) {
        const DevPtr p = alloc(static_cast<u64>(w.ncols / 4 + w.ncols / 16) * w.nrows);
        hip::launch(k.requant_q6k_d2, {w.nrows, w.ncols / 256, 1}, {256, 1, 1}, 0, stream, w.ptr, w.row_bytes, p, I(w.ncols));
        hip::sync();
        draft_d2 = p;
    } else {
        draft_head = requantQ4k(w);
        hip::sync();
    }
    if (head_q6_src) {
        if (head_q6_src->ptr != tok_embd.ptr) freeAlloc(head_q6_src->ptr);
        head_q6_src.reset();
    }
}

bool Model::applyHeadq(std::string& log) {
    ops::HeadqProblem hp;
    hp.on = num_plan.on(numerics::Item::headq);
    hp.head_ty = output.ty;
    hp.ncols = output.ncols;
    hp.k_requant = k.requant_q6k_q4k != nullptr;
    hp.k_gemv_q4k = k.gemvq[static_cast<std::size_t>(GgmlType::q4_k)] != nullptr;
    if (!hp.on || head_q6_src) return false;
    if (ops::chooseHeadSrc(hp) != ops::HeadSrc::q4k_copy) {
        log += "  output head: headq requested, but this head has no Q4_K copy path (kept as " + std::string(gguf::typeName(output.ty)) + ")\n";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Mat q4 = requantQ4k(output);
    hip::sync();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    head_q6_src = output;
    output = q4;
    log += std::format("  output head: Q4_K copy of the Q6_K head for the decode / verify logits (fast item headq, WHIRL_HEADQ): {:.1f} MB, "
                       "requantized in {:.1f} ms; the Q6_K head ({:.1f} MB) is kept until the draft head is built from it\n",
                       static_cast<double>(ops::headQ4kBytes(output.nrows, output.ncols)) / 1e6, ms,
                       static_cast<double>(head_q6_src->row_bytes) * head_q6_src->nrows / 1e6);
    return true;
}

bool Model::setDraftVocab(std::span<const u32> vocab_ids) {
    if (!draft_d2 || k.copy_rows_map == nullptr || vocab_ids.empty() || vocab_ids.size() >= output.nrows) return false;
    const u32 n = static_cast<u32>(vocab_ids.size());
    const u64 rb = static_cast<u64>(output.ncols / 4 + output.ncols / 16);  // 2-bit codes + f16 scales per row
    const std::vector<i32> m(vocab_ids.begin(), vocab_ids.end());
    const DevPtr map = alloc(static_cast<u64>(n) * 4);
    hip::upload(map, m.data(), m.size() * 4);
    const DevPtr p = alloc(rb * n);
    hip::launch(k.copy_rows_map, {n, 1, 1}, {256, 1, 1}, 0, stream, *draft_d2, rb, p, map);
    hip::sync();
    freeAlloc(*draft_d2);
    draft_d2 = p;
    draft_rows = n;
    draft_map = map;
    return true;
}

// v0252-qwen4-prefill (PLAN V1-175): before this, the HC mixers' GEMMs (down_inject 260 x 8192, up 8192 x 256 on the C5 file)
// ran tune choice 0 at every batch (they are not in tuneMats); every choice computes the same bits (autotuneGemm), so tuning
// them changes only which kernel runs. WHIRL_HC_TUNE=0: none (the previous plan; the tune cache then needs no HC lines).
std::vector<Mat*> Model::hcTuneMats() {
    std::vector<Mat*> out;
    const auto env_p = whirl::config::snapshotOf(*this);  // the load's (arch025-N1)
    if (env_p->hc_tune && *env_p->hc_tune == "0") return out;
    auto mixer = [&out](HcMixW& w) {
        for (Mat* m : {&w.down, &w.down_inject, &w.inject, &w.up})
            if (m->ptr != 0) out.push_back(m);
    };
    for (HcLayerW& H : hc_layers) {
        mixer(H.attn);
        mixer(H.ffn);
    }
    if (mtp && mtp->q4) {
        mixer(mtp->hc.attn);
        mixer(mtp->hc.ffn);
    }
    return out;
}

std::vector<Mat*> Model::tuneMats(Layer& L) {
    std::vector<Mat*> out;
    if (L.kind == LayerKind::attn) {
        out = {&L.attn.q, &L.attn.k, &L.attn.v, &L.attn.o};
    } else {
        out = {&L.gdn.qkv, &L.gdn.gate, &L.gdn.beta, &L.gdn.alpha, &L.gdn.out};
    }
    out.push_back(&L.ffn_gate);
    out.push_back(&L.ffn_up);
    out.push_back(&L.ffn_down);
    return out;
}

}  // namespace whirl::qwen35
