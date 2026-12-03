// DSpine block drafter (tencent/Qwen3.8-27B-DSpine-b16, arch "dspine"): context ingest and one draft block on the GPU
// (v0252-dspine-p2, PLAN V1-151 U9; progress/dspine.PORT_SPEC.md 1.3 / 1.4).
// SPDX-License-Identifier: Apache-2.0
// The math follows tencent/dspine (Apache-2.0) dspine_mlx/dspine_mlx/model.py:42-265 (Qwen3 layers with block-causal
// attention over the context ring + the block), bridge.py:89-163 (the write after every layer) and propose.py:102-111,
// 191-246 (the refinement of the last write and the greedy serial chain); written from the formulas and the CPU
// transcription scratch/v0252_dspine/dspine_ref/ref_dspine.py, no code copied. The context ring, its ingest and trim are
// the DFlash2 drafter's (Model::drafterIngest / drafterTrim, src/model/dflash.cpp): the same fc + enc norm + per-layer
// K (k_norm, RoPE) / V math (PORT_SPEC 3.1).
//
// Wired in part 3 (v0252-dspine-p3, PLAN V1-151 U10): Model::loadDrafter binds a DSpine GGUF by its arch and every
// Model::dflash* entry point (src/model/dflash.cpp) dispatches here, so whirl chat / bench and whirl-server draft with DSpine
// through the DFlash2 loops (--draft dflash or --draft dspine). The context run (ring, ingest scratch, per-slot context) is
// Model::dfr, as for DFlash2; dsr holds the DSpine block and tail scratch.

#include "whirl/model.h"
#include "whirl/dflash_policy.h"
#include "whirl/dspine_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace whirl::qwen35 {

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;

inline hip::Dim3 D(u32 x, u32 y = 1, u32 z = 1) { return {x, y, z}; }
inline i32 I(u64 v) { return static_cast<i32>(v); }

}  // namespace

std::string Model::dspineMissingKernel() const {
    const std::pair<const char*, hip::Function> need[] = {
        {"dspine_read_norm", k.dspine_read_norm}, {"dspine_read_code", k.dspine_read_code}, {"dspine_message", k.dspine_message},
        {"dspine_finish", k.dspine_finish},       {"dspine_cand", k.dspine_cand},           {"dspine_gate_value", k.dspine_gate_value},
        {"dspine_refine", k.dspine_refine},       {"dspine_table", k.dspine_table},         {"dspine_chain", k.dspine_chain},
        {"dflash_attn_bc", k.dflash_attn_bc},     {"dflash_attn_long_bc", k.dflash_attn_long_bc}, {"dflash_topk", k.dflash_topk},
        {"rope_neox", k.rope_neox},               {"add_inplace", k.add_inplace},           {"silu_mul", k.silu_mul},
        {"rmsnorm", k.rmsnorm}};
    for (const auto& [name, f] : need)
        if (f == nullptr) return name;
    if (k.get_rows[static_cast<std::size_t>(tok_embd.ty) % n_types] == nullptr) return "get_rows (token embedding)";
    if (k.get_rows[static_cast<std::size_t>(output.ty) % n_types] == nullptr) return "get_rows (output head rows)";
    if (dspine && k.get_rows[static_cast<std::size_t>(dspine->codebook.ty) % n_types] == nullptr) return "get_rows (spine codebook)";
    return {};
}

void Model::dspineSetup(u32 slots, u32 ingest_rows, bool debug) {
    if (!dspine) throw ModelError("NoDraftModel", "dspineSetup before loadDSpine");
    if (const std::string miss = dspineMissingKernel(); !miss.empty()) throw ModelError("MissingKernel", miss + " (DSpine drafter kernels)");
    const DSpineConfig& c = dspine->cfg;
    auto r = std::make_unique<DSpineRun>();
    auto xr = std::make_unique<DFlashRun>();
    DFlashRun& x = *xr;
    x.ring = ::whirl::dflash::ringRows(c.window);
    x.block = c.block;
    x.ingest_rows = std::max<u32>(1, std::min(ingest_rows, x.ring));
    const u64 E = c.n_embd, B = c.block, P = B - 1, kvw = static_cast<u64>(c.n_head_kv) * c.head_dim;
    const u64 qw = static_cast<u64>(c.n_head) * c.head_dim, F = c.n_ff, V = output.nrows, C = c.code_size, R = c.rank, K = c.head_topk;
    const u64 NK = P * K, IR = x.ingest_rows, L = c.n_layer;
    x.ids = alloc(B * 4);
    x.pos = alloc(B * 4);
    x.ing_g = alloc(IR * E * 4);
    x.ing_k = alloc(IR * kvw * 4);
    x.ing_v = alloc(IR * kvw * 4);
    x.ing_pos = alloc(IR * 4);
    r->x = alloc(B * E * 4);
    r->xin = alloc(B * E * 4);
    r->h = alloc(B * E * 4);
    r->q = alloc(B * qw * 4);
    r->kb = alloc(B * kvw * 4);
    r->vb = alloc(B * kvw * 4);
    r->att = alloc(B * qw * 4);
    r->o = alloc(B * E * 4);
    r->g = alloc(B * F * 4);
    r->u = alloc(B * F * 4);
    r->nrm = alloc(B * E * 4);
    r->rms = alloc(B * 4);
    r->proj = alloc(B * C * 4);
    r->z = alloc(B * C * 4);
    r->anc = alloc(C * 4);
    r->packed = alloc(B * 3 * R * 4);
    r->msg = alloc(B * R * 4);
    r->delta = alloc(B * E * 4);
    r->raw = alloc(B * E * 4);
    r->logits = alloc(P * V * 4);
    r->ckey = alloc(P * K * 4);
    r->cval = alloc(P * K * 4);
    r->cand = alloc(P * K * 4);
    r->sid = alloc(P * K * 4);
    r->ecb = alloc(NK * C * 4);
    r->gv = alloc(NK * 2 * R * 4);
    r->mgv = alloc(NK * R * 4);
    r->dref = alloc(NK * E * 4);
    r->refn = alloc(NK * E * 4);
    r->hrows = alloc(NK * E * 4);
    r->table = alloc(NK * K * 4);
    r->out = alloc((1 + P) * 4);
    if (debug) {
        r->dbg_pre = allocZero(L * B * E * 4);
        r->dbg_rms = allocZero(L * B * 4);
        r->dbg_z = allocZero(L * B * C * 4);
        r->dbg_packed = allocZero(L * B * 3 * R * 4);
        r->dbg_msg = allocZero(L * B * R * 4);
        r->dbg_out = allocZero(L * B * E * 4);
        r->dbg_xin = allocZero(L * B * E * 4);
    }
    x.slots.resize(slots);
    for (DFlashSlotCtx& s : x.slots) {
        for (u32 l = 0; l < c.n_layer; ++l) {
            s.kc.push_back(allocZero(x.ring * kvw * 4));
            s.vc.push_back(allocZero(x.ring * kvw * 4));
        }
        s.cpos_h.assign(x.ring, -1);
        s.cpos = alloc(static_cast<u64>(x.ring) * 4);
        hip::upload(s.cpos, s.cpos_h.data(), s.cpos_h.size() * 4);
    }
    dfr = std::move(xr);
    dsr = std::move(r);
}

u64 Model::dspineSlotBytes() const {
    if (!dspine) return 0;
    const DSpineConfig& c = dspine->cfg;
    const u64 ring = ::whirl::dflash::ringRows(c.window), kvw = static_cast<u64>(c.n_head_kv) * c.head_dim;
    return static_cast<u64>(c.n_layer) * 2 * ring * kvw * 4 + ring * 4;
}

void Model::dspineIngest(u32 slot, DevPtr feats, u32 stride, u32 row0, u32 n, u32 pos0) {
    if (!dsr || !dfr || !dspine || slot >= dfr->slots.size() || n == 0) return;
    const DSpineConfig& c = dspine->cfg;
    DrafterIngestW w;
    w.fc = &dspine->fc;
    w.enc_norm = dspine->enc_norm;
    for (u32 l = 0; l < c.n_layer; ++l) {
        w.k.push_back(&dspine->layers[l].k);
        w.v.push_back(&dspine->layers[l].v);
        w.k_norm.push_back(dspine->layers[l].k_norm);
    }
    w.n_embd = c.n_embd;
    w.n_head_kv = c.n_head_kv;
    w.head_dim = c.head_dim;
    w.n_feat = static_cast<u32>(c.target_layers.size());
    w.rope_base = c.rope_base;
    w.eps = c.eps;
    drafterIngest(w, *dfr, slot, feats, stride, row0, n, pos0, false);
}

void Model::dspineTrim(u32 slot, u32 keep) {
    if (!dsr || !dfr) return;
    drafterTrim(*dfr, slot, keep);
}

std::vector<u32> Model::dspineDraft(u32 slot, u32 anchor, u32 pos, u32 width, float p_min, u32 n_min) {
    if (!dsr || !dfr || !dspine || slot >= dfr->slots.size()) return {};
    const DSpineConfig& c = dspine->cfg;
    DSpineRun& r = *dsr;
    DFlashRun& cx = *dfr;
    const DFlashSlotCtx& sc = cx.slots[slot];
    // block-causal + the shift-by-one write: the first width + 1 rows of a block do not depend on the later ones, so only
    // they run (whirl/dspine_policy.h blockRows)
    const u32 B = ::whirl::dspine::blockRows(width, cx.block);
    if (B < 2) return {};
    r.rows = B;
    const u32 P = B - 1, E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, kvw = nkv * hd, qw = nh * hd;
    const u32 F = c.n_ff, C = c.code_size, R = c.rank, K = c.head_topk, NK = P * K, L = c.n_layer, V = output.nrows;
    const float theta_scale = std::pow(c.rope_base, -2.0f / static_cast<float>(hd));
    const float code_scale = std::sqrt(static_cast<float>(C));  // sqrt(code_size) = 32 (bridge.py:119-128)
    auto mm = [&](const Mat& w, DevPtr in, DevPtr out, u32 n) {
        // n rows in pieces of at most max_batch (the tail's n K rows), row-major in / out of w.ncols / w.nrows floats
        for (u32 done = 0; done < n;) {
            const u32 m = std::min(n - done, std::max<u32>(1, max_batch));
            xq_src = 0;
            x16_src = 0;
            matmul(w, in + static_cast<u64>(done) * w.ncols * 4, out + static_cast<u64>(done) * w.nrows * 4, m, false);
            done += m;
        }
    };
    auto norm = [&](DevPtr in, DevPtr w, DevPtr out, u32 len, u32 count) {
        hip::launch(k.rmsnorm, D(count), D(256), 0, stream, in, w, out, I(len), I(len), I(len), c.eps);
    };
    auto rows = [&](const Mat& m, DevPtr ids, DevPtr out, u32 n, u32 ncols) {
        hip::launch(k.get_rows[static_cast<std::size_t>(m.ty) % n_types], D(8, n), D(128), 0, stream, m.ptr, m.row_bytes, ids, out, I(ncols));
    };
    auto dbgCopy = [&](DevPtr base, u32 l, DevPtr src, u64 row_floats) {
        if (base) hip::copyAsync(base + (static_cast<u64>(l) * cx.block) * row_floats * 4, src, static_cast<std::size_t>(B) * row_floats * 4, stream);
    };
    // block tokens and positions; the mask token's embedding is the target's row mask_id
    std::vector<i32> blk(B, static_cast<i32>(c.mask_id)), ph(B);
    blk[0] = static_cast<i32>(anchor);
    for (u32 t = 0; t < B; ++t) ph[t] = static_cast<i32>(pos + t);
    hip::streamSync(stream);
    hip::upload(cx.ids, blk.data(), blk.size() * 4);
    hip::upload(cx.pos, ph.data(), ph.size() * 4);
    rows(tok_embd, cx.ids, r.x, B, E);
    rows(dspine->codebook, cx.ids, r.anc, 1, C);  // the anchor's codebook row (ids[0]): row 0 of every layer's codes
    norm(r.x, dspine->layers[0].attn_norm, r.xin, E, B);
    // DSpine's window (8192) + block always exceeds dflash_attn's key bound: the chunked kernel, block-causal
    const auto& attn = cx.ring + B > static_cast<u32>(kernels::kDFlashAttnKeys) ? k.dflash_attn_long_bc : k.dflash_attn_bc;
    // v0252-dspine-p6: the tiled kernel (same arguments, its own grid / block) unless the head size or WHIRL_DSPINE_ATTN_OLD says no;
    // its prefetch form dflash_attn_tile_pf_bc (kt dfattn 20261203-2046, 8060S: 431 / 833 / 1622 us at fill 2048 / 4096 / 8192 vs
    // 543 / 1048 / 2032 for dflash_attn_tile_bc and 7270 / 13741 / 32904 for dflash_attn_long_bc; same output bits as tile_bc)
    const bool tile = ::whirl::dspine::tileAttn(static_cast<bool>(k.dflash_attn_tile_pf_bc), hd, dspine_attn_old);
    const auto& attn_k = tile ? k.dflash_attn_tile_pf_bc : attn;
    const auto attn_grid = tile ? D(nh, ::whirl::dspine::tileAttnRowBlocks(B)) : D(nh, B);
    const auto attn_block = tile ? D(256) : D(hd);
    for (u32 l = 0; l < L; ++l) {
        const DSpineLayerW& w = dspine->layers[l];
        // attention half: x_in (normed) -> q / k / v -> q_norm / k_norm, RoPE -> block-causal attention -> o -> residual
        mm(w.q, r.xin, r.q, B);
        mm(w.k, r.xin, r.kb, B);
        mm(w.v, r.xin, r.vb, B);
        norm(r.q, w.q_norm, r.q, hd, B * nh);
        norm(r.kb, w.k_norm, r.kb, hd, B * nkv);
        hip::launch(k.rope_neox, D(nh, B), D(64), 0, stream, r.q, cx.pos, I(hd), I(qw), I(hd), theta_scale);
        hip::launch(k.rope_neox, D(nkv, B), D(64), 0, stream, r.kb, cx.pos, I(hd), I(kvw), I(hd), theta_scale);
        hip::launch(attn_k, attn_grid, attn_block, 0, stream, r.q, r.kb, r.vb, sc.kc[l], sc.vc[l], sc.cpos, I(cx.ring), I(B), I(nh), I(nkv), I(hd),
                    I(pos), I(c.window), 1.0f / std::sqrt(static_cast<float>(hd)), r.att, 1);
        mm(w.o, r.att, r.o, B);
        hip::launch(k.add_inplace, D((B * E + 255) / 256), D(256), 0, stream, r.x, r.o, I(static_cast<u64>(B) * E));
        // FFN half: post-attention norm -> SwiGLU -> residual (x = the layer output, before the write)
        norm(r.x, w.ffn_norm, r.h, E, B);
        mm(w.gate, r.h, r.g, B);
        mm(w.up, r.h, r.u, B);
        hip::launch(k.silu_mul, D((B * F + 255) / 256), D(256), 0, stream, r.g, r.u, I(static_cast<u64>(B) * F));
        mm(w.down, r.g, r.o, B);
        hip::launch(k.add_inplace, D((B * E + 255) / 256), D(256), 0, stream, r.x, r.o, I(static_cast<u64>(B) * E));
        // the bridge write (bridge.py:89-163): read -> codes -> packed gates -> adjacent message -> write -> next norm
        dbgCopy(r.dbg_pre, l, r.x, E);
        hip::launch(k.dspine_read_norm, D(B), D(256), 0, stream, r.x, r.nrm, r.rms, I(E), c.spine_eps);
        mm(w.read, r.nrm, r.proj, B);
        hip::launch(k.dspine_read_code, D(B), D(256), 0, stream, r.proj, r.anc, r.z, I(C), code_scale, c.spine_eps);
        mm(dspine->gate_pack, r.z, r.packed, B);
        hip::launch(k.dspine_message, D((R + 255) / 256, B), D(256), 0, stream, r.packed, dspine->gate_bias, r.msg, I(R), I(B));
        mm(w.write, r.msg, r.delta, B);
        dbgCopy(r.dbg_rms, l, r.rms, 1);
        dbgCopy(r.dbg_z, l, r.z, C);
        dbgCopy(r.dbg_packed, l, r.packed, 3 * static_cast<u64>(R));
        dbgCopy(r.dbg_msg, l, r.msg, R);
        const bool last = l + 1 == L;
        const DevPtr next_w = last ? dspine->out_norm : dspine->layers[l + 1].attn_norm;
        const DevPtr stash = last ? r.raw : DevPtr{0};  // the last write's pre-write rows: the refinement redoes it
        hip::launch(k.dspine_finish, D(B), D(256), 0, stream, r.x, r.delta, r.rms, next_w, r.x, r.xin, stash, I(E), c.eps);
        dbgCopy(r.dbg_out, l, r.x, E);
        dbgCopy(r.dbg_xin, l, r.xin, E);
    }
    // the tail (propose.py:191-246): block rows 1 .. P (final-normed by the last write) -> target head -> top-K, ascending
    // ids -> the last write redone per predecessor candidate -> table -> greedy chain. rms / packed still hold the last
    // layer's values, raw its stash.
    const DevPtr e1 = r.xin + static_cast<u64>(E) * 4;
    mm(output, e1, r.logits, P);
    hip::launch(k.dflash_topk, D(P), D(1024), 0, stream, r.logits, I(V), I(V), I(K), r.ckey, r.cval);
    hip::launch(k.dspine_cand, D(1), D(64), 0, stream, r.ckey, I(P), I(K), static_cast<i32>(anchor), r.cand, r.sid);
    rows(dspine->codebook, r.sid, r.ecb, NK, C);
    Mat gp = dspine->gate_pack;  // rows R .. 3R = [G_p; A]
    gp.ptr += static_cast<u64>(R) * gp.row_bytes;
    gp.nrows = 2 * R;
    mm(gp, r.ecb, r.gv, NK);
    // dspine_gate_value(packed, gv, bias, m, ...): hip::launch does not type-check the order (DevPtr is uint64_t);
    // tools/gates/kernel_abi_check.py binds the names (v0252-dspine-p2tail: gv / bias were swapped here)
    hip::launch(k.dspine_gate_value, D((R + 255) / 256, NK), D(256), 0, stream, r.packed, r.gv, dspine->gate_bias, r.mgv, I(R), I(K), I(P),
                code_scale);
    mm(dspine->layers[L - 1].write, r.mgv, r.dref, NK);
    hip::launch(k.dspine_refine, D(NK), D(256), 0, stream, r.raw, r.rms, r.dref, dspine->out_norm, r.refn, I(E), I(K), I(P), c.eps);
    rows(output, r.cand, r.hrows, NK, E);
    hip::launch(k.dspine_table, D(NK), D(256), 0, stream, r.refn, r.hrows, r.table, I(E), I(K));
    hip::launch(k.dspine_chain, D(1), D(32), 0, stream, r.table, r.cand, I(P), I(K), p_min, static_cast<i32>(n_min), r.out);
    std::vector<i32> o(1 + P);
    hip::streamSync(stream);
    hip::download(o.data(), r.out, o.size() * 4);
    std::vector<u32> drafts;
    for (i32 i = 0; i < o[0]; ++i) drafts.push_back(static_cast<u32>(o[1 + i]));
    return drafts;
}

}  // namespace whirl::qwen35
