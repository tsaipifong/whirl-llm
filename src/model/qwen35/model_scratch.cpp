// qwen35::Model::allocScratch: Model::load's prefill / decode buffer allocations (qwen35::Scratch, scratch.h), in
// this order; bufferBytes (scratch.cpp) is their pre-load estimate (keep in step). Moved verbatim from
// src/model/qwen35/scratch.cpp (arch025-lane2 N9 S2c): the model core, so scratch.cpp does not include the Model class.
// SPDX-License-Identifier: Apache-2.0

#include "model/qwen35/scratch.h"

#include "whirl/model.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace whirl::qwen35 {

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;

}  // namespace

void Model::allocScratch(u32 fd_splits_, u32 dq_ctx) {
    Model& m = *this;
    const Config& cfg = m.cfg;
    const u64 f4 = 4;
    const u64 B = m.max_batch;
    const u64 buffers_from = m.alloc_total;
    u64 max_elems = 0;
    m.x = m.alloc(B * cfg.n_embd * f4);
    m.h = m.alloc(B * cfg.n_embd * f4);
    m.qf = m.alloc(B * cfg.n_head * cfg.head_dim * 2 * f4);
    m.kv_k = m.alloc(B * cfg.n_head_kv * cfg.head_dim * f4);
    m.kv_v = m.alloc(B * cfg.n_head_kv * cfg.head_dim * f4);
    m.attn_out = m.alloc(B * cfg.n_head * cfg.head_dim * f4);
    m.qkv = m.alloc(B * cfg.convCh() * f4);
    m.conv_out = m.alloc(B * cfg.convCh() * f4);
    m.z = m.alloc(B * cfg.d_inner * f4);
    m.beta = m.alloc(B * cfg.n_v_heads * f4);
    m.alpha = m.alloc(B * cfg.n_v_heads * f4);
    m.ba_buf = m.alloc(B * 2 * cfg.n_v_heads * f4);
    m.gdn_out = m.alloc(B * cfg.d_inner * f4);
    // ffn_g / ffn_u double as autotune / bench scratch for every matrix
    u32 ffs = cfg.n_ff;
    for (const Layer& L : m.layers)
        for (const MatList lm = m.layerMats(L); const Mat& w : lm.slice()) ffs = std::max(ffs, std::max(w.nrows, w.ncols));
    m.ff_scratch = ffs;
    // q8 / q8h / q4 prefill attention: f16 copies of a sequence's K / V in ffn_g / ffn_u (Model::prefillAttn).
    // v0252-kvlong2 (O1, PLAN V1-137): sized for dq_ctx keys (qwen35::dqCopyPlan) when that fits next to what the load
    // still allocates, so a prompt past the FFN scratch (131072 keys on Ornith) keeps one dequant range and attn_kgk
    // instead of key ranges with attn_kgs; else the FFN-sized copy as before (one launch line says so). f16 KV
    // (precise) never takes this branch: dq_ctx is 0 for it and ffn_g / ffn_u keep B * ffs * 4.
    const bool dq_copy = kvQuant(m.kv_fmt) && !kvKf16(m.kv_fmt) && (kvIs4bit(m.kv_fmt) ? m.k.kv_dq_rows_r != nullptr : m.k.kv_dq_rows != nullptr);
    DqCopy dq = dqCopyPlan(cfg, m.max_batch, ffs, dq_copy ? dq_ctx : 0);
    if (dq.extra > 0) {
        u64 me = 0;
        for (const Layer& L : m.layers)
            for (const MatList lm = m.layerMats(L); const Mat& w : lm.slice()) me = std::max(me, static_cast<u64>(w.ncols) * w.nrows);
        const u64 est = bufferBytes(cfg, m.max_batch, ffs, me, fd_splits_), done = m.alloc_total - buffers_from;
        // still to come: the rest of these buffers and one sequence's KV for dq_ctx keys
        const u64 still = (est > done ? est - done : 0) + static_cast<u64>(dq_ctx) * m.kvBytesPerToken();
        const hip::MemInfo mi = hip::memInfo();
        const double mib = 1024.0 * 1024.0;
        if (dqCopyFits(dq.extra, mi.free, still)) {
            m.load_note += "prefill attention: the f16 copy of the " + std::string(kvFormatName(m.kv_fmt)) + " KV covers " + std::to_string(dq.rows) +
                           " keys (+" + std::to_string(static_cast<u64>(dq.extra / mib)) + " MiB)\n";
        } else {
            const DqCopy d0 = dqCopyPlan(cfg, m.max_batch, ffs, 0);
            m.load_note += "prefill attention: no VRAM for an f16 KV copy of " + std::to_string(dq.rows) + " keys (+" +
                           std::to_string(static_cast<u64>(dq.extra / mib)) + " MiB, " + std::to_string(static_cast<u64>(mi.free / mib)) +
                           " MiB free): keys past " + std::to_string(d0.rows) + " are walked in ranges (slower prefill)\n";
            dq = d0;
        }
    }
    m.ffn_g = m.alloc(dq.bytes_each);
    m.ffn_u = m.alloc(dq.bytes_each);
    m.logits = m.alloc(static_cast<u64>(max_verify_rows) * cfg.n_vocab * f4);
    m.hn = m.alloc(B * cfg.n_embd * f4);
    m.mtp_cat = m.alloc(B * 2 * cfg.n_embd * f4);
    m.mtp_h = m.alloc(static_cast<u64>(max_small_batch) * (cfg.q4.hc && cfg.q4.hc_count > 1 ? cfg.q4.hcWidth(cfg.n_embd) : u64{cfg.n_embd}) * f4);  // v0252-qwen4-mtp: qwen4exp's MTP reads the hc E residual
    m.mtp_ids = m.alloc(B * 4);
    m.ids = m.alloc(B * 4);
    m.host_ids.assign(static_cast<std::size_t>(2 * B), 0);
    m.pos_buf = m.alloc(B * 4);
    m.out_tok = m.allocCtl(ctl_words * 4);  // v0252-f1arg3: + the argmax workspace before it when the switch is on
    m.fd_splits = fd_splits_;
    const u64 n_split = m.fd_splits;
    m.part_ml = m.alloc(max_verify_rows * n_split * cfg.n_head * 2 * f4);
    m.part_acc = m.alloc(max_verify_rows * n_split * cfg.n_head * cfg.head_dim * f4);
    if (dq_copy) {
        // q8 / q8h / q4 prefill attention: f16 copies of a sequence's K / V in ffn_g / ffn_u (Model::prefillAttn); without
        // dq_ctx the same rows as before O1 (B * ffs * 4 / row bytes, whole 256-row pages)
        m.dq_rows = dq.rows;
        if (m.k.kv_dq_rows_r != nullptr) m.dq_st_ml = m.alloc(B * cfg.n_head * 2 * f4);
        // identity pages for every key position (the key ranges of attn_kgs index it by sequence position)
        std::vector<std::int32_t> id(std::max<u64>(m.dq_rows, kDqMaxKeys) / 256 + 1);
        for (std::size_t i = 0; i < id.size(); ++i) id[i] = static_cast<std::int32_t>(i);
        m.dq_ptab = m.alloc(id.size() * 4);
        hip::upload(m.dq_ptab, id.data(), id.size() * 4);
    }
    // KG-3: attn_prefill_wmma_s softmax state (also f16 KV, for WHIRL_ATTN_SEG key ranges)
    if (m.dq_st_ml == 0 && m.k.attn_pws != nullptr) m.dq_st_ml = m.alloc(B * cfg.n_head * 2 * f4);
    {
        for (const Layer& L : m.layers)
            for (const MatList lm = m.layerMats(L); const Mat& w : lm.slice()) max_elems = std::max(max_elems, static_cast<u64>(w.ncols) * w.nrows);
        m.w16 = m.alloc(max_elems * 2);
    }
    {
        const u64 n_chunks = (B + 63) / 64;
        const u64 heads = cfg.n_v_heads;
        m.gc_w = m.alloc(n_chunks * heads * 64 * 128 * 4);
        m.gc_u = m.alloc(n_chunks * heads * 64 * 128 * 4);
        m.gc_m = m.alloc(n_chunks * heads * 64 * 64 * 4);
        m.gc_w_bytes = n_chunks * heads * 64 * 128 * 4;
        m.gc_u_bytes = m.gc_w_bytes;
        m.gc_m_bytes = n_chunks * heads * 64 * 64 * 4;
        m.gc_g = m.alloc(n_chunks * heads * 64 * 4);
    }
    // widest decode matmul input: FFN, DeltaNet / attention output, MTP eh_proj
    const u64 in_max = std::max<u64>(std::max<u64>(cfg.n_ff, 2ull * cfg.n_embd), std::max<u64>(cfg.d_inner, static_cast<u64>(cfg.n_head) * cfg.head_dim));
    m.xq = m.alloc(max_verify_rows * in_max + 256);
    m.xd = m.alloc((max_verify_rows * in_max / 32 + 8) * 4);
    // v0252-qwen4-x16cap: the HC mixer's down / inject GEMM input (hc E) too (scratch.cpp x16Bytes). Sized for in_max only,
    // a 4096-row Qwen4 prefill's down GEMM conversion wrote 64 MiB into a 32 MiB x16, and the f16-xn norm (hc_xnh) / hc_dnr
    // split-K were skipped at 8k. No switch back to the old size (it would overrun); WHIRL_HC_XNH=0 / WHIRL_HC_DNR turn the
    // 8k paths off with this size.
    m.x16_bytes = x16Bytes(cfg, static_cast<std::uint32_t>(B));
    // one line on a hyper-connection model: the size and its growth over the in_max sizing
    if (const u64 old = B * std::max<u64>(in_max, cfg.n_embd) * 2; cfg.q4.hc && cfg.q4.hc_count > 1)
        std::fprintf(stderr, "whirl: x16 %llu MiB for %llu rows (HC width; in_max sizing %llu MiB, +%llu MiB)\n",
                     static_cast<unsigned long long>(m.x16_bytes >> 20), static_cast<unsigned long long>(B),
                     static_cast<unsigned long long>(old >> 20), static_cast<unsigned long long>((m.x16_bytes - old) >> 20));
    m.x16 = m.alloc(m.x16_bytes);
    // GDN prefill x16b (fp8 rows + f16 rows from one norm) must fit in x16 for any batch > 16
    if (B > 16 && m.x16bOff() + B * cfg.n_embd * 2 > m.x16_bytes) throw ModelError("X16bOverflow");
    m.sx8 = m.alloc(B * 4);
    // (fp8_prefill: applyLoadFlags in Model::load, arch025-N2b-r2; WHIRL_FP8 overrides in loadOrTune)
    if (cfg.moe) {
        const u64 Kx = cfg.n_expert_used;
        const u64 F = cfg.n_ff_exp;
        const u64 E = cfg.n_embd;
        m.moe_logits = m.alloc(B * cfg.n_expert * f4);
        m.moe_ids = m.allocZero(B * Kx * 4);
        m.moe_w = m.allocZero(B * Kx * f4);
        m.moe_sg = m.allocZero(B * f4);
        // verify batches up to max_verify_rows rows run on the decode experts (precise, and the
        // balance / fast wide verify)
        m.moe_g = m.alloc(max_verify_rows * Kx * F * f4);
        m.moe_u = m.alloc(max_verify_rows * Kx * F * f4);
        m.moe_xq = m.alloc(max_verify_rows * Kx * F + 256);
        m.moe_xd = m.alloc((max_verify_rows * Kx * F / 32 + 8) * 4);
        m.moe_ysh = m.allocZero(B * E * f4);
        m.moe_perm = m.alloc(B * Kx * 4);
        m.moe_inv = m.alloc(B * Kx * 4);
        m.moe_tiles = m.alloc((B * Kx / 32 + cfg.n_expert + 1) * 16);
        m.moe_ntiles = m.allocZero(16);
        m.moe_rcnt = m.moe_ntiles + 8;  // v0251-a11port: the fused router's counter (scratch.h: bytes 8..11, zeroed)
        m.moe_tiles64 = m.alloc((B * Kx / 64 + cfg.n_expert + 1) * 16);
        m.moe_ntiles64 = m.allocZero(16);
        m.moe_x16 = m.alloc(B * Kx * std::max(E, F) * 2);
        m.moe_yg = m.alloc(B * Kx * F * f4);
        m.moe_yu = m.alloc(B * Kx * F * f4);
        m.moe_yd = m.alloc(B * Kx * E * f4);
        m.moe_fix_clean = 0;  // v0252-8sdet round 4: a new moe_yd holds no known zeros
        m.moe_sx = m.alloc(B * Kx * f4);
    }
    // sizing self-check: the pre-load estimate (bufferBytes, the server's auto-shrink) must cover what was just
    // allocated; a shortfall means an allocation was added without updating the estimate
    // (+ the O1 copy's extra bytes when it was taken: bufferBytes is the batch-only estimate)
    if (const u64 used = m.alloc_total - buffers_from, est = bufferBytes(cfg, m.max_batch, ffs, max_elems, m.fd_splits) + dq.extra; used > est)
        m.load_note += "warning: the VRAM estimate for the prefill buffers (" + std::to_string(est >> 20) + " MiB) is below what was allocated (" +
                       std::to_string(used >> 20) + " MiB); please report\n";
}

}  // namespace whirl::qwen35
