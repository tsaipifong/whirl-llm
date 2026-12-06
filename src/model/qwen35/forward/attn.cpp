// Model forward, attention block (arch025-F2, moved from src/model/forward.cpp): the MTP draft attention
// (draftAttn, draft window OVH-C1), the gated full-attention sublayer attnBlock and the WMMA prefill attention.
// The kernel choices are in src/ops/attention.cpp (chooseAttnPrep / chooseAttnCore, arch025-F6; chooseAttnDecode /
// chooseAttnPrefill, K-3); here the problems are built and the plans launched.
// SPDX-License-Identifier: Apache-2.0

#include "../forward_internal.h"

#include <atomic>
#include <cstdio>

namespace whirl::qwen35 {

// Gated full-attention sublayer on h (already attn-normed) for n tokens at
// pos_buf, adding into x.
void Context::draftAttn(const AttnW& a, u32 n) {
    // restored on every exit, also when attnBlock throws (OVH-C1)
    ValueScope<std::int32_t> draft_win(attn_win, draftWindowArg(nf().draft_window, nf().draft_window_min));
    attnBlock(a, mtpKv(), n);
}

void Context::attnBlock(const AttnW& a, const KvLayer& lkv, u32 n) {
    if (attn_test_hook) attn_test_hook(attn_test_ctx, attn_win);
    const u32 hd = cfg.head_dim;
    const bool batched = bplan != nullptr || mtp_batch;
    const DevPtr kvb = batched ? kvbase_buf : 0;
    KvArgs kva = kvArgs(lkv, kvb, kv_off);
    kva.win = attn_win;  // 0 except for the MTP drafts (only attn_wsplit reads it)
    {
        const Mat ws[3] = {a.q, a.k, a.v};
        const DevPtr ys[3] = {qf, kv_k, kv_v};
        matmulGroup(ws, h, ys, n);
    }
    const float theta_scale = std::pow(cfg.rope_base, -2.0f / static_cast<float>(cfg.n_rot));
    if (!psegs.empty()) {
        // segmented prefill: each sequence's rows against its own cache region
        const float scale_s = 1.0f / std::sqrt(static_cast<float>(hd));
        for (const PRows& ps : psegs) {
            selectSeq(ps.seq);
            const KvArgs kvs = kvArgs(lkv, 0, kv_off);
            const u64 r0 = ps.r0;
            const DevPtr qf_s = qf + r0 * cfg.n_head * 2 * hd * 4;
            const DevPtr pos_s = pos_buf + r0 * 4;
            if (ops::chooseAttnPrepSegmented(mrope_on) == ops::AttnPrep::mrope) {
                const auto& sec = cfg.rope_sections;
                hip::launch(k.attn_prep_m, D(cfg.n_head + cfg.n_head_kv, ps.n), D(256), 0, stream, qf_s, kv_k + r0 * cfg.n_head_kv * hd * 4,
                            kv_v + r0 * cfg.n_head_kv * hd * 4, a.q_norm, a.k_norm, kvs, pos_s, I(cfg.n_head), I(cfg.n_head_kv), I(hd),
                            I(cfg.n_rot), theta_scale, cfg.eps, rpos_rows ? rpos_buf + r0 * 12 : u64(0), rdelta, I(sec[0]), I(sec[1]), I(sec[2]));
            } else
                hip::launch(k.attn_prep, D(cfg.n_head + cfg.n_head_kv, ps.n), D(256), 0, stream, qf_s, kv_k + r0 * cfg.n_head_kv * hd * 4,
                            kv_v + r0 * cfg.n_head_kv * hd * 4, a.q_norm, a.k_norm, kvs, pos_s, I(cfg.n_head), I(cfg.n_head_kv), I(hd), I(cfg.n_rot),
                            theta_scale, cfg.eps);
            prefillAttn(qf_s, kvs, attn_out + r0 * cfg.n_head * hd * 4, pos_s, ps.n, ps.pos0, scale_s);
        }
        xq_src = 0;
        x16_src = 0;
        mark(OpClass::attn);
        matmul(a.o, attn_out, x, n, true);
        return;
    }
    // (q8 KV: always the fused prep - it holds the quantizer and the rotation)
    const ops::AttnPrep prep = ops::chooseAttnPrep(mrope_on, hd, kvQuant(kv_fmt), nf().no_fuse, k);
    if (prep == ops::AttnPrep::mrope) {
        // vision: image prompt / decode after one: multi-section RoPE positions
        const auto& sec = cfg.rope_sections;
        hip::launch(k.attn_prep_m, D(cfg.n_head + cfg.n_head_kv, n), D(256), 0, stream, qf, kv_k, kv_v, a.q_norm, a.k_norm, kva, pos_buf,
                    I(cfg.n_head), I(cfg.n_head_kv), I(hd), I(cfg.n_rot), theta_scale, cfg.eps, rpos_rows ? rpos_buf : u64(0), rdelta,
                    I(sec[0]), I(sec[1]), I(sec[2]));
        xq_src = 0;
        x16_src = 0;
    } else if (prep == ops::AttnPrep::fused) {
        // q/k norm + RoPE + K/V store in one launch (same arithmetic)
        hip::launch(k.attn_prep, D(cfg.n_head + cfg.n_head_kv, n), D(256), 0, stream, qf, kv_k, kv_v, a.q_norm, a.k_norm, kva, pos_buf,
                    I(cfg.n_head), I(cfg.n_head_kv), I(hd), I(cfg.n_rot), theta_scale, cfg.eps);
        xq_src = 0;
        x16_src = 0;
    } else {
        rmsnorm(qf, a.q_norm, qf, hd, n * cfg.n_head, 2 * hd, 2 * hd);
        rmsnorm(kv_k, a.k_norm, kv_k, hd, n * cfg.n_head_kv, hd, hd);
        hip::launch(k.rope_neox, D(cfg.n_head, n), D(64), 0, stream, qf, pos_buf, I(2 * hd), I(2 * hd * cfg.n_head), I(cfg.n_rot), theta_scale);
        hip::launch(k.rope_neox, D(cfg.n_head_kv, n), D(64), 0, stream, kv_k, pos_buf, I(hd), I(hd * cfg.n_head_kv), I(cfg.n_rot), theta_scale);
        const u32 row = cfg.n_head_kv * hd;
        hip::launch(k.kv_store, D(n), D(256), 0, stream, kv_k, kv_v, kva, pos_buf, I(row));
    }
    if (attn_kv_only) {  // v0252-qwen4-mtppf: the MTP KV-only pass needs the stored K / V only (forward/hc.cpp mtpBodyHc)
        xq_src = 0;
        x16_src = 0;
        return;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const ops::AttnCore core = ops::chooseAttnCore(n, small_max, hd, nf().naive_attn);
    if (core == ops::AttnCore::decode) {
        // flash-decoding; grid.z = query (speculative verify), query t sees positions up to pos_buf[t]. The kernel,
        // its query groups, the split count and the combine come from ops::chooseAttnDecode (K-3).
        ops::AttnDecodeProblem ap;
        ap.n = n;
        ap.head_dim = hd;
        ap.n_head = cfg.n_head;
        ap.n_head_kv = cfg.n_head_kv;
        ap.max_ctx = max_ctx;
        ap.kv_q4 = kvIs4bit(kv_fmt);
        ap.kv_q8 = kv_fmt == KvFormat::q8 || kv_fmt == KvFormat::q8h;  // v0252-ws4r97b: the _q8 kernels' formats
        ap.rows_known = row_n == n;
        if (ap.rows_known) {
            ap.row_pos = std::span<const i32>(row_pos.data(), n);
            ap.row_base = std::span<const i32>(row_base.data(), n);
        }
        ap.win = kva.win;
        ap.rows_one_seq = !ap.rows_known && row_seq1 == n;  // v0252-e1s8 round 2: an E1 verify of one slot (context.h row_seq1)
        if (ap.rows_one_seq) {
            ap.pos0_lo = row0_lo;  // v0252-e1grp: row 0's position interval (context.h row0_lo / row0_hi)
            ap.pos0_hi = row0_hi;
        }
        ap.o_on_gemv = fused(n) && k.gemvq[ti(a.o.ty)] != nullptr && n <= gvMax();
        ops::AttnDecodeFlags af;
        af.attn_ws4 = nf().attn_ws4;
        af.attn_dq4 = nf().attn_dq4;
        af.dq4_dyn = nf().dq4_dyn;
        af.attn_wide = nf().attn_wide;
        af.fd_splits = fd_splits;
        af.dbg_flags = nf().dbg_flags;
        af.prec_dec = nf().prec_dec;
        // v0252-ws4r97b (PLAN V1-87 phase 2): WHIRL_ATTN_WS4R; default auto = device::Profile::attn_ws4r_q8 / _f16
        static_assert(ops::kAttnWs4rAuto == numerics::kAttnWs4rAuto, "attn_ws4r auto: one value in numerics and ops");
        af.attn_ws4r = nf().attn_ws4r;
        // v0252-l2split (PLAN V1-88): WHIRL_ATTN_LSPLIT; numerics plan: precise 0 (today's split), balance / fast auto =
        // device::Profile::attn_lsplit_blocks
        static_assert(ops::kAttnLsplitAuto == numerics::kAttnLsplitAuto, "attn_lsplit auto: one value in numerics and ops");
        af.attn_lsplit = nf().attn_lsplit;
        af.dq4_order = nf().dq4_order;        // v0252-8sq4 (F8 order: attn_dq4o; WHIRL_DQ4_ORDER)
        af.dq4_min_keys = nf().dq4_min_keys;  // v0252-8sq4 (F8 split; WHIRL_DQ4_MINKEYS)
        // v0252-8sq5 (PLAN V1-109): the q4 split count from the profile's measured table (fast auto; WHIRL_DQ4_SPLITS)
        static_assert(ops::kDq4SplitsAuto == numerics::kDq4SplitsAuto, "dq4_splits auto: one value in numerics and ops");
        af.dq4_splits = nf().dq4_splits;
        const ops::AttnDecodePlan pl = ops::chooseAttnDecode(ap, af, k, k.caps, device::profile(arch));
        if (pl.kind == ops::AttnDecodeKind::split)
            hip::launch(pl.f, pl.grid, pl.block, 0, stream, qf, kva, part_ml, part_acc, I(cfg.n_head), I(cfg.n_head_kv), I(hd), I(2 * hd), pos_buf,
                        scale, i32(1), gate);
        else
            hip::launch(pl.f, pl.grid, pl.block, 0, stream, qf, kva, part_ml, part_acc, I(cfg.n_head), I(cfg.n_head_kv), I(2 * hd), pos_buf, scale,
                        gate, pl.groups);
        if (pl.combine_q8) {
            // the o-projection's int8 input comes out of the combine
            hip::launch(k.attn_combine_q8, pl.combine_grid, pl.combine_block, 0, stream, part_ml, part_acc, qf, attn_out, I(cfg.n_head), I(hd),
                        I(2 * hd), I(pl.n_split), xq, xd);
            mark(OpClass::attn);
            xq_src = attn_out;
            xq_n = n;
            x16_src = 0;
            matmul(a.o, attn_out, x, n, true);
            return;
        }
        hip::launch(k.attn_combine, pl.combine_grid, pl.combine_block, 0, stream, part_ml, part_acc, qf, attn_out, I(cfg.n_head), I(hd), I(2 * hd),
                    I(pl.n_split));
    } else {
        if (core == ops::AttnCore::prefill) {
            prefillAttn(qf, kva, attn_out, pos_buf, n, fwd_pos0, scale);
        } else {
            if (scores == 0) scores = alloc(static_cast<u64>(max_batch) * cfg.n_head * max_ctx * 4);
            hip::launch(k.attn_decode, D(cfg.n_head, n), D(256), 0, stream, qf, kva, attn_out, scores, I(cfg.n_head), I(cfg.n_head_kv), I(hd),
                        I(2 * hd), I(max_ctx), pos_buf, scale);
        }
    }
    xq_src = 0;
    x16_src = 0;
    mark(OpClass::attn);
    matmul(a.o, attn_out, x, n, true);
}

// WMMA prefill attention of n queries at positions pos0 .. (keys 0 .. pos0 + n - 1): the launches (head ranges,
// key ranges, K / V dequant copies into ffn_g / ffn_u) come from ops::chooseAttnPrefill (K-3); here the KV
// arguments are built (the cache, or the copy whose row r0 is row 0 of the range).
void Context::prefillAttn(DevPtr q, const KvArgs& kva, DevPtr out, DevPtr pos, u32 n, u32 pos0, float scale) {
    ops::AttnPrefillProblem pp;
    pp.n = n;
    pp.pos0 = pos0;
    pp.head_dim = cfg.head_dim;
    pp.n_head = cfg.n_head;
    pp.n_head_kv = cfg.n_head_kv;
    pp.scale = scale;
    pp.kv_q8 = kvQuant(kv_fmt);
    pp.dq_rows = dq_rows;
    pp.dq_ptab = dq_ptab != 0;
    pp.dq_st_ml = dq_st_ml != 0;
    // v0252-attnlat: one K (= one V) array of the f16 cache, for attn_pfx's 4 GiB guard on the plain path (0 for q8 / q4 KV: not read there)
    pp.kv_bytes = pp.kv_q8 ? 0 : static_cast<u64>(pool_pages) * kv_page * cfg.n_head_kv * cfg.head_dim * 2;
    ops::AttnPrefillFlags pf;
    pf.attn_kg_on = nf().attn_kg_on;
    pf.attn_kx_on = nf().attn_kx_on;
    pf.attn_dqf_on = nf().attn_dqf_on;
    pf.attn_seg = nf().attn_seg;
    // v0252-c1port (C1): WHIRL_ATTN_KGVAR; v0252-c1acc: default auto on gfx1201 (ops::kAttnKgAuto), 0 on gfx1151
    static_assert(ops::kAttnKgVarAuto == numerics::kAttnKgVarAuto, "attn_kg_var auto: one value in numerics and ops");
    pf.attn_kg_var = nf().attn_kg_var;
    pf.attn_sx_on = nf().attn_sx;  // v0252-strixc2: balance-only gfx1151 prefill attention (numerics plan)
    pf.attn_sxn_on = nf().attn_sxn;  // v0252-attnsx: attn_sxn<NP> for attn_sx<NP> (same bits; the 8060S default, WHIRL_ATTN_SXN=0 = attn_sx)
    pf.attn_sxn_kv_max = device::profile(arch).attn_sxn_kv_max;  // v0252-attnsx round 10: only chunks with pos0 + n <= this (8060S 40960)
    pf.attn_i4qk_on = nf().attn_i4qk;  // v0252-8sfp: fast-only gfx1151 int4 Q.K^T prefill attention (numerics plan)
    pf.attn_i4pf_on = nf().attn_i4pf;  // v0252-8sattn3: its Q-in-LDS + prefetch form (numerics plan, opt-in)
    pf.attn_pfx_on = nf().attn_pfx;    // v0252-attnlat: the one-clause f16 prefill attention attn_pfx_f16r (numerics plan, opt-in)
    const ops::AttnPrefillPlan pl = ops::chooseAttnPrefill(pp, pf, k);
    // v0252-attnlat: WHIRL_ATTN_PFX asked for attn_pfx_f16r but a K / V array of 4 GiB or more keeps attn_prefill_wmma (32-bit
    // byte offsets): said once per process
    static std::atomic<bool> pfx_guard_said{false};
    if (pl.pfx_guarded && !pfx_guard_said.exchange(true))
        std::fprintf(stderr, "whirl: WHIRL_ATTN_PFX: K / V array of 4 GiB or more (or of unknown size): attn_prefill_wmma kept for that launch (attn_pfx_f16r uses 32-bit byte offsets)\n");
    const i32 H = I(cfg.n_head), HKV = I(cfg.n_head_kv), QS = I(2 * cfg.head_dim);
    for (const ops::AttnStep& s : pl.steps) {
        switch (s.op) {
            case ops::AttnStep::Op::dq_rows:
                hip::launch(s.f, s.grid, s.block, 0, stream, kva, ffn_g, ffn_u, I(s.nrows), I(s.row_el));
                break;
            case ops::AttnStep::Op::dq_rows_r:
                hip::launch(s.f, s.grid, s.block, 0, stream, kva, ffn_g, ffn_u, I(s.r0), I(s.nrows), I(s.row_el));
                break;
            case ops::AttnStep::Op::attn: {
                KvArgs kv = kva;
                if (s.from_copy) {
                    const u64 row_el = static_cast<u64>(cfg.n_head_kv) * cfg.head_dim;
                    kv = KvArgs{};
                    kv.k = ffn_g - static_cast<u64>(s.r0) * row_el * 2;  // row r0 of the sequence = row 0 of the copy
                    kv.v = ffn_u - static_cast<u64>(s.r0) * row_el * 2;
                    kv.ptab = dq_ptab;
                }
                if (s.ranged)
                    hip::launch(s.f, s.grid, s.block, 0, stream, q, kv, out, H, HKV, QS, pos, I(n), scale, I(s.head0), I(s.r0), I(s.r1), dq_st_ml);
                else
                    hip::launch(s.f, s.grid, s.block, 0, stream, q, kv, out, H, HKV, QS, pos, I(n), scale, I(s.head0));
                break;
            }
        }
    }
}

}  // namespace whirl::qwen35
