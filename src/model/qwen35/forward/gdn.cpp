// Model forward, Gated-DeltaNet layers (arch025-F3, moved from src/model/forward.cpp): the per-layer state segment
// tables (gdnSegsBatch / gdnSegsSingle), the prefill recurrence (gdnChunked / gdnScan) and the DeltaNet layer
// body (gdnLayer, extracted from Model::run). The kernel choices are ops::chooseGdn* (src/ops/gdn.cpp, arch025-F6);
// here the problems are built and the plans launched.
// SPDX-License-Identifier: Apache-2.0

#include "../forward_internal.h"
#include "q4prof.h"  // v0252-qwen4-gdnpf: gdnLayer sub-steps under WHIRL_Q4PROF (default off: no sync)

namespace whirl::qwen35 {

namespace {
ops::GdnShape gdnShapeOf(const Config& c) {
    ops::GdnShape s;
    s.d_conv = c.d_conv;
    s.d_state = c.d_state;
    s.head_v = c.headV();
    s.conv_ch = c.convCh();
    s.n_v_heads = c.n_v_heads;
    s.n_k_heads = c.n_k_heads;
    return s;
}
}  // namespace

// v0252-n10: per (64-row chunk, v-head) strides of the chunked DeltaNet scratch in bytes, as the kernels index it
// (kernels/gdn_prefill.hip gdn_chunk_prep / gdn_chunk_scan: W and U [GCH][GDK] f32, M [GCH][GCH] f32, G [GCH] f32 at
// (chunk * n_v_heads + head); kernels/gdn_prefill_wmma.hip gdn_wprep / gdn_wscan_impl: T | M f16 A-fragments of
// GW_TM_HALVES = 2 * GW_TILES * 256 halves, G [GCH] f32). GCH 64 and GDK 128 = d_state = head_v (chooseGdnScan's shape).
namespace {
constexpr u64 kGcWU = 64ull * 128 * 4, kGcM = 64ull * 64 * 4, kGcG = 64ull * 4, kGwTM = 2ull * 10 * 256 * 2;
}  // namespace

bool Context::stateCaptureOk(u32 n, u32 row) const {
    if (row < 64 || row % 64 != 0 || row >= n || n - row < 64 || n > max_batch) return false;
    if (!psegs.empty() || bplan != nullptr || snap_rows != 0 || fused(n) || cfg.d_conv != 4) return false;
    // the chunked scan on both sides of row (the f32 or the f16-WMMA pair; the strix chunks are not split here)
    const ops::GdnShape gs = gdnShapeOf(cfg);
    if (ops::chooseGdnScan(nf().gdn_chunked, row, gs) != ops::GdnScan::chunked || ops::chooseGdnScan(nf().gdn_chunked, n - row, gs) != ops::GdnScan::chunked)
        return false;
    return !nf().gdn_strix;
}

void Context::setStateCapture(u32 row, std::span<const DevPtr> conv, std::span<const DevPtr> ssm) {
    if (conv.size() != cfg.n_layer || ssm.size() != cfg.n_layer) throw ModelError("BadStateCapture");
    ck_cap_conv.assign(conv.begin(), conv.end());
    ck_cap_ssm.assign(ssm.begin(), ssm.end());
    ck_cap_row = row;
}

// v0252-e1p1b (E1, PLAN V1-93 P1b): the replay count of sequence s (replay mode; context.h). npend_dev: the kernels read
// it from the sequence's ctl_npend word (GdnSeg npend < 0 = the int at snap[0], unused in replay mode; kernel_args.h)
void Context::replayCount(GdnSeg& g, std::uint32_t s) const {
    const Seq& sq = seqs[s];
    if (sq.npend == npend_dev) {
        g.npend = -1;
        g.snap[0] = ctlWord(s, ctl_npend);
        return;
    }
    g.npend = static_cast<i32>(sq.npend);
}

GdnSegs Context::gdnSegsBatch(const BatchPlan& bp, std::size_t i, bool conv) const {
    GdnSegs segs;
    i32 row = 0;
    for (std::size_t kk = 0; kk < bp.segs.size(); ++kk) {
        const VSeg& sg = bp.segs[kk];
        const Seq& sq = seqs[sg.seq];
        segs.s[kk].state = conv ? sq.conv[i] : sq.ssm[i];
        segs.s[kk].row0 = row;
        segs.s[kk].nrows = static_cast<i32>(sg.nd + 1);
        if (gdn_replay) {
            segs.s[kk].pend = pendPtr(sq, i, conv);
            replayCount(segs.s[kk], sg.seq);  // v0252-e1p1b: by value or the sequence's ctl_npend word
            row += static_cast<i32>(sg.nd + 1);
            continue;
        }
        if (sq.npend == npend_dev) {
            // v0252-e1s8 (E1 in snapshot mode, kernels/gdn_select.h; verifyBatchEnqueue checked one sequence, nd <= sel_m and
            // the spare set): a SELECT segment - candidates = the last verify's snapshot sets 0 .. m - 1 then the live state,
            // the input picked on the device from the sequence's NPEND word, the final state into the spare set
            const u32 m = std::min(sq.sel_m, gdn_max_snap - 1);
            segs.s[kk].state = conv ? e1_conv[i] : e1_ssm[i];
            for (u32 j = 0; j < m; ++j) segs.s[kk].snap[j] = conv ? snap_conv[j][i] : snap_ssm[j][i];
            segs.s[kk].snap[m] = conv ? sq.conv[i] : sq.ssm[i];
            segs.s[kk].pend = ctlWord(sg.seq, ctl_npend);
            segs.s[kk].npend = static_cast<i32>(m);
            row += static_cast<i32>(sg.nd + 1);
            continue;
        }
        for (u32 r = 0; r < sg.nd; ++r) {
            const u32 set = bp.snap_base[kk] + r;
            segs.s[kk].snap[r] = conv ? snap_conv[set][i] : snap_ssm[set][i];
        }
        row += static_cast<i32>(sg.nd + 1);
    }
    return segs;
}

// v0252-e1s8 round 2 (A): context.h
bool Context::isSelect(const GdnSegs& segs) const {
    if (gdn_replay) return false;
    for (const GdnSeg& g : segs.s)
        if (g.pend != 0) return true;
    return false;
}

Context::GdnDecodeFns Context::gdnDecodeFns(const ops::GdnDecodePlan& dp, GgmlType beta_ty, bool select, bool rep) const {
    GdnDecodeFns f;
    if (rep) {  // v0252-gdnrep: the replay twins (isReplayTwin; never together with select)
        f.conv = dp.gates == ops::GdnDecodeGates::abconv ? k.gdn_abconv_rep[ti(beta_ty)] : k.gdn_conv_l2_rep;
        f.step = k.gdn_step_norm_rep;
        return f;
    }
    if (dp.gates == ops::GdnDecodeGates::abconv) f.conv = select ? k.gdn_abconv_sel[ti(beta_ty)] : dp.f;
    else f.conv = select ? k.gdn_conv_l2_sel : k.gdn_conv_l2;
    f.step = select ? k.gdn_step_norm_sel : k.gdn_step_norm;
    return f;
}

GdnSegs Context::gdnSegsSingle(std::size_t i, bool conv, u32 n) const {
    GdnSegs segs;
    segs.s[0].state = conv ? conv_state[i] : ssm_state[i];
    segs.s[0].row0 = 0;
    segs.s[0].nrows = static_cast<i32>(n);
    for (u32 kk = 0; kk < std::min(snap_rows, gdn_max_snap); ++kk) segs.s[0].snap[kk] = conv ? snap_conv[kk][i] : snap_ssm[kk][i];
    return segs;
}

// Chunked (C = 64) DeltaNet prefill recurrence over n >= 64 rows: the f32 prep
// + scan pair, or (gdn_wmma) the f16-WMMA pair.
void Context::gdnChunked(std::size_t i, DevPtr conv_o, DevPtr alpha_b, DevPtr beta_b, DevPtr out, u32 n, float scale) {
    const u32 ch = cfg.convCh();
    const u32 n_chunks = (n + 63) / 64;
    ops::GdnChunkProblem cp;
    cp.n = n;
    cp.n_v_heads = cfg.n_v_heads;
    cp.n_k_heads = cfg.n_k_heads;
    cp.gc_m_bytes = gc_m_bytes;
    cp.gc_w_bytes = gc_w_bytes;
    cp.gc_u_bytes = gc_u_bytes;
    ops::GdnChunkFlags cf;
    cf.gdn_strix = nf().gdn_strix;
    cf.gdn_strix_min = nf().gdn_strix_min;
    cf.gdn_wmma = nf().gdn_wmma;
    const ops::GdnChunkPlan pl = ops::chooseGdnChunk(cp, cf, k);
    if (pl.kind == ops::GdnChunk::strix) {
        // GDN-8S: strix-llama.cpp chunks (CL = 32) on the existing scratch: T' | P in gc_m, Vh in gc_w,
        // Qh | Kh | gate factors in gc_u
        const u64 H = cfg.n_v_heads, Hk = cfg.n_k_heads, nch = pl.nch, tp = pl.tp, qk = pl.qk;
        hip::launch(k.gdn_sx_prep, D(Hk, nch), D(256), 0, stream, conv_o, alpha_b, beta_b, gc_m, gc_m + tp, gc_u + 2 * qk, gc_u, gc_u + qk, gc_w,
                    I(H), I(Hk), I(n), I(nch), I(ch), scale);
        q4prof::gdnSub(stream, q4prof::gdn_prep);  // v0252-qwen4-gdnpf
        // state in place (curr_state == state); no fused output norm (on_* = null)
        // v0252-qwen4-8sgdnsc (PLAN V1-174): flag gdn_scsplit = NG runs gdn_sx_scan_c<NG> on grid (H, NG) with 256 / NG
        // threads (each head's value columns split over NG workgroups; bitwise gdn_sx_scan)
        // round 2: gdn_scsplit_r / _rv run the spill-trimmed unsplit scans gdn_sx_scan_r / _rv (grid H, 256 threads)
        const u32 ng = nf().gdn_scsplit;
        const auto scan = ng == 1 ? k.gdn_sx_scan_c1 : ng == 2 ? k.gdn_sx_scan_c2 : ng == 4 ? k.gdn_sx_scan_c4 : ng == 8 ? k.gdn_sx_scan_c8 : decltype(k.gdn_sx_scan){};
        const auto scan_r = ng == numerics::gdn_scsplit_r ? k.gdn_sx_scan_r : ng == numerics::gdn_scsplit_rv ? k.gdn_sx_scan_rv : decltype(k.gdn_sx_scan){};
        const bool split = scan != nullptr;
        hip::launch(split ? scan : scan_r != nullptr ? scan_r : k.gdn_sx_scan, D(H, split ? ng : 1), D(split ? 256 / ng : 256), 0, stream, gc_u, gc_u + qk, gc_w, ssm_state[i], out, ssm_state[i], gc_m, gc_m + tp,
                    gc_u + 2 * qk, I(H), I(Hk), I(n), I(nch), scale, u64(0), u64(0), u64(0), u64(0), 0.0f, false);
        return;
    }
    // v0252-n10: a TAIL-CK capture (setStateCapture, a solo forward) splits the scan LAUNCH at ck_cap_row (64-aligned,
    // stateCaptureOk): rows [0, cap) are the scan a forward ending at cap runs (same kernel, n_tok = cap, the same
    // chunk-local prep data), its f32 state goes to the checkpoint, and rows [cap, n) are the scan of a forward starting
    // at cap (chunk data, rows, beta and the output offset by cap; the state read back as f32). The prep runs once.
    const u32 cap = psegs.empty() ? ck_cap_row : 0;
    const u64 H = cfg.n_v_heads, cc = cap / 64;
    if (pl.kind == ops::GdnChunk::wmma) {
        hip::launch(k.gdn_wprep, D(cfg.n_v_heads, n_chunks), D(256), 0, stream, conv_o, alpha_b, beta_b, gc_w, gc_g, I(n), I(cfg.n_k_heads),
                    I(cfg.n_v_heads), I(ch));
        q4prof::gdnSub(stream, q4prof::gdn_prep);  // v0252-qwen4-gdnpf
        if (cap == 0) {
            hip::launch(k.gdn_wscan8, D(cfg.n_v_heads, cfg.headV() / 128), D(256), 0, stream, conv_o, gc_w, gc_g, beta_b, ssm_state[i], out, I(n),
                        I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch), scale);
            return;
        }
        hip::launch(k.gdn_wscan8, D(cfg.n_v_heads, cfg.headV() / 128), D(256), 0, stream, conv_o, gc_w, gc_g, beta_b, ssm_state[i], out, I(cap),
                    I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch), scale);
        hip::copyAsync(ck_cap_ssm[i], ssm_state[i], static_cast<std::size_t>(ssmBytes()), stream);
        hip::launch(k.gdn_wscan8, D(cfg.n_v_heads, cfg.headV() / 128), D(256), 0, stream, conv_o + static_cast<u64>(cap) * ch * 4, gc_w + cc * H * kGwTM,
                    gc_g + cc * H * kGcG, beta_b + static_cast<u64>(cap) * H * 4, ssm_state[i], out + static_cast<u64>(cap) * H * cfg.headV() * 4,
                    I(n - cap), I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch), scale);
        return;
    }
    if (gdn_prep16_mode < 0) {  // v0252-qwen4-gdnpf c2 ("1": gdn_chunk_prep_s16) / c6 ("2": gdn_chunk_prep_t); all bitwise equal
        const auto v = platform::env::get("WHIRL_GDN_PREP16");
        gdn_prep16_mode = (!v || v->empty() || *v == "0") ? 0 : (*v == "2") ? 2 : 1;
    }
    const auto prep_fn = (gdn_prep16_mode == 2 && k.gdn_chunk_prep_t != nullptr)     ? k.gdn_chunk_prep_t
                         : (gdn_prep16_mode == 1 && k.gdn_chunk_prep_s16 != nullptr) ? k.gdn_chunk_prep_s16
                                                                                     : k.gdn_chunk_prep;
    hip::launch(prep_fn, D(n_chunks, cfg.n_v_heads), D(256), 0, stream, conv_o, alpha_b, beta_b, gc_w, gc_u, gc_m, gc_g, I(n),
                I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch));
    q4prof::gdnSub(stream, q4prof::gdn_prep);  // v0252-qwen4-gdnpf
    if (cap == 0) {
        hip::launch(k.gdn_chunk_scan, D(cfg.n_v_heads, cfg.headV() / 32), D(256), 0, stream, conv_o, gc_w, gc_u, gc_m, gc_g, ssm_state[i], out, I(n),
                    I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch), scale);
        return;
    }
    hip::launch(k.gdn_chunk_scan, D(cfg.n_v_heads, cfg.headV() / 32), D(256), 0, stream, conv_o, gc_w, gc_u, gc_m, gc_g, ssm_state[i], out, I(cap),
                I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch), scale);
    hip::copyAsync(ck_cap_ssm[i], ssm_state[i], static_cast<std::size_t>(ssmBytes()), stream);
    hip::launch(k.gdn_chunk_scan, D(cfg.n_v_heads, cfg.headV() / 32), D(256), 0, stream, conv_o + static_cast<u64>(cap) * ch * 4, gc_w + cc * H * kGcWU,
                gc_u + cc * H * kGcWU, gc_m + cc * H * kGcM, gc_g + cc * H * kGcG, ssm_state[i], out + static_cast<u64>(cap) * H * cfg.headV() * 4,
                I(n - cap), I(cfg.n_k_heads), I(cfg.n_v_heads), I(ch), scale);
}

void Context::gdnScan(std::size_t i, DevPtr conv_o, DevPtr alpha_b, DevPtr beta_b, DevPtr out, u32 n, float scale) {
    const u32 ch = cfg.convCh();
    if (ops::chooseGdnScan(nf().gdn_chunked, n, gdnShapeOf(cfg)) == ops::GdnScan::chunked) {
        gdnChunked(i, conv_o, alpha_b, beta_b, out, n, scale);
    } else {
        hip::launch(k.gdn_seq_128, D(cfg.n_v_heads, cfg.headV() / 32), D(128), 0, stream, conv_o, alpha_b, beta_b, ssm_state[i], out, I(n),
                    I(cfg.n_k_heads), I(cfg.n_v_heads), I(cfg.headV()), I(ch), scale, snap_rows > 0 ? snap_ssm[0][i] : u64(0), i32(0));
    }
}

// The DeltaNet (gated delta rule) layer body of Model::run (arch025-F3, extract-method of run's non-attention
// branch; g = layers[i].gdn, gdn_in2 = run's flag that x16b holds this layer's normed input as f16 for [beta; alpha]).
void Context::gdnLayer(std::size_t i, const GdnW& g, u32 n, bool gdn_in2) {
    const u32 ch = cfg.convCh();
    const ops::GdnShape gs = gdnShapeOf(cfg);
    ops::GdnBaProblem bap;
    bap.gdn_ba_on = nf().gdn_ba_on;
    bap.ba_buf = ba_buf != 0;
    bap.ba_contiguous = rowsContiguous(g.beta, g.alpha);
    // MXFP4 speed mode: the qkv / z GEMMs write f16 for the conv and the gated norm
    ops::GdnH16Problem hp;
    hp.qkv = matShape(g.qkv);
    hp.gate = matShape(g.gate);
    hp.out = matShape(g.out);
    hp.qkv_tune = g.qkv.tune;
    hp.gate_tune = g.gate.tune;
    hp.n = n;
    hp.s = gs;
    hp.fused = fused(n);
    ops::GdnH16Flags hf;
    hf.ffn_h16 = nf().ffn_h16;
    hf.act_fuse = nf().act_fuse;
    const bool gdn_h16 = ops::chooseGdnH16(hp, hf, matmulFlags(), h16Tune(), k);
    q4prof::gdnBegin(stream, n);  // v0252-qwen4-gdnpf: WHIRL_Q4PROF sub-steps (off: returns at once)
    // v0252-qwen4-gdnpf (PLAN V1-175): WHIRL_GDN_FQ8 runs the qkv / z / out projections of a Q8_0 file (Qwen4-35B-A3B C5) on
    // the fused-dequant Q8_0 GEMM gemmfq8 (ops::chooseGemmF16, GemmFlags::fq8; the same bits as every tuned Q8_0 choice)
    if (gdn_fq8_mode < 0) {
        const auto v = platform::env::get("WHIRL_GDN_FQ8");
        // 12-08 screen KEEP (pp GAIN in all three modes, bitwise): default on; "0" turns it off, "c2" / "1" the c2 tile, "t2"
        // the 12-08 t2 default; v0252-qwen4-gdnproj: "c2g8" grouped raster (same bits), "t2g8" its t2 twin; v0252-qwen4-8sfq8:
        // unset / other = 5 c2g8x (12-10 KEEP, same bits) - ops::gdnFq8Mode
        gdn_fq8_mode = ops::gdnFq8Mode(v ? v->c_str() : nullptr);
    }
    out_h16 = gdn_h16;
    fq8_slot = fq8Slot(gdn_fq8_mode);
    {
        const Mat ws[2] = {g.qkv, g.gate};
        const DevPtr ys[2] = {qkv, z};
        matmulGroup(ws, h, ys, n);
    }
    fq8_slot = 0;
    out_h16 = false;
    q4prof::gdnSub(stream, q4prof::gdn_proj_in);
    if (ops::gdnFusable(fused(n), matShape(g.beta), matShape(g.alpha), gs, k)) {
        const u32 nh = cfg.n_v_heads;
        const u32 n_seg = bplan ? static_cast<u32>(bplan->segs.size()) : 1;
        const GdnSegs segs_c = bplan ? gdnSegsBatch(*bplan, i, true) : gdnSegsSingle(i, true, n);
        const ops::GdnDecodePlan dp = ops::chooseGdnDecode(g.beta.ty, n, small_max, nf().prec_dec, nf().dbg_flags, bap, k);
        // v0252-e1s8 round 2 (A): a select verify launches the select twins (verifyBatchEnqueue checked selectOk)
        // v0252-gdnrep: a replay table on gfx1151 launches the replay twins (isReplayTwin)
        const GdnDecodeFns lf = gdnDecodeFns(dp, g.beta.ty, isSelect(segs_c), isReplayTwin(segs_c));
        if (lf.conv == nullptr || lf.step == nullptr) throw ModelError("BadBatch");
        if (dp.gates == ops::GdnDecodeGates::precise_ba || dp.gates == ops::GdnDecodeGates::precise_split) {
            // precise decode: [beta; alpha] on the f16 GEMM from h (f32, written by
            // rmsnormQ8), the gates, then the same conv step as below
            const u32 nhr = n * nh;
            if (dp.gates == ops::GdnDecodeGates::precise_ba) {
                matmul(concatRows(g.beta, g.alpha), h, ba_buf, n, false);
                hip::launch(k.gdn_gates_ba, D((nhr + 63) / 64), D(64), 0, stream, ba_buf, beta, alpha, g.dt, g.a, I(nhr), I(nh));
            } else {
                matmul(g.beta, h, beta, n, false);
                matmul(g.alpha, h, alpha, n, false);
                hip::launch(k.gdn_gates, D((nhr + 63) / 64), D(64), 0, stream, beta, alpha, g.dt, g.a, I(nhr), I(nh));
            }
            hip::launch(lf.conv, D(ch / 128, n_seg), D(128), 0, stream, qkv, g.conv, conv_out, I(ch), I(2 * cfg.n_k_heads), cfg.eps,
                        segs_c);
        } else if (dp.gates == ops::GdnDecodeGates::abconv) {
            // beta/alpha projections and the conv step share one launch
            const u32 ab_blocks = (2 * nh + 7) / 8;
            hip::launch(lf.conv, D(ab_blocks * n + (ch / 128) * n_seg), D(256), 0, stream, g.beta.ptr, g.alpha.ptr, g.beta.row_bytes, xq, xd,
                        beta, alpha, g.dt, g.a, I(g.beta.ncols), I(nh), I(n), qkv, g.conv, conv_out, I(ch), I(2 * cfg.n_k_heads), cfg.eps,
                        segs_c);
        } else {
            hip::launch(dp.f, D((2 * nh + 7) / 8, n), D(256), 0, stream, g.beta.ptr, g.alpha.ptr, g.beta.row_bytes, xq,
                        xd, beta, alpha, g.dt, g.a, I(g.beta.ncols), I(nh));
            hip::launch(lf.conv, D(ch / 128, n_seg), D(128), 0, stream, qkv, g.conv, conv_out, I(ch), I(2 * cfg.n_k_heads), cfg.eps,
                        segs_c);
        }
        mark(OpClass::gdn_prep);
        q4prof::gdnSub(stream, q4prof::gdn_gates);
        const float scale_g = 1.0f / std::sqrt(static_cast<float>(cfg.d_state));
        const GdnSegs segs_s = bplan ? gdnSegsBatch(*bplan, i, false) : gdnSegsSingle(i, false, n);
        hip::launch(lf.step, D(nh, n_seg), D(512), 0, stream, conv_out, alpha, beta, z, g.norm, gdn_out, xq, xd, I(cfg.n_k_heads),
                    scale_g, cfg.eps, I(cfg.n_v_heads), I(ch), segs_s);
        xq_src = gdn_out;
        xq_n = n;
        x16_src = 0;
        mark(OpClass::gdn_rec);
        q4prof::gdnSub(stream, q4prof::gdn_scan);
    } else {
        const u32 nh = n * cfg.n_v_heads;
        const ops::GdnGates gt = ops::chooseGdnGates(gdn_in2, bap, k);
        if (gt == ops::GdnGates::in2) {
            // the [beta; alpha] f16 GEMM straight from x16b (gdnIn2 implies the gates_ba path)
            const Mat ba = concatRows(g.beta, g.alpha);
            gemmF16(ba, x16 + x16bOff(), ba_buf, n, 0);
            if (ba_buf == xq_src) xq_src = 0;
            if (ba_buf == x16_src) x16_src = 0;
            if (prof) prof->matmul_bytes += ba.row_bytes * ba.nrows;
            mark(OpClass::matmul);
            hip::launch(k.gdn_gates_ba, D((nh + 63) / 64), D(64), 0, stream, ba_buf, beta, alpha, g.dt, g.a, I(nh), I(cfg.n_v_heads));
        } else if (gt == ops::GdnGates::ba) {
            // one [beta; alpha] GEMM (beta's tune) into ba[t][2 * n_v_heads]
            matmul(concatRows(g.beta, g.alpha), h, ba_buf, n, false);
            hip::launch(k.gdn_gates_ba, D((nh + 63) / 64), D(64), 0, stream, ba_buf, beta, alpha, g.dt, g.a, I(nh), I(cfg.n_v_heads));
        } else {
            matmul(g.beta, h, beta, n, false);
            matmul(g.alpha, h, alpha, n, false);
            hip::launch(k.gdn_gates, D((nh + 63) / 64), D(64), 0, stream, beta, alpha, g.dt, g.a, I(nh), I(cfg.n_v_heads));
        }
        q4prof::gdnSub(stream, q4prof::gdn_gates);
        const ops::GdnConvPlan cv = ops::chooseGdnConv(!psegs.empty(), gdn_h16, n, gs, nf().act_fuse, k);
        if (cv.conv == ops::GdnConv::seg_h16) {
            // the solo f16 conv kernels per segment (segmented == solo bitwise)
            for (const PRows& ps : psegs) {
                selectSeq(ps.seq);
                const u64 qh = static_cast<u64>(ps.r0) * ch * 2;
                const u64 qo = static_cast<u64>(ps.r0) * ch * 4;
                hip::launch(k.gdn_conv_l2n_h, D(ch / 128, (ps.n + 7) / 8), D(128), 0, stream, qkv + qh, conv_state[i], g.conv, conv_out + qo,
                            I(ch), I(ps.n), I(2 * cfg.n_k_heads), cfg.eps);
                hip::launch(k.gdn_conv_state_h, D((ch + 255) / 256), D(256), 0, stream, qkv + qh, conv_state[i], I(ch), I(ps.n),
                            snap_rows > 0 ? snap_conv[0][i] : u64(0), i32(0));
            }
        } else if (cv.conv == ops::GdnConv::seg_par) {
            for (const PRows& ps : psegs) {
                selectSeq(ps.seq);
                const u64 qo = static_cast<u64>(ps.r0) * ch * 4;
                hip::launch(k.gdn_conv_par, D((ch + 255) / 256, ps.n), D(256), 0, stream, qkv + qo, conv_state[i], g.conv, conv_out + qo, I(ch),
                            I(ps.n));
                hip::launch(k.gdn_conv_state, D((ch + 255) / 256), D(256), 0, stream, qkv + qo, conv_state[i], I(ch), I(ps.n),
                            snap_rows > 0 ? snap_conv[0][i] : u64(0), i32(0));
            }
        } else if (cv.conv != ops::GdnConv::seq) {
            // conv + q/k l2norm in one pass (bitwise the same) when the shapes allow
            if (cv.conv == ops::GdnConv::l2n_h) {
                hip::launch(k.gdn_conv_l2n_h, D(ch / 128, (n + 7) / 8), D(128), 0, stream, qkv, conv_state[i], g.conv, conv_out, I(ch), I(n),
                            I(2 * cfg.n_k_heads), cfg.eps);
            } else if (cv.conv == ops::GdnConv::l2n) {
                hip::launch(k.gdn_conv_l2n, D(ch / 128, (n + 7) / 8), D(128), 0, stream, qkv, conv_state[i], g.conv, conv_out, I(ch), I(n),
                            I(2 * cfg.n_k_heads), cfg.eps);
            } else {
                hip::launch(k.gdn_conv_par, D((ch + 255) / 256, n), D(256), 0, stream, qkv, conv_state[i], g.conv, conv_out, I(ch), I(n));
            }
            // v0252-n10: a TAIL-CK capture takes the rolling state right after row ck_cap_row - 1 through the kernel's snapshot
            // argument: the three inputs before ck_cap_row, the state a forward ending at ck_cap_row leaves (same f32 values)
            const bool cap_c = ck_cap_row > 0 && psegs.empty();
            hip::launch(cv.state_h ? k.gdn_conv_state_h : k.gdn_conv_state, D((ch + 255) / 256), D(256), 0, stream, qkv, conv_state[i], I(ch),
                        I(n), cap_c ? ck_cap_conv[i] : snap_rows > 0 ? snap_conv[0][i] : u64(0), cap_c ? I(ck_cap_row - 1) : i32(0));
        } else {
            hip::launch(k.gdn_conv_seq, D((ch + 255) / 256), D(256), 0, stream, qkv, conv_state[i], g.conv, conv_out, I(ch), I(n));
        }
        q4prof::gdnSub(stream, q4prof::gdn_conv);
        // q and k heads are contiguous at the front of each token's conv row
        if (cv.l2norm)
            hip::launch(k.l2norm, D(2 * cfg.n_k_heads, n), D(128), 0, stream, conv_out, I(cfg.d_state), I(cfg.d_state), I(ch), cfg.eps);
        mark(OpClass::gdn_prep);
        q4prof::gdnSub(stream, q4prof::gdn_l2);
        const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.d_state));
        if (!psegs.empty()) {
            for (const PRows& ps : psegs) {
                selectSeq(ps.seq);
                gdnScan(i, conv_out + static_cast<u64>(ps.r0) * ch * 4, alpha + static_cast<u64>(ps.r0) * cfg.n_v_heads * 4,
                        beta + static_cast<u64>(ps.r0) * cfg.n_v_heads * 4,
                        gdn_out + static_cast<u64>(ps.r0) * cfg.n_v_heads * cfg.headV() * 4, ps.n, scale);
            }
        } else if (ops::chooseGdnScan(nf().gdn_chunked, n, gs) == ops::GdnScan::chunked) {
            gdnChunked(i, conv_out, alpha, beta, gdn_out, n, scale);
        } else {
            hip::launch(k.gdn_seq_128, D(cfg.n_v_heads, cfg.headV() / 32), D(128), 0, stream, conv_out, alpha, beta, ssm_state[i], gdn_out,
                        I(n), I(cfg.n_k_heads), I(cfg.n_v_heads), I(cfg.headV()), I(ch), scale,
                        snap_rows > 0 ? snap_ssm[0][i] : u64(0), i32(0));
        }
        mark(OpClass::gdn_rec);
        q4prof::gdnSub(stream, q4prof::gdn_scan);
        // gated norm straight into the out-proj GEMM input when possible
        const ops::GdnNormPlan gn = ops::chooseGdnGatedNorm(matShape(g.out), n, gs, gdn_h16, nf().act_fuse, nf().g8t, matmulFlags(), k);
        if (gn.f != nullptr) {
            hip::launch(gn.f, D(n), D(256), 0, stream, gdn_out, z, g.norm, x16, sx8, I(cfg.n_v_heads), cfg.eps);
            xq_src = 0;
            x16_src = gdn_out;
            x16_count = n * cfg.n_v_heads * 128;
            x16_fp8 = gn.fp8;
        } else {
            hip::launch(k.gdn_gated_norm, D(nh), D(128), 0, stream, gdn_out, z, g.norm, I(cfg.headV()), cfg.eps);
            xq_src = 0;
            x16_src = 0;
        }
        mark(OpClass::gdn_norm);
        q4prof::gdnSub(stream, q4prof::gdn_norm);
    }
    fq8_slot = fq8Slot(gdn_fq8_mode);
    matmul(g.out, gdn_out, x, n, true);
    fq8_slot = 0;
    q4prof::gdnSub(stream, q4prof::gdn_proj_out);
}

}  // namespace whirl::qwen35
