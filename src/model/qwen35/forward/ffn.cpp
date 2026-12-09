// Model forward, FFN block (arch025-F2, moved from src/model/forward.cpp): the dense SwiGLU FFN (ffnBlock) and
// the MoE FFN (moeBlock: router, top-K experts, shared expert).
// SPDX-License-Identifier: Apache-2.0

#include "../forward_internal.h"
#include "q4prof.h"  // v0252-qwen4-prefill: MoE prefill sub-steps under WHIRL_Q4PROF (default off: no sync)

namespace whirl::qwen35 {

// Post-attention norm + SwiGLU FFN on x, residual added into x.
void Context::ffnBlock(DevPtr post_norm, const Mat& gate_w, const Mat& up, const Mat& down, u32 n) {
    const Mat gu[2] = {gate_w, up};
    if (post_norm == 0)  // v0252-qwen4-hc: h already holds the input (the hyper-connection mixer, forward/hc.cpp)
        plainInput(h, n, fused(n));
    else if (fused(n))
        rmsnormQ8(x, post_norm, h, n);
    else
        rmsnormIn(x, post_norm, h, n, gu, 2);
    struct ClassReset {
        std::uint8_t& c;
        ~ClassReset() { c = 1; }
    } class_reset{mm_class};
    mm_class = 2;
    std::optional<ops::ActIn> down_in;
    if (!fused(n) && cfg.n_ff % 4 == 0 && cfg.n_ff <= 1024 * 24) down_in = actCommon(std::span<const Mat>(&down, 1), n, 4);
    // f16 gate / up outputs straight into silu -> fp8 (MXFP4 speed mode)
    const ops::ActIn gu_in = actCommon(gu, n, 2).value_or(ops::ActIn::gemv);
    const bool h16 = nf().ffn_h16 && down_in.has_value() && cfg.n_ff % 8 == 0 && h16Out(gate_w, n, 2) && h16Out(up, n, 2) &&
                     ((gu_in == ops::ActIn::fp8 && *down_in == ops::ActIn::fp8 && k.silu_mul_x8h != nullptr) ||
                      (gu_in == ops::ActIn::f16 && *down_in == ops::ActIn::f16 && k.silu_mul_x16h != nullptr));
    out_h16 = h16;
    {
        const DevPtr ys[2] = {ffn_g, ffn_u};
        matmulGroup(gu, h, ys, n);
    }
    out_h16 = false;
    mm_class = 4;
    hip::Function silu_x = nullptr;
    if (h16)
        silu_x = *down_in == ops::ActIn::fp8 ? x8(k.silu_mul_x8h, k.silu_mul_x8ht) : k.silu_mul_x16h;
    else if (down_in)
        silu_x = *down_in == ops::ActIn::fp8 ? x8(k.silu_mul_x8, k.silu_mul_x8t) : k.silu_mul_x16;
    if (fused(n) && ops::preciseAllows(ops::BitClass::q8_row, nf().prec_dec, n, small_max)) {  // fused(n): n <= small_max
        hip::launch(k.silu_mul_q8, D(n * cfg.n_ff / 256), D(256), 0, stream, ffn_g, ffn_u, xq, xd, I(n * cfg.n_ff));
        xq_src = ffn_g;
        xq_n = n;
        x16_src = 0;
        mark(OpClass::misc);
    } else if (silu_x != nullptr) {
        // silu(g) * u straight into the down GEMM's input (x16 as ffn_g's conversion)
        hip::launch(silu_x, D(n), D(256), 0, stream, ffn_g, ffn_u, x16, sx8, I(cfg.n_ff));
        xq_src = 0;
        x16_src = ffn_g;
        x16_count = n * cfg.n_ff;
        x16_fp8 = *down_in == ops::ActIn::fp8;
        mark(OpClass::misc);
    } else {
        elementwise(k.silu_mul, ffn_g, ffn_u, n * cfg.n_ff);
    }
    matmul(down, ffn_g, x, n, true);
}

// Post-attention norm + MoE FFN (qwen35moe) on x, residual added into x:
// softmax router -> top-K experts (weights renormalized) plus the shared
// expert scaled by sigmoid(sh_gate . h). Small n: int8 GEMVs over the selected
// experts' rows; larger n: pairs grouped by expert, grouped WMMA GEMM.
// v0252-qwen4-prefill c5 (PLAN V1-175): the table chooseMoe plans a layer with - k, or for Q8_0 experts (the C5 file's edge
// layers) a copy whose moep GEMM tables are the _q8_0 twins (same f16 weights as gemm_moegu / gemm_moe32r_q8_0, same WMMA
// chain: bitwise the fused_gu plan in precise; balance / fast take COMB 3 there too) and whose other moep twin tables are
// empty, so only the plain moep GU / DN / DH paths can be chosen. Opt-in while it is screened: WHIRL_MOEP_Q8=1 (any other
// value or unset: k for every layer).
const kernels::MoeKernels& Context::moeQ8View(GgmlType gate, GgmlType up, GgmlType down) {
    if (gate != GgmlType::q8_0 || up != GgmlType::q8_0 || down != GgmlType::q8_0) return k;
    if (moe_q8v_on < 0) {
        const auto v = platform::env::get("WHIRL_MOEP_Q8");
        bool all = true;
        for (int i = 0; i < kernels::kMoepGuN; ++i) all = all && k.moep_gu_q8[static_cast<std::size_t>(i)] != nullptr;
        for (int i = 0; i < kernels::kMoepDnN; ++i)
            all = all && k.moep_dn_q8[static_cast<std::size_t>(i)] != nullptr && k.moep_dh_q8[static_cast<std::size_t>(i)] != nullptr;
        moe_q8v_on = (v && *v == "1") && all ? 1 : 0;
        if (moe_q8v_on > 0) {
            moe_q8v = k;
            moe_q8v.moep_gu = k.moep_gu_q8;
            moe_q8v.moep_dn = k.moep_dn_q8;
            moe_q8v.moep_dh = k.moep_dh_q8;
            moe_q8v.moep_dc = {};
            moe_q8v.moep_dhc = {};
            moe_q8v.moep_da = {};
            moe_q8v.moep_dhs = {};
            moe_q8v.moep_fq_gu = {};
            moe_q8v.moep_fq_dn = {};
            moe_q8v.moep_fq_dh = {};
            moe_q8v.moep_fq_dhs = {};
            moe_q8v.moep_fq_da = {};
            moe_q8v.moep_di = {};
            moe_q8v.moep_fq_di = {};
        }
    }
    return moe_q8v_on > 0 ? moe_q8v : k;
}

void Context::moeBlock(DevPtr post_norm, const Mat& sg, const Mat& su, const Mat& sd, const MoeW& mo, u32 n) {
    const u32 E = cfg.n_embd;
    const u32 K = cfg.n_expert_used;
    const u32 F = cfg.n_ff_exp;
    const u32 R = cfg.n_expert;
    // precise mode: every verify / decode batch (up to max_verify_rows rows, e.g. a long
    // n-gram draft) takes the decode experts, so a generated token's MoE output never depends
    // on whether its batch had more than 16 rows (MTP + n-gram == plain). balance / fast: a wide
    // verify / MTP batch (small_max raised to max_verify_rows) takes the int8 decode experts too,
    // never the prefill grouped GEMM (fp8 / f16) - every row as its own 1-token decode
    // the experts' kernels, grids and tiles: ops::chooseMoe (K-4)
    ops::MoeProblem mp;
    mp.n = n;
    mp.E = E;
    mp.K = K;
    mp.F = F;
    mp.R = R;
    mp.gate_ty = mo.gate.ty;
    mp.up_ty = mo.up.ty;
    mp.down_ty = mo.down.ty;
    mp.gate_rb = mo.gate.row_bytes;
    mp.up_rb = mo.up.row_bytes;
    mp.gate_ncols = mo.gate.ncols;
    mp.down_ncols = mo.down.ncols;
    mp.refs = mo.gate.ref != 0 && mo.up.ref != 0 && mo.down.ref != 0;
    mp.sx_buf = moe_sx != 0;
    mp.tiles64_buf = moe_tiles64 != 0;
    mp.cnt_buf = moe_cnt != 0;
    mp.rcnt_buf = moe_rcnt != 0;
    ops::MoeFlags mf;
    mf.prec_dec = nf().prec_dec;
    mf.small_max = small_max;
    mf.max_verify_rows = max_verify_rows;
    mf.max_small_batch = max_small_batch;
    mf.moe_mxw = nf().moe_mxw;
    mf.moe_rbf = nf().moe_rbf;
    // v0252-qwen4-shared c1: Q8_0 expert layers take the gemmr Q8_0 twins by default (gfx1201; same values as the generic
    // chain, so every mode; screened +2.3..+3.2 % R9700 prefill 2k / 8k); WHIRL_MOER_Q8=0 -> the generic chain. Read once.
    static const bool moe_rq8 = [] {
        const auto v = platform::env::get("WHIRL_MOER_Q8");
        return !(v.has_value() && *v == "0");
    }();
    mf.moe_rq8 = moe_rq8;
    mf.moe_fp8 = nf().moe_fp8;
    mf.moe_bn_force = nf().moe_bn_force;
    // feat026-moep: the plan keeps variant index + 1 (0 = off); MoeFlags -1 = off (v0251-a7port: gfx1151 default)
    ops::setMoep(mf, nf().moep_gu, nf().moep_dn, nf().moep_comb);
    ops::setMoepGuw(mf, nf().moep_guw);  // v0252-8smoe: the routing-aware wide gate + up tile (WHIRL_MOEP_GUW)
    ops::setMoep2(mf, nf().moep_dhs, nf().moep_dna, nf().moep_fq);  // v0252-8smoe2: C / D / E (WHIRL_MOEP_DHS / _DNA / _FQ)
    // v0251-a7pol (B26-41): the combine classes by the plan's mode (the plan already refuses COMB 3 / 4 in precise, 5
    // outside fast; this keeps chooseMoe from taking them on prec_dec alone)
    mf.moep_comb_ok = ops::moepCombFor(num_plan.mode == numerics::Mode::precise, num_plan.mode == numerics::Mode::fast);
    mf.moe_rfuse = nf().moe_rfuse;
    // v0252-f5 (moeskip, fast only): the threshold / min-keep the plan decided (0 = off); chooseMoe sets pl.skip only where
    // every kernel of the block's path has its skip entry point
    mf.moe_skip_thr = nf().moe_skip_thr;
    mf.moe_skip_min = nf().moe_skip_min;
    const ops::MoePlan pl = ops::chooseMoe(mp, mf, moeQ8View(mo.gate.ty, mo.up.ty, mo.down.ty), k.silu_mul_x8h);
    const bool small = pl.small;
    // v0252-qwen4-shared: WHIRL_Q4PROF MoE layer timer (off: returns at once); the plan taken, by expert class
    q4prof::moeBegin(stream, n, mo.gate.ty != GgmlType::mxfp4 || mo.up.ty != GgmlType::mxfp4 || mo.down.ty != GgmlType::mxfp4, !small);
    if (q4prof::on())
        q4prof::moePlan(static_cast<std::uint32_t>(pl.kind) | (pl.comb_fused ? 1u << 3 : 0u) | (pl.comb_atomic ? 1u << 4 : 0u) |
                        (pl.comb_fix ? 1u << 5 : 0u) | (pl.ydh ? 1u << 6 : 0u) | (pl.comb4 ? 1u << 7 : 0u) | (pl.rbf ? 1u << 8 : 0u) |
                        (pl.skip ? 1u << 9 : 0u) | (pl.small_q8 ? 1u << 10 : 0u) | ((pl.gu_bn & 0xffu) << 12) | ((pl.bn & 0xfffu) << 20));
    // precise decode: f32-activation experts (moe_gu_f / moe_down_f) and the shared expert on
    // the precise matmul path (no int8 activations); a token's output is the same alone or in
    // a verify / concurrent batch
    const bool small_q8 = pl.small_q8;
    if (post_norm == 0)  // v0252-qwen4-hc: h already holds the input (the hyper-connection mixer, forward/hc.cpp)
        plainInput(h, n, small_q8);
    else if (small_q8)
        rmsnormQ8(x, post_norm, h, n);
    else
        rmsnorm(x, post_norm, h, E, n, E, E);
    // router logits (f32 activations for small batches, also in precise mode)
    // v0251-a11port (feat026-router): the fused router (logits + top-k + shared gate in one launch, bit-identical to
    // moe_logits_f32 + moe_topk; kernels/moe_router.hip, kernels/gfx1151/moe_router.hip) when ops::chooseMoe picked it
    if (pl.router != nullptr) {
        hip::launch(pl.router, pl.logits_grid, D(256), 0, stream, mo.router.ptr, h, moe_logits, I(R), I(E), I(n), gate,
                    mo.sh_gate, moe_ids, moe_w, moe_sg, I(K), I(E), moe_rcnt);
        mark(OpClass::matmul);
        if (pl.skip) {
            // v0252-f5 moeskip: the rule on the fused router's ids / weights in place (== moe_topk_skip's output)
            hip::launch(k.moe_skip_apply, D((n + 255) / 256), D(256), 0, stream, moe_ids, moe_w, I(n), I(K), nf().moe_skip_thr, I(nf().moe_skip_min));
            mark(OpClass::misc);
        }
    } else if (small) {
        // 16 tokens per launch (the kernel's tile); each token's logits are the same in any piece
        for (u32 t0 = 0; t0 < n; t0 += max_small_batch)
            hip::launch(k.moe_logits_f32, pl.logits_grid, D(256), 0, stream, mo.router.ptr, h + static_cast<u64>(t0) * E * 4,
                        moe_logits + static_cast<u64>(t0) * R * 4, I(R), I(E), I(std::min(max_small_batch, n - t0)), gate);
        mark(OpClass::matmul);
    } else {
        matmul(mo.router, h, moe_logits, n, false);
    }
    if (pl.router == nullptr) {
        if (pl.skip)
            // v0252-f5 moeskip (fast): moe_topk, then the dropped slots get id -1 / weight 0 and the kept weights are renormalized
            hip::launch(k.moe_topk_skip, D(n), D(256), 0, stream, moe_logits, I(R), h, mo.sh_gate, moe_ids, moe_w, moe_sg, I(R), I(K), I(E),
                        nf().moe_skip_thr, I(nf().moe_skip_min));
        else
            hip::launch(k.moe_topk, D(n), D(256), 0, stream, moe_logits, I(R), h, mo.sh_gate, moe_ids, moe_w, moe_sg, I(R), I(K), I(E));
        mark(OpClass::misc);
    }
    if (moe_dump) {
        const std::size_t old = moe_dump->size();
        moe_dump->resize(old + static_cast<std::size_t>(n) * K);
        hip::sync();
        hip::download(moe_dump->data() + old, moe_ids, static_cast<std::size_t>(n) * K * 4);
    }
    const DevPtr ysh = mo.sh_gate != 0 ? moe_ysh : 0;
    if (small && nf().prec_dec && nf().moe_fuse) {
        // v0252-c3port (feat026-moedec-p25 0ae5530 moeFusedPrecise, research-moedec L1 + L3; WHIRL_MOE_FUSE, default off;
        // gfx1201 only: the gfx1151 table has no moe_gus*_f, so chooseMoeFuse never takes it there): the precise decode
        // MoE tail as
        //   moe_gus*_f_mxfp4 (routed gate/up + SwiGLU -> moe_g; shared gate/up gemvh tiles + SwiGLU -> x16 f16, beside
        //   the routed blocks) -> gemmF16(sd, x16) -> pl.down
        // instead of moe_gu_f, f32_to_f16, gemvh x2, silu_mul, f32_to_f16, gemvh, silu_mul, moe_down_f (8 launches -> 3,
        // the shared expert off the critical path). Bitwise the same: every block runs the replaced kernels' code
        // (kernels/moe_fused.hip, kt moefuse). Taken only where the chain below would run exactly the replaced kernels.
        ops::MoeFuseProblem fp;
        fp.n = n;
        fp.C = E;
        fp.F = F;
        fp.K = K;
        fp.gate_ty = mo.gate.ty;
        fp.up_ty = mo.up.ty;
        fp.gate_rb = mo.gate.row_bytes;
        fp.up_rb = mo.up.row_bytes;
        fp.shared = ysh != 0;
        if (fp.shared) {
            // the chain below: matmulGroup -> (precise: never the grouped int8 GEMV) matmul -> f32_to_f16 + gemmF16 (gemvh,
            // one block per 16 rows) for sg / su, matmul -> f32_to_f16 + gemmF16 for sd (the same gemmF16 runs below)
            const bool grouped = nf().gv_group && k.gv_grp && n <= gvMax() && !nf().float_gemv &&
                                 ops::preciseAllows(ops::BitClass::q8_row, nf().prec_dec, n, gvMax());
            const ops::GemmFlags gf = gemmFlags();
            auto f16Path = [&](const Mat& w) { return ops::chooseMatmulPath(matShape(w), n, matmulFlags(), k) == ops::MatmulPath::gemm_f16; };
            auto gemvhPath = [&](const Mat& w) {
                if (!f16Path(w)) return false;
                const ops::GemmPlan gp = ops::chooseGemmF16(matShape(w), n, w.tune[tuneBucket(n)], gf, k);
                return gp.kind == ops::GemmKind::gemvh && gf.gemvh_cap == 0 && gp.f == (n <= 16 ? k.gemvh[ti(w.ty)] : k.gemvh2[ti(w.ty)]);
            };
            fp.shared_gemvh = !grouped && gemvhPath(sg) && gemvhPath(su) && f16Path(sd) && sg.ptr != output.ptr && su.ptr != output.ptr &&
                              sg.nrows == cfg.n_ff;  // x16 / ffn_g are sized by n_ff
            fp.sg_ty = sg.ty;
            fp.su_ty = su.ty;
            fp.sg_rb = sg.row_bytes;
            fp.su_rb = su.row_bytes;
            fp.sg_nrows = sg.nrows;
            fp.su_nrows = su.nrows;
            fp.sg_ncols = sg.ncols;
            fp.su_ncols = su.ncols;
        }
        const ops::MoeFusePlan fz = ops::chooseMoeFuse(fp, true, pl, k);
        if (fz.use) {
            hip::launch(fz.f, fz.grid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, mo.gate.row_bytes, I(F), I(fz.nrb), h, moe_ids, moe_g, I(E), I(K),
                        fp.shared ? sg.ptr : DevPtr{0}, fp.shared ? su.ptr : DevPtr{0}, fp.shared ? sg.row_bytes : u64{0}, I(fp.shared ? sg.nrows : 0),
                        I(fz.nsb), x16, I(n));
            if (prof)
                prof->matmul_bytes += (mo.gate.row_bytes + mo.up.row_bytes) * F * n * K + (fp.shared ? (sg.row_bytes * sg.nrows + su.row_bytes * su.nrows) : 0);
            xq_src = 0;
            x16_src = 0;  // x16 now holds the shared expert's f16 activations (not a registered copy of any f32 buffer)
            mark(OpClass::matmul);
            if (fp.shared) {
                gemmF16(sd, x16, ysh, n, 0);
                if (prof) prof->matmul_bytes += sd.row_bytes * sd.nrows;
                mark(OpClass::matmul);
            }
            hip::launch(pl.down, pl.down_grid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_g, moe_ids, moe_w, moe_sg, ysh, x, I(F),
                        I(K));
            if (prof) prof->matmul_bytes += mo.down.row_bytes * E * n * K;
            xq_src = 0;
            x16_src = 0;
            mark(OpClass::matmul);
            return;
        }
    }
    if (small && nf().prec_dec) {
        // precise decode experts: f32 h (no int8 / f16 rounding), f32 accumulation, every
        // pair on its own waves (a token's result does not depend on the batch)
        if (!pl.gu_split) {
            hip::launch(pl.gu, pl.gu_grid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, mo.gate.row_bytes, I(F), I(2 * F), h, moe_ids, moe_g, moe_u, I(E),
                        I(K));
        } else {
            hip::launch(pl.gu, pl.gu_grid, D(256), 0, stream, mo.gate.ptr, mo.gate.ptr, mo.gate.row_bytes, I(F), I(F), h, moe_ids, moe_g, moe_g, I(E),
                        I(K));
            hip::launch(pl.gu_up, pl.gu_grid, D(256), 0, stream, mo.up.ptr, mo.up.ptr, mo.up.row_bytes, I(F), I(F), h, moe_ids, moe_u, moe_u, I(E),
                        I(K));
        }
        if (prof) prof->matmul_bytes += (mo.gate.row_bytes + mo.up.row_bytes) * F * n * K;
        mark(OpClass::matmul);
        if (ysh != 0) {
            const Mat ws[2] = {sg, su};
            const DevPtr ys[2] = {ffn_g, ffn_u};
            matmulGroup(ws, h, ys, n);
            elementwise(k.silu_mul, ffn_g, ffn_u, n * cfg.n_ff);
            matmul(sd, ffn_g, ysh, n, false);
        }
        elementwise(k.silu_mul, moe_g, moe_u, n * K * F);
        hip::launch(pl.down, pl.down_grid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_g, moe_ids, moe_w, moe_sg, ysh, x, I(F),
                    I(K));
        if (prof) prof->matmul_bytes += mo.down.row_bytes * E * n * K;
        xq_src = 0;
        x16_src = 0;
        mark(OpClass::matmul);
        return;
    }
    if (small_q8) {
        // experts: gate + up from the int8 h that rmsnormQ8 left in xq
        const u64 gu_rb = mo.gate.row_bytes;
        if (!pl.gu_split) {
            hip::launch(pl.gu, pl.gu_grid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, gu_rb, I(F), I(2 * F), xq, xd, moe_ids, moe_g, moe_u, I(E), I(K),
                        gate);
        } else {
            hip::launch(pl.gu, pl.gu_grid, D(256), 0, stream, mo.gate.ptr, mo.gate.ptr, gu_rb, I(F), I(F), xq, xd, moe_ids, moe_g, moe_g, I(E), I(K),
                        gate);
            hip::launch(pl.gu_up, pl.gu_grid, D(256), 0, stream, mo.up.ptr, mo.up.ptr, mo.up.row_bytes, I(F), I(F), xq, xd, moe_ids, moe_u, moe_u,
                        I(E), I(K), gate);
        }
        if (prof) prof->matmul_bytes += (mo.gate.row_bytes + mo.up.row_bytes) * F * n * K;
        mark(OpClass::matmul);
        // shared expert (xq still holds h)
        if (ysh != 0) {
            const Mat ws[2] = {sg, su};
            const DevPtr ys[2] = {ffn_g, ffn_u};
            matmulGroup(ws, h, ys, n);
            hip::launch(k.silu_mul_q8, D(n * cfg.n_ff / 256), D(256), 0, stream, ffn_g, ffn_u, xq, xd, I(n * cfg.n_ff));
            xq_src = ffn_g;
            xq_n = n;
            x16_src = 0;
            mark(OpClass::misc);
            matmul(sd, ffn_g, ysh, n, false);
        }
        hip::launch(k.silu_mul_q8, D(n * K * F / 256), D(256), 0, stream, moe_g, moe_u, moe_xq, moe_xd, I(n * K * F));
        mark(OpClass::misc);
        hip::launch(pl.down, pl.down_grid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_xq, moe_xd, moe_ids, moe_w, moe_sg, ysh, x,
                    I(F), I(K), gate);
        if (prof) prof->matmul_bytes += mo.down.row_bytes * E * n * K;
        xq_src = 0;
        x16_src = 0;
        mark(OpClass::matmul);
        return;
    }
    // prefill: group (token, slot) pairs by expert, grouped GEMMs, combine
    q4prof::moeSub(stream, q4prof::moe_norm_router);  // v0252-qwen4-prefill / -shared: WHIRL_Q4PROF sub-steps (off: returns at once)
    const u32 pairs = n * K;
    const u32 bn = pl.bn;
    // v0252-8sdet round 4: any prefill plan but COMB 6 may write moe_yd (expert outputs): its fixed-point region is no longer
    // known zero
    if (!pl.comb_fix) moe_fix_clean = 0;
    // v0252-f5 moeskip: moe_route_skip parks the dropped pairs after the kept positions (inv -1); the tiles cover kept pairs only
    hip::launch(pl.skip ? k.moe_route_skip : k.moe_route, D(1), D(1024), 0, stream, moe_ids, I(pairs), I(R), I(bn), moe_perm, moe_inv, moe_tiles,
                moe_ntiles);
    if (pl.kind == ops::MoePrefillKind::fp8) {
        // MXFP4 experts x fp8 activations (per-pos scale, folded E8M0 as gemm8): gate + up in
        // one launch with f16 outputs, silu(g) * u -> fp8 rows, down with f32 output (v0252-moedf16: f16 when pl.ydh -
        // balance / fast COMB 3, fdn = gemm8r_moeh / _moe32h with W2 = null; moe_combine4h below reads it)
        hip::launch(k.moe_gather_fp8, D(pairs), D(256), 0, stream, h, moe_perm, moe_x16, moe_sx, I(E), I(K));
        mark(OpClass::misc);
        q4prof::moeSub(stream, q4prof::moe_route);
        // v0252-qwen4-r97moe (measurement only, WHIRL_Q4PROF=1 WHIRL_G8P_PROBE=1, a scratch code object with g8prb_*): the
        // product launches timed alone, the probe twins next to them writing moe_yd (the product down overwrites it after)
        const bool g8p = q4prof::probeOn() && pl.fgu == k.gemm8r_moeh && (pl.fdn == k.gemm8r_moeh || pl.fdn == k.gemm8r_moe) && k.g8prb[0] != nullptr;
        const hip::Function* dnPrb = pl.fdn == k.gemm8r_moe ? k.g8prbf : k.g8prb;  // the down twin with the product's epilogue
        if (g8p) {
            hip::streamSync(stream);
            std::int32_t nt = 0;
            hip::download(&nt, moe_ntiles, 4);
            std::vector<std::int32_t> tl(static_cast<std::size_t>(std::max(nt, 0)) * 4 + 4);
            if (nt > 0) hip::download(tl.data(), moe_tiles, static_cast<std::size_t>(nt) * 16);
            q4prof::g8Tiles(tl.data(), nt, static_cast<int>(R));
            q4prof::g8().layers++;
            q4prof::g8().rows += n;
        }
        // row-block-fast variants (same outputs): 1-D grid, the blocks sharing a tile's rows together
        const auto guLaunch = [&](hip::Function f, DevPtr y1, DevPtr y2) {
            hip::launch(f, pl.gu_pgrid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, mo.gate.row_bytes, mo.gate.ref, mo.up.ref, I(F), moe_x16, moe_sx, y1,
                        y2, I(E), moe_tiles, moe_ntiles);
        };
        const auto dnLaunch = [&](hip::Function f) {
            hip::launch(f, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, DevPtr{0}, mo.down.row_bytes, mo.down.ref, DevPtr{0}, I(E), moe_x16, moe_sx,
                        moe_yd, DevPtr{0}, I(F), moe_tiles, moe_ntiles);
        };
        if (g8p) {
            q4prof::g8().real[0] += q4prof::g8Time(stream, [&] { guLaunch(pl.fgu, moe_yg, moe_yu); });
            for (int i = 0; i < 7; ++i)
                if (k.g8prb[i] != nullptr)
                    q4prof::g8().prb[0][i] +=
                        q4prof::g8Time(stream, [&] { guLaunch(k.g8prb[i], moe_yd, moe_yd + static_cast<u64>(pairs) * F * 2); });
        } else {
            guLaunch(pl.fgu, moe_yg, moe_yu);
        }
        mark(OpClass::matmul);
        hip::launch(k.silu_mul_x8h, D(pairs), D(256), 0, stream, moe_yg, moe_yu, moe_x16, moe_sx, I(F));
        mark(OpClass::misc);
        q4prof::moeSub(stream, q4prof::moe_gu);
        if (g8p) {
            for (int i = 0; i < 7; ++i)
                if (dnPrb[i] != nullptr) q4prof::g8().prb[1][i] += q4prof::g8Time(stream, [&] { dnLaunch(dnPrb[i]); });
            q4prof::g8().real[1] += q4prof::g8Time(stream, [&] { dnLaunch(pl.fdn); });
        } else {
            dnLaunch(pl.fdn);
        }
        mark(OpClass::matmul);
    } else if (pl.kind == ops::MoePrefillKind::fused_gu) {
        // Radeon 8060S: gate + up + SwiGLU in one grouped GEMM over 64-token tiles (A, f16,
        // into the f32 gate buffer: X is still being read), down over 32-token tiles; the
        // same perm positions for both tile lists, every row bit-identical to the path below
        // v0252-combfix (PLAN V1-119): with pl.ydh (the caller's COMB 3 below the moep row floor) pl.fdn is a
        // gemm_moepdh twin (the same arguments; moe_route's list has its bn) writing moe_yd as f16 for moe_combine4h
        hip::launch(pl.skip ? k.moe_tiles_skip : k.moe_tiles, D(1), D(1024), 0, stream, moe_ids, I(pairs), I(R), I(64), moe_tiles64, moe_ntiles64);
        hip::launch(k.moe_gather_f16, D(pairs), D(256), 0, stream, h, moe_perm, moe_x16, I(E), I(K));
        mark(OpClass::misc);
        q4prof::moeSub(stream, q4prof::moe_route);
        hip::launch(pl.fgu, pl.gu_pgrid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, mo.gate.row_bytes, I(F), moe_x16, moe_yg, I(E), moe_tiles64,
                    moe_ntiles64);
        q4prof::moeSub(stream, q4prof::moe_gu);
        hip::launch(pl.fdn, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_yg, moe_yd, I(F), moe_tiles, moe_ntiles);
        mark(OpClass::matmul);
    } else if (pl.kind == ops::MoePrefillKind::moep) {
        // feat026-moep (Radeon 8060S; v0251-a7port: the gfx1151 default): gate + up + SwiGLU and down with several
        // 16-token fragments of one expert per block (tile lists bn = the variants'; the same perm positions); every
        // value as the fused_gu path. With the fused combine the down launch follows the shared expert (it reads ysh), below.
        hip::launch(pl.skip ? k.moe_tiles_skip : k.moe_tiles, D(1), D(1024), 0, stream, moe_ids, I(pairs), I(R), I(pl.gu_bn), moe_tiles64,
                    moe_ntiles64);
        hip::launch(k.moe_gather_f16, D(pairs), D(256), 0, stream, h, moe_perm, moe_x16, I(E), I(K));
        mark(OpClass::misc);
        q4prof::moeSub(stream, q4prof::moe_route);
        hip::launch(pl.fgu, pl.gu_pgrid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, mo.gate.row_bytes, I(F), moe_x16, moe_yg, I(E), moe_tiles64,
                    moe_ntiles64);
        q4prof::moeSub(stream, q4prof::moe_gu);
        if (!pl.downInCombine())  // v0252-8sdet round 3: the fused / atomic / fixed-point forms launch the down below
            hip::launch(pl.fdn, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_yg, moe_yd, I(F), moe_tiles, moe_ntiles);
        mark(OpClass::matmul);
    } else if (pl.kind == ops::MoePrefillKind::gemmr) {
        // MXFP4 experts, f16 activations (precise): gate + up + SwiGLU in one grouped GEMM
        // into the f32 gate buffer as f16 (X is still being read), then down; row block
        // fastest grid, empty 16-token fragments skipped - every value as the path below
        hip::launch(k.moe_gather_f16, D(pairs), D(256), 0, stream, h, moe_perm, moe_x16, I(E), I(K));
        mark(OpClass::misc);
        q4prof::moeSub(stream, q4prof::moe_route);
        hip::launch(pl.fgu, pl.gu_pgrid, D(256), 0, stream, mo.gate.ptr, mo.up.ptr, mo.gate.row_bytes, I(F), moe_x16, moe_yg, I(E), moe_tiles,
                    moe_ntiles);
        q4prof::moeSub(stream, q4prof::moe_gu);
        hip::launch(pl.fdn, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, DevPtr{0}, mo.down.row_bytes, I(E), moe_yg, moe_yd, I(F), moe_tiles,
                    moe_ntiles);
        mark(OpClass::matmul);
    } else {
        hip::launch(k.moe_gather_f16, D(pairs), D(256), 0, stream, h, moe_perm, moe_x16, I(E), I(K));
        mark(OpClass::misc);
        q4prof::moeSub(stream, q4prof::moe_route);
        hip::launch(pl.g_gate, pl.gu_pgrid, D(256), 0, stream, mo.gate.ptr, mo.gate.row_bytes, I(F), moe_x16, moe_yg, I(E), moe_tiles, moe_ntiles);
        hip::launch(pl.g_up, pl.gu_pgrid, D(256), 0, stream, mo.up.ptr, mo.up.row_bytes, I(F), moe_x16, moe_yu, I(E), moe_tiles, moe_ntiles);
        hip::launch(k.moe_act_f16, D((pairs * F + 255) / 256), D(256), 0, stream, moe_yg, moe_yu, moe_x16, I(pairs * F));
        q4prof::moeSub(stream, q4prof::moe_gu);
        hip::launch(pl.g_down, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_x16, moe_yd, I(F), moe_tiles, moe_ntiles);
        mark(OpClass::matmul);
    }
    q4prof::moeSub(stream, q4prof::moe_down);
    if (ysh != 0) {
        matmul(sg, h, ffn_g, n, false);
        matmul(su, h, ffn_u, n, false);
        elementwise(k.silu_mul, ffn_g, ffn_u, n * cfg.n_ff);
        matmul(sd, ffn_g, ysh, n, false);
    }
    q4prof::moeSub(stream, q4prof::moe_shared);
    if (pl.comb_fused) {
        // feat026-moep: down + combine in one launch (moe_combine's values, or the f16-yd balance twin; counters left zeroed)
        hip::launch(pl.fdn, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_yg, moe_yd, I(F), moe_tiles, moe_ntiles,
                    moe_perm, moe_inv, moe_w, moe_sg, ysh, x, moe_cnt, I(K));
        mark(OpClass::matmul);
    } else if (pl.comb_atomic) {
        // feat026-moep fast candidate: x += sg * ysh first (moe_combine4, K = 0), then the down GEMM adds w * y by atomics
        if (ysh != 0)
            hip::launch(k.moe_combine4, pl.comb_grid, D(256), 0, stream, x, ysh, moe_sg, moe_yd, moe_inv, moe_w, I(E), I(0));
        hip::launch(pl.fdn, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_yg, I(F), moe_tiles, moe_ntiles, moe_perm,
                    moe_w, x, I(K));
        mark(OpClass::matmul);
    } else if (pl.comb_fix) {
        // v0252-8sdet (PLAN V1-140, COMB 6, fast): clear the i32 sums + counters in moe_yd (unused by this plan otherwise),
        // then the down GEMM adds w * y as fixed-point integers and the last arriver of each (token, row block) adds the
        // converted sum + sg * ysh into x - the same bits whatever order the blocks run in
        // round 4 (screen 20261124-1301: one clear per layer cost ~0.3-0.7 %): the region is cleared only when it may be
        // dirty - the first COMB 6 block after another prefill plan or the allocation, or a block needing more words than
        // the last clear covered; every gemm_moep[fq]di launch leaves the words it used zero (moe_fix_clean, scratch.h)
        const std::uint64_t fix_words = static_cast<std::uint64_t>(pl.fix_words4) * 4;
        if (moe_fix_clean < fix_words) {
            hip::launch(k.moe_fix_zero, pl.fix_zero_grid, D(256), 0, stream, moe_yd, I(pl.fix_words4));
            moe_fix_clean = fix_words;
        }
        try {
            hip::launch(pl.fdn, pl.dn_pgrid, D(256), 0, stream, mo.down.ptr, mo.down.row_bytes, I(E), moe_yg, moe_yd, I(F), moe_tiles, moe_ntiles,
                        moe_perm, moe_inv, moe_w, moe_sg, ysh, x, moe_yd + pl.fix_cnt_off, I(K), pl.fix_lim);
        } catch (...) {
            moe_fix_clean = 0;  // not known what ran: clear before the next COMB 6 block
            throw;
        }
        mark(OpClass::matmul);
    } else if (pl.skip) {
        // v0252-f5 moeskip: the dropped slots (inv -1) are left out of the sum (never comb_fused / ydh: chooseMoe)
        hip::launch(pl.comb4 ? k.moe_combine4_skip : k.moe_combine_skip, pl.comb_grid, D(256), 0, stream, x, ysh, moe_sg, moe_yd, moe_inv, moe_w, I(E),
                    I(K));
    } else {
        hip::launch(pl.ydh ? k.moe_combine4h : pl.comb4 ? k.moe_combine4 : k.moe_combine, pl.comb_grid, D(256), 0, stream, x, ysh, moe_sg, moe_yd,
                    moe_inv, moe_w, I(E), I(K));
    }
    xq_src = 0;
    x16_src = 0;
    mark(OpClass::misc);
    q4prof::moeSub(stream, q4prof::moe_comb);
}

}  // namespace whirl::qwen35
