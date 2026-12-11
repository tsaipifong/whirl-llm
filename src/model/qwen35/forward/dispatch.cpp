// Model forward, matmul dispatch (arch025-F1, moved from src/model/forward.cpp): profiler marks, GEMV / GEMM
// launches and grouping, the activation-input problems (h16Out / actCommon / rmsnormIn / gdnIn2; the choices are in
// src/ops/act.cpp since arch025-F5), the fused-path predicates (rules in ops/act.h), rmsnorm / elementwise helpers
// (Model::step moved to forward/run.cpp, arch025-n8b3).
// SPDX-License-Identifier: Apache-2.0

#include "../forward_internal.h"

#include <cstdio>  // v0252-w4a4k2 round 4: the w4s gain diagnostic line (stderr)
#include <exception>  // v0252-w4a4vram: w4qConvertAtLoad falls back on a failed allocation

namespace whirl::qwen35 {

void Context::mark(OpClass cls) {
    if (prof) prof->record(stream, cls);
}

// int8 GEMV of the matrices ws (same type and ncols) on input x (n tokens) into ys. The kernel and grid come from
// ops::chooseGemvTile / chooseGemvWide (K-1); here the input is quantized and the arguments are built. Per-row
// arithmetic is that of the single launch (class q8_row).
void Context::gemvLaunch(std::span<const Mat> ws, DevPtr xin, std::span<const DevPtr> ys, u32 n, i32 acc) {
    const Mat& w = ws[0];
    if (xq_src != xin || xq_n != n) {
        const u32 cnt = n * w.ncols;
        hip::launch(k.quantize_q8, D((cnt + 255) / 256), D(256), 0, stream, xin, xq, xd, I(cnt));
        xq_src = xin;
        xq_n = n;
        mark(OpClass::quant);
    }
    if (n <= max_small_batch) {
        gemvKernels(ws, ys, n, acc, xq, xd);
        return;
    }
    // 17..32 tokens (wide batched verify): the two-tile WMMA GEMV where the type has one
    // (weights read once), else 16-token pieces through the multi-token kernels. Either
    // way every token row is computed exactly as the one-token GEMV computes it.
    const ops::MatShape w0 = matShape(w);
    // WHIRL_HEAD_GEMVX: Model::head_gemvx, read once at the load (arch025-F7; was envFlag at every call)
    const bool head_on = w0.head && k.gemvx[ti(w.ty)] != nullptr && head_gemvx;
    const ops::GemvWide wide = ops::chooseGemvWide(w0, ws.size(), k, head_on);
    if (wide == ops::GemvWide::gemvx) {
        for (std::size_t si = 0; si < ws.size(); ++si) {
            const Mat& wi = ws[si];
            hip::launch(k.gemvx[ti(wi.ty)], ops::gemvxGrid(wi.nrows), D(256), 0, stream, wi.ptr, wi.row_bytes, xq, xd, ys[si], I(wi.ncols),
                        I(wi.nrows), acc, gate, I(n));
        }
        return;
    }
    if (wide == ops::GemvWide::head_split) {
        // output head: per range of rows, tokens [0, 16) then [n - 16, n) (rows of the overlap are
        // computed twice, to the same bits); the second pass finds the range's weights in cache
        const u32 V = w.nrows, chunk = nf().head_chunk;
        for (u32 r0 = 0; r0 < V; r0 += chunk) {
            const u32 cr = std::min(chunk, V - r0);
            for (const u32 t0 : {0u, n - max_small_batch}) {
                hip::launch(k.gemvw_head_s, ops::headSplitGrid(cr), D(256), 0, stream, w.ptr + static_cast<u64>(r0) * w.row_bytes, w.row_bytes,
                            xq + static_cast<u64>(t0) * w.ncols, xd + static_cast<u64>(t0) * (w.ncols / 32) * 4,
                            ys[0] + (static_cast<u64>(t0) * V + r0) * 4, I(w.ncols), I(cr), I(V), acc, gate);
            }
        }
        return;
    }
    for (u32 t0 = 0; t0 < n; t0 += max_small_batch) {
        const u32 nt = std::min(max_small_batch, n - t0);
        DevPtr yo[3] = {0, 0, 0};
        for (std::size_t si = 0; si < ws.size(); ++si) yo[si] = ys[si] + static_cast<u64>(t0) * ws[si].nrows * 4;
        gemvKernels(ws, std::span<const DevPtr>(yo, ws.size()), nt, acc, xq + static_cast<u64>(t0) * w.ncols,
                    xd + static_cast<u64>(t0) * (w.ncols / 32) * 4);
    }
}

// The int8 GEMV launches for n <= 16 tokens of xqp / xdp (already quantized): ops::chooseGemvTile's plan.
void Context::gemvKernels(std::span<const Mat> ws, std::span<const DevPtr> ys, u32 n, i32 acc, DevPtr xqp, DevPtr xdp) {
    ops::MatShape sh[3];
    for (std::size_t si = 0; si < ws.size(); ++si) sh[si] = matShape(ws[si]);
    ops::GemvTune tn{&gemv_r, &gemv_w, &gemv_w_head, nf().gv_nmax, &gemv_k};  // gemv_k: v0251-a6port
    {  // v0252-qwen4-gemvq: WHIRL_GEMVQW over the device profile
        const kernels::GemvqwSel e = kernels::gemvqwEnv();
        const device::Profile& pr = device::profile(arch);
        tn.qw_big = static_cast<std::uint8_t>(e.has ? e.big : pr.gemvqw_big);
        tn.qw_small = static_cast<std::uint8_t>(e.has ? e.small : pr.gemvqw_small);
        tn.qw_rows = e.has ? e.rows : pr.gemvqw_rows;
    }
    const ops::GemvPlan p = ops::chooseGemvTile(sh, ws.size(), n, k, tn);
    const i32 ncols = I(ws[0].ncols);
    if (p.grouped) {
        GvArgs g;
        u32 nb = 0;
        for (std::size_t si = 0; si < ws.size(); ++si) {
            const Mat& wi = ws[si];
            if (si == 1) g.b1 = I(nb);
            if (si == 2) g.b2 = I(nb);
            g.w[si] = wi.ptr;
            g.y[si] = ys[si];
            g.rb[si] = wi.row_bytes;
            g.n[si] = I(wi.nrows);
            nb += (wi.nrows + p.rows_per_block - 1) / p.rows_per_block;
        }
        hip::launch(p.f, p.grid[0], p.block, 0, stream, g, xqp, xdp, ncols, acc, gate);
    } else {
        for (std::size_t si = 0; si < ws.size(); ++si) {
            const Mat& wi = ws[si];
            hip::launch(p.f, p.grid[si], p.block, 0, stream, wi.ptr, wi.row_bytes, xqp, xdp, ys[si], ncols, I(wi.nrows), acc, gate);
        }
    }
}

// Matmuls (no accumulate) of ws on the same input into ys. On the int8 GEMV
// path the matrices of one type run as one grouped launch (bitwise the same).
void Context::matmulGroup(std::span<const Mat> ws, DevPtr xin, std::span<const DevPtr> ys, u32 n) {
    // v0252-qwen4-fastdmx round 2: in the GEMV range a matrix with an MXFP4 copy runs on the copy (weights.h useShadow); the
    // group is formed over what actually runs, so the copies group as MXFP4 matrices (as round 1's in-place requant did)
    if (ws.size() <= 3 && !nf().prec_dec) {
        Mat sw[3];
        bool any = false;
        for (std::size_t i = 0; i < ws.size(); ++i) {
            const bool sh = useShadow(ws[i], n, gvMax());
            sw[i] = sh ? shadowView(ws[i]) : ws[i];
            any = any || sh;
        }
        if (any) {
            matmulGroup(std::span<const Mat>(sw, ws.size()), xin, ys, n);
            return;
        }
    }
    const bool ok = nf().gv_group && k.gv_grp && n <= gvMax() && !nf().float_gemv && ops::preciseAllows(ops::BitClass::q8_row, nf().prec_dec, n, gvMax());
    if (!ok && nf().gemvh_grp && matmulGroupGemvh(ws, xin, ys, n)) return;
    // v0252-w4a4p round 2: the matrices below share one input (WHIRL_W4A4=3 packs it once for the LUT form); no input packed
    // before the group counts, and the window closes with the group
    w4q_grp = true;
    w4q_xm_src = 0;
    bool done[3] = {false, false, false};
    for (std::size_t i = 0; i < ws.size(); ++i) {
        if (done[i]) continue;
        const Mat& w = ws[i];
        if (!ok || k.gemvq[ti(w.ty)] == nullptr || w.ptr == output.ptr) {
            matmul(w, xin, ys[i], n, false);
            continue;
        }
        Mat gw[3];
        DevPtr gy[3];
        std::size_t cnt = 0;
        for (std::size_t j = i; j < ws.size(); ++j) {
            const Mat& w2 = ws[j];
            if (done[j] || w2.ty != w.ty || w2.ncols != w.ncols || w2.ptr == output.ptr) continue;
            gw[cnt] = w2;
            gy[cnt] = ys[j];
            cnt += 1;
            done[j] = true;
        }
        gemvLaunch(std::span<const Mat>(gw, cnt), xin, std::span<const DevPtr>(gy, cnt), n, 0);
        for (std::size_t j = 0; j < cnt; ++j) {
            if (gy[j] == xq_src) xq_src = 0;
            if (gy[j] == x16_src) x16_src = 0;
        }
        if (prof)
            for (std::size_t j = 0; j < cnt; ++j) prof->matmul_bytes += gw[j].row_bytes * gw[j].nrows;
        mark(head_phase ? OpClass::head : OpClass::matmul);
    }
    w4q_grp = false;
    w4q_xm_src = 0;
}

// v0252-8sdec (PLAN V1-142; rule ops::chooseGemvhGroup, kernel kernels/gfx1151/gemv_hg.hip): precise decode / verify rows
// of 2..3 matrices on the same input as ONE grouped gemvh launch - the x16 conversion of matmul (shared cache), then
// gemvhg_<T> over all their 16-row tiles; the same bits as matmul() per matrix (each tile runs gemvh_<T>'s body).
// false: not grouped (the caller runs matmul per matrix as before). Not with WHIRL_GEMVH_F32 (its own x16-free path).
bool Context::matmulGroupGemvh(std::span<const Mat> ws, DevPtr xin, std::span<const DevPtr> ys, u32 n) {
    if (ws.size() < 2 || ws.size() > 3 || nf().gemvh_f32) return false;
    ops::MatShape sh[3];
    for (std::size_t i = 0; i < ws.size(); ++i) {
        if (ws[i].ptr == output.ptr) return false;
        sh[i] = matShape(ws[i]);
    }
    const ops::GemmFlags gf = gemmFlags();
    const ops::GemvhGroupPlan gp = ops::chooseGemvhGroup(sh, ws.size(), n, true, matmulFlags(), gf, k);
    if (gp.f == nullptr) return false;
    const u32 count = n * ws[0].ncols;
    if (x16_src != xin || x16_count != count || x16_fp8) {
        hip::launch(k.f32_to_f16, D((count / 4 + 255) / 256), D(256), 0, stream, xin, x16, I(count));
        x16_src = xin;
        x16_count = count;
        x16_fp8 = false;
    }
    GvArgs g;
    for (std::size_t i = 0; i < ws.size(); ++i) {
        g.w[i] = ws[i].ptr;
        g.y[i] = ys[i];
        g.rb[i] = ws[i].row_bytes;
        g.n[i] = I(ws[i].nrows);
    }
    g.b1 = gp.b1;
    g.b2 = gp.b2;
    hip::launch(gp.f, gp.grid, gp.block, 0, stream, g, x16, I(ws[0].ncols), I(n), 0);
    for (std::size_t i = 0; i < ws.size(); ++i) {
        if (ys[i] == xq_src) xq_src = 0;
        if (ys[i] == x16_src) x16_src = 0;
        if (prof) prof->matmul_bytes += ws[i].row_bytes * ws[i].nrows;
    }
    mark(head_phase ? OpClass::head : OpClass::matmul);  // one launch, one mark (as the grouped int8 GEMV)
    return true;
}

// y[t][:] (+)= W x[t][:] for n tokens: GEMV for small n, tiled GEMM otherwise.
void Context::matmul(const Mat& w, DevPtr xin, DevPtr y, u32 n, bool accumulate) {
    // v0252-qwen4-fastdmx round 2 (PLAN V1-174): a dense Q8_0 matrix with an MXFP4 copy (fast WHIRL_FASTDMX loads) runs the
    // GEMV range (n <= gvMax(): one-token decode, MTP verify / draft) on the copy; every larger n (prefill) on the Q8_0
    if (useShadow(w, n, gvMax()) && !nf().prec_dec) {
        matmul(shadowView(w), xin, y, n, accumulate);
        return;
    }
    const i32 acc = accumulate ? 1 : 0;
    const i32 ncols = I(w.ncols);
    const i32 nrows = I(w.nrows);
    const std::size_t t = ti(w.ty);
    auto finish = [&]() {
        if (y == xq_src) xq_src = 0;
        if (y == x16_src) x16_src = 0;
        if (prof) prof->matmul_bytes += w.row_bytes * w.nrows;
        mark(head_phase ? OpClass::head : OpClass::matmul);
    };
    const ops::MatmulPath path = ops::chooseMatmulPath(matShape(w), n, matmulFlags(), k);
    if (path == ops::MatmulPath::gemvq) {
        const DevPtr yy[1] = {y};
        gemvLaunch(std::span<const Mat>(&w, 1), xin, yy, n, acc);
    } else if (path == ops::MatmulPath::gemv1) {
        const u32 rows_per_block = 8;
        hip::launch(k.gemv1[t], D((w.nrows + rows_per_block - 1) / rows_per_block), D(256), 0, stream, w.ptr, w.row_bytes, xin, y, ncols,
                    nrows, ncols, nrows, acc);
    } else if (path == ops::MatmulPath::float_gemv) {
        // f32 / f16 weights, n = 2..gvMax() (16; 17..32 in a wide verify): f32 activations through
        // gemv_<T>_8 / _4 / _1, each token bitwise == the n = 1 gemv_<T>_1 (C-13; the f16 GEMM is
        // not). A code object without the _4 / _8 instances runs the _1 kernel per token.
        const u32 rows_per_block = 8;
        const hip::Dim3 grid = D((w.nrows + rows_per_block - 1) / rows_per_block);
        for (u32 t0 = 0; t0 < n;) {
            const u32 left = n - t0;
            const u32 nt = floatGemvStep(left, k.gemv8[t] != nullptr, k.gemv4[t] != nullptr);
            const hip::Function f = nt == 8 ? k.gemv8[t] : nt == 4 ? k.gemv4[t] : k.gemv1[t];
            hip::launch(f, grid, D(256), 0, stream, w.ptr, w.row_bytes, xin + static_cast<DevPtr>(t0) * w.ncols * 4,
                        y + static_cast<DevPtr>(t0) * w.nrows * 4, ncols, nrows, ncols, nrows, acc);
            t0 += nt;
        }
    } else if (path == ops::MatmulPath::gemm_fp8) {
        // MXFP4 x fp8 (per-token scaled activations, folded block exponents)
        const u32 count = n * w.ncols;
        if (x16_src != xin || x16_count != count || !x16_fp8) {
            hip::launch(x8(k.qact_fp8, k.qact_fp8t), D(n), D(256), 0, stream, xin, x16, sx8, ncols);
            x16_src = xin;
            x16_count = count;
            x16_fp8 = true;
        }
        const ops::Gemm8Plan g8 = ops::chooseGemm8(w.nrows, n, out_h16, nf().g8t, k);
        hip::launch(g8.f, g8.grid, g8.block, 0, stream, w.ptr, w.row_bytes, w.ref, x16, sx8, y, ncols, nrows, I(n), acc);
    } else {
        const u32 count = n * w.ncols;
        // v0252-c3port (feat026-moedec L1; WHIRL_GEMVH_F32 -> nf().gemvh_f32, default off; gfx1201 only, ops::gemvhF32): a
        // precise decode / verify gemvh whose input is not in the x16 cache reads the f32 input itself (gemvhf: each
        // element rounded to f16 in the B load exactly as f32_to_f16 does) - the conversion launch goes away, the bits
        // stay those of f32_to_f16 + gemvh. x16 is not registered (later matmuls on xin take gemvhf again).
        if (nf().gemvh_f32 && (x16_src != xin || x16_count != count || x16_fp8)) {
            const ops::GemmFlags gf = gemmFlags();
            const ops::GemmPlan gp = ops::chooseGemmF16(matShape(w), n, w.tune[tuneBucket(n)], gf, k);
            if (const hip::Function hf = ops::gemvhF32(gp, w.ty, true, gf, k); hf != nullptr) {
                hip::launch(hf, gp.grid, gp.block, 0, stream, w.ptr, w.row_bytes, xin, y, ncols, nrows, I(n), acc);
                finish();
                return;
            }
        }
        if (x16_src != xin || x16_count != count || x16_fp8) {
            hip::launch(k.f32_to_f16, D((count / 4 + 255) / 256), D(256), 0, stream, xin, x16, I(count));
            x16_src = xin;
            x16_count = count;
            x16_fp8 = false;
        }
        // v0252-w4a4k2 (PLAN V1-144, kill-screen K2): the W4A4 fake-quant research arm (numerics flag w4a4_sim: fast, gfx1151,
        // dense MXFP4 models; WHIRL_W4A4_SIM, default off) on the MXFP4 GEMMs of the trunk (not the output head): the
        // activations round-trip per 32 through int4 into x16w (w4s_quant_x16; the x16 cache keeps the unquantized values for
        // every other consumer), the weights take the re-quantized grid (GemmFlags::w4s_w -> w4s_dequant_f16_mxfp4)
        const std::uint32_t sim = w.ty == GgmlType::mxfp4 && !head_phase && w.ncols % 256 == 0 ? nf().w4a4_sim : 0u;
        // v0252-w4a4p (PLAN V1-144 round 1): WHIRL_W4A4=1 sets the iu4 bit next to its reference arm wga: the PRODUCT W4A4 iu4
        // GEMM where ops::w4a4Takes accepts the matrix; any other matrix keeps the sim path of wga below (the same numbers)
        if ((sim & whirl::numerics::w4a4_iu4) != 0 && ops::w4a4Takes(matShape(w), true, k)) {
            // round 2: WHIRL_W4A4=2 / 3 take the LUT form (no weight copy) where ops::w4a4LutTakes accepts it; else round 1
            if (ops::w4a4LutTakes(matShape(w), (sim & whirl::numerics::w4a4_iu4_lut) != 0, k))
                w4qGemmLut(w, x16, y, n, acc, (sim & whirl::numerics::w4a4_iu4_xreuse) != 0,
                           ops::w4a4WideTakes(matShape(w), (sim & whirl::numerics::w4a4_iu4_wide) != 0, k),
                           ops::w4a4Occ8Takes(matShape(w), (sim & whirl::numerics::w4a4_iu4_occ8) != 0, k),  // round 3 (=5)
                           ops::w4a4RpipeTakes(matShape(w), (sim & whirl::numerics::w4a4_iu4_rpipe) != 0, k));  // v0252-w4a4lut (=6)
            else
                w4qGemm(w, x16, y, n, acc);
            finish();
            return;
        }
        DevPtr xg = x16;
        if ((sim & (whirl::numerics::w4a4_sim_a | whirl::numerics::w4a4_sim_am)) != 0 && k.w4s_qx != nullptr) {
            if (x16w == 0) x16w = alloc(x16_bytes);
            const u64 nblk = static_cast<u64>(count) / 32;
            hip::launch(k.w4s_qx, D(static_cast<u32>(std::min<u64>((nblk + 255) / 256, 65535))), D(256), 0, stream, x16, x16w, nblk,
                        I((sim & whirl::numerics::w4a4_sim_am) != 0 ? 1 : 0));
            xg = x16w;
        }
        // round 2: the weight grid (w4a4_sim bits 8..10) -> GemmFlags::w4s_w = grid + 1
        const std::uint8_t wg = (sim & whirl::numerics::w4a4_sim_w) != 0 ? static_cast<std::uint8_t>(((sim >> whirl::numerics::w4a4_sim_grid_shift) & 7u) + 1u) : 0;
        // round 3: the gain modifier (w4a4_sim bit g / r) -> GemmFlags::w4s_gain 1 (tensor) / 2 (row)
        const std::uint8_t wgain = wg == 0 ? 0 : (sim & whirl::numerics::w4a4_sim_g) != 0 ? 1 : (sim & whirl::numerics::w4a4_sim_r) != 0 ? 2 : 0;
        gemmF16(w, xg, y, n, acc, wg, wgain);
    }
    finish();
}

// The f16-activation GEMM of matmul: y[t][:] (+)= W x16in[t][:] (x16in: n rows of w.ncols f16; not registered in
// the x16 cache). The kernel, the optional dequant into w16 and the grids come from ops::chooseGemmF16 (K-2); since
// v0252-pp2k2 through ops::planGemmF16, which may split the rows into the 256-tile bulk and a gemms tail (same bits):
// each piece launches on its rows of x16in and y (row-major per token), in order.
void Context::gemmF16(const Mat& w, DevPtr x16in, DevPtr y, u32 n, i32 acc, std::uint8_t w4s_w, std::uint8_t w4s_gain) {
    ops::GemmFlags gf = gemmFlags();
    gf.w4s_w = w4s_w;  // v0252-w4a4k2 (only Context::matmul passes true)
    gf.w4s_gain = w4s_gain;  // round 3
    w4s_gain_cur = w4s_w != 0 && w4s_gain != 0 ? w4sGainsOf(w, static_cast<int>(w4s_w) - 1, w4s_gain) : 0;
    const ops::GemmPieces pc = ops::planGemmF16(matShape(w), n, w.tune[tuneBucket(n)], gf, k);
    for (std::size_t i = 0; i < pc.n; ++i) {
        const ops::GemmPiece& g = pc.p[i];
        if (pc.n == 1) {
            gemmPlanLaunch(g.plan, w, x16in, y, n, acc);
        } else {
            const u64 y_el = g.plan.y_h16 ? 2 : 4;
            gemmPlanLaunch(g.plan, w, x16in + static_cast<u64>(g.row0) * w.ncols * 2, y + static_cast<u64>(g.row0) * w.nrows * y_el, g.rows, acc);
        }
    }
}

// v0252-w4a4k2 round 3: the least-squares gains of matrix w on weight grid `grid` (mode 1 = one per tensor, 2 = one per row),
// computed once per (matrix, grid, mode) at its first use: w4s_gain_terms on the device (num / den per row, double, the
// bits of gemm_w4a4_sim.h w4s_gain_terms_row), download, ops::w4sGains on the host, upload nrows f32 gains. Cache: the
// Context's w4s_gains list (key = weight pointer + grid + mode), buffers from alloc() (kept for the Context's life; the
// switch is a fast-only research arm, so the memory is nrows x 4 bytes per matrix, ~0.5 MB for Swift).
DevPtr Context::w4sGainsOf(const Mat& w, int grid, std::uint8_t mode) {
    for (const W4sGain& e : w4s_gains)
        if (e.w == w.ptr && e.grid == grid && e.mode == mode) return e.gains;
    if (k.w4s_gterms == nullptr) throw std::runtime_error("W4A4 sim: no w4s_gain_terms kernel in this code object");
    const u64 rows = w.nrows;
    if (w4s_terms_rows < rows) {
        w4s_terms = alloc(rows * 16);
        w4s_terms_rows = rows;
    }
    hip::launch(k.w4s_gterms, D(static_cast<u32>((rows + 63) / 64)), D(64), 0, stream, w.ptr, w.row_bytes, I(w.ncols), I(w.nrows), grid, w4s_terms,
                w4s_terms + rows * 8);
    hip::streamSync(stream);
    std::vector<double> nd(static_cast<std::size_t>(rows) * 2);
    hip::download(nd.data(), w4s_terms, rows * 16);
    std::vector<float> g(static_cast<std::size_t>(rows));
    ops::w4sGains(nd.data(), nd.data() + rows, static_cast<u32>(rows), mode, g.data());
    // round 4: one diagnostic line per (matrix, grid, mode) at its first use - only reachable with a gain modifier in
    // WHIRL_W4A4_SIM (a fast-only research switch): rows, min / max gain, non-finite terms
    {
        float gmin = g.empty() ? 1.0f : g[0], gmax = gmin;
        u32 bad = 0;
        for (std::size_t r = 0; r < g.size(); ++r) {
            gmin = std::min(gmin, g[r]);
            gmax = std::max(gmax, g[r]);
            bad += !std::isfinite(nd[r]) || !std::isfinite(nd[rows + r]);
        }
        std::fprintf(stderr, "w4s gain: matrix 0x%llx %ux%u grid %d mode %s rows %llu gain min %.6g max %.6g non-finite terms %u\n",
                     static_cast<unsigned long long>(w.ptr), static_cast<unsigned>(w.nrows), static_cast<unsigned>(w.ncols), grid,
                     mode == 1 ? "g" : "r", static_cast<unsigned long long>(rows), gmin, gmax, bad);
    }
    const DevPtr buf = alloc(rows * 4);
    hip::upload(buf, g.data(), rows * 4);
    w4s_gains.push_back(W4sGain{w.ptr, grid, mode, buf});
    return buf;
}

// v0252-w4a4p (PLAN V1-144 round 1): the PRODUCT W4A4 iu4 GEMM of matrix w (kernels/gfx1151/gemm_w4a4q.hip, math
// kernels/shared/gemm_w4a4_prod.h): y[t][:] (+)= W4A4(w, x16in[t][:]) for n tokens, y f32 or f16 (out_h16, as the f16 GEMM it
// replaces). The weights are converted once per matrix, at its first use (w4qMatOf: packed int4 + f32 scale per 32 with the
// tensor gain of the reference arm wga folded in); the activations are quantized per call into w4q_x (a separate pass in
// round 1: packed int4 + step per 32).
Context::W4qMat Context::w4qMatOf(const Mat& w) {
    for (const W4qMat& e : w4q_mats)
        if (e.w == w.ptr) return e;
    const DevPtr gains = w4sGainsOf(w, 0, 1);  // the reference arm's tensor gain (grid w, mode g): the same bits as the sim
    W4qMat m;
    m.w = w.ptr;
    const u64 qbytes = static_cast<u64>(w.nrows) * w.ncols / 2, sbytes = static_cast<u64>(w.nrows) * (w.ncols / 32) * 4;
    m.wq = alloc(qbytes);
    m.ws = alloc(sbytes);
    const u64 total = static_cast<u64>(w.nrows) * (w.ncols / 32);
    hip::launch(k.w4q_wc, D(static_cast<u32>(std::min<u64>((total + 255) / 256, 65535))), D(256), 0, stream, w.ptr, w.row_bytes, m.wq, m.ws, I(w.ncols),
                I(w.nrows), gains);
    w4q_bytes += qbytes + sbytes;
    // one line per matrix at its conversion (only reachable with WHIRL_W4A4=1, a fast-only opt-in)
    std::fprintf(stderr, "w4a4 iu4: converted matrix 0x%llx %ux%u (%llu bytes, total %llu)\n", static_cast<unsigned long long>(w.ptr),
                 static_cast<unsigned>(w.nrows), static_cast<unsigned>(w.ncols), static_cast<unsigned long long>(qbytes + sbytes),
                 static_cast<unsigned long long>(w4q_bytes));
    w4q_mats.push_back(m);
    return m;
}

// v0252-w4a4vram (PLAN V1-144): the copy form's bytes for a list of matrices (context.h) - exactly the matrices the product
// branch of matmul() would convert (ops::w4a4Takes with the iu4 bit; head matrices never: the callers pass the trunk), each
// w4qMatOf's two allocations (numerics::w4a4CopyBytesOf)
u64 Context::w4qCopyBytes(const std::vector<const Mat*>& mats) const {
    u64 b = 0;
    for (const Mat* w : mats)
        if (w != nullptr && ops::w4a4Takes(matShape(*w), true, k)) b += whirl::numerics::w4a4CopyBytesOf(w->nrows, w->ncols);
    return b;
}

// v0252-w4a4vram: the copy form taken by the memory rule converts every matrix at LOAD (the explicit WHIRL_W4A4=1 keeps the
// first-use conversion): the first request does not pay 400 conversions / 800 allocations, and a failed allocation shows
// here, not in the middle of a request. On a failure every allocation made here (copies; not the gains, which the LUT form
// reads too) is freed and false is returned.
bool Context::w4qConvertAtLoad(const std::vector<const Mat*>& mats) {
    for (const Mat* w : mats) {
        if (w == nullptr || !ops::w4a4Takes(matShape(*w), true, k)) continue;
        const std::size_t a0 = allocations.size();
        try {
            (void)w4qMatOf(*w);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "w4a4 iu4: converting matrix 0x%llx at load failed (%s): the copies made at load are freed\n",
                         static_cast<unsigned long long>(w->ptr), ex.what());
            hip::sync();  // the conversions already launched write the copies freed below (handles.h: free only after the fence)
            std::vector<DevPtr> orphan;  // what w4qMatOf allocated before it threw (no free happened since a0)
            for (std::size_t i = a0; i < allocations.size(); ++i) {
                bool gain = false;
                for (const W4sGain& g : w4s_gains) gain = gain || g.gains == allocations[i].get();
                if (!gain) orphan.push_back(allocations[i].get());
            }
            for (const DevPtr q : orphan) freeAlloc(q);
            for (const W4qMat& m : w4q_mats) {
                freeAlloc(m.wq);
                freeAlloc(m.ws);
            }
            w4q_mats.clear();
            w4q_bytes = 0;
            return false;
        }
    }
    hip::sync();
    return true;
}

void Context::w4qGemm(const Mat& w, DevPtr x16in, DevPtr y, u32 n, i32 acc) {
    const W4qMat m = w4qMatOf(w);
    const u64 count = static_cast<u64>(n) * w.ncols, nblk = count / 32;
    const u64 need = count / 2 + nblk * 4;
    if (need > w4q_x_bytes) {
        if (w4q_x != 0) freeAlloc(w4q_x);
        w4q_x_bytes = std::max<u64>(need, x16_bytes);
        w4q_x = alloc(w4q_x_bytes);
    }
    const DevPtr xq = w4q_x, xs = w4q_x + count / 2;  // count / 2 is a multiple of 128 (ncols % 256 == 0)
    hip::launch(k.w4q_qx, D(static_cast<u32>(std::min<u64>((nblk + 255) / 256, 65535))), D(256), 0, stream, x16in, xq, xs, nblk);
    w4q_xm_src = 0;  // round 2: w4q_x no longer holds an MXFP4-order input
    hip::launch(k.w4q_gemm, D((n + 127) / 128, w.nrows / 128), D(256), 0, stream, m.wq, m.ws, xq, xs, y, I(w.ncols), I(w.nrows), I(n), acc,
                I(out_h16 ? 1 : 0));
}

// v0252-w4a4p round 2 (WHIRL_W4A4=2 / 3): the LUT form of the product GEMM - w4q_gemm_m reads the MXFP4 matrix itself (codes
// remapped to int4 levels in the kernel, scale = E8M0 x 12/7 x the reference arm's gain, computed in the kernel): no weight copy,
// only the nrows f32 gains of w4sGainsOf (also kept by round 1). The input is packed in the MXFP4 nibble order (w4q_quant_xm);
// with reuse (=3), inside one matmulGroup (q / k / v, gate / up, qkv / z: one input, unchanged between the calls) the packing
// of the first matrix serves the others. Codes, scales and fold order are round 1's: the outputs are bitwise WHIRL_W4A4=1's.
void Context::w4qGemmLut(const Mat& w, DevPtr x16in, DevPtr y, u32 n, i32 acc, bool reuse, bool wide, bool occ8, bool rpipe) {
    const std::size_t g0 = w4s_gains.size();
    const DevPtr gains = w4sGainsOf(w, 0, 1);  // the reference arm's tensor gain (grid w, mode g): the bits round 1 folds in
    if (w4s_gains.size() != g0) {
        w4q_lut_n += 1;
        // one line per matrix at its first use (only reachable with WHIRL_W4A4=2 / 3, a fast-only opt-in)
        std::fprintf(stderr, "w4a4 iu4 lut: matrix 0x%llx %ux%u reads the MXFP4 bytes (no weight copy; extra bytes %llu = gains; matrices %u)\n",
                     static_cast<unsigned long long>(w.ptr), static_cast<unsigned>(w.nrows), static_cast<unsigned>(w.ncols),
                     static_cast<unsigned long long>(w.nrows) * 4, w4q_lut_n);
    }
    const u64 count = static_cast<u64>(n) * w.ncols, nblk = count / 32;
    const u64 need = count / 2 + nblk * 4;
    if (need > w4q_x_bytes) {
        if (w4q_x != 0) freeAlloc(w4q_x);
        w4q_x_bytes = std::max<u64>(need, x16_bytes);
        w4q_x = alloc(w4q_x_bytes);
        w4q_xm_src = 0;
    }
    const DevPtr xq = w4q_x, xs = w4q_x + count / 2;
    if (!(reuse && w4q_grp && w4q_xm_src == x16in && w4q_xm_count == count)) {
        hip::launch(k.w4q_qxm, D(static_cast<u32>(std::min<u64>((nblk + 255) / 256, 65535))), D(256), 0, stream, x16in, xq, xs, nblk);
        w4q_xm_src = x16in;
        w4q_xm_count = count;
    }
    // round 2b (=4): the 256-token tile, 512 threads (the caller checked ops::w4a4WideTakes)
    if (wide)
        hip::launch(k.w4q_gemm_m2, D((n + 255) / 256, w.nrows / 128), D(512), 0, stream, w.ptr, w.row_bytes, gains, xq, xs, y, I(w.ncols), I(w.nrows),
                    I(n), acc, I(out_h16 ? 1 : 0));
    else  // round 3 (=5): w4q_gemm_m8, the same tile and arguments at 192 VGPRs (the caller checked ops::w4a4Occ8Takes);
          // v0252-w4a4lut (=6): w4q_gemm_mp, the same tile and arguments, remap in the compute phase (ops::w4a4RpipeTakes)
        hip::launch(occ8 ? k.w4q_gemm_m8 : rpipe ? k.w4q_gemm_mp : k.w4q_gemm_m, D((n + 127) / 128, w.nrows / 128),
                    D(256), 0, stream, w.ptr, w.row_bytes, gains, xq, xs, y, I(w.ncols), I(w.nrows), I(n), acc, I(out_h16 ? 1 : 0));
}

// one launch of an f16 GEMM plan over n rows (the body of gemmF16 before v0252-pp2k2, unchanged)
void Context::gemmPlanLaunch(const ops::GemmPlan& p, const Mat& w, DevPtr x16in, DevPtr y, u32 n, i32 acc) {
    const i32 ncols = I(w.ncols);
    const i32 nrows = I(w.nrows);
    switch (p.kind) {
        case ops::GemmKind::gemvh:
            hip::launch(p.f, p.grid, p.block, 0, stream, w.ptr, w.row_bytes, x16in, y, ncols, nrows, I(n), acc);
            return;
        case ops::GemmKind::gemms:
            hip::launch(p.f, p.grid, p.block, 0, stream, w.ptr, w.row_bytes, x16in, y, ncols, nrows, I(n), acc);
            return;
        case ops::GemmKind::gemmhq:
            hip::launch(p.f, p.grid, p.block, 0, stream, w.ptr, w.row_bytes, x16in, y, ncols, nrows, I(n), acc);
            return;
        case ops::GemmKind::gemmfq:  // v0251-a3port: gfx1151 fused-dequant MXFP4 GEMM (same ABI as gemm_c)
            hip::launch(p.f, p.grid, p.block, 0, stream, w.ptr, w.row_bytes, x16in, y, ncols, nrows, I(n), acc);
            return;
        default:
            break;
    }
    // v0252-qwen4-r97gemmo round 2: WHIRL_DBG bit 1024 = one stderr line per f16 gemmh launch (rows x K, tokens, block 512 =
    // the 16-wave twin gemmh16_f16 / gemmhh16_f16): the untimed plan trace of the shape-gated selector. Off by default.
    if (p.kind == ops::GemmKind::gemmh && (nf().dbg_flags & 1024u) != 0)
        std::fprintf(stderr, "gemmh-trace: rows %d K %d n %u block %u y_h16 %d -> %s\n", nrows, ncols, n, p.block.x, p.y_h16 ? 1 : 0,
                     p.block.x == 512 ? "gemmh16 (16-wave twin)" : "gemmh (8-wave)");
    DevPtr wptr = w.ptr;
    u64 wrb = w.row_bytes;
    if (p.dequant) {
        if (p.dq_gain) {  // v0252-w4a4k2 round 3: the gain twin takes the gain array of this matrix
            if (w4s_gain_cur == 0) throw std::runtime_error("W4A4 sim: a gain dequant plan without gains");
            hip::launch(p.dq, p.dq_grid, D(256), 0, stream, w.ptr, w.row_bytes, w16, ncols, nrows, w4s_gain_cur);
        } else {
            hip::launch(p.dq, p.dq_grid, D(256), 0, stream, w.ptr, w.row_bytes, w16, ncols, nrows);
        }
        // round 4: BOTH dequant forms leave the f16 weights in w16 (round 3 set this only for the plain one, so a gain arm's
        // GEMM read the raw MXFP4 bytes as f16: NaN logits; iso forward.dispatch w4s_gain_launch)
        wptr = w16;
        wrb = static_cast<u64>(w.ncols) * 2;
    }
    if (p.kind == ops::GemmKind::gemmh)
        hip::launch(p.f, p.grid, p.block, 0, stream, wptr, x16in, y, ncols, nrows, I(n), acc);
    else
        hip::launch(p.f, p.grid, p.block, 0, stream, wptr, wrb, x16in, y, ncols, nrows, I(n), acc);
}

// the f16 GEMM flags (precise rows, f16 outputs, the WHIRL_PREC_GEMVH / WHIRL_PREC_GS experiments, the profile's
// precise-decode geometry). The two switches are Model members since arch025-F7 (config::forwardEnv at the load;
// were function-local statics read at the first call).
ops::GemmFlags Context::gemmFlags() const {
    ops::GemmFlags f;
    f.prec_dec = nf().prec_dec;
    f.out_h16 = out_h16;
    f.h16_dq = nf().h16_dq;
    f.gemmh_on = nf().gemmh_on;
    f.gemmhq_on = nf().gemmhq_on;
    f.gemmh16 = nf().gemmh16 != 0;
    if (nf().gemmh16 == 2) {  // v0252-qwen4-r97gemmo round 2: WHIRL_GEMMH16=2 = every gemmh shape (round 1)
        f.gemmh16_rmax = UINT32_MAX;
        f.gemmh16_kmin = 0;
    }
    f.prec_gemvh = prec_gemvh;
    f.prec_gs = prec_gs;
    f.gemvh_cap = device::profile(arch).gemvh_grid_by_rows ? kernels::gemvhCap() : 0;
    // v0252-qwen4-r97dec: the multi-wave gemvh tile limit (WHIRL_GEMVHW overrides the profile)
    f.gemvhw_max_tiles = kernels::gemvhwEnv() >= 0 ? static_cast<std::uint32_t>(kernels::gemvhwEnv()) : device::profile(arch).gemvhw_max_tiles;
    f.gemms_tie_larger_bm = device::profile(arch).gemms_tie_larger_bm;
    // v0251-a3port: the gemmfq slot, WHIRL_FDQ8S when set (Model::load -> fdq >= 0), else the device default
    f.fdq = fdq >= 0 ? fdq : static_cast<int>(device::profile(arch).fdq_default);
    f.fdq_min = fdq_min;
    // v0251-a3fix: the device's slot from GemmFlags::fdq_big_min rows; WHIRL_FDQ8S set -> that slot everywhere (-1)
    f.fdq_big = fdq >= 0 ? -1 : static_cast<int>(device::profile(arch).fdq_big);
    // v0252-8sbadopt: the slots that run their grouped-raster twin, per model class (WHIRL_FDQ8S does not change it;
    // WHIRL_FQ_RASTER set leaves MatmulKernels::gemmfq_grp empty, so the bits select nothing then)
    f.fq_grp = cfg.moe ? device::profile(arch).fq_grp_moe : device::profile(arch).fq_grp_dense;
    f.gv_max = gvMax();
    // v0252-pp2k2: the GEMM token-tail split, WHIRL_GEMM_TAIL when set (Model::load -> gemm_tail >= 0), else the device default
    f.gemm_tail = gemm_tail >= 0 ? gemm_tail != 0 : device::profile(arch).gemm_tail;
    f.fq8 = fq8_slot;  // v0252-qwen4-gdnpf: set only around gdnLayer's projections
    f.fq8_grp = fq8_slot != 0 && gdn_fq8_mode >= 3;  // v0252-qwen4-gdnproj: modes 3 / 4 = the g8 twins
    f.fq8_x = fq8_slot != 0 && gdn_fq8_mode == 5;    // v0252-qwen4-8sfq8: mode 5 = c2g8 with the 8sfq8 schedule
    // v0252-qwen4-8sdfq8: the dense Q8_0 dequant plans on gemmfq8, WHIRL_DENSE_FQ8 when set (Model::load -> dense_fq8 >= 0), else
    // the device default (off everywhere until the screen)
    f.fq8_dense = dense_fq8 >= 0 ? dense_fq8 : static_cast<int>(device::profile(arch).dense_fq8);
    return f;
}

// Every fp8 activation producer writes the fragment-tiled layout and the fp8
// GEMMs run gemm8t (only when the whole kernel set is present).
// arch025-N2b: a pure predicate (numerics::Target::k_gemm8t); numerics::plan sets Flags::g8t (was set here)
bool Context::hasTiledFp8() const {
    for (std::size_t ci = 0; ci < gemm8t_cfgs.size(); ++ci)
        if (k.gemm8t[ci] == nullptr || k.gemm8th[ci] == nullptr) return false;
    if (k.qact_fp8t == nullptr || k.rmsnorm_x8t == nullptr || k.silu_mul_x8t == nullptr || k.silu_mul_x8ht == nullptr ||
        k.gated_norm_x8t == nullptr || k.gated_norm_x8ht == nullptr)
        return false;
    return true;
}

void Context::rmsnorm(DevPtr xin, DevPtr w, DevPtr out, u32 n, u32 count, u32 in_stride, u32 out_stride) {
    xq_src = 0;
    x16_src = 0;
    hip::launch(k.rmsnorm, D(count), D(256), 0, stream, xin, w, out, I(n), I(in_stride), I(out_stride), cfg.eps);
    mark(OpClass::norm);
}

// The activation-input choice (arch025-F5): ops::chooseH16Out / chooseActCommon / chooseRmsnormIn / chooseGdnIn2
// (src/ops/act.cpp). Here the matrices become ops::MatShape, the flags are gathered (the device profile's
// h16_from_candidates among them) and the norm is launched.
namespace {
// the consumers of one activation as ops shapes (every caller passes 1..4 matrices)
struct ConsumerShapes {
    ops::MatShape s[4];
    std::size_t n = 0;
    std::span<const ops::MatShape> span() const { return {s, n}; }
};
}  // namespace

ops::H16Tune Context::h16Tune() const {
    ops::H16Tune h;
    h.from_candidates = device::profile(arch).h16_from_candidates;
    h.tune_mask = tune_mask;
    h.n_choices = n_choices;
    h.h16_dq = nf().h16_dq;
    return h;
}

bool Context::h16Out(const Mat& w, u32 n, std::uint8_t cls) const { return ops::chooseH16Out(matShape(w), w.tune, n, cls, matmulFlags(), h16Tune(), k); }

std::optional<ops::ActIn> Context::actCommon(std::span<const Mat> consumers, u32 n, std::uint8_t cls) const {
    if (consumers.size() > 4) throw ModelError("ActCommonConsumers");
    ConsumerShapes cs;
    for (const Mat& w : consumers) cs.s[cs.n++] = matShape(w);
    return ops::chooseActCommon(cs.span(), n, cls, nf().act_fuse, matmulFlags(), k);
}

// Prefill rmsnorm of x (n rows of n_embd) for the matmuls `consumers`: when
// they all take the same GEMM input form, the norm writes that form (x16, +
// sx8 for fp8) directly and `out` is left unwritten (x16 is registered as its
// conversion); else a plain rmsnorm into out.
void Context::rmsnormIn(DevPtr xin, DevPtr w, DevPtr out, u32 n, std::span<const Mat> consumers, std::uint8_t cls) {
    const u32 E = cfg.n_embd;
    if (consumers.size() > 4) throw ModelError("RmsnormInConsumers");
    ConsumerShapes cs;
    for (const Mat& m : consumers) cs.s[cs.n++] = matShape(m);
    const ops::RmsnormInPlan p = ops::chooseRmsnormIn(E, cs.span(), n, cls, nf().act_fuse, nf().g8t, matmulFlags(), k);
    if (p.f != nullptr) {
        hip::launch(p.f, D(n), D(256), 0, stream, xin, w, x16, sx8, I(E), cfg.eps);
        xq_src = 0;
        x16_src = out;
        x16_count = n * E;
        x16_fp8 = p.fp8;
        mark(OpClass::norm);
        return;
    }
    rmsnorm(xin, w, out, E, n, E, E);
}

// n>16 GDN prefill with qkv / gate on fp8 and contiguous [beta; alpha] on f16:
// one rmsnorm_x8h16(t) writes both inputs (WHIRL_GDN_IN2=0 off).
bool Context::gdnIn2(const GdnW& g, u32 n) const {
    ops::GdnIn2Problem p;
    p.qkv = matShape(g.qkv);
    p.gate = matShape(g.gate);
    p.beta = matShape(g.beta);
    p.alpha = matShape(g.alpha);
    p.n = n;
    p.n_embd = cfg.n_embd;
    p.fused = fused(n);
    p.ba_buf = ba_buf != 0;
    p.ba_contiguous = rowsContiguous(g.beta, g.alpha);
    ops::GdnIn2Flags f;
    f.gdn_in2_on = nf().gdn_in2_on;
    f.gdn_ba_on = nf().gdn_ba_on;
    f.act_fuse = nf().act_fuse;
    f.g8t = nf().g8t;
    return ops::chooseGdnIn2(p, f, matmulFlags(), k);
}

// The matmul path of n rows of w: ops::chooseMatmulPath (K-1; the precise rule lives there). f32 / f16 weights
// (no int8 GEMV) at n = 2..gvMax() run the f32-activation GEMV instances, bitwise == n = 1 per token (C-13).
ops::MatShape Context::matShape(const Mat& w) const {
    ops::MatShape s;
    s.ty = w.ty;
    s.nrows = w.nrows;
    s.ncols = w.ncols;
    s.row_bytes = w.row_bytes;
    s.has_ref = w.ref != 0;
    s.head = w.ptr == output.ptr;
    return s;
}

ops::MatmulFlags Context::matmulFlags() const {
    ops::MatmulFlags f;
    f.prec_dec = nf().prec_dec;
    f.float_gemv = nf().float_gemv;
    f.fp8_prefill = nf().fp8_prefill;
    f.fp8_mask = nf().fp8_mask;
    f.mm_class = mm_class;
    f.gv_max = gvMax();
    return f;
}

// Precise decode needs, for every weight type of the model, the f16 GEMM on the quantized
// bytes (gemm_c / gemms) and, for MoE experts, the grouped f16 expert GEMMs. Returns the
// first missing piece ("" = complete).
std::string Context::precMissing() const {
    if (k.f32_to_f16 == nullptr) return "f32_to_f16";
    auto tyName = [](GgmlType t) { return std::string(gguf::typeName(t)); };
    auto gemmOk = [&](const Mat& w) {
        if (w.ptr == 0) return true;
        const std::size_t t = ti(w.ty);
        if (k.gemmc[0][t] != nullptr) return true;
        if (w.ncols % 256 == 0)
            for (std::size_t si = 0; si < k.gemms.size(); ++si)
                if (k.gemms[si][t] != nullptr) return true;
        return false;
    };
    auto moeOk = [&](const MoeW& mo) -> std::string {
        if (k.silu_mul == nullptr) return std::string("silu_mul");
        for (const Mat* e : {&mo.gate, &mo.up})
            if (k.moe_gu_f[ti(e->ty)] == nullptr) return "the f32-activation decode expert kernel for " + tyName(e->ty) + " experts";
        if (k.moe_down_f[ti(mo.down.ty)] == nullptr) return "the f32-activation decode expert kernel for " + tyName(mo.down.ty) + " experts";
        return std::string();
    };
    for (const Layer& L : layers) {
        for (const MatList lm = layerMats(L); const Mat& w : lm.slice())
            if (!gemmOk(w)) return "the f16 GEMM for " + tyName(w.ty) + " weights";
        if (L.moe) {
            if (auto m = moeOk(*L.moe); !m.empty()) return m;
        }
    }
    if (!gemmOk(output)) return "the f16 GEMM for " + tyName(output.ty) + " weights (output head)";
    if (mtp) {
        const MtpW& mw = *mtp;
        for (const Mat* w : {&mw.eh_proj, &mw.attn.q, &mw.attn.k, &mw.attn.v, &mw.attn.o, &mw.ffn_gate, &mw.ffn_up, &mw.ffn_down})
            if (!gemmOk(*w)) return "the f16 GEMM for " + tyName(w->ty) + " weights (MTP layer)";
        if (mw.moe) {
            if (auto m = moeOk(*mw.moe); !m.empty()) return m;
        }
    }
    return {};
}

// Decode fusions apply to small batches on the int8 GEMV path (ops::fusedRows).
bool Context::fused(u32 n) const { return ops::fusedRows(n, small_max, nf().float_gemv, nf().no_fuse); }

bool Context::fusedDecode() const {
    if (!fused(max_small_batch)) return false;
    for (const Layer& L : layers) {
        if (L.kind != LayerKind::gdn) continue;
        if (!ops::gdnAbFusable(matShape(L.gdn.beta), matShape(L.gdn.alpha), k) || !ops::gdnDecodeShape(cfg.d_conv, cfg.d_state, cfg.headV(), cfg.convCh()))
            return false;
    }
    return true;
}

// MoE: balance / fast with WHIRL_MOE_WIDE=1 only (17..32 rows on the int8 decode experts, see
// moeBlock); precise MoE keeps 16-row verifies (ops::wideAllowed)
bool Context::wideCapable() const {
    return ops::wideAllowed(nf().wide_verify, cfg.moe, nf().moe_wide, nf().prec_dec) && fusedDecode() && ops::wideKernels(k);
}

bool Context::wideOk() const { return wideCapable() && gdn_replay; }

// v0252-e1s8 (E1 in snapshot mode): select verifies need snapshot mode, the fused segment kernels and a code object whose
// fused DeltaNet kernels read GdnSeg::pend as the select mode (the gfx1151 set; the gfx1201 set reads it as replay)
// v0252-e1s8 round 2 (A): context.h (here next to selectOk: every forward.* module that links dispatch.cpp has it)
bool Context::selectTwinsOk() const { return k.caps.gdn_select && k.gdn_conv_l2_sel != nullptr && k.gdn_step_norm_sel != nullptr; }

bool Context::selectOk() const { return !gdn_replay && selectTwinsOk() && fusedDecode(); }

// v0252-gdnrep (context.h): the gfx1151 replay twins (kernels/gfx1151/gdn_replay.hip) for replay tables when the shipping
// entries cannot replay (and the object has the twins: Caps::gdn_replay_twins); the gfx1201 object and every table without
// pend keep the shipping entries
bool Context::isReplayTwin(const GdnSegs& segs) const {
    if (!gdn_replay || k.caps.gdn_replay || !k.caps.gdn_replay_twins) return false;
    for (const GdnSeg& g : segs.s)
        if (g.pend != 0) return true;
    return false;
}

Context::GdnDecodeFns Context::replayCommitFns() const {
    GdnDecodeFns f;
    const bool tw = !k.caps.gdn_replay && k.caps.gdn_replay_twins;
    f.conv = tw ? k.gdn_conv_l2_rep : k.gdn_conv_l2;
    f.step = tw ? k.gdn_step_norm_rep : k.gdn_step_norm;
    return f;
}

void Context::rmsnormQ8(DevPtr xin, DevPtr w, DevPtr out, u32 n) {
    hip::launch(k.rmsnorm_q8, D(n), D(1024), 0, stream, xin, w, out, xq, xd, I(cfg.n_embd), cfg.eps);
    xq_src = out;
    xq_n = n;
    x16_src = 0;
    mark(OpClass::norm);
}

// v0252-qwen4-hc: a block input with no norm in front (context.h). Only the hyper-connection forward calls it (runHc, and
// ffnBlock / moeBlock with post_norm 0); the qwen35 path never does.
void Context::plainInput(DevPtr in, u32 n, bool quant) {
    xq_src = 0;
    x16_src = 0;
    if (!quant) return;
    const u32 cnt = n * cfg.n_embd;
    hip::launch(k.quantize_q8, D((cnt + 255) / 256), D(256), 0, stream, in, xq, xd, I(cnt));
    xq_src = in;
    xq_n = n;
    mark(OpClass::quant);
}

void Context::elementwise(hip::Function f, DevPtr a, DevPtr b, u32 n) {
    xq_src = 0;
    x16_src = 0;
    hip::launch(f, D((n + 255) / 256), D(256), 0, stream, a, b, I(n));
    mark(OpClass::misc);
}

}  // namespace whirl::qwen35
