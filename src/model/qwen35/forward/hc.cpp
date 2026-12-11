// Model forward, the hyper-connection residual of qwen4exp (v0252-qwen4-hc, PLAN V1-160; ADR-0028 amendment 1): the layer
// loop runHc that Context::run takes when hc::hcPath(cfg) (a qwen35 / qwen35moe model never comes here), the mixer
// hcMixRows (grouped RMSNorm -> down (+ inject) -> silu(./hc) -> up -> sigmoid gate -> stream mean) and the combine
// hcCombine (res[s] += block_out * 2 sigmoid(inject[s])). Formulas: llama.cpp b12969 src/models/qwen4exp.cpp
// build_hc_mix / build_hc_combine (progress\v0252-qwen4-hc.PRIOR_ART.md section 1); the CPU reference is whirl/hc.h.
// SPDX-License-Identifier: Apache-2.0
//
// v0252-qwen4-hcgpu (PLAN V1-166): everything on the device, no host copy and no sync of the streams between layers
// (V1-160 read the streams back around every sub-block: 654 copies per decode token). Per sub-block: hc_comb_norm
// (the previous combine fused with this mixer's grouped RMSNorm, as gufo HcCombine; the init of the streams is its op 2),
// the down(/inject) matmul, hc_lo (scale, silu, inject split), the up matmul, hc_gate_mean (= llama.cpp
// dsv4_hc_pre_gated); the combine is hc_comb_norm op 1 (= dsv4_hc_post). Kernels: kernels/gfx1151/hc_rows.hip, math
// kernels/shared/hc_rows.h (progress\v0252-qwen4-hcgpu.PRIOR_ART.md). With WHIRL_Q4PROF on, the combine and the next norm
// launch separately (same kernel, same arithmetic per element, so the same bits) to keep the hc.comb_* and hc.mix_*
// stages apart. PLE (forward/ple.cpp) still reads the streams back at its one layer (not this item). v0252-qwen4-dgraph:
// the decode step is captured (decodeStepHc, at the end of this file) as two graphs split at the PLE layer. The blocks
// keep their "add into x" contract: x is zeroed before each block, so after it x holds exactly the block output (0 + v is
// exact in f32).

#include "../forward_internal.h"

#include <algorithm>
#include <cstdio>
#include <string>

#include "whirl/hc.h"
#include "whirl/qsa.h"  // v0252-qwen4-qsa: qsaPath
#include "q4prof.h"     // v0252-qwen4-prof: WHIRL_Q4PROF stage timer (default off)

namespace whirl::qwen35 {

void Context::hcToDev(DevPtr dst, const std::vector<float>& v, u64 count) {
    hip::streamSync(stream);
    const auto t = q4prof::on() ? q4prof::Clock::now() : q4prof::Clock::time_point{};
    hip::upload(dst, v.data(), static_cast<std::size_t>(count * 4));
    q4prof::xfer(t);
    // the conversion caches are keyed by pointer: an upload behind their back makes them stale
    xq_src = 0;
    x16_src = 0;
}

void Context::hcEnsure() {
    if (hcb.res != 0) return;
    const u64 B = max_batch;
    const u64 W = cfg.q4.hcWidth(cfg.n_embd);
    const u64 lo = static_cast<u64>(cfg.q4.hc_rank) + cfg.q4.hc_count;
    hcb.res = alloc(B * W * 4);
    hcb.xn = alloc(B * W * 4);
    hcb.gate = alloc(B * std::max<u64>(W, cfg.q4.hc_count) * 4);
    hcb.lo = alloc(B * lo * 4);
    hcb.loa = alloc(B * std::max<u64>(cfg.q4.hc_rank, 1) * 4);
    hcb.inj = alloc(B * std::max<u64>(cfg.q4.hc_count, 1) * 4);
    hcb.zero = allocZero(B * cfg.n_embd * 4);
    // v0252-qwen4-hcfuse: the split-K partials of hc_down_ps_q8_0 (only a prefill takes it: max_batch > small_max)
    if (k.hc_down_ps_q8_0 != nullptr && k.hc_lo_ps != nullptr && B > small_max) hcb.dnp = alloc(static_cast<u64>(hc_dnk_splits) * B * hc_dnk_rows * 4);
    // v0252-qwen4-r97hcdn / -r97hcgap / -hcdnrdef: the numerics flag hc_dnr (the card's per-mode default, WHIRL_HC_DNR overrides;
    // numerics::parseHcDnr): S = code & 0xff K slices (2 / 4 / 8 / 16) with hc_dnr_q8_0, numerics::hc_dnr_m64 = hc_dnr64_q8_0,
    // numerics::hc_dnr_f16 = dequant_f16 + hc_dnr_f16; 0 (precise, gfx1151, no HC split-K kernel) = off
    if (hcb.dnr_mode < 0) {
        const std::uint32_t code = nf().hc_dnr;
        hcb.dnr_mode = 0;
        if (code != 0) {
            const std::uint32_t S = code & 0xffu;
            const bool m64 = (code & whirl::numerics::hc_dnr_m64) != 0;
            const bool f16w = (code & whirl::numerics::hc_dnr_f16) != 0;
            const hip::Function f = m64 ? k.hc_dnr64_q8_0 : f16w ? k.hc_dnr_f16 : k.hc_dnr_q8_0;
            const bool dq_ok = !f16w || k.dequant_f16[ti(GgmlType::q8_0)] != nullptr;
            if (S > 0 && f != nullptr && dq_ok && k.hc_lo_ps != nullptr) {
                hcb.dnr_mode = 1;
                hcb.dnr_s = static_cast<std::uint8_t>(S);
                hcb.dnr_m64 = m64;
                hcb.dnr_f16 = f16w;
            }
            // one line, so a stale code object (12-09 lesson) is never silent; the screens count "split-K on"
            const char* what = hcb.dnr_mode > 0 ? (m64    ? "hc_dnr64_q8_0 split-K on (balance / fast prefill)"
                                                   : f16w ? "dequant_f16 + hc_dnr_f16 split-K on (balance / fast prefill)"
                                                          : "hc_dnr_q8_0 split-K on (balance / fast prefill)")
                                                : "kernel not in the code object: off";
            std::fprintf(stderr, "whirl: hc_dnr=%u%s: %s\n", S, m64 ? "m" : f16w ? "f" : "", what);
        }
    }
    if (hcb.dnr_mode > 0 && B > small_max) hcb.dnrp = alloc(static_cast<u64>(hcb.dnr_s) * B * hc_dnk_rows * 4);
}

// v0252-qwen4-r97hcdn / -r97hcgap (PLAN V1-169): the down(/inject) GEMM of a balance / fast prefill mixer as hc_dnr_q8_0 /
// hc_dnr64_q8_0 (gfx1201, kernels/gemm_hcdnr.hip: gemmh's main loop over one of S K slices, partials into dnrp) + hc_lo_ps. Why
// (r97hcgap, RGP at peak clock, scratch/qwen4_r97hcgap): the tuned plan's gemmh_f16 (24 workgroups at n 2027) takes 213 us with
// x16 in cache but 342 us after the norm that writes x16 (the norm moves ~165 MB, so x16 comes from DRAM) - 24 workgroups cannot
// hide the DRAM latency; S x more workgroups can. Not precise (prec_dec), not a decode / verify / MTP draft step (rows <= small_max).
bool Context::hcDnr(const Mat& dw, u32 n) {
    return hcb.dnr_mode > 0 && hcb.dnrp != 0 && n > small_max && n <= max_batch && !nf().prec_dec && dw.ty == GgmlType::q8_0 &&
           dw.nrows <= hc_dnk_rows && dw.ncols % (32 * hcb.dnr_s) == 0 && static_cast<u64>(n) * dw.ncols * 2 <= x16_bytes;
}

// v0252-qwen4-hcfuse (PLAN V1-175): the down(/inject) GEMM of a balance / fast prefill mixer as hc_down_ps_q8_0 + hc_lo_ps
// (kernels/gfx1151/gemm_hcdn.hip). Not precise (prec_dec: precise keeps the tuned GEMM's one WMMA chain over K), not a decode /
// verify / MTP draft step (rows <= small_max: the decode graphs are unchanged). Opt-in: WHIRL_HC_DNK=1 (unset / other: the
// tuned GEMM), because the 8060S screen (2026-12-08) had it slower at 2k on every round: per call 1.82 vs 1.24 ms (n 2027,
// Q4PROF) - the tuned f16 GEMM after f32_to_f16 runs at about 11 TF/s, this kernel at about 6 (progress/v0252-qwen4-hcfuse.HANDOFF.md).
bool Context::hcDnk(const Mat& dw, u32 n) {
    if (hcb.dnk_mode < 0) {
        const auto v = platform::env::get("WHIRL_HC_DNK");
        hcb.dnk_mode = (v && *v == "1") ? 1 : 0;
    }
    return hcb.dnk_mode > 0 && hcb.dnp != 0 && n > small_max && n <= max_batch && !nf().prec_dec && dw.ty == GgmlType::q8_0 &&
           dw.nrows <= hc_dnk_rows && dw.ncols % (32 * hc_dnk_splits) == 0;
}

// v0252-qwen4-prefill (PLAN V1-175): hc_comb_norm grid (n, hc); with a norm (gamma) on a prefill forward (n > small_max: never a
// decode / verify step, so the decode graphs are unchanged) and hc_comb_norm_h in the code object, the same launch also stores
// (_Float16) of every norm value into x16 - exactly f32_to_f16's rounding - and registers x16 as hcb.xn's conversion, so the
// down / inject GEMM's f32_to_f16 pass over [n][hc E] goes away; res / xn bits as hc_comb_norm (same arithmetic). Opt-in:
// WHIRL_HC_XH=1 (any other value or unset: the previous launches), because the paired screen (2026-12-07, 3 rounds) was open:
// precise pp +0.57 % +- 0.72, balance +0.47 % +- 1.66 (progress/v0252-qwen4-prefill.HANDOFF.md).
void Context::hcNormLaunch(DevPtr res, DevPtr xin, DevPtr inj, DevPtr gamma, u32 n, int op, bool allow_h) {
    const u32 E = cfg.n_embd;
    const u32 HC = cfg.q4.hc_count;
    // v0252-qwen4-r97up16 (PLAN V1-169): the numerics flag hc_xnh (v0252-qwen4-xnhdef: the card's per-mode default in the plan,
    // device::Profile::hc_xnh_balance / _fast - since x16cap balance and fast on both cards; WHIRL_HC_XNH=1 / =0 force it on / off; precise
    // never): a balance / fast prefill norm (rows > small_max, not prec_dec: precise and every decode / verify step keep their kernels) writes res and the
    // grouped norm ONLY as f16 into x16 (hc_comb_norm_v4xh: hc_comb_norm_v4's arithmetic, then (_Float16)), registered as hcb.xn's
    // x16 conversion; hcMixRows then feeds the down(/inject) GEMM from x16 and runs hc_up_gm2vh_q8_0, whose epilogue reads that
    // f16 xn (a mixer whose consumers need the f32 xn recomputes it: hcMixRows). Why: the f32 xn (67 MB at n 2027) plus a separate
    // f32_to_f16 (205 us per mixer on the R9700); writing an f16 copy beside the f32 xn (WHIRL_HC_XN16) pushed the down GEMM's
    // input out of the 64 MB Infinity Cache (KB v0252-qwen4-hcxn16:r9700-loss-rootcause-rgp). xn as an f16 intermediate: balance /
    // fast only (other output bits). v0252-qwen4-xnh8s: the gfx1151 code object has its own hc_comb_norm_v4xh
    // (kernels/gfx1151/hc_rows2h.hip) and the up kernel hc_up_gm_q8_0h (hc_up_gm_q8_0 reading the f16 xn); gfx1201 keeps
    // hc_up_gm2vh_q8_0. Either up kernel enables the branch (hcMixRows picks the one its up path uses).
    const bool xnh_up = k.hc_up_gm2vh_q8_0 != nullptr || k.hc_up_gm_q8_0h != nullptr;
    if (hcb.xnh_mode < 0) {  // the one log line (the launch below reads the flag itself: a mode change re-plans nf())
        hcb.xnh_mode = nf().hc_xnh ? 1 : 0;
        if (hcb.xnh_mode > 0)
            std::fprintf(stderr, "whirl: hc_xnh on: %s\n",
                         k.hc_comb_norm_v4xh == nullptr || !xnh_up ? "hc_comb_norm_v4xh / hc_up_gm2vh_q8_0 not in the code object: f32 xn kept"
                         : k.hc_up_gm2vh_q8_0 != nullptr
                             ? "HC norm keeps xn only as f16 (hc_comb_norm_v4xh + hc_up_gm2vh_q8_0, balance / fast prefill)"
                             : "HC norm keeps xn only as f16 (hc_comb_norm_v4xh + hc_up_gm_q8_0h, balance / fast prefill)");
    }
    const u64 count = static_cast<u64>(n) * cfg.q4.hcWidth(E);
    if (gamma != 0) hcb.xn_h = false;
    if (allow_h && gamma != 0 && nf().hc_xnh && k.hc_comb_norm_v4xh != nullptr && xnh_up && n > small_max &&
        !nf().prec_dec && E % 4 == 0 && E <= 2048 && count * 2 <= x16_bytes && (x16 & 7) == 0) {
        // v0252-qwen4-8hcn (PLAN V1-169): hc_comb_norm_v4xt = the same kernel token-major (grid (n): one block per token and its 4
        // streams, so x is read once instead of up to 4 times from DRAM; bit-identical, kt bench hcn). WHIRL_HC_XNT=0: the (n, hc) grid.
        if (hcb.xnt_mode < 0) {
            const auto v = platform::env::get("WHIRL_HC_XNT");
            hcb.xnt_mode = (v && *v == "0") ? 0 : 1;
        }
        if (hcb.xnt_mode > 0 && k.hc_comb_norm_v4xt != nullptr && HC == 4)
            hip::launch(k.hc_comb_norm_v4xt, D(n), D(256), 0, stream, res, xin, inj, gamma, x16, I(E), I(HC), I(op), cfg.eps);
        else
            hip::launch(k.hc_comb_norm_v4xh, D(n, HC), D(256), 0, stream, res, xin, inj, gamma, x16, I(E), I(HC), I(op), cfg.eps);
        x16_src = hcb.xn;
        x16_count = static_cast<u32>(count);
        x16_fp8 = false;
        hcb.xn_h = true;
        return;
    }
    // v0252-qwen4-x16cap: say once per process when only x16's size kept a balance / fast prefill off the f16-xn norm (before the
    // fix every Qwen4 forward over 2048 rows, i.e. every 8k prompt; x16Bytes now covers hc E, so this is a guard only)
    if (allow_h && gamma != 0 && nf().hc_xnh && k.hc_comb_norm_v4xh != nullptr && xnh_up && n > small_max && !nf().prec_dec &&
        count * 2 > x16_bytes) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "whirl: hc_xnh skipped at %u rows: x16 %llu MiB < %llu MiB (f32 xn + f32_to_f16 kept)\n", n,
                         static_cast<unsigned long long>(x16_bytes >> 20), static_cast<unsigned long long>((count * 2) >> 20));
        }
    }
    if (hcb.xh_mode < 0) {
        const auto v = platform::env::get("WHIRL_HC_XH");
        hcb.xh_mode = (v && *v == "1") ? 1 : 0;
    }
    if (gamma != 0 && hcb.xh_mode > 0 && k.hc_comb_norm_h != nullptr && n > small_max && count * 2 <= x16_bytes) {
        hip::launch(k.hc_comb_norm_h, D(n, HC), D(256), 0, stream, res, xin, inj, gamma, hcb.xn, x16, I(E), I(HC), I(op), cfg.eps);
        x16_src = hcb.xn;
        x16_count = static_cast<u32>(count);
        x16_fp8 = false;
        return;
    }
    // v0252-qwen4-hcfuse c3: hc_comb_norm_v4 (float4 accesses, kernels/shared/hc_rows2_kernels.h) on a balance / fast prefill: the
    // sum of squares in another order than hc_comb_norm (other xn bits), so never precise and never a decode / verify step (rows <=
    // small_max: the decode graphs keep hc_comb_norm). Default on the gfx1151 set only (the code object has hc_up_gm_q8_0): the 8060S
    // screen (2026-12-08, 6 rounds) had 2k balance +2.63 % +- 2.30 and 8k fast +0.93 % +- 0.90, the R9700 screen every cell open
    // around 0 (progress/v0252-qwen4-hcfuse.HANDOFF.md). WHIRL_HC_CNV=0: off, =1: on (either set).
    if (hcb.cnv_mode < 0) {
        const auto v = platform::env::get("WHIRL_HC_CNV");
        hcb.cnv_mode = !v ? (k.hc_up_gm_q8_0 != nullptr ? 1 : 0) : *v == "1" ? 1 : 0;
    }
    const bool v4 = hcb.cnv_mode > 0 && k.hc_comb_norm_v4 != nullptr && n > small_max && !nf().prec_dec && E % 4 == 0 && E <= 2048;
    hip::launch(v4 ? k.hc_comb_norm_v4 : k.hc_comb_norm, D(n, HC), D(256), 0, stream, res, xin, inj, gamma, hcb.xn, I(E), I(HC), I(op), cfg.eps);
    if (gamma != 0 && x16_src == hcb.xn) x16_src = 0;  // xn rewritten behind the conversion cache
}

// The mixer over rows [0, n) of res ([n][hc E] f32 on the device) into out ([n][E] f32 on the device); keep_inject: the
// [n][hc] scatter weights (already * 1/hc) into hcb.inj (the layer mixers; the head mixers have none). normed: hcb.xn
// already holds w's grouped norm of these rows (written by the hcCombine before it). Device only: no copy, no sync.
void Context::hcMixRows(const HcMixW& w, DevPtr res, u32 n, DevPtr out, bool keep_inject, bool normed) {
    const u32 E = cfg.n_embd;
    const u32 HC = cfg.q4.hc_count;
    const u32 R = cfg.q4.hc_rank;
    if (w.norm == 0 || w.up.ptr == 0 || (w.down.ptr == 0 && w.down_inject.ptr == 0)) throw ModelError("HcUnsupported", "hyper-connection mixer not bound");
    q4prof::subBegin(stream);
    // hcb.xn / hcb.loa are rewritten by kernels below (or by the combine before): the conversion caches keyed by pointer are stale
    // - except x16 registered for hcb.xn by the combine's hc_comb_norm_h (hcNormLaunch: these rows' f16 norm, just written)
    xq_src = 0;
    if (!(normed && x16_src == hcb.xn && x16_count == static_cast<u64>(n) * cfg.q4.hcWidth(E) && !x16_fp8)) x16_src = 0;
    if (!normed) {
        hcNormLaunch(res, DevPtr{0}, DevPtr{0}, w.norm, n, 0);
        q4prof::sub(stream, q4prof::mix_gpu_norm);  // v0252-qwen4-prefill: the norm apart from the down GEMM (timer only)
    }
    const bool merged = w.down_inject.ptr != 0;
    const u32 nlo = merged ? R + HC : R;
    const Mat& dw = merged ? w.down_inject : w.down;
    const bool dnk = hcDnk(dw, n);
    const bool dnr = !dnk && hcDnr(dw, n);  // v0252-qwen4-r97hcgap: reads the f16 xn in x16 like the tuned f16 path (XNH stays valid)
    const bool split_inj = keep_inject && !merged && w.inject.ptr != 0;
    // (the up GEMM's kernel choice is read here, before the down GEMM: WHIRL_HC_XNH below needs it; host reads only)
    // v0252-qwen4-prefill c4 (PLAN V1-175): on a prefill the up GEMM and hc_gate_mean run as one kernel (hc_up_gm_q8_0: the
    // [n][hc E] f32 gate never goes through memory; gate bits = gemm_wmma_impl's = every tuned choice's, then hcr_gate_mean
    // in the same order). WHIRL_HC_UPGM=0: off (the tuned up GEMM + hc_gate_mean).
    if (hcb.upgm_mode < 0) {
        const auto v = platform::env::get("WHIRL_HC_UPGM");
        hcb.upgm_mode = (v && *v == "0") ? 0 : 1;
    }
    // v0252-qwen4-hcfuse c4: the retiled kernel hc_up_gm2_q8_0 (64 e x 4 streams x 64 / 128 tokens per block, gate mean in
    // registers). On gfx1151 it has hc_up_gm_q8_0's WMMA chain and epilogue (same bits: every mode); gfx1201 has no hc_up_gm_q8_0
    // and its chain need not be the tuned up GEMM's, so there only a balance / fast prefill (rows > small_max, not prec_dec).
    // WHIRL_HC_UPGM2: unset = on where the code object has no hc_up_gm_q8_0 (gfx1201), off on gfx1151 (the 8060S microbenchmark,
    // 2026-12-08: 64 tokens 1.14 vs 0.97 ms, 128 tokens 0.94 vs 0.97 ms at n 2027 - not faster; the R9700 screen: fast pp 2k
    // +2.44 % +- 0.43, 8k +1.05 % +- 0.06 against the tuned GEMM + hc_gate_mean); =1 on (64 tokens); =b on, 128
    // tokens per block (gfx1151 only); =0 off (hc_up_gm_q8_0 / the tuned GEMM + hc_gate_mean).
    if (hcb.upgm2_mode < 0) {
        const auto v = platform::env::get("WHIRL_HC_UPGM2");
        hcb.upgm2_mode = !v ? (k.hc_up_gm_q8_0 == nullptr ? 1 : 0) : *v == "b" ? 2 : *v == "1" ? 1 : 0;
    }
    // v0252-qwen4-r97hcup: hc_up_gm2v_q8_0 (gfx1201 only) runs where hc_up_gm2_q8_0 would run: the same GEMM and per-element
    // gate mean, the epilogue staged through LDS so xn / out move as float4. v0252-qwen4-r97hcupdef (PLAN V1-169): the default
    // where the code object has it (speed_defaults.tsv row hc-upepi-gfx1201; R9700 Qwen4 balance pp 8k +0.68 % +- 0.42, 96k
    // +0.69 % +- 0.16): WHIRL_HC_UPEPI unset = on, "0" = off (hc_up_gm2_q8_0), "1" = on; gfx1151 has no hc_up_gm2v_q8_0 and keeps
    // its path. Precise is untouched: g2_ok below still needs !prec_dec where hc_up_gm_q8_0 is absent.
    // v0252-qwen4-8shcup (PLAN V1-169): the same switch on gfx1151 takes hc_up_gmv_q8_0 / hc_up_gmv_q8_0h where hc_up_gm_q8_0 /
    // hc_up_gm_q8_0h would run (64 e x 128 tokens per block, gates staged in LDS, float4 xn / out; the same bits, so every mode incl. precise);
    // "0" keeps the scalar-epilogue kernels.
    if (hcb.upepi_mode < 0) {
        const auto v = platform::env::get("WHIRL_HC_UPEPI");
        hcb.upepi_mode = !v ? 1 : *v == "0" ? 0 : 1;
        // asked for explicitly but absent from the loaded code object (e.g. a stale build): say so once instead of a silent
        // fallback (12-09: a capture ran hc_up_gm2_q8_0 under WHIRL_HC_UPEPI=1 because the gfx1201 hsaco predated the kernel);
        // unset stays quiet (the 8060S has no such kernel by design)
        if (v && hcb.upepi_mode > 0)
            std::fprintf(stderr, "whirl: WHIRL_HC_UPEPI=%s: %s\n", v->c_str(),
                         k.hc_up_gm2v_q8_0 != nullptr  ? "hc_up_gm2v_q8_0 on (balance / fast prefill)"
                         : k.hc_up_gmv_q8_0 != nullptr ? "hc_up_gmv_q8_0 / hc_up_gmv_q8_0h on (prefill, same bits)"
                                                       : "hc_up_gm2v_q8_0 / hc_up_gmv_q8_0 not in the code object: scalar epilogue kept");
        // v0252-qwen4-8shcupo: say once which up GEMM the f16-xn path takes when flag hc_upocc8s is on (WHIRL_HC_UPOCC8S or the
        // card's row), so a screen / capture can be checked against a stale code object
        const u32 oc = nf().hc_upocc8s;
        if (oc >= 1 && oc <= 4)
            std::fprintf(stderr, "whirl: hc_upocc8s=%u: %s\n", static_cast<unsigned>(oc),
                         k.hc_up_gmo_q8_0h[oc - 1] != nullptr ? "hc_up_gmo_q8_0h variant on where hc_up_gmv_q8_0h runs (f16-xn prefill, same bits)"
                                                              : "hc_up_gmo_q8_0h variant not in the code object: hc_up_gmv_q8_0h kept");
    }
    const hip::Function g2 = hcb.upgm2_mode == 2 && k.hc_up_gm2b_q8_0 != nullptr ? k.hc_up_gm2b_q8_0
                             : hcb.upgm2_mode >= 1 && hcb.upepi_mode > 0 && k.hc_up_gm2v_q8_0 != nullptr ? k.hc_up_gm2v_q8_0
                             : hcb.upgm2_mode >= 1                                ? k.hc_up_gm2_q8_0
                                                                                  : nullptr;
    const bool g2_ok = g2 != nullptr && E % 64 == 0 && (k.hc_up_gm_q8_0 != nullptr || (n > small_max && !nf().prec_dec));
    // v0252-qwen4-8shcup: where hc_up_gm_q8_0 / hc_up_gm_q8_0h run (no UPGM2 kernel chosen), hc_up_gmv_q8_0 / _h instead
    // (WHIRL_HC_UPEPI unset / "1"; "0" = the scalar-epilogue kernels): same bits, needs E % 64 and a 16-byte aligned out (the
    // launches below also check the xn base: f32 16 bytes, f16 8 bytes)
    const bool upv = hcb.upepi_mode > 0 && k.hc_up_gmv_q8_0 != nullptr && k.hc_up_gmv_q8_0h != nullptr && E % 64 == 0 && (out & 15) == 0;
    const bool up_fused = hcb.upgm_mode > 0 && (k.hc_up_gm_q8_0 != nullptr || g2_ok) && n > 64 && HC == 4 && w.up.ty == GgmlType::q8_0 &&
                          E % 16 == 0 && w.up.ncols % 64 == 0 && w.up.nrows == HC * E;
    // v0252-qwen4-r97up16: the norm left xn only as f16 in x16 (hcNormLaunch, WHIRL_HC_XNH=1). Its consumers here: the down(/inject)
    // GEMM (matmul's f16 path takes the registered x16, no f32_to_f16) and hc_up_gm2vh_q8_0's epilogue. Any other consumer of the
    // f32 xn (hc_down_ps_q8_0 of WHIRL_HC_DNK, a GEMV / fp8 matmul path, hc_up_gm2 / gm2b / gm / hc_gate_mean, an unaligned out)
    // gets the f32 norm recomputed from res first (hc_comb_norm(_v4) op 0: the same rows the combine just wrote).
    bool xnh = hcb.xn_h && x16_src == hcb.xn && x16_count == static_cast<u64>(n) * cfg.q4.hcWidth(E) && !x16_fp8;
    if (xnh) {
        const auto f16In = [&](const Mat& m) { return ops::chooseMatmulPath(matShape(m), n, matmulFlags(), k) == ops::MatmulPath::gemm_f16; };
        // gfx1201: hc_up_gm2v_q8_0's path -> hc_up_gm2vh_q8_0 (float4 out: 16-byte aligned); v0252-qwen4-xnh8s gfx1151: the
        // hc_up_gm_q8_0 path (no UPGM2 kernel chosen) -> hc_up_gm_q8_0h
        const bool up_h = g2_ok ? g2 == k.hc_up_gm2v_q8_0 && k.hc_up_gm2vh_q8_0 != nullptr && (out & 15) == 0
                                : k.hc_up_gm_q8_0 != nullptr && k.hc_up_gm_q8_0h != nullptr;
        xnh = !dnk && f16In(dw) && (!split_inj || f16In(w.inject)) && up_fused && up_h;
    }
    if (hcb.xn_h && !xnh) {
        hcNormLaunch(res, DevPtr{0}, DevPtr{0}, w.norm, n, 0, false);
        x16_src = 0;
    }
    if (dnk)  // v0252-qwen4-hcfuse: split-K partials straight from f32 xn (no f32_to_f16 pass); hc_lo_ps adds them below
        hip::launch(k.hc_down_ps_q8_0, D((n + 63) / 64, hc_dnk_splits), D(256), 0, stream, dw.ptr, dw.row_bytes, hcb.xn, hcb.dnp, I(dw.ncols),
                    I(dw.nrows), I(n), I(dw.ncols / hc_dnk_splits), static_cast<u64>(n) * dw.nrows);
    else if (dnr) {  // v0252-qwen4-r97hcdn / -r97hcgap: x16 = the f16 xn (registered by the XNH norm, else the matmul's f32_to_f16)
        const u32 count = n * dw.ncols;
        if (x16_src != hcb.xn || x16_count != count || x16_fp8) {
            hip::launch(k.f32_to_f16, D((count / 4 + 255) / 256), D(256), 0, stream, hcb.xn, x16, I(count));
            x16_src = hcb.xn;
            x16_count = count;
            x16_fp8 = false;
        }
        const u32 S = hcb.dnr_s;
        const u32 bm = hcb.dnr_m64 ? 64 : 128;
        if (hcb.dnr_f16) {  // v0252-qwen4-r97hcgap: the tuned plan's dequant_f16 into w16 (layerMats sizes w16 for this matrix)
            const u64 groups = static_cast<u64>(dw.ncols / 8) * dw.nrows;
            hip::launch(k.dequant_f16[ti(GgmlType::q8_0)], D(static_cast<u32>(std::min<u64>((groups + 255) / 256, 65535))), D(256), 0, stream, dw.ptr,
                        dw.row_bytes, w16, I(dw.ncols), I(dw.nrows));
            hip::launch(k.hc_dnr_f16, D((n + 255) / 256, (dw.nrows + 127) / 128, S), D(256), 0, stream, w16, static_cast<u64>(dw.ncols) * 2, x16,
                        hcb.dnrp, I(dw.ncols), I(dw.nrows), I(n), I(dw.ncols / S), static_cast<u64>(n) * dw.nrows);
        } else {
            hip::launch(hcb.dnr_m64 ? k.hc_dnr64_q8_0 : k.hc_dnr_q8_0, D((n + 255) / 256, (dw.nrows + bm - 1) / bm, S), D(256), 0, stream, dw.ptr,
                        dw.row_bytes, x16, hcb.dnrp, I(dw.ncols), I(dw.nrows), I(n), I(dw.ncols / S), static_cast<u64>(n) * dw.nrows);
        }
    } else
        matmul(dw, hcb.xn, hcb.lo, n, false);
    if (split_inj) matmul(w.inject, hcb.xn, hcb.gate, n, false);
    q4prof::sub(stream, q4prof::mix_gpu_down);
    // the inject part: the last HC values of a merged lo row, the split inject GEMV's [n][hc] in gate, or none (zeros)
    const DevPtr inj_src = merged ? hcb.lo + static_cast<u64>(R) * 4 : split_inj ? hcb.gate : DevPtr{0};
    const u32 inj_stride = merged ? nlo : HC;
    if (dnk || dnr)  // merged: the inject part is the summed partials' last HC values (inj_src null); split: the inject GEMM's rows
        hip::launch(k.hc_lo_ps, D(n), D(256), 0, stream, dnr ? hcb.dnrp : hcb.dnp, I(dnr ? hcb.dnr_s : hc_dnk_splits), static_cast<u64>(n) * dw.nrows, hcb.loa,
                    split_inj ? hcb.gate : DevPtr{0}, keep_inject ? hcb.inj : DevPtr{0}, I(nlo), I(R), I(HC), I(HC));
    else
        hip::launch(k.hc_lo, D(n), D(256), 0, stream, hcb.lo, hcb.loa, inj_src, keep_inject ? hcb.inj : DevPtr{0}, I(nlo), I(R), I(HC),
                    I(inj_stride));
    xq_src = 0;
    x16_src = 0;
    q4prof::sub(stream, q4prof::mix_gpu_lo);
    if (xnh) {
        // v0252-qwen4-r97up16: x16 still holds the f16 xn (nothing since the norm wrote x16), so loa's f16 goes into the f32 xn
        // buffer (stale under XNH; [n][R] f16 fits easily) and is not registered in the x16 cache
        const u32 count = n * w.up.ncols;
        hip::launch(k.f32_to_f16, D((count / 4 + 255) / 256), D(256), 0, stream, hcb.loa, hcb.xn, I(count));
        if (g2_ok)
            hip::launch(k.hc_up_gm2vh_q8_0, D(E / 64, (n + 63) / 64), D(256), 0, stream, w.up.ptr, w.up.row_bytes, hcb.xn, x16, out,
                        I(w.up.ncols), I(E), I(n), I(HC));
        else if (upv && (x16 & 7) == 0) {  // v0252-qwen4-8shcup (gfx1151): hc_up_gm_q8_0h's bits, 64 e x 128 tokens per block
            // v0252-qwen4-8shcupo (PLAN V1-175): flag hc_upocc8s = N (1..4) runs hc_up_gmo<N>_q8_0h - the same grid, block,
            // arguments and bits, less LDS (more workgroups per WGP); needs ncols % 32 (BK 32; the up rank is a multiple of 64 here)
            const u32 oc = nf().hc_upocc8s;
            const hip::Function upk = oc >= 1 && oc <= 4 && k.hc_up_gmo_q8_0h[oc - 1] != nullptr ? k.hc_up_gmo_q8_0h[oc - 1] : k.hc_up_gmv_q8_0h;
            hip::launch(upk, D(E / 64, (n + 127) / 128), D(256), 0, stream, w.up.ptr, w.up.row_bytes, hcb.xn, x16, out, I(w.up.ncols), I(E),
                        I(n), I(HC));
        }
        else  // v0252-qwen4-xnh8s (gfx1151): hc_up_gm_q8_0's grid
            hip::launch(k.hc_up_gm_q8_0h, D(E / 16, (n + 63) / 64), D(256), 0, stream, w.up.ptr, w.up.row_bytes, hcb.xn, x16, out,
                        I(w.up.ncols), I(E), I(n), I(HC));
        q4prof::sub(stream, q4prof::mix_gpu_up);
    } else if (up_fused) {
        const u32 count = n * w.up.ncols;
        if (x16_src != hcb.loa || x16_count != count || x16_fp8) {
            hip::launch(k.f32_to_f16, D((count / 4 + 255) / 256), D(256), 0, stream, hcb.loa, x16, I(count));
            x16_src = hcb.loa;
            x16_count = count;
            x16_fp8 = false;
        }
        if (g2_ok) {
            const u32 bn = g2 == k.hc_up_gm2b_q8_0 ? 128 : 64;
            // hc_up_gm2v_q8_0 moves xn / out as float4: a 16-byte aligned base is required (else the scalar-epilogue kernel)
            const hip::Function gk = g2 == k.hc_up_gm2v_q8_0 && ((hcb.xn | out) & 15) != 0 ? k.hc_up_gm2_q8_0 : g2;
            hip::launch(gk, D(E / 64, (n + bn - 1) / bn), D(256), 0, stream, w.up.ptr, w.up.row_bytes, x16, hcb.xn, out, I(w.up.ncols),
                        I(E), I(n), I(HC));
        } else if (upv && (hcb.xn & 15) == 0) {  // v0252-qwen4-8shcup (gfx1151): hc_up_gm_q8_0's bits, 64 e x 128 tokens per block
            hip::launch(k.hc_up_gmv_q8_0, D(E / 64, (n + 127) / 128), D(256), 0, stream, w.up.ptr, w.up.row_bytes, x16, hcb.xn, out,
                        I(w.up.ncols), I(E), I(n), I(HC));
        } else {
            hip::launch(k.hc_up_gm_q8_0, D(E / 16, (n + 63) / 64), D(256), 0, stream, w.up.ptr, w.up.row_bytes, x16, hcb.xn, out,
                        I(w.up.ncols), I(E), I(n), I(HC));
        }
        q4prof::sub(stream, q4prof::mix_gpu_up);
    } else {
        matmul(w.up, hcb.loa, hcb.gate, n, false);
        q4prof::sub(stream, q4prof::mix_gpu_up);
        hip::launch(k.hc_gate_mean, D((E + 255) / 256, n), D(256), 0, stream, hcb.xn, hcb.gate, out, I(E), I(HC));
    }
    if (out == xq_src) xq_src = 0;
    if (out == x16_src) x16_src = 0;
    if (xnh) x16_src = 0;  // x16 / hcb.xn now hold the f16 xn / loa, neither a registered conversion
    hcb.xn_h = false;
    q4prof::sub(stream, q4prof::mix_gpu_gate);
    mark(OpClass::misc);
}

// op 1: res[t][s] += x[t] * 2 sigmoid(inj[t][s]) for rows [0, n) (x holds the block output, zeroed before the block);
// op 2: res[t][s] = x[t] (the start of the streams). next != null: in the same launch also next's grouped norm of the
// updated rows into hcb.xn (that mixer then runs with normed = true). Device only: no copy, no sync.
void Context::hcCombine(u32 n, const HcMixW* next, int op) {
    q4prof::subBegin(stream);
    hcNormLaunch(hcb.res, x, hcb.inj, next != nullptr ? next->norm : DevPtr{0}, n, op);
    q4prof::sub(stream, q4prof::comb_gpu);
    mark(OpClass::misc);
}

// The layer loop of a hyper-connection model (Context::run after its replay / select bookkeeping).
void Context::runHc(u32 n) {
    // not wired for hyper-connection models yet: the DFlash2 capture (it reads x at a layer input; upstream feeds the
    // stream mean, hc_stream_mean) and the segmented prefill (it takes per-segment logits from x)
    if (cap_buf) throw ModelError("HcUnsupported", "DFlash2 layer-input capture on a hyper-connection model");
    if (!psegs.empty()) throw ModelError("HcUnsupported", "segmented prefill on a hyper-connection model");
    if (hc_layers.size() != layers.size()) throw ModelError("HcUnsupported", "hyper-connection weights not bound");
    if (k.hc_comb_norm == nullptr || k.hc_lo == nullptr || k.hc_gate_mean == nullptr)
        throw ModelError("HcUnsupported", "this code object has no hyper-connection kernels (kernels/shared/hc_rows_kernels.h)");
    const bool qsa_on = qsa::qsaPath(cfg);
    if (qsa_on && !hcg.capturing) qsaFlush();  // v0252-qwen4-dgraph: indexer rows owed by decode graph replays come first
    if (qsa_on && hcg.capturing) {
        // v0252-qwen4-dgraph: in the decode graph, the last token's deferred rows move to prev (pooled by this token's host
        // step) and this row's position is kept for its own pooling (argmax advances pos_buf at the end)
        const u64 kd_bytes = static_cast<u64>(std::max<u32>(qsab.n_slots, 1)) * cfg.q4.idx_dim * 4;
        hip::copyAsync(qsab.kd_prev, qsab.kd_cur, static_cast<std::size_t>(kd_bytes), stream);
        hip::copyAsync(qsab.pos_prev, qsab.pos_cur, 4, stream);
        hip::copyAsync(qsab.pos_cur, pos_buf, 4, stream);
    }
    q4prof::begin(stream, n);  // v0252-qwen4-prof: no-op unless WHIRL_Q4PROF
    if (qsa_on) qsaBegin(n);  // v0252-qwen4-qsa: rows past the dense limit are refused here, before any work
    hcEnsure();
    const u32 E = cfg.n_embd;
    const u64 W = cfg.q4.hcWidth(E);
    // a combine fuses the next mixer's norm unless the stage timer must keep them apart, or PLE changes the streams in
    // between (it runs before the mixers of layer ple_layer)
    const bool fuse = !q4prof::on();
    auto pleAt = [&](std::size_t i) { return cfg.q4.ple && i == cfg.q4.ple_layer; };
    // the head mixer runs over all n rows when keep_hidden, else over the last row only: its norm then lands in xn row 0,
    // which is the row a fused combine wrote only when n == 1
    const bool head_fuse = fuse && (keep_hidden || n == 1);
    auto nextOf = [&](std::size_t i) -> const HcMixW* {  // the mixer that follows the FFN combine of layer i
        if (!fuse) return nullptr;
        if (i + 1 < layers.size()) return pleAt(i + 1) ? nullptr : &hc_layers[i + 1].attn;
        return head_fuse ? &hc_head : nullptr;
    };
    // v0252-qwen4-pleov: a prefill block's PLE ids / pos read back before the embedding is enqueued, its row hashes and
    // table read right after, so the GPU runs the embedding / hc init while the host reads the table (WHIRL_PLE_EARLY=1;
    // default off; pleBlock then skips its host part)
    pleEarly(n);
    xq_src = 0;
    x16_src = 0;
    hip::launch(k.get_rows[ti(tok_embd.ty)], D(8, n), D(128), 0, stream, tok_embd.ptr, tok_embd.row_bytes, ids, x, I(cfg.n_embd));
    if (n_inj > 0) injectRows();
    mark(OpClass::embed);
    // the wide residual starts as hc copies of the embedding row (on the device; with the first mixer's norm when fused)
    const HcMixW* normed = layers.empty() ? (head_fuse ? &hc_head : nullptr) : (fuse && !pleAt(0) ? &hc_layers[0].attn : nullptr);
    hcCombine(n, normed, 2);  // normed: the mixer whose grouped norm of hcb.res rows [0, n) hcb.xn holds
    pleEarlyRows(n);
    q4prof::lap(stream, q4prof::embed_init);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const Layer& L = layers[i];
        const HcLayerW& H = hc_layers[i];
        if (pleAt(i)) {
            // v0252-qwen4-ple: into hcb.res before this layer's mixers; v0252-qwen4-dgraph: the decode graph splits here
            if (hcg.capturing)
                hcSplitPle(n);
            else
                pleBlock(n);
            normed = nullptr;
        }
        // token mixer: its input is the mixer output (no RMSNorm, no norm fusion), its output lands in the zeroed x
        hcMixRows(H.attn, hcb.res, n, h, true, normed == &H.attn);
        q4prof::lap(stream, q4prof::mix_attn);
        plainInput(h, n, fused(n));
        hip::copyAsync(x, hcb.zero, static_cast<std::size_t>(n) * E * 4, stream);
        if (L.kind == LayerKind::attn && qsa_on)
            qsaAttn(i, n);  // v0252-qwen4-qsa (forward/qsa.cpp): indexer cache write + the dense attention
        else if (L.kind == LayerKind::attn)
            attnBlock(L.attn, kvLayer(i), n);
        else
            gdnLayer(i, L.gdn, n, false);
        q4prof::lap(stream, L.kind == LayerKind::attn ? q4prof::attn : q4prof::gdn);
        normed = fuse ? &H.ffn : nullptr;
        hcCombine(n, normed);
        q4prof::lap(stream, q4prof::comb_attn);
        // FFN / MoE: post_norm 0 = h already holds the input (ffn.cpp)
        hcMixRows(H.ffn, hcb.res, n, h, true, normed == &H.ffn);
        q4prof::lap(stream, q4prof::mix_ffn);
        hip::copyAsync(x, hcb.zero, static_cast<std::size_t>(n) * E * 4, stream);
        if (L.moe)
            moeBlock(0, L.ffn_gate, L.ffn_up, L.ffn_down, *L.moe, n);
        else
            ffnBlock(0, L.ffn_gate, L.ffn_up, L.ffn_down, n);
        // v0252-qwen4-prefill: layers with a non-MXFP4 routed expert tensor (the C5 file's Q8_0 edge layers) apart
        q4prof::lap(stream, L.moe && (L.moe->gate.ty != GgmlType::mxfp4 || L.moe->up.ty != GgmlType::mxfp4 || L.moe->down.ty != GgmlType::mxfp4)
                                ? q4prof::moe_q8
                                : q4prof::moe);
        normed = nextOf(i);
        hcCombine(n, normed);
        q4prof::lap(stream, q4prof::comb_ffn);
    }
    // the head mixer replaces output_norm
    // v0252-qwen4-mtp: an MTP prefill (keep_hidden without all_logits) reads the residual rows (mtpHidSrc), not hn: no head
    // mixer over every row then
    const bool head_rows = keep_hidden && (all_logits || mtpHidSrc() == hn);
    if (head_rows) hcMixRows(hc_head, hcb.res, n, hn, false, normed == &hc_head);
    if (keep_hidden && all_logits && n <= small_max) {
        head_phase = true;
        matmul(output, hn, logits, n, false);
        head_phase = false;
        q4prof::lap(stream, q4prof::head);
        // v0252-qwen4-mtppf (PLAN V1-173): a verify (all rows' logits) leaves its indexer rows pending: readCycle pools them
        // after its own sync (the stream is idle there), so the argmax / relax launches follow the head GEMM without a host
        // stop; any other host step pools them first anyway (qsaBegin / qsaFlush), and nothing inside a forward reads the
        // indexer cache (forward/qsa.cpp file comment). WHIRL_Q4VPOOL=0: pool here, as before.
        if (hcb.vpool_defer < 0) {
            const auto v = platform::env::get("WHIRL_Q4VPOOL");
            hcb.vpool_defer = (v && *v == "0") ? 0 : 1;
        }
        if (qsa_on && hcb.vpool_defer == 0) qsaRowsPool();  // v0252-qwen4-mtp: a small eager forward's indexer rows, once (forward/qsa.cpp)
        q4prof::end(stream);
        return;
    }
    // the last row only: xn row 0 holds its head norm only in a one-row forward (fused combine, or the mixer just above)
    hcMixRows(hc_head, hcb.res + static_cast<u64>(n - 1) * W * 4, 1, h, false, n == 1 && (normed == &hc_head || head_rows));
    head_phase = true;
    matmul(output, h, logits, 1, false);
    head_phase = false;
    q4prof::lap(stream, q4prof::head);
    // v0252-qwen4-mtp: a small eager forward's indexer rows, once (forward/qsa.cpp); v0252-qwen4-r97c0: a WHIRL_QSA_PFDEV
    // prefill's host mirror stays owed to the next host step (false), so no sync ends this forward
    if (qsa_on) qsaRowsPool(false);
    q4prof::end(stream);
}

// ---------------------------------------------------------------------------
// v0252-qwen4-dgraph: the decode graph of a hyper-connection model (qwen4exp). One token = graph a (embedding .. the
// layers before the PLE layer) -> pleBlock on the host (eager: it hashes the token the device just chose) -> decode_graph
// (the rest + argmax). Without PLE the whole token is decode_graph. Same kernels and arguments as decodeStepLaunches, so
// the same bits; QSA's host pooling of the indexer cache (read by nothing inside a forward yet) is deferred
// (forward/qsa.cpp qsaDeferred) to the next host step. Not reached by qwen35 / qwen35moe (hc::hcPath); run.cpp
// decodeStep dispatches here.

bool Context::hcGraphOk() {
    if (hcg.pos < 0 || q4prof::on()) return false;
    if (!psegs.empty() || bplan != nullptr || cap_buf || n_inj > 0 || visOf(cur_seq) != nullptr) return false;
    if (k.hc_comb_norm == nullptr || k.hc_lo == nullptr || k.hc_gate_mean == nullptr) return false;
    if (hc_layers.size() != layers.size()) return false;
    return true;
}

void Context::decodeStepHc() {
    const bool qsa_on = qsa::qsaPath(cfg);
    // v0252-qwen4-mtppf: a verify forward leaves its indexer rows pending for readCycle (runHc); a caller that verified
    // without readCycle (Context::verify, a batched verify) gets them pooled here, before a graph replay reads the cache
    qsaRowsPool();
    if (qsa_on) {
        // qsaBegin's refusal (it cannot read pos_buf inside a graph): the host knows the step's position. v0252-qwen4-sparse:
        // past the dense limit the sparse path (or the refusal); the graphs are captured again when the path flips or the
        // sequence (its indexer cache pointer) changes, and every buffer the capture uses exists before it begins
        const bool sp = qsaSparseNeeded(static_cast<u64>(hcg.pos) + 1);
        qsaDeferEnsure();
        if (sp) (void)qsaSeq(cur_seq);
        if (decode_graph && (sp != hcg.sparse || (sp && hcg.seq != cur_seq))) {
            qsaFlush();
            hip::streamSync(stream);  // the old graphs' last replay has finished before they are destroyed
            decode_graph.reset();
            hcg.a.reset();
        }
        hcg.sparse = sp;
        hcg.seq = cur_seq;
        qsab.sparse_fwd = sp;
    }
    if (!decode_graph) {
        qsaFlush();  // rows owed by earlier replays first: the capture pass runs pleBlock eagerly
        hcg.a.reset();
        hip::Graph::beginCapture(stream);
        hcg.capturing = true;  // only once the capture really began (a refused capture leaves the eager state intact)
        try {
            decodeStepLaunches();  // runHc ends graph a at the PLE layer (hcSplitPle) and begins this one
        } catch (...) {
            hcg.capturing = false;
            hcg.a.reset();
            try {
                (void)hip::Graph::endCapture(stream);
            } catch (...) {
            }
            throw;
        }
        hcg.capturing = false;
        decode_graph = std::make_unique<hip::Graph>(hip::Graph::endCapture(stream));
    } else if (hcg.a) {
        hcg.a->launch(stream);
        qsab.pend_prev = qsab.pend_cur;  // graph a copied the cur row to prev
        qsab.seq_prev = qsab.seq_cur;
        qsab.pend_cur = false;
        pleBlock(1);  // also pools the prev row (its stream sync is there anyway)
    }
    decode_graph->launch(stream);
    qsab.pend_cur = qsa_on;
    qsab.seq_cur = cur_seq;
    if (qsa_on && !hcg.a) qsaFlush();  // no host step inside the next token: pool now
    hcg.pos += 1;
}

// Inside the capture pass at the PLE layer: end graph a, run it and the PLE block eagerly, capture the rest.
void Context::hcSplitPle(u32 n) {
    hcg.a = std::make_unique<hip::Graph>(hip::Graph::endCapture(stream));
    hcg.capturing = false;
    hcg.a->launch(stream);
    qsab.pend_prev = qsab.pend_cur;
    qsab.seq_prev = qsab.seq_cur;
    qsab.pend_cur = false;
    pleBlock(n);
    hip::Graph::beginCapture(stream);
    hcg.capturing = true;
}

// ---------------------------------------------------------------------------
// v0252-qwen4-mtp (PLAN V1-163): the MTP block of a hyper-connection model, llama.cpp b12969 src/models/qwen4exp.cpp
// graph_mtp (progress\v0252-qwen4-mtp.PRIOR_ART.md): the hidden is the trunk's hc E residual before its head mixer (or the
// previous draft step's MTP residual); per stream s the eh_proj input is [enorm(e) ; hnorm_s(h_s)] (the embedding's norm
// repeated, the hidden's grouped norm with its own gamma per stream), eh_proj [2 E -> E] gives the block's residual stream s;
// then the same sub-blocks as a trunk layer (mixer, full attention with the MTP KV in the draft window as the qwen35 MTP,
// combine, mixer, MoE, combine) and the block's own head mixer nextn.hc_head_* before the shared output head. Drafts only:
// the verify decides every token, so precise output does not depend on these numbers. Uses hcb's scratch with its own
// residual hcb.mres (the trunk's hcb.res keeps the rows the caller copies into mtp_h).

u32 Context::mtpRowsHc() { return std::max<u32>(1, max_batch / std::max<u32>(cfg.q4.hc_count, 1)); }

void Context::mtpBodyHc(DevPtr hidden, u32 n, bool head) {
    if (!mtp || !mtp->q4) throw ModelError("NoMtp");
    const MtpW& mw = *mtp;
    if (k.hc_comb_norm == nullptr || k.hc_lo == nullptr || k.hc_gate_mean == nullptr)
        throw ModelError("HcUnsupported", "this code object has no hyper-connection kernels (kernels/shared/hc_rows_kernels.h)");
    const u32 E = cfg.n_embd;
    const u32 HC = cfg.q4.hc_count;
    const u64 W = cfg.q4.hcWidth(E);
    hcEnsure();
    if (hcb.mres == 0) {
        hcb.mrows = mtpRowsHc();
        hcb.mres = alloc(static_cast<u64>(hcb.mrows) * W * 4);
        hcb.mchain = allocZero(W * 4);
    }
    if (n == 0 || n > hcb.mrows) throw ModelError("BatchTooLarge");
    // mtp_cat = [n][hc][2 E] (n hc <= max_batch rows of 2 E: the buffer's size)
    const u32 cat_stride = HC * 2 * E;
    for (u32 s = 0; s < HC; ++s) {
        rmsnorm(x, mw.enorm, mtp_cat + static_cast<u64>(s) * 2 * E * 4, E, n, E, cat_stride);
        rmsnorm(hidden + static_cast<u64>(s) * E * 4, mw.hnorm + static_cast<u64>(s) * E * 4, mtp_cat + (static_cast<u64>(s) * 2 * E + E) * 4, E, n,
                static_cast<u32>(W), cat_stride);
    }
    matmul(mw.eh_proj, mtp_cat, hcb.mres, n * HC, false);
    // the block runs on its own residual: hcMixRows / hcCombine read hcb.res
    struct ResSwap {
        DevPtr& r;
        DevPtr keep;
        ~ResSwap() { r = keep; }
    } swap{hcb.res, hcb.res};
    hcb.res = hcb.mres;
    hcMixRows(mw.hc.attn, hcb.res, n, h, true, false);
    // v0252-qwen4-mtppf (PLAN V1-173): without a draft slot (the prompt rows of a prefill, an n-gram cycle's MTP KV rows) the
    // call only has to fill the MTP KV: row r's K / V come from row r's own inputs alone (eh_proj, the attention mixer, the
    // K / V projections, norm, RoPE, store), and the rest - the attention core, the o-projection, the ffn mixer, MoE, both
    // combines, hcb.mchain - is read only by a draft head or the next chained draft step, which always comes from a call with
    // a slot. Stopping after the K / V store (attn_kv_only) leaves the MTP KV bits, the drafts and the output of every mode
    // unchanged; llama.cpp crops the rows that need no output before its last layer's attention output and FFN the same way
    // (progress\v0252-qwen4-mtppf.PRIOR_ART.md). WHIRL_Q4MTP_KVONLY=0: the whole block, as before.
    if (hcb.kv_only < 0) {
        const auto v = platform::env::get("WHIRL_Q4MTP_KVONLY");
        hcb.kv_only = (v && *v == "0") ? 0 : 1;
    }
    const bool kv_only = !head && hcb.kv_only > 0;
    plainInput(h, n, fused(n));
    if (!kv_only) hip::copyAsync(x, hcb.zero, static_cast<std::size_t>(n) * E * 4, stream);  // (the o-projection accumulates into x)
    {
        ValueScope<bool> kv_scope(attn_kv_only, kv_only);  // kv_only: the K / V store only (attnBlock returns after it)
        draftAttn(mw.attn, n);  // drafts only: sink + last W positions (OVH-C1), as the qwen35 MTP
    }
    if (kv_only) return;  // (the ResSwap guard gives the trunk its residual back)
    hcCombine(n);
    hcMixRows(mw.hc.ffn, hcb.res, n, h, true, false);
    hip::copyAsync(x, hcb.zero, static_cast<std::size_t>(n) * E * 4, stream);
    if (mw.moe)
        moeBlock(0, mw.ffn_gate, mw.ffn_up, mw.ffn_down, *mw.moe, n);
    else
        ffnBlock(0, mw.ffn_gate, mw.ffn_up, mw.ffn_down, n);
    hcCombine(n);
    const DevPtr last = hcb.res + static_cast<u64>(n - 1) * W * 4;
    hip::copyAsync(hcb.mchain, last, static_cast<std::size_t>(W) * 4, stream);  // the next chained draft step's hidden
    if (head) hcMixRows(mw.hc_head, last, 1, h, false, false);
}

}  // namespace whirl::qwen35
