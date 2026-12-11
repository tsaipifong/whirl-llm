// whirl-iso-device-profile-tests: the header-only module device.profile (include/whirl/device_profile.h, the per-architecture profile rows)
// compiled with its one declared dependency header (whirl/hip.h: hip::Arch) and linked to nothing (ARCH-1 8.5 isolation, arch025-iso4).
// testProfiles is the case of tests/device/device_tests.cpp (verbatim), which also drives the null backend and cannot be built alone.
// SPDX-License-Identifier: Apache-2.0
#include "iso/iso_test.h"
#include "whirl/device_profile.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

#define CHECK(c) ISO_CHECK(c)

void testProfiles() {
    using whirl::hip::Arch;
    namespace d = whirl::device;
    const d::Profile& a = d::profile(Arch::gfx1201);
    const d::Profile& b = d::profile(Arch::gfx1151);
    CHECK(&a == &d::k_profile_gfx1201 && &b == &d::k_profile_gfx1151);
    CHECK(a.arch == Arch::gfx1201 && b.arch == Arch::gfx1151);
    // R9700 (gfx1201): discrete, the reference behaviour
    CHECK(!a.uma_no_vram_fit_check && !a.gemvh_grid_by_rows && !a.h16_from_candidates && !a.gemms_tie_larger_bm);
    CHECK(!a.tune_fast && !a.gdn_strix && !a.numerics_8060s && !a.mtp_costly_verify_rows);
    // v0252-n2: the attn_dq4 dynamic split count on the R9700 too (FAST-8S-1 item 1; same partition, bitwise)
    CHECK(a.attn_dq4_dynamic_splits);
    // v0252-n2 (N1): the embedded 64k draft-head subset is the MoE default on the R9700; v0252-8sdraft (PLAN V1-58): on
    // the 8060S too (FAST-8S-1 item 2; drafts only, the verify and the output unchanged)
    CHECK(a.draft64k_moe && b.draft64k_moe);
    CHECK(a.relax_rank_check && b.relax_rank_check);  // v0252-f1flip (ADR-0015 Rev 1): F1's one-pass check on both GPUs
    // v0252-f1arg3 + v0252-b5 round 3 (PLAN V1-117: Ornith fast MTP 2k +0.65 % +-0.42, bitwise; Swift balance -0.03 %): the
    // multi-block verify argmax twins are the default for the MoE class on gfx1201 (applied in fast only:
    // Context::argmaxMbMode), off for dense models and on gfx1151 (no twins in that object)
    CHECK(!a.argmax_mb_dense && a.argmax_mb_moe && !b.argmax_mb_dense && !b.argmax_mb_moe);
    CHECK(!a.attn_sx_balance && b.attn_sx_balance);
    // v0252-qwen4-pleov: the PLE host-part overlap (WHIRL_PLE_EARLY / WHIRL_PLE_WARM unset) is on for gfx1201 (KEEP) and off
    // for gfx1151 (OPEN)
    CHECK(a.ple_overlap && !b.ple_overlap);
    // v0252-qwen4-xnhdef / -x16cap (PLAN V1-169): the HC f16-xn prefill norm: gfx1201 balance on / fast off, gfx1151 balance on
    // (x16cap: 2k +6.58 % +-0.99, 8k +4.71 % +-0.25) / fast on
    // x16cap round 3: gfx1201 fast on too (xnhR97f: pp 2k +3.09 % +-0.88, 8k +4.65 % +-0.34; tg OPEN)
    CHECK(a.hc_xnh_balance && a.hc_xnh_fast && b.hc_xnh_balance && b.hc_xnh_fast);
    // v0252-qwen4-r97c0 (PLAN V1-169): the device-written QSA prefill rows: gfx1201 balance / fast on, gfx1151 off
    CHECK(a.qsa_pfdev_balance && a.qsa_pfdev_fast && !b.qsa_pfdev_balance && !b.qsa_pfdev_fast);
    // v0252-qwen4-pleg (PLAN V1-169): the parallel PLE gate kernel: gfx1201 off (no kernel), gfx1151 as screened
    CHECK(a.ple_gatep_balance && a.ple_gatep_fast && b.ple_gatep_balance && b.ple_gatep_fast);  // v0252-qwen4-r97pleg: gfx1201 balance / fast on
    CHECK(a.ple_gates && !b.ple_gates);  // v0252-qwen4-r97pleg: ple_gate_xs on gfx1201 (every mode), no kernel on gfx1151
    // v0252-qwen4-fastdmx (PLAN V1-174): the fast dense Q8_0 -> MXFP4 load: off on both rows until the paired screen decides
    CHECK(a.fast_dmx && b.fast_dmx);  // v0252-qwen4-fastdmx2: on for both cards (R9700 screen 12-11 05:04, 8060S 03:48)
    CHECK(!a.gdn_scan_rv && b.gdn_scan_rv);  // v0252-qwen4-8sgdnsc round 3: gfx1151 only (screen 12-11 17:26)
    // v0252-qwen4-hcdnrdef (PLAN V1-169): the HC down split-K: gfx1201 balance "2f", gfx1201 fast off, gfx1151 off
    CHECK(std::string_view(a.hc_dnr_balance) == "2f" && std::string_view(a.hc_dnr_fast) == "0" &&
          std::string_view(b.hc_dnr_balance) == "0" && std::string_view(b.hc_dnr_fast) == "0");  // v0252-strixc2: the balance attn_sx prefill attention on the 8060S only
    // v0252-swattn (PLAN V1-148): the dense model (Swift) takes attn_sx in balance by default on the 8060S too (screen swattn-sx
    // KEEP, pp98304 +0.53 % +-0.38); the gfx1201 object has no attn_sx (WHIRL_ATTN_SX=0 = attn_prefill_wmma)
    CHECK(!a.attn_sx_dense && b.attn_sx_dense);
    // v0252-gdnrep round 2 (PLAN V1-136): the DeltaNet verify replays by default for DENSE models in FAST mode on the 8060S
    // (screen gdnrep-sf 20261130-2026 KEEP, Swift fast tg2048 +4.57 % +-3.05); the gfx1201 row is off because its shipping
    // entries replay in every mode anyway (Caps::gdn_replay, not this field)
    CHECK(!a.gdn_replay_dense_fast && b.gdn_replay_dense_fast);
    // v0252-gdnrepbd (PLAN V1-136): BALANCE too for DENSE models on the 8060S (screen gdnrep-sb 12-01 13:18 KEEP, Swift balance
    // tg8192 +3.04 % +-2.40; evidence speed_defaults gdn-replay-dense-balance-gfx1151); off on gfx1201 for the same reason
    CHECK(!a.gdn_replay_dense_balance && b.gdn_replay_dense_balance);
    // v0252-w4a4def (PLAN V1-144): the dense FAST prefill GEMM runs the copy-free W4A4 iu4 form (WHIRL_W4A4=3) by default on
    // the 8060S (numerics::Target::w4a4_dense_fast_profile; WHIRL_W4A4=0 = the int8-activation GEMM); the gfx1201 object has
    // no w4q kernels (0 = off)
    CHECK(a.w4a4_dense_fast == 0 && b.w4a4_dense_fast == 3);
    // v0252-w4a4vram (PLAN V1-144): the copy form (WHIRL_W4A4=1) is the 8060S default when the carve-out holds the weight copy
    // after the model and the KV pool (numerics::w4a4CopyPick); the gfx1201 row never takes it
    CHECK(a.w4a4_dense_fast_copy == 0 && b.w4a4_dense_fast_copy == 1);
    CHECK(!a.attn_i4qk_fast && b.attn_i4qk_fast);  // v0252-8sfp: the fast int4 Q.K^T prefill attention on the 8060S only
    // v0252-8sattn3 (PLAN V1-148): the fast int4 prefill attention with Q codes in LDS + K / V prefetch (same bits as the int4
    // kernel) on the 8060S by default since round 3; the gfx1201 object has no such kernel (WHIRL_ATTN_I4PF=0 = the old one)
    CHECK(!a.attn_i4_qlds_pf && b.attn_i4_qlds_pf);
    // v0252-attnsx round 5: attn_sxn<NP> (attn_sx<NP> with the select at the LDS store, same bits) is the 8060S default;
    // the gfx1201 object has no such kernel (WHIRL_ATTN_SXN=0 = attn_sx<NP>)
    CHECK(!a.attn_sx_nosel && b.attn_sx_nosel);
    // v0252-attnsx round 10: attn_sxn only for prefill chunks whose KV end (pos0 + n) is <= attn_sxn_kv_max: the 8060S row 40960
    // (the end of the last GAIN depth bin, scratch/v0252_attnsx/depthbins9.tsv bin 32-40k), the gfx1201 row 0 (= never)
    CHECK(a.attn_sxn_kv_max == 0 && b.attn_sxn_kv_max == 40960);
    CHECK(!a.attn_pfx_f16r && !b.attn_pfx_f16r);  // v0252-attnlat: opt-in on both rows (WHIRL_ATTN_PFX=1)
    CHECK(a.gemm_tail && !b.gemm_tail);  // v0252-pp2k2 (F1): the GEMM token-tail split on the R9700 only (8060S unchanged)
    CHECK(a.dense_fq8 == 0 && b.dense_fq8 == 1);  // v0252-qwen4-8sdfq8: gfx1151 on (screen r3, speed_defaults densefq8-gfx1151); gfx1201 has no gemmfq8
    // v0252-8smoe (A, PLAN V1-95): the 8060S fast moeskip MoE prefill combine = 5 (atomic scatter); the R9700 keeps its rule
    CHECK(a.moep_comb_fast_skip == 0 && b.moep_comb_fast_skip == 5);
    // v0252-8smoe (B, PLAN V1-147): the routing-aware wide moep gate + up tile is opt-in on both cards (v0252-8sopen: screen
    // 8smoe-screen OPEN, ADR-0019; WHIRL_MOEP_GUW=g64n128k64 turns it on)
    CHECK(a.moep_guw == 0 && b.moep_guw == 0);
    // v0252-8smoe2 (PLAN V1-147): the three opt-in moep levers, off on both cards until their screens (progress/8smoe2-C / -D /
    // -E.json) show a gain beyond the error (ADR-0019). A default flip = the device_profile.h row + THIS line (D: 4 =
    // m128w8n128k64; C / E: true) - numerics_plan_tests testMoep2Flags follows the row by itself.
    // v0252-8sflip: C and E are the 8060S default (screens 8smoe2-e / -c / -ec-bands / -e-precise KEEP; same bits as the
    // kernels they replace); the R9700 object has no moep kernels (off); D stays opt-in (OPEN)
    CHECK(!a.moep_dhs && b.moep_dhs && a.moep_dna == 0 && b.moep_dna == 0 && !a.moep_fq && b.moep_fq);
    // v0252-8sq4 (F8 split, fallback q8h): opt-in on both rows (a default flip changes this CHECK). v0252-8sflip2: F8 order
    // (attn_dq4o) is the 8060S default (screens 8sq4-order / -long: fast tg 131072 +10.49 % +- 9.08, tg 32768 +3.89 % +- 3.34);
    // gfx1201 stays off (its attn_dq4 already has the order; no attn_dq4o in its object)
    CHECK(!a.attn_dq4_row_order && b.attn_dq4_row_order && a.dq4_min_keys == 0 && b.dq4_min_keys == 0);
    CHECK(a.fast_kv_q8h_moe_ctx == 0 && b.fast_kv_q8h_moe_ctx == 0);
    // v0252-8sq5 (PLAN V1-109): the q4 KV decode / verify split-count table (fast only, ops::dq4TableSplits), measured by the
    // kernel bench dq4s on the 8060S (scratch/v0252_8sq5/gpu/20261124-1609/table.txt, Ornith, 87 cells, intervals ~+-0.15 %):
    // on in the gfx1151 row, off in the gfx1201 row (not measured there). A changed step changes THIS pin.
    {
        auto text = [](const d::Profile& p) {
            std::string s = p.dq4_split_table.on ? "on" : "off";
            for (std::size_t c = 0; c < p.dq4_split_table.steps.size(); ++c) {
                s += " |";
                for (const d::Dq4SplitStep& st : p.dq4_split_table.steps[c])
                    if (st.splits != 0) s += " " + std::to_string(st.keys) + ":" + std::to_string(st.splits);
            }
            return s;
        };
        CHECK(text(a) == "off | | | |");
        CHECK(text(b) == "on | 8192:8 16384:16 32768:16 49152:16 65536:16 98304:16 131072:16"
                         " | 8192:8 16384:8 32768:8 49152:8 65536:8 98304:64 131072:64"
                         " | 8192:8 16384:8 32768:8 49152:8 65536:32 98304:32 131072:32"
                         " | 65536:16 98304:16 131072:16");
    }
    // v0252-8sdec (PLAN V1-142): the precise grouped gemvh (gemvhg, gfx1151 object only). v0252-8sgrp: the 8060S default
    // (screen 8sdec-grp2: precise tg 8192 +2.36 % +- 2.00, bits SAME); gfx1201 stays off (no gemvhg in its object)
    CHECK(!a.gemvh_group_dense && b.gemvh_group_dense);
    CHECK(std::string_view(a.tune_cache_suffix).empty());
    CHECK(std::string_view(a.tune_time_hint) == "2 minutes (a few seconds for MXFP4 models)");
    // v0252-ch4k2 (PLAN V1-75): gfx1201 MoE 4096-row forwards in the fill form, as gfx1151 (v0252-ch4k timed A/B)
    CHECK(a.prefill_exec_moe == 4096 && a.prefill_fill_batch && a.vision_attn_threads == 128);
    const std::array<std::uint8_t, 17> ra = {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
    CHECK(a.gemv_r == ra);
    // Radeon 8060S (gfx1151): UMA iGPU
    CHECK(b.uma_no_vram_fit_check && b.gemvh_grid_by_rows && b.h16_from_candidates && b.gemms_tie_larger_bm);
    CHECK(b.attn_dq4_dynamic_splits && b.tune_fast && b.gdn_strix && b.numerics_8060s && b.mtp_costly_verify_rows);
    // v0251-a3key: table revision 3 (gemmfq joined the dequant family; tests/model testTuneCacheKey pins the candidate set)
    CHECK(std::string_view(b.tune_cache_suffix) == "-gfx1151r3");
    CHECK(std::string_view(b.tune_time_hint) == "8 minutes on the Radeon 8060S (less for MXFP4 models)");
    CHECK(b.prefill_exec_moe == 4096 && b.prefill_fill_batch && b.vision_attn_threads == 256);
    const std::array<std::uint8_t, 17> rb = {1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
    CHECK(b.gemv_r == rb);
    // v0251-a6port: gfx1151 MXFP4 gemvk rows (dense: v7 at 5 / 6 verify rows; MoE 0), gfx1201 rows 0 (no gemvk in that object)
    // v0252-b5 round 3 (PLAN V1-91: Swift balance chat decode +0.78 % +-0.48, bitwise): width 4 on v7 as well
    const std::array<std::uint8_t, 17> kb = {0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, k0{};
    CHECK(b.gemvk_dense == kb);
    CHECK(b.gemvk_moe == k0 && a.gemvk_dense == k0 && a.gemvk_moe == k0);
    // v0252-n10: the TAIL-CK checkpoint inside the prefill forward on the R9700; v0252-tailck8s (PLAN V1-138, ADR-0022
    // supplement 4): on the 8060S too (precise f32 chunked DeltaNet scan; balance / fast keep the forward end there because
    // the GDN-8S strix chunks refuse the capture, Context::stateCaptureOk)
    CHECK(a.tail_ck_in_forward);
    CHECK(b.tail_ck_in_forward);
    // v0252-ws4r97b (PLAN V1-87 phase 2): attn_ws4r in place of attn_wsplit per KV format (0 off, 1 plain, 2 b): the R9700
    // kt verdict q8=KEEP-b f16=KEEP-plain (q7 9525u); the 8060S off (its object has no attn_ws4r; attn_ws4 / ws4g there)
    CHECK(a.attn_ws4r_q8 == 2 && a.attn_ws4r_f16 == 1);
    CHECK(b.attn_ws4r_q8 == 0 && b.attn_ws4r_f16 == 0);
    // v0252-e1def (PLAN V1-93): the E1 one-cycle lookahead (WHIRL_E1=2) is the default of MoE models on the R9700 only
    // (dense models there and both model classes on the Radeon 8060S keep 0)
    CHECK(a.e1_dense == 0 && a.e1_moe == 2);
    CHECK(b.e1_dense == 2 && b.e1_moe == 2);  // v0252-e1s8 round 3; v0252-swe1 round 2 (swe1-bal KEEP): dense too
    CHECK(a.e1_ctx_max == 65536 && b.e1_ctx_max == 131329);  // v0252-e1s8 round 2 (B); v0252-e1grp: 8060S 131072 + 256 + 1
    CHECK(a.e1_moe_fast == 0 && a.e1_ctx_max_fast == 0 && b.e1_moe_fast == 2 && b.e1_ctx_max_fast == 131329);  // v0252-e1fast
    CHECK(a.e1_dense_fast == 0 && a.e1_ctx_max_dense == 0 && b.e1_dense_fast == 0 && b.e1_ctx_max_dense == 33025);  // v0252-swe1 round 2
    // v0252-l2split (PLAN V1-88): the decode / verify split count by machine fill: R9700 64 blocks = 32 WGPs x 2 attn_ws4r
    // blocks (one machine wave); the 8060S 0 (its attn_ws4 path keeps the constant 64 splits)
    CHECK(a.attn_lsplit_blocks == 64);
    CHECK(b.attn_lsplit_blocks == 0);
    // v0252-8sws (PLAN V1-88 on gfx1151): the gfx1151 attn_ws4 / attn_ws4g (q8 / q8h KV) split count by machine fill, the
    // same rule (ops::lsplitCount, flag attn_lsplit): 32 blocks = the measured best count x KV heads (Ornith 16 x 2, Swift
    // 8 x 4; kernel bench ws4s 2026-11-24 19:10); 0 on the R9700 (no attn_ws4 there)
    CHECK(a.attn_ws4_split_blocks == 0);
    CHECK(b.attn_ws4_split_blocks == 32);
    // v0252-8sws round 3: the measured limits (largest key count where S beat 64; [0] S 8 = Swift shape, [1] S 16 = Ornith;
    // index 0 = MTP draft row, 1..9 = rows); gfx1201 off
    {
        const std::uint32_t l8[10] = {262144, 262144, 262144, 98304, 98304, 196608, 49152, 65536, 65536, 16384};
        const std::uint32_t l16[10] = {262144, 262144, 262144, 262144, 262144, 262144, 262144, 16384, 16384, 16384};
        bool same = b.ws4_split_limits.on && !a.ws4_split_limits.on;
        for (int i = 0; i < 10; ++i) same = same && b.ws4_split_limits.max_keys[0][i] == l8[i] && b.ws4_split_limits.max_keys[1][i] == l16[i];
        CHECK(same);
    }
    // constexpr: the field reads fold like the arch comparisons they replaced
    static_assert(d::profile(Arch::gfx1151).prefill_exec_moe == 4096 && !d::profile(Arch::gfx1201).tune_fast);
    // REVIEW-ARCH3 P3-3: a value with no row throws instead of getting the gfx1201 row (a new enumerator without a
    // case does not compile: tools/impact/profile_switch_check.ps1)
    bool threw = false;
    try {
        (void)d::profile(static_cast<Arch>(7));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    // arch025-M6: the two named host defaults are rows of this table (Model::arch / defaultGemvR / mtpDefaults' default
    // = the discrete reference row; the server's pre-load UMA estimate = the UMA row)
    static_assert(&d::profile(d::k_default_arch) == &d::k_profile_gfx1201);
    static_assert(&d::profile(d::k_uma_estimate_arch) == &d::k_profile_gfx1151);
    CHECK(d::k_default_arch == Arch::gfx1201 && d::k_uma_estimate_arch == Arch::gfx1151);
    CHECK(!d::profile(d::k_default_arch).uma_no_vram_fit_check && d::profile(d::k_uma_estimate_arch).uma_no_vram_fit_check);
    // every row is found again by its own arch (a row copied without changing .arch would fail here)
    for (const d::Profile* p : {&d::k_profile_gfx1201, &d::k_profile_gfx1151}) CHECK(&d::profile(p->arch) == p);
}

}  // namespace

int main(int argc, char** argv) { return iso::run("device.profile", {{"profiles", testProfiles}}, argc, argv); }
