// Unit tests of the device module (src/device), CPU only, no GPU, no HIP:
//   NullBackend (ARCH-1 D-3): host-memory semantics, counts, copy log, fault injection;
//   its memory model (D-5): memInfo / wddmMemInfo / localMemSnap / umaMemory return what the test set.
//   device::Profile (D-4): the per-family table, field by field (a changed value must be a deliberate edit here).
// SPDX-License-Identifier: Apache-2.0
//
// Written for WHIRL. Run: whirl-device-tests.exe (exit 0 = all passed).

#include "device/handles.h"
#include "device/null_backend.h"
#include "tier/ram_size.h"
#include "whirl/device_profile.h"
#include "../test_check.h"
#include "whirl/uma_mem.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using whirl::test::g_fail;
using whirl::test::g_pass;
// CHECK / CHECK_EQ / the counters: tests/test_check.h (arch025 N16)


template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

using whirl::device::DevPtr;
using whirl::device::NullBackend;

void testNullBackendMemory() {
    NullBackend b;
    const DevPtr d = b.malloc(1000);
    void* h = b.hostMalloc(4096);
    CHECK(d != 0 && d % 4096 == 0 && reinterpret_cast<std::uintptr_t>(h) % 4096 == 0);
    CHECK(b.liveAllocations() == 2 && b.liveHost() == 1);
    CHECK(b.isHost(reinterpret_cast<DevPtr>(h)) && b.isHost(reinterpret_cast<DevPtr>(h) + 4095));
    CHECK(!b.isHost(reinterpret_cast<DevPtr>(h) + 4096) && !b.isHost(d));
    // zero-filled
    unsigned char z[1000];
    b.download(z, d, sizeof z);
    bool zero = true;
    for (unsigned char c : z) zero = zero && c == 0;
    CHECK(zero);
    // host -> device -> host round trip through copyAsync / download
    std::memset(h, 0x5a, 1000);
    b.copyAsync(d, reinterpret_cast<DevPtr>(h), 1000, nullptr);
    b.download(z, d, sizeof z);
    CHECK(z[0] == 0x5a && z[999] == 0x5a);
    CHECK(b.copyCalls() == 1 && b.copiedBytes() == 1000);
    b.copyAsync(d, d, 0, nullptr);  // empty copy: counted as a call, no bytes
    CHECK(b.copyCalls() == 2 && b.copiedBytes() == 1000);
    b.free(d);
    b.hostFree(h);
    b.free(0);
    b.hostFree(nullptr);  // null frees are no-ops, like the HIP runtime
    CHECK(b.clean() && b.liveHost() == 0);
}

void testNullBackendHandles() {
    NullBackend b;
    auto s = b.streamCreateNonBlocking();
    auto e1 = b.eventCreate();
    auto e2 = b.eventCreate();
    CHECK(b.liveStreams() == 1 && b.liveEvents() == 2 && !b.clean());
    CHECK(s != nullptr && e1 != e2);
    b.eventRecord(e1, s);
    CHECK(b.eventDone(e1) && b.eventDoneChecked(e2));
    b.eventDestroy(e1);
    b.eventDestroy(e2);
    b.streamDestroy(s);
    CHECK(b.clean());
}

void testNullBackendCopyLog() {
    NullBackend b;
    void* h = b.hostMalloc(256);
    const DevPtr d = b.malloc(256);
    b.copyAsync(d, reinterpret_cast<DevPtr>(h), 64, nullptr);  // not recorded yet
    b.recordCopies(true);
    b.copyAsync(d, reinterpret_cast<DevPtr>(h), 128, nullptr);   // pinned -> device (a restore)
    b.copyAsync(reinterpret_cast<DevPtr>(h), d, 32, nullptr);    // device -> pinned (a spill)
    b.copyAsync(d + 128, d, 16, nullptr);                        // device -> device
    b.copyAsync(d, d, 0, nullptr);                               // empty: not logged
    const auto log = b.copies();
    CHECK(log.size() == 3);
    if (log.size() == 3) {
        CHECK(log[0].bytes == 128 && log[0].from_host && !log[0].to_host);
        CHECK(log[1].bytes == 32 && !log[1].from_host && log[1].to_host);
        CHECK(log[2].bytes == 16 && !log[2].from_host && !log[2].to_host);
    }
    b.recordCopies(false);
    b.copyAsync(d, d + 64, 8, nullptr);
    CHECK(b.copies().size() == 3);
    b.recordCopies(true);  // a new recording starts empty
    CHECK(b.copies().empty());
    b.free(d);
    b.hostFree(h);
    CHECK(b.clean());
}

void testNullBackendFaults() {
    NullBackend b;
    void* h = b.hostMalloc(64);
    const DevPtr d = b.malloc(64);
    // copy call n throws (counted like copyCalls)
    b.failCopyCall(b.copyCalls() + 2);
    CHECK(!throws([&] { b.copyAsync(d, d, 8, nullptr); }));
    CHECK(throws([&] { b.copyAsync(d, d, 8, nullptr); }));
    CHECK(!throws([&] { b.copyAsync(d, d, 8, nullptr); }));
    b.failCopyCall(0);
    // the 2nd copy from pinned host memory throws, once; device-sourced copies do not count
    b.failHostToDevCopy(2);
    CHECK(b.hostCopyFailArmed());
    CHECK(!throws([&] { b.copyAsync(d, reinterpret_cast<DevPtr>(h), 8, nullptr); }));
    CHECK(!throws([&] { b.copyAsync(d, d, 8, nullptr); }));
    CHECK(throws([&] { b.copyAsync(d, reinterpret_cast<DevPtr>(h), 8, nullptr); }));
    CHECK(!b.hostCopyFailArmed());
    CHECK(!throws([&] { b.copyAsync(d, reinterpret_cast<DevPtr>(h), 8, nullptr); }));
    // event query errors: eventDoneChecked throws, eventDone still reads as complete
    auto e = b.eventCreate();
    b.failEventQueries(true);
    CHECK(throws([&] { b.eventDoneChecked(e); }) && b.eventDone(e));
    b.failEventQueries(false);
    CHECK(!throws([&] { b.eventDoneChecked(e); }));
    // eventSync held until released
    b.holdEventSync();
    std::atomic<bool> passed{false};
    std::thread t([&] {
        b.eventSync(e);
        passed = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!passed.load());
    b.releaseEventSync();
    t.join();
    CHECK(passed.load());
    b.eventDestroy(e);
    b.free(d);
    b.hostFree(h);
    CHECK(b.clean());
}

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
    CHECK(!a.attn_sx_balance && b.attn_sx_balance);  // v0252-strixc2: the balance attn_sx prefill attention on the 8060S only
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
    CHECK(a.gemm_tail && !b.gemm_tail);
    CHECK(a.dense_fq8 == 0 && b.dense_fq8 == 1);  // v0252-qwen4-8sdfq8: gfx1151 on (screen r3, speed_defaults densefq8-gfx1151); gfx1201 has no gemmfq8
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
    CHECK(a.hc_upocc8s == 0 && b.hc_upocc8s == 0);  // v0252-qwen4-8shcupo: no gmo kernels on gfx1201; gfx1151 off until the screen
    // v0252-qwen4-hcdnrdef (PLAN V1-169): the HC down split-K: gfx1201 balance "2f", gfx1201 fast off, gfx1151 off
    CHECK(std::string_view(a.hc_dnr_balance) == "2f" && std::string_view(a.hc_dnr_fast) == "0" &&
          std::string_view(b.hc_dnr_balance) == "0" && std::string_view(b.hc_dnr_fast) == "0");  // v0252-pp2k2 (F1): the GEMM token-tail split on the R9700 only (8060S unchanged)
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
    // v0251-a3port: the fused-dequant MXFP4 prefill GEMM is the 8060S default (slot 2 = t2), off on the R9700
    CHECK(b.fdq_default == 2);
    CHECK(a.fdq_default == 0);
    // v0251-a3fix: from 2305 rows the 8060S slot is c2 (t2 1.33-1.35x the old pair at 4096 rows), off on the R9700
    CHECK(b.fdq_big == 1);
    CHECK(a.fdq_big == 0);
    // v0252-8sbadopt: the gemmfq slots that run their grouped-raster twin (bit slot - 1, bitwise the same): 8060S dense
    // t2 (Swift's <= 2304-row forwards), MoE c2 (Ornith's 4096-row forwards), job 94 re-judged ADOPT; none on the R9700
    CHECK(b.fq_grp_dense == 2 && b.fq_grp_moe == 1);
    CHECK(a.fq_grp_dense == 0 && a.fq_grp_moe == 0);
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
    CHECK(b.e1_dense == 2 && b.e1_moe == 2);  // v0252-e1s8 round 3 (MoE); v0252-swe1 round 2: dense too (screen swe1-bal 20261127-0323 KEEP)
    // v0252-e1s8 round 2 (B): the E1 default's context limit per code object (gfx1201 = the R9700 measurement 65536; gfx1151 =
    // v0252-e1grp: 131329 = 131072 + 256 + 1, the largest measured length with a gain (screen e1grp-orn-long 20261125-1106:
    // 131072 +4.66 % +-4.65) inside the default; 262144 OPEN stays synchronous)
    CHECK(a.e1_ctx_max == 65536 && b.e1_ctx_max == 131329);
    // v0252-e1fast: fast mode's own default - the 8060S MoE lookahead with relaxacc on the GPU below 131329 (screen e1fast-orn
    // 20261125-1545 KEEP); the R9700 object has no spec_accept_relax_rows: 0 / 0
    CHECK(a.e1_moe_fast == 0 && a.e1_ctx_max_fast == 0 && b.e1_moe_fast == 2 && b.e1_ctx_max_fast == 131329);
    // v0252-swe1: the dense default's fast value and context limit (Swift; clamp instead of drain), 0 until a dense screen
    // round 2: gfx1151 dense precise / balance below 33025 = 32768 + 256 + 1 (swe1-bal KEEP); dense fast OPEN -> 0
    CHECK(a.e1_dense_fast == 0 && a.e1_ctx_max_dense == 0 && b.e1_dense_fast == 0 && b.e1_ctx_max_dense == 33025);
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

void testNullBackendMemoryModel() {
    NullBackend b;
    whirl::device::Backend& be = b;  // through the interface the server uses
    CHECK(be.memInfo().free == 0 && be.memInfo().total == 0 && !be.wddmMemInfo().ok && !be.umaMemory(0).integrated);
    b.mem.info = {3ull << 30, 32ull << 30};
    b.mem.wddm.ok = true;
    b.mem.wddm.local_budget = 30ull << 30;
    b.mem.local.hip_free = 5ull << 30;
    b.mem.local.cls = whirl::hip::MemClass::integrated;
    b.mem.uma.integrated = b.mem.uma.known = true;
    b.mem.uma.dedicated = 64ull << 30;
    CHECK(be.memInfo().free == (3ull << 30) && be.memInfo().total == (32ull << 30));
    CHECK(be.wddmMemInfo().ok && be.wddmMemInfo().local_budget == (30ull << 30));
    CHECK(be.localMemSnap().hip_free == (5ull << 30) && be.localMemSnap().cls == whirl::hip::MemClass::integrated);
    const whirl::hip::UmaMem u = be.umaMemory(1);
    CHECK(u.integrated && u.known && u.dedicated == (64ull << 30));
}

// arch024 M1: every handle releases on destruction, a moved-from handle releases nothing, move-assign releases
// the old value of the target first, reset() releases once; NullBackend::clean() at the end
void testHandles() {
    using whirl::device::DevBuf;
    using whirl::device::EventH;
    using whirl::device::PinnedBuf;
    using whirl::device::StreamH;
    NullBackend b;
    {
        DevBuf d = DevBuf::alloc(b, 1000);
        PinnedBuf h = PinnedBuf::alloc(b, 4096);
        EventH e = EventH::create(b);
        StreamH s = StreamH::create(b);
        CHECK(d && h && e && s && d.bytes() == 1000 && h.bytes() == 4096);
        CHECK(b.liveAllocations() == 2 && b.liveEvents() == 1 && b.liveStreams() == 1 && b.isHost(h.addr()));
        // move construction: the source is empty, nothing released
        DevBuf d2 = std::move(d);
        EventH e2 = std::move(e);
        CHECK(!d && !e && d.get() == 0 && e.get() == nullptr && d.bytes() == 0);  // NOLINT(bugprone-use-after-move)
        CHECK(d2 && e2 && b.liveAllocations() == 2 && b.liveEvents() == 1);
        // move-assign over a live handle releases the old one first
        DevBuf d3 = DevBuf::alloc(b, 64);
        CHECK(b.liveAllocations() == 3);
        d3 = std::move(d2);
        CHECK(b.liveAllocations() == 2 && d3.bytes() == 1000);
        EventH e3 = EventH::create(b);
        e3 = std::move(e2);
        CHECK(b.liveEvents() == 1 && e3);
        // self move-assign keeps the value
        DevBuf& alias = d3;
        d3 = std::move(alias);
        CHECK(d3 && b.liveAllocations() == 2);
        // reset releases once, a second reset calls nothing
        h.reset();
        h.reset();
        CHECK(!h && b.liveAllocations() == 1 && b.liveHost() == 0);
        s.reset();
        CHECK(b.liveStreams() == 0);
        // handles in a vector: push_back / erase / resize move them, no double release
        std::vector<EventH> v;
        for (int i = 0; i < 5; ++i) v.push_back(EventH::create(b));
        CHECK(b.liveEvents() == 6);
        v.erase(v.begin() + 1);
        CHECK(b.liveEvents() == 5);
        v.resize(20);
        CHECK(b.liveEvents() == 5);
        v.clear();
        CHECK(b.liveEvents() == 1);
        // waitIfPending on an empty handle calls nothing (it has no backend)
        EventH none;
        none.waitIfPending();
    }
    CHECK(b.clean());
}

// arch024 S11: adopt() takes over values made outside the Backend's factories (timing events, blocking streams
// in the model / vision / CLI) and releases them like the others: once, through the same Backend.
void testAdopt() {
    using whirl::device::DevBuf;
    using whirl::device::EventH;
    using whirl::device::PinnedBuf;
    using whirl::device::StreamH;
    NullBackend b;
    {
        DevBuf d = DevBuf::adopt(b, b.malloc(256), 256);
        PinnedBuf h = PinnedBuf::adopt(b, b.hostMalloc(4096), 4096);
        EventH e = EventH::adopt(b, b.eventCreate());
        StreamH s = StreamH::adopt(b, b.streamCreateNonBlocking());
        CHECK(d && h && e && s && d.bytes() == 256 && h.bytes() == 4096 && b.isHost(h.addr()));
        CHECK(b.liveAllocations() == 2 && b.liveEvents() == 1 && b.liveStreams() == 1);
        DevBuf d2 = std::move(d);
        CHECK(!d && d2.bytes() == 256 && b.liveAllocations() == 2);  // NOLINT(bugprone-use-after-move)
        // adopting nothing gives an empty handle that releases nothing
        DevBuf none = DevBuf::adopt(b, 0, 0);
        EventH none_e = EventH::adopt(b, nullptr);
        CHECK(!none && !none_e && none.bytes() == 0);
        e.reset();
        CHECK(b.liveEvents() == 0);
    }
    CHECK(b.clean());
}

// arch024 M1 F1 harness: NullBackend tracking mode, stream-order semantics
void testTracking() {
    using whirl::device::EventH;
    using whirl::device::StreamH;
    // (a) off (default): eventDone always true, no sync counted, no violation
    {
        NullBackend b;
        CHECK(!b.tracking());
        const DevPtr d = b.malloc(256), h = reinterpret_cast<DevPtr>(b.hostMalloc(256));
        StreamH s = StreamH::create(b);
        EventH e = EventH::create(b);
        b.copyAsync(h, d, 256, s.get());
        b.eventRecord(e.get(), s.get());
        CHECK(b.eventDone(e.get()) && b.eventDoneChecked(e.get()));
        e.waitIfPending();
        b.free(d);
        CHECK(b.syncCalls() == 0 && b.pendingFreeViolations() == 0);
        b.hostFree(reinterpret_cast<void*>(h));
    }
    // (d) "if (!eventDone) eventSync" really syncs while tracking; a later event covers earlier work on its stream
    {
        NullBackend b;
        b.trackPending(true);
        const DevPtr d = b.malloc(256), h = reinterpret_cast<DevPtr>(b.hostMalloc(256));
        StreamH s = StreamH::create(b);
        EventH e1 = EventH::create(b), e2 = EventH::create(b), never = EventH::create(b);
        CHECK(b.eventDone(never.get()));  // never recorded: done
        b.copyAsync(h, d, 256, s.get());
        b.eventRecord(e1.get(), s.get());
        b.copyAsync(h, d, 128, s.get());
        b.eventRecord(e2.get(), s.get());
        CHECK(!b.eventDone(e1.get()) && !b.eventDone(e2.get()));
        e2.waitIfPending();
        CHECK(b.syncCalls() == 1 && b.eventDone(e1.get()) && b.eventDone(e2.get()));
        e1.waitIfPending();  // already done: no second sync
        CHECK(b.syncCalls() == 1);
        b.free(d);
        b.hostFree(reinterpret_cast<void*>(h));
        CHECK(b.pendingFreeViolations() == 0);
    }
    // an earlier event does not cover later work; freeing a pending source is one violation (with its stream)
    {
        NullBackend b;
        b.trackPending(true);
        const DevPtr d = b.malloc(256), h = reinterpret_cast<DevPtr>(b.hostMalloc(256));
        StreamH s = StreamH::create(b);
        EventH e1 = EventH::create(b);
        b.copyAsync(h, d, 256, s.get());
        b.eventRecord(e1.get(), s.get());
        b.copyAsync(h, d, 64, s.get());
        e1.waitIfPending();
        b.free(d);
        CHECK(b.pendingFreeViolations() == 1);
        const auto v = b.violations();
        CHECK(v.size() == 1 && v[0].seq == 2 && v[0].stream != 0 && !v[0].host && v[0].order == 1);
        b.completeAll();
        b.hostFree(reinterpret_cast<void*>(h));
        CHECK(b.pendingFreeViolations() == 1);
    }
    // (e) streamWaitEvent is GPU-side ordering: a free right after it is still a violation; an event recorded later
    // on the waiting stream carries the dependency, so syncing it clears the first stream's work up to ev
    {
        NullBackend b;
        b.trackPending(true);
        const DevPtr d = b.malloc(256), h = reinterpret_cast<DevPtr>(b.hostMalloc(256));
        const DevPtr d2 = b.malloc(256), d3 = b.malloc(256);
        StreamH tier = StreamH::create(b), main = StreamH::create(b);
        EventH ev = EventH::create(b), later = EventH::create(b);
        b.copyAsync(h, d, 256, tier.get());
        b.eventRecord(ev.get(), tier.get());
        b.streamWaitEvent(main.get(), ev.get());
        b.free(d);
        CHECK(b.pendingFreeViolations() == 1);
        b.copyAsync(d3, d2, 256, tier.get());  // tier work after ev
        b.eventRecord(later.get(), main.get());
        later.waitIfPending();
        CHECK(b.eventDone(ev.get()));
        b.hostFree(reinterpret_cast<void*>(h));  // covered through the dependency
        CHECK(b.pendingFreeViolations() == 1);
        b.free(d2);  // tier work after ev is not covered
        CHECK(b.pendingFreeViolations() == 2);
        b.free(d3);
        CHECK(b.pendingFreeViolations() == 3);
    }
    // (f) streamSync clears every mark of that stream (and only that stream); complete() moves time, not a host sync
    {
        NullBackend b;
        b.trackPending(true);
        const DevPtr a = b.malloc(64), c = b.malloc(64), x = b.malloc(64), y = b.malloc(64);
        StreamH s1 = StreamH::create(b), s2 = StreamH::create(b);
        EventH e = EventH::create(b);
        b.copyAsync(c, a, 64, s1.get());
        b.copyAsync(c, a, 64, s1.get());
        b.copyAsync(y, x, 64, s2.get());
        b.eventRecord(e.get(), s2.get());
        b.streamSync(s1.get());
        CHECK(b.syncCalls() == 1);
        b.free(a);
        b.free(c);
        CHECK(b.pendingFreeViolations() == 0);
        CHECK(!b.eventDone(e.get()));
        b.complete(e.get());
        CHECK(b.syncCalls() == 1 && b.eventDone(e.get()));
        b.free(x);
        b.free(y);
        CHECK(b.pendingFreeViolations() == 0);
    }
    // the null stream is its own stream; download leaves no mark (synchronous)
    {
        NullBackend b;
        b.trackPending(true);
        const DevPtr a = b.malloc(64), c = b.malloc(64);
        unsigned char buf[64];
        b.download(buf, a, sizeof buf);
        b.free(a);
        CHECK(b.pendingFreeViolations() == 0);
        const DevPtr a2 = b.malloc(64);
        b.copyAsync(c, a2, 64, nullptr);
        b.free(a2);
        CHECK(b.pendingFreeViolations() == 1 && b.violations()[0].stream == 0);
        b.streamSync(nullptr);
        b.free(c);
        CHECK(b.pendingFreeViolations() == 1);
        // turning tracking off clears its state
        b.trackPending(false);
        CHECK(b.pendingFreeViolations() == 0 && b.syncCalls() == 0);
    }
}

// arch024 M1 (A4), S6a: the thread of every Backend call is recorded, in call order
void testReleaseThreads() {
    using whirl::device::DevBuf;
    using whirl::device::EventH;
    using Call = NullBackend::Call;
    NullBackend b;
    b.recordThreads(true);
    DevBuf d = DevBuf::alloc(b, 64);
    EventH e = EventH::create(b);
    std::thread::id other;
    std::thread t([&] {
        other = std::this_thread::get_id();
        b.setDevice(0);
        b.eventSync(e.get());
        d.reset();
    });
    t.join();
    e.reset();
    const auto all = b.callThreads();
    std::vector<std::pair<Call, std::thread::id>> r;
    for (const auto& c : all)
        if (NullBackend::isRelease(c.first)) r.push_back(c);
    CHECK(r.size() == 2);
    CHECK(r.size() == 2 && r[0].first == Call::free && r[0].second == other);
    CHECK(r.size() == 2 && r[1].first == Call::event_destroy && r[1].second == std::this_thread::get_id());
    // every call, in order: malloc, eventCreate (this thread), setDevice, eventSync, free (the other), eventDestroy
    const std::vector<Call> want = {Call::malloc, Call::event_create, Call::set_device, Call::event_sync, Call::free,
                                    Call::event_destroy};
    CHECK(all.size() == want.size());
    for (std::size_t i = 0; i < std::min(all.size(), want.size()); ++i) {
        CHECK(all[i].first == want[i]);
        const bool on_other = i >= 2 && i <= 4;
        CHECK(all[i].second == (on_other ? other : std::this_thread::get_id()));
    }
    CHECK(std::string(NullBackend::callName(Call::uma_memory)) == "umaMemory");
    CHECK(std::string(NullBackend::callName(Call::copy_async)) == "copyAsync");
    b.recordThreads(false);
    b.setDevice(0);
    CHECK(b.callThreads().size() == all.size());  // off: nothing more recorded
    CHECK(b.clean());
}

// arch024-S14 E2 (PLAN c-3): the 8060S carve-out sizes 0.5 (issue #7) / 16 / 32 / 64 / 96 GB on the owner's 128 GB
// ROG Flow Z13, as NullBackend's umaMemory returns them, through the decisions server_main takes from it: the pre-load
// refusal (hip::umaRefusal), the KV pool cap (hip::umaPoolCap) and the automatic RAM tier of the OS-visible RAM that is
// left (tier::ramTierSize, integrated rule). The pool re-check of issue #5 (poolbudget) is not on this path: the iGPU
// keeps its carve-out rule (server_main.cpp "fit_explicit = !is_uma"), so it is not in this table.
// The load is Swift-1.5 27B MXFP4 as its startup log prints it ("UMA carve-out check (estimate): weights 13.46 + ...
// = 20.12 GiB, KV 36.1 KiB/token" and the 68.0 KiB/token format), the default 131072-token slot and 262144-token pool.
// Expected values are written out (a changed rule must be a deliberate edit here).
void testEnvCarveOutTable() {
    constexpr std::uint64_t MiB = 1ull << 20;
    struct Row {
        const char* bios;           // the BIOS / Armoury Crate setting
        std::uint64_t dedicated;    // DXGI DedicatedVideoMemory (95.8 GiB at 96 GB, 63.8 at 64: measured)
        std::uint64_t os_ram;       // GlobalMemoryStatusEx ullTotalPhys (33981464576 at 96 GB: measured)
        bool refuse_kv36, refuse_kv68;
        bool cap_kv36, cap_kv68;    // the default 262144-token pool is lowered
        std::uint64_t ram_tier_mb;  // automatic RAM tier
    };
    const auto carve = [](double gb) { return static_cast<std::uint64_t>(gb * 1024) * MiB - (gb >= 1 ? 205 * MiB : 0); };
    // Windows sees 360.75 MiB less than 128 GB minus the carve-out (33981464576 bytes at 96 GB, measured)
    const auto osram = [](double gb) { return static_cast<std::uint64_t>((128 - gb) * 1024) * MiB - 378273792ull; };
    const Row rows[] = {
        {"0.5 GB", carve(0.5), osram(0.5), true, true, false, false, 16384},
        {"16 GB", carve(16), osram(16), true, true, false, false, 14336},
        {"32 GB", carve(32), osram(32), false, false, false, true, 12288},
        {"64 GB", carve(64), osram(64), false, false, false, false, 8192},
        {"96 GB", carve(96), osram(96), false, false, false, false, 4096},
    };
    CHECK(osram(96) == 33981464576ull && carve(96) == 98099 * MiB);
    whirl::hip::UmaNeed n36, n68;
    n36.weights = n68.weights = 13783 * MiB;  // 13.46 GiB
    n36.fixed = n68.fixed = 20603 * MiB;      // 20.12 GiB (weights + state + buffers + slots + checkpoints + 8%)
    n36.kv_per_token = 36966;                 // 36.1 KiB
    n68.kv_per_token = 69632;                 // 68.0 KiB
    n36.min_tokens = n68.min_tokens = 131072;
    n36.want_tokens = n68.want_tokens = 262144;
    constexpr std::uint32_t page = 256;
    for (const Row& r : rows) {
        NullBackend b;
        whirl::device::Backend& be = b;
        b.mem.uma.integrated = b.mem.uma.known = true;
        b.mem.uma.dedicated = r.dedicated;
        b.mem.uma.shared = r.os_ram / 2;
        const whirl::hip::UmaMem u = be.umaMemory(0);
        CHECK(u.dedicated == r.dedicated);
        for (int k = 0; k < 2; ++k) {
            const whirl::hip::UmaNeed& n = k == 0 ? n36 : n68;
            const bool want_refuse = k == 0 ? r.refuse_kv36 : r.refuse_kv68;
            const bool want_cap = k == 0 ? r.cap_kv36 : r.cap_kv68;
            const std::string why = whirl::hip::umaRefusal(u, n, "AMD Radeon(TM) 8060S Graphics");
            const std::optional<std::uint32_t> cap = whirl::hip::umaPoolCap(u, n, page);
            if (want_refuse != !why.empty()) std::printf("  E2 %s kv%d: refusal %s\n", r.bios, k ? 68 : 36, why.empty() ? "none" : "given");
            CHECK(want_refuse == !why.empty());
            if (!why.empty()) {
                // a clear error: the size now, the setting to change and the size to set (issue #7)
                CHECK(why.find("Armoury Crate") != std::string::npos && why.find("UMA frame buffer size") != std::string::npos);
                CHECK(why.find(k == 0 ? "at least 27 GB" : "at least 31 GB") != std::string::npos);
                CHECK(why.find(k == 0 ? "or 31 GB for the full 262144-token context" : "or 39 GB for the full 262144-token context") !=
                      std::string::npos);
                CHECK(why.find("hipError 719") != std::string::npos);  // why a smaller carve-out is not just slower
            } else {
                if (want_cap != cap.has_value()) std::printf("  E2 %s kv%d: pool cap %s\n", r.bios, k ? 68 : 36, cap ? "set" : "none");
                CHECK(want_cap == cap.has_value());
                if (cap) {  // lowered, still at least one slot's context, a page multiple, inside the carve-out
                    CHECK(*cap >= n.min_tokens && *cap < n.want_tokens && *cap % page == 0);
                    CHECK(n.at(*cap) <= r.dedicated);
                }
            }
        }
        // the RAM tier of what the BIOS leaves to Windows (integrated rule: 1/8, at most 16 GiB)
        whirl::tier::RamTierInput ri;
        ri.total_phys = r.os_ram;
        ri.avail_phys = r.os_ram / 4 * 3;
        ri.integrated = true;
        const whirl::tier::RamTierSize rs = whirl::tier::ramTierSize(ri);
        if (rs.mb != r.ram_tier_mb) std::printf("  E2 %s: RAM tier %llu MiB (%s)\n", r.bios, static_cast<unsigned long long>(rs.mb), rs.reason.c_str());
        CHECK(rs.mb == r.ram_tier_mb && !rs.avail_limited);
        CHECK(rs.reason.find("integrated GPU: 1/8 of") == 0);
        // the startup line's size text (hip::umaSizeText) names the carve-out, not the runtime's carve-out + shared total
        CHECK(whirl::hip::umaSizeText(u).find("dedicated ") == 0);
    }
    // the 16 GiB cap of the integrated rule (1/8 of 128 GB is exactly 16 GiB, so no Strix Halo carve-out reaches it; a
    // 192 GB machine would)
    whirl::tier::RamTierInput big;
    big.total_phys = 192ull << 30;
    big.integrated = true;
    const whirl::tier::RamTierSize rb = whirl::tier::ramTierSize(big);
    CHECK(rb.mb == 16384 && rb.reason.find("capped at 16 GiB") != std::string::npos);
    // a carve-out that leaves less than 32 GB to Windows turns the automatic tier off with a reason (not a silent 0)
    whirl::tier::RamTierInput lo;
    lo.total_phys = 31000000000ull;
    lo.integrated = true;
    const whirl::tier::RamTierSize rl = whirl::tier::ramTierSize(lo);
    CHECK(rl.mb == 0 && rl.reason.find("under 32 GB): off; --kv-ram-mb N turns it on") != std::string::npos);
    // the fake carve-out of the GPU smoke (WHIRL_FAKE_DEDICATED_GB) is marked in the refusal
    whirl::hip::UmaMem f;
    f.integrated = f.known = f.fake = true;
    f.dedicated = 512 * MiB;
    CHECK(whirl::hip::umaRefusal(f, n36, "8060S").find("[simulated: WHIRL_FAKE_DEDICATED_GB]") != std::string::npos);
}

}  // namespace

int main() {
    testNullBackendMemory();
    testNullBackendHandles();
    testNullBackendCopyLog();
    testNullBackendFaults();
    testNullBackendMemoryModel();
    testProfiles();
    testHandles();
    testAdopt();
    testTracking();
    testReleaseThreads();
    testEnvCarveOutTable();
    std::printf("device tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
