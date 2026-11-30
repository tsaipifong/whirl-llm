// whirl-kernel-test attnbench SX: arm B chosen by WHIRL_KT_BENCH_SX_B (v0252-attnlat, PLAN V1-148; spec
// progress\v0252-attnlim.HANDOFF.md sec. 4). HIP-free, unit-tested on the CPU (tests\kernels\unit\kt_bench_tests.cpp,
// target whirl-kt-bench-tests).
// SPDX-License-Identifier: Apache-2.0
//
// Unset / empty: arm B is attn_sx<NP> (the v0252-strixc2 A/B, unchanged). Set: arm B is that kernel, launched with arm A's
// (attn_prefill_wmma's) geometry and arguments - {cdiv(n, 128), heads per launch, 1} x 256 - so it must be an FA_ENTRY-
// signature kernel of kernels\gfx1151\attn.hip:
//   * same_bits: a candidate that must reproduce attn_prefill_wmma bit for bit (the numerics row is a bitwise check);
//     attn_prefill_wmma itself is the A/A control;
//   * probe: fa_probe_* (a phase removed, output wrong by design): the numerics row is information only (a skip row);
//   * invalid: any other name - the bench refuses it (a skip row with the reason), nothing is timed.
// v0252-attnsx (PLAN V1-148, kernel SOP step 2 for attn_sx8): kernels of attn_sx8's signature AND geometry - arm A becomes
// attn_sx8 itself (cells whose attn_sx pick is not NP 8 are skipped) and arm B is launched with attn_sx8's grid
// {cdiv(n, 8) x heads per launch / 8} x 256:
//   * sx_same_bits: must reproduce attn_sx8 bit for bit (a bitwise check row): attn_sx8 itself (the A/A control) and
//     attn_sxp_nosel8 (the clamped rows kept as loaded; masked keys give P = 0);
//   * sx_probe: attn_sxp_noload8 / _norescale8 / _skel8 (a phase removed, output wrong by design: info row + the bitwise count).
// The attn_sxp_* entries exist only in a code object built with -DWHIRL_ATTNSX_PROBES (kernels/gfx1151/attn_sx.hip), loaded
// through WHIRL_KT_CODE_OBJECT; the product object does not have them (the bench then skips: "kernel not in this code object").
#pragma once

#include <cstdlib>
#include <string>

namespace kt::sxarm {

enum class Kind { sx, same_bits, probe, sx_same_bits, sx_probe, invalid };

struct Arm {
    Kind kind = Kind::sx;
    std::string kernel;  // empty for Kind::sx
};

inline constexpr const char* kSameBits[] = {"attn_prefill_wmma", "attn_pfx_f16r"};
inline constexpr const char* kProbes[] = {"fa_probe_noload", "fa_probe_nopv", "fa_probe_norescale"};
// v0252-attnsx round 2: + the product forms attn_sxn2 / 4 / 8 (A = attn_sx of the same NP)
inline constexpr const char* kSxSameBits[] = {"attn_sx8", "attn_sxp_nosel8", "attn_sxn2", "attn_sxn4", "attn_sxn8"};
// v0252-attnsx round 8: + the round-3 diagnosis probes attn_sxp_ksel8 (PRB 6, K selected at the load, V raw) and attn_sxp_vsel8
// (PRB 7, V selected, K raw). Round 3 added their entries to attn_sx.hip but not here, so attnsx7's pr-sx-ksel / pr-sx-vsel cells
// were refused ("kind invalid", 0 checks, kt rc 2). Not bit-identical for odd kv_end (like nosel): numerics info row + bitwise count.
inline constexpr const char* kSxProbes[] = {"attn_sxp_noload8", "attn_sxp_norescale8", "attn_sxp_skel8", "attn_sxp_ksel8", "attn_sxp_vsel8"};

// arm A is attn_sx<NP> and arm B runs at attn_sx<NP>'s geometry
inline bool sxGeometry(Kind k) { return k == Kind::sx_same_bits || k == Kind::sx_probe; }
// the NP of an attn_sx-geometry arm = the kernel name's last digit (2, 4 or 8); 0 for any other name
inline int sxArmNp(const std::string& k) {
    if (k.empty()) return 0;
    const char d = k.back();
    return d == '2' ? 2 : d == '4' ? 4 : d == '8' ? 8 : 0;
}

inline Arm armFromEnv(const char* v) {
    Arm a;
    if (v == nullptr || *v == '\0') return a;
    a.kernel = v;
    a.kind = Kind::invalid;
    for (const char* k : kSameBits)
        if (a.kernel == k) a.kind = Kind::same_bits;
    for (const char* k : kProbes)
        if (a.kernel == k) a.kind = Kind::probe;
    for (const char* k : kSxSameBits)
        if (a.kernel == k) a.kind = Kind::sx_same_bits;
    for (const char* k : kSxProbes)
        if (a.kernel == k) a.kind = Kind::sx_probe;
    return a;
}

// v0252-attnsx round 7: the server shape of the attn_sx arms. WHIRL_KT_BENCH_PAGES: unset / "shuffled" = the shuffled page table
// (the default, a pool after many sessions), "contig" = identity pages (the layout of the server's KG-3 f16 copy, dq_ptab), any
// other value = invalid (the bench refuses, nothing timed). WHIRL_KT_BENCH_SX_A: unset = arm A is attn_sx<NP> (as before); a
// sx_same_bits kernel name of the arm's NP (attn_sx8 / attn_sxn8 for NP 8) = arm A is that kernel; anything else = invalid.
enum class Pages { shuffled, contig, invalid };
inline Pages pagesFromEnv(const char* v) {
    if (v == nullptr || *v == '\0') return Pages::shuffled;
    const std::string s = v;
    return s == "shuffled" ? Pages::shuffled : s == "contig" ? Pages::contig : Pages::invalid;
}
// "" = the default arm A (attn_sx<np>); the kernel name when it is a same-bits attn_sx-geometry kernel of NP np; nullptr = invalid
inline const char* armAFromEnv(const char* v, int np) {
    if (v == nullptr || *v == '\0') return "";
    for (const char* k : kSxSameBits)
        if (std::string(v) == k && sxArmNp(k) == np && std::string(k).rfind("attn_sxp_", 0) != 0) return k;
    return nullptr;
}

// v0252-attnsx round 8: the sustained-run mode of the attn_sx arms (does the kernel lead decay under a long back-to-back load?).
// WHIRL_KT_BENCH_SUSTAIN=<seconds> (> 0, <= 600): instead of the short ABBA rounds, every round runs 4 SEGMENTS in the order
// A B B A (odd rounds) / B A A B (even rounds); a segment = that arm called back to back for <seconds> (each call event-timed and
// printed with its timestamp), preceded by an idle gap of WHIRL_KT_BENCH_SUSTAIN_GAP seconds (default 15 = the idle the server
// A/B runners put between cells, attnsx4.ps1 -Idle 15; 0 .. 600). Unset = the old mode. Anything else = invalid (refused).
struct Sustain {
    bool on = false, valid = true;
    double seg_s = 0, gap_s = 15;
};
inline bool parseSeconds(const char* v, double lo_excl, double hi, double& out) {
    if (v == nullptr || *v == '\0' || !((*v >= '0' && *v <= '9') || *v == '.' || *v == '-')) return false;  // no leading blank / sign +
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(x > lo_excl) || !(x <= hi)) return false;
    out = x;
    return true;
}
inline Sustain sustainFromEnv(const char* seg, const char* gap) {
    Sustain s;
    if (seg == nullptr || *seg == '\0') {
        s.valid = gap == nullptr || *gap == '\0';  // a gap without a segment length is a mistake
        return s;
    }
    s.on = true;
    s.valid = parseSeconds(seg, 0.0, 600.0, s.seg_s);
    if (gap != nullptr && *gap != '\0') s.valid = s.valid && parseSeconds(gap, -1e-9, 600.0, s.gap_s);
    return s;
}
// v0252-attnsx round 9: WHIRL_KT_BENCH_SUSTAIN_COPY (sustained mode only): unset / "0" = off; "1" = before EVERY attention call the
// KG-3 copy of the forward (kv_dq_rows_r of keys 0 .. L - 1 from a q8 cache into the f16 rows the call reads; src/ops/attention.cpp
// dqRange(0, rows)), event-timed on its own; anything else = invalid (refused). Needs contiguous pages (the copy writes rows in order).
enum class Copy { off, on, invalid };
inline Copy copyFromEnv(const char* v) {
    if (v == nullptr || *v == '\0') return Copy::off;
    const std::string s = v;
    return s == "0" ? Copy::off : s == "1" ? Copy::on : Copy::invalid;
}
// the arm ('A' / 'B') of segment k (0..3) of round rd (0-based): A B B A for even rd, B A A B for odd rd (the SXAB order)
inline char sustainArm(int rd, int k) {
    const bool outer = k == 0 || k == 3;
    return (rd % 2 == 0) == outer ? 'A' : 'B';
}
// shader clock in MHz from the probe_clock kernel's {cycles, realtime ticks} (2026-11-07 v0252-f16 method,
// scratch/v0252_f16/w4a8_probe.hip): cycles / ticks * the wall clock rate (100 MHz on this 8060S, w4a8_bench.cpp log)
inline double clockMhz(unsigned long long cyc, unsigned long long ticks, double wall_mhz = 100.0) {
    return ticks ? static_cast<double>(cyc) / static_cast<double>(ticks) * wall_mhz : -1.0;
}

inline const char* kindName(Kind k) {
    switch (k) {
    case Kind::sx: return "sx";
    case Kind::same_bits: return "same_bits";
    case Kind::probe: return "probe";
    case Kind::sx_same_bits: return "sx_same_bits";
    case Kind::sx_probe: return "sx_probe";
    default: return "invalid";
    }
}

}  // namespace kt::sxarm
