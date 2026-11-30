// whirl-kernel-test --bench fdq --fdq-stride ROW,... (v0252-gemm8s3 round 2, PLAN V1-53, kernel SOP step 4 "measure"): the row
// table of the K 6144 stride test, HIP-free so it is unit-tested on the CPU (tests\kernels\unit\kt_bench_tests.cpp).
// SPDX-License-Identifier: Apache-2.0
//
// Question (progress\v0252-gemm8s3.HANDOFF.md section 3): gemmfq_t2g8_mxfp4 spends 5888 ns per wave-round per 64-column K block
// on the two Swift K 6144 shapes (ssm_out, attn_output; N 5120) against 4447 on ffn_gate - is it the f16 activation row stride
// K x 2 = 12288 B (2^12 x 3)? The kernel reads X[t * K + k] (no lda argument) and W row r at r * row_bytes (row_bytes IS an
// argument), so the bench can vary the weight stride alone but the activation stride only together with K.
// Every row has N = 5120 except ffn_gate, so the grid (cdiv(n, 256) x cdiv(5120, 128) = 320 blocks at n 2048, 8 rounds of 40
// resident blocks) is the same and the per-K-block time is T / (K / 64). What changes between the rows:
//   k6144   K 6144 (96 K blocks), X stride 12288 B = 2^12 x 3, W row 3264 B = 2^6 x 51   (the synthetic twin of the Swift rows)
//   k6144w  K 6144 (96 K blocks), X stride 12288 B,            W row 3400 B = 2^3 x 425  (W row padded to k6400's: +136 B of
//           zeros after the 24 data super-blocks; the kernel never reads them) -> k6144 vs k6144w = the weight stride alone
//   k6400   K 6400 (100 K blocks), X stride 12800 B = 2^9 x 25, W row 3400 B          -> k6144w vs k6400 = the activation stride
//           (+ 4 K blocks: FLOPs and bytes x 100/96; compared per K block)
//   k5120   K 5120 (80 K blocks), X stride 10240 B = 2^11 x 5, W row 2720 B = 2^5 x 85 (ffn_gate's strides at N 5120)
//   ssm_out / attn_output  the Swift tensors (blk.0.ssm_out, blk.3.attn_output: 5120 x 6144) - real E8M0 scales
//   ffn_gate  Swift blk.0.ffn_gate (17408 x 5120, 28 rounds): the profile's reference rate, per round per K block
// The rows run in the order given (ABBA across kt processes). Synthetic rows: kt randomMat (E8M0 118..126, the fast decode path).
#pragma once

#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace kt::fdqstride {

inline constexpr int kMxSuperCols = 256;   // one MXFP4 super-block: 8 E8M0 bytes + 128 nibble bytes = 256 columns
inline constexpr int kMxSuperBytes = 136;
inline constexpr int kKBlock = 64;         // gemmfq's K chunk (one LDS round)

struct Row {
    const char* name;
    const char* tensor;  // a Swift tensor name, or nullptr = synthetic MXFP4 (kt randomMat)
    int nrows, ncols;    // N x K
    int w_row_bytes;     // the row stride the kernel is launched with (>= ncols / 256 x 136)
};
inline constexpr Row kRows[] = {
    {"k6144", nullptr, 5120, 6144, 6144 / kMxSuperCols * kMxSuperBytes},
    {"k6144w", nullptr, 5120, 6144, 6400 / kMxSuperCols * kMxSuperBytes},
    {"k6400", nullptr, 5120, 6400, 6400 / kMxSuperCols * kMxSuperBytes},
    {"k5120", nullptr, 5120, 5120, 5120 / kMxSuperCols * kMxSuperBytes},
    {"ssm_out", "blk.0.ssm_out.weight", 5120, 6144, 6144 / kMxSuperCols * kMxSuperBytes},
    {"attn_output", "blk.3.attn_output.weight", 5120, 6144, 6144 / kMxSuperCols * kMxSuperBytes},
    {"ffn_gate", "blk.0.ffn_gate.weight", 17408, 5120, 5120 / kMxSuperCols * kMxSuperBytes},
    // round 3: the other N 5120 GEMM of the forward (after silu_mul, accumulate 1 like ssm_out / attn_output, 272 K blocks)
    {"ffn_down", "blk.0.ffn_down.weight", 5120, 17408, 17408 / kMxSuperCols * kMxSuperBytes},
};

// round 3 (--fdq-cond): forward-like launch conditions of a row. The forward launches ssm_out (gdn.cpp:367), attn_output
// (attn.cpp:162) and ffn_down (ffn.cpp:57) with accumulate 1 into the f32 residual x (read-modify-write of N x n x 4 B in the
// epilogue), the kt rows with accumulate 0. Each condition is one more cell of the row (name suffix ".c<cond>"):
//   base   accumulate 0, one X and one Y (the bench as before; full-output bitwise row)
//   acc    accumulate 1, one Y (residual hot as far as the bench leaves it)
//   accyc  accumulate 1, Y rotated over rotCopies copies (cold residual, as after the GDN / attention kernels)
//   xc     accumulate 0, X rotated over rotCopies copies (cold input)
//   pre    accumulate 1 after the A pair's dequant_f16 (a DRAM-streaming producer, like gated_norm / f32_to_f16 / silu_mul);
//          the A side of this cell is that dequant alone, so T(GEMM after producer) = T_B - T_A
// Non-base cells are timed only (the shipped kernel; outputs not compared: accumulating launches change y every launch).
// Round 4: producer variants that differ in ONE property each, all accumulate 1, the A side = the producer alone. S = the
// dequant's write size N x K x 2 B (the buffer is the A pair's w16 scratch). The kernels ktpre_read / ktpre_write / probe_clock
// are measurement-only, in scratch\v0252_gemm8s3\kt_pre.hip, loaded through --ab (never in a product object):
//   prerd   reads S bytes, writes nothing (a word only on an impossible value)
//   prewr   writes S bytes, reads nothing
//   prews   writes S bytes into a kWriteSmallBytes window (L2-sized: the same stores without a DRAM-sized dirty footprint)
//   accclk  acc with the shader-clock probe (one wave, ~50 us) right before the GEMM; A = the probe alone
//   preclk  pre with the probe between the dequant and the GEMM; A = dequant + probe. The probe's MHz are printed as
//           "fdqclock <cell> ..." lines after the cell.
// Round 5: prewrnt = prewr with non-temporal stores (ktpre_write_nt; gfx1151: global_store_b128 ... glc slc dlc);
//   prex / prexnt = write the GEMM's OWN input X (n x K x 2 B, f16 1.0 everywhere) with normal / non-temporal stores
//   (ktpre_fill / ktpre_fill_nt) - the forward's pattern (gated_norm_x16 / f32_to_f16 write what ssm_out / attn_out read).
enum class PreKind { none, dq, read, write, write_small, write_nt, fill_x, fill_x_nt };
struct Cond {
    const char* name;
    bool acc, rot_y, rot_x, pre;
    PreKind pre_kind;
    bool clk;
};
inline constexpr std::size_t kWriteSmallBytes = std::size_t(2) << 20;
inline constexpr Cond kConds[] = {{"base", false, false, false, false, PreKind::none, false},
                                  {"acc", true, false, false, false, PreKind::none, false},
                                  {"accyc", true, true, false, false, PreKind::none, false},
                                  {"xc", false, false, true, false, PreKind::none, false},
                                  {"pre", true, false, false, true, PreKind::dq, false},
                                  {"prerd", true, false, false, true, PreKind::read, false},
                                  {"prewr", true, false, false, true, PreKind::write, false},
                                  {"prews", true, false, false, true, PreKind::write_small, false},
                                  {"accclk", true, false, false, false, PreKind::none, true},
                                  {"preclk", true, false, false, true, PreKind::dq, true},
                                  {"prewrnt", true, false, false, true, PreKind::write_nt, false},
                                  {"prex", true, false, false, true, PreKind::fill_x, false},
                                  {"prexnt", true, false, false, true, PreKind::fill_x_nt, false}};
// the cell's A side is the producer (and / or the probe) alone, so T(GEMM) = T_B - T_A
inline bool aIsProducer(const Cond& c) { return c.pre_kind != PreKind::none || c.clk; }
inline const Cond* findCond(const std::string& name) {
    for (const Cond& c : kConds)
        if (name == c.name) return &c;
    return nullptr;
}
// copies of a rotated buffer: at least 512 MiB in total (16 x the 8060S's 32 MiB MALL), at least 2
inline int rotCopies(std::size_t bytes) {
    const std::size_t want = std::size_t(512) << 20;
    const std::size_t n = bytes ? (want + bytes - 1) / bytes : 2;
    return n < 2 ? 2 : static_cast<int>(n);
}
inline bool parseCond(const std::string& csv, std::vector<std::string>& out, std::string& err) {
    out.clear();
    std::stringstream ss(csv);
    std::string f;
    while (std::getline(ss, f, ',')) {
        if (f.empty()) continue;
        if (!findCond(f)) {
            err = "--fdq-cond: unknown condition '" + f + "' (conditions: base acc accyc xc pre prerd prewr prews accclk preclk prewrnt prex prexnt)";
            return false;
        }
        for (const std::string& o : out)
            if (o == f) {
                err = "--fdq-cond: condition '" + f + "' given twice";
                return false;
            }
        out.push_back(f);
    }
    if (out.empty()) {
        err = "--fdq-cond: empty list";
        return false;
    }
    return true;
}

inline const Row* find(const std::string& name) {
    for (const Row& r : kRows)
        if (name == r.name) return &r;
    return nullptr;
}
inline std::int64_t actStrideBytes(const Row& r) { return static_cast<std::int64_t>(r.ncols) * 2; }
inline int kBlocks(const Row& r) { return r.ncols / kKBlock; }

// "a,b,c" -> rows in that order; false + err on an unknown or repeated name or an empty list
inline bool parse(const std::string& csv, std::vector<std::string>& out, std::string& err) {
    out.clear();
    std::stringstream ss(csv);
    std::string f;
    while (std::getline(ss, f, ',')) {
        if (f.empty()) continue;
        if (!find(f)) {
            err = "--fdq-stride: unknown row '" + f + "' (rows: k6144 k6144w k6400 k5120 ssm_out attn_output ffn_gate ffn_down)";
            return false;
        }
        for (const std::string& o : out)
            if (o == f) {
                err = "--fdq-stride: row '" + f + "' given twice";
                return false;
            }
        out.push_back(f);
    }
    if (out.empty()) {
        err = "--fdq-stride: empty row list";
        return false;
    }
    return true;
}

// copy an MXFP4 matrix with rows of src_rb bytes into rows of dst_rb >= src_rb bytes (the tail of each row zero)
inline std::vector<std::uint8_t> padRows(const std::vector<std::uint8_t>& src, int nrows, std::size_t src_rb, std::size_t dst_rb) {
    std::vector<std::uint8_t> d(static_cast<std::size_t>(nrows) * dst_rb, 0);
    for (int r = 0; r < nrows; ++r)
        std::memcpy(d.data() + static_cast<std::size_t>(r) * dst_rb, src.data() + static_cast<std::size_t>(r) * src_rb, src_rb);
    return d;
}

}  // namespace kt::fdqstride
