// Attention kernel choice (ARCH-1 K-3), see attention.h. Moved from src/model/forward.cpp (Model::attnBlock's
// decode section, Model::prefillAttn, dq4Per / dq4Part / dq4Splits / awPer); same choices and grids, pinned by the
// K-0 launch tables.
// SPDX-License-Identifier: Apache-2.0

#include "whirl/ops/attention.h"

#include "../../kernels/gfx1151/attn_ws4_index.h"  // ws4::block_range (attn_ws4 / attn_ws4g split rule)

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace whirl::ops {

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
constexpr Dim3 D(u64 x, u64 y = 1, u64 z = 1) { return Dim3{static_cast<unsigned>(x), static_cast<unsigned>(y), static_cast<unsigned>(z)}; }
// positions per attn_split block (FD_CH in the kernels)
constexpr u32 fd_chunk = 64;

// attn_dq4 (kernels/gfx1151/attn.hip dq_per, DQ_NW 8, DQ_MAXS 128): keys per split for n_keys keys
// under a grid of n_split splits; keep in step with the kernel.
i32 dq4Per(i32 n_keys, u32 n_split) {
    const i32 ns = static_cast<i32>(std::min<u32>(n_split, 128));
    return std::max<i32>(8 * 32, (n_keys + ns * 64 - 1) / (ns * 64) * 64);
}
// a row's attn_dq4 key partition under n_split: {window branch, per, splits carrying keys}
std::array<i32, 3> dq4Part(i32 n_pos, i32 win, u32 n_split) {
    if (win != 0 && n_split > 1) {
        const i32 w = (win & 0xffff) * 64, min_pos = (win >> 16) * 1024;
        const i32 w0 = std::max<i32>(256, (n_pos - w) & ~63);
        if (n_pos >= min_pos && w0 > 256) {
            const i32 per = dq4Per(n_pos - w0, n_split - 1);
            return {1, per, 1 + (n_pos - w0 + per - 1) / per};
        }
    }
    const i32 per = dq4Per(n_pos, n_split);
    return {0, per, (n_pos + per - 1) / per};
}
}  // namespace

// smallest split count (8, 16, ... < full) with every row's partition equal to full's; else full
u32 dq4Splits(std::span<const i32> row_pos, i32 win, u32 full) {
    for (u32 s = 8; s < full; s *= 2) {
        bool same = true;
        for (const i32 p : row_pos) {
            const auto a = dq4Part(p + 1, win, s), b = dq4Part(p + 1, win, full);
            if (a[0] != b[0] || a[1] != b[1] || a[2] > static_cast<i32>(s)) {
                same = false;
                break;
            }
        }
        if (same) return s;
    }
    return full;
}

// v0252-8sq4 (F8): attention.h
u32 dq4MinKeysSplits(std::span<const i32> row_pos, i32 win, u32 full, u32 min_keys) {
    (void)win;  // the kernel's window branch keys on the grid only (grid >= 8 keeps it on, as dq4Splits' grids)
    if (min_keys == 0 || row_pos.empty()) return full;
    i32 n_max = 0;
    for (const i32 p : row_pos) n_max = std::max(n_max, p + 1);
    const u64 want = (static_cast<u64>(n_max) + min_keys - 1) / min_keys;
    u32 s = 8;
    while (s < want && s < 128) s *= 2;
    return std::min(s, full);
}

// v0252-8sq5: attention.h
bool dq4GridOk(std::span<const i32> row_pos, i32 win, u32 s, u32 full) {
    if (s < 1 || s > std::min<u32>(full, 256) || row_pos.empty()) return false;
    if (win != 0 && s < 8) return false;
    for (const i32 p : row_pos)
        if (p < 0 || dq4Part(p + 1, win, s)[2] > static_cast<i32>(s)) return false;
    return true;
}

// v0252-8sq5 (PLAN V1-109): attention.h
u32 dq4TableSplits(std::span<const i32> row_pos, std::span<const i32> row_base, i32 win, u32 full, u32 flag, const device::Dq4SplitTable& t) {
    if (flag == 0 || row_pos.empty()) return 0;
    if (flag != kDq4SplitsAuto) return flag <= 256 && dq4GridOk(row_pos, win, flag, full) ? flag : 0;
    if (!t.on) return 0;
    const std::size_t n = row_pos.size();
    i32 n_max = 0;
    for (const i32 p : row_pos) n_max = std::max(n_max, p + 1);
    // the window is active when the kernel takes its window branch (dq4Part at a grid >= 8; the threshold and w0 > 256)
    const bool win_on = win != 0 && dq4Part(n_max, win, 8)[0] == 1;
    std::size_t cls = 0;
    if (n == 1) {
        cls = win_on ? 3 : 0;
    } else {
        if (n > 3 || win != 0 || row_base.size() < n) return 0;
        for (std::size_t r = 1; r < n; ++r)
            if (row_base[r] != row_base[0] || row_pos[r] != row_pos[0] + static_cast<i32>(r)) return 0;
        cls = n - 1;
    }
    u32 s = 0;
    for (const device::Dq4SplitStep& st : t.steps[cls]) {
        if (st.splits == 0 || st.keys > static_cast<u32>(n_max)) break;
        s = st.splits;
    }
    return s != 0 && dq4GridOk(row_pos, win, s, full) ? s : 0;
}

// attn_split / attn_wsplit split size for n_pos positions (whole FD_CH chunks).
i32 awPer(i32 n_pos, u32 n_split) {
    const i32 span = static_cast<i32>(n_split * fd_chunk);
    const i32 q = n_pos + span - 1;
    // floor division (n_pos >= 1 here, so q >= 0)
    return (q >= 0 ? q / span : -((-q + span - 1) / span)) * static_cast<i32>(fd_chunk);
}

AttnDecodePlan chooseAttnDecode(const AttnDecodeProblem& p, const AttnDecodeFlags& f, const kernels::AttnKernels& k, const kernels::Caps& caps,
                                const device::Profile& prof) {
    const u32 n = p.n, hd = p.head_dim;
    const u32 grp_q = p.n_head / p.n_head_kv;
    AttnDecodePlan pl;
    // gfx1151, f16 / int8 KV: attn_ws4 (groups of one row) and attn_ws4g (multi-row verify
    // groups; DES-ATTN-8S T2 / T3). Every row's partials are bitwise those of an attn_wsplit1
    // one-query group whenever a group's rows share the split ranges, so the grouping that
    // caps.attn_group1 forbids for attn_wsplit1 is safe here. The split rule is the constant
    // ws4::kNs (64): the ranges depend on n_pos (and the draft window) only, WHIRL_FD_SPLITS
    // does not apply. WHIRL_ATTN_WS4=0: the old path below.
    const bool ws4_path = f.attn_ws4 && k.attn_ws4 != nullptr && k.attn_ws4g[0] != nullptr && k.attn_ws4g[1] != nullptr && k.attn_ws4g[2] != nullptr &&
                          k.attn_wsplit1 != nullptr && !p.kv_q4 && hd == ws4::kD && grp_q <= 16 && (f.dbg_flags & 2) == 0;
    // v0252-8sws (PLAN V1-88 on gfx1151): balance / fast q8 / q8h take the measured split constant (ws4SplitCount: 64 unless
    // the flag, the profile row and the kernel table all give another); the kernels below are then the _sp entries of that count
    // round 3: under auto the measured limits of the profile decide per step (ws4SplitForStep); a forced WHIRL_ATTN_LSPLIT=N skips them
    u32 ws4_ns = ws4_path ? ws4SplitCount(p.n_head_kv, p.kv_q8, f.attn_lsplit, prof.attn_ws4_split_blocks, k) : static_cast<u32>(ws4::kNs);
    if (ws4_path && f.attn_lsplit == kAttnLsplitAuto) ws4_ns = ws4SplitForStep(p, ws4_ns, prof.ws4_split_limits);
    int ws4_si = -1;  // index into kernels::kWs4SplitCounts, -1 = 64 (today's entries)
    for (int i = 0; i < 2; ++i)
        if (ws4_ns != static_cast<u32>(ws4::kNs) && kernels::kWs4SplitCounts[i] == ws4_ns) ws4_si = i;
    u32 n_split = ws4_path ? std::min<u32>(ws4_ns, (p.max_ctx + fd_chunk - 1) / fd_chunk) : std::min(f.fd_splits, (p.max_ctx + fd_chunk - 1) / fd_chunk);
    // FAST-8S-1 (q4 KV through attn_dq4): the smallest split count whose key partition (dq_per) is the
    // same as fd_splits' for every row: same partials, same combine order, so bitwise the same output. The
    // profile row says where it is on (the 8060S since FAST-8S-1, the R9700 since v0252-n2).
    // (the same conditions as the wsplit branch below, REVIEW-022 F10; they select attn_dq4 there: q4 KV + attn_dq4 +
    // GQA <= 8 make every row its own group (dq4_rows), so no caps.attn_group1 test is needed - gfx1201 has no such marker)
    // v0252-8sq4 (F8, fast only: q4 KV): with dq4_min_keys the split count comes from the longest row and the keys-per-split
    // target instead (another partition and combine order: output may change, which fast allows); same conditions
    const bool dq4_any = !ws4_path && p.kv_q4 && f.attn_dq4 && k.attn_dq4 != nullptr && grp_q <= 8 && k.attn_wsplit1 != nullptr && hd == 256 &&
                         (f.dbg_flags & 2) == 0;
    const bool dq4_rule = dq4_any && p.rows_known;
    // v0252-8sq5 (PLAN V1-109, fast only: q4 KV): the measured table (profile dq4_split_table, flag dq4_splits auto) or a forced
    // count, where dq4TableSplits decides (a valid grid for these rows); else today's rule. WHIRL_DQ4_MINKEYS, when set, wins
    const u32 n_split0 = n_split;
    const auto dq4Count = [&](std::span<const i32> rp, std::span<const i32> rb) {
        const u32 tab = f.dq4_min_keys == 0 ? dq4TableSplits(rp, rb, p.win, n_split0, f.dq4_splits, prof.dq4_split_table) : 0u;
        if (f.dq4_min_keys != 0) return dq4MinKeysSplits(rp, p.win, n_split0, f.dq4_min_keys);
        if (tab != 0) return tab;
        if (prof.attn_dq4_dynamic_splits && f.dq4_dyn) return dq4Splits(rp, p.win, n_split0);
        return n_split0;
    };
    if (dq4_rule) {
        n_split = dq4Count(p.row_pos.first(n), p.row_base.size() >= n ? p.row_base.first(n) : std::span<const i32>{});
    } else if (dq4_any && p.rows_one_seq && n <= kernels::kMaxVerifyRows && p.pos0_lo >= 0 && p.pos0_lo <= p.pos0_hi &&
               p.pos0_hi - p.pos0_lo < kE1GroupSpan) {
        // v0252-e1fast (PLAN V1-93 P3): an E1 verify of one slot (rows on the device: one sequence at consecutive positions, row
        // 0 at some position of [pos0_lo, pos0_hi]) takes the count the known rows would get when it is the SAME at every
        // position of the interval - so the verify's partials (and fast's output) are the synchronous cycle's; else the fixed
        // grid as before (one MTP draft in flight: two positions, they differ only at a table / rule breakpoint)
        std::array<i32, kernels::kMaxVerifyRows> rp{}, rb{};
        u32 c = 0;
        bool same = true;
        for (i32 p0 = p.pos0_lo; p0 <= p.pos0_hi && same; ++p0) {
            for (u32 r = 0; r < n; ++r) rp[r] = p0 + static_cast<i32>(r);
            const u32 s = dq4Count(std::span<const i32>(rp.data(), n), std::span<const i32>(rb.data(), n));
            same = p0 == p.pos0_lo || s == c;
            c = s;
        }
        if (same) n_split = c;
    }
    // v0252-l2split (PLAN V1-88): f16 / q8 / q8h KV on the attn_wsplit / attn_ws4r branch below (the conditions of that
    // branch; never q4 / attn_dq4, never the gfx1151 attn_ws4 path, never attn_split): the split count by machine fill
    // (lsplitCount; flag 0 = today's count). Before the grouping, which keys on awPer(pos, n_split).
    if (!ws4_path && !p.kv_q4 && k.attn_wsplit1 != nullptr && hd == 256 && grp_q <= 16 && (f.dbg_flags & 2) == 0)
        n_split = lsplitCount(n_split, p.n_head_kv, f.attn_lsplit, prof.attn_lsplit_blocks);
    pl.n_split = n_split;
    if (ws4_path) {
        // groups: consecutive rows of one sequence at consecutive positions whose split ranges
        // (per and draft-window ranges, ws4::block_range of their n_pos) are the same
        const i32 win = p.win;
        auto key = [&](i32 pp) { return ws4GroupKey(pp, ws4_ns, win); };
        const bool known = p.rows_known && n > 1 && (f.dbg_flags & 4) == 0;
        // v0252-e1grp (PLAN V1-93): an E1 verify of one slot - rows the host does not know, one sequence at consecutive
        // positions from row 0's, which lies in [pos0_lo, pos0_hi]: the groups that hold at every position of it
        const bool e1g = !p.rows_known && p.rows_one_seq && n > 1 && p.pos0_lo >= 0 && (f.dbg_flags & 4) == 0;
        u32 ng = 0, r = 0, widest = 1;
        if (e1g) {
            ng = ws4E1Groups(n, p.pos0_lo, p.pos0_hi, ws4_ns, win, static_cast<u32>(kernels::kMaxVerifyRows), pl.groups, widest);
            r = n;
        }
        while (r < n) {
            u32 c = 1;
            if (known) {
                const auto k0 = key(p.row_pos[r]);
                while (r + c < n && c < static_cast<u32>(kernels::kMaxVerifyRows) && p.row_base[r + c] == p.row_base[r] &&
                       p.row_pos[r + c] == p.row_pos[r] + static_cast<i32>(c) && key(p.row_pos[r + c]) == k0)
                    c += 1;
            }
            pl.groups.first[ng] = static_cast<i32>(r);
            pl.groups.count[ng] = static_cast<i32>(c);
            widest = std::max(widest, c);
            ng += 1;
            r += c;
        }
        if (widest == 1) {
            pl.kind = AttnDecodeKind::ws4;
            pl.f = ws4_si < 0 ? k.attn_ws4 : k.attn_ws4_sp[ws4_si];
            pl.grid = D(p.n_head_kv, n_split, ng);
            pl.block = D(128);
        } else {
            // CG 16-column tiles per block (<= 3: 8 rows x 6 heads), more rows in column-group blocks on grid.x
            const u32 cg = std::min<u32>(3, (widest * grp_q + 15) / 16);
            const u32 rpb = static_cast<u32>(ws4::rows_per_block(static_cast<int>(cg), static_cast<int>(grp_q)));
            pl.kind = AttnDecodeKind::ws4g;
            pl.f = ws4_si < 0 ? k.attn_ws4g[cg - 1] : k.attn_ws4g_sp[ws4_si][cg - 1];
            pl.grid = D(p.n_head_kv * ((widest + rpb - 1) / rpb), n_split, ng);
            pl.block = D(256);
        }
    } else if (k.attn_wsplit1 != nullptr && hd == 256 && grp_q <= 16 && (f.dbg_flags & 2) == 0) {
        // query groups: consecutive rows of one sequence whose split size `per` (a function of the position)
        // matches, <= 16 columns each (attn_wsplit1) or <= 32 (attn_wsplit2: one K/V pass for up to 32 / grp_q rows).
        // caps.attn_group1 (gfx1151): one query per group (its WMMA P.V is not exact when a masked key carries a
        // real V row). q4 KV with attn_dq4 (FC-1c, gfx1201 too): every row its own group, so decode, verify and
        // MTP rows all take attn_dq4 (a row's partials never depend on its batch)
        const bool dq4_rows = p.kv_q4 && f.attn_dq4 && k.attn_dq4 != nullptr && grp_q <= 8;
        const bool one_q = (f.dbg_flags & 4) != 0 || caps.attn_group1 || dq4_rows;
        const bool known = p.rows_known && n > 1;
        auto group = [&](u32 max_q, kernels::AwGroups& groups) {
            u32 ng = 0, r = 0, widest = 0;
            while (r < n) {
                u32 c = 1;
                if (known) {
                    const i32 per0 = awPer(p.row_pos[r] + 1, n_split);
                    while (r + c < n && c < max_q && p.row_base[r + c] == p.row_base[r] && p.row_pos[r + c] == p.row_pos[r] + static_cast<i32>(c) &&
                           awPer(p.row_pos[r + c] + 1, n_split) == per0)
                        c += 1;
                }
                groups.first[ng] = static_cast<i32>(r);
                groups.count[ng] = static_cast<i32>(c);
                widest = std::max(widest, c);
                ng += 1;
                r += c;
            }
            return std::pair<u32, u32>{ng, widest};
        };
        const u32 max_q1 = one_q ? 1 : 16 / grp_q;
        Function aw = k.attn_wsplit1;
        u32 ng = 0;
        bool wide = false;
        if (!one_q && f.attn_wide && k.attn_wsplit2 != nullptr && known && 32 / grp_q > max_q1) {
            const auto [ng2, widest2] = group(32 / grp_q, pl.groups);
            if (widest2 > max_q1) {
                aw = k.attn_wsplit2;
                ng = ng2;
                wide = true;
            }
        }
        if (!wide) ng = group(max_q1, pl.groups).first;
        // q4 KV: attn_dq4 (one query per group, GQA group <= 8; lossy fast-mode path)
        const bool dq4 = !wide && max_q1 == 1 && f.attn_dq4 && k.attn_dq4 != nullptr && grp_q <= 8;
        pl.kind = dq4 ? AttnDecodeKind::dq4 : AttnDecodeKind::wsplit;
        pl.f = dq4 ? k.attn_dq4 : aw;
        // v0252-8sq4 (F8 order): the gfx1151 twin with the verify row fastest (same arguments, grid, block and partials)
        if (dq4 && f.dq4_order && k.attn_dq4o != nullptr) pl.f = k.attn_dq4o;
        // v0252-ws4r97b (PLAN V1-87 phase 2): on a family whose profile row names a variant (gfx1201: q8 / q8h -> b, f16
        // -> plain; WHIRL_ATTN_WS4R overrides), the 4-wave pipelined attn_ws4r1 / attn_ws4r2 runs in place of the
        // attn_wsplit1 / attn_wsplit2 just chosen: same arguments, groups, grid, 128 threads and partial bits (kt ws4r,
        // R9700 q7 9525u: 216 bitwise rows, any grouping); nothing else in the plan changes. Never for q4 KV (no variant).
        if (!dq4 && !p.kv_q4)
            if (const Function r = attnWs4rFor(f.attn_ws4r, p.kv_q8 ? prof.attn_ws4r_q8 : prof.attn_ws4r_f16, wide, k)) pl.f = r;
        pl.grid = D(p.n_head_kv, n_split, ng);
        pl.block = D(dq4 ? 256 : 128);
    } else {
        pl.kind = AttnDecodeKind::split;
        pl.f = k.attn_split;
        pl.grid = D(p.n_head_kv, n_split, n);
        pl.block = D(256);
    }
    pl.combine_q8 = k.attn_combine_q8 != nullptr && p.o_on_gemv && !f.prec_dec && hd == 256;
    pl.combine_grid = D(p.n_head, n);
    return pl;
}

// v0252-l2split: attention.h
std::uint32_t lsplitCount(std::uint32_t n_split, std::uint32_t n_head_kv, std::uint32_t flag, std::uint16_t row) {
    const std::uint32_t blocks = flag == kAttnLsplitAuto ? row : flag;
    if (blocks == 0 || n_head_kv == 0) return n_split;
    return std::min(n_split, std::max<std::uint32_t>(2, blocks / n_head_kv));
}

// v0252-8sws: attention.h
std::uint32_t ws4SplitCount(std::uint32_t n_head_kv, bool kv_q8, std::uint32_t flag, std::uint16_t row, const kernels::AttnKernels& k) {
    const std::uint32_t full = static_cast<std::uint32_t>(ws4::kNs);
    if (!kv_q8 || flag == 0) return full;
    const std::uint32_t s = lsplitCount(full, n_head_kv, flag, row);
    for (int i = 0; i < 2; ++i)
        if (kernels::kWs4SplitCounts[i] == s && k.attn_ws4_sp[i] != nullptr && k.attn_ws4g_sp[i][0] != nullptr && k.attn_ws4g_sp[i][1] != nullptr &&
            k.attn_ws4g_sp[i][2] != nullptr)
            return s;
    return full;
}

// v0252-8sws round 3: attention.h
std::uint32_t ws4SplitForStep(const AttnDecodeProblem& p, std::uint32_t s, const device::Ws4SplitLimits& lim) {
    const std::uint32_t full = static_cast<std::uint32_t>(ws4::kNs);
    int si = -1;
    for (int i = 0; i < 2; ++i)
        if (kernels::kWs4SplitCounts[i] == s) si = i;
    if (si < 0 || !lim.on || p.n == 0) return full;
    const std::uint32_t n = p.n;
    const bool known = p.rows_known && p.row_pos.size() >= n;
    std::uint32_t cls = 0;
    if (n == 1) {
        cls = p.win != 0 ? 0u : 1u;
    } else if (!known) {
        // v0252-e1s8 round 2: an E1 verify of one slot (AttnDecodeProblem::rows_one_seq): one sequence, consecutive positions;
        // the keys below are max_ctx (every n_pos <= it). Any other unknown multi-row step: 64 as before
        if (!p.rows_one_seq || n > 9) return full;
        cls = n;
    } else {
        if (n > 9 || p.row_base.size() < n) return full;
        for (std::uint32_t r = 1; r < n; ++r)
            if (p.row_base[r] != p.row_base[0] || p.row_pos[r] != p.row_pos[0] + static_cast<std::int32_t>(r)) return full;
        cls = n;
    }
    std::uint64_t keys = 0;
    if (known) {
        for (std::uint32_t r = 0; r < n; ++r) keys = std::max<std::uint64_t>(keys, static_cast<std::uint64_t>(std::max<std::int32_t>(p.row_pos[r], 0)) + 1);
    } else {
        keys = p.max_ctx;  // one row the host does not know: its n_pos <= max_ctx
    }
    const std::uint32_t lm = lim.max_keys[si][cls];
    return lm != 0 && keys <= lm ? s : full;
}

// v0252-e1grp: attention.h
std::array<std::int32_t, 3> ws4GroupKey(std::int32_t pp, std::uint32_t ns, std::int32_t win) {
    const int np = pp + 1;
    const int s = static_cast<int>(ns);
    const ws4::Range r0 = ws4::block_range(np, 0, s, win);
    return std::array<std::int32_t, 3>{r0.b1 == ws4::kSink ? r0.b0 - 1 : 0, ws4::block_range(np, 1, s, win).b0, ws4::block_range(np, 2, s, win).b0};
}

// v0252-e1grp: attention.h
std::uint32_t ws4E1Groups(std::uint32_t n, std::int32_t lo, std::int32_t hi, std::uint32_t ns, std::int32_t win, std::uint32_t max_rows,
                          kernels::AwGroups& g, std::uint32_t& widest) {
    const bool iv = lo >= 0 && lo <= hi && hi - lo < kE1GroupSpan && max_rows > 1;
    std::uint32_t ng = 0, r = 0;
    widest = 1;
    while (r < n) {
        std::uint32_t c = 1;
        if (iv) {
            // row r + c joins while its key is the group head's at every row-0 position the device can hold
            auto joins = [&](std::uint32_t c1) {
                for (std::int32_t p0 = lo; p0 <= hi; ++p0)
                    if (ws4GroupKey(p0 + static_cast<std::int32_t>(r + c1), ns, win) != ws4GroupKey(p0 + static_cast<std::int32_t>(r), ns, win))
                        return false;
                return true;
            };
            while (r + c < n && c < max_rows && joins(c)) c += 1;
        }
        g.first[ng] = static_cast<std::int32_t>(r);
        g.count[ng] = static_cast<std::int32_t>(c);
        widest = std::max(widest, c);
        ng += 1;
        r += c;
    }
    return ng;
}

// v0252-ws4r97b: attention.h. 1 / 2 index the table's [plain, b] pair of the CG the wsplit choice took.
Function attnWs4rFor(std::uint32_t flag, std::uint8_t row, bool wide, const kernels::AttnKernels& k) {
    const std::uint32_t var = flag == kAttnWs4rAuto ? row : flag;
    if (var != 1 && var != 2) return nullptr;
    return (wide ? k.attn_ws4r2 : k.attn_ws4r1)[var - 1];
}

// v0252-c1port (C1, feat026-attnkg97 / -97k): the f16 attn_kg variant for NP query heads per block. Exhaustive in np
// (DISCOVERY v4 C3-1): each NP is written out and any other np gives nullptr, so a new NP (C11's 8) can never get
// another NP's kernel under its own grid / block - the coupling llama.cpp gets from one template parameter for the
// kernel and its launch (fattn.cu:230-252). var 1 attn_kgv, var 3 attn_kgk (both designed bit-identical to attn_kg);
// var 0 and every other value: nullptr (var 2 attn_kgw is not ported: not bit-identical).
Function attnKgVariant(std::uint32_t var, const kernels::AttnKernels& k, std::uint32_t np) {
    if (var != 1 && var != 3) return nullptr;
    const bool kgk = var == 3;
    switch (np) {
        case 6: return kgk ? k.attn_kgk6 : k.attn_kgv6;
        case 4: return kgk ? k.attn_kgk4 : k.attn_kgv4;
        case 2: return kgk ? k.attn_kgk2 : k.attn_kgv2;
        default: return nullptr;
    }
}

// v0252-c1acc (C-1): the auto table's var for (np, path); 0 for any (np, path) not in kAttnKgAuto
std::uint32_t attnKgAutoVar(std::uint32_t np, KgPath path) {
    for (const KgAutoRow& r : kAttnKgAuto)
        if (r.np == np && r.path == path) return r.var;
    return 0;
}

// WMMA prefill attention of n queries at positions pos0 .. (keys 0 .. pos0 + n - 1), split over head ranges so
// one launch does at most ~4096 x 128k query-key pairs x all heads. Same results as one launch.
// f16 / q8 / q8h / q8v KV: attn_kg (NP query heads of one KV head per block; bit-identical to attn_kx) when NP
// divides the GQA group, the head ranges stay whole groups of NP and the softmax scale is a power of two.
// v0252-c1port (C1): with attn_kg_var set, the f16 attn_kg launch (plain f16 KV, and Q8P's f16 attn_kgf on the
// dequantized rows) takes attnKgVariant's kernel for the same NP, grid and block when the code object has it.
AttnPrefillPlan chooseAttnPrefill(const AttnPrefillProblem& p, const AttnPrefillFlags& f, const kernels::AttnKernels& k) {
    AttnPrefillPlan pl;
    auto& st = pl.steps;
    const u32 n = p.n, n_head = p.n_head;
    // head ranges per launch: at most ~4096 x 128k query-key pairs x all heads (Windows TDR)
    auto headParts = [&](u64 keys) {
        const u64 work = static_cast<u64>(n) * keys;
        const u64 budget = 4096ull * 131072ull;
        u32 parts = static_cast<u32>(std::min<u64>(n_head, (work + budget - 1) / budget));
        while (parts > 1 && n_head % parts != 0) parts += 1;  // whole head ranges
        return parts;
    };
    auto attn = [&](Function fn, Dim3 g, Dim3 b, u32 head0, bool copy, bool ranged, u32 r0, u32 r1) {
        AttnStep s;
        s.op = AttnStep::Op::attn;
        s.f = fn;
        s.grid = g;
        s.block = b;
        s.head0 = head0;
        s.from_copy = copy;
        s.ranged = ranged;
        s.r0 = r0;
        s.r1 = r1;
        st.push_back(s);
    };
    const u32 parts = headParts(static_cast<u64>(p.pos0) + n);
    const u32 hp = n_head / parts;
    const u32 grp = n_head / p.n_head_kv;
    Function kg = nullptr;
    u32 np = 0;
    int sexp = 0;
    const bool pow2 = std::frexp(p.scale, &sexp) == 0.5f;
    // v0252-strixc2: the balance attn_sx<NP> for this shape (nullptr unless the plan's attn_sx flag is on and the code
    // object has the kernel); grid ceil(n / (64 / NP)) query tiles x (hp / NP) head groups, block 256
    // v0252-attnsx round 10: attn_sxn<NP> only for a chunk whose KV end (pos0 + n) is <= attn_sxn_kv_max (attnSxnAt; same bits)
    const AttnSxPick sx =
        f.attn_sx_on ? attnSxFor(k, grp, hp, p.head_dim, attnSxnAt(f.attn_sxn_on, static_cast<u64>(p.pos0) + n, f.attn_sxn_kv_max)) : AttnSxPick{};
    const Dim3 sxGrid = sx.f != nullptr ? D((n + kAttnSxCols / sx.np - 1) / (kAttnSxCols / sx.np) * (hp / sx.np)) : D(0);
    if (f.attn_kg_on && p.head_dim == 256 && pow2) {
        for (const auto& [fn, c] : {std::pair{k.attn_kg6, 6u}, std::pair{k.attn_kg4, 4u}, std::pair{k.attn_kg2, 2u}})
            if (fn != nullptr && grp % c == 0 && hp % c == 0) {
                kg = fn;
                np = c;
                break;
            }
    }
    const bool kx = f.attn_kx_on && k.attn_kx != nullptr && p.head_dim == 256;
    // q8 / q8h KV: keys 0 .. pos0 + n - 1 dequantized once into f16 rows (ffn_g / ffn_u, free during attention),
    // then the f16 attn_kg: the same f16 K / V values as attn_kg_q8 converts in its waves (bit-identical)
    const u32 rows = p.pos0 + n, row_el = p.n_head_kv * p.head_dim;
    if (kg != nullptr && f.attn_dqf_on && k.kv_dq_rows != nullptr && p.dq_ptab && rows <= p.dq_rows) {
        Function kf = np == 6 ? k.attn_kgf6 : np == 4 ? k.attn_kgf4 : k.attn_kgf2;
        // v0252-c1port: the attn_kg variant of this NP on the dequantized rows (same grid / block / bits as attn_kgf)
        if (kf != nullptr)
            if (const Function v = attnKgVariant(attnKgVarFor(f.attn_kg_var, np, KgPath::q8p), k, np)) kf = v;
        if (kf != nullptr) {
            AttnStep dq;
            dq.op = AttnStep::Op::dq_rows;
            dq.f = k.kv_dq_rows;
            dq.grid = D(static_cast<u32>((static_cast<u64>(rows) * row_el + 2047) / 2048));
            dq.nrows = rows;
            dq.row_el = row_el;
            st.push_back(dq);
            for (u32 q = 0; q < parts; ++q) attn(kf, D((n + 15) / 16, hp / np), D(64 * np), q * hp, true, false, 0, 0);
            return pl;
        }
    }
    auto dqRange = [&](u32 r0, u32 nr) {
        AttnStep dq;
        dq.op = AttnStep::Op::dq_rows_r;
        dq.f = k.kv_dq_rows_r;
        dq.grid = D(static_cast<u32>((static_cast<u64>(nr) * row_el + 2047) / 2048));
        dq.r0 = r0;
        dq.nrows = nr;
        dq.row_el = row_el;
        st.push_back(dq);
    };
    // KG-3 (gfx1151, no attn_kg): q8 / q8h / q4 keys dequantized into ffn_g / ffn_u (kv_dq_rows_r) and the f16
    // attn_prefill_wmma on them - one launch series when they fit, else key ranges of <= dq_rows walked by
    // attn_prefill_wmma_s with the softmax state carried. Bit-identical to attn_prefill_wmma_q8 / _q4.
    if (kg == nullptr && f.attn_dqf_on && k.attn_pwf != nullptr && k.attn_pws != nullptr && k.kv_dq_rows_r != nullptr && p.dq_ptab && p.dq_st_ml &&
        p.dq_rows >= 4096 && rows <= kDqMaxKeys && p.head_dim == 256) {
        const u32 seg = f.attn_seg >= 256 ? std::min(f.attn_seg, p.dq_rows / 256 * 256) : p.dq_rows / 256 * 256;
        // v0252-8sfp: fast takes the int4 Q.K^T forms on the same copy, same grids (not bitwise; attn_sx is balance-only,
        // so the two never meet)
        const bool i4 = f.attn_i4qk_on && k.attn_pwf_i4 != nullptr && k.attn_pws_i4 != nullptr;
        // v0252-8sattn3: the int4 Q-in-LDS + prefetch pair in place of the int4 pair (same bits, same grids)
        const bool i4p = i4 && f.attn_i4pf_on && k.attn_pwf_i4p != nullptr && k.attn_pws_i4p != nullptr;
        Function pwf = i4p ? k.attn_pwf_i4p : i4 ? k.attn_pwf_i4 : k.attn_pwf;
        const Function pws = i4p ? k.attn_pws_i4p : i4 ? k.attn_pws_i4 : k.attn_pws;
        // v0252-attnlat: the one-clause f16 kernel in place of attn_pwf (= attn_prefill_wmma) on the one-range copy; the copy
        // holds at most dq_rows rows, so its byte offsets stay below dq_rows x row bytes (the guard's size)
        const PfxPick pfx_copy = i4 ? PfxPick::off : attnPfxPick(f.attn_pfx_on, k.attn_pfx != nullptr, static_cast<u64>(p.dq_rows) * row_el * 2);
        for (u32 r0 = 0; r0 < rows; r0 += seg) {
            const u32 r1 = std::min(rows, r0 + seg), nr = r1 - r0;
            dqRange(r0, nr);
            if (r0 == 0 && r1 == rows) {  // all keys in one range: the plain f16 kernel
                // v0252-strixc2: balance takes attn_sx<NP> on the same f16 copy (not bitwise; precise / fast never)
                if (sx.f != nullptr) {
                    for (u32 q = 0; q < parts; ++q) attn(sx.f, sxGrid, D(256), q * hp, true, false, r0, r1);
                    break;
                }
                if (pfx_copy == PfxPick::on) pwf = k.attn_pfx;
                pl.pfx_guarded = pfx_copy == PfxPick::guarded;
                for (u32 q = 0; q < parts; ++q) attn(pwf, D((n + 127) / 128, hp), D(256), q * hp, true, false, r0, r1);
                break;
            }
            const u32 sp = headParts(nr), shp = n_head / sp;
            for (u32 q = 0; q < sp; ++q) attn(pws, D((n + 127) / 128, shp), D(256), q * shp, true, true, r0, r1);
        }
        return pl;
    }
    // KG-3 (gfx1151), WHIRL_ATTN_SEG: f16 KV walked in key ranges straight from the cache (same series)
    if (kg == nullptr && !p.kv_q8 && f.attn_seg >= 256 && k.attn_pws != nullptr && p.dq_st_ml && p.head_dim == 256 && !kx && rows > f.attn_seg) {
        for (u32 r0 = 0; r0 < rows; r0 += f.attn_seg) {
            const u32 r1 = std::min(rows, r0 + f.attn_seg), nr = r1 - r0;
            const u32 sp = headParts(nr), shp = n_head / sp;
            for (u32 q = 0; q < sp; ++q) attn(k.attn_pws, D((n + 127) / 128, shp), D(256), q * shp, false, true, r0, r1);
        }
        return pl;
    }
    // FC-1c: q8 / q8h past the scratch (rows > dq_rows) and q4 (no native attn_kg): the keys in ranges of
    // <= dq_rows, each dequantized into ffn_g / ffn_u and walked by attn_kgs with the softmax state carried
    if (f.attn_dqf_on && k.kv_dq_rows_r != nullptr && p.dq_ptab && p.dq_st_ml && p.dq_rows >= 4096 && rows <= kDqMaxKeys && p.head_dim == 256 && pow2 &&
        f.attn_kg_on) {
        Function ks = nullptr;
        u32 nps = 0;
        for (const auto& [fn, c] : {std::pair{k.attn_kgs6, 6u}, std::pair{k.attn_kgs4, 4u}, std::pair{k.attn_kgs2, 2u}})
            if (fn != nullptr && grp % c == 0 && n_head % (c * 2) == 0) {
                ks = fn;
                nps = c;
                break;
            }
        if (ks != nullptr) {
            const u32 seg = p.dq_rows / 256 * 256;
            // v0252-fasta (KgPath::dqr1): every key in one range -> the same dequant step and launches with attn_kgk<nps>
            // on the copy instead of attn_kgs (M0-A: bit-identical on q4 dq rows, kgk / kgs 0.77 (NP 4) / 0.87 (NP 6) at
            // 128k). Only var 3: attn_kgv was not run on q4 rows. More than one range keeps attn_kgs (no state carry in kgk).
            const Function kk = attnKgVarFor(f.attn_kg_var, nps, KgPath::dqr1) == 3 ? attnKgVariant(3, k, nps) : nullptr;
            if (kk != nullptr && rows <= seg) {
                dqRange(0, rows);
                u32 sp = headParts(rows);
                while (sp > 1 && (n_head / sp) % nps != 0) sp += 1;
                if (n_head % sp != 0 || (n_head / sp) % nps != 0) sp = 1;
                const u32 shp = n_head / sp;
                for (u32 q = 0; q < sp; ++q) attn(kk, D((n + 15) / 16, shp / nps), D(64 * nps), q * shp, true, false, 0, 0);
                return pl;
            }
            for (u32 r0 = 0; r0 < rows; r0 += seg) {
                const u32 r1 = std::min(rows, r0 + seg), nr = r1 - r0;
                dqRange(r0, nr);
                u32 sp = headParts(nr);
                while (sp > 1 && (n_head / sp) % nps != 0) sp += 1;
                if (n_head % sp != 0 || (n_head / sp) % nps != 0) sp = 1;
                const u32 shp = n_head / sp;
                for (u32 q = 0; q < sp; ++q) attn(ks, D((n + 15) / 16, shp / nps), D(64 * nps), q * shp, true, true, r0, r1);
            }
            return pl;
        }
    }
    // v0252-c1port: f16 KV from the cache takes the attn_kg variant of this NP (same grid / block / bits); q8 / q8v
    // from the cache keep attn_kg<np>_q8 / _q8v (the variants are f16 kernels)
    if (kg != nullptr && !p.kv_q8)
        if (const Function v = attnKgVariant(attnKgVarFor(f.attn_kg_var, np, KgPath::f16), k, np)) kg = v;
    // v0252-attnlat: the f16 cache read in place by attn_prefill_wmma (no attn_kx): the one-clause kernel when the flag, the
    // kernel and the 4 GiB guard on one K / V array (kv_bytes) allow it
    Function pw = k.attn_prefill_wmma;
    if (!kx && !p.kv_q8 && kg == nullptr && !(sx.f != nullptr)) {
        const PfxPick pc = attnPfxPick(f.attn_pfx_on, k.attn_pfx != nullptr, p.kv_bytes);
        if (pc == PfxPick::on) pw = k.attn_pfx;
        pl.pfx_guarded = pc == PfxPick::guarded;
    }
    for (u32 q = 0; q < parts; ++q) {
        if (kg != nullptr)
            attn(kg, D((n + 15) / 16, hp / np), D(64 * np), q * hp, false, false, 0, 0);
        else if (sx.f != nullptr && !p.kv_q8)  // v0252-strixc2: balance, f16 cache (in place of attn_kx / attn_prefill_wmma)
            attn(sx.f, sxGrid, D(256), q * hp, false, false, 0, 0);
        else
            attn(kx ? k.attn_kx : pw, D((n + 127) / 128, hp), D(kx ? 512 : 256), q * hp, false, false, 0, 0);
    }
    return pl;
}

// v0252-strixc2: strix fattn_rdna35_ncols2 (fattn-rdna35.cu:863-870) - the first of 8 / 4 / 2 dividing the GQA ratio - also
// dividing the heads of one launch (the head groups of a block never cross a launch), written out per NP
AttnSxPick attnSxFor(const kernels::AttnKernels& k, std::uint32_t grp, std::uint32_t hp, std::uint32_t head_dim, bool nosel) {
    AttnSxPick r;
    if (head_dim != 256 || grp == 0 || hp == 0) return r;
    for (const std::uint32_t np : {8u, 4u, 2u})
        if (grp % np == 0) {
            if (hp % np != 0) return r;
            r.f = np == 8 ? k.attn_sx8 : np == 4 ? k.attn_sx4 : k.attn_sx2;
            // v0252-attnsx: the select-free form of the same NP (same grid) when asked for and present
            if (nosel && r.f != nullptr)
                if (const Function n = np == 8 ? k.attn_sxn8 : np == 4 ? k.attn_sxn4 : k.attn_sxn2) r.f = n;
            r.np = r.f != nullptr ? np : 0;
            return r;
        }
    return r;
}

const char* attnPrepName(AttnPrep p) {
    switch (p) {
        case AttnPrep::mrope: return "mrope";
        case AttnPrep::fused: return "fused";
        case AttnPrep::split: return "split";
    }
    return "?";
}

AttnPrep chooseAttnPrep(bool mrope_on, std::uint32_t head_dim, bool kv_q8, bool no_fuse, const kernels::AttnKernels& k) {
    // vision: image prompt / decode after one: multi-section RoPE positions
    if (mrope_on) return AttnPrep::mrope;
    // q/k norm + RoPE + K/V store in one launch (same arithmetic); q8 KV: always (it holds the quantizer and the rotation)
    if (k.attn_prep != nullptr && (!no_fuse || kv_q8) && head_dim <= 512) return AttnPrep::fused;
    return AttnPrep::split;
}

const char* attnCoreName(AttnCore c) {
    switch (c) {
        case AttnCore::decode: return "decode";
        case AttnCore::prefill: return "prefill";
        case AttnCore::naive: return "naive";
    }
    return "?";
}

}  // namespace whirl::ops
