// Host-side ABI of the WHIRL HIP kernels (kernels/*.hip): kernel argument
// structs, launch constants, GEMM / GEMV configuration tables, and a kernel
// table that resolves every entry point by name from the embedded code
// object of the current device.
// SPDX-License-Identifier: Apache-2.0
//
// The model code calls kernels through this header only.
//
// Conventions shared by all kernels
//   * Device pointers are passed as hip::DevPtr (uint64_t) in the launch
//     argument list; structs passed by value contain DevPtr fields.
//   * Integer scalars are int32_t, flags ("accumulate", "advance") are int32_t
//     0/1, floats are float. Argument types must match exactly (see
//     hip::launch).
//   * Weight matrices stay in their GGUF block format, row-major, `row_bytes`
//     bytes per row (MXFP4 uses WHIRL's 136-byte superblock layout, see
//     kernels/common.hip). `ncols` is the inner (K) dimension.
//   * Int8 activations ("xq / xd"): x quantized per 32 values, xq int8[n],
//     xd float[n / 32] scales (quantize_q8 / rmsnorm_q8 / silu_mul_q8 ...).
//   * `skip` (nullable): if *skip != 0 the kernel returns immediately (device
//     side early-out for captured graphs).
//
// Signatures by family (T = weight type suffix, see typeSuffix()):
//
//  f32-activation matvec (256 threads, 8 rows per block):
//   gemv_<T>_<1|4|8>(W, u64 row_bytes, const float* x, float* y, int ncols,
//                    int nrows, int x_stride, int y_stride, int accumulate)
//  int8 decode GEMV (256 threads; 8 rows per block for 1 wave per row):
//   gemvq_<T>(GvArgs g, const int8* xq, const float* xd, int ncols,
//             int accumulate, const int* skip)                  [1 token]
//   gemvq_nt<N>_<T>, gemvq_nt<N>r<R>_<T>, gemvw_nt<N>v<V>_<T>  [N = 2..16]
//            (W, u64 row_bytes, const int8* xq, const float* xd, float* y,
//             int ncols, int nrows, int accumulate, const int* skip)
//   ggemvq_nt<N>_<T>, ggemvq_nt<N>r<R>_<T>, ggemvw_nt<N>v<V>_<T>
//            (GvArgs g, xq, xd, int ncols, int accumulate, const int* skip)
//   quantize_q8(const float* x, int8* xq, float* xd, int n)
//   gemv_d2_nt<N>(const u8* W, xq, xd, float* y, int ncols, int nrows, skip)
//  prefill GEMM (Y[t][r] (+)= W[r] . X[t]):
//   gemm_<T>(W, rb, const float* X, float* Y, ncols, nrows, n_tok, accumulate)
//   gemm_wmma_<T>, gemm3_<T>, gemm_c<i>_<T>, gemms_c<i>_<T>, gemmhq_<T>
//            (W, rb, const f16* X, float* Y, ncols, nrows, n_tok, accumulate)
//   gemm_ch<i>_f16, gemmsh_c<i>_<T>, gemmhqh_<T>: same args, Y written as f16
//            (the `float* Y` slot carries an f16 pointer; accumulate ignored)
//   gemmh_f16 / gemmhh_f16(const f16* W, const f16* X, float* Y, ncols,
//            nrows, n_tok, accumulate)
//   dequant_f16_<T>(W, rb, f16* out, ncols, nrows); f32_to_f16(x, y, n)
//   gemvhf_<T> / gemvhf2_<T>(W, rb, const float* X, float* Y, ncols, nrows, n_tok, accumulate)  (v0252-c3port, gfx1201
//            only, no f16 entry): gemvh_<T> / gemvh2_<T> with X rounded to f16 in the kernel as f32_to_f16 does
//   gemvhg_<T>(GvArgs g, const f16* X, ncols, n_tok, accumulate)  (v0252-8sdec, gfx1151 only, paired types: mxfp4):
//            up to 3 matrices on the same X in one launch, tiles of 16 rows numbered matrix by matrix (g.b1 / g.b2 =
//            first tile of matrix 1 / 2), n_tok <= 16; bitwise == gemvh_<T> per matrix
//   qact_fp8 / qact_fp8t(const float* x, u8* q, float* sx, int ncols)
//   gemm8_c<i>, gemm8h_c<i>, gemm8t_c<i>, gemm8th_c<i>(W, rb, const u8* wref,
//            const u8* X8, const float* sx, float* Y, ncols, nrows, n_tok, acc)
//  norms / elementwise:
//   rmsnorm(x, w, out, int n, int in_stride, int out_stride, float eps)
//   rmsnorm_q8(x, w, out, xq, xd, int n, float eps)
//   rmsnorm_q8_rows(x, w, out, xq, xd, int n, float eps, RowIdx src)
//   rmsnorm_x8 / rmsnorm_x16 / rmsnorm_x8t(x, w, u8* q, float* sx, n, eps)
//   rmsnorm_x8h16 / rmsnorm_x8h16t(x, w, u8* q, float* sx, f16* q16, n, eps)
//            (fp8 row-major / tiled + f16 row-major from one norm; optional)
//   l2norm(float* x, int n, int stride, int tok_stride, float eps)
//   add_inplace(a, b, n); silu_mul(a, b, n); silu_mul_q8(g, u, xq, xd, n)
//   silu_mul_x8 / x16 / x8t(const float* g, const float* u, u8* q, sx, ncols)
//   silu_mul_x8h / x16h / x8ht(const f16* g, const f16* u, u8* q, sx, ncols)
//   silu_mul_x8w / x8w4 (optional, v0252-silu, gfx1201)(const f16* g, const f16* u, u8* q, sx, ncols, nrows): the values
//            of silu_mul_x8h (bitwise) with one wave32 per row; grid ceil(nrows / 8) x 256 threads (x8w) or
//            ceil(nrows / 4) x 128 (x8w4); ncols must pass siluWShapeOk
//   gated_norm_x8 / x16 / x8t(o, const float* z, w, u8* q, sx, n_heads, eps)
//   gated_norm_x8h / x16h / x8ht(o, const f16* z, w, u8* q, sx, n_heads, eps)
//   rope_neox(float* x, const int* pos, int head_stride, int tok_stride,
//             int n_rot, float theta_scale)
//   get_rows_<T>(W, rb, const int* ids, float* out, int ncols)
//  attention (head_dim 256, paged KV, KvArgs):
//   attn_decode[_q8|_q8v](q, KvArgs, out, scores, n_head, n_kv, head_dim,
//            q_stride, max_ctx, const int* pos, float scale)
//   attn_split[_q8|_q8v](q, KvArgs, part_ml, part_acc, n_head, n_kv,
//            head_dim, q_stride, pos, scale, int nq, skip)
//   attn_combine(part_ml, part_acc, q, out, n_head, head_dim, q_stride, n_split)
//   attn_combine_q8(... same ..., int8* xq, float* xd)
//   attn_wsplit1[_q8|_q8v], attn_wsplit2[_q8|_q8v](q, KvArgs, part_ml, part_acc, n_head, n_kv,
//            q_stride, pos, scale, skip, AwGroups groups)   [<= 16 / <= 32 columns per group]
//   attn_dq4 (gfx1151 / gfx1201, q4 KV; attn_wsplit1 arguments, block 256, one query per group, n_head / n_kv <= 8)
//   attn_ws4r1[b][_q8], attn_ws4r2[b][_q8] (gfx1201): attn_wsplit1 / attn_wsplit2 arguments, block 128, same bits
//   attn_prep[_q8|_q8h|_q8v](qf, kk, vv, qw, kw, KvArgs, pos, n_head, n_kv,
//            hd, n_rot, theta_scale, eps)
//   attn_prefill_wmma[_q8|_q8v], attn_kx[_q8|_q8v](q, KvArgs, out, n_head,
//            n_kv, q_stride, pos, n_tok, scale, int h0)
//   attn_kg6 / attn_kg4 / attn_kg2[_q8|_q8v] (f16 / q8 / q8h / q8v KV; same arguments; grid
//            (ceil(n_tok / 16), heads / NP), block 64 * NP, NP | n_head / n_kv)
//   attn_kgv6 / 4 / 2, attn_kgk6 / 4 / 2 (gfx1201 only, kernels/attn_kgv.hip; v0252-c1port of feat026-attnkg97 /
//            -97k): the f16 attn_kg with the same arguments, grid and block; kgv = each head pair shares its V^T
//            fragments (WHIRL_ATTN_KGVAR=1), kgk = K and V^T shared (2 S^T + 2 softmax / P.V waves per head pair;
//            WHIRL_ATTN_KGVAR=3); designed bit-identical to attn_kg (every mode), picked by ops::attnKgVariant
//   kv_dq_rows(KvArgs, f16* k16, f16* v16, n_rows, row_el) (q8 / q8h: keys [0, n_rows) of one
//            sequence (tab0) dequantized into contiguous f16 rows; grid ceil(n_rows * row_el / 2048), block 256)
//   kv_dq_rows_r[_q4](KvArgs, f16* k16, f16* v16, r0, n_rows, row_el): keys [r0, r0 + n_rows) into
//            rows 0 .. n_rows - 1 (q8 / q8h, q4; gfx1201)
//   attn_prefill_wmma_s (attn_prefill_wmma arguments, int kb0, int kb1, float* st_ml; gfx1151):
//     the f16 attn_prefill_wmma over keys [kb0, kb1), softmax state carried as attn_kgs (KG-3)
//   attn_kgs6 / 4 / 2 (attn_kg arguments, int kb0, int kb1, float* st_ml): f16 attn_kg over keys
//            [kb0, kb1); m / l in st_ml[query][head][2] and the unnormalized output in out carry the
//            softmax state between ranges (bit-identical to one attn_kg over all keys; gfx1201)
//   kv_store[_q8|_q8v](k, v, KvArgs, pos, int row)
//  Gated DeltaNet:
//   gdn_conv_seq(xin, state, w, out, ch, n_tok); gdn_gates(b, a, dt_bias, A,
//            n, n_heads); gdn_conv_par(xin, state, w, out, ch, n_tok)
//   gdn_gates_ba(const ba, b, a, dt_bias, A, n, n_heads): gdn_gates reading
//            ba[t][2*n_heads] = [beta | alpha] (optional)
//   gdn_conv_state(xin, state, ch, n_tok, float* snap, int snap_after)
//   gdn_seq_128(qkv, g, beta, state, out, n_tok, n_k_heads, n_v_heads, dv,
//            qkv_stride, scale, float* snap, int snap_after)
//   gdn_chunk_prep(qkv, gl, beta, W, U, M, G, n_tok, n_k_heads, n_v_heads,
//            qkv_stride); gdn_chunk_scan(qkv, W, U, M, G, state, out, n_tok,
//            n_k_heads, n_v_heads, qkv_stride, scale)
//   gdn_wprep(qkv, gl, beta, f16* TM, G, n_tok, nkh, nvh, qkv_stride)
//   gdn_wscan8(qkv, const f16* TM, G, beta, state, out, n_tok, nkh, nvh,
//            qkv_stride, scale)
//   gdn_sx_prep(conv, gl, beta, f16* Tb, f16* Pb, float2* Gb, f16* Qh, f16* Kh, f16* Vh, H, Hk, n_tok,
//            nch32, conv_stride, scale); gdn_sx_scan(Qh, Kh, Vh, state_in, out, state_out, Tb, Pb, Gb, H, Hk,
//            n_tok, nch32, scale, on_w, on_z, on_out, u16* on_out16, on_eps, bool on_silu): gfx1151 f16-WMMA chunked prefill (strix-llama.cpp, MIT; GDN-8S, optional)
//   gdn_gated_norm(o, z, w, dv, eps)
//   gdn_ab_<T>(Wb, Wa, rb, xq, xd, beta, g, dt, A, ncols, nh)
//   gdn_abconv_<T>(... gdn_ab args ..., int n_ab, xin, w, out, ch,
//            n_qk_heads, eps, GdnSegs segs)
//   gdn_conv_l2(xin, w, out, ch, n_qk_heads, eps, GdnSegs segs)
//   gdn_step_norm(qkv, g, beta, z, wn, out, xq, xd, n_k_heads, scale, eps,
//            n_v_heads, qkv_stride, GdnSegs segs)
//   gdn_conv_l2n(xin, state, w, out, ch, n_tok, n_qk_heads, eps)
//   gdn_conv_l2n_h / gdn_conv_state_h: as above with const f16* xin
//  tokens / picks:
//   argmax(x, n, int* out, int* ids, int* pos, int advance)
//   argmax_rows(x, n, out); argmax_rows_to(x, n, out, RowIdx dst)
//   argmax_rank_rows_to(x, n, int* out, RowIdx dst, RowIdx src, int* stats, int stride)  (optional; v0252-f1 relaxacc
//            one-pass check) argmax_rows_to + per row with src.v[b] >= 0 the rank / max / logit of draft out[src.v[b]]:
//            stats[b] rank (INT_MAX: no draft), ((float*)stats)[stride + b] max, ((float*)stats)[2 * stride + b] l_d
//   argmax_rows_to_mb(x, n, int* out, RowIdx dst, AmWs* ws)  (optional, gfx1201 only; v0252-f1arg) grid (AM_TILES(n),
//            rows <= 32), AM_THREADS threads (kernels/argmax_key.h; any gridDim.x >= 1 gives the same bits, slower):
//            bitwise argmax_rows_to; ws = AM_WS_BYTES zeroed once, every launch leaves it zeroed, one per stream
//   argmax_rank_rows_to_mb(x, n, int* out, RowIdx dst, RowIdx src, int* stats, int stride, AmWs* ws)  (optional, gfx1201
//            only; v0252-f1arg) same grid / ws: bitwise argmax_rank_rows_to; no src word may be a dst word (another row's
//            last block writes out[dst] while this row reads out[src]: the kCtlRows / kCtlDrafts static_assert below)
//   argmax_prob(x, n, int* out_tok, float* out_prob)
//   draft_pick(x, n, int* tok, float* prob, int* ctl, int r, int n_min, float p_min, const int* map)
//   draft_pick_rows(x, n, int* ctl_all, RowIdx area, int r, int n_min, float p_min, const int* map)
//            map (null: identity) = token id of each draft-head row (vocabulary subset)
//   draft_sample_rows(x, n, int* ctl_all, RowIdx area, int r, const int* map, DSampArgs a, int* qbuf)
//            (optional) after draft_pick_rows: rows with a.on draw draft r from the filtered draft
//            distribution q and write q to qbuf + a.qoff (whirl/spec_sample.h layout)
//   spec_accept_rows(int* ctl_all, SpecAccArgs a, int* host, SpecNextTab* tab)   (optional; kernels/spec_accept.h,
//            feat026-acc ported by v0252-e1p1): after the verify's argmax, the accept decision of its greedy sequences
//            into control words 50 .. 56, the next cycle's rows into tab (may be null), the verify's control areas
//            into pinned host memory at host (may be null: WHIRL_SPEC_ACC=gpu-zc); one block of 64 threads
//   spec_accept_relax_rows(int* ctl_all, SpecAccArgs a, int* host, SpecNextTab* tab, SpecRelaxArgs r, const int* rank,
//            int* hist, int* rhost)   (optional, gfx1151 only; v0252-e1fast, kernels/spec_accept_relax.h): spec_accept_rows
//            plus the relaxacc rule for the sequences with r.on (rank = the argmax_rank_rows_to words, hist = the per-slot
//            history rings in pinned memory, rhost = a copy of the rank words for the host, may be null); 256 threads
//   set_tokens(ids, pos, dev_src, Tok16 toks, n, n_host, pos0)
//   set_rows(ids, pos, kvbase, dev_src, RowTab tab, n)
//   set_rows_dp(ids, pos, kvbase, dev_src, RowTab tab, n, RowIdx pdev)   (optional; v0252-e1p1b E1, kernels/e1_inputs.hip)
//            set_rows + pos[i] += dev_src[pdev.v[i]] for pdev.v[i] >= 0 (the device position base of the row)
//   rmsnorm_q8_rows_dv(x, w, out, xq, xd, int n, float eps, RowIdx src, const int* dev, RowIdx add)   (optional; v0252-e1p1b)
//            rmsnorm_q8_rows with input row src.v[b] + dev[add.v[b]] for add.v[b] >= 0
//   topk_rows(x, n, K, float inv_t, int* ids, float* vals, float* stats)
//   requant_q6k_q4k(src, u64 src_rb, dst, u64 dst_rb); requant_q6k_d2(src,
//            u64 src_rb, dst, int ncols); requant_q80_q4k(src, u64 src_rb, dst, u64 dst_rb)
//   copy_rows_map(src, u64 rb, dst, const int* map): dst row i = src row map[i] (optional)
//  DFlash2 drafter (optional; kernels/dflash.hip):
//   dflash_conv(x, dyn, base, y, int T, int C, int K, int group, int side, int dyn_stride)
//   dflash_topk(x, int n, int ld, int k, int* ids, float* vals)       (key order, ties -> smaller id)
//   dflash_lattice(cand, unary, gate, prev_cb, next_cb, u64 cb_rb, int q8, int R, int K, int anchor, lat)
//   dflash_walk(lat, cand, int P, int K, float p_min, int n_min, int* out)
//   dflash_attn(q, kb, vb, kc, vc, const int* cpos, int W, int B, int nh, int nkv, int hd, int qpos, int window,
//               float scale, out)                                    (grid (nh, B), block hd; W + B <= kDFlashAttnKeys)
//   dflash_attn_long(same arguments)                                  (W + B > kDFlashAttnKeys: chunked, online softmax)
//  mixture of experts:
//   moe_logits_f32(W, x, out, R, C, n, skip)
//   moe_topk(logits, ld, h, shw, ids, w, sg, R, K, E)
//   moe_router_fused_i16 / _i24(W, x, logits, R, C, n, skip, shw, ids, w, sg, K, E, unsigned* cnt)
//       (feat026-router; both code objects: v0251-a11port the 8060S default, v0252-c5port the R9700 default)
//       moe_logits_f32 + moe_topk in one
//       launch, bit-identical (grid ceil(R/8), block 256; n <= 16, R <= 256, K <= 32, ceil(C/128) = 16 / 24, E == C;
//       cnt: one zeroed u32, reset by the kernel)
//   moe_gus_f_mxfp4 / moe_gus2_f_mxfp4(W1, W2, rb, ff, nrb, const float* h, ids, float* act, C, K, SG, SU, s_rb, sff,
//            nsb, f16* xs, n_tok)  (v0252-c3port, gfx1201 only; grid nsb + nrb * n_tok * K, block 256: blocks [0, nsb)
//            the shared expert -> xs = f16(silu(g) * u) [n_tok][sff], the rest routed pairs -> act = silu(g) * u
//            [pair][ff]; bit-identical to moe_gu_f_mxfp4 + silu_mul and f32_to_f16 + gemvh x2 + silu_mul + f32_to_f16)
//   moe_route(ids, n_pairs, R, bn, perm, inv, Int4* tiles, n_tiles)
//   moe_gather_f16(x, perm, f16* xg, C, K); moe_act_f16(g, u, f16* a, n)
//   moe_combine(x, ysh, sg, yd, inv, w, C, K)
//   moe_gu_<T>(W1, W2, rb, ff, nrows, xq, xd, ids, y1, y2, C, K, skip)
//   moe_down_<T>(W, rb, E, xq, xd, ids, w, sg, ysh, x, F, K, skip)
//   gemm_moe_<T> / gemm_moe32_<T>(W, rb, rows_e, const f16* X, float* Y,
//            ncols, const Int4* tiles, const int* n_tiles)
//  grouped expert GEMM, Radeon 8060S prefill (optional, gfx1151 only):
//   moe_tiles(ids, n_pairs, R, bn, Int4* tiles, n_tiles): moe_route's tiles for token tile bn
//   gemm_moe32r_<T>: gemm_moe32_<T> arguments, 32-token tiles, 1-D grid
//            (n_tile_slots * ceil(rows_e / kMoeBm), row block fastest)
//   gemm_moegu_<T>(W1, W2, rb, ff, const f16* X, f16* A, ncols, tiles, n_tiles): gate
//            (W1) + up (W2) + SwiGLU, A = f16(silu(g) * u) == gemm_moe_<T> x2 +
//            moe_act_f16; 64-token tiles, 1-D grid (n_tile_slots * ceil(ff / 64))
//  MXFP4 routed experts (optional, gfx1201 only; T = mxfp4 also has the generic four above):
//   moe_gu_mxfp4w / moe_down_mxfp4w: same arguments as moe_gu_<T> / moe_down_<T>
//            (whole 32-value block per lane step)
//   gemm8_moe / gemm8_moe32 / gemm8_moeh / gemm8_moe32h(W1, W2, rb, const u8* ref1,
//            const u8* ref2, rows_e, const u8* X8, const float* sx, Y1, Y2, ncols,
//            const Int4* tiles, const int* n_tiles): MXFP4 x fp8 grouped GEMM, token
//            tile 64 / 32, h = f16 output; W2 != null -> gate and up in one launch
//            (grid.y = 2 * ceil(rows_e / kMoeBm))
//   gemm8r_moe / gemm8r_moe32 / gemm8r_moeh / gemm8r_moe32h (optional): same arguments,
//            same outputs; 1-D grid n_tile_slots * nbt, nbt = 2 * ceil(rows_e / kMoeBm)
//            with W2 else ceil(rows_e / kMoeBm), row block fastest
//   gemmr_moegu / gemmr_moegu32 (optional, MXFP4)(Wg, Wu, rb, F, const f16* X, f16* A, ncols,
//            const Int4* tiles, const int* n_tiles): grouped gate + up of the f16 (precise) MoE
//            prefill, A = f16(silu(g) * u) (moe_act_f16's values; A must not alias X); 1-D grid
//            n_tile_slots * ceil(F / 64), token tile 64 / 32
//   gemmr_moedn / gemmr_moedn32 (optional, MXFP4)(W, null, rb, E, const f16* A, float* Y, F,
//            tiles, n_tiles): grouped down, = gemm_moe / gemm_moe32 values; grid
//            n_tile_slots * ceil(E / 128)
//   moe_gather_fp8(x, perm, u8* x8, float* sx, C, K): per-pos fp8 rows + scales
//  feat026-moep, Radeon 8060S MoE prefill (optional, gfx1151 only, MXFP4; variants kMoepGu / kMoepDn; v0251-a7port:
//  the gfx1151 default is kMoepDefault below):
//   gemm_moepgu_<v>_mxfp4: gemm_moegu_<T> arguments; tiles from moe_tiles with bn = the variant's
//            BNMAX; 1-D grid n_tile_slots(bn) * ceil(ff / GR); A == gemm_moegu's bits
//   gemm_moepdn_<v>_mxfp4: gemm_moe32r_<T> arguments; tiles bn = BNMAX; 1-D grid
//            n_tile_slots(bn) * ceil(rows_e / BM); Y == gemm_moe32 / gemm_moe32r bits
//   gemm_moepdc_<v>_mxfp4(gemm_moepdn args..., perm, inv, w, sg, ysh, x, int* cnt, K): the same Y,
//            plus moe_combine(x, ysh, sg, Y, inv, w, rows_e, K) done in the epilogue by the block that
//            completes each (token, row block); cnt: n * ceil(rows_e / BM) ints, zero before, zero after
//   moe_combine4: moe_combine arguments, grid (ceil(C / 1024), n), C % 4 == 0; same bits
//   balance (item f16 intermediates) / fast candidates, never in precise (acceptance: task accuracy):
//   gemm_moepdh_<v>_mxfp4(W, rb, rows_e, X, f16* Y, ncols, tiles, n_tiles): Y stored as f16
//   gemm_moepdhc_<v>_mxfp4: gemm_moepdc arguments with f16* Y (fused combine reads f16)
//   moe_combine4h(x, ysh, sg, const f16* yd, inv, w, C, K): moe_combine4 over f16 yd (v0252-moedf16: also in the
//            gfx1201 object, kernels/moe_combine_h.hip, after gemm8r_moeh / gemm8r_moe32h with W2 = null writing f16 yd)
//   gemm_moepda_<v>_mxfp4(W, rb, rows_e, X, ncols, tiles, n_tiles, perm, w, x, K): x += w * y by f32
//            atomics (no yd; order varies run to run); the shared expert added before by moe_combine4, K = 0
//  v0252-8smoe2 (optional, gfx1151, opt-in; kernels/gfx1151/moe_prefill_fq.hip):
//   gemm_moepdhs_<v>_mxfp4: gemm_moepdh arguments and grid, the same f16 Y bits stored 16 bytes per lane via LDS
//   gemm_moepfqgu_<v> / gemm_moepfqdn_<v> / _moepfqdh_<v> / _moepfqdhs_<v> / _moepfqda_<v> (_mxfp4): the arguments,
//            grid and bits of gemm_moepgu / dn / dh / dhs / da of variant v, on the fused-dequant main loop (raw MXFP4
//            bytes carried across the WMMA loop, injected decode); require ncols % 256 == 0
//  moeskip (optional, fast only; v0252-f5 from feat027-moeskip-r1, NEW entry points: no existing kernel changes; host
//  reference whirl/moe_skip.h). A dropped (token, slot) pair has id -1 / weight 0; the kept slots are a prefix of the K
//  sorted slots; the kept weights are renormalized:
//   moe_topk_skip(moe_topk args..., float thr, int min_keep) (both code objects): moe_topk, then the rule in place
//            (bitwise == moe_topk followed by moe_skip_apply; thr 0 or nothing dropped: moe_topk's ids / weights)
//   moe_skip_apply(ids, w, n, K, float thr, int min_keep) (both): the rule on n tokens of a router's output in place
//            (after moe_router_fused_i16 / _i24 on gfx1151); grid ceil(n / 256), block 256
//   moe_route_skip(moe_route args...) (both): moe_route over the kept pairs; dropped pairs parked at [n_kept, n_pairs)
//            in perm (a valid pair: the gathers read it), inv -1; tiles cover kept positions only
//   moe_combine_skip(moe_combine args...) (both): moe_combine with inv -1 slots skipped
//   moe_gu_skip_mxfp4 / moe_down_skip_mxfp4(moe_gu_<T> / moe_down_<T> args...) (both; generic MXFP4 decode experts):
//            gate + up returns on id -1, down sums the kept prefix only
//   moe_gu_skip_mxfp4w / moe_down_skip_mxfp4w (gfx1201 only): the same for the whole-block MXFP4 decode experts
//   moe_tiles_skip(moe_tiles args...) / moe_combine4_skip(moe_combine4 args...) (gfx1151 only): kept pairs only /
//            inv -1 slots skipped

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

#include "whirl/hip.h"
#include "whirl/kernels_abi_layout.h"  // the one layout table of the kernel argument structs (arch025 N13)
#include "whirl/kv_format.h"

namespace whirl::kernels {

using hip::DevPtr;
using hip::Function;

// ---------------------------------------------------------------------------
// Constants (must match the #defines in kernels/*.hip)

inline constexpr int kWarp = 32;
inline constexpr int kKvPage = 256;          // KV_PAGE: tokens per KV page
inline constexpr int kHeadDim = 256;         // attention head dim of the WMMA kernels (AW_D / FA_D)
inline constexpr int kFdChunk = 64;          // FD_CH: positions per attn_split block
inline constexpr int kFdMaxSplits = 64;      // host cap on split count (Model::fd_splits: 256 with q4 KV)
inline constexpr int kGdnMaxSeg = 16;        // GDN_MAX_SEG
inline constexpr int kGdnMaxSnap = 15;       // GDN_MAX_SNAP
inline constexpr int kMaxSmallBatch = 16;    // multi-token GEMV / small-batch kernels: 2..16 tokens
// v0252-8sws: the split constants of the gfx1151 attn_ws4 / attn_ws4g q8 product entries besides 64 (AttnKernels::attn_ws4_sp /
// attn_ws4g_sp index), and their entry names: cg 0 = attn_ws4_q8_sp<S>, cg 1..3 = attn_ws4g<cg>_q8_sp<S>
inline constexpr std::uint32_t kWs4SplitCounts[2] = {8, 16};
inline std::string ws4SplitName(int cg, std::uint32_t s) {
    return (cg == 0 ? std::string("attn_ws4") : "attn_ws4g" + std::to_string(cg)) + "_q8_sp" + std::to_string(s);
}
inline constexpr int kMaxVerifyRows = 32;    // rows of one batched verify / MTP step (gemvx_v6_* past 16)
inline constexpr int kMaxDrafts = 10;        // MTP drafts per verify cycle
inline constexpr int kDFlashAttnKeys = 2304;  // DF_MAXK: keys (context ring + block) of dflash_attn; more: dflash_attn_long
inline constexpr int kDFlashMaxKeys = 65536;  // host limit on ring + block for dflash_attn_long (ring VRAM, int indexing)
inline constexpr int kGemm3Bm = 256, kGemm3Bn = 256, kGemm3Threads = 512;  // GEMM3_*
inline constexpr int kMoeBm = 128, kMoeBn = 64;                            // MOE_BM, gemm_moe_* token tile
// gemmr_moe* (gfx1201 precise MoE prefill) step k by BK with no tail: gate + up over E (BK 64), down over F
// (BK 32 / 64). The host uses them only when both are multiples of 64 (FIX-K97); else gemm_moe + moe_act_f16.
inline constexpr int kGemmrMoeBk = 64;
inline constexpr bool gemmrMoeShapeOk(std::uint32_t E, std::uint32_t F) {
    return E > 0 && F > 0 && E % kGemmrMoeBk == 0 && F % kGemmrMoeBk == 0;
}
// v0252-silu (gfx1201, optional): silu_mul_x8w / silu_mul_x8w4 - 16 values per lane per chunk, 2 chunks of 32 lanes
inline constexpr int kSiluWMaxF = 1024;
inline constexpr int siluWRowsPerBlock(bool w4) { return w4 ? 4 : 8; }
inline constexpr bool siluWShapeOk(std::uint32_t F) { return F > 0 && F % 16 == 0 && F <= static_cast<std::uint32_t>(kSiluWMaxF); }
inline constexpr int kMoeBn32 = 32;                                        // gemm_moe32_* token tile
// feat026-moep variants (kernels/gfx1151/moe_prefill_mt.hip MOEPGU_ENTRY / MOEPDN_ENTRY; keep in step).
struct MoepGuVariant {
    const char* name;
    int gr, bn, bk;  // gate (= up) rows per block, max tokens per tile, k step
};
struct MoepDnVariant {
    const char* name;
    int bm, wm, bn, bk;  // rows per block, waves along rows, max tokens per tile, k step
};
inline constexpr MoepGuVariant kMoepGu[] = {{"g64n64k64", 64, 64, 64},  {"g64n128k64", 64, 128, 64}, {"g64n128k32", 64, 128, 32},
                                            {"g32n128k64", 32, 128, 64}, {"g64n256k32", 64, 256, 32}, {"g128n128k32", 128, 128, 32}};
inline constexpr MoepDnVariant kMoepDn[] = {{"m128w4n32k64", 128, 4, 32, 64},  {"m128w4n64k64", 128, 4, 64, 64},
                                            {"m128w4n128k64", 128, 4, 128, 64}, {"m128w8n128k64", 128, 8, 128, 64},
                                            {"m64w4n128k64", 64, 4, 128, 64},   {"m128w4n256k32", 128, 4, 256, 32}};
inline constexpr int kMoepGuN = static_cast<int>(sizeof(kMoepGu) / sizeof(kMoepGu[0]));
inline constexpr int kMoepDnN = static_cast<int>(sizeof(kMoepDn) / sizeof(kMoepDn[0]));
inline constexpr int kMoepMinBm = 64;  // smallest BM of kMoepDn: sizes the fused-combine counter buffer
// v0251-a7port: the Radeon 8060S default (gfx1151 code object, MXFP4 routed experts; numerics::plan): the combination
// screened end to end on Ornith-1.5-35B-A3B MXFP4 (v0251-judge6, PLAN V1-11 2026-11-04 15:43: pp2048 +2.8..3.0 %,
// pp32768 +3.0..3.4 %, golden A == B in balance and precise). Variant index (kMoepGu / kMoepDn), combine (MoeFlags::
// moep_comb: 1 = moe_combine4, same bits as moe_combine). WHIRL_MOEP_GU / _DN / _COMB override it ("0" / "" = off).
struct MoepDefault {
    int gu, dn;
    unsigned comb;
};
inline constexpr MoepDefault kMoepDefault{0, 2, 1};  // g64n64k64, m128w4n128k64, moe_combine4
inline constexpr int kNTypes = 40;           // table size: > every ggml type id used (mxfp4 = 39)

// Layout of the small device control buffer (int32 slots) used by the
// draft-pick kernels.
inline constexpr int kCtlRows = 0;     // [0, 16): per-row argmax of a verify
inline constexpr int kCtlDrafts = 16;  // [16, 32): draft tokens
inline constexpr int kCtlProbs = 32;   // [32, 48): draft probabilities (f32)
inline constexpr int kCtlNd = 48;      // drafts kept this cycle
inline constexpr int kCtlStop = 49;    // draft chain stopped
inline constexpr int kCtlWords = 64;
// A verify row's argmax word (sequence block + kCtlRows + r, r < kMaxSmallBatch) is never a draft word (sequence block +
// kCtlDrafts + r, r < kMaxDrafts) of its own or another sequence's kCtlWords block (mtp_verify.cpp verifyBatchEnqueue /
// relaxRankSrc / verifyEnqueueEx): argmax_rank_rows_to_mb's last block of one row writes out[dst] while another row's
// blocks may still read their draft id out[src] (v0252-f1arg2, REVIEW-v0252-f1arg C3).
static_assert(kCtlRows + kMaxSmallBatch <= kCtlDrafts && kCtlDrafts + kMaxDrafts <= kCtlWords,
              "verify argmax words [kCtlRows, +kMaxSmallBatch) and draft words [kCtlDrafts, +kMaxDrafts) must not overlap");

// Weight types with kernels (ggml type ids).
enum class QType : int {
    f32 = 0, f16 = 1, q8_0 = 8, q3_k = 11, q4_k = 12, q5_k = 13, q6_k = 14,
    iq4_nl = 20, iq3_s = 21, iq4_xs = 23, mxfp4 = 39,
};
// Kernel-name suffix ("q4_k", "mxfp4", ...); nullptr for other ids.
const char* typeSuffix(QType t);
inline constexpr std::array<QType, 11> kAllTypes = {
    QType::f32, QType::f16, QType::q8_0, QType::q3_k, QType::q4_k, QType::q5_k,
    QType::q6_k, QType::iq4_nl, QType::iq3_s, QType::iq4_xs, QType::mxfp4};
// Block geometry (values per block, bytes per block) as the kernels read it
// (MXFP4: WHIRL's 256-value / 136-byte superblock).
struct BlockInfo {
    int values;
    int bytes;
};
BlockInfo blockInfo(QType t);
inline std::uint64_t rowBytes(QType t, int ncols) {
    const BlockInfo b = blockInfo(t);
    return static_cast<std::uint64_t>(ncols / b.values) * static_cast<std::uint64_t>(b.bytes);
}

// MXFP4 load-time repack of one GGUF row (ncols % 256 == 0; GGUF blocks of
// 32 values = 1 E8M0 byte + 16 code bytes) into the kernels' layout: per 256
// values e[8] then qs[8][16] (136 bytes, same row size). src and dst may be
// the same buffer. Returns the row's largest block exponent (the gemm8 / gemm8t
// `wref` byte). If `lossy` is non-null it is incremented for every non-zero
// block more than 8 exponent steps below that maximum (the fp8 GEMM's
// exponent fold flushes those).
// This is the one implementation: the model loader (uploadMx) calls the
// scratch form with a buffer allocated once per tensor; `scratch` must hold
// rowBytes(QType::mxfp4, ncols) bytes and must not overlap src or dst. The
// 4-argument form allocates that scratch per call (tests, tools).
std::uint8_t repackMxfp4Row(const std::uint8_t* src, std::uint8_t* dst, int ncols, std::uint64_t* lossy,
                            std::uint8_t* scratch);
std::uint8_t repackMxfp4Row(const std::uint8_t* src, std::uint8_t* dst, int ncols, std::uint64_t* lossy);

// v0252-qwen4-fastmx (PLAN V1-169): one Q8_0 row (ncols / 32 blocks {f16 d, int8 q[32]}) requantized to GGUF MXFP4 blocks
// (ncols / 32 blocks {u8 e, u8 qs[16]}, the file layout repackMxfp4Row takes), exactly as ggml does it: each value
// dequantized as dequantize_row_q8_0 (f32(d) * q), then quantize_row_mxfp4_ref (ggml-quants.c: e = floor(log2(amax)) - 2
// + 127, half scale 2^(e - 128), nearest kvalues_mxfp4 entry, lower index on a tie). ncols must be a multiple of 32;
// src and dst must not overlap. The fast mode's load-time requant of Q8_0 routed experts (WHIRL_FAST_EXPMX).
void quantizeQ80RowMxfp4(const std::uint8_t* src, std::uint8_t* dst, int ncols);

// ---------------------------------------------------------------------------
// Kernel argument structs (passed by value; layouts match kernels/*.hip)

// One attention layer's paged K / V pools: sequence position p lives in pool
// row ptab[tab + p / kKvPage] * kKvPage + p % kKvPage with tab = kvbase[row]
// when kvbase != 0 (batched rows), else tab0. ks / vs: q8 scales (f16 per 32
// values), 0 for f16 pools.
struct KvArgs {
    DevPtr k = 0;
    DevPtr v = 0;
    DevPtr ks = 0;
    DevPtr vs = 0;
    DevPtr ptab = 0;
    DevPtr kvbase = 0;
    std::int32_t tab0 = 0;
    std::int32_t win = 0;  // attn_wsplit*: MTP draft window (qwen35::draftWindowArg), 0 = off
};
static_assert(sizeof(KvArgs) == 56);

// Grouped one-launch GEMV over up to 3 matrices sharing the input: blocks
// [0, b1) -> matrix 0, [b1, b2) -> 1, the rest -> 2.
struct GvArgs {
    DevPtr w[3] = {0, 0, 0};
    DevPtr y[3] = {0, 0, 0};
    std::uint64_t rb[3] = {0, 0, 0};
    std::int32_t n[3] = {0, 0, 0};
    std::int32_t b1 = 0x7fffffff;
    std::int32_t b2 = 0x7fffffff;
    // the 4 bytes the kernel's struct has as tail padding, named and zeroed here: an unnamed tail held whatever
    // the stack held, and the launch log digests every argument byte (REVIEW-ARCH4 P3-2, arch6e). Not read by
    // the kernels; the layout (and the bytes the kernels read) is unchanged.
    std::int32_t pad_ = 0;
};
static_assert(sizeof(GvArgs) == 96);
// Single-matrix GvArgs (one launch, nrows rows).
inline GvArgs gvSingle(DevPtr w, DevPtr y, std::uint64_t row_bytes, int nrows) {
    GvArgs g;
    g.w[0] = w;
    g.y[0] = y;
    g.rb[0] = row_bytes;
    g.n[0] = nrows;
    return g;
}

struct Tok16 {
    std::int32_t t[16] = {};
};
// per-row tables of a batched verify / MTP step (up to kMaxVerifyRows rows)
struct RowTab {
    std::int32_t tok[kMaxVerifyRows] = {};   // >= 0 token id, < 0: -(index into dev_src) - 1
    std::int32_t pos[kMaxVerifyRows] = {};
    std::int32_t base[kMaxVerifyRows] = {};
};
struct RowIdx {
    std::int32_t v[kMaxVerifyRows] = {};
};
// attn_wsplit query groups: queries first[z] .. first[z] + count[z] - 1.
struct AwGroups {
    std::int32_t first[kMaxVerifyRows] = {};
    std::int32_t count[kMaxVerifyRows] = {};
};
// draft_sample_rows per-row parameters (speculative sampling of MTP drafts)
struct DSampArgs {
    std::int32_t on[kMaxVerifyRows] = {};
    std::int32_t top_k[kMaxVerifyRows] = {};
    std::int32_t qoff[kMaxVerifyRows] = {};
    float inv_t[kMaxVerifyRows] = {};
    float top_p[kMaxVerifyRows] = {};
    float min_p[kMaxVerifyRows] = {};
    std::uint32_t key_lo[kMaxVerifyRows] = {};  // whirl::spec::raceBase(seed, output index of draft r)
    std::uint32_t key_hi[kMaxVerifyRows] = {};
};
static_assert(sizeof(DSampArgs) == 1024);
}  // namespace whirl::kernels
// DSampArgs holds floats, so std::has_unique_object_representations is false for it (hip::launch's no-padding
// check); its 8 arrays of 4-byte elements fill sizeof exactly, so it has no padding
static_assert(sizeof(whirl::kernels::DSampArgs) == 8 * whirl::kernels::kMaxVerifyRows * 4);
template <>
struct whirl::hip::LaunchArgNoPadding<whirl::kernels::DSampArgs> : std::true_type {};
namespace whirl::kernels {
static_assert(sizeof(Tok16) == 64 && sizeof(RowTab) == 384 && sizeof(RowIdx) == 128 && sizeof(AwGroups) == 256);

// Recurrent-state segment of the fused DeltaNet decode kernels: rows
// [row0, row0 + nrows) belong to one sequence whose state is at `state`;
// snap[t] (if nonzero) receives the state after local row t. Replay mode
// (pend != 0): the first npend kept rows in pend are applied first; v0252-e1p1b
// (E1): npend < 0 = their count is the int at snap[0] (a sequence's NPEND control
// word). gfx1151: the shipping entries have no replay mode; its replay twins gdn_conv_l2_rep / gdn_abconv_rep_<T> /
// gdn_step_norm_rep (kernels/gfx1151/gdn_replay.hip, v0252-gdnrep) implement this layout.
struct GdnSeg {
    DevPtr state = 0;
    DevPtr snap[kGdnMaxSnap] = {};
    std::int32_t row0 = 0;
    std::int32_t nrows = 0;
    DevPtr pend = 0;
    std::int32_t npend = 0;
    std::int32_t pad_ = 0;
};
struct GdnSegs {
    GdnSeg s[kGdnMaxSeg] = {};
};
static_assert(sizeof(GdnSeg) == 152 && sizeof(GdnSegs) == 2432);

// moe_route tiles: (expert, first perm position, count, 0).
struct Int4 {
    std::int32_t x = 0, y = 0, z = 0, w = 0;
};

// Which 8-byte words of each argument struct hold device addresses (hip::LaunchArgPtrWords, the launch-log digest;
// REVIEW-ARCH4 P3-2, arch6f). Integer words are digested as values even when they happen to fall inside an
// allocation. The offsets are checked against the layouts here.
static_assert(offsetof(KvArgs, kvbase) == 40 && offsetof(KvArgs, tab0) == 48);
static_assert(offsetof(GvArgs, y) == 24 && offsetof(GvArgs, rb) == 48);
static_assert(offsetof(GdnSeg, snap) == 8 && offsetof(GdnSeg, row0) == 8 + 8 * kGdnMaxSnap &&
              offsetof(GdnSeg, pend) == 16 + 8 * kGdnMaxSnap && offsetof(GdnSeg, npend) == 24 + 8 * kGdnMaxSnap &&
              sizeof(GdnSeg) % 8 == 0);
}  // namespace whirl::kernels
// Layout of the kernel argument structs against the one table in whirl/kernels_abi_layout.h; the device structs
// (kernels/kernel_args.h) assert the same table, so a change on one side fails to compile (arch025 N13,
// tools/gates/kernel_abi_check.py).
namespace whirl::kernels {
namespace abi_check_ {
namespace L = whirl::kernels::abi;
static_assert(kKvPage == L::kKvPage && kGdnMaxSeg == L::kGdnMaxSeg && kGdnMaxSnap == L::kGdnMaxSnap &&
              kMaxVerifyRows == L::kMaxVerifyRows);
static_assert(sizeof(KvArgs) == L::kKvArgsSize && offsetof(KvArgs, k) == L::kKvArgsK && offsetof(KvArgs, v) == L::kKvArgsV &&
              offsetof(KvArgs, ks) == L::kKvArgsKs && offsetof(KvArgs, vs) == L::kKvArgsVs &&
              offsetof(KvArgs, ptab) == L::kKvArgsPtab && offsetof(KvArgs, kvbase) == L::kKvArgsKvbase &&
              offsetof(KvArgs, tab0) == L::kKvArgsTab0 && offsetof(KvArgs, win) == L::kKvArgsWin);
static_assert(sizeof(GvArgs) == L::kGvArgsSize && offsetof(GvArgs, w) == L::kGvArgsW && offsetof(GvArgs, y) == L::kGvArgsY &&
              offsetof(GvArgs, rb) == L::kGvArgsRb && offsetof(GvArgs, n) == L::kGvArgsN &&
              offsetof(GvArgs, b1) == L::kGvArgsB1 && offsetof(GvArgs, b2) == L::kGvArgsB2 &&
              offsetof(GvArgs, pad_) == L::kGvArgsTail);
static_assert(sizeof(Tok16) == L::kTok16Size && sizeof(RowIdx) == L::kRowIdxSize);
static_assert(sizeof(RowTab) == L::kRowTabSize && offsetof(RowTab, tok) == L::kRowTabTok &&
              offsetof(RowTab, pos) == L::kRowTabPos && offsetof(RowTab, base) == L::kRowTabBase);
static_assert(sizeof(AwGroups) == L::kAwGroupsSize && offsetof(AwGroups, first) == L::kAwGroupsFirst &&
              offsetof(AwGroups, count) == L::kAwGroupsCount);
static_assert(sizeof(DSampArgs) == L::kDSampArgsSize && offsetof(DSampArgs, on) == L::kDSampOn &&
              offsetof(DSampArgs, top_k) == L::kDSampTopK && offsetof(DSampArgs, qoff) == L::kDSampQoff &&
              offsetof(DSampArgs, inv_t) == L::kDSampInvT && offsetof(DSampArgs, top_p) == L::kDSampTopP &&
              offsetof(DSampArgs, min_p) == L::kDSampMinP && offsetof(DSampArgs, key_lo) == L::kDSampKeyLo &&
              offsetof(DSampArgs, key_hi) == L::kDSampKeyHi);
static_assert(sizeof(GdnSeg) == L::kGdnSegSize && offsetof(GdnSeg, state) == L::kGdnSegState &&
              offsetof(GdnSeg, snap) == L::kGdnSegSnap && offsetof(GdnSeg, row0) == L::kGdnSegRow0 &&
              offsetof(GdnSeg, nrows) == L::kGdnSegNrows && offsetof(GdnSeg, pend) == L::kGdnSegPend &&
              offsetof(GdnSeg, npend) == L::kGdnSegNpend && offsetof(GdnSeg, pad_) == L::kGdnSegPad);
static_assert(sizeof(GdnSegs) == L::kGdnSegsSize);
}  // namespace abi_check_
}  // namespace whirl::kernels
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::KvArgs> {  // k v ks vs ptab kvbase; then tab0 / win
    static bool ptr(std::uint32_t w) { return w < 6; }
};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::GvArgs> {  // w[3] y[3]; then rb[3] (row bytes) and ints
    static bool ptr(std::uint32_t w) { return w < 6; }
};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::GdnSegs> {  // per segment: state snap[]; row0 / nrows; pend; npend
    static bool ptr(std::uint32_t w) {
        constexpr std::uint32_t kWords = sizeof(whirl::kernels::GdnSeg) / 8;
        constexpr std::uint32_t kInts = offsetof(whirl::kernels::GdnSeg, row0) / 8;
        constexpr std::uint32_t kPend = offsetof(whirl::kernels::GdnSeg, pend) / 8;
        const std::uint32_t i = w % kWords;
        return i < kInts || i == kPend;
    }
};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::GdnSeg> : whirl::hip::LaunchArgPtrWords<whirl::kernels::GdnSegs> {};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::Tok16> : whirl::hip::LaunchArgNoPtrWords {};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::RowTab> : whirl::hip::LaunchArgNoPtrWords {};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::RowIdx> : whirl::hip::LaunchArgNoPtrWords {};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::AwGroups> : whirl::hip::LaunchArgNoPtrWords {};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::DSampArgs> : whirl::hip::LaunchArgNoPtrWords {};
template <>
struct whirl::hip::LaunchArgPtrWords<whirl::kernels::Int4> : whirl::hip::LaunchArgNoPtrWords {};
namespace whirl::kernels {

// ---------------------------------------------------------------------------
// Configuration tables (must match the kernel instantiations)

struct GemmCfg {
    int bm, bn, nth;
};
// gemm_c<i>_<T> / gemm_ch<i>_f16: (BM, BN, threads); BK / WAVES_M in comments.
inline constexpr std::array<GemmCfg, 24> kGemmCfgs = {{
    {128, 256, 512},  // bk 64, waves_m 4
    {128, 256, 256},  // bk 64, waves_m 8
    {256, 128, 256},  // bk 64, waves_m 1
    {64, 128, 256},   // bk 32, waves_m 1
    {64, 128, 256},   // bk 32, waves_m 2
    {64, 128, 256},   // bk 32, waves_m 4
    {64, 128, 256},   // bk 64, waves_m 1
    {64, 128, 256},   // bk 64, waves_m 2
    {64, 128, 256},   // bk 64, waves_m 4
    {128, 256, 512},  // bk 32, waves_m 1
    {128, 256, 512},  // bk 32, waves_m 8
    {256, 128, 512},  // bk 32, waves_m 16
    {256, 128, 512},  // bk 64, waves_m 16
    {128, 128, 512},  // bk 32, waves_m 2
    {128, 128, 512},  // bk 32, waves_m 4
    {128, 128, 512},  // bk 32, waves_m 8
    {128, 128, 512},  // bk 64, waves_m 2
    {128, 128, 512},  // bk 64, waves_m 4
    {128, 128, 512},  // bk 64, waves_m 8
    {64, 256, 512},   // bk 64, waves_m 1
    {64, 256, 512},   // bk 64, waves_m 2
    {64, 256, 512},   // bk 64, waves_m 4
    {256, 256, 512},  // bk 32, waves_m 1
    {128, 512, 512},  // bk 32, waves_m 8
}};
// gemms_c<i>_<T> / gemmsh_c<i>_<T> (small batch; c5..c7 = gemmsd variants).
// q8_0 has no c3 and no c7 instantiation; q6_k has no c7. This is the gfx1201
// geometry; a code object may export its own (KernelTable::gemms_geom).
inline constexpr std::array<GemmCfg, 8> kGemmsCfgs = {{
    {64, 32, 128}, {128, 32, 256}, {128, 48, 256}, {128, 64, 256},
    {128, 16, 256}, {64, 64, 256}, {64, 96, 256}, {64, 128, 256},
}};
// gemm8_c<i> / gemm8h_c<i> (MXFP4 x fp8).
inline constexpr std::array<GemmCfg, 5> kGemm8Cfgs = {{
    {128, 256, 256}, {128, 128, 256}, {256, 128, 256}, {128, 64, 256}, {64, 128, 256},
}};
// gemm8t_c<i> / gemm8th_c<i> (fragment-tiled fp8; same bits as gemm8).
inline constexpr std::array<GemmCfg, 5> kGemm8tCfgs = {{
    {128, 256, 256}, {128, 128, 256}, {128, 64, 256}, {128, 32, 256}, {128, 48, 256},
}};
// gemmfq_<v>_mxfp4 (gfx1151 only, kernels/gfx1151/gemm_fq.hip; feat026-fdq, v0251-a3port): MXFP4 fused-dequant prefill
// GEMM, bitwise == dequant_f16_mxfp4 + gemm_c<i>_f16; TOK_X grid (x = token blocks). Slot s (1-based in
// ops::GemmFlags::fdq / WHIRL_FDQ8S, 0 = the old path) = kGemmFqNames[s - 1]: 1 c2 (256 x 128), 2 t2 (128 x 256).
inline constexpr std::array<GemmCfg, 2> kGemmFqCfgs = {{
    {256, 128, 256}, {128, 256, 256},
}};
inline constexpr std::array<const char*, 2> kGemmFqNames = {"c2", "t2"};
// v0252-8sbadopt (PLAN V1-53): the grouped-raster twin of each slot, gemmfq_<kGemmFqNames[i]>g<kGemmFqGrpG>_mxfp4
// (kernels/gfx1151/gemm_fq.hip, block order kernels/gfx1151/fq_raster.h: 8 neighbouring row tiles share an activation
// panel): same tile, ABI, grid and bits as the slot. The host picks it per slot and model class (ops::GemmFlags::fq_grp
// from device::Profile::fq_grp_dense / fq_grp_moe), so the shipped code object and its layout stay as built (rebuilding the
// product symbol with G = 8 moved ~650 functions and cost Swift ~3 %, job 62).
inline constexpr int kGemmFqGrpG = 8;
// the names MatmulKernels::load asks for (a pure function of WHIRL_FQ_RASTER; tests/unit/contract_tests.cpp
// testGemmFqNames). Unset: slot[i] = the product kernel gemmfq_<name>_mxfp4, grp[i] = its g8 twin. Set (the development
// A/B, any value: "t2g8", "c2g8,t2g8", "off"): slot[i] = the listed prototype gemmfq_<name>g<G>_mxfp4 of that slot (the
// loader keeps the product kernel when the object lacks it) or the product kernel, grp[i] = "" (no twin: an env A/B never
// mixes with the default)
struct GemmFqNames {
    std::array<std::string, kGemmFqCfgs.size()> slot, grp;
};
GemmFqNames gemmFqNames(const std::optional<std::string>& fq_raster);
// gemvw_nt<N>v<V>_<T>: rows per block per variant (v0 = not a gemvw kernel).
inline constexpr int kNGemvw = 9;
inline constexpr std::array<int, kNGemvw> kGemvwRows = {0, 16, 32, 16, 32, 16, 16, 32, 32};
// gemvk_nt<N>v<V>_mxfp4 / ggemvk_*: gfx1151 K-balanced MXFP4 multi-token GEMV (feat026-ggemv, opt-in WHIRL_GEMV_K;
// kernels/gfx1151/gemv_gk.hip). KW waves split K, 8 / KW 16-row tiles per block; bitwise == gemvq 1-token.
// v10 (v0252-gemvlds) = v7 (KW 8, PF 2) with the int8 activation panel staged in LDS once per block (opt-in only).
inline constexpr int kNGemvk = 11;
inline constexpr std::array<int, kNGemvk> kGemvkKW = {0, 8, 4, 4, 2, 2, 8, 8, 4, 2, 8};
inline constexpr std::array<int, kNGemvk> kGemvkPF = {0, 1, 0, 1, 0, 1, 0, 2, 2, 2, 2};
inline constexpr int gemvkRows(int v) { return v > 0 && v < kNGemvk ? 16 * (8 / kGemvkKW[static_cast<std::size_t>(v)]) : 0; }
inline constexpr int kGemvkMaxNt = 8;  // entries exist for 2..8 tokens

// ---------------------------------------------------------------------------
// Kernel table

// (the KV format is whirl::KvFormat, whirl/kv_format.h: one enum from the request to this table, arch025-N3)

// What a loaded code object can do. The host picks its paths from these flags
// (and from null KernelTable entries), never from the GPU architecture name.
// gfx1201 has every flag but xd_sum / attn_group1; gfx1151 has no fp8 GEMM,
// no vision kernels and sets both markers; only gfx1151 has the q4 KV kernels.
struct Caps {
    bool fp8_gemm = false;     // MXFP4 x fp8 prefill GEMM (gemm8_c0)
    bool kv_q8v = false;       // q8v KV kernels (attn_decode_q8v)
    bool kv_q8h = false;       // q8h attention prep (attn_prep_q8h, Hadamard-rotated q / k)
    bool kv_q4 = false;        // q4 KV kernels (attn_prep_q4: 4-bit K / V, Hadamard-rotated q / k)
    bool gemvw = false;        // int8-WMMA mid-batch GEMV (gemvw_nt2v1_q4_k)
    bool gdn_replay = false;   // fused DeltaNet kernels with replay segments (GdnSeg::pend; ship with
                               // the gfx1201 set, whose int8-WMMA GEMV is the marker)
    bool mrope = false;        // multi-section RoPE attention prep (image prompts: attn_prep_m)
    bool xd_sum = false;       // marker whirl_cap_xd_sum: int8 scale words carry the block sum
    bool attn_group1 = false;  // marker whirl_cap_attn_group1: attn_wsplit1 groups of one query
    bool gdn_replay_twins = false;  // marker whirl_cap_gdn_replay_twins (v0252-gdnrep, gfx1151 set): replay-mode twins
                                    // gdn_conv_l2_rep / gdn_abconv_rep_<T> / gdn_step_norm_rep (opt-in: gdnReplayUsable)
    bool gdn_select = false;   // marker whirl_cap_gdn_select (v0252-e1s8, gfx1151 set): the fused DeltaNet kernels read
                               // GdnSeg::pend != 0 as the select mode of kernels/gdn_select.h (E1 in snapshot mode)
    bool draft_window = false; // attn_wsplit* honour KvArgs::win (MTP draft window); off when the
                               // module has the marker whirl_cap_no_draft_window (no shipped module
                               // has it since gfx1151 implements the window)
    static Caps probe(const hip::Module& m);
    // Whether `kv` can be loaded (f16 / q8 always can).
    bool supports(KvFormat kv) const {
        return kv == KvFormat::q8v ? kv_q8v : kv == KvFormat::q8h ? kv_q8h : kv == KvFormat::q4 ? kv_q4 : true;
    }
};

// Every production kernel, resolved by name from a loaded module, in one table per op (ARCH-1 K-5): the
// matmul family (GEMV / GEMM and their activation converters), attention (the only table the KV format picks
// variants for), MoE experts, the DeltaNet layer, and the rest (norms, activations, sampling, drafting). Each
// op's kernel choice (src/ops) reads its own table; KernelTable is all of them (KernelTable::load). Entries
// indexed by weight type use the ggml type id (index < kNTypes); a null Function means the kernel does not
// exist for that type (or device).
template <class T>
using PerType = std::array<T, kNTypes>;
using Nt = std::array<PerType<Function>, kMaxSmallBatch - 1>;  // [nt - 2][type]

// v0252-w4a4k2 round 2: the W4A4 fake-quant arm's weight-grid entries (kernels/gfx1151/gemm_w4a4s.hip), index = grid
inline constexpr const char* kW4sDqNames[5] = {"w4s_dequant_f16_mxfp4", "w4s_dequant_f16_mxfp4_w1", "w4s_dequant_f16_mxfp4_w1e",
                                               "w4s_dequant_f16_mxfp4_w1d", "w4s_dequant_f16_mxfp4_wb"};
// round 3: the gain twins (extra arg const float* gain: one per row) and the gain-terms kernel w4s_gain_terms(W, rb, ncols,
// nrows, grid, double* num, double* den)
inline constexpr const char* kW4sDqgNames[5] = {"w4s_dequant_f16_mxfp4_gn", "w4s_dequant_f16_mxfp4_w1_gn", "w4s_dequant_f16_mxfp4_w1e_gn",
                                                "w4s_dequant_f16_mxfp4_w1d_gn", "w4s_dequant_f16_mxfp4_wb_gn"};
struct MatmulKernels {
    using F = Function;
    bool gv_grp = false;  // gemvq_<T> / ggemv* take GvArgs (gemv_grouped_abi present)
    PerType<F> gemv1{}, gemvq{}, gemm{}, dequant_f16{};
    PerType<F> gemv4{}, gemv8{};  // gemv_<T>_4 / _8 (f32 / f16 only): n = 2..16 bitwise == gemv1 per token
    // gemvh_<T> / gemvh2_<T>: precise decode / verify matmul, f16 x, n <= 16 / 32, bitwise == gemm_c* (gfx1201)
    PerType<F> gemvh{}, gemvh2{};
    // v0252-qwen4-r97dec (optional, gfx1201 code object only, q8_0): gemvhw_<T> / gemvhw2_<T>, the same ABI and bits as
    // gemvh_<T> / gemvh2_<T>, block kGemvhwThreads, grid one block per 16 rows (ops::chooseGemmF16, GemmFlags::gemvhw_max_tiles)
    PerType<F> gemvhw{}, gemvhw2{};
    // v0252-qwen4-gemvq (optional, both code objects): gemvqw<v>_q8_0 (v 1..8, kernels/shared/gemv_qw.h), the one-token
    // gemvq_q8_0 ABI (GvArgs) with kGemvqwRows[v] rows and kGemvqwThreads[v] threads per block; [0] unused
    std::array<F, 9> gemvqw{};
    // v0252-c3port (feat026-moedec L1; optional, gfx1201 code object only): gemvhf_<T> / gemvhf2_<T> = gemvh_<T> /
    // gemvh2_<T> on f32 x, each element rounded to f16 in the B load exactly as f32_to_f16 does (no conversion launch);
    // no f16 entry (f16 weights keep f32_to_f16 + gemvh). Chosen by ops::gemvhF32 (WHIRL_GEMVH_F32)
    PerType<F> gemvhf{}, gemvhf2{};
    // v0252-8sdec (optional, gfx1151 code object only): gemvhg_<T>, the grouped gemvh_<T> (GvArgs, n <= 16), chosen by
    // ops::chooseGemvhGroup (WHIRL_GEMVH_GRP)
    PerType<F> gemvhg{};
    Nt gemvq_nt{}, gemvq_nt_g{};
    std::array<Nt, 2> gemvq_mr{}, gemvq_mr_g{};      // [R/2 - 1][nt - 2][type], R = 2, 4
    std::array<Nt, kNGemvw> gemvw{}, gemvw_g{};      // [v][nt - 2][type], v = 1..8
    // gfx1151 gemvk (MXFP4 only): [v][nt - 2], v = 1..9; all null unless the code object has them
    std::array<std::array<F, kMaxSmallBatch - 1>, kNGemvk> gemvk{}, gemvk_g{};
    std::array<PerType<F>, kGemmCfgs.size()> gemmc{};
    std::array<PerType<F>, kGemmsCfgs.size()> gemms{}, gemmsh{};
    // Block geometry of the gemms slots: kGemmsCfgs, or the code object's own table
    // (marker whirl_cap_gemms_geom, int32 whirl_gemms_geom[slot][3] = BM, BN, threads).
    std::array<GemmCfg, kGemmsCfgs.size()> gemms_geom = kGemmsCfgs;
    PerType<F> gemmhq{}, gemmhqh{};
    PerType<F> gemvx{};  // gemvx_v6_<T>: 17..32-token GEMV (runtime token count)
    F gemvw_head_s{};    // gemvw_nt16v2s_q6_k: 16-token output head over a row range, separate y stride
    F gemvw_head_2p{};   // gemvw_nt16x2s_q6_k: wide-verify output head, both 16-token passes in one launch (optional)
    std::array<F, kMaxSmallBatch> gemv_d2{};       // [nt - 1]
    std::array<F, kGemm8Cfgs.size()> gemm8{}, gemm8h{};
    std::array<F, kGemm8tCfgs.size()> gemm8t{}, gemm8th{};
    std::array<F, kGemmCfgs.size()> gemmch{};
    std::array<F, kGemmFqCfgs.size()> gemmfq{};  // gemmfq_<kGemmFqNames[i]>_mxfp4 (gfx1151 code object; null elsewhere)
    std::array<F, kGemmFqCfgs.size()> gemmfq_grp{};  // v0252-8sbadopt: the slot's g8 twin (gemmFqNames; null: none / WHIRL_FQ_RASTER set)
    std::array<F, kGemmFqCfgs.size()> gemmfq8{};  // v0252-qwen4-gdnpf: gemmfq8_<kGemmFqNames[i]>_q8_0, the Q8_0 twin (gfx1151 code object; null elsewhere)
    std::array<F, kGemmFqCfgs.size()> gemmfq8_grp{};  // v0252-qwen4-gdnproj: gemmfq8_<kGemmFqNames[i]>g<kGemmFqGrpG>_q8_0, the grouped-raster twin (same bits; gfx1151 only)
    F gemmfq8_x{};  // v0252-qwen4-8sfq8: gemmfq8_c2g8x_q8_0, the c2g8 tile with the 8sfq8 schedule (same bits; gfx1151 only)
    F gemmh_f16{}, gemmhh_f16{};
    F gemmh16_f16{}, gemmhh16_f16{};  // v0252-qwen4-r97gemmo: the 16-wave twins (512 threads, same grid and bits; gfx1201 only)
    // v0252-w4a4k2 (PLAN V1-144 K2; gfx1151 code object only, kernels/gfx1151/gemm_w4a4s.hip): the W4A4 fake-quant research
    // arm (numerics flag w4a4_sim, fast only): w4s_dequant_f16_mxfp4 (dequant_f16 ABI, re-quantized int4 grid per 32) and
    // w4s_quant_x16(X, Xq, u64 nblk, i32 mse) (per-32 int4 round trip of f16 activations); null elsewhere
    // round 2: w4s_dq[g] = the weight grid g (kW4sDqNames; 0 = w, 1 = w1, 2 = w1e, 3 = w1d, 4 = wb)
    std::array<F, 5> w4s_dq{};
    std::array<F, 5> w4s_dqg{};  // round 3: kW4sDqgNames (gain per row)
    F w4s_gterms{};               // round 3: w4s_gain_terms
    F w4s_qx{};
    // v0252-w4a4p (PLAN V1-144 round 1; gfx1151 code object only, kernels/gfx1151/gemm_w4a4q.hip): the PRODUCT W4A4 iu4 GEMM
    // (numerics flag w4a4_sim bit w4a4_iu4, WHIRL_W4A4=1, fast only): w4q_wconv_mxfp4(W, rb, Wq, Ws, ncols, nrows, gain) (once per
    // matrix), w4q_quant_x(X, Xq, Xs, u64 nblk), w4q_gemm(Wq, Ws, Xq, Xs, Y, ncols, nrows, n_tok, acc, h16); null elsewhere
    F w4q_wc{}, w4q_qx{}, w4q_gemm{};
    // round 2 (WHIRL_W4A4=2 / 3, the LUT form, no weight copy): w4q_quant_xm(X, Xq, Xs, u64 nblk) (MXFP4 nibble order),
    // w4q_gemm_m(W, u64 rb, gain, Xq, Xs, Y, ncols, nrows, n_tok, acc, h16) (reads the MXFP4 matrix); null outside gfx1151
    F w4q_qxm{}, w4q_gemm_m{};
    // round 2b (WHIRL_W4A4=4): w4q_gemm_m2 = w4q_gemm_m's arguments, 512 threads x 256 tokens; grid (ceil(n / 256), nrows / 128)
    F w4q_gemm_m2{};
    // round 3 (v0252-w4a4r3, WHIRL_W4A4=5): w4q_gemm_m8 = w4q_gemm_m's arguments, tile and grid (ceil(n / 128), nrows / 128) x 256,
    // per-32-block loop rolled (192 VGPRs); null outside gfx1151
    F w4q_gemm_m8{};
    // v0252-w4a4lut (WHIRL_W4A4=6): w4q_gemm_mp = w4q_gemm_m's arguments, tile and grid, the level remap of the A panel in the
    // compute phase instead of the barrier-serialized store phase (same bits); null outside gfx1151. The kt-bench probes
    // w4q_kt_probe_m_pipe / _m_nolut of the same object are NOT loaded here (whirl-kernel-test looks them up by name)
    F w4q_gemm_mp{};
    // activation converters of the GEMV / GEMM inputs
    F f32_to_f16{}, quantize_q8{}, qact_fp8{}, qact_fp8t{};

    // Accessors with range checks (nt = token count 2..16).
    F gemvqNt(QType t, int nt, bool grouped = false) const;
    F gemvqMr(QType t, int nt, int r, bool grouped = false) const;  // r = 2 or 4
    F gemvW(QType t, int nt, int v, bool grouped = false) const;    // v = 1..8
    F gemvK(int nt, int v, bool grouped = false) const;             // MXFP4 gemvk, v = 1..9
};

struct AttnKernels {
    using F = Function;
    F rope_neox{};
    F attn_decode{}, kv_store{}, attn_split{}, attn_combine{}, attn_prep{}, attn_combine_q8{};
    F attn_wsplit1{}, attn_wsplit2{}, attn_prefill_wmma{}, attn_kx{};
    F attn_dq4{};  // q4 KV decode / verify (gfx1151 / gfx1201; null if not built): attn_wsplit1 arguments, 256 threads
    // v0252-8sq4 (F8 order): gfx1151 attn_dq4 with the gfx1201 block order (verify row fastest: the rows of one (head, split)
    // share K / V tiles in L2); same arguments, grid and partials as attn_dq4. Null on gfx1201 (its attn_dq4 has that order)
    F attn_dq4o{};
    F attn_ws4{};  // gfx1151 4-wave pipelined attn_wsplit1 (same arguments / bits, one query per group): decode rows (WHIRL_ATTN_WS4=0: old path)
    F attn_ws4g[3]{};  // gfx1151 multi-row verify, CG 1..3 tiles (attn_ws4g{1,2,3}[_q8]; 256 threads, grid.x = n_kv x column groups)
    // v0252-8sws (PLAN V1-88 on gfx1151): attn_ws4_q8 / attn_ws4g<cg>_q8 with the split constant kWs4SplitCounts[i] in place of
    // 64 (names ws4SplitName; same arguments / threads / partial layout, grid.y = that count); q8 / q8h KV only, null otherwise
    // and on gfx1201. Balance / fast only through ops::ws4SplitCount (another key partition = another combine order)
    F attn_ws4_sp[2]{};
    F attn_ws4g_sp[2][3]{};
    // v0252-ws4r97b (PLAN V1-87): gfx1201 4-wave pipelined attn_wsplit1 / attn_wsplit2 (same arguments / groups / grid /
    // 128 threads / bits; kt ws4r): [0] plain attn_ws4r{1,2}, [1] b attn_ws4r{1,2}b, with the _q8 suffix for q8 / q8h KV;
    // null for q8v / q4 KV and on gfx1151 (ops::attnWs4rFor, device::Profile::attn_ws4r_q8 / _f16, WHIRL_ATTN_WS4R)
    F attn_ws4r1[2]{}, attn_ws4r2[2]{};
    F attn_kg6{}, attn_kg4{}, attn_kg2{};  // f16 / q8 / q8h / q8v KV (null if not built)
    // v0252-c1port (C1): the f16 attn_kg variants (gfx1201; null elsewhere): head-pair shared V^T (kgv, var 1) and
    // shared K + V^T (kgk, var 3); loaded for every KV format (f16 entries: the plain f16 path and Q8P)
    F attn_kgv6{}, attn_kgv4{}, attn_kgv2{};
    F attn_kgk6{}, attn_kgk4{}, attn_kgk2{};
    // q8 / q8h KV prefill (Q8P): kv_dq_rows + the f16 attn_kg variants (null otherwise)
    F kv_dq_rows{}, attn_kgf6{}, attn_kgf4{}, attn_kgf2{};
    // FC-1c: key-range variants (prefills past the f16 scratch, q4 prefill): kv_dq_rows_r (q8 / q8h)
    // or kv_dq_rows_r_q4 (q4) + attn_kgs* (f16 attn_kg over a key range, softmax state carried)
    F kv_dq_rows_r{}, attn_kgs6{}, attn_kgs4{}, attn_kgs2{};
    // KG-3 (gfx1151): q8 / q8h / q4 prefill on dequantized rows: the f16 attn_prefill_wmma and its
    // key-range variant attn_prefill_wmma_s (softmax state carried; null when not in the code object)
    F attn_pwf{}, attn_pws{};
    // v0252-8sfp (PLAN V1-144): their int4 Q.K^T forms attn_prefill_wmma_i4 / _s_i4 (gfx1151 v_wmma_i32_16x16x16_iu4,
    // same arguments / grid / block; not bitwise: numerics flag attn_i4qk, fast only; null unless both are in the object)
    F attn_pwf_i4{}, attn_pws_i4{};
    // v0252-8sattn3 (PLAN V1-148): their second form attn_prefill_wmma_i4p / _s_i4p (int4 Q codes in LDS + K / V register
    // prefetch; bit-identical to the pair above; numerics flag attn_i4pf, fast opt-in; null unless both are in the object)
    F attn_pwf_i4p{}, attn_pws_i4p{};
    // v0252-attnlat (PLAN V1-148): attn_pfx_f16r, attn_prefill_wmma with all 13 K / V loads of a key step in one clause (same
    // arguments / grid / block / bits; 32-bit byte offsets: K / V buffers below 4 GiB, ops::attnPfxPick); gfx1151 object only;
    // numerics flag attn_pfx (opt-in, every mode)
    F attn_pfx{};
    // v0252-strixc2 (PLAN V1-09): the balance-mode prefill attention from strix-llama.cpp fattn-rdna35 (gfx1151 only, null
    // elsewhere): NCOLS2 = 2 / 4 / 8 query heads of one KV head per column group, f16 K / V (the cache or the KG-3 copy),
    // the attn_prefill_wmma arguments; not bitwise (ops::attnSxFor, numerics flag attn_sx: balance only)
    F attn_sx2{}, attn_sx4{}, attn_sx8{};
    // v0252-attnsx (PLAN V1-148): attn_sxn<NP> = attn_sx<NP> without the key < kv_end select at the K / V load (same
    // arguments, grid, block and bits; gfx1151 object only; ops::attnSxFor with the numerics flag attn_sxn, the 8060S default)
    F attn_sxn2{}, attn_sxn4{}, attn_sxn8{};
    // vision: attn_prep with multi-section RoPE positions (image prompts; KV-format
    // variant like attn_prep) and set_rpos(rpos, Rpos16 tab, n). Optional.
    F attn_prep_m{}, set_rpos{};
};

struct MoeKernels {
    using F = Function;
    // moe_gu_f_<T> / moe_down_f_<T>: precise MoE decode experts (f32 activations), both code objects
    PerType<F> moe_gu_f{}, moe_down_f{};
    PerType<F> moe_gu{}, moe_down{}, gemm_moe{}, gemm_moe32{}, gemm_moe32r{}, gemm_moegu{};
    F moe_logits_f32{}, moe_topk{}, moe_route{}, moe_gather_f16{}, moe_act_f16{}, moe_combine{}, moe_tiles{};
    F moe_router_fused_i16{}, moe_router_fused_i24{};  // optional: fused router (feat026-router; gfx1151 v0251-a11port, gfx1201 v0252-c5port)
    // v0252-c3port (feat026-moedec L1 + L3; optional, gfx1201 code object only): moe_gus_f_mxfp4 (n <= 16) /
    // moe_gus2_f_mxfp4 (n <= 32), the precise MXFP4 decode routed + shared expert gate/up + SwiGLU in one launch
    // (kernels/moe_fused.hip; host plan ops::chooseMoeFuse, WHIRL_MOE_FUSE)
    F moe_gus_f{}, moe_gus2_f{};
    // MXFP4 routed experts (optional): whole-block decode experts, MXFP4 x fp8
    // grouped expert GEMM (token tile 64 / 32, f32 / f16 output), fp8 gather.
    F moe_gu_mxw{}, moe_down_mxw{};
    F gemm8_moe{}, gemm8_moe32{}, gemm8_moeh{}, gemm8_moe32h{}, moe_gather_fp8{};
    F gemm8r_moe{}, gemm8r_moe32{}, gemm8r_moeh{}, gemm8r_moe32h{};  // optional
    // v0252-qwen4-r97moe (measurement only): timing probe twins g8prb_<P> of gemm8r_moeh (same arguments and grid), present
    // only in a scratch code object built with -DWHIRL_G8_PROBES; used under WHIRL_Q4PROF=1 WHIRL_G8P_PROBE=1
    static constexpr int kG8Prb[7] = {0, 1, 2, 3, 35, 192, 195};
    F g8prb[7]{}, g8prbf[7]{};  // f16-output twins (gemm8r_moeh), f32-output twins (gemm8r_moe)
    F gemmr_moegu{}, gemmr_moegu32{}, gemmr_moedn{}, gemmr_moedn32{};  // optional (MXFP4, f16 activations)
    // v0252-qwen4-shared c1 (optional, gfx1201): the Q8_0 twins of the four above (same arguments, grids and values as
    // gemm_moe[32]_q8_0 + moe_act_f16); taken for Q8_0 experts when MoeFlags::moe_rq8 (WHIRL_MOER_Q8)
    F gemmr_moegu_q8{}, gemmr_moegu32_q8{}, gemmr_moedn_q8{}, gemmr_moedn32_q8{};
    // feat026-moep (optional, gfx1151, MXFP4): multi-fragment expert GEMMs per variant, fused-combine down twins,
    // the vectorised combine
    std::array<F, kMoepGuN> moep_gu{};
    std::array<F, kMoepDnN> moep_dn{}, moep_dc{};
    F moe_combine4{};
    // balance / fast candidates (f16 expert outputs; atomic scatter)
    std::array<F, kMoepDnN> moep_dh{}, moep_dhc{}, moep_da{};
    F moe_combine4h{};
    // v0252-8smoe2 (optional, gfx1151, opt-in): C = gemm_moepdhs_<v> (gemm_moepdh with the coalesced f16 store, same bits);
    // E = the fused-dequant twins gemm_moepfq{gu,dn,dh,dhs,da}_<v> (the gemmfq main loop, same bits as the base kernel;
    // null for the variants without one lane per MXFP4 sub-block)
    std::array<F, kMoepDnN> moep_dhs{};
    std::array<F, kMoepGuN> moep_fq_gu{};
    std::array<F, kMoepDnN> moep_fq_dn{}, moep_fq_dh{}, moep_fq_dhs{}, moep_fq_da{};
    // v0252-8sdet (optional, gfx1151, opt-in COMB 6, fast): gemm_moepdi_<v> (i32 fixed-point combine fused into the down
    // projection, order-independent) and moe_fix_zero (clears its sums + counters)
    std::array<F, kMoepDnN> moep_di{};
    // v0252-8sdet round 3: the fused-dequant twin gemm_moepfqdi_<v> (moe_prefill_fq.hip; null where gemm_moepfqdn_<v> is null)
    std::array<F, kMoepDnN> moep_fq_di{};
    F moe_fix_zero{};
    // v0252-qwen4-prefill c5 (optional, gfx1151): the Q8_0 expert twins gemm_moepgu_<v>_q8_0 / gemm_moepdn_<v>_q8_0 /
    // gemm_moepdh_<v>_q8_0. ops::chooseMoe takes a Q8_0 layer to moep only from a table whose moep_gu / moep_dn /
    // moep_dh ARE these (Context's Q8_0 view, forward/ffn.cpp): the base table keeps refusing non-MXFP4 experts.
    std::array<F, kMoepGuN> moep_gu_q8{};
    std::array<F, kMoepDnN> moep_dn_q8{}, moep_dh_q8{};
    // v0252-f5 moeskip (optional, fast; kernels/moe_skip.hip, kernels/gfx1151/moe_skip.hip, kernels/shared/moe_skip.h)
    F moe_topk_skip{}, moe_skip_apply{}, moe_route_skip{}, moe_combine_skip{};  // both code objects
    F moe_gu_skip_mx{}, moe_down_skip_mx{};    // generic MXFP4 decode experts (moe_gu_skip_mxfp4 / moe_down_skip_mxfp4), both
    F moe_gu_skip_mxw{}, moe_down_skip_mxw{};  // whole-block MXFP4 decode experts (moe_gu_skip_mxfp4w / ...w), gfx1201
    F moe_tiles_skip{}, moe_combine4_skip{};   // gfx1151 (the moe_tiles / moe_combine4 paths)
};

struct DeltaNetKernels {
    using F = Function;
    PerType<F> gdn_ab{}, gdn_abconv{};
    F gdn_conv_seq{}, gdn_gates{}, gdn_gates_ba{}, gdn_seq_128{}, gdn_gated_norm{};
    F gdn_chunk_prep{}, gdn_chunk_scan{}, gdn_wprep{}, gdn_wscan8{}, gdn_sx_prep{}, gdn_sx_scan{};
    F gdn_conv_par{}, gdn_conv_state{}, gdn_ab_q8_0{}, gdn_conv_l2{}, gdn_step_norm{};
    F gdn_conv_l2n{}, gdn_conv_l2n_h{}, gdn_conv_state_h{};
    // v0252-qwen4-gdnpf c2: gdn_chunk_prep with a 2-way (not 8-way) LDS bank map in its B / M stages, bitwise equal
    // (gfx1151 object only, kernels/gfx1151/gdn_prep2.hip; opt-in WHIRL_GDN_PREP16, precise f32 chunk path)
    F gdn_chunk_prep_s16{}, gdn_chunk_prep_t{};  // c6 gdn_chunk_prep_t: q staged in LDS for Q K^T (bitwise), WHIRL_GDN_PREP16=2
    // v0252-qwen4-8sgdnsc (PLAN V1-174): gdn_sx_scan with each head's 128 value columns split over NG workgroups (grid
    // H x NG, 256 / NG threads; the same arguments, on_z = nullptr); bitwise gdn_sx_scan (gfx1151 object only,
    // numerics flag gdn_scsplit = NG, WHIRL_GDN_SCSPLIT)
    F gdn_sx_scan_c1{}, gdn_sx_scan_c2{}, gdn_sx_scan_c4{}, gdn_sx_scan_c8{};
    // round 2: gdn_sx_scan with fewer spilled VGPRs (same grid / block / arguments, bitwise gdn_sx_scan; flag gdn_scsplit
    // numerics::gdn_scsplit_r / _rv, WHIRL_GDN_SCSPLIT=r / rv)
    F gdn_sx_scan_r{}, gdn_sx_scan_rv{};
    // v0252-e1s8 round 2: the select-mode twins of gdn_conv_l2 / gdn_abconv_<T> / gdn_step_norm (gfx1151 object only,
    // kernels/gfx1151/gdn_select.hip; Caps::gdn_select): launched only for a select verify (Context::gdnDecodeFns)
    PerType<F> gdn_abconv_sel{};
    F gdn_conv_l2_sel{}, gdn_step_norm_sel{};
    // v0252-gdnrep: the replay-mode twins of gdn_conv_l2 / gdn_abconv_<T> / gdn_step_norm (gfx1151 object only,
    // kernels/gfx1151/gdn_replay.hip; Caps::gdn_replay_twins): launched only for a replay segment table (Context::isReplayTwin)
    // and the replay commit (Context::replayCommitFns)
    PerType<F> gdn_abconv_rep{};
    F gdn_conv_l2_rep{}, gdn_step_norm_rep{};
    // v0252-qwen4-gdn: the sigmoid-output-gate twins of gdn_gated_norm / gated_norm_x16 / gated_norm_x16h / gdn_step_norm /
    // gdn_step_norm_sel / gdn_step_norm_rep (gfx1151 object only, kernels/gfx1151/gdn_sig.hip); never launched by name: the
    // loader swaps them in for a qwen4exp model (whirl/gdn_gate.h applyTo)
    F gdn_gated_norm_sg{}, gated_norm_x16_sg{}, gated_norm_x16h_sg{}, gdn_step_norm_sg{}, gdn_step_norm_sel_sg{}, gdn_step_norm_rep_sg{};
};

// norms, activations (also the fused activation outputs of the FFN), embedding rows, sampling / drafting,
// weight requantization, DFlash2
struct MiscKernels {
    using F = Function;
    PerType<F> get_rows{};
    F rmsnorm{}, l2norm{}, add_inplace{}, silu_mul{};
    F argmax{};
    F rmsnorm_x8{}, rmsnorm_x16{}, silu_mul_x8{}, silu_mul_x16{}, gated_norm_x8{}, gated_norm_x16{};
    F rmsnorm_q8{}, silu_mul_q8{};
    F requant_q6k_q4k{}, requant_q6k_d2{}, requant_q80_q4k{};
    F copy_rows_map{};  // optional
    F dflash_conv{}, dflash_topk{}, dflash_lattice{}, dflash_walk{}, dflash_attn{}, dflash_attn_long{};  // optional (DFlash2 drafter)
    F set_tokens{}, argmax_rows{}, argmax_prob{}, draft_pick{};
    F set_rows{}, rmsnorm_q8_rows{}, argmax_rows_to{}, draft_pick_rows{};
    F draft_sample_rows{};  // optional (null: specsample skipped)
    F silu_mul_x8h{}, gated_norm_x8h{};
    F silu_mul_x16h{}, gated_norm_x16h{};
    F rmsnorm_x8h16{}, rmsnorm_x8h16t{};
    F rmsnorm_x8t{}, silu_mul_x8t{}, silu_mul_x8ht{}, gated_norm_x8t{}, gated_norm_x8ht{};
    F topk_rows{};
    F argmax_rank_rows_to{};  // optional (v0252-f1 relaxacc one-pass check; null: relaxacc greedy keeps topk_rows)
    F silu_mul_x8w{}, silu_mul_x8w4{};  // optional (v0252-silu, gfx1201): silu_mul_x8h for short rows, one wave per row
    F spec_accept_rows{};     // optional (feat026-acc, ported by v0252-e1p1; null: the host makes the accept decision)
    // optional (v0252-e1p1b, E1 next-cycle inputs on the device, kernels/e1_inputs.hip; null: no E1 path)
    F set_rows_dp{}, rmsnorm_q8_rows_dv{};
    F argmax_rows_to_mb{}, argmax_rank_rows_to_mb{};
    // optional (v0252-e1fast, gfx1151 object only, kernels/gfx1151/spec_accept_relax.hip; null: relaxacc cycles keep the host decision
    // and never run the E1 lookahead)
    F spec_accept_relax_rows{};  // optional (v0252-f1arg multi-block twins, gfx1201 only)
    // optional (v0252-qwen4-hcgpu, gfx1151 object only, kernels/gfx1151/hc_rows.hip): the qwen4exp hyper-connection kernels
    // (Context::runHc, forward/hc.cpp; null: a qwen4exp forward refuses with HcUnsupported)
    F hc_comb_norm{}, hc_lo{}, hc_gate_mean{};
    // optional (v0252-qwen4-sparse, gfx1151 object only, kernels/gfx1151/qsa.hip): the qwen4exp QSA kernels past the dense
    // limit (Context::qsaSparse, forward/qsa.cpp; null: a longer sequence is refused with QsaContextLimit)
    F qsa_kstore{}, qsa_kpool{}, qsa_score{}, qsa_topk{};
    F qsa_attn[4]{};  // by KV kernel format: f16, q8 (q8 / q8h), q8v, q4
    // optional (v0252-qwen4-qsagpu, gfx1151 only): the WMMA sparse prefill attention (balance / fast, WHIRL_QSA_WMMA=1): the
    // selection bit rows and attn_sx<NP> masked by them (index 0 / 1 / 2 = NP 2 / 4 / 8)
    F qsa_vis{};
    F qsa_sxm[3]{};
    // optional (v0252-qwen4-prefill, gfx1151 object only): hc_comb_norm + the f16 copy of the norm (prefill; null: f32_to_f16)
    F hc_comb_norm_h{};
    F hc_up_gm_q8_0{};  // v0252-qwen4-prefill c4 (gfx1151 only): HC up GEMM (Q8_0) + gate-mean epilogue
    // optional (v0252-qwen4-pledev, both sets, kernels/shared/ple_rows_kernels.h): the qwen4exp PLE injection of a prefill on the
    // device (Context::pleBlock, default on, WHIRL_PLE_DEV=0 = host; forward/ple.cpp; null: the host path)
    F ple_gate_x{}, ple_conv_inject{};
    // optional (v0252-qwen4-pleg, both objects since v0252-qwen4-r97pleg, kernels/shared/ple_gatep_kernels.h): ple_gate_x with one 256-thread block per
    // (row, stream) and tree sums (balance / fast prefill, numerics flag ple_gatep; null: ple_gate_x)
    F ple_gate_xp{};
    // optional (v0252-qwen4-r97pleg, gfx1201 object only, kernels/ple_rows.hip): ple_gate_x's bits with coalesced loads
    // staged through LDS (32 (row, stream) items per 256-thread block; numerics flag ple_gates, every mode; null: ple_gate_x)
    F ple_gate_xs{};
    // optional (v0252-qwen4-hcfuse, both sets, kernels/gfx1151/gemm_hcdn.hip + kernels/gemm_hcdn.hip): the HC down GEMM of a balance /
    // fast prefill as split-K partials read from f32 xn and hc_lo over the partials (forward/hc.cpp; null: the tuned GEMM); and
    // (kernels/shared/hc_rows2_kernels.h) hc_comb_norm with float4 accesses (other sum-of-squares order: balance / fast prefill only)
    F hc_down_ps_q8_0{}, hc_lo_ps{};
    F hc_comb_norm_v4{};
    // optional (v0252-qwen4-hcfuse c4, kernels/gfx1151/gemm_hcup2.hip + kernels/gemm_hcup2.hip): the HC up GEMM + gate mean in
    // registers, 64 e x 4 streams per block, 64 / 128 (gfx1151 only) tokens per block (forward/hc.cpp WHIRL_HC_UPGM2; null: off)
    F hc_up_gm2_q8_0{}, hc_up_gm2b_q8_0{};
    F hc_up_gm2v_q8_0{};  // v0252-qwen4-r97hcup (gfx1201 only): hc_up_gm2_q8_0 with the float4 gate-mean epilogue (WHIRL_HC_UPEPI=1)
    // optional (v0252-qwen4-r97up16, gfx1201 only, kernels/hc_rows2.hip + kernels/gemm_hcup2.hip; WHIRL_HC_XNH=1): the norm writes
    // res + the f16 xn only (no f32 xn), and the up GEMM's gate-mean epilogue reads that f16 xn (null: off)
    F hc_comb_norm_v4xh{}, hc_up_gm2vh_q8_0{};
    // optional (v0252-qwen4-xnh8s, gfx1151 only, kernels/gfx1151/gemm_hcuph.hip; WHIRL_HC_XNH=1): hc_up_gm_q8_0 reading the f16 xn
    // (the gfx1151 hc_comb_norm_v4xh is kernels/gfx1151/hc_rows2h.hip; null: off)
    F hc_up_gm_q8_0h{};
    // optional (v0252-qwen4-8hcn, gfx1151 only, kernels/gfx1151/hc_rows2t.hip): hc_comb_norm_v4xt, hc_comb_norm_v4xh token-major (one
    // block per token, its x row read once; same bits; WHIRL_HC_XNT, default on when present; null: hc_comb_norm_v4xh)
    F hc_comb_norm_v4xt{};
    // optional (v0252-qwen4-r97hcdn / -r97hcgap, gfx1201 only, kernels/gemm_hcdnr.hip): the HC down GEMM of a balance / fast prefill as
    // a split-K twin of gemmhq_q8_0 (K slice per blockIdx.z, partial sums added by hc_lo_ps), 128 / 64 rows per block (WHIRL_HC_DNR;
    // null: off). r97hcgap: in the forward the down GEMM reads x16 from DRAM (cold after the norm), and S x more workgroups hide it;
    // hc_dnr_f16 = the same main loop on f16 weights (after dequant_f16, as the tuned plan; WHIRL_HC_DNR "<S>f").
    F hc_dnr_q8_0{}, hc_dnr64_q8_0{}, hc_dnr_f16{};
    // optional (v0252-qwen4-8shcup, gfx1151 only, kernels/gfx1151/gemm_hcupv.hip; WHIRL_HC_UPEPI): hc_up_gm_q8_0 / hc_up_gm_q8_0h
    // as the gfx1201 hc_up_gm2v_q8_0 epilogue on 64 e x 128 tokens per block (float4 xn / out via LDS); same bits (null: hc_up_gm_q8_0 / _h)
    F hc_up_gmv_q8_0{}, hc_up_gmv_q8_0h{};
    // optional (v0252-qwen4-8shcupo, gfx1151 only, kernels/gfx1151/gemm_hcupv.hip; flag hc_upocc8s, WHIRL_HC_UPOCC8S): hc_up_gmv_q8_0h
    // with less LDS (BK 32, gate stage sharing the K-stage buffer) so more workgroups fit a WGP; same bits. [v - 1] = hc_up_gmo<v>_q8_0h
    F hc_up_gmo_q8_0h[4]{};
};

struct KernelTable : MatmulKernels, AttnKernels, MoeKernels, DeltaNetKernels, MiscKernels {
    template <class T>
    using PerType = kernels::PerType<T>;
    using F = Function;
    using Nt = kernels::Nt;

    Caps caps;  // capability flags of the module (Caps::probe)

    // Resolves every entry. Kernels the model always needs are required
    // (throws hip::Error naming the missing kernel); the others are optional.
    // `kv` picks the KV-format variants of attn_* / kv_store (only AttnKernels; throws
    // std::invalid_argument when the module lacks that format, see Caps).
    static KernelTable load(const hip::Module& m, KvFormat kv);
};

// v0252-gdnrep (PLAN V1-136): whether a DeltaNet verify may replay kept rows with this table. The shipping fused entries
// replay (gfx1201, Caps::gdn_replay: replay is the default there, as before), or the replay twins do (gfx1151, the marker
// Caps::gdn_replay_twins and the conv / step twins loaded) when the run asked for replay explicitly (WHIRL_GDN_REPLAY=1,
// settings::gdnReplayExplicit; the gfx1151 default stays snapshot mode).
inline bool gdnReplayUsable(const KernelTable& k, bool explicit_on) {
    if (k.caps.gdn_replay) return true;
    return explicit_on && k.caps.gdn_replay_twins && k.gdn_conv_l2_rep != nullptr && k.gdn_step_norm_rep != nullptr;
}

// Kernel names (for diagnostics and for kernels outside the table, e.g. the
// probe / bench kernels).
std::string gemvqNtName(QType t, int nt, bool grouped);
std::string gemvqMrName(QType t, int nt, int r, bool grouped);
std::string gemvwName(QType t, int nt, int v, bool grouped);
std::string gemvkName(int nt, int v, bool grouped);  // "[g]gemvk_nt<nt>v<v>_mxfp4"
std::string gemmcName(QType t, int cfg);
std::string gemmsName(QType t, int cfg, bool f16_out);


// gemvh / gemvh2 on gfx1151 (one wave per 16 weight rows; the blocks loop over row tiles): launching every
// tile as its own block leaves a partial last round and a long single-wave tail once the matrix has more
// tiles than the GPU holds waves (17408 rows = 1088 tiles). The grid is cut to ceil(tiles / k) blocks with
// k = ceil(tiles / cap), so each block gets k or k - 1 tiles. Any grid gives the same bits (the kernel test
// checks the capped production grid and small caps).
inline unsigned gemvhGridCap(unsigned nrows, unsigned cap) {
    const unsigned tiles = (nrows + 15) / 16;
    const unsigned k = (tiles + cap - 1) / cap;
    return k > 1 ? (tiles + k - 1) / k : tiles;
}
// cap = kGemvhWavesPerMp x the current device's multiProcessorCount, which HIP reports in WGPs (dual CUs) on RDNA:
// 32 x 20 = 640 on the Radeon 8060S (40 CUs), where 640 was tuned (FIX-RC4-B measured 20 there); a gfx1151 part
// with fewer CUs gets proportionally fewer blocks. Read once per process (the gfx1151 path runs on one device).
// WHIRL_GEMVH_WAVES=<n> overrides (tests).
inline constexpr unsigned kGemvhWavesPerMp = 32;
// std::atoi(WHIRL_GEMVH_WAVES), 0 when unset; read at the call through platform::env::get (src/kernels_host/
// kernels_abi.cpp; arch025 PL1b: this header is also compiled for the GPU code objects, which cannot see src/platform)
int gemvhWavesEnv();
inline unsigned gemvhCap() {
    static const unsigned cap = [] {
        if (const int v = gemvhWavesEnv(); v > 0) return static_cast<unsigned>(v);
        const int mps = hip::describeDevice(hip::getDevice()).compute_units;
        return mps > 0 ? kGemvhWavesPerMp * static_cast<unsigned>(mps) : 640u;
    }();
    return cap;
}
inline unsigned gemvhGrid(unsigned nrows) { return gemvhGridCap(nrows, gemvhCap()); }
// v0252-qwen4-r97dec: gemvhw_<T> block size (kernels/gemv_hw.hip WHIRL_GVHW_NW x 32) and WHIRL_GEMVHW (-1 unset, 0 off,
// n > 0 = the tile limit), read once at the first call through platform::env::get (src/kernels_host/kernels_abi.cpp)
inline constexpr unsigned kGemvhwThreads = 256;
int gemvhwEnv();
// v0252-qwen4-gemvq: gemvqw<v>_q8_0 geometry (kernels/shared/gemv_qw.h) and WHIRL_GEMVQW (<big>:<small>:<rows>; "0" = all
// zero; unset = has false), read once through platform::env::get (src/kernels_host/kernels_abi.cpp)
inline constexpr std::array<unsigned, 9> kGemvqwRows = {0, 8, 8, 8, 2, 1, 1, 1, 1};
inline constexpr std::array<unsigned, 9> kGemvqwThreads = {0, 256, 256, 256, 256, 256, 128, 256, 128};
struct GemvqwSel {
    bool has = false;
    unsigned big = 0, small = 0, rows = 0;
};
GemvqwSel gemvqwEnv();
}  // namespace whirl::kernels
