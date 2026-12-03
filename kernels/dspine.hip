// DSpine block drafter (tencent/Qwen3.8-27B-DSpine-b16; v0252-dspine-p2, PLAN V1-151 U5-U8): the kernels of the "spine"
// bridge write after every drafter layer and of the refinement tail. Both kernel sets (plain f32 code; block_sum from
// either common.hip). Written from the formulas of tencent/dspine (Apache-2.0) dspine_mlx/dspine_mlx/bridge.py:89-163 and
// propose.py:102-111, 191-246 (progress/dspine.PORT_SPEC.md 1.3 / 1.4; CPU transcription scratch/v0252_dspine/dspine_ref/
// ref_dspine.py); no code copied. WHIRL keeps the activations in f32 (the reference rounds to bf16 between steps, PORT_SPEC
// R6): drafts may differ from the reference at near-ties, the output never (verification decides every token).
//
// One layer's write (rows t = 0 .. T-1 of the block, t = 0 the anchor row), around three matmuls the host launches:
//   dspine_read_norm   rms[t] = sqrt(max(mean f^2, FLT_MIN)), nrm[t] = f / (rms + eps)        (eps outside the sqrt)
//   [proj = nrm . R_l^T]
//   dspine_read_code   z[t] = scale * proj / (||proj|| + eps); z[0] = scale * codebook[anchor]   (scale = sqrt(code_size))
//   [packed = z . [G_q; G_p; A]^T]
//   dspine_message     msg[t] = sigmoid(qg[t] + sg[t-1] + b) * vg[t-1], msg[0] = 0
//   [delta = msg . W_l^T]
//   dspine_finish      out = f + rms * delta (t >= 1; the anchor row unchanged), x_in = RMSNorm(out) * next_norm
// The refinement tail (the last layer's write redone per candidate predecessor):
//   dspine_cand        candidates sorted ascending per row + the predecessor ids (whirl/dspine_policy.h orderCandidates)
//   [gv = codebook[sid] . [G_p; A]^T]
//   dspine_gate_value  m = sigmoid(qg[i+1] + scale gp + b) * (scale gv)
//   [d = m . W_last^T]
//   dspine_refine      refined = raw[i+1] + rms[i+1] d, RMSNorm * final norm weight
//   dspine_table       table[i][j][c] = refined[i][j] . head_row(cand[i][c])
//   dspine_chain       greedy serial chain with p_min / n_min (whirl/dspine_policy.h chainWalk)
// None of these is on a bandwidth-critical path (<= 32 block rows, n * K <= 31 * 64 tail rows).

#define DSP_FLT_MIN 1.17549435e-38f  // FLT_MIN (the reference's clamp: torch.finfo(float32).tiny)

// U5 (a): per row of x [rows][n]: the bridge rms and x / (rms + eps). grid (rows), block 256.
extern "C" __global__ void __launch_bounds__(256) dspine_read_norm(const float *x, float *nrm, float *rms, int n, float eps) {
#pragma clang fp contract(off)
    const float *xv = x + (size_t)blockIdx.x * n;
    float *ov = nrm + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xv[i] * xv[i];
    ss = block_sum(ss);
    const float r = sqrtf(fmaxf(ss / (float)n, DSP_FLT_MIN));
    const float den = r + eps;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ov[i] = xv[i] / den;
    if (threadIdx.x == 0) rms[blockIdx.x] = r;
}

// U5 (b): codes of the block rows from proj [rows][C]: row 0 = scale * anc (the anchor's codebook row, gathered by the
// host with get_rows), rows >= 1 = scale * proj / (||proj||_2 + eps). grid (rows), block 256.
extern "C" __global__ void __launch_bounds__(256) dspine_read_code(const float *proj, const float *anc, float *z, int C, float scale, float eps) {
#pragma clang fp contract(off)
    float *zv = z + (size_t)blockIdx.x * C;
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < C; i += blockDim.x) zv[i] = scale * anc[i];
        return;
    }
    const float *pv = proj + (size_t)blockIdx.x * C;
    float ss = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) ss += pv[i] * pv[i];
    ss = block_sum(ss);
    const float den = sqrtf(ss) + eps;
    for (int i = threadIdx.x; i < C; i += blockDim.x) zv[i] = scale * pv[i] / den;
}

__device__ __forceinline__ float dspine_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// U6: the adjacent message from packed [rows][3R] = [qg | sg | vg] (per row: gate of its own code, predecessor gate and
// value of the same code): msg[t][r] = sigmoid(qg[t][r] + sg[t-1][r] + b[r]) * vg[t-1][r] for t >= 1, msg[0] = 0.
// msg [rows][R]. grid (ceil(R / 256), rows), block 256.
extern "C" __global__ void __launch_bounds__(256) dspine_message(const float *packed, const float *bias, float *msg, int R, int rows) {
#pragma clang fp contract(off)
    const int r = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (r >= R || t >= rows) return;
    if (t == 0) {
        msg[r] = 0.f;
        return;
    }
    const float *cur = packed + (size_t)t * 3 * R, *prev = packed + (size_t)(t - 1) * 3 * R;
    const float g = dspine_sigmoid(cur[r] + prev[R + r] + bias[r]);
    msg[(size_t)t * R + r] = g * prev[2 * R + r];
}

// U7: finish the write of each row t of f [rows][n] (the layer output before the write): out = f + rms[t] * delta (t >= 1;
// row 0 = f), x_in = out * rsqrt(mean out^2 + eps) * w (the next layer's input norm, or the final norm after the last
// layer). raw (optional, the last layer: the refinement tail's stash) = f. out may be f (in place: each element is read
// and written by the same thread). grid (rows), block 256.
extern "C" __global__ void __launch_bounds__(256)
    dspine_finish(const float *f, const float *delta, const float *rms, const float *w, float *out, float *xin, float *raw, int n, float eps) {
#pragma clang fp contract(off)
    const int t = blockIdx.x;
    const size_t o = (size_t)t * n;
    const float rt = rms[t];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float fv = f[o + i];
        if (raw) raw[o + i] = fv;
        const float v = t == 0 ? fv : fv + rt * delta[o + i];
        out[o + i] = v;
        ss += v * v;
    }
    ss = block_sum(ss);
    const float r = rsqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xin[o + i] = out[o + i] * r * w[i];
}

// U8 candidates: key [n][K] (dflash_topk: key order) -> cand [n][K] ascending per row (insertion sort, the loop of
// whirl::dspine::orderCandidates), sid [n][K] = anchor for row 0, cand[i-1] for row i. K <= 64. grid 1, block 64.
extern "C" __global__ void __launch_bounds__(64) dspine_cand(const int *key, int n, int K, int anchor, int *cand, int *sid) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int row[64];
        for (int j = 0; j < K; ++j) row[j] = key[i * K + j];
        for (int a = 1; a < K; ++a) {
            const int v = row[a];
            int b = a - 1;
            while (b >= 0 && row[b] > v) {
                row[b + 1] = row[b];
                --b;
            }
            row[b + 1] = v;
        }
        for (int j = 0; j < K; ++j) cand[i * K + j] = row[j];
    }
    __syncthreads();
    for (int x = threadIdx.x; x < n * K; x += blockDim.x) sid[x] = x < K ? anchor : cand[x - K];
}

// U8 gate / value of each (draft row i, sender j) pair: gv [n K][2R] = codebook[sid] . [G_p; A]^T (unscaled codebook rows),
// packed = the last layer's [block rows][3R] (qg of block row i + 1 = draft row i):
//   m[ij][r] = sigmoid(qg[i+1][r] + scale gv[ij][r] + b[r]) * (scale gv[ij][R + r]).  grid (ceil(R / 256), n K), block 256.
extern "C" __global__ void __launch_bounds__(256)
    dspine_gate_value(const float *packed, const float *gv, const float *bias, float *m, int R, int K, int n, float scale) {
#pragma clang fp contract(off)
    const int r = blockIdx.x * 256 + threadIdx.x, ij = blockIdx.y;
    if (r >= R || ij >= n * K) return;
    const int i = ij / K;
    const float *g = gv + (size_t)ij * 2 * R;
    const float gate = dspine_sigmoid(packed[(size_t)(i + 1) * 3 * R + r] + scale * g[r] + bias[r]);
    m[(size_t)ij * R + r] = gate * (scale * g[R + r]);
}

// U8 refined rows: for pair ij (draft row i = block row i + 1): v = raw[i+1] + rms[i+1] * d[ij], out = v / sqrt(mean v^2 +
// eps) * w (eps inside the sqrt: a plain RMSNorm, propose.py sampled_table). raw / rms: the last layer's stash [block rows].
// grid (n K), block 256.
extern "C" __global__ void __launch_bounds__(256)
    dspine_refine(const float *raw, const float *rms, const float *d, const float *w, float *out, int n_embd, int K, int n, float eps) {
#pragma clang fp contract(off)
    const int ij = blockIdx.x;
    if (ij >= n * K) return;
    const int row = ij / K + 1;
    const float *rv = raw + (size_t)row * n_embd, *dv = d + (size_t)ij * n_embd;
    float *ov = out + (size_t)ij * n_embd;
    const float rt = rms[row];
    float ss = 0.f;
    for (int e = threadIdx.x; e < n_embd; e += blockDim.x) {
        const float v = rv[e] + rt * dv[e];
        ov[e] = v;
        ss += v * v;
    }
    ss = block_sum(ss);
    const float nr = sqrtf(ss / (float)n_embd + eps);
    for (int e = threadIdx.x; e < n_embd; e += blockDim.x) ov[e] = ov[e] / nr * w[e];
}

// U8 table: table[ij][c] = rn[ij] . hr[i K + c] (hr = the target head rows of cand[i][c], gathered by get_rows), c < K.
// grid (n K), block 256.
extern "C" __global__ void __launch_bounds__(256) dspine_table(const float *rn, const float *hr, float *table, int n_embd, int K) {
#pragma clang fp contract(off)
    const int ij = blockIdx.x, i = ij / K;
    const float *a = rn + (size_t)ij * n_embd;
    for (int c = 0; c < K; ++c) {
        const float *b = hr + ((size_t)i * K + c) * n_embd;
        float s = 0.f;
        for (int e = threadIdx.x; e < n_embd; e += blockDim.x) s += a[e] * b[e];
        s = block_sum(s);
        if (threadIdx.x == 0) table[(size_t)ij * K + c] = s;
    }
}

// U8 chain (whirl::dspine::chainWalk): sender 0 at row 0; at each row the first maximum of table[i][sender][:], stop when
// its softmax probability over the K scores is below p_min (p_min > 0); fewer than n_min drafts -> none. out[0] = count,
// out[1 ..] = tokens cand[i][pick]. One thread (n x K is tiny).
extern "C" __global__ void dspine_chain(const float *table, const int *cand, int n, int K, float p_min, int n_min, int *out) {
#pragma clang fp contract(off)
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int cnt = 0, sender = 0;
    for (int i = 0; i < n; ++i) {
        const float *s = table + ((size_t)i * K + sender) * K;
        int jb = 0;
        for (int j = 1; j < K; ++j)
            if (s[j] > s[jb]) jb = j;
        if (p_min > 0.f) {
            float sum = 0.f;
            for (int j = 0; j < K; ++j) sum += expf(s[j] - s[jb]);
            if (1.f / sum < p_min) break;
        }
        out[1 + cnt] = cand[i * K + jb];
        cnt += 1;
        sender = jb;
    }
    out[0] = cnt < n_min ? 0 : cnt;
}
