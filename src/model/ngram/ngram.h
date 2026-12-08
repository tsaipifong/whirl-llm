// Qwen4 (qwen4exp) PLE n-gram ("engram") table on the CPU: the row hash, the separate table GGUF, row fetch and the
// choice of the table file by numerics mode (v0252-qwen4-ngram, PLAN V1-158, DISCOVERY qwen4-whirl W3 / section 1.1,
// ADR-0027 amendments 2 / 4 / 5). The module ends at "given the token history, here are the row indices and the decoded
// rows (float) per head"; the PLE forward (key / value GEMV, norm, gate, conv state) is W6, the cache / tier side W9.
//
// Hash: exactly llama.cpp b12969 src/models/qwen4exp.cpp:1311-1373 (llm_graph_input_qwen4exp_ple::set_input):
//   ctx[0] = the token itself (an image position hashes as ple.image_token_id, or EOS when that key is 0);
//   ctx[s] = the token s positions back; a missing one (before the sequence start) or an EOS cuts the window: it and
//            everything before it read as EOS (the token's own EOS does not cut its own context);
//   for n = 2..ngram: mixed = XOR_{j<n} (uint64) ctx[j] * mult[j] (mod 2^64);
//            head h = (n-2) * heads_per_ngram + g: row = mixed % vocab[h] + off[h].
// Table file: a GGUF holding exactly one tensor per_layer_token_embd.weight [ple_dim, rows] (llama.cpp's is_ple_only,
// llama-model-loader.cpp:647-649): our own --ple-only file, or the llama.cpp / unsloth split form (split.no = 1,
// split.count = 2: the last shard). Memory-mapped (gguf::File); rows are prefetched (PrefetchVirtualMemory, as
// llama_prefetch_rows) and decoded on demand: Q8_0, IQ4_NL, Q4_0, F16, BF16, F32 (ggml block formats).
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "whirl/gguf.h"
#include "whirl/numerics.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace whirl::ngram {

inline constexpr std::uint32_t kMaxNgram = 8;   // = qwen35::qwen4_max_ple_ngram
inline constexpr std::uint32_t kMaxHeads = 64;  // = qwen35::qwen4_max_ple_heads
// token values the hash functions accept besides real ids (>= 0)
inline constexpr std::int64_t kNoToken = -1;     // no predecessor (before the sequence start): cuts the window
inline constexpr std::int64_t kImageToken = -2;  // an image position: hashes as the image token id
inline constexpr const char* kTensorName = "per_layer_token_embd.weight";

// What went wrong; the front ends print what() (one line, says why and what to give instead).
class Error : public std::runtime_error {
public:
    enum class Kind : std::uint8_t {
        no_file,        // the mode needs a table file and none was given
        q8_missing,     // precise / balance with only the 4-bit file (--ngram-fast)
        bad_file,       // not a single-tensor table GGUF, wrong split numbering, unsupported type, too few rows / wrong width
        params_differ,  // the table file's ple.* keys differ from the model's (table and hash constants do not belong together)
        wrong_precision,  // a 4-bit table given as --ngram (Q8_0 expected) or an 8-bit-or-wider one as --ngram-fast
    };
    Error(Kind k, const std::string& what) : std::runtime_error(what), kind(k) {}
    Kind kind;
};

// The hash constants (from the model's ple.* keys: hashParamsOf(cfg.q4)).
struct HashParams {
    std::uint32_t ngram = 0;            // ple.ngram_size (2..kMaxNgram)
    std::uint32_t heads_per_ngram = 0;  // ple.heads_per_ngram
    std::uint32_t eos = 0;              // ple.eos_token_id
    std::uint32_t image = 0;            // ple.image_token_id (0 = use eos, as upstream)
    std::uint32_t dim = 0;              // embedding_length_per_layer_input (row width)
    std::array<std::uint64_t, kMaxNgram> mult{};
    std::array<std::uint32_t, kMaxHeads> off{}, vocab{};
    std::uint32_t heads() const { return ngram < 2 ? 0 : (ngram - 1) * heads_per_ngram; }
    std::uint32_t imageId() const { return image != 0 ? image : eos; }
    // rows the head ranges reach: max(off[h] + vocab[h])
    std::uint64_t rowsNeeded() const;
    // throws Error(bad_file) when the constants cannot be hashed (ngram out of range, too many heads, a zero vocab)
    void validate() const;
};

// From the model config's PLE fields (qwen35::Qwen4Config; a template so this module does not include model_types.h).
template <class Q4>
HashParams hashParamsOf(const Q4& q) {
    HashParams p;
    p.ngram = q.ple_ngram;
    p.heads_per_ngram = q.ple_heads_per_ngram;
    p.eos = q.ple_eos;
    p.image = q.ple_image;
    p.dim = q.ple_dim;
    for (std::size_t i = 0; i < p.mult.size() && i < q.ple_mult.size(); ++i) p.mult[i] = q.ple_mult[i];
    for (std::size_t i = 0; i < p.off.size() && i < q.ple_off.size(); ++i) p.off[i] = q.ple_off[i];
    for (std::size_t i = 0; i < p.vocab.size() && i < q.ple_vocab.size(); ++i) p.vocab[i] = q.ple_vocab[i];
    return p;
}

// The heads() row numbers of one position. tok = the token (or kImageToken); prev[s-1] = the token s positions back
// (nearest first; kNoToken or a short span = no predecessor). out: heads() entries.
void rowsAt(const HashParams& p, std::int64_t tok, std::span<const std::int64_t> prev, std::span<std::uint32_t> out);
// The row numbers of a run of positions: tokens = the new positions in order; before = the tokens that precede them in
// the same sequence, oldest first (only the last ngram-1 are read; empty = the run starts the sequence).
// Returns tokens.size() * heads() rows, position-major (position i, head h at [i * heads() + h]).
std::vector<std::uint32_t> rowsOf(const HashParams& p, std::span<const std::int64_t> tokens, std::span<const std::int64_t> before = {});

// ---- the table file

struct TableInfo {
    std::string path;            // as given
    std::string base;            // file name without directory (the fingerprint uses it)
    gguf::GgmlType type = gguf::GgmlType::f32;
    std::uint64_t dim = 0, rows = 0;
    std::uint64_t row_bytes = 0;
    std::uint64_t file_bytes = 0;
    std::uint64_t header_hash = 0;  // FNV-1a 64 of the bytes before the data section (keys + tensor directory)
    bool split_form = false;        // split.no / split.count present (the llama.cpp shard form)
};

// Types a table may have; the 4-bit ones are the --ngram-fast file's (Error::wrong_precision otherwise).
bool supportedType(gguf::GgmlType t);
bool fourBit(gguf::GgmlType t);
// One row of `dim` values decoded to float (ggml's dequantize_row_*: ggml-quants.c q8_0 :556, iq4_nl :2741, q4_0;
// fp16 / bf16 / f32 converted). `src` holds the row's bytes (rowBytes(type, dim)). Throws Error(bad_file) for a type
// supportedType() rejects.
void decodeRow(gguf::GgmlType t, const std::uint8_t* src, std::uint64_t dim, float* dst);

class Table {
public:
    // Maps and checks the file: one tensor named kTensorName, 2 dims, width == expect.dim, rows >= expect.rowsNeeded(),
    // a supported type; split keys, when present, must name the last shard of 2 or more; ple.* keys in the file must
    // equal expect's. Throws Error (bad_file / params_differ) or gguf::Error.
    static Table open(const std::string& path, const HashParams& expect);

    const TableInfo& info() const { return info_; }
    // The row's bytes inside the mapping (bounds-checked: Error(bad_file) past the end).
    std::span<const std::uint8_t> rowBytes(std::uint32_t row) const;
    // Asks the OS to read these rows' pages in (asynchronous, page-merged; no-op when the OS has no such call).
    void prefetch(std::span<const std::uint32_t> rows) const;
    // rows.size() * dim floats into out (row-major, in the order given).
    void fetch(std::span<const std::uint32_t> rows, std::span<float> out) const;
    // v0252-qwen4-pleov: prefetch + fetch split over `parts` contiguous slices of rows, run on the OS thread pool
    // (platform::sys::parallelFor), each slice prefetching then decoding its own rows; out as fetch (same values, the
    // decode of a row does not depend on the thread). parts <= 1: prefetch(rows) then fetch(rows, out) on this thread.
    void fetchParallel(std::span<const std::uint32_t> rows, std::span<float> out, std::uint32_t parts) const;

    Table(Table&&) noexcept = default;
    Table& operator=(Table&&) noexcept = default;

private:
    Table() = default;
    gguf::File file_;
    TableInfo info_;
    const std::uint8_t* data_ = nullptr;  // first row inside the mapping
};

// v0252-qwen4-pleov: the host threads a prefill's row fetch may use, from the value of WHIRL_PLE_THREADS (read by the
// loader through the env snapshot): 1..64 (above 64: 64); unset, empty, 0 or not a number: kDefaultPleThreads.
// WHIRL_PLE_THREADS=1 = one thread, the fetch before this item. Default 8 since 2026-12-08 (main session KEEP, ADR-0019
// paired screens scratch/qwen4_pleov/verdict_*_pleov_thr_*.txt, threads 8 vs 1, prefill): R9700 balance 2k +6.66 % +-0.99,
// 8k +9.18 % +-0.91, fast 2k +5.88 % +-3.07 (8k +7.58 % +-8.18 OPEN); 8060S balance 2k +3.49 % +-0.93, 8k +3.06 % +-0.97,
// fast 2k +2.82 % +-0.65, 8k +2.95 % +-0.69; decode OPEN (unchanged path); same bits (fetchParallel == fetch).
inline constexpr std::uint32_t kDefaultPleThreads = 8;
std::uint32_t parseThreads(const std::optional<std::string>& v);
// v0252-qwen4-pleov: slices for a fetch of `rows` table rows with `threads` threads: one slice per kMinRowsPerPart rows,
// at most `threads` (a decode step's 16 rows stay on one thread).
inline constexpr std::uint32_t kMinRowsPerPart = 512;
inline std::uint32_t fetchParts(std::size_t rows, std::uint32_t threads) {
    const std::size_t by_rows = rows / kMinRowsPerPart;
    return static_cast<std::uint32_t>(std::max<std::size_t>(1, std::min<std::size_t>(threads, by_rows)));
}

// The table file identity for the prefix-cache fingerprint (cache::FingerprintInputs::ngram): name, size, type, rows
// and the header hash. Two files with equal identity have the same keys, directory and size.
std::string identity(const TableInfo& t);

// ---- the file by mode (ADR-0027 amendment 4; the per-mode precision is numerics::ngram_prec_by_mode)

struct Files {
    std::string q8;  // --ngram FILE (Q8_0 table: precise and balance; fast too when q4 is empty)
    std::string q4;  // --ngram-fast FILE (4-bit table: fast)
};
struct Choice {
    std::string path;
    numerics::NgramPrec prec = numerics::NgramPrec::q8;  // the precision of the file taken
    std::string note;  // non-empty: a fallback the load log prints (fast with only the Q8_0 file)
};
// want = the mode's precision (wantOf(plan)). q4 wanted: q4 file, else the q8 file with a note, else Error(no_file).
// q8 wanted: q8 file, else Error(q8_missing) when only the 4-bit file exists, else Error(no_file).
Choice choose(numerics::NgramPrec want, const Files& f);
// The precision a plan asks for: q4 when the plan requested the item ngram4 (fast on a PLE model, by
// numerics::ngram_prec_by_mode), else q8.
numerics::NgramPrec wantOf(const numerics::Plan& p);
// After Table::open of c.path: the file's type must match c.prec (q8: not 4-bit; q4: fourBit). Error(wrong_precision).
void checkPrecision(const Choice& c, const TableInfo& t);

}  // namespace whirl::ngram
