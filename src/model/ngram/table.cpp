// Qwen4 PLE n-gram table file: open / check (own single-tensor file and the llama.cpp split 2/2 form), row prefetch and
// decode, file identity, and the file by numerics mode (v0252-qwen4-ngram, PLAN V1-158; see ngram.h).
// SPDX-License-Identifier: Apache-2.0

#include "model/ngram/ngram.h"

#include "platform/sys.h"

#include <cstring>
#include <filesystem>
#include <format>

namespace whirl::ngram {

namespace {

using gguf::GgmlType;

// IEEE half -> float, exact (normals, subnormals, inf / nan), as ggml's GGML_FP16_TO_FP32
float halfToFloat(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            // subnormal: normalize
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while ((man & 0x400u) == 0);
            u = sign | static_cast<std::uint32_t>(127 - 15 - e) << 23 | (man & 0x3ffu) << 13;
        }
    } else if (exp == 31) u = sign | 0x7f800000u | man << 13;
    else u = sign | (exp + 127 - 15) << 23 | man << 13;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::uint16_t le16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | p[1] << 8); }

// ggml-common.h:1120-1122
constexpr std::int8_t kValuesIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

std::uint64_t fnv1a(const std::uint8_t* p, std::size_t n) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

std::string baseName(const std::string& path) { return narrow(std::filesystem::path(widen(path)).filename().wstring()); }

}  // namespace

bool supportedType(GgmlType t) {
    switch (t) {
        case GgmlType::q8_0:
        case GgmlType::iq4_nl:
        case GgmlType::q4_0:
        case GgmlType::f16:
        case GgmlType::bf16:
        case GgmlType::f32: return true;
        default: return false;
    }
}

bool fourBit(GgmlType t) { return t == GgmlType::iq4_nl || t == GgmlType::q4_0; }

void decodeRow(GgmlType t, const std::uint8_t* src, std::uint64_t dim, float* dst) {
    switch (t) {
        case GgmlType::q8_0:  // ggml-quants.c:556 dequantize_row_q8_0: {fp16 d, int8 qs[32]}, y = qs * d
            for (std::uint64_t b = 0; b < dim / 32; ++b, src += 34) {
                const float d = halfToFloat(le16(src));
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = static_cast<float>(static_cast<std::int8_t>(src[2 + j])) * d;
            }
            return;
        case GgmlType::iq4_nl:  // ggml-quants.c:2741 dequantize_row_iq4_nl: {fp16 d, qs[16]}, low nibbles 0..15, high 16..31
            for (std::uint64_t b = 0; b < dim / 32; ++b, src += 18) {
                const float d = halfToFloat(le16(src));
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j] = d * static_cast<float>(kValuesIq4nl[src[2 + j] & 0xf]);
                    dst[b * 32 + j + 16] = d * static_cast<float>(kValuesIq4nl[src[2 + j] >> 4]);
                }
            }
            return;
        case GgmlType::q4_0:  // ggml-quants.c dequantize_row_q4_0: {fp16 d, qs[16]}, (nibble - 8) * d, same nibble order
            for (std::uint64_t b = 0; b < dim / 32; ++b, src += 18) {
                const float d = halfToFloat(le16(src));
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j] = static_cast<float>((src[2 + j] & 0xf) - 8) * d;
                    dst[b * 32 + j + 16] = static_cast<float>((src[2 + j] >> 4) - 8) * d;
                }
            }
            return;
        case GgmlType::f16:
            for (std::uint64_t i = 0; i < dim; ++i) dst[i] = halfToFloat(le16(src + 2 * i));
            return;
        case GgmlType::bf16:
            for (std::uint64_t i = 0; i < dim; ++i) {
                const std::uint32_t u = static_cast<std::uint32_t>(le16(src + 2 * i)) << 16;
                std::memcpy(dst + i, &u, 4);
            }
            return;
        case GgmlType::f32: std::memcpy(dst, src, dim * 4); return;
        default:
            throw Error(Error::Kind::bad_file,
                        std::format("n-gram table type {} is not supported (Q8_0, IQ4_NL, Q4_0, F16, BF16, F32)", gguf::typeName(t)));
    }
}

Table Table::open(const std::string& path, const HashParams& expect) {
    expect.validate();
    Table tb;
    tb.file_ = gguf::File::open(path);
    const gguf::File& f = tb.file_;
    const std::string where = std::format("n-gram table {}", path);
    // llama.cpp is_ple_only (llama-model-loader.cpp:647-649): exactly one tensor, per_layer_token_embd.weight
    if (f.tensors().size() != 1 || f.tensors()[0].name != kTensorName)
        throw Error(Error::Kind::bad_file, std::format("{}: not an n-gram table file (want exactly one tensor {}, found {} tensor(s){}{})", where,
                                                       kTensorName, f.tensors().size(), f.tensors().empty() ? "" : ", first ",
                                                       f.tensors().empty() ? std::string_view() : f.tensors()[0].name));
    const gguf::TensorInfo& t = f.tensors()[0];
    // the llama.cpp / unsloth shard form: the table is the last shard (split.no = count - 1, 0-based)
    if (f.has("split.no") || f.has("split.count")) {
        const std::uint64_t no = f.getUintOr("split.no", ~0ull), count = f.getUintOr("split.count", 0);
        if (count < 2 || no != count - 1)
            throw Error(Error::Kind::bad_file, std::format("{}: split {} of {} is not an n-gram table shard (the table is the last shard, "
                                                           "e.g. -00002-of-00002.gguf; the first shard is the model)",
                                                           where, no == ~0ull ? 0 : no + 1, count));
        tb.info_.split_form = true;
    }
    if (!supportedType(t.type))
        throw Error(Error::Kind::bad_file, std::format("{}: tensor type {} is not supported (Q8_0, IQ4_NL, Q4_0, F16, BF16, F32)", where,
                                                       gguf::typeName(t.type)));
    if (t.n_dims != 2 || t.ne[0] != expect.dim)
        throw Error(Error::Kind::bad_file, std::format("{}: rows are {} wide, the model's PLE rows are {} wide", where, t.ne[0], expect.dim));
    if (t.ne[1] < expect.rowsNeeded() || t.ne[1] > 0xffffffffull)
        throw Error(Error::Kind::bad_file, std::format("{}: {} rows, the model's n-gram heads need {}", where, t.ne[1], expect.rowsNeeded()));
    // the file's own ple.* keys (llama.cpp --ple-only keeps them) must be the model's: table and hash constants belong together
    if (const std::string_view arch = f.getStringOr("general.architecture", ""); !arch.empty()) {
        const std::string a(arch);
        auto differ = [&](const char* what) {
            throw Error(Error::Kind::params_differ, std::format("{}: its {}.ple.{} differs from the model's (a table of another model)", where, a, what));
        };
        auto arr = [&](const char* key, std::uint32_t n, auto get) {
            const std::string k = a + ".ple." + key;
            if (!f.has(k)) return;
            const std::vector<std::int64_t> v = f.intArray(k);
            if (v.size() != n) differ(key);
            for (std::uint32_t i = 0; i < n; ++i)
                if (static_cast<std::uint64_t>(v[i]) != get(i)) differ(key);
        };
        auto one = [&](const char* key, std::uint64_t want) {
            const std::string k = a + ".ple." + key;
            if (f.has(k) && f.getUint(k) != want) differ(key);
        };
        one("ngram_size", expect.ngram);
        one("heads_per_ngram", expect.heads_per_ngram);
        one("eos_token_id", expect.eos);
        arr("layer_multipliers", expect.ngram, [&](std::uint32_t i) { return expect.mult[i]; });
        arr("head_offsets", expect.heads(), [&](std::uint32_t i) { return std::uint64_t{expect.off[i]}; });
        arr("head_vocab_sizes", expect.heads(), [&](std::uint32_t i) { return std::uint64_t{expect.vocab[i]}; });
    }
    const std::span<const std::uint8_t> data = f.tensorData(t);  // bounds-checked by the reader
    TableInfo& in = tb.info_;
    in.path = path;
    in.base = baseName(path);
    in.type = t.type;
    in.dim = t.ne[0];
    in.rows = t.ne[1];
    in.row_bytes = t.rowBytes();
    in.file_bytes = f.fileSize();
    in.header_hash = fnv1a(data.data() - f.absOffset(t), static_cast<std::size_t>(f.dataOffset()));
    tb.data_ = data.data();
    return tb;
}

std::span<const std::uint8_t> Table::rowBytes(std::uint32_t row) const {
    if (row >= info_.rows) throw Error(Error::Kind::bad_file, std::format("n-gram row {} is past the table ({} rows)", row, info_.rows));
    return {data_ + static_cast<std::uint64_t>(row) * info_.row_bytes, static_cast<std::size_t>(info_.row_bytes)};
}

void Table::prefetch(std::span<const std::uint32_t> rows) const {
    std::vector<platform::sys::MemRange> r;
    r.reserve(rows.size());
    for (std::uint32_t x : rows)
        if (x < info_.rows) r.push_back({data_ + static_cast<std::uint64_t>(x) * info_.row_bytes, static_cast<std::size_t>(info_.row_bytes)});
    platform::sys::prefetch(r);
}

void Table::fetch(std::span<const std::uint32_t> rows, std::span<float> out) const {
    if (out.size() < rows.size() * info_.dim)
        throw std::invalid_argument(std::format("n-gram fetch: {} floats for {} rows of {}", out.size(), rows.size(), info_.dim));
    for (std::size_t k = 0; k < rows.size(); ++k) decodeRow(info_.type, rowBytes(rows[k]).data(), info_.dim, out.data() + k * info_.dim);
}

void Table::fetchParallel(std::span<const std::uint32_t> rows, std::span<float> out, std::uint32_t parts) const {
    if (out.size() < rows.size() * info_.dim)
        throw std::invalid_argument(std::format("n-gram fetch: {} floats for {} rows of {}", out.size(), rows.size(), info_.dim));
    if (parts <= 1 || rows.size() < parts) {
        prefetch(rows);
        fetch(rows, out);
        return;
    }
    const std::size_t n = rows.size(), dim = static_cast<std::size_t>(info_.dim);
    platform::sys::parallelFor(parts, [&](std::size_t k) {
        const std::size_t r0 = n * k / parts, r1 = n * (k + 1) / parts;
        const std::span<const std::uint32_t> part = rows.subspan(r0, r1 - r0);
        prefetch(part);
        fetch(part, out.subspan(r0 * dim, (r1 - r0) * dim));
    });
}

std::uint32_t parseThreads(const std::optional<std::string>& v) {
    if (!v || v->empty()) return kDefaultPleThreads;
    std::uint32_t x = 0;
    for (char c : *v) {
        if (c < '0' || c > '9') return kDefaultPleThreads;
        x = x * 10 + static_cast<std::uint32_t>(c - '0');
        if (x > 64) return 64u;
    }
    return x == 0 ? kDefaultPleThreads : x;
}

std::string identity(const TableInfo& t) {
    return std::format("{} bytes {} type {} rows {} hdr {:016x}", t.base, t.file_bytes, gguf::typeName(t.type), t.rows, t.header_hash);
}

Choice choose(numerics::NgramPrec want, const Files& f) {
    using P = numerics::NgramPrec;
    if (want == P::q4) {
        if (!f.q4.empty()) return {f.q4, P::q4, {}};
        if (!f.q8.empty()) return {f.q8, P::q8, std::format("n-gram: no 4-bit table given (--ngram-fast), fast mode reads the Q8_0 table {}", f.q8)};
        throw Error(Error::Kind::no_file, "this model needs its n-gram table file: give --ngram FILE (the Q8_0 table; --ngram-fast FILE adds the 4-bit table for --fast)");
    }
    if (!f.q8.empty()) return {f.q8, P::q8, {}};
    if (!f.q4.empty())
        throw Error(Error::Kind::q8_missing,
                    std::format("precise and balance modes need the Q8_0 n-gram table (--ngram FILE); only the 4-bit table was given "
                                "(--ngram-fast {}), which only --fast reads",
                                f.q4));
    throw Error(Error::Kind::no_file, "this model needs its n-gram table file: give --ngram FILE (the Q8_0 table)");
}

numerics::NgramPrec wantOf(const numerics::Plan& p) {
    return p.items[static_cast<std::size_t>(numerics::Item::ngram4)].requested ? numerics::NgramPrec::q4 : numerics::NgramPrec::q8;
}

void checkPrecision(const Choice& c, const TableInfo& t) {
    const bool four = fourBit(t.type);
    if (c.prec == numerics::NgramPrec::q4 && !four)
        throw Error(Error::Kind::wrong_precision, std::format("--ngram-fast {}: a {} table, not a 4-bit one (IQ4_NL / Q4_0)", c.path, gguf::typeName(t.type)));
    if (c.prec == numerics::NgramPrec::q8 && four)
        throw Error(Error::Kind::wrong_precision,
                    std::format("--ngram {}: a 4-bit {} table; precise and balance need the Q8_0 table (give the 4-bit one as --ngram-fast)", c.path,
                                gguf::typeName(t.type)));
}

}  // namespace whirl::ngram
