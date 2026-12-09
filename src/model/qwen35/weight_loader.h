// qwen35 weight binding (arch025-M1, R-8a): reads GGUF tensors into device memory and binds them to the fields of
// qwen35::Weights / DFlashW, with the type / kernel / shape checks and their error messages. Moved from
// src/model/loader.cpp (Reader, struct Loader and the weight part of Model::load / Model::loadDrafter).
// SPDX-License-Identifier: Apache-2.0
//
// The device side is injected (Device): Model::load passes its allocation ledger (Model::alloc), hip::upload and
// device::hipBackend() for pinned host memory, so the allocation calls keep their order and sizes (invariant I2);
// tests/model passes host memory and a NullBackend, so the whole binding runs on the CPU.

#pragma once

// arch025-lane2 N9 S2c: the model lower types only (no whirl/model.h): ModelError, LoadStats / DFlash*, Weights / Mat,
// Config, the kernel table and the pinned-memory backend.
#include "device/backend.h"
#include "device/handles.h"
#include "model/qwen35/load_types.h"
#include "model/qwen35/model_error.h"
#include "model/qwen35/weights.h"
#include "whirl/gguf.h"
#include "whirl/kernels_abi.h"
#include "whirl/model_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace whirl::qwen35 {

// Positional reads of the model file (plain buffered reads beat page-faulting
// a 16 GB mapping into pinned staging).
class Reader {
public:
    explicit Reader(const std::string& path);
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    void read(void* dst, std::size_t n, std::uint64_t off);

private:
    std::FILE* f_ = nullptr;
};

class WeightLoader {
public:
    struct Device {
        std::function<DevPtr(std::uint64_t)> alloc;                      // one device allocation of exactly these bytes
        std::function<void(DevPtr, const void*, std::size_t)> upload;    // host -> device copy
        device::Backend* pinned = nullptr;                                // owner of matHost's pinned buffers
    };

    // Opens f.path() (ModelError("OpenFailed")). staging: a pinned host buffer of staging_len bytes the reads go
    // through. Counts into w.type_bytes / w.mx_fold_lossy and stats (bytes, tensors, gdn_ba_contig).
    WeightLoader(const gguf::File& f, const Config& cfg, const kernels::KernelTable& k, Weights& w, LoadStats& stats, Device dev,
                 std::uint8_t* staging, std::size_t staging_len);

    static std::string bn(std::uint32_t l, const char* suffix) { return "blk." + std::to_string(l) + "." + suffix; }

    // ---- one tensor
    DevPtr upload(const gguf::TensorInfo& t);
    // Reads tensor t into the existing device buffer dst (t.nbytes() bytes).
    void uploadTo(const gguf::TensorInfo& t, DevPtr dst);
    // Like mat(), but the data stays in pinned host memory (device-accessible).
    Mat matHost(const char* name, device::PinnedBuf* keep);
    // MXFP4: file blocks (e, qs[16]) x 32 values -> per 256 values e[8] then
    // qs[8][16] (same byte count), plus each row's reference exponent (its
    // largest block exponent) for the fp8 prefill GEMM.
    DevPtr uploadMx(const gguf::TensorInfo& t, DevPtr* ref_out);
    // v0252-qwen4-qsa (V1-159): a BF16 tensor widened to F32 (whirl/bf16.h, exact) into a new allocation of 2x its bytes.
    // mat() takes this for BF16 matrices (the Mat says f32, row_bytes = ncols * 4), vec() for BF16 vectors.
    DevPtr uploadBf16(const gguf::TensorInfo& t);
    Mat mat(const std::string& name);
    // Two matrices with the same row layout in one allocation: a's rows, then
    // b's (a.ptr / b.ptr point at the two parts; bytes are unchanged, so a GEMV
    // on either reads exactly what mat() would give). Falls back to two mat()
    // loads unless the types / ncols / row_bytes match, the type is not MXFP4
    // (repacked + per-row refs) and b's start stays 256-byte aligned.
    std::pair<Mat, Mat> matPair(const std::string& na, const std::string& nb, bool* contig);
    DevPtr vec(const std::string& name);
    // Routed experts of block il (qwen35moe).
    MoeW moe(std::uint32_t il);
    // v0252-qwen4-fastmx (PLAN V1-169): when on, moe() loads a Q8_0 routed-expert tensor as MXFP4 (uploadQ80AsMx); set by
    // Model::load from numerics::fastExpertMx (fast mode, WHIRL_FAST_EXPMX not "0"). Off: every tensor as in the file.
    void setExpertMx(bool on) { expmx_ = on; }
    // what the requant did: tensors converted, their file (Q8_0) bytes, the MXFP4 bytes uploaded, host time in ms
    struct ExpertMxStats {
        std::uint32_t tensors = 0;
        std::uint64_t src_bytes = 0, mx_bytes = 0;
        double ms = 0;
    };
    const ExpertMxStats& expertMxStats() const { return expmx_stats_; }
    // A Q8_0 tensor requantized on the host to GGUF MXFP4 (kernels::quantizeQ80RowMxfp4, ggml's rounding), then repacked
    // exactly as uploadMx does (kernels::repackMxfp4Row: layout, per-row reference exponent, fold count).
    DevPtr uploadQ80AsMx(const gguf::TensorInfo& t, DevPtr* ref_out);

    // ---- the bindings of Model::load, in its upload order
    // token_embd (pinned host memory when embd_on_host and allowed), output (else tied to token_embd), output_norm
    void embeddings(bool embd_on_host);
    // trunk layer il's weights into w.layers[il] (the caller allocates a DeltaNet layer's state afterwards)
    void layer(std::uint32_t il);
    // the nextn block (block n_layer); the caller decides whether the model has one
    std::optional<MtpW> mtpBlock();
    // v0252-qwen4-hc (qwen4exp): one hyper-connection mixer from <prefix>_norm / _down_inject (or _down + _inject) / _up
    // .weight (prefix e.g. "blk.3.hc_attn", "output_hc", "blk.40.nextn.hc_head"; with_inject false: the head mixers)
    HcMixW hcMixer(const std::string& prefix, bool with_inject);
    // every trunk layer's two mixers into w.hc_layers and the head mixer into w.hc_head (not called by Model::load yet: it
    // refuses qwen4exp until attention / PLE / BF16 loading are in, progress\v0252-qwen4-hc.HANDOFF.md)
    void hcTrunk();
    // v0252-qwen4-ple: the PLE block of layer cfg.q4.ple_layer into w.ple (nothing when !cfg.q4.ple; not called by Model::load
    // yet, like hcTrunk)
    void pleBlock();
    // v0252-qwen4-qsa (qwen4exp): the lightning indexer of every attention layer (blk.N.indexer.q_proj / k_proj / q_norm /
    // k_norm .weight; BF16 projections widened to F32) into w.qsa_layers[N] (other layers stay unbound). Not called by
    // Model::load yet (it refuses qwen4exp until the PLE forward is in; progress\v0252-qwen4-qsa.HANDOFF.md).
    void qsaTrunk();
    // ---- Model::loadDrafter: the DFlash2 drafter's tensors (cfg = the drafter's config, validated)
    std::unique_ptr<DFlashW> dflash(const DFlashConfig& dc);

private:
    const gguf::File& f_;
    const Config& cfg_;
    const kernels::KernelTable& k_;  // = qwen35::Kernels (model.h)
    Weights& w_;
    LoadStats& stats_;
    Device dev_;
    Reader file_;
    std::uint8_t* staging_;
    std::size_t staging_len_;
    bool expmx_ = false;
    ExpertMxStats expmx_stats_;
};

}  // namespace whirl::qwen35
