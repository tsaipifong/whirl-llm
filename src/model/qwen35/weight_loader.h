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
#include <span>
#include <string>
#include <utility>
#include <vector>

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

// v0252-qwen4-fastdmx (PLAN V1-174): what a fast load with WHIRL_FASTDMX on does with one matrix that goes through
// WeightLoader::mat(): requantize it to MXFP4 (convert) or keep it as in the file, and why. Pure (name, file type, row
// length, whether the code object has an MXFP4 kernel for every op that reads a dense matrix), so the tests can run it over
// a checkpoint's tensor list without a GPU. The dense set: attention q / k / v / o (merged attn_qkv too) and the indexer
// projections, DeltaNet in / out projections (attn_qkv_gate / attn_qkv / attn_gate / ssm_out), the shared expert (and a dense
// FFN), the hyper-connection mixers' down / inject / up (trunk, head output_hc_*, MTP nextn.hc_head_*), the PLE key / value
// and the MTP eh_proj. Kept: token_embd / output (the LM head and the embedding stay 8-bit, as llama.cpp's and ik_llama.cpp's
// 4-bit mixes keep them at 6-8 bits), ssm_beta_alpha / ssm_beta / ssm_alpha (read directly by the fused DeltaNet gate kernels
// gdn_ab* / gdn_abconv*, whose MXFP4 twins are not guaranteed in every object; 4 MB), routed experts (WHIRL_FAST_EXPMX).
enum class DenseMx : std::uint8_t { convert, not_dense, not_q8_0, row_len, no_kernel };
DenseMx denseMxDecide(const std::string& name, GgmlType ty, std::uint64_t ne0, bool mx_kernels);
const char* denseMxReason(DenseMx d);
// "blk.12.attn_q.weight" -> "attn_q.weight" (the per-layer group of the load log line)
std::string denseMxGroup(const std::string& name);
// v0252-qwen4-fastdmx round 2: the device bytes the MXFP4 copies of a fast WHIRL_FASTDMX load add (Model::load's fit check):
// per tensor that denseMxDecide converts, rows x mxShadowRowBytes(ne0) plus one reference exponent byte per row
std::uint64_t denseMxCopyBytes(std::span<const gguf::TensorInfo> tensors, bool mx_kernels);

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
    // v0252-qwen4-fastdmx (PLAN V1-174) round 2: when on, mat() loads a dense Q8_0 matrix (denseMxDecide == convert) as in
    // the file AND its MXFP4 requant (uploadQ80AsMx) as the matrix's copy Mat::sx / sx_ref (+ the MXFP4 bytes of VRAM); set by Model::load from numerics::fastDenseMx (fast mode, qwen4exp, WHIRL_FASTDMX / the card's
    // device::Profile::fast_dmx). Off: every tensor as in the file. denseMxStats: converted tensors (as ExpertMxStats) and
    // per tensor group (denseMxGroup) the converted / kept Q8_0 counts and file bytes, for the one load log line.
    void setDenseMx(bool on) { dmx_ = on; }
    struct DenseMxGroup {
        std::uint32_t n = 0;
        std::uint64_t bytes = 0;
        DenseMx why = DenseMx::convert;
    };
    struct DenseMxStats {
        ExpertMxStats conv;
        std::vector<std::pair<std::string, DenseMxGroup>> groups;  // first-seen order; why == convert: converted
    };
    const DenseMxStats& denseMxStats() const { return dmx_stats_; }
    // the code object has an MXFP4 kernel for every op that reads a dense matrix: one-token GEMV (gemv1, gemvq), the
    // multi-token verify / draft GEMVs (gemvq_nt 2..16) and the prefill GEMM's dequant (dequant_f16)
    bool denseMxKernels() const;
    // A Q8_0 tensor requantized on the host to GGUF MXFP4 (kernels::quantizeQ80RowMxfp4, ggml's rounding), then repacked
    // exactly as uploadMx does (kernels::repackMxfp4Row: layout, per-row reference exponent, fold count).
    // st: nullptr = expertMxStats; count_tensor false: a dense MXFP4 copy (v0252-qwen4-fastdmx round 2), not a tensor of its own
    DevPtr uploadQ80AsMx(const gguf::TensorInfo& t, DevPtr* ref_out, ExpertMxStats* st = nullptr, bool count_tensor = true);
    // the same requant into existing device memory: dst (rows x MXFP4 row bytes) and ref_dst (one byte per row)
    void uploadQ80AsMxTo(const gguf::TensorInfo& t, DevPtr dst, DevPtr ref_dst, ExpertMxStats* st, bool count_tensor);
    // v0252-qwen4-fastdmx2 (PLAN V1-174 round 3): with setDenseMx on, mat() does not upload a dense matrix's MXFP4 copy; it
    // gives the Mat placeholder addresses (k_dmx_tag | offset in the copies' block, k_dmx_ref_tag | offset among the reference
    // bytes; rowView / rowsContiguous work on them unchanged) and lists the tensor. finishDenseMx, called once after the last
    // weight (Model::load: after the MTP block, before the state / scratch / KV buffers), makes ONE allocation for every copy
    // (each copy 256-byte aligned, then every copy's reference bytes), requantizes and uploads them back to back, and patches
    // sx / sx_ref of every Mat of w (forEachMat). So the Q8_0 weights get the same allocations in the same order as with the
    // switch off and the copies sit after all of them. Throws ModelError("DenseMxCopy") when a listed copy is referred to by
    // no Mat (a Mat field forEachMat does not know). A no-op when nothing is listed.
    void finishDenseMx();
    static constexpr DevPtr k_dmx_tag = DevPtr(1) << 63, k_dmx_ref_tag = DevPtr(1) << 62;
    static constexpr DevPtr k_dmx_off_mask = (DevPtr(1) << 62) - 1;
    // the device bytes of the copies' block (0 before finishDenseMx / when off); its base
    std::uint64_t denseMxBlockBytes() const { return dmx_block_bytes_; }
    DevPtr denseMxBlock() const { return dmx_block_; }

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
    bool dmx_ = false;  // v0252-qwen4-fastdmx
    DenseMxStats dmx_stats_;
    // v0252-qwen4-fastdmx2: the copies mat() listed (tensor, offset of its rows / of its reference bytes in the block)
    struct DmxPending {
        const gguf::TensorInfo* t;
        std::uint64_t off, ref_off;
    };
    std::vector<DmxPending> dmx_pending_;
    std::uint64_t dmx_copy_bytes_ = 0, dmx_ref_bytes_ = 0, dmx_block_bytes_ = 0;
    DevPtr dmx_block_ = 0;
    void denseMxNote(const std::string& name, const gguf::TensorInfo& t, DenseMx why);
};

}  // namespace whirl::qwen35
