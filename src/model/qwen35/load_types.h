// qwen35 load types (arch025-lane2 N9 S2c): what WeightLoader (weight_loader.h) fills besides qwen35::Weights - the
// DFlash2 drafter's config and weights (DFlashConfig, DFlashLayerW, DFlashW) and the load statistics (LoadStats).
// Moved verbatim from include/whirl/model.h, which includes this header where the DFlash2 types used to be, so
// weight_loader.h no longer includes the Model class.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "model/qwen35/weights.h"  // Mat, DevPtr
#include "whirl/gguf.h"
#include "whirl/model_types.h"     // Config

#include <cstdint>
#include <string>
#include <vector>

namespace whirl::qwen35 {

// ---- DFlash2 block-diffusion drafter (arch "dflash"; z-lab DFlash2, llama.cpp names):
// loaded next to the target (WHIRL_DRAFT_MODEL), drafts with `--draft dflash`.
// Most drafter layers accepted (FR-DFL P2-1; the official DFlash2 drafters have 5).
inline constexpr std::uint32_t kDFlashMaxLayers = 64;
struct DFlashConfig {
    std::uint32_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0;
    std::uint32_t block = 0, conv_k = 0, conv_group = 0, sel_rank = 0, sel_topk = 0, window = 0;
    std::uint32_t mask_id = 0;
    float rope_base = 0, eps = 0;
    // target layer ids, llama.cpp convention: id il = the input of target layer il
    // (= the output of layer il - 1; HF layers 5/19/33/47/61 -> 6/20/34/48/62)
    std::vector<std::uint32_t> target_layers;
    static DFlashConfig fromGguf(const gguf::File& f);
    // Throws ModelError unless it fits the target (hidden size, layer ids, vocabulary, tensors).
    void validate(const Config& target, const gguf::File& f) const;
};

struct DFlashLayerW {
    DevPtr attn_norm = 0, ffn_norm = 0, q_norm = 0, k_norm = 0;
    Mat q, k, v, o, gate, up, down;
    Mat attn_conv_proj, ffn_conv_proj;  // dynamic-convolution kernel projections
    DevPtr attn_conv_base = 0, ffn_conv_base = 0;  // [2][K][n_embd] f32 static kernels
};

struct DFlashW {
    DFlashConfig cfg;
    Mat fc;                     // [n_embd, n_target_layers * n_embd]
    DevPtr enc_norm = 0;        // enc.output_norm (after fc)
    DevPtr out_norm = 0;        // output_norm (decoder)
    Mat sel_prev, sel_next;     // selector codebooks [n_vocab, rank]
    Mat sel_hidden;             // [rank, n_embd]
    std::vector<DFlashLayerW> layers;
    std::uint64_t bytes = 0;    // weights in VRAM
};

// ---- DSpine drafter (arch "dspine"; tencent/Qwen3.8-27B-DSpine-b16 converted by tools/dspine/convert_dspine.py,
// v0252-dspine PLAN V1-151; Apache-2.0 source tencent/dspine dspine_mlx). A DFlash-style block drafter without the
// DFlash2 convolution / selector: plain Qwen3 layers with block-causal attention, a "spine" bridge write after every
// layer (read R_l [code_size x n_embd], shared gate / predecessor gate / value [rank x code_size], write W_l
// [n_embd x rank]) and a refinement tail over the codebook [n_vocab x code_size]. Part 1 (this build): config,
// tensor validation and the weight binding; the forward (bridge kernels, refinement, Model::dspineDraft) is parts
// 2 / 3, so the drafter is recognised and refused with kDSpineForwardMissing (progress/dspine.PORT_SPEC.md 3.2).
inline constexpr std::uint32_t kDSpineVersion = 1;  // the checkpoint version scalars WHIRL implements
inline constexpr const char* kDSpineForwardMissing =
    "DSpine drafter (arch dspine) recognised and its tensors fit this target, but this build has no DSpine forward yet "
    "(missing: the spine bridge kernels dspine_read / dspine_message / dspine_finish, the refinement tail and "
    "Model::dspineDraft; PLAN V1-151 parts 2-3)";
struct DSpineConfig {
    std::uint32_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0;
    std::uint32_t block = 0, window = 0, mask_id = 0;
    std::uint32_t code_size = 0, rank = 0, head_topk = 0, block_causal = 0;
    float rope_base = 0, eps = 0, spine_eps = 0;
    // dspine.{draft_block_causal,last_write_refine,independent_write,terminal_disabled}_version (must be kDSpineVersion)
    std::uint32_t versions[4] = {0, 0, 0, 0};
    // target layer ids in WHIRL's convention (id il = the input of target layer il; the converter shifts the
    // checkpoint's HF ids [1,16,31,46,61] by +1 -> [2,17,32,47,62])
    std::vector<std::uint32_t> target_layers;
    static constexpr const char* kVersionKeys[4] = {"draft_block_causal_version", "last_write_refine_version",
                                                    "independent_write_version", "terminal_disabled_version"};
    // Throws ModelError UnsupportedArch (general.architecture != dspine) / MissingKey.
    static DSpineConfig fromGguf(const gguf::File& f);
    // Throws ModelError DraftModelMismatch unless it fits the target and every tensor has the shape / type the
    // metadata gives (the complete tensor set: no missing, extra or DFlash2 tensor).
    void validate(const Config& target, const gguf::File& f) const;
};

// general.architecture of a drafter GGUF ("" when absent): Model::loadDrafter / dflashIncompatible dispatch on it.
std::string drafterArch(const gguf::File& f);

struct DSpineLayerW {
    DevPtr attn_norm = 0, ffn_norm = 0, q_norm = 0, k_norm = 0;
    Mat q, k, v, o, gate, up, down;
    Mat read;   // blk.l.spine_read  [code_size rows x n_embd]  (R_l)
    Mat write;  // blk.l.spine_write [n_embd rows x rank]       (W_l)
};

struct DSpineW {
    DSpineConfig cfg;
    Mat fc;                 // [n_embd, n_target_layers * n_embd]
    DevPtr enc_norm = 0;    // enc.output_norm (after fc)
    DevPtr out_norm = 0;    // output_norm (the last bridge write's next norm)
    Mat gate_pack;          // [3 rank rows x code_size]: spine.gate_q rows, spine.gate_p rows, spine.prev rows (one allocation)
    DevPtr gate_bias = 0;   // spine.gate_q.bias [rank] f32
    Mat codebook;           // spine.codebook [n_vocab rows x code_size] (read by rows, f32 / f16 / Q8_0)
    std::vector<DSpineLayerW> layers;
    std::uint64_t bytes = 0;
};

struct LoadStats {
    std::uint64_t bytes = 0;
    std::uint32_t tensors = 0;
    // GDN layers whose ssm_beta / ssm_alpha were loaded into one block (beta rows then alpha rows)
    std::uint32_t gdn_ba_contig = 0;
    double ms = 0;
};

}  // namespace whirl::qwen35
