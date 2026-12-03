#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tencent/Qwen3.8-27B-DSpine-b16 (safetensors) -> GGUF arch "dspine" for WHIRL (PLAN V1-151 unit U1).

Specification: progress/dspine.PORT_SPEC.md section 4 (names, metadata keys, types) in the records tree. Tensor
semantics: tencent/dspine dspine_mlx (Apache-2.0): model.py:177-180, 325-358 (names, version scalars), bridge.py:35-77
(bridge tensors, out.weight must be zero), config.py:88-231 (the config rules checked below). The checkpoint is read by
header parsing + numpy memmap only (no pickle, nothing executed from the model folder); run with python -I.

Rules:
  - arch `dspine`; target layer ids written in WHIRL's +1 convention (HF [1,16,31,46,61] -> [2,17,32,47,62]: WHIRL
    captures the INPUT of layer il = the output of HF layer il-1, src/model/qwen35/load_types.h);
  - backbone (fc + the decoder layers' matrices) Q8_0 (--backbone q8_0, option Q1, default) or f16 (--backbone f16,
    option Q2); bridge matrices and the codebook f16; norms and the gate bias f32;
  - BF16 -> F16 refuses any finite value above 65504 (overflow) and counts the non-zero values below 2^-14 (F16
    subnormal range: precision loss, reported, not refused);
  - selected_prefix_bridge.out.weight must be all zero and is dropped; the four version scalars must be 1 and become
    GGUF keys dspine.<name>;
  - per-layer bridge tensors split: early_read_weights[l] (l < L-1) / read_weight (l = L-1) -> blk.l.spine_read.weight,
    feature_write_weights[l] -> blk.l.spine_write.weight;
  - config: DSpineDraftModel, draft_block_causal, serial decode, independent writes after every layer, no terminal
    write, refinement = serial_table redoing only the last write, head_topk a power of two in [2, 64].

Usage: python -I convert_dspine.py DRAFTER_DIR OUT.gguf [--backbone q8_0|f16] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

F16_MAX = 65504.0
F16_MIN_NORMAL = 2.0 ** -14
SCALARS = ["draft_block_causal_version", "last_write_refine_version",
           "selected_prefix_bridge.independent_write_version", "selected_prefix_bridge.terminal_disabled_version"]


class ConvertError(Exception):
    pass


def read_header(path: Path):
    with open(path, "rb") as fp:
        (n,) = struct.unpack("<Q", fp.read(8))
        if n > 64 << 20:
            raise ConvertError("implausible safetensors header")
        hdr = json.loads(fp.read(n).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


class Checkpoint:
    def __init__(self, path: Path):
        self.hdr, self.base = read_header(path)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.pre = "model." if any(k.startswith("model.") for k in self.hdr) else ""

    def info(self, name):
        return self.hdr[self.pre + name]

    def raw(self, name) -> np.ndarray:
        h = self.info(name)
        a, b = h["data_offsets"]
        dt = {"BF16": np.uint16, "I64": np.int64, "I32": np.int32, "F32": np.float32, "F16": np.float16}[h["dtype"]]
        return self.mm[self.base + a:self.base + b].view(dt).reshape(h["shape"] if h["shape"] else ())

    def f32(self, name) -> np.ndarray:
        h = self.info(name)
        r = self.raw(name)
        if h["dtype"] == "BF16":
            return (r.astype(np.uint32) << 16).view(np.float32)
        return r.astype(np.float32)


def check_config(cfg: dict):
    """The DSpine variant WHIRL implements (MLX-config rules); raises ConvertError naming the key."""
    def need(ok, what):
        if not ok:
            raise ConvertError(f"unsupported DSpine config: {what}")
    need(cfg.get("architectures") == ["DSpineDraftModel"], f"architectures {cfg.get('architectures')} (DSpineDraftModel expected)")
    dc = cfg.get("dflash_config") or {}
    L = cfg["num_hidden_layers"]
    need(dc.get("draft_block_causal") is True, "dflash_config.draft_block_causal must be true")
    need(dc.get("selected_prefix_decode_mode") == "serial", f"selected_prefix_decode_mode {dc.get('selected_prefix_decode_mode')!r} (serial)")
    need(dc.get("selected_prefix_feature_write_mode") == "independent",
         f"selected_prefix_feature_write_mode {dc.get('selected_prefix_feature_write_mode')!r} (independent)")
    need(dc.get("selected_prefix_feature_writes", True) is True, "selected_prefix_feature_writes must be true")
    need(list(dc.get("selected_prefix_feature_layers", [])) == list(range(1, L + 1)),
         f"selected_prefix_feature_layers {dc.get('selected_prefix_feature_layers')} (every layer 1..{L})")
    need(not dc.get("selected_prefix_terminal", False), "selected_prefix_terminal must be false")
    for k in ("conv_kernel_size", "conv_group_size"):
        need(int(dc.get(k, 0) or 0) == 0 and int(cfg.get(k, 0) or 0) == 0, f"{k} must be 0 (no convolution)")
    need(not any(k.startswith("selector_") for k in list(dc) + list(cfg)), "selector_* keys (DFlash2 candidate selector)")
    sp = cfg.get("code_bridge_second_pass") or {}
    need(sp.get("mode") == "serial_table", f"code_bridge_second_pass.mode {sp.get('mode')!r} (serial_table)")
    need(sp.get("first_exact") == L - 1, f"code_bridge_second_pass.first_exact {sp.get('first_exact')} (= num_hidden_layers - 1 = {L - 1})")
    k = sp.get("head_topk")
    need(isinstance(k, int) and 2 <= k <= 64 and k & (k - 1) == 0, f"code_bridge_second_pass.head_topk {k} (power of two in [2, 64])")
    tl = dc.get("target_layer_ids") or []
    need(len(tl) > 0 and all(isinstance(x, int) and x >= 0 for x in tl), f"target_layer_ids {tl}")


def plan(ck: Checkpoint, cfg: dict, backbone: str):
    """[(gguf_name, source_name, index_or_None, kind)], kind in {q8_0, f16, f32}; tensor set and shapes checked."""
    L = cfg["num_hidden_layers"]
    H, F, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    br = cfg["dflash_config"]["selected_prefix_code_bridge"]
    C, Rk = br["code_size"], br["rank"]
    QW, KW = cfg["num_attention_heads"] * cfg["head_dim"], cfg["num_key_value_heads"] * cfg["head_dim"]
    Lt = len(cfg["dflash_config"]["target_layer_ids"])
    want = {"fc.weight": [H, Lt * H], "hidden_norm.weight": [H], "norm.weight": [H],
            "selected_prefix_bridge.early_read_weights": [L - 1, C, H], "selected_prefix_bridge.read_weight": [C, H],
            "selected_prefix_bridge.feature_write_weights": [L, H, Rk], "selected_prefix_bridge.codebook": [V, C],
            "selected_prefix_bridge.gate.weight": [Rk, C], "selected_prefix_bridge.gate.bias": [Rk],
            "selected_prefix_bridge.predecessor_gate.weight": [Rk, C], "selected_prefix_bridge.prev.weight": [Rk, C],
            "selected_prefix_bridge.out.weight": [C, Rk]}
    for i in range(L):
        p = f"layers.{i}."
        want.update({p + "input_layernorm.weight": [H], p + "post_attention_layernorm.weight": [H],
                     p + "self_attn.q_proj.weight": [QW, H], p + "self_attn.k_proj.weight": [KW, H],
                     p + "self_attn.v_proj.weight": [KW, H], p + "self_attn.o_proj.weight": [H, QW],
                     p + "self_attn.q_norm.weight": [cfg["head_dim"]], p + "self_attn.k_norm.weight": [cfg["head_dim"]],
                     p + "mlp.gate_proj.weight": [F, H], p + "mlp.up_proj.weight": [F, H], p + "mlp.down_proj.weight": [H, F]})
    names = {k[len(ck.pre):] for k in ck.hdr}
    missing = sorted((set(want) | set(SCALARS)) - names)
    extra = sorted(names - set(want) - set(SCALARS))
    if missing or extra:
        raise ConvertError(f"tensor set mismatch: missing {missing} extra {extra}")
    for n, s in want.items():
        h = ck.info(n)
        if h["shape"] != s or h["dtype"] != "BF16":
            raise ConvertError(f"{n}: {h['dtype']} {h['shape']}, expected BF16 {s}")
    for n in SCALARS:
        h = ck.info(n)
        if h["shape"] not in ([], [1]) or h["dtype"] not in ("I64", "I32"):
            raise ConvertError(f"{n}: {h['dtype']} {h['shape']}, expected an integer scalar")
    bb = "q8_0" if backbone == "q8_0" else "f16"
    if bb == "q8_0" and (H % 32 or F % 32 or QW % 32):
        raise ConvertError("Q8_0 backbone needs every matrix row length to be a multiple of 32")
    out = [("fc.weight", "fc.weight", None, bb), ("enc.output_norm.weight", "hidden_norm.weight", None, "f32"),
           ("output_norm.weight", "norm.weight", None, "f32")]
    m = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
         "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
    for i in range(L):
        p = f"layers.{i}."
        out += [(f"blk.{i}.attn_norm.weight", p + "input_layernorm.weight", None, "f32"),
                (f"blk.{i}.ffn_norm.weight", p + "post_attention_layernorm.weight", None, "f32"),
                (f"blk.{i}.attn_q_norm.weight", p + "self_attn.q_norm.weight", None, "f32"),
                (f"blk.{i}.attn_k_norm.weight", p + "self_attn.k_norm.weight", None, "f32")]
        out += [(f"blk.{i}.{g}.weight", p + s + ".weight", None, bb) for g, s in m.items()]
        rd = ("selected_prefix_bridge.early_read_weights", i) if i < L - 1 else ("selected_prefix_bridge.read_weight", None)
        out += [(f"blk.{i}.spine_read.weight", rd[0], rd[1], "f16"),
                (f"blk.{i}.spine_write.weight", "selected_prefix_bridge.feature_write_weights", i, "f16")]
    b = "selected_prefix_bridge."
    out += [("spine.gate_q.weight", b + "gate.weight", None, "f16"), ("spine.gate_q.bias", b + "gate.bias", None, "f32"),
            ("spine.gate_p.weight", b + "predecessor_gate.weight", None, "f16"),
            ("spine.prev.weight", b + "prev.weight", None, "f16"), ("spine.codebook.weight", b + "codebook", None, "f16")]
    return out


def to_f16(name, x: np.ndarray, stats: dict) -> np.ndarray:
    a = np.abs(x)
    over = int(np.count_nonzero(np.isfinite(x) & (a > F16_MAX)))
    if over:
        raise ConvertError(f"{name}: {over} values overflow F16 (|x| > 65504); refusing")
    stats[name] = int(np.count_nonzero((a > 0) & (a < F16_MIN_NORMAL)))
    return x.astype(np.float16)


def source_array(ck: Checkpoint, src: str, idx) -> np.ndarray:
    x = ck.f32(src)
    if idx is not None:
        x = x[idx]
    return np.ascontiguousarray(x)


def metadata(cfg: dict, vers: dict) -> dict:
    dc = cfg["dflash_config"]
    br = dc["selected_prefix_code_bridge"]
    sp = cfg["code_bridge_second_pass"]
    tl = [int(x) + 1 for x in dc["target_layer_ids"]]  # WHIRL capture = input of layer il = output of HF layer il-1
    meta = {"block_count": cfg["num_hidden_layers"], "embedding_length": cfg["hidden_size"],
            "feed_forward_length": cfg["intermediate_size"], "attention.head_count": cfg["num_attention_heads"],
            "attention.head_count_kv": cfg["num_key_value_heads"], "attention.key_length": cfg["head_dim"],
            "attention.value_length": cfg["head_dim"], "attention.sliding_window": cfg["sliding_window"],
            "rope.freq_base": float(cfg["rope_theta"]), "attention.layer_norm_rms_epsilon": float(cfg["rms_norm_eps"]),
            "block_size": cfg["block_size"], "target_layers": tl, "spine.code_size": br["code_size"],
            "spine.rank": br["rank"], "spine.eps": float(br["eps"]), "spine.head_topk": sp["head_topk"],
            "spine.block_causal": 1}
    for s, v in vers.items():
        meta[s.split(".")[-1]] = v
    return meta


def convert(drafter_dir, out, backbone="q8_0", dry_run=False, log=lambda s: None) -> dict:
    d = Path(drafter_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    check_config(cfg)
    ck = Checkpoint(d / "model.safetensors")
    items = plan(ck, cfg, backbone)
    vers = {s: int(ck.raw(s)) for s in SCALARS}
    bad = {s: v for s, v in vers.items() if v != 1}
    if bad:
        raise ConvertError(f"unsupported version scalars {bad} (WHIRL implements version 1)")
    outw = ck.raw("selected_prefix_bridge.out.weight")
    if np.any(outw & 0x7FFF):
        raise ConvertError("selected_prefix_bridge.out.weight is not all zero (terminal-disabled checkpoint expected)")
    meta = metadata(cfg, vers)
    total = 0
    for g, src, idx, kind in items:
        shp = ck.info(src)["shape"][1:] if idx is not None else ck.info(src)["shape"]
        n = int(np.prod(shp))
        total += {"f32": 4 * n, "f16": 2 * n, "q8_0": n // 32 * 34}[kind]
        log(f"  {g:32s} <- {src}{'' if idx is None else f'[{idx}]':6s} ne {list(reversed(shp))} {kind}")
    summary = {"tensors": len(items), "data_bytes": total, "backbone": backbone, "versions": vers, "subnormal": {},
               "meta": meta}
    if dry_run:
        return summary
    import gguf
    # check every f16 tensor (overflow refusal) BEFORE the output file is created: no half-written GGUF
    sub = summary["subnormal"]
    for g, src, idx, kind in items:
        if kind == "f16":
            x = source_array(ck, src, idx)
            to_f16(g, x, sub)
    w = gguf.GGUFWriter(str(out), arch="dspine")
    for k, v in meta.items():
        key = f"dspine.{k}"
        if isinstance(v, list):
            w.add_array(key, v)
        elif isinstance(v, float):
            w.add_float32(key, v)
        else:
            w.add_uint32(key, int(v))
    w.add_uint32("tokenizer.ggml.mask_token_id", int(cfg["dflash_config"]["mask_token_id"]))
    w.add_string("general.name", "Qwen3.8-27B-DSpine-b16 (tencent, Apache-2.0) converted for WHIRL")
    w.add_string("general.license", "apache-2.0")
    w.add_string("dspine.backbone_type", backbone)
    for g, src, idx, kind in items:
        x = source_array(ck, src, idx)
        if kind == "f32":
            w.add_tensor(g, x.astype(np.float32))
        elif kind == "f16":
            w.add_tensor(g, to_f16(g, x, {}))
        else:
            q = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(g, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        log(f"  added {g}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drafter_dir")
    ap.add_argument("out")
    ap.add_argument("--backbone", choices=["q8_0", "f16"], default="q8_0")
    ap.add_argument("--dry-run", action="store_true", help="header-only: names, shapes, types, metadata, zero / version checks")
    a = ap.parse_args()
    try:
        s = convert(a.drafter_dir, a.out, a.backbone, a.dry_run, log=print)
    except ConvertError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(f"plan: {s['tensors']} GGUF tensors (out.weight dropped after the zero check), backbone {s['backbone']}")
    print(f"metadata (arch dspine): {json.dumps(s['meta'])}")
    print(f"tensor data {s['data_bytes']:,} B ({s['data_bytes'] / 2**30:.2f} GiB); version scalars {s['versions']}; out.weight all zero")
    if a.dry_run:
        print("dry run: no file written")
    else:
        nz = {k: v for k, v in s["subnormal"].items() if v}
        print(f"wrote {a.out}; F16 subnormal-range counts per tensor (precision loss, not refused): {nz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
