#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-test of tools/dspine/convert_dspine.py (PLAN V1-151 U1) on tiny synthetic DSpine checkpoints.

Written before the converter was finished (test first). Builds a safetensors checkpoint + config.json with the
real DSpine tensor set (shapes scaled down), converts it, reads the GGUF back with gguf-py and checks: tensor
count / names / shapes / types, metadata (arch dspine, +1 target layer shift, version keys), f16 tensors equal to
the BF16 source bit for bit, Q8_0 tensors equal to gguf-py's own Q8_0 of the source, f32 norms exact, out.weight
dropped. Refusal cases: out.weight not zero, a version scalar != 1, F16 overflow, a missing / extra tensor, a wrong
shape, a non-block-causal config, a refinement pass other than the last write. Subnormal counting is checked.

Usage: python -I test_convert_dspine.py   (needs numpy + gguf-py; writes only to a temporary folder)
Exit 0 = all PASS.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_dspine as cv  # noqa: E402
import verify_dspine_gguf as vf  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else ' :: ' + detail}")


def tiny_cfg(L=3):
    return {
        "architectures": ["DSpineDraftModel"], "block_size": 8,
        "code_bridge_second_pass": {"first_exact": L - 1, "head_topk": 4, "mode": "serial_table"},
        "dflash_config": {
            "draft_block_causal": True, "mask_token_id": 190,
            "selected_prefix_code_bridge": {"code_size": 32, "eps": 1e-06, "kappa": 10.0, "rank": 16},
            "selected_prefix_decode_mode": "serial", "selected_prefix_feature_layers": list(range(1, L + 1)),
            "selected_prefix_feature_write_mode": "independent", "selected_prefix_feature_writes": True,
            "selected_prefix_terminal": False, "target_layer_ids": [0, 3, 6]},
        "head_dim": 16, "hidden_size": 64, "intermediate_size": 96, "num_attention_heads": 4, "num_hidden_layers": L,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 10000000, "sliding_window": 256,
        "vocab_size": 200,
    }


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """f32 -> bf16 bit patterns, round to nearest even (as torch does)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r


def tiny_tensors(cfg, rng, edit=None):
    """{name: (dtype, np.ndarray of bits / ints)} in the checkpoint's layout (no 'model.' prefix)."""
    L, H, F, V = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    br = cfg["dflash_config"]["selected_prefix_code_bridge"]
    C, R = br["code_size"], br["rank"]
    QW, KW, HD = cfg["num_attention_heads"] * cfg["head_dim"], cfg["num_key_value_heads"] * cfg["head_dim"], cfg["head_dim"]
    Lt = len(cfg["dflash_config"]["target_layer_ids"])
    shapes = {"fc.weight": [H, Lt * H], "hidden_norm.weight": [H], "norm.weight": [H],
              "selected_prefix_bridge.early_read_weights": [L - 1, C, H], "selected_prefix_bridge.read_weight": [C, H],
              "selected_prefix_bridge.feature_write_weights": [L, H, R], "selected_prefix_bridge.codebook": [V, C],
              "selected_prefix_bridge.gate.weight": [R, C], "selected_prefix_bridge.gate.bias": [R],
              "selected_prefix_bridge.predecessor_gate.weight": [R, C], "selected_prefix_bridge.prev.weight": [R, C],
              "selected_prefix_bridge.out.weight": [C, R]}
    for i in range(L):
        p = f"layers.{i}."
        shapes.update({p + "input_layernorm.weight": [H], p + "post_attention_layernorm.weight": [H],
                       p + "self_attn.q_proj.weight": [QW, H], p + "self_attn.k_proj.weight": [KW, H],
                       p + "self_attn.v_proj.weight": [KW, H], p + "self_attn.o_proj.weight": [H, QW],
                       p + "self_attn.q_norm.weight": [HD], p + "self_attn.k_norm.weight": [HD],
                       p + "mlp.gate_proj.weight": [F, H], p + "mlp.up_proj.weight": [F, H], p + "mlp.down_proj.weight": [H, F]})
    t = {}
    for n, s in shapes.items():
        x = rng.standard_normal(s).astype(np.float32) * 0.5
        if n.endswith("out.weight"):
            x[...] = 0
        t[n] = ("BF16", bf16_bits(x).reshape(s))
    for s in ["draft_block_causal_version", "last_write_refine_version",
              "selected_prefix_bridge.independent_write_version", "selected_prefix_bridge.terminal_disabled_version"]:
        t[s] = ("I64", np.array(1, dtype=np.int64))
    if edit:
        edit(t)
    return t


def write_ckpt(d: Path, cfg, tensors, prefix=""):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hdr, blobs, off = {}, [], 0
    for n, (dt, a) in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        hdr[prefix + n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hj = json.dumps(hdr).encode("utf-8")
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(d / "model.safetensors", "wb") as fp:
        fp.write(struct.pack("<Q", len(hj)))
        fp.write(hj)
        for b in blobs:
            fp.write(b)


def refused(fn) -> str:
    try:
        fn()
    except cv.ConvertError as e:
        return str(e)
    return ""


def main():
    import gguf
    rng = np.random.default_rng(7)
    cfg = tiny_cfg()
    L = cfg["num_hidden_layers"]
    # ignore_cleanup_errors: gguf.GGUFReader (and arrays sliced from it) keep numpy memmaps of the written files open, and
    # Windows refuses to delete an open file; the leftover temp folder is harmless and the checks above decide the result
    # (main session 2026-12-03: 42/42 PASS, then rc 1 from WinError 32 on q1.gguf at cleanup, also after del + gc).
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        src = tiny_tensors(cfg, rng)
        write_ckpt(td / "ok", cfg, src)
        # ---- Q1: backbone Q8_0, bridge f16
        out = td / "q1.gguf"
        s = cv.convert(td / "ok", out, "q8_0")
        r = gguf.GGUFReader(str(out))
        names = [t.name for t in r.tensors]
        n_want = 3 + L * 13 + 5
        check("U1 convert: tensor count = 3 + 13 L + 5", len(names) == n_want, f"{len(names)} != {n_want}")
        check("U1 convert: out.weight dropped", not any("out" == n.split(".")[-2] for n in names if n.startswith("spine.")), str(names))
        arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
        check("U1 convert: arch dspine", arch == "dspine", arch)
        tl = [int(r.fields["dspine.target_layers"].parts[i][0]) for i in r.fields["dspine.target_layers"].data]
        check("U1 convert: target layers shifted +1 (WHIRL input-of-layer ids)", tl == [1, 4, 7], str(tl))
        for k in ["draft_block_causal_version", "last_write_refine_version", "independent_write_version", "terminal_disabled_version"]:
            f = r.fields.get("dspine." + k)
            check(f"U1 convert: key dspine.{k} = 1", f is not None and int(f.parts[-1][0]) == 1, str(f))
        for k, v in [("spine.code_size", 32), ("spine.rank", 16), ("spine.head_topk", 4), ("spine.block_causal", 1),
                     ("block_count", L), ("block_size", 8), ("attention.sliding_window", 256)]:
            f = r.fields.get("dspine." + k)
            check(f"U1 convert: key dspine.{k} = {v}", f is not None and int(f.parts[-1][0]) == v, str(f and f.parts[-1]))
        check("U1 convert: mask token key", int(r.fields["tokenizer.ggml.mask_token_id"].parts[-1][0]) == 190)
        bt = {t.name: t for t in r.tensors}
        Q8, F16, F32 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32
        check("U1 convert: backbone Q8_0", all(bt[n].tensor_type == Q8 for n in ["fc.weight", "blk.0.attn_q.weight", f"blk.{L-1}.ffn_down.weight"]))
        check("U1 convert: bridge f16", all(bt[n].tensor_type == F16 for n in
                                             ["spine.codebook.weight", "spine.gate_q.weight", "blk.0.spine_read.weight", f"blk.{L-1}.spine_write.weight"]))
        check("U1 convert: norms and gate bias f32", all(bt[n].tensor_type == F32 for n in
                                                          ["enc.output_norm.weight", "output_norm.weight", "spine.gate_q.bias", "blk.1.attn_q_norm.weight"]))
        check("U1 convert: codebook ne [C, V]", [int(x) for x in bt["spine.codebook.weight"].shape] == [32, 200], str(bt["spine.codebook.weight"].shape))
        check("U1 convert: fc ne [Lt H, H]", [int(x) for x in bt["fc.weight"].shape] == [192, 64], str(bt["fc.weight"].shape))
        check("U1 convert: spine_write ne [R, H]", [int(x) for x in bt["blk.0.spine_write.weight"].shape] == [16, 64])
        check("U1 convert: spine_read ne [H, C]", [int(x) for x in bt["blk.0.spine_read.weight"].shape] == [64, 32])
        # bit checks through the same routine verify_dspine_gguf.py runs on the real file
        rep = vf.verify(out, td / "ok")
        check("U1 verify: read-back checks pass (count, shapes, metadata, checksums)", rep["ok"], json.dumps(rep["problems"]))
        # last layer's spine_read is read_weight; earlier ones early_read_weights[l]
        def f32_of(name, idx=None):
            a = (src[name][1].astype(np.uint32) << 16).view(np.float32)
            return a if idx is None else a[idx]
        got = np.asarray(bt[f"blk.{L-1}.spine_read.weight"].data).astype(np.float32).reshape(32, 64)
        check("U1 convert: last spine_read = read_weight (exact)", np.array_equal(got, f32_of("selected_prefix_bridge.read_weight")))
        got = np.asarray(bt["blk.1.spine_read.weight"].data).astype(np.float32).reshape(32, 64)
        check("U1 convert: spine_read[1] = early_read_weights[1] (exact)", np.array_equal(got, f32_of("selected_prefix_bridge.early_read_weights", 1)))
        got = np.asarray(bt["blk.2.spine_write.weight"].data).astype(np.float32).reshape(64, 16)
        check("U1 convert: spine_write[2] = feature_write_weights[2] (exact)", np.array_equal(got, f32_of("selected_prefix_bridge.feature_write_weights", 2)))
        check("U1 convert: summary counts tensors", s["tensors"] == n_want, str(s))
        # ---- Q2: all f16 backbone
        out2 = td / "q2.gguf"
        cv.convert(td / "ok", out2, "f16")
        r2 = gguf.GGUFReader(str(out2))
        bt2 = {t.name: t for t in r2.tensors}
        check("U1 convert Q2: backbone f16", all(bt2[n].tensor_type == F16 for n in ["fc.weight", "blk.2.ffn_up.weight"]))
        check("U1 verify Q2: read-back checks pass", vf.verify(out2, td / "ok")["ok"])
        # ---- "model." prefix accepted
        write_ckpt(td / "pre", cfg, src, prefix="model.")
        check("U1 convert: 'model.' prefix accepted", cv.convert(td / "pre", td / "pre.gguf", "q8_0", dry_run=True)["tensors"] == n_want)
        # ---- subnormal count: put values below 2^-14 into a bridge tensor
        def sub(t):
            a = (t["selected_prefix_bridge.gate.weight"][1].astype(np.uint32) << 16).view(np.float32).copy()
            a.reshape(-1)[:5] = 1e-6
            t["selected_prefix_bridge.gate.weight"] = ("BF16", bf16_bits(a))
        write_ckpt(td / "sub", cfg, tiny_tensors(cfg, np.random.default_rng(1), sub))
        s3 = cv.convert(td / "sub", td / "sub.gguf", "q8_0")
        check("U1 convert: F16 subnormal-range values counted, not refused", s3["subnormal"].get("spine.gate_q.weight", 0) == 5, str(s3["subnormal"]))
        # ---- refusals
        def case(tag, cfg_edit=None, t_edit=None):
            c = json.loads(json.dumps(cfg))
            if cfg_edit:
                cfg_edit(c)
            write_ckpt(td / tag, c, tiny_tensors(c, np.random.default_rng(3), t_edit))
            return refused(lambda: cv.convert(td / tag, td / (tag + ".gguf"), "q8_0"))
        def nz(t):
            a = t["selected_prefix_bridge.out.weight"][1].copy()
            a[0, 0] = 0x3F80
            t["selected_prefix_bridge.out.weight"] = ("BF16", a)
        w = case("nz", t_edit=nz)
        check("U1 refuse: out.weight not all zero", "out.weight" in w, w)
        def v2(t):
            t["last_write_refine_version"] = ("I64", np.array(2, dtype=np.int64))
        w = case("v2", t_edit=v2)
        check("U1 refuse: version scalar != 1 named", "last_write_refine_version" in w, w)
        def ovf(t):
            a = (t["selected_prefix_bridge.codebook"][1].astype(np.uint32) << 16).view(np.float32).copy()
            a[3, 4] = 1.0e5
            t["selected_prefix_bridge.codebook"] = ("BF16", bf16_bits(a))
        w = case("ovf", t_edit=ovf)
        check("U1 refuse: F16 overflow named", "overflow" in w and "codebook" in w, w)
        w = case("miss", t_edit=lambda t: t.pop("selected_prefix_bridge.prev.weight"))
        check("U1 refuse: missing bridge tensor named", "prev.weight" in w, w)
        w = case("extra", t_edit=lambda t: t.update({"candidate_selector.weight": ("BF16", np.zeros((4, 4), np.uint16))}))
        check("U1 refuse: extra (DFlash2) tensor named", "candidate_selector" in w, w)
        def shp(t):
            t["layers.1.self_attn.k_proj.weight"] = ("BF16", np.zeros((48, 64), np.uint16))
        w = case("shape", t_edit=shp)
        check("U1 refuse: wrong shape named", "k_proj" in w, w)
        w = case("nc", cfg_edit=lambda c: c["dflash_config"].update({"draft_block_causal": False}))
        check("U1 refuse: non-block-causal config", "block_causal" in w, w)
        w = case("fe", cfg_edit=lambda c: c["code_bridge_second_pass"].update({"first_exact": 0}))
        check("U1 refuse: refinement of a write other than the last", "first_exact" in w, w)
        w = case("tk", cfg_edit=lambda c: c["code_bridge_second_pass"].update({"head_topk": 12}))
        check("U1 refuse: head_topk not a power of two in [2, 64]", "head_topk" in w, w)
        w = case("dm", cfg_edit=lambda c: c["dflash_config"].update({"selected_prefix_decode_mode": "parallel"}))
        check("U1 refuse: decode mode other than serial", "decode_mode" in w, w)
        # GGUFReader keeps a numpy memmap of the file open; on Windows the temp folder cannot be removed while it lives
        # (main session 2026-12-03: 42/42 PASS, then rc 1 from PermissionError WinError 32 on q1.gguf at cleanup).
        del r, r2, bt, bt2, got
        import gc
        gc.collect()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
