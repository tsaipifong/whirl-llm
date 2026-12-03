#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read a converted DSpine GGUF back and check it against its safetensors source (PLAN V1-151 U1).

Checks: arch, tensor count and names (the converter's plan), every tensor's ne and type, metadata keys (target layers
+1, version keys, bridge dims), and bit checks of three tensors against the source recomputed independently of the
file: one f16 bridge tensor (spine.gate_p.weight == f16(bf16 source), sha256), one backbone matrix (blk.<mid>.attn_k:
the bytes == gguf-py's own Q8_0 / f16 of the source, sha256) and one f32 norm (exact). Header + memmap only.

Usage: python -I verify_dspine_gguf.py OUT.gguf DRAFTER_DIR   (exit 0 = OK; prints one JSON report)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_dspine as cv  # noqa: E402


def verify(gguf_path, drafter_dir) -> dict:
    import gguf
    probs: list[str] = []
    d = Path(drafter_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    ck = cv.Checkpoint(d / "model.safetensors")
    r = gguf.GGUFReader(str(gguf_path))
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    if arch != "dspine":
        probs.append(f"arch {arch}")
    bbf = r.fields.get("dspine.backbone_type")
    backbone = bytes(bbf.parts[-1]).decode() if bbf else "q8_0"
    items = cv.plan(ck, cfg, backbone)
    bt = {t.name: t for t in r.tensors}
    if len(r.tensors) != len(items):
        probs.append(f"tensor count {len(r.tensors)} != plan {len(items)}")
    T = gguf.GGMLQuantizationType
    kinds = {"q8_0": T.Q8_0, "f16": T.F16, "f32": T.F32}
    for g, src, idx, kind in items:
        t = bt.get(g)
        if t is None:
            probs.append(f"missing {g}")
            continue
        shp = ck.info(src)["shape"][1:] if idx is not None else ck.info(src)["shape"]
        if [int(x) for x in t.shape] != list(reversed(shp)):
            probs.append(f"{g} ne {[int(x) for x in t.shape]} != {list(reversed(shp))}")
        if t.tensor_type != kinds[kind]:
            probs.append(f"{g} type {t.tensor_type.name} != {kind}")
    vers = {s: int(ck.raw(s)) for s in cv.SCALARS}
    want_meta = cv.metadata(cfg, vers)
    for k, v in want_meta.items():
        f = r.fields.get("dspine." + k)
        if f is None:
            probs.append(f"missing key dspine.{k}")
            continue
        if isinstance(v, list):
            got = [int(f.parts[i][0]) for i in f.data]
        elif isinstance(v, float):
            got = float(f.parts[-1][0])
            if abs(got - v) > 1e-6 * max(1.0, abs(v)):
                probs.append(f"dspine.{k} {got} != {v}")
            continue
        else:
            got = int(f.parts[-1][0])
        if got != v:
            probs.append(f"dspine.{k} {got} != {v}")
    mf = r.fields.get("tokenizer.ggml.mask_token_id")
    if mf is None or int(mf.parts[-1][0]) != int(cfg["dflash_config"]["mask_token_id"]):
        probs.append("tokenizer.ggml.mask_token_id")
    sums = {}
    L = cfg["num_hidden_layers"]
    mid = L // 2
    by_name = {g: (src, idx, kind) for g, src, idx, kind in items}
    for g in ["spine.gate_p.weight", f"blk.{mid}.attn_k.weight", f"blk.{mid}.ffn_norm.weight"]:
        src, idx, kind = by_name[g]
        x = cv.source_array(ck, src, idx)
        if kind == "f16":
            want = x.astype(np.float16).tobytes()
        elif kind == "f32":
            want = x.astype(np.float32).tobytes()
        else:
            want = np.ascontiguousarray(gguf.quants.quantize(x, T.Q8_0)).tobytes()
        got = np.ascontiguousarray(bt[g].data).tobytes()
        hw, hg = hashlib.sha256(want).hexdigest(), hashlib.sha256(got).hexdigest()
        sums[g] = {"kind": kind, "sha256_file": hg, "sha256_source": hw, "equal": hw == hg}
        if hw != hg:
            probs.append(f"{g}: bytes differ from the source recomputed ({kind})")
        if kind == "q8_0":
            # the dequantized values stay within half a Q8_0 step of the source, plus the f16 rounding of the block
            # scale d = amax / 127 (relative 2^-11, times |q| <= 127: at most 127 / 2048 steps)
            deq = gguf.quants.dequantize(np.asarray(bt[g].data), T.Q8_0).reshape(x.shape)
            blk = np.abs(x.reshape(-1, 32)).max(axis=1) / 127.0
            err = np.abs(deq.reshape(-1, 32) - x.reshape(-1, 32)).max(axis=1)
            worst = float((err / np.maximum(blk, 1e-30)).max())
            sums[g]["max_err_in_steps"] = worst
            if worst > 0.5 + 127.0 / 2048.0 + 1e-3:
                probs.append(f"{g}: Q8_0 error {worst:.3f} steps")
    return {"ok": not probs, "problems": probs, "tensors": len(r.tensors), "backbone": backbone,
            "bytes": Path(gguf_path).stat().st_size, "checksums": sums}


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    rep = verify(sys.argv[1], sys.argv[2])
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
