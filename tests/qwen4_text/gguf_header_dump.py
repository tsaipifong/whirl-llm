# Reads only the key/value header of a GGUF file (never the tensor data) and
# dumps the tokenizer / chat-template metadata used by the qwen4 tokenizer tests.
#   python -I -B gguf_header_dump.py MODEL.gguf OUTDIR
# Writes OUTDIR/meta.txt (scalar keys + array lengths) and OUTDIR/chat_template.jinja.
# SPDX-License-Identifier: Apache-2.0
import os
import struct
import sys

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FMT = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
       T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]


def rstr(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", errors="surrogateescape")


def rval(f, t):
    if t == T_STR:
        return rstr(f)
    if t == T_ARR:
        et = rd(f, "<I")
        n = rd(f, "<Q")
        return [rval(f, et) for _ in range(n)]
    return rd(f, FMT[t])


def main():
    path, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    meta = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = rd(f, "<I")
        n_t = rd(f, "<Q")
        n_kv = rd(f, "<Q")
        for _ in range(n_kv):
            k = rstr(f)
            t = rd(f, "<I")
            meta[k] = rval(f, t)
    with open(os.path.join(out, "meta.txt"), "w", encoding="utf-8", newline="\n") as o:
        o.write(f"gguf_version {ver} n_tensors {n_t} n_kv {n_kv}\n")
        for k, v in meta.items():
            if isinstance(v, list):
                o.write(f"{k} = [array len {len(v)}] first={v[:3]!r}\n")
            elif k == "tokenizer.chat_template":
                o.write(f"{k} = [string len {len(v)}]\n")
            else:
                o.write(f"{k} = {v!r}\n")
        tt = meta.get("tokenizer.ggml.token_type")
        toks = meta.get("tokenizer.ggml.tokens")
        if tt and toks:
            for i, (s, ty) in enumerate(zip(toks, tt)):
                if ty != 1:
                    o.write(f"special {i} type={ty} {s!r}\n")
    ct = meta.get("tokenizer.chat_template")
    if ct is not None:
        with open(os.path.join(out, "chat_template.jinja"), "w", encoding="utf-8", newline="") as o:
            o.write(ct)


if __name__ == "__main__":
    main()
