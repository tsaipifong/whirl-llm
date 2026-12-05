# Finds vocabulary tokens that plain BPE merging cannot reach from their own characters, i.e. the words where the
# qwen4 pre-tokenizer's ignore_merges (llama.cpp src/llama-vocab.cpp:739-742) changes the token ids. Used once to pick
# corpus words for gen_tok_vectors.py; reads only the GGUF key/value header.
#   python -I -B find_ignore_merges_words.py MODEL.gguf OUT.txt
# SPDX-License-Identifier: Apache-2.0
import heapq
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_header_dump as gh  # noqa: E402


def read_meta(path):
    meta = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        gh.rd(f, "<I")
        gh.rd(f, "<Q")
        n_kv = gh.rd(f, "<Q")
        for _ in range(n_kv):
            k = gh.rstr(f)
            t = gh.rd(f, "<I")
            meta[k] = gh.rval(f, t)
    return meta


def bpe(word, ranks):
    sym = list(word)
    while len(sym) > 1:
        best = None
        for i in range(len(sym) - 1):
            r = ranks.get((sym[i], sym[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            break
        i = best[1]
        sym[i:i + 2] = [sym[i] + sym[i + 1]]
    return sym


def main():
    meta = read_meta(sys.argv[1])
    toks = meta["tokenizer.ggml.tokens"]
    types = meta["tokenizer.ggml.token_type"]
    ranks = {}
    for i, m in enumerate(meta["tokenizer.ggml.merges"]):
        a, _, b = m.partition(" ")
        ranks.setdefault((a, b), i)
    out = []
    for i, (t, ty) in enumerate(zip(toks, types)):
        if ty != 1 or len(t) < 2:
            continue
        r = bpe(t, ranks)
        if r != [t]:
            out.append(f"{i}\t{t}\t{' '.join(r)}")
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as o:
        o.write("\n".join(out) + "\n")
    print(len(out), "tokens not reachable by merges")


if __name__ == "__main__":
    main()
