# Generates tests/unit/qwen4_tok_vectors.inc: token ids of a fixed corpus from llama.cpp b12969's llama-tokenize
# (vocab-only load, CPU build) for the Qwen4 GGUF (pre-tokenizer qwen4) and for a qwen35 GGUF (pins the qwen35 path).
#   python -I -B gen_tok_vectors.py LLAMA_TOKENIZE QWEN4.gguf QWEN35.gguf UNREACHABLE.txt WORKDIR OUT.inc
# UNREACHABLE.txt: output of find_ignore_merges_words.py (vocab tokens plain BPE merging cannot reach; every one of
# them goes into the corpus, 10 per case, so each ignore_merges word is compared).
# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


CORPUS = [
    ("en_prose", "The quick brown fox jumps over the lazy dog. It's 9:41 a.m.; they'LL say DON'T, we've I'm you'd."),
    ("en_numbers", "Pi is 3.14159, e is 2.71828 and 1,234,567 + 89 = 1234656 (approx.)"),
    ("zh_tw_prose", "主會話永遠留給使用者。請用台灣繁體中文回覆，並說明這個分詞器如何處理預分詞與合併規則。"),
    ("zh_cn_prose", "为了解决这个问题，我们全心全意为人民服务，各种各样的方法都试过了，事半功倍。"),
    ("zh_en_coding", "請幫我寫一個 Python 函式 `parse_config(path: str) -> dict`，讀取 YAML 並回傳 dict；錯誤時 raise ValueError。"),
    ("code_python", "def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint([fib(i) for i in range(10)])\n"),
    ("code_cpp", "#include <vector>\n\ntemplate <typename T>\nT sum(const std::vector<T>& v) {\n\tT s{};\n\tfor (auto& x : v) s += x;  // accumulate\n\treturn s;\n}\r\n"),
    ("code_json", "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"台北\", \"days\": 3, \"metric\": true, \"tags\": [null, 1.5e-3]}}"),
    ("code_shell", "cmake -S . -B build -G Ninja && cmake --build build -j 8 --target whirl-tests 2>&1 | tee log.txt"),
    ("specials_chat", "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"),
    ("specials_tools", "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nok\n<|im_end|>\n"),
    ("specials_adjacent", "<think></think><|im_end|><|im_start|><|endoftext|>[PAD248077]<|vision_start|><|image_pad|><|vision_end|>"),
    ("specials_partial", "<|im_start <|im_end| <think> </think >< | im_end | > <|IM_END|>"),
    ("ws_runs", "a  b   c\t\td\n\ne\n\n\n   \n  f    "),
    ("ws_leading", "   leading spaces and trailing tabs\t\t"),
    ("ws_crlf", "line1\r\nline2\r\n\r\n  line3\r"),
    ("ws_unicode", "full\u3000width\u00a0nbsp\u2003em\u200bzw"),
    ("marks", "e\u0301 cafe\u0301 n\u0303o \u0915\u093f\u0924\u093e\u092c \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
    ("multiscript", "日本語のテキスト、한국어 텍스트, Ελληνικά, русский текст, العربية, עברית"),
    ("emoji", "emoji 😀👍🏽 family 👨‍👩‍👧 flags 🇹🇼🇯🇵 ✨"),
    ("punct", "Wait... what?! (yes) [no] {maybe} <tag/> --> => ::= ++i; i--; a->b; ~!@#$%^&*_+|"),
    ("contractions_mixed", "I'M HERE, it'S fine, they'Re ok, we'Ve done, she'D go, he'll 'quote' 's"),
    ("digits_long", "123456789012345678901234567890 0x1F 1e10 3.0f -42"),
    ("single_char", "a"),
    ("single_space", " "),
    ("newline_only", "\n"),
    ("long_word", "Supercalifragilisticexpialidocious antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis"),
    ("url_path", "https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp#L739 C:\\ClaudeWorkspace\\whirl\\build"),
]


def c_bytes(b):
    out = ['"']
    esc = False
    for x in b:
        c = chr(x)
        if c == '"' or c == "\\" or c == "?" or x < 0x20 or x >= 0x7F:
            out.append("\\%03o" % x)
            esc = True
        else:
            if esc and c.isdigit():
                out.append('" "')  # a digit right after an octal escape starts a new literal piece (MSVC C4125)
            out.append(c)
            esc = False
    out.append('"')
    return "".join(out)


def tokenize(exe, model, path):
    r = subprocess.run([exe, "-m", model, "-f", path, "--ids", "--log-disable", "--no-escape", "--no-bos"],
                       capture_output=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"llama-tokenize failed rc={r.returncode}: {r.stderr[-400:]!r}")
    s = r.stdout.decode("utf-8", errors="replace").strip()
    line = [ln for ln in s.splitlines() if ln.startswith("[")][-1]
    body = line.strip()[1:-1].strip()
    return [int(t) for t in body.split(",")] if body else []


def main():
    exe, q4, q35, unreach, work, out = sys.argv[1:7]
    os.makedirs(work, exist_ok=True)
    dec = byte_decoder()
    words = []
    with open(unreach, encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            words.append(bytes(dec[c] for c in parts[1]).decode("utf-8", errors="strict"))
    corpus = list(CORPUS)
    for i in range(0, len(words), 10):
        corpus.append((f"ignore_merges_{i // 10:02d}", "，".join(w for w in words[i:i + 10]) + "。"))
    lines = ["// GENERATED by tests/qwen4_text/gen_tok_vectors.py - do not edit (command in progress v0252-qwen4-tok HANDOFF).",
             "// Reference: llama.cpp b12969 (74e7f44) llama-tokenize, parse_special on, no BOS.",
             "// Columns: name, text, ids for the Qwen4 GGUF (pre qwen4), ids for the qwen35 GGUF (pre qwen35).",
             "// SPDX-License-Identifier: Apache-2.0"]
    for name, text in corpus:
        raw = text.encode("utf-8")
        p = os.path.join(work, name + ".txt")
        with open(p, "wb") as f:
            f.write(raw)
        a = tokenize(exe, q4, p)
        b = tokenize(exe, q35, p)
        lines.append("{%s, std::string_view(%s, %d), {%s}, {%s}}," % (
            c_bytes(name.encode()), c_bytes(raw), len(raw), ", ".join(map(str, a)), ", ".join(map(str, b))))
        print(name, len(a), len(b), "diff" if a != b else "")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
