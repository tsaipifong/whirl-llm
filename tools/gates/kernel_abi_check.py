#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Kernel ABI layout check (arch025 N13, CPU only).

The by-value kernel argument structs (KvArgs, GvArgs, Tok16, RowTab, RowIdx, AwGroups, DSampArgs, GdnSeg / GdnSegs)
exist twice by necessity: the host definition in include/whirl/kernels_abi.h (DevPtr fields, MSVC) and the device
definition in kernels/kernel_args.h (typed pointers, HIP clang --cuda-device-only; shared by the gfx1201 and gfx1151
kernel sets). Their layout is defined once, in include/whirl/kernels_abi_layout.h, and both sides static_assert
sizeof / offsetof against it, so a change on one side fails that side's compile.

This check
  1. compiles kernels/kernel_args.h for every device arch (-fsyntax-only) and include/whirl/kernels_abi.h as host
     C++20 (-fsyntax-only, the same clang), both must pass;
  2. requires that the device structs are defined only in kernels/kernel_args.h (no second copy under kernels/);
  3. --selftest: on temporary copies, a one-field change on the device side, on the host side and in the layout table
     each must make the check fail (the static_asserts really bind both sides), and the unchanged copy must pass;
  4. launch binding (v0252-dspine-p2tail): hip::launch takes its kernel arguments as an untyped list (DevPtr is
     uint64_t), so neither compiler checks a launch site's argument ORDER against the kernel. For every
     hip::launch(k.NAME, grid, block, shared, stream, args...) under src/ whose kernel has a one-line signature
     "//   NAME(p0, p1, ...)" in include/whirl/kernels_abi.h: the argument count must equal the parameter count, and an
     argument named like ANOTHER parameter of the same kernel (its last identifier equals that parameter's name or ends
     with "_" + it, e.g. gate_bias -> bias) must sit in that parameter's slot. 2026-12-03: src/model/dspine.cpp passed
     (packed, gate_bias, gv, m) to dspine_gate_value(packed, gv, bias, m): the refinement table was garbage (rel. L2
     0.46) while every kernel's own kt row passed (the kt rows launch the kernels themselves, in the right order).

    python tools/gates/kernel_abi_check.py [--repo R] [--selftest]
Exit 0 = pass, 1 = fail, 2 = tool error (clang missing).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ARCHS = ("gfx1201", "gfx1151")
STRUCTS = ("KvArgs", "GvArgs", "Tok16", "RowTab", "RowIdx", "AwGroups", "DSampArgs", "GdnSeg", "GdnSegs")
DEVICE_HDR = "kernels/kernel_args.h"
HOST_HDR = "include/whirl/kernels_abi.h"
LAYOUT_HDR = "include/whirl/kernels_abi_layout.h"
LAUNCH_PROBE = "src/model/dspine.cpp"  # the selftest's launch-binding mutants (part 4)
CLANG_DEFAULT = r"C:\Program Files\AMD\ROCm\7.2\bin\clang.exe"


def clang_path() -> str:
    c = os.environ.get("WHIRL_HIP_CLANG", CLANG_DEFAULT)
    if not os.path.isfile(c):
        found = shutil.which("clang")
        if not found:
            print(f"kernel_abi_check: clang not found ({c})")
            sys.exit(2)
        c = found
    return c


def run(cmd, stdin=None):
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


def check(repo: str, quiet: bool = False) -> list[str]:
    """returns the list of failures (empty = pass)"""
    clang = clang_path()
    fails = []
    dev = os.path.join(repo, DEVICE_HDR)
    for need, what in ((DEVICE_HDR, "the one device definition of the kernel argument structs"),
                       (LAYOUT_HDR, "the one layout table")):
        if not os.path.isfile(os.path.join(repo, need)):
            fails.append(f"missing {need} ({what})")
    if fails:
        if not quiet:
            for f in fails:
                print("FAIL", f)
        return fails
    tu = '#include <hip/hip_runtime.h>\n#include "kernel_args.h"\n'
    for a in ARCHS:
        rc, out = run([clang, "-x", "hip", f"--offload-arch={a}", "--cuda-device-only", "-std=c++17", "-fsyntax-only",
                       "-I", os.path.join(repo, "kernels"), "-"], stdin=tu)
        if rc != 0:
            fails.append(f"device {a}: {DEVICE_HDR} does not match {LAYOUT_HDR}:\n{out[-3000:]}")
    rc, out = run([clang, "-x", "c++", "-std=c++20", "-fsyntax-only", "-Wno-pragma-once-outside-header",
                   "-I", os.path.join(repo, "include"), os.path.join(repo, HOST_HDR)])
    if rc != 0:
        fails.append(f"host: {HOST_HDR} does not match {LAYOUT_HDR}:\n{out[-3000:]}")
    # one device definition
    pat = re.compile(r"^\s*struct\s+(" + "|".join(STRUCTS) + r")\s*\{", re.M)
    kdir = os.path.join(repo, "kernels")
    for root, _dirs, files in os.walk(kdir):
        for f in files:
            if not f.endswith((".hip", ".h")):
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, repo).replace("\\", "/")
            if rel == DEVICE_HDR:
                continue
            with open(p, encoding="utf-8", errors="replace") as fh:
                for m in pat.finditer(fh.read()):
                    fails.append(f"{rel}: second device definition of struct {m.group(1)} (define it only in {DEVICE_HDR})")
    fails += launch_binding(repo)
    if not quiet:
        for f in fails:
            print("FAIL", f)
    return fails


# ---- 4. launch binding -----------------------------------------------------------------------------------------------

def _split_top(s: str) -> list[str]:
    """split s at top-level commas (parentheses, brackets, braces and angle brackets of casts nest)"""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _balanced(s: str, start: int) -> int:
    """index of the ')' closing the '(' at s[start], -1 if none"""
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def abi_signatures(repo: str) -> dict[str, list[str]]:
    """kernel name -> parameter names, from the one-line signatures in the kernels_abi.h comments"""
    sigs: dict[str, list[str]] = {}
    with open(os.path.join(repo, HOST_HDR), encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^//\s+(\w+)\(", line)
            if not m:
                continue
            o = line.index("(", m.start(1))
            c = _balanced(line, o)
            if c < 0:
                continue
            body = line[o + 1:c]
            if "same" in body or "..." in body or "args" in body or not body.strip():  # elided / descriptive lines
                continue
            names = []
            for p in _split_top(body):
                p = re.sub(r"\([^()]*\)", "", p).strip()          # "raw (0 = no stash)" -> "raw"
                ids = re.findall(r"[A-Za-z_]\w*", p)
                if not ids:
                    names = []
                    break
                names.append(ids[-1])
            if names and m.group(1) not in sigs:
                sigs[m.group(1)] = names
    return sigs


_WRAP = re.compile(r"^(?:I|D|static_cast<[^<>]*>|reinterpret_cast<[^<>]*>)\s*\((.*)\)$", re.S)


def arg_name(a: str) -> str:
    """the last identifier of an argument's leading member chain: r.gv -> gv, dspine->gate_bias -> gate_bias,
    I(K) -> K, r.xin + E * 4 -> xin; '' when the argument does not start with one"""
    a = a.strip()
    while True:
        m = _WRAP.match(a)
        if not m or _balanced(a, a.index("(")) != len(a) - 1:
            break
        a = m.group(1).strip()
    m = re.match(r"^((?:[A-Za-z_]\w*\s*(?:\.|->)\s*)*)([A-Za-z_]\w*)", a)
    return m.group(2) if m else ""


def _names_param(arg: str, param: str) -> bool:
    # names of one letter (R, K, a, A) are scalars or shapes the call sites legitimately cross (moe_topk ld = R): only
    # names of two or more characters bind
    return len(arg) >= 2 and len(param) >= 2 and (arg == param or arg.endswith("_" + param))


def launch_binding(repo: str) -> list[str]:
    sigs = abi_signatures(repo)
    fails = []
    src = os.path.join(repo, "src")
    for root, _dirs, files in os.walk(src):
        for f in files:
            if not f.endswith((".cpp", ".h")):
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, repo).replace("\\", "/")
            with open(p, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            for m in re.finditer(r"hip::launch\(\s*(?:\w+\s*(?:\.|->)\s*)*k\s*\.\s*(\w+)\s*,", text):
                name = m.group(1)
                if name not in sigs:
                    continue
                o = text.index("(", m.start())
                c = _balanced(text, o)
                if c < 0:
                    continue
                args = _split_top(text[o + 1:c])[5:]  # kernel, grid, block, shared bytes, stream
                params = sigs[name]
                line = text.count("\n", 0, m.start()) + 1
                if len(args) != len(params):
                    fails.append(f"{rel}:{line}: {name} gets {len(args)} arguments, {HOST_HDR} declares {len(params)} "
                                 f"({', '.join(params)})")
                    continue
                for slot, a in enumerate(args):
                    an = arg_name(a)
                    if not an or _names_param(an, params[slot]):
                        continue
                    other = [j for j, q in enumerate(params) if j != slot and _names_param(an, q)]
                    if other:
                        fails.append(f"{rel}:{line}: {name} argument {slot} '{a}' is named like parameter "
                                     f"{other[0]} '{params[other[0]]}' but sits in the slot of '{params[slot]}' "
                                     f"({name}({', '.join(params)}))")
    return fails


def selftest(repo: str) -> int:
    """mutate one field per side on a temporary copy; each mutant must fail, the unchanged copy must pass"""
    mutants = [
        (DEVICE_HDR, "    int tab0;", "    long long tab0;"),
        (DEVICE_HDR, "    int t[16];", "    int t[17];"),
        (DEVICE_HDR, "    float *pend;", "    float *pend;\n    int extra_;"),
        (HOST_HDR, "    std::int32_t tab0 = 0;", "    std::int64_t tab0 = 0;"),
        (HOST_HDR, "    std::int32_t pos[kMaxVerifyRows] = {};", "    std::int32_t pos[kMaxVerifyRows + 1] = {};"),
        (LAYOUT_HDR, "kKvArgsWin = 52", "kKvArgsWin = 48"),
        # 4. launch binding: the 2026-12-03 DSpine tail bug (gv / bias swapped at the launch site), an argument dropped
        (LAUNCH_PROBE, "stream, r.packed, r.gv, dspine->gate_bias, r.mgv,", "stream, r.packed, dspine->gate_bias, r.gv, r.mgv,"),
        (LAUNCH_PROBE, "stream, r.packed, r.gv, dspine->gate_bias, r.mgv,", "stream, r.packed, r.gv, dspine->gate_bias,"),
    ]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="kabi_") as td:
        for d in ("kernels", "include"):
            shutil.copytree(os.path.join(repo, d), os.path.join(td, d),
                            ignore=shutil.ignore_patterns("vision", "*.hip") if d == "kernels" else None)
        os.makedirs(os.path.dirname(os.path.join(td, LAUNCH_PROBE)), exist_ok=True)
        shutil.copy(os.path.join(repo, LAUNCH_PROBE), os.path.join(td, LAUNCH_PROBE))
        if check(td, quiet=True):
            print("SELFTEST FAIL: the unchanged copy does not pass")
            return 1
        for rel, old, new in mutants:
            p = os.path.join(td, rel)
            with open(p, encoding="utf-8") as fh:
                orig = fh.read()
            if old not in orig:
                print(f"SELFTEST FAIL: mutant anchor not found in {rel}: {old!r}")
                bad += 1
                continue
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(orig.replace(old, new, 1))
            fails = check(td, quiet=True)
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(orig)
            ok = bool(fails)
            print(f"{'ok  ' if ok else 'MISS'} {rel}: {old.strip()!r} -> {new.strip()!r}")
            bad += 0 if ok else 1
        # a second device copy must be caught
        extra = os.path.join(td, "kernels", "dup_probe.hip")
        with open(extra, "w", encoding="utf-8") as fh:
            fh.write("struct KvArgs {\n    void *k;\n};\n")
        ok = bool(check(td, quiet=True))
        os.remove(extra)
        print(f"{'ok  ' if ok else 'MISS'} second device definition of KvArgs")
        bad += 0 if ok else 1
    print("kernel_abi_check selftest:", "PASS" if bad == 0 else f"FAIL ({bad} missed)")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.repo)
    fails = check(a.repo)
    print("kernel_abi_check:", "PASS" if not fails else f"FAIL ({len(fails)})")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
