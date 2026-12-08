**English** | [繁體中文](guide/zh-TW/usage.md)

# Usage reference: `whirl` and `whirl-server`

This page lists every command, option, environment variable and server endpoint of WHIRL 0.2.2.1.
It was written from the built-in help of the release executables (`whirl --help`,
`whirl <command> --help`, `whirl help env`, `whirl-server --help`); when in doubt, the help text of
your own executable is authoritative.

New here? Start with the [quick start](quickstart.md). Design background for the server lives in
[server.md](guide/en/server.md), for caching in [kv-and-caching.md](guide/en/kv-and-caching.md).

- [1. The two programs](#programs)
  — [numerics modes: precise, balance, fast](#modes)
- [2. `whirl chat`](#chat)
- [3. `whirl bench`](#bench)
- [4. `whirl serve` / `whirl-server`](#serve) — options, [endpoints](#endpoints), [stopping](#stop)
- [5. `whirl devices`, `selftest`, `seqtest`, `vis-encode`](#other)
- [6. Exit codes and error messages](#exit-codes)
- [7. Environment variables](#env)
- [8. Files WHIRL writes](#files)

## <a id="programs"></a>1. The two programs

| Program | What it is |
|---|---|
| `whirl.exe` | command-line tool: `chat`, `bench`, `serve`, `devices`, `selftest`, `seqtest`, `vis-encode`, `help` |
| `whirl-server.exe` | the OpenAI-compatible HTTP server; identical to `whirl serve` |

```
whirl <command> [arguments]
whirl --help | -h            general help
whirl --version | -V         version, the GPU architectures the kernels were built for, driver requirement
whirl help COMMAND           the options of COMMAND (same as: whirl COMMAND --help)
whirl help env               every environment variable with a one-line description
whirl-server --help | --version
```

Both programs accept only GGUF files whose `general.architecture` is `qwen35` (dense) or
`qwen35moe` (mixture of experts); see [Supported models](../README.md#supported-models). Generation is greedy
in the CLI; the server also samples (temperature, top-p, …).

**First run with a new model.** The prefill kernels are tuned once per model file and GPU
(a message on stderr says so): a few seconds for MXFP4 files, longer for K-quant files (which mix
many tensor types). The result is cached ([section 8](#files)); later runs start right away. Every candidate
configuration gives the same bits, only the speed differs.

**One process per GPU.** A WHIRL process holds a per-GPU lock while it runs. A second WHIRL process
on the same GPU waits for it (up to 30 minutes by default) instead of sharing VRAM, because two
large processes on one GPU make Windows move both to slow shared memory
([windows-hip.md](guide/en/windows-hip.md#wddm-demote)). See `WHIRL_GPU_WAIT` / `WHIRL_GPU_SHARE`.

### <a id="modes"></a>Numerics modes: balance (default), precise, fast

One mode per process, chosen at start-up (`--precise`, `--balance`, `--fast`, or `--mode M`; or the
environment variable `WHIRL_MODE=precise|balance|fast`; the command line wins). It applies to
`chat`, `bench`, `selftest`, `seqtest` and the server alike, on the R9700 and the Radeon 8060S.
With no mode given the process runs **balance**; `--precise` and `--fast` are opt-in (`--balance`
is still accepted).

**KV cache format: fixed per mode and model type**, the same on every card (32 GB, 16 GB, the
8060S; one exception for fast, below the table) and for `chat`, `bench` and the server alike:

| Mode | Dense models | MoE models |
|---|---|---|
| precise | f16 | f16 |
| balance (default) | q8h (int8 K and V + one f16 scale per 32 values, Hadamard-rotated q / k; passes the balance KL gate vs f16 at 128k, KL-1) | f16; q8h on the Radeon 8060S (since 0.2.5.2) |
| fast | q4 (Radeon 8060S: q8h, which decodes faster than q4 there) | q4 |

The format is never switched by what fits: when the chosen format cannot hold the context, the
context is lowered with a warning if you did not give it, or the program stops with a message (exit
code 5) if you did (`--ctx`, `--ctx-per-slot`). It never falls back to a lower-precision format by
itself. Cards under 20 GiB only get one server slot and VRAM headroom by default.

| Mode | What it does |
|---|---|
| **precise** (`--precise`) | The GGUF weights are dequantized to f16; prefill activations and accumulation are f16 / f32; DeltaNet prefill uses the f32 chunk path; **the KV cache is always f16** on every card. Decode, MTP / n-gram verify and other small batches use f16 activations into the same f16 GEMM as prefill (f32 accumulation; no int8 activations). Nothing is quantized beyond the file's own weights. If f16 KV does not fit, the context is lowered with a warning when you did not give it, or the program stops with a message (exit code 5) when you did (`--ctx`, `--ctx-per-slot`) — it never switches to int8 KV by itself |
| **balance** (default; `--balance`) | The default when no mode is given: the speed-oriented items below, with q8h KV on dense models and f16 KV on MoE models (q8h on the Radeon 8060S); the same items on dense and MoE models. Near-lossless, not bitwise: the output may differ slightly from precise (measured KL / accuracy in [quantization.md](guide/en/quantization.md)) |
| **fast** | balance plus more aggressive lossy items (4-bit-level quality), accepted when task accuracy recovers at least 95% of precise; KL / top-1 is only a regression guard. Implemented: `kvq4` and `relaxacc`; the others are listed as skipped |

Items (pick a subset with `--balance=fp8,kvq8` or `--fast=...`; `WHIRL_MODE=balance:fp8,kvq8`):

| Item | Mode | What it is | R9700 (gfx1201) | Radeon 8060S (gfx1151) |
|---|---|---|---|---|
| `fp8` | balance | MXFP4 dense prefill GEMMs with fp8 (e4m3) activations, incl. the rounding of folded MXFP4 exponents | MXFP4 models | skipped (no fp8 WMMA) |
| `moefp8` | balance (MoE models only) | MoE expert prefill GEMMs with fp8 activations | MXFP4 MoE (Ornith MXFP4) | skipped |
| `gdnwmma` | balance | f16-WMMA DeltaNet prefill chunks instead of the f32 chunk path | MXFP4 models and dense models of any weight format (Q4_K_M, Q5_K, Q6_K, IQ4_XS, ...; KG-1); MoE models only with MXFP4 | skipped (no kernel yet) |
| `h16` | balance | f16 FFN / DeltaNet GEMM outputs before the element-wise ops | MXFP4 models and dense models of any weight format (KG-1); MoE models only with MXFP4 | MXFP4 models, f16 weights only |
| `kvq8` | balance | q8h KV on dense models, always (not only when f16 does not fit). MoE models: f16 on the R9700; q8h on the Radeon 8060S since 0.2.5.2 (half the KV memory of f16: Ornith-1.5-35B-A3B 11.7 KiB instead of 22 KiB per token), where `WHIRL_KV=f16` keeps f16 KV in balance | dense models | dense and MoE models |
| `specsample` | balance | Requests with temperature > 0: tokens are sampled by a race keyed by (seed, position, token) and MTP drafts are drawn from the draft head's distribution (same temperature / top-k / top-p / min-p) by the same race, accepted only when they equal the sampled token: exact sampling, acceptance close to the optimum, and the text for a seed does not depend on drafts (MTP on == off). The sequence for a seed differs from precise's sampler. Off (precise): inverse-CDF sampler, greedy drafts. Greedy (temperature 0) is unchanged in every mode | MTP models | MTP models |
| `kvq4` | fast | 4-bit KV (int4 + one f16 scale per 32 values, Hadamard-rotated q / k); on the 8060S decode attention reads it through `attn_dq4` (~180 GB/s): Ornith-1.5-35B-A3B MXFP4 decode at 128k 58.5 tok/s (f16 KV 32.7), at 64k 67.0 (46.4); on the R9700 (FAST-1c) Swift-1.5 27B decode at 131k plain 30.98 tok/s (f16 KV 25.08), MTP 68.79 (63.12), prefill 128k −1.9%; KL vs f16 within the fast gate | dense and MoE | MoE (the dense model keeps q8h KV in fast: faster decode there) |
| `relaxacc` | fast | Relaxed speculative acceptance (MTP drafts; n-gram drafts stay exact). A relaxed acceptance is refused when it would end in a 6-gram already among the last 4096 tokens (repetition guard). Greedy: a draft that is not the verify row's argmax is still kept when it is among the row's top `WHIRL_RELAX_K` tokens (default 4) and p(draft) >= `WHIRL_RELAX_ALPHA` x p(argmax) (default 0.1); the token after the last kept draft is always the target's own argmax. Temperature > 0: typical acceptance (Medusa): keep the draft when p(draft) >= min(`WHIRL_RELAX_EPS` 0.09, `WHIRL_RELAX_DELTA` 0.3 x exp(-entropy)) on the request's filtered distribution (`specsample` is not used then). **Changes greedy output**: fast greedy is not plain greedy and MTP != plain; it stays deterministic for the same prompt, seed and settings (the draft-count policy then uses a fixed synthetic cycle cost, not wall-clock times; concurrent requests share draft counts and can change each other's output). `WHIRL_RELAX=0` turns it off. MoE models (Ornith-1.5-35B-A3B) take a per-GPU setting measured on task accuracy: R9700 top-4, alpha 0.1 with 2 MTP drafts per cycle (needs the one-pass check kernel; otherwise skipped), Radeon 8060S top-6, alpha 0.05 with 1 draft (checked with the one-pass check kernel, as on the R9700); `WHIRL_RELAX_K` / `WHIRL_RELAX_ALPHA` / `WHIRL_MTP_DRAFTS` / `--mtp-drafts` still override them. Fast only: precise and balance ignore `WHIRL_RELAX` (a note in the load log) | MTP models: dense; MoE top-4, alpha 0.1, 2 drafts (with the one-pass check kernel) | MTP models: dense; MoE top-6, alpha 0.05, 1 draft |
| `moeskip` | fast | MoE expert skipping (since 0.2.5.2): of the experts routed for a token only the top 6 run, the others are dropped and the kept weights renormalized (as llama.cpp's `expert_used_count`). `WHIRL_MOESKIP=0` turns it off; `WHIRL_MOESKIP=T[:M]` sets another rule: drop the experts whose renormalized weight is below `T`, the top `M` always kept (default 1; `T` = 1: exactly the top `M`). Changes the output | MXFP4 MoE (Ornith MXFP4) | MXFP4 MoE (Ornith MXFP4) |
| `headq`, `a8`, `a4` | fast | low-bit output head, W4A8 / W4A4 prefill | not yet implemented | not yet implemented |
| `q8dec` | balance, fast | int8 activations (one f32 scale per 32 values, as llama.cpp's q8_1) in the decode / verify GEMV (always part of balance and fast) | on | on |

What balance and fast change, by model type (R9700; the Radeon 8060S has no fp8 WMMA, so `fp8` /
`moefp8` are skipped there in every mode):

| Mode | Dense models (MXFP4 dense; also K-quant files such as Q4_K_M) | MoE models (Ornith-1.5-35B-A3B MXFP4) |
|---|---|---|
| precise | f16 / f32 everywhere, f16 KV | f16 / f32 everywhere, f16 KV |
| balance | `fp8` (MXFP4 files only), `gdnwmma`, `h16`, `kvq8` (q8h KV), `specsample`, `q8dec` | `fp8`, `moefp8`, `gdnwmma`, `h16`, `specsample`, `q8dec`, f16 KV |
| fast | balance + `kvq4` (q4 KV) + `relaxacc` | balance + `kvq4` (q4 KV) + `relaxacc` (R9700: top-4 / alpha 0.1, 2 MTP drafts; 8060S: top-6 / alpha 0.05) |

Balance is defined by the items it may use (fp8 and moefp8 activations, int8 decode activations,
f16 intermediates, int8 KV), not by staying bitwise close to precise. MoE balance had no `fp8` /
`moefp8` from MOE-BAL (2026-10-13) until MODES-MXFP4 (2026-10-16), which put them back: on the R9700
Ornith-1.5-35B-A3B MXFP4 balance prefill is +40% at 2k, +35% at 8k and +26% at 32k (13.0k / 13.0k /
9.6k tok/s, decode unchanged). `--balance=gdnwmma,h16,specsample` (an explicit list is used as
given) gives the previous MoE balance.

MoE balance keeps `q8dec` (int8 decode / verify activations, llama.cpp's own q8_1 scheme; MOE-BAL-3,
2026-10-15): int8 decode activations are an allowed balance item, the same numeric level as
llama.cpp, which decodes with int8 (q8_1) activations. KL and top-1 are measured as a regression
guard (current limits in [dev/testing.md](dev/testing.md)). A short-lived MOE-BAL-2 table without `q8dec`
cost about 20% of MoE balance decode on the R9700. `WHIRL_Q8DEC=0` gives f16 decode activations.

In precise mode `q8dec` is off: every matmul of a decode step, an MTP / n-gram verify or a concurrent
batch takes f16 activations into the f16 WMMA GEMM (weights decoded from the GGUF type to f16, f32
accumulation, a fixed per-row reduction order), so each row gets the same bits whatever the batch
size; a GPU whose kernels lack this path for one of the model's weight types refuses to load the
model in precise mode instead of falling back to int8. Items that do not apply to the GPU or model are logged as skipped (never an error). The
start-up log shows one line, e.g.

```
numerics: balance - enabled: fp8, gdnwmma, h16, kvq8 (q8h KV (int8 + f16 scale / 32, Hadamard-rotated q/k)); skipped: moefp8 (dense model); ...
```

and the server reports the mode in `GET /props` (`"numerics": {"mode", "label", "enabled", "skipped", "overrides", "kv", "decode", "always_on"}`; `decode` is `f16` or `q8dec`).
The per-item variables of [7.6](#env-numerics) (`WHIRL_FP8`, `WHIRL_MOE_FP8`, `WHIRL_GDN_WMMA`,
`WHIRL_FFN_H16`, `WHIRL_Q4_RELAXED`) and the debug variable `WHIRL_KV` ([7.7](#env-debug)) still work and override the mode; in precise
mode a lossy value is logged as `user-requested` and the mode reads `precise+overrides`.
Fast-only items are never taken by precise or balance, not even from the environment: there `WHIRL_RELAX` and
`WHIRL_KV=q4` are ignored, the mode's own choice stays, and the load log says
`WHIRL_X=v ignored: <item> is a fast-only item (<mode> never takes it)`.
MTP / n-gram decoding equals plain greedy decoding, and concurrent requests equal solo runs, within
each mode in precise and balance (and fast with `WHIRL_RELAX=0`; with `relaxacc` the fast output
depends on the drafts: a repeated request gives the same text streamed or not, cold or resumed from
its own prefix-cache checkpoints, but a prompt resumed from another prompt's shared prefix is
prefilled in other chunks, which can change fast output in the last bits, as concurrency can).
Fast mode is accepted on task accuracy (it must recover at least 95% of precise); the KL / top-1 limits are only a regression guard (mean KL vs precise <= 0.03 and top-1 >= 93%, checked by tools/klgate at 8k-128k on dense models; MoE models are judged against their own noise floor N: fast mean KL <= 8 N, each length's 3-window average <= 12 N, top-1 at most 8 points under N's; on the R9700 (512-row windows) Qwen3.8-27B fast has KL <= 0.0072 and top-1 >= 96.09%, Ornith-1.5-35B-A3B fast is 6.1 N on both prompts), and it does not guarantee bitwise-identical output between a concurrent and a solo run: with `relaxacc` the draft cadence depends on the load, so concurrent text can differ from solo text (best effort; precise and balance do guarantee equality). With temperature > 0, MTP decoding gives the same tokens as plain sampling
for a seed in precise and balance (with `specsample` too), whatever the prefix cache or earlier
requests; balance (`specsample`) samples by a different (equally exact) rule than precise, so its
tokens for a seed differ from precise's. Fast with `relaxacc` uses typical acceptance instead.

## <a id="chat"></a>2. `whirl chat`

```
whirl chat MODEL.gguf "PROMPT" | @PROMPT_FILE [options]
```

Generates a reply to one prompt. The prompt is wrapped in the model's chat template (user turn,
then the assistant turn opened with `<think>\n` when thinking is on, or with an empty think block
when it is off). The text streams as it is generated and stops at the end-of-turn token or after
`--max-tokens`. If the model has an MTP head, decoding is speculative (MTP + n-gram drafts); the
output is identical to plain greedy decoding. The summary at the end reports prefill and decode
speed and, with MTP, the verify cycles and draft acceptance.

| Option | Meaning |
|---|---|
| `"PROMPT"` / `@FILE` | prompt text, or `@path` of a UTF-8 file holding it (long prompts) |
| `--max-tokens N` | tokens to generate (default 64) |
| `--ctx N` | context size: prompt + generated tokens (default 8192; also `WHIRL_MAX_CTX`) |
| `--no-think` / `--think` | thinking off / on (default on; also `WHIRL_THINK=0\|1`) |
| `--no-stream` | print the reply once at the end instead of streaming it |
| `--raw` | no chat template: the prompt text is tokenized as is |
| `--tokens ID,ID,...` | token ids instead of a prompt (no template) |
| `--out FILE` | write the last prompt position's logits (f32, one value per vocabulary entry) to FILE; disables MTP |
| `--draft mtp\|dflash` | draft source (default `mtp`). `dflash`: the DFlash2 drafter GGUF (`--draft-model`) drafts up to block - 1 tokens per cycle, n-gram drafts stay on, the MTP block is not loaded; without a drafter that fits the model: MTP drafts with a warning |
| `--draft-model FILE` | DFlash2 drafter GGUF for `--draft dflash`. Wins over `WHIRL_DRAFT_MODEL` (the environment variable is only used when `--draft-model` is not given; the log says which one was used) |
| `--mmproj MMPROJ.gguf` | vision encoder (Qwen3-VL style mmproj, F16 / BF16), needed for `--image` |
| `--image IMAGE` | an image placed before the prompt text; repeatable |
| `--device SPEC`, `-dev SPEC` | GPU (also `WHIRL_DEVICE`): `pci:<bus>:<device>` as Task Manager > Performance > GPU > Physical location shows it ("PCI bus 71, device 0" = `pci:71:0`; tells identical cards apart), an index from `whirl devices`, `r9700`, `8060s`, or a part of the name (refused when it matches more than one GPU). Default: the GPU with the most GPU memory (integrated GPUs count their dedicated memory; if equal, the first one in `--list-devices`); the startup log shows which GPU it uses. |
| `--precise` / `--balance` / `--fast` / `--mode M` | numerics mode (default balance; also `WHIRL_MODE`); `--balance=ITEMS` picks items. See [numerics modes](#modes) |
| `-h`, `--help` | help |

Examples:

```powershell
.\whirl.exe chat C:\models\Swift-1.5-Qwen3.8-27B-MXFP4-A-outQ6_K.gguf "Explain TCP slow start in two sentences." --max-tokens 400
.\whirl.exe chat C:\models\model.gguf @C:\work\long_prompt.txt --max-tokens 2000 --ctx 65536 --no-think
.\whirl.exe chat C:\models\model.gguf "What is in this picture?" --mmproj C:\models\mmproj-F16.gguf --image C:\pics\cat.png
```

## <a id="bench"></a>3. `whirl bench`

```
whirl bench MODEL.gguf [options]
```

Loads the model once, then measures (1) prefill speed for each size — best of 2 after a warm-up up
to 8k tokens, one timed run above — on a mixed Chinese/English coding text, and (2) decode speed in
each mode after a short coding prompt. The token streams of all decode modes must be identical; a
difference is reported.

| Option | Meaning |
|---|---|
| `--prefill N,N,...` | prefill sizes in tokens (default `2048,8192,32768`) |
| `--decode N` | tokens generated per decode mode (default 256) |
| `--prompt TEXT` / `@FILE` | prompt of the decode runs (default: a zh/en coding question) |
| `--modes M,M,...` | decode modes: `mtp-ngram` (MTP + n-gram drafts, the default path), `mtp` (MTP only), `plain` (no MTP); default all three |
| `--no-think` / `--think` | thinking off / on for the decode prompt (default on) |
| `--draft mtp\|dflash`, `--draft-model FILE` | draft source and DFlash2 drafter, as for `chat` (with `dflash` the modes are `dflash-ngram`, `dflash`, `plain`) |
| `--device SPEC` | GPU, as for `chat` |
| `--precise` / `--balance` / `--fast` / `--mode M` | numerics mode, as for `chat` |

```powershell
.\whirl.exe bench C:\models\model.gguf --prefill 2048,8192 --decode 256 --modes mtp-ngram,plain
```

How we compare engines (interleaved runs, what to report) is in
[benchmarking.md](guide/en/benchmarking.md); measured results are in [benchmarks.md](benchmarks.md).

## <a id="serve"></a>4. `whirl serve` / `whirl-server`

```
whirl-server MODEL.gguf [options]
whirl serve  MODEL.gguf [options]      (the same program)
```

Loads the model and serves the OpenAI-compatible API with continuous batching over `--parallel`
request slots, a prefix cache in VRAM and host RAM / SSD tiers for idle sessions.

| Option | Meaning |
|---|---|
| `--host ADDR` | address to listen on. Default `127.0.0.1` (this computer only). `0.0.0.0` listens on every network: anyone who can reach the PC can use the server — there is no authentication |
| `--port N` | TCP port (default 8080). If it is taken, the server exits with code 6 before loading the model |
| `--alias NAME` | model id reported by `/v1/models` (default: the file name without `.gguf`) |
| `--device D`, `-dev D` | GPU, as for `chat` (`pci:71:0`, ...) |
| `--list-devices` | list the GPUs (index, name, memory, `pci:<bus>:<device>`) and exit |
| `-np`, `--parallel N` | concurrent request slots (continuous batching), 1–16, default 4 (1 on cards with less than 20 GiB of VRAM, see `WHIRL_VRAM_HEADROOM_MB`) |
| `-c`, `--ctx N` | size of the shared KV pool in tokens. Slots take pages on demand; when the pool is full, idle slots' prefix caches are evicted (least recently used first). Default: all VRAM left after weights and buffers, minus 768 MiB (MoE: 1.5 GiB) of the free VRAM and a margin for other programs under the Windows (WDDM) budget (`WHIRL_POOL_BUDGET_MARGIN_MB`); 262144 on the Radeon 8060S |
| `--ctx-per-slot N` | longest context of one request (default min(pool, 131072); up to 262144) |
| `--precise` / `--balance` / `--fast` / `--mode M` | numerics mode (default balance; `--precise`: f16 KV; when the f16 pool cannot hold a full request the context per request is lowered with a warning, or the server refuses to start if `--ctx` / `--ctx-per-slot` was given). See [numerics modes](#modes) |
| `--mtp-drafts N` | fixed MTP drafts per cycle, 1–10 (default: chosen per model type by a cost model) |
| `--draft mtp\|dflash` | draft source of the speculative decode (default `mtp`). `dflash`: the DFlash2 drafter GGUF given by `--draft-model` (up to block - 1 drafts per cycle; the official 27B drafter has block 8: 7 drafts); a model without a matching drafter (e.g. a MoE model), a drafter file that cannot be opened or does not fit: `mtp` with a warning. n-gram drafts stay on in both modes; greedy outputs equal plain greedy decoding. Opt-in: see [when DFlash2 helps](#dflash) |
| `--draft-model FILE` | DFlash2 drafter GGUF for `--draft dflash` (wins over `WHIRL_DRAFT_MODEL`, as for `chat`) |
| `--decode-min-tps N` | decode floor: while other requests prefill, every streaming (decoding) request keeps at least N tok/s; prefill forwards are shortened and decode cycles interleaved to hold it (default 20; `0` = off, prefill forwards are not limited). Outputs are identical for any N ([server.md](guide/en/server.md#batching)) |
| `--kv-ram-mb N` | host RAM tier of the prefix cache, MiB of pinned memory (default: 1/4 of physical RAM, at least 8 GiB or one full-length session if that is larger — about 9 GiB for the 27B model —, at most 32 GiB, and at most half of the RAM available at startup; 16 GiB on a 64 GB PC; since 0.2.2.1 every RAM tier, given or automatic, is capped at 20480 MiB, because a larger pinned RAM tier crashed on the first request on a test machine (cause under investigation); since 0.2.2.2 the automatic size is capped with an info line and an explicit size with an `adjusted:` line, and the cap comes first, then a size above half of the RAM available at startup goes to half of it; integrated GPUs: OS-visible RAM / 8 within [one max-context entry (about 6 GiB for the 27B model at 262k), 16 GiB], at most 1/4 of the RAM available at startup, off under 32 GB of OS-visible RAM (the BIOS VRAM carve-out does not count; 8 GiB on a 64 GB machine)). The startup log prints the chosen size and why. Idle sessions are copied there and restored instead of prefilled again. `0` disables both host tiers. **Radeon 8060S** (integrated GPU): on by default with the size above (the KV pool is the BIOS carve-out, the tier is separate pinned OS RAM; a 128k session is restored from RAM or SSD instead of being prefilled again); `--kv-ram-mb 0` turns both host tiers off, `--kv-ssd-gb 0` / `--kv-ssd-mode off` only the SSD tier |
| `--kv-ssd-dir PATH` | SSD tier directory (default `%LOCALAPPDATA%\whirl\kvcache`); at most 217 characters (UTF-16: every letter or Chinese character counts 1), longer is refused at start |
| `--kv-ssd-gb N` | SSD tier size cap in GiB (default 64; `0` = no SSD tier) |
| `--kv-ssd-mode M` | when the SSD tier writes: `shutdown` (default; only reused entries are ever written: when WHIRL is closed — Ctrl+C, console window closed, logoff, OS shutdown; the last three allow only about 5 s — when RAM must evict them, and after about 5 minutes idle; a one-shot prompt is never written), `always` (idle sessions go to the SSD after `--kv-ssd-delay`), `off` (no SSD files). See [how the SSD tier stores sessions](#ssd-tier) |
| `--kv-ssd-delay SEC` | `--kv-ssd-mode always`: write a session to the SSD once it has been unchanged for SEC seconds (default 300). A session that is used again sooner is served from RAM and never written |
| `--mmproj FILE` | vision encoder (Qwen3-VL style mmproj GGUF, F16 / BF16). `image_url` parts (`data:` URLs with base64 PNG / JPEG / …) become image tokens. Weights stay in pinned host RAM; nothing goes to VRAM until an image arrives |
| `--vis-idle-s N` | release the vision encoder after N seconds without images (default 60) |
| `--vis-mode M` | `auto` (default), `resident` (encoder weights in VRAM), `stream` (layer by layer) |
| `--vis-cache-mb N` | host cache of image embeddings, keyed by content hash, MiB (default 1024) |
| `--allow-local-images` | also accept local file paths / `file://` URLs as image sources (off by default; `http(s)` image URLs are never fetched) |
| `--cors-origin ORIGIN` | let web pages from `ORIGIN` (e.g. `https://app.example.com`) call the server from a browser; repeatable. By default only pages served from `http(s)://localhost`, `127.0.0.1` or `[::1]` (any port) get CORS headers (their `Origin` is echoed back, never `*`); other web pages, including `file://` pages, cannot read responses. `*` restores the behaviour before v0.1.4 (`Access-Control-Allow-Origin: *` for every page). A `POST` from a page whose `Origin` is not allowed is refused with 403 (it is not run), including "simple" `text/plain` requests that need no preflight. Non-browser clients (SDKs, curl, IDE agents) send no `Origin` and are not affected. Local image files (`--allow-local-images`) are never read for a request from a web page other than a localhost page, whatever `--cors-origin` allows |
| `--allow-host NAME` | also answer requests whose `Host` header is `NAME` (repeatable; `*` = any). By default the server answers `localhost`, `127.0.0.1`, `[::1]` and the `--host` address (any IP address with `--host 0.0.0.0`); other names get 403. This blocks DNS rebinding (a web page whose own domain is made to resolve to 127.0.0.1). Use it when clients reach the server by a host name, e.g. `--host 0.0.0.0 --allow-host mypc.lan` |
| `--log-file PATH` | log file (default `%LOCALAPPDATA%\whirl\server.log`); the log also goes to the console |
| `-h`, `--help` / `-V`, `--version` | help / version |

Examples:

```powershell
# 27B model, 4 slots, default tiers
.\whirl-server.exe C:\models\Swift-1.5-Qwen3.8-27B-MXFP4-A-outQ6_K.gguf --port 8080

# one user, long contexts, no SSD tier
.\whirl-server.exe C:\models\model.gguf -np 1 --ctx-per-slot 262144 --kv-ssd-gb 0

# with image input
.\whirl-server.exe C:\models\model.gguf --mmproj C:\models\mmproj-F16.gguf
```

### <a id="dflash"></a>DFlash2 drafts (`--draft dflash`): when they help

DFlash2 is an optional second draft source for Qwen3.8-27B (dense only; MoE models such as Ornith
have no drafter and keep MTP). A small block-diffusion drafter proposes up to 7 tokens per cycle
from the target's hidden states; the target verifies them exactly like n-gram drafts, so the text is
the same as without drafts (greedy: plain greedy decoding of the same numerics mode; sampling: the
same text for the same seed). Only the speed changes, and not always for the better. Compared with
the default MTP drafts on the R9700:

| Workload | DFlash2 vs MTP |
|---|---|
| one user, short / medium context, English or predictable output (code, lists, repeated structure) | faster |
| mostly-Chinese output | slower |
| 4 concurrent users | slower |
| long context (37k+ tokens) | slower (acceptance drops) |

Use it for a single user with short or medium prompts and English-heavy or predictable output; keep
the default `mtp` for several users, long contexts or mostly-Chinese replies. Costs: about 1.9 GiB of
VRAM (drafter weights, target-feature capture, an 80 MiB context ring per slot), so the KV pool is
smaller; the startup log prints the drafter's share and the VRAM fit check counts it. The MTP block
is not loaded in this mode.

Drafter: download `Qwen3.8-27B-DFlash2-Q8_0.gguf` from the Hugging Face repository
`incoai/Qwen3.8-27B-DFlash2-GGUF` and pass it with `--draft-model FILE`. A Q4_K_M drafter is untested;
an MXFP4 `fc.weight` is refused. A drafter whose tensors do not match its own metadata, or a file
that cannot be opened, is refused with a warning and the MTP drafts are used.

Memory note: with the defaults the server pins about a quarter of the host RAM for the RAM tier
(8–32 GiB, at most half of the RAM free at startup; 16 GiB on a 64 GB PC; plus about 0.9 GiB when `--mmproj` is given) and may use up to 64 GiB on the SSD. Use `--kv-ram-mb` /
`--kv-ssd-gb` to shrink or disable the tiers on machines with less memory or disk space.

### <a id="endpoints"></a>Endpoints

Base URL `http://127.0.0.1:8080/v1`. Any API key is accepted (there is no authentication).

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | messages, streaming (SSE) or not, tools / tool calls, thinking (`reasoning_content`), images (with `--mmproj`) |
| `POST /v1/completions` | raw prompt, no chat template |
| `GET /v1/models` | the one loaded model (id = `--alias`); `meta.n_ctx` is the context per slot |
| `GET /health` | answers immediately even while busy; reports the busy state and queue length; on Windows `vram` (the last video memory sample: `local_mib`, `budget_mib`, `shared_mib`, `spill`) and `startup` (effective values after the startup fit: `ctx_per_request`, `pool_tokens`, `parallel`, `kv_ram_mb`, `wddm_margin_mib`, `other_processes_mib`, `display_attached`, `adjusted`: the settings the server lowered; `wddm_margin_mib` is the margin the KV pool was sized with, `other_processes_mib` what other processes used at startup) |
| `GET /props` (also `/v1/props`) | read-only, llama.cpp-server-style subset for clients that auto-detect the context length: `default_generation_settings.n_ctx` (context per slot), `default_generation_settings.model` and `model_alias` (= `--alias`), `total_slots`, `model_path` (file name only, never a directory), `modalities`, `build_info`, and the `startup` object as in `GET /health` |
| `GET /version` | `{"version":"0.2.2.1","name":"whirl"}` |
| `OPTIONS` (CORS preflight) | supported (allowed origins: see `--cors-origin`) |

LM Studio (`/api/v1/models`) and Ollama (`/api/tags`, `/api/show`, `/api/version`) native endpoints
are not emulated (a client that found them would switch to an API WHIRL does not have): they answer
404, and the server logs the first probe of each path once at `I` level instead of a warning per
request. Point such clients at the OpenAI-compatible base URL above.

Request parameters: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `max_tokens` /
`max_completion_tokens`, `stop`, `stream`, `tools`, `tool_choice`,
`chat_template_kwargs.enable_thinking` (or top-level `enable_thinking`), `reasoning_effort`,
`preserve_thinking`. Without sampling parameters the model card's recommended values apply. With
`temperature` 0 the output equals `whirl chat` token for token. `presence_penalty` /
`frequency_penalty` are accepted but ignored; `n` must be 1; `logprobs`, `response_format` and
enforced `tool_choice: "required"` are not supported. `stop` takes at most 16 strings of at most
256 bytes each (more: HTTP 400); a `temperature` below 0.001 is greedy. Responses add
`usage.cached_tokens` and a llama.cpp-style `timings` object. Details: [server.md](guide/en/server.md#sampling).

Thinking and reasoning effort can be given in any of these forms (applied in this order; a later one
overrides an earlier one): `chat_template_kwargs.{enable_thinking, reasoning_effort}`, the
OpenRouter / OpenAI Responses-style object `"reasoning": {"effort": "...", "enabled": true|false}`,
top-level `enable_thinking`, top-level `reasoning_effort`. Effort values (case-insensitive):

| Value sent | Effort used |
|---|---|
| `xhigh`, `high`, `max`, `ultra` | xhigh (the default when none is given) |
| `medium` | medium |
| `low`, `minimal` | low |
| `none` (or `"reasoning": {"enabled": false}`) | thinking off |

An unknown effort value does not fail the request: the server logs a warning and uses the default.
Effort only changes the prompt of models whose chat template supports it (Qwen3.8); a valid effort does
not turn thinking back on when it was switched off.

```powershell
$body = '{"messages":[{"role":"user","content":"What is 2+3?"}],"temperature":0,"max_tokens":200}'
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

### <a id="prefix-cache"></a>Prefix cache: what a new request reuses

DeltaNet layers can only resume where the server saved a **checkpoint** of their state (details:
[kv-and-caching.md](guide/en/kv-and-caching.md#checkpoints)). Per slot: the end of the prompt
(`prompt-end`: the same prompt again, e.g. regenerate), the end of the answer (`gen-end`: the next
chat or agent turn) and, since 0.2.0, a **tail checkpoint** near the end of every prompt of 4096
tokens or more. In `--precise` (since 0.2.2) the next turn does not resume at `gen-end`: it resumes at the
previous prompt's tail checkpoint (kept for every prompt there) and re-prefills the rest, so the output stays
bitwise identical to a cold run; in balance / fast it resumes at `gen-end` (faster, numerically equivalent to a
cold run, not bitwise). Shared between sessions: long system messages and prefixes common to earlier
sessions.

**Long-document Q&A.** Ask several questions about the same long document, each as its own request
(`document + question` in one user message, no system message): the second question resumes from
the first one's tail checkpoint (the start of its last 1024-token chunk, 257 to 1280 tokens before
the prompt end) and prefills only the rest, instead of the whole document. On a 128k document that
is about 1.1k tokens instead of 131k. Conditions: the questions
differ only after that point (a question up to about 256 tokens always qualifies; put a long
question, or the document, in a system message of 2048+ tokens otherwise), and the slot keeps 3 or
more checkpoints (default: 4 with one slot, 3 with 2 to 4 slots). The output is the same as without
the cache: the tail checkpoint lies on the cold-run chunk schedule (precise and balance stay bit
identical to a cold run). Each per-slot checkpoint takes 150.6 MiB of VRAM for Qwen3.8-27B and
63.8 MiB for Ornith-1.5-35B-A3B; the startup log lists the count and size, and the VRAM fit lowers
the count to 2 (tail checkpoint off) when the KV pool would otherwise be small. `WHIRL_TAIL_CK=0`
turns it off (debugging).

### <a id="ssd-tier"></a>How the SSD tier stores sessions

- **When it writes.** `--kv-ssd-mode shutdown` (default): only reused entries are ever written to
  the SSD — an entry whose prefix was restored at least once, a resumed session, or a shared
  system-message checkpoint other requests attached, with at least 2048 tokens. They are written
  when WHIRL is closed (Ctrl+C, console window closed, logoff, OS shutdown), so the next start finds
  them; when the RAM tier is full and has to evict one (in the background, instead of dropping it,
  subject to the size cap below); and after about 5 minutes with no request (none running, none
  arriving), in the background, one at a time — a request that arrives stops it (it waits at most
  for the one write already running), and nothing more is written while the server stays idle.
  A one-shot prompt is never written, in any of these cases: it lives in the RAM tier only and is
  gone after a restart. Ctrl+C allows a full flush (up to 60 s); closing the console window, logging
  off or shutting down Windows allow only about 5 s (Windows ends the process then), so a large
  backlog may be only partly written — Ctrl+C is the way to guarantee a full write. A crash loses
  what is only in RAM. `always`: an idle session's entry is written once it has been unchanged for
  `--kv-ssd-delay` seconds (default 300, 5 minutes). A conversation whose next request comes within that time is served from RAM and
  costs no disk write; under RAM pressure an entry that is not due yet is written (if it has at
  least 2048 tokens) or dropped instead of being kept. `always` writes only sessions worth keeping: one whose
  prefix was reused (restored) at least once, or that was resumed by a follow-up turn; a one-shot prompt nobody
  came back to is never written (a benchmark stream of distinct prompts writes about nothing). A graceful stop
  writes the most recently used sessions first. `off`: no SSD files at all (the RAM tier
  still works). Why: a benchmark or an agent that sends many different long prompts would
  otherwise write several GB per request (hundreds of GB in minutes), which wears the SSD.
- **Size cap, expiry.** The directory never holds more than `--kv-ssd-gb` (default 64 GiB) on
  disk, counted as real allocated bytes (shared blocks are holes in the sparse files and are not
  counted twice). When it is full, the least recently used session is deleted (together with the
  files that borrow its blocks); files of other models, builds or KV formats are deleted first, and
  so are files written with another per-slot context (`--ctx` / `--parallel`, or a smaller context
  chosen for the free VRAM): those are kept, counted against the cap and used again by a server with
  that context. A session in RAM whose file does not fit the cap is not written (it stays in RAM only;
  logged once). Files not used for 7 days are deleted automatically (at start and hourly); files that
  cannot be used (half-written by a crash, corrupt, not a WHIRL cache file) are deleted at start. The
  start-up log has one line with the files and GiB on disk, the cap and what was removed and why.
- **Only what changed is written.** A continued conversation writes its new KV pages and the
  changed checkpoint, not the whole session again. KV blocks that another file on the SSD already
  holds for the same token prefix (a shared system prompt and tool definitions, the part before a
  retry or a compact) are not written again: the new file refers to them (the file is sparse, the
  block is read from the other file). A block is shared only when its token prefix matches and
  its 128-bit content hash is equal.
- **Superseded sessions.** When an agent trims its history (same system prompt and first task
  message, the middle dropped, the new conversation clearly shorter), the older session is cut down
  to the shared part once the new conversation has finished its second turn and the old one has not
  been used since. A new conversation that shares only the system prompt (a compact that replaces
  the history with a summary, or simply another conversation with the same system prompt, such as a
  subagent running while the main agent waits) never cuts the older session: it is kept whole and only
  evicted first when the RAM or SSD tier needs room (and not written to the SSD on a RAM eviction);
  any use of it undoes that. Retries, regenerations, edits of the last message and other system
  prompts never trigger this. `WHIRL_KV_SUPERSEDE=0` turns it off.
- **Short sessions** (under 2048 tokens, `WHIRL_KV_TIER_MIN`) are not kept: prefilling them again
  is about as fast as restoring them.
- **Safety.** The cache matches token prefixes exactly; a restored entry is the very bytes that were
  saved. Every file has a checksummed token list and a header written last (behind flush barriers,
  so a crash or power loss never leaves a valid header over other bytes); a file cut short, a file
  whose shared block is gone or no longer matches its recorded hash, or a file from another build,
  model, mode or KV format is never restored (other builds' files are counted against the cap and
  deleted first). The KV and checkpoint data itself is not checksummed on read: these checks catch
  crashes, power loss, truncation and stale files, not bit rot or a failing disk silently changing
  bytes inside a file. Against those faults the tier relies on the drive and file system.
- **One server per directory.** A second server pointed at a directory in use (`whirl.lock`) runs
  without an SSD tier and says so in the log; give each server its own `--kv-ssd-dir`.
- **Write volume.** The log's `kv tier |` line and `GET /props` (`kv_ssd.bytes_written`,
  `bytes_shared`, `bytes_used`, `entries`, `superseded`) show the bytes written to the SSD since
  start and the bytes shared instead of written.
- **Delete by hand.** Stop the server and delete the `*.wkv` files (or the whole directory); the
  tier starts empty. Nothing else is stored there.
- **Privacy.** The files hold your prompts as token ids (readable by anyone who can read the files)
  and their KV data. They are in your user profile with its permissions. To remove them, stop the
  server and delete the directory; `--kv-ssd-mode off` never writes them.

### <a id="stop"></a>Stopping the server

Press **Ctrl+C** (or Ctrl+Break, or close the console window; logging off and shutting down Windows
do the same). The server then stops gracefully:

1. new and queued requests are answered with HTTP 503;
2. running requests finish;
3. finished sessions are copied to the RAM tier, and the RAM-tier entries not yet current on the SSD
   are written now — with the default `--kv-ssd-mode shutdown` every reused entry (a one-shot prompt
   is not written), for at most 60 seconds; with `always` the entries its seen-once filter keeps, for
   at most 10 seconds (the log says `shutdown: tier writes done …`).
   The flush starts after the running requests have finished, and the Ctrl+C handler waits 120 s in
   all: a very long prefill still running at Ctrl+C can leave no time for the flush (the cache is
   lost, never corrupted).

The next start therefore restores recent conversations from the SSD instead of prefilling them
again. A second Ctrl+C exits immediately. When the console window is closed, or on logoff / OS
shutdown, Windows ends the process after about 5 seconds regardless, so only what fits in those
seconds is written (Ctrl+C allows the full flush). Killing the process (Task Manager, `taskkill /F`) skips
all of this; there is no shutdown endpoint.

## <a id="other"></a>5. `whirl devices`, `selftest`, `seqtest`, `vis-encode`

| Command | What it does |
|---|---|
| `whirl devices` | lists the AMD GPUs the driver reports (index, name, architecture, memory, compute units), whether this build has GPU kernels for each of them, whether it is integrated, and which one is the default. Use it first to check the driver and the GPU |
| `whirl selftest MODEL.gguf [--device SPEC]` | bitwise self-checks of the GPU kernels on the model's own weights: int8 vs f32 GEMV error, multi-token GEMV == one-token GEMV, prefill GEMM invariance over all configurations, MoE token-tile invariance, grouped vs per-query decode attention. Prints `selftest: ok` or FAIL (exit code 1) |
| `whirl seqtest MODEL.gguf [--decode N] [--device SPEC]` | runs the multi-request (server) paths against single-request runs on two prompts: segmented prefill, batched decode rows, batched verify with literal drafts. Every token must match; prints `seqtest: ok` or FAIL (exit code 1). `--decode N`: tokens per sequence (default 24) |
| `whirl vis-encode MMPROJ.gguf IMAGE [OUT.f32] [--reps N] [--mode auto\|resident\|stream]` | diagnostic: encodes one image with the vision encoder and reports the time; `OUT.f32` receives the projected embeddings; `--reps N` repeats the encode N times |

## <a id="exit-codes"></a>6. Exit codes and error messages

Common failures print a plain-language message (what happened and what to do) and end with a
distinct exit code:

| Code | Meaning | Examples and what to do |
|---|---|---|
| 0 | success | |
| 1 | other error; `selftest` / `seqtest` FAIL | |
| 2 | bad command line | unknown option, missing `MODEL.gguf`, prompt + `--max-tokens` longer than `--ctx`, a `--host` address that does not belong to this computer |
| 3 | GPU / driver problem | no AMD GPU, no kernels for this GPU's architecture, `amdhip64_7.dll` missing or too old (install AMD Software: Adrenalin Edition 26.8.1 or newer), GPU busy |
| 4 | model file problem | file not found, not a GGUF, unsupported architecture (only `qwen35` / `qwen35moe`), unsupported tensor type (for example NVFP4), truncated file |
| 5 | out of GPU memory | weights or KV cache do not fit: try a smaller `--ctx`, fewer server slots, or a smaller quantization |
| 6 | server port in use | another program listens on `--host`:`--port` (checked before the model loads): use another `--port` |

The executables load the AMD GPU runtime (`amdhip64_7.dll`, installed with the graphics driver)
on demand and check it at start, so a missing or old driver is reported as code 3 rather than as a
Windows "DLL not found" dialog. Everything else, including the C++ runtime, is linked statically.

## <a id="env"></a>7. Environment variables

Every variable is read as `WHIRL_<NAME>` by both programs. Set them in PowerShell with
`$env:WHIRL_MODE = "precise"` before starting the program. **Normal use needs none of them**; the
defaults are the tested, fastest paths. Variables marked *(A/B)* or *(diagnostic)* exist for
experiments and measurements.

### 7.1 GPU and loading

| Variable | Meaning |
|---|---|
| `WHIRL_DEVICE=SPEC` | GPU to use: `r9700`, `8060s`, an index, or a name / gfx substring (= `--device`; default: the GPU with the most GPU memory) |
| `WHIRL_HIP_DEVICE=N` | device index, bypassing device matching and the one-process-per-GPU lock |
| `WHIRL_GPU_SHARE=1` | do not wait for other WHIRL processes on the same GPU |
| `WHIRL_GPU_WAIT=S` | seconds to wait for another WHIRL process to free the GPU (default 1800) |
| `WHIRL_MODE=precise\|balance\|fast[:ITEMS]` | numerics mode (= `--precise` / `--balance` / `--fast` / `--mode`; default balance). See [numerics modes](#modes) |
| `WHIRL_PREFILL_BATCH=N` | prefill batch rows (default 4096, up to 16384); the CLI and the server prefill on the same schedule, a forward is at most this minus 256 rows (CLI-SCHED) |
| `WHIRL_PREFILL_BATCH` below 1280 (server) | raised to 1280 with a warning: the scheduler's largest prefill forward is a 1024-row chunk plus a 256-row tail |
| `WHIRL_MAX_CTX=N` | default context size of `chat` (= `--ctx`; default 8192) |
| `WHIRL_CODE_OBJECT=FILE` | development: load the GPU kernels from this code object instead of the built-in one |
| `WHIRL_MOE_FP8=0\|1` | MoE models with MXFP4 experts: expert prefill with fp8 activations (item `moefp8`: on in balance and fast, off in precise; fp8 is the faster path — about 11.7k vs 8.6k tok/s at 2k tokens for Ornith MXFP4). Affects prefill only |
| `WHIRL_MOE_RBF=0` | MoE models with MXFP4 experts on the fp8 expert prefill: use the tile-major grouped GEMM grid instead of the row-block-fast one (default row-block-fast; same output bits, faster prefill). Affects prefill only |
| `WHIRL_MOER_Q8=0` | MoE models with Q8_0 experts (e.g. Qwen4-35B-A3B) on the R9700 (gfx1201): run the Q8_0 expert prefill as separate gate, up, activation and down launches instead of the fused gate + up + SwiGLU grouped GEMM (default fused; same output bits in every mode, faster prefill). Affects prefill only |
| `WHIRL_MOE_MXW=0` | MoE models with MXFP4 experts: use the generic MXFP4 expert decode kernels instead of the whole-block ones (default whole-block). Affects decode / verify |
| `WHIRL_MOE_WIDE=1` | MoE models, balance / fast: verify batches up to 32 rows (default 16), the 17–32-row batches on the int8 decode experts like a 1-token decode. Same output; about 2% slower at four users on Ornith-1.5-35B-A3B (each row reads its own experts), so off by default |
| `WHIRL_VRAM_LIMIT_MB=N` | simulate a GPU with N MiB of VRAM (e.g. `16384` on an R9700 for a 16 GB RX 9070 XT): free / total VRAM, the WDDM budget and this process's allocations are capped at N, so loading, KV-pool sizing and the automatic prefill-batch / checkpoint reduction behave as on that card. Off by default |
| `WHIRL_UMA_CHECK=0` | Radeon 8060S: skip the check that the model, its buffers and the KV cache fit the GPU memory set in Armoury Crate / the BIOS (the dedicated carve-out), and the KV cache cap that keeps it there. Unsupported: memory beyond the carve-out is slower, and with a small carve-out the GPU runtime fails with hipError 719 |
| `WHIRL_FAKE_DEDICATED_GB=N` | test: pretend the Radeon 8060S has N GiB of dedicated GPU memory (e.g. `0.5`), to see the refusal message or the reduced KV cache without changing the BIOS. Off by default |
| `WHIRL_EMBD_HOST=0` | keep the token embedding table in VRAM (default: pinned host memory; the server declares its size with the other pinned memory so Shared Usage monitoring can subtract it) |
| `WHIRL_TUNE_COLD=1` | autotune: evict the cache before each timing *(diagnostic)* |
| `WHIRL_TUNE_MASK=BITS` | autotune: mask of the candidate GEMM configurations *(diagnostic)* |

### 7.2 Thinking

| Variable | Meaning |
|---|---|
| `WHIRL_THINK=0\|1` | thinking off / on for `chat` and `bench` (default on; = `--no-think` / `--think`) |

### 7.3 Speculative decoding

The output always equals plain greedy decoding (with sampling: the same distribution). Background:
[speculative-decoding.md](guide/en/speculative-decoding.md).

| Variable | Meaning |
|---|---|
| `WHIRL_MTP=0` | plain decoding, no MTP drafts |
| `WHIRL_MTP_DRAFTS=N` | fixed MTP drafts per cycle, 1–10 (default: cost model, up to 8 for dense, 1 for MoE; MoE fast on the R9700: 2) |
| `WHIRL_MTP_ADAPT=auto\|N` | draft count from the cost model, or ceil(recently accepted + N) |
| `WHIRL_MTP_PMIN=P` | end a draft chain at a draft whose probability is below P (after `WHIRL_MTP_NMIN` drafts) |
| `WHIRL_MTP_NMIN=N` | drafts always made before `WHIRL_MTP_PMIN` applies |
| `WHIRL_MTP_BATCH_DRAFTS=d1,d2,...` | most drafts per cycle with 1, 2, … decoding slots (server) |
| `WHIRL_MTP_Q4=0` | keep the MTP block's Q6_K / Q8_0 matrices (default: Q4_K copies, used for drafts only) |
| `WHIRL_DRAFT_HEAD=q4` | Q4_K draft head instead of the 2-bit one |
| `WHIRL_MTP_FULLHEAD=1` | drafts use the full output head |
| `WHIRL_DRAFT_VOCAB=off\|64k\|48k\|FILE\|N` | MTP draft head over a frequency subset of the vocabulary. Default: the 64k subset embedded in the executable, used for qwen35 models, dense and MoE (MoE since 0.2.5.2), with the 2-bit draft head and a 248,320-token vocabulary (outputs unchanged). `off` = full draft head; `48k` = `draft_vocab\subset_48k.bin` next to the exe; FILE = uint32 little-endian token ids; N = the first N rows |
| `WHIRL_NGRAM=0` | no n-gram (prompt-lookup) drafts |
| `WHIRL_DRAFT_MODEL=FILE` | DFlash2 drafter GGUF for `--draft dflash` when `--draft-model` is not given (debug override; `--draft-model` wins) |
| `WHIRL_DFLASH_PMIN=P` | `--draft dflash`: end the DFlash2 draft walk at a token whose probability is below P, 0..1 (default 0: the whole block) *(debug)* |
| `WHIRL_DFLASH_NMIN=N` | `--draft dflash`: fewer than N drafts in a block = no drafts that cycle (default 0) *(debug)* |
| `WHIRL_DFLASH_WARM=N` | server, `--draft dflash`: rows a slot's drafter context needs after a restore / reset before it drafts again (default 64) *(debug)* |
| `WHIRL_DFLASH_CAPTURE_ROWS=N` | `--draft dflash`: target-feature capture rows per forward, at least 16 (default: the drafter's window, 2048; at most the prefill batch). Smaller values save VRAM but leave gaps in the drafter context after long prefills *(debug)* |
| `WHIRL_NGRAM_MIN=N` | minimum matched suffix for an n-gram draft (default 3) |
| `WHIRL_NGRAM_SLOPE=X` | prior cost of one more n-gram verify row, relative to a 1-draft cycle, until n-gram cycles are timed (default 0.015; Radeon 8060S 0.12) |
| `WHIRL_NGRAM_MAX=N` | most n-gram drafts per cycle (default 15) |
| `WHIRL_NGRAM_FORCE=1` | take every n-gram proposal *(A/B)* |
| `WHIRL_NGRAM_DEBUG=1` | log every decode cycle to stderr *(diagnostic)* |

### 7.4 Server

| Variable | Meaning |
|---|---|
| `WHIRL_NO_PREFIX_CACHE=1` | disable the prefix cache |
| `WHIRL_PREFIX_CACHE_VERIFY=1` | re-prefill after every cache hit and compare *(diagnostic)* |
| `WHIRL_COLD_RESUME=0\|1` | resume a cached conversation only from checkpoints that are bitwise equal to a cold prefill (default: on in `--precise`, off otherwise; `0` in precise restores the faster but not bitwise 0.2.1 behaviour) |
| `WHIRL_SERVE_CKPTS=N` | prefix checkpoints per slot (default 4 with one slot, 3 up to 4 slots, else 1; at most 8; 3 or more keep a [tail checkpoint](#prefix-cache)) |
| `WHIRL_SYS_MIN=N` | system messages of at least N tokens get their own checkpoint (default 2048, 0 = off) |
| `WHIRL_SYS_CKPTS=N` | shared prefix checkpoints kept in VRAM (default 2) |
| `WHIRL_SYS_LCP=0` | no checkpoints at prefixes common to sessions |
| `WHIRL_CKPT_HOST=1` | keep prefix checkpoints in pinned host memory instead of VRAM |
| `WHIRL_HIP_CACHE_LIMIT=0` | keep the HIP runtime's own cache of freed GPU memory (R9700: it kept 0.87 GiB of a 3.91 GiB KV pool shrink, Swift-1.5 27B). By default whirl-server sets `GPU_RESOURCE_CACHE_SIZE=256` (MiB) for its process, unless you set it, so memory it frees (a KV pool re-allocated smaller) goes back to Windows (0.2.2.2). Measured on the R9700 (Swift-1.5 27B MXFP4, another program taking 4 GiB): with the limit the first request after the governor re-allocated the KV pool ran at 17-69 instead of 89 tok/s (3 of 3 runs) and the next ones at full speed in 2 of 3; with `=0` a 3.91 GiB shrink returned only 3.04 GiB and the pool's grow-back went over the budget (3 of 3, on the build before the 0.2.2.2 fix that makes the governor act on such a grow-back at once; not re-measured), so `=0` is not recommended while the governor is on. Radeon 8060S (the limit is the only change there): prefill at 2k / 32k and decode -1.9% to +0.6% on average over 3 rounds against 0.2.2.1 (one Swift 2k prefill round -5.7%), and with `--mmproj` the generated text of each of 5 images (the encoder released and loaded again twice) is the same as in 0.2.2.1 (Swift-1.5 27B and Ornith-1.5-35B-A3B, 1 run each; timings not measured there). R9700 with `--mmproj` (final 0.2.2.2 build, 2 runs per model): the first image after the encoder's idle release (1920x1080) took 3.58-3.59 s with Swift-1.5 27B and 1.56 s with Ornith-1.5-35B-A3B, vs 3.56 s and 1.53 s in 0.2.2.1 (1 run each), with no governor action in 4 of 4 runs, see CHANGELOG |
| `WHIRL_GOVERNOR=0` | turns the server's runtime memory governor off (0.2.2.2): when the WDDM budget drops while the server runs, it frees cache, queues new requests and re-allocates the KV pool smaller when every slot is idle, and grows it back when the budget recovers (server guide, section 7) |
| `WHIRL_POOL_BUDGET_MARGIN_MB=N` | room kept free under the Windows (WDDM) video memory budget for other programs to grow, when the KV pool is sized and re-checked. Default: the larger of 2048 MiB (3072 when a monitor is attached to the GPU) and 6% of the budget. Other programs' VRAM at startup that the budget does not show yet is kept free on top |
| `WHIRL_POOL_RESERVE_MB=N` | old free-VRAM-only rule: VRAM left free when the KV pool is sized, with the WDDM budget, its margin and the pool re-check turned off (default reserve 768, MoE 1536). To keep more room for other programs, use `WHIRL_POOL_BUDGET_MARGIN_MB` |
| `WHIRL_VRAM_HEADROOM_MB=N` | extra VRAM kept free for the desktop and other programs, on top of the reserve and the WDDM margin. Default 0 (since 0.2.2.1 the WDDM margin covers the desktop: 3 GiB when a monitor is attached; it was 1536 on cards with less than 20 GiB). Cards with less than 20 GiB (16 GB RX 9070 / 9070 XT / 9060 XT) still default to `--parallel 1` (the KV format is the mode's, as on any card) |
| `WHIRL_PREFILL_CHUNK=N` | most rows per merged prefill forward (multiple of 1024, default 2048, MoE models 4096 on the Radeon 8060S and the R9700; capped at the prefill batch) |
| `WHIRL_SEG_PREFILL=0` | prefill each request on its own instead of several in one forward |
| `WHIRL_GATHER_MS=MS` | window to gather a burst of new requests (default 30, 0 = off) |
| `WHIRL_DECODE_MIN_TPS=N` | decode floor per streaming request while others prefill (= `--decode-min-tps`, default 20, 0 = off) |
| `WHIRL_GDN_REPLAY=0` | DeltaNet verify with snapshot sets instead of replaying kept rows. Not set: replay on the Radeon AI PRO R9700 in every mode; on the Radeon 8060S replay for dense models (Swift) in balance and fast mode, snapshot sets in precise mode, for MoE models (Ornith) and when `WHIRL_E1` is set. In balance the replay replaces the select mode of the default E1 lookahead (E1 itself keeps running, on replay rows); Swift balance measured +3.04 % +-2.40 decode at 8k. `=1` replays in every mode where the build has the replay kernels. The server logs one `DeltaNet verify mode: ...` line at startup on the Radeon 8060S saying which runs, what E1 does with it and why. Balance and fast outputs may change with this setting (the drafting order changes); precise output does not depend on it |
| `WHIRL_SNAP_SETS=N` | minimum number of recurrent-state snapshot sets (with `WHIRL_GDN_REPLAY=0`) |
| `WHIRL_SLOT_DRAFTS=1` | split the draft budget between slots by expected acceptance |
| `WHIRL_SPEC_ACC=host\|pinned\|gpu\|gpu-zc\|check` | where a draft cycle's accept decision is made; the reply is the same with every value *(A/B)*. `host` (or `0`, default): the host path after a pageable read of the verify's control words; `pinned` (`1`): the same with a pinned-memory read; `gpu` (`2`): a GPU kernel decides the greedy slots (sampling slots always decide on the host; relaxed-acceptance slots too, except in a `WHIRL_E1` cycle on a build with `spec_accept_relax_rows`, the Radeon 8060S, where the GPU decides them by the same rule); `gpu-zc` (`3`): `gpu`, with the kernel writing straight into pinned host memory (zero copy; what `WHIRL_E1=2` uses, so it is the mode MoE models on the Radeon AI PRO R9700 and the Radeon 8060S run with by default); `check` (`4`): the GPU and the host path both decide and every cycle is compared (the host result is used; differences are logged as `spec-acc check`; for a relaxed-acceptance slot the GPU decided in a `WHIRL_E1` cycle the GPU result is used and the comparison is a diagnostic only). A GPU result out of range is logged as `spec-acc fallback` and decided on the host. With `gpu`, `gpu-zc` or `check`, every finished request logs a `spec-acc stats` line. Any other value warns and uses `host` |
| `WHIRL_E1_GROW=<fraction>` | with `WHIRL_E1=2` on the Radeon 8060S and an automatic MTP draft count (Swift): how much a clamped cycle may give away, summed, before the lookahead restarts at the larger draft count the policy asks for, as a fraction of a cycle (default `0.02`, about the host time the lookahead hides); `0` restarts on every growth (the rule before the clamp), a large value never restarts while a request decodes. Greedy replies are the same with every value in precise and balance *(A/B)*; fast may change. The server logs `decode: WHIRL_E1_GROW=...` at startup; a value that is not a number `>= 0` warns and keeps the default |
| `WHIRL_E1=0\|1\|2` | `1`: a draft cycle of one greedy request takes its inputs (next token, positions, MTP rows, DeltaNet replay rows) from the GPU's accept result instead of host values; still one cycle at a time. `2`: the same, and one cycle ahead - the next draft cycle is submitted before the host has read the last one, so the GPU does not wait for the host between cycles (the host reads each cycle from pinned memory the accept kernel wrote; the last cycles before `max_tokens`, a cycle the n-gram drafter takes and every cycle while another request is active run as with `1`; a request that ends by a stop token or stop string has one unused cycle behind it, and its end-of-reply checkpoint keeps no logits row). Not set: `2` for MoE models (Ornith) on the Radeon AI PRO R9700 and the Radeon 8060S in precise and balance mode, **on the R9700 below `65536` tokens of context and on the Radeon 8060S below `131329`** (each card has its own boundary; the default is length-aware: it is decided per draft cycle from that request's own context length, prompt plus what it has generated so far, so a request at or above that length - and a session that grows past it while generating - runs the ordinary cycle; measured on the R9700 with Ornith, where turning the default off changed decode by -3.77 % +-3.59 at 8k but +18.13 % +-5.48 at 64k and +49.88 % +-5.72 at 256k, so no single setting is right at every length; a value set here has no such boundary and runs at every length; the server says at startup which boundary applies and logs one line per request when a request passes it), `2` for dense models (Swift) on the Radeon 8060S in precise and balance mode below `33025` tokens of context (Swift balance measured +0.94 % +-0.59 decode cycle time at 2k and +1.00 % +-0.78 at 32k; in fast mode it stays `0`: not shown to gain), `0` for dense models elsewhere, in fast mode on the R9700 and for dense models (in fast mode `2` for MoE models on the Radeon 8060S below `131329`: the relaxed acceptance is decided on the GPU; Ornith fast measured +8.79 % +-2.51 decode cycles per second at 8k, +6.72 % +-1.35 at 32k and +5.16 % +-1.72 at 128k; `WHIRL_E1=0` turns it off), with `--draft dflash`, without MTP drafts, and when `WHIRL_SPEC_ACC` is set to `host`, `pinned` or `gpu` (an explicitly set accept mode wins over the default lookahead, which would run `gpu-zc`); a value set here wins on every card, model and mode. The reply is the same with every value in the same mode *(A/B)*: the setting changes when a cycle is submitted, not what it computes. `1` implies `WHIRL_SPEC_ACC=gpu` when that is `host` or `pinned`; `2` implies `gpu-zc` unless it is `check`. On the Radeon 8060S (DeltaNet snapshot sets instead of replay) a value set here runs too: the cycle submitted ahead picks its DeltaNet input state on the GPU from the accept result and writes its own outputs beside it (select mode; one more recurrent-state set per request, about 63 MiB for Ornith; startup line `decode: E1 in DeltaNet snapshot mode`; on the 8060S Ornith measured +5.01 % +-1.33 decode cycles per second at 8k, +6.64 % +-2.80 at 32k, +4.89 % +-2.90 at 64k and +4.66 % +-4.65 at 128k in balance; at 256k it was within the noise (-0.49 % +-3.70), so the boundary keeps a 128k request with 256 generated tokens inside). In fast mode an explicitly set `WHIRL_E1=2` runs too on the Radeon 8060S: the GPU decides the relaxed acceptance of a greedy request by the same rule the host uses (top-k and p >= alpha p_max on the verify's draft ranks, and the repetition guard over a ring of the request's last 4096 tokens kept in pinned memory, 32 KiB per request) - startup line `decode: E1 with relaxacc decided on the GPU`; with a fixed MTP draft count (Ornith) the reply normally equals fast's reply without it (the same rule on the same values; a cycle at an attention split boundary can still differ), with an automatic draft count (Swift) the draft counts can differ and so can the reply - fast mode may change output either way. With an automatic MTP draft count (Swift) on the Radeon 8060S a cycle submitted ahead takes at most the draft count of the cycle in flight (the select mode writes its outputs into that cycle's sets): when the draft-count policy asks for more, the cycle is clamped to that count, and the pipeline restarts at the larger count only once the clamps have cost about as much as one restart (2 % of a cycle; greedy replies stay the same in precise and balance). Every finished MTP request logs `spec: cycles by drafts D:N ...; verify ms by drafts D:MS ...; lookahead clamped C, growth drains G` (decode cycles and their mean wall time per draft count, and the lookahead's clamps and restarts). A build without that kernel (the R9700 today) runs fast cycles the usual way and says `decode: E1: relaxacc cycles run the ordinary way` once. A build whose kernels have neither mode keeps `0` and says so once at startup; sampling, n-gram / DFlash2 drafts, images and two or more decoding requests use the usual cycle. Any other value warns and uses `0` |
| `WHIRL_NDLA=0\|1` | `1`: with drafting off (`WHIRL_MTP=0`, no `--draft dflash`) the decode of one greedy request (temperature 0, no image, alone on the server) runs one token ahead: the next token's forward is submitted from the GPU's argmax of the token before, before the host has read that token, so the GPU does not wait for the host between tokens (the same ring and accept kernel as `WHIRL_E1=2`; the last tokens before `max_tokens`, sampled requests, images and two or more decoding requests run the usual way; a request that ends by a stop token or stop string has one unused forward behind it, which is dropped, and its end-of-reply checkpoint is the same as without it). Default `0`. The tokens are the same with `0` and `1` in every mode *(A/B)*: it changes when a forward is submitted, not what it computes. Startup line `decode: WHIRL_NDLA=1`; with drafting on it does nothing and says so once; a model without the E1 path keeps `0` with a warning; any other value warns and uses `0` |
| `WHIRL_TIMING_RESET=0` | keep the MTP timing table across requests (not recommended) |
| `WHIRL_KV_RAM_MB=N` | host RAM tier in MiB (= `--kv-ram-mb`) |
| `WHIRL_KV_SSD_DIR=PATH` | SSD tier directory (= `--kv-ssd-dir`; at most 217 characters, longer is refused) |
| `WHIRL_KV_SSD_GB=N` | SSD tier size cap in GiB (= `--kv-ssd-gb`) |
| `WHIRL_KV_TIER_MIN=N` | smallest session copied to the host tiers, in tokens (default 2048) |
| `WHIRL_KV_SSD_DELAY_MS=MS` | delay before a RAM-tier entry is written to the SSD in `always` mode (default 300000; `--kv-ssd-delay` overrides) |
| `WHIRL_KV_SSD_EXPIRE_S=S` | delete SSD cache files unused for S seconds (default 604800 = 7 days; for tests) |
| `WHIRL_KV_SSD_MODE=always\|shutdown\|off` | = `--kv-ssd-mode` |
| `WHIRL_KV_SSD_DEDUP=0` | write every block even when another SSD file holds it (default: shared) |
| `WHIRL_KV_SUPERSEDE=0` | keep sessions superseded by an agent's trim (default: cut to the shared part when the first task message is shared too; evicted first when only the system prompt is) |
| `WHIRL_MMPROJ=FILE` | vision encoder (= `--mmproj`) |
| `WHIRL_VIS_IDLE_S=N` | release the vision encoder after N s without images (= `--vis-idle-s`) |
| `WHIRL_VIS_CACHE_MB=N` | image embedding cache in MiB (= `--vis-cache-mb`) |
| `WHIRL_VIS_CKPT_MIN=N` | keep a shared checkpoint after images ending at ≥ N tokens (default 1024, 0 = off) |

### 7.5 Vision

| Variable | Meaning |
|---|---|
| `WHIRL_VIS_MODE=auto\|resident\|stream` | encoder weights resident in VRAM or streamed layer by layer (= `--vis-mode`) |
| `WHIRL_VIS_DUMP=PREFIX` | write each image's embeddings to `PREFIX.<n>.f32` *(diagnostic)* |
| `WHIRL_VIS_DUMP_RGB=FILE` | write the preprocessed image *(diagnostic)* |
| `WHIRL_VIS_PRE=FILE` | preprocess this image instead *(diagnostic)* |
| `WHIRL_VIS_PROF=1` | per-stage encoder timing *(diagnostic)* |

### <a id="env-numerics"></a>7.6 Numerics and speed switches *(A/B)*

Alternatives kept for A/B tests and numerics comparisons. The lossy ones are the items of the
[numerics modes](#modes): their defaults follow the mode, and a value set here overrides it.
"Bitwise-equal" alternatives give the same bits and differ only in speed.

| Variable | Meaning |
|---|---|
| `WHIRL_Q8DEC=0\|1` | decode / verify activations: `1` int8 (item `q8dec`, default in balance / fast; in precise a lossy override), `0` f16 into the f16 GEMM (default in precise) |
| `WHIRL_FP8=0\|1` | MXFP4 prefill with fp8 activations (item `fp8`; default: on in balance / fast). `0` also turns `WHIRL_MOE_FP8` off |
| `WHIRL_FP8_MASK=BITS` | matmul classes that use fp8 activations (default 7) |
| `WHIRL_G8T=0` | row-major fp8 GEMM instead of the fragment-tiled one (same bits) |
| `WHIRL_GDN_WMMA=0\|1` | f16-WMMA DeltaNet prefill chunks (item `gdnwmma`; default: on in balance / fast for MXFP4 models and, on the R9700, dense models of any format) |
| `WHIRL_SPEC_SAMPLE=0\|1` | speculative sampling of MTP drafts for temperature > 0 (item `specsample`; default: on in balance / fast, off in precise) |
| `WHIRL_RELAX=0\|1`, `WHIRL_RELAX_K`, `WHIRL_RELAX_ALPHA`, `WHIRL_RELAX_EPS`, `WHIRL_RELAX_DELTA` | relaxed speculative acceptance (item `relaxacc`, fast only: precise and balance ignore these variables with a load-log note; default: on in fast, k 4, alpha 0.1, eps 0.09, delta 0.3; dense models on both GPUs since 0.2.5.2: k 8 / alpha 0.02; MoE fast: k 4 / alpha 0.1 on the R9700, k 6 / alpha 0.05 on the Radeon 8060S; `WHIRL_RELAX_K=1` = exact greedy acceptance). Changes greedy output |
| `WHIRL_FFN_H16=0\|1` | f16 GEMM outputs into the element-wise ops (item `h16`; default: on in balance / fast for MXFP4 models and, on the R9700, dense models of any format) |
| `WHIRL_Q4_RELAXED=1` | the balance-mode prefill switches (`gdnwmma`, `h16`) for the models that skip them (non-MXFP4 MoE models, the Radeon 8060S) too |
| `WHIRL_ACT_FUSE=0` | no fused activation in prefill (bitwise-equal) |
| `WHIRL_GEMMH=0` | no f16-output prefill GEMM (bitwise-equal) |
| `WHIRL_GEMMHQ=1` | f16-output GEMM for the attention projections too |
| `WHIRL_ATTN_KX=0` | prefill attention without the K-exchange kernel (bitwise-equal) |
| `WHIRL_ATTN_KG=0` | prefill attention without the GQA-grouped kernel (bitwise-equal) |
| `WHIRL_ATTN_DQF=0` | q8 / q8h (and q4) KV prefill attention on the quantized cache (`attn_kg_q8`; Radeon 8060S `attn_prefill_wmma_q8` / `_q4`) instead of an f16 copy of the sequence's keys + the f16 kernel (bitwise-equal) |
| `WHIRL_ATTN_SEG=N` | Radeon 8060S: prefill attention in key ranges of N keys (multiple of 256) with the softmax state carried (`attn_prefill_wmma_s`), also for f16 KV (bitwise-equal; a test knob, no speed gain end to end) |
| `WHIRL_ATTN_I4QK=0` | fast mode, Radeon 8060S (gfx1151): prefill attention with f16 Q.K^T (`attn_prefill_wmma`, the balance kernel) instead of the int4 Q.K^T form `attn_prefill_wmma_i4` (iu4 WMMA, per-row int4 query / key scales; since 0.2.5.2; changes the fast output) |
| `WHIRL_ATTN_I4PF=1\|0` | fast mode, Radeon 8060S (gfx1151): the int4 Q.K^T prefill attention in its second form (`attn_prefill_wmma_i4p` / `_s_i4p`: int4 query codes in LDS, next K / V tile loaded during the current one). Default on for the Radeon 8060S since 0.2.5.2; `0` = the previous kernel (`attn_prefill_wmma_i4`); output is the same either way; no effect when `WHIRL_ATTN_I4QK=0` or outside fast mode |
| `WHIRL_W4A4_SIM=<value>` | research switch (fast mode, Radeon 8060S, dense MXFP4 models only; default off; slow on purpose): the dense prefill GEMMs compute the numbers of a W4A4 (int4 weights x int4 activations, scale per 32) kernel. Value = `[weight][gain][activations]` or `1` (= `wa`): weight grid `w` (6/7 step), `w1` (step 1, halves up), `w1e` (halves to even), `w1d` (halves dithered by K parity), `wb` (per 32-block the better of w and w1); gain `g` (one least-squares gain per weight tensor) or `r` (one per output row), only after a weight grid; activations `a` (per-32 absmax / 7) or `am` (MSE-best step); e.g. `w1dr`, `wbga`, `am`. An invalid value is reported in the load log and ignored; precise / balance / the R9700 / MoE models ignore it (reported) |
| `WHIRL_W4A4=0` / `1` / `2` / `3` / `4` / `5` / `6` | fast mode, Radeon 8060S, dense MXFP4 models only; default `3` there, or `1` when the GPU memory left after the model and the KV pool holds the int4 weight copy plus a 2 GiB margin (whirl-server on a Radeon 8060S with a known carve-out and no `--mmproj`: 14.16 GiB of copies for Swift-1.5 27B, converted at load; the load log line `w4a4 iu4 form: ...` says which form was taken with the needed, free and margin GiB; whirl.exe takes `3`) (not set = this default; `0` turns it off and runs the int8-activation GEMM; a set `WHIRL_W4A4_SIM` research value takes precedence over the default; the load log says `w4a4 iu4 default: ...`): the dense prefill GEMMs run the W4A4 kernel (int4 weights x int4 activations on the iu4 matrix unit, one scale per 32 values) with the numbers of the accepted research arm `WHIRL_W4A4_SIM=wga` (replaces any `WHIRL_W4A4_SIM` value). `1` converts each weight matrix once, at its first prefill, into an int4 copy (about 0.63 bytes per weight of extra VRAM); `2` reads the MXFP4 weights directly in the kernel (no extra VRAM); `3` = `2` plus one int4 input shared by the matrices that read the same input (q / k / v, gate / up); `4` = `3` on a wider (256-token) kernel tile; `5` = `3` with a kernel that uses fewer registers (more resident waves); `6` = `3` with the weight decode moved out of the kernel's synchronized phase. `1` to `6` give the same output. Output changes at 4-bit level (fast mode). Any other value is reported in the load log and ignored; precise / balance / the R9700 / MoE models ignore it (reported) |
| `WHIRL_MOEP_COMB=N` | Radeon 8060S (gfx1151), MoE prefill combine of MXFP4 experts: `0` `moe_combine`, `1` `moe_combine4` (same bits), `2` fused into the down projection (same bits), `3` f16 expert outputs (balance / fast), `5` atomic scatter fused into the down projection (fast only; the f32 add order varies run to run), `6` fixed-point (i32) sums fused into the down projection (fast only, opt-in; the same output from identical runs, each expert output rounded to 2^-14). Defaults: precise 1, balance 3, fast 5 (since 0.2.5.2; fast without `moeskip`: 3). `WHIRL_MOEP_COMB=1` in fast = the 0.2.5.1 combine |
| `WHIRL_MOEP_GUW=NAME\|0` | Radeon 8060S (gfx1151), MoE prefill of MXFP4 experts: the gate + up tile variant a forward takes when its experts average at least that variant's token count (opt-in, default off = always the 64-token tile `g64n64k64`; `g64n128k64` = the wide tile from 128 tokens per expert, i.e. 4096-row forwards; `0` = off; bitwise-equal) |
| `WHIRL_MOEP_DHS=1\|0` | Radeon 8060S (gfx1151), MoE prefill of MXFP4 experts where the expert outputs are stored as f16 (balance): write them through LDS with 16-byte stores (`gemm_moepdhs_*`; default on for the 8060S since 0.2.5.2 in balance and fast, precise never stores them as f16; `0` = the previous store `gemm_moepdh_*`; bitwise-equal) |
| `WHIRL_MOEP_DNA=NAME\|0` | Radeon 8060S (gfx1151), fast-mode MoE prefill with the atomic combine (COMB 5): the down tile variant of that kernel (opt-in, default off = the plan's `m128w4n128k64`; `m128w8n128k64` = 8 waves along the rows; must have the same token tile) |
| `WHIRL_MOEP_FQ=1\|0` | Radeon 8060S (gfx1151), MoE prefill of MXFP4 experts: run the expert GEMMs on their fused-dequant twins (`gemm_moepfq*`: raw MXFP4 bytes carried across the WMMA loop, exponent-injected decode; default on for the 8060S since 0.2.5.2 in every mode; `0` = the previous kernels `gemm_moepgu_*` / `gemm_moepdn_*` / `gemm_moepdh_*` / `gemm_moepda_*`; bitwise-equal, the fast atomic combine as run-to-run variable as before) |
| `WHIRL_GDN_SEQ=1` | sequential DeltaNet prefill instead of the chunked scan |
| `WHIRL_GDN_V0=1` | per-row DeltaNet decode step kernel (same values) |
| `WHIRL_NAIVE_ATTN=1` | reference attention path |
| `WHIRL_NO_FUSE=1` | no fused decode kernels (reference path) |
| `WHIRL_FLOAT_GEMV=1` | f32 GEMV instead of int8 (reference path) |
| `WHIRL_NO_GRAPH=1` | no HIP graph for the plain decode step |
| `WHIRL_GEMV_MAX=N` | most tokens per multi-token GEMV |
| `WHIRL_GEMV_R=nt:r,...` | multi-token GEMV rows-per-block overrides |
| `WHIRL_GEMV_W=nt:v,...` | multi-token GEMV kernel variant overrides |
| `WHIRL_GEMV_WH=nt:v,...` | multi-token GEMV variant overrides (f16 output) |
| `WHIRL_GV_GROUP=0` | no grouped same-input GEMV launches |
| `WHIRL_GV_NMAX=N` | largest group of same-input GEMVs |
| `WHIRL_MOE_BN=32\|64` | grouped expert GEMM token tile |
| `WHIRL_DBG=BITS` | 1 = no gdn_abconv merge, 2 = scalar split attention, 4 = one query per attention group |
| `WHIRL_ATTN_WIDE=0` | verify attention groups of at most 16 columns (`attn_wsplit1`) instead of up to 32 (`attn_wsplit2`) |
| `WHIRL_ATTN_WS4=0` | gfx1151 (8060S), f16 / q8h KV: the old one-row-per-group decode / verify attention (`attn_wsplit1`) instead of `attn_ws4` / `attn_ws4g` (same output bits, slower at long context; debug fallback) |
| `WHIRL_ATTN_DQ4=0` | q4 KV: decode / verify attention through `attn_wsplit1_q4` (slower; before 0.2.0) instead of `attn_dq4` |
| `WHIRL_HEADQ=1` | Radeon 8060S (gfx1151), **fast mode**, dense and MoE models with a Q6_K output head (Swift-1.5 27B, Ornith): the decode / verify / prompt-end logits read a Q4_K copy of the output head, made on the GPU at load (`requant_q6k_q4k`, about 715 MB for Swift; the Q6_K head is freed once the MTP draft head has been built from it, so with MTP the load uses about 330 MB less). The draft head is unchanged. Changes the fast output (4-bit-level head; judged by task accuracy). Opt-in, default off; precise / balance ignore it with a note in the load log, other GPUs with a note. The load log says `output head: Q4_K copy of the Q6_K head ...` and the numerics line `fast+overrides ... headq (HEADQ=1, user-requested ...)`. |

### <a id="env-debug"></a>7.7 Diagnostics and debugging

| Variable | Meaning |
|---|---|
| `WHIRL_KV=f16\|q8\|q8h\|q8v\|q4` | *(debug)* force a KV cache format instead of the mode's ([numerics modes](#modes)); `auto` or unset = the mode decides. A forced format skips the fit check (the pool is sized from what is free) and in precise mode a quantized value is logged as a user-requested lossy override. `q4` (4-bit KV) is fast-only: precise and balance ignore it with a load-log note and keep the mode's format. A format the GPU has no kernels for is refused. See [kv-and-caching.md](guide/en/kv-and-caching.md#formats) |
| `WHIRL_DQ4_DYN=0` | Radeon 8060S and R9700, q4 KV (fast): launch the fixed attention split grid instead of only the splits that hold keys (default on; output is the same either way) |
| `WHIRL_DQ4_ORDER=1\|0` | Radeon 8060S, q4 KV (fast): run the q4 decode / verify attention with the verify rows of one split back to back (`attn_dq4o`, the R9700 block order; the rows share the KV reads in L2). Default on for the Radeon 8060S since 0.2.5.2; `0` = the previous kernel (`attn_dq4`); output is the same either way |
| `WHIRL_GEMVH_GRP=1\|0` | Radeon 8060S, precise mode, dense MXFP4 models (Swift): decode / verify runs the matrices that share one input as one grouped launch (`gemvhg_mxfp4`) instead of one `gemvh_mxfp4` launch per matrix. Default on for the Radeon 8060S since 0.2.5.2 (precise only; MoE models and the R9700 keep one launch per matrix); `0` = one launch per matrix (the previous path); output is the same either way |
| `WHIRL_DQ4_MINKEYS=N\|0` | q4 KV (fast): choose the q4 decode attention split count from the longest row and N keys per split (e.g. 1024; fewer partials to combine at 16k-64k). Opt-in, default 0 = the shipped rule; fast output may change |
| `WHIRL_DQ4_SPLITS=auto\|0\|N` | q4 KV (fast): the q4 decode / verify attention split count. Default `auto` = the card's measured table (Radeon 8060S since 0.2.5.2: 8-64 splits by row count and context, 10-37 % less attention time than the previous rule in the kernel bench; R9700: the previous rule); `0` = the previous rule; `N` (1-256) = N splits where the grid fits. `WHIRL_DQ4_MINKEYS`, when set, takes precedence; fast output may change |
| `WHIRL_ATTN_LSPLIT=auto\|0\|N` | balance / fast, f16 / int8 KV: the decode / verify attention split count by machine fill (blocks / KV heads). Default `auto` = the card's block target: R9700 64 blocks (f16 / q8h attn_ws4r), Radeon 8060S since 0.2.5.2 32 blocks for int8 (q8h) KV on attn_ws4 (Ornith 16 splits, Swift 8, only up to the context length per verify-row count where the kernel bench measured them faster than 64 - e.g. Swift 3 / 4 verify rows up to 96k, Ornith 7-9 rows up to 16k; beyond that, and for steps not measured, 64); `0` = the previous 64 splits; `N` (0-4096) = N blocks. Precise ignores it (bit-identical); balance / fast output may change |
| `WHIRL_FAST_KVQ8H=N\|0` | Radeon 8060S, fast mode, MoE models (Ornith): use the balance q8h KV cache instead of q4 when the per-request context is at least N tokens (1 = always). Fixed at load; the KV cache takes about 1.9x the q4 memory. Opt-in, default 0 |
| `WHIRL_FD_SPLITS=64\|128\|192\|256` | *(debug)* split count of the decode / verify attention (default 64, q4 KV 256). Another value changes the attention's partial sums, so output bits differ from the default |
| `WHIRL_FD_SPLITS`, `WHIRL_GEMV_MAX`, `WHIRL_GV_NMAX`, `WHIRL_GV_GROUP`, `WHIRL_NO_FUSE`, `WHIRL_FLOAT_GEMV`, `WHIRL_GDN_SEQ`, `WHIRL_NAIVE_ATTN`, `WHIRL_DBG`, `WHIRL_ATTN_WIDE`, `WHIRL_ATTN_DQ4`, `WHIRL_ATTN_WS4`, `WHIRL_MOE_BN` | A/B switches that pick other kernel paths. The on / off ones (`WHIRL_NO_FUSE`, `WHIRL_FLOAT_GEMV`, `WHIRL_GDN_SEQ`, `WHIRL_NAIVE_ATTN`, and the CLI's `WHIRL_NO_GRAPH`) are on for any value except `0` and empty. Any of them set is logged at start-up as an override and the mode label becomes `MODE+overrides` (also in `GET /props`): the run is not the mode's tested path, and e.g. `WHIRL_GEMV_MAX=8` in balance makes 9–16-row verifies take another GEMM than 1-token decode, so MTP is no longer equal to plain decode |
| `WHIRL_TOKENIZE_ONLY=1` | print the prompt token ids and stop |
| `WHIRL_PRINT_IDS=1` | print the generated token ids and their FNV-1a hash |
| `WHIRL_PROFILE=1` | per-op-class GPU time; distorts speed numbers (`whirl bench`: per prefill size; server: 1 or 2) |
| `WHIRL_TRACE_TPS=N` | print the window tok/s every N tokens (stderr) |
| `WHIRL_DUMP_LOGITS=FILE` | (no MTP) next-token logits of every prompt position ≥ `WHIRL_DUMP_FROM` as f16 rows |
| `WHIRL_DUMP_FROM=N` | first prompt position written by `WHIRL_DUMP_LOGITS` |
| `WHIRL_DUMP_MOE=FILE` | selected experts of every prefill MoE block (i32) |
| `WHIRL_TRACE_ND=1` | log the draft count of every decode cycle |
| `WHIRL_LOOP_LOG=1` | log per-loop phase timing (server) |
| `WHIRL_TIER_VERIFY=1` | byte-verify every host-tier spill / restore (server) |
| `WHIRL_TAIL_CK=0` | *(debug)* no [tail checkpoint](#prefix-cache) near the end of long prompts (logged as an override); a second question about the same document then re-prefills it |
| `WHIRL_TIER_MIN_GAIN=N` | restore from a host tier only when it saves at least N tokens (default 512) |

## <a id="files"></a>8. Files WHIRL writes

| Path | Content |
|---|---|
| `%LOCALAPPDATA%\whirl\tune5-…txt` | the tuned prefill GEMM configuration per model file and GPU (a short name derived from the model file name and size). Delete it to tune again (an older `tune4-…` file is copied once, kept for older WHIRL versions and not read again). The install folder of WHIRL may be at most 150 bytes in UTF-8 (Chinese characters count 3); WHIRL refuses to start from a longer one. A `%LOCALAPPDATA%` longer than 187 characters is not used (with a warning) |
| `%LOCALAPPDATA%\whirl\kvcache\` | SSD tier of the server's prefix cache (`--kv-ssd-dir`, capped by `--kv-ssd-gb`) |
| `%LOCALAPPDATA%\whirl\server.log` | server log (`--log-file`) |

Nothing is written next to the executables, and nothing is installed system-wide.
