# What was measured and how

Decode speed of NemoChonk Nano 95B-A7B, and further down Qwen4-35B-A3B, in
different engines on one Mac,
25 December 2026. The question was whether mlx-asm-nano is faster than the
alternatives when conditions are as equal as we can make them.

In short: with full-size BF16 dense weights mlx-asm-nano is the fastest of the
engines tested. mlx-asm compresses dense weights by default and is
faster than that. With the same kind of compression mlx-asm-nano leads again.

vLLM is missing for Nano because vllm-metal has no support for it. On
Qwen4-35B-A3B, MLX and inferrax are faster than our build.

## Machine

MacBook Pro `Mac17,10`, Apple M5 Max with a 40-core GPU, 128 GB, macOS 27.3
(26C62), on AC power. No other model was loaded. Each request started only
if macOS reported normal memory pressure.

## Task

- The 12 prompts of [`bench/nano_holdout.json`](../bench/nano_holdout.json):
  three coding tasks, six pieces of prose or design writing, three maths
  problems; six are in English and six in Russian.
- One user message, `reasoning_effort` low, no system prompt. Prompt lengths
  are 68 to 153 tokens and equal in every engine except mlx-asm,
  whose tokenizer gives up to 4 tokens more.
- 513 generated tokens per prompt. All runs reached the limit.
- Greedy decoding, one request at a time. inferrax always decodes greedily
  and ignores a requested temperature, so greedy is the only common mode.

These prompts were also used to check speed changes during development of
mlx-asm-nano, so they are not blind for us. It was not tuned for greedy
decoding.

## Metric

Decode speed is `(generated tokens - 1) / (end - first output)`. It leaves
out loading and prompt processing. The figure for 12 prompts is total tokens
divided by total time, not the mean of 12 speeds.

Intervals come from 5000 resamplings of the 12 prompts. They show how much
the result depends on the choice of prompts, and do not cover differences
between runs, machines or versions.

## Engines: mlx-asm-nano and inferrax

| | mlx-asm-nano | inferrax |
|---|---|---|
| Version | `nano-asm43-fast`, `NANO_FAST43=7` | [`73e8659`](https://github.com/erfanzar/inferrax/tree/73e8659) |
| Weights | Unsloth UD-Q8_K_XL GGUF at `230bd636` | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp` at `f5391b32` |
| Dense weights | BF16 | 8-bit, or `--quant bf16` / `mxfp4` |
| Experts | MXFP4, 4-bit | 3-bit |
| Speculation | MTP head, small tree | MTP head, up to 3 tokens |
| Warm-up | one other request | every prompt once, untimed |
| Interface | worker over pipes (HTTP in window C) | HTTP stream |

inferrax ran with `--expert-cache-mib 49152 --lookahead 3 --cc 2
--max-model-len 16384 --prefix-cache-entries 0`. With that cache no expert
was read from disk during timing. Window A used `--cc 8` and the default
lookahead, which is also 3.

`--quant bf16` expands 8-bit weights to BF16. It makes the engines read the
same amount of dense data, but does not restore precision lost earlier.

## What is not equal

- **Experts.** The fast path of inferrax accepts 2-bit and 3-bit experts
  only. It reads less data per token than mlx-asm-nano.
- **Text.** Different weights give different answers. Speculation gains more
  on predictable text, so speed depends on the answer.
- **Interface.** In windows A and B mlx-asm-nano was timed at the worker,
  without its HTTP server. In window C it ran over HTTP like the others and
  was no slower, so this did not favour it.
- **Drafts.** mlx-asm also drafts from repeated text (n-gram
  lookup), which mlx-asm-nano does not do for Nano.
- **Warm-up.** inferrax saw every prompt in advance. This favours inferrax.

## Order and heat

Window A ran one block after another with 8 s pauses: fork, bf16, native,
fork. The second fork run was 9% slower than the first, probably because the
laptop was hot. Window B therefore used 30 s pauses and this order: native
with a small cache, fork, fork, native, bf16, fork, mxfp4. The main table
below uses window B. Window C covers the other engines, also with 30 s
pauses. macOS reported no thermal warning in any window.

## Results: inferrax

| Engine | Window A | Window B | mlx-asm-nano is faster by | Prompts won |
|---|---:|---:|---:|---:|
| **mlx-asm-nano** | 101.9, 93.0 | 104.6, 98.3, 99.2 (mean **100.7**) | | |
| inferrax native | 91.4 | 94.7 | +6.3% (+2.4 to +10.9%) | 9 of 12 |
| inferrax bf16 | 70.1 | 70.1 | +43.5% (+38.8 to +49.4%) | 12 of 12 |
| inferrax mxfp4 | | 111.5 | -9.8% (-13.2 to -5.8%) | 0 of 12 |

Speeds are tokens per second. Every request is in
[`benchmarks/2026-12-25.csv`](benchmarks/2026-12-25.csv).

- With dense weights of equal size mlx-asm-nano is clearly faster.
- Against the default 8-bit mode the lead is small. In window A the slower
mlx-asm-nano run won only 6 of 12 prompts.
- With 4-bit dense weights inferrax is faster. Its own measurements show
  86.5% top-1 agreement with its 8-bit default for that mode.
- With a 28672 MiB expert cache, the largest in the inferrax benchmark,
  changing prompts kept causing disk reads and native fell to 59.4 tok/s.
  With 49152 MiB it did not.

## Engines: llama.cpp, MLX, mlx-asm

All ran in window C over HTTP streams, one short untimed request first.

| | llama.cpp | MLX | mlx-asm |
|---|---|---|---|
| Version | `5090ef2` | oMLX 0.8.9, MLX 0.32.5 | [`118a81f`](https://github.com/lintware/mlx-asm/tree/118a81f) |
| Weights | the MXFP4 GGUF from the [README](../README.md) | `Duckets` MLX MXFP4 at `e53ffbfe`; oQ3e as for inferrax | Mistral original at `001e8a39` |
| Dense weights | BF16 | BF16; oQ3e: 8-bit | set at load: see below |
| Experts | 4-bit | 4-bit; oQ3e: 3-bit | 4-bit |
| Drafts | MTP, 1 token | MTP | MTP tree and n-gram lookup |

- llama.cpp: `-ngl all -fa on -np 1 -c 8192 --spec-type draft-mtp
  --spec-draft-n-max 1`. Depth 1 was the fastest of 1, 2 and 3 in a short
  trial.
- oMLX: MTP switched on in the model settings, `--no-cache`.
- mlx-asm: the default stores dense weights as 8-bit, with attention
  matrices as 4-bit. `MLXASM_NC_Q4S_DENSE=0` keeps all of them 8-bit.
  Adding `MLXASM_NC_QUANT=bf16` keeps BF16.

## Results: llama.cpp, MLX, mlx-asm

| Engine | Dense / experts | Runs | Mean | mlx-asm-nano is faster by | Prompts won |
|---|---|---|---:|---:|---:|
| **mlx-asm-nano** | BF16 / 4-bit | 105.6, 105.5, 105.2 | **105.4** | | |
| llama.cpp, no drafts | BF16 / 4-bit | 42.7 | 42.7 | +147% (+129 to +169%) | 12 of 12 |
| llama.cpp, MTP | BF16 / 4-bit | 48.9 | 48.9 | +116% (+102 to +133%) | 12 of 12 |
| oMLX, no drafts | BF16 / 4-bit | 40.6 | 40.6 | +160% (+142 to +182%) | 12 of 12 |
| oMLX, MTP | BF16 / 4-bit | 47.6 | 47.6 | +121% (+112 to +132%) | 12 of 12 |
| oMLX, MTP, oQ3e | 8-bit / 3-bit | 98.7 | 98.7 | +6.8% (+0.6 to +14.2%) | 9 of 12 |
| mlx-asm, BF16 | BF16 / 4-bit | 59.7, 54.3 | 56.9 | +85% (+77 to +95%) | 12 of 12 |
| mlx-asm, 8-bit | 8-bit / 4-bit | 108.6, 107.2, 110.9 | 108.9 | -3.1% (-8.8 to +2.9%) | 6 of 12 |
| mlx-asm, default | 8 and 4-bit / 4-bit | 125.7, 121.9, 120.2 | 122.6 | -14.0% (-18.7 to -9.0%) | 1 of 12 |

- With the same BF16 dense weights and 4-bit experts mlx-asm-nano leads on
  every prompt.
- Full-size weights here against 8-bit weights in mlx-asm: no clear winner.
- Against full-size weights here, mlx-asm's default mode wins on 11 of 12
  prompts. Its dense weights are
  smaller; we did not check how that affects answers.
- mlx-asm-nano gave the same text in all three runs. The BF16 engines share
  the first few hundred characters with it and then drift apart, as expected
  from different rounding.

Several runs of mlx-asm-nano first failed to start in window C. Its memory
check does not count file cache in active use as free, and the other engines
had left about 100 GB of it. One run was made after dropping that cache; all
three gave the same speed.

## Results: 8-bit and 4-bit dense weights in mlx-asm-nano

`NANO_QUANT=8` stores the large projections as 8-bit integers, one scale per
32 weights. `NANO_QUANT=4` uses 4 bits for attention, recurrent gates and
shared experts and 8 bits for the rest, the same split as mlx-asm's
default. Both apply to decoding only: prompts still run with BF16 weights,
which mlx-asm does not do. The output head, routers and experts are
unchanged. Dense weights read while decoding shrink to 3.27 and 1.93 GiB.

Window D, 30 s pauses, in this order: BF16, 8, 4, mlx-asm, 4, 8, BF16,
mlx-asm, 8, 4. mlx-asm-nano was timed at the worker, mlx-asm over HTTP.

| Engine | Runs | Mean | Against BF16 | Prompts won |
|---|---|---:|---:|---:|
| mlx-asm-nano, BF16 | 100.1, 99.9 | 100.0 | | |
| mlx-asm-nano, 8-bit | 124.1, 122.0, 128.9 | 124.9 | +24.9% (+19.2 to +29.9%) | 12 of 12 |
| **mlx-asm-nano, 4-bit** | 133.6, 146.1, 145.1 | **141.4** | +41.3% (+36.0 to +46.1%) | 12 of 12 |
| mlx-asm, default | 120.8, 124.5 | 122.7 | | |

mlx-asm-nano with 4-bit weights is 15.3% faster than mlx-asm's default (+9.8 to
+20.0%) and wins 11 of 12 prompts.

**How far the answers move.** We took the BF16 answers, cut each at 15
places, let each mode continue for 17 tokens and compared tokens until the
first difference. BF16 matched itself on 2880 of 2880, 8-bit on 2614 of 2649
(98.7%), 4-bit on 1787 of 1897 (94.2%). This says how often the next token
changes, not whether the new one is worse. We could not run the same check on
mlx-asm.

**The prompt behind mlx-asm's 183.2 tok/s.** mlx-asm publishes 183.2 for
the single prompt `b1_math_proof`, 128 tokens, on an M3 Ultra with 60 GPU
cores. On this Mac, with low reasoning effort, mlx-asm gave 136, mlx-asm-nano
109 with BF16, 135 with 8-bit and 162 with 4-bit weights.

## Check against published inferrax numbers

We ran the author's own tests to see whether our setup was at fault.

| Test | Published | Here |
|---|---:|---:|
| Dijkstra prompt, 128 tokens, mxfp4, author's flags | 160.1 | 126.5 |
| Synthetic prompt, 48 tokens, native | 140.8 | 121.7 |
| Synthetic prompt, 48 tokens, bf16 | 103.7 | 89.7 |

All came out 14 to 21% lower. We do not know why. The checkpoint is our best
match: its tensor count is the 1753 given by the author, who does not name
it. If something on this Mac slows inferrax only, the lead above is
overstated.

## Qwen4-35B-A3B

The same 12 prompts, 513 tokens, greedy decoding and metric, over HTTP
streams, with a context of 8192 and thinking left on. Two to four passes over
all engines, 20 to 25 s pauses. Every request of the complete passes is in
[`benchmarks/2026-12-25-qwen4.csv`](benchmarks/2026-12-25-qwen4.csv).

| | Version | 8-bit weights | 4-bit weights | Drafts |
|---|---|---|---|---|
| our build | private, not published | Q8_0 GGUF | made from Q8_0 at load | DFlash2, 7 tokens |
| mlx-asm | `118a81f` | Q8_0 GGUF | made from Q8_0 at load | DFlash2, 7 tokens |
| MLX | oMLX 0.8.9 | `lmstudio-community` MLX 8-bit | `lmstudio-community` MLX 4-bit | DFlash2 |
| inferrax | `73e8659` | as MLX | as MLX | DFlash2 |
| llama.cpp | `5090ef2` | Q8_0 GGUF | `ggml-org` Q4_K_M at `3491e7cd` | MTP, 1 token |
| vLLM | 0.35.0, vllm-metal 0.35.0.dev20261225034346 | as MLX | as MLX | none |

| Engine | 8-bit runs | Mean | 4-bit runs | Mean |
|---|---|---:|---|---:|
| our build | 141.4, 134.9 | 138.1 | 175.3, 170.6, 182.3 | 175.9 |
| mlx-asm | 123.8, 123.4 | 123.6 | 159.5, 150.1 | 154.7 |
| MLX | 137.4, 152.8 | **144.7** | 193.5, 173.4, 197.2 | 187.4 |
| inferrax | 37.5, 33.3 | 35.3 | 213.6, 181.4, 196.7 | **196.4** |
| llama.cpp | 93.2, 94.0 | 93.6 | 105.5, 95.7 | 100.3 |
| vLLM | 54.8, 54.9 | 54.8 | 68.0, 67.8 | 67.9 |

Our build against the others, with intervals over prompts:

| | 8-bit | 4-bit |
|---|---|---|
| mlx-asm | +11.8% (+7.8 to +16.9), 11 of 12 | +13.7% (+6.0 to +20.2), 10 of 12 |
| MLX | -4.6% (-7.2 to -1.2), 3 of 12 | -6.1% (-9.2 to -1.8), 3 of 12 |
| inferrax | see below | -10.4% (-13.5 to -7.2), 1 of 12 |

- The gaps to MLX are no larger than the differences between passes of the
  same engine, up to 14%, so that order could change on another day.
- **inferrax at 8 bits** looks wrong rather than slow. It kept reading experts
  from disk and took about 0.9 s to the first token. Short trials with an
  automatic cache and `--quant` set to `int8`, `mxfp8` and `native` gave 34 to
  44. We did not find the cause, so do not take 35.3 as its limit.
- inferrax saw every prompt once before timing, the others did not.
- llama.cpp: MTP depths 1, 2 and 3 gave 97, 91 and 80 in a short trial, DFlash2
  with 3, 5 and 7 tokens 91, 83 and 72, no drafts 81.
- Two early 8-bit passes of our build are left out: our server split
  characters between stream events and the test client stopped. That server
  bug is now fixed here; the fix does not touch the speed path.
- Our Qwen4 build does not repeat its text exactly between runs, even with
  greedy decoding.

## Not measured

Answer quality, prompt processing speed, long prompts, parallel requests,
energy and total memory. inferrax is designed to need far less memory, and
this comparison gives it no credit for that.

## Reproduce

Scripts are in [`bench/inferrax43`](../bench/inferrax43). Set the flags from
the [README](../README.md) and `NANO_WIRE=1`, then:

```bash
export INFERRAX=/path/to/inferrax INFERRAX_MODEL=/path/to/oQ3e
export MLXASM_ROOT=$PWD NANO_SHARD1=... NANO_SHARD2=...
python3 bench/inferrax43/ours.py /tmp/ours 0 1
python3 bench/inferrax43/theirs.py /tmp/native native 1
python3 bench/inferrax43/theirs.py /tmp/bf16 bf16 1
```

`bench/inferrax43/any.py` runs window C for any engine over HTTP. The
variables it needs are listed at its top, for example:

```bash
export INFERRAX=/path/to/inferrax LLAMA_SERVER=/path/to/llama-server
export NANO_MTP_PATH=...
python3 bench/inferrax43/any.py /tmp/llama llama-mtp1 1
```

Run one at a time, with no other model loaded and a pause between runs.
