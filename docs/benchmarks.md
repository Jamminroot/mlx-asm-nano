# What was measured and how

Decode speed of NemoChonk Nano 95B-A7B in different engines on one Mac,
25 December 2026. The question was whether this fork is faster than the
alternatives when conditions are as equal as we can make them.

This page covers finished measurements. llama.cpp, MLX (oMLX) and upstream
mlx-asm are being measured the same way and will be added here. vLLM will
not be: vllm-metal has no support for this model.

## Machine

MacBook Pro `Mac17,10`, Apple M5 Max with a 40-core GPU, 128 GB, macOS 27.3
(26C62), on AC power. No other model was loaded. Each request started only
if macOS reported normal memory pressure.

## Task

- The 12 prompts of [`bench/nano_holdout.json`](../bench/nano_holdout.json):
  three coding tasks, six pieces of prose or design writing, three maths
  problems; six are in English and six in Russian.
- One user message, `reasoning_effort` low, no system prompt. Prompt lengths
  are 68 to 153 tokens and are equal in every engine, so the chat templates
  agree in length.
- 513 generated tokens per prompt. All runs reached the limit.
- Greedy decoding, one request at a time. inferrax always decodes greedily
  and ignores a requested temperature, so greedy is the only common mode.

These prompts were also used to check speed changes during development of
this fork, so they are not blind for us. The fork was not tuned for greedy
decoding.

## Metric

Decode speed is `(generated tokens - 1) / (end - first output)`. It leaves
out loading and prompt processing. The figure for 12 prompts is total tokens
divided by total time, not the mean of 12 speeds.

Intervals come from 5000 resamplings of the 12 prompts. They show how much
the result depends on the choice of prompts, and do not cover differences
between runs, machines or versions.

## Engines

| | This fork | inferrax |
|---|---|---|
| Version | `nano-asm43-fast`, `NANO_FAST43=7` | [`73e8659`](https://github.com/erfanzar/inferrax/tree/73e8659) |
| Weights | Unsloth UD-Q8_K_XL GGUF at `230bd636` | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp` at `f5391b32` |
| Dense weights | BF16 | 8-bit, or `--quant bf16` / `mxfp4` |
| Experts | MXFP4, 4-bit | 3-bit |
| Speculation | MTP head, small tree | MTP head, up to 3 tokens |
| Warm-up | one other request | every prompt once, untimed |
| Interface | worker over pipes | HTTP stream |

inferrax ran with `--expert-cache-mib 49152 --lookahead 3 --cc 2
--max-model-len 16384 --prefix-cache-entries 0`. With that cache no expert
was read from disk during timing. Window A used `--cc 8` and the default
lookahead, which is also 3.

`--quant bf16` expands 8-bit weights to BF16. It makes the engines read the
same amount of dense data, but does not restore precision lost earlier.

## What is not equal

- **Experts.** The fast path of inferrax accepts 2-bit and 3-bit experts
  only. It reads less data per token than this fork.
- **Text.** Different weights give different answers. Speculation gains more
  on predictable text, so speed depends on the answer.
- **Interface.** This fork was timed at the worker, without its HTTP server.
  That favours it by a small amount we have not measured.
- **Warm-up.** inferrax saw every prompt in advance. This favours inferrax.

## Order and heat

Window A ran one block after another with 8 s pauses: fork, bf16, native,
fork. The second fork run was 9% slower than the first, probably because the
laptop was hot. Window B therefore used 30 s pauses and this order: native
with a small cache, fork, fork, native, bf16, fork, mxfp4. The main table
uses window B. macOS reported no thermal warning in either window.

## Results

| Engine | Window A | Window B | This fork is faster by | Prompts won |
|---|---:|---:|---:|---:|
| **This fork** | 101.9, 93.0 | 104.6, 98.3, 99.2 (mean **100.7**) | | |
| inferrax native | 91.4 | 94.7 | +6.3% (+2.4 to +10.9%) | 9 of 12 |
| inferrax bf16 | 70.1 | 70.1 | +43.5% (+38.8 to +49.4%) | 12 of 12 |
| inferrax mxfp4 | | 111.5 | -9.8% (-13.2 to -5.8%) | 0 of 12 |

Speeds are tokens per second. Every request is in
[`benchmarks/2026-12-25.csv`](benchmarks/2026-12-25.csv).

- With dense weights of equal size this fork is clearly faster.
- Against the default 8-bit mode the lead is small. In window A the slower
  fork run won only 6 of 12 prompts.
- With 4-bit dense weights inferrax is faster. Its own measurements show
  86.5% top-1 agreement with its 8-bit default for that mode.
- With a 28672 MiB expert cache, the largest in the inferrax benchmark,
  changing prompts kept causing disk reads and native fell to 59.4 tok/s.
  With 49152 MiB it did not.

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

Run one at a time, with no other model loaded and a pause between runs.
