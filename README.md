# mlx-asm-nano

**NemoChonk Nano 95B-A7B on an Apple M5 laptop, at over 100 tokens per second with full-size dense weights.** ARM64 assembly, Metal 4 and a small Rust server.

- **Full precision by default.** Dense weights stay BF16 and experts stay in the 4-bit MXFP4 format Mistral ships. 8-bit and 4-bit dense weights are one flag away.
- **Tree speculation** with the model's own MTP head. Each step verifies a small tree of candidates and adapts its shape. Sampling with temperature works too.
- **The GPU rarely waits.** The next step is encoded while the current one runs, and long-context index selection runs in parallel.
- **Contexts up to 65536 tokens**, with prompt checkpoints that survive edited history.
- **OpenAI-style API** from a Rust server that switches between Nano and Qwen4.

## Speed: Nano 95B-A7B

MacBook Pro, M5 Max (40-core GPU, 128 GB), macOS 27.3, 25 December 2026. The same 12 prompts (code, prose and math in English and Russian), 513 generated tokens, greedy decoding, one request at a time. All engines use the model's own MTP drafts unless noted.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks/engines-dark.svg">
  <img alt="Decode speed by engine, grouped by dense weight size. The numbers are in the table below." src="docs/benchmarks/engines-light.svg">
</picture>

| Decode, tok/s | Full-size dense weights (BF16) | 8-bit dense | 4-bit dense, partly or mostly |
|---|---:|---:|---:|
| **mlx-asm-nano** | **105.4** (default) | **124.9** | **141.4** |
| [mlx-asm](https://github.com/lintware/mlx-asm) | 56.9 | 108.9 | 122.6 (default) |
| [inferrax](https://github.com/erfanzar/inferrax) (3-bit experts) | 70.1 | 94.7 (default) | 111.5 |
| MLX ([oMLX](https://github.com/jundot/omlx)) | 47.6 | 98.7 (3-bit experts) | not measured |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 48.9 (42.7 without drafts) | not measured | not measured |
| vLLM (vllm-metal) | no support for Nano | no support | no support |

Experts are 4-bit unless noted.

- **Compression changes answers.** With 8-bit weights the next token matches the full-size model 98.7% of the time, with 4-bit weights 94.2%. We have not measured what that does to answer quality, here or in the other engines.
- It is one machine and one set of prompts, and different weights give different text, which affects speed. The cells come from several sessions: in the session of the 8-bit and 4-bit runs, full-size weights gave 100.0 and mlx-asm's default 122.7.
- inferrax ran below its published numbers here, for a reason we did not find.
- With sampling at temperature 1, full-size weights decode the same prompts at about 88 tok/s.

## Speed: Qwen4-35B-A3B

Same Mac, day, prompts and output length. Here others are faster than we are.

| Decode, tok/s | 8-bit | 4-bit |
|---|---:|---:|
| Our Qwen4 build (not in this repository yet) | 138.1 | 175.9 |
| mlx-asm | 123.6 | 154.7 |
| MLX (oMLX) | **144.7** | 187.4 |
| inferrax | 35.3 (slow here, cause unknown) | **196.4** |
| llama.cpp | 93.6 | 100.3 |
| vLLM (vllm-metal, no drafts) | 54.8 | 67.9 |

- The first row is a private build with changes that are not published. The Qwen4 engine in this repository is mlx-asm's, from commit `aa952e7`, and was not measured.
- All engines use a DFlash2 draft model except llama.cpp, where one MTP draft token was the fastest setting we found, and vLLM, which ran without drafts.
- "4-bit" is a different file and layout in each engine. Answer quality was not measured. Full-size weights were not measured.

What was measured, how, and what is not equal, for both models: [docs/benchmarks.md](docs/benchmarks.md).

## Build

```bash
make nano-mtp-wire
cp build/nano-mtp-wire build/mlx-asm-nano
cargo build --release --locked --manifest-path tools/nano-server/Cargo.toml
```

Plain `make` builds the separate Qwen4 engine, `build/mlx-asm`, and its tests.

Nano needs an Apple M5 with Metal 4, enough memory for about 60 GB of weights plus caches, and the exact GGUF files named in [docs/nano.md](docs/nano.md), which also lists the runtime flags.

## Run

The speed above needs all of these flags; most are off by default. This is the environment of the measured build:

```bash
export NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 \
   NANO_PACK_AUTO=1 NANO_GATE12=1 NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 \
   NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1 \
   NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 \
   NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1 NANO_MTP_ONLY=1 NANO_MTP_AB=1 \
   NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 \
   NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1 NANO_VHEAD=1 NANO_YIELD=3 NANO_AUTOLOAD=1 \
   NANO_LONG=1 NANO_LONG_DRAFT=1 NANO_CHECKPOINT=1 NANO_PREPARE=1 NANO_FAST43=7
export NANO_MTP_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
# optional, faster but not the same answers: export NANO_QUANT=8   (or 4)
```

## Model files

The worker needs two downloads, about 120 GB in total. Use these exact revisions: `ggml-org` later replaced its file with a different one under the same name.

| Used for | File | Revision |
|---|---|---|
| Model (two shards, passed as arguments) | [unsloth `UD-Q8_K_XL`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429/UD-Q8_K_XL) | `230bd636` |
| MTP draft head (`NANO_MTP_PATH`) | [ggml-org `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/5b23cecc099385045e5a93341377e3996b42a536/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) | `5b23cecc` |

MXFP4 is the 4-bit format Mistral ships the experts in, so the name does not mean an extra conversion. Dense weights in both files are BF16. SHA-256 of the MTP file: `52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115`.

[docs/nano.md](docs/nano.md) explains each flag, the worker protocol and the server arguments.

## Status

A personal research project, tested on one M5 Max. Expect sharp edges.

## Credits and licence

mlx-asm-nano grew out of [mlx-asm](https://github.com/lintware/mlx-asm) by lintware, at commit [`aa952e7`](https://github.com/lintware/mlx-asm/commit/aa952e7bf4402f190ce26a6c2e10cbb42febe4a6), and still contains its code. The C11 and assembly engine and the Qwen4 and Qwen3 backends are the work of its authors; their README is kept in [MLX_ASM_README.md](MLX_ASM_README.md). The Nano worker (`src/metal/nano*`, `src/aarch64/nano*`) and the Rust server (`tools/nano-server`) were written here. mlx-asm later gained its own, separate Nano engine, which is the one in the table.

mlx-asm has no published licence ([request](https://github.com/lintware/mlx-asm/issues/7)), so this repository cannot grant rights to that code. Ask its authors before reusing it. Model weights are not included and have their own licences.
