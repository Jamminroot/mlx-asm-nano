# mlx-asm-nano

**NemoChonk Nano 95B-A7B on Apple M5, in ARM64 assembly and Metal 4.**

Fork of [lintware/mlx-asm](https://github.com/lintware/mlx-asm). The [original README](UPSTREAM_README.md) is kept unchanged. Its benchmarks and images show other models on an M3 Ultra and an Intel laptop, measured by the upstream authors; we have not repeated them. Its size and zero-dependency claims do not cover the Nano worker and the Rust server added here.

The base is upstream commit [`aa952e7`](https://github.com/lintware/mlx-asm/commit/aa952e7bf4402f190ce26a6c2e10cbb42febe4a6). The C11/assembly engine, the Qwen4 and Qwen3 backends and their benchmarks are the work of the upstream authors. Upstream later wrote its own, separate Nano engine; this one does not share code with it.

**What is added**

- A Nano worker in ARM64 assembly and Metal 4 (`src/metal/nano*`, `src/aarch64/nano*`). Dense weights stay BF16 and experts stay MXFP4, with no further lossy quantization of target weights.
- Speculative decoding with the model's own MTP head. It verifies a small tree of candidates per step and adapts its shape. Sampling with temperature is supported.
- The next step is encoded while the GPU is busy, long-context index selection runs in parallel, and prompt checkpoints survive edited history. Contexts reach 65536 tokens.
- A Rust server (`tools/nano-server`) with an OpenAI-style API that switches between Qwen4 and Nano.

**Measured on one MacBook Pro, M5 Max (40-core GPU, 128 GB), macOS 27.3, 25 December 2026**

Same 12 prompts (code, prose and math in English and Russian), 513 generated tokens, greedy decoding, one request at a time. Every row except "no drafts" uses the model's own MTP drafts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks/engines-dark.svg">
  <img alt="Decode speed by engine, grouped by dense weight size. The numbers are in the table below." src="docs/benchmarks/engines-light.svg">
</picture>

| Engine | Dense weights | Experts | Decode, tok/s |
|---|---|---|---:|
| **This fork** | BF16 | 4-bit | **105.4** |
| [inferrax](https://github.com/erfanzar/inferrax) `--quant bf16` | BF16 | 3-bit | 70.1 |
| [Upstream mlx-asm](https://github.com/lintware/mlx-asm), BF16 mode | BF16 | 4-bit | 56.9 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), no drafts | BF16 | 4-bit | 42.7 |
| llama.cpp, MTP | BF16 | 4-bit | 48.9 |
| MLX ([oMLX](https://github.com/jundot/omlx)) | BF16 | 4-bit | 47.6 |
| Upstream mlx-asm, 8-bit mode | 8-bit | 4-bit | 108.9 |
| MLX (oMLX), oQ3e checkpoint | 8-bit | 3-bit | 98.7 |
| inferrax, default | 8-bit, few BF16 | 3-bit | 94.7 |
| **Upstream mlx-asm, default** | 8-bit and 4-bit | 4-bit | **122.6** |
| inferrax `--quant mxfp4` | mostly 4-bit | 3-bit | 111.5 |
| vLLM (vllm-metal) | | | not supported |

- **With full-size BF16 dense weights this fork is the fastest here**: 1.9 times upstream and 2.2 times llama.cpp and MLX.
- **If you accept compressed dense weights, upstream's default mode is faster**, by about 16%. Its 8-bit mode is level with this fork. We did not measure what the compression does to answer quality.
- It is one machine and one set of prompts. Compressed weights change the text, and the text affects speed. inferrax was measured in a separate session, where this fork gave 100.7, and ran below its published numbers for a reason we did not find.
- With sampling at temperature 1 this fork decodes the same prompts at about 88 tok/s.

What was measured, how, and what is not equal: [docs/benchmarks.md](docs/benchmarks.md).

**Build**

```bash
make nano-mtp-wire
cp build/nano-mtp-wire build/mlx-asm-nano
cargo build --release --locked --manifest-path tools/nano-server/Cargo.toml
```

It needs an Apple M5 with Metal 4, enough memory for about 60 GB of weights plus caches, and the exact GGUF files named in [docs/nano.md](docs/nano.md), which also lists the runtime flags. This is a personal research project: expect sharp edges.

**Run**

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
```

**Model files**

The worker needs two downloads, about 120 GB in total. Use these exact revisions: `ggml-org` later replaced its file with a different one under the same name.

| Used for | File | Revision |
|---|---|---|
| Model (two shards, passed as arguments) | [unsloth `UD-Q8_K_XL`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429/UD-Q8_K_XL) | `230bd636` |
| MTP draft head (`NANO_MTP_PATH`) | [ggml-org `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/5b23cecc099385045e5a93341377e3996b42a536/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) | `5b23cecc` |

MXFP4 is the 4-bit format Mistral ships the experts in, so the name does not mean an extra conversion. Dense weights in both files are BF16. SHA-256 of the MTP file: `52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115`.

[docs/nano.md](docs/nano.md) explains each flag, the worker protocol and the server arguments.

**Licence.** Upstream has not published a licence ([request](https://github.com/lintware/mlx-asm/issues/7)), so this fork cannot grant rights to upstream code. Ask the upstream authors before reusing it outside GitHub. Model weights are not included and have their own licences.
