# NemoChonk Nano on mlx-asm

`make nano` builds `build/mlx-asm-nano` on Apple Silicon with Metal 4.
Build from the project root. The production worker embeds the Metal sources
and compiles the selected variants at startup. Rebuild after shader edits.
Reference, `nano-mtpbench` and ANE builds read sources from the project root.
The target is the two-shard Unsloth UD-Q8_K_XL preview at
`230bd63684ec5070de38c6feecec8ce2767de429`. Its dense weights and untied
output are BF16, experts are MXFP4. The base build needs no MTP file.

### Comparison with inferrax

25 December 2026, inferrax `73e8659`, checkpoint
`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp` at `f5391b32`
(8-bit dense, 3-bit experts). Scripts: `bench/inferrax43`. Both sides ran
greedy with low reasoning effort on the 12 holdout prompts, 513 tokens
each; prompt lengths match. inferrax used `--expert-cache-mib 49152
--lookahead 3 --cc 2`, no prefix cache, and one untimed pass over the same
prompts. No expert misses occurred in the timed pass. Blocks were 30 s apart.

| Side | tok/s | nano-asm43-fast, decode time | Prompts won |
|---|---:|---:|---:|
| nano-asm43-fast, mean of 3 | 100.7 | | |
| inferrax native | 94.7 | +6.3% (95% +2.4 to +10.9%) | 9/12 |
| inferrax bf16 | 70.1 | +43.5% (95% +38.8 to +49.4%) | 12/12 |
| inferrax mxfp4 | 111.5 | -9.8% (95% -13.2 to -5.8%) | 0/12 |

The intervals resample prompts and do not cover differences between runs.
An earlier window without pauses gave 101.9 and 93.0 here, 91.4 and 70.1
for inferrax native and bf16. With the author's 28672 MiB cache the varied
prompts kept missing experts and native fell to 59.4 tok/s.

Author settings on the author's Dijkstra prompt gave 126.5 tok/s with
mxfp4 (published 160.1). Their synthetic test gave 121.7 native and 89.7
bf16 (published 140.8 and 103.7). The cause of the gap is unknown.

### Parallel draft attention, selection and copies (`nano-asm43-fast`)

`NANO_FAST43=7` is a sum: 1 splits MTP attention over the GPU, 2 merges the
81 copies after a tree cycle into 19, 4 selects the top 2048 index scores in
five parallel steps (always for the draft, for target rows when the prompt
has at least 6144 tokens). Selected positions and copies are exact. Draft
attention rounds differently; target draws do not depend on it. Unset the
flag to disable.

Replies matched in every run. Decode on 12 paired prompts (49 requests
including warmup): 87.47 to 87.92 tok/s (+0.52%, bootstrap 95% +0.38 to
+0.69%). Long prompts have two repeats per side, so read them as a range:
+1.1 to +3.1% at 7-18k tokens, +3.9% at 26-29k. GPU edge tests passed 115
requests including 16 cancellations. `nano_fast43.sh check` compares the
work on fake Metal and must reject six broken variants.

### Prepared verification (`nano-asm41-prepare`)

`NANO_PREPARE=1` encodes the next verifier, draw and commit while the GPU
runs the current cycle. Proposals still use the accepted position. Discard
incompatible work at 2048, cancellation or request end. If optional encoding
fails, close any open encoder and wait for the current submission before
falling back to ordinary encoding. Unset the flag to disable.

Before the error-path fix, 12 paired prompts (49 requests including warmup)
matched: decode 83.83 to 85.08 tok/s (+1.49%, bootstrap 95% +1.25 to
+1.78%). GPU edge tests passed 115 requests including 16 cancellations.
`nano_prepare41_fail.sh check` exercises five injected failures on fake
Metal. Final GPU replay and soak matched 20212 tokens; sustained decode
was 80.98 tok/s. `NANO_PREPARE_AB` is for measurement only.

### Recurrent prompt checkpoints (`nano-asm41-checkpoint`)

`NANO_CHECKPOINT=1` saves up to eight prompt boundaries (241.59 MiB
maximum slot storage). Direct continuation still takes precedence.
For a branch or edit, reuse only the common token prefix whose prompt
partition matches a cold run. Never save decoded rows as prompt rows.
Recurrent slots are copied back; existing KV and index keys remain valid
up to that point. The native hook runs after `targetOnly` is decided:
drafting needs a checkpoint with the pending input row and valid MTP
keys. Incompatible checkpoints are skipped. Unset the flag to disable.

`zsh bench/nano_checkpointcheck41.sh --worktree --long-draft --strict-blocks
--expect-hits` compared 102 requests in 17 scenarios against fresh workers
on fake Metal, with 63 hits and no boundary mismatches. On the GPU,
`nano_checkpoint41_chat.py` matched 14 replies and 15 prompt hashes.
Summed TTFT after the first message in this scripted session was 102.43 s
without checkpoints and 14.90 s with them. The two runs were sequential
and diagnostic hashing was enabled. This measures prompt reuse, not
decode throughput. Release replay matched all 20212 tokens; the related
4097- and 8191-token prompts reused 3584 and 4096 rows respectively.

### Long-context draft (`nano-asm41-ctxmtp`)

`NANO_LONG_DRAFT=1` extends the native 957 policy beyond 8191 input
tokens when the remaining output budget after clamping is at least 512.
The original sampler and valid-prefix checks still apply. A cached
target-only prefix cannot be used as a draft prefix. In that case keep
the target cache and skip drafting. The request-level `targetOnly` bit
controls prompt collection, linear readout, flush and history validity.
Unset the flag for the original ceiling. The reference loop retains it.

`zsh bench/nano_ctxmtp.sh` builds the private ceiling comparison from
42ec6a9. Two runs per arm per prompt, 769 generated tokens each, exact
IDs and bytes. Mean seconds for decode after first token and for the
whole request, respectively:

| Prompt | Decode baseline → extended | Total baseline → extended |
| ---: | ---: | ---: |
| 8192 | 12.710 → 8.653 | 20.381 → 15.921 |
| 16385 | 11.749 → 9.013 | 27.215 → 25.630 |
| 32767 | 13.267 → 10.245 | 47.476 → 45.636 |
| 64512 | 14.713 → 11.588 | 84.849 → 79.618 |

One text per length; prefill varied substantially. The budget is not
a guarantee of a long answer, and collecting draft keys can cost time
when the model stops early. `bench/nano_ctxmtp.py` checks transitions
across 8192, budgets 511/512, target-only reuse and cold reactivation.

### Long prompt index (`nano-asm41-long`)

`NANO_LONG=1` swaps three full-block prompt steps in eight sparse layers.
Matrix products estimate the scores; positions near the top-2048 cutoff
are recomputed with the original reduction. Out-of-range inputs or too
many undecided positions trigger exact selection for that row. The runtime
checks the driver before enabling the replacement. Unset the flag to
restore the original graph. The short prompt graph and decode are unchanged.

Metal source SHA256 prefix `64e68936`: `zsh bench/nano_longcheck41.sh`
passed D1–D6 and caught all six mutations. On an exclusive GPU with the
service stopped, `zsh bench/nano_long41.sh bench` passed startup in 46 ms,
rejected four deliberately broken pipelines and matched every selected
position. `NANO_LONG_AB=1` alternates after one warmup. Two trials per
arm, uncached, identical replies, mean seconds to first token:

| Prompt tokens | Original | Long index |
| ---: | ---: | ---: |
| 8192 | 6.840 | 6.811 |
| 16385 | 15.231 | 14.625 |
| 32767 | 36.238 | 35.092 |
| 65408 | 77.270 | 72.381 |

These are individual workloads, not a general decode speedup. Release
checks matched 5862 replay and 14350 sustained tokens including retrieval
and the 65535+1 boundary. The prior 4e967157 candidate was not deployed.

### Adaptive four-row MTP and cache-aware loading

`NANO_YIELD=3` enables both adaptive shapes on the batched 957 path.
The first pass writes a complete tree of three siblings. If a second
pass is worthwhile, it replaces one sibling with a child; a third pass
can replace the remaining sibling with a grandchild. All shapes use
four target rows. The selector reads target draws by depth and scores
draft candidates; only the original target sampler commits tokens.
`1` allows widening only, `2` deepening only, unset restores CDF3.
The serial draft encoder writes indirect dispatch counts before use.
History catch-up precedes the first proposal, and only confirmed rows
advance the cache. `NANO_YIELD_LOG=1` logs depth counts per shape.
`lost2` and `lost3` count missing requested passes, not redundant work.

`NANO_AUTOLOAD=1` requires `NANO_DIRECT_DOWN=1`. Eight readers sample
four pages per 4 MiB chunk of dense then up weights, skipping apparently
resident chunks. The preload uses 32 MiB of temporary storage plus the
file cache. It pauses before the down loader changes caching on the
shared descriptors and resumes after caching is restored. Read errors
or an unsuccessful memory pressure check stop preloading. The mapped
weights remain the source of truth. Unset to load only down directly.

`zsh bench/nano_yield957.sh check` and `NANO_AUTOLOAD_WITH=nano_yield957
zsh bench/nano_autoload.sh check` use private archives. For standalone
GPU tests stop the service and other model workers first. Use `ab`
instead of `check` for paired NAS1 generation or cache-controlled startup.
The startup benchmark evicts clean file pages. The generation benchmark
repeats each prompt twice per arm and compares IDs, bytes and stop reason.

`nano-asm41-adaptive` enabled both options. On 16 separate held-out
prompts (32832 generated tokens across both arms), tree rounds fell
8108 → 7822 with no missing passes. Full requests: 78.44 → 81.44 tok/s,
13/16 faster, paired bootstrap +3.83% [1.72%, 6.63%]. Across 32 launches
the median first token in seconds went from 8.24 → 5.21 cold, 4.66 →
3.49 with only shard one resident, 6.65 → 4.72 with only shard two,
and 3.03 → 3.06 with both resident. No swap growth. Release replay:
5862 tokens plus 14350 sustained tokens matched, including the 65535+1
boundary. Sustained decode 79.33 tok/s. The shorter HTTP comparison
(3084 tokens per arm) measured 100.73 → 103.41 decode, 95.82 → 98.20
including prompt processing. These are different workloads.

### Four-row verifier screen (`nano-asm40-vhead`)

`NANO_VHEAD=1` on the native 957 worker adds a 4+2 bit rejection
index, about 610 MB of extra buffers. It needs `NANO_HEAD6=1`,
`NANO_EXACT_CUT=1` and `NANO_SCREEN=1`. The original output weights
remain BF16. The single-row head and both draft passes retain the old
screen. Unset `NANO_VHEAD` to use INT8/INT6 for four rows as well.

Balance each column with a positive factor derived from output_norm
and sampled weight RMS. Apply the reciprocal to the input. Integer
matrix units screen four rows together using two signed input digits
and a 4-bit weight plane. The first pass reads 404.8 vs 659.6 MB of
indices. Only unresolved vocabulary rows read the next two bits. All
remaining scores are computed in BF16 with the original reduction.
The startup compatibility probe checks coarse scores against FP64 and
falls back on mismatch. `nano_vhead.metal` documents the error bounds.

`zsh bench/nano_vhead.sh check` runs CPU and graph checks. With the
service stopped and GPU exclusive, `dump FILE` captures real inputs;
`bench FILE` compares both paths against full `bf_verify`. On 140
four-row inputs all eligible scores and cutoffs matched. Head median
1235 → 1041 µs, p95 1516 → 1677 µs. Plain 4-bit screening left too
many rows to rescore; the INT8 matrix-only candidate was slower.

`zsh bench/nano_vpair.sh` builds a private within-worker comparison
from 6e75323. Run `nano_vpair.run` under the lab GPU harness with tags
`vp40arith`, `vp40arithfresh`, `vp40arithlong`. Two passes per arm per
prompt, ABBA or BAAB, 40 prompts, 44624 tokens per arm, exact replies.
Wall 76.09 → 76.65 tok/s (+0.73%, paired bootstrap 95% −0.89..+2.02%),
29/40 faster, median +1.85%. Decode 78.81 → 79.49 tok/s. In a separate
`VP_TIMES=1` build (`vp40timeslong`), alternate screens at every tree
cycle using complementary eight-cycle patterns. For 12378 matched
cycles per arm, mean GPU command time 24.172 → 23.986 ms, mean interval
between starts 25.272 → 25.082 ms. The modest aggregate throughput
change remains uncertain. Earlier separate-launch results were distorted
by clock drift.

The embedded worker matched all 5862 replay and 14350 sustained tokens,
including 65535+1. Live HTTP, 3084 tokens per arm: 98.37 → 98.94 decode,
93.54 → 94.12 wall. Sustained candidate decode was 77.85 tok/s.

Other verifier trials (off): `zsh bench/nano_vrec.sh` builds the
register-resident convolution and GDP variants. Keep the tree slice
private: linear suffix copies share the plan but lack tree parents.
All 54 GPU ring comparisons passed. `zsh bench/nano_vrec.sh nano_vdense`
tests signed-byte reconstruction, fixed 3072-wide projections and fused
activation. Neither trial produced a clear win in 48 requests each.

### CPU, GPU and Neural Engine probes (MTP 957)

`zsh bench/nano_pu.sh` builds a bench-only worker. Under the normal
exclusive GPU harness, `nano_pu.run(worker,src,shards,lab,tag)` alternates
four configurations within one process. The `pu.mode` file is read once
per request, never per token. On 12 holdout prompts × 321 tokens, each
run once per configuration, all token IDs, bytes and stop reasons matched.
Default QoS was already user-interactive (33). Wall rates: default 74.68,
submit draft before encoding verifier 73.03, user-initiated (25) 73.13,
both 73.80 tok/s. Paired bootstrap intervals all include zero. QoS is a
scheduling hint, not a CPU cluster assignment.

Separate dense block-40 timing probes (77M parameters, one input):

```
clang -O2 -Wall -Wextra -Wno-unused-function -DNANO_MTP_BENCH -DNANO_MTP_EMBED \
  -framework Foundation -framework Metal bench/nano_pu_metal.m \
  $(make -s nano-asm-sources) -o build/nano-pu-metal
build/nano-pu-metal "$NANO_MTP_PATH"
python bench/nano_pu_ane.py probe "$TMPDIR/mtp-coreml"
```

Use a coremltools environment for the Python probe. Metal BF16 measured
0.346 ms GPU time, 0.517 ms including encode and wait. Two Core ML calls
via Python took 0.98/1.46 ms (INT8/FP16, CPU_AND_NE) and 2.15/2.16 ms
(CPU_ONLY). The plan preferred ANE; no hardware utilization trace.
These are different APIs and precision paths, with placeholder activations
in place of attention and dynamic expert results. Core ML returns router
logits while Metal also applies sigmoid. Neither probe includes the head.
These timings do not measure full generation or establish numerical parity.

`PU_PROFILE=1 zsh bench/nano_pu.sh` and `nano_pu.profile` use separate
draft and verification command buffers to obtain Metal timestamps. This
is the early-submit arm, not the production single-command schedule.
At 957/CDF3/HIGH128, 12 × 321 tokens matched the uninstrumented control.
Over 1879 within-request start intervals (excluding warmup and the last
cycle of each request), median draft / inter-command gap / verifier plus
commit / start-to-start were 1.829 / 0.0009 / 18.537 / 20.659 ms.
Draft occupied 8.65% of summed intervals, which include fallback work.
Using the medians with the separate 2556-cycle trace and the assumptions
in `nano_pu_ane.py ceiling` gives +1.63% if guessed drafts cost nothing,
+0.23% with stale hidden states, before synchronization. Neither estimate
is a measured throughput gain.

### Staged sparse weights (`nano-asm40-direct`)

`NANO_DIRECT_DOWN=1` keeps the actual mapped target descriptors open
until sparse packing finishes. Eight ARM64 readers fill alternate shared
Metal buffers in disjoint 8 MiB chunks with F_NOCACHE. Encoding layer j
can overlap the preceding transpose, but commit waits for j−1 and slot
j mod 2 is not reused until j−2 has completed. This trades two temporary
buffers (~1.6 GiB total) for avoiding GPU faults on 23.96 GB of source
weights. A failed allocation or unsupported direct mode uses mmap.
After a read error or premature EOF only that layer falls back. The
direct descriptors and buffers are released before dense packing.

`NANO_STAGE_TESTS='direct fault' zsh bench/nano_mtp_host.sh` compares
the staged bytes with the mapped tensors at commit and completion and
injects EINTR, short reads, EIO and EOF. Both 28/28 and 26/28 staged
layers matched the oracle. Real 58-request replay and 14,350-token
soak were exact. Across eight alternating Qwen → Nano switches (ABBA
BAAB) the median to first streamed content was 12.93 → 6.82 s. One live
pair measured 19.05 → 11.42 s. These are model switches, not forced
cold starts. Live decode was 98.49 → 96.86 tok/s, sustained 73.96 tok/s.
The change targets switching, not generation.

Separate cache-controlled test: 24 standalone launches (four per cell),
300 explicit prompt IDs; median seconds from launch to first token:

| Target shard cache | mmap | ARM64 direct | experimental load 7 |
|---|---:|---:|---:|
| cold | 10.41 | 7.97 | 5.44 |
| reread before launch | 5.90 | 3.23 | 3.54 |

Cold runs invalidated clean pages of both shards and Preview. Warm runs
reread both target shards. The two responses per launch matched by frame
hash and metadata; no observed swap growth. Mode 7 is a separate candidate
based on ce0a422: 4 MiB staging plus background reads of dense and up
weights, vs 8 MiB staging in production. The difference cannot be assigned
to background reads alone. The background loader read ~34 GB cold and
zero bytes warm. Keep it off by default given the warm regression.

Separate GPU experiment, not enabled: 11.25-bit lossless BF16 tiles
with raw fallback on 195 matrices reduced nominal reads from 3855 to
3595 MB per pass before fallback. Real GPU outputs matched BF16 but
one-row paired times were 1.158× / 1.325× the 12-bit control and
four-row verifier times were 1.289× / 1.849× for the one-/two-row
SIMD variants. These are matrix timings, not full-request throughput.

Full-worker NAS1 check on ce0a422: 12 prompts, limit 193, launch order
0/1/2/2/1/0. All replies matched byte for byte. Paired decode rates
fell 16.63% (one row) and 34.34% (two rows), with 0/12 prompts faster
in either mode. The control itself drifted from 93.51 to 79.30 tok/s;
the exact percentages are run-specific. Keep the 12-bit kernels.

### Fewer host calls (`nano-asm40-minimal`)

On the native MTP path, the current Metal encoder keeps its last pipeline
across adjacent dispatches within one `nano_range`. Compare the actual
pipeline after head substitution. Never carry bindings across encoders.
The generation pool spans at most eight iterations. Prepared commands
are borrowed inside the pool, retained across rotation and dropped before
the final drain, including cancellation. NAS1 reads up to 16 KiB initially
and retains any following frames for the next receive. The Rust frontend
still receives a complete token batch immediately after each acceptance.

`zsh bench/nano_mtp_host.sh` vs 5eb4a66, same 1,032,168 fake Metal
trace lines: pipeline binds 491169 → 416336, pool pairs 543 → 71,
explicit ASM retains 775 → 189 and autoreleases 786 → 82. File-backed
input reads were 13 → 3; actual pipe fragmentation depends on the writer.
The wire differential passed 3168 corpus requests (740443 IDs),
86 edge cases, fragmented writes and 29 malformed inputs.

Real NAS1 replay matched all 5862 + 14350 tokens. On four prompts × 769
in ABBA, peak sampled process footprint was 29859.16 vs 29859.35 MiB;
wall throughput 78.37 → 79.53 tok/s (paired interval includes zero).
Live HTTP over 3084 tokens measured 98.50 → 97.98 decode and 93.71 →
93.17 wall. Separate sustained runs were 77.17 → 75.20 decode. These
results establish fewer calls, not an end-to-end speedup.

### Native NAS1 MTP (`nano-asm40-native`)

Build with `make nano-mtp-wire`; `make -s nano-mtp-sources` lists all
40 ARM64 translation units. Use the same flags and weights as `nano-asm37-high`.
With NAS1, MTP-only, cache, fork 957, screening and the release options,
the worker reports `native MTP 957: CDF 3 high 128` before ready. For an
independent replay set `NANO_MTP_ORACLE=1` to use the original graph
builder, packing loop, Objective-C request loop and MTP encoder.
JSON experiments, tracing, audit and fork 959 retain the reference loop.

`nano_mtp_build.S` initializes 14 graphs. `nano_mtp_host.S` pipelines
encoding of the next sparse transpose with execution of the previous
one, waiting before each commit and releasing each source after completion.
It also submits dense and head packing. Metal still performs all three
operations. `nano_serve` and `nano_generate` now own MTP requests, cache
validity, cancellation, target-only mode at 8192 input tokens and RNG
advancement. The host prepares the fork and maintains the 1024-row ring;
`nano_mtp_rows.S` encodes catch-up, index updates and both proposals.
The final linear readout is selected by step address: intermediate layers
use the same pipeline and must not write the ring.

The Rust API and Metal kernels are unchanged. Objective-C remains for
startup bindings and Metal runtime calls, including autorelease pools.
A disassembly check of 22 native entry points found no direct libc
allocation, memory, environment or math calls. This does not count
allocations internal to the driver.

Run `zsh bench/nano_mtp_build.sh`, `zsh bench/nano_mtp_rows.sh` and
`zsh bench/nano_mtp_host.sh` with the local GGUFs. The host test compared
1,032,168 trace lines including packing, 903 command buffers and 491,156
dispatches on fake Metal. Real NAS1 replay matched IDs, payloads and
metadata for 58 requests (5862 tokens) and 14,350 sustained tokens.
Retrieval at 65,408 and the 65,535 + 1 boundary passed. Sustained decode
was 77.17 tok/s. Live before/after over 3084 tokens: 97.06 → 97.22 decode,
92.33 → 92.50 wall. No established throughput improvement. One Qwen →
Nano switch measured 18.40 → 14.99 seconds to first content; a single
pair does not establish a cold-start speedup.

### Recent context IDs (`nano-asm37-high`)

Add `NANO_FORK_HIGH=128` to the CDF release. The two MTP projections
also score up to 128 recent unique context IDs outside the 65536-row
shortlist. `nano_recent.inc` maintains the ascending ID list directly
in shared memory; reset it for each request, including prefix reuse.
Only committed inputs up to the anchor enter the list. Metal reads those
BF16 output rows and includes their true IDs in proposal selection. The
verifier and its random draws are unchanged.

`bash bench/nano_fork_high.sh` checks the ARM64 list against a backward
scan, including evictions, duplicates and invalid IDs. JSON modes
4029 / 12221 / 20413 select no extra IDs / 128 / 256. Exclude the first
comparison because another CPU test overlapped it. Repeating the same
seed and inputs gave +2.09% for 128 and +2.33% for 256 (both intervals
include zero). Two fresh sets gave +2.58% and +2.65%
for complete requests. Separate-process NAS1 comparisons changed sign
with launch order (pooled −1.03%, interval −3.72% to +1.28%).

To isolate the algorithm, `-DNANO_HIGH_INTERLEAVE` alternates eight NAS1
requests ABBA BAAB, A=off and B=128, in one worker. Unset `NANO_FORK_HIGH`
for this check. On 12 × 769 with four repeats each, learned tree rounds
fell from 9574 to 9338 for the same output. Wall throughput rose from
75.67 to 77.78 tok/s (11/12 faster). Live HTTP 12 × 257 before/after:
95.70 → 98.24 decode and 91.15 → 93.50 including prefill. Release replays
matched all 5862 tokens and 14350 sustained tokens, including byte
payloads. Retrieval and the 65535 + 1 boundary also matched.

Other experiments kept off: lossless packing of seven MTP projections
(+0.75% then −0.21% wall), concurrent fork waves with CDF (−0.58% wall
despite lower isolated GPU time), and joining only the root projection
with confirmed rows (+0.25% then +0.20%). The CDF comparison was rerun
after excluding a launch that overlapped CPU testing. With recent IDs
enabled, joined-only vs serial gave 74.32 vs 74.19 tok/s in ABBA on
12 prompts × 385, +0.18%. Both startup checks reported exact results.

### Page-local packing and alternate MTP leaf (`nano-asm37-cdf`)

Use the fork configuration below with `NANO_OPT_MISSES=2` and
`NANO_FORK_SELECT=3`. Unset both for the original algorithms.
`nano_misses.inc` estimates the storage cost from consecutive tiles on
16 KiB pages. Mode 1 samples groups of three pages, mode 2 permits a
one-page early decision. The actual packer still checks all weights.
On the pinned shards, 244 LBF12 and 20 ESC12 choices matched the original.
Sampled pages (not physical faults): 207142 / 876 / 366. Over 12 switches
on an isolated Rust frontend, each starting with a Qwen request, median
Nano time to first content was 19.74 / 18.72 / 18.38 s respectively.
Extra page-in workers and early packing remained inconclusive.

Mode 3 uses the draft score distribution and the existing target draws
to choose a third leaf at depth one or two. It does not change the draws
or restrict the target. See `bench/nano_fork_select.sh` for CPU checks.
With `NANO_FORK_SELECT` unset, compare JSON experiment 957 vs 4029.
12 × 385 gave 76.36 → 78.04 tok/s including prefill; another eight × 513
ABBA gave 77.37 → 79.09. HTTP before/after: 93.94 → 94.87 decode and
89.51 → 90.39 including prefill. NAS1 matched 5862 replay tokens and
14350 sustained tokens, plus retrieval and the last available context slot.

The experimental concurrent MTP schedule reduced dispatches but yielded
+0.40% then −0.56% including prefill. Reranking the primary proposals too
gave +2.34% and +1.05% within a comparison binary, but lost 4.04% on 12
longer prompts × 769 in a separate NAS1 ABBA between release binaries.
Reverted to the leaf-only version.

### Online MTP (`nano-asm37-fork`)

`make nano-mtp-wire` builds `build/nano-mtp-wire` with embedded shaders.
Install it as `build/mlx-asm-nano` in a separate server root. Use the
same target flags and shards as the GQA release, unset `NANO_ADAPT` and
`NANO_DFLASH`, set `NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1
NANO_MTP_FORK=957`, and point `NANO_MTP_PATH` at the 59,897,383,776-byte
Preview MXFP4 GGUF. Rust checks that file before evicting the loaded model.
Only block 40 supplies draft weights. The Rust server selects NAS1; the
MTP worker uses the Objective-C request loop with ARM64 helpers and Metal,
not the base worker's all-assembly request loop. Keep the previous root
and launcher together for rollback.

The fork uses the release eligibility checks but continues drafting after
low-acceptance windows. Mode 959 retains the adaptive cutoff. At 8192 or
more input tokens the wire path skips MTP collection: any reusable prefix
must grow and cannot become eligible again. This leaves target prefix
reuse and suffix copying available. Cancellation invalidates MTP history.

* `bench/nano_mtp_only.sh` compared fake-device command traces with and
  without DFlash2, cache on and off. Avoiding that checkpoint eliminated
  1,843 MB of copies and 2,170 MB of allocated buffers (not measured RSS).
  `bench/nano_mtp_pair.py`: over ABBA and BAAB, median first token from
  launch was 13.90 → 13.06 s with identical JSON frames.
* On 12 bilingual prompts × 513, seed 471067, modes 2/957/959 gave
  59.75/65.42/57.51 tok/s including prefill. In a separate NAS1 ABBA
  comparison of the GQA release and MTP-only prototype, 12 × 385 with
  changed seeds, 70.16 → 79.71 tok/s (11/12 faster). These short inputs
  do not establish speedups for long context.
* Final embedded build vs GQA: 58 NAS1 requests, 5862 tokens exact
  including metadata, bytes and stops. `bench/nano_soak.py` recovered
  JUNIPER at prompt length 65408, extended to 65535 + one generated token,
  rejected exhausted and overlong inputs, then ran 14 × 1025 tokens.
  All per-request ID/payload hashes matched across both builds.
* Live HTTP before/after on 12 × 257: 83.98 → 90.52 tok/s decode,
  80.25 → 86.23 including prefill, 11/12 faster. One switch from Qwen
  took 28.39 → 25.53 s to first content; insufficient to infer a trend.
* `bench/nano_opt_misses.sh` (off in this release): mode 2 visited 366 instead of 207142
  sampled pages with identical storage choices on all 264 matrices. In
  separate direct launch tests, first token was 13.68 → 13.58 s (ABBA)
  and 18.78 → 15.60 s (BAAB). Retain the original estimator pending
  repeated cold switches; touched pages are not physical fault counts.

### Grouped draft attention (`nano-asm37-gqa`)

`NANO_GQA=1` with `NANO_BODY8=1` lets three draft queries share a KV
load. The ARM64 body planner selects `df_gqa3` for the first four
attention steps only, with eight 256-thread groups per row. The fifth
block has just four rows and is faster with the original 24 groups.
The eight partial sums and final reduction order are unchanged. The
linear draft, target and sampling kernels do not use this substitution.

`bench/nano_opt_gqa.m` checked 20 GPU cases up to 8191 positions, including
both sides of the 4096 sliding window. `bench/nano_body_plan.sh` matched
10,000 short and 24,238 body plans to the independent reference. With
`-DNANO_GQA_COMPARE`, JSON mode 0 (original) vs 2 (first four only):

| Paired requests | Decode tok/s | Including prefill tok/s |
| --- | --- | --- |
| 4 longer prompts × 193, ABBA | 76.14 → 77.53 | 33.07 → 34.00 |
| 8 other longer prompts × 257 | 69.92 → 70.56 | 29.13 → 29.14 |
| 12 short prompts × 193 | 79.06 → 79.54 | 74.27 → 74.74 |

Longer prompts used repeated code context. A release NAS1 replay matched
70 requests and 6,980 IDs and byte payloads including repeated controls,
4095/4097/8191-token requests and retrieval through 42,732 tokens. Live
HTTP checks passed switching, cancellation, cached retrieval, parallel
tools and reasoning modes. Warm HTTP holdout: 84.36 tok/s decode, 80.62
including prefill, 3,084 tokens. This separate run does not establish a
service-level speedup over the previous 84.49 / 80.70.

Other experiments, disabled:

* `bench/nano_opt_dense.sh`: 244 packed and 20 ESC12 projections. Two
  output rows per SIMD group with 64 threads per group won 11/12 on an
  initial short grid, then lost 0.30% including prefill on 12 new prompts,
  1.29% without drafting. Reusing ROW12 with 64 threads also lost.
* `NANO_BOOT_DENSE=8` with `-DNANO_BOOT_PROFILE` moves dense packing
  before expert transposition. First token including load improved from
  20.13 to 17.07 s in ABBA but regressed from 15.73 to 16.78 s in BAAB.
* `bench/nano_opt_branch.patch`: 12 new English/Russian questions, seed
  817623, 385 tokens, adaptive tree. Baseline, calibrated tail and
  calibrated tail plus draw conditioning gave 67.45, 67.18, 67.55 tok/s
  including prefill. Mode 2's +0.15% had a paired bootstrap interval
  of −1.26% to +1.10%. All 4,620 IDs and payloads matched in each arm.

### Preflight and memory release (`nano-asm37-guard`)

On a model change, check host pressure, thermal status and the process
list **before** stopping the active worker. Exclude only its owned PID.
If blocked, return 503 without evicting that worker. After stop, repeat
the checks without exclusions, including for rollback. A blocker that
appears after preflight can still prevent both launch and rollback.
Same-model hits skip preflight.

`bench/nano_opt_switch.sh` now compares this implementation against the
original `nano-asm37-final` server. The candidate passed 15 scenarios and
detected all 15 negative controls. Mock Qwen readiness to reply fell from
121.5 to 12.3 ms median. Exit-to-start timings omit the new preflight.

Three of eight earlier startup traces spent 1005–1010 ms in `reserveModel`.
Check for returned pages every 50 ms in the first second and every 250 ms
afterward, with the same 15 s sleep budget, pressure checks and thresholds.
`-DNANO_BOOT_PROFILE` reports this interval as `boot reserve`.

After Qwen, one measured launch spent 0.119 ms in reserve, 5.206 s
transposing and 7.740 s in body+dense, out of 15.389 s to readiness.
One live cycle vs `nano-asm37-switch` gave 27.970 → 27.050 s to first
streamed content/reasoning on Nano and 13.079 → 13.039 s on Qwen;
not enough to attribute a speedup. A blocked switch returned 503 and
preserved the Qwen PID and streaming. All 61 replay requests (6,130 IDs
and payloads) matched, including retrieval through 42,732 input tokens.
Warm HTTP holdout: 84.49 tok/s decode, 80.70 including prefill (3,084 tokens).

### Rust switch release (`nano-asm37-switch`)

The deployed worker is byte-identical to `nano-asm37-final`. After reaping
the previous child the Rust server checks memory pressure, then runs the
thermal and process checks concurrently. During Qwen startup it races
child exit against authenticated model discovery (20 ms retry, previously
250 ms). Nano still signals readiness on its pipe.

In the initial switch benchmark, both
versions passed 14 guard/rollback cases; all 14 negative controls failed
as expected. Over 20 simulated switches each way, median Qwen ready-to-reply
fell from 131.7 to 17.3 ms; Nano stayed at 0.7 ms. Real switch-to-first
streamed text/reasoning, one cycle per version: Nano 23.561 → 26.679 s,
Qwen 13.324 → 13.176 s. File residency makes this insufficient evidence
of a total load-time gain. Warm Nano HTTP holdout: 3,084 tokens at 84.08
tok/s decode, 80.32 including prefill, with verified suffix copies.

Experimental results on M5 Max (not deployed):

* `bench/nano_opt_pack.sh bench 512 11`: all four packers matched exactly.
  Baseline 3.267 ms per resident layer, best 3.239 ms. Extrapolated savings
  under 1 ms across 28 layers exclude page faults. Dense page touching
  (`-DNANO_BOOT_PROFILE`, `NANO_PAGE_IN=2` or `4`) matched NAS1 bytes but
  took 17.655 / 26.981 s to first token vs 15.152 s without it.
* `bench/nano_opt_down*`: inline masks reduced isolated four-row time from
  1138 to 1062 µs over 28 layers, yet gave 86.80 vs 86.81 tok/s on 12 ×
  193 tokens. `bench/nano_opt_up*`: four alternatives at 90.19–91.81 vs
  92.40 tok/s on 12 × 129 tokens. The grid checked zero prefix hits and
  identical IDs. These rates are comparable only within each grid.
* `-DNANO_SUFFIX_COMPARE` JSON `experiment = 100 * minimum + wide` controls
  minimum suffix length and the threshold for eight-row verification.
  Shortening the minimum from five to three or four did not reliably help:
  67.94 vs 67.72 and 68.21 tok/s on a separate 12 × 257 grid. Keep 5/12.

### Native host path

`make nano` links the handwritten Darwin ARM64 sources listed by
`make -s nano-asm-sources`. `make nano-mtpbench` uses the same source list.
Nano maps the GGUF shards privately, parses metadata and constructs Tekken
tables in assembly. The GGUF C implementation remains a differential oracle.
Encoding, prefix comparison, history tiling, suffix matching, decode planning,
linear draft selection, sampling and framed token writes use ARM64. The
worker is single-sequence: sampler and tokenizer scratch must not be shared
between concurrent requests.

`nano_waves` schedules the attention/shared and routed chains. `nano_range`
walks contiguous slices including deferred barriers and replacement heads.
`nano_dispatch` submits ranged bindings to Metal via public selectors.
On the production binary path `nano_generate` owns the decode loop, including
proposal selection, commit, adaptive cutoff and cancellation boundaries.
`nano_tree_run` submits and checks the DFlash2 command buffers. `nano_chain`
owns prepared buffers and submits the optional lead before the rest of the
target. `nano_prompt` and `nano_prompt_mqa` select the exact short/history
tiles, attention window and final-row head. `nano_slice` selects one of
eight immutable graph templates and patches an encoder-local copy. The
production `nano_serve` loop receives NAS1, validates inputs, selects the
screen and masks, compares prefixes and rotates consumed history. After
startup the normal request path stays in ARM64 assembly between Rust pipe
I/O and system API calls. Objective-C initializes Metal, resolves pipelines,
passes graph and weight descriptors to assembly, runs startup probes, installs
the cancellation handler and handles fatal command errors. GPU kernels run in
Metal. `NANO_DISPATCH_REFERENCE` retains independent C/Objective-C builders.

`nano_layers` allocates the target workspace, compiles the 40 layers and
output graph, and schedules normalized taps and KV commits. `nano_matrix`,
`nano_gates`, `nano_expert_plan`, `nano_screen_plan` and `nano_tree_plan`
construct the projection, routing, expert, screening and tree variants.
`nano_decode_plan` applies the selected dependency schedule. `nano_build_draft`
checks the exact file size and all 8,880 header bytes against TensorFold
58774b4 before copying the 81 BF16 tensors into Metal buffers. That check
identifies the layout; the separate deployment SHA-256 covers the payload.
`nano_body_plan` and `nano_ctx_plan` construct the short and INT8 graphs.
`bench/nano_draft_layout.py` regenerates the assembly metadata from the pinned
checkpoint. The normal path no longer parses safetensors JSON at startup.

CPU-only checks (run from the repository root):

```
zsh bench/nano_gguf_asm.sh
sh bench/nano_weight.sh
python3 bench/nano_shaders_test.py
zsh bench/nano_build_draft_test.sh
zsh bench/nano_draft_guard.sh
zsh bench/nano_ctx_plan.sh
zsh bench/nano_body_plan.sh
zsh bench/nano_decode_plan.sh
zsh bench/nano_expert_plan.sh
zsh bench/nano_screen_plan.sh
zsh bench/nano_tree_plan.sh
zsh bench/nano_tekinit.sh
sh bench/nano_tensor_name.sh
sh bench/nano_span.sh
sh bench/nano_range_test.sh
sh bench/nano_generate_test.sh
sh bench/nano_tree_run_test.sh
zsh bench/nano_chain.sh
zsh bench/nano_prompt_mqa.sh
zsh bench/nano_prompt_test.sh
zsh bench/nano_slice_test.sh
sh bench/nano_runtime_test.sh
zsh bench/nano_serve_test.sh
clang -O2 bench/nano_raw.c src/aarch64/nano_wire.S -o build/nano-raw
build/nano-raw
zsh bench/nano_parts.sh build/mlx-asm-nano
python3 bench/nano_wire_test.py
zsh bench/nano_dfselect.sh
python3 bench/nano_import_sites.py
```

The import audit maps calls in an optimized debug build to source lines;
memory helpers in standalone GPU tests are distinct from inference. The
linear draft selector timing does not apply to four-node tree inference.

`tools/nano-server` is the Rust HTTP frontend. Build with
`cargo build --release --locked --manifest-path tools/nano-server/Cargo.toml`.
The binary receives the deployed Qwen command as argv, with its
public key passed separately in `MLXASM_API_KEY`. `MLXASM_ROOT` selects
the directory containing `build/` and `src/metal/` for Nano. The server
embeds Studio at compile time and runs one child at a time. On disconnect
it cancels Nano and drains its terminal frame before accepting a new job.
`tools/model_switch.py` and `tools/nano_api.py` are the Python reference
and fallback. The native v15 renderer in `src/request.rs` mirrors the pinned
`tools/nano.jinja` from the first shard; run `zsh bench/nano_request.sh`
and `cargo test --manifest-path tools/nano-server/Cargo.toml` with Jinja2
available when updating either implementation. `python3 bench/nano_server_test.py`
uses a debug build and fake workers; run only with port 18097 free.

### Private NAS1 pipe

Deploy the server, Nano worker and shaders together. Rust sets `NANO_WIRE=1`
only for Nano. Without it, the worker still accepts JSON lines for replay.
The HTTP API is unchanged. Each request starts with 44 little-endian bytes
(`4sIIQffffII`): `NAS1`, payload bytes (at most 32 MiB), limit, seed,
temperature, min-p, top-p, repeat penalty, top-k and repeat window.
Each unpadded payload record starts with a u32. Bit 31 marks a token ID
in the low 31 bits; otherwise the word counts following UTF-8 bytes.
The worker inserts BOS. Embedded NUL is data.

Replies are little-endian u32 pairs: `fffffff0,1` ready; `80000000|prompt,cached`
metadata; `fffffff1,code` request error (1 prompt, 2 budget, 3 sampling);
`fffffff2,reason` done (0 stop, 1 length). Other valid pairs are an ID
below 262144 and a length up to 1024, followed by that many **raw** bytes.
EOS is omitted. The Rust reader keeps partial records across cancellation;
UTF-8 decoding happens across token boundaries in the output adapter.

### Deployment check: `nano-asm37-final`

The production bundle uses 37 ARM64 sources. The paired Rust server is
unchanged from `nano-asm24`, retained for rollback. The draft builder rejects
missing descriptors, graph/export pointers and kernels. It restores both
graph counts and releases owned buffers on failure. The guard test covers
8,968 header corruptions, all 188 allocation and 88 config access failures,
capacity checks and the Darwin ABI.

The five NAS1 replays matched the stored references for 6,130 token IDs,
raw bytes, prompt/cache metadata and stop reasons across 61 requests
(including repeated controls). Cold retrieval returned MAPLE, BIRCH and
CEDAR at 9,964, 20,884 and 42,732 input tokens respectively. This is not
a 65,536-token full-model retrieval test. Live checks covered auth,
Qwen → Nano → Qwen, cancellation, cached/cold history, parallel tools
with reversed results and low/high/max reasoning. Two warm HTTP holdout
runs measured 82.29 and 81.68 tok/s decode, 78.64 and 78.16 including prefill.

Direct NAS1 timing used six warmup requests then the same 12 × 257-token
holdout per launch. With A = asm24 and B = asm37, ABBA measured A/B
79.53/75.36 tok/s, BAAB 77.28/81.12. Pooled first-to-last token rates
were 78.39/78.13 tok/s; mean worker readiness 13.47/13.63 s. All eight
launches matched the stored ID and byte streams. No consistent speedup.

### Deployment check: `nano-asm24`

The Rust server and worker use NAS1. The previous `nano-asm15`
JSON worker and the intermediate `nano-nas1` release are retained separately.
The 24 ARM64 sources cover the normal single-sequence CPU request path.
Metal selectors, Objective-C object lifetime, Darwin pipes and the fallback
allocator for tokenizer spans over 64 KiB still call system libraries.

Against the deployed `nano-asm15` binary, six replay cases plus the 12
holdout prompts at temperature 1 matched all 3,643 token IDs and byte
payloads, prompt/cache counts and stop reasons. A separate 22-request
comparison with the JSON path covered lengths through 4,122, including
2,047/2,048/2,049, EOS and a 55-token prefix hit after six rejected
requests. Linear draft and plain replays each matched 559 IDs and payloads.
Fake encoder checks covered 87,334 prompt cases and 105,888 slice cases.

Live HTTP checks covered authentication, Qwen → Nano → Qwen, disconnect
and drain, cached/cold retrieval, parallel tools with reversed results,
and low/high/max Anthropic requests. On a warm worker, 12 × 257 tokens
without prefix hits gave 86.15 tok/s aggregate decode, 82.32 tok/s including
prefill, median 83.87 and range 75.36–109.61. Two requests exceeded 100.
These include verified suffix copies. The numbers below were measured
in a separate run; the difference is not a controlled speedup estimate.

### Earlier deployment: `nano-asm15`

The Rust frontend and native worker were staged together, using adaptive
DFlash2 with normalized taps, automatic packing, ESC12, exact short/history
tiles and paired up projection. MTP is benchmark-only. Both linear and tree
replays matched all 559 reference IDs. A fake encoder checked 40,936 Metal
events, including offset and barrier ordering, against individual bindings.
Live tests covered Qwen → Nano → Qwen, cancellation, streaming, parallel
Paris/Oslo calls with reversed results and cached vs cold MAPLE retrieval.

Warm HTTP run: `bench/nano_holdout.json`, each row's seed and effort,
temperature 1, 257 generated tokens per request, no prefix hits. For 12
requests (3,084 tokens), aggregate decode was 83.92 tok/s (3,072 intervals
divided by their total duration); client wall time including prefill gave
72.10 tok/s. Individual decode rates ranged from 70.66 to 105.36 tok/s.
This includes verified suffix copies and is neither a plain-decode measurement
nor an isolated speedup attribution to assembly or Rust.

`POST /v1/chat/completions` with `model: nemochonk-nano-95b-a7b` selects
the Metal worker. `POST /v1/models/load` with the same model selects without
generating; `/health` reports the current model and pending load. Both
models share the request lock. Nano communicates over private pipes. The
worker reports initialization before first touch of the mapped weights.
The first generation can therefore take longer than a warm request.

## Native path

* `src/metal/nano.m` builds three graphs: one-token decode, an eight-token
  short path, and variable 32–512-token prefill. Only the last real prompt
  row goes through the output head. Dense projections can compute padding
  rows; these do not enter attention, routing, convolution or GDP state.
  Nano uses a checkpoint-specific Tekken tokenizer. `nano_tekken.S` handles
  UTF-8 classification (valid NSString input), splitting, vocabulary and merge
  lookup, BPE up to 32 bytes and JSON/base64 token output. `nano_tekken.inc`
  builds the tables once. `nano_long.S` handles longer BPE misses with
  a rank/position heap and reusable scratch for spans up to 64 KiB.
  The C implementation is retained only for `bench/nano_long.m`. The Unicode
  ranges are generated offline by `bench/tekken_classes.swift`.
  Run `python3 bench/nano_tokens.py OLD_WORKER_ROOT SHARD1 SHARD2` from
  the repository root for an end-to-end comparison. `bench/nano_tekken.m`
  checks every vocabulary entry and merge against the previous implementation.
* `src/metal/nano.metal` reads BF16 weights in place. The M5 Metal 4
  cooperative tensors use BF16 inputs with FP32 accumulation; each FP32
  activation is split into a rounded high part and its rounded residual.
  The expert kernels unpack each MXFP4 block once per tile of up to 16
  routes to the same expert. A 512-bin histogram groups assignments; the
  original token and top-10 rank determine the final scatter position.
  Conv and GDP keep state in registers across a block and write back to
  `(position + actual_width) % 8`. Partial prefixes cannot be reused
  by merely shortening KV: the recurrent state must match as well.
* Beyond 2,048 positions, four index heads score the causal prefix. A radix
  selection finds the top 2,048 entries and breaks ties by position.
  Attention reads these keys and values in chronological order.
  Single-token decode stripes those positions over 32 SIMD groups per head.
  Each produces an online softmax numerator, maximum and denominator.
  The merge rescales by the global maximum before normalization. The
  reduction order differs from prefill; the selected positions do not.
* Sampling uses the full 262,144-token projection, with temperature, top-k,
  top-p, min-p, repetition penalty and seed. The HTTP adapter supports text,
  reasoning and tool calls. There is no constrained JSON grammar decoder.

## Checks

```
make nano
build/mlx-asm-nano --test-index
build/mlx-asm-nano --test-experts
build/mlx-asm-nano --test-attention
build/mlx-asm-nano --test-pack
build/mlx-asm-nano --test-state
build/mlx-asm-nano --test-tree
python3 tools/test_model_switch.py
```

The index test runs actual Metal on synthetic scores, comparing the selected
sets with host bounds, including equal scores and 65,536 positions. It does
not load model weights. The projection test compares real GPU outputs to
the scalar-route and single-token kernels, including a nonaligned tail.
Run it on any new GPU/Metal compiler before using the vectorized cooperative
tensor layout. Do not run a standalone model alongside the service.
The packing test reconstructs the BF16 bits and checks the five GEMV widths.
The state test compares convolution and GDP for every possible accepted
prefix of an eight-row verification block, including ring wraparound.

`bench/nano_prefill.py save cases.json code.py other.txt --shards FIRST SECOND`
freezes the user text and its rendered token IDs. With the service stopped,
run `bench/nano_prefill.py native cases.json --shards FIRST SECOND` with
Python, then start only the reference server on port 18176 and run
`bench/nano_prefill.py reference cases.json`. Both runs time one prediction
from an uncached prompt, excluding the initial warmup. The native timing
includes tokenization and local pipes, the reference uses HTTP and token
IDs. Supplying IDs avoids treating special-token literals in code as chat
delimiters. `NANO_PROFILE=1` duplicates selected idempotent projections in
successive blocks to estimate their marginal GPU cost; never use these
instrumented timings as normal throughput.

For decode add `--decode 128` to both benchmark runs and use prompts
that produce at least 129 tokens. Native measures the interval between
the first and last token; the reference uses server `predicted_ms`.
Native also prints SHA256 over the sequence of generated token IDs and
fails if it differs across runs. Repeat with `--temperature 1` to compare
seeded sampling before and after enabling accelerated paths.
`NANO_DECODE_PROFILE=1` probes experts, trunk, attention/index and output
head separately and logs CPU sampling time. Repeated kernels may get cache
hits, so the marginal times are estimates, not an additive breakdown.

`NANO_PACK=1` builds a lossless auxiliary representation for single-token
and four-row BF16 trunk projections. Each group of 128 values keeps sign and mantissa
and stores its exponent differences in four bits each. If the exponent
range exceeds 15 the kernel reads the original GGUF tile. This costs
approximately 5 GB of additional unified memory. The underlying files
remain unchanged.

## Speculative generation

`NANO_DFLASH=/absolute/path/to/model.safetensors` enables the Nano-specific
[TensorFold DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f)
checkpoint (SHA256 `7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1`).
Verify the hash before running. The checkpoint is separate from the source.
The loader checks the tensor names, dimensions, dtype and offsets.

The draft graph reads target blocks 0, 10, 19, 29 and 39, projects their
concatenated readouts, and extends a separate KV cache. Its noncausal
16-position block starts at the last sample, followed by mask ID 999.
`NANO_TAP_NORM=1` implements [TensorFold's `block_readout` convention](https://github.com/ashhart/TensorFold/blob/6e90b9b94fb082738df9092fb04ca0d27422f142/zig/src/families/nemochonk/forward.zig#L193-L213):
read the following block's attention input after RMSNorm and learned
gain (layers 1/11/20/30), then the normalized head input at layer 39.
Each tap rounds once to BF16. Compute the fifth tap even for non-final
prefill chunks that skip the output head. The tap buffer remains binding
2, including when a restart probe defers KV preparation. Never mix tap
conventions in one cached draft prefix. `-DNANO_TAP_COMPARE` invalidates
the prefix between experiments; `--test-tree` checks BF16(read_hc).
On the eight 385-token prompts at seed 290361, raw vs normalized gave
679/1777 vs 712/1710 correct first proposals and 69.60 vs 72.05 tok/s
with continuous drafting. These are different cycle boundaries, not
paired classifications. All 3080 output IDs matched. A separate set of
eight adaptive requests measured 63.99 vs 64.39 tok/s.
The selector walks a chain of three predictions over the top 32 proposals
at each position from a 65,536-row subset of the target head.

The verifier consumes the anchor and proposals together. For each row it
draws once from the target sampler, emits the draw, and continues only on
agreement with the next proposal. A mismatch consumes no additional RNG
draws. The next position points to the last accepted input's state ring
slot. Future KV, index and draft positions are overwritten before reuse.
Neither the draft shortlist nor the selector restricts target sampling.

### Preview MTP-3 development probes

Build the worker with `-DNANO_MTP_BENCH`, point `NANO_MTP_PATH` at
`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` and use the usual Unsloth
shards and normalized DFlash2 tree, INT8 body and INT8/INT6 screen.
Unset `NANO_ADAPT`, `NANO_QUEUE`, `NANO_GPU_DRAW` and `NANO_CASCADE`.
Use fresh requests (offline replay: prompt plus output <= 2048). Only block 40
of Preview supplies weights. The Unsloth embedding, output and target
sampler stay common. Prefix reuse is opt-in for the online probe.

With experiment 0 the offline pass aligns target hidden[t] and observed
ID[t+1] to draw[t+2] on each DFlash2 root. Skip the warmup in stderr.
Seed 290361, T=1, 8x385: normalized DFlash2 top-1 712/1710, MTP BF16
883 (598 shared), prefix INT8 834, full hybrid 883. Hybrid and BF16
agreed on 1679 IDs, not all of them. Mean GPU times: 0.50 ms body,
0.37 ms prefix, 0.83 ms high rows or 2.83 ms full BF16 projection.
`NANO_MTP_CHAIN=1` follows the normalized MTP hidden state while picks
match, then repairs provisional KV from target rows. With prefix INT8,
834/351/161 aligned hits through depths 1/2/3. On its own boundaries
3053 tokens in 1707 cycles without suffix copying. This pass runs after
generation; grid wall times in offline mode do not measure MTP.

`NANO_MTP_AB=1` runs online: experiment 0/1 continuous DFlash2/MTP,
2/3 adaptive DFlash2/MTP. A serial GPU encoder writes three proposals
before the common four-row verifier. Sync consumed target rows through
the KV write and overwrite speculative descendants before the next root.
The first decode cycle includes prompt KV catch-up. Same eight requests:
73.54 vs 77.64 tok/s continuous. Six other bilingual requests (seed
420619, 385 tokens) gave 63.98 vs 68.92 continuous, 66.40 vs 68.26
adaptive. All paired target IDs matched. Not an API or cached-prefix test.

Experiment 5/7 replaces the third serial proposal with the second-best
root token. Row 3 is a sibling of row 1; only row 1 has a child. On the
1710 reference roots the INT8 runner-up hit 215 times versus 161 third
depth hits. Of 72 full-head top-1 hits above the prefix, only 40 IDs
were already present in the prompt or prior output. In a separate live
comparison (seed 290361, 8x385) modes 0/1/5 gave 65.79/69.37/73.61 tok/s.
Use `bench/nano_mtp_report.py LOG 0 1 5` to separate cycles and copies.

Add 8 to an online MTP mode to batch committed KV catch-up. `mtpSyncEncodeAt`
uses absolute positions and a separate source slot in a 1024-row FP32
ring (12 MiB rather than 768 MiB). Flush at 512 pending rows, retaining
the last target hidden row for the next root. A 128-row chunk reuses the
normalized input for index keys before scratch reuse. For positions >=2048
query the MTP-specific index using separate linear metadata per depth.
`NANO_MTP_AUDIT=1` duplicates the sync path and compares KV and index keys
bytewise; also checks stable top-2048 on the final draft level. The ring
matched the full history run on 1893- and 3753-token prompts (5918 sync
rows, 158 sparse checks, 514 paired output IDs, seed 212527). Do not
time audit runs. The ring moves some first-cycle work into prefill; use
both TTFT and inter-token time when comparing versions.

`NANO_MTP_CACHE=1` with `NANO_MTP_AB=1` keeps MTP keys from position
zero for extensions across 2048. A matching consumed prefix retains the
confirmed KV watermark and pending FP32 ring. Changing draft families,
cancellation or a prefix mismatch invalidates reuse. Ordered draws bypass
MTP proposals but still save target rows, as does adaptive fallback.
`NANO_MTP_REFERENCE=1` is diagnostic only: save a full target trajectory
and use `rebuild_mtp` to discard and regenerate all MTP state for a hit.
The `dftreemtpcache` check compares short, crossing, long, ordered and
adaptive histories. 360 proposal paths and 965 continuation IDs matched
the rebuilt state. MTP and DFlash2 matched on 1930 warm/cold continuation
IDs under equivalent conditions. Different target histories matter:
reprocessing the entire text as a fresh prompt instead of reusing the
decoded prefix changed sampled outputs in two cases, starting at zero-based
offsets 42 and 103 with either drafter. Do not infer cold/warm identity.

`NANO_HISTORY_EXACT=1` with `NANO_TAIL=1` fences the v15 input turns at
`[/INST]` and the final `[/TOOL_RESULTS]`, then processes historical
assistant rows in decode-order groups of up to eight by default (up to
128 with the paired short-prompt path described below). This is opt-in:
rebuilding a long conversation costs more than a single tensor prefill.
`dftreemtpparity` isolates batching on two long histories. Just splitting
the input restored the first continuation, but the second needed decode
order too. With automatic boundaries, `dftreemtpcache` matched all 965
warm vs cold IDs and 360 MTP paths over five cases. Those tests append
token IDs directly; template changes or retokenization can change IDs.

An eight-request adaptive comparison (seed 81173, 385 tokens each,
history fencing and MTP cache enabled) gave 68.41 vs 69.92 tok/s for
modes 2 and 15 with identical outputs. The gain was uneven and the
second token often took longer with MTP. Keep the runtime experimental.

For batched online MTP, bit 16 appends `read_hc` to the prompt command
and writes the FP32 ring directly. Bit 32 includes that path and builds
confirmed KV in the same command. Bit 64 submits MTP ahead of verifier
encoding. Online DFlash2 skips the offline probe's extra read and copies.
On eight 385-token requests (seed 81173), modes 2/63/127 measured
64.21/65.88/65.88 tok/s. Median times from prompt metadata to tokens
one and two were 167/204 ms (2) and 133/181 ms (63); median gap between
them was 37 vs 49 ms. These are warm worker figures, excluding loading.

`MTP_TEST_MODE=63` in `dftreemtpcache` with exact history and prompt MQA
checks direct readout against a separate `read_hc` dispatch, plus KV,
index, and cold/rebuilt parity. Matched 343 proposal paths and 965 IDs.
SIGUSR1 during generation discarded the prefix; 97 restart IDs matched.

Bit 128 skips DFlash taps and their compaction. Bit 256 gathers accepted
FP32 verifier rows into the ring on the GPU during tree commit. Mode 447
passed the same continuation and cancellation checks, including bytewise
comparison against the target rows selected by the CPU. Six continuous
257-token requests (seed 377491) gave 90.07/90.83/90.49 tok/s in modes
61/189/445 with identical IDs, 757 learned and 23 copy rounds each.
The GPU gather did not beat tap bypass alone. With cache disabled and
no possible resume, stop recording when drafting stops. Regression:
`mtp180`, limit 17, modes 2/27/447 without `NANO_MTP_CACHE`.

Bit 512 mirrors normalized FP32 rows from `read_hc` into the MTP ring
for single and linear copy decode. This replaces a 12 KiB host copy per
consumed row. Only accepted rows advance the watermark. Tree commands
still use gather; prompt commands use the separate direct readout. Mode
959 (447 + 512) passed cache/rebuild, cancellation, ordered sampling and
sparse crossing audits: 965 continuation IDs, 343 paths, 97 restart IDs.

`dftreegridmtpbenchlinear` (cache enabled, seed 846223; ocean, swift,
frost, sqlite, 1025 tokens each) measured 64.22/64.83/65.39 tok/s for
2/447/959. The adaptive MTP cutoff fired after 16–64 learned rounds.
In a separate paired run on the same inputs (`dftreegridmtpbenchlongab`),
959 vs continuous 957 gave 66.03 vs 74.99 tok/s, 4100 IDs identical.
Continuous ran 2283 learned and 43 suffix-copy rounds. On 12 bilingual
holdout prompts with a different seed (946371, 513 tokens each), 959
vs 957 gave 72.16 vs 75.79 tok/s, 6156 identical IDs, 8/12 faster.
Continuous ran 3252 learned and 86 copy rounds. Rates include verified
copies and exclude the first token; the larger change is draft policy,
not the cost of the host copy.

## Prompt attention

`NANO_MQA_EXACT=1` uses `nano_mqa.metal` for block and shortBlock.
Each 1024-thread group keeps 32 partial reductions in 16640 bytes of
threadgroup memory. Up to four consecutive dense queries share KV loads;
positions starting at 2048 use independent lists. `bench/nano_mqa_parity.sh`
matched decode bitwise in 136 cases including boundary crossings. For 512
rows starting at 1536, GPU attention took 7.396 vs 2.843 ms; at 2048,
8.520 vs 6.885 ms. Full uncached prompt throughput rose 1.1–8.1% across
five sensor prompts of 502–3742 tokens (ABBA, two runs per mode). All
559 replay IDs matched. This changes the old prefill reduction order;
it does not ensure identical sampling on every input.

## Projection parity

Run `bench/nano_bfsmall.sh FIRST SECOND` on the two Unsloth shards.
All 32 recurrent layers: 5088 bf_small checks including padding guards,
384 fused gate comparisons of 512 rows, and 213909504 FP32 outputs of
packed_gates and packed_gates4 matched bf_mv exactly. Inputs are synthetic.
`bench/nano_dense_parity.sh FIRST SECOND` measures exact dense alternatives.
The 4x8 tile took 0.440 vs 0.546 ms at 32 rows but 7.311 vs 2.418 ms
at 512 rows for 16896 combined outputs. At eight rows it took 0.216 vs
0.207 ms for bf_block. Keep the existing default kernels.

`NANO_DENSE_SHORT=1` selects `dense_exact4x8` for prompt blocks of
32–40 rows only, including final partial blocks. In a warmed ABBA run
with exact MQA, 32/33/40 rows took 95.84/100.26/106.48 ms with tensor
projections vs 81.04/87.14/93.98 ms with decode-order dense. At 512 rows
the same substitution cost 626.85 vs 357.12 ms. Six 129-token continuations
matched between dense variants, as did the 559-ID replay with the short
selector enabled. Forcing decode order on dense alone still left nonzero
final hidden-state differences against eight-row replay.

`NANO_SHORT_EXACT=1` combines exact MQA with decode-order dense **and**
MoE for blocks of 32–48 rows. Requires draft graphs, compatible byte
grouped up, sparse down and dual spans; falls back to tensor projections
if unavailable. `route_map` already writes the sorted slots at byte offset
4. Reuse them as the order for byte_up_group and sp_dual_span. The serial
prompt graph borrows the completed attention score buffer for the partial
sums and masks, with disjoint offsets. Decode keeps its own scratch.

`-DNANO_DENSE_COMPARE`, `dftreedensecmp`: modes 0 tensor, 1 dense only,
2 eight-row reference, 3 dense up to 40, 4 both projections (test up to
64), 5 both up to 48. All use exact prompt MQA. Forcing both projections
matched all 3072 FP32 values of the last normalized hidden state and 129
sampled tokens per request on six prompts of 36–55 tokens. On SQL, both
tensor and dense-only generation diverged from the reference at offset
62. The 48-row selector matched the reference on the four eligible cases
and tensor on the two longer ones. It passed the separate 559-ID replay.
With shared scratch, first-token latency at 32/40/48 rows fell from
94.41/110.53/117.93 to 67.54/83.60/96.31 ms. At 64 rows the forced
version was slower (127.59 to 134.32 ms). Timings exclude tokenization
and model loading; these are not decode throughput gains.

`NANO_UP2=1` with `NANO_SHORT_EXACT=1` shares MXFP4 loads across pairs
of routes within a RouteMap tile. `bench/nano_expert_parity.sh FIRST SECOND`
tested 330 cases against scalar decode on three layers. In `dftreeup2cmp`,
the paired path beat byte_up_group at all 11 measured widths (32–128).
At 32/40/48 rows: tensor 91.67/102.91/111.42 ms, byte 65.56/78.20/92.45,
paired 63.64/75.57/89.32. All 28 forced-paired last-row comparisons
matched eight-row replay bitwise, including 6 x 129 identical sampled
IDs. Pairing experts but retaining tensor dense was faster at 56–96
rows; it did not reproduce the reference hidden states. New prompts
retain the 48-row threshold.

With `NANO_HISTORY_EXACT=1` and `NANO_TAIL=1`, the paired path can instead
replay previous assistant spans up to 128 rows at once. The 128-row
partials and masks fit in the existing 128 MiB score scratch. `dftreehistcmp`
used replay IDs embedded in synthetic turns. At 385/577/2061 assistant
tokens, total cold prompt times fell from 1401/2091/7613 ms to
725/1168/3972 ms versus eight-row exact history, **not** versus normal
tensor prefill. All 56 measured final-state comparisons passed. Mode 447
also matched 965 cached vs rebuilt continuation IDs and 343 paths; the
separate 559-ID DFlash2 replay and cancellation restart passed.

`-DNANO_LEX_COMPARE` benchmarks three 65536-row draft heads with the
INT8 body and no draft fusion. Mode 0 uses the original prefix; mode 1
keeps controls, byte tokens and the earliest ASCII or basic Cyrillic
tokens in ID order. Mode 2 reserves space for all pure ASCII/Cyrillic
tokens containing Cyrillic and fills the remaining budget with ASCII.
The lookup table is applied before both codebook indexing and tree
emission. Never index the target head with a proposal row. In frontier
logs `high` always means ID >= 65536, not necessarily out of vocabulary
for a remapped head. Comparison-only builds hold two extra INT8 heads.
Eight continuous requests (385 tokens, seed 290361) needed 1710/1699/1698
learned cycles. Throughput dropped sharply in the last two prompts in
all arms. On six new bilingual tasks with adaptation (385 tokens, seed
511264), throughput was 67.35/67.96/67.91 tok/s; all three used just 160
learned cycles. This small difference does not justify replacing other
scripts in the default shortlist.

`NANO_LIVE=1` records a 32-bit ballot per 128 logits during verifier peak
reduction. The compact sampler visits live float4 groups in ascending
ID order, using an intra-SIMD prefix and eight group totals. Only the
four-row tree uses this path. `--test-tree` compares 144 draws against
the dense sampler. `-DNANO_LIVE_COMPARE` on six continuous requests
(257 tokens, seed 415291) gave identical tokens and 872 cycles per arm
but no speedup (73.60 vs 72.49 tok/s, median paired change ~0%).

`NANO_TREE=1` with `NANO_SCREEN=1` replaces the linear selector with
a GPU best-first search. The highest cumulative log probability on the
frontier gets the next of three slots. Thus there can be several children
of the anchor, or a single deep chain. Each row reads its parent's GDP and
convolution state. Both index scoring and MQA translate logical positions
to ancestor slots. The GPU compacts the selected KV, index and hidden rows
and relocates the final state before appending to the draft cache.
`--test-tree` forces a non-contiguous path across a state ring wrap.

The tree supports greedy and uncapped min-p sampling with unit repetition
penalty. The RNG advances by accepted depth, not by total proposal count.
`NANO_GPU_DRAW=1` also runs this sampler on prompt, single-token and
history-copy steps. Other sampling configurations use the CPU sampler.
`NANO_QUEUE=1` submits two learned cycles before waiting when at least
eight slots remain. `NANO_OVERLAP=1` concurrently commits disjoint state
buffers. `NANO_PREFETCH=1` also touches the first 4 MiB of the draft
context projection before use. These options are independent experiments;
unset a flag to disable it.

`NANO_ADAPT=1` limits learned proposals to temperatures up to 1 for the
GPU tree (below 0.8 for the linear selector),
budgets of at least 32 tokens, and prompts under 8192 tokens.
It falls back when a window of 16 rounds accepts fewer than 12 proposed
tokens. Reused target prefixes with missing draft state use the target
alone. A match of at least five recent tokens can still propose a continuation
from the prompt/history, with the same verification. Matches of at least
12 tokens can use all eight state slots, verifying seven proposals in one
pass with the full target head. `NANO_AHEAD=1` encodes
the next single-token Metal command buffer while the current one runs.
It is not committed until its input is known.

The four-node tree has additional opt-in scheduling and draft flags:

* `NANO_EARLY=1` submits draft + expansion to the serial Metal queue before
  the CPU encodes the verifier. Both command buffers must complete before
  the CPU touches shared tree metadata. It does not predict an extra cycle.
* `NANO_SHORT_HEAD=1` streams the existing signed INT8 head index for
  proposal positions 1, 2 and 3. All 16 positions still participate in
  noncausal draft attention. The verifier retains BF16 rescoring.
* `NANO_CTX8=1` packs the draft context FC and ten K/V projections at
  startup (~79 MB). After branch compaction, a four-row SIMD kernel
  computes FC, followed by the original RMSNorm, a vertically stacked
  K/V projection, and the original per-layer key norm and RoPE.
  The prompt and history-copy paths retain the 16-row BF16 tensor kernel.
* `NANO_MLP8=1` with `NANO_SHORT_HEAD=1` packs 15 MLP matrices, or
  `NANO_BODY8=1` packs all 45 projections (including MLP) in the five
  draft blocks. Metal 4 `matmul2d` uses BF16 activations, signed INT8
  weights, FP32 accumulation and a scale per output channel. The original
  draft weights remain resident for the reference path. The final layer
  still computes 16 keys and values, but issues only four query attention
  rows. Its remaining causal operations require only the first four rows;
  matrix products retain a full 16-row tensor tile. `--test-tree` also
  checks draft projections at both input widths against the BF16 weights.
* `NANO_FAST_POLICY=1` with an INT8 body and `NANO_ADAPT=1` lowers the
  fallback threshold from 12 to 10 accepted proposals per 16 rounds.

Only proposal quality is sensitive to these approximations.
Compare target ID streams and acceptance counts separately. For example,
in the experimental worker with `NANO_ANE_CONTEXT=8`, `NANO_SHORT_HEAD=1`
and `NANO_CTX8=1`, the optional stdio `experiment` mask selects early
submission (1), short draft head (2), Core ML context (4) or GPU INT8
context (8), MLP INT8 (16) or body INT8 (32), fast policy (64).
Use 0 as the reference and only one context and body mode at once.
`--paired --experiment 43` compares early, short head, GPU context and
full INT8 body against the original tree in a single process. Enable the
corresponding environment flags before loading to allocate the graphs.

With adaptation disabled, 8 prompts at T=1 (seed 123, 128 timed tokens)
gave the following median per-request cycle times and paired decode changes:

| Tree path | ms/cycle | Median change |
| --- | ---: | ---: |
| Reference | 32.12 | — |
| Early + short head + GPU INT8 context | 30.32 | +5.53% |
| Also INT8 MLP and narrowed final attention | 28.90 | +10.39% |
| Instead all INT8 body and narrowed final attention | 28.47 | +11.14% |

Use `NANO_ZERO_STATS=1` only in an experimental build for a separate
untimed run. It counts zero activations and fully empty groups of four
and 32 after routed expert activation, before the down projection. On
three short prompts 83.82% of scalars but only 3.54% of 32-wide groups
were zero. Skipping whole MXFP4 blocks cannot realize scalar sparsity.

With adaptation enabled, a second interleaved comparison used six fresh
prompts (seed 517) plus two longer inputs (seed 123), T=1 and 256 timed
tokens each. Total throughput was 54.90 tok/s for the original tree,
57.05 with mask 43, 57.01 with 107 and 56.79 with 103. The paired median
gain for 43 was 3.11%. All eight token sequences matched across all modes.
Mask 43 keeps the original adaptive cutoff and requires no Core ML model:
`NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1` in addition to
the tree, screen, pack, ahead, adaptive flags and the TensorFold checkpoint.

## Comparison with Liquid4All/lfm3-metal

Reviewed [18ba8fc](https://github.com/Liquid4All/lfm3-metal/tree/18ba8fc8eec73050854254702af37084de235d28).
The relevant implementation choices are:

* `lfm.metal` (`qgemm_r`, `hgemm_vk`, `short_conv_prefill`) separates
  prompt matrix operations from single-row decode. Nano uses a 32-row
  Metal 4 path, retaining its own BF16 layout, hyperconnections and GDP.
  LFM's repacked symmetric int4 tiles cannot describe MXFP4 expert scales.
* `lfm.mm` (`cycle`, `generate`) pipelines two GPU submissions using shared
  device state. `spec_accept` and `conv_commit` advance only the accepted
  path. Nano also handles branch-local GDP state, index keys, KV
  and convolution history. The published five-tap LFM drafter does not fit
  Nano's hidden width, tokenizer or recurrent architecture.
* `lfm.py:screen_head` builds per-row error bounds for a reduced-precision
  head. `head_bound` and `head_rescore` recover exact candidates. Nano
  uses bounds for its untied BF16 head and a min-p cutoff. `NANO_SCREEN=1`
  enables this index; `NANO_CHECK_HEAD=1` additionally computes the complete
  output projection and compares all logits in the sampling support.
  The full projection is used when repetition penalties are active or
  non-greedy sampling has no min-p cutoff.
* `lfm.metal:spec_sample` rejects deterministic children by removing their
  target probability mass. An implementation must preserve the target
   distribution including all tokens outside the drafter vocabulary.

## Experimental Apple Neural Engine split

The normal `make nano` path does not link Core ML. The experimental worker
splits each of the five draft SwiGLUs along the 12,288 intermediate channels.
For a partition `I`, the computation is
`down[:, I] @ (silu(gate[I] @ x) * (up[I] @ x))`. The two partial outputs
are added before the residual convolution. Core ML uses INT8 weights and
FP16 activations on the first partition; Metal uses the original BF16 on
the rest. Only draft proposals change. The target samples and verifies as
usual. This is intra-layer parallelism, not prediction ahead of the target:
the next draft still needs the five target taps and accepted anchor.

Run from the repository root. Use a separate package directory for each
checkpoint; the exporter reuses existing packages. Keep generated weights
outside the source tree.

```sh
make nano
uv venv --python 3.12 .venv-coreml
uv pip install --python .venv-coreml/bin/python coremltools==9.0 numpy==2.3.5 scipy
export NANO_DFLASH="$HOME/models/nemochonk-nano/dflash2/model.safetensors"
export NANO_ANE_DIR="$HOME/models/nano-ane-packages" NANO_ANE_WIDTH=4096
for layer in 0 1 2 3 4; do
  .venv-coreml/bin/python bench/nano_ane.py "$NANO_ANE_DIR" \
    --checkpoint "$NANO_DFLASH" --layer "$layer" --width "$NANO_ANE_WIDTH" --bits 8
done
clang -O3 -Wall -Wextra -framework Foundation -framework CoreML \
  -framework Metal $(make -s nano-asm-sources) \
  bench/nano_ane.m -o build/nano-ane
build/nano-ane "$NANO_DFLASH" "$NANO_ANE_DIR/mlp0-8-$NANO_ANE_WIDTH.mlpackage"
clang -O3 -Wall -Wextra -DNANO_ANE_BENCH -framework Foundation -framework CoreML \
  -framework Metal $(make -s nano-asm-sources) \
  src/metal/nano.m -o build/nano-ane-worker
```

`nano_ane.py` reports Core ML's preferred devices, not hardware trace
counters. `--cpu` forces CPU-only inference. Omit `--width` for a whole
MLP. The native `nano-ane` microbenchmark replays the first layer with a
synthetic input, includes conversion and merge in wall time, and accepts
`ANE_CPU=1` for a CPU-only Core ML partition. Its standalone Metal baseline
includes a command buffer round trip that is absent inside the full graph.

For end-to-end tests use the saved prompts above with `NANO_TREE=1`,
`NANO_ADAPT=1`, `NANO_PACK=1`, `NANO_SCREEN=1`, `NANO_AHEAD=1` and no
`NANO_QUEUE`. Compare `bench/nano_prefill.py native` with and without
`--worker build/nano-ane-worker` on identical inputs (`--temperature 1
--decode 128`). Compare token digests as well as throughput. Start each
worker only after the previous one exits.

For paired tests add `--paired --runs 2` to `nano_prefill.py native` with
the experimental binary. It sets `"metal_only":true` on individual stdio
requests, alternates order within pairs, keeps seed and prompt fixed, and
checks the complete output digest. On M5 Max, six prompts twice per split (129 tokens,
T=1, seed 42, adaptive tree) produced identical target IDs in all 24 pairs.
Aggregate decode rates, excluding the first token:

| Core ML channels | Metal only | Split | Median paired change |
| --- | ---: | ---: | ---: |
| 4096 | 57.28 | 56.76 | -0.31% |
| 5120 | 57.16 | 56.96 | -0.67% |

Neither split demonstrated a throughput benefit over the normal worker.
The original split experiment encoded the verifier after all five CPU
joins. The revised benchmark encodes it before submitting any split MLP.

### Scheduling the context projection under the target head

Unlike the MLP, the five draft context K/V projections all use the same
normalized vector. The last target tap is available **before** target
logits. The benchmark exports `fc -> RMSNorm -> concatenated K/V` as a
single four-position Core ML program. It does not need to know the path
through the tree: the predictions for the four rows are independent.

```
Metal     verify to last tap | screen, rescore, draw, commit | gather, RoPE
Core ML                      | fc, RMSNorm, all ten K/V      |
```

The Metal command buffer signals a shared event after packing taps into
64-byte channel rows. The head is already submitted before the CPU wakes.
Core ML receives shared input and output buffers. A second command buffer
reads the output only after prediction returns and the head finishes.
It gathers rows in accepted-path order and applies the original key norm
and RoPE at logical positions. The target KV, recurrent state, sampling
and acceptance decisions stay in Metal. The input prompt and suffix-copy
steps still use the original context graph.

```sh
.venv-coreml/bin/python bench/nano_ane.py "$NANO_ANE_DIR" \
  --checkpoint "$NANO_DFLASH" --context --bits 8
export NANO_ANE_CONTEXT=8
```

Use the experimental binary above, without `NANO_QUEUE` or `NANO_OVERLAP`.
`NANO_ANE_CPU=1` forces the same graph onto CPU. `NANO_ANE_CHECK=1` runs
the original BF16 context graph on compacted taps after every hybrid cycle,
compares the accepted K/V rows for each layer and restores the hybrid
cache; do not use this for timing. `window` measures time from CPU wake
to end of the Metal head/commit, `slack` from Core ML result availability
to that same end, and `tail` from there through the final Metal command.
These are wall-clock intervals, not ANE hardware utilization counters.

On M5 Max, 10 interleaved requests per configuration at T=1, seed 123,
128 timed decode tokens, with the adaptive policy enabled:

| Operations | Aggregate tok/s | Median paired change vs original |
| --- | ---: | ---: |
| Original Metal tree | 56.38 | — |
| Submit draft early, three-row INT8 proposal head | 57.61 | +2.09% |
| Also project draft context with four-row GPU INT8 | 57.84 | +2.68% |
| Instead project draft context with Core ML INT8 under target head | 57.68 | +2.77% |

The last two are effectively tied on these samples. The median paired
change and aggregate throughput answer different questions. The latter
divides all timed tokens by total decode time. These short-run results
exclude model startup and prompt ingestion, and vary with acceptance.

### Sparse MXFP4 expert down projection (M5 Max)

`NANO_SPARSE=1` transposes the down weights once at startup. One SIMD
group reads 128 outputs for each nonzero input, skipping only exact zeros.
The FP32 dot order matches the compiled original on this machine. Before
packing the model, the worker checks ordinary, grouped and tiled results
byte-for-byte on synthetic inputs and falls back on a numerical mismatch.
Prefill reuses each input tile across two 32-channel output tiles. The
transposed weights occupy 23.96 GB; original GGUF buffers are released
layer by layer, though file-backed pages can remain cached. `NANO_SP_DUAL`
retains both layouts for experiments and uses original prefill.

Run `NANO_SPARSE=1 build/mlx-asm-nano --test-experts` from the repo root.
For interleaved comparisons build `nano.m` with `-DNANO_SPARSE_COMPARE`
and set `NANO_SPARSE=1`; request `experiment` 0 selects original and 1
selects sparse. This test binary keeps both layouts. In a separate build
with `-DNANO_TRACE_MOE`, set `NANO_TRACE_MOE` to a fresh private file path
and run 12 four-node tree cycles without queueing. Replay with:

```sh
clang -O3 -framework Foundation -framework Metal src/gguf.c \
  $(make -s nano-asm-sources) bench/nano_sparse.m -o build/nano-sparse
build/nano-sparse "$TRACE" "$SHARD1" "$SHARD2"
```

On the captured Rust trace, summed median down times across 28 layers
fell from 857 to 566 µs (one row) and 2824 to 1494 µs (four rows).
Skipping groups of four instead was slower than baseline. All projection
outputs matched byte-for-byte. Final paired full-model decode, excluding
startup and prefill, with identical generated IDs in each pair:

| Mode | Requests × generated tokens | Original tok/s | Sparse tok/s |
| --- | ---: | ---: | ---: |
| No drafter or suffix copy | 6 × 129 | 50.59 | 52.15 |
| Adaptive tree and suffix copy | 8 × 193 | 59.07 | 61.52 |

The first output token is excluded from timing. These are short paired
runs, not sustained rates. Startup includes the one-time transpose.

### Dependency scheduling on M5 Max

`NANO_SCHEDULE=23` selects the measured decode plan. Omit it for serial
execution. The worker builds separate plans for a single token and the
four-row verifier, keeping the prefill dispatch order. Bits:

- 1: skip index query, query projection, weights, scores and selection
  when the upper bound on the end position is at most 2048. Always cache
  index keys, including those needed when a later step crosses 2048.
- 2: dispatch the three verifier SSM gates together with separate strides.
- 4: concurrent Metal encoder with buffer barriers between dependency
  waves. Q/K/V write distinct regions. Routed experts start from their
  own layer input alongside attention, joining shared FFN at `write_hc`.
- 8 (experimental, off): pair adjacent routes with the same expert for
  the up projection. Explicit reuse did not beat the wave schedule alone.
- 16 (with 4): group the two hyperconnection reads, schedule independent
  index projections with QKV and process their consumers in the next wave.

For paired measurements compile the native worker with `-DNANO_SCHEDULE_COMPARE`
and pass `experiment` 0 or 23 per request. Keep `NANO_SPARSE=1` on for
both. Compare generated token IDs, not only text. Leave the schedule off
for differential dispatch profiling.

| Paired decode, first output excluded | Serial tok/s | Scheduled tok/s |
| --- | ---: | ---: |
| Ordinary, 6 × 385 tokens | 55.22 | 61.33 |
| Ordinary, 2 × 1025 tokens | 55.35 | 61.61 |
| Adaptive tree, 8 × 161 tokens | 59.60 | 65.85 |
| Adaptive tree, 9 × 257 tokens | 50.42 | 55.32 |
| Adaptive tree, 2 × 1025 tokens | 52.29 | 57.76 |

All pairs matched IDs. The two longer inputs in the 1025-token tests
were a Russian writing request (42 prompt tokens) and a 5082-token
prompt. Timings compare schedules within a run; clocks and acceptance
vary across runs. The adaptive tree is not always faster than ordinary
decode. The planner does not change sampling or acceptance policy.

### MXFP4 byte decode, shared sparse masks and hybrid head screening

The `nano-mx6` configuration adds these flags to schedule 23, lead 2,
`NANO_SPARSE=1`, `NANO_SCREEN=1` and the existing adaptive tree:

* `NANO_BYTE_UP=3`: decode pairs of E2M1 values into half2 fields from
  the original 17-byte GGUF blocks, without extra model buffers. Bit 1
  selects single-token up, bit 2 grouped up. A startup comparison against
  both original projections disables it on incompatible drivers. Retain
  the measured FMA order rather than relying on fast-math reassociation.
* `NANO_DOWN2=1`: two 128-channel spans share a sparse mask walk and
  activation loads. The launch uses half as many threads; each computes
  two float4 partials. The same sparse compatibility check applies.
* `NANO_HEAD6=1 NANO_EXACT_CUT=1`: keep the 65536 shared proposal rows
  INT8 and screen the other 196608 target rows with signed 6-bit codes,
  one FP32 scale per 512 weights. This saves 139.5 MiB after scales.
  The original BF16 weights are unchanged. One promising row gets an
  exact BF16 dot to tighten the lower bound; every survivor is rescored
  in BF16. `NANO_CHECK_HEAD=1` audits required tokens against the full
  output projection, including all four tree rows with queueing off.

For paired runs compile with `-DNANO_HEAD6_COMPARE -DNANO_BYTE_COMPARE`
and enable all four flags. Request `experiment=0` selects the previous
implementation; `7` selects all changes. On M5 Max:

| Workload | Before | After |
| --- | ---: | ---: |
| Ordinary, 5 × 161 tokens, seed 4273 | 62.74 | 64.78 tok/s |
| Adaptive, 8 × 513 tokens, seed 9531 | 61.08 | 63.85 tok/s |

All 4909 paired IDs matched. Separate release replay matched 559 IDs.
The full BF16 audit checked 1281 screened rows including 920 tree rows,
with a median 6 candidates rescored per row. The editing case reached
101.69 tok/s with suffix-copy; this is workload-specific. `NANO_PACK2`
is a separate experimental BF16 loop unroll. It did not consistently
improve full-model throughput and is off in this configuration.

### Recurrent gate packing and output batches

`NANO_GATE12=1` packs the 32 recurrent gate matrices into three planes
per layer using `pack_bf`. Fused single and scheduled four-row kernels
use constant dimensions to free a binding. Original weights remain for
outlier tiles, prefill and copy. Extra buffers total 227,672,064 bytes.
`--test-pack` compares gate/alpha/beta, including fallback tiles.
With `-DNANO_GATE_COMPARE`, six 193-token pairs per path at seed 51731
gave 66.82 to 67.46 tok/s ordinary and 68.92 to 69.81 adaptive. All
2,316 IDs matched. `tek_frames` builds up to eight records in ARM64;
`bench/nano_tekken.m` checks every EOS mask for widths 0 through 8.

### Inspecting proposal misses

For a diagnostic worker, add `-DNANO_FRONTIER` to the Nano build and
enable the tree with a single cycle and no CDF radius. Disable `NANO_ADAPT`
to include the difficult parts of generation. `bench/nano_frontier.py LOG`
skips the first grid warmup and checks the accepted path against actual
verifier draws. The trace includes generated IDs and scores; use synthetic
benchmark requests only. Logging is synchronous, so ignore wall times.
The columns `high` (outside the original ID prefix) and `pool` (in the active head's top 32)
refer to the sampled target ID. Deeper rows are conditional on ancestors
having been accepted. Selector reweighting is a top-1 counterfactual on
these rows, not a new end-to-end acceptance measurement.

In eight 385-token requests (seed 290361, T=1), 1,777 tree rounds
produced 2,990 tokens excluding suffix copy. Among 921 root misses,
203 IDs were outside the shortlist, 211 within it but outside its top
32, and 507 inside the top 32. Changing the selector multiplier from
1 to .75 changed root top-1 correct from 679 to 682. Reusing the last
continuation of a two-, three-, or four-token suffix could recover
only 4, 1, and 0 additional root hits respectively, before accounting
for displaced branches. These counts overlap and cover only contiguous
traced spans, excluding matches against the prompt.

For paired experiments use `-DNANO_BRANCH_COMPARE -DNANO_GAPS` instead.
`bench/nano_branches.py LOG 0 1 2 3` takes the exact grid mode order.
Mode 0 is baseline. Bit 1 softens proposal scores (.72 at root, .85
later). Bit 2 doubles relative depth priority. Bit 4 switches to a
logistic CDF interval estimate with min-p filtering and an estimate of
omitted high-ID mass from the last 64 input tokens; with bit 4, bit 2
instead extends this estimator beyond the root. None modifies the target
draw. Do not combine with other experiment macros or queued trees.
Mode 7 improved continuous drafting from 64.64 to 66.15 tok/s in the
six-prompt 225-token grid. With production adaptation on six new 385-token
prompts, 65.12 vs 65.30 tok/s (three wins, median -0.23%). Keep mode 0.

### Draft projection experiments

`NANO_DF_FUSE` requires `NANO_BODY8=1`. Bit 1 combines Q/K/V using
adjacent weight and scale ranges; bit 2 combines gate/up and SwiGLU,
retaining the two BF16 conversions; bit 4 specializes remaining input
widths. `NANO_CHECK_FUSE=1` with mode 7 compares 45 projections on loaded
weights and synthetic inputs, including the live four-row last-layer
activation. The fused graph matched 1,982,464 BF16 outputs. Build with
`-DNANO_FUSE_COMPARE -DNANO_GAPS` to compare modes in a single worker.
On six 321-token requests the draft median fell from 3.625 to 3.217 ms
but adaptive throughput was 67.72 vs 67.62 tok/s. Only 176 draft rounds
were executed per mode before adaptive fallback or completion.

### Lossless router storage

`NANO_ROUTER16=1` uses `nano_router_pack` to test every low halfword
while copying high halfwords into a shared buffer. Any nonzero low bit
keeps the whole layer on the original FP32 path. `router16` restores
the exact FP32 bits before the dot product. The pinned GGUF passes on
all 28 layers (44,040,192 weights), reducing router storage from 168 to
84 MiB. This is the size of the bound buffers, not a process RSS delta.
`--test-pack` checks high-half coverage, rejection and probabilities.
`-DNANO_ROUTER_COMPARE` retains both layouts for paired benchmarking.
On six 193-token responses, seed 51731, ordinary throughput was
65.81 vs 66.55 tok/s and adaptive throughput 62.09 vs 62.94 tok/s;
all 2316 paired IDs matched. Adaptive results varied by prompt.

`NANO_ROUTE_WIDTH=2` or `4` shares each expanded weight across two or
four tokens of the fixed verifier only. `-DNANO_WIDTH_COMPARE` takes
experiment values 1 (original), 2 and 4. Six continuous tree requests
of 193 tokens (seed 85123) gave 72.99, 73.55 and 73.51 tok/s, with
639 tree cycles and 77 side hits in each arm. Logical load reduction
does not imply the same reduction in DRAM traffic.

`bench/nano_lbf11.m` is a standalone alternative to `bench/nano_dense.m`
with a 7-exponent window chosen for each row, escape code 7, and 4 bytes
of metadata per 256 weights. An exception prefix sum spans 32 lanes.
The two dot products per lane use original indices l and l+32. Reported
bits include the side stream and tile headers, not unused scratch capacity.

`NANO_PACK_AUTO=1` with `NANO_PACK=1` samples 1024 stratified 128-weight
tiles per dense projection in `nano_pack_misses` at startup. A packed
tile costs 193 bytes plus 256 bytes if its exponent span exceeds 15.
At 256 or more misses the worker keeps the plain BF16 kernels and skips
allocation and packing. Sampling affects performance only. On the pinned
shards this skips 20 down matrices (434.25 MiB of packed buffers).
`-DNANO_PACK_AUTO_COMPARE` retains both bindings, experiment 0 vs 256.
Six paired 257-token requests per path with normalized taps and seed
68151 gave 66.97 vs 69.83 tok/s ordinary, 68.21 vs 71.19 adaptive;
3084 paired IDs matched.

`NANO_ROW12=1` is experimental. Two outputs per SIMD group reduced a
standalone pass over 244 packed matrices from 10.69 to 9.47 ms (one
input) and 11.05 to 9.64 ms (four). In the full scheduled graph, ordinary
decode fell from 70.18 to 69.33 tok/s and adaptive from 70.94 to 70.53.
Keep it off. `NANO_ROW12_COMPARE` skips disabled schedule entries.

`NANO_ESC12=1` with automatic packing replaces the 20 skipped matrices
with a different lossless layout. A GPU histogram chooses a 15-exponent
window per input column. Nibble 15 reads the original four BF16 weights;
no reordering or assumptions about underflow. `ESC12=1` in the standalone
`bench/nano_col12.m` test compared the GPU windows and nibbles against
`bench/nano_fast11.inc` and reconstructed non-escape weights. Packing
took 18.86 ms of GPU time, excluding loading and compilation. The 20
projections together took 1163 vs 1047 us (single) and 1204 vs 1057 us
(four), with identical outputs. The extra buffers cost about 432 MiB.

Full-model ESC12 A/B (`NANO_ESC12_COMPARE`, modes 0/1, seed 523001,
six 257-token requests) gave 69.72 to 70.31 tok/s ordinary, 69.12 to
70.17 adaptive. On `bench/nano_holdout.json` (12 bilingual requests,
per-request seeds, 257 tokens, T=1), ordinary improved on 9/12 requests,
70.02 to 70.33 tok/s. With ESC12 on both sides, adaptive DFlash2 vs
MTP fork (2/447) gave 77.28 vs 79.49 tok/s; MTP won 10/12. All 3084
IDs matched within each comparison. Median time after prompt metadata
to token one/two was 172/203 vs 148/185 ms. These are warm-worker,
copy-inclusive rates excluding token one, not sustained long-run numbers.

Cold requests start convolution and GDP with zero registers at absolute
position zero. A later ring wrap still reads the live slot. This removes
64 host clears (30.19 MiB) per cache miss. `--test-state` compares dirty
cold starts with an explicitly cleared slot at position eight. For reuse,
the ARM64 `nano_prefix` must match the entire previously consumed history;
partial matches cannot restore recurrent state. `bench/nano_prefix.sh`
checks guard pages, offsets and first mismatches through 65536 tokens.

### Decode yield by path

`-DNANO_WINDOW_COMPARE` uses JSON `experiment = 100 * cycles + hits`,
with 1612 selecting the release cutoff and zero disabling the cutoff
only after ordinary draft eligibility checks. On 12 bilingual requests
of 385 tokens, modes 1612 / 3216 / 6432 / 0 gave 68.73 / 68.88 / 68.56 /
66.84 tok/s including prefill. All 4,620 IDs and byte payloads matched
per arm. 3216 won only 5/12 requests (paired bootstrap interval −1.50%
to +2.16% for aggregate throughput). Keep 1612.

`bench/nano_paired.py` takes grid timing JSON, groups repetitions by
prompt and resamples whole prompts. Wall timing starts before sending
the request and ends at the done frame. Decode excludes the first ID.
Treat intervals as descriptive, particularly for small sets or changing
device clocks. `dftreegridfrontier.log` and `dftreegridfrontiernorm.log`
are **not** independent samples: all 3,356 shared target positions across
nine requests including warmup match. Evaluate proposal changes online
with new text and new random draws.

Build with `-DNANO_GAPS -DNANO_YIELD_COMPARE` for single-cycle tree
diagnostics. Request `experiment` selects production adaptation (0),
continuous drafting (1), suffix-copy without learned proposals (2), or
a 64-cycle window requiring 32 hits (3). Use uncached prompts eligible
for learned drafting. `python3 bench/nano_yield.py GRID.log` skips the
grid warmup and reports elapsed time and position advances per path,
excluding the first token. An advance includes the target draw, even
when no proposal matches. The final EOS, if present, counts as a draw.
These diagnostic flags do not belong in a release build.

### Command-buffer gaps and early layer submission

`NANO_AHEAD=1 NANO_LEAD=2` splits the next ordinary single-token graph
at layer 2's QKV input. Both command buffers are encoded while the GPU
runs the previous step. Only after CPU sampling and suffix lookup do we
commit both in order on the same queue. If a copy or restart wins, both
are discarded before submission. Tracked resources order the dependency
across the split. The tree already overlaps draft execution with verifier
encoding. `NANO_LEAD` defaults to 0 and is independent of `NANO_EARLY`.

For instrumentation add `-DNANO_GAPS` to the worker build and run
`python3 bench/nano_gaps.py WORKER_STDERR.log`. It buffers up to 4096
timestamps per request and writes them after generation. Gaps measure
intervals between this queue's command buffers, not device-wide idle.
`wake`, `host`, `encode` and `submit` are median microseconds from GPU
end to CPU wait return, then to encoder entry, before submission outside
the previous GPU interval, and to GPU start. `hidden` is encoding time
overlapping the preceding buffer. CPU preparation of a future single
is not charged as exposed encoding. Exclude the first request for warm
transition statistics; use runs without instrumentation for throughput.

`-DNANO_LEAD_COMPARE` selects the layer count via request `experiment`.
On M5 Max, four interleaved ordinary 193-token prompts (seed 3789,
instrumented) measured 62.60 / 63.70 / 63.64 tok/s for 0 / 2 / 5 layers.
The median single-to-next-start gap fell from 521 to 244 µs for 2 layers,
with a further 0.88 µs median gap inside the split. The draft-to-verifier
gap was already about 1 µs. Eight different adaptive 385-token pairs
(seed 9832, no instrumentation) went from 59.86 to 60.43 tok/s with
2 layers. All 772 ordinary and 3080 adaptive IDs matched their paired
baselines. A separate release replay matched all 559 reference tokens.

### Short prompt tails

`NANO_TAIL=1` processes the last 2–8 prompt rows together when the
DFlash2 graphs are present. It uses the copy verifier's split attention
and the single-row output head on the last real row, with the ordinary
prompt recurrence flag. Dense projections can compute eight rows; route
sorting and expert grids use only the actual row count. This also applies
after prefix reuse. Profiling and experimental GPU draws use the old path.

Compile the `make nano` command with `-DNANO_TAIL_CHECK` and run the
result with both shards and normal tree, screen and sparse flags. The
test in `bench/nano_tail.inc` compares 1–8 rows to sequential steps at
positions 0, 13, 2045 and 2051. All 32 runs matched byte-for-byte for
the live recurrent slot, target KV, index keys, taps, draft KV, final
hidden state and logits. Eight rows including draft context took
31–34 ms vs 127–132 ms sequentially. This reduces time to first token.

### ARM64 draft control and fallback sampling

`make nano` links `src/aarch64/nano_draw.S` directly into the worker.
`nano_draw` writes the exact LCG states for every possible accepted
prefix, and NEON converts the high words to uniforms. `nano_window`
implements the original 12-in-16 cutoff; verified suffix copies do not
count towards it. `nano_suffix` finds the longest recent suffix with NEON.
CPU sampling always uses ARM64 for penalties, peak, screening, probability
sorting, nucleus selection and RNG. `NANO_ASM_SAMPLE` is obsolete. The
worker uses `nano_exp.S` to gather logit IDs and compute four probabilities
at once. `nano_log.S` computes log(min_p) once per request. With default
rounding `bench/nano_exp.c` matches Darwin 26C62 expf from -0 through
-infinity (all 2,139,095,041 patterns) and `bench/nano_log.c` matches
logf on all 2^32 inputs. These are return-bit checks, not errno checks.
`nano_ties.S` selects the original rank
for ambiguous ties, following only the relevant partition. Its ordering
is pinned to Darwin build 26C62; rerun `bench/nano_ties.c` after a system
update to check agreement with the host qsort. Only the differential test
`bench/nano_sample.c` links Accelerate. The GPU verifier samples in Metal.
`--test-tree` covers the assembly boundaries as well as tree rollback.
In `nano-cut`, CPU and Metal evaluate `fma(temperature, logMinP, peak)`
with one rounding, including the BF16 screening audit. The draw control
word 3 holds logMinP, not the rounded product. Stage shaders and the
worker together. The regression exercises 128 deliberately ambiguous
draws across four rows, with rounding errors in both directions.
`nano_zip.S` interleaves the original ID/probability pool for ties;
only a stricter top-p tail cutoff requires rebuilding that pool.
`nano-fastties` uses NEON masks for 64-key partition scans at n >= 256.
`bench/nano_ties_fast.c` compares with qsort and the former scalar path.
For n >= 8192 and 0 < k <= n/256 the kth largest maximum of disjoint
64-value blocks is a lower bound on the kth probability. Sort only
values strictly above the bound, padding to k with the bound if needed.
The full list and probabilities remain available for ID lookup. Compile
`bench/nano_sample.c` with `-DNANO_TIES_COMPARE` and add
`bench/nano_ties_scalar.S` for paired full-draw timing. At k=1000,
min-p=0, 262144 synthetic values with 16/256/4096 levels, median CPU
time fell from 2.17–2.41 ms to 0.46–0.48 ms. The default unordered
sampler does not enter this path.

`NANO_MASKED=1` exports 8192 SIMD ballots (32 KiB) from the single-row
BF16 rescore to `nano_masked`. Rejected logits are stale by design. The
NEON scan visits set bits in ascending ID order, finds the first peak,
then filters only these IDs with the same fused min-p cutoff. Ordered
sampling, GPU sampling, unfiltered rows, verifier rows, penalties and
the full BF16 audit use dense output. `nano_init_draw` also sets up the
192-byte tree control block in assembly. On M5 Max the CPU-only sampler
averaged 19.32 vs 0.62 us with 1–32 survivors; end-to-end differences
were below 0.5% on the paired T=1 and T=.73 runs.

### Metal driver and command encoding experiments

`bench/nano_driver.m` identifies the implementations of the public
encoding, commit and completion methods and times 1024 dispatches.
On AGXG17X 363.5.5 / IOGPUFamily 163.1.4, the encoding and commit
methods resolved to AGXMetalG17X, completion to Metal.framework.
Median CPU encode was 350.5 us with six individual bindings vs 335.5
us batched. The commit call took 2.75 us, excluding GPU completion.

For an isolated worker build add `-DNANO_SUBMIT -DNANO_GAPS` and
`src/aarch64/nano_submit.S` to the release compiler command. Use
schedule 23 and request `experiment` 0 (baseline), 1 (ARM64 dispatch
records), or 2 (immutable Metal indirect commands). Do not combine
with graph-mutating comparison flags. Dynamic index-score launches
use the actual context length; paused tap offsets bypass replay.
Across 195 verifier cycles per arm the median CPU interval before
submission fell from 364 to 346 us for ASM and 347 to 105 us for ICB.
Most of this work already overlaps GPU drafting. Neither variant gave
a consistent end-to-end gain; both stay out of the release worker.
Mode 3 additionally registers immutable weights in a queue residency
set after packing and retains explicit tracking for mutable resources.
Use separate workers to avoid residency transitions. Median verifier
encoding fell to about 40 us, but a matched pair of warm four-prompt
runs gave 72.21 vs 72.02 tok/s. GPU clocks varied across longer runs.

`NANO_CASCADE=1` appends the DFlash2 context projection in a second
serial encoder on the target command buffer during prefill and non-tree
verification. Tree verification already chains context and state advance.
Profiling keeps separate submissions. `NANO_CASCADE_COMPARE` selects the
path per request via `experiment` (0/1) and logs token pipe writes and
separate context submissions. Accepted rows are written as one batch of
newline-delimited frames, without waiting for the next decode step.
History uses alternating buffers, and log(min_p) is computed once per
request, retaining the CPU sampler's original multiply-add order.

Eight interleaved 193-token pairs (seed 3637, schedule 23) matched
all 1544 IDs. Cascading removed 49 separate context submissions but
measured 69.73 vs 70.44 tok/s (median change -0.25%). Leave it off.
Both modes used 1170 token pipe writes for 1544 rows. `bench/nano_tekken.m`
measured 11.4 ns/frame vs 67.2 with snprintf, excluding pipe I/O.

On four paired 1025-token runs with adaptive drafting, the earlier NEON CPU
scan measured 56.89 vs 56.44 tok/s with the original scan. This small
difference is within the observed run-to-run variation. All 4100 IDs
matched. A separate 559-token release replay matched the reference.

Experimental settings, off by default:

* `NANO_DRAW_RADIUS=0.4` biases only proposal scores toward candidate
  intervals near the known random draw. The target distribution is unchanged.
* `NANO_DRAW_COST=25` uses a capped token balance in sixteenths instead
  of the fixed window. It did not consistently improve long responses.
* `NANO_PROBE=0.65` allows learned drafting to resume after a pause.
  `nano_probe` checks average peak mass inside the draft vocabulary
  over 16 ordinary draws after a 32–256 draw cooldown. Deferred taps
  accumulate in the existing 512-row buffer; project the consumed prefix
  before resuming or when the next copy could overflow it. Only supported
  for sampled trees with CPU fallback. In paired runs with NEON enabled,
  10 × 385 tokens improved from 62.18 to 62.64 tok/s, but 4 × 1025
  dropped from 56.55 to 55.70. Keep the fixed cutoff for general use.
