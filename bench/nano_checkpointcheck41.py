#!/usr/bin/env python3
"""Independent differential test suite for Nano recurrent-state checkpoints.

Runs a stateful fake-Metal worker (bench/nano_checkpointcheck41_sim.m) on 12
adversarial multi-turn scenarios and compares EVERY non-cancelled, non-refused
request against a FRESH COLD single-request run of the exact same prompt:
  - Exact NAS1 output token IDs AND raw token bytes must match 100%;
  - Exact final recurrent-state digest (all 64 conv/GDP buffers), KV digest,
    and indexer-key digest must match 100%;
  - On checkpoint hits (cached > 0), checks cached < prompt, verifies memory
    budget <= 256 MiB, and checks prefill block-boundary equivalence against
    the cold path when requested (--strict-blocks);
  - Runs 3 negative-control fault injections (state_tail, kv_stale, mtp_ring)
    proving the stateful harness catches corrupted/stale state immediately.

CPU-only: zero GPU commands, zero lock, zero weight-page reads.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


NAS1_MAGIC = b"NAS1"
CTRL_READY = 0xFFFFFFF0
CTRL_REFUSAL = 0xFFFFFFF1
CTRL_DONE = 0xFFFFFFF2


@dataclass
class Req:
    """One NAS1 wire request.

    ids: explicit token IDs AFTER implicit BOS(1) (remember nano_parts always
    prepends BOS=1, so prompt length = 1 + len(ids)!).
    """
    ids: list[int]
    limit: int = 12
    seed: int = 12345
    temp: float = 0.0
    min_p: float = 0.05
    top_p: float = 1.0
    penalty: float = 1.0
    top_k: int = 0
    window: int = 64
    label: str = ""
    expect_refusal: int = 0
    raw_payload: bytes | None = None
    # Optional expectation when checkpoints are enabled (--expect-checkpoints):
    expect_cached_min: int | None = None
    expect_cached_max: int | None = None


def encode_nas1(req: Req) -> bytes:
    if req.raw_payload is not None:
        payload = req.raw_payload
    else:
        payload = b"".join(struct.pack("<I", (t & 0x7FFFFFFF) | 0x80000000) for t in req.ids)
    hdr = struct.pack(
        "<4sIIQffffII",
        NAS1_MAGIC,
        len(payload),
        req.limit,
        req.seed,
        req.temp,
        req.min_p,
        req.top_p,
        req.penalty,
        req.top_k,
        req.window,
    )
    return hdr + payload


def parse_nas1_stdout(data: bytes) -> list[dict[str, Any]]:
    off = 0
    n = len(data)
    out: list[dict[str, Any]] = []
    ready_seen = False
    cur: dict[str, Any] | None = None
    while off < n:
        if off + 8 > n:
            raise AssertionError(f"truncated frame header at {off}/{n}")
        a, b = struct.unpack_from("<II", data, off)
        off += 8
        if a == CTRL_READY:
            assert not ready_seen and b == 1, (a, b)
            ready_seen = True
        elif a == CTRL_REFUSAL:
            assert cur is None, "refusal mid-request"
            out.append({"refusal": b})
        elif a == CTRL_DONE:
            assert cur is not None, "done without prompt header"
            cur["done"] = b
            out.append(cur)
            cur = None
        elif a & 0x80000000:
            assert cur is None, "nested prompt header"
            cur = {"prompt": a & 0x7FFFFFFF, "cached": b, "tokens": [], "bytes": []}
        else:
            assert cur is not None, "token outside request"
            if off + b > n:
                raise AssertionError(f"truncated token bytes at {off}+{b}/{n}")
            cur["tokens"].append(a)
            cur["bytes"].append(data[off : off + b])
            off += b
    assert ready_seen, "missing ready frame"
    assert cur is None, "unterminated request"
    return out


def make_tokens(length: int, salt: int, end_tok: int | None = None) -> list[int]:
    """Generate deterministic non-special token IDs in [500, 60000)."""
    x = (salt * 0x9E3779B97F4A7C15 + 0x1234567) & 0xFFFFFFFFFFFFFFFF
    out: list[int] = []
    for i in range(length):
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 7)
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        out.append(500 + ((x >> 32) % 59000))
    if end_tok is not None and length > 0:
        out[-1] = end_tok
    return out


def run_worker(
    binary: str,
    shards: list[str],
    reqs: list[Req],
    env_extra: dict[str, str],
    tmpdir: Path,
    tag: str,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], str]:
    inp = b"".join(encode_nas1(r) for r in reqs)
    log_path = tmpdir / f"{tag}.jsonl"
    env = dict(env_extra)
    env["CHECK_LOG"] = str(log_path)
    proc = subprocess.run(
        [binary, *shards],
        input=inp,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        return proc.returncode, [], [], stderr
    frames = parse_nas1_stdout(proc.stdout)
    logs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    return 0, frames, logs, stderr


def build_scenarios() -> list[tuple[str, list[Req], str | None]]:
    """Return list of (name, reqs, cancel_spec_or_None)."""
    scenarios: list[tuple[str, list[Req], str | None]] = []

    # 1. JAW reasoning strip (exact openai_compat.rs:99 pattern):
    # Turn 1 ends with [/INST](4) at prompt len 600. Turn 1 generates tokens.
    # Turn 2 keeps Turn 1 prompt (len 600), appends stripped assistant answer + EOS(2) + [INST](3) + user2 + [/INST](4).
    # Turn 3 strips Turn 2 reasoning and appends user3 + [/INST](4).
    t1_prompt = make_tokens(599, 101, end_tok=4)  # prompt len = 1 + 599 = 600
    t2_suffix = make_tokens(80, 102) + [2, 3] + make_tokens(120, 103, end_tok=4)
    t3_suffix = make_tokens(90, 104) + [2, 3] + make_tokens(140, 105, end_tok=4)
    scenarios.append((
        "jaw_reasoning_strip",
        [
            Req(t1_prompt, limit=24, label="turn1"),
            Req(t1_prompt + t2_suffix, limit=24, label="turn2_stripped", expect_cached_min=1, expect_cached_max=600),
            Req(t1_prompt + t2_suffix + t3_suffix, limit=24, label="turn3_stripped", expect_cached_min=1, expect_cached_max=802),
        ],
        None,
    ))

    # 2. Multi-turn JAW crossing 512, 1024 (MTP ring), 2048 (sparse index), 3072
    u1 = make_tokens(699, 201, end_tok=4)   # prompt 700
    a1u2 = make_tokens(450, 202) + [2, 3] + make_tokens(348, 203, end_tok=4)  # +800 -> prompt 1500
    a2u3 = make_tokens(500, 204) + [2, 3] + make_tokens(498, 205, end_tok=4)  # +1000 -> prompt 2500 (>2048!)
    a3u4 = make_tokens(300, 206) + [2, 3] + make_tokens(398, 207, end_tok=4)  # +700 -> prompt 3200
    scenarios.append((
        "jaw_multi_turn_long",
        [
            Req(u1, limit=16, label="t1_700"),
            Req(u1 + a1u2, limit=16, label="t2_1500"),
            Req(u1 + a1u2 + a2u3, limit=16, label="t3_2500"),
            Req(u1 + a1u2 + a2u3 + a3u4, limit=16, label="t4_3200"),
        ],
        None,
    ))

    # 3. Mid-block edit: prompt 2600 (saves intermediate checkpoints at 1024, 2048) -> edit at 2100 (hit 2048), 1300 (hit 1024), 700, 513, 512, 511, 100
    p3 = make_tokens(2599, 301, end_tok=4)
    p3_edit2100 = list(p3); p3_edit2100[2099] = 42210
    p3_edit1300 = list(p3); p3_edit1300[1299] = 42130
    p3_edit700  = list(p3); p3_edit700[699]   = 42424
    p3_edit513  = list(p3); p3_edit513[512]   = 42113
    p3_edit512  = list(p3); p3_edit512[511]   = 42112
    p3_edit511  = list(p3); p3_edit511[510]   = 42111
    p3_edit100  = list(p3); p3_edit100[99]    = 43434
    scenarios.append((
        "mid_block_edit",
        [
            Req(p3, limit=16, label="base_2600"),
            Req(p3_edit2100, limit=16, label="edit_at_2100", expect_cached_min=1024, expect_cached_max=2048),
            Req(p3_edit1300, limit=16, label="edit_at_1300", expect_cached_min=1024, expect_cached_max=1299),
            Req(p3_edit700, limit=16, label="edit_at_700", expect_cached_max=700),
            Req(p3_edit513, limit=16, label="edit_at_513", expect_cached_max=513),
            Req(p3_edit512, limit=16, label="edit_at_512", expect_cached_max=512),
            Req(p3_edit511, limit=16, label="edit_at_511", expect_cached_max=511),
            Req(p3_edit100, limit=16, label="edit_at_100", expect_cached_max=100),
        ],
        None,
    ))

    # 4. Branching tree: A -> A+B1 -> A+B2 -> A+B1+C1 -> A+B2+C2 -> A (exact length == checkpoint -> cached < prompt!)
    A = make_tokens(599, 401, end_tok=4)       # prompt 600
    B1 = make_tokens(499, 402, end_tok=4)      # prompt 1100
    B2 = make_tokens(599, 403, end_tok=4)      # prompt 1200
    C1 = make_tokens(300, 404, end_tok=4)      # prompt 1400
    C2 = make_tokens(300, 405, end_tok=4)      # prompt 1500
    scenarios.append((
        "branching_tree",
        [
            Req(A, limit=16, label="A_600"),
            Req(A + B1, limit=16, label="A_B1_1100"),
            Req(A + B2, limit=16, label="A_B2_1200", expect_cached_max=600),
            Req(A + B1 + C1, limit=16, label="A_B1_C1_1400"),
            Req(A + B2 + C2, limit=16, label="A_B2_C2_1500"),
            Req(A, limit=16, label="A_exact_600", expect_cached_max=599),
        ],
        None,
    ))

    # 5. Shortening & equal length (cached must ALWAYS be < prompt!)
    L1200 = make_tokens(1199, 501, end_tok=4)
    scenarios.append((
        "shortening_and_equal",
        [
            Req(L1200, limit=16, label="len_1200"),
            Req(L1200[:799], limit=16, label="short_800", expect_cached_max=799),
            Req(L1200, limit=16, label="equal_1200", expect_cached_max=1199),
            Req(L1200[:199], limit=16, label="short_200", expect_cached_max=199),
            Req([], limit=8, label="bos_only_1", expect_cached_max=0),
        ],
        None,
    ))

    # 6. History swap & wire refusals (1=prompt, 2=budget, 3=invalid sampling) + limit=1
    S1 = make_tokens(511, 601, end_tok=4)  # prompt 512
    S2 = S1 + make_tokens(128, 602, end_tok=4)
    S3 = S2 + make_tokens(128, 603, end_tok=4)
    scenarios.append((
        "history_swap_and_refusals",
        [
            Req(S1, limit=12, label="s1"),
            Req([], limit=12, raw_payload=b"\xff\xff\xff\x7f", label="refuse_prompt_1", expect_refusal=1),
            Req(S2, limit=0, label="refuse_budget_2", expect_refusal=2),
            Req(S2, limit=12, temp=-1.0, label="refuse_invalid_3", expect_refusal=3),
            Req(S2, limit=1, label="s2_limit1"),
            Req(S3, limit=12, label="s3_after_limit1"),
            Req(S1 + make_tokens(64, 604, end_tok=4), limit=12, label="s1_alt_branch"),
        ],
        None,
    ))

    # 7a. Cancel mid-prefill (req 1 cancels at prefill block 2 of 4 -> next req must NOT trust cancelled state!)
    C_base = make_tokens(511, 701, end_tok=4)        # prompt 512
    C_long = C_base + make_tokens(1600, 702, end_tok=4)  # prompt 2112 (4 blocks after 512)
    C_after = C_base + make_tokens(700, 703, end_tok=4)
    scenarios.append((
        "cancel_prefill",
        [
            Req(C_base, limit=12, label="pre_cancel_512"),
            Req(C_long, limit=12, label="cancelled_prefill_2112"),
            Req(C_after, limit=12, label="after_cancel_branch"),
            Req(C_long, limit=12, label="retry_cancelled_prompt"),
        ],
        "1:prefill:2",
    ))

    # 7b. Cancel mid-decode (req 1 cancels at decode step 2 -> next req strips reasoning or branches!)
    CD1 = make_tokens(599, 711, end_tok=4)
    CD2 = CD1 + make_tokens(200, 712, end_tok=4)
    CD3 = CD2 + make_tokens(150, 713, end_tok=4)
    scenarios.append((
        "cancel_decode",
        [
            Req(CD1, limit=16, label="cd1"),
            Req(CD2, limit=32, label="cd2_cancel_decode"),
            Req(CD2 + make_tokens(90, 714, end_tok=4), limit=16, label="cd3_after_cancel_strip"),
            Req(CD3, limit=16, label="cd4_branch"),
        ],
        "1:decode:2",
    ))

    # 8. Recurrent state ring mod 8: all 8 residues pos % 8 == 0..7 (512..519)
    mod8_reqs: list[Req] = []
    for r in range(8):
        p = make_tokens(511 + r, 800 + r, end_tok=4)  # prompt len = 512 + r
        mod8_reqs.append(Req(p, limit=10, label=f"mod8_base_{512+r}"))
        mod8_reqs.append(Req(p + make_tokens(64, 820 + r, end_tok=4), limit=10, label=f"mod8_ext_{512+r}"))
    scenarios.append(("ring_mod8_states", mod8_reqs, None))

    # 9. MTP ring mod 1024 wraparound + sparse attention 2048 boundary
    # Prompt 900 -> generates 260 tokens (pos reaches ~1160, wrapping 1024 ring and overwriting slots 0..136!)
    # Then Turn 2 rolls back to prompt 900 (stripped reasoning) + extends past 2048!
    R900 = make_tokens(899, 901, end_tok=4)
    R900_ext = R900 + make_tokens(1300, 902, end_tok=4)  # prompt 2200 (> 2048!)
    R900_ext2 = R900_ext + make_tokens(400, 903, end_tok=4)  # prompt 2600
    scenarios.append((
        "ring_1024_mtp_and_2048",
        [
            Req(R900, limit=260, label="wrap_1024_gen"),
            Req(R900_ext, limit=24, label="rollback_900_cross_2048"),
            Req(R900_ext2, limit=24, label="extend_2600"),
            Req(R900 + make_tokens(150, 904, end_tok=4), limit=24, label="back_to_900_short_1050"),
        ],
        None,
    ))

    # 9b. Exact ring/index boundaries 1023/1024/1025 and 2047/2048/2049
    ring_edge_reqs: list[Req] = []
    for base_len, salt in ((1023, 950), (1024, 951), (1025, 952), (2047, 960), (2048, 961), (2049, 962)):
        p = make_tokens(base_len - 1, salt, end_tok=4)
        ring_edge_reqs.append(Req(p, limit=16, label=f"edge_base_{base_len}"))
        ring_edge_reqs.append(Req(p + make_tokens(40, salt + 100, end_tok=4), limit=16, label=f"edge_ext_{base_len}"))
    scenarios.append(("ring_1024_2048_exact_edges", ring_edge_reqs, None))

    # 10. 8192 MTP ceiling boundary: 8191 (<8192, MTP ON) -> 8192 (MTP OFF) -> 8300 (MTP OFF) -> 8191 (MTP ON!) -> 4096 (MTP ON!)
    P4096 = make_tokens(4095, 1001, end_tok=4)
    P8191 = P4096 + make_tokens(4094, 1002, end_tok=4)   # len = 1 + 4095 + 4094 = 8190 -> wait: make 8191!
    P8191 = P4096 + make_tokens(4095, 1002, end_tok=4)   # prompt len = 1 + 8190 = 8191 (< 8192!)
    P8192 = P8191 + [4]                                  # prompt len = 8192 (>= 8192!)
    P8300 = P8192 + make_tokens(108, 1003, end_tok=4)    # prompt len = 8300 (>= 8192!)
    scenarios.append((
        "boundary_8192_mtp",
        [
            Req(P8191, limit=12, label="p8191_mtp_on"),
            Req(P8192, limit=12, label="p8192_mtp_off"),
            Req(P8300, limit=12, label="p8300_mtp_off"),
            Req(P8191, limit=12, label="p8191_return_mtp_on", expect_cached_max=8190),
            Req(P4096 + make_tokens(120, 1004, end_tok=4), limit=12, label="p4216_after_8192_mtp_on"),
        ],
        None,
    ))

    # 10b. Cold >=8192 -> <8192 (nomtp invalidation: checkpoints saved without MTP MUST NOT be restored for <8192!)
    P9000 = make_tokens(8999, 1050, end_tok=4)
    scenarios.append((
        "cold_8192_to_lt8192_nomtp",
        [
            Req(P9000, limit=10, label="cold_9000_nomtp"),
            Req(P9000[:4999] + [4], limit=12, label="lt8192_must_skip_nomtp", expect_cached_max=0),
            Req(P9000[:4999] + [4] + make_tokens(200, 1051, end_tok=4), limit=12, label="lt8192_now_hits_mtp", expect_cached_min=1024),
        ],
        None,
    ))

    # 10c. NANO_LONG_DRAFT=1 budget gate (>=512 vs <512) & target-only prefix coherence on f7f5fe4:
    # (a) 8500 limit=512 (MTP ON!) -> 9000 limit=512 (JAW strip to 8500, MTP ON!) -> 9200 limit=64 (target-only!)
    #     -> 9100 limit=512 (back to 8500, MTP ON again!) -> 6000 limit=16 (<8192, MTP ON!)
    LD8500 = make_tokens(8499, 1070, end_tok=4)
    scenarios.append((
        "long_draft_8192_budget_gate",
        [
            Req(LD8500, limit=512, label="ld_8500_b512_mtp_on"),
            Req(LD8500 + make_tokens(500, 1071, end_tok=4), limit=512, label="ld_9000_b512_strip"),
            Req(LD8500 + make_tokens(700, 1072, end_tok=4), limit=64, label="ld_9200_b64_target_only"),
            Req(LD8500 + make_tokens(600, 1073, end_tok=4), limit=512, label="ld_9100_b512_mtp_still_ok"),
            Req(LD8500[:5999] + [4], limit=16, label="ld_6000_lt8192_mtp_on"),
        ],
        None,
    ))

    # (b) Cold target-only >=8192 (limit=16 -> targetOnly=1, NO MTP!) followed by limit=512:
    #     under NANO_LONG_DRAFT=1, targetOnly=0 skips nomtp checkpoints (cached=0), runs cold with MTP,
    #     and saves fresh mtp=1 checkpoints that Req 2 (<8192) can then restore!
    #     under NANO_LONG_DRAFT=0, both Req 0 and Req 1 are targetOnly=1 (nomtp), so Req 2 (<8192) MUST get cached=0!
    LT8500 = make_tokens(8499, 1080, end_tok=4)
    scenarios.append((
        "long_draft_target_only_coherence",
        [
            Req(LT8500, limit=16, label="to_8500_b16_nomtp"),
            Req(LT8500 + make_tokens(500, 1081, end_tok=4), limit=512, label="to_9000_b512_after_nomtp"),
            Req(LT8500[:4999] + [4], limit=16, label="to_5000_lt8192_must_have_mtp"),
            Req(LT8500[:4999] + [4] + make_tokens(200, 1082, end_tok=4), limit=16, label="to_5200_now_hits_mtp", expect_cached_min=1024),
        ],
        None,
    ))

    # 11. Token-8 span boundary edge (nano_span.inc:86: tok==8 && ids[j+1]==7 merges span!)
    E8 = make_tokens(599, 1101, end_tok=8)   # prompt 600 ending in token 8!
    E8_merge = E8 + [7] + make_tokens(199, 1102, end_tok=4)   # ids[600]==7 merges span across 600!
    E8_split = E8 + [555] + make_tokens(199, 1103, end_tok=4) # ids[600]!=7 keeps span boundary at 600!
    scenarios.append((
        "span_token8_edge",
        [
            Req(E8, limit=12, label="end_tok8_600"),
            Req(E8_merge, limit=12, label="tok8_followed_by_7_merge"),
            Req(E8_split, limit=12, label="tok8_followed_by_555_split"),
        ],
        None,
    ))

    # 12. Eviction over 8 slots + repeated prompt ckLast retention:
    # 10 consecutive JAW turns (each +1024 tokens -> prompt grows from 1024 to ~10240, crossing 8192 too!),
    # plus a repeated exact prompt at turn 5 and a rollback to turn 3!
    ev_turns: list[list[int]] = []
    cur_ev = make_tokens(1023, 1200, end_tok=4)  # len 1024
    ev_turns.append(list(cur_ev))
    for k in range(1, 10):
        cur_ev = cur_ev + make_tokens(1024, 1200 + k, end_tok=4)
        ev_turns.append(list(cur_ev))
    ev_reqs = [Req(ev_turns[k], limit=10, label=f"ev_t{k}") for k in range(10)]
    ev_reqs.insert(5, Req(ev_turns[4], limit=10, label="ev_repeat_t4"))  # exact repeat of turn 4 -> tests ckLast!
    ev_reqs.append(Req(ev_turns[2] + make_tokens(120, 1299, end_tok=4), limit=10, label="ev_rollback_t2"))
    scenarios.append(("eviction_and_repeat", ev_reqs, None))

    return scenarios


def check_prefill_schedule_equivalence(
    cold_steps: list[list[Any]],
    warm_steps: list[list[Any]],
    cached: int,
) -> tuple[bool, str]:
    """Check whether the warm prefill steps after `cached` match the exact tail
    of the cold prefill schedule starting at `cached`.
    """
    if cached == 0:
        if cold_steps != warm_steps:
            return False, f"cached=0 schedule differs: cold={cold_steps} warm={warm_steps}"
        return True, ""
    # Find index in cold_steps where startPos == cached
    tail = [s for s in cold_steps if s[1] >= cached]
    if not tail or tail[0][1] != cached:
        return False, f"cached={cached} is NOT a cold prefill block boundary! cold_starts={[s[1] for s in cold_steps]}"
    if tail != warm_steps:
        return False, f"post-checkpoint schedule differs from cold tail: cold_tail={tail} warm={warm_steps}"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--shards", nargs=2, required=True)
    ap.add_argument("--checkpoint-env", default="", help="Optional KEY=VAL to enable checkpoints (e.g. NANO_CHECKPOINT=1)")
    ap.add_argument("--off-env", default="", help="Optional KEY=VAL to force checkpoints OFF for rollback test")
    ap.add_argument("--baseline-binary", default="", help="Optional unpatched 42ec6a9 binary to compare rollback OFF")
    ap.add_argument("--strict-blocks", action="store_true", help="Fail if a checkpoint hit does not match cold prefill block boundaries")
    ap.add_argument("--expect-hits", action="store_true", help="Assert JAW reasoning-strip scenario actually hits checkpoint (cached > 0)")
    ap.add_argument("--long-draft", action="store_true", help="Enable NANO_LONG_DRAFT=1 (f7f5fe4)")
    ap.add_argument("--max-extra-mib", type=float, default=256.0)
    args = ap.parse_args()

    home = os.environ.get("HOME", str(Path.home()))
    model_dir = Path(home) / "models" / "nemochonk-nano"
    base_env = {
        "HOME": home,
        "NANO_WIRE": "1",
        "NANO_ESC12": "1",
        "NANO_HISTORY_EXACT": "1",
        "NANO_SHORT_EXACT": "1",
        "NANO_UP2": "1",
        "NANO_TAP_NORM": "1",
        "NANO_GATE12": "1",
        "NANO_ROUTER16": "1",
        "NANO_MASKED": "1",
        "NANO_BYTE_UP": "3",
        "NANO_DOWN2": "1",
        "NANO_HEAD6": "1",
        "NANO_EXACT_CUT": "1",
        "NANO_LEAD": "2",
        "NANO_TAIL": "1",
        "NANO_SPARSE": "1",
        "NANO_SCHEDULE": "23",
        "NANO_EARLY": "1",
        "NANO_SHORT_HEAD": "1",
        "NANO_CTX8": "1",
        "NANO_BODY8": "1",
        "NANO_GQA": "1",
        "NANO_TREE": "1",
        "NANO_SCREEN": "1",
        "NANO_PACK": "1",
        "NANO_AHEAD": "1",
        "NANO_MTP_ONLY": "1",
        "NANO_MTP_AB": "1",
        "NANO_MTP_CACHE": "1",
        "NANO_MTP_FORK": "957",
        "NANO_FORK_SELECT": "3",
        "NANO_FORK_HIGH": "128",
        "NANO_YIELD": "3",
        "NANO_LONG_DRAFT": "1" if args.long_draft else "0",
        "NANO_MTP_PATH": str(model_dir / "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"),
    }

    run_env = dict(base_env)
    if args.checkpoint_env:
        k, v = args.checkpoint_env.split("=", 1)
        run_env[k] = v

    scenarios = build_scenarios()
    total_reqs = 0
    total_hits = 0
    block_mismatches = 0
    cold_alloc: int | None = None
    warm_alloc: int | None = None

    with tempfile.TemporaryDirectory(prefix="nano-ckptcheck41-") as td:
        tdir = Path(td)

        # Cache cold reference runs by (tuple(ids), limit, seed, temp, ...)
        cold_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}

        def get_cold(req: Req, idx_tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
            nonlocal cold_alloc
            key = (tuple(req.ids), req.limit, req.seed, req.temp, req.min_p, req.top_p, req.penalty, req.top_k, req.window)
            if key in cold_cache:
                return cold_cache[key]
            rc, frames, logs, err = run_worker(
                args.baseline_binary or args.binary, args.shards, [req], base_env, tdir, f"cold_{idx_tag}"
            )
            if rc != 0:
                raise RuntimeError(f"cold reference failed (rc={rc}) for {idx_tag}:\n{err}")
            assert len(frames) == 1, f"expected 1 frame in cold run, got {len(frames)}"
            req_logs = [x for x in logs if "req" in x]
            startup = [x for x in logs if x.get("startup")]
            if startup and cold_alloc is None:
                cold_alloc = startup[0]["total_alloc"]
            assert len(req_logs) == 1
            assert frames[0]["cached"] == 0, "cold run must have cached==0"
            cold_cache[key] = (frames[0], req_logs[0])
            return cold_cache[key]

        print("=== Differential scenarios (warm/checkpoint session vs fresh cold reference) ===")
        for name, reqs, cancel_spec in scenarios:
            env_s = dict(run_env)
            if args.expect_hits and name in ("cold_8192_to_lt8192_nomtp", "eviction_and_repeat"):
                env_s["NANO_CHECKPOINT_HASH"] = "1"
            if cancel_spec:
                env_s["CANCEL_SPEC"] = cancel_spec
            rc, frames, logs, err = run_worker(args.binary, args.shards, reqs, env_s, tdir, f"scen_{name}")
            if rc != 0:
                print(f"FAIL [{name}]: worker crashed/failed rc={rc}\n{err}", file=sys.stderr)
                return 1
            startup = [x for x in logs if x.get("startup")]
            if startup and warm_alloc is None:
                warm_alloc = startup[0]["total_alloc"]
            if args.expect_hits and name == "cold_8192_to_lt8192_nomtp":
                assert "nomtp " in err and not err.rstrip().endswith("nomtp 0"), f"expected nomtp > 0 in stderr:\n{err}"
            if args.expect_hits and name == "eviction_and_repeat":
                assert "evicted " in err and "evicted 0 " not in err.splitlines()[-1], f"expected evicted > 0 in stderr:\n{err}"
            assert len(frames) == len(reqs), f"{name}: frame count {len(frames)} != {len(reqs)}"
            req_logs = [x for x in logs if "req" in x or "refusal" in x]
            assert len(req_logs) == len(reqs), f"{name}: log count {len(req_logs)} != {len(reqs)}"

            scen_hits = 0
            scen_cached_list = []
            for idx, (req, fr, lg) in enumerate(zip(reqs, frames, req_logs)):
                if req.expect_refusal:
                    assert fr.get("refusal") == req.expect_refusal, f"{name}[{idx}]: expected refusal {req.expect_refusal}, got {fr}"
                    continue
                assert "refusal" not in fr, f"{name}[{idx}]: unexpected refusal {fr}"
                total_reqs += 1
                cached = fr["cached"]
                prompt = fr["prompt"]
                scen_cached_list.append(cached)
                if cached > 0:
                    scen_hits += 1
                    total_hits += 1
                assert cached < prompt, f"{name}[{idx}] ({req.label}): cached={cached} >= prompt={prompt}!"
                if req.expect_cached_max is not None:
                    assert cached <= req.expect_cached_max, (
                        f"{name}[{idx}] ({req.label}): cached={cached} > allowed max {req.expect_cached_max}!"
                    )
                if args.expect_hits and req.expect_cached_min is not None:
                    assert cached >= req.expect_cached_min, (
                        f"{name}[{idx}] ({req.label}): expected checkpoint hit >= {req.expect_cached_min}, got cached={cached}"
                    )

                # Skip cold comparison only for the intentionally cancelled request itself
                if lg.get("cancelled"):
                    continue

                cold_fr, cold_lg = get_cold(req, f"{name}_{idx}")
                if fr["prompt"] != cold_fr["prompt"] or fr["done"] != cold_fr["done"]:
                    print(f"FAIL [{name}[{idx}] {req.label}]: header/done mismatch warm={fr} cold={cold_fr}", file=sys.stderr)
                    return 1
                if fr["tokens"] != cold_fr["tokens"] or fr["bytes"] != cold_fr["bytes"]:
                    print(
                        f"FAIL [{name}[{idx}] {req.label}]: OUTPUT MISMATCH vs cold!\n"
                        f"  warm cached={cached} tokens={fr['tokens'][:10]}...\n"
                        f"  cold cached=0 tokens={cold_fr['tokens'][:10]}...",
                        file=sys.stderr,
                    )
                    return 1
                for field_name in ("state_digest", "kv0_digest", "key0_digest"):
                    if lg[field_name] != cold_lg[field_name]:
                        print(
                            f"FAIL [{name}[{idx}] {req.label}]: {field_name} mismatch! "
                            f"warm={lg[field_name]} cold={cold_lg[field_name]} (cached={cached})",
                            file=sys.stderr,
                        )
                        return 1

                # Verify targetOnly coherence under NANO_LONG_DRAFT=1:
                if args.long_draft and name == "long_draft_8192_budget_gate":
                    if idx in (0, 1, 3, 4):
                        assert lg.get("target_only") == 0, f"{name}[{idx}]: expected target_only=0 (MTP ON), got {lg}"
                    elif idx == 2:
                        assert lg.get("target_only") == 1, f"{name}[{idx}]: expected target_only=1 (budget<512), got {lg}"
                if not args.long_draft and name == "long_draft_target_only_coherence" and idx == 2:
                    assert cached == 0, f"{name}[2]: under LONG_DRAFT=0 Req 0/1 had no MTP, expected cached=0 got {cached}"
                if args.long_draft and name == "long_draft_target_only_coherence":
                    if idx == 0:
                        assert lg.get("target_only") == 1, f"{name}[{idx}]: expected target_only=1, got {lg}"
                    elif idx == 1:
                        # If a no-MTP checkpoint was restored (cached>0), prefix has no draft state -> MUST be target_only=1!
                        # If fell back to cold (cached==0), budget>=512 -> MUST be target_only=0!
                        want_to = 1 if cached > 0 else 0
                        assert lg.get("target_only") == want_to, (
                            f"{name}[{idx}]: incoherent target_only={lg.get('target_only')} for cached={cached} (expected {want_to})"
                        )
                    elif idx in (2, 3):
                        assert lg.get("target_only") == 0, f"{name}[{idx}]: <8192 must have target_only=0, got {lg}"

                ok_blk, msg_blk = check_prefill_schedule_equivalence(cold_lg["prefill"], lg["prefill"], cached)
                if not ok_blk:
                    block_mismatches += 1
                    print(f"  WARN [{name}[{idx}] {req.label}]: {msg_blk}")
                    if args.strict_blocks:
                        return 1

            print(f"  [PASS] {name:26s} reqs={len(reqs):2d} cached={scen_cached_list} hits={scen_hits}")

        # Budget check (Metal delta + 8-slot recurrent+MTP mmap ceiling <= 256 MiB)
        if cold_alloc is not None and warm_alloc is not None:
            delta_mib = (warm_alloc - cold_alloc) / (1024.0 * 1024.0)
            # Also report exact 8-slot mmap ceiling from state_slot_bytes
            slot_bytes = startup[0].get("state_slot_bytes", 0) if startup else 0
            ckpt8_mib = 8 * (slot_bytes + 12288) / (1024.0 * 1024.0)
            print(f"=== Memory budget: Metal delta={delta_mib:+.2f} MiB, 8-slot mmap ceiling={ckpt8_mib:.2f} MiB (limit <= {args.max_extra_mib:.1f} MiB) ===")
            if delta_mib > args.max_extra_mib or ckpt8_mib > args.max_extra_mib:
                print(f"FAIL: checkpoint memory exceeds {args.max_extra_mib:.1f} MiB!", file=sys.stderr)
                return 1

        # Rollback flag check: OFF vs baseline 42ec6a9
        if args.off_env and args.baseline_binary:
            print("=== Rollback flag OFF check vs unpatched 42ec6a9 ===")
            off_env = dict(base_env)
            k, v = args.off_env.split("=", 1)
            off_env[k] = v
            jaw_reqs = scenarios[0][1]
            rc1, f1, l1, e1 = run_worker(args.baseline_binary, args.shards, jaw_reqs, base_env, tdir, "rb_base")
            rc2, f2, l2, e2 = run_worker(args.binary, args.shards, jaw_reqs, off_env, tdir, "rb_off")
            assert rc1 == 0 and rc2 == 0, (rc1, rc2, e1, e2)
            assert f1 == f2, f"Rollback OFF frames differ from 42ec6a9:\n  base={f1}\n  off ={f2}"
            r1 = [x for x in l1 if "req" in x]
            r2 = [x for x in l2 if "req" in x]
            assert r1 == r2, f"Rollback OFF logs differ from 42ec6a9"
            print("  [PASS] rollback OFF identical to 42ec6a9")

        # Negative controls: prove stateful simulator catches injected corruptions!
        print("=== Negative control self-checks (must all be CAUGHT) ===")
        neg_cases = [
            ("NEG1_state_tail_corrupt", "state_tail", [
                Req(make_tokens(511, 9901, end_tok=4), limit=12, label="n1_a"),
                Req(make_tokens(511, 9901, end_tok=4) + make_tokens(64, 9902, end_tok=4), limit=12, label="n1_b"),
            ]),
            ("NEG2_kv_stale_pos650", "kv_stale", [
                Req(make_tokens(511, 9911, end_tok=4), limit=12, label="n2_a"),
                Req(make_tokens(511, 9911, end_tok=4) + make_tokens(300, 9912, end_tok=4), limit=12, label="n2_b"),
            ]),
            ("NEG3_mtp_ring_stale", "mtp_ring", [
                Req(make_tokens(511, 9921, end_tok=4), limit=12, label="n3_a"),
                Req(make_tokens(511, 9921, end_tok=4) + make_tokens(120, 9922, end_tok=4), limit=12, label="n3_b"),
            ]),
            ("NEG4_index_key_stale", "key_stale", [
                Req(make_tokens(511, 9931, end_tok=4), limit=12, label="n4_a"),
                Req(make_tokens(511, 9931, end_tok=4) + make_tokens(1700, 9932, end_tok=4), limit=12, label="n4_b"),
            ]),
        ]
        # Wait: NEG1 needs req 1 to actually READ a non-zero pos0 recurrent slot (cached > 0).
        # On unpatched 42ec6a9, exact full-history extension triggers cached=pos > 0!
        # So for NEG1, run req 0 first to get its emitted tokens, then make req 1 extend the EXACT full history!
        p_n1 = make_tokens(511, 9901, end_tok=4)
        cold_n1, _ = get_cold(Req(p_n1, limit=12), "neg1_probe")
        neg_cases[0] = (
            "NEG1_state_tail_corrupt",
            "state_tail",
            [
                Req(p_n1, limit=12, label="n1_a"),
                Req(p_n1 + cold_n1["tokens"] + make_tokens(32, 9902, end_tok=4), limit=12, label="n1_b_exact_cont"),
            ],
        )

        caught = 0
        for nname, bug, nreqs in neg_cases:
            nenv = dict(run_env)
            nenv["INJECT_BUG"] = bug
            rc, _, _, nerr = run_worker(args.binary, args.shards, nreqs, nenv, tdir, f"neg_{nname}")
            if rc != 0 and "CHECK FAIL" in nerr:
                caught += 1
                reason = [ln for ln in nerr.splitlines() if "CHECK FAIL" in ln][-1]
                print(f"  [CAUGHT] {nname}: {reason.strip()}")
            else:
                print(f"  [MISSED!] {nname}: rc={rc}\n{nerr}", file=sys.stderr)
                return 1
        print(f"Negative controls caught: {caught}/{len(neg_cases)}")

    print(
        f"ALL PASS: {len(scenarios)} scenarios, {total_reqs} requests verified against fresh cold reference "
        f"(cache hits={total_hits}, block schedule mismatches={block_mismatches})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
