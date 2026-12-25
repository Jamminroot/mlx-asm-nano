#!/usr/bin/env python3
"""CPU-only differential test for the binary Rust->worker wire protocol (NAS1).

Compares `NANO_TOKENIZE=1` (JSON `parts` lines) against `NANO_TOKENIZE=1 NANO_WIRE=1`
(binary NAS1 frames) on the same `build/mlx-asm-nano` binary and shards across:
  1. Full `bench/nano_tokens.py` corpus
  2. Embedded NUL, empty parts, explicit ID / header / capacity boundaries
  3. Fragmented pipe writes (1-byte, 3-byte, 7-byte, random prime chunks via os.write)
  4. Malformed / truncated / invalid-UTF-8 / out-of-range / overflow error payloads

Use `--self-test` to validate the harness itself purely on CPU against an internal
mock worker without touching `build/mlx-asm-nano` or Metal/GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import select
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

HEADER_FMT = "<4sIIQffffII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 44, f"unexpected header size {HEADER_SIZE}"

MAGIC = b"NAS1"
ID_FLAG = 0x80000000
VOCAB_SIZE = 262144
CTX = 65536
NUMERIC_LINE_RE = re.compile(rb"^[0-9]+( [0-9]+)*$")

Part = Union[int, str]


def encode_payload(parts: Sequence[Part]) -> bytes:
    chunks: List[bytes] = []
    for p in parts:
        if isinstance(p, bool):
            raise TypeError("bool is not a valid part")
        if isinstance(p, int):
            if not (0 <= p < ID_FLAG):
                raise ValueError(f"explicit id out of u31 range: {p}")
            chunks.append(struct.pack("<I", ID_FLAG | p))
        elif isinstance(p, str):
            raw = p.encode("utf-8")
            if len(raw) >= ID_FLAG:
                raise ValueError("string part exceeds u31 length")
            chunks.append(struct.pack("<I", len(raw)))
            chunks.append(raw)
        else:
            raise TypeError(f"unsupported part type: {type(p)}")
    return b"".join(chunks)


def pack_frame(
    parts: Sequence[Part],
    *,
    magic: bytes = MAGIC,
    limit: int = 128,
    seed: int = 42,
    temperature: float = 1.0,
    min_p: float = 0.005,
    top_p: float = 1.0,
    repeat_penalty: float = 1.0,
    top_k: int = 0,
    repeat_last_n: int = 64,
) -> bytes:
    payload = encode_payload(parts)
    hdr = struct.pack(
        HEADER_FMT,
        magic,
        len(payload),
        limit,
        seed,
        temperature,
        min_p,
        top_p,
        repeat_penalty,
        top_k,
        repeat_last_n,
    )
    return hdr + payload


def pack_raw_frame(
    payload: bytes,
    *,
    magic: bytes = MAGIC,
    payload_len: Optional[int] = None,
    limit: int = 128,
    seed: int = 42,
    temperature: float = 1.0,
    min_p: float = 0.005,
    top_p: float = 1.0,
    repeat_penalty: float = 1.0,
    top_k: int = 0,
    repeat_last_n: int = 64,
) -> bytes:
    plen = len(payload) if payload_len is None else payload_len
    hdr = struct.pack(
        HEADER_FMT,
        magic,
        plen,
        limit,
        seed,
        temperature,
        min_p,
        top_p,
        repeat_penalty,
        top_k,
        repeat_last_n,
    )
    return hdr + payload


def load_nano_tokens_corpus(root: Path) -> List[List[Part]]:
    mod_path = root / "bench/nano_tokens.py"
    spec = importlib.util.spec_from_file_location("nano_tokens", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prev = os.getcwd()
    os.chdir(root)
    try:
        return list(mod.corpus())
    finally:
        os.chdir(prev)


def edge_cases() -> List[Tuple[str, List[Part], Dict[str, object]]]:
    """(label, parts, header_overrides) for NULs, boundaries, and header fields."""
    cases: List[Tuple[str, List[Part], Dict[str, object]]] = [
        ("empty_parts", [], {}),
        ("single_empty_str", [""], {}),
        ("many_empty_strs", ["", "", "", ""], {}),
        ("empty_around_ids", ["", 3, "", "hi", "", 4, ""], {}),
        ("nul_only", ["\0"], {}),
        ("nul_middle", ["a\0b"], {}),
        ("nul_triple", ["\0\0\0"], {}),
        ("nul_leading", ["\0hello"], {}),
        ("nul_trailing", ["hello\0"], {}),
        ("nul_utf8_cyrillic", ["привет\0мир\0!"], {}),
        ("nul_utf8_emoji", ["🚀\0🔥\0🌋\u200d🌫️"], {}),
        ("nul_mixed_controls", ["\0", 4, "\0\0", 35, "end\0", 2], {}),
        ("id_zero", [0], {}),
        ("id_bos_eos", [1, 2], {}),
        ("id_all_controls", [3, 4, 5, 6, 7, 8, 9, 17, 18, 32, 34, 35, 36, 37], {}),
        ("id_vocab_max", [VOCAB_SIZE - 1], {}),
        ("id_extremes", [0, VOCAB_SIZE - 1, 0, 1, VOCAB_SIZE - 1], {}),
        ("hdr_min_values", ["min hdr"], {
            "limit": 1, "seed": 0, "temperature": 0.0, "min_p": 0.0,
            "top_p": 0.0, "repeat_penalty": 0.0, "top_k": 0, "repeat_last_n": 0,
        }),
        ("hdr_max_values", ["max hdr"], {
            "limit": 65536, "seed": (1 << 63) - 1, "temperature": 10.0, "min_p": 1.0,
            "top_p": 1.0, "repeat_penalty": 100.0, "top_k": VOCAB_SIZE, "repeat_last_n": 65536,
        }),
        ("hdr_high_u64_seed", ["u64 seed"], {"seed": (1 << 64) - 1}),
        ("long_string_16k", ["Привет, мир! 0123456789\n" * 512], {}),
        ("capacity_max_valid_ids", [10] * (CTX - 2), {}),
    ]
    # Add 64 small back-to-back pipelined frames with varying record mixes
    for i in range(64):
        cases.append((
            f"pipeline_{i}",
            [3, f"msg-{i}\0x", 4, "", f"блок-{i}"],
            {"limit": 1 + i, "seed": i * 1000003},
        ))
    return cases


def error_payload_cases() -> List[Tuple[str, bytes, int]]:
    """(label, raw_wire_bytes, expected_valid_prefix_lines)."""
    valid_one = pack_frame(["ok"])
    cases: List[Tuple[str, bytes, int]] = [
        # Bad magic
        ("bad_magic_NAS0", pack_frame(["hi"], magic=b"NAS0"), 0),
        ("bad_magic_zeros", pack_frame(["hi"], magic=b"\x00\x00\x00\x00"), 0),
        ("bad_magic_json", b'["hi"]\n' + b" " * 40, 0),
        # Truncated 44-byte header
        ("trunc_header_1B", valid_one[:1], 0),
        ("trunc_header_4B", valid_one[:4], 0),
        ("trunc_header_20B", valid_one[:20], 0),
        ("trunc_header_43B", valid_one[:43], 0),
        # Truncated payload vs header payload_len
        ("trunc_payload_half", pack_raw_frame(b"\x00" * 10, payload_len=20), 0),
        ("oversized_payload_eof", pack_raw_frame(b"", payload_len=0x10000000), 0),
        # Truncated u32 record tag inside payload (payload_len not covering 4-byte tag)
        ("trunc_rec_tag_1B", pack_raw_frame(b"\x01"), 0),
        ("trunc_rec_tag_2B", pack_raw_frame(b"\x01\x00"), 0),
        ("trunc_rec_tag_3B", pack_raw_frame(b"\x01\x00\x00"), 0),
        # String record length exceeding remaining payload bytes
        ("str_len_gt_payload", pack_raw_frame(struct.pack("<I", 100) + b"abcd"), 0),
        ("str_len_u31_max_overflow", pack_raw_frame(struct.pack("<I", 0x7FFFFFFF) + b"abcd"), 0),
        ("str_len_second_rec_trunc", pack_raw_frame(struct.pack("<I", 2) + b"ok" + struct.pack("<I", 5) + b"xy"), 0),
        # Out-of-range explicit token IDs (>= 262144)
        ("explicit_id_eq_vocab", pack_raw_frame(struct.pack("<I", ID_FLAG | VOCAB_SIZE)), 0),
        ("explicit_id_gt_vocab", pack_raw_frame(struct.pack("<I", ID_FLAG | (VOCAB_SIZE + 1))), 0),
        ("explicit_id_u31_max", pack_raw_frame(struct.pack("<I", 0xFFFFFFFF)), 0),
        # Invalid UTF-8 sequences in string payload
        ("bad_utf8_lone_cont", pack_raw_frame(struct.pack("<I", 1) + b"\x80"), 0),
        ("bad_utf8_trunc2", pack_raw_frame(struct.pack("<I", 1) + b"\xc2"), 0),
        ("bad_utf8_overlong", pack_raw_frame(struct.pack("<I", 2) + b"\xc0\xaf"), 0),
        ("bad_utf8_surrogate", pack_raw_frame(struct.pack("<I", 3) + b"\xed\xa0\x80"), 0),
        ("bad_utf8_above_max", pack_raw_frame(struct.pack("<I", 4) + b"\xf4\x90\x80\x80"), 0),
        ("bad_utf8_trunc4", pack_raw_frame(struct.pack("<I", 3) + b"\xf0\x9f\x9a"), 0),
        ("bad_utf8_after_valid", pack_raw_frame(struct.pack("<I", 4) + b"abc\xff"), 0),
        # Capacity overflow (> CTX=65536 including BOS)
        ("capacity_overflow_ids", pack_frame([10] * CTX), 0),
        ("capacity_overflow_text_after_ids", pack_frame([10] * (CTX - 2) + ["hello world"]), 0),
        # Valid frame followed by malformed second frame
        ("valid_then_bad_magic", valid_one + pack_frame(["bad"], magic=b"BAD!"), 1),
        ("valid_then_trunc_hdr", valid_one + valid_one[:17], 1),
    ]
    return cases


def run_worker(
    cmd: Sequence[str],
    cwd: Path,
    payload: bytes,
    *,
    wire: bool,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess:
    env = dict(os.environ, NANO_TOKENIZE="1")
    if wire:
        env["NANO_WIRE"] = "1"
    else:
        env.pop("NANO_WIRE", None)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        input=payload,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )


def run_worker_fragmented(
    cmd: Sequence[str],
    cwd: Path,
    payload: bytes,
    chunk_sizes: Sequence[int],
    *,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess:
    """Write `payload` to worker stdin in fragmented os.write() chunks while draining stdout/stderr."""
    env = dict(os.environ, NANO_TOKENIZE="1", NANO_WIRE="1")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        bufsize=0,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    in_fd = proc.stdin.fileno()
    out_fd = proc.stdout.fileno()
    err_fd = proc.stderr.fileno()
    os.set_blocking(in_fd, False)
    os.set_blocking(out_fd, False)
    os.set_blocking(err_fd, False)

    out_chunks: List[bytes] = []
    err_chunks: List[bytes] = []
    pos = 0
    step = 0
    in_open = True
    out_open = True
    err_open = True
    deadline = time.monotonic() + timeout

    try:
        while in_open or out_open or err_open:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                raise subprocess.TimeoutExpired(cmd, timeout)
            rlist = ([out_fd] if out_open else []) + ([err_fd] if err_open else [])
            wlist = [in_fd] if in_open else []
            rdy_r, rdy_w, _ = select.select(rlist, wlist, [], min(rem, 0.25))
            if in_open and in_fd in rdy_w:
                if pos >= len(payload):
                    proc.stdin.close()
                    in_open = False
                else:
                    sz = chunk_sizes[step % len(chunk_sizes)]
                    step += 1
                    try:
                        n = os.write(in_fd, payload[pos : pos + sz])
                        pos += n
                    except BrokenPipeError:
                        proc.stdin.close()
                        in_open = False
                    if pos >= len(payload) and in_open:
                        proc.stdin.close()
                        in_open = False
            for fd in rdy_r:
                data = os.read(fd, 65536)
                if fd == out_fd:
                    if data:
                        out_chunks.append(data)
                    else:
                        out_open = False
                elif fd == err_fd:
                    if data:
                        err_chunks.append(data)
                    else:
                        err_open = False
        rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return subprocess.CompletedProcess(cmd, rc, b"".join(out_chunks), b"".join(err_chunks))


def compare_lines(
    label: str,
    rows: Sequence[Sequence[Part]],
    json_lines: Sequence[bytes],
    wire_lines: Sequence[bytes],
) -> None:
    if len(json_lines) != len(rows) or len(wire_lines) != len(rows):
        raise AssertionError(
            f"{label}: line count mismatch: rows={len(rows)} json={len(json_lines)} wire={len(wire_lines)}"
        )
    mismatches = 0
    for i, (a, b) in enumerate(zip(json_lines, wire_lines)):
        if a != b:
            if mismatches < 5:
                sa, sb = a.split(), b.split()
                j = next((k for k, (u, v) in enumerate(zip(sa, sb)) if u != v), min(len(sa), len(sb)))
                print(
                    f"  MISMATCH {label}[{i}] row={repr(rows[i])[:120]} "
                    f"at token {j}: json={sa[j:j+6]} wire={sb[j:j+6]}",
                    file=sys.stderr,
                )
            mismatches += 1
    if mismatches:
        raise AssertionError(f"{label}: {mismatches} mismatched rows")


def default_shards() -> List[Path]:
    d = Path.home() / "models/nemochonk-nano/unsloth-230bd63"
    shards = sorted(d.glob("*.gguf"))
    if len(shards) != 2:
        raise SystemExit(f"Expected 2 shards in {d}, pass SHARD1 SHARD2 explicitly")
    return shards


# Built-in CPU-only mock worker for `--self-test` (validates harness logic without GPU).
def _mock_encode(parts: Sequence[Part]) -> List[int]:
    ids = [1]
    for p in parts:
        if len(ids) >= CTX:
            return []
        if isinstance(p, int):
            if p < 0 or p >= VOCAB_SIZE:
                return []
            ids.append(p)
        elif isinstance(p, str):
            if not p:
                continue
            raw = p.encode("utf-8")
            # Pack 4-byte chunks so large real source files (~100 KiB) fit in CTX=65536
            # while remaining sensitive to every single byte (including embedded NUL).
            n_toks = (len(raw) + 3) // 4
            if len(ids) + n_toks > CTX - 1:
                return []
            for off in range(0, len(raw), 4):
                chunk = raw[off : off + 4]
                h = 2166136261
                for b in chunk:
                    h = ((h ^ b) * 16777619) & 0xFFFFFFFF
                ids.append(1000 + ((h ^ len(chunk)) % (VOCAB_SIZE - 1000)))
        else:
            return []
    return ids


def _read_exact(fd: int, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return None if not buf else bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def run_mock_worker() -> int:
    fd = sys.stdin.fileno()
    if not os.environ.get("NANO_WIRE"):
        for line in sys.stdin.buffer:
            parts = json.loads(line)
            ids = _mock_encode(parts)
            sys.stdout.buffer.write((" ".join(map(str, ids)) + "\n").encode())
            sys.stdout.buffer.flush()
        return 0

    while True:
        hdr = _read_exact(fd, HEADER_SIZE)
        if hdr is None:
            return 0
        if len(hdr) < HEADER_SIZE:
            sys.stderr.write("truncated header\n")
            return 1
        magic, plen, *_ = struct.unpack(HEADER_FMT, hdr)
        if magic != MAGIC:
            sys.stderr.write("bad magic\n")
            return 1
        if plen > 64 * 1024 * 1024:
            sys.stderr.write("payload too large\n")
            return 1
        payload = _read_exact(fd, plen) if plen else b""
        if payload is None or len(payload) < plen:
            sys.stderr.write("truncated payload\n")
            return 1
        pos = 0
        parts: List[Part] = []
        while pos < plen:
            if plen - pos < 4:
                sys.stderr.write("truncated record tag\n")
                return 1
            (tag,) = struct.unpack_from("<I", payload, pos)
            pos += 4
            if tag & ID_FLAG:
                tid = tag & ~ID_FLAG
                if tid >= VOCAB_SIZE:
                    sys.stderr.write("token id out of range\n")
                    return 1
                parts.append(tid)
            else:
                if tag > plen - pos:
                    sys.stderr.write("string length exceeds payload\n")
                    return 1
                raw = payload[pos : pos + tag]
                pos += tag
                try:
                    parts.append(raw.decode("utf-8"))
                except UnicodeDecodeError:
                    sys.stderr.write("invalid utf-8\n")
                    return 1
        ids = _mock_encode(parts)
        if not ids:
            sys.stderr.write("encode failed\n")
            return 1
        sys.stdout.buffer.write((" ".join(map(str, ids)) + "\n").encode())
        sys.stdout.buffer.flush()


def run_suite(
    cmd: Sequence[str],
    root: Path,
    *,
    skip_corpus: bool,
    corpus_limit: Optional[int],
) -> None:
    # 1. Corpus differential (bench/nano_tokens.py)
    if not skip_corpus:
        rows = load_nano_tokens_corpus(root)
        if corpus_limit is not None:
            rows = rows[:corpus_limit]
        json_in = b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows)
        wire_in = b"".join(pack_frame(r) for r in rows)

        t0 = time.monotonic()
        r_json = run_worker(cmd, root, json_in, wire=False)
        t_json = time.monotonic() - t0
        if r_json.returncode != 0:
            raise SystemExit(f"JSON corpus failed (rc={r_json.returncode}): {r_json.stderr.decode(errors='replace')}")

        t1 = time.monotonic()
        r_wire = run_worker(cmd, root, wire_in, wire=True)
        t_wire = time.monotonic() - t1
        if r_wire.returncode != 0:
            raise SystemExit(f"WIRE corpus failed (rc={r_wire.returncode}): {r_wire.stderr.decode(errors='replace')}")

        j_lines = r_json.stdout.splitlines()
        w_lines = r_wire.stdout.splitlines()
        compare_lines("corpus", rows, j_lines, w_lines)
        n_ids = sum(len(x.split()) for x in w_lines)
        print(
            f"[PASS] corpus: {len(rows)} requests, {n_ids} IDs, 0 mismatches "
            f"(json={t_json:.3f}s wire={t_wire:.3f}s)"
        )

    # 2. Embedded NUL, empty parts, control IDs, header & capacity boundaries
    ec = edge_cases()
    ec_rows = [parts for _, parts, _ in ec]
    ec_json_in = b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in ec_rows)
    ec_wire_in = b"".join(pack_frame(parts, **kw) for _, parts, kw in ec)

    rj = run_worker(cmd, root, ec_json_in, wire=False)
    rw = run_worker(cmd, root, ec_wire_in, wire=True)
    if rj.returncode != 0:
        raise SystemExit(f"JSON edge cases failed (rc={rj.returncode}): {rj.stderr.decode(errors='replace')}")
    if rw.returncode != 0:
        raise SystemExit(f"WIRE edge cases failed (rc={rw.returncode}): {rw.stderr.decode(errors='replace')}")
    ej_lines = rj.stdout.splitlines()
    ew_lines = rw.stdout.splitlines()
    compare_lines("edge_cases", ec_rows, ej_lines, ew_lines)
    # Extra check: capacity_max_valid_ids must produce exactly CTX - 1 IDs (BOS + CTX-2).
    max_idx = next(i for i, (name, _, _) in enumerate(ec) if name == "capacity_max_valid_ids")
    assert len(ew_lines[max_idx].split()) == CTX - 1, (
        f"expected {CTX - 1} IDs for capacity_max_valid_ids, got {len(ew_lines[max_idx].split())}"
    )
    print(f"[PASS] edge_cases (NUL/empty/IDs/headers/max_valid/pipelining): {len(ec)} requests, 0 mismatches")

    # 3. Fragmented pipe writes (дробление записей)
    frag_indices = [i for i, (name, _, _) in enumerate(ec) if name != "capacity_max_valid_ids" and not name.startswith("pipeline_")]
    frag_indices.extend(i for i, (name, _, _) in enumerate(ec) if name in ("pipeline_0", "pipeline_1", "pipeline_2", "pipeline_3"))
    frag_rows = [ec_rows[i] for i in frag_indices]
    frag_ref = [ej_lines[i] for i in frag_indices]
    frag_wire_in = b"".join(pack_frame(ec[i][1], **ec[i][2]) for i in frag_indices)

    rng = random.Random(2026)
    rand_chunks = [rng.randint(1, 29) for _ in range(256)]
    for mode, chunks in [
        ("1B", [1]),
        ("3B", [3]),
        ("7B", [7]),
        ("13B_1B_alt", [13, 1, 2, 17, 1]),
        ("random_1_29B", rand_chunks),
    ]:
        # For 1B mode, keep stream concise (omit 16 KiB string to avoid 16k syscalls)
        if mode == "1B":
            sub_idx = [i for i in frag_indices if ec[i][0] != "long_string_16k"]
            sub_rows = [ec_rows[i] for i in sub_idx]
            sub_ref = [ej_lines[i] for i in sub_idx]
            sub_wire = b"".join(pack_frame(ec[i][1], **ec[i][2]) for i in sub_idx)
            rf = run_worker_fragmented(cmd, root, sub_wire, chunks)
            if rf.returncode != 0:
                raise SystemExit(f"WIRE fragmented {mode} failed (rc={rf.returncode}): {rf.stderr.decode(errors='replace')}")
            compare_lines(f"fragmented_{mode}", sub_rows, sub_ref, rf.stdout.splitlines())
        else:
            rf = run_worker_fragmented(cmd, root, frag_wire_in, chunks)
            if rf.returncode != 0:
                raise SystemExit(f"WIRE fragmented {mode} failed (rc={rf.returncode}): {rf.stderr.decode(errors='replace')}")
            compare_lines(f"fragmented_{mode}", frag_rows, frag_ref, rf.stdout.splitlines())
    print("[PASS] fragmented pipe writes (1B, 3B, 7B, 13B/1B-alt, random 1..29B): 0 mismatches")

    # 4. Malformed / error payloads (must reject cleanly, never crash with signal)
    errs = error_payload_cases()
    reject_modes: Dict[str, int] = {}
    for label, raw, valid_prefix in errs:
        res = run_worker(cmd, root, raw, wire=True, timeout=30.0)
        if res.returncode < 0:
            raise AssertionError(f"CRASH on error case {label}: signal {-res.returncode}")
        out_lines = res.stdout.splitlines()
        if res.returncode > 0:
            mode = f"exit={res.returncode}"
        else:
            # If process exited 0, the malformed frame MUST NOT yield a valid numeric token line.
            extra = out_lines[valid_prefix:]
            bad_accepted = any(NUMERIC_LINE_RE.match(line) for line in extra)
            if bad_accepted:
                raise AssertionError(
                    f"ACCEPTED malformed payload {label}: rc=0 stdout={out_lines!r}"
                )
            mode = "empty_or_err_line"
        if valid_prefix > 0 and len(out_lines) >= valid_prefix:
            # First valid frame ("ok") must still be numeric if emitted before error
            assert NUMERIC_LINE_RE.match(out_lines[0]), (
                f"{label}: expected valid prefix line before error, got {out_lines[0]!r}"
            )
        reject_modes[mode] = reject_modes.get(mode, 0) + 1
    print(f"[PASS] error payloads: {len(errs)}/{len(errs)} cleanly rejected, 0 crashes ({reject_modes})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", nargs="*", type=Path, help="Optional two GGUF shard paths")
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root (default: parent of bench/)",
    )
    ap.add_argument(
        "--bin",
        dest="binary",
        type=Path,
        default=None,
        help="Path to mlx-asm-nano binary (default: <root>/build/mlx-asm-nano)",
    )
    ap.add_argument("--skip-corpus", action="store_true", help="Skip full nano_tokens.py corpus")
    ap.add_argument("--corpus-limit", type=int, default=None, help="Limit number of corpus rows")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test against internal mock worker")
    ap.add_argument("--mock-worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.mock_worker:
        return run_mock_worker()

    root = args.root.resolve()
    if args.self_test:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--mock-worker"]
        run_suite(cmd, root, skip_corpus=args.skip_corpus, corpus_limit=args.corpus_limit)
        # Negative control: verify compare_lines catches a 1-token difference
        try:
            compare_lines("neg_ctrl", [["a"]], [b"1 100 200"], [b"1 100 201"])
            raise SystemExit("negative control failed to catch mismatch")
        except AssertionError:
            pass
        print("SELF-TEST OK (CPU-only mock worker, negative control ok)")
        return 0

    binary = (args.binary or (root / "build/mlx-asm-nano")).resolve()
    if not binary.is_file():
        raise SystemExit(f"Binary not found: {binary}")
    shards = [p.resolve() for p in (args.shards if args.shards else default_shards())]
    if len(shards) != 2:
        raise SystemExit("Expected exactly 2 GGUF shard paths (or omit for default unsloth-230bd63)")
    cmd = [str(binary), str(shards[0]), str(shards[1])]
    run_suite(cmd, root, skip_corpus=args.skip_corpus, corpus_limit=args.corpus_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
