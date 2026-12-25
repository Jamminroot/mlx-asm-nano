#!/bin/zsh
# P0: Independent MTP acceptance counter verification on NAS1 traces (CPU-only).
# - Runs in a private git-archive copy of ffbfb61 (never touches repo worktree,
#   git index, GPU, running service, or real GGUF weight page cache).
# - Optional: --patch <path/to/nano_yield957.patch> [--strict-stderr]
#             to verify an upcoming yield957 patch on the exact same scenarios.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BASE="${NANO_ACCEPT_BASE:-ffbfb61}"
PATCH_FILE=""
STRICT_STDERR=""
while (( $# > 0 )); do
    case "$1" in
        --patch) PATCH_FILE="$2"; shift 2 ;;
        --strict-stderr) STRICT_STDERR="--strict-stderr"; shift ;;
        *) echo "usage: $0 [--patch file.patch] [--strict-stderr]" >&2; exit 2 ;;
    esac
done

OUT="${NANO_ACCEPT_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/nano-acceptcheck.XXXXXX")}"
CLEAN_OUT=0
if [[ -z "${NANO_ACCEPT_OUT:-}" ]]; then CLEAN_OUT=1; fi
trap '(( CLEAN_OUT )) && rm -rf "$OUT"' EXIT

echo "=== [1/4] Self-test reconstructor + negative mutation controls ==="
python3 bench/nano_acceptcheck.py self-test

echo "=== [2/4] Build real-ASM NAS1 simulator in private archive ($BASE) ==="
mkdir -p "$OUT/tree"
git -c core.autocrlf=false archive "$BASE" src bench Makefile | tar -x -C "$OUT/tree"
cp bench/nano_acceptcheck_sim.m "$OUT/tree/bench/"
EXTRA_CFLAGS=()
EXTRA_ENV=()
if [[ -n "$PATCH_FILE" ]]; then
    echo "Applying patch: $PATCH_FILE"
    cp bench/nano_yield957* "$OUT/tree/bench/" 2>/dev/null || true
    (cd "$OUT/tree" && git apply "$PATCH_FILE")
    if grep -q "yieldBuild" "$OUT/tree/src/metal/nano.m"; then
        EXTRA_CFLAGS+=(-DNANO_ACCEPT_YIELD=1)
        EXTRA_ENV+=(NANO_YIELD=3 NANO_YIELD_AB=1 NANO_YIELD_LOG=1)
    fi
fi

# Hook _nano_control in nano_serve.S so simulator knows exact request boundaries
python3 - "$OUT/tree/src/aarch64/nano_serve.S" <<'PY'
import re, sys
from pathlib import Path
s = Path(sys.argv[1])
s.write_text(re.sub(r'\b(bl|b)\s+_nano_control\b', r'\1 _sim_nano_control', s.read_text()))
PY

MTP_SRCS=($(make -C "$OUT/tree" -s nano-mtp-sources | tr ' ' '\n' | sed "s@^@$OUT/tree/@"))
clang -O2 -Wall -Wextra -Wno-unused-function -DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP \
    "${EXTRA_CFLAGS[@]}" \
    -framework Foundation -framework Metal \
    "$OUT/tree/bench/nano_acceptcheck_sim.m" "${MTP_SRCS[@]}" \
    -o "$OUT/sim"

echo "=== [3/4] Run full NAS1 scenario suite (CDF, copy, warm cache, EOS, tail, refusal, SIGUSR1, real replays) ==="
env "${EXTRA_ENV[@]}" python3 - "$OUT" "$HOME/models/dual-23" <<'PY'
import json, os, struct, subprocess, sys
from pathlib import Path

out = Path(sys.argv[1])
dual = Path(sys.argv[2])

# Build comprehensive NAS1 scenario list:
# Each entry: dict(name, prompt_ids, limit, temp, min_p, top_p, rep, top_k,
#                  mode, fork_pat, cancel_at, eos_off, salt, tape, expect_refusal)
scenarios = []

def add_req(name, prompt_ids, limit, temp=1.0, min_p=0.005, top_p=1.0, rep=1.0, top_k=0,
            mode=0, fork_pat=0, cancel_at=0, eos_off=-1, salt=1, tape=None, expect_refusal=0):
    scenarios.append(dict(
        name=name, prompt_ids=list(prompt_ids), limit=limit, temp=temp, min_p=min_p,
        top_p=top_p, rep=rep, top_k=top_k, mode=mode, fork_pat=fork_pat,
        cancel_at=cancel_at, eos_off=eos_off, salt=salt, tape=tape or [],
        expect_refusal=expect_refusal,
    ))

# 1. Mixed standard fork + CDF branch transfer + suffix-copy (w4 & w8) + high-IDs + limit tail
p_base = [1] + list(range(3000, 3040)) + [70001, 70002, 70003] + list(range(5000, 5014)) + [3100, 3101]
add_req("mixed_cdf_copy_high_tail", p_base, limit=135, fork_pat=0, salt=11)

# 2. Force CDF branch transfer (parent3 == 1, d2 main & d2 CDF side hits) + limit tail
add_req("force_cdf_transfer", [1] + list(range(6000, 6035)), limit=95, fork_pat=1, salt=22)

# 3. Force standard fork (parent3 == 0, d1 side hits)
add_req("force_std_fork", [1] + list(range(6100, 6135)), limit=73, fork_pat=2, salt=33)

# 4. Warm prefix cache continuation (extends req #3 prompt+output -> cached > 0!)
#    Will be constructed dynamically from req #3 emitted tokens during interactive run!
#    For now add standalone placeholder marker handled by the driver below.

# 5. EOS cases: prompt row, tree d0 (with s0==EOS), tree d1 (with c0==EOS), tree d2 CDF side, copy mid-path, plain tail
add_req("eos_prompt_row", [1] + list(range(6200, 6220)), limit=64, eos_off=0, salt=41)
add_req("eos_tree_d0_no_overshoot", [1] + list(range(6300, 6325)), limit=64, fork_pat=3, salt=42)
add_req("eos_tree_d1_no_overshoot", [1] + list(range(6400, 6425)), limit=64, fork_pat=4, salt=43)
add_req("eos_tree_d2_cdf_side", [1] + list(range(6500, 6525)), limit=64, fork_pat=5, salt=44)
# Suffix-copy trigger right at pos=prompt (5000..5005 repeated in prompt, prompt emits 5006 -> copy matches 5007, 5008, EOS!)
p_copy_eos = [1, 5000, 5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009, 8000, 8001, 5000, 5001, 5002, 5003, 5004, 5005]
add_req("eos_inside_suffix_copy", p_copy_eos, limit=64, mode=1, tape=[5006, 5007, 5008, 2], salt=45)
# Plain limit-tail EOS (limit=35, non-repetitive, EOS on final tail token offset 34)
add_req("eos_plain_tail", [1] + list(range(6600, 6625)), limit=35, fork_pat=2, eos_off=34, salt=46)

# 6. Limit edge cases: limit=1, 2, 3, 4, 31 (drafting off), 32 (drafting on), 33 (1-tok tail)
for lim in (1, 2, 3, 4, 31, 32, 33):
    add_req(f"limit_{lim}", [1] + list(range(6700 + lim * 10, 6700 + lim * 10 + 18)), limit=lim, fork_pat=0, salt=50 + lim)

# 7. Refusals (error 1, 2, 3) — also verify refusal does NOT corrupt cache between warm turns!
add_req("warm_anchor_before_refusal", [1] + list(range(7000, 7020)) + list(range(5000, 5010)), limit=40, fork_pat=1, salt=71)
add_req("refusal_code1_bad_payload", [], limit=32, expect_refusal=1)
add_req("refusal_code2_zero_limit", [1, 10, 11], limit=0, expect_refusal=2)
add_req("refusal_code3_bad_temp", [1, 10, 11], limit=32, temp=-0.5, expect_refusal=3)
add_req("refusal_code3_bad_topk", [1, 10, 11], limit=32, top_k=300000, expect_refusal=3)
# Next request will extend warm_anchor_before_refusal -> MUST still get cached > 0!
add_req("__WARM_EXTEND_PREV__", [], limit=45, fork_pat=0, salt=72)
# Next request mutates a middle token -> MUST fall back to cached == 0!
add_req("__WARM_MUTATE_MID__", [], limit=40, fork_pat=0, salt=73)

# 8. SIGUSR1 cancellation: mid-decode AND during multi-chunk prefill (0 tokens emitted!)
add_req("cancel_mid_decode", [1] + list(range(7500, 7535)), limit=120, fork_pat=0, cancel_at=6, salt=81)
add_req("__AFTER_CANCEL_MUST_BE_COLD__", [], limit=40, fork_pat=0, salt=82)
add_req("cancel_during_prefill", [1] + list(range(7600, 7600 + 600)), limit=64, fork_pat=0, cancel_at=1, salt=83)
add_req("__AFTER_PREFILL_CANCEL_COLD__", [], limit=40, fork_pat=0, salt=84)

# 9. Long prompt (>= 8192 -> drafting off by nano_policy, suffix copy still active!)
p_long = [1] + [9000 + (i % 7000) for i in range(8200)]
add_req("long_prompt_8201_no_mtp", p_long, limit=50, fork_pat=0, salt=91)

# 10. Real NAS1 replay trajectories from ~/models/dual-23/ (verbatim model output tokens!)
real_added = 0
for rname in ("dftreenas1vhead40blind12replay.json", "dftreenas1vhead40extendedreplay.json"):
    rp = dual / rname
    if not rp.exists():
        continue
    rows = json.loads(rp.read_text())
    for ri, (toks, reason, meta) in enumerate(rows[:6]):
        pr_len = max(16, min(int(meta["prompt"]), 512))
        p_ids = [1] + [12000 + (ri * 1000) + j for j in range(pr_len - 1)]
        lim = len(toks) if reason == "length" else len(toks) + 16
        add_req(f"real_{rp.stem}_{ri}", p_ids, limit=lim, mode=1, fork_pat=ri % 2,
                salt=200 + ri, tape=toks)
        real_added += 1

# Write SCENARIO_FILE (1 line per scenario; warm dynamic ones keep same spec fields)
sc_path = out / "scenarios.txt"
with sc_path.open("w") as sf:
    for sp in scenarios:
        tape_str = " ".join(str(x) for x in sp["tape"])
        sf.write(f"{sp['mode']} {sp['fork_pat']} {sp['cancel_at']} {sp['eos_off']} {sp['salt']} {len(sp['tape'])}"
                 + (f" {tape_str}" if tape_str else "") + "\n")

ev_path = out / "events.jsonl"
env = dict(os.environ,
           SCENARIO_FILE=str(sc_path),
           EVENTS_LOG=str(ev_path),
           NANO_FORK_SELECT="3",
           NANO_FORK_HIGH="128",
           NANO_TAIL="1",
           NANO_AHEAD="1",
           NANO_HISTORY_EXACT="1")

proc = subprocess.Popen(
    [str(out / "sim")],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    env=env,
)
assert proc.stdout.read(8) == struct.pack("<II", 0xFFFFFFF0, 1), proc.stderr.read().decode()

def read8():
    b = proc.stdout.read(8)
    if len(b) != 8:
        err = proc.stderr.read().decode(errors="replace")
        raise RuntimeError(f"short NAS1 read ({len(b)} B), rc={proc.poll()}:\n{err}")
    return struct.unpack("<II", b)

def send_nas1(prompt_ids, limit, temp, min_p, top_p, rep, top_k, expect_refusal=0):
    if expect_refusal == 1:
        # Malformed truncated payload (2 bytes, invalid u32 record) -> nano_parts returns 0 -> refusal 1
        payload = b"\xff\xff"
    else:
        # Note: nano_parts automatically prepends BOS=1, so strip leading 1 from payload!
        body_ids = prompt_ids[1:] if (prompt_ids and prompt_ids[0] == 1) else prompt_ids
        payload = b"".join(struct.pack("<I", 0x80000000 | tid) for tid in body_ids)
    hdr = struct.pack("<4sIIQffffII", b"NAS1", len(payload), limit, 777,
                      temp, min_p, top_p, rep, top_k, 64)
    proc.stdin.write(hdr + payload)
    proc.stdin.flush()
    marker, cached = read8()
    if expect_refusal:
        assert (marker, cached) == (0xFFFFFFF1, expect_refusal), (hex(marker), cached, expect_refusal)
        return dict(refusal=cached, emitted_ids=[], cached=0, reason=0)
    assert 0x80000000 < marker <= 0x8000FFFF, (hex(marker), cached)
    emitted = []
    while True:
        tok, n = read8()
        if tok == 0xFFFFFFF2:
            reason = n
            break
        assert tok < 262144 and n <= 1024
        _ = proc.stdout.read(n)
        emitted.append(tok)
    return dict(refusal=0, prompt_reported=marker & 0xFFFF, cached=cached,
                emitted_ids=emitted, reason=reason)

records = []
last_good_prompt = None
last_good_emitted = None

for idx, sp in enumerate(scenarios):
    name = sp["name"]
    if name == "__WARM_EXTEND_PREV__":
        # Extend previous non-refused request with its emitted tokens + 4 new tokens (including repeated suffix!)
        sp["prompt_ids"] = last_good_prompt + last_good_emitted + [5000, 5001, 5002, 5003]
        name = "warm_cache_after_refusals"
    elif name == "__WARM_MUTATE_MID__":
        mut = list(last_good_prompt + last_good_emitted)
        mut[len(mut) // 2] ^= 1
        sp["prompt_ids"] = mut + [3333]
        name = "cold_after_mid_mutation"
    elif name == "__AFTER_CANCEL_MUST_BE_COLD__":
        # Try to reuse exact cancelled prefix -> MUST be cached == 0!
        sp["prompt_ids"] = last_good_prompt + last_good_emitted + [4444]
        name = "cold_after_sigusr1_cancel"
    elif name == "__AFTER_PREFILL_CANCEL_COLD__":
        sp["prompt_ids"] = [1] + list(range(7600, 7600 + 605))
        name = "cold_after_prefill_cancel"

    res = send_nas1(sp["prompt_ids"], sp["limit"], sp["temp"], sp["min_p"],
                    sp["top_p"], sp["rep"], sp["top_k"], sp["expect_refusal"])
    if not res["refusal"]:
        assert res["prompt_reported"] == len(sp["prompt_ids"]), (name, res["prompt_reported"], len(sp["prompt_ids"]))
        last_good_prompt = list(sp["prompt_ids"])
        last_good_emitted = list(res["emitted_ids"])
    records.append(dict(
        idx=idx,
        name=name,
        eos_id=2,
        limit=sp["limit"],
        temp=sp["temp"],
        min_p=sp["min_p"],
        top_p=sp["top_p"],
        repeat_penalty=sp["rep"],
        top_k=sp["top_k"],
        prompt_ids=sp["prompt_ids"],
        emitted_ids=res["emitted_ids"],
        cached=res["cached"],
        refusal=res["refusal"],
        reason=res["reason"],
        cancelled=(sp["cancel_at"] > 0),
        events=[],
        stderr_counters=[],
    ))

proc.stdin.close()
stderr_text = proc.stderr.read().decode(errors="replace")
rc = proc.wait()
assert rc == 0, f"sim exited {rc}:\n{stderr_text}"

# Attach captured GPU events per request
for line in ev_path.read_text().splitlines():
    if not line.strip():
        continue
    ev = json.loads(line)
    records[ev["req"]]["events"].append(ev)

# Attach any per-request stderr counter lines emitted by a patched worker (e.g. nano_yield957)
ctr_lines = [ln.strip() for ln in stderr_text.splitlines()
             if any(ln.strip().startswith(p) for p in ("yield mode ", "mtp_accept ", "yield957 ", "DFlash2 rounds ", "tree rounds "))]
if ctr_lines:
    non_ref = [r for r in records if not r["refusal"]]
    if len(ctr_lines) == len(non_ref):
        for r, ln in zip(non_ref, ctr_lines):
            r["stderr_counters"].append(ln)

trace_path = out / "trace.jsonl"
with trace_path.open("w") as tf:
    for r in records:
        tf.write(json.dumps(r) + "\n")
print(f"Captured {len(records)} NAS1 requests ({real_added} from real dual-23 replays) -> {trace_path.name}")
PY

python3 bench/nano_acceptcheck.py verify-trace "$OUT/trace.jsonl" $STRICT_STDERR

echo "=== [4/4] Audit real NAS1 replay logs in ~/models/dual-23/ ==="
REAL_LOGS=(
    "$HOME/models/dual-23/dftreenas1vhead40blind12replay.json"
    "$HOME/models/dual-23/dftreenas1vhead40extendedreplay.json"
    "$HOME/models/dual-23/dftreenas1vhead40gqaboundsreplay.json"
    "$HOME/models/dual-23/dftreenas1vhead40retrievereplay.json"
    "$HOME/models/dual-23/dftreenas1mtp37blind12replay.json"
    "$HOME/models/dual-23/vp40all.json"
)
EXISTING_LOGS=()
for p in "${REAL_LOGS[@]}"; do [[ -f "$p" ]] && EXISTING_LOGS+=("$p"); done
if (( ${#EXISTING_LOGS[@]} > 0 )); then
    python3 bench/nano_acceptcheck.py audit-nas1 "${EXISTING_LOGS[@]}"
fi
echo "ALL P0 ACCEPTCHECK PASSED"
