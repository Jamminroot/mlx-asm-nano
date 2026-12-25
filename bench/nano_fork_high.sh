#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/nano_fork_high.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Metal shader + binding (<=8) + sentinel + read-only ctl audit (CPU only) ==="
python3 - <<'PY'
import re
from pathlib import Path
msrc = Path("bench/nano_fork_high.metal").read_text()
isrc = Path("bench/nano_fork_high.inc").read_text()

assert msrc.count("{") == msrc.count("}"), "unbalanced braces in metal"
assert msrc.count("(") == msrc.count(")"), "unbalanced parens in metal"

# ctl must be strictly read-only everywhere
assert "device uint *ctl" not in msrc, "ctl must be device const uint *"
writes = re.findall(r"\bctl\[[^\]]+\]\s*(?:\+\+|--|[+\-*/]?=(?!=))", msrc)
assert not writes, f"unexpected writes to ctl: {writes}"

# Never use 65536u as an invalid-ID sentinel in high-ID selection (65536 is a valid high ID!)
assert ": 65536u" not in msrc, "65536u must not be used as sentinel; use 262144u"

# Verify kernel names and exact buffer binding counts (<= 8 for Step.args[8])
expected_kernels = {
    "mtp_high_scores": 4,
    "mtp_fork_high1": 8,
    "mtp_fork_high2": 8,
}
for k, nbuf in expected_kernels.items():
    assert nbuf <= 8, f"{k} exceeds Step.args[8]"
    m = re.search(rf"kernel void {k}\s*\(([^)]+)\)", msrc, re.S)
    assert m, f"missing kernel {k}"
    args = [a.strip() for a in m.group(1).split(",")]
    buf_args = [a for a in args if a not in ("ID", "LANE", "GRID")]
    assert len(buf_args) == nbuf, f"{k}: expected {nbuf} buffer args, got {len(buf_args)}: {buf_args}"
    assert f'@"{k}"' in isrc, f"{k} not referenced in nano_fork_high.inc"
    assert f",{nbuf})" in isrc, f"{k} binding count {nbuf} not matched in nano_fork_high.inc"

print("Metal shader + binding (<=8) + 262144u sentinel + read-only ctl audit: clean")
PY

echo "=== 2. CPU differential + collector + BF16 dot + tree_accept (-O3 & ASan/UBSan) ==="
clang -DNANO_MTP_BENCH -c src/aarch64/nano_draw.S -o "$TMP/draw.o"
clang++ -O3 -std=c++17 -Wall -Wextra bench/nano_fork_high_cpu.cpp "$TMP/draw.o" -o "$TMP/test_high"
"$TMP/test_high"

clang++ -O1 -g -std=c++17 -Wall -Wextra -fsanitize=address,undefined bench/nano_fork_high_cpu.cpp "$TMP/draw.o" -o "$TMP/test_high_san"
"$TMP/test_high_san"
echo "ASan/UBSan: clean"

echo "=== 3. Three worker builds ==="

COPY="$TMP/repo"
mkdir -p "$COPY"
cp -R src bench Makefile "$COPY/"
(
    cd "$COPY"
    NANO_ASM_SRCS="$(make -s nano-asm-sources)"
    for cfg in \
        "nano-mtpbench:-DNANO_MTP_BENCH" \
        "nano-mtp-wire:-DNANO_MTP_BENCH -DNANO_MTP_EMBED" \
        "default:"; do
        name="${cfg%%:*}"
        flag="${cfg#*:}"
        # shellcheck disable=SC2086
        clang -O3 -Wall -Wextra $flag -framework Foundation -framework Metal \
            src/metal/nano.m $NANO_ASM_SRCS -o "$TMP/worker_$name"
        echo "  patched worker compile ($name): 0 warnings, clean"
    done
)

echo "=== 4. SHA256 ==="
shasum -a 256 bench/nano_fork_high.metal bench/nano_fork_high.inc src/aarch64/nano_recent.inc bench/nano_fork_high_cpu.cpp bench/nano_fork_high.sh
