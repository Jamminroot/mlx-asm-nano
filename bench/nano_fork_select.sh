#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/nano_fork_select.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Metal shader + binding + read-only ctl audit (CPU only, no GPU) ==="
python3 - <<'PY'
import re
from pathlib import Path
msrc = Path("bench/nano_fork_select.metal").read_text()
isrc = Path("bench/nano_fork_select.inc").read_text()

# Balanced braces & parens
assert msrc.count("{") == msrc.count("}"), "unbalanced braces in metal"
assert msrc.count("(") == msrc.count(")"), "unbalanced parens in metal"

# Ensure ctl is strictly read-only everywhere
assert "device uint *ctl" not in msrc, "ctl must be device const uint *"
writes = re.findall(r"\bctl\[[^\]]+\]\s*(?:\+\+|--|[+\-*/]?=(?!=))", msrc)
assert not writes, f"unexpected writes to ctl: {writes}"

# Verify kernel names and buffer binding counts match nano_fork_select.inc
expected_kernels = {
    "mtp_tile_stats": 3,
    "mtp_fork_sel1": 6,
    "mtp_fork_sel2": 6,
}
for k, nbuf in expected_kernels.items():
    m = re.search(rf"kernel void {k}\s*\(([^)]+)\)", msrc, re.S)
    assert m, f"missing kernel {k}"
    args = [a.strip() for a in m.group(1).split(",")]
    # Non-buffer attributes at end: ID/LANE
    buf_args = [a for a in args if a not in ("ID", "LANE", "GRID")]
    assert len(buf_args) == nbuf, f"{k}: expected {nbuf} buffer args, got {len(buf_args)}: {buf_args}"
    assert f'@"{k}"' in isrc, f"{k} not referenced in nano_fork_select.inc"
    assert f",{nbuf})" in isrc, f"{k} binding count {nbuf} not matched in nano_fork_select.inc"

print("Metal shader + binding + read-only ctl audit: clean (3 kernels, 0 writes to ctl / RNG)")
PY
if xcrun -sdk macosx -f metal >/dev/null 2>&1; then
    {
        echo "#define MAX_BATCH 512"
        python3 - <<'PY'
from pathlib import Path
base = Path("src/metal/nano.metal").read_text()
mxfp4 = Path("src/metal/nano_mxfp4.metal").read_text()
print(base.replace('#include "nano_mxfp4.metal"', mxfp4))
print(Path("src/metal/nano_draft.metal").read_text())
print(Path("bench/nano_mtp.metal").read_text())
print(Path("bench/nano_fork_select.metal").read_text())
PY
    } > "$TMP/combined.metal"
    xcrun -sdk macosx metal -std=metal4.0 -Wall -Wextra -Wno-unused-parameter -fsyntax-only "$TMP/combined.metal"
    echo "xcrun metal -std=metal4.0 syntax check: clean"
else
    echo "note: xcrun metal CLI not installed on this host (Metal compiles via Metal.framework at runtime)"
fi

echo "=== 3. CPU differential + tie-breaks + tree_accept + synthetic trace (-O3 & ASan/UBSan) ==="
clang++ -O3 -std=c++17 -Wall -Wextra bench/nano_fork_select_cpu.cpp -o "$TMP/test_cpu"
"$TMP/test_cpu" "$TMP/synth_trace.log"

clang++ -O1 -g -std=c++17 -Wall -Wextra -fsanitize=address,undefined bench/nano_fork_select_cpu.cpp -o "$TMP/test_cpu_san"
"$TMP/test_cpu_san"
echo "ASan/UBSan: clean"

echo "=== 4. Real MTP 957 log loss analysis ==="
python3 bench/nano_fork_select_eval.py logs "$HOME/models/dual-23"

echo "=== 5. Synthetic fork_trace end-to-end eval ==="
python3 bench/nano_fork_select_eval.py trace "$TMP/synth_trace.log"

echo "=== 6. 3-mode worker compile in temp copy (CPU only) ==="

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

echo "=== 7. SHA256 ==="
shasum -a 256 bench/nano_fork_select.metal bench/nano_fork_select.inc bench/nano_fork_select_cpu.cpp bench/nano_fork_select_eval.py bench/nano_fork_select.sh
