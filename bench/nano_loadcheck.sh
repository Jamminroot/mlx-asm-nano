#!/bin/zsh
# P1: CPU-only verification harness for direct & adaptive GGUF loading.
# - Operates strictly in a private git-archive copy of ffbfb61 using synthetic
#   temp GGUF files in $TMPDIR (NEVER touches real model weights or their page
#   cache, GPU, running service, or git index).
# - Runs under both -O2 and ASan+UBSan.
# - Optional: --patch <path/to/nano_autoload.patch> to apply & verify Claude's
#   upcoming adaptive loader patch in the same private archive.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BASE="${NANO_LOADCHECK_BASE:-ffbfb61}"
PATCH_FILE=""
while (( $# > 0 )); do
    case "$1" in
        --patch) PATCH_FILE="$2"; shift 2 ;;
        *) echo "usage: $0 [--patch file.patch]" >&2; exit 2 ;;
    esac
done

OUT="${NANO_LOADCHECK_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/nano-loadcheck.XXXXXX")}"
CLEAN_OUT=0
if [[ -z "${NANO_LOADCHECK_OUT:-}" ]]; then CLEAN_OUT=1; fi
trap '(( CLEAN_OUT )) && rm -rf "$OUT"' EXIT

mkdir -p "$OUT/tree" "$OUT/data"
git -c core.autocrlf=false archive "$BASE" src bench Makefile | tar -x -C "$OUT/tree"
cp bench/nano_loadcheck.m "$OUT/tree/bench/"
EXTRA_CFLAGS=()
if [[ -n "$PATCH_FILE" ]]; then
    echo "Applying patch: $PATCH_FILE"
    cp bench/nano_autoload* "$OUT/tree/bench/" 2>/dev/null || true
    (cd "$OUT/tree" && git apply "$PATCH_FILE")
    if grep -q "autoloadStart" "$OUT/tree/src/metal/nano.m"; then
        EXTRA_CFLAGS+=(-DNANO_LOADCHECK_AUTOLOAD=1)
    fi
fi

# Interpose _pread and _mincore in ARM64 ASM (nano_mtp_host.S + bench/nano_autoload.S)
# so EINTR, short reads, EOF, EIO, and mincore failures are injected directly into ARM64 paths!
python3 - "$OUT/tree" <<'PY'
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
targets = list((root / "src/aarch64").glob("nano_*.S")) + list((root / "bench").glob("nano_autoload*.S"))
for f in targets:
    txt = f.read_text()
    new = re.sub(r'(\b(?:bl|b)\s+_)pread\b', r'\1chk_pread', txt)
    new = re.sub(r'(\b(?:bl|b)\s+_)mincore\b', r'\1chk_mincore', new)
    if new != txt:
        f.write_text(new)
PY

MTP_SRCS=($(make -C "$OUT/tree" -s nano-mtp-sources | tr ' ' '\n' | sed "s@^@$OUT/tree/@"))

echo "=== [1/2] P1 LoadCheck (-O2 -Wall -Wextra) ==="
clang -O2 -Wall -Wextra -Wno-unused-function -DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP \
    "${EXTRA_CFLAGS[@]}" \
    -framework Foundation -framework Metal \
    "$OUT/tree/bench/nano_loadcheck.m" "${MTP_SRCS[@]}" \
    -o "$OUT/loadcheck_opt"
"$OUT/loadcheck_opt" "$OUT/data"

echo "=== [2/2] P1 LoadCheck (ASan + UBSan) ==="
clang -O1 -g -Wall -Wextra -Wno-unused-function -fsanitize=address,undefined -fno-omit-frame-pointer \
    -DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP \
    "${EXTRA_CFLAGS[@]}" \
    -framework Foundation -framework Metal \
    "$OUT/tree/bench/nano_loadcheck.m" "${MTP_SRCS[@]}" \
    -o "$OUT/loadcheck_san"
ASAN_OPTIONS=detect_leaks=0 "$OUT/loadcheck_san" "$OUT/data"
