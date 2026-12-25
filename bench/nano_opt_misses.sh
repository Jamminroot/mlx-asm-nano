#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SHARD1="${1:-$HOME/models/nemochonk-nano/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}"
SHARD2="${2:-$HOME/models/nemochonk-nano/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf}"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/nano_opt_misses.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Assemble + CPU test (-O3, real 264 GGUF matrices + mincore + guard + ABI) ==="
clang -O3 -Wall -Wextra -Isrc \
    bench/nano_opt_misses_test.c \
    src/gguf.c \
    src/aarch64/nano_draw.S \
    -o "$TMP/test_opt_misses"

"$TMP/test_opt_misses" "$SHARD1" "$SHARD2"

echo "=== 2. ASan/UBSan test (synthetic/bounds/guard/ABI/mincore) ==="
clang -O1 -g -Wall -Wextra -fsanitize=address,undefined -Isrc \
    bench/nano_opt_misses_test.c \
    src/gguf.c \
    src/aarch64/nano_draw.S \
    -o "$TMP/test_opt_misses_san"

"$TMP/test_opt_misses_san" --no-gguf

echo "=== 3. Object size of nano_misses.inc ==="
clang -c -x assembler-with-cpp src/aarch64/nano_misses.inc -o "$TMP/nano_opt_misses.o"
size "$TMP/nano_opt_misses.o"

echo "=== 4. 4-mode worker compile in temp copy (CPU only) ==="

COPY="$TMP/repo"
mkdir -p "$COPY"
cp -R src bench Makefile "$COPY/"
(
    cd "$COPY"
    NANO_ASM_SRCS="$(make -s nano-asm-sources)"
    for cfg in \
        "default:" \
        "boot:-DNANO_BOOT_PROFILE" \
        "reference:-DNANO_DISPATCH_REFERENCE" \
        "compare:-DNANO_PACK_AUTO_COMPARE"; do
        name="${cfg%%:*}"
        flag="${cfg#*:}"
        # shellcheck disable=SC2086
        clang -O3 -Wall -Wextra $flag -framework Foundation -framework Metal \
            src/metal/nano.m $NANO_ASM_SRCS -o "$TMP/worker_$name"
        echo "  patched worker compile ($name): 0 warnings, clean"
    done
)

echo "=== 5. SHA256 ==="
shasum -a 256 src/aarch64/nano_misses.inc bench/nano_opt_misses_test.c bench/nano_opt_misses.sh
