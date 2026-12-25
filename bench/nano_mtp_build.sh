#!/bin/zsh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SHARD1="${1:-$HOME/models/nemochonk-nano/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}"
SHARD2="${2:-$HOME/models/nemochonk-nano/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf}"
PREVIEW="${3:-$HOME/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}"

OUT="${NANO_MTP_BUILD_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/nano-mtp-build.XXXXXX")}"
CLEAN_OUT=0
if [[ -z "${NANO_MTP_BUILD_OUT:-}" ]]; then CLEAN_OUT=1; fi
trap '(( CLEAN_OUT )) && rm -rf "$OUT"' EXIT

ASM_SRCS=($(make -s nano-asm-sources))
MTP_SRCS=($(make -s nano-mtp-sources))

echo "=== [1/4] Assemble & size src/aarch64/nano_mtp_build.S ==="
clang -c -O3 -Wall -Wextra src/aarch64/nano_mtp_build.S -o "$OUT/nano_mtp_build.o"
size "$OUT/nano_mtp_build.o"

echo "=== [2/4] CPU differential + ABI + error paths (-O3) ==="
clang -O3 -Wall -Wextra -DNANO_MTP_BENCH -framework Foundation -framework Metal \
    bench/nano_mtp_build_test.m "${ASM_SRCS[@]}" src/aarch64/nano_mtp_build.S \
    -o "$OUT/test_opt"
"$OUT/test_opt" "$SHARD1" "$SHARD2" "$PREVIEW"

echo "=== [3/4] CPU differential + ABI + error paths (ASan + UBSan) ==="
clang -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer \
    -DNANO_MTP_BENCH -framework Foundation -framework Metal \
    bench/nano_mtp_build_test.m "${ASM_SRCS[@]}" src/aarch64/nano_mtp_build.S \
    -o "$OUT/test_san"
ASAN_OPTIONS=detect_leaks=0 "$OUT/test_san" "$SHARD1" "$SHARD2" "$PREVIEW"

echo "=== [4/4] Reference-mode differential + production compile-checks (CPU only) ==="
clang -O3 -Wall -Wextra -DNANO_MTP_BENCH -DNANO_DISPATCH_REFERENCE \
    -framework Foundation -framework Metal \
    bench/nano_mtp_build_test.m "${ASM_SRCS[@]}" src/aarch64/nano_mtp_build.S \
    -o "$OUT/test_ref"
"$OUT/test_ref" "$SHARD1" "$SHARD2" "$PREVIEW"
clang -O3 -Wall -Wextra -DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP \
    -framework Foundation -framework Metal src/metal/nano.m "${MTP_SRCS[@]}" \
    -o "$OUT/nano_mtp_wire"
clang -O3 -Wall -Wextra -DNANO_MTP_BENCH \
    -framework Foundation -framework Metal src/metal/nano.m "${ASM_SRCS[@]}" \
    -o "$OUT/nano_mtpbench"
echo "PASS compile-check: nano-mtp-wire, nano-mtpbench (0 warnings)"

echo "=== SHA256 ==="
shasum -a 256 src/aarch64/nano_mtp_build.S src/metal/nano_mtp_build.inc \
    bench/nano_mtp_build_test.m bench/nano_mtp_build.sh
