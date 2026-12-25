#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/nano_span.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

clang -O3 -Wall -Wextra -Werror "$ROOT/bench/nano_span.c" -x assembler-with-cpp "$ROOT/src/aarch64/nano_span.inc" -o "$TMP/nano_span"
"$TMP/nano_span"

clang -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined "$ROOT/bench/nano_span.c" -x assembler-with-cpp "$ROOT/src/aarch64/nano_span.inc" -o "$TMP/nano_span_san"
"$TMP/nano_span_san" >/dev/null
echo "ASan/UBSan: clean"
