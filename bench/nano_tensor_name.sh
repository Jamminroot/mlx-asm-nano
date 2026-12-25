#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/nano_tensor_name.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

clang -c "$ROOT/src/aarch64/nano_tensor_name.S" -o "$TMP/nano_tensor_name.o"
size "$TMP/nano_tensor_name.o" | awk 'NR==2{printf "asm .text size: %s bytes\n", $1}'

clang -O3 -Wall -Wextra -Werror "$ROOT/bench/nano_tensor_name.c" "$TMP/nano_tensor_name.o" -o "$TMP/nano_tensor_name"
"$TMP/nano_tensor_name"

clang -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined "$ROOT/bench/nano_tensor_name.c" "$ROOT/src/aarch64/nano_tensor_name.S" -o "$TMP/nano_tensor_name_san"
"$TMP/nano_tensor_name_san" >/dev/null
echo "ASan/UBSan: clean"
