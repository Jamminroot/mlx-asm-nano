#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/nano_runtime_test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# Link pure C test + nano_runtime.S with -lobjc (no Metal/Foundation/GPU).
# bench/nano_runtime_test.c defines objc_release, nano_chain, and nano_dfselect directly.
clang -O3 -Wall -Wextra -Werror "$ROOT/bench/nano_runtime_test.c" "$ROOT/src/aarch64/nano_runtime.S" -lobjc -o "$TMP/nano_runtime_test"
"$TMP/nano_runtime_test"

clang -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined "$ROOT/bench/nano_runtime_test.c" "$ROOT/src/aarch64/nano_runtime.S" -lobjc -o "$TMP/nano_runtime_test_san"
"$TMP/nano_runtime_test_san" >/dev/null
echo "ASan/UBSan: clean"
