#!/bin/zsh
# Build and run the nano_prefix differential and timing. CPU only.
set -eu
cd "${0:A:h}/.."
out=$(mktemp -d /tmp/nano-prefix.XXXXXX)
trap 'rm -f "$out/test"; rmdir "$out"' EXIT
clang -O3 -Wall -Wextra bench/nano_prefix.c src/aarch64/nano_draw.S -o $out/test
$out/test
