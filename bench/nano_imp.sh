#!/bin/zsh
# CPU only. --metal adds a real encoder; nothing is ever committed to the GPU.
set -eu
cd "${0:A:h}/.."
out=$(mktemp -d /tmp/nano-imp.XXXXXX)
trap 'rm -r $out' EXIT
clang -O3 -Wall -Wextra -framework Foundation -framework Metal bench/nano_imp.m -o $out/test
$out/test "$@"
