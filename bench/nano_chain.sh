#!/bin/zsh
# nano_chain differential test, CPU only. Build products stay in
# /tmp/nano-chain-build. NANO_CHAIN_S tests another source file.
set -eu -o pipefail
here=${0:A:h}
out=${NANO_CHAIN_OUT:-/tmp/nano-chain-build}
mkdir -p $out
clang -c -I$here ${NANO_CHAIN_S:-$here/../src/aarch64/nano_chain.S} -o $out/chain.o
for mode in "-O3" "-O1 -g -fsanitize=address,undefined"; do
    clang ${=mode} -Wall -Wextra -framework Foundation $here/nano_chain.m $out/chain.o -o $out/test
    $out/test
done
