#!/bin/zsh
# nano_prompt_mqa differential test, CPU only. Build products stay in
# /tmp/nano-prompt-mqa-build. NANO_MQA_S tests another source file.
set -eu -o pipefail
here=${0:A:h}
out=${NANO_MQA_OUT:-/tmp/nano-prompt-mqa-build}
mkdir -p $out
clang -c -I$here ${NANO_MQA_S:-$here/../src/aarch64/nano_prompt_mqa.S} -o $out/mqa.o
for mode in "-O3" "-O1 -g -fsanitize=address,undefined"; do
    clang ${=mode} -Wall -Wextra -framework Foundation $here/nano_prompt_mqa.m $out/mqa.o -o $out/test
    $out/test
done
