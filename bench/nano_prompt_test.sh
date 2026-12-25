#!/bin/zsh
# nano_prompt differential test, CPU only, no Metal device. Build products stay
# in /tmp/nano-prompt-build. NANO_PROMPT_S tests another source file.
set -eu -o pipefail
cd ${0:A:h}/..
out=${NANO_PROMPT_OUT:-/tmp/nano-prompt-build}
source=${NANO_PROMPT_S:-src/aarch64/nano_prompt.S}
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
mkdir -p $out
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_prompt.S)"})
clang -c -Isrc/aarch64 $source -o $out/prompt.o
clang $flags -c bench/nano_prompt_test.m -o $out/native.o & first=$!
clang $flags -DNANO_DISPATCH_REFERENCE -c bench/nano_prompt_test.m -o $out/reference.o
wait $first
clang -framework Foundation -framework Metal $out/{native,reference,prompt}.o $asm -o $out/test
draft=(NANO_DFLASH=$model/dflash2/model.safetensors)
fast=($draft NANO_TREE=1 NANO_SCREEN=1 NANO_SPARSE=1 NANO_DOWN2=1 NANO_BYTE_UP=3 NANO_SHORT_EXACT=1 NANO_SCHEDULE=23)
jobs=()
check() { env -i HOME=$HOME ${@:2} $out/test $shards $1 & jobs+=$!; }
check full $fast NANO_UP2=1 NANO_HISTORY_EXACT=1 NANO_MASKED=1 NANO_HEAD6=1 NANO_EXACT_CUT=1
check no-history $fast NANO_UP2=1 NANO_MASKED=1
check no-pairs $fast NANO_CHECK_HEAD=1
check sp-dual $fast NANO_UP2=1 NANO_HISTORY_EXACT=1 NANO_SP_DUAL=1 NANO_TAP_NORM=1
check dense $draft NANO_DENSE_SHORT=1 NANO_MQA_EXACT=1 NANO_SCREEN=1
check incompatible $draft NANO_SHORT_EXACT=1 NANO_SCHEDULE=1
check mqa NANO_MQA_EXACT=1 NANO_SCHEDULE=1
check plain
for job in $jobs; do wait $job; done
