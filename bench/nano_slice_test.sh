#!/bin/zsh
# nano_slice differential test, CPU only, no Metal device. Build products stay
# in /tmp/nano-slice-build. NANO_SLICE_S tests another nano_runtime.S; with
# NANO_SLICE_C=1 the worker's own encodeSlice is tested instead.
set -eu -o pipefail
cd ${0:A:h}/..
out=${NANO_SLICE_OUT:-/tmp/nano-slice-build}
source=${NANO_SLICE_S:-src/aarch64/nano_runtime.S}
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
mkdir -p $out
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)
native=()
[[ -n ${NANO_SLICE_C:-} ]] && native=(-DNANO_SLICE_C)
clang -c -Isrc/aarch64 $source -o $out/slice.o
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_runtime.S)"})
clang $flags $native -c bench/nano_slice_test.m -o $out/native.o & first=$!
clang $flags -DNANO_DISPATCH_REFERENCE -c bench/nano_slice_test.m -o $out/reference.o
wait $first
clang -framework Foundation -framework Metal $out/{native,reference,slice}.o $asm -o $out/test
draft=(NANO_DFLASH=$model/dflash2/model.safetensors)
fast=($draft NANO_TREE=1 NANO_SCREEN=1 NANO_SPARSE=1 NANO_DOWN2=1 NANO_BYTE_UP=3 NANO_SHORT_EXACT=1)
jobs=()
check() { env -i HOME=$HOME ${@:2} $out/test $shards $1 & jobs+=$!; }
check full $fast NANO_UP2=1 NANO_HISTORY_EXACT=1 NANO_MASKED=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_SCHEDULE=23
check all-waves $fast NANO_UP2=1 NANO_MASKED=1 NANO_LIVE=1 NANO_SCHEDULE=31
check serial $fast NANO_SCHEDULE=1
check unplanned $fast NANO_UP2=1 NANO_MASKED=1 NANO_PACK=1
check waves $draft NANO_TREE=1 NANO_DENSE_SHORT=1 NANO_MQA_EXACT=1 NANO_SCREEN=1 NANO_TAP_NORM=1 NANO_SCHEDULE=4
check no-tree $draft NANO_MQA_EXACT=1 NANO_SCHEDULE=7
check plain NANO_SCHEDULE=4
check packed $fast NANO_SCHEDULE=23 NANO_PACK=1 NANO_PACK_AUTO=1 NANO_ESC12=1 NANO_GATE12=1 NANO_ROUTER16=1 NANO_UP2=1 NANO_HISTORY_EXACT=1 NANO_TAP_NORM=1 NANO_HEAD6=1 NANO_MASKED=1 NANO_EXACT_CUT=1
check row12 $draft NANO_PACK=1 NANO_ROW12=1
check pair NANO_PACK=1 NANO_PACK2=1
for job in $jobs; do wait $job; done
