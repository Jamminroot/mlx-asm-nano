#!/bin/zsh
# Exact dense decode variants (NANO_OPT_DENSE=1..3). CPU checks only: applies
# nano_opt_dense.patch to a copy in /tmp/nano-opt-dense, runs the Metal sources
# as C++ and the graph rewrite on a fake device. `compile` builds the Metal
# pipelines (no GPU work). `bench` is the synthetic GPU comparison (about 5 GB,
# no model weights): take the GPU lock and stop the model service first.
set -eu -o pipefail
repo=${0:A:h}/..
out=${NANO_OPT_DENSE_OUT:-/tmp/nano-opt-dense/work}
mkdir -p $out/tree
cd $repo
cp -R src bench Makefile $out/tree/
cd $out/tree
[[ -n ${NANO_OPT_DENSE_METAL:-} ]] && cp $NANO_OPT_DENSE_METAL bench/nano_opt_dense.metal
[[ -n ${NANO_OPT_DENSE_INC:-} ]] && cp $NANO_OPT_DENSE_INC bench/nano_opt_dense.inc
if ! grep -q nano_opt_dense.inc src/metal/nano.m; then patch -s -p1 < bench/nano_opt_dense.patch; fi
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
cc=(clang -O2 -Wall -Wextra -Wno-unused-function -I$out)
libs=(-framework Foundation -framework Metal)
base=(HOME=$HOME NANO_PACK=1 NANO_PACK_AUTO=1 NANO_ESC12=1 NANO_OPT_DENSE=1)
if [[ ${1:-} == (bench|compile) ]]; then
    $cc $libs $asm bench/nano_opt_dense_bench.m -o $out/bench
    if [[ $1 == compile ]]; then env -i $base $out/bench --compile; else env -i $base $out/bench; fi
    exit
fi
# Pieces of the real sources for the CPU run.
sed '/^\/\/ Metal as C++\./,$d' bench/nano_opt_down_cpu.cpp | sed 's/nano_opt_down: /nano_opt_dense: /' > $out/emulator.h
{
    sed -n '/^\/\/ Keep the BF16 trunk/,/^kernel void bf_mv/p' src/metal/nano.metal | sed '$d'
    sed -n '/^kernel void pack_bf/,/^}/p' src/metal/nano.metal
    sed -n '/^\/\/ Outlier tiles read/,/^\/\/ Independent output rows/p' src/metal/nano.metal | sed -n '/^template<uint N>/,$p'
    sed -n '/^kernel void esc12_pack/,/^#define ESC12/p' src/metal/nano_escape.metal | sed '$d'
    grep -v '^OD_KERNEL\|^OD_PACK' bench/nano_opt_dense.metal
} | sed 's/^kernel /static /' > $out/kernels.h
sed -n '/^#include <sys\/mman.h>/,/^@implementation/p;/^@implementation/,/^@end/p' bench/nano_opt_down_dry.m | awk '/^@implementation/&&n++{next}1' > $out/fake.h
jobs=()
# No contraction: the emulator checks order of operations, the worker's startup
# check covers what the GPU compiler makes of them.
clang++ -std=c++17 -O2 -ffp-contract=off -Wno-unknown-attributes -Wno-unused -I$out bench/nano_opt_dense_cpu.cpp -o $out/cpu & jobs+=$!
$cc -c src/metal/nano.m -o $out/nano.o & jobs+=$!
$cc -DNANO_DISPATCH_REFERENCE -c src/metal/nano.m -o $out/reference.o & jobs+=$!
$cc $libs $asm bench/nano_opt_dense_graph.m -o $out/graph & jobs+=$!
$cc $libs -DNANO_OPT_DENSE_COMPARE $asm bench/nano_opt_dense_graph.m -o $out/graph-compare & jobs+=$!
# The benchmark's host code on the fake device.
{ sed '/^#define MTLCreate/,/^#undef MTLCreate/d' bench/nano_opt_down_dry.m | sed '1,2d'; } > $out/fake_tail.h
print '#define MTLCreateSystemDefaultDevice fakeDevice\n#include "bench/nano_opt_dense_bench.m"\n#undef MTLCreateSystemDefaultDevice\n#include "fake_tail.h"' > $out/dry.m
$cc $libs -I. $asm $out/dry.m -o $out/dry & jobs+=$!
for job in $jobs; do wait $job; done # stop on a failed build
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
full=(NANO_DFLASH=$model/dflash2/model.safetensors NANO_TREE=1 NANO_SPARSE=1 NANO_DOWN2=1 NANO_SCREEN=1 NANO_BYTE_UP=3
      NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_ROUTER16=1 NANO_GATE12=1)
jobs=()
for mode in 0 1 2 3; do env -i $base $full NANO_OPT_DENSE=$mode $out/graph $shards $out/list-$mode & jobs+=$!; done
env -i $base NANO_OPT_DENSE=3 $out/graph $shards $out/list-plain & jobs+=$!
env -i $base $full $out/graph-compare $shards $out/list-compare & jobs+=$!
env -i $base NANO_DRY=1 $out/dry | tail -1 & jobs+=$!
for seed in 1 2 3; do $out/cpu $seed & jobs+=$!; done
for job in $jobs; do wait $job; done
jobs=()
for part in 0 1 2 3 4 5; do $out/cpu $out/list-0 $part 6 & jobs+=$!; done
for job in $jobs; do wait $job; done
