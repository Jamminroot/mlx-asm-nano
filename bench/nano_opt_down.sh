#!/bin/zsh
# Fused sparse expert down: CPU checks only. Applies nano_opt_down.patch to a
# copy in /tmp/nano-opt-down, executes the Metal sources as C++ and builds the
# worker variants. `compile` also builds the Metal pipelines (no GPU work).
# `bench` runs the synthetic GPU comparison; stop the model service first.
set -eu -o pipefail
repo=${0:A:h}/..
out=${NANO_OPT_DOWN_OUT:-/tmp/nano-opt-down/work}
mkdir -p $out/tree
cd $repo
cp -R src bench Makefile $out/tree/
[[ -n ${NANO_OPT_DOWN_METAL:-} ]] && cp $NANO_OPT_DOWN_METAL $out/tree/bench/nano_opt_down.metal
cd $out/tree
if ! grep -q nano_opt_down.inc src/metal/nano.m; then patch -s -p1 < bench/nano_opt_down.patch; fi
part() { # the declarations nano_sparse.metal needs
    sed -n '/^struct block_mxfp4/,/^inline float4 e2m1_hi4/p;/^#ifdef SP_PAIRED/,/^#endif/p;/^#define ID /p;/^#define LANE /p;/^#define F /p;/^#define R /p;/^struct Picks/p;/^inline float4 byte_pairs/,/^}/p' $1/nano.metal
    cat $1/nano_sparse.metal
}
part $repo/src/metal > $out/old.h
part src/metal > $out/new.h
# Threadgroup memory of the fused kernel is visible to the test.
sed 's/^    threadgroup float4 part\[32\*64\];$//; s/^kernel void sp_opt_tile/static float4 part[32*64];\n&/' bench/nano_opt_down.metal > $out/tile.h
line=$(grep 'uint off=SP_AT' src/metal/nano.metal)
{ echo '#undef SP_AT'; sed -n '/^#else/,/^#endif/p' src/metal/nano.metal | grep '#define SP_AT'; print -r -- $line; } > $out/off_flat.h
{ echo '#undef SP_AT'; sed -n '/^#ifdef SP_PAIRED/,/^#else/p' src/metal/nano.metal | grep '#define SP_AT'; print -r -- $line; } > $out/off_paired.h
if [[ ${1:-} == (bench|compile) ]]; then
    clang -O3 -Wall -Wextra -Wno-unused-function -framework Foundation -framework Metal ${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"} bench/nano_opt_down_bench.m -o $out/bench
    common=(HOME=$HOME NANO_SPARSE=1 NANO_DOWN2=1 NANO_OPT_DOWN=1)
    env -i $common $out/bench ${${1:#bench}:+--compile}
    env -i $common NANO_OPT_DOWN_LAYOUT=1 $out/bench ${${1:#bench}:+--compile}
    exit
fi
jobs=()
for contract in off fast; do
    clang++ -std=c++17 -O2 -ffp-contract=$contract -Wno-unknown-attributes -Wno-unused -I$out bench/nano_opt_down_cpu.cpp -o $out/cpu-$contract & jobs+=$!
done
clang -O2 -Wall -Wextra -c src/metal/nano.m -o $out/nano.o & jobs+=$!
clang -O2 -Wall -Wextra -DNANO_OPT_DOWN_COMPARE -c src/metal/nano.m -o $out/compare.o & jobs+=$!
clang -O2 -Wall -Wextra -DNANO_DISPATCH_REFERENCE -c src/metal/nano.m -o $out/reference.o & jobs+=$!
clang -O2 -Wall -Wextra -Wno-unused-function -framework Foundation -framework Metal ${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"} bench/nano_opt_down_graph.m -o $out/graph & jobs+=$!
clang -O2 -Wall -Wextra -Wno-unused-function -framework Foundation -framework Metal ${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"} bench/nano_opt_down_dry.m -o $out/dry & jobs+=$!
for job in $jobs; do wait $job; done # stop on a failed build
jobs=()
for seed in 1 2 3; do $out/cpu-off $seed & jobs+=$!; done
$out/cpu-fast 4 & jobs+=$!
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_SPARSE=1 NANO_DOWN2=1 NANO_OPT_DOWN=1)
env -i $base $out/graph $shards plain & jobs+=$!
env -i $base $out/dry | tail -1 & jobs+=$!
env -i $base NANO_DFLASH=$model/dflash2/model.safetensors NANO_TREE=1 NANO_SCREEN=1 NANO_BYTE_UP=3 NANO_SHORT_EXACT=1 NANO_UP2=1 \
    NANO_ROUTER16=1 NANO_GATE12=1 NANO_PACK=1 NANO_OPT_DOWN_LAYOUT=1 $out/graph $shards full & jobs+=$!
for job in $jobs; do wait $job; done
