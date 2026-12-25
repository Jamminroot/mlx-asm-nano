#!/bin/zsh
# NANO_MTP_ONLY=1: online MTP without the DFlash2 checkpoint. CPU check only.
# Builds a copy in /tmp/nano-mtp-only and compares the
# complete command stream of the worker with and without the flag on a fake
# Metal device. Reads the GGUF headers and sampled weights, never the GPU.
set -eu -o pipefail
repo=${0:A:h}/..
out=${NANO_MTP_ONLY_OUT:-/tmp/nano-mtp-only/work}
mkdir -p $out/tree
cd $repo
cp -R src bench Makefile $out/tree/
cd $out/tree
[[ -n ${NANO_MTP_ONLY_INC:-} ]] && cp $NANO_MTP_ONLY_INC bench/nano_mtp_only.inc
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
cc=(clang -O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)
libs=(-framework Foundation -framework Metal)
jobs=()
clang -O3 -Wall -Wextra -DNANO_MTP_BENCH $libs src/metal/nano.m $asm -o $out/worker & jobs+=$!
$cc -c src/metal/nano.m -o $out/plain.o & jobs+=$!
$cc -DNANO_DISPATCH_REFERENCE -c src/metal/nano.m -o $out/reference.o & jobs+=$!
mkdir -p $out/fake/src/metal $out/fake/bench
cp src/*.h src/*.c $out/fake/src/; cp src/metal/* $out/fake/src/metal/; cp bench/*.inc bench/*.metal bench/nano_mtp_only_test.m $out/fake/bench/
# Test copy only: fake device, no worker lock or free-memory wait, start of trace.
sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
    -e 's/^        char \*line=NULL; size_t cap=0; ssize_t len;/        fakeReady();&/' \
    -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' $out/fake/src/metal/nano.m
grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();' $out/fake/src/metal/nano.m | grep -qx 3
$cc -DNANO_MTP_BENCH $libs $out/fake/bench/nano_mtp_only_test.m $asm -o $out/test & jobs+=$!
for job in $jobs; do wait $job; done
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_AB=1 NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
draft=NANO_DFLASH=$model/dflash2/model.safetensors
$HOME/.omlx-venv/bin/python - $out/requests <<'P'
import json,sys
def ids(n,s): return [2000+(i*7919+s*104729)%60000 for i in range(n)]
def oracle(p): # oracleToken() of the test
    if p%160<70: return 2000+p%5
    h=p*2654435761&0xffffffff
    return 2000+(h^h>>15)%60000
rows=[]
def req(parts,limit,mode,**k):
    rows.append(dict(dict(parts=parts,limit=limit,experiment=mode,temperature=1,min_p=.005,top_p=1,repeat_penalty=1,top_k=0,repeat_last_n=64,seed=7),**k))
for mode in (957,959):
    req(ids(40,1),200,mode)                 # short prompt, tree, copies, adaptive cutoff
    first=ids(40,1)+[oracle(p) for p in range(41,241)] # position 0 is BOS
    req(first+ids(30,9),80,mode)            # continues the cached prefix
    req(ids(610,6),150,mode)                # nothing accepted, then no drafting
    req(ids(700,2),120,mode,temperature=0)  # greedy, two prompt blocks
    req(ids(300,3),60,mode,top_k=5)         # ordered sampling: no tree
    req(ids(2030,4),90,mode)                # crosses the sparse index boundary
req(ids(90,5),60,15)                        # taps written, history copied by the CPU
open(sys.argv[1],'w').write(''.join(json.dumps(r)+'\n' for r in rows))
P
run() { env -i $base $@ $out/test $shards < $out/requests; }
jobs=()
for cache in 0 1; do
    extra=(); (( cache )) && extra=(NANO_MTP_CACHE=1)
    run $draft $extra TRACE=$out/full-$cache.trace > $out/full-$cache.out 2> $out/full-$cache.err & jobs+=$!
    run NANO_MTP_ONLY=1 $extra TRACE=$out/only-$cache.trace > $out/only-$cache.out 2> $out/only-$cache.err & jobs+=$!
    # The path may stay set, as in the production environment.
    (( cache )) || { run $draft NANO_MTP_ONLY=1 TRACE=$out/both.trace > $out/both.out 2> $out/both.err & jobs+=$!; }
done
for job in $jobs; do wait $job || { tail -3 $out/*.err; exit 1; }; done
for cache in 0 1; do
    cmp $out/full-$cache.trace $out/only-$cache.trace
    cmp $out/full-$cache.out $out/only-$cache.out
    print "cache $cache: $(wc -l < $out/only-$cache.trace) trace lines and $(grep -c '"id"' $out/only-$cache.out) tokens identical; $(tail -1 $out/only-$cache.err)"
done
cmp $out/full-0.trace $out/both.trace
[[ $(grep -c '"cached":240}' $out/only-1.out) == 2 ]] # prefix reuse with the cache
rounds=($(awk '/^tree rounds/{print $3}' $out/only-1.err))
(( rounds[3]>rounds[8] )) || { print "adaptive cutoff not reached: $rounds"; exit 1; }
print "cached prefix reused in both modes; tree rounds without acceptance: 957 $rounds[3], 959 $rounds[8]"
print "DFlash2: $(grep startup $out/full-0.err)\nMTP only: $(grep startup $out/only-0.err)"
# Every path of the comparison was reached.
for k in mtp_gather mtp_linear_hc mtp_fork mtp_sync_input index_top tree_accept head_mask bf_block; do grep -q " $k " $out/only-0.trace || { print "not covered: $k"; exit 1; }; done
# Unsupported use stops with a message.
refuse() { # text, environment
    local text=$1; shift
    if env -i $base $@ $out/test $shards < $out/bad > /dev/null 2> $out/bad.err; then print "accepted: $text"; exit 1; fi
    grep -q $text $out/bad.err || { cat $out/bad.err; exit 1; }
}
sed 1q $out/requests | sed 's/"experiment": 957/"experiment": 0/' > $out/bad
refuse 'needs an online MTP experiment' NANO_MTP_ONLY=1
refuse 'excludes NANO_PROBE' NANO_MTP_ONLY=1 NANO_PROBE=.5
base=(HOME=$HOME)
refuse 'needs NANO_MTP_AB' NANO_MTP_ONLY=1
print 'unsupported requests refused'
