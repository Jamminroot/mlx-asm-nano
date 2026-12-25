#!/bin/zsh
# NANO_PREPARE: encode the next verifier while the GPU runs the current cycle.
#   build    patched production worker, prints its path
#   check    whole worker on a fake Metal device: replies and work equal the
#            base, broken variants are noticed; holds the GPU lock while it runs
#   ab       GPU: stop service first; 12 prompts, ABBA BAAB [--limit 513]
# Base: f4aafd0 (NANO_PREPARE41_BASE). Works in a copy.
# Worker A/B on real requests: NANO_PREPARE=1 NANO_PREPARE_AB=1.
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo
what=${1:-check}; shift || true
[[ $what == (check|build|ab) ]] || { sed -n '2,9p' bench/nano_prepare41.sh; exit 2; }
out=${NANO_PREPARE41_OUT:-$(mktemp -d /tmp/nano-prepare41.XXXXXX)}
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_PREPARE41_BASE:-f4aafd0} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_prepare41* $out/tree/bench/
( cd $out/tree; GIT_CEILING_DIRECTORIES=$out git apply $repo/bench/nano_prepare41.patch )
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME PATH=$PATH NANO_WIRE=1 NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1
      NANO_YIELD=3 NANO_LONG=1 NANO_LONG_DRAFT=1 NANO_VHEAD=1 NANO_AUTOLOAD=1 NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
native=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP -framework Foundation -framework Metal)
cd $out/tree
if [[ $what == (build|ab) ]]; then
    make -s nano-mtp-wire
    [[ $what == build ]] || exec env -i $base $HOME/.omlx-venv/bin/python -B bench/nano_prepare41_ab.py build/nano-mtp-wire $out $shards "$@"
    echo $out/tree/build/nano-mtp-wire
    exit
fi
# Below, across and above 2048 rows; copies and cutoffs between tree cycles.
python3 - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
for ids,n in ((range(4000,4040),400),(range(20000,23300),300),(range(4000,4040),20),(range(30000,31990),200),
              (range(20000,23300),60),(range(9000,11141),90),(range(30000,30020),1),(range(5000,5600),700)):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,1,.005,1,1,0,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
P
lock=/tmp/qwen4-gpu.lock
mkdir $lock || { echo "GPU lock is taken"; exit 1; }
trap 'rmdir $lock' EXIT
jobs=();wait_all(){ local bad=0 j; for j in $jobs; do wait $j || bad=1; done; jobs=(); (( ! bad )) || exit 1; }
fake(){ # source copy, name
    cp -R $out/$1 $out/$2.fake
    cd $out/$2.fake
    sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
        -e 's/^        bootMark("plan");/        fakeReady();&/' -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' src/metal/nano.m
    sed -i '' 's/b->mapped=m;return b; }/b->mapped=m;if(!m) b->serial=++buffersSeen;return b; }/' bench/nano_mtp_only_test.m
    grep -q 'if(!m) b->serial' bench/nano_mtp_only_test.m
    # command objects still alive at exit
    sed -i '' -e 's/^- (id)init { self=\[super init\];small=/static int alive;\
- (id)init { self=[super init];alive++;small=/' -e 's/^- (void)dealloc { \[small release\]/- (void)dealloc { alive--;[small release]/' \
        -e 's/^    if(trace) fclose(trace);/    fprintf(stderr,"alive %d\\n",alive);&/' bench/nano_mtp_only_test.m
    [[ $(grep -c alive bench/nano_mtp_only_test.m) == 4 ]]
    python3 - $2 <<'P'
import sys
name=sys.argv[1]
# Each of these must be noticed below.
broken={
 'bound':('src/aarch64/nano_tree.S','    cmp w21,w9                  // the bound covers this end\n    b.hi Ltree_stale\n',''),
 'side':('src/aarch64/nano_tree.S','    ccmp w21,w10,#2,hi\n    b.hi Ltree_ready\n','    ccmp w21,w10,#2,hi\n    b Ltree_ready\n'),
 'forget':('src/aarch64/nano_generate.S','    bl _nano_tree_forget\n',''),
 'short':('src/aarch64/nano_tree.S','    add w9,w21,#4\n    cmp w9,#16','    add w9,w21,#0\n    cmp w9,#16'),
}
for part in name.split('-')[1:]:
    f,a,b=broken[part];s=open(f).read();assert a in s,part;open(f,'w').write(s.replace(a,b))
P
    clang -O2 -Wall -Wextra -DNANO_VHEAD_FAKE $native bench/nano_mtp_only_test.m $(make -s nano-mtp-sources) -o $out/$2.test
}
names=(tree tree-bound tree-side tree-forget tree-short)
( fake old old ) & jobs+=$!
for n in $names; do ( fake tree $n ) & jobs+=$!; done
make -s nano-mtp-wire & jobs+=$!
( make -s nano-mtpbench && make -s nano ) & jobs+=$!
wait_all
run(){ local name=$1 test=$2; shift 2; env -i $base "$@" TRACE=$out/$name.trace $out/$test.test $shards < $out/input > $out/$name.out 2> $out/$name.err & jobs+=$!; }
run old old
run off tree
run on tree NANO_PREPARE=1
run ab tree NANO_PREPARE=1 NANO_PREPARE_AB=1
wait_all
for n in off on ab; do cmp $out/old.out $out/$n.out; done
cmp $out/old.trace $out/off.trace && echo "off: trace identical to the base"
grep -h '^prepare' $out/on.err $out/ab.err
grep '^alive' $out/{old,off,on,ab}.err | sed 's#.*/##'
for n in on ab; do python3 bench/nano_prepare41_trace.py $out/off.trace $out/$n.trace; done
for n in ${names:1}; do run $n $n NANO_PREPARE=1; done
wait_all
for n in ${names:1}; do
    if python3 bench/nano_prepare41_trace.py $out/off.trace $out/$n.trace > $out/$n.check 2>&1; then echo "$n: NOT noticed"; exit 1; else echo "$n: $(tail -1 $out/$n.check | cut -c1-110)"; fi
done
