#!/bin/zsh
# NANO_AUTOLOAD: parallel background reads of cache-cold dense and up experts.
#   unit     CPU, seconds: reader, faults, stop and resume on small files
#   check    CPU and disk: unit, then the whole NAS1 worker on a fake Metal
#            device with the real shards; takes the GPU lock while it runs
#   build    patched production worker, prints its path
#   ab       GPU: launches with cold and warm shards; takes the lock
# NANO_AUTOLOAD_WITH=nano_yield957 also applies that patch.
set -eu -o pipefail
repo=${0:A:h}/..
cd $repo
what=${1:-check}; shift || true
[[ $what == (unit|check|build|ab) ]] || { sed -n '2,9p' $repo/bench/nano_autoload.sh; exit 2; }
out=${NANO_AUTOLOAD_OUT:-$(mktemp -d /tmp/nano-autoload.XXXXXX)}
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_AUTOLOAD_BASE:-ffbfb61} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_autoload* bench/nano_bandwidth_evict.c $out/tree/bench/
[[ -n ${NANO_AUTOLOAD_ASM:-} ]] && cp $NANO_AUTOLOAD_ASM $out/tree/bench/nano_autoload.S
[[ -n ${NANO_AUTOLOAD_INC:-} ]] && cp $NANO_AUTOLOAD_INC $out/tree/bench/nano_autoload.inc
patch -s -p1 -d $out/tree < bench/nano_autoload.patch
if [[ -n ${NANO_AUTOLOAD_WITH:-} ]]; then
    for t in old tree; do cp bench/$NANO_AUTOLOAD_WITH* $out/$t/bench/; patch -s -p1 -d $out/$t < bench/$NANO_AUTOLOAD_WITH.patch; done
fi
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_WIRE=1 NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1
      NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
native=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP -framework Foundation -framework Metal)
cd $out/tree
if [[ $what == build || $what == ab ]]; then
    make -s nano-mtp-wire
    [[ $what == build ]] && { echo $out/tree/build/nano-mtp-wire; exit; }
    clang -O2 -Wall bench/nano_bandwidth_evict.c -o $out/evict
    env -i PATH=$PATH $base NANO_VHEAD=1 $HOME/.omlx-venv/bin/python -B bench/nano_autoload_ab.py $out/tree/build/nano-mtp-wire $out/evict $out $shards -- "$@"
    exit
fi
unit(){ # sanitizer flags, name
    sed -E 's/(bl _)(pread|mincore)$/\1test_\2/' bench/nano_autoload.S > $out/unit.S
    grep -c 'bl _test_' $out/unit.S | grep -qx 2
    sed -i '' "s@\"../src/asm_macros.h\"@\"$PWD/src/asm_macros.h\"@" $out/unit.S
    clang -O1 -g -Wall -Wextra ${=1} bench/nano_autoload_test.c $out/unit.S -o $out/$2
    $out/$2
}
unit "" unit
unit "-fsanitize=address,undefined" unit-san
[[ $what == unit ]] && exit
lock=/tmp/qwen4-gpu.lock
if [[ -z ${NANO_AUTOLOAD_LOCKED:-} ]]; then
    mkdir $lock || { echo "GPU lock is taken"; exit 1; }
    trap 'rmdir $lock' EXIT
fi
jobs=()
for t in old tree; do
    cp -R $out/$t $out/$t.fake
    ( cd $out/$t.fake
    sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
        -e 's/^        bootMark("plan");/        fakeReady();&/' -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' src/metal/nano.m
    grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();' src/metal/nano.m | grep -qx 3
    clang -O2 -Wall -Wextra -DNANO_VHEAD_FAKE $native bench/nano_mtp_only_test.m $(make -s nano-mtp-sources) -o $out/$t.test ) & jobs+=$!
done
for j in $jobs; do wait $j || exit 1; done
python3 - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
for ids,n in ((range(4000,4040),40),(range(20000,20610),30)):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,1,.005,1,1,0,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
P
run(){ local name=$1 test=$2; shift 2; env -i $base "$@" TRACE=$out/$name.trace $out/$test.test $shards < $out/input > $out/$name.out 2> $out/$name.err || { tail -n 3 $out/$name.err; exit 1; }; }
run old old
run off tree
run on tree NANO_AUTOLOAD=1
run again tree NANO_AUTOLOAD=1
for n in off on again; do
    cmp $out/old.out $out/$n.out
    # Staging buffers are allocated while other threads run; only their labels may move.
    cmp $out/old.trace $out/$n.trace
    grep -q 'direct sparse reads 28/28' $out/$n.err
done
grep -h '^autoload' $out/{on,again}.err || echo 'autoload was still reading when the worker ended'
print "worker: $(wc -l < $out/old.trace | tr -d ' ') trace lines and all replies identical, off, on and on again"
