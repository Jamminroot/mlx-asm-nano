#!/bin/zsh
# NANO_CHECKPOINT: restart from a saved recurrent state, same bits as cold.
#   cpu      model engine against cold runs, broken variants; no lock, seconds
#   check    cpu, then the whole NAS1 worker on a fake Metal device with the
#            real shards; takes the GPU lock while it runs
#   build    patched production worker, prints its path
#   bench    GPU: one chat, cold worker then restoring worker; ids, bytes and
#            state/KV/MTP hashes compared; takes the lock
# Base: f7f5fe4 (NANO_CHECKPOINT41_BASE). Works in a copy.
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo
what=${1:-check}
[[ $what == (cpu|check|build|bench) ]] || { sed -n '2,11p' bench/nano_checkpoint41.sh; exit 2; }
out=${NANO_CHECKPOINT41_OUT:-$(mktemp -d /tmp/nano-checkpoint41.XXXXXX)}
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_CHECKPOINT41_BASE:-f7f5fe4} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_checkpoint41* $out/tree/bench/
( cd $out/tree; GIT_CEILING_DIRECTORIES=$out git apply $repo/bench/nano_checkpoint41.patch )
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME PATH=$PATH NANO_WIRE=1 NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1
      NANO_YIELD=3 NANO_LONG=1 NANO_LONG_DRAFT=1 NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
native=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP -framework Foundation -framework Metal)
cd $out/tree
if [[ $what == build ]]; then make -s nano-mtp-wire; echo $out/tree/build/nano-mtp-wire; exit; fi
lock=/tmp/qwen4-gpu.lock
hold(){ mkdir $lock || { echo "GPU lock is taken"; exit 1; }; trap 'rmdir $lock' EXIT; }
if [[ $what == bench ]]; then
    make -s nano-mtp-wire
    hold
    pmset -g batt | grep -q 'AC Power' || { echo "not on AC power"; exit 1; }
    [[ $(sysctl -n kern.memorystatus_vm_pressure_level) == 1 ]] || { echo "memory pressure"; exit 1; }
    [[ -z $(lsof -nP -iTCP:8097 -sTCP:ESTABLISHED) ]] || { echo "clients on :8097"; exit 1; }
    env -i $base python3 bench/nano_checkpoint41_chat.py build/nano-mtp-wire $out $shards
    exit
fi
jobs=();wait_all(){ local bad=0 j; for j in $jobs; do wait $j || bad=1; done; jobs=(); (( ! bad )) || exit 1; }
asm=(src/aarch64/nano_{sample,draw,exp,ties,zip,log}.S)
clang -O2 -Wall -Wextra -Wno-unused-function -framework Foundation bench/nano_checkpoint41_test.m $asm -o $out/cpu
clang -O1 -g -w -fsanitize=address,undefined -framework Foundation bench/nano_checkpoint41_test.m $asm -o $out/cpu-san
for s in {1..${NANO_CHECKPOINT41_SEEDS:-8}}; do $out/cpu $s 600 2> $out/cpu$s.err & jobs+=$!; done
$out/cpu-san 99 300 2> $out/cpu-san.err & jobs+=$!
wait_all
python3 bench/nano_checkpoint41_broken.py bench/nano_checkpoint41.inc bench/nano_checkpoint41_test.m $out/broken
for d in $out/broken/*(/); do
    ( clang -O2 -w -framework Foundation $d/test.m $asm -o $d/test
      for s in {1..8}; do $d/test $s 600 > /dev/null 2> $d/err || { echo "broken ${d:t}: $(tail -n 1 $d/err)"; exit 0; }; done
      echo "broken ${d:t}: NOT CAUGHT"; exit 1 ) & jobs+=$!
done
wait_all
[[ $what == cpu ]] && exit
hold
for t in old tree; do
    cp -R $out/$t $out/$t.fake
    ( cd $out/$t.fake
    sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
        -e 's/^        bootMark("plan");/        fakeReady();&/' -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);void fakeRequest(void);\
/' src/metal/nano.m
    [[ $t == tree ]] && sed -i '' 's/^    ckLive=0;ckPrompt=prompt;/    fakeRequest();&/' bench/nano_checkpoint41.inc
    print -r -- 'void fakeRequest(void){ if(trace) fputs("request\n",trace); }' >> bench/nano_mtp_only_test.m
    clang -O2 -Wall -Wextra -DNANO_VHEAD_FAKE $native bench/nano_mtp_only_test.m $(make -s nano-mtp-sources) -o $out/$t.test ) & jobs+=$!
done
make -s nano-mtp-wire & jobs+=$!
( make -s nano-mtpbench && make -s nano ) & jobs+=$!
wait_all
grep -q 'fakeRequest' $out/tree.fake/bench/nano_checkpoint41.inc
python3 - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
for ids,n in ((range(4000,4040),20),(range(20000,23300),12),(range(4000,4040),12),(range(20000,23000),12)):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,1,.005,1,1,0,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
P
for t in old tree; do env -i $base TRACE=$out/$t.trace $out/$t.test $shards < $out/input > $out/$t.out 2> $out/$t.err & jobs+=$!; done
wait_all
cmp $out/old.out $out/tree.out
grep -v '^request$' $out/tree.trace | cmp $out/old.trace -
echo "off: trace identical to the base"
env -i $base python3 bench/nano_checkpoint41_chat.py $out/tree.test $out $shards --fake
python3 bench/nano_checkpoint41_trace.py $out/chat0.trace $out/chat1.trace
