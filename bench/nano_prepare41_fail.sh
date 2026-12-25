#!/bin/zsh
# NANO_PREPARE when preparing itself fails: drop it, wait for the current cycle.
#   build  frozen nano_prepare41.patch + nano_prepare41_fail.patch, prints the worker
#   check  fault injection on a fake device; takes the GPU lock while it runs
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo
what=${1:-check}
[[ $what == (check|build) ]] || { sed -n '2,4p' bench/nano_prepare41_fail.sh; exit 2; }
shasum -a 256 -c --quiet <<'S'
e9b0bcc3e76d48235f73a25e50127248ff423c53e55eda8ce52754d567751cb1  bench/nano_prepare41.inc
5728a3f241ad02ec3fd34b3075d55a20aef4f26eba0109c039f4933ff73620fb  bench/nano_prepare41.patch
727b19029142d39de0c80d6f075c5f92b0e7ad120355f9edd33301873c9dc97a  bench/nano_prepare41.sh
S
out=${NANO_PREPARE41_OUT:-$(mktemp -d /tmp/nano-prepare41-fail.XXXXXX)}
mkdir -p $out/{old,frozen}
for t in old frozen; do git -c core.autocrlf=false archive f4aafd0 src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_prepare41* $out/frozen/bench/
cp bench/nano_prepare41_fault.py $out/old/bench/
add(){ ( cd $out/$1; GIT_CEILING_DIRECTORIES=$out git -c core.autocrlf=false apply $repo/bench/$2 ); }
add frozen nano_prepare41.patch
cp -R $out/frozen $out/tree
add tree nano_prepare41_fail.patch
if [[ $what == build ]]; then cd $out/tree; make -s nano-mtp-wire; echo $PWD/build/nano-mtp-wire; exit; fi
frozen=$repo/bench/nano_prepare41.sh
model=$HOME/models/nemochonk-nano
eval "$(sed -n -e '/^shards=(/p' -e '/^base=(/,/)$/p' -e '/^native=(/p' $frozen)"
# The fake build of the frozen script, with the faults added before compiling.
eval "$(sed -n '/^fake(){/,/^names=(/p' $frozen | sed -e '$d' -e 's|clang -O2|python3 bench/nano_prepare41_fault.py . "${2#*+}" \&\& &|')"
[[ $functions[fake] == *nano_prepare41_fault* ]]
lock=/tmp/qwen4-gpu.lock
mkdir $lock || { echo "GPU lock is taken"; exit 1; }
trap 'rmdir $lock' EXIT
cd $out/tree
python3 - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
for ids,n in ((range(4000,4040),200),(range(20000,22300),120),(range(30000,32030),60),(range(5000,5600),300)):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,1,.005,1,1,0,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
P
jobs=();wait_all(){ local bad=0 j; for j in $jobs; do wait $j || bad=1; done; jobs=(); (( ! bad )) || exit 1; }
( fake old old ) & jobs+=$!
( fake frozen frozen ) & jobs+=$!
for n in tree tree+open tree+nowait; do ( fake tree $n ) & jobs+=$!; done
( cd $out/tree; make -s nano-mtp-wire && make -s nano-mtpbench && make -s nano ) & jobs+=$!
wait_all
go(){ local name=$1 test=$2; shift 2; env -i $base "$@" TRACE=$out/$name.trace $out/$test.test $shards < $out/input > $out/$name.out 2> $out/$name.err; }
kinds=(command encoder second range late)
go old old & jobs+=$!
go off tree & jobs+=$!
go on tree NANO_PREPARE=1 & jobs+=$!
go before frozen NANO_PREPARE=1 & jobs+=$!
wait_all
cmp $out/old.trace $out/off.trace && echo "off: trace identical to the base"
cmp $out/before.trace $out/on.trace && echo "on, no faults: trace identical to the frozen version"
for k in $kinds; do for n in 1 3; do go $k-$n tree NANO_PREPARE=1 FAULT=$k:$n & jobs+=$!; done; done
wait_all
for k in $kinds; do for n in 1 3; do
    cmp $out/old.out $out/$k-$n.out
    same=(); (( n == 1 )) && same=(--same)
    echo "$k, every $n: $(grep '^faults' $out/$k-$n.err), $(grep '^alive' $out/$k-$n.err); $(python3 bench/nano_prepare41_trace.py $out/off.trace $out/$k-$n.trace $same)"
    grep -q '^alive 0$' $out/$k-$n.err
    grep -q '^faults [1-9].*in flight 0$' $out/$k-$n.err
done; done
# The frozen version and two broken recoveries must be caught.
caught(){ if go "$@"; then echo "$1: NOT caught"; return 1; else echo "$1: caught: $(tail -1 $out/$1.err | cut -c1-100)"; fi; }
for k in $kinds; do caught frozen-$k frozen NANO_PREPARE=1 FAULT=$k:3 & jobs+=$!; done
caught open-late tree+open NANO_PREPARE=1 FAULT=late:3 & jobs+=$!
caught nowait-encoder tree+nowait NANO_PREPARE=1 FAULT=encoder:3 & jobs+=$!
wait_all
echo "prepare41 fail: PASS"
