#!/bin/zsh
# NANO_FAST43: parallel draft attention and index selection, fewer copy steps
# (nano_fast43.inc).
#   build    patched production worker, prints its path
#   check    whole worker on a fake Metal device: replies equal, the work is
#            the same in other steps, broken variants are noticed; takes the lock
#   bench    GPU without the model: kernels alone, old against new; takes the lock
#   ab       GPU: stop service first; 12 prompts, ABBA BAAB [--limit 513]
# Base: 8b1f16f (NANO_FAST43_BASE). Works in a copy.
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo
what=${1:-check}; shift || true
[[ $what == (check|build|bench|ab) ]] || { sed -n '2,10p' bench/nano_fast43.sh; exit 2; }
out=${NANO_FAST43_OUT:-$(mktemp -d /tmp/nano-fast43.XXXXXX)}
lock=/tmp/qwen4-gpu.lock
take(){ mkdir $lock || { echo "GPU lock is taken"; exit 1; }; trap 'rmdir $lock' EXIT; }
if [[ $what == bench ]]; then
    for n in tail dmqa wide; do clang -O2 -fobjc-arc -framework Foundation -framework Metal bench/nano_${n}43.m -o $out/$n; done
    take
    $out/tail src/metal/nano_draft.metal bench/nano_mtp.metal bench/nano_fast43.metal
    $out/dmqa src/metal/nano.metal bench/nano_fast43.metal
    $out/wide src/metal/nano.metal bench/nano_fast43.metal
    exit
fi
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_FAST43_BASE:-8b1f16f} src bench tools docs Makefile | tar -x -C $out/$t; done
cp bench/nano_fast43* $out/tree/bench/
( cd $out/tree; GIT_CEILING_DIRECTORIES=$out git apply $repo/bench/nano_fast43.patch )
eval "$(sed -n '/^model=/,/^native=/p' bench/nano_prepare41.sh)"
base+=(NANO_PREPARE=1 NANO_CHECKPOINT=1)
cd $out/tree
if [[ $what == (build|ab) ]]; then
    make -s nano-mtp-wire
    [[ $what == build ]] || exec env -i $base $HOME/.omlx-venv/bin/python -B bench/nano_fast43_ab.py build/nano-mtp-wire $out $shards "$@"
    echo $out/tree/build/nano-mtp-wire
    exit
fi
eval "$(sed -n "/^python3 - \$out\/input/,/^P\$/p" $repo/bench/nano_prepare41.sh)"
# And two that start long enough for the target's five steps.
python3 - $out/input <<'P'
import struct,sys
with open(sys.argv[1],'ab') as f:
  for ids,n in ((range(20000,27000),200),(range(20000,29000),90)): # the second: too short a budget for a draft
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,1,.005,1,1,0,64)+struct.pack(f'<{len(ids)}I',*(i|0x80000000 for i in ids)))
P
take
# Bindings of an earlier dispatch are not listed; tiny buffers are written out.
for t in old tree; do python3 - $out/$t/bench/nano_mtp_only_test.m <<'P'
import sys
f=sys.argv[1];s=open(f).read()
for a,b in ((' withRange:(NSRange)r { for',' withRange:(NSRange)r { if(!r.location) memset(bound,0,sizeof bound);for'),
            ('        unsigned char d[CC_SHA256_DIGEST_LENGTH];','        if(b->length==8){fprintf(trace,"data %s ",where(b,0));for(int k=0;k<8;k++) fprintf(trace,"%02x",(unsigned char)b->contents[k]);fputs("\\n",trace);continue;}\n        unsigned char d[CC_SHA256_DIGEST_LENGTH];')):
    assert s.count(a)==1,a;s=s.replace(a,b)
open(f,'w').write(s)
P
done
broken=(after five size row tops pair)
for n in $broken; do cp -R $out/tree $out/broken-$n; done
( cd $out
  sed -i '' 's/body?17:16/16/' broken-after/bench/nano_fast43.inc
  sed -i '' 's/at<n;at+=5/at<n;at+=6/' broken-five/bench/nano_fast43.inc
  sed -i '' 's/if(state) size\/=4;/if(state) size\/=2;/' broken-size/bench/nano_fast43.inc
  sed -i '' 's/part,m->args\[3\],m->args\[4\]/part,m->args[4],m->args[3]/' broken-row/bench/nano_fast43.inc
  sed -i '' 's/query?5:1/query?4:1/' broken-tops/bench/nano_fast43.inc
  sed -i '' 's/pairs\[2\*j+1\]/pairs[2*(j^1)+1]/' broken-pair/bench/nano_fast43.inc
  for n in $broken; do if cmp -s {tree,broken-$n}/bench/nano_fast43.inc; then echo "$n: not broken"; exit 1; fi; done )
jobs=();wait_all(){ local bad=0 j; for j in $jobs; do wait $j || bad=1; done; jobs=(); (( ! bad )) || exit 1; }
eval "$(sed -n '/^fake(){/,/^names=(/p' $repo/bench/nano_prepare41.sh | sed '$d')"
( fake old old ) & jobs+=$!
( fake tree tree ) & jobs+=$!
for n in $broken; do ( fake broken-$n $n ) & jobs+=$!; done
make -s nano-mtp-wire & jobs+=$!
( make -s nano-mtpbench && make -s nano ) & jobs+=$!
wait_all
run(){ local name=$1 test=$2; shift 2; env -i $base "$@" TRACE=$out/$name.trace $out/$test.test $shards < $out/input > $out/$name.out 2> $out/$name.err & jobs+=$!; }
run before old
run off tree
run on tree NANO_FAST43=7
run one tree NANO_FAST43=1
run two tree NANO_FAST43=2
run four tree NANO_FAST43=4
run ab tree NANO_FAST43=7 NANO_FAST43_AB=1
for n in $broken; do env -i $base NANO_FAST43=7 TRACE=$out/$n.trace $out/$n.test $shards < $out/input > $out/$n.out 2> $out/$n.err & done
wait_all
for n in off on one two four ab; do cmp $out/before.out $out/$n.out; done
cmp $out/before.trace $out/off.trace && echo "off: trace identical to the base"
grep -h '^fast43:' $out/{on,ab}.err
grep '^alive' $out/{before,on,ab}.err | sed 's#.*/##'
for n in on ab; do python3 bench/nano_fast43_trace.py $out/off.trace $out/$n.trace > $out/$n.check & jobs+=$!; done
for n in one two four; do python3 bench/nano_fast43_trace.py $out/off.trace $out/$n.trace --same > $out/$n.check & jobs+=$!; done
wait_all
for n in on ab one two four; do echo "$n: $(<$out/$n.check)"; done
wait
for n in $broken; do { python3 bench/nano_fast43_trace.py $out/off.trace $out/$n.trace > $out/$n.check 2>&1 && touch $out/$n.missed || true; } & done
wait
for n in $broken; do
    if [[ -e $out/$n.missed ]]; then echo "$n: NOT noticed"; exit 1; else echo "$n: noticed, $(tail -1 $out/$n.err | cut -c1-60) / $(tail -1 $out/$n.check | cut -c1-120)"; fi
done
