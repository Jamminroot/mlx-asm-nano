#!/bin/zsh
# NANO_PREPARE at 2048, at 65536 and under cancellation, real NAS1 requests.
#   gpu   [--parts sweep,short,cancel,end]   stop the service first; takes the GPU lock
#   fake  the same requests on a fake device, and two broken builds that must fail
# Tests the frozen files of nano_prepare41.sh on f4aafd0, checked by hash.
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo
what=${1:-}; shift || true
[[ $what == (gpu|fake) ]] || { sed -n '2,5p' bench/nano_prepare41_edge.sh; exit 2; }
shasum -a 256 -c --quiet <<'S'
e9b0bcc3e76d48235f73a25e50127248ff423c53e55eda8ce52754d567751cb1  bench/nano_prepare41.inc
5728a3f241ad02ec3fd34b3075d55a20aef4f26eba0109c039f4933ff73620fb  bench/nano_prepare41.patch
727b19029142d39de0c80d6f075c5f92b0e7ad120355f9edd33301873c9dc97a  bench/nano_prepare41.sh
S
out=${NANO_PREPARE41_OUT:-$(mktemp -d /tmp/nano-prepare41-edge.XXXXXX)}
frozen=$repo/bench/nano_prepare41.sh
NANO_PREPARE41_BASE=f4aafd0 NANO_PREPARE41_OUT=$out $frozen build
model=$HOME/models/nemochonk-nano
eval "$(sed -n -e '/^shards=(/p' -e '/^base=(/,/)$/p' -e '/^native=(/p' $frozen)"
python=$HOME/.omlx-venv/bin/python
edge=($python -B $repo/bench/nano_prepare41_edge.py)
lock=/tmp/qwen4-gpu.lock
mkdir $lock || { echo "GPU lock is taken"; exit 1; }
trap 'rmdir $lock' EXIT
if [[ $what == gpu ]]; then
    pmset -g batt | grep -q 'AC Power' || { echo "not on AC power"; exit 1; }
    [[ $(sysctl -n kern.memorystatus_vm_pressure_level) == 1 ]] || { echo "memory pressure"; exit 1; }
    rc=0; env -i $base $edge $out/tree/build/nano-mtp-wire $out $shards "$@" || rc=$?
    echo "logs in $out"
    exit $rc
fi
eval "$(sed -n '/^fake(){/,/^names=(/p' $frozen | sed '$d')"
jobs=()
for n in tree tree-side tree-short; do ( fake tree $n ) & jobs+=$!; done
for j in $jobs; do wait $j; done
jobs=()
go(){ mkdir -p $out/run-$1; env -i $base TRACE=/dev/null $edge $out/$1.test $out/run-$1 $shards --fake --parts $2 > $out/run-$1/$2.txt 2>&1; }
( go tree sweep,short,cancel ) & jobs+=$!
( go tree end ) & jobs+=$!
( ! go tree-side sweep ) & jobs+=$!
( ! go tree-short sweep ) & jobs+=$!
bad=0; for j in $jobs; do wait $j || bad=1; done
tail -n 5 $out/run-*/*.txt
exit $bad
