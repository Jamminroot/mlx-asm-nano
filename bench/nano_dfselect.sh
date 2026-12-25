#!/bin/zsh
# nano_dfselect differential test and timing, CPU only.
set -eu -o pipefail
here=${0:A:h}
model=${1:-$HOME/models/nemochonk-nano/dflash2/model.safetensors}
source=$here/../src/metal/nano_draft.inc
out=$(mktemp -d /tmp/nano-dfselect.XXXXXX)
trap 'rm -f "$out"/*; rmdir "$out"' EXIT
full=$(sed -n 's/.*DRAFT_VOCAB=\([0-9]*\).*/\1/p' $source)
offsets=($(python3 -I -c 'import json,struct,sys
f=open(sys.argv[1],"rb");n,=struct.unpack("<Q",f.read(8));h=json.loads(f.read(n))
for k in ("predecessor","successor"):
    t=h[f"candidate_selector.{k}_codebook"];assert t["dtype"]=="BF16" and t["shape"]==[262144,256];print(8+n+t["data_offsets"][0])' $model))
clang -O3 -Wall -Wextra -DFULL=$full $here/nano_dfselect.c $here/../src/aarch64/nano_dfselect.S -o $out/test
parts=5
$out/test $model $offsets 0 $parts   # timing first, alone
jobs=()
for ((i=1;i<parts;i++)); do $out/test $model $offsets $i $parts & jobs+=$!; done
for job in $jobs; do wait $job; done
