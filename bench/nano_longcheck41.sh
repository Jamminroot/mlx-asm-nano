#!/bin/zsh
# Independent CPU-only audit & negative test suite for bench/nano_long41.metal.
# Works in a private copy (git archive, no edits to repo/index, no GPU, no lock).
#
# Usage:
#   zsh bench/nano_longcheck41.sh
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo

out=${NANO_LONGCHECK41_OUT:-$(mktemp -d /tmp/nano-longcheck41.XXXXXX)}
trap '[[ -n ${NANO_LONGCHECK41_KEEP:-} ]] || rm -rf "$out"' EXIT
mkdir -p $out/tree $out/main

git -c core.autocrlf=false archive ${NANO_LONGCHECK41_BASE:-7c08df1} src bench tools Makefile | tar -x -C $out/tree
cp bench/nano_long41* bench/nano_opt_down_cpu.cpp $out/tree/bench/
( cd $out/tree && GIT_CEILING_DIRECTORIES=$out git apply $repo/bench/nano_long41.patch )

echo "=== Build check (private copy, CPU-only) ==="
( cd $out/tree && make -s nano-mtp-wire )
echo "  nano-mtp-wire: built cleanly"

sed '/^\/\/ Metal as C++\./,$d' $out/tree/bench/nano_opt_down_cpu.cpp > $out/emulator.h

build_kernels() {
    local metal=$1 dst=$2
    {
        sed -n '/^kernel void index_weights/,/^}/p;/^inline uint causalEnd/,/^}/p;/^inline uint physicalKey/,/^}/p;/^kernel void index_score/,/^}/p;/^kernel void index_top/,/^}/p' $out/tree/src/metal/nano.metal
        sed -e '/^\/\/ CTX\/64 x ceil/,/^}/d' -e '/^inline void long_radix/,/{$/s/threadgroup //g' "$metal"
    } > "$dst"
}

compile_bin() {
    local incdir=$1 bin=$2
    clang++ -std=c++20 -O2 -Wno-unknown-pragmas -Wno-unknown-attributes -Wno-unused -Wno-deprecated-anon-enum-enum-conversion \
        -I$out -I"$incdir" $repo/bench/nano_longcheck41.cpp -o "$bin"
}

target_metal=$out/tree/bench/nano_long41.metal
build_kernels "$target_metal" $out/main/kernels.h
compile_bin $out/main $out/check_main

echo "=== Suites A/B/C/D (4 seeds, all simd_sum orders 0..3) ==="
main_rc=0
for seed in 1 2 3 4; do
    echo "--- seed $seed ---"
    $out/check_main $seed || main_rc=$?
done

echo "=== [Suite E] Negative control mutants (must all be CAUGHT) ==="
mut_pass=0
mut_total=8

run_mutant() {
    local name=$1 flag=$2 py=$3
    local mdir=$out/mut_$name
    mkdir -p "$mdir"
    cp "$target_metal" "$mdir/m.metal"
    python3 - "$mdir/m.metal" <<PY
import sys
p = sys.argv[1]
s = open(p, newline='').read().replace('\r\n', '\n')
$py
open(p, 'w').write(s)
PY
    build_kernels "$mdir/m.metal" "$mdir/kernels.h"
    compile_bin "$mdir" "$mdir/bin"
    if "$mdir/bin" $flag 1 >/dev/null 2>&1; then
        echo "  [MUTANT MISSED!] $name"
    else
        echo "  [MUTANT CAUGHT]  $name"
        mut_pass=$((mut_pass + 1))
    fi
}

run_mutant M1_half_error         --no-d      'assert "2.f*rows[t].error" in s; s = s.replace("2.f*rows[t].error", "1.f*rows[t].error", 1)'
run_mutant M2_in_ge_bin          --no-d      'assert "long_bin(v-error,low,scale)>bin" in s; s = s.replace("long_bin(v-error,low,scale)>bin", "long_bin(v-error,low,scale)>=bin", 1)'
run_mutant M3_maybe_gt           --no-d      'assert "long_bin(v+error,low,scale)>=bin" in s; s = s.replace("long_bin(v+error,low,scale)>=bin", "long_bin(v+error,low,scale)>bin", 1)'
run_mutant M4_tie_order          --no-d      'assert "open[m]<j" in s; s = s.replace("open[m]<j", "m<k", 1)'
run_mutant M5_open_cap           --no-d      'assert "maybe>LONG_OPEN" in s; s = s.replace("maybe>LONG_OPEN", "maybe>LONG_OPEN+1", 1)'
run_mutant M6_drop_odd           --only-d4   'assert "odd|=!long_finite(v);" in s; s = s.replace("odd|=!long_finite(v);", "odd|=0u;", 1)'
run_mutant M7_drop_scaled_window --only-d123 'old1="bool bad=(as_type<uint>(top)<<1) && !long_window(top,60);"; old2="broken|=(as_type<uint>(weight[k])<<1) && !long_window(scaled[k],60);"; assert old1 in s and old2 in s; s = s.replace(old1, "bool bad=!(e>=40 && e<=230) && top!=0.f;", 1).replace(old2, "", 1)'
run_mutant M8_drop_error_window  --only-d56  'old="|| ((as_type<uint>(max(abs(low),abs(high)))>>23)&255u)>227u || !long_window(error,100) || !(error<high-low)"; old_nl="||\n        ((as_type<uint>(max(abs(low),abs(high)))>>23)&255u)>227u || !long_window(error,100) || !(error<high-low)"; assert old_nl in s; s = s.replace(old_nl, "", 1)'

echo "Mutants caught: $mut_pass/$mut_total"
(( mut_pass == mut_total )) || { echo "Mutation check failed!" >&2; exit 1; }

exit $main_rc
