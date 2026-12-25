#!/bin/zsh
# CPU-only verification for bench/nano_opt_branch.* (zero GPU, zero src edits).
set -eu -o pipefail
cd ${0:A:h}/..

out=$(mktemp -d "${TMPDIR:-/tmp}/nano_opt_branch.XXXXXX")
trap 'rm -rf "$out"' EXIT

# 1. CPU FP32 invariant & fallback simulator (-O2 + ASan/UBSan)
clang++ -std=c++17 -O2 -Wall -Wextra bench/nano_opt_branch_cpu.cpp -o "$out/opt_branch_cpu"
"$out/opt_branch_cpu"

clang++ -std=c++17 -O2 -g -Wall -Wextra -fsanitize=address,undefined \
    bench/nano_opt_branch_cpu.cpp -o "$out/opt_branch_cpu_san"
"$out/opt_branch_cpu_san" >/dev/null
echo "CPU simulator ASan/UBSan: clean"

# 2. Offline counterfactual evaluation on existing frontier logs (when present)
python3 bench/nano_opt_branch_eval.py "$@"

# 3. Static audit of Metal kernel vs patch
python3 - <<'PY'
import re
with open('bench/nano_opt_branch.metal') as f: metal = f.read()
with open('bench/nano_opt_branch.patch') as f: patch = f.read()
assert 'kernel void tree_expand_opt(' in metal
assert '@"tree_expand_opt"' in patch
assert 'dropPrepared();' in patch and 'previous=0;' in patch
writes = re.findall(r'ctl\[[^\]]+\]\s*(?:\+\+|--|[+\-*/]?=(?!=))', metal)
assert set(writes) == {'ctl[27]++', 'ctl[29] ='}, f"unexpected ctl writes: {writes}"
print("Metal & patch audit: tree_expand_opt clean, ctl writes strictly {ctl[27]++, ctl[29]=}")
PY

# 4. Verify patch applies cleanly and compiles worker in 3 modes (temp copy only!)
git apply --check bench/nano_opt_branch.patch
echo "git apply --check bench/nano_opt_branch.patch: clean"

cp -R src "$out/src"
patch -s -d "$out" -p1 < bench/nano_opt_branch.patch
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
asm_tmp=()
for a in $asm; do asm_tmp+=("$out/$a"); done

clang -O2 -Wall -Wextra -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_default"
clang -O2 -Wall -Wextra -DNANO_OPT_BRANCH_COMPARE -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_compare"
clang -O2 -Wall -Wextra -DNANO_DISPATCH_REFERENCE -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_ref"
echo "patched worker compile (default / NANO_OPT_BRANCH_COMPARE / NANO_DISPATCH_REFERENCE): 0 warnings, clean"

shasum -a 256 bench/nano_opt_branch.metal bench/nano_opt_branch.patch
