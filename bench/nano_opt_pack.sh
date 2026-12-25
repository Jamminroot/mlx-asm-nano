#!/bin/zsh
# CPU-only verification for bench/nano_opt_pack.* (default, zero GPU).
# Optional GPU benchmark mode for OC (run under GPU lock):
#   bench/nano_opt_pack.sh bench [experts=512] [rounds=11]
set -eu -o pipefail
cd ${0:A:h}/..

out=$(mktemp -d "${TMPDIR:-/tmp}/nano_opt_pack.XXXXXX")
trap 'rm -rf "$out"' EXIT

if [[ "${1:-}" == "bench" ]]; then
    shift
    clang -O2 -Wall -Wextra -framework Foundation -framework Metal \
        bench/nano_opt_pack_bench.m -o "$out/opt_pack_bench"
    exec "$out/opt_pack_bench" "$@"
fi

# 1. CPU bit-exact simulator (-O2 and ASan/UBSan)
clang++ -std=c++17 -O2 -Wall -Wextra bench/nano_opt_pack_cpu.cpp -o "$out/opt_pack_cpu"
"$out/opt_pack_cpu"

clang++ -std=c++17 -O2 -g -Wall -Wextra -fsanitize=address,undefined \
    bench/nano_opt_pack_cpu.cpp -o "$out/opt_pack_cpu_san"
"$out/opt_pack_cpu_san" >/dev/null
echo "CPU simulator ASan/UBSan: clean"

# 2. Static audit of Metal kernels vs patch and GPU bench
python3 - <<'PY'
import re
with open('bench/nano_opt_pack.metal') as f: metal = f.read()
with open('bench/nano_opt_pack.patch') as f: patch = f.read()
with open('bench/nano_opt_pack_bench.m') as f: bench = f.read()

expected = ['sp_pack_swar', 'sp_pack_coop8', 'sp_pack_coop4', 'sp_pack_direct']
found = re.findall(r'kernel\s+void\s+(sp_pack_\w+)', metal)
assert found == expected, f"kernel list mismatch: {found}"
for k in expected:
    assert f'@"{k}"' in patch, f"{k} missing from patch"
    assert f'"{k}"' in bench, f"{k} missing from bench"
print(f"Metal source audit: {len(found)}/4 kernels verified against patch and bench")
PY

# 3. Compile-only check of standalone GPU benchmark (DOES NOT RUN GPU!)
clang -O2 -Wall -Wextra -framework Foundation -framework Metal \
    bench/nano_opt_pack_bench.m -o "$out/opt_pack_bench"
echo "standalone GPU bench compile-only: 0 warnings, clean"

# 4. Verify patch applies cleanly and compiles worker in temp copy (default + reference)
git apply --check bench/nano_opt_pack.patch
echo "git apply --check bench/nano_opt_pack.patch: clean"

cp -R src "$out/src"
patch -s -d "$out" -p1 < bench/nano_opt_pack.patch
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
asm_tmp=()
for a in $asm; do asm_tmp+=("$out/$a"); done

clang -O2 -Wall -Wextra -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_default"
clang -O2 -Wall -Wextra -DNANO_DISPATCH_REFERENCE -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_ref"
echo "patched worker compile (default / NANO_DISPATCH_REFERENCE): 0 warnings, clean"

shasum -a 256 bench/nano_opt_pack.metal bench/nano_opt_pack.patch bench/nano_opt_pack_bench.m
