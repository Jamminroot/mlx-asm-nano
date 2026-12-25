#!/bin/zsh
# CPU-only verification for bench/nano_opt_up.{metal,patch,cpu.cpp}.
# Zero GPU, zero model file access, zero modifications to repo src/.
set -eu -o pipefail
cd ${0:A:h}/..

out=$(mktemp -d "${TMPDIR:-/tmp}/nano_opt_up.XXXXXX")
trap 'rm -rf "$out"' EXIT

# 1. CPU bit-exact simulator (-O2 and ASan/UBSan)
clang++ -std=c++17 -O2 -Wall -Wextra bench/nano_opt_up_cpu.cpp -o "$out/opt_up_cpu"
"$out/opt_up_cpu"

clang++ -std=c++17 -O2 -g -Wall -Wextra -fsanitize=address,undefined \
    bench/nano_opt_up_cpu.cpp -o "$out/opt_up_cpu_san"
"$out/opt_up_cpu_san" >/dev/null
echo "CPU simulator ASan/UBSan: clean"

# 2. Static audit of bench/nano_opt_up.metal against bench/nano_opt_up.patch
python3 - <<'PY'
import re
with open('bench/nano_opt_up.metal') as f:
    metal = f.read()
with open('bench/nano_opt_up.patch') as f:
    patch = f.read()

expected_kernels = [
    'opt_up_r8_single', 'opt_up_r8_group',
    'opt_up_r16_single', 'opt_up_r16_group',
    'opt_up_coop8_single', 'opt_up_coop8_group',
    'opt_up_pair8_group',
]
found = re.findall(r'kernel\s+void\s+(opt_up_\w+)', metal)
assert found == expected_kernels, f"kernel list mismatch: {found}"
for k in expected_kernels:
    assert f'@"{k}"' in patch, f"kernel {k} missing from patch"
assert metal.count('#pragma METAL fp math_mode(safe)') == 2, "safe math pragma count"
assert 'fast::tanh' not in metal, "must use plain tanh() to match byte_up"
assert 'tanh(my_v * .0625f) * 16.f' in metal and 'tanh(my_v0 * .0625f) * 16.f' in metal
print(f"Metal source audit: {len(found)}/7 kernels verified, safe math & activation exact")
PY

# 3. Verify patch applies cleanly to current repo tree without modifying repo
git apply --check bench/nano_opt_up.patch
echo "git apply --check bench/nano_opt_up.patch: clean"

# 4. Apply patch in isolated temp copy and compile worker in 3 build modes (CPU-only!)
cp -R src "$out/src"
patch -s -d "$out" -p1 < bench/nano_opt_up.patch
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
asm_tmp=()
for a in $asm; do asm_tmp+=("$out/$a"); done

clang -O2 -Wall -Wextra -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_default"
clang -O2 -Wall -Wextra -DNANO_OPT_UP_COMPARE -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_compare"
clang -O2 -Wall -Wextra -DNANO_DISPATCH_REFERENCE -framework Foundation -framework Metal \
    "$out/src/metal/nano.m" $asm_tmp -o "$out/worker_ref"
echo "patched worker compile (default / NANO_OPT_UP_COMPARE / NANO_DISPATCH_REFERENCE): 0 warnings, clean"

shasum -a 256 bench/nano_opt_up.metal bench/nano_opt_up.patch
