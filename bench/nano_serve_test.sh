#!/bin/zsh
# nano_serve differential test, CPU only. Build products stay in
# /tmp/nano-serve-build. NANO_SERVE_S tests another source file.
set -eu -o pipefail
here=${0:A:h}
asm=$here/../src/aarch64
out=${NANO_SERVE_OUT:-/tmp/nano-serve-build}
mkdir -p $out
clang -c -I$asm -D_nano_policy=_observedPolicy -D_nano_logf=_observedLogf ${NANO_SERVE_S:-$asm/nano_serve.S} -o $out/serve.o
# Real nano_policy, nano_prefix and nano_logf; the rest of their files is unused.
real=($asm/nano_{sample,draw,log,exp,ties,zip}.S)
clang -O2 -Wall -Wextra $here/nano_serve_test.c $out/serve.o $real -o $out/test & first=$!
clang -O1 -g -Wall -Wextra -fsanitize=address,undefined $here/nano_serve_test.c $out/serve.o $real -o $out/test-san
wait $first
jobs=()
for seed in 1 2 3 4; do $out/test $seed ${NANO_SERVE_SESSIONS:-4000} & jobs+=$!; done
$out/test-san 5 ${NANO_SERVE_SESSIONS:-1500} | sed 's/^/sanitizers, /' & jobs+=$!
for job in $jobs; do wait $job; done
