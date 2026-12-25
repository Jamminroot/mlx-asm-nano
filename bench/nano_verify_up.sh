#!/bin/zsh
# Build and run the verifier up bench; arguments: TRACE SHARD1 SHARD2 [layers]. Holds the shared GPU lock.
set -eu
cd "${0:A:h}/.."
out=$(mktemp -d /tmp/nano-verify-up.XXXXXX)
clang -O3 -Wall -Wextra -framework Foundation -framework Metal \
    bench/nano_verify_up.m $(make -s nano-asm-sources) -o $out/test
if ! mkdir /tmp/qwen4-gpu.lock 2>/dev/null; then echo "GPU busy" >&2; exit 75; fi
trap 'rmdir /tmp/qwen4-gpu.lock' EXIT
trap 'exit 130' INT TERM
if lsof -nP -iTCP:8097 -sTCP:ESTABLISHED >/dev/null 2>&1; then echo "8097 in use" >&2; exit 75; fi
$out/test "$@"
