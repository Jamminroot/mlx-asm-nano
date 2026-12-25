#!/bin/bash
set -eu
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cc -O2 -Wall -c nano_procguard.c -o "$d/abi.o"
rustc --edition 2021 -O nano_procguard.rs -C link-arg="$d/abi.o" -o "$d/guard"
"$d/guard" "${1:-50}"
