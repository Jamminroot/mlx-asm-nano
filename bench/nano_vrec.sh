#!/bin/zsh
set -eu -o pipefail
cd ${0:A:h}/..
out=$(mktemp -d "$TMPDIR/nano-vrec.XXXXXX")
trap 'rm -rf "$out"' EXIT
git -c core.autocrlf=false archive 6e75323 src bench Makefile | tar -xf - -C "$out"
name=${1:-nano_vrec}
cp bench/$name.inc "$out/bench/nano_vrec.inc"
cat bench/$name.metal >> "$out/src/metal/nano.metal"
(
cd "$out"
sed -i '' '/bl _nano_generate/i\
    bl _vrSelect\
    mov x0,x19
' src/aarch64/nano_serve.S
sed -i '' '/static int serveNative(void){/i\
#include "../../bench/nano_vrec.inc"
/static int serveNative(void){/a\
    vrInit();
/if(testTree || (argc==2 .*checkState/i\
        if(testTree){ vrCheck(); return 0; }
' src/metal/nano.m
if [[ $name == nano_vdense ]]; then
    sed -i '' -e 's/    vrInit();/    require(screen.n>0,"screen");/' -e '/if(testTree){ vrCheck(); return 0; }/d' -e '/    initMtpHost();/a\
    vdInit();
' src/metal/nano.m
fi
make -s nano-mtp-wire
)
cp "$out/build/nano-mtp-wire" build/${name/_/-}
