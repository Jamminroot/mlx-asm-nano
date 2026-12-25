#!/bin/zsh
# Private NAS1 worker: compare 8k and 64k draft ceilings within one process.
set -eu -o pipefail
cd ${0:A:h}/..
out=$(mktemp -d "$TMPDIR/opencode/ctxmtp.XXXXXX")
trap 'rm -rf "$out"' EXIT
git -c core.autocrlf=false archive 42ec6a9 src bench Makefile | tar -xf - -C "$out"
python3 - "$out" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1])
for name,reg,n in [('generate','w22',2),('serve','w24',1),('runtime','w9',1),('mtp_host','w9',1),('sample','w3',1)]:
    f=root/f'src/aarch64/nano_{name}.S'
    s=f.read_text()
    old=f'cmp {reg},'+('#2,lsl #12' if name=='sample' else '#8192')
    assert s.count(old)==n
    s=s.replace(old,f'''adrp x16,_ctxLimit@PAGE
    ldr w16,[x16,_ctxLimit@PAGEOFF]
    cmp {reg},w16''')
    if name=='serve':
        s=s.replace('Lserve_policy:', '''Lserve_policy:
    bl _ctxSelect''')
    f.write_text(s)
f=root/'src/metal/nano.m'
with f.open('a') as out:
    out.write('''
unsigned ctxLimit=8192;
void ctxSelect(void){
    static unsigned trial;
    unsigned i=trial++;
    ctxLimit=(i && ((0x96u>>((i-1)&7))&1))?65536:8192;
    fprintf(stderr,"ceiling %u\\n",ctxLimit);
}
''')
PY
make -s -C "$out" nano-mtp-wire
mkdir -p build
cp "$out/build/nano-mtp-wire" build/nano-ctxmtp
