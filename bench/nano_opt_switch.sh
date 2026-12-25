#!/bin/zsh
# Faster model switching in tools/nano-server: mock test only. Reverses
# nano_opt_switch.patch on the baseline copy only; loads no model,
# uses only ephemeral ports. The real sources are not modified.
set -eu -o pipefail
repo=${0:A:h}/..
out=${NANO_OPT_SWITCH_OUT:-/tmp/nano-opt-switch/work}
export CARGO_TARGET_DIR=$out/target
python=$HOME/.omlx-venv/bin/python
mkdir -p $out/bin
prepare() { # name: fresh copy with the host probes and port redirected
    mkdir -p $out/$1/tools/nano-server/src
    cp $repo/tools/nano-server/Cargo.toml $repo/tools/nano-server/Cargo.lock $out/$1/tools/nano-server/
    cp $repo/tools/nano-server/src/*.rs $out/$1/tools/nano-server/src/
    cp $repo/tools/studio.html $repo/tools/nano.jinja $repo/tools/*.py $out/$1/tools/
    if [[ $1 == old ]]; then
        git -C "$repo" show ffbfb61:tools/nano-server/src/engine.rs > "$out/$1/tools/nano-server/src/engine.rs"
        patch -s -R -d $out/$1 -p1 < $repo/bench/nano_opt_switch.patch
    fi
}
redirect() {
    $python - $out/$1/tools/nano-server/src/engine.rs <<'P'
import sys
p=sys.argv[1]; s=open(p).read()
def put(a,b,n=1):
    global s
    assert s.count(a)==n,(a,s.count(a))
    s=s.replace(a,b)
put('const LOCAL: &str = "http://127.0.0.1:18097";','''fn var(k:&str)->String{env::var(k).unwrap()}''')
put('{LOCAL}','http://127.0.0.1:{}',2)
put('/v1/models"))','/v1/models", var("SWITCH_PORT")))')
put('{path}"))','{path}", var("SWITCH_PORT")))')
put('"127.0.0.1:18097"','format!("127.0.0.1:{}", var("SWITCH_PORT"))')
if 'IOPMGetThermalWarningLevel' in s:
    put('unsafe { IOPMGetThermalWarningLevel(&mut level) }','''{
        let _ = &mut level;
        match std::fs::read_to_string(var("SWITCH_BOX")+"/box/therm") {
            Ok(t) if t.contains("No thermal warning") => 0xe00002f0_u32 as i32,
            Ok(_) => 0,
            Err(_) => -1,
        }
    }''')
else:
    put('"/usr/bin/pmset"','(var("SWITCH_BOX")+"/pmset").leak()')
put('"/bin/ps"','(var("SWITCH_BOX")+"/ps").leak()')
put('    if rc != 0','''    pressure = std::fs::read_to_string(var("SWITCH_BOX")+"/box/pressure")?.parse().unwrap();
    if rc != 0''')
open(p,'w').write(s)
P
}
build() {
    cargo build -q --offline --locked --manifest-path $out/$1/tools/nano-server/Cargo.toml
    cp $out/target/debug/nano-server $out/bin/$1
}
prepare new
cargo test -q --offline --locked --manifest-path $out/new/tools/nano-server/Cargo.toml 2>&1 | tail -4
prepare old
for v in old new; do redirect $v; build $v; done
# exits non-zero on any failed case
for v in old new; do print -n "$v: "; $python $repo/bench/nano_opt_switch_test.py --guards $out/bin/$v; done
[[ ${NANO_GUARDS_ONLY:-0} == 1 ]] && exit 0

# Each mutant drops one guard; the test must notice.
mutants=(
    'pressure != 1@@pressure > 9'
    'status != 0xe00002f0_u32 as i32@@status == -1'
    '8 * 1024 * 1024@@u64::MAX - 1'
    'unwrap_or(u64::MAX)@@unwrap_or(0)'
    'Some("mlx-asm" |@@Some("x" |'
    '"mlx-asm-nano" | "llama@@"y" | "llama'
    '"llama-server")@@"z")'
    'safe(None).await?;@@'
    'safe(Some(pid)).await?;@@'
    'self.stop().await;
        safe(None)@@safe(None)'
    'timeout(Duration::from_secs(180), self.launch(old)).await@@Ok::<Result<()>, ()>(Ok(()))'
    'drop(tokio::net::TcpListener::bind(format!("127.0.0.1:{}", var("SWITCH_PORT"))).await?)@@'
    'x["id"] == QWEN@@x["id"] != 0'
    '_ = child.wait() => return Err(io::Error::other("Qwen exited")),@@'
    'let _ = child.kill().await;@@std::mem::forget(self.child.take());'
)
n=0
for m in $mutants; do
    prepare mutant; redirect mutant
    $python - $out/mutant/tools/nano-server/src/engine.rs "${m%%@@*}" "${m##*@@}" <<'P'
import sys
p,a,b=sys.argv[1:]; s=open(p).read()
assert s.count(a)==1,(a,s.count(a))
open(p,'w').write(s.replace(a,b))
P
    build mutant 2>$out/mutant.log || { cat $out/mutant.log; print "mutant does not build: $m"; exit 1; }
    cp $out/bin/mutant $out/bin/mutant-$((++n))
done
caught=0
for ((i=1;i<=n;i+=5)); do # five at a time; each waits for the 15 s kill case
    jobs=()
    for ((j=i;j<i+5&&j<=n;j++)); do
        $python $repo/bench/nano_opt_switch_test.py --guards $out/bin/mutant-$j >$out/mutant-$j.log 2>&1 & jobs+=$!
    done
    for ((j=i;j<i+5&&j<=n;j++)); do
        if wait $jobs[j-i+1]; then print "SURVIVED: $mutants[j]"
        else (( ++caught )); print "  ${mutants[j]%%@@*}: $(tail -1 $out/mutant-$j.log | cut -c1-110)"; fi
    done
done
print "mutants caught: $caught/$#mutants"
(( caught == $#mutants ))
$python $repo/bench/nano_opt_switch_test.py $out/bin/old $out/bin/new
