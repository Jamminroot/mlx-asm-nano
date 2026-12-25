#!/bin/zsh
# Independent CPU-only differential verification harness for Nano recurrent-state
# checkpoints (bench/nano_checkpoint41*) on base 42ec6a9.
#
# Works in a private git-archive copy: no edits to repo/index, no GPU, no lock,
# zero weight-page reads from real GGUF shards.
#
# Usage:
#   zsh bench/nano_checkpointcheck41.sh                   # auto-tests bench/nano_checkpoint41.patch (or --worktree if working tree has checkpoint hooks)
#   zsh bench/nano_checkpointcheck41.sh --worktree        # copy current working tree's src/+bench/ into private tmpdir and compare vs clean base_rev
#   zsh bench/nano_checkpointcheck41.sh --baseline-only   # test unpatched base_rev only
#   zsh bench/nano_checkpointcheck41.sh --patch <p> --env KEY=1 --off KEY=0 [--strict-blocks] [--expect-hits] [--long-draft]
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo

patch_file=""
ckpt_env=""
off_env=""
baseline_only=0
use_worktree=0
extra_args=()

while (( $# > 0 )); do
    case "$1" in
        --patch) patch_file=$2; shift 2 ;;
        --env) ckpt_env=$2; shift 2 ;;
        --off) off_env=$2; shift 2 ;;
        --baseline-only) baseline_only=1; shift ;;
        --worktree) use_worktree=1; shift ;;
        --strict-blocks|--expect-hits|--long-draft) extra_args+=("$1"); shift ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if (( ! baseline_only && ! use_worktree )) && [[ -z $patch_file ]]; then
    if grep -q 'nano_checkpoint_begin' src/aarch64/nano_serve.S 2>/dev/null; then
        use_worktree=1
    elif [[ -f $repo/bench/nano_checkpoint41.patch ]]; then
        patch_file=bench/nano_checkpoint41.patch
    fi
fi
if (( use_worktree )) || [[ -n $patch_file ]]; then
    ckpt_env=${ckpt_env:-NANO_CHECKPOINT=1}
    off_env=${off_env:-NANO_CHECKPOINT=0}
    extra_args+=(--strict-blocks --expect-hits)
fi

out=${NANO_CKPTCHECK41_OUT:-$(mktemp -d /tmp/nano-ckptcheck41.XXXXXX)}
trap '[[ -n ${NANO_CKPTCHECK41_KEEP:-} ]] || rm -rf "$out"' EXIT
mkdir -p $out

base_rev=${NANO_CKPTCHECK41_BASE:-f7f5fe4}
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
native=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP -DNANO_VHEAD_FAKE -framework Foundation -framework Metal)

build_sim() {
    local dir=$1 bin=$2 mode=$3
    mkdir -p "$dir"
    git -c core.autocrlf=false archive "$base_rev" src bench tools Makefile | tar -x -C "$dir"
    if [[ $mode == worktree ]]; then
        cp -f src/aarch64/nano_serve.S src/aarch64/nano_generate.S "$dir/src/aarch64/"
        cp -f src/metal/nano.m "$dir/src/metal/"
        cp -f bench/nano_checkpoint41* "$dir/bench/" 2>/dev/null || true
    elif [[ -n $mode ]]; then
        cp bench/nano_checkpoint41* "$dir/bench/" 2>/dev/null || true
        ( cd "$dir" && GIT_CEILING_DIRECTORIES=$out git apply "$repo/$mode" )
    fi
    (
        cd "$dir"
        # Hook fakeDevice, disable reserveModel, redirect nano_serve's bl _nano_control -> _sim_nano_control
        sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' \
                  -e 's/^        reserveModel();/        (void)reserveModel;/' \
                  -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);\
/' src/metal/nano.m
        grep -c 'fakeDevice()\|(void)reserveModel;' src/metal/nano.m | grep -qx 2
        sed -i '' -e 's/bl _nano_control/bl _sim_nano_control/g' src/aarch64/nano_serve.S
        grep -c 'bl _sim_nano_control' src/aarch64/nano_serve.S | grep -qx 2
        cp "$repo/bench/nano_checkpointcheck41_sim.m" bench/
        clang -O2 -Wall -Wextra -Wno-unused-function "${native[@]}" \
            bench/nano_checkpointcheck41_sim.m $(make -s nano-mtp-sources) -o "$bin"
    )
}

echo "=== Building stateful fake-Metal baseline ($base_rev) ==="
build_sim $out/base $out/sim_base ""

target_bin=$out/sim_base
py_args=(--binary "$target_bin" --shards "${shards[@]}")

if (( use_worktree )); then
    echo "=== Building stateful fake-Metal worktree copy (checkpoint on $base_rev) ==="
    build_sim $out/tree $out/sim_tree worktree
    target_bin=$out/sim_tree
    py_args=(--binary "$target_bin" --baseline-binary "$out/sim_base" --shards "${shards[@]}")
    [[ -n $ckpt_env ]] && py_args+=(--checkpoint-env "$ckpt_env")
    [[ -n $off_env ]] && py_args+=(--off-env "$off_env")
elif [[ -n $patch_file ]]; then
    echo "=== Building stateful fake-Metal patched ($patch_file) ==="
    build_sim $out/tree $out/sim_tree "$patch_file"
    target_bin=$out/sim_tree
    py_args=(--binary "$target_bin" --baseline-binary "$out/sim_base" --shards "${shards[@]}")
    [[ -n $ckpt_env ]] && py_args+=(--checkpoint-env "$ckpt_env")
    [[ -n $off_env ]] && py_args+=(--off-env "$off_env")
fi

python3 $repo/bench/nano_checkpointcheck41.py "${py_args[@]}" "${extra_args[@]}"
