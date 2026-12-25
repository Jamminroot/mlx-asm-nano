"""Export actual TensorFold Nano draft subgraphs, inspect Core ML placement and time predictions."""
import argparse
import json
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil.mil import Builder as mb, types
from coremltools.models.compute_plan import MLComputePlan
from coremltools.optimize import coreml as opt


def weights(path):
    with path.open("rb") as f:
        table = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()

    def load(key):
        row = table[key + ".weight"]
        assert row["dtype"] == "BF16"
        raw = np.memmap(path, mode="r", dtype="<u2", shape=tuple(row["shape"]),
                        offset=base + row["data_offsets"][0])
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
    return load


def mlp_weights(args):
    load = weights(args.checkpoint)
    def sliced(key):
        w = load(f"layers.{args.layer}.mlp.{key}_proj")
        return np.ascontiguousarray(w[:, :args.width] if key == "down" else w[:args.width])
    return sliced


def context_graph(args):
    load = weights(args.checkpoint)
    kv = np.concatenate([load(f"layers.{i}.self_attn.{p}_proj")
                         for i in range(5) for p in ("k","v")])
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,15360,1,4), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def graph(x):
        z = mb.conv(x=x, weight=load("fc")[:,:,None,None])
        ms = mb.reduce_mean(x=mb.square(x=z), axes=[1], keep_dims=True)
        r = mb.rsqrt(x=ms, epsilon=np.float16(1e-6))
        norm = mb.mul(x=mb.mul(x=z, y=r), y=load("hidden_norm")[None,:,None,None])
        return mb.conv(x=norm, weight=kv[:,:,None,None])
    return graph


def mlp_graph(args):
    load = mlp_weights(args)
    def proj(x, key):
        return mb.conv(x=x, weight=load(key)[:, :, None, None])

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3072, 1, 16), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def graph(x):
        gate = proj(x, "gate")
        up = proj(x, "up")
        return proj(mb.mul(x=mb.silu(x=gate), y=up), "down")
    return graph


def export(args, path):
    graph = context_graph(args) if args.context else mlp_graph(args)
    model = ct.convert(graph, minimum_deployment_target=ct.target.macOS15,
                       convert_to="mlprogram", skip_model_load=True)
    if args.bits != 16:
        config = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype=f"int{args.bits}")
        model = opt.linear_quantize_weights(model, config=opt.OptimizationConfig(global_config=config))
    model.save(str(path))


def inspect(model, units):
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name == "const":
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        print(op.operator_name, type(usage.preferred_compute_device).__name__ if usage else "-")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path.home()/"models/nemochonk-nano/dflash2/model.safetensors")
    p.add_argument("--bits", type=int, choices=[16, 8, 4], default=16)
    p.add_argument("--layer", type=int, choices=range(5), default=0)
    p.add_argument("--width", type=int, choices=range(1024,12289,1024), default=12288)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--context", action="store_true")
    p.add_argument("--runs", type=int, default=100)
    args = p.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    suffix = "" if args.width == 12288 else f"-{args.width}"
    path = args.directory / f"mlp{args.layer}-{args.bits}{suffix}.mlpackage"
    if args.context:
        path = args.directory / f"context-{args.bits}.mlpackage"
    if not path.exists():
        export(args, path)
    units = ct.ComputeUnit.CPU_ONLY if args.cpu else ct.ComputeUnit.CPU_AND_NE
    model = ct.models.MLModel(str(path), compute_units=units)
    inspect(model, units)
    shape = (1,15360,1,4) if args.context else (1,3072,1,16)
    x = np.random.default_rng(42).normal(size=shape).astype(np.float16)
    times = []
    for i in range(10 + args.runs):
        t = time.perf_counter()
        out = next(iter(model.predict({"x": x}).values()))
        if i >= 10:
            times.append((time.perf_counter()-t)*1000)
    assert np.isfinite(out).all()
    print(path.name, units, "p50/p95 ms", np.percentile(times, [50,95]))
    if args.context:
        load = weights(args.checkpoint)
        z = load("fc").astype(np.float32) @ x[0,:,0].astype(np.float32)
        z *= load("hidden_norm")[:,None]/np.sqrt(np.mean(z*z,axis=0)+1e-6)
        ref = np.concatenate([load(f"layers.{i}.self_attn.{p}_proj").astype(np.float32) @ z
                              for i in range(5) for p in ("k","v")])
        print("relative L2 (synthetic input)", np.linalg.norm(out[0,:,0]-ref)/np.linalg.norm(ref))
        return
    w = mlp_weights(args)
    def linear(h, which):
        return w(which).astype(np.float32) @ h
    h = x[0,:,0].astype(np.float32)
    gate = linear(h, "gate")
    ref = linear(gate/(1+np.exp(-gate))*linear(h, "up"), "down")
    print("relative L2 (synthetic input)", np.linalg.norm(out[0,:,0]-ref)/np.linalg.norm(ref))


if __name__ == "__main__":
    main()
