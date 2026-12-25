"""Can the Neural Engine help the online MTP fork (mode 957)? No GPU use.

  ceiling TRACE.log   bound from recorded fork_trace cycles (any Python)
  probe DIR           Core ML latency, placement and error of the dense half of
                      one MTP step with the real block 40 weights (coremltools)

The only MTP work that can overlap the verifier is a draft for the NEXT cycle,
made before its root token and hidden state exist. It must guess the root and
follow the MTP's own hidden state, one step staler than the GPU draft it
replaces. `ceiling` prices exactly that. `probe` leaves out attention over the
KV cache, the ten routed MXFP4 experts and the output head: no ANE equivalent
with dynamic expert indices, so they would stay on the CPU.
"""
import argparse
import re
import time
from collections import Counter
from pathlib import Path

MODEL = Path.home() / 'models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'


def ceiling(args):
    rows = [x.split()[1:] for x in open(args.trace) if x.startswith('fork_trace ')]
    assert len(rows) > 500, 'too few cycles'
    n = len(rows)
    emitted = Counter(int(r[3]) for r in rows)
    assert set(emitted) <= {1, 2, 3}, emitted
    p1, p2 = (emitted[2] + emitted[3]) / n, emitted[3] / n
    # Next root equals the best proposal that was not in the tree: the third
    # candidate at the depth where the path ended (rows 0 and 1 only).
    third = 0
    for r in rows:
        k, draws, proposed = int(r[3]), r[4:8], {r[8], r[10], r[23]}
        third += k == 1 and draws[0] == r[14] not in proposed
        third += k == 2 and draws[0] == r[10] and draws[1] == r[27] not in proposed
    tokens = 1 + p1 + p2
    print(f'{n} cycles, {tokens:.3f} tokens each; one proposal accepted {p1:.3f}, two {p2:.3f}')
    guess = p2 * args.bonus + third / n
    print(f'next root guessed: {p2 * args.bonus:.3f} after a full path (rate {args.bonus} assumed) + {third / n:.3f} third candidate = {guess:.3f}')
    stale = 1 + p1 * args.stale + p2 * args.stale ** 2
    for draft in args.draft:
        saved = draft / args.cycle
        free = 1 / (1 - guess * saved) - 1
        perfect = 1 / (1 - saved) - 1
        # Hits run a shorter cycle but accept less; misses are unchanged.
        real = ((1 - guess) * tokens + guess * stale) / tokens / (1 - guess * saved) - 1
        print(f'GPU draft {draft:.1f} of {args.cycle:.1f} ms: every draft free {100 * perfect:+.2f}%, guessed ones free {100 * free:+.2f}%, '
              f'with stale hidden (x{args.stale:.2f} per depth) {100 * real:+.2f}% before any overhead')


class Gguf:
    """Only what block 40 needs: BF16 and F32 tensors of a little-endian file."""
    def __init__(self, path):
        import struct
        self.path, f = path, open(path, 'rb')

        def u(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]

        def value(t):
            if t == 8:
                return f.read(u('Q'))
            if t == 9:
                kind, count = u('I'), u('Q')
                return [value(kind) for _ in range(count)]
            return u({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t])
        assert f.read(4) == b'GGUF' and u('I') in (2, 3)
        tensors, keys = u('Q'), u('Q')
        align = 32
        for _ in range(keys):
            key = f.read(u('Q'))
            v = value(u('I'))
            align = v if key == b'general.alignment' else align
        self.t = {}
        for _ in range(tensors):
            name = f.read(u('Q')).decode()
            dims = [u('Q') for _ in range(u('I'))]
            self.t[name] = (u('I'), dims, u('Q'))
        self.base = (f.tell() + align - 1) // align * align

    def __call__(self, name, rows=None):
        import numpy as np
        kind, dims, off = self.t[name]
        dims = [d for d in dims if d > 1] or [1]
        shape = tuple(dims[::-1])
        a = np.memmap(self.path, mode='r', offset=self.base + off, shape=shape, dtype={0: '<f4', 30: '<u2'}[kind])
        a = np.array(a if rows is None else a[rows])
        return a if kind == 0 else (a.astype(np.uint32) << 16).view(np.float32)


def probe(args):
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil.mil import Builder as mb, types
    from coremltools.models.compute_plan import MLComputePlan
    from coremltools.optimize import coreml as opt
    g = Gguf(MODEL)
    w = {k: g(f'blk.40.{k}.weight') for k in (
        'nextn.eh_proj', 'attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_norm', 'ffn_pre_exp_norm',
        'ffn_gate_inp', 'ffn_latent_down', 'ffn_latent_up', 'ffn_up_shexp', 'ffn_down_shexp', 'nextn.shared_head_norm')}
    print('dense parameters', sum(v.size for v in w.values()) / 1e6, 'M')

    def conv(x, key):
        return mb.conv(x=x, weight=w[key].astype(np.float16)[:, :, None, None])

    def norm(x, key):
        r = mb.rsqrt(x=mb.reduce_mean(x=mb.square(x=x), axes=[1], keep_dims=True), epsilon=np.float16(1e-5))
        return mb.mul(x=mb.mul(x=x, y=r), y=w[key].astype(np.float16)[None, :, None, None])

    def spec(n):
        return mb.TensorSpec(shape=(1, n, 1, 1), dtype=types.fp16)

    @mb.program(input_specs=[spec(6144)], opset_version=ct.target.macOS15)
    def front(x):
        base = conv(x, 'nextn.eh_proj')
        a, r = norm(base, 'attn_norm'), norm(base, 'ffn_pre_exp_norm')
        return base, conv(a, 'attn_q'), conv(a, 'attn_k'), conv(a, 'attn_v'), conv(r, 'ffn_gate_inp'), conv(r, 'ffn_latent_down')

    @mb.program(input_specs=[spec(3072), spec(4096), spec(768)], opset_version=ct.target.macOS15)
    def back(base, y, routed):
        res = mb.add(x=base, y=conv(y, 'attn_output'))
        z = conv(norm(res, 'ffn_norm'), 'ffn_up_shexp')
        z = mb.relu(x=mb.mul(x=mb.tanh(x=mb.mul(x=z, y=np.float16(.0625))), y=np.float16(16)))
        out = mb.add(x=mb.add(x=res, y=conv(mb.square(x=z), 'ffn_down_shexp')), y=conv(routed, 'ffn_latent_up'))
        return norm(out, 'nextn.shared_head_norm')

    def ref_norm(x, key):
        return x / np.sqrt((x * x).mean() + 1e-5) * w[key]

    def ref_front(x):
        base = w['nextn.eh_proj'] @ x
        a, r = ref_norm(base, 'attn_norm'), ref_norm(base, 'ffn_pre_exp_norm')
        return [base, w['attn_q'] @ a, w['attn_k'] @ a, w['attn_v'] @ a, w['ffn_gate_inp'] @ r, w['ffn_latent_down'] @ r]

    def ref_back(base, y, routed):
        res = base + w['attn_output'] @ y
        z = np.maximum(0, 16 * np.tanh(w['ffn_up_shexp'] @ ref_norm(res, 'ffn_norm') / 16))
        return [ref_norm(res + w['ffn_down_shexp'] @ (z * z) + w['ffn_latent_up'] @ routed, 'nextn.shared_head_norm')]

    # Real embeddings; the hidden half has no recorded data, so other tokens'
    # embeddings stand in for it. Errors are indicative, latency is not affected.
    rng = np.random.default_rng(957)
    en, hn = g('blk.40.nextn.enorm.weight'), g('blk.40.nextn.hnorm.weight')
    emb = g('token_embd.weight', np.sort(rng.choice(np.arange(1100, 60000), 16, replace=False)))
    unit = emb / np.sqrt((emb * emb).mean(1, keepdims=True) + 1e-5)
    xs = [np.concatenate([unit[i] * en, unit[(i + 5) % 16] * hn]) for i in range(16)]
    args.directory.mkdir(parents=True, exist_ok=True)
    for bits in args.bits:
        total = {}
        models = {}
        for name, graph in (('front', front), ('back', back)):
            path = args.directory / f'mtp-{name}-{bits}.mlpackage'
            if not path.exists():
                m = ct.convert(graph, minimum_deployment_target=ct.target.macOS15, convert_to='mlprogram', skip_model_load=True)
                if bits == 8:
                    m = opt.linear_quantize_weights(m, config=opt.OptimizationConfig(
                        global_config=opt.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8')))
                m.save(str(path))
            for units in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.CPU_ONLY):
                model = ct.models.MLModel(str(path), compute_units=units)
                if units == ct.ComputeUnit.CPU_AND_NE:
                    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
                    where = Counter()
                    for op in plan.model_structure.program.functions['main'].block.operations:
                        use = plan.get_compute_device_usage_for_mlprogram_operation(op)
                        if op.operator_name != 'const' and use:
                            where[(op.operator_name.split('.')[-1], type(use.preferred_compute_device).__name__)] += 1
                    print(name, bits, 'preferred devices', dict(where))
                models[name, units] = model
        for units in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.CPU_ONLY):
            f, b = models['front', units], models['back', units]
            times, err, ref = [], np.zeros(2), np.zeros(2)
            order = list(f.get_spec().description.output)
            for i in range(-10, args.runs):
                x = xs[i % 16]
                t0 = time.perf_counter()
                o = f.predict({'x': x.astype(np.float16)[None, :, None, None]})
                t1 = time.perf_counter()
                by = {v.name: o[v.name] for v in order}
                base = next(v for v in by.values() if v.shape[1] == 3072)
                q = next(v for v in by.values() if v.shape[1] == 4096)
                lat = next(v for v in by.values() if v.shape[1] == 768)
                t2 = time.perf_counter()
                z = b.predict({'base': base.astype(np.float16), 'y': (q * .1).astype(np.float16), 'routed': lat.astype(np.float16)})
                t3 = time.perf_counter()
                if i >= 0:
                    times.append((1e3 * (t1 - t0), 1e3 * (t3 - t2)))
                if 0 <= i < 16:
                    want = ref_front(x)
                    got = [by[v.name].ravel() for v in order]
                    assert [v.size for v in got] == [v.size for v in want], 'output order'
                    err[0] += sum(((p - q_) ** 2).sum() / (q_ ** 2).sum() for p, q_ in zip(got, want)) / 6
                    want = ref_back(base.ravel().astype(np.float32), (q * .1).ravel().astype(np.float32), lat.ravel().astype(np.float32))[0]
                    got = next(iter(z.values())).ravel()
                    assert np.isfinite(got).all()
                    err[1] += ((got - want) ** 2).sum() / (want ** 2).sum()
            t = np.array(times)
            print(f'{bits}-bit {units.name}: front p50/p95 {np.percentile(t[:, 0], 50):.2f}/{np.percentile(t[:, 0], 95):.2f} ms, '
                  f'back {np.percentile(t[:, 1], 50):.2f}/{np.percentile(t[:, 1], 95):.2f} ms, sum p50 {np.median(t.sum(1)):.2f} ms, '
                  f'relative L2 front {np.sqrt(err[0] / 16):.4f} back {np.sqrt(err[1] / 16):.4f}', flush=True)


def operation(args):
    """One projection with its real weights and shape: one row, as in the MTP step."""
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil.mil import Builder as mb, types
    from coremltools.models.compute_plan import MLComputePlan
    from coremltools.optimize import coreml as opt
    w = Gguf(MODEL)(f'blk.40.{args.name}.weight')
    n, k = w.shape
    args.directory.mkdir(parents=True, exist_ok=True)
    xs = np.random.default_rng(957).normal(size=(16, k)).astype(np.float16)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, 1), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def graph(x):
        return mb.conv(x=x, weight=w.astype(np.float16)[:, :, None, None])
    for bits in args.bits:
        path = args.directory / f'op-{args.name}-{bits}.mlpackage'
        if not path.exists():
            m = ct.convert(graph, minimum_deployment_target=ct.target.macOS15, convert_to='mlprogram', skip_model_load=True)
            if bits == 8:
                m = opt.linear_quantize_weights(m, config=opt.OptimizationConfig(
                    global_config=opt.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8')))
            m.save(str(path))
        units = (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE)
        models = [ct.models.MLModel(str(path), compute_units=u) for u in units]
        times, err = [[], []], [0., 0.]
        for i in range(-20, args.runs):
            x = xs[i % 16]
            for j in ((0, 1) if i % 2 else (1, 0)):
                t = time.perf_counter()
                out = next(iter(models[j].predict({'x': x[None, :, None, None]}).values()))
                t = 1e3 * (time.perf_counter() - t)
                if i >= 0:
                    times[j].append(t)
                if 0 <= i < 16:
                    want = w @ x.astype(np.float32)
                    err[j] += ((out.ravel() - want) ** 2).sum() / (want ** 2).sum() / 16
        for j, u in enumerate(units):
            plan = MLComputePlan.load_from_path(models[j].get_compiled_model_path(), compute_units=u)
            use = [plan.get_compute_device_usage_for_mlprogram_operation(op) for op in plan.model_structure.program.functions['main'].block.operations
                   if op.operator_name.split('.')[-1] == 'conv']
            print(f'{args.name} {k}->{n} {bits}-bit {u.name}: p50/p95 {np.percentile(times[j], 50):.3f}/{np.percentile(times[j], 95):.3f} ms, '
                  f'relative L2 {err[j] ** .5:.5f}, planned on {type(use[0].preferred_compute_device).__name__}', flush=True)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(required=True)
c = sub.add_parser('ceiling')
c.add_argument('trace', type=Path)
c.add_argument('--cycle', type=float, default=25., help='ms per cycle')
c.add_argument('--draft', type=float, nargs='+', default=[1.7, 2.5], help='GPU ms of the two MTP steps')
c.add_argument('--bonus', type=float, default=161 / 351, help='third chained depth given two (docs/nano.md)')
c.add_argument('--stale', type=float, default=351 / 834 / (834 / 1710), help='chained over fresh acceptance (docs/nano.md)')
c.set_defaults(run=ceiling)
c = sub.add_parser('probe')
c.add_argument('directory', type=Path)
c.add_argument('--bits', type=int, nargs='+', choices=[8, 16], default=[8, 16])
c.add_argument('--runs', type=int, default=200)
c.set_defaults(run=probe)
c = sub.add_parser('op', help='one projection alone, CPU_ONLY and CPU_AND_NE interleaved')
c.add_argument('directory', type=Path)
c.add_argument('--name', default='nextn.eh_proj')
c.add_argument('--bits', type=int, nargs='+', choices=[8, 16], default=[16, 8])
c.add_argument('--runs', type=int, default=300)
c.set_defaults(run=operation)
a = p.parse_args()
a.run(a)
