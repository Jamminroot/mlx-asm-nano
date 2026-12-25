"""NAS1 long-draft transition differential. Caller owns service and GPU lock."""
import os
from nano_soak import send


def compare(worker, root, candidate, shards, lab, parts):
    refs = []
    # Cross the cutoff; maintain MTP, drop it, then extend a target-only
    # prefix. Replacing the prompt must re-enable drafting on a cold start.
    for mode, exe in enumerate((root/'build/mlx-asm-nano', candidate)):
        log = lab/f'ctx-transition-{mode}.log'
        os.environ.update(NANO_WIRE='1', NANO_YIELD_LOG='1', NANO_LONG_DRAFT=str(mode))
        with worker([exe, *shards], root, log) as proc:
            assert proc.stdout.read(8) == b'\xf0\xff\xff\xff\x01\0\0\0'
            prompt = parts[:8190]
            for i, budget in enumerate((64, 512, 513, 511, 512, 512)):
                if i == 5:
                    prompt = parts[:8191]
                    prompt[10] = 734
                ids, text, m = send(proc, prompt, budget, 766+i, 1)
                assert bool(m['cached']) == (0 < i < 5), m
                frame = ids, text, m['cached'], m['reason'], m['sha256']
                if not mode:
                    refs.append(frame)
                else:
                    assert frame == refs[i], (i, m)
                print(mode, i, m['prompt'], m['cached'], len(ids), flush=True)
                prompt = prompt + ids + [2, 3, 'Continue with detailed examples.', 4]
        cycles = [int(s.split()[4]) for s in log.read_text().splitlines() if s.startswith('yield mode ')]
        assert list(map(bool, cycles)) == [True, bool(mode), bool(mode), False, False, bool(mode)], cycles
        print('tree rounds', cycles)
