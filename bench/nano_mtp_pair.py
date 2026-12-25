"""Compare MTP with and without DFlash2 weights. Caller serializes workers."""
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic


def run(worker, root, shards, lab):
    rows = json.loads(Path(__file__).with_name('nano_holdout.json').read_text())
    expected = {}
    timings = {False: [], True: []}
    original = os.environ.pop('NANO_MTP_ONLY', None)
    try:
        for i, only in enumerate((False, True, True, False, True, False, False, True)):
            if only:
                os.environ['NANO_MTP_ONLY'] = '1'
            else:
                os.environ.pop('NANO_MTP_ONLY', None)
            log = lab / f'mtp_pair_{i}.log'
            start = monotonic()
            with worker([root/'build/nano-mtp-pair', *shards], root, log) as p:
                assert json.loads(p.stdout.readline())['ready']
                ready = monotonic()-start

                def request(key, req):
                    p.stdin.write(json.dumps(req).encode()+b'\n')
                    p.stdin.flush()
                    meta = json.loads(p.stdout.readline())
                    result = [meta]
                    ids = []
                    while True:
                        event = json.loads(p.stdout.readline())
                        result.append(event)
                        if 'done' in event:
                            break
                        if not ids and key == 'start':
                            timings[only].append(monotonic()-start)
                        ids.append(event['id'])
                    assert ids and expected.setdefault(key, result) == result, key
                    return ids, meta

                req = dict(rows[0]['req'], temperature=1, experiment=957, limit=129)
                ids, meta = request('start', req)
                follow = dict(req, parts=req['parts']+ids+[3, 'Add a test for overflow.', 4])
                _, warm = request('extension', follow)
                assert warm['cached'] == meta['prompt'] + len(ids)-1
                for j, mode in enumerate((959, 957)):
                    request(j, dict(rows[3+j]['req'], temperature=1, experiment=mode, limit=193))
                print(i, 'only', only, 'ready', round(ready, 3), 'first', round(timings[only][-1], 3),
                      'cached', warm['cached'], flush=True)
        print('exact frames across eight loads, tokens', sum(len(v)-2 for v in expected.values()))
        for name, subset in [('ABBA', slice(2)), ('BAAB', slice(2, 4)), ('pooled', slice(None))]:
            print(name, 'first seconds', *(round(median(v[subset]), 3) for v in timings.values()))
    finally:
        os.environ.pop('NANO_MTP_ONLY', None)
        if original is not None:
            os.environ['NANO_MTP_ONLY'] = original
