"""request.rs vs request()/anthropic() in tools/nano_api.py. See nano_request.sh.

Bodies travel as JSON text, so both sides parse the same bytes. The wire object
must match after a strict re-encoding: value types, key order and every character.
Rejections must agree; messages must be equal where Python words them itself."""
import copy
import json
from multiprocessing import Pool
import random
import subprocess
import sys

sys.path.insert(0, 'tools')
import nano_api


class Invalid(ValueError):
    pass


def invalid(message):
    raise Invalid(message)


nano_api.invalid = invalid
CAUGHT = (nano_api.TemplateError, KeyError, TypeError, AttributeError, ValueError, OverflowError)


def python(text, claude):
    body = json.loads(text)
    try:
        if claude:
            body = nano_api.anthropic(body)
        wire = nano_api.request(body)
        json.dumps(wire, ensure_ascii=False).encode()
        return 'ok', wire
    except CAUGHT as e:
        return ('same' if isinstance(e, (Invalid, KeyError)) else 'any'), str(e)


TEXTS = ['', ' ', 'Hi', 'Привет, мир', 'trailing  ', '  ', 'a\n\nb', 'line\n', 'tab\t"q" \\ / \x00\x1f\x7f\b\f\r', '\u2028\u00a0',
         '[INST]x[/INST]', '[TOOL_CALLS]f[ARGS]{}', '😀 e\u0301', '\ue026', '\ufffd', '{{ x }}{% if %}',
         '<__media_1__>', 'see <__media_1__>', '<__media_1__> what', 'a <__media_1__> b <__media_2__>', '<__media_1__><__media_2__>',
         '<__media_', 'x__>', '<__media_x', 'text <__media_1__> ', '[IMG]', 'a' * 300]
ODD = [None, True, False, 0, 1, -1, 5, 0.0, 1.5, -0.5, '', 'x', [], {}, [1], ['x'], {'a': 1}, [None], [[]], {'type': 'text', 'text': 'q'}, '\ue003']
NUMBERS = [0, 1, -1, 7, 1.0, 0.1, 1e-5, 1e-4, 0.00012345, 1e15, 1e16, 1.5e16, 123456789012345680.0, 1e22, 1e100, 5e-324, 1.7976931348623157e308,
           2**53, 2**63 - 1, -2**63, 2**64 - 1, 3.141592653589793, 0.30000000000000004, 2.2250738585072014e-308, 9007199254740993, -1e-7, 100.0]


class Make:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def one(self, items):
        return self.r.choice(items)

    def chance(self, p):
        return self.r.random() < p

    def text(self):
        return self.one(TEXTS) if self.chance(.8) else self.one(TEXTS) + self.one(TEXTS)

    def number(self):
        if self.chance(.5):
            return self.one(NUMBERS)
        return self.one([self.r.random(), self.r.uniform(-1e6, 1e6), self.r.randrange(-10**6, 10**6),
                         self.r.random() * 10.0**self.r.randrange(-300, 300)])

    def json(self, depth=0):
        k = self.r.randrange(8 if depth < 3 else 5)
        if k < 2:
            return self.text()
        if k < 5:
            return self.one([None, True, False, self.number()])
        if k == 5:
            return [self.json(depth + 1) for _ in range(self.r.randrange(4))]
        return {self.text(): self.json(depth + 1) for _ in range(self.r.randrange(4))}

    def content(self, role):
        if self.chance(.65):
            return self.text()
        parts = []
        for _ in range(self.r.randrange(4)):
            if role == 'assistant' and self.chance(.35):
                part = dict(type='thinking', thinking=self.text())
                if self.chance(.4):
                    part['closed'] = self.one([True, False, None, 0, 1])
            else:
                part = dict(type='text', text=self.text())
            parts.append(part)
        return parts

    def messages(self):
        out, ids = [], []
        for _ in range(self.r.randrange(1, 8)):
            role = self.one(['user'] * 4 + ['assistant'] * 4 + ['tool'] * 2 + ['system', 'developer'])
            m = dict(role=role, content=self.content(role))
            if role == 'assistant':
                if self.chance(.3):
                    m[self.one(['reasoning', 'reasoning_content'])] = self.text()
                if self.chance(.4):
                    m['tool_calls'] = []
                    for _ in range(self.r.randrange(4)):
                        ids.append(self.one(['a', 'b', 'c', '', 1, 1.0, True, 'call_9']))
                        args = self.one([self.text(), json.dumps(self.json()), self.json(), {}, {'x': self.number()}])
                        call = dict(id=ids[-1], type='function', function=dict(name=self.text(), arguments=args))
                        if self.chance(.1):
                            del call['id']
                        m['tool_calls'].append(call)
                if self.chance(.1):
                    m['prefix'] = self.one([True, False, None])
                if self.chance(.1):
                    del m['content']
            if role == 'tool' and self.chance(.85):
                m['tool_call_id'] = self.one(ids or ['z']) if self.chance(.8) else self.one(['a', 'zz', '', None, 1, True])
            out.append(m)
        return out

    def options(self):
        b = {}
        for k, values in dict(reasoning_effort=['low', 'high', 'max', '', None], tool_choice=['none', 'auto', None, {'type': 'none'}],
                              max_tokens=[1, 100, 65536, 65537, 2**63, True], max_completion_tokens=[5, 70000],
                              seed=[0, 5, -1, 2**63, 2**64 - 1, -2**63, 1.9, -1.9, 1e18, -1e25, 1e30, 1e300, '12', ' -7 ', '1_000', '9' * 40, True],
                              temperature=[0, 1, .7, 10, 1e-5, True], min_p=[0, .05, 1], top_p=[.9, 1.0], top_k=[0, 40, 262144],
                              repeat_penalty=[1.1, 100], repeat_last_n=[0, 65536], stop=['x', ['a', 'b']], n=[1, 2],
                              response_format=[None, {'type': 'text'}, {'type': 'json_object'}, 'schema']).items():
            if self.chance(.15):
                b[k] = self.one(values)
                if b[k] == 'schema':
                    b[k] = {'type': 'json_schema', 'json_schema': {'name': 'n', 'schema': self.json()}}
        return b

    def openai(self):
        b = dict(model='nano', messages=self.messages(), **self.options())
        if self.chance(.35):
            b['tools'] = []
            for _ in range(self.r.randrange(4)):
                f = dict(name=self.text(), description=self.text(), parameters=self.json(), strict=True)
                for k in ('description', 'parameters'):
                    if self.chance(.15):
                        del f[k]
                b['tools'].append(dict(type='function', function=f))
        return b

    def anthropic(self):
        b = dict(model='nano', messages=[])
        b.update(self.options())
        if self.chance(.4):
            b['system'] = self.one([self.text(), [dict(type='text', text=self.text()) for _ in range(self.r.randrange(3))]])
        if self.chance(.3):
            b['stop_sequences'] = ['x']
        for _ in range(self.r.randrange(1, 7)):
            role = self.one(['user', 'assistant'])
            if self.chance(.3):
                b['messages'].append(dict(role=role, content=self.text()))
                continue
            parts = []
            for _ in range(self.r.randrange(5)):
                kind = self.one(['text', 'text', 'thinking', 'tool_use'] if role == 'assistant' else ['text', 'text', 'tool_result'])
                i = self.one(['a', 'b', 'c', 1])
                parts.append({'text': dict(type='text', text=self.text(), cache_control={'type': 'ephemeral'}),
                              'thinking': dict(type='thinking', thinking=self.text(), signature='s'),
                              'tool_use': dict(type='tool_use', id=i, name=self.text(), input=self.json()),
                              'tool_result': dict(type='tool_result', tool_use_id=i, content=self.content('tool'))}[kind])
            b['messages'].append(dict(role=role, content=parts))
        if self.chance(.35):
            b['tools'] = [dict(name=self.text(), description=self.text(), input_schema=self.json()) for _ in range(self.r.randrange(3))]
        return b

    def damage(self, body):
        """Replace, delete or insert one value anywhere."""
        places = []

        def walk(v):
            for k in (v if isinstance(v, dict) else range(len(v))):
                places.append((v, k))
                if isinstance(v[k], (dict, list)):
                    walk(v[k])
        walk(body)
        for _ in range(self.one([1, 1, 2])):
            v, k = self.one(places)
            try:
                if self.chance(.25):
                    del v[k]
                elif self.chance(.2) and isinstance(v, list):
                    v.insert(k, copy.deepcopy(self.one(ODD)))
                else:
                    v[k] = copy.deepcopy(self.one(ODD))
            except (KeyError, IndexError):
                pass


U = dict(role='user', content='q')
DIRECTED = [
    [], 5, 'x', None, {}, {'messages': None}, {'messages': []}, {'messages': {}}, {'messages': ''}, {'messages': [], 'system': 's'},
    {'messages': {}, 'system': 's'}, {'messages': '', 'system': 's'}, {'messages': 'ab', 'system': 's'}, {'messages': [1]},
    {'messages': [U], 'tools': {}}, {'messages': [U], 'tools': ''}, {'messages': [U], 'tools': 'ab'}, {'messages': [U], 'tools': 0},
    {'messages': [U], 'tools': 5}, {'messages': [U], 'tools': [{'function': {'name': None}}]}, {'messages': [U], 'tools': [{'function': None}]},
    {'messages': [{'role': 'user', 'content': {'a': 1}}]}, {'messages': [{'role': 'system', 'content': {'a': 1}}, U]},
    {'messages': [{'role': 'system', 'content': 5}, U]}, {'messages': [{'role': 'system', 'content': [{'type': 'thinking', 'thinking': 'x'}]}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]}, {'messages': [{'role': 'critic', 'content': 'x'}]},
    {'messages': [U, {'role': 'critic'}, {'role': 5}]}, {'messages': [{'content': 'x'}]}, {'messages': [U], '\ue025': 1},
    {'messages': [U], 'x': {'y': ['\ue000']}}, {'messages': [{'role': 'assistant', 'content': 'x', 'tool_calls': {'a': 1}}]},
    {'messages': [{'role': 'assistant', 'tool_calls': [{'function': {'name': 'f', 'arguments': None}}]}, {'role': 'tool', 'content': 'r'}]},
] + [{'messages': [U], k: v} for k in ('temperature', 'min_p', 'top_p', 'top_k', 'repeat_penalty', 'repeat_last_n', 'seed', 'max_tokens',
                                       'max_completion_tokens', 'reasoning_effort', 'tool_choice', 'response_format')
     for v in ODD + NUMBERS + ['+5', '-', '', '1__0', '_1', '1_', '0x10', '1.5', '\x1f 8\u2003', '9' * 4300, '9' * 4301, '-' + '7' * 30]] + [
    {'messages': [U], 'response_format': f} for f in ({'type': 'json_schema'}, {'type': 'json_schema', 'json_schema': None},
        {'type': 'json_schema', 'json_schema': {}}, {'type': 'json_schema', 'json_schema': 'x'}, {'type': 'json_schema', 'json_schema': {'schema': None}},
        {'type': 'json_schema', 'json_schema': {'schema': False}}, {'type': ['json_object']})]


def run(job):
    seed, count = job
    cases = [(json.dumps(b, ensure_ascii=a), c) for b in DIRECTED for c in (False, True) for a in (False, True)] if seed == 0 else []
    make = Make(seed)
    for i in range(count):
        claude = make.chance(.4)
        body = make.anthropic() if claude else make.openai()
        if i % 2:
            make.damage(body)
        cases.append((json.dumps(body, ensure_ascii=make.chance(.5)), claude))
    lines = ''.join(f'{int(c)}{t}\n' for t, c in cases)
    r = subprocess.run([sys.argv[1]], input=lines.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    replies = r.stdout.decode().split('\n')[:-1]
    assert len(replies) == len(cases)
    tally, bad = dict(ok=0, same=0, any=0), []
    for (body, claude), reply in zip(cases, replies):
        kind, want = python(body, claude)
        got = json.loads(reply)
        if kind == 'ok':
            good = 'ok' in got
            if good:
                got = got['ok']
                if 'seed' not in json.loads(body):
                    good = type(got['seed']) is int and 0 <= got['seed'] < 2**63
                    got['seed'] = want['seed']
                good = good and json.dumps(got) == json.dumps(want)
        else:
            good = 'error' in got and (kind == 'any' or got['error'] == want)
        tally[kind] += 1
        if not good:
            bad.append((claude, body, kind, want, reply))
    return tally, bad


if __name__ == '__main__':
    count, workers = int(sys.argv[2]), 5
    with Pool(workers) as pool:
        results = pool.map(run, [(s, count // 20) for s in range(20)], 1)
    total = {k: sum(t[k] for t, _ in results) for k in results[0][0]}
    bad = [b for _, x in results for b in x]
    for claude, body, kind, want, reply in sorted(bad, key=lambda b: len(b[1]))[:8]:
        print('claude' if claude else 'openai', body[:700], '\n  python', kind, str(want)[:500], '\n  rust  ', reply[:500])
    print(f"{total['ok']} accepted, {total['same']} rejected with a fixed message, {total['any']} other rejections; {len(bad)} differ")
    sys.exit(bool(bad))
