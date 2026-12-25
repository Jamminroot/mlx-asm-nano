"""Compare two verifier screens in one native process, with the same target draws."""
import json
import os
from nano_soak import send


def cycles(log,results,lab,tag):
    groups=[]
    for line in log.read_text().splitlines():
        if line.startswith('vp '):
            groups.append([])
        if line.startswith('gpu '):
            _,mode,a,b=line.split()
            assert float(b)>float(a)>0
            groups[-1].append((int(mode),float(a),float(b)))
    assert len(groups)==len(results)+1
    samples=[]
    for name in dict.fromkeys(r['name'] for r in results):
        runs=[g for r,g in zip(results,groups[1:]) if r['name']==name]
        assert len(runs)==4 and len(set(map(len,runs)))==1
        for cycle in zip(*runs):
            assert sum(x[0] for x in cycle)==2
        for m in (0,1):
            spans=[(b-a,g[j+1][1]-a) for g in runs for j,(mode,a,b) in enumerate(g[:-1]) if mode==m]
            samples.append(dict(name=name,mode=m,cycles=len(spans),interval=sum(x[1] for x in spans),gpu=sum(x[0] for x in spans)))
    print('Matched tree cycles per arm',sum(s['cycles'] for s in samples if not s['mode']))
    for m in (0,1):
        arm=[s for s in samples if s['mode']==m]
        for metric in ('interval','gpu'):
            print(m,metric,'ms',1000*sum(s[metric] for s in arm)/sum(s['cycles'] for s in arm))
    (lab/f'{tag}.cycles.json').write_text(json.dumps(samples))


def run(worker,src,shards,lab,tag):
    root=src/'build'/tag.removesuffix('fresh').removesuffix('long')
    os.environ.update(NANO_WIRE='1',NANO_VHEAD='1')
    log=lab/f'{tag}.log'
    rows=json.loads((src/'bench/nano_holdout.json').read_text())
    fresh=tag.endswith('fresh')
    long=tag.endswith('long')
    if long:
        import nano_api
        prompts=[
            'Design and implement a persistent vector in Kotlin. Explain each invariant and give executable tests.',
            'Как вычислить расстояние до далёкой звезды? Объясни три метода и ограничения каждого на численных примерах.',
            'Review the following Python module. Explain the most serious correctness problems with precise examples.\n'+(src/'tools/nano_api.py').read_text()[:6800],
            'Придумай детектив о пропавшей рукописи. Начни со сцены допроса, не раскрывай разгадку до конца.',
            'Implement topological sorting with cycle reconstruction in TypeScript. Show at least six tests.',
            'Реализуй на Python систему бронирования переговорных с разными часовыми поясами и повторяющимися встречами.',
            'Explain the central limit theorem rigorously using characteristic functions. Include a counterexample.',
            'Представь подробный план исследования солёности воды в устье реки на протяжении года.',
            'Explain the lifetime of every resource in this C source. Give an ownership table and propose improvements.\n'+(src/'src/gguf.c').read_text()[:7300],
            'Напиши диалог двух архитекторов о реконструкции старого вокзала. Пусть каждый убедительно защищает свою позицию.',
            'Write an RFC for an offline-first shopping list app with conflict resolution. Include concrete wire examples.',
            'Сравни симплекс-метод с методом внутренней точки на одной задаче. Приведи все промежуточные выкладки.',
            'Port the following routine to idiomatic Rust, include an error type and tests:\n'+(src/'bench/nano_soak.py').read_text()[:3800],
            'Построй компилятор выражений на Go: лексер, синтаксический анализатор, байткод и виртуальная машина.',
            'Write a long-form article on how materials fatigue in railway bridges, with a worked calculation.',
            'Научи меня работать с оконными функциями PostgreSQL на примере месячного отчёта магазина. Дай данные и решения.',
        ]
        rows=[dict(name=f'long{i}',req=dict(parts=nano_api.request(dict(messages=[dict(role='user',content=q)],
              reasoning_effort='low',temperature=1,max_tokens=769))['parts'],seed=781031+i)) for i,q in enumerate(prompts)]
    if fresh:
        import nano_api
        prompts=[
            'Напиши развёрнутое техническое задание для велопроката в небольшом городе с сетью из 12 станций.',
            'Explain why the phases of the moon occur, including an experiment for a classroom.',
            'Implement a CSV streaming reader in Rust, with quoted newlines and escaped quotes. Include tests.',
            'Докажи формулу суммы кубов натуральных чисел двумя разными способами и сравни их.',
            'Write a scene where two cartographers discover that a river on their map runs uphill.',
            'Разработай SQL-схему записи к врачу и покажи, как запретить пересекающиеся интервалы.',
            'In C++20 implement a bounded single-producer single-consumer queue. Explain memory ordering.',
            'Как устроена датировка археологических находок по годичным кольцам? Разбери на примере.',
            'Given an integer array, find every maximal strictly increasing run in one pass. Show Python and tests.',
            'Расскажи о ночном рейсе речного трамвая от лица механика. Не меньше 500 слов.',
            'Derive the expected number of tosses until three consecutive heads using two approaches.',
            'Объясни, как отладить утечку памяти в приложении на Swift. Приведи три примера кода.',
        ]
        rows=[dict(name=f'fresh{i}',req=dict(parts=nano_api.request(dict(messages=[dict(role='user',content=q)],
              reasoning_effort='low',temperature=1,max_tokens=513))['parts'],seed=580237+i)) for i,q in enumerate(prompts)]
    results=[]
    modes=[]
    with worker([root/'worker',*shards],root,log) as p:
        assert p.stdout.read(8)==b'\xf0\xff\xff\xff\x01\0\0\0',log.read_text()[-800:]
        def req(m,parts,limit,seed):
            (root/'vp.mode').write_text(str(m))
            modes.append(m)
            return send(p,parts,limit,seed,1)
        req(0,[3,'Write a story.',4],65,40)
        refs={}
        for i in range(0,len(rows),2):
            for mode in ((0,1,1,0) if i%4==0 else (1,0,0,1)):
                for row in rows[i:i+2]:
                    r=row['req']
                    ids,text,m=req(mode,r['parts'],769 if long else 513 if fresh else 321,r['seed']+387102)
                    ref=ids,text,m['sha256'],m['prompt'],m['reason']
                    assert not m['cached'] and refs.setdefault(row['name'],ref)==ref
                    results.append(dict(m,name=row['name'],mode=mode,n=len(ids)))
            print(tag,len(results),'exact',flush=True)
    assert [int(r.split()[1]) for r in log.read_text().splitlines() if r.startswith('vp ')]==modes
    (lab/f'{tag}.json').write_text(json.dumps(results))
    if 'times' in tag:
        cycles(log,results,lab,tag)
