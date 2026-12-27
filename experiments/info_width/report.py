"""Reconstruct each scheduled round and join isolated verdicts to complete four-arm pairs."""
from collections import Counter
import json
from math import comb

import numpy as np
from experiments.context_foundation.common import atomic_json
from experiments.k4_batch_common import write_gzip
from . import LOCAL, OUT, OUTPUTS
from .analysis import COMPARISONS, compare, grouped
from .pilot import panel


def discordance_bound(N, n, observed):
    # Invert the finite-panel lower tail, one-sided 95%, sampling without replacement.
    for k in range(observed, N+1):
        tail = sum(comb(k,j)*comb(N-k,n-j) for j in range(observed+1))/comb(N,n)
        if tail < .05:
            return (k-1)/N
    return 1.


def read_case(i, ds, problem, n, cost, arm, special):
    r = json.loads((LOCAL/f'pilot_{i:02}_{arm}.json').read_text())
    verdict = json.loads((LOCAL/f'verdict_{i:02}_{arm}.json').read_text())
    assert r['task_id'] == problem['task_id'] == verdict['official_evaluation']['task_id']
    assert verdict['output'] == r['output'] and verdict['passed'] == verdict['official_evaluation']['passed']
    assert (r['arm'], r['suite'], r['length_R']) == (arm, ds, cost)
    rounds = r['rounds']
    assert r['R'] == len(rounds) == (n+1)//2 and r['O'] == n
    written = {}
    sizes, order, changed = [], [], 0
    for t in rounds:
        k = len(t['positions'])
        assert sorted(t['positions']) == t['positions'] and k == len(t['tokens']) == len(t['stale'])
        assert t['tokens'][0] == t['stale'][0]
        if arm in 'AC' or (n-len(order)<4 and len(sizes)%2 == 0):
            assert k == min(2, n-len(order)) and t['score'] is None
        elif len(sizes)%2:
            assert t['score'] is None
            if rounds[len(sizes)-1]['score'] is not None:
                assert k+sizes[-1] == 4
            else:
                assert k == min(2, n-len(order))
        else:
            assert 0 <= t['score'] <= 1 and k == (3 if t['score']>=.9 else 1)
        sizes.append(k)
        order.extend(t['positions'])
        written.update(zip(t['positions'],t['tokens']))
        changed += sum(x!=y for x,y in zip(t['tokens'], t['stale']))
    assert len(order) == len(written) == n and not special.intersection(r['tokens'])
    if n:
        assert max(order) - min(order) == n-1
    assert [written[k] for k in sorted(written)] == r['tokens']
    assert r['J'] == (sum(k-1 for k in sizes) if arm in 'CD' else 0)
    assert 0 <= r['j_sec'] <= r['decode_sec']
    if arm in 'AB':
        assert changed == 0 and r['j_sec'] == 0
    return dict(r, passed=verdict['passed'], evaluation=verdict['official_evaluation'],
                sizes=sizes, order=order, changed=changed)


def summarize(records, population):
    ids = [r['task_id'] for r in records['A']]
    assert len({t.split('/')[2] for t in ids}) == len(ids)
    rows = {a:np.array([[r['passed'],r['O'],r['R'],0,0,r['J'],0,0] for r in rs], float)
            for a,rs in records.items()}
    result = compare(rows, grouped(ids))
    result['panel_N'] = population
    result['length_R'] = sum(r['length_R'] for r in records['A'])
    for a,rs in records.items():
        hist = Counter(k for r in rs for k in r['sizes'])
        choices = Counter(len(t['tokens']) for r in rs for t in r['rounds'] if t['score'] is not None)
        result['arms'][a].update(histogram=hist, first_width=choices, changed=sum(r['changed'] for r in rs),
                                decode_sec=sum(r['decode_sec'] for r in rs), j_sec=sum(r['j_sec'] for r in rs))
    for a,b in COMPARISONS:
        pair = result['contrasts'][a+b]
        flips = int(pair['wins']+pair['losses'])
        same_order = same_text = same_tokens = 0
        flip_cases = []
        for u,v in zip(records[a],records[b]):
            assert (u['task_id'],u['O'],u['R']) == (v['task_id'],v['O'],v['R'])
            same_order += u['order'] == v['order']
            same_text += u['output'] == v['output']
            same_tokens += u['tokens'] == v['tokens']
            if u['passed'] != v['passed']:
                flip_cases.append(dict(task_id=u['task_id'],winner=a if u['passed'] else b))
            if a+b == 'DC':
                assert u['J'] == v['J']
                if u['order'] == v['order']:
                    assert u['tokens'] == v['tokens']
        pair.update(same_order=same_order, same_text=same_text, same_tokens=same_tokens, flip_cases=flip_cases,
                    discordance_upper95=discordance_bound(population,len(ids),flips))
        if flips == 0:
            pair['ci'] = None
    if result['contrasts']['interaction']['ci'] == [0.,0.]:
        result['contrasts']['interaction']['ci'] = None
    return result


def report():
    special = set(json.loads((OUTPUTS/'dreamon_context_foundation_20261015_v1/protocol_schema.json').read_text())['special_token_ids'])
    entries = [read_case(i, *item, arm, special) for i,item in enumerate(panel()) for arm in 'ABCD']
    result = {}
    for ds,n,size in [('single',16,164),('multi',8,127)]:
        records = {a:[r for r in entries if r['suite']==ds and r['arm']==a] for a in 'ABCD'}
        assert all(len(group) == n for group in records.values())
        result[ds] = summarize(records,size)
        env = json.loads((LOCAL/f'{ds}_environment.json').read_text())
        assert env['cases'] == [r['task_id'] for r in records['A']]
        result[ds]['environment'] = env
    write_gzip(OUT/'pilot_cases.jsonl.gz',entries)
    atomic_json(OUT/'pilot.json',result)
    print('checked',len(entries),'decodes and verdicts')
