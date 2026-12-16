"""One changed action only. Both arms then use the historical B policy."""
from collections import defaultdict
import numpy as np

from experiments.local_score.common import POOL, read_jsonl
from .stats import ci, draws


def panel():
    groups = []
    for label,n in [('main',164), ('targeted',64)]:
        rows = list(read_jsonl(POOL/f'{label}_manifest.jsonl.gz'))
        assert len(rows) == len({r['base_task_id'] for r in rows}) == n
        assert all(r['panel'] == label and r['b_accept'] == (r['q'] >= .9) for r in rows)
        groups.extend(rows)
    assert len({r['state_id'] for r in groups}) == 228
    return groups


def arms(events):
    states = {e['state_id']:e for e in events}
    result = {}
    for r in read_jsonl(POOL/'branches.jsonl.gz'):
        e = states[r['state_id']]
        assert r['task_id'] == e['case'] and all(r[k] == e[k] for k in
            ('base_task_id','slot','round','target','candidate','panel','b_accept'))
        first = next(a for a in r['action_trace'][0]['events'] if a['slot'] == e['slot'])
        assert first['key'] == e['key'] and first['committed'] == r['accept']
        assert first['raw'] == first['final'] == e['candidate'] and first['candidate_probability'] == e['q']
        assert r['remaining_forwards'] == r['forward_count'] == len(r['action_trace'])-1
        key = (r['state_id'],r['seed'],r['accept'])
        assert key not in result
        result[key] = r
    assert set(result) == {(s,k,a) for s in states for k in range(42,46) for a in (True,False)}
    return result


def replay(events, methods):
    lookup = arms(events)
    summary, pairs = {}, []
    for name in methods:
        summary[name] = {}
        for label in ('main','targeted'):
            rows = [r for r in events if r['panel'] == label]
            up = down = 0
            groups = defaultdict(list)
            for r in rows:
                accept = r[name] >= .9
                up += accept and not r['b_accept']
                down += not accept and r['b_accept']
                for seed in range(42,46):
                    k = (r['state_id'],seed)
                    a,b = lookup[k+(accept,)], lookup[k+(r['b_accept'],)]
                    dq = int(a['passed']) - int(b['passed'])
                    dr = a['remaining_forwards'] - b['remaining_forwards']
                    changed = int(a['output'] != b['output'])
                    groups[r['base_task_id']].append((dq,dr,changed))
                    pairs.append(dict(method=name, panel=label, state_id=r['state_id'], seed=seed,
                        accept=accept, b_accept=r['b_accept'], delta_pass=dq, delta_R=dr,
                        changed=changed, R=a['remaining_forwards'], R_B=b['remaining_forwards']))
            values = np.array([groups[g] for g in sorted(groups,key=int)])
            means = values.mean(1)
            boot = means[draws(len(means))].mean(1)
            dq, dr, changed = values.reshape(-1,3).T
            summary[name][label] = dict(states=len(means), pairs=len(dr), extra_accept=up,
                extra_defer=down, changes=up+down, wins=int((dq>0).sum()), losses=int((dq<0).sum()),
                changed_outputs=int(changed.sum()), sum_R=int(dr.sum()), mean_pass=float(means[:,0].mean()),
                mean_R=float(means[:,1].mean()), ci_pass=ci(boot[:,0]), ci_R=ci(boot[:,1]),
                tail_ge3=int((dr>=3).sum()), tail_sum=int(dr[dr>=3].sum()), max_delta=int(dr.max()),
                min_delta=int(dr.min()))
    return summary,pairs
