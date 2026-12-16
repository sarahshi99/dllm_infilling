"""The historical modules are references. Redirect all persistent runtime writes."""
from collections import defaultdict
import json
import os
import torch

from experiments.context_foundation.common import REPO, atomic_json, read_jsonl, utc
from experiments.local_score.common import (A, B, CONFIGS, K2, PANEL, PILOT, PROTOCOL, POOL,
                                             fixed, history, write_gzip)
from .split import OUT, LOCAL

fixed.OUT, fixed.LOCAL = OUT, LOCAL
LAST = REPO/'analysis_outputs/dreamon_local_score_20261215_v1'
F = 'Teacher'


def progress(phase, **kw):
    r = dict(at=utc(), pid=os.getpid(), phase=phase, **kw)
    atomic_json(LOCAL/'progress.json', r)
    print(json.dumps(r), flush=True)


def refs():
    controls, pool = history()
    controls['M128'] = {}
    for r in read_jsonl(LAST/'quality.jsonl.gz'):
        if r['config'] == 'M128':
            controls['M128'][r['task_id']] = r
    totals = {A:(949,6761),B:(955,6036),'M128':(955,6050),'K1':(949,10166),
              K2:(946,6536),'C_9':(955,6031)}
    for c, group in controls.items():
        assert sorted(group) == PROTOCOL['cases']
        assert tuple(sum(r[k] for r in group.values()) for k in ('passed','forward_count')) == totals[c]
        for tid,r in group.items():
            assert r['forward_count'] == r['O']-r['S']+r['Z']
            r.update(J=0,total_nfe=r['forward_count'],scores=r['head_calls']+r.get('local_calls',0))
            if c == B:
                r['accepts'] = sum(e['b_accept'] for e in pool.get(tid,[]))
    return controls, pool


def generate(engine, case, name, commit, route='q', cutoff=.9, trace=True, **kwargs):
    cfg = CONFIGS.get(name, dict(CONFIGS[B], id=name))
    row = fixed.generate(engine, case, cfg, trace=trace, execution_commit=commit,
                         route=route, cutoff=cutoff, **kwargs)
    row.update(score_threshold=cutoff)
    assert row['total_nfe'] == row['forward_count']+row['J']
    if trace:
        events = [e for t in row['action_trace'] for e in t['events']]
        assert all(e['raw'] == e['final'] for e in events)
        scored = [e for e in events if e['mode'] == 'fixed_score']
        assert len(scored) == row['scores'] and row['accepts'] == sum(e['committed'] for e in scored)
        for e in scored:
            assert e['slot'] > 0 and 1 <= len(e['visible_slots']) <= 3
            assert e['committed'] == (e['candidate_probability'] >= cutoff)
            assert 0 <= e['candidate_probability'] <= 1
    return row


def score_case(db, controls, case, r):
    tid = r['task_id']
    for name in (B,'M128',A,'C_9',K2,'K1'):
        v = controls[name][tid]
        if v['output'] == r['output']:
            assert v['official_evaluation']['task_id'] == tid
            r.update({k:v[k] for k in ('passed','failure_reason','official_evaluation')},
                     score_source=name+' exact output')
            return
    r.update(db.score(case, r))
    r['score_source'] = 'official cache' if r['score_reused'] else 'official 88062ff 3s'


def quality(engine, cases, controls, db, commit, name, route, cutoff=.9):
    kind = 'quality_'+name
    order = PILOT + [t for t in PROTOCOL['cases'] if t not in PILOT]
    for i,tid in enumerate(order,1):
        if not db.has(kind, name, tid):
            r = generate(engine, cases[tid], name, commit, route, cutoff)
            assert r['J'] == (r['scores'] if route == 'f' else 0)
            assert r['head_calls'] == (r['scores'] if route == 'q' else 0)
            score_case(db, controls, cases[tid], r)
            db.put(kind,r)
        if i % 25 == 0 or i == len(cases):
            progress('generation', config=name, done=i, total=len(cases))
    rows = db.rows(kind)
    assert sorted(v['task_id'] for v in rows) == PROTOCOL['cases']
    write_gzip(OUT/f'actions_{name}.jsonl.gz', (
        dict(task_id=r['task_id'],trace=r.pop('action_trace')) for r in rows))
    write_gzip(OUT/f'quality_{name}.jsonl.gz', rows)
    return {r['task_id']:r for r in rows}


def inputs(tid):
    return LOCAL/'inputs'/(tid.split('/')[-2]+'.pt')


def portable(name):
    return {r['task_id']:r for r in read_jsonl(OUT/f'quality_{name}.jsonl.gz')}
