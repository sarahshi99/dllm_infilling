"""Paired source-task inference for archived trajectories and matched pilot."""
import gzip
import io
import json
import subprocess
import sys

import numpy as np

from experiments.context_foundation.common import atomic_json
from . import OUT, OUTPUTS, SEED

MULTI = 'cf33d33ae9557f2f4327e7e28160aa2c593dff1b:analysis_outputs/dreamon_multiline_threshold_20261111_v1/per_case.jsonl.gz'
FIELDS = ('pass', 'O', 'R', 'Z', 'head_calls', 'J', 'expand', 'delete')
COMPARISONS = ('CA','BA','DC','DB')


def archive(ds):
    source = (OUTPUTS/'dreamon_threshold_20261104_v1/per_case.jsonl.gz' if ds == 'single'
              else io.BytesIO(subprocess.check_output(['git', 'show', MULTI], cwd=OUTPUTS)))
    groups = {}
    with gzip.open(source, 'rt') as f:
        for r in map(json.loads, f):
            if ds == 'multi' and not r['crossline']:
                continue
            if r['k'] == 1 or (r['k'] == 2 and r['threshold'] is not None):
                continue
            h = r['normal_submissions_histogram']
            assert r['seed'] == 42 and type(r['passed']) is bool and r['stop_reason'] == 'complete'
            assert sum(h.values()) == r['forward_count']
            assert sum(int(k)*v for k,v in h.items()) == r['normal_token_count']
            rows = groups.setdefault(r['config'], {})
            assert r['task_id'] not in rows
            rows[r['task_id']] = (r['passed'], r['normal_token_count'], r['forward_count'], h.get('0',0),
                                  r['head_calls'], 0, r['expand_count'], r['delete_count'])
    ids = sorted(next(iter(groups.values())))
    assert len(ids) == {'single':1033, 'multi':4782}[ds] and len(groups) == 20
    assert all(set(g) == set(ids) for g in groups.values())
    return ids, {k:np.array([g[t] for t in ids], float) for k,g in groups.items()}


def mix(o, r):
    """Each row holds the fixed policy, then dynamic .80/.90/.95 totals."""
    delta = o[:,1:] - r[:,1:] * (o[:,:1]/r[:,:1])
    assert np.all(np.diff(o[:,1:]/r[:,1:],axis=1) < 0)
    p = np.zeros_like(delta)
    p[delta[:,0]<0, 0] = 1.
    p[delta[:,2]>0, 2] = 1.
    for j in (0,1):
        ok = (delta[:,j] >= 0) & (delta[:,j+1] <= 0)
        lo, hi = delta[ok,j], delta[ok,j+1]
        p[ok,j] = -hi/(lo-hi)
        p[ok,j+1] = 1-p[ok,j]
    assert np.allclose(p.sum(1), 1.)
    return p, (delta[:,0]<0) | (delta[:,2]>0)


def grouped(ids):
    base, idx = np.unique([int(t.split('/')[2]) for t in ids], return_inverse=True)
    n = len(base)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(n, [1/n]*n, size=10000)
    counts = np.vstack((np.ones(n), counts))
    weights = np.eye(n)[idx].T
    return base, idx, weights, counts


def matched(groups, method, design, active):
    base, idx, g, counts = design
    keys = ['left_k2_'+method+'_off'] + ['left_k4_'+method+'_'+v for v in ('080','090','095')]
    raw = np.stack([groups[k] for k in keys], axis=1)
    o = g @ raw[:,:,1]
    r = g @ (raw[:,:,2]-active*raw[:,:,3])
    q = (g @ raw[:,1:,0])/g.sum(1,keepdims=True)
    estimates = np.zeros(len(counts))
    prob = np.zeros((len(idx),3))
    folds = []
    for fold in range(5):
        valid = base%5 == fold
        train = ~valid
        p, clipped = mix(counts[:,train] @ o[train], counts[:,train] @ r[train])
        estimates += np.sum((counts[:,valid] @ q[valid])*p, axis=1)
        prob[valid[idx]] = p[0]
        folds.append(dict(fold=fold, weights=p[0].tolist(), clipped=bool(clipped[0]),
                          bootstrap_clipped=float(clipped[1:].mean())))
    expected = (raw[:,1:,:]*prob[:,:,None]).sum(axis=1)
    return expected, estimates*100/len(base), folds, raw[:,1:,0], prob


def stats(a, g):
    totals = dict(zip(FIELDS,a.sum(0).tolist()))
    o,r,z = (totals[k] for k in ('O','R','Z'))
    return dict(totals, Q=float(np.mean((g @ a[:,0])/g.sum(1))*100), n=len(a),
                width=o/r if r else None, active_width=o/(r-z) if r>z else None)


def interval(delta):
    lo,hi = np.percentile(delta[1:], [2.5,97.5])
    return dict(pp=float(delta[0]), ci=[float(lo),float(hi)])


def compare(rows, design, fitted=None):
    base, _, g, counts = design
    arms = {a:stats(v,g) for a,v in rows.items()}
    q = {a:counts @ ((g @ v[:,0])/g.sum(1))*100/len(base) for a,v in rows.items()}
    if fitted:
        for a in fitted:
            q[a] = fitted[a][1]
            assert abs(q[a][0]-arms[a]['Q']) < 1e-8
    pairs = {}
    for a,b in COMPARISONS:
        u,v = rows[a][:,0],rows[b][:,0]
        wins = float(u @ (1-v))
        if fitted and a+b == 'DB':
            # Couple policy selection by a common uniform draw in each hole.
            _,_,_,du,dp = fitted['D']
            _,_,_,bu,bp = fitted['B']
            dc,bc = dp.cumsum(1),bp.cumsum(1)
            overlap = np.minimum(dc[:,:,None],bc[:,None,:]) - np.maximum((dc-dp)[:,:,None],(bc-bp)[:,None,:])
            wins = float(np.sum(overlap.clip(min=0)*du[:,:,None]*(1-bu[:,None,:])))
        pairs[a+b] = dict(interval(q[a]-q[b]), wins=wins, losses=wins-float((u-v).sum()))
    pairs['interaction'] = interval(q['D']-q['C']-q['B']+q['A'])
    return dict(tasks=len(base), arms=arms, contrasts=pairs)


def history():
    result = {}
    for ds in ('single','multi'):
        ids, groups = archive(ds)
        design = grouped(ids)
        assert len(design[0]) == (164 if ds == 'single' else 127)
        tables = result[ds] = {}
        for order in ('left','global'):
            for fixed,cutoff in [(2,'080'),(2,'090'),(2,'095'),(4,'090')]:
                rows = {a:groups[f'{order}_k{k}_{method}_{cut}'] for a,method,k,cut in [
                    ('A','nohead',fixed,'off'),('B','nohead',4,cutoff),
                    ('C','trained',fixed,'off'),('D','trained',4,cutoff)]}
                tables[f'{order}_K{fixed}_{cutoff}'] = compare(rows, design)
        for active in (False, True):
            fitted = {a:matched(groups, m, design, active) for a,m in [('B','nohead'),('D','trained')]}
            rows = dict(A=groups['left_k2_nohead_off'], C=groups['left_k2_trained_off'],
                        B=fitted['B'][0], D=fitted['D'][0])
            table = compare(rows,design,fitted)
            table['folds'] = {a:v[2] for a,v in fitted.items()}
            table['buckets'] = {}
            if ds == 'multi':
                spans = [t.split('/')[-1].split('_') for t in ids]
                lines = np.array([int(b[1:])-int(a[1:])+1 for a,b in spans])
                for bucket,keep in [('2-3',lines<=3),('4-7',(lines>=4)&(lines<=7)),('8+',lines>=8)]:
                    g = design[2][:,keep]
                    table['buckets'][bucket] = {a:stats(r[keep],g[g.sum(1)>0]) for a,r in rows.items()}
            tables['left_active' if active else 'left_matched'] = table
        print(ds, len(ids), 'complete', flush=True)
    atomic_json(OUT/'history.json',result)


if __name__ == '__main__':
    if sys.argv[1] == 'history':
        history()
    else:
        from .report import report
        report()
