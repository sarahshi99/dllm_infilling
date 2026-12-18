"""Check the pinned judge and independently recalculate the multi-line comparisons."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[2]/'analysis_outputs/dreamon_scalar_multiline_20261217_v1'


def rows(name):
    with gzip.open(OUT/(name+'.jsonl.gz'),'rt') as f:
        yield from map(json.loads,f)


def smoke():
    from experiments.k4_batch_common import population
    from experiments.run_k4_multiline_stage import official_evaluate
    metadata = json.loads((OUT/'inputs.json').read_text())
    inputs = {v['task_id']:v for v in population('multi-line')}
    original = {v['task_id']:v for v in rows('A_9')}
    for tid in metadata['smoke']:
        judged = official_evaluate(inputs[tid],original[tid]['output'])
        assert judged['passed']==original[tid]['passed']
        print(tid,judged['passed'],judged['evaluator_sec'],flush=True)


def weights(n):
    idx = np.random.default_rng(20261215).integers(n,size=(10000,n))
    return np.array([np.bincount(i,minlength=n) for i in idx])


def check_rows(groups):
    all_ids = set(groups['K1'])
    assert len(all_ids)==5815
    official = {}
    reused = []
    for name,group in groups.items():
        assert set(group)==all_ids
        for t,r in group.items():
            verdict = r['official_evaluation']
            assert t==verdict['task_id'] and r['passed']==verdict['passed']
            assert r['forward_count']==sum(r['normal_submissions_histogram'].values())
            if name not in ('S_D','B_9','M128'):
                continue
            assert r['total_nfe']==r['forward_count']==r['O']-r['S']+r['Z']
            assert r['J']==0 and r['head_calls']==(r['scores'] if name=='B_9' else 0)
            assert r['local_calls']==(r['scores'] if name=='M128' else 0)
            assert (r['method'],r['seed'],r['k'],r['threshold'])==('fixed',42,4,.9)
            k = (t,r['output'])
            if r['source']=='official':
                assert k not in official
                official[k] = verdict
            elif r['source']=='cache':
                reused.append((k,verdict))
            else:
                ref = groups[r['source']][t]
                assert ref['output']==r['output'] and ref['official_evaluation']==verdict
    assert all(official[k]==v for k,v in reused)
    return len(official),len(reused)


def verify():
    summary = json.loads((OUT/'summary.json').read_text())
    labels = ('K1','K2_9','A_9','C_9','S_D','M128','B_9')
    groups = {k:{r['task_id']:r for r in rows(k)} for k in labels}
    fresh, cached = check_rows(groups)
    n_pairs = 0
    ids = sorted(groups['K1'])
    spans = np.array([int(t.split('_L')[-1])-int(t.split('/L')[-1].split('_')[0])+1 for t in ids])
    for label,mask in [('full',spans>=1),('crossline',spans>1),('1',spans==1),('2-3',(spans>=2)&(spans<=3)),
                       ('4-7',(spans>=4)&(spans<=7)),('8+',spans>=8)]:
        selected = np.array(ids)[mask]
        _,index,n = np.unique([int(t.split('/')[2]) for t in selected],return_inverse=True,return_counts=True)
        w = weights(len(n))
        vectors = {}
        for name,g in groups.items():
            passed = np.array([int(g[t]['passed']) for t in selected])
            cost = np.array([g[t]['forward_count'] for t in selected])
            q = 100*np.bincount(index,weights=passed)/n
            r = np.bincount(index,weights=cost)
            v = summary[label]['metrics'][name]
            np.testing.assert_allclose([len(n),len(selected),passed.sum(),q.mean(),r.sum(),cost.mean()],
                                       [v[k] for k in ('problems','n','passed','Q','R','R_mean')])
            vectors[name] = (q,r,passed)
        for name,expect in summary[label]['student_minus'].items():
            dq,dr,dp = (x-y for x,y in zip(vectors['S_D'],vectors[name]))
            assert (int((dp>0).sum()),int((dp<0).sum()))==(expect['wins'],expect['losses'])
            np.testing.assert_allclose([dq.mean(),dr.sum(),dr.sum()/n.sum()],
                                       [expect['Q_pp'],expect['R_total'],expect['R_mean']],atol=1e-9)
            for field,samples in [('Q_pp',w@dq/len(n)),('R_mean',(w@dr)/(w@n))]:
                np.testing.assert_allclose(np.quantile(samples,[.025,.975]),expect['ci'][field],atol=1e-9)
            n_pairs+=1
    flips = {r['task_id']:r for r in rows('crossline_flips')}
    assert set(flips)=={t for t,n in zip(ids,spans) if n>1 and groups['B_9'][t]['passed']!=groups['S_D'][t]['passed']}
    for t,r in flips.items():
        assert r['first']['student_accept']==(r['first']['student']>=.9)!=(r['first']['old']>=.9)
        assert (r['outcome']=='win')==groups['S_D'][t]['passed']
    panel = json.loads((OUT/'inputs.json').read_text())['panel']
    retained = list(rows('panel'))
    assert len(retained)==492
    for r in retained:
        assert r['task_id'] in panel
        record = r.copy()
        record.pop('decisions')
        assert record==groups[r['config']][r['task_id']]
    times = list(rows('timing'))
    assert len({(v['task_id'],v['config'],v['rep']) for v in times})==len(times)==1476
    assert len({v['pid'] for v in times})==1
    for label in ['full','crossline']:
        ts = [t for t in panel if label=='full' or len(set(t.split('/')[-1].split('_')))>1]
        assert len(ts)==(164 if label=='full' else 127)
        w = weights(len(ts))
        for name,ref in summary['timing'][label].items():
            a = np.array([[v['generation_sec'] for v in times if v['task_id']==t and v['config']==name] for t in ts])
            np.testing.assert_allclose(a.sum(0),ref['rounds_s'])
            if name!='S_D':
                diff = np.array([sum(v['generation_sec'] for v in times if v['task_id']==t and v['config']=='S_D') for t in ts])/3-a.mean(1)
                pair = ref['student_minus_method']
                np.testing.assert_allclose(diff.sum(),pair['mean_batch_delta_s'])
                np.testing.assert_allclose(np.quantile(w@diff,[.025,.975]),pair['ci_s'])
    result = dict(verified=True,paired_comparisons=n_pairs,cases=len(ids),rows=len(ids)*len(groups),
                  official_new=fresh,official_cached=cached,timing_decodes=len(times),
                  crossline_flips=len(flips),panel_rows=len(retained))
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    {'smoke':smoke, 'verify':verify}[sys.argv[1]]()
