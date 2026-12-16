"""Independent readback. No decoder, training, aggregation or timing helper imports."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/'analysis_outputs'
OUT = Path(os.environ.get('DREAMON_SCALAR_OUT',ROOT/'dreamon_scalar_confidence_20261216_v1'))
HISTORY = ROOT/'dreamon_local_score_20261215_v1'
FORKS = ROOT/'dreamon_candidate_timing_quality_20261208_v1'
PROTOCOL = json.loads((ROOT/'dreamon_fixed_candidate_20261201_v1/protocol.json').read_text())


def files(name):
    return json.loads((OUT/(name+'.json')).read_text())


def rows(name,folder=OUT):
    with gzip.open(folder/(name+'.jsonl.gz'),'rt') as stream:
        yield from map(json.loads,stream)


def weights(n):
    indices = np.random.default_rng(20261215).integers(0,n,size=(10000,n))
    result = np.zeros((10000,n),dtype=np.int64)
    np.add.at(result,(np.arange(len(result))[:,None],indices),1)
    return result


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)


def bounds(x):
    return np.quantile(x,[.025,.975])


def interventions(trained):
    selected = [*rows('main_manifest',FORKS),*rows('targeted_manifest',FORKS)]
    truth = {r['state_id']:r for r in map(json.loads,(OUT/'teacher_228.jsonl').read_text().splitlines())}
    assert len(selected)==len(truth)==228
    for r in selected:
        assert all(truth[r['state_id']][k]==v for k,v in r.items())
    branches = {(r['state_id'],r['seed'],r['accept']):r for r in rows('branches',FORKS)}
    assert len(branches)==1824
    result = files('intervention')
    if trained:
        result.update(files('student_intervention'))
        for r in rows('student_228'):
            truth[r['state_id']].update(r)
    for method,report in result.items():
        for panel,stats in report.items():
            diff = []
            changes=0
            panel_rows = sorted((r for r in selected if r['panel']==panel),key=lambda r:int(r['base_task_id']))
            assert len(panel_rows)==len({r['base_task_id'] for r in panel_rows})==stats['states']
            for r in panel_rows:
                sid = r['state_id']
                accept = truth[sid][method]>=.9
                changes += accept != r['b_accept']
                for seed in range(42,46):
                    a,b = (branches[sid,seed,v] for v in (accept,r['b_accept']))
                    diff.append((int(a['passed'])-int(b['passed']),a['forward_count']-b['forward_count'],
                                 a['output']!=b['output']))
            mat = np.array(diff)
            assert changes==stats['changes']
            assert int(mat[:,1].sum())==stats['sum_R'] and int(mat[:,2].sum())==stats['changed_outputs']
            assert int((mat[:,0]>0).sum())==stats['wins'] and int((mat[:,0]<0).sum())==stats['losses']
            means = mat.reshape(-1,4,3).mean(1)[:,:2]
            check(means.mean(0),[stats['mean_pass'],stats['mean_R']])
            sample = weights(len(means))@means/len(means)
            check(bounds(sample[:,0]),stats['ci_pass'])
            check(bounds(sample[:,1]),stats['ci_R'])
    assert result['q']['main']['changes']==0 and result['p']['main']['changes']==25
    assert result['p']['main']['sum_R']==28
    return len(result)


def traces(label,group):
    seen = set()
    for r in rows('actions_'+label):
        tid = r['task_id']
        assert tid not in seen
        seen.add(tid)
        a = group[tid]
        assert len(r['trace'])==a['forward_count']
        n=accepted=0
        counts = Counter()
        for i,t in enumerate(r['trace']):
            assert i==t['round']
            blocked = set()
            for e in t['events']:
                assert e['raw']==e['final'] and e['chain'] not in blocked
                assert e['key'][1:5] == [42,tid,i,e['position']]
                if e['slot']==0:
                    assert not e.get('rejected')
                if e['mode']=='fixed_score':
                    assert e['slot'] and e['visible_slots']
                    assert all(j<e['slot'] and t['chains'][j]==e['chain'] for j in e['visible_slots'])
                    n+=1
                    accepted+=e['committed']
                    assert e['committed']==(e['candidate_probability']>=a['score_threshold'])
                elif e.get('candidate_probability') is not None:
                    assert e['committed']==(e['candidate_probability']>=.9)
                if e.get('rejected'):
                    blocked.add(e['chain'])
            counts['expand'] += len(t['expand'])
            counts['delete'] += len(t['delete'])
        assert counts['expand']==a['expand_count'] and counts['delete']==a['delete_count']
        assert n==a['scores'] and accepted==a['accepts']
        assert a['J']==(n if label=='Teacher' else 0)
        assert a['head_calls']==(n if label=='Q_match' else 0)
    assert len(seen)==1033


def quality(w,trained):
    table = files('quality_summary')
    pairs = files('paired')
    groups = defaultdict(dict)
    for r in rows('quality',HISTORY):
        groups[r['config']][r['task_id']] = r
    targets = {'Teacher':{}}
    if trained:
        targets.update(files('generation_plan')['targets'])
    for label,spec in targets.items():
        if spec.get('reuse'):
            groups[label] = groups[spec['reuse']]
        else:
            groups[label] = {r['task_id']:r for r in rows('quality_'+label)}
            traces(label,groups[label])
    assert set(groups)==set(table)
    evaluated = {}
    cached = []
    old = 0
    for name,spec in targets.items():
        if spec.get('reuse'):
            continue
        for tid,r in groups[name].items():
            key = (tid,r['output'])
            origin = r['score_source']
            if origin=='official 88062ff 3s':
                assert key not in evaluated
                evaluated[key] = r['official_evaluation']
            elif origin=='official cache':
                cached.append((key,r['official_evaluation']))
            else:
                assert origin.endswith(' exact output')
                prior = groups[origin.removesuffix(' exact output')][tid]
                assert r['output']==prior['output'] and r['official_evaluation']==prior['official_evaluation']
                old+=1
    assert all(evaluated[key]==verdict for key,verdict in cached)
    vectors = {}
    sizes = np.bincount([int(t.split('/')[-2]) for t in PROTOCOL['cases']])
    for label,group in groups.items():
        assert sorted(group)==PROTOCOL['cases']
        passed = np.zeros(164)
        cost = np.zeros(164)
        for tid,r in group.items():
            i = int(tid.split('/')[-2])
            assert r['official_evaluation']['task_id']==tid and r['passed']==r['official_evaluation']['passed']
            hist = {int(k):v for k,v in r['normal_submissions_histogram'].items()}
            assert sum(k*v for k,v in hist.items())==r['O']
            assert sum(max(k-1,0)*v for k,v in hist.items())==r['S'] and hist.get(0,0)==r['Z']
            assert sum(hist.values())==r['forward_count']==r['O']-r['S']+r['Z']
            passed[i]+=r['passed']
            cost[i]+=r['forward_count']
        q = passed*100/sizes
        vectors[label] = (q,cost)
        s = table[label]
        check([q.mean(),passed.sum(),cost.sum(),cost.sum()/1033],[s['Q_pct'],s['passed'],s['forward_count'],s['R_mean']])
        check(bounds(w@q/164),s['Q_ci'])
        check(bounds((w@cost)/(w@sizes)),s['R_mean_ci'])
        check((6761-cost.sum())/725,s['fraction_retained'])
    comparisons = 0
    for name,other in pairs.items():
        for ref,s in other.items():
            dq,dr = (a-b for a,b in zip(vectors[name],vectors[ref]))
            check([dq.mean(),dr.sum(),dr.sum()/1033],[s['Q_pp'],s['R_total'],s['R_mean']])
            check(bounds(w@dq/164),s['ci']['Q_pp'])
            check(bounds((w@dr)/(w@sizes)),s['ci']['R_mean'])
            check(bounds(w@dr),s['ci']['R_total'])
            a,b = groups[name],groups[ref]
            assert sum(a[t]['passed']>b[t]['passed'] for t in a)==s['wins']
            assert sum(a[t]['passed']<b[t]['passed'] for t in a)==s['losses']
            assert sum(a[t]['completion_token_ids']==b[t]['completion_token_ids'] for t in a)==s['same_tokens']
            comparisons += 1
    main = files('intervention')['fresh']['main']
    stop = main['mean_pass']<=0 and main['mean_R']>=0
    for name in ('A_9','B_9'):
        s = pairs['Teacher'][name]
        stop &= s['ci']['Q_pp'][1]<-1 and s['ci']['R_mean'][0]>0
    assert bool(stop) != trained
    return dict(policies=len(groups),comparison_intervals=comparisons,rows=len(groups)*1033,
                exact_historical=old,official_new=len(evaluated),official_reused=len(cached))


def selection():
    choice,cal = files('selection'),files('calibration')
    groups = {r['problem_group_id']:r['role'] for r in rows('groups')}
    assert Counter(groups.values())==files('split')['groups']
    n = 0
    for r in rows('bank_keys'):
        assert groups[r['group']]==r['role']
        if 'excluded' not in r:
            n+=1
    assert n==files('bank')['kept']
    for a in rows('bank_audit'):
        assert max(a['max_abs'].values())==0 and a['y']==a['replayed_y']
    curves = [json.loads(p.read_text()) for p in (OUT/'curves').glob('*.json')]
    for r in curves:
        assert len(r['curve'])==6 and r['best']==min(r['curve'],key=lambda v:(v['loss'],v['epoch']))['epoch']
        assert r['curve'][0]['max_p_error']<2e-7
    assert len(curves)==len(choice['screen'])+4
    common = list(rows('common_predictions'))
    independent = [r for r in common if r['role']=='calibration']
    assert len(independent)==cal['n']
    target = sum(r['students'][cal['primary']]>=.9 for r in independent)
    assert target==cal['target']
    for field in ('p','q'):
        scores = sorted(r[field] for r in independent)
        points = [(abs(len(scores)-i-target),abs(s-.9),-s) for i,s in enumerate(scores) if i==0 or s!=scores[i-1]]
        assert -min(points)[2]==cal[field]['threshold']
    ranks = {}
    for name,info in choice['screen'].items():
        loss = defaultdict(list)
        k = name+'_20261216'
        disagree=0
        for r in common:
            assert r['role']==groups[r['group']]!='train'
            if r['role']=='selection':
                loss[r['group']].append(r['losses'][k])
                disagree+= (r['students'][k]>=.9)!=(r['f']>=.9)
        check(np.mean([np.mean(x) for x in loss.values()]),info['loss'])
        assert disagree==info['disagreements']
        ranks[name]=(info['loss'],disagree,info['wall_ns'],info['parameters'])
    seven = ['S_A','S_B','S_C','S_D','S_E','S_C0','S_C1']
    assert min(seven,key=ranks.get)==choice['winner']
    assert min(choice['eligible'],key=ranks.get)==choice['control']
    for policy,data in [('common',common),('own',list(rows('own_predictions')))]:
        stats = files('same_state')[policy]['all']
        f = np.array([r['f'] for r in data])
        for name,record in stats.items():
            actual = np.array([r[name] if name in ('p','q','M128') else r['students'][name] for r in data])
            check(abs(actual-f).mean(),record['mae'])
            assert int(((actual>=.90)&(f<.90)).sum())==record['wrong_accept']
            assert int(((actual<.90)&(f>=.90)).sum())==record['wrong_defer']
        assert all(r['role']==groups[r['group']]!='train' for r in data)
    return dict(curves=len(curves),training_cache=n,common=len(common),calibration=len(independent))


def timing(w):
    window,summary = files('timing_window'),files('timing_summary')
    assert window['pid'] == files('environment_'+window['session'].split('-')[0])['model_metadata']['pid']
    primary = window['primary']
    panel = PROTOCOL['timing_cases']
    assert len(panel)==len(set(t.split('/')[-2] for t in panel))==164
    for source,field in [('timing','generation'),('scoring','scores')]:
        names = [primary,'B_9','M128','A_9','K2_9'] if source=='timing' else ['B_9','M128',primary]
        times = {k:np.zeros((5,164)) for k in names}
        cases = Counter()
        calls = Counter()
        last = 0
        for r in rows(source):
            t,j=r['task_id'],r['rep']
            i = panel.index(t)
            idx = int(t.split('/')[-2])
            c = cases[t,j]
            expected = [names[(i+j+c+offset)%len(names)] for offset in range(len(names))]
            assert r['order']==expected
            cases[t,j]+=1
            for name in expected:
                if source=='timing':
                    v = r['measurements'][name]
                    assert last<=v['started_unix_ns']<v['ended_unix_ns']
                    last=v['ended_unix_ns']
                    assert v['J']==0 and v['head_calls']==(v['scores'] if name=='B_9' else 0)
                    times[name][j,idx] += v['generation_sec']
                    if name=='B_9':
                        calls[j]+=v['scores']
                        calls[j+5]+=v['forward_count']
                else:
                    times[name][j,idx]+=r['ns'][name]/1e9
        if source=='timing':
            assert len(cases)==820 and set(cases.values())=={1}
            assert all(calls[j]==1281 and calls[j+5]==1395 for j in range(5))
        else:
            assert sum(cases.values())==6405
        for name,x in times.items():
            s = summary[field][name]
            check(x.sum(1),s['rounds_s'])
            check(x.sum()/5,s['batch_s'])
            check(bounds((w@x.T).mean(1)),s['batch_ci'])
            if name!=primary:
                pair = s['primary_minus_method']
                diff = times[primary]-x
                check(diff.sum()/5,pair['mean_batch_delta_s'])
                check(bounds((w@diff.T).mean(1)),pair['ci_s'])
                check(bounds((w@diff.T).sum(1)),pair['ci_five_s'])
    return dict(qualifying_calls=1281*5,decodes=164*5*5,timing_processes=1)


def check_focus():
    info = files('focus_summary')
    targets = files('generation_plan')['targets']
    expected = {}
    for name in ['Teacher',*targets]:
        if targets.get(name,{}).get('reuse'):
            continue
        for r in rows('divergence_'+name):
            if r['delta_pass'] or r['delta_R']>=3:
                expected[name,r['task_id']] = r
    unique = {}
    assert len(expected)==info['records']
    same = 0
    counts = defaultdict(Counter)
    for r in rows('focus'):
        name,e = r['config'],r['first']
        assert all(r[k]==v for k,v in expected.pop((name,r['task_id'])).items())
        accept = e['score']>=targets.get(name,{}).get('cutoff',.9)
        assert accept==(e['direction']=='extra_accept') and accept!=(e['q']>=.9)
        assert unique.setdefault(e['state_id'],r['f'])==r['f']
        if r['full_teacher_same_state'] is not None:
            assert r['full_teacher_same_state']==r['f']
            same+=1
        if name=='Teacher':
            assert r['f']==e['score']
        label = 'agree' if accept==(r['f']>=.9) else ('wrong_accept' if accept else 'wrong_defer')
        assert r['error']==label
        for bucket,flag in [('rescue',r['delta_pass']>0),('regress',r['delta_pass']<0),('slow',r['delta_R']>=3)]:
            if flag:
                counts[name,bucket][label]+=1
    assert not expected and same==info['verified_same_prefix'] and len(unique)==info['total_unique_states']
    for name,buckets in info['summaries'].items():
        for bucket,s in buckets.items():
            assert counts[name,bucket]==s['error'] and sum(s['error'].values())==s['n']
    return dict(focus_records=info['records'],diagnostic_states=len(unique),teacher_matches=same)


def main():
    trained = files('decision')['decision']=='TRAIN'
    w = weights(164)
    result = dict(intervention_methods=interventions(trained),**quality(w,trained))
    if trained:
        result.update(selection(),**timing(w))
        if (OUT/'focus_summary.json').exists():
            result.update(check_focus())
    result['verified']=True
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    main()
