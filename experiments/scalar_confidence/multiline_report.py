"""Rebuild paired multi-line results from portable case and timing records."""
from collections import Counter, defaultdict
import json
import sqlite3
import sys
import numpy as np

from .multiline import BASELINES, LOCAL, OUT, targets, length, bucket, rotate, read_jsonl, atomic_json, write_gzip
from .stats import paired, draws, ci, wall_difference


def metrics(rows):
    grouped = defaultdict(list)
    tests = Counter()
    totals = Counter()
    for r in rows:
        grouped[int(r['base_task_id'])].append(r)
        hist = {int(k):v for k,v in r['normal_submissions_histogram'].items()}
        o = sum(n*v for n,v in hist.items())
        s = sum(max(n-1,0)*v for n,v in hist.items())
        z = hist.get(0,0)
        assert sum(hist.values()) == o-s+z == r['forward_count'] and r['J']==0
        totals.update(O=o,S=s,Z=z,expand=r['expand_count'],delete=r['delete_count'],
                      scores=r.get('scores',0),accepts=r.get('accepts',0),old_calls=r.get('head_calls',0),
                      unfinished=int(r['stop_reason']!='complete'))
        tests[r.get('source','historical')]+=1
    groups = [grouped[k] for k in sorted(grouped)]
    sizes = np.array([len(v) for v in groups])
    passed = np.array([sum(v['passed'] for v in g) for g in groups])
    cost = np.array([sum(v['forward_count'] for v in g) for g in groups])
    q = 100*passed/sizes
    d = draws(len(groups))
    rs = [v['forward_count'] for v in rows]
    return dict(**totals,n=len(rows),problems=len(groups),passed=int(passed.sum()),
                pass_pct=100*float(passed.sum())/len(rows),Q=float(q.mean()),Q_ci=ci(q[d].mean(1)),
                R=int(cost.sum()),R_mean=float(cost.sum())/len(rows),R_mean_ci=ci(cost[d].sum(1)/sizes[d].sum(1)),
                R_p95_p99_max=np.percentile(rs,[95,99,100]).tolist(),verdicts=tests,
                release=totals['accepts']/totals['scores'] if totals['scores'] else None)


def contrast(new,ref):
    stats = paired(new,ref)
    dr = [v['forward_count']-ref[t]['forward_count'] for t,v in new.items()]
    lo,hi = stats['ci']['Q_pp']
    return dict(**stats, quality='supported' if lo>=-1 else 'outside' if hi< -1 else 'unresolved',
                fewer_R=stats['ci']['R_mean'][1]<0, slow_ge3=sum(d>=3 for d in dr),
                slow_added=sum(d for d in dr if d>=3), faster_saved=-sum(d for d in dr if d<0))


def timing(panel, groups):
    x = {k:np.zeros((164,3)) for k in targets}
    env = json.loads((OUT/'timing_environment.json').read_text())
    previous = 0
    records = list(read_jsonl(OUT/'timing.jsonl.gz'))
    assert len(records)==164*3*3
    for j,r in enumerate(records):
        rep, i = divmod(j//3,164)
        name = rotate(i,rep)[j%3]
        tid = panel[i]
        assert (rep,i,tid,name,env['pid'])==(r['rep'],r['index'],r['task_id'],r['config'],r['pid'])
        assert previous<=r['started_unix_ns']<r['ended_unix_ns']
        previous = r['ended_unix_ns']
        assert all(r[k]==groups[name][tid][k] for k in ('forward_count','scores','head_calls','J'))
        x[name][i,rep] = r['generation_sec']
    data = {}
    for label,mask in [('full',[True]*164), ('crossline',[length(t)>1 for t in panel])]:
        result = {}
        for name,v in x.items():
            a = v[mask]
            result[name] = dict(n=len(a),rounds_s=a.sum(0).tolist(),batch_s=float(a.sum()/3),
                                batch_ci=ci(a.mean(1)[draws(len(a))].sum(1)))
            if name!='S_D':
                pair = wall_difference(x['S_D'][mask],a)
                # The shared single-line utility names the aggregate after its five rounds.
                pair['all_rounds_delta_s'] = pair.pop('five_batch_delta_s')
                pair['ci_all_rounds_s'] = pair.pop('ci_five_s')
                result[name]['student_minus_method'] = pair
        data[label] = result
    others = [sum(int(p.split(',')[0])!=env['pid'] for p in o['compute_processes']) for o in env['observations']]
    data['other_processes_min_max'] = [min(others),max(others)]
    return data


def summarize(groups):
    ids = sorted(groups['A_9'])
    result = {}
    for label in ('crossline','full','1','2-3','4-7','8+'):
        subset = [t for t in ids if label=='full' or (label=='crossline' and length(t)>1) or bucket(length(t))==label]
        arms = {name:{t:rows[t] for t in subset} for name,rows in groups.items()}
        table = {name:metrics(list(rows.values())) for name,rows in arms.items()}
        student = {name:contrast(arms['S_D'],g) for name,g in arms.items() if name!='S_D'} if 'S_D' in arms else {}
        result[label] = dict(metrics=table,student_minus=student)
        if 'M128' in arms:
            result[label]['M128_minus_B'] = contrast(arms['M128'],arms['B_9'])
    return result


def first_change(a,b):
    """Only compare scores while all earlier release decisions still agree."""
    for x,y in zip(a,b):
        assert x[:5]==y[:5]
        if x[-1]!=y[-1]:
            return dict(step=x[0],position=x[1],slot=x[2],candidate=x[3],history=x[4],
                        student=x[5],old=y[5],student_accept=x[6])
    assert len(a)==len(b)
    return None


def changes(groups):
    decisions = {k:{r['task_id']:r['decisions'] for r in read_jsonl(OUT/f'decisions_{k}.jsonl.gz')}
                 for k in ('B_9','S_D')}
    counts = defaultdict(Counter)
    flips = []
    for t,s in groups['S_D'].items():
        if length(t)==1:
            continue
        b = groups['B_9'][t]
        event = first_change(decisions['S_D'][t], decisions['B_9'][t])
        if not event:
            assert s['completion_token_ids']==b['completion_token_ids'] and s['passed']==b['passed']
        outcome = 'win' if s['passed']>b['passed'] else 'loss' if s['passed']<b['passed'] else 'unchanged'
        action = 'same' if not event else 'earlier_release' if event['student_accept'] else 'defer'
        counts[outcome][action] += 1
        if outcome!='unchanged':
            flips.append(dict(task_id=t,lines=length(t),outcome=outcome,first=event,
                              delta_R=s['forward_count']-b['forward_count']))
    write_gzip(OUT/'crossline_flips.jsonl.gz',flips)
    return counts


def panel_report():
    """The preselected timing panel also gives one quality draw per task."""
    ids = json.loads((OUT/'inputs.json').read_text())['panel']
    assert len(ids)==len({t.split('/')[2] for t in ids})==164
    groups = {name:{r['task_id']:r for r in read_jsonl(OUT/f'{name}.jsonl.gz') if r['task_id'] in ids}
              for name in BASELINES.values()}
    with sqlite3.connect(f'file:{LOCAL}/results.sqlite?mode=ro',uri=True) as db:
        for name in targets:
            groups[name] = {}
            for tid in ids:
                payload, = db.execute("SELECT payload FROM results WHERE kind='quality' AND config=? AND case_id=? AND rep=0",
                                      (name,tid)).fetchone()
                r = json.loads(payload)
                assert r['task_id']==r['official_evaluation']['task_id']==tid
                assert r['passed']==r['official_evaluation']['passed']
                groups[name][tid] = r
    assert all(set(g)==set(ids) for g in groups.values())
    report = {}
    for label,selected in [('full',ids),('crossline',[t for t in ids if length(t)>1])]:
        sub = {name:{t:g[t] for t in selected} for name,g in groups.items()}
        report[label] = dict(metrics={name:metrics(list(g.values())) for name,g in sub.items()},
                             student_minus={name:contrast(sub['S_D'],g) for name,g in sub.items() if name!='S_D'})
    assert report['crossline']['metrics']['S_D']['n']==127
    write_gzip(OUT/'panel.jsonl.gz',(groups[k][t] for t in ids for k in targets))
    atomic_json(OUT/'panel.json',report)
    for name,m in report['crossline']['metrics'].items():
        print(name,m['passed'],m['n'],m['R'])


def main():
    inputs = json.loads((OUT/'inputs.json').read_text())
    complete = (OUT/'complete.json').exists()
    labels = list(BASELINES.values())+(targets if complete else [])
    groups = {}
    for name in labels:
        rows = list(read_jsonl(OUT/f'{name}.jsonl.gz'))
        group = {r['task_id']:r for r in rows}
        assert len(rows)==len(group)==5815 and group.keys()==groups.get('K1',group).keys()
        assert all(r['config']==name and r['official_evaluation']['task_id']==t and
                   t.split('/')[2]==r['base_task_id'] and r['passed']==r['official_evaluation']['passed']
                   for t,r in group.items())
        if name in targets:
            seen = set()
            for event in read_jsonl(OUT/f'decisions_{name}.jsonl.gz'):
                tid, seq = event['task_id'],event['decisions']
                assert tid not in seen
                seen.add(tid)
                r = group[tid]
                assert r['scores']==len(seq) and r['accepts']==sum(e[-1] for e in seq)
                assert all(e[6]==(e[5]>=.90) and 0<=e[5]<=1 and 1<=e[4]<=e[2]<=3 for e in seq)
                assert r['head_calls']==(len(seq) if name=='B_9' else 0)
                if r['source'] in groups:
                    ref = groups[r['source']][tid]
                    assert ref['output']==r['output'] and ref['official_evaluation']==r['official_evaluation']
            assert seen==group.keys()
        groups[name] = group
    results = summarize(groups)
    if complete:
        results['timing'] = timing(inputs['panel'], groups)
        results['crossline']['first_change_vs_B'] = changes(groups)
        atomic_json(OUT/'summary.json',results)
    for label in ('crossline','full'):
        for k,r in results[label]['metrics'].items():
            print(label,k,r['passed'],r['n'],round(r['Q'],3),r['R'],round(r['R_mean'],3))
    print('complete' if complete else 'historical controls only')


if __name__=='__main__':
    if sys.argv[1:]==['--panel']:
        panel_report()
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit('expected no arguments or --panel')
