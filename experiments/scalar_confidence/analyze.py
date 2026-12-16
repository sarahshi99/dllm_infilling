"""Rebuild quality, common-state errors and timing from portable event and row files."""
from collections import Counter, defaultdict
import json
import numpy as np

from .common import A,B,F,K2,OUT,LAST,PANEL,PROTOCOL,read_jsonl,write_gzip,atomic_json,refs,portable
from .stats import ci,draws,paired,wall_difference
from .train import group_mean


def get(name):
    return json.loads((OUT/(name+'.json')).read_text())


def score_arrays(rows):
    scores = {k:np.array([r[k] for r in rows]) for k in ('p','q','M128','f')}
    scores.update({k:np.array([r['students'][k] for r in rows]) for k in rows[0]['students']})
    return scores


def equal_count(rows,primary):
    scores = score_arrays(rows)
    n = int((scores[primary]>=.9).sum())
    ref = set(np.flatnonzero(scores[primary]>=.9).tolist())
    teacher = set(np.flatnonzero(scores['f']>=.9).tolist())
    report = {}
    for name,a in scores.items():
        order = np.argsort(-a,kind='stable')
        chosen = set(order[:n].tolist())
        report[name] = dict(n=len(rows),accepted=n,swaps=len(chosen-ref),different=len(chosen^ref),
            only_method=sorted(chosen-ref),only_student=sorted(ref-chosen),
            disagree_teacher=len(chosen^teacher),chosen_teacher=len(chosen&teacher),
            tie_at_cut=bool(0<n<len(rows) and a[order[n-1]] == a[order[n]]))
    return report


def same_state(rows):
    scores = score_arrays(rows)
    f,p = scores['f'],scores['p']
    h = np.array([r['history'] for r in rows])
    ids = np.array([r['group'] for r in rows])
    subsets = dict(all=np.ones(len(f),bool),up=f>p,down=f<p,unchanged=f==p,
                   near=abs(f-.90)<=.05,far=abs(f-.90)>.05,H1=h==1,H2=h==2,H3=h==3)
    for role in ('selection','calibration'):
        subsets[role] = np.array([r.get('role')==role for r in rows])
    result = defaultdict(dict)
    for name,a in scores.items():
        if name=='f':
            continue
        if name in rows[0]['losses']:
            loss = np.array([r['losses'][name] for r in rows])
        else:
            v = np.clip(a,1e-12,1-1e-12)
            loss = -f*np.log(v)-(1-f)*np.log1p(-v)
        for label,mask in subsets.items():
            if not mask.any():
                continue
            keep,truth = a[mask]>=.9,f[mask]>=.9
            n = int(mask.sum())
            fp,fn = int((keep & ~truth).sum()),int((~keep & truth).sum())
            result[label][name] = dict(n=n,groups=len(set(ids[mask])),
                mae=float(abs(a[mask]-f[mask]).mean()),loss=float(loss[mask].mean()),
                group_loss=group_mean(loss[mask],ids[mask]),accepted=int(keep.sum()),
                release=float(keep.mean()),teacher_accept=int(truth.sum()),teacher_rate=float(truth.mean()),
                wrong_accept=fp,wrong_defer=fn,wrong_accept_rate=fp/n,wrong_defer_rate=fn/n,
                disagreement=(fp+fn)/n)
    return result


def same_state_report(primary):
    summaries = {}
    for policy in ('common','own'):
        rows = list(read_jsonl(OUT/f'{policy}_predictions.jsonl.gz'))
        summaries[policy] = same_state(rows)
        if policy=='common':
            write_gzip(OUT/'equal_count.jsonl.gz',(
                dict(population=role,comparisons=equal_count(
                    [r for r in rows if role=='all' or r['role']==role],primary))
                for role in ('all','selection','calibration')))
            recent = {}
            for h in (2,3):
                subset = [r for r in rows if r['history']==h and r['role']=='selection']
                a = np.array([r['f'] for r in subset])
                b = np.array([r['recent'] for r in subset])
                recent[h] = dict(n=len(a),mean_signed=float((a-b).mean()),mean_abs=float(abs(a-b).mean()),
                    p95_abs=float(np.percentile(abs(a-b),95)),changed=int(((a>=.9)!=(b>=.9)).sum()),
                    change_rate=float(((a>=.9)!=(b>=.9)).mean()),
                    full_more=int(((a>=.9)&(b<.9)).sum()),full_less=int(((a<.9)&(b>=.9)).sum()))
            atomic_json(OUT/'recent_teacher.json',recent)
    atomic_json(OUT/'same_state.json',summaries)
    data = list(read_jsonl(OUT/'bank_keys.jsonl.gz'))
    shift = {}
    for domain,rows in [('train',[r for r in data if r['role']=='train' and 'excluded' not in r]),
                        ('selection_cache',[r for r in data if r['role']=='selection' and 'excluded' not in r]),
                        *[(name,list(read_jsonl(OUT/f'{name}_states.jsonl.gz'))) for name in ('common','own')]]:
        n = len(rows)
        h = Counter(r.get('history',r.get('history_length')) for r in rows)
        shift[domain] = dict(n=n,history={str(i):h[i]/n for i in (1,2,3)},
            p=float(np.mean([r['p'] for r in rows])),f=float(np.mean([r['f'] for r in rows])),
            p_accept=sum(r['p']>=.9 for r in rows)/n,f_accept=sum(r['f']>=.9 for r in rows)/n,
            near=sum(abs(r['f']-.9)<=.05 for r in rows)/n)
    atomic_json(OUT/'shift.json',shift)


def first_action(new,old):
    for a,b in zip(new,old,strict=True):
        assert a['selected']==b['selected'] and a['round']==b['round']
        for u,v in zip(a['events'],b['events'],strict=True):
            assert all(u[k]==v[k] for k in ('key','position','slot','raw','final'))
            if u.get('committed') != v.get('committed'):
                assert u['mode']==v['mode']=='fixed_score'
                return dict(round=a['round'],slot=u['slot'],target=u['position'],candidate=u['raw'],
                            key=u['key'],score=u['candidate_probability'],q=v['candidate_probability'],
                            direction='extra_accept' if u['committed'] else 'extra_defer')
    return None


def operations(turns,start):
    return [dict(round=t['round'],expand=t['expand'],delete=t['delete'],dynamic=t['dynamic_length'])
            for t in turns[start:] if t['expand'] or t['delete']]


def divergences(name,group,base,original,pool):
    traces = {r['task_id']:r['trace'] for r in read_jsonl(OUT/f'actions_{name}.jsonl.gz')}
    assert traces.keys()==original.keys()==group.keys()
    rows = []
    for tid,a in group.items():
        b = base[tid]
        dr = a['forward_count']-b['forward_count']
        dq = int(a['passed'])-int(b['passed'])
        new,old = traces[tid],original[tid]
        first = first_action(new,old)
        if first is None:
            assert a['completion_token_ids']==b['completion_token_ids'] and dr==0 and dq==0
            continue
        start = first['round']
        e = next(v for v in pool[tid] if v['round']==start and v['slot']==first['slot'])
        assert first['key'] == e['key'] and first['q']==e['q']
        first.update(state_id=e['state_id'],p=e['p'],chain_prefix=e['chain_prefix'])
        after,prior = operations(new,start),operations(old,start)
        rows.append(dict(task_id=tid,first=first,delta_pass=dq,delta_R=dr,
            focus=bool(dq or dr>=3),same_tokens=a['completion_token_ids']==b['completion_token_ids'],
            R=a['forward_count'],R_B=b['forward_count'],after=after,after_B=prior,
            old_output=b['output'],output=a['output'],**{'delta_'+k:a[k]-b[k] for k in
                ('O','S','Z','expand_count','delete_count')}))
    write_gzip(OUT/f'divergence_{name}.jsonl.gz',rows)
    count = Counter(r['first']['direction'] for r in rows)
    high = [r for r in rows if r['delta_R']>=3]
    diffs = [r['delta_R'] for r in rows]
    return dict(changed_paths=len(rows),directions=count,tail_ge3=len(high),
                tail_R=sum(r['delta_R'] for r in high),tail_delta_pass=sum(r['delta_pass'] for r in high),
                tail_structural=sum(bool(r['delta_expand_count'] or r['delta_delete_count']) for r in high),
                slower_R=sum(max(0,v) for v in diffs),faster_R=sum(min(0,v) for v in diffs),
                net_without_ge3=sum(v for v in diffs if v<3),
                extremes=[(r['task_id'],r['delta_R']) for r in
                          sorted(rows,key=lambda r:-abs(r['delta_R']))[:10]],
                structure_count_change=sum(bool(r['delta_expand_count'] or r['delta_delete_count']) for r in rows),
                wins=sum(r['delta_pass']==1 for r in rows),losses=sum(r['delta_pass']==-1 for r in rows))


def totals(group):
    assert sorted(group)==PROTOCOL['cases']
    data = list(group.values())
    values = {k:sum(v[k] for v in data) for k in
              ('passed','forward_count','scores','head_calls','J','total_nfe','O','S','Z',
               'expand_count','delete_count','final_remaining_masks')}
    r = np.array([v['forward_count'] for v in data])
    ix = np.array([int(v['base_task_id']) for v in data])
    n = np.bincount(ix)
    assert len(n)==164 and n.min()>0
    rates = np.bincount(ix,weights=[v['passed'] for v in data])/n
    sums = np.bincount(ix,weights=r)
    boot = draws(164)
    accepts = sum(v['accepts'] for v in data) if all('accepts' in v for v in data) else None
    assert all(v['forward_count']==v['O']-v['S']+v['Z']==v['total_nfe']-v['J'] for v in data)
    values.update(Q_pct=float(rates.mean()*100),Q_ci=ci(100*rates[boot].mean(1)),
        R_mean=float(r.mean()),R_mean_ci=ci(sums[boot].sum(1)/n[boot].sum(1)),R_total_ci=ci(sums[boot].sum(1)),
        unfinished=sum(v['stop_reason']!='complete' for v in data),
        accepts=accepts,release=(accepts/values['scores'] if accepts is not None and values['scores'] else None),
        R_p95=float(np.quantile(r,.95)),R_p99=float(np.quantile(r,.99)),R_max=int(r.max()),
        R_ge20=int((r>=20).sum()),R_ge20_total=int(r[r>=20].sum()),n=len(data),
        evaluation=Counter(v.get('score_source','historical') for v in data))
    return values


def quality_report(plan):
    groups,pool = refs()
    original = {r['task_id']:r['trace'] for r in read_jsonl(LAST/'b_actions.jsonl.gz')}
    for r in read_jsonl(LAST/'local_actions.jsonl.gz'):
        v = groups['M128'][r['task_id']]
        decisions = [e for t in r['trace'] for e in t['events'] if e['mode']=='fixed_score']
        assert len(decisions)==v['scores']
        v['accepts'] = sum(e['committed'] for e in decisions)
    groups[F] = portable(F)
    variants = [F]
    for label,spec in plan.get('targets',{}).items():
        groups[label] = groups[spec['reuse']] if spec.get('reuse') else portable(label)
        variants.append(label)
    summary = {name:totals(g) for name,g in groups.items()}
    denominator = summary[A]['forward_count']-summary[B]['forward_count']
    assert denominator==725
    for v in summary.values():
        v['fraction_retained'] = (summary[A]['forward_count']-v['forward_count'])/denominator
    contrasts = {}
    for name in variants:
        comparisons = {}
        for ref,baseline in groups.items():
            if ref==name:
                continue
            d = paired(groups[name],baseline)
            lo,hi = d['ci']['Q_pp']
            d.update(tolerance='supported' if lo>=-1 else 'outside' if hi< -1 else 'unresolved',
                     fewer_R=d['ci']['R_mean'][1]<0,more_R=d['ci']['R_mean'][0]>0,
                     delta_J=summary[name]['J']-summary[ref]['J'])
            if summary[name]['release'] is not None and summary[ref]['release'] is not None:
                d['release_gap']=summary[name]['release']-summary[ref]['release']
            comparisons[ref]=d
        contrasts[name] = comparisons
    tails = {name:divergences(name,groups[name],groups[B],original,pool) for name in variants
             if not plan.get('targets',{}).get(name,{}).get('reuse')}
    for name,v in tails.items():
        assert v['wins']==contrasts[name][B]['wins'] and v['losses']==contrasts[name][B]['losses']
        assert v['slower_R']+v['faster_R']==contrasts[name][B]['R_total']
    atomic_json(OUT/'quality_summary.json',summary)
    atomic_json(OUT/'paired.json',contrasts)
    atomic_json(OUT/'tails.json',tails)


def summarize_time(arrays,primary):
    result = {}
    for name,x in arrays.items():
        vec = x.mean(1)
        reps = x.sum(0)
        stats = dict(rounds_s=reps.tolist(),five_batches_s=float(x.sum()),batch_s=float(vec.sum()),
                     batch_ci=ci(vec[draws(164)].sum(1)))
        if name != primary:
            diff = wall_difference(arrays[primary],x)
            diff['faster'] = diff['ci_s'][1]<0
            diff['slower'] = diff['ci_s'][0]>0
            diff['speed_ci'] = ci(vec[draws(164)].sum(1)/arrays[primary].mean(1)[draws(164)].sum(1))
            stats['primary_minus_method']=diff
        result[name]=stats
    return result


def timing_report(primary):
    panel = {t:int(t.split('/')[-2]) for t in PANEL}
    generation,modules = defaultdict(lambda:np.zeros((164,5))),defaultdict(lambda:np.zeros((164,5)))
    counts = defaultdict(Counter)
    records = list(read_jsonl(OUT/'timing.jsonl.gz'))
    assert len(records)==len({(r['rep'],r['task_id']) for r in records})==820
    for r in records:
        i,j = panel[r['task_id']],r['rep']
        for k,a in r['measurements'].items():
            assert a['J']==0
            generation[k][i,j] = a['generation_sec']
            counts[k][j] += a['forward_count']
    rows = list(read_jsonl(OUT/'scoring.jsonl.gz'))
    assert len(rows)==len({(r['rep'],r['state_id']) for r in rows})==6405
    for r in rows:
        for k,dt in r['ns'].items():
            modules[k][panel[r['task_id']],r['rep']] += dt*1e-9
    assert all(len(set(v.values()))==1 for v in counts.values())
    env = get('timing_window')
    load = list(read_jsonl(OUT/'load.jsonl.gz'))
    others = [sum(int(p.split(',')[0])!=env['pid'] for p in r['compute_processes']) for r in load]
    devices = [r['devices'][0].split(',') for r in load]
    report = dict(generation=summarize_time(generation,primary),scores=summarize_time(modules,primary),
                  forwards={k:v[0] for k,v in counts.items()},primary=primary,
                  load=dict(observations=len(load),other_processes=[min(others),max(others)],
                            utilization_percent=np.percentile([int(v[5]) for v in devices],[0,50,100]).tolist(),
                            used_MiB=np.percentile([int(v[4]) for v in devices],[0,50,100]).tolist()))
    for v in report['scores'].values():
        v['us_per_call'] = v['batch_s']*1e6/1281
    atomic_json(OUT/'timing_summary.json',report)


def main():
    stop = get('decision')['decision']=='STOP_CURRENT_RECIPE'
    plan = {} if stop else get('generation_plan')
    quality_report(plan)
    if not stop:
        same_state_report(plan['primary'])
        timing_report(plan['primary'])
    print('Recomputed',len(get('quality_summary')),'policies')


if __name__=='__main__':
    main()
