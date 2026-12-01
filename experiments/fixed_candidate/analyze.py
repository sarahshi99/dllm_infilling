"""Portable recomputation: compact quality/timing records -> cluster intervals.

No model, GPU, raw trajectory or local SQLite is required by this module.
"""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

DEFAULT = Path(__file__).resolve().parents[2]/'analysis_outputs/dreamon_fixed_candidate_20261201_v1'


def read(path):
    if not path.exists():
        return []
    with gzip.open(path,'rt') as f:
        return [json.loads(s) for s in f]


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def accounting(r):
    hist = {int(k):v for k,v in r['normal_submissions_histogram'].items()}
    o = r['normal_token_count']
    s = sum(max(0,k-1)*v for k,v in hist.items())
    z = hist.get(0,0)
    assert r['forward_count']==o-s+z,(r['config'],r['task_id'])
    return o,s,z


def tails(values):
    a = np.asarray(values,dtype=float)
    return {k:float(v) for k,v in zip(['min','p50','p90','p95','p99','max'],np.quantile(a,[0,.5,.9,.95,.99,1]))}


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['base_task_id']].append(r)
    acc = [accounting(r) for r in rows]
    attempts = sum(r['statistics']['extra_ordinary_attempted'] for r in rows)
    accepts = sum(r['statistics']['extra_ordinary_accepted'] for r in rows)
    return dict(n=len(rows),base_tasks=len(groups),passed=sum(r['passed'] for r in rows),
                row_pass_rate=sum(r['passed'] for r in rows)/len(rows),
                base_pass_rate=float(np.mean([np.mean([r['passed'] for r in rs]) for rs in groups.values()])),
                timeouts=sum('timed out' in r['failure_reason'] for r in rows),
                incomplete=sum(r['stop_reason']!='complete' for r in rows),
                forwards=sum(r['forward_count'] for r in rows),head_calls=sum(r['head_calls'] for r in rows),
                O=sum(v[0] for v in acc),S=sum(v[1] for v in acc),Z=sum(v[2] for v in acc),
                expands=sum(r['expand_count'] for r in rows),deletes=sum(r['delete_count'] for r in rows),
                ordinary_acceptance=dict(attempts=attempts,accepts=accepts,rate=accepts/attempts if attempts else None,
                    scope='natural trajectory; not paired with another strategy'),
                forward_tail=tails([r['forward_count'] for r in rows]),expand_tail=tails([r['expand_count'] for r in rows]))


def interval(a):
    return [float(v) for v in np.quantile(a,[.025,.975])]


def paired(a,b):
    aa = {r['task_id']:r for r in a};bb={r['task_id']:r for r in b}
    assert aa.keys()==bb.keys()
    groups = defaultdict(list)
    cells = Counter()
    case_rows = []
    for key in sorted(aa):
        x,y = aa[key],bb[key]
        d = y['forward_count']-x['forward_count']
        same = x['completion_token_ids']==y['completion_token_ids']
        cells[('same_' if same else 'changed_')+('fewer' if d<0 else 'more' if d>0 else 'equal')] += 1
        row = dict(task_id=key,base_task_id=x['base_task_id'],delta_forward=d,
                   delta_pass=int(y['passed'])-int(x['passed']),same_tokens=same,
                   delta_expand=y['expand_count']-x['expand_count'],
                   delta_O=accounting(y)[0]-accounting(x)[0],delta_S=accounting(y)[1]-accounting(x)[1],
                   delta_Z=accounting(y)[2]-accounting(x)[2])
        groups[x['base_task_id']].append(row);case_rows.append(row)
    bases = sorted(groups)
    ns = np.array([len(groups[g]) for g in bases])
    dp = np.array([sum(r['delta_pass'] for r in groups[g]) for g in bases])
    df = np.array([sum(r['delta_forward'] for r in groups[g]) for g in bases])
    rng = np.random.default_rng(20261201)
    ix = rng.integers(len(bases),size=(5000,len(bases)))
    base_q = 100*(dp/ns)[ix].mean(1)
    row_q = 100*dp[ix].sum(1)/ns[ix].sum(1)
    base_f = (df/ns)[ix].mean(1)
    row_f = df[ix].sum(1)/ns[ix].sum(1)
    saved = sorted([r for r in case_rows if r['delta_forward']<0],key=lambda r:r['delta_forward'])
    gross = -sum(r['delta_forward'] for r in saved)
    net = -sum(r['delta_forward'] for r in case_rows)
    focus = [r for r in case_rows if r['task_id'].endswith('/139/L5')]
    base_cells=Counter()
    for g in bases:
        same=all(r['same_tokens'] for r in groups[g])
        d=sum(r['delta_forward'] for r in groups[g])
        base_cells[('same_' if same else 'changed_')+('fewer' if d<0 else 'more' if d>0 else 'equal')]+=1
    result = dict(n=len(a),base_tasks=len(bases),rescue=sum(r['delta_pass']>0 for r in case_rows),
                  regression=sum(r['delta_pass']<0 for r in case_rows),
                  changed_pass_base_tasks=len({r['base_task_id'] for r in case_rows if r['delta_pass']}),
                  base_tasks_with_any_regression=sum(any(r['delta_pass']<0 for r in groups[g]) for g in bases),
                  base_tasks_with_any_rescue=sum(any(r['delta_pass']>0 for r in groups[g]) for g in bases),
                  token_forward_cells=dict(cells),base_task_token_forward_cells=dict(base_cells),
                  slower_cases=sum(r['delta_forward']>0 for r in case_rows),
                  slower_base_tasks=int((df>0).sum()),
                  delta_forward_total=int(df.sum()),delta_O=sum(r['delta_O'] for r in case_rows),
                  delta_S=sum(r['delta_S'] for r in case_rows),delta_Z=sum(r['delta_Z'] for r in case_rows),
                  delta_base_pass_pp=float(100*np.mean(dp/ns)),base_pass_pp_ci95=interval(base_q),
                  delta_row_pass_pp=float(100*dp.sum()/ns.sum()),row_pass_pp_ci95=interval(row_q),
                  delta_base_mean_forward=float(np.mean(df/ns)),base_mean_forward_ci95=interval(base_f),
                  delta_row_mean_forward=float(df.sum()/ns.sum()),row_mean_forward_ci95=interval(row_f),
                  focus_139_L5=focus,top10_savings=saved[:10],gross_saved_forwards=gross,net_saved_forwards=net,
                  top1_share_gross=(-saved[0]['delta_forward']/gross) if gross else None,
                  top10_share_gross=(-sum(r['delta_forward'] for r in saved[:10])/gross) if gross else None,
                  acceptable_1pp_supported=bool(np.quantile(base_q,.025)>=-1))
    assert result['delta_forward_total']==result['delta_O']-result['delta_S']+result['delta_Z']
    return result


def timing_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['config']].append(r)
    summary = {}
    for cid,rs in groups.items():
        reps = defaultdict(float)
        for r in rs:
            reps[r['repetition']] += r['generation_sec']
        summary[cid] = dict(n=len(rs),cases=len({r['task_id'] for r in rs}),
            repetitions=len(reps),repeat_total_sec=dict(reps),
            mean_panel_total_sec=float(np.mean(list(reps.values()))),
            per_decode_sec_tail=tails([r['generation_sec'] for r in rs]),
            shared_environment=any(r.get('shared_environment',True) for r in rs))
    return summary


def timing_records(out,frozen):
    shared=read(out/'timing.jsonl.gz')
    exclusive=read(out/'timing_exclusive.jsonl.gz')
    expected={c['id']:492 for c in frozen['timing_configs']} if frozen else {}
    counts=Counter(r['config'] for r in exclusive)
    if expected and counts==expected and not any(r['shared_environment'] for r in exclusive):
        return exclusive,'exclusive',shared,exclusive
    return shared,'shared exploratory' if shared else 'pending exclusive',shared,exclusive


def timing_pair(rows,a,b):
    values = defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r['config'] in (a,b):
            values[r['config']][r['task_id']].append(r['generation_sec'])
    aa,bb = values[a],values[b]
    if not aa or aa.keys()!=bb.keys():
        return None
    keys = sorted(aa)
    # Repetitions are averaged within task; task is the resampling unit.
    x = np.array([np.mean(aa[k]) for k in keys]);y=np.array([np.mean(bb[k]) for k in keys])
    rng = np.random.default_rng(20261201)
    ix = rng.integers(len(keys),size=(5000,len(keys)))
    ratio = x[ix].sum(1)/y[ix].sum(1)
    delta = (y-x)[ix].mean(1)
    return dict(n_cases=len(keys),speedup_a_over_b=float(x.sum()/y.sum()),speedup_ci95=interval(ratio),
                delta_b_minus_a_panel_sec=float((y-x).sum()),delta_per_case_sec=float((y-x).mean()),
                delta_per_case_sec_ci95=interval(delta),paired_delta_tail=tails(y-x),
                b_faster_cases=int((y<x).sum()),b_slower_cases=int((y>x).sum()),
                supports_faster_in_measured_environment=bool(np.quantile(ratio,.025)>1),
                inference_unit='base task, averaged over repetitions',
                per_case=[dict(task_id=k,a_mean_sec=float(v),b_mean_sec=float(w),delta_sec=float(w-v)) for k,v,w in zip(keys,x,y)])


def analyze(out=DEFAULT):
    rows = read(out/'quality.jsonl.gz')
    # Explicit per-case minimum fields, also for reused historical records.
    for name,records in [('quality',rows),('independent',read(out/'independent.jsonl.gz'))]:
        if not records:
            continue
        changed=False
        for r in records:
            o,s,z=accounting(r)
            outcome='passed' if r['passed'] else 'timeout' if 'timed out' in r['failure_reason'] else 'failed'
            if any(k not in r for k in ['O','S','Z','outcome']):
                r.update(O=o,S=s,Z=z,outcome=outcome);changed=True
        if changed:
            target=out/(name+'.jsonl.gz');temp=target.with_suffix(target.suffix+'.tmp')
            with gzip.open(temp,'wt') as f:
                for r in records:
                    f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
            temp.replace(target)
    byconfig = defaultdict(list)
    for r in rows:
        byconfig[r['config']].append(r)
    summary = {c:summarize(rs) for c,rs in byconfig.items()}
    write(out/'quality_summary.json',summary)
    frozen = json.loads((out/'frozen_workpoints.json').read_text()) if (out/'frozen_workpoints.json').exists() else None
    pairs = [('A_9','B_9'),('B_9','C_9'),('A_95','B_95'),('B_95','C_95')]
    if frozen:
        sel = frozen['selected']
        pairs += [(sel['A'],sel['B']),(sel['B'],sel['C']),(frozen['matched_config']['id'],sel['B']),(sel['K2'],sel['B']),('K1',sel['B'])]
    effects = {}
    for a,b in pairs:
        if a in byconfig and b in byconfig and len(byconfig[a])==len(byconfig[b])==1033:
            effects[a+'->'+b] = paired(byconfig[a],byconfig[b])
    write(out/'paired_quality.json',effects)
    times,time_source,shared_times,exclusive=timing_records(out,frozen)
    write(out/'timing_summary.json',timing_summary(times))
    timeeffects = {a+'->'+b:timing_pair(times,a,b) for a,b in pairs}
    write(out/'paired_timing.json',{k:v for k,v in timeeffects.items() if v})
    if exclusive:
        es=timing_summary(exclusive)
        write(out/'timing_exclusive_summary.json',es)
        write(out/'paired_timing_exclusive.json',{a+'->'+b:v for a,b in pairs
              if (v:=timing_pair(exclusive,a,b)) is not None})
        if frozen and all(es.get(c['id'],{}).get('n')==492 for c in frozen['timing_configs']):
            assert not any(r['shared_environment'] for r in exclusive)
            selected={s:min(cs,key=lambda c:es[c]['mean_panel_total_sec'])
                      for s,cs in frozen['eligible'].items() if cs}
            write(out/'exclusive_selection.json',dict(selected=selected,
                criterion='minimum same-panel mean total wall time among predeclared quality-eligible grid points',
                prior_frozen_selection=frozen['selected'],changes_require_new_frozen_validation_version=True))
    independent = read(out/'independent.jsonl.gz')
    ig = defaultdict(list)
    for r in independent:
        ig[r['config']].append(r)
    write(out/'independent_summary.json',{c:summarize(rs) for c,rs in ig.items()})
    ieffects = {}
    if frozen:
        sel = frozen['selected']
        for a,b in [(sel['A'],sel['B']),(sel['B'],sel['C']),(frozen['matched_config']['id'],sel['B']),(sel['K2'],sel['B']),('K1',sel['B'])]:
            if a in ig and b in ig:
                ieffects[a+'->'+b] = paired(ig[a],ig[b])
    write(out/'independent_pairs.json',ieffects)
    # Identity/coverage checks and the four historical anchors.
    anchors = {'A_9':(949,6761),'C_9':(955,6031),'A_95':(953,7775),'C_95':(955,7151)}
    audit = dict(unique_quality_rows=len({(r['config'],r['task_id']) for r in rows})==len(rows),
        quality_rows=len(rows),quality_configs=len(byconfig),
        quality_all_1033=all(len(rs)==1033 for rs in byconfig.values()),
        anchors={c:dict(expected=list(v),actual=[summary[c]['passed'],summary[c]['forwards']],
                    match=v==(summary[c]['passed'],summary[c]['forwards'])) for c,v in anchors.items()},
        accounting_all_rows=True,timing_rows=len(times),timing_source=time_source,
        shared_timing_rows=len(shared_times),exclusive_timing_rows=len(exclusive),independent_rows=len(independent),
        timing_output_matches_quality=all(r['completion_token_ids']==next(q['completion_token_ids'] for q in byconfig[r['config']] if q['task_id']==r['task_id']) for r in times) if times else None,
        bootstrap=dict(seed=20261201,repetitions=5000,unit='base task, all infills kept together',multiplicity_adjusted=False),
        true_speed_conclusion='pending exclusive timing' if time_source!='exclusive' else 'exclusive frozen-panel timing available; see paired intervals and exclusive_selection.json')
    write(out/'verification.json',audit)
    header = ['config','n','base_tasks','passed','base_pass_pct','forwards','head_calls','mean_panel_sec','time_scope']
    ts = timing_summary(times)
    lines = ['\t'.join(header)]
    for c,s in summary.items():
        lines.append('\t'.join(map(str,[c,s['n'],s['base_tasks'],s['passed'],100*s['base_pass_rate'],s['forwards'],s['head_calls'],
                              ts.get(c,{}).get('mean_panel_total_sec','pending'),
                              'pending exclusive' if c not in ts else 'shared exploratory' if ts[c]['shared_environment'] else 'exclusive'])))
    (out/'quality_time.tsv').write_text('\n'.join(lines)+'\n')
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT)
    analyze(parser.parse_args().out)
