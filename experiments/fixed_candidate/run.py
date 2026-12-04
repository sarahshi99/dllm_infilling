"""Finite, resumable experiment. Raw SQLite/traces stay local; compact exports ship.

python -m experiments.fixed_candidate.run --phase develop
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
from unittest.mock import patch

from experiments.context_foundation.common import atomic_json, utc
from experiments.threshold_eval.common import gpu_observation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analysis_outputs/dreamon_fixed_candidate_20261201_v1'
LOCAL = OUT / 'local'
PYTHON = '/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python'
THRESHOLDS = [None, .80, .85, .875, .90, .925, .95, .975]
METHODS = dict(A='nohead', B='fixed', C='trained')
HISTORY = ROOT / 'analysis_outputs/dreamon_threshold_20261104_v1/per_case.jsonl.gz'
OLD_SPEC = ROOT / 'analysis_outputs/dreamon_threshold_20261104_v1/run_spec.json'
FIELDS = ['completion_token_ids','forward_count','normal_token_count','expand_count',
          'delete_count','statistics','normal_submissions_histogram','stop_reason']
TRACE_FIELDS = ['selected','submitted','expand','delete','x_after','barrier']


def configs():
    result = [dict(id='K1', strategy='K1', method='nohead', k=1, threshold=None, order='global')]
    for strategy, method in METHODS.items():
        for threshold in THRESHOLDS:
            label = 'off' if threshold is None else str(threshold).lstrip('0.')
            result.append(dict(id=f'{strategy}_{label}',strategy=strategy,method=method,k=4,
                               threshold=threshold,order='global'))
    for threshold in [None, .8, .9, .95]:
        label = 'off' if threshold is None else str(threshold).lstrip('0.')
        result.append(dict(id=f'K2_{label}',strategy='K2',method='nohead',k=2,
                           threshold=threshold,order='global'))
    return result


def version():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def status(phase, **kw):
    row = dict(at=utc(),pid=os.getpid(),phase=phase,**kw)
    atomic_json(OUT/'status.json',row)
    print(json.dumps(row,ensure_ascii=False),flush=True)


class Store:
    def __init__(self):
        LOCAL.mkdir(parents=True,exist_ok=True)
        self.db = sqlite3.connect(LOCAL/'results.sqlite',timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS results(kind TEXT,config TEXT,case_id TEXT,rep INTEGER,payload TEXT,PRIMARY KEY(kind,config,case_id,rep))')
        self.db.execute('CREATE TABLE IF NOT EXISTS scores(case_id TEXT,output TEXT,payload TEXT,PRIMARY KEY(case_id,output))')
        self.db.commit()

    def has(self, kind, config, case, rep=0):
        return self.db.execute('SELECT 1 FROM results WHERE kind=? AND config=? AND case_id=? AND rep=?',
                               (kind,config,case,rep)).fetchone() is not None

    def put(self, kind, row, rep=0):
        with self.db:
            self.db.execute('INSERT INTO results VALUES(?,?,?,?,?)',
                            (kind,row['config'],row['task_id'],rep,json.dumps(row,ensure_ascii=False)))

    def rows(self, kind):
        return [json.loads(r[0]) for r in self.db.execute('SELECT payload FROM results WHERE kind=? ORDER BY config,case_id,rep',(kind,))]

    def score(self, problem, result):
        key = (problem['task_id'],result['output'])
        cached = self.db.execute('SELECT payload FROM scores WHERE case_id=? AND output=?',key).fetchone()
        if cached:
            return dict(json.loads(cached[0]),score_reused=True)
        from experiments.run_k4_multiline_stage import official_evaluate
        value = official_evaluate(problem,result['output'])
        with self.db:
            self.db.execute('INSERT INTO scores VALUES(?,?,?)',(*key,json.dumps(value)))
        return dict(value,score_reused=False)


def export(db, kind, filename=None):
    rows = db.rows(kind)
    target = OUT/(filename or f'{kind}.jsonl.gz')
    temp = target.with_suffix(target.suffix+'.tmp')
    with gzip.open(temp,'wt') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    temp.replace(target)
    return rows


def prepare(db):
    old = json.loads(OLD_SPEC.read_text())
    spec = dict(created_at=utc(),reference_commit='15f3051419dd7416b9af9c778c50b0eb5366cd00',
                historical_generation_commit='660f2960ff65fb216f762a1eca0183835de2afbb',
                historical_report_commit='285f8f1462481d7c73e1e6659822f45fe7b59a5e',
                configs=configs(),threshold_grid=THRESHOLDS,selection_metric='base-task equal-weight pass rate',
                quality_margin_pp=1,selection_speed='exclusive wall time if available; otherwise provisional forward count only',
                shadow_source='A_95 full trajectories, lexicographically first infill per base task, ALL eligible ordinary queries',
                shadow_cases=old['timing_cases'],shadow_pairing='same state and same main candidate, never cross-trajectory',
                matched_threshold_ties='min absolute acceptance-rate difference, nearest B threshold, larger threshold',
                timing_cases=old['timing_cases'],timing_repetitions=3,
                timing_order='rotate methods by (repetition + case index) modulo number of methods',
                gpu_policy='single mapped GPU 0; do not modify other processes; shared times exploratory',
                evaluator_revision='88062ff',data_revision='ad46002f24b153968a3d0949e6fa9576780530ba',
                **{k:old[k] for k in ['model','snapshot','head','head_dtype','model_dtype','head_lambda',
                                     'protocol','sampler','seed','cases']})
    if not (OUT/'protocol.json').exists():
        atomic_json(OUT/'protocol.json',spec)
    # Exact matching historical configurations get one logical quality record.
    mapping = {}
    for c in configs():
        if c['strategy']=='B' or c['threshold'] not in [None,.8,.9,.95]:
            continue
        label = {None:'off',.8:'080',.9:'090',.95:'095'}[c['threshold']]
        mapping[f"global_k{c['k']}_{c['method']}_{label}"] = c
    imported = 0
    with gzip.open(HISTORY,'rt') as f:
        for line in f:
            row = json.loads(line)
            c = mapping.get(row['config'])
            if c is None:
                continue
            if db.has('quality',c['id'],row['task_id']):
                continue
            assert row['seed']==42 and row['order']=='global'
            source = row['config']
            row.update(config=c['id'],strategy=c['strategy'],source_config=source,
                       quality_source='historical exact config',historical_commit=spec['historical_generation_commit'])
            db.put('quality',row)
            with db.db:
                db.db.execute('INSERT OR IGNORE INTO scores VALUES(?,?,?)',
                              (row['task_id'],row['output'],json.dumps({k:row[k] for k in
                               ['passed','failure_reason','official_evaluation','evaluation_start_utc','evaluator_interpreter']})))
            imported += 1
    status('prepared',historical_quality_imported=imported,expected_quality=29*1033)


def load():
    from experiments.threshold_eval import runner as historical
    from experiments.fixed_candidate.adapter import Engine
    historical.SHARED = LOCAL
    old = historical.load_engine(True)
    old.hook.remove()
    e = Engine(old.model,old.tokenizer,old.head,old.special)
    rows = historical.data(e)
    atomic_json(OUT/'environment.json',dict(at=utc(),execution_commit=version(),
                gpu=gpu_observation(),python=PYTHON,model_metadata=json.loads((LOCAL/f'model_{os.getpid()}.json').read_text()),
                pip_freeze=subprocess.check_output([PYTHON,'-m','pip','freeze'],text=True).splitlines()))
    return e,{r['task_id']:r for r in rows}


def generate(e, r, c, trace=False, *, execution_commit=None, timestamps=False, **kw):
    import torch
    torch.cuda.synchronize()
    if timestamps:
        started_at = time.time_ns()
    begin = time.perf_counter()
    v = e.decode(r['prefix_ids'],r['suffix_ids'],r['task_id'],c['method'],'global',c['k'],c['threshold'],
                 record_trace=trace,**kw)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin
    if timestamps:
        v.update(started_unix_ns=started_at, ended_unix_ns=time.time_ns())
    v.update(generation_sec=elapsed,task_id=r['task_id'],base_task_id=r['task_id'].split('/')[2],
             config=c['id'],strategy=c['strategy'],threshold=c['threshold'],k=c['k'],method=c['method'],
             seed=42,execution_commit=execution_commit or version())
    hist = {int(k):n for k,n in v['normal_submissions_histogram'].items()}
    v.update(O=v['normal_token_count'],S=sum(max(0,k-1)*n for k,n in hist.items()),Z=hist.get(0,0))
    assert v['forward_count']==v['O']-v['S']+v['Z']
    if not trace:
        v.pop('action_trace');v.pop('sampling_key_sha256')
    return v


def validate(e, byid):
    if (OUT/'implementation_checks.json').exists():
        return
    from experiments.threshold_eval.adapter import Engine as Original
    from experiments.fixed_candidate.adapter import inverse_cdf
    checks = []
    cases = [f'SingleLineInfilling/HumanEval/{s}' for s in ['0/L0','139/L5','126/L0','80/L5']]
    originals = Original(e.model,e.tokenizer,e.head,e.special)
    try:
        with gzip.open(LOCAL/'validation_traces.jsonl.gz','wt') as f:
            for case in cases:
                r = byid[case]
                for t in [.9,.95]:
                    values = {}
                    for strategy in ['A','C']:
                        c = next(c for c in configs() if c['strategy']==strategy and c['threshold']==t)
                        v = generate(e,r,c,trace=True,detailed=True)
                        old = originals.decode(r['prefix_ids'],r['suffix_ids'],case,c['method'],'global',4,t,detailed=True)
                        for field in FIELDS+['head_calls','sampling_key_sha256']:
                            assert v[field]==old[field],(case,strategy,t,field)
                        for a,b in zip(v['action_trace'],old['action_trace']):
                            for field in TRACE_FIELDS:
                                assert a[field]==b[field],(case,strategy,t,field)
                        compact = generate(e,r,c)
                        assert all(v[k]==compact[k] for k in FIELDS+['head_calls'])
                        values[strategy] = v
                    c = next(c for c in configs() if c['strategy']=='B' and c['threshold']==t)
                    with patch('experiments.fixed_candidate.adapter.draw',side_effect=AssertionError('B sampled q')):
                        with patch('experiments.fixed_candidate.adapter.inverse_cdf',wraps=inverse_cdf) as calls:
                            identity = generate(e,r,c,trace=True,detailed=True,score_with_p=True)
                    assert calls.call_count==identity['statistics']['evaluated_candidates']
                    assert all(identity[k]==values['A'][k] for k in FIELDS+['sampling_key_sha256'])
                    assert [v['x_after'] for v in identity['action_trace']]==[v['x_after'] for v in values['A']['action_trace']]
                    b = generate(e,r,c,trace=True,detailed=True)
                    compact = generate(e,r,c)
                    assert all(b[k]==compact[k] for k in FIELDS+['head_calls'])
                    assert all(v['raw']==v['final'] for t0 in b['action_trace'] for v in t0['events'])
                    values['B'] = b
                    if case.endswith('/139/L5') and t==.95:
                        av,bv = [values[s]['action_trace'][0]['events'][1] for s in ['A','B']]
                        assert av['raw']==bv['raw'] and e.tokenizer.decode([av['raw']])==' return'
                        assert av['rejected'] and bv['committed']
                        assert av['candidate_probability']<.95<=bv['candidate_probability']
                        atomic_json(OUT/'139_L5_first_state.json',dict(A=av,B=bv,
                                    scope='only first historical state; full-trajectory B rounds are not an acceptance condition'))
                    check = dict(case=case,threshold=t,AC_original_match=True,B_p_identity=True,
                                 B_candidate_draws=calls.call_count,B_evaluated=identity['statistics']['evaluated_candidates'],
                                 B_all_candidates_main=True,diagnostic_timing_outputs_equal=True,
                                 expand_counts={s:v['expand_count'] for s,v in values.items()})
                    checks.append(check)
                    f.write(json.dumps(dict(check=check,values=values),ensure_ascii=False)+'\n')
                    status('implementation_validation',completed=len(checks),expected=8)
    finally:
        originals.hook.remove()
    atomic_json(OUT/'implementation_checks.json',dict(status='passed',checks=checks))


def quality(e, byid, db, selected=None):
    assigned = selected or configs()
    # B .90/.95 complete first, then the predeclared grid. No outcome adaptation.
    assigned = sorted(assigned,key=lambda c:(0 if c['id'] in ['B_9','B_95'] else 1,c['id']))
    for c in assigned:
        for case,r in byid.items():
            if db.has('quality',c['id'],case):
                continue
            result = generate(e,r,c)
            result.update(db.score(r,result),quality_source='new full trajectory')
            db.put('quality',result)
            n = db.db.execute('SELECT COUNT(*) FROM results WHERE kind="quality"').fetchone()[0]
            if n%25==0:
                status('quality',completed=n,config=c['id'],case=case)
        export(db,'quality')
        status('quality_config_complete',config=c['id'])


def shadow(e, byid, db):
    if (OUT/'shadow_states.jsonl.gz').exists():
        return
    import torch
    records = []
    c = next(c for c in configs() if c['id']=='A_95')
    for case in json.loads((OUT/'protocol.json').read_text())['shadow_cases']:
        def observe(kind,s):
            if kind!='query' or not bool(s['history_mask'].any()) or s['base_candidate'] in e.special:
                return
            yp = s['base_candidate']
            p_logits = s['old_logits'][0,0]
            q_logits = p_logits+e.correction(s)
            records.append(dict(task_id=case,base_task_id=case.split('/')[2],round=s['round_index'],
                                position=int(s['position_ids'][0,int(s['query_indices'][0,0])]),yp=yp,
                                p=float(p_logits.softmax(-1)[yp]),q=float(q_logits.softmax(-1)[yp]),
                                visible_tokens=s['token_ids'][s['history_mask'][0]].tolist()))
        generate(e,byid[case],c,observer=observe)
    with gzip.open(OUT/'shadow_states.jsonl.gz','wt') as f:
        for row in records:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    atomic_json(OUT/'shadow_summary.json',dict(states=len(records),cases=164,
                source='A_95 first infill per base task, all eligible opportunities',
                excluded_from_formal_timing=True,shadow_head_calls=len(records)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['prepare','develop','shadow','quality'],default='develop')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    db = Store()
    prepare(db)
    if args.phase=='prepare':
        export(db,'quality');return
    e,byid = load()
    validate(e,byid)
    if args.phase in ['develop','quality']:
        quality(e,byid,db)
    if args.phase in ['develop','shadow']:
        shadow(e,byid,db)
    e.hook.remove()
    status('complete',quality=len(db.rows('quality')))


if __name__=='__main__':
    main()
