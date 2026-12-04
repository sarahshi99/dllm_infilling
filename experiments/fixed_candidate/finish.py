"""Freeze development choices, match acceptance, time full grid, validate MBPP.

Shared-GPU results are explicitly exploratory. --exclusive-only can resume the
same frozen timing schedule in a separate ledger when the GPU is exclusive.
"""
import argparse
import gzip
import json
import os
import time
from experiments.context_foundation.common import atomic_json, utc
from experiments.fixed_candidate.run import (
    OUT, LOCAL, Store, configs, export, load, quality, generate, status, version,
)
from experiments.fixed_candidate.analyze import read, summarize, analyze
from experiments.threshold_eval.common import gpu_observation


def timing_differences(actual, expected):
    fields = ('output', 'completion_token_ids', 'forward_count', 'head_calls', 'statistics',
              'normal_submissions_histogram', 'normal_token_count', 'expand_count',
              'delete_count', 'stop_reason', 'outer_rounds', 'actual_submitted_count',
              'final_remaining_masks')
    differences = {}
    for field in fields:
        current, frozen = actual[field], expected[field]
        if field == 'normal_submissions_histogram':
            current = {str(k): v for k, v in current.items()}
            frozen = {str(k): v for k, v in frozen.items()}
        if current != frozen:
            differences[field] = dict(actual=current, expected=frozen)
    return differences


def foreign_pids(observation):
    return [int(s.split(',')[0]) for s in observation['compute_processes']
            if s.split(',')[0].strip().isdigit() and int(s.split(',')[0])!=os.getpid()]


def freeze(db):
    path = OUT/'frozen_workpoints.json'
    if path.exists():
        return json.loads(path.read_text())
    rows = db.rows('quality')
    assert len(rows)==29*1033 and len({(r['config'],r['task_id']) for r in rows})==len(rows)
    summary = {c['id']:summarize([r for r in rows if r['config']==c['id']]) for c in configs()}
    floor = summary['K1']['base_pass_rate']-.01
    selected,eligible = {},{}
    for strategy in ['A','B','C','K2']:
        candidates = [c for c in configs() if c['strategy']==strategy and summary[c['id']]['base_pass_rate']>=floor]
        eligible[strategy] = [c['id'] for c in candidates]
        if not candidates:
            selected[strategy] = None
            continue
        selected[strategy] = min(candidates,key=lambda c:(summary[c['id']]['forwards'],c['id']))['id']
    # A missing eligible method must be reported, never silently relaxed.
    if any(selected[s] is None for s in ['A','B','C','K2']):
        atomic_json(OUT/'no_eligible_points.json',dict(selected=selected,eligible=eligible,floor=floor))
        raise RuntimeError('no quality-eligible point for at least one group; see no_eligible_points.json')
    b = next(c for c in configs() if c['id']==selected['B'])
    shadow = read(OUT/'shadow_states.jsonl.gz')
    assert shadow
    import numpy as np
    pp = np.array([r['p'] for r in shadow]);qq = np.array([r['q'] for r in shadow])
    baccept = qq>=b['threshold'] if b['threshold'] is not None else np.ones(len(qq),dtype=bool)
    target = int(baccept.sum())
    thresholds = np.unique(np.r_[0,pp,1])
    bt = b['threshold'] if b['threshold'] is not None else 0
    match = min(thresholds,key=lambda t:(abs(int((pp>=t).sum())-target),abs(float(t)-bt),-float(t)))
    ac = next((c for c in configs() if c['strategy']=='A' and c['threshold']==match),None)
    matched = ac or dict(id='A_match',strategy='A_match',method='nohead',k=4,threshold=float(match),order='global')
    aaccept = pp>=match
    diag = dict(states=len(shadow),B_config=b['id'],B_threshold=b['threshold'],A_threshold=float(match),
                A_config=matched['id'],A_accept=int(aaccept.sum()),B_accept=target,
                A_rate=float(aaccept.mean()),B_rate=float(baccept.mean()),rate_gap=float(aaccept.mean()-baccept.mean()),
                A_accept_B_reject=int((aaccept & ~baccept).sum()),A_reject_B_accept=int((~aaccept & baccept).sum()),
                both_accept=int((aaccept & baccept).sum()),both_reject=int((~aaccept & ~baccept).sum()),
                source='fixed A_95 first line per base task; all head-eligible ordinary opportunities',
                same_state_same_main_candidate=True)
    atomic_json(OUT/'acceptance_match.json',diag)
    protocol = json.loads((OUT/'protocol.json').read_text())
    population = json.loads((OUT/'independent_population.json').read_text())
    timing_configs = configs()+([] if ac else [matched])
    independent_configs = [next(c for c in configs() if c['id']==cid) for cid in ['K1',*selected.values()]]
    if matched['id'] not in [c['id'] for c in independent_configs]:
        independent_configs.append(matched)
    independent_cases = read(OUT/'independent_cases.jsonl.gz')
    # The schedule and validation identities are persisted before any validation inference.
    frozen = dict(frozen_at=utc(),execution_commit=version(),selected=selected,eligible=eligible,
        quality_floor_base_pass_rate=floor,K1_base_pass_rate=summary['K1']['base_pass_rate'],
        status='provisional NFE shortlist, exclusive wall-time optimum not established',
        selection_basis='minimum total main-model forwards among equal-opportunity grid points meeting K1-1pp point-estimate constraint; NOT actual fastest',
        selected_metrics={s:summary[c] for s,c in selected.items()},matched_config=matched,
        timing_configs=timing_configs,timing_cases=protocol['timing_cases'],timing_repetitions=3,
        timing_order=protocol['timing_order'],independent_configs=independent_configs,
        independent_cases=[r['task_id'] for r in independent_cases],independent_bases=population['retained_base_tasks'],
        no_retuning_on_independent=True,
        exclusive_resume_command='CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 '+
            '/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.fixed_candidate.finish --phase timing --exclusive-only')
    atomic_json(path,frozen)
    with gzip.open(OUT/'timing_schedule.jsonl.gz','wt') as f:
        for rep in range(3):
            for i,case in enumerate(frozen['timing_cases']):
                offset = (rep+i)%len(timing_configs)
                cs = timing_configs[offset:]+timing_configs[:offset]
                f.write(json.dumps(dict(repetition=rep,task_id=case,configs=[c['id'] for c in cs]),separators=(',',':'))+'\n')
    return frozen


def timing(e,byid,db,frozen,exclusive_only):
    kind = 'timing_exclusive' if exclusive_only else 'timing'
    observations = OUT/('timing_exclusive_environment.jsonl.gz' if exclusive_only else 'timing_environment.jsonl.gz')
    if exclusive_only and foreign_pids(gpu_observation()):
        raise RuntimeError('exclusive timing unavailable: foreign GPU processes present; no process modified')
    conf = {c['id']:c for c in frozen['timing_configs']}
    expected = { (r['config'],r['task_id']):r for r in db.rows('quality') }
    status('timing_warmup',configs=len(conf),exclusive_only=exclusive_only)
    for c in conf.values():
        generate(e,byid[frozen['timing_cases'][0]],c)
    with gzip.open(observations,'at') as f:
        for block in read(OUT/'timing_schedule.jsonl.gz'):
            rep,case = block['repetition'],block['task_id']
            if all(db.has(kind,c,case,rep) for c in block['configs']):
                continue
            before = gpu_observation()
            if exclusive_only and foreign_pids(before):
                raise RuntimeError('foreign GPU process arrived before block; exclusive timing suspended')
            pending = []
            for cid in block['configs']:
                if db.has(kind,cid,case,rep):
                    continue
                v = generate(e,byid[case],conf[cid])
                old = expected[(cid,case)]
                differences = timing_differences(v, old)
                assert not differences, ('timing/quality drift', cid, case, differences)
                v.update(repetition=rep,timing_population='164 base tasks, one fixed infill each',
                         timing_mode='no trace, no observer, full decode + CUDA synchronization')
                pending.append(v)
            after = gpu_observation()
            shared = bool(foreign_pids(before) or foreign_pids(after))
            f.write(json.dumps(dict(rep=rep,case=case,before=before,after=after,shared=shared))+'\n');f.flush()
            if exclusive_only and shared:
                raise RuntimeError('foreign GPU process arrived during block; contaminated block not recorded')
            for v in pending:
                v['shared_environment'] = shared
                db.put(kind,v,rep)
            if frozen['timing_cases'].index(case)%20==0:
                export(db,kind)
                status(kind,repetition=rep,case=case,rows=len(db.rows(kind)),shared=shared)
    export(db,kind)


def independent(e,db,frozen):
    rows = read(OUT/'independent_cases.jsonl.gz')
    assert [r['task_id'] for r in rows]==frozen['independent_cases']
    if not (OUT/'independent_execution.json').exists():
        atomic_json(OUT/'independent_execution.json',dict(started_at=utc(),frozen_at=frozen['frozen_at'],
            execution_commit=version(),configs=frozen['independent_configs'],
            infills=len(rows),no_threshold_retuning=True))
    for r in rows:
        r['prefix_ids']=e.tokenizer.encode(r['prompt'],add_bos=True,add_eos=False)
        r['suffix_ids']=e.tokenizer.encode(r['suffix'],add_bos=False,add_eos=True)
    for c in frozen['independent_configs']:
        for r in rows:
            if db.has('independent',c['id'],r['task_id']):
                continue
            started=utc()
            v = generate(e,r,c)
            v.update(db.score(r,v),quality_source='independent MBPP, frozen workpoint',
                     validation_generation_start_utc=started,workpoints_frozen_at=frozen['frozen_at'])
            db.put('independent',v)
        export(db,'independent')
        status('independent_config_complete',config=c['id'],cases=len(rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['all','freeze','timing','independent'],default='all')
    parser.add_argument('--exclusive-only',action='store_true')
    parser.add_argument('--shared-timing',action='store_true',help='explicit exploratory full-grid run even with foreign GPU processes')
    args=parser.parse_args()
    db=Store()
    frozen=freeze(db)
    if args.phase=='freeze':
        return
    if args.exclusive_only and foreign_pids(gpu_observation()):
        status('exclusive_timing_unavailable',foreign_pids=foreign_pids(gpu_observation()))
        return
    e,byid=load()
    if args.phase=='all':
        quality(e,byid,db,[frozen['matched_config']])
    if args.phase in ['all','timing']:
        observation=gpu_observation()
        if foreign_pids(observation) and not args.shared_timing:
            atomic_json(OUT/'timing_deferred.json',dict(at=utc(),status='deferred: no exclusive GPU window',
                observation=observation,foreign_pids=foreign_pids(observation),
                normal_entry_and_no_trace_equivalence='actual GPU implementation_checks.json',
                planned_configs=len(frozen['timing_configs']),planned_cases=164,planned_repetitions=3,
                planned_decodes=len(frozen['timing_configs'])*164*3,
                selection_remains_provisional_NFE=True,command=frozen['exclusive_resume_command']))
            status('timing_deferred',foreign_pids=foreign_pids(observation))
        else:
            timing(e,byid,db,frozen,args.exclusive_only)
    if args.phase in ['all','independent']:
        independent(e,db,frozen)
    e.hook.remove()
    analyze()
    status('finished',exclusive_only=args.exclusive_only)


if __name__=='__main__':
    main()
