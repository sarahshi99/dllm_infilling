"""Fresh, finite delivery verification of all exported evidence."""
from collections import Counter
import json
import subprocess
from experiments.fixed_candidate.run import OUT, ROOT, THRESHOLDS, version
from experiments.fixed_candidate.analyze import read, timing_records
from experiments.fixed_candidate.report import main as report
from experiments.context_foundation.common import atomic_json, utc


def main():
    report()
    frozen=json.loads((OUT/'frozen_workpoints.json').read_text())
    q=read(OUT/'quality.jsonl.gz');t,time_source,_,_=timing_records(OUT,frozen);ind=read(OUT/'independent.jsonl.gz')
    config={c['id']:c for c in frozen['timing_configs']}
    assert len(q)==len(config)*1033
    assert Counter(r['config'] for r in q)=={c:1033 for c in config}
    deferred=(OUT/'timing_deferred.json').exists() and not t
    if deferred:
        attempt=json.loads((OUT/'timing_deferred.json').read_text())
        assert attempt['foreign_pids'] and attempt['planned_decodes']==len(config)*164*3
    else:
        assert len(t)==len(config)*164*3
        assert Counter(r['config'] for r in t)=={c:492 for c in config}
    expected_ind=len(frozen['independent_configs'])*frozen['independent_bases']
    assert len(ind)==expected_ind
    assert Counter(r['config'] for r in ind)=={c['id']:frozen['independent_bases'] for c in frozen['independent_configs']}
    assert len({(r['config'],r['task_id'],r['repetition']) for r in t})==len(t)
    assert all(r['head_calls']==0 for r in q+t+ind if r['method']=='nohead')
    assert all(r['stop_reason'] in ['complete','step_budget'] and
               (r['final_remaining_masks']==0)==(r['stop_reason']=='complete') for r in q+ind)
    required=['base_task_id','task_id','strategy','threshold','seed','completion_token_ids','outcome',
              'forward_count','head_calls','normal_token_count','expand_count','delete_count','Z','O','S']
    assert all(all(k in r for k in required) for r in q+ind)
    assert all(r['forward_count']==r['O']-r['S']+r['Z'] for r in q+t+ind)
    assert all(r['validation_generation_start_utc']>=frozen['frozen_at'] for r in ind)
    assert json.loads((OUT/'independent_execution.json').read_text())['started_at']>=frozen['frozen_at']
    lookup={(r['config'],r['task_id']):r for r in q}
    for r in q:
        if r['config']=='B_off':
            a=lookup[('A_off',r['task_id'])]
            for key in ['completion_token_ids','forward_count','statistics','normal_submissions_histogram','passed']:
                assert r[key]==a[key],('off identity',r['task_id'],key)
    for strategy in ['A','B','C']:
        grid=[c['threshold'] for c in config.values() if c['strategy']==strategy]
        assert grid==THRESHOLDS,(strategy,grid)
    checks=['implementation_checks.json','full_event_verification.json','cpu_verification.json']
    assert all(json.loads((OUT/p).read_text())['status']=='passed' for p in checks)
    verification=json.loads((OUT/'verification.json').read_text())
    assert all(v['match'] for v in verification['anchors'].values())
    if not deferred:
        assert verification['timing_output_matches_quality']
    unchanged=['experiments/threshold_eval','experiments/context_foundation','experiments/threshold_trace_fork',
               'experiments/k4_batch_common.py','experiments/run_k4_multiline_stage.py']
    assert not subprocess.check_output(['git','diff','15f3051419dd7416b9af9c778c50b0eb5366cd00','--',*unchanged],cwd=ROOT)
    entries=sorted({r['execution_commit'] for r in q+t+ind if r.get('quality_source')!='historical exact config'})
    decoder_paths=['experiments/fixed_candidate/adapter.py','experiments/fixed_candidate/run.py']
    code_blobs={v:{p:subprocess.check_output(['git','rev-parse',v+':'+p],cwd=ROOT,text=True).strip()
                   for p in decoder_paths} for v in entries}
    assert all(b==next(iter(code_blobs.values())) for b in code_blobs.values())
    shared=any(r['shared_environment'] for r in t)
    receipt=dict(at=utc(),status='passed for development and frozen validation; timing deferred' if deferred else 'passed for development, frozen validation and exploratory timing',
        execution_commit=version(),quality_rows=len(q),quality_configs=len(config),timing_rows=len(t),
        independent_rows=len(ind),independent_bases=frozen['independent_bases'],
        budget_exhausted_rows=sum(r['stop_reason']=='step_budget' for r in q+ind),
        nohead_calls_all_zero=True,B_off_all_1033_match_A_off=True,all_rows_explicit_required_fields=True,
        all_rows_accounting_identity=True,all_independent_generation_after_freeze=True,
        historical_runtime_sources_unchanged=True,all_timing_results_match_quality=verification['timing_output_matches_quality'],
        generation_version_decoder_blobs=code_blobs,
        shared_timing=shared,timing_source=time_source,timing_deferred=deferred,trained_new_heads=False,other_processes_modified=False,
        unresolved=['exclusive wall-clock timing','actual wall-clock-optimal workpoints and their subsequent frozen validation'] if shared or deferred else [],
        raw_local_directory=str((OUT/'local').resolve()),
        recompute_command='python -m experiments.fixed_candidate.deliver')
    atomic_json(OUT/'delivery_verification.json',receipt)
    atomic_json(OUT/'checkpoint.json',dict(status='completed within available shared-GPU conditions',at=utc(),
        branch='exp/dreamon-fixed-candidate-20261201-v1',code_commit=version(),
        completed=['full developer grid and scoring','same-state acceptance matching and full decode',
                   'frozen MBPP independent executable tests',
                   'timing entry and GPU no-trace equivalence; frozen full-grid 3-repeat schedule' if deferred else 'all-grid interleaved 3-repeat timing',
                   'base-task bootstrap and Chinese report','fresh delivery verification'],
        unresolved=receipt['unresolved'],next_command=frozen['exclusive_resume_command'],
        raw_local_directory=receipt['raw_local_directory']))
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':
    main()
