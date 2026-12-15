"""Inputs from the fixed-candidate worktrees. All new persistence stays under OUT."""
from collections import defaultdict
import json
import os
from pathlib import Path

from experiments.context_foundation.common import REPO, atomic_json, read_jsonl, utc
from experiments.fixed_candidate import run as fixed
from experiments.fixed_candidate.candidate_timing_quality import write_gzip
from experiments.fixed_candidate.finish import timing_differences

OUT = Path(os.getenv('DREAMON_LOCAL_SCORE_OUT', REPO / 'analysis_outputs/dreamon_local_score_20261215_v1'))
LOCAL = OUT / 'local'
HISTORY = REPO / 'analysis_outputs/dreamon_fixed_candidate_20261201_v1'
POOL = REPO / 'analysis_outputs/dreamon_candidate_timing_quality_20261208_v1'
PROTOCOL = json.loads((HISTORY / 'protocol.json').read_text())
PANEL = PROTOCOL['timing_cases']
PILOT = ['SingleLineInfilling/HumanEval/' + s
         for s in ('37/L2', '105/L16', '155/L3', '143/L1', '99/L2', '134/L1')]
B, A, K2, REPLAY = 'B_9', 'A_9', 'K2_9', 'B_9_replay'
CONTROLS = ('K1', K2, A, B, 'C_9')
MS = (0, 8, 32, 128)
CONFIGS = {c['id']: c for c in fixed.configs() if c['id'] in CONTROLS}


def base(tid):
    return tid.split('/')[-2]


def progress(phase, **kw):
    row = dict(at=utc(), pid=os.getpid(), phase=phase, **kw)
    print(json.dumps(row), flush=True)
    atomic_json(LOCAL / 'progress.json', row)


def history():
    controls = {k: {} for k in CONTROLS}
    for row in read_jsonl(HISTORY / 'quality.jsonl.gz'):
        c = row['config']
        if c in controls:
            assert row['task_id'] not in controls[c]
            assert all(row[k] == v for k, v in dict(seed=42, k=CONFIGS[c]['k'],
                       method=CONFIGS[c]['method'], threshold=CONFIGS[c]['threshold']).items())
            assert row['forward_count'] == row['O'] - row['S'] + row['Z']
            controls[c][row['task_id']] = row
    for group in controls.values():
        assert sorted(group) == PROTOCOL['cases']
    assert len(PANEL) == len(set(map(base, PANEL))) == 164
    events = defaultdict(list)
    for row in read_jsonl(POOL / 'candidate_pool.jsonl.gz'):
        events[row['case']].append(row)
    assert sum(controls[B][t]['forward_count'] for t in PANEL) == 1395
    assert sum(len(events.get(t, [])) for t in PANEL) == 1281
    return controls, events


def generate(engine, case, cid, commit, **kw):
    config = CONFIGS.get(cid, dict(CONFIGS[B], id=cid))
    if cid.startswith('M'):
        kw.update(m=int(cid[1:]), fused=True)
    return fixed.generate(engine, case, config, execution_commit=commit, **kw)


def compare(v, expected, *, replay=False):
    actual = v
    if replay:
        assert v['head_calls'] == v['local_calls'] == 0
        actual = dict(v, head_calls=v['replayed_scores'])
    diff = timing_differences(actual, expected)
    assert not diff, (v['task_id'], v['config'], diff)
    assert v['local_calls'] == expected.get('local_calls', 0)
    assert v['forward_count'] == v['O'] - v['S'] + v['Z']


def compact(v):
    names = ('config', 'task_id', 'base_task_id', 'completion_token_ids', 'output',
             'forward_count', 'head_calls', 'normal_token_count', 'expand_count', 'delete_count',
             'O', 'S', 'Z', 'statistics', 'normal_submissions_histogram', 'passed', 'failure_reason',
             'outer_rounds', 'actual_submitted_count', 'final_remaining_masks', 'stop_reason',
             'execution_commit', 'score_source', 'official_evaluation', 'sampling_key_sha256')
    return dict({k: v[k] for k in names if k in v}, local_calls=v.get('local_calls', 0),
                replayed_scores=v.get('replayed_scores', 0))
