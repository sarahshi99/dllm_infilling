"""Run the frozen three-method shared-GPU experiment and export portable evidence."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import platform
import random
import sqlite3
import subprocess
import sys
from unittest.mock import patch
from uuid import uuid4

from experiments.context_foundation.common import atomic_json, utc
from experiments.fixed_candidate.finish import foreign_pids, timing_differences
from experiments.fixed_candidate.run import OUT as SOURCE, generate, version
from experiments.k4_batch_common import read_jsonl, write_gzip
from experiments.threshold_eval.common import gpu_observation

OUT = SOURCE.with_name('dreamon_shared_paired_timing_20261204_v1')
LOCAL = OUT / 'local'
BASE = '7c0043990ba4e661ad88212a341b5323373013d5'
CONFIG_IDS = ('B_8', 'A_match', 'K2_9')
CONFIG_CHECK = ((4, 'fixed', .8), (4, 'nohead', 0.7269387245178223), (2, 'nohead', .9))
DATASETS = ('HumanEval', 'MBPP')
CASE_COUNTS = dict(zip(DATASETS, (164, 390)))
FORMAL_COUNTS = dict(zip(DATASETS, (1476, 3510)))
MBPP_ANCHORS = dict(zip(CONFIG_IDS, ((307, 5200, 3456), (302, 5277, 0), (309, 4463, 0))))
QUALITY_FILES = dict(zip(DATASETS, ('quality.jsonl.gz', 'independent.jsonl.gz')))
REPETITIONS = 3
DIAGNOSTIC_SEED = 42
STAGES = ('smoke', 'warmup', 'diagnostic')


def read_json(path):
    return json.loads(path.read_text())


def anchors(rows):
    return tuple(sum(row[key] for row in rows) for key in ('passed', 'forward_count', 'head_calls'))


def preflight():
    frozen = read_json(SOURCE / 'frozen_workpoints.json')
    protocol = read_json(SOURCE / 'protocol.json')
    by_id = {row['id']: row for row in frozen['timing_configs']}
    independent = {row['id']: row for row in frozen['independent_configs']}
    configs = [by_id[cid] for cid in CONFIG_IDS]
    assert len(by_id) == len(frozen['timing_configs'])
    assert len(independent) == len(frozen['independent_configs'])
    for c, cid, shape in zip(configs, CONFIG_IDS, CONFIG_CHECK):
        assert c['id'] == cid and (c['k'], c['method'], c['threshold']) == shape
        assert c['order'] == 'global' and c == independent[cid]
    assert frozen['matched_config'] == by_id['A_match']
    assert frozen['timing_repetitions'] == protocol['timing_repetitions'] == REPETITIONS
    assert frozen['timing_cases'] == protocol['timing_cases']
    assert protocol['seed'] == 42
    assert {k: protocol['protocol'][k] for k in ('batch_size', 'temperature', 'top_p')} == {
        'batch_size': 1, 'temperature': .2, 'top_p': .9,
    }
    cases = dict(zip(DATASETS, (frozen['timing_cases'], frozen['independent_cases'])))
    mbpp_rows = read_jsonl(SOURCE / 'independent_cases.jsonl.gz')
    assert [r['task_id'] for r in mbpp_rows] == cases['MBPP']
    assert set(cases['HumanEval']) <= set(protocol['cases'])
    expected, schedule, smoke, diagnostic = {}, [], {}, {}
    for dataset in DATASETS:
        ids = cases[dataset]
        assert len(ids) == len(set(ids)) == len({tid.split('/')[2] for tid in ids}) == CASE_COUNTS[dataset]
        prefix = 'HumanEval' if dataset == 'HumanEval' else 'Mbpp'
        assert all(tid.startswith(f'SingleLineInfilling/{prefix}/') for tid in ids)
        expected_keys = {(dataset, tid, cid) for tid in ids for cid in CONFIG_IDS}
        for r in read_jsonl(SOURCE / QUALITY_FILES[dataset]):
            key = dataset, r['task_id'], r['config']
            if key not in expected_keys:
                continue
            assert key not in expected, key
            c = by_id[r['config']]
            assert all(r[field] == c[field] for field in ('method', 'threshold', 'k'))
            assert r['seed'] == 42 and r.get('order', 'global') == 'global'
            assert isinstance(r['passed'], bool)
            if c['method'] == 'nohead':
                assert r['head_calls'] == 0
            expected[key] = r
        assert expected_keys <= expected.keys()
        smoke[dataset] = [ids[0], next(tid for tid in ids[1:]
                                      if expected[dataset, tid, 'B_8']['head_calls'] > 0)]
        diagnostic[dataset] = random.Random(DIAGNOSTIC_SEED).sample(ids, 16)
        start = len(schedule)
        for repetition in range(REPETITIONS):
            for index, tid in enumerate(ids):
                offset = (index + repetition) % len(configs)
                order = CONFIG_IDS[offset:] + CONFIG_IDS[:offset]
                schedule.append(dict(dataset=dataset, task_id=tid, case_index=index,
                                     repetition=repetition, configs=list(order)))
        assert (len(schedule) - start) * len(configs) == FORMAL_COUNTS[dataset]
    for cid, target in MBPP_ANCHORS.items():
        assert anchors([expected['MBPP', tid, cid] for tid in cases['MBPP']]) == target
    assert len(expected) == 1662 and sum(FORMAL_COUNTS.values()) == 4986
    manifest = dict(source_commit=BASE, configs=configs, cases=cases, schedule=schedule,
                    dataset_order=list(DATASETS), repetitions=REPETITIONS, rotation=frozen['timing_order'],
                    formal_counts={**FORMAL_COUNTS, 'total': 4986}, quality_files=QUALITY_FILES,
                    historical_join_key=['dataset', 'task_id', 'config'],
                    protocol={k: protocol[k] for k in ('model', 'snapshot', 'head', 'model_dtype',
                              'head_dtype', 'head_lambda', 'seed', 'protocol', 'sampler')},
                    smoke=smoke, warmup_cases=smoke, warmup_repetitions=2,
                    diagnostic=dict(seed=DIAGNOSTIC_SEED, config='B_8', cases=diagnostic,
                                    order='random.Random(42).sample(frozen IDs, 16), independently per dataset',
                                    phases=['unmodified decode', 'CUDA event decode']))
    validate_schedule(manifest)
    return manifest, expected, mbpp_rows, protocol


def validate_schedule(manifest):
    counts = defaultdict(Counter)
    keys = set()
    for g in manifest['schedule']:
        dataset, tid, index, rep = (g[k] for k in ('dataset', 'task_id', 'case_index', 'repetition'))
        assert tid == manifest['cases'][dataset][index] and 0 <= rep < REPETITIONS
        offset = (index + rep) % 3
        assert tuple(g['configs']) == CONFIG_IDS[offset:] + CONFIG_IDS[:offset]
        for order, cid in enumerate(g['configs'], start=1):
            key = dataset, tid, cid, rep
            assert key not in keys, key
            keys.add(key)
            counts[dataset, tid, cid][order] += 1
    assert len(keys) == 4986 and len(counts) == 1662
    assert all(c == {1: 1, 2: 1, 3: 1} for c in counts.values())


def save_manifest(manifest):
    path = OUT / 'manifest.json'
    if path.exists():
        assert read_json(path) == manifest, 'existing manifest differs from the frozen plan'
    else:
        atomic_json(path, manifest)


class EventPairs:
    def __init__(self, torch):
        self.torch = torch
        self.events = []

    def pair(self):
        pair = tuple(self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.events.append(pair)
        return pair

    def elapsed_ms(self):
        return [start.elapsed_time(end) for start, end in self.events]


def checked(engine, row, config, old, session, dataset, stage, **kw):
    result = generate(engine, row, config, execution_commit=session['execution_commit'], timestamps=True, **kw)
    diff = timing_differences(result, old)
    if diff or (config['method'] == 'nohead' and result['head_calls'] != 0):
        failure = LOCAL / f'drift-{session["id"]}-{uuid4().hex}.json'
        atomic_json(failure, dict(dataset=dataset, stage=stage, differences=diff, actual=result,
                                   historical={k: v for k, v in old.items() if k != 'generation_sec'},
                                   gpu=gpu_observation()))
        raise RuntimeError(f'generation diverged: {failure}')
    result.update(dataset=dataset, stage=stage, passed=old['passed'], generation_verified=True, session_id=session['id'])
    return result


def load_inputs(manifest, mbpp_rows, protocol, local=LOCAL):
    from experiments.fixed_candidate.adapter import Engine
    from experiments.threshold_eval import runner as historical

    # Reuse the original model/data loader with only this run's spec and output directory.
    with patch.object(historical, 'SHARED', local), patch.object(historical, 'spec', return_value=protocol):
        old = historical.load_engine(True)
        old.hook.remove()
        engine = Engine(old.model, old.tokenizer, old.head, old.special)
        he_by_id = {row['task_id']: row for row in historical.data(engine)}
    for row in mbpp_rows:
        row['prefix_ids'] = engine.tokenizer.encode(row['prompt'], add_bos=True, add_eos=False)
        row['suffix_ids'] = engine.tokenizer.encode(row['suffix'], add_bos=False, add_eos=True)
    rows = {'HumanEval': he_by_id, 'MBPP': {row['task_id']: row for row in mbpp_rows}}
    assert all(set(manifest['cases'][ds]) <= rows[ds].keys() for ds in DATASETS)
    return engine, rows


def premeasure(measure, manifest, torch):
    rows = {stage: [] for stage in STAGES}
    for dataset in DATASETS:
        for stage, n in [('smoke', 1), ('warmup', manifest['warmup_repetitions'])]:
            for rep in range(n):
                for tid in manifest['smoke'][dataset]:
                    for cid in CONFIG_IDS:
                        result = measure(dataset, tid, cid, stage)
                        rows[stage].append(dict(result, repetition=rep))
        assert any(r['head_calls'] > 0 for r in rows['smoke'] if r['dataset'] == dataset)
        progress('smoke_passed', dataset=dataset)
    for dataset in DATASETS:
        for tid in manifest['diagnostic']['cases'][dataset]:
            baseline = measure(dataset, tid, 'B_8', 'diagnostic')
            timings = {key: EventPairs(torch) for key in ('correction', 'threshold')}
            measured = measure(dataset, tid, 'B_8', 'diagnostic', head_timing=timings)
            assert not timing_differences(measured, baseline)
            events = {key: pairs.elapsed_ms() for key, pairs in timings.items()}
            assert all(len(values) == measured['head_calls'] for values in events.values())
            rows['diagnostic'].append(dict(dataset=dataset, task_id=tid, config='B_8',
                baseline=dict(baseline), measured=dict(measured), event_ms=events))
        progress('diagnostic_passed', dataset=dataset)
    return rows


def progress(phase, **fields):
    row = dict(at=utc(), pid=os.getpid(), phase=phase, **fields)
    atomic_json(LOCAL / 'progress.json', row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def read_blocks(db):
    return [json.loads(payload) for (payload,) in db.execute('SELECT payload FROM blocks ORDER BY idx')]


def run_formal(db, measure, manifest, session, report_progress=progress):
    done = {idx for (idx,) in db.execute('SELECT idx FROM blocks')}
    for idx, group in enumerate(manifest['schedule']):
        if idx in done:
            continue
        dataset, tid, rep = (group[k] for k in ('dataset', 'task_id', 'repetition'))
        if idx == 0 or dataset != manifest['schedule'][idx - 1]['dataset']:
            report_progress('formal_started', dataset=dataset, blocks=idx)
        before = gpu_observation()
        results = [dict(measure(dataset, tid, cid, 'formal'), repetition=rep, order=order,
                        case_index=group['case_index'], group_index=idx)
                   for order, cid in enumerate(group['configs'], start=1)]
        after = gpu_observation()
        environment = dict(group, group_index=idx, session_id=session['id'], process_id=os.getpid(),
                           before=before, after=after, foreign_pids_before=foreign_pids(before),
                           foreign_pids_after=foreign_pids(after))
        # All results and both snapshots commit together; an interrupted block stays absent.
        with db:
            db.execute('INSERT INTO blocks VALUES (?, ?)', (idx, json.dumps(
                dict(environment=environment, results=results), ensure_ascii=False, allow_nan=False)))
        if (idx + 1) % 20 == 0 or group['case_index'] == len(manifest['cases'][dataset]) - 1:
            report_progress('formal', dataset=dataset, repetition=rep + 1, task_id=tid,
                            rows=len(results) * (idx + 1), foreign_pids=environment['foreign_pids_after'])


def run(manifest, expected, mbpp_rows, protocol):
    import torch

    with (LOCAL / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(LOCAL / 'paired.sqlite') as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS blocks (idx INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
            db.commit()
            if db.execute('SELECT COUNT(*) FROM blocks').fetchone()[0] < len(manifest['schedule']):
                measure_session(db, manifest, expected, mbpp_rows, protocol, torch)
            blocks = read_blocks(db)
    assert len(blocks) * 3 == 4986
    write_gzip(OUT / 'formal.jsonl.gz', (r for b in blocks for r in b['results']))
    write_gzip(OUT / 'gpu_groups.jsonl.gz', (b['environment'] for b in blocks))
    atomic_json(OUT / 'environment.json', dict(sessions=[
        read_json(path) for path in sorted(LOCAL.glob('session-*.json'))]))
    progress('formal_complete', rows=len(blocks) * 3)


def measure_session(db, manifest, expected, mbpp_rows, protocol, torch):
    session = dict(id=uuid4().hex, started_at=utc(), pid=os.getpid(), execution_commit=version(),
                   python=sys.executable, platform=platform.platform(), argv=sys.argv, worktree=str(OUT.parents[1]),
                   cuda_environment={key: os.environ.get(key) for key in (
                       'CUDA_VISIBLE_DEVICES', 'TOKENIZERS_PARALLELISM', 'OMP_NUM_THREADS')},
                   initial_gpu=gpu_observation(), driver=subprocess.check_output(
                       ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines(),
                   pip_freeze=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines())
    session_path = LOCAL / f'session-{session["id"]}.json'
    atomic_json(session_path, session)
    progress('loading', session_id=session['id'], already_committed=db.execute('SELECT COUNT(*) FROM blocks').fetchone()[0])
    engine = None
    try:
        engine, inputs = load_inputs(manifest, mbpp_rows, protocol)
        session['model_metadata'] = read_json(LOCAL / f'model_{os.getpid()}.json')
        atomic_json(session_path, session)
        configs = {c['id']: c for c in manifest['configs']}

        def measure(dataset, tid, cid, stage, **kw):
            return checked(engine, inputs[dataset][tid], configs[cid], expected[dataset, tid, cid],
                           session, dataset, stage, **kw)

        if (OUT / 'diagnostic.jsonl.gz').exists():
            for dataset in DATASETS:
                for rep in range(manifest['warmup_repetitions']):
                    for tid in manifest['warmup_cases'][dataset]:
                        for cid in CONFIG_IDS:
                            row = measure(dataset, tid, cid, 'warmup')
                            with (LOCAL / 'resume_warmup.jsonl').open('a') as f:
                                f.write(json.dumps(dict(row, repetition=rep)) + '\n')
        else:
            rows = premeasure(measure, manifest, torch)
            for stage, values in rows.items():
                write_gzip(OUT / f'{stage}.jsonl.gz', values)
        run_formal(db, measure, manifest, session)
        session['status'] = 'complete'
    finally:
        if engine is not None:
            engine.hook.remove()
        session.update(ended_at=utc(), final_gpu=gpu_observation())
        session.setdefault('status', 'interrupted_or_failed')
        atomic_json(session_path, session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='write and validate the manifest on CPU')
    args = parser.parse_args()
    manifest, expected, mbpp_rows, protocol = preflight()
    LOCAL.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest)
    print(json.dumps(dict(manifest=str(OUT / 'manifest.json'), formal_counts=manifest['formal_counts'],
                          smoke=manifest['smoke'], diagnostic_cases=manifest['diagnostic']['cases']), ensure_ascii=False),
          flush=True)
    if not args.prepare:
        run(manifest, expected, mbpp_rows, protocol)


if __name__ == '__main__':
    main()
