"""Record and verify fixed B scores, then time four methods in one GPU session."""
from collections import defaultdict
import fcntl
import gzip
import json
import math
import os
import platform
import sqlite3
import subprocess
import sys
from uuid import uuid4

from experiments.context_foundation.common import atomic_json, utc
from experiments.fixed_candidate import paired_timing as frozen
from experiments.fixed_candidate.finish import timing_differences
from experiments.fixed_candidate.run import generate, version
from experiments.k4_batch_common import write_gzip
from experiments.threshold_eval.common import gpu_observation

OUT = frozen.OUT.with_name('dreamon_b_score_replay_20261208_v1')
LOCAL = OUT / 'local'
BASE = 'a669f93c4b191c620cf44a68a34dc1e9b1e6fac7'
B, REPLAY, A, K2 = CONFIG_IDS = ('B_8', 'B_replay', 'A_match', 'K2_9')
DATASETS = frozen.DATASETS
REPETITIONS = 4
TOTAL = 8864


def plan():
    original, expected, mbpp, protocol = frozen.preflight()
    cases = original['cases']
    configs = {c['id']: c for c in original['configs']}
    configs[REPLAY] = dict(configs[B], id=REPLAY)
    schedule = []
    for dataset in DATASETS:
        for repetition in range(REPETITIONS):
            for index, task_id in enumerate(cases[dataset]):
                offset = (index + repetition) % len(CONFIG_IDS)
                order = CONFIG_IDS[offset:] + CONFIG_IDS[:offset]
                schedule.append(dict(dataset=dataset, task_id=task_id, case_index=index,
                                     repetition=repetition, configs=list(order)))
    positions = defaultdict(list)
    for block in schedule:
        for order, cid in enumerate(block['configs'], 1):
            positions[block['dataset'], block['task_id'], cid].append(order)
    assert len(positions) * REPETITIONS == TOTAL
    assert all(sorted(v) == [1, 2, 3, 4] for v in positions.values())
    manifest = dict(source_commit=BASE, cases=cases, configs=[configs[c] for c in CONFIG_IDS],
                    protocol=original['protocol'], repetitions=REPETITIONS,
                    rotation='cyclic left shift by (zero-based case_index + repetition) % 4',
                    schedule=schedule, dataset_order=list(DATASETS),
                    warmup_cases=original['warmup_cases'], warmup_repetitions=original['warmup_repetitions'],
                    formal_counts={ds: len(cases[ds]) * len(CONFIG_IDS) * REPETITIONS for ds in DATASETS}
                    | {'total': TOTAL})
    return manifest, expected, mbpp, protocol


def progress(phase, **fields):
    row = dict(at=utc(), pid=os.getpid(), phase=phase, **fields)
    atomic_json(LOCAL / 'progress.json', row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def record_validate(db, decode, manifest, engine, torch):
    keys = [(ds, tid) for ds in DATASETS for tid in manifest['cases'][ds]]
    db.execute('CREATE TABLE capture (dataset TEXT, task_id TEXT, trace BLOB)')
    q_log, offsets, scores = [], {}, []
    for i, (ds, tid) in enumerate(keys, 1):
        log = []
        baseline = decode(ds, tid, B, 'recording', trace=True, detailed=True, score_log=log)
        assert baseline['head_calls'] == len(log), (ds, tid)
        assert all(math.isfinite(s['q']) and 0 <= s['q'] <= 1 for s in log), (ds, tid)
        offsets[ds, tid] = (len(scores), len(log))
        scores.extend(s['q'] for s in log)
        q_log.append(dict(dataset=ds, task_id=tid, calls=log))
        with db:
            db.execute('INSERT INTO capture VALUES (?, ?, ?)',
                       (ds, tid, gzip.compress(json.dumps(baseline).encode(), compresslevel=1)))
        if i % 50 == 0 or i == len(keys):
            progress('recording', cases=i, scores=len(scores))
    write_gzip(OUT / 'scores_fp32.jsonl.gz', q_log)
    gpu_scores = torch.tensor(scores, dtype=torch.float32, device=engine.device)
    tables = {key: gpu_scores.narrow(0, start, count) for key, (start, count) in offsets.items()}
    torch.cuda.synchronize(engine.device)

    validation = []
    for i, entry in enumerate(q_log, 1):
        ds, tid = entry['dataset'], entry['task_id']
        (packed,) = db.execute('SELECT trace FROM capture WHERE dataset=? AND task_id=?', (ds, tid)).fetchone()
        baseline = json.loads(gzip.decompress(packed))
        log = []
        replay = decode(ds, tid, REPLAY, 'validation', trace=True, detailed=True,
                        score_log=log, replay_scores=tables[ds, tid])
        # JSON normalization gives the fresh trace the same tuple/list representation.
        replay_trace = json.loads(json.dumps(replay['action_trace']))
        matches = dict(
            score_calls=log == entry['calls'],
            sampling_keys=replay['sampling_key_sha256'] == baseline['sampling_key_sha256'],
            round_trace=replay_trace == baseline['action_trace'],
            generation=not timing_differences(dict(replay, head_calls=baseline['head_calls']), baseline),
            actual_old_head_zero=replay['head_calls'] == 0,
            logical_count=replay['replayed_scores'] == baseline['head_calls'],
        )
        if not all(matches.values()):
            atomic_json(LOCAL / 'validation_failure.json',
                        dict(dataset=ds, task_id=tid, matches=matches, baseline=baseline,
                             replay=replay, scores=entry['calls'], replay_scores=log))
            raise RuntimeError(f'replay diverged in {ds}/{tid}: {matches}')
        validation.append(dict(dataset=ds, task_id=tid,
                               recording_sec=baseline['generation_sec'], validation_sec=replay['generation_sec'],
                               real_b_head_calls=baseline['head_calls'], replay_head_calls=replay['head_calls'],
                               logical_replays=replay['replayed_scores'], forward_count=replay['forward_count'],
                               case_passed=replay['passed'], **matches))
        if i % 50 == 0 or i == len(keys):
            progress('validation', cases=i, scores=len(scores))
    write_gzip(OUT / 'validation.jsonl.gz', validation)
    return tables


def execute(manifest, expected, mbpp, protocol, session, db):
    import torch

    engine, inputs = frozen.load_inputs(manifest, mbpp, protocol, local=LOCAL)
    try:
        session['model_metadata'] = frozen.read_json(LOCAL / f'model_{os.getpid()}.json')
        configs = {c['id']: c for c in manifest['configs']}

        def decode(ds, tid, cid, stage, **kw):
            result = generate(engine, inputs[ds][tid], configs[cid], execution_commit=session['execution_commit'],
                              timestamps=True, **kw)
            historical = expected[ds, tid, B if cid == REPLAY else cid]
            result['logical_head_calls'] = result.get('replayed_scores', result['head_calls'])
            diff = timing_differences(dict(result, head_calls=result['logical_head_calls']), historical)
            if diff or (cid == REPLAY and result['head_calls']):
                atomic_json(LOCAL / 'generation_failure.json',
                            dict(dataset=ds, stage=stage, actual=result, differences=diff))
                raise RuntimeError(f'frozen generation diverged: {ds}/{tid}/{cid}/{stage}')
            result.update(dataset=ds, stage=stage, passed=historical['passed'],
                          generation_verified=True, session_id=session['id'])
            return result

        tables = record_validate(db, decode, manifest, engine, torch)

        def measure(ds, tid, cid, stage):
            kw = {'replay_scores': tables[ds, tid]} if cid == REPLAY else {}
            return decode(ds, tid, cid, stage, **kw)

        progress('warmup_started')
        warmup = [dict(measure(ds, tid, cid, 'warmup'), repetition=rep)
                  for ds in DATASETS for rep in range(manifest['warmup_repetitions'])
                  for tid in manifest['warmup_cases'][ds] for cid in CONFIG_IDS]
        write_gzip(OUT / 'warmup.jsonl.gz', warmup)
        session['formal_started_at'] = utc()
        frozen.run_formal(db, measure, manifest, session, report_progress=progress)
        session['formal_ended_at'] = utc()
    finally:
        engine.hook.remove()


def main():
    manifest, expected, mbpp, protocol = plan()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'formal.jsonl.gz').exists():
            raise FileExistsError('a complete window already exists')
        atomic_json(OUT / 'manifest.json', manifest)
        session = dict(id=uuid4().hex, execution_commit=version(), started_at=utc(),
                       python=sys.executable, platform=platform.platform(), argv=sys.argv,
                       worktree=str(OUT.parents[1]), cuda_environment={key: os.environ.get(key) for key in
                           ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'TOKENIZERS_PARALLELISM')},
                       initial_gpu=gpu_observation(), driver=subprocess.check_output(
                           ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines(),
                       pip_freeze=subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines())
        # A failed window keeps its ledger and is never spliced into another window.
        db_path = LOCAL / f'session-{session["id"]}.sqlite'
        progress('loading', ledger=str(db_path))
        status = 'failed'
        try:
            with sqlite3.connect(db_path) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('PRAGMA synchronous=FULL')
                db.execute('CREATE TABLE blocks (idx INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
                execute(manifest, expected, mbpp, protocol, session, db)
                blocks = frozen.read_blocks(db)
                assert len(blocks) * len(CONFIG_IDS) == TOTAL
            write_gzip(OUT / 'gpu_groups.jsonl.gz', (b['environment'] for b in blocks))
            write_gzip(OUT / 'formal.jsonl.gz', (r for b in blocks for r in b['results']))
            status = 'complete'
        finally:
            session.update(ended_at=utc(), final_gpu=gpu_observation(), status=status)
            atomic_json(LOCAL / f'session-{session["id"]}.json', session)
            if status == 'complete':
                atomic_json(OUT / 'environment.json', session)
        progress('formal_complete', rows=TOTAL)


if __name__ == '__main__':
    main()
