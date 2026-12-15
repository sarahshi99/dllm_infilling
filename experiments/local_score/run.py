"""Single process, single model. Restart this command to resume a partial run."""
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback

import torch

from experiments.threshold_eval.common import gpu_observation, spec
from .capture import natural
from .common import (B, CONTROLS, LOCAL, OUT, POOL, PROTOCOL, atomic_json, compact, fixed,
                     generate, history, progress, utc, write_gzip)
from .decoder import Engine
from .timing import generation_benchmark, lock_selection


def resources(session):
    while True:
        obs = gpu_observation()
        if len(obs['devices']) != 1 or os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise RuntimeError('expected the single mapped H200')
        total, used = map(int, obs['devices'][0].split(',')[3:5])
        with (LOCAL / 'allocation.jsonl').open('a') as f:
            print(json.dumps(obs), file=f)
        # The matching historical run reserved ~17 GB plus CUDA context and scorer buffers.
        if total-used >= 19*1024:
            return obs
        # If only the head fits, use the waiting period to exercise the benchmark
        # on verified historical tensors. These outputs have a separate directory.
        archive = LOCAL / 'archive_check'
        if (total-used >= 2048 and (archive/'audit.json').exists()
                and not (archive/'scoring_environment.json').exists()):
            from .archive_check import measure_archive
            progress('standby_score_timing', session=session.name)
            measure_archive(session)
            torch.cuda.empty_cache()
            continue
        progress('waiting_for_memory', free_mib=total-used, required_mib=19*1024)
        time.sleep(30)


def load(session):
    fixed.OUT = session
    fixed.LOCAL = LOCAL
    frozen = spec()
    for k in ('model', 'snapshot', 'head', 'model_dtype', 'head_dtype', 'seed',
              'head_lambda', 'protocol', 'cases', 'timing_cases', 'sampler'):
        assert frozen[k] == PROTOCOL[k], k
    ref, cases = fixed.load()
    ref.hook.remove()
    engine = Engine(ref.model, ref.tokenizer, ref.head, ref.special)
    assert engine.head.head.output.weight.shape[1] == 256
    source = [{k: v for k, v in r.items() if k not in ('prefix_ids', 'suffix_ids')}
              for r in cases.values()]
    digest = hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True,
                                      separators=(',', ':')).encode()).hexdigest()
    ident = json.loads((POOL / 'data_identity.json').read_text())
    assert digest == ident['data_sorted_rows_compact_sha256']
    assert frozen['head']['sha256'] == ident['head_sha256']
    return engine, cases


def quality(engine, cases, controls, selected, db, commit):
    if selected:
        for i, (tid, case) in enumerate(cases.items(), 1):
            if not db.has('independent', selected, tid):
                # No reference passed into the decoder, including after a disagreement.
                row = generate(engine, case, selected, commit, trace=True)
                assert row['head_calls'] == row['replayed_scores'] == 0
                assert row['local_calls'] == sum(ev['mode'] == 'fixed_score'
                    for t in row['action_trace'] for ev in t['events'])
                assert all(ev['raw'] == ev['final'] for t in row['action_trace'] for ev in t['events'])
                b = controls[B][tid]
                if row['output'] == b['output']:
                    row.update({k: b[k] for k in ('passed', 'failure_reason', 'official_evaluation')},
                               score_source='B_9 exact output')
                else:
                    row.update(db.score(case, row), score_source='official 3s changed output')
                db.put('independent', row)
            if i % 25 == 0 or i == len(cases):
                progress('independent', config=selected, done=i, total=len(cases))
        local = {r['task_id']: r for r in db.rows('independent') if r['config'] == selected}
        assert local.keys() == cases.keys()
        controls[selected] = local
        write_gzip(OUT / 'local_actions.jsonl.gz', (
            dict(task_id=t, trace=r['action_trace']) for t, r in local.items()))
    write_gzip(OUT / 'quality.jsonl.gz', (compact(r) for group in controls.values() for r in group.values()))


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'generation_timing.jsonl.gz').exists():
            progress('already_complete')
            return
        commit = fixed.version()
        session = LOCAL / f"session-{time.time_ns()}-{os.getpid()}"
        session.mkdir()
        controls, pool = history()
        initial = resources(session)
        progress('loading', session=session.name, commit=commit)
        start = utc()
        engine = None
        try:
            engine, cases = load(session)
            env = json.loads((session / 'environment.json').read_text())
            env.update(initial=initial, started=start, session=session.name, platform=platform.platform(),
                       command=sys.orig_argv, tokenizers_parallelism=os.getenv('TOKENIZERS_PARALLELISM'),
                       omp_num_threads=os.getenv('OMP_NUM_THREADS'), driver=subprocess.check_output(
                           ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip(),
                       model=PROTOCOL['model'], head=PROTOCOL['head'], data_revision=PROTOCOL['data_revision'])
            atomic_json(session / 'environment.json', env)
            db = fixed.Store()
            ref, events = natural(engine, cases, controls[B], pool, db, commit)
            write_gzip(OUT / 'b_actions.jsonl.gz', (
                dict(task_id=t, trace=[{k: v for k, v in turn.items() if k not in ('x0','x_after','time_ids')}
                                        for turn in r['action_trace']]) for t, r in ref.items()))
            selected = lock_selection(engine, ref, events, session)
            quality(engine, cases, controls, selected, db, commit)
            generation_benchmark(engine, cases, controls, ref, selected, session, commit)
            env.update(finished=utc(), final=gpu_observation(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
            atomic_json(OUT / 'environment.json', env)
            progress('complete', session=session.name, selected=selected, baselines=list(CONTROLS))
        except Exception:
            progress('failed', session=session.name, error=traceback.format_exc())
            raise
        finally:
            if engine is not None:
                engine.hook.remove()


if __name__ == '__main__':
    main()
