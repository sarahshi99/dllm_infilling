"""Unbatched scorer measurements, one-process paired generation and separate profiling."""
from collections import Counter
import json
import time
from unittest.mock import patch

import torch

from experiments.threshold_eval.common import gpu_observation
from . import decoder
from .capture import panel_path
from .common import (A, B, K2, MS, OUT, PANEL, REPLAY, atomic_json, base, compare, generate,
                     progress, utc, write_gzip)


def rotate(configs, index, rep):
    offset = (index + rep) % len(configs)
    return configs[offset:] + configs[:offset]


def choose(events, ns):
    disagreements = {f'M{m}': sum(r['b_accept'] != r[f'M{m}']['accept'] for r in events)
                     for m in MS}
    eligible = [(n, ns[c], int(c[1:]), c) for c, n in disagreements.items() if ns[c] < ns[B]]
    return dict(selected=min(eligible)[-1] if eligible else None,
                disagreements=disagreements, wall_ns=dict(ns), eligible=sorted(x[-1] for x in eligible))


def read_inputs(path):
    states = torch.load(path, map_location='cuda', weights_only=True)
    return [(s, s.pop('order').view(1, -1)) for s in states]


def components(engine, by_case, path_for, folder, fused):
    """Separate diagnostic on the first 64 real calls. CUDA intervals can include stalls."""
    from contextlib import ExitStack
    from . import score, kernels
    records = []
    original = engine.head.head.output
    with ExitStack() as stack:
        def instrument(owner, attr, label):
            fn = getattr(owner, attr)

            def measure(*args, **kwargs):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                value = fn(*args, **kwargs)
                b.record()
                segments[label] = (a, b)
                return value

            stack.enter_context(patch.object(owner, attr, measure))

        instrument(original, 'forward', 'dense_output')
        instrument(engine, 'correction', 'old_interface')
        if fused:
            instrument(kernels, 'fused_terms', 'select_and_project')
            instrument(kernels, 'normalize', 'normalize_and_return')
        else:
            instrument(score, 'selected_ids', 'select')
            instrument(score, 'project', 'predecessor_and_project')
        for tid in PANEL:
            for (s, ranked), ref in zip(read_inputs(path_for(tid)), by_case[tid]):
                for m in (None, *MS):
                    segments = {}
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    v = decoder.score(engine, s, ranked, 0, m, fused, None, 0)
                    accept = v >= .9
                    wall = time.perf_counter_ns() - start
                    torch.cuda.synchronize()
                    records.append(dict(state_id=ref['state_id'], method=B if m is None else f'M{m}',
                                        wall_ns=wall, accept=accept,
                                        cuda_ms={k:a.elapsed_time(b) for k,(a,b) in segments.items()}))
                if len(records) == 64 * (len(MS)+1):
                    variant = 'fused' if fused else 'plain'
                    write_gzip(folder / f'components_{variant}.jsonl.gz', records)
                    return


@torch.inference_mode()
def scorer_benchmark(engine, by_case, path_for, folder, fused):
    """The common deployed sort already returns ids. Retain by reference, slice inside score."""
    names = [B] + [f'M{m}' for m in MS]
    variant = 'fused' if fused else 'plain'
    totals = Counter()
    measurements, observations = [], []
    original_calls = engine.head.calls

    def measure(cid, s, ranked, ref):
        m = None if cid == B else int(cid[1:])
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        v = decoder.score(engine, s, ranked, 0, m, fused, None, 0)
        accept = v >= .90
        # Every path already returned a Python scalar, including the FP32 full head.
        elapsed = time.perf_counter_ns() - start
        expected = ref['q'] if m is None else ref[cid]['score' if fused else 'plain']
        assert abs(v - expected) < 2e-6 and accept == (expected >= .9), (cid, ref['state_id'], v, expected)
        return elapsed

    # Warm every actual shape, including shortened final K. No reuse of computed scores.
    warmed = set()
    for tid in PANEL:
        inputs = read_inputs(path_for(tid))
        assert len(inputs) == len(by_case[tid])
        for (s, order), ref in zip(inputs, by_case[tid]):
            shape = s['history_mask'].numel()
            if shape not in warmed:
                for _ in range(5):
                    for cid in names:
                        measure(cid, s, order, ref)
                warmed.add(shape)
    warmed_calls = engine.head.calls - original_calls
    for rep in range(5):
        for i, tid in enumerate(PANEL):
            inputs = read_inputs(path_for(tid))
            if i % 30 == 0:
                observations.append(dict(variant=variant, rep=rep, case_index=i, **gpu_observation()))
            for j, ((s, order), ref) in enumerate(zip(inputs, by_case[tid])):
                configs = rotate(names, i+j, rep)
                times = {cid: measure(cid, s, order, ref) for cid in configs}
                totals.update(times)
                measurements.append(dict(task_id=tid, state_id=ref['state_id'], rep=rep,
                                         order=configs, ns=times))
        progress('score_timing', implementation=variant, rounds=rep+1, wall_ns=dict(totals))
    observations.append(dict(variant=variant, **gpu_observation()))
    assert engine.head.calls - original_calls - warmed_calls == len(measurements) == 1281 * 5
    write_gzip(folder / f'scoring_{variant}.jsonl.gz', measurements)
    atomic_json(folder / f'gpu_{variant}.json', observations)
    components(engine, by_case, path_for, folder, fused)
    return totals


def lock_selection(engine, natural, events, session):
    path = OUT / 'selection.json'
    if path.exists():
        return json.loads(path.read_text())['selected']
    by_case = {t: natural[t]['events'] for t in PANEL}
    plain = scorer_benchmark(engine, by_case, panel_path, session, False)
    fast = scorer_benchmark(engine, by_case, panel_path, session, True)
    choice = choose(events, fast)
    for variant in ('plain', 'fused'):
        for file in (f'scoring_{variant}.jsonl.gz', f'gpu_{variant}.json', f'components_{variant}.jsonl.gz'):
            (OUT / file).write_bytes((session / file).read_bytes())
    choice.update(locked_at=utc(), session=session.name, plain_ns=dict(plain),
                  calls_per_round=1281, rounds=5, events=len(events))
    atomic_json(path, choice)
    progress('selection_locked', **choice)
    return choice['selected']


def profile(engine, decode, cid, tid):
    """Separate instrumented run. Record CUDA model intervals and synchronized score wall."""
    intervals, wall = [], []
    forward, score = engine.forward, decoder.score

    def timed_forward(*args):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        result = forward(*args)
        end.record()
        intervals.append((begin, end))
        return result

    def timed_score(*args):
        start = time.perf_counter_ns()
        result = score(*args)
        _ = result >= .9
        wall.append(time.perf_counter_ns() - start)
        return result

    with patch.object(engine, 'forward', timed_forward), patch.object(decoder, 'score', timed_score):
        row = decode(cid, tid)
    assert len(intervals) == row['forward_count']
    assert len(wall) == row['head_calls'] + row['local_calls'] + row['replayed_scores']
    return dict(row, main_cuda_ms=[a.elapsed_time(b) for a, b in intervals], score_wall_ns=wall)


def generation_benchmark(engine, cases, controls, natural, selected, session, commit):
    """Do not resume a partial window in another process. Keep every attempt in local/."""
    if (OUT / 'generation_timing.jsonl.gz').exists():
        return
    names = [B, selected, A, K2, REPLAY] if selected else [B, REPLAY]
    repetitions = 5 if selected else 4
    tables = {t: [e['q'] for e in natural[t]['events']] for t in PANEL}
    validation = []

    def decode(cid, tid, trace=False):
        extra = dict(replay=tables[tid]) if cid == REPLAY else {}
        v = generate(engine, cases[tid], cid, commit, trace=trace, detailed=trace,
                     timestamps=True, **extra)
        expected = controls[B if cid == REPLAY else cid][tid]
        compare(v, expected, replay=cid == REPLAY)
        if trace:
            reference = natural[tid]
            assert v['sampling_key_sha256'] == reference['sampling_key_sha256']
            assert json.loads(json.dumps(v['action_trace'])) == reference['action_trace'], tid
        return {k: v[k] for k in ('config', 'task_id', 'base_task_id', 'generation_sec',
                'forward_count', 'head_calls', 'local_calls', 'replayed_scores',
                'started_unix_ns', 'ended_unix_ns', 'completion_token_ids')}

    for i, tid in enumerate(PANEL):
        row = decode(REPLAY, tid, True)
        validation.append(dict(row, trace_equal=True, keys_equal=True, tokens_equal=True))
        if (i+1) % 40 == 0:
            progress('replay_check', done=i+1, total=len(PANEL))
    assert sum(r['replayed_scores'] for r in validation) == 1281
    assert sum(r['forward_count'] for r in validation) == 1395
    write_gzip(OUT / 'replay_validation.jsonl.gz', validation)
    warmup = [decode(cid, tid) for tid in PANEL[:4] for cid in names]
    write_gzip(session / 'warmup.jsonl.gz', warmup)
    records, loads = [], []
    start = utc()
    with (session / 'blocks.jsonl').open('x') as ledger:
        for rep in range(repetitions):
            for i, tid in enumerate(PANEL):
                order = rotate(names, i, rep)
                loads.append(dict(rep=rep, task_id=tid, **gpu_observation()))
                block = [dict(decode(cid, tid), rep=rep, position=j) for j, cid in enumerate(order)]
                records.extend(block)
                print(json.dumps(block), file=ledger, flush=True)
                if (i+1) % 20 == 0 or i+1 == len(PANEL):
                    progress('generation_timing', rep=rep+1, cases=i+1, rows=len(records))
    end = utc()
    assert len(records) == len(PANEL) * repetitions * len(names)
    loads.append(dict(**gpu_observation()))
    progress('profiling_separately', methods=names)
    profiles = []
    for i, tid in enumerate(PANEL):
        profiles.extend(profile(engine, decode, cid, tid) for cid in rotate(names, i, 0))
        if (i+1) % 40 == 0:
            progress('profile', cases=i+1)
    write_gzip(OUT / 'profile.jsonl.gz', profiles)
    write_gzip(OUT / 'generation_gpu.jsonl.gz', loads)
    atomic_json(OUT / 'timing_window.json', dict(session=session.name, methods=names,
                repetitions=repetitions, cases=PANEL, started=start, ended=end, rows=len(records),
                warmup=PANEL[:4], execution_commit=commit))
    write_gzip(OUT / 'generation_timing.jsonl.gz', records)
