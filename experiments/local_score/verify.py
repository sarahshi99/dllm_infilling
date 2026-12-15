"""Read-only checks of portable experiment records against the historical inputs."""
import argparse
from collections import Counter, defaultdict
import json
import math

import numpy as np

from .common import (B, CONTROLS, LOCAL, MS, OUT, PANEL, POOL, PROTOCOL, REPLAY, atomic_json,
                     base, history, read_jsonl)


def check_events(folder, refs):
    events = list(read_jsonl(folder / 'events.jsonl.gz'))
    lookup = {e['state_id']: e for group in refs.values() for e in group}
    assert len(lookup) == len(events) == len(set(e['state_id'] for e in events)) == 6769
    counts, first = Counter(), {}
    names = [f'M{m}' for m in MS]
    for e in sorted(events, key=lambda v: (v['case'], v['round'], v['slot'])):
        old = lookup[e['state_id']]
        for key in ('case', 'round', 'slot', 'target', 'candidate', 'key', 'chain_prefix', 'p', 'q', 'b_accept'):
            assert e[key] == old[key], (e['state_id'], key)
        assert e['predecessor'] == old['chain_prefix'][-1][-1]
        assert e['b_accept'] == (e['q'] >= .9)
        assert math.isclose(e['N'], e['p'] * math.exp(e['delta_y']), rel_tol=1e-12)
        last_r = last_t = math.inf
        last_d = 0
        for name in names:
            v = e[name]
            assert 0 <= v['R'] <= last_r + 1e-12 and 0 <= v['T'] <= last_t + 1e-12
            assert last_d <= v['D'] + 1e-12
            last_r, last_t, last_d = v['R'], v['T'], v['D']
            assert math.isclose(v['R'] + v['coverage'], e['p_sum'], abs_tol=1e-12)
            assert abs(e['N'] / (v['D'] + v['R']) - v['score']) < 2e-6
            assert (v['score'] >= .9) == (v['plain'] >= .9) == v['accept']
            if v['accept'] != e['b_accept']:
                counts[name] += 1
                first.setdefault((name, e['case']), e['state_id'])
    accuracy = json.loads((folder / 'accuracy.json').read_text())
    for name in names:
        assert counts[name] == accuracy['groups'][name]['all']['disagreements']
    actual = {(r['method'], r['case']):r['state_id'] for r in
              read_jsonl(folder / 'first_disagreements.jsonl.gz') if r['method'] in names}
    assert actual == first
    folds = json.loads((POOL / 'folds.json').read_text())
    for fit in accuracy['oof']:
        train = [e for e in events if folds[e['base_task_id']] != fit['fold']]
        # Independent sweep over ties with whole probability groups switched together.
        by_p = defaultdict(int)
        errors = sum(not e['b_accept'] for e in train)
        for e in train:
            by_p[e['p']] += 1 if e['b_accept'] else -1
        candidates = []
        for p in sorted(set(by_p) | {0., .9, 1.}):
            candidates.append((errors, abs(p-.9), -p))
            errors += by_p[p]
        best = min(candidates)
        assert (fit['train_errors'], fit['threshold']) == (best[0], -best[2])
    return dict(exact_event_identities=len(events), first_disagreement_records=len(first),
                disagreements=dict(counts), independent_fold_fits=5)


def check_scores(folder, refs):
    valid = {e['state_id'] for tid in PANEL for e in refs.get(tid, [])}
    assert len(valid) == 1281
    totals = {}
    for variant in ('plain', 'fused'):
        rows = list(read_jsonl(folder / f'scoring_{variant}.jsonl.gz'))
        total, positions = Counter(), Counter()
        for row in rows:
            assert row['state_id'] in valid
            for j, cid in enumerate(row['order']):
                positions[row['state_id'], cid, j] += 1
                assert row['ns'][cid] > 0
                total[cid] += row['ns'][cid]
        assert len(positions) == len(valid)*25 and set(positions.values()) == {1}
        assert len({(r['state_id'], r['rep']) for r in rows}) == len(rows) == 6405
        totals[variant] = dict(total)
    return totals


def check_decisions(folder, selected):
    """Compare only the common prefix. Audit independent calls beyond it without B inputs."""
    expected = {(r['case'],r['round'],r['slot']): r for r in read_jsonl(folder/'events.jsonl.gz')}
    local = {r['task_id']: r for r in read_jsonl(folder/'quality.jsonl.gz') if r['config'] == selected}
    first = {r['case']:r['state_id'] for r in read_jsonl(folder/'first_disagreements.jsonl.gz')
             if r['method'] == selected}
    prefix = beyond = 0
    actual = {}
    for row in read_jsonl(folder/'local_actions.jsonl.gz'):
        t = row['task_id']
        calls = 0
        for turn in row['trace']:
            for e in turn['events']:
                assert e['raw'] == e['final']
                if e['mode'] != 'fixed_score':
                    continue
                calls += 1
                assert e['visible_slots'] and e['committed'] == (e['candidate_probability'] >= .9)
                if t in actual:
                    beyond += 1
                    continue
                ref = expected[t, turn['round'], e['slot']]
                assert (ref['candidate'],ref['target'],ref['key']) == (e['raw'],e['position'],e['key'])
                assert e['candidate_probability'] == ref[selected]['score']
                prefix += 1
                if e['committed'] != ref['b_accept']:
                    actual[t] = ref['state_id']
        assert calls == local[t]['local_calls'] and len(row['trace']) == local[t]['forward_count']
    assert actual == first and prefix+beyond == sum(x['local_calls'] for x in local.values())
    return dict(local_score_prefix_matches=prefix, independent_post_split_calls=beyond,
                reproduced_first_divergences=len(first))


def check_intervals(folder, data, timed, selected, repetitions):
    """Independently weight whole tasks by multiplicity, without indexing scored rows."""
    rng = np.random.default_rng(20261215)
    weights = np.array([np.bincount(rng.choice(164,164), minlength=164) for _ in range(10000)])
    errors = []

    def compare(point, samples, published):
        actual = [point, *np.percentile(samples, [2.5, 97.5])]
        errors.append(float(np.max(np.abs(np.array(actual) - [published[k] for k in ('estimate','lo','hi')]))))

    costs = defaultdict(lambda: np.zeros(164))
    for r in timed:
        costs[r['config']][int(base(r['task_id']))] += r['generation_sec']/repetitions
    times = json.loads((folder/'timing_summary.json').read_text())['methods']
    for cid in ([selected] if selected else []) + [REPLAY]:
        for ref, pair in times[cid]['vs'].items():
            x, y = costs[cid], costs[ref]
            a, b = weights @ x, weights @ y
            compare(x.sum()-y.sum(), a-b, pair['delta_sec'])
            compare(y.sum()/x.sum(), b/a, pair['speedup'])
    if selected:
        rates = {}
        for cid, group in data.items():
            sums = np.zeros((164,2))
            for t,r in group.items():
                sums[int(base(t))] += [int(r['passed']),1]
            rates[cid] = sums[:,0]/sums[:,1]
        paired = json.loads((folder/'quality_summary.json').read_text())['selected_minus_reference']
        for ref, pair in paired.items():
            diff = 100*(rates[selected]-rates[ref])
            compare(diff.mean(), (weights @ diff)/164, pair['quality_pp'])
    assert max(errors) < 1e-10
    return dict(independent_intervals=len(errors), max_interval_roundoff=max(errors))


def check_generation(folder, controls, check, scores):
    lock = json.loads((folder / 'selection.json').read_text())
    assert lock['wall_ns'] == scores['fused'] and lock['plain_ns'] == scores['plain']
    eligible = sorted((check['disagreements'].get(cid, 0), v, int(cid[1:]), cid)
                      for cid,v in lock['wall_ns'].items() if v < lock['wall_ns'][B])
    chosen = eligible[0][-1] if eligible else None
    assert chosen == lock['selected']
    natural = {r['task_id']:r for r in read_jsonl(folder / 'natural.jsonl.gz')}
    assert sorted(natural) == PROTOCOL['cases']
    for t, r in natural.items():
        for k in ('completion_token_ids', 'passed', 'forward_count', 'head_calls', 'O', 'S', 'Z'):
            assert r[k] == controls[B][t][k]
    data = defaultdict(dict)
    for row in read_jsonl(folder / 'quality.jsonl.gz'):
        cid, tid = row['config'], row['task_id']
        assert tid not in data[cid]
        assert row['forward_count'] == row['O'] - row['S'] + row['Z']
        assert row['passed'] == row['official_evaluation']['passed']
        assert row['official_evaluation']['task_id'] == tid
        data[cid][tid] = row
        if cid == chosen:
            assert row['head_calls'] == 0
            changed = row['output'] != controls[B][tid]['output']
            assert changed == (row['score_source'] == 'official 3s changed output')
    assert set(data) == set(CONTROLS) | ({chosen} if chosen else set())
    summary = json.loads((folder / 'quality_summary.json').read_text())
    for cid, group in data.items():
        assert sorted(group) == PROTOCOL['cases']
        rates = [np.mean([r['passed'] for t,r in group.items() if base(t) == str(i)]) for i in range(164)]
        assert abs(np.mean(rates)-summary['methods'][cid]['base_rate']['estimate']) < 1e-12
    if chosen:
        check.update(check_decisions(folder, chosen))
        changes = list(read_jsonl(folder / 'propagation.jsonl.gz'))
        assert len(changes) == summary_count(folder, chosen)
        diff = {r['task_id'] for r in changes}
        for t in PROTOCOL['cases']:
            if t not in diff:
                for k in ('completion_token_ids', 'forward_count', 'passed'):
                    assert data[chosen][t][k] == data[B][t][k]
    replay = list(read_jsonl(folder / 'replay_validation.jsonl.gz'))
    assert [r['task_id'] for r in replay] == PANEL
    assert all(r['trace_equal'] and r['tokens_equal'] and r['keys_equal'] and r['head_calls'] == 0 for r in replay)
    assert sum(r['replayed_scores'] for r in replay) == 1281
    assert sum(r['forward_count'] for r in replay) == 1395
    window = json.loads((folder / 'timing_window.json').read_text())
    timed = list(read_jsonl(folder / 'generation_timing.jsonl.gz'))
    names = window['methods']
    assert window['session'] == json.loads((folder / 'environment.json').read_text())['session']
    assert len(timed) == len(names) * len(PANEL) * (5 if chosen else 4)
    for i, r in enumerate(timed):
        block, pos = divmod(i, len(names))
        rep, j = divmod(block, len(PANEL))
        expected = names[(pos + j + rep) % len(names)]
        assert (r['task_id'],r['config'],r['rep'],r['position']) == (PANEL[j],expected,rep,pos)
        assert r['generation_sec'] > 0
        assert r['completion_token_ids'] == data[B if expected == REPLAY else expected][PANEL[j]]['completion_token_ids']
    check.update(check_intervals(folder, data, timed, chosen, window['repetitions']))
    return dict(selected=chosen, quality_rows=sum(map(len, data.values())), new_B_cases=len(natural),
                replay_cases=len(replay), timed_rows=len(timed), score_selection_recomputed=True)


def summary_count(folder, name):
    return json.loads((folder / 'accuracy.json').read_text())['groups'][name]['all']['cases_disagree']


def check_database(folder, controls, refs):
    import sqlite3
    from pathlib import Path
    # Immutable URI avoids any writes, including journal files, in the older worktree.
    src = Path(json.loads((folder/'audit.json').read_text())['source']).parent / 'results.sqlite'
    if not src.exists():
        return {}
    seen, count = set(), 0
    with sqlite3.connect(src.as_uri()+'?mode=ro&immutable=1', uri=True) as db:
        for payload, in db.execute("SELECT payload FROM results WHERE kind='natural' AND config='B_9'"):
            row = json.loads(payload)
            t = row['task_id']
            assert t not in seen
            seen.add(t)
            for key in ('completion_token_ids', 'output', 'passed', 'forward_count', 'head_calls', 'O', 'S', 'Z'):
                assert row[key] == controls[B][t][key]
            calls = [(turn['round'], e) for turn in row['action_trace'] for e in turn['events']
                     if e['mode'] == 'fixed_score']
            assert row['eligible'] == refs.get(t, []) and len(calls) == row['head_calls']
            for (step,e), old in zip(calls, row['eligible'], strict=True):
                assert (step, e['slot'], e['position'], e['raw'], e['key'], e['candidate_probability'],
                        e['committed']) == tuple(old[k] for k in
                            ('round','slot','target','candidate','key','q','b_accept'))
                assert e['raw'] == e['final']
            count += len(calls)
    assert len(seen) == 1033 and count == 6769
    return dict(previous_natural_trajectories=len(seen), previous_natural_score_actions=count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    folder = LOCAL / 'archive_check' if args.archive else OUT
    if args.archive and not (folder / 'events.jsonl.gz').exists():
        folder = OUT / 'archive'
    controls, refs = history()
    checks = check_events(folder, refs)
    if args.archive:
        checks.update(check_database(folder, controls, refs))
        seen = set()
        for r in read_jsonl(folder / 'quality.jsonl.gz'):
            key = (r['config'], r['task_id'])
            assert key not in seen
            seen.add(key)
            old = controls[key[0]][key[1]]
            assert all(r[k] == old[k] for k in ('output','completion_token_ids','passed','head_calls',
                        'forward_count','O','S','Z','expand_count','delete_count'))
            assert r['O'] - r['S'] + r['Z'] == r['forward_count']
        assert len(seen) == len(CONTROLS)*1033
        checks['historical_quality_records'] = len(seen)
    if (folder / 'scoring_fused.jsonl.gz').exists():
        totals = check_scores(folder, refs)
        checks.update(scoring_calls_per_implementation=1281*25)
        if not args.archive:
            checks.update(check_generation(folder, controls, checks, totals))
    elif not args.archive:
        raise RuntimeError('formal timing unavailable')
    checks.update(scope='archived tensors only' if args.archive else 'new generation and paired timing')
    atomic_json(folder / 'verification.json', checks)
    print(json.dumps(checks))


if __name__ == '__main__':
    main()
