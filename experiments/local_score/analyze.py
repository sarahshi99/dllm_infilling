"""Recompute action, quality, runtime and tail results from the portable records."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json

import numpy as np

from .common import (A, B, CONTROLS, K2, LOCAL, MS, OUT, PANEL, POOL, PROTOCOL, REPLAY,
                     atomic_json, base, read_jsonl, write_gzip)

BASES = [str(i) for i in range(164)]
LOCALS = [f'M{m}' for m in MS]


@lru_cache(maxsize=1)
def draws():
    return np.random.default_rng(20261215).integers(0, 164, size=(10000, 164))


def interval(values, denominator=None, *, total=False):
    a = np.asarray(values, dtype=float)
    assert a.shape == (164,) and np.isfinite(a).all()
    point, samples = a.sum(), a[draws()].sum(axis=1)
    if denominator is not None:
        b = np.asarray(denominator, dtype=float)
        assert b.shape == a.shape and np.all(b >= 0)
        point /= b.sum()
        samples /= b[draws()].sum(axis=1)
    elif not total:
        point /= len(a)
        samples /= len(a)
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(estimate=float(point), lo=float(lo), hi=float(hi))


def task_means(values, labels, bases=BASES):
    groups = defaultdict(list)
    for label, v in zip(labels, values, strict=True):
        groups[label].append(v)
    assert set(groups) == set(bases)
    return np.array([np.mean(groups[t]) for t in bases])


def time_pair(method, ref):
    return dict(delta_sec=interval(method-ref, total=True), speedup=interval(ref, method))


def oof(rows, folds):
    p = np.array([r['p'] for r in rows])
    b = np.array([r['b_accept'] for r in rows])
    fold = np.array([folds[r['base_task_id']] for r in rows])
    assert set(fold) == set(range(5))
    predicted, report = np.empty_like(b), []
    for i in range(5):
        train, valid = fold != i, fold == i
        candidates = np.unique(np.r_[0., .9, 1., p[train]])
        # Frozen >= convention. Positives below t and negatives at or above t are errors.
        pos = np.sort(p[train & b])
        neg = np.sort(p[train & ~b])
        errors = np.searchsorted(pos, candidates) + len(neg) - np.searchsorted(neg, candidates)
        j = np.lexsort((-candidates, abs(candidates-.9), errors))[0]
        t = float(candidates[j])
        predicted[valid] = p[valid] >= t
        report.append(dict(fold=i, threshold=t, train_events=int(train.sum()), train_errors=int(errors[j]),
                           held_out_events=int(valid.sum()), held_out_errors=int((predicted[valid] != b[valid]).sum())))
    return predicted, report


def error_stats(values):
    return dict(mean=float(values.mean()), p95=float(np.quantile(values, .95)),
                p99=float(np.quantile(values, .99)), maximum=float(values.max()))


def event_analysis(rows, folder):
    folds = json.loads((POOL / 'folds.json').read_text())
    assert len(rows) == 6769 and set(folds) == set(BASES)
    p = np.array([r['p'] for r in rows])
    q = np.array([r['q'] for r in rows])
    b = q >= .9
    assert b.tolist() == [r['b_accept'] for r in rows]
    tids = np.array([r['case'] for r in rows])
    task = np.array([int(r['base_task_id']) for r in rows])
    weights = np.bincount(task, minlength=164)
    pred, heldout = oof(rows, folds)
    groups = {'all': np.ones(len(rows), dtype=bool), 'near': abs(q-.9) <= .05,
              'up': q > p, 'down': q < p, 'equal': q == p}
    for field in ('prior_count', 'slot'):
        v = np.array([r[field] for r in rows])
        groups.update({f'{field}_{value}': v == value for value in np.unique(v)})
    summaries, first, contrasts = {}, [], []
    for j, row in enumerate(rows):
        f = folds[row['base_task_id']]
        contrasts.append(dict(state_id=row['state_id'], p_accept=bool(p[j] >= .9), fold=f,
                              held_out_threshold=heldout[f]['threshold'], oof_accept=bool(pred[j])))
    for name in [*LOCALS, 'p90', 'p_oof']:
        if name in LOCALS:
            local = [r[name] for r in rows]
            score = np.array([v['score'] for v in local])
            action = score >= .9
            assert action.tolist() == [v['accept'] for v in local]
            cover, r, t, oracle, d = [np.array([v[k] for v in local])
                                       for k in ('coverage', 'R', 'T', 'oracle', 'D')]
            n = np.array([row['N'] for row in rows])
            assert np.max(abs(score - n/(d+r))) < 2e-6
            np.testing.assert_allclose(oracle, n/(d+t), rtol=1e-12)
            np.testing.assert_allclose(cover+r, [row['p_sum'] for row in rows], atol=1e-12)
        else:
            score, action = p, pred if name == 'p_oof' else p >= .9
        mismatch = action != b
        err = abs(score-q)
        summary = {}
        for label, take in groups.items():
            if not take.any():
                continue
            vals = dict(n=int(take.sum()), abs_error=error_stats(err[take]),
                        agreement=float((~mismatch[take]).mean()), disagreements=int(mismatch[take].sum()),
                        extra_accept=int((take & action & ~b).sum()), extra_defer=int((take & ~action & b).sum()),
                        cases_disagree=len(set(tids[take & mismatch])))
            if name in LOCALS:
                vals.update(mean_coverage=float(cover[take].mean()), p05_coverage=float(np.quantile(cover[take], .05)),
                            mean_R=float(r[take].mean()), mean_T=float(t[take].mean()),
                            T_minus_R=float((t-r)[take].mean()), abs_tail_gap=error_stats(abs(t-r)[take]),
                            tail_only_mae=float(abs(n/(d+r)-oracle)[take].mean()),
                            oracle_abs_error=error_stats(abs(oracle-q)[take]),
                            oracle_disagreements=int((take & ((oracle >= .9) != b)).sum()),
                            extra_accept_T_gt_R=int((take & mismatch & action & (t > r)).sum()),
                            extra_defer_T_lt_R=int((take & mismatch & ~action & (t < r)).sum()))
            if label == 'all':
                vals.update(mae_ci=interval(np.bincount(task, weights=err), weights),
                            agreement_ci=interval(np.bincount(task, weights=~mismatch), weights))
            summary[label] = vals
        summaries[name] = summary
        seen = set()
        for j in np.flatnonzero(mismatch):
            row = rows[j]
            if row['case'] in seen:
                continue
            seen.add(row['case'])
            first.append(dict(method=name, **{k: row[k] for k in
                         ('state_id', 'case', 'round', 'slot', 'target', 'candidate', 'predecessor', 'p', 'q')},
                         score=float(score[j]), accept=bool(action[j]), b_accept=row['b_accept']))
        assert len(seen) == summary['all']['cases_disagree']
    assert (summaries['p90']['all']['extra_accept'], summaries['p90']['all']['extra_defer']) == (83, 1320)
    write_gzip(folder / 'first_disagreements.jsonl.gz', first)
    write_gzip(folder / 'oof.jsonl.gz', contrasts)
    atomic_json(folder / 'accuracy.json', dict(groups=summaries, oof=heldout))
    return summaries


def quality_analysis(controls, selected, folder):
    cases = PROTOCOL['cases']
    labels = list(map(base, cases))
    summary, pairs, rows = {}, {}, []
    rates, forwards = {}, {}
    for cid, entries in controls.items():
        assert sorted(entries) == cases
        group = [entries[t] for t in cases]
        passed = [v['passed'] for v in group]
        rates[cid] = task_means(passed, labels)
        cost = np.array([v['forward_count'] for v in group])
        forwards[cid] = np.bincount(np.asarray(labels, dtype=int), weights=cost)
        for v in group:
            hist = {int(k): n for k, n in v['normal_submissions_histogram'].items()}
            assert v['O'] == v['normal_token_count'] == sum(k*n for k, n in hist.items())
            assert v['Z'] == hist.get(0, 0) and v['S'] == sum(max(0, k-1)*n for k,n in hist.items())
            assert v['forward_count'] == v['O'] - v['S'] + v['Z'] == sum(hist.values())
        totals = {k: sum(r.get(k, 0) for r in group) for k in
                  ('forward_count', 'head_calls', 'local_calls', 'O', 'S', 'Z', 'expand_count', 'delete_count')}
        comparison = []
        for t in cases:
            v, b = entries[t], controls[B][t]
            comparison.append(dict(task_id=t, config=cid, same_tokens=v['completion_token_ids'] == b['completion_token_ids'],
                                   rescue=v['passed'] and not b['passed'], harm=b['passed'] and not v['passed'],
                                   forward_delta=v['forward_count'] - b['forward_count']))
        rows.extend(comparison)
        summary[cid] = dict(**totals, passed=sum(passed), infill_rate=float(np.mean(passed)),
                            base_rate=interval(rates[cid]), **{k: sum(x[k] for x in comparison)
                            for k in ('same_tokens', 'rescue', 'harm')}, slow_tail=error_stats(cost),
                            slowest=[(t, entries[t]['forward_count']) for t in
                                     sorted(cases, key=lambda t: -entries[t]['forward_count'])[:10]],
                            changed_scores=sum(r.get('score_source') == 'official 3s changed output' for r in group))
    assert summary[B]['passed'] == 955 and summary[B]['forward_count'] == 6036
    assert summary[A]['forward_count'] == 6761 and summary['C_9']['same_tokens'] == 1033
    if selected:
        assert summary[selected]['head_calls'] == 0
        summary[selected]['retained'] = (6761-summary[selected]['forward_count'])/725
        for other in CONTROLS:
            diff = interval(100*(rates[selected] - rates[other]))
            verdict = 'within_margin' if diff['lo'] >= -1 else ('below_margin' if diff['hi'] < -1 else 'insufficient')
            pairs[other] = dict(quality_pp=diff, margin=verdict,
                                forwards=interval(forwards[selected]-forwards[other], total=True))
    write_gzip(folder / 'quality_pairs.jsonl.gz', rows)
    atomic_json(folder / 'quality_summary.json', dict(methods=summary, selected_minus_reference=pairs))
    return summary


def propagation(controls, selected, folder):
    traces = [{r['task_id']: r['trace'] for r in read_jsonl(folder / file)}
              for file in ('b_actions.jsonl.gz', 'local_actions.jsonl.gz')]
    outcomes = []
    for tid in PROTOCOL['cases']:
        b, v = [controls[c][tid] for c in (B, selected)]
        left, right = [group[tid] for group in traces]
        first = None
        for a, z in zip(left, right):
            assert a['selected'] == z['selected'], tid
            for x, y in zip(a['events'], z['events']):
                assert all(x[k] == y[k] for k in ('key', 'slot', 'raw', 'final', 'mode', 'visible_slots')), tid
                if x.get('rejected', False) != y.get('rejected', False):
                    assert x['mode'] == 'fixed_score'
                    first = dict(round=a['round'], slot=x['slot'], target=x['position'], candidate=x['raw'],
                                 q=x['candidate_probability'], score=y['candidate_probability'],
                                 b_accept=not x.get('rejected', False), local_accept=not y.get('rejected', False))
                    break
            if first:
                break
            assert len(a['events']) == len(z['events']) and a['submitted'] == z['submitted']
        if first is None:
            assert len(left) == len(right) and b['completion_token_ids'] == v['completion_token_ids']
            continue
        def suffix(turns):
            return [dict(round=t['round'], selected=t['selected'], submitted=t['submitted'],
                         rejected=[e['slot'] for e in t['events'] if e.get('rejected')],
                         skipped=sorted(set(range(len(t['selected']))) - {e['slot'] for e in t['events']}),
                         expand=t['expand'], delete=t['delete'], barrier=t['barrier'])
                    for t in turns[first['round']:]]
        delta = v['forward_count'] - b['forward_count']
        outcomes.append(dict(task_id=tid, first=first, forward_delta=delta, slow=delta >= 3,
                             harm=b['passed'] and not v['passed'], rescue=v['passed'] and not b['passed'],
                             b_output=b['output'], local_output=v['output'], b_suffix=suffix(left), local_suffix=suffix(right)))
    write_gzip(folder / 'propagation.jsonl.gz', outcomes)
    return outcomes


def scoring_summary(folder):
    report = {}
    for variant in ('plain', 'fused'):
        rows = list(read_jsonl(folder / f'scoring_{variant}.jsonl.gz'))
        names = [B, *LOCALS]
        assert len(rows) == 1281*5
        orders = defaultdict(list)
        costs = {k: np.zeros((5, 164)) for k in names}
        for r in rows:
            assert r['task_id'] in PANEL and set(r['order']) == set(r['ns']) == set(names)
            for j, name in enumerate(r['order']):
                orders[r['state_id'], name].append(j)
                costs[name][r['rep'], int(base(r['task_id']))] += r['ns'][name]*1e-9
        assert len(orders) == 1281*5 and all(sorted(v) == list(range(5)) for v in orders.values())
        report[variant] = {
            name: dict(panel_seconds=float(a.sum()/5), per_call_us=float(a.sum()*1e6/len(rows)),
                       by_round=a.sum(1).tolist(), total_ns=sum(r['ns'][name] for r in rows),
                       vs_B=time_pair(a.mean(0), costs[B].mean(0))) for name, a in costs.items()}
        diagnostic = list(read_jsonl(folder / f'components_{variant}.jsonl.gz'))
        for cid in names:
            matching = [r for r in diagnostic if r['method'] == cid]
            assert len(matching) == 64
            report[variant][cid]['instrumented_component_median_us'] = {
                k: float(np.median([r['cuda_ms'][k] for r in matching]) * 1000)
                for k in matching[0]['cuda_ms']}
    atomic_json(folder / 'scoring_summary.json', report)
    return report


def timing_summary(folder, controls, selected):
    window = json.loads((folder / 'timing_window.json').read_text())
    names, reps = window['methods'], window['repetitions']
    assert window['cases'] == PANEL
    records = list(read_jsonl(folder / 'generation_timing.jsonl.gz'))
    assert len(records) == len(PANEL)*len(names)*reps == window['rows']
    slots = defaultdict(list)
    costs = {k: np.zeros((reps, 164)) for k in names}
    for r in records:
        t, c = r['task_id'], r['config']
        assert t in PANEL
        expected = controls[B if c == REPLAY else c][t]
        assert all(r[k] == expected[k] for k in ('forward_count', 'completion_token_ids', 'local_calls'))
        if c == REPLAY:
            assert r['head_calls'] == 0 and r['replayed_scores'] == expected['head_calls']
        else:
            assert r['head_calls'] == expected['head_calls']
        slots[t, c].append(r['position'])
        costs[c][r['rep'], int(base(t))] = r['generation_sec']
    assert all(np.all(a > 0) for a in costs.values())
    assert all(sorted(v) == sorted(list(range(len(names))) * (reps//len(names))) for v in slots.values())
    assert all(a['ended_unix_ns'] <= b['started_unix_ns'] for a, b in zip(records, records[1:]))
    profiles = list(read_jsonl(folder / 'profile.jsonl.gz'))
    assert len(profiles) == len(PANEL)*len(names)
    summary = {}
    for cid, a in costs.items():
        vals = a.mean(0)
        pr = [r for r in profiles if r['config'] == cid]
        model = sum(sum(r['main_cuda_ms']) for r in pr) / 1000
        score = sum(sum(r['score_wall_ns']) for r in pr) / 1e9
        totals = {k: sum(r[k] for r in pr) for k in ('head_calls', 'local_calls', 'replayed_scores', 'forward_count')}
        summary[cid] = dict(panel_seconds=interval(vals, total=True), by_round=a.sum(1).tolist(),
                            profile_model_cuda_sec=model, profile_score_wall_sec=score, **totals,
                            tail_seconds=error_stats(vals), vs={k: time_pair(vals, costs[k].mean(0))
                            for k in (B, A, K2) if k in names and k != cid})
    loads = list(read_jsonl(folder / 'generation_gpu.jsonl.gz'))
    gpu = [list(map(int, r['devices'][0].split(',')[-3:])) for r in loads]
    sizes = [len(x['compute_processes']) for x in loads]
    info = dict(samples=len(gpu), utilization=error_stats(np.array(gpu)[:, 2]),
                memory_used_mib=error_stats(np.array(gpu)[:, 1]), compute_process_range=[min(sizes), max(sizes)],
                samples_with_other_gpu_processes=sum(v > 1 for v in sizes))
    if selected:
        extra = costs[selected].mean(0) - costs[B].mean(0)
        info['slowest_relative_to_B'] = [
            dict(task_id=PANEL[j], additional_sec=float(extra[j]),
                 forward_delta=controls[selected][PANEL[j]]['forward_count']-controls[B][PANEL[j]]['forward_count'])
            for j in np.argsort(-extra)[:10]]
    atomic_json(folder / 'timing_summary.json', dict(methods=summary, load=info))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', action='store_true', help='separate historical tensor check only')
    args = parser.parse_args()
    folder = LOCAL / 'archive_check' if args.archive else OUT
    if args.archive and not (folder / 'events.jsonl.gz').exists():
        folder = OUT / 'archive'
    events = sorted(read_jsonl(folder / 'events.jsonl.gz'), key=lambda r: (r['case'],r['round'],r['slot']))
    accuracy = event_analysis(events, folder)
    print('Disagreements', {k:v['all']['disagreements'] for k,v in accuracy.items()})
    costs = None
    if (folder / 'scoring_fused.jsonl.gz').exists():
        costs = scoring_summary(folder)
        print('Panel scoring ms', {k:round(v['panel_seconds']*1000,3) for k,v in costs['fused'].items()})
    if args.archive:
        from .common import compact, history
        controls, _ = history()
        write_gzip(folder / 'quality.jsonl.gz', (compact(r) for group in controls.values()
                                                 for r in group.values()))
        quality_analysis(controls, None, folder)
        return
    if not (OUT / 'selection.json').exists():
        return
    lock = json.loads((OUT / 'selection.json').read_text())
    from .timing import choose
    selection = choose(events, {k:v['total_ns'] for k,v in costs['fused'].items()})
    assert all(lock[k] == v for k,v in selection.items())
    selected = lock['selected']
    if not (OUT / 'quality.jsonl.gz').exists():
        return
    controls = defaultdict(dict)
    for r in read_jsonl(OUT / 'quality.jsonl.gz'):
        assert r['task_id'] not in controls[r['config']]
        controls[r['config']][r['task_id']] = r
    assert set(controls) == set(CONTROLS) | ({selected} if selected else set())
    quality = quality_analysis(controls, selected, OUT)
    print('Passes and forwards', {k:(v['passed'], v['forward_count']) for k,v in quality.items()})
    if selected:
        outcomes = propagation(controls, selected, OUT)
        assert len(outcomes) == accuracy[selected]['all']['cases_disagree']
        print('Divergent cases', len(outcomes))
    if (OUT / 'generation_timing.jsonl.gz').exists():
        times = timing_summary(OUT, controls, selected)
        print('Panel seconds', {k:v['panel_seconds']['estimate'] for k,v in times.items()})


if __name__ == '__main__':
    main()
