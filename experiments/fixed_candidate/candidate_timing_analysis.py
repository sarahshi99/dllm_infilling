"""CPU-only reproduction from the frozen manifests, scored arms and score cache."""
from collections import Counter, defaultdict
import json
import random

import numpy as np

from experiments.fixed_candidate.candidate_timing_quality import (
    CONTINUATIONS, OUT, SEED, build_manifests, read_gzip, sha, write_gzip,
)
from experiments.context_foundation.common import atomic_json

FEATURES = [
    ('scores', ('p', 'q', 'b_accept')),
    ('scores_context', ('p', 'q', 'b_accept', 'prior_count', 'predecessor_distance', 'slot', 'remaining_masks')),
]
OUTCOMES = ('both_pass', 'both_fail', 'commit_only', 'defer_only')
POLICIES = ('B', 'p_threshold', 'always_commit', 'always_defer', *(name for name, _ in FEATURES))


def calibration(events, target, folds):
    """Fixed ridge alpha=1 with a free intercept and train-only feature scaling."""
    predictions = {v['state_id']: {} for v in events}
    y = np.array([target[v['state_id']] for v in events], dtype=np.float64)
    fold_ids = np.array([folds[v['base_task_id']] for v in events])
    for name, fields in FEATURES:
        x = np.array([[v[field] for field in fields] for v in events], dtype=np.float64)
        for fold in range(5):
            train = fold_ids != fold
            x_train, y_train = x[train], y[train]
            scale = x_train.std(axis=0)
            scale[scale == 0.] = 1.
            transformed = (x-x_train.mean(axis=0))/scale
            design = transformed[train]
            coef = np.linalg.solve(design.T @ design + np.eye(x.shape[1]), design.T @ (y_train-y_train.mean()))
            for index in np.flatnonzero(~train):
                predictions[events[index]['state_id']][name] = float(y_train.mean()+transformed[index] @ coef)
    return predictions


def groups_and_draws(events):
    # Each output panel (including targeted strata) contains at most one event per base.
    assert len({v['base_task_id'] for v in events}) == len(events)
    return np.random.default_rng(SEED).integers(len(events), size=(10000, len(events)))


def average_ci(values, draws, factor=1.):
    values = np.asarray(values, dtype=np.float64)*factor
    means = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(means, [.025, .975]).tolist())


def arm_difference(chosen, original):
    return (int(chosen['passed'])-int(original['passed']),
            chosen['remaining_forwards']-original['remaining_forwards'])


def failure_family(score):
    if score.get('compile_error'):
        return 'syntax_or_indentation'
    if score['failure_reason'] == 'timed out':
        return 'timeout'
    text = score['failure_reason'].removeprefix('failed: ').strip().lower()
    if not text or text.startswith(('test ', 'this prints if', 'assert')):
        return 'assertion_or_test_message'
    if any(s in text for s in ('not defined', 'has no attribute', 'referenced before assignment',
                               'cannot access local variable', 'not associated with a value')):
        return 'name_or_attribute'
    if any(s in text for s in ('index out of range', 'division by zero', 'operand type', 'not subscriptable',
                               'not callable', 'no attribute', 'object is not', 'takes ', 'invalid literal',
                               'not supported between', 'not enough values', 'cannot unpack')):
        return 'other_identifiable_runtime'
    return 'unclassified_test_or_runtime'


def summarize(events, pairings, pred, scores):
    draws = groups_and_draws(events)
    pair_outcomes = Counter()
    state_directions = Counter()
    b_decisions = {'accept': Counter(), 'defer': Counter()}
    improvements_by_b = {'accept': [], 'defer': []}
    per_state = []
    state_is_wrong = []
    failures = Counter()
    failed_arm_families = Counter()
    both_fail_states = []
    policies = defaultdict(list)
    fold_results = defaultdict(lambda: defaultdict(list))
    rescue_deltas = []
    harm_deltas = []
    oracle = []
    for state in events:
        sid = state['state_id']
        evaluations = pred[sid]
        outcome_counts = Counter()
        effect_counts = Counter()
        state_cost = []
        original_action = 'accept' if state['b_accept'] else 'defer'
        stability = b_decisions[original_action]
        local = dict(state, fold=evaluations['fold'], target=evaluations['target'])
        state_pair_progress = []
        state_failures = Counter()
        for seed in CONTINUATIONS:
            accept, defer = pairings[sid, seed, True], pairings[sid, seed, False]
            original, flip = (accept, defer) if state['b_accept'] else (defer, accept)
            diff, cost = arm_difference(flip, original)
            state_cost.append(cost)
            outcome = { (True, True): 'both_pass', (False, False): 'both_fail',
                        (True, False): 'commit_only', (False, True): 'defer_only'
                      }[accept['passed'], defer['passed']]
            outcome_counts[outcome] += 1
            effect_counts[diff] += 1
            stability[{1: 'wrong', 0: 'equal', -1: 'right'}[diff]] += 1
            if diff == 1:
                rescue_deltas.append(cost)
                improvements_by_b[original_action].append(cost)
            elif diff == -1:
                harm_deltas.append(cost)
            if outcome == 'both_fail':
                cats = [failure_family(scores[row['task_id'], row['output']]) for row in (accept, defer)]
                same = accept['output'] == defer['output']
                failures['same_output' if same else 'different_output'] += 1
                failures[' + '.join(cats)] += 1
                failed_arm_families.update(cats)
                state_failures['same_output' if same else 'different_output'] += 1
            for policy, action in evaluations['decisions'].items():
                chosen = accept if action else defer
                dy, dc = arm_difference(chosen, original)
                values = (dy, dc, int(action), int(chosen['passed']), chosen['remaining_forwards'])
                policies[policy].append(values)
                fold_results[evaluations['fold']][policy].append(values)
            state_pair_progress.append(dict(seed=seed, outcome=outcome, flip_gain=diff, flip_forwards=cost,
                accept_output=accept['output'], defer_output=defer['output']))
        pair_outcomes.update(outcome_counts)
        plus, minus = outcome_counts['commit_only'], outcome_counts['defer_only']
        direction = 'both_directions' if plus and minus else 'stable' if plus+minus == 4 else 'occasional' if plus+minus else 'none'
        state_directions[direction] += 1
        repeated = effect_counts[1] >= 2 and not effect_counts[-1]
        stable_wrong = effect_counts[1] == 4
        stability['states'] += 1
        stability['any_wrong_states'] += int(effect_counts[1] > 0)
        stability['repeatable_wrong_states'] += int(repeated)
        stability['four_wrong_states'] += int(stable_wrong)
        if outcome_counts['both_fail'] == 4:
            both_fail_states.append(dict(state_id=sid, base_task_id=state['base_task_id'],
                                         same_output_pairs=state_failures['same_output']))
        oracle.append((effect_counts[1], sum(v['flip_forwards'] for v in state_pair_progress if v['flip_gain'] == 1)))
        state_is_wrong.append(effect_counts[1]/4)
        local.update(paired_outcomes=dict(outcome_counts), direction=direction, wrong_pairs=effect_counts[1],
                     right_pairs=effect_counts[-1], repeatable_wrong=repeated, all_wrong=stable_wrong,
                     flip_delta_forwards_mean=float(np.mean(state_cost)), pairs=state_pair_progress)
        per_state.append(local)

    def cost_summary(values):
        return dict(n=len(values), total=sum(values), mean=float(np.mean(values)) if values else None,
                    median=float(np.median(values)) if values else None)

    def summarize_policy(values, ci=False):
        result = np.asarray(values, dtype=np.int64)
        gain, cost, accept, passed, forwards = result.T
        wins, losses = int(sum(gain == 1)), int(sum(gain == -1))
        net = wins-losses
        obj = dict(pairs=len(result), wins=wins, losses=losses, net=net, net_harmed=-net,
                   passed=int(sum(passed)), pass_delta_pp=float(gain.mean()*100),
                   commit_count=int(sum(accept)), total_remaining_forwards=int(sum(forwards)),
                   total_forward_delta=int(sum(cost)), mean_forward_delta=float(cost.mean()),
                   forwards_per_net_rescue=float(sum(cost)/net) if net > 0 else None,
                   rescued_forward_mean=float(cost[gain == 1].mean()) if wins else None)
        if ci:
            obj.update(pass_delta_pp_ci=average_ci(gain.reshape(-1, 4).mean(axis=1), draws, 100)['ci95'],
                       mean_forward_delta_ci=average_ci(cost.reshape(-1, 4).mean(axis=1), draws)['ci95'])
        return obj

    rescue_counts, rescue_costs = np.asarray(oracle).T
    sampled_rescues = rescue_counts[draws].sum(axis=1)
    present = sampled_rescues > 0
    rescue_cost = cost_summary(rescue_deltas)
    rescue_cost['mean_ci95'] = (
        np.quantile(rescue_costs[draws].sum(axis=1)[present]/sampled_rescues[present], [.025, .975]).tolist()
        if present.any() else None)
    summary = dict(states=len(events), pairs=len(events)*4, pair_outcomes={k: pair_outcomes[k] for k in OUTCOMES},
        flip_states=len(events)-state_directions['none'], state_directions=dict(state_directions),
        pair_outcome_pct_ci={k: average_ci([v['paired_outcomes'].get(k, 0)/4 for v in per_state], draws, 100)
                             for k in OUTCOMES},
        flip_state_pct_ci=average_ci([v['direction'] != 'none' for v in per_state], draws, 100),
        commit_minus_defer_pp_ci=average_ci(
            [(v['paired_outcomes'].get('commit_only', 0)-v['paired_outcomes'].get('defer_only', 0))/4
             for v in per_state], draws, 100),
        b_decisions={k: dict(v) for k, v in b_decisions.items()},
        b_wrong_pair_pct_ci=average_ci(state_is_wrong, draws, 100),
        b_right_pair_pct_ci=average_ci([v['right_pairs']/4 for v in per_state], draws, 100),
        rescued_forward_delta=rescue_cost, harmed_forward_delta=cost_summary(harm_deltas),
        rescued_by_original_action={k: cost_summary(v) for k, v in improvements_by_b.items()},
        observed_oracle=dict(rescues=sum(n for n, _ in oracle), total_forward_delta=sum(c for _, c in oracle),
            delta_pp_ci=average_ci([n/4 for n, _ in oracle], draws, 100)),
        both_fail=dict(count=pair_outcomes['both_fail'], both_fail_all_seeds=both_fail_states,
                       paired_families=dict(failures), arm_families=dict(failed_arm_families)),
        policies={name: summarize_policy(policies[name], ci=True) for name in POLICIES},
        folds={fold: {name: summarize_policy(values) for name, values in items.items()}
               for fold, items in sorted(fold_results.items())})
    return summary, per_state


def main():
    manifest = json.loads((OUT/'manifest_summary.json').read_text())
    for name, digest in manifest['sha256'].items():
        assert sha(OUT/name) == digest
    pool = read_gzip(OUT/'candidate_pool.jsonl.gz')
    panel = {name: read_gzip(OUT/f'{name}_manifest.jsonl.gz') for name in ('main', 'targeted')}
    bases = sorted({v['base_task_id'] for v in pool} | set(manifest['no_opportunity']))
    rebuilt_main, rebuilt_targeted, _ = build_manifests(pool, bases)
    assert panel['main'] == rebuilt_main and panel['targeted'] == rebuilt_targeted
    assert len(bases) == 164
    random.Random(SEED).shuffle(bases)
    folds = {base: index % 5 for index, base in enumerate(bases)}
    events = panel['main'] + panel['targeted']
    branches = read_gzip(OUT/'branches.jsonl.gz')
    scored = read_gzip(OUT/'scores.jsonl.gz')
    restored = read_gzip(OUT/'seed42_restoration.jsonl.gz')
    scores = {(row['case'], row['output']): row for row in scored}
    pairings = {(row['state_id'], row['seed'], row['accept']): row for row in branches}
    assert len(branches) == len(pairings) == 8*len(events)
    assert len(restored) == len(events) and all(r['matched'] for r in restored)
    assert {r['state_id'] for r in restored} == {r['state_id'] for r in events}
    assert len(scored) == len(scores) and set(scores) == {(r['task_id'], r['output']) for r in branches}
    assert all(
        (r['passed'], r['failure_reason']) == (scores[r['task_id'], r['output']]['passed'],
                                             scores[r['task_id'], r['output']]['failure_reason'])
        for r in branches)
    target = {}
    for row in events:
        sid, keep = row['state_id'], row['b_accept']
        target[sid] = sum(int(pairings[sid, seed, not keep]['passed'])-int(pairings[sid, seed, keep]['passed'])
                          for seed in CONTINUATIONS)/len(CONTINUATIONS)
    estimates = calibration(events, target, folds)
    pred = {}
    for row in events:
        sid, keep = row['state_id'], row['b_accept']
        estimate = estimates[sid]
        decisions = dict(B=keep, p_threshold=row['p'] >= .9, always_commit=True, always_defer=False,
                         **{name: (not keep if estimate[name] > 0. else keep) for name, _ in FEATURES})
        pred[sid] = dict(state_id=sid, base_task_id=row['base_task_id'], panel=row['panel'],
                         layer=row.get('layer'), fold=folds[row['base_task_id']], target=target[sid],
                         predicted_flip_gain=estimate, decisions=decisions,
                         features={field: row[field] for field in FEATURES[-1][1]})
    strata = {name: [v for v in panel['targeted'] if v['layer'] == name]
              for name in ('disagreement', 'same_near_threshold')}
    summary, state_rows = {}, []
    for name, subset in (panel | strata).items():
        if subset:
            summary[name], local = summarize(subset, pairings, pred, scores)
            if name in panel:
                state_rows.extend(local)
    write_gzip(OUT/'states.jsonl.gz', state_rows)
    write_gzip(OUT/'out_of_fold_predictions.jsonl.gz', pred.values())
    atomic_json(OUT/'folds.json', folds)
    atomic_json(OUT/'analysis.json', dict(panel_summary=summary, actual={
        'base_tasks_in_population': manifest['base_tasks'], 'cases_in_population': 1033,
        'states': len(events), 'branches': len(branches),
        'different_base_tasks_with_flip_across_panels': len({v['base_task_id'] for v in state_rows if v['direction'] != 'none'}),
        'states_with_flip_across_panels': sum(v['direction'] != 'none' for v in state_rows),
        'score_cache_reuses': sum(v['score_reused'] for v in branches),
        'distinct_scores': len(scores), 'verified_seed42': len(restored),
    }, sha256={name: sha(OUT/name) for name in [
        'branches.jsonl.gz', 'scores.jsonl.gz', 'seed42_restoration.jsonl.gz', 'states.jsonl.gz',
        'out_of_fold_predictions.jsonl.gz', 'folds.json',
    ]}))


if __name__ == '__main__':
    main()
