"""Resume both arms through the same B_9 decoder; check natural seed-42 suffixes."""
import json

from experiments.fixed_candidate import run
from experiments.fixed_candidate.candidate_timing_quality import (
    CONFIG, CONTINUATIONS, OUT, read_gzip, sha, snapshot_path, write_gzip,
)


def checked_snapshot(event):
    import torch

    snap = torch.load(snapshot_path(event), map_location='cpu', weights_only=True)
    for key, expected in event.items():
        if key not in ('panel', 'layer'):
            assert json.dumps(snap[key]) == json.dumps(expected), (event['state_id'], key)
    return snap


def branch(engine, problem, event, snapshot, seed, accept, db):
    trace = engine.decode(problem['prefix_ids'], problem['suffix_ids'], problem['task_id'],
                          CONFIG['method'], 'global', CONFIG['k'], CONFIG['threshold'],
                          resume=snapshot, forced_accept=accept, continuation_seed=seed)
    first, *later = trace['action_trace']
    decision = next(row for row in first['events'] if row['slot'] == event['slot'])
    assert decision['key'] == event['key'] and decision['raw'] == decision['final'] == event['candidate']
    assert decision['candidate_probability'] == event['q'] and decision['committed'] == accept
    assert decision['mode'] == 'fixed_score' and bool(decision.get('rejected')) != accept
    if not accept:
        assert all(row['chain'] != event['chain'] for row in first['events'] if row['slot'] > event['slot'])
    future = [row for row in first['events'] if row['slot'] > event['slot']]
    future.extend(row for round_row in later for row in round_row['events'])
    assert all(row['key'][1] == seed for row in future)
    assert trace['head_calls'] == sum(row['mode'] == 'fixed_score' for row in future)
    assert trace['forward_count'] == len(later) and trace['outer_rounds'] == len(later)+1
    remaining_normal = trace['normal_token_count'] - sum(t not in engine.special for _, t in snapshot['committed'])
    value = db.score(problem, trace)
    outcome = 'pass' if value['passed'] else 'timeout' if value['failure_reason'] == 'timed out' else 'fail'
    trace.update(value, outcome=outcome, state_id=event['state_id'], panel=event['panel'],
                 layer=event.get('layer'), task_id=event['case'], base_task_id=event['base_task_id'],
                 config=CONFIG['id'], seed=seed, accept=accept, b_accept=event['b_accept'],
                 round=event['round'], slot=event['slot'], target=event['target'],
                 candidate=event['candidate'], remaining_normal_submissions=remaining_normal,
                 remaining_forwards=trace['forward_count'], remaining_rounds=trace['outer_rounds'],
                 remaining_head_calls=trace['head_calls'])
    return trace


def verify_factual(natural, event, factual, snapshot, special):
    rounds = natural['action_trace'][event['round']:]
    assert factual['accept'] == event['b_accept'] and factual['seed'] == 42
    for field in ('completion_token_ids', 'output', 'passed', 'stop_reason', 'final_remaining_masks'):
        assert factual[field] == natural[field], (event['state_id'], field)
    assert json.dumps(factual['action_trace'], sort_keys=True) == json.dumps(rounds, sort_keys=True), event['state_id']
    before = natural['action_trace'][:event['round']]
    assert factual['remaining_rounds'] == natural['outer_rounds'] - len(before)
    assert factual['remaining_forwards'] == natural['forward_count'] - len(before) - 1
    assert factual['expand_count'] == natural['expand_count'] - sum(len(r['expand']) for r in before)
    assert factual['delete_count'] == natural['delete_count'] - sum(len(r['delete']) for r in before)
    prefix_tokens = [t for r in before for _, t in r['submitted']]
    prefix_tokens.extend(t for _, t in snapshot['committed'])
    assert factual['remaining_normal_submissions'] == natural['normal_token_count'] - sum(t not in special for t in prefix_tokens)
    head_before = sum(d['mode'] == 'fixed_score' for r in before for d in r['events'])
    head_before += sum(d['mode'] == 'fixed_score' for d in rounds[0]['events'] if d['slot'] <= event['slot'])
    assert factual['remaining_head_calls'] == natural['head_calls'] - head_before
    return dict(state_id=event['state_id'], b_accept=event['b_accept'], matched=True,
                remaining_rounds=factual['remaining_rounds'], remaining_forwards=factual['remaining_forwards'],
                remaining_normal_submissions=factual['remaining_normal_submissions'],
                remaining_head_calls=factual['remaining_head_calls'],
                expand_count=factual['expand_count'], delete_count=factual['delete_count'], passed=factual['passed'])


def restore_checks(engine, cases, panel, natural, db):
    examples = [
        ('natural_accept', next(v for v in panel if v['b_accept'])),
        ('natural_reject', next(v for v in panel if not v['b_accept'] and not v['later_same_chain'])),
        ('natural_reject_skips_same_chain', next(v for v in panel if not v['b_accept'] and v['later_same_chain'])),
    ]
    checks = []
    for label, event in examples:
        snapshot = checked_snapshot(event)
        factual = branch(engine, cases[event['case']], event, snapshot, 42, event['b_accept'], db)
        checks.append(dict(verify_factual(natural[event['case']], event, factual, snapshot, engine.special),
                           pilot=label, skipped_same_chain=event['later_same_chain'] if not event['b_accept'] else 0))
    run.atomic_json(OUT/'restore_pilot.json', checks)
    run.status('restoration_pilot_passed', checks=checks)


def run_forks(engine, cases, panel, natural, db):
    for name, digest in json.loads((OUT/'manifest_summary.json').read_text())['sha256'].items():
        assert sha(OUT/name) == digest, name
    natural = {row['task_id']: row for row in natural}
    restore_checks(engine, cases, panel, natural, db)
    checks = []
    for index, event in enumerate(panel, 1):
        case = event['case']
        snapshot = checked_snapshot(event)
        for seed_idx, seed in enumerate(CONTINUATIONS):
            for accept in (event['b_accept'], not event['b_accept']):
                rep = (event['round']*4 + event['slot'])*8 + 2*seed_idx + int(accept)
                idx = ('branch', CONFIG['id'], case, rep)
                if db.has(*idx):
                    value = json.loads(db.db.execute('SELECT payload FROM results WHERE kind=? AND config=? AND case_id=? AND rep=?',
                                                     idx).fetchone()[0])
                else:
                    value = branch(engine, cases[case], event, snapshot, seed, accept, db)
                    if seed != 42 or accept != event['b_accept']:
                        db.put('branch', value, rep)
                if seed == 42 and accept == event['b_accept']:
                    checks.append(verify_factual(natural[case], event, value, snapshot, engine.special))
                    if not db.has(*idx):
                        db.put('branch', value, rep)
        if index % 10 == 0 or index == len(panel):
            run.status('formal_continuations', states=index, expected=len(panel),
                       completed=db.db.execute("SELECT COUNT(*) FROM results WHERE kind='branch'").fetchone()[0])
    branches = db.rows('branch')
    assert len(branches) == 8*len(panel) and len(checks) == len(panel)
    expected = {(event['state_id'], seed, accept) for event in panel for seed in CONTINUATIONS
                for accept in (True, False)}
    assert {(row['state_id'], row['seed'], row['accept']) for row in branches} == expected
    scores = []
    for case, output, payload in db.db.execute('SELECT * FROM scores ORDER BY case_id,output'):
        score = dict(case=case, output=output, **json.loads(payload))
        if not score['passed']:
            problem = cases[case]
            try:
                compile(problem['prompt'] + output + problem['suffix'], '<completion>', 'exec')
            except SyntaxError as error:
                score['compile_error'] = dict(type=type(error).__name__, message=error.msg)
        scores.append(score)
    assert {(row['case'], row['output']) for row in scores} == {
        (row['task_id'], row['output']) for row in branches}
    for name, rows in [('branches', branches), ('scores', scores), ('seed42_restoration', checks)]:
        write_gzip(OUT/f'{name}.jsonl.gz', rows)
    assert sum(not row['score_reused'] for row in branches) <= len(scores)
    assert len(read_gzip(OUT/'branches.jsonl.gz')) == len(expected)
    run.status('generated_and_scored', states=len(panel), branches=len(branches), distinct_scores=len(scores),
               verified_seed42=len(checks))

    from experiments.fixed_candidate.candidate_timing_analysis import main as analyze

    analyze()
    run.status('complete', states=len(panel), branches=len(branches), distinct_scores=len(scores),
               verified_seed42=len(checks), fork_execution_commit=run.version())
