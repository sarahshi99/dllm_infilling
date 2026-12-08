"""Capture the natural B_9 run, freeze both panels, and run paired continuations."""
from collections import defaultdict
import gzip
import hashlib
import json
import random

from experiments.fixed_candidate import run

OUT = run.ROOT / 'analysis_outputs/dreamon_candidate_timing_quality_20261208_v1'
LOCAL = OUT / 'local'
ANCHORS = run.ROOT / 'analysis_outputs/dreamon_fixed_candidate_20261201_v1/quality.jsonl.gz'
SEED = 20261208
CONTINUATIONS = (42, 43, 44, 45)
CONFIG = next(c for c in run.configs() if c['id'] == 'B_9')
ANCHOR_FIELDS = [
    'completion_token_ids', 'output', 'forward_count', 'head_calls', 'outer_rounds',
    'normal_token_count', 'expand_count', 'delete_count', 'stop_reason', 'statistics',
    'actual_submitted_count', 'final_remaining_masks',
]


def read_gzip(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def write_gzip(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_path(event):
    base, infill = event['case'].split('/')[-2:]
    return LOCAL / 'snapshots' / base / f"{infill}_{event['round']}_{event['slot']}.pt"


def compare_natural(actual, anchor, case):
    for field in ANCHOR_FIELDS:
        assert actual[field] == anchor[field], (case, field, 'natural regeneration mismatch')


def capture(engine, cases, anchors, db):
    import torch

    for index, (case, problem) in enumerate(cases.items(), 1):
        if not db.has('natural', 'B_9', case):
            events = []

            def observe(event, snapshot=None):
                if snapshot is None:
                    event.update(base_task_id=problem['task_id'].split('/')[-2], config='B_9',
                                 state_id=f"B_9:{case}:{event['round']}:{event['slot']}:{event['target']}")
                    events.append(event)
                    return True
                path = snapshot_path(event)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix('.tmp')
                torch.save(snapshot, tmp)
                tmp.replace(path)

            result = run.generate(engine, problem, CONFIG, trace=True, decision_hook=observe)
            compare_natural(result, anchors[case], case)
            assert len(events) == result['head_calls'], (case, len(events), result['head_calls'])
            result.update(eligible=events, passed=anchors[case]['passed'])
            db.put('natural', result)
        if index % 50 == 0 or index == len(cases):
            run.status('capturing_natural', cases=index, expected=len(cases))


def build_manifests(pool, base_ids):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for event in sorted(pool, key=lambda r: (r['case'], r['round'], r['slot'])):
        groups[event['base_task_id']].append(event)
    main = [dict(rng.choice(groups[base]), panel='main') for base in sorted(groups)]
    selected = {event['state_id'] for event in main}
    accepted_bases = set()
    targeted = []
    supply = {}
    for layer in ('disagreement', 'same_near_threshold'):
        eligible = defaultdict(list)
        for base, events in sorted(groups.items()):
            if base in accepted_bases:
                continue
            for event in events:
                if event['state_id'] in selected:
                    continue
                disagree = (event['p'] >= .90) != event['b_accept']
                if (disagree if layer == 'disagreement' else not disagree and abs(event['q'] - .90) <= .05):
                    eligible[base].append(event)
        bases = rng.sample(sorted(eligible), min(32, len(eligible)))
        supply[layer] = dict(eligible_bases=len(eligible), eligible_states=sum(map(len, eligible.values())),
                             selected=len(bases))
        targeted.extend(dict(rng.choice(eligible[base]), panel='targeted', layer=layer) for base in bases)
        accepted_bases.update(bases)
    return main, targeted, dict(seed=SEED, candidates=len(pool), base_tasks=len(base_ids),
                               eligible_base_tasks=len(groups), main=len(main), targeted=len(targeted),
                               no_opportunity=sorted(set(base_ids)-set(groups)), targeted_supply=supply)


def freeze(natural, anchors):
    def anchor_totals(rows):
        return {k: sum(row[k] for row in rows) for k in ('passed', 'forward_count', 'head_calls')}

    pool = [event for row in natural for event in row['eligible']]
    main, targeted, info = build_manifests(pool, {row['base_task_id'] for row in natural})
    info.update(anchor_quality=anchor_totals(anchors.values()), recaptured_natural=anchor_totals(natural),
                anchor_sha256=sha(ANCHORS), protocol_sha256=sha(OUT/'protocol.zh.md'))
    info['sha256'] = {}
    for name, rows in [('candidate_pool', pool), ('main_manifest', main), ('targeted_manifest', targeted)]:
        file = OUT / f'{name}.jsonl.gz'
        expected = read_gzip(file) if file.exists() else None
        if expected is None:
            write_gzip(file, rows)
        # Canonicalize tuple-valued fields from the generator on comparison.
        assert read_gzip(file) == json.loads(json.dumps(rows)), name
        info['sha256'][file.name] = sha(file)
    path = OUT/'manifest_summary.json'
    if path.exists():
        assert json.loads(path.read_text()) == info
    else:
        run.atomic_json(path, info)
    run.status('manifests_frozen', **info)
    return main + targeted


def main():
    run.OUT, run.LOCAL = OUT, LOCAL
    db = run.Store()
    anchors = {r['task_id']: r for r in read_gzip(ANCHORS) if r['config'] == 'B_9'}
    assert len(anchors) == 1033 and len({v['base_task_id'] for v in anchors.values()}) == 164
    assert all((v['seed'], v['threshold'], v['k'], v['method']) == (42, .9, 4, 'fixed')
               for v in anchors.values())
    assert [sum(v[k] for v in anchors.values()) for k in ('passed', 'forward_count', 'head_calls')] == [955, 6036, 6769]
    run.status('loading_one_model', anchor_cases=len(anchors), anchor_passes=955, anchor_forwards=6036, anchor_head_calls=6769)
    engine, cases = run.load()
    assert cases.keys() == anchors.keys()
    source_rows = [{k: v for k, v in row.items() if k not in ('prefix_ids', 'suffix_ids')}
                   for row in cases.values()]
    data_sha = hashlib.sha256(json.dumps(source_rows, ensure_ascii=False, sort_keys=True,
                                        separators=(',', ':')).encode()).hexdigest()
    expected = json.loads((ANCHORS.parent/'weights_data_provenance.json').read_text())
    assert data_sha == expected['dataset']['all_fields_sorted_json_sha256']
    try:
        capture(engine, cases, anchors, db)
        natural = db.rows('natural')
        panel = freeze(natural, anchors)
        from experiments.fixed_candidate.candidate_timing_forks import run_forks
        run_forks(engine, cases, panel, natural, db)
    finally:
        engine.hook.remove()


if __name__ == '__main__':
    main()
