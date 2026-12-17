"""Read-only CPU check of the portable evidence against this run's private server files."""
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
from safetensors import safe_open
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .head import FEATURES, Scalar
from .verify import OUT, PROTOCOL, files, rows

LOCAL = OUT / 'local'


def source_loss(losses, groups):
    by_source = defaultdict(list)
    for loss, group in zip(losses, groups, strict=True):
        by_source[group].append(loss)
    return float(np.mean([np.mean(v) for v in by_source.values()]))


def score_difference(actual, expected):
    # Compare thresholds in double, as after the deployed scalar conversion.
    values = actual.double().numpy()
    ref = np.asarray(expected, dtype=np.float64)
    mismatches = int(np.count_nonzero((values >= .9) != (ref >= .9)))
    assert not mismatches, f'{mismatches} actions differ from the archived decisions'
    np.testing.assert_allclose(values, ref, atol=2e-5, rtol=0)
    return float(np.max(abs(values-ref))), mismatches


def raw_records(db):
    def saved(kind):
        query = 'SELECT payload FROM results WHERE kind=? ORDER BY config,case_id,rep'
        return (json.loads(r[0]) for r in db.execute(query, (kind,)))

    assert list(saved('smoke')) == files('pilot')
    assert list(saved('natural')) == list(rows('restored'))
    with (OUT/'teacher_228.jsonl').open() as stream:
        assert {r['state_id']:r['fresh'] for r in map(json.loads, stream)} == {
            r['task_id']:r['fresh'] for r in saved('intervention')}
    count = 0
    official = {(t, out): json.loads(v) for t, out, v in db.execute('SELECT case_id,output,payload FROM scores')}
    labels = ['Teacher'] + [k for k, v in files('generation_plan')['targets'].items() if not v.get('reuse')]
    for label in labels:
        kind = 'quality_'+label
        for raw, row, actions in zip(saved(kind), rows(kind), rows('actions_'+label), strict=True):
            assert actions == dict(task_id=raw['task_id'], trace=raw.pop('action_trace'))
            assert raw == row
            if row['score_source'].startswith('official'):
                old = official[row['task_id'], row['output']]
                assert old['official_evaluation'] == row['official_evaluation']
            count += 1
    assert count == len(labels)*len(PROTOCOL['cases'])
    session = LOCAL / files('timing_window')['session']
    for name in ('timing', 'scoring', 'load'):
        path = name+'.jsonl.gz'
        assert (session/path).read_bytes() == (OUT/path).read_bytes()
    with (session/'generation.jsonl').open() as stream:
        raw_timing = list(map(json.loads, stream))
    assert raw_timing == list(rows('timing'))
    return dict(quality_with_trace=count, official=len(official),
                timed_decodes=sum(len(r['measurements']) for r in raw_timing))


def read(path):
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def cached_selection():
    data = defaultdict(list)
    groups = []
    for path in sorted((LOCAL/'bank').glob('part-*.pt')):
        part = read(path)
        kept = [r for r in part['details'] if 'excluded' not in r]
        x = part['tensors']
        assert x['p'].tolist() == [r['p'] for r in kept]
        assert x['f'].tolist() == [r['f'] for r in kept]
        indices = [i for i, r in enumerate(kept) if r['role']=='selection']
        groups.extend(kept[i]['group'] for i in indices)
        for k in (*FEATURES, 'f'):
            data[k].append(x[k][indices])
    assert len(groups) == files('bank')['states']['selection']
    return {k:torch.cat(v) for k,v in data.items()}, groups


def heldout(policy):
    events = list(rows(policy+'_predictions'))
    x = []
    for case in rows(policy+'_cases'):
        part = read(LOCAL/policy/(case['group']+'.pt'))
        assert part['brief'] == case
        for record, features in zip(part['records'], part['features'], strict=True):
            event = events[len(x)]
            assert all(event[k]==v for k,v in record.items())
            x.append(features)
    assert len(x) == len(events)
    return {k:torch.cat([v[k] for v in x]) for k in FEATURES}, events


@torch.inference_mode()
def checkpoints():
    folder = Path(PROTOCOL['snapshot'])
    key = 'model.embed_tokens.weight'
    shard = json.loads((folder/'model.safetensors.index.json').read_text())['weight_map'][key]
    with safe_open(folder/shard, framework='pt', device='cpu') as source:
        bank = source.get_tensor(key).bfloat16()
    valid, groups = cached_selection()
    f = valid.pop('f')
    panels = {name:heldout(name) for name in ('common','own')}
    result = {}
    checked = predictions = mismatches = 0
    for path in sorted((OUT/'curves').glob('*.json')):
        curve = json.loads(path.read_text())
        weights = LOCAL/'weights'/path.stem
        assert curve == json.loads((weights/'curve.json').read_text())
        net = Scalar(curve['name']).eval()
        losses = []
        errors = {}
        for metrics in curve['curve']:
            epoch = metrics['epoch']
            state = read(weights/f'epoch-{epoch}.pt')
            assert state['metrics'] == metrics
            net.load_state_dict(state['model'])
            checked += 1
            loss = binary_cross_entropy_with_logits(net(valid,bank), f, reduction='none')
            losses.append(source_loss(loss.tolist(), groups))
            if epoch == curve['best']:
                for name, (x, records) in panels.items():
                    expected = [r['students'][path.stem] for r in records]
                    errors[name], changed = score_difference(net(x,bank).sigmoid(), expected)
                    predictions += len(expected)
                    mismatches += changed
        ref = [r['loss'] for r in curve['curve']]
        np.testing.assert_allclose(losses, ref, atol=2e-5, rtol=0)
        assert int(np.argmin(losses)) == curve['best']
        result[path.stem] = dict(best=curve['best'], max_loss_error=float(max(abs(np.array(losses)-ref))),
                                 max_score_error=errors)
    assert set(result) == set(panels['common'][1][0]['students'])
    return dict(checkpoints=checked, validation_events=len(groups), validation_groups=len(set(groups)),
                models=result, heldout_predictions=predictions, action_mismatches=mismatches)


if __name__ == '__main__':
    with closing(sqlite3.connect(f'file:{LOCAL}/results.sqlite?mode=ro&immutable=1', uri=True)) as db:
        summary = raw_records(db)
    print(json.dumps(dict(**summary, **checkpoints()), indent=2))
