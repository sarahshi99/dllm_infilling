"""Only the full correction controls this trajectory. Diagnostic tensors never feed local decoding."""
import math

import torch

from .common import (B, LOCAL, MS, OUT, PANEL, PILOT, PROTOCOL, atomic_json, base, compare,
                     compact, generate, progress, write_gzip)
from .score import local_score, selected_ids, project

FIELDS = ('old_hidden', 'position_ids', 'chain_ids', 'selected_mask', 'query_indices',
          'old_logits', 'token_ids', 'token_state', 'history_mask')


def panel_path(tid):
    return LOCAL / 'inputs' / (tid.split('/')[-2] + '.pt')


def pack(state, order):
    # Copy before the next commit mutates tokens/states. Only the existing sort's
    # consumed prefix is serialized, never any previous-token index or probability.
    return dict({k: state[k].to('cpu', copy=True) for k in FIELDS},
                base_candidate=state['base_candidate'], order=order[:129].cpu().clone())


def inspect(head, s, order, delta, q, reference, pending=None):
    z, y = s['old_logits'][0, 0], s['base_candidate']
    p = z.float().softmax(0)
    slot = int(s['query_indices'][0, 0])
    visible = s['history_mask'][0, 0].nonzero().flatten().tolist()
    prior = [[i, int(s['position_ids'][0, i]), int(s['token_ids'][0, i])] for i in visible]
    identity = dict(case=s['case'], round=s['round_index'], slot=slot, key=s['key'],
                    target=int(s['position_ids'][0, slot]), chain=int(s['chain_ids'][0, slot]),
                    chain_prefix=prior, prior_count=len(prior), candidate=y, p=float(p[y]),
                    q=q, b_accept=q >= .9)
    for k, v in identity.items():
        assert v == reference[k], (reference['state_id'], k, v, reference[k])
    assert torch.equal(order, z.argsort(descending=True, stable=True)), reference['state_id']
    row = dict(identity, base_task_id=base(s['case']), predecessor=prior[-1][-1],
               state_id=reference['state_id'])
    # These local calls receive no q, full delta, historical scores or actions.
    for m in MS:
        plain = local_score(head, s, order, m)
        fast = local_score(head, s, order, m, fused=True)
        assert math.isfinite(fast) and 0 <= fast <= 1
        assert abs(plain-fast) < 2e-6 and (plain >= .9) == (fast >= .9), (identity, m, plain, fast)
        row[f'M{m}'] = dict(score=fast, plain=plain, accept=fast >= .9)
    ids = selected_ids(order, y, max(MS))
    local = project(head, s, ids)
    if pending is None:  # already offline, e.g. historical snapshots
        diagnose(row, p, ids, local, delta)
    else:
        pending.append((row, p, ids, local, delta))
    return row


def diagnose(row, p, ids, local, delta):
    # Compute T only after generation. Sum the complement to avoid cancellation.
    y = row['candidate']
    pd = p.double()
    corrected = pd * delta.double().exp()
    full = delta.index_select(0, ids)
    assert torch.allclose(local, full, atol=2e-5, rtol=1e-5)
    row['max_projection_error'] = float((local-full).abs().max())
    row['delta_y'] = float(local[0])
    row['N'] = float(pd[y] * local[0].double().exp())
    terms = pd[ids] * local.double().exp()
    for m in MS:
        ix = ids[:m+1]
        r = float(pd.index_fill(0, ix, 0.).sum())
        t = float(corrected.index_fill(0, ix, 0.).sum())
        d = float(terms[:m+1].sum())
        v = row[f'M{m}']
        assert all(math.isfinite(a) for a in (r, t, d)) and d > 0
        assert abs(row['N']/(d+r) - v['score']) < 2e-6
        v.update(D=d, R=r, T=t, coverage=float(pd[ix].sum()), oracle=row['N']/(d+t))
    row['p_sum'] = float(pd.sum())


def verify(rows):
    events = [r for x in rows for r in x['events']]
    totals = dict(cases=len(rows), bases=len({base(x['task_id']) for x in rows}),
                  passed=sum(x['passed'] for x in rows),
                  forwards=sum(x['forward_count'] for x in rows),
                  calls=sum(x['head_calls'] for x in rows),
                  cases_with_calls=sum(bool(x['events']) for x in rows),
                  accepts=sum(e['b_accept'] for e in events),
                  defers=sum(not e['b_accept'] for e in events),
                  p_extra_accept=sum(e['p'] >= .9 and not e['b_accept'] for e in events),
                  p_extra_defer=sum(e['p'] < .9 and e['b_accept'] for e in events))
    assert list(totals.values()) == [1033, 164, 955, 6036, 6769, 1027, 3996, 2773, 83, 1320], totals
    assert len({e['state_id'] for e in events}) == len(events) == totals['calls']
    totals.update(panel_forwards=sum(x['forward_count'] for x in rows if x['task_id'] in PANEL),
                  panel_calls=sum(x['head_calls'] for x in rows if x['task_id'] in PANEL),
                  exact_history_events=len(events), exact_token_cases=len(rows),
                  max_p_mass_roundoff=max(abs(e['p_sum']-1) for e in events),
                  max_projection_error=max(e['max_projection_error'] for e in events),
                  max_fused_difference=max(abs(e[f'M{m}']['score'] - e[f'M{m}']['plain'])
                                           for e in events for m in MS))
    assert (totals['panel_forwards'], totals['panel_calls']) == (1395, 1281)
    return totals, events


def natural(engine, cases, anchors, history, db, commit):
    (LOCAL / 'inputs').mkdir(exist_ok=True)
    order = PILOT + [t for t in PROTOCOL['cases'] if t not in PILOT]
    for index, tid in enumerate(order, 1):
        if not db.has('natural', B, tid):
            events, inputs, pending = [], [], []

            def audit(s, ranked, delta, q):
                events.append(inspect(engine.head.head, s, ranked, delta, q, history[tid][len(events)], pending))
                if tid in PANEL:
                    inputs.append(pack(s, ranked))

            row = generate(engine, cases[tid], B, commit, trace=True, audit=audit, detailed=tid in PANEL)
            compare(row, anchors[tid])
            for args in pending:
                diagnose(*args)
            pending.clear()
            assert row['head_calls'] == len(events) == len(history[tid])
            if tid in PANEL:
                torch.save(inputs, panel_path(tid))
            row.update(events=events, passed=anchors[tid]['passed'], score_source='B_9 exact output')
            db.put('natural', row)
        if index == len(PILOT):
            pilot = {r['task_id']: r for r in db.rows('natural') if r['task_id'] in PILOT}
            atomic_json(OUT / 'pilot.json', [compact(pilot[t]) for t in PILOT])
        if index <= len(PILOT) or index % 25 == 0 or index == len(order):
            progress('natural', done=index, case=tid, total=len(order))
    rows = db.rows('natural')
    totals, events = verify(rows)
    write_gzip(OUT / 'events.jsonl.gz', events)
    write_gzip(OUT / 'natural.jsonl.gz', map(compact, rows))
    atomic_json(OUT / 'restoration.json', totals)
    progress('restored', **totals)
    return {r['task_id']: r for r in rows}, events
