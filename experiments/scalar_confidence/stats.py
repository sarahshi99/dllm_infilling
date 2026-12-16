"""Base-task paired estimands. Every draw retains all holes within a task."""
from collections import defaultdict
from functools import lru_cache
import numpy as np


@lru_cache(None)
def draws(n):
    return np.random.default_rng(20261215).integers(n, size=(10000,n))


def ci(x):
    return np.percentile(x, [2.5,97.5]).tolist()


def paired(new, old):
    assert new.keys() == old.keys()
    grouped = defaultdict(list)
    wins = losses = same = 0
    for t,a in new.items():
        b = old[t]
        assert a['base_task_id'] == b['base_task_id']
        dq = int(a['passed']) - int(b['passed'])
        dr = a['forward_count'] - b['forward_count']
        grouped[a['base_task_id']].append((dq,dr))
        wins += dq > 0
        losses += dq < 0
        same += a['completion_token_ids'] == b['completion_token_ids']
    groups = [np.array(grouped[g]) for g in sorted(grouped, key=int)]
    q = np.array([a[:,0].mean()*100 for a in groups])
    r = np.array([a[:,1].sum() for a in groups])
    n = np.array([len(a) for a in groups])
    idx = draws(len(groups))
    sums = r[idx].sum(1)
    return dict(wins=wins, losses=losses, same_tokens=same, Q_pp=float(q.mean()),
                R_total=int(r.sum()), R_mean=float(r.sum()/n.sum()),
                ci=dict(Q_pp=ci(q[idx].mean(1)), R_mean=ci(sums/n[idx].sum(1)), R_total=ci(sums)))


def decision(intervals, main):
    veto = (len(intervals) == 2 and main is not None and main['mean_pass'] <= 0
            and main['mean_R'] >= 0 and all(i['Q_pp'][1] < -1 and i['R_mean'][0] > 0
                                           for i in intervals))
    return 'STOP_CURRENT_RECIPE' if veto else 'TRAIN'


def wall_difference(new,base):
    diff = new-base
    assert diff.ndim==2 and new.shape==base.shape
    per_case = diff.mean(axis=1)
    samples = per_case[draws(len(per_case))].sum(axis=1)
    return dict(mean_batch_delta_s=float(per_case.sum()),ci_s=ci(samples),
                five_batch_delta_s=float(diff.sum()),ci_five_s=ci(samples*diff.shape[1]),
                speed_ratio=float(base.sum()/new.sum()),
                rounds_s=diff.sum(axis=0).tolist())
