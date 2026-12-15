from unittest.mock import patch

import pytest
import torch

from experiments.dreamon_markov_head_training import MarkovHead
from experiments.local_score.score import local_score, selected_ids, project, distribution_ranked
from tests.threshold_eval.test_threshold import engine


@pytest.fixture
def head():
    h = MarkovHead(vocab_size=7, rank=256, structural_token_ids=[4, 5, 6])
    with torch.no_grad():
        h.output.weight.copy_(torch.randn(7, 256, generator=torch.Generator().manual_seed(2)) * .04)
    return h.eval().requires_grad_(False)


def state(z, y=2):
    return dict(old_logits=z[None, None], token_ids=torch.tensor([[1, 0, 3, 6]]),
                history_mask=torch.tensor([[[True, True, False, False]]]),
                position_ids=torch.tensor([[10, 11, 12, 13]]), base_candidate=y)


def run(h, z, m, y=2):
    return local_score(h, state(z, y), z.argsort(descending=True, stable=True), m)


def test_order_and_ties():
    from experiments.context_foundation.adapter import distribution
    z = torch.tensor([[1., 5., 5., -1., 2., -1e9, 3.]])
    deploy, order = distribution_ranked(z)
    assert torch.equal(deploy, distribution(z))
    assert order.tolist() == [[1, 2, 6, 4, 0, 3, 5]]
    for y, expected in [(1, [1, 2, 6]), (2, [2, 1, 6]), (6, [6, 1, 2]), (0, [0, 1, 2])]:
        assert selected_ids(order[0], y, 2).tolist() == expected


@pytest.mark.parametrize('m', [0, 1, 4, 6])
def test_zero(head, m):
    head.output.weight.zero_()
    z = torch.arange(7).float()
    assert run(head, z, m) == pytest.approx(float(z.softmax(0)[2]), abs=1e-7)


def test_projection_mask_and_full(head):
    z = torch.tensor([.1, .2, .5, -1., 2., -1e9, 3.])
    delta = head(torch.tensor(0))
    ids = torch.tensor([2, 0, 5, 6])
    torch.testing.assert_close(project(head, state(z), ids), delta[ids])
    assert delta[4:].tolist() == [0.] * 3
    assert run(head, z, 6) == pytest.approx(float((z + delta).softmax(0)[2]), abs=2e-7)
    # Legal structure tokens with high mass remain in the denominator.
    assert run(head, z, 2) < .15


def test_m0_not_identity(head):
    z = torch.arange(7).float()
    p, d = z.softmax(0)[2].double(), head(torch.tensor(0))[2].double().exp()
    with patch.object(head.output, 'forward', side_effect=AssertionError('full projection')):
        actual = run(head, z, 0)
    assert actual == pytest.approx(float(p*d/(p*d + 1-p)), abs=1e-7)
    assert actual != pytest.approx(float(p))


@pytest.mark.parametrize('margin', [-1e-5, 1e-5])
def test_threshold(head, margin):
    head.output.weight.zero_()
    z = torch.tensor([0., -1e9, 2.197224577 + margin, -1e9, -1e9, -1e9, -1e9])
    assert (run(head, z, 0) >= .9) == (margin > 0)


@pytest.mark.parametrize('scale', [45., 150., 1000.])
def test_cancellation_and_underflow(head, scale):
    head.embedding.weight.zero_()
    head.embedding.weight[0, 0] = 1
    head.output.weight[2, 0] = -scale
    z = torch.tensor([0., -1e9, scale, -1e9, -1e9, -1e9, -1e9])
    assert run(head, z, 0) == pytest.approx(.5, abs=1e-6)


def test_nonfinite(head):
    with pytest.raises(FloatingPointError):
        run(head, torch.tensor([float('nan')] + [0.] * 6), 0)


def test_decoder_isolation_and_replay():
    from experiments.local_score.decoder import Engine
    from experiments.fixed_candidate.adapter import Engine as Old
    e, ref = engine(Engine), engine(Old)
    args = ([0], [1], 'case', 'fixed', 'global', 4, .9)
    b = ref.decode(*args, detailed=True)
    observed = []
    b2 = e.decode(*args, detailed=True, audit=lambda s, order, d, q: observed.append(q))
    assert b2['action_trace'] == b['action_trace']
    assert b['head_calls'] == len(observed) > 0
    with patch.object(e.head.head.output, 'forward', side_effect=AssertionError('full projection')):
        for kw in [dict(m=0), dict(m=6), dict(replay=observed)]:
            v = e.decode(*args, detailed=True, **kw)
            assert v['head_calls'] == 0
            assert v['local_calls'] + v['replayed_scores'] == b['head_calls']
            assert v['completion_token_ids'] == b['completion_token_ids']
            assert v['forward_count'] == b['forward_count']
            assert v['sampling_key_sha256'] == b['sampling_key_sha256']
            assert v['action_trace'] == b['action_trace']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA fused kernel')
def test_fused_gpu():
    head = MarkovHead(vocab_size=257, rank=256, structural_token_ids=[4, 5, 6])
    head.requires_grad_(False)
    head.output.weight.copy_(torch.randn(257, 256, generator=torch.Generator().manual_seed(3)) * .04)
    head.cuda()
    z = (torch.arange(257, device='cuda') % 17).float()
    order = z.argsort(descending=True, stable=True)
    for y in (16, 33, 4, 7, 256):
        s = {k: v.cuda() if torch.is_tensor(v) else v for k, v in state(z, y).items()}
        for m in (0, 8, 32, 128, 256):
            a = local_score(head, s, order, m)
            b = local_score(head, s, order, m, fused=True)
            assert b == pytest.approx(a, abs=3e-7)
            assert (a >= .9) == (b >= .9)
    head.embedding.weight.zero_()
    head.embedding.weight[0, 0] = 1
    head.output.weight[2, 0] = -150.
    z.fill_(-1e9)
    z[2], z[0] = 150., 0.
    s['base_candidate'] = 2
    assert local_score(head, s, z.argsort(descending=True), 0, fused=True) == pytest.approx(.5)


def test_selection_and_panel_schedule():
    from experiments.local_score.common import PANEL, B
    from experiments.local_score.timing import choose, rotate
    assert len(PANEL) == len({t.split('/')[2] for t in PANEL}) == 164
    names = [B, 'M0', 'M8', 'M32', 'M128']
    for i in range(len(PANEL)):
        orders = [rotate(names, i, rep) for rep in range(5)]
        for name in names:
            assert sorted(x.index(name) for x in orders) == list(range(5))
    ns = dict(zip(names, [100, 20, 50, 50, 100]))
    events = [dict(b_accept=True, M0=dict(accept=False), M8=dict(accept=True),
                   M32=dict(accept=True), M128=dict(accept=True))]
    assert choose(events, ns)['selected'] == 'M8'
    ns['M32'] = 49
    assert choose(events, ns)['selected'] == 'M32'
    ns[B] = 20
    assert choose(events, ns)['selected'] is None


def test_history_anchors():
    from experiments.local_score.common import history, PANEL, B, PROTOCOL
    controls, events = history()
    assert len(PROTOCOL['cases']) == 1033
    assert len(events) == 1027
    assert sum(map(len, events.values())) == 6769
    assert sum(len(events.get(t, ())) for t in PANEL) == 1281
    assert sum(r['passed'] for r in controls[B].values()) == 955
    assert sum(r['forward_count'] for r in controls[B].values()) == 6036
    assert all(r['completion_token_ids'] == controls['C_9'][t]['completion_token_ids']
               for t, r in controls[B].items())


def test_fold_isolation():
    from experiments.local_score.analyze import oof
    folds = {str(i): i for i in range(5)}
    rows = [dict(p=p, b_accept=p >= .7, base_task_id=str(i))
            for i in range(5) for p in (.4, .6, .7, .85, .9)]
    decisions, thresholds = oof(rows, folds)
    assert all(t['threshold'] == .7 for t in thresholds)
    assert decisions.tolist() == [r['b_accept'] for r in rows]
    for row in rows[:5]:
        row['b_accept'] = not row['b_accept']
    decisions2, thresholds2 = oof(rows, folds)
    assert thresholds2[0]['threshold'] == .7
    assert decisions2[:5].tolist() == decisions[:5].tolist()


def test_paired_intervals_and_equal_tasks():
    import numpy as np
    from experiments.local_score.analyze import interval, task_means, time_pair
    values = task_means([0, 0, 0, 1], ['0', '0', '0', '1'], ['0', '1'])
    assert np.mean(values) == .5
    assert interval(np.ones(164)) == dict(estimate=1., lo=1., hi=1.)
    pair = time_pair(np.full(164, .5), np.full(164, 1.))
    assert pair['speedup']['estimate'] == 2.
    assert pair['delta_sec']['estimate'] == -82.
    assert pair['delta_sec']['hi'] == -82.


def test_portable_historical_counters(tmp_path):
    from experiments.local_score.common import history
    from experiments.local_score.analyze import quality_analysis
    controls, _ = history()
    results = quality_analysis(controls, None, tmp_path)
    assert results['B_9']['head_calls'] == 6769
    assert results['A_9']['passed'] == 949
    assert results['C_9']['forward_count'] == 6031


@pytest.mark.parametrize('k', [2, 4])
def test_nohead_timing_matches_reference(k):
    from experiments.local_score.decoder import Engine
    from experiments.fixed_candidate.adapter import Engine as Old
    from experiments.fixed_candidate.finish import timing_differences
    args = ([0], [1], 'case', 'nohead', 'global', k, .9)
    result = engine(Engine).decode(*args, record_trace=False)
    ref = engine(Old).decode(*args, record_trace=True)
    assert not timing_differences(result, ref)


def test_report_respects_uncertainty():
    from experiments.local_score.report import speed_verdict, margin_verdict
    assert '不能' in speed_verdict(dict(lo=-1., hi=.01))
    assert '不能' in speed_verdict(dict(lo=-1., hi=0.))
    assert '更快' in speed_verdict(dict(lo=-1., hi=-.01))
    assert '更慢' in speed_verdict(dict(lo=.01, hi=.02))
    assert '证据不足' in margin_verdict(dict(lo=-1.05, hi=.12))
    assert '支持' in margin_verdict(dict(lo=-.99, hi=.3))


def test_fresh_output_does_not_redirect_history(tmp_path):
    import os
    import subprocess
    import sys
    env = dict(os.environ, DREAMON_LOCAL_SCORE_OUT=str(tmp_path))
    subprocess.run([sys.executable, '-c', """
from experiments.local_score.common import HISTORY, POOL, OUT, LOCAL
import os
assert str(OUT) == os.environ['DREAMON_LOCAL_SCORE_OUT']
assert LOCAL.parent == OUT
assert (HISTORY/'quality.jsonl.gz').is_file()
assert (POOL/'folds.json').is_file()
"""], env=env, check=True)
