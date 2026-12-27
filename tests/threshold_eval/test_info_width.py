import torch

from experiments.info_width.pilot import decode, width


def test_budget():
    for n in range(65):
        for arm in 'ABCD':
            for prob in (.89, .90):
                pending = 0
                remaining = n
                sizes = []
                while remaining:
                    k, pending = width(arm, remaining, pending, prob)
                    sizes.append(k)
                    remaining -= k
                assert len(sizes) == (n+1)//2 and pending == 0
                assert sum(sizes) == n and all(1 <= k <= 3 for k in sizes)
                if arm in 'BD' and n >= 4:
                    assert sizes[:2] == ([1, 3] if prob < .9 else [3, 1])
                elif arm in 'AC':
                    assert sizes == [2]*(n//2) + [1]*(n%2)


def test_same_round_visibility():
    # A fresh call sees one additional ordinary token and changes its prediction.
    for arm in 'ABCD':
        seen = []
        def predict(x, targets):
            seen.append(x.tolist())
            logits = torch.full((len(targets), 4), -100.)
            logits[:, int((x == 3).sum()) % 2] = 10.
            return logits
        result = decode(predict, [2], [2], 4, 3, 'test', arm)
        assert result['R'] == 2 and result['O'] == 4
        assert result['J'] == (2 if arm in 'CD' else 0)
        assert len(seen) == result['R'] + result['J']
        assert [s.count(3) for s in seen] == dict(A=[4, 2], B=[4, 1], C=[4, 3, 2, 1], D=[4, 3, 2, 1])[arm]
        assert result['tokens'] == dict(A=[0]*4, B=[0, 0, 0, 1], C=[0, 1, 0, 1], D=[0, 1, 0, 1])[arm]


def test_mix_matches_ratio_of_totals():
    import numpy as np
    from experiments.info_width.analysis import mix
    # target 2, dynamic widths 3, 1.5, 1. The first two use different round counts.
    o = np.array([[2., 3., 3., 1.], [5., 3., 3., 1.], [.5, 3., 3., 1.]])
    r = np.array([[1., 1., 2., 1.]]*3)
    p, clipped = mix(o, r)
    np.testing.assert_allclose(p, [[.5, .5, 0], [1, 0, 0], [0, 0, 1]])
    assert clipped.tolist() == [False, True, True]


def test_cluster_pairing_and_interaction():
    import numpy as np
    from experiments.info_width.analysis import grouped, compare
    ids = ['t/h/1/a', 't/h/1/b', 't/h/2/a']
    rows = {}
    for arm, success in dict(A=[0,0,0], B=[1,1,0], C=[0,0,1], D=[0,1,1]).items():
        rows[arm] = np.zeros((3,8))
        rows[arm][:,0] = success
    result = compare(rows, grouped(ids))
    assert result['arms']['D']['Q'] == 75
    assert result['contrasts']['DC']['wins'] == 1
    assert result['contrasts']['BA']['pp'] == 50
    assert result['contrasts']['interaction']['pp'] == -25


def test_finite_panel_bound():
    from experiments.info_width.report import discordance_bound
    assert discordance_bound(8,8,0) == 0
    assert discordance_bound(8,8,2) == .25
    assert discordance_bound(127,8,0) > .25


def test_complete_information_fixed_order_and_nonadjacent_targets():
    # First-ranked positions are nonadjacent. A stale redraw would miss the first write.
    def predict(x, targets):
        logits = torch.full((len(targets), 5), -100.)
        for i,pos in enumerate(targets):
            if pos == 2:
                logits[i,:2] = 0.
            else:
                logits[i, int(x[1] != 4)] = 8.
        return logits
    a = decode(predict, [2], [2], 4, 4, 'test', 'A')
    c = decode(predict, [2], [2], 4, 4, 'test', 'C')
    assert a['rounds'][0]['positions'] == c['rounds'][0]['positions'] == [1, 3]
    assert a['rounds'][0]['tokens'] == c['rounds'][0]['stale'] == [0, 0]
    assert c['rounds'][0]['tokens'] == [0, 1]


def test_empty_length_is_retained():
    for arm in 'ABCD':
        result = decode(None, [1], [1], 0, 3, 'test', arm)
        assert result['J'] == result['R'] == result['O'] == 0
        assert result['rounds'] == result['tokens'] == []


def test_archived_single_coverage():
    from experiments.info_width.analysis import archive
    ids, groups = archive('single')
    assert len(ids) == 1033
    assert groups['global_k4_nohead_off'][:,0].sum() == 820
    assert groups['global_k4_trained_090'][:,0].sum() == 955
