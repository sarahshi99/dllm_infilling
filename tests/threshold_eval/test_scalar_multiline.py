from experiments.scalar_confidence.multiline import bucket, length, rotate, lookup, targets


def test_span_and_order():
    assert [bucket(length('MultiLineInfilling/HumanEval/7/L4_L'+str(x))) for x in (4,5,6,7,10,11)] == [
        '1','2-3','2-3','4-7','4-7','8+']
    assert {rotate(13,j)[0] for j in range(3)} == set(targets)


def test_verdict_needs_full_id_and_output():
    index = {('MultiLineInfilling/HumanEval/7/L4_L5', 'x'): 'ok'}
    assert lookup(index, 'MultiLineInfilling/HumanEval/7/L4_L5', 'x') == 'ok'
    assert lookup(index, 'MultiLineInfilling/HumanEval/7/L4_L5', 'x ') is None
    assert lookup(index, 'MultiLineInfilling/HumanEval/7/L4_L6', 'x') is None
    assert lookup(index, 'SingleLineInfilling/HumanEval/7/L4', 'x') is None


def test_equal_weight_and_forward_identity():
    from experiments.scalar_confidence.multiline_report import metrics
    def row(g, passed):
        return dict(base_task_id=g,passed=passed,forward_count=3,J=0,
                    normal_submissions_histogram={'0':1,'1':1,'3':1},
                    expand_count=0,delete_count=0,stop_reason='complete')
    m = metrics([row('2',True),row('3',False),row('3',False)])
    assert m['Q']==50 and m['passed']==1 and m['R']==9
    assert (m['O'], m['S'],m['Z']) == (12,6,3)


def test_multiline_bootstrap_matches_grouped_replay():
    import numpy as np
    from experiments.scalar_confidence.multiline_check import weights
    from experiments.scalar_confidence.stats import draws
    v = np.array([.5,.3,1,0])
    np.testing.assert_allclose(weights(4)@v,v[draws(4)].sum(1))
