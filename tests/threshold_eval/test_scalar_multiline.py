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
