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


def test_transient_free_memory_does_not_start_model(monkeypatch,tmp_path):
    from experiments.scalar_confidence import multiline as m
    from experiments.threshold_eval import common
    fake = iter([23000,10000,23000,23000,23000])
    def observe():
        free = next(fake)
        return {'devices':[f'0, GPU-c55d478c-6944-066f-7e9a-8af248e4f6f1, H200, 143771, {143771-free}, 100']}
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    monkeypatch.setattr(m,'LOCAL',tmp_path)
    monkeypatch.setattr(common,'gpu_observation',observe)
    monkeypatch.setattr(m.time,'sleep',lambda _:None)
    m.wait_gpu()
    assert len((tmp_path/'gpu.jsonl').read_text().splitlines())==5


def test_teacher_disagreement_direction_and_inclusive_threshold():
    from experiments.scalar_confidence.multiline_opencoder import metrics
    rows = [dict(group='a',f=f,A_9=p,B_9=p,M128=p,S_D=p)
            for f,p in [(.90,.89),(.89,.90),(.89,.91),(.90,.90)]]
    result = metrics(rows)
    assert (result['groups'],result['teacher_accept'])==(1,2)
    assert result['S_D']['false_reject']==1
    assert result['S_D']['false_accept']==2
    assert result['S_D']['agree']==.25 and result['S_D']['accept']==3


def test_crossline_cpu_normalization_keeps_logit_differences():
    import torch
    from experiments.scalar_confidence.multiline_opencoder import normalize_features, probabilities
    from experiments.scalar_confidence.head import features
    z = torch.linspace(-12,-23,152064).reshape(1,-1)
    z[0,1] = 0
    order = z.argsort(1,descending=True)
    pos = torch.tensor([[1,2]])
    x = features(z,torch.tensor([1]),order,pos,pos,torch.tensor([[True,False]]),
                 torch.tensor([1]),None,torch.tensor([0,1]),letter='D')
    diff = x['comp'][:,8:16].clone()
    normalize_features(x)
    ref = z.double().softmax(-1).float()
    torch.testing.assert_close(probabilities(z),ref,atol=1e-6,rtol=0)
    torch.testing.assert_close(x['p'],ref[:,1],atol=1e-6,rtol=0)
    torch.testing.assert_close(x['comp'][:,17],ref[:,:2].sum(1),atol=1e-6,rtol=0)
    assert torch.equal(diff,x['comp'][:,8:16])


def test_first_change_uses_only_the_shared_prefix():
    from experiments.scalar_confidence.multiline_report import first_change
    before = [0,19,1,321,1,.96,True]
    shared = [0,20,2,123,2]
    a = [before,shared+[.90,True],[1,22,1,10,1,.91,True]]
    b = [before,shared+[.89,False],[1,20,1,12,1,.80,False]]
    assert first_change(a,a) is None
    change = first_change(a,b)
    assert (change['position'],change['history'],change['student_accept'])==(20,2,True)
