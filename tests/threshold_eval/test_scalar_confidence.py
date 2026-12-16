import numpy as np
import torch
from experiments.scalar_confidence.stats import decision, paired
from experiments.scalar_confidence.replay import panel, replay
from experiments.scalar_confidence.decoder import Engine, accept


def test_boundary_and_no_history():
    assert accept(.90, .95, False)
    assert not accept(.90, .95, True)
    assert accept(.90, .90, True)
    assert not accept(float(np.float32(.90)), .90, True)


def test_teacher_copy():
    e = object.__new__(Engine)
    e.special, e.nfe, e._hidden = {9}, 17, torch.tensor([4])
    def forward(x, attn, pos):
        assert x.tolist() == [[9, 9, 3, 9, 9]]
        e.nfe += 1
        e._hidden = torch.tensor([7])
        return torch.arange(50.).view(1,5,10), None
    e.forward = forward
    s = dict(x0=torch.full((1,5),9), position_ids=torch.tensor([[0,2,3,4]]),
             history_mask=torch.tensor([[[False,True,False,False]]]),
             token_ids=torch.tensor([[2,3,5,6]]), query_indices=torch.tensor([[2]]),
             attention=None, time_ids=None, expand_masked=False, base_candidate=5)
    assert e.teacher(s) == float(torch.arange(10.).softmax(0)[5])
    assert s['x0'].eq(9).all() and e._hidden.item() == 4 and e.nfe == 18


def test_required_replays():
    events = panel()
    result, _ = replay(events, ('p','q'))
    assert result['q']['main']['changes'] == result['q']['targeted']['changes'] == 0
    p = result['p']['main']
    assert (p['changes'], p['sum_R'], p['wins'], p['losses']) == (25,28,0,0)


def test_strict_stop():
    d = {'Q_pp':[-3.,-1.01], 'R_mean':[.001,2.]}
    no_signal = dict(mean_pass=0, mean_R=0)
    assert decision([d,d],no_signal) == 'STOP_CURRENT_RECIPE'
    assert decision([d,dict(d,Q_pp=[-3.,-1.])],no_signal) == 'TRAIN'
    assert decision([d,dict(d,R_mean=[0.,2.])],no_signal) == 'TRAIN'
    assert decision([d,d],dict(no_signal,mean_R=-.001)) == 'TRAIN'
    assert decision([d,d],None) == 'TRAIN'


def test_cluster_unit():
    def rows(values):
        return {i:dict(base_task_id=str(i//2),passed=p,forward_count=r,completion_token_ids=[i])
                for i,(p,r) in enumerate(values)}
    v = paired(rows([(True,4),(True,3),(False,1)]),rows([(False,1)]*3))
    assert v['Q_pp'] == 50 and v['R_total'] == 5 and v['R_mean'] == 5/3
    assert v['ci']['Q_pp'] == [0,100]
