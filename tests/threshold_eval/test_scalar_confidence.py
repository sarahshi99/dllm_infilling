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


def fake_inputs(n=5):
    return dict(p=torch.linspace(.1,1,n), ids=torch.arange(4*n).view(n,4),
                valid=torch.ones(n,3), h=torch.randn(n,3584), comp=torch.randn(n,18))


def test_head_mask_zero_and_isolation():
    from experiments.scalar_confidence.head import Scalar, VARIANTS
    x = fake_inputs()
    bank = torch.randn(26,3584)
    torch.manual_seed(0)
    for name in (*VARIANTS,'S_D0','S_D1','S_E0','S_E1'):
        net = Scalar(name)
        assert torch.allclose(net(x,bank).sigmoid(),x['p'],atol=2e-7)
        torch.nn.init.normal_(net.mlp[-1].weight)
        clean = net(x,bank)
        alt = {k:v.clone() for k,v in x.items()}
        alt['f'] = torch.rand(len(x['p']))
        if name == 'S_A':
            alt.update(ids=None,valid=None,h=None,comp=None)
        if name.endswith('0'):
            alt['ids'][:,1:] = 25
        if name.endswith('1'):
            alt['ids'][:,2:] = 25
        if name[2] not in 'CE':
            alt['h'] = None
        if name[2] not in 'DE':
            alt['comp'] = None
        assert torch.equal(clean,net(alt,bank))
    x['valid'][:,2] = 0
    net = Scalar('S_C')
    torch.nn.init.normal_(net.mlp[-1].weight)
    clean = net(x,bank)
    x['ids'][:,3] = 23
    assert torch.equal(clean, net(x,bank))


def test_feature_slots():
    from experiments.scalar_confidence.head import features
    pos = torch.tensor([[10,11,23,24],[13,14,15,16]])
    token = torch.tensor([[9,8,7,6],[5,4,3,2]])
    mask = torch.tensor([[False,False,True,False],[True,True,True,False]])
    z = torch.arange(13.).repeat(2,1)
    y = torch.tensor([12,11])
    h = torch.randn(2,4,3584)
    q = torch.tensor([3,3])
    x = features(z,y,z.argsort(descending=True),pos,token,mask,q,h,torch.tensor([0,1]))
    assert x['ids'].tolist() == [[12,7,0,0],[11,3,4,5]]
    assert x['valid'].tolist() == [[1,0,0],[1,1,1]]
    assert torch.equal(x['h'],h[:,3])
    assert x['comp'][1,8:16].tolist() == [1.,-1.,-2.,-3.,-4.,-5.,-6.,-7.]
    assert torch.allclose(x['comp'][:,:8].sum(1)+x['p']+x['comp'][:,16],torch.ones(2))
    assert torch.allclose(x['comp'][:,17],z.softmax(-1)[:,:2].sum(-1))


def test_threshold_ties_and_subset():
    from experiments.scalar_confidence.train import match, subset
    assert match([.8,.9,.9,.95],2) == .9
    assert match([.8,.85,.95,.95],2) == .95
    assert subset('S_C') == ['S_A','S_B','S_C0','S_C1']
    assert subset('S_D') == ['S_A','S_B','S_D0','S_D1']
    assert subset('S_B') == ['S_A']
    assert subset('S_C0') == ['S_A']
    assert subset('S_C1') == ['S_A','S_C0']


def test_active_padding_and_state():
    from experiments.scalar_confidence.data import length, state_from_arrays
    from experiments.context_foundation.adapter import sample_key
    from experiments.context_foundation.evidence import state_id
    times = np.r_[np.arange(65),np.ones(3,dtype=int)]
    assert length(times) == 65
    r = dict(case='unit:single',sampling_key=sample_key('unit:single',2,4),
             round_index=2,history_length=1,expand_masked=False,offset=0)
    data = dict(audit_time_ids=times[None,:],audit_x0=np.full((1,68),9),
                selected_mask=np.array([[1,1,0,0]],dtype=bool),
                position_ids=np.array([[3,4,0,0]]),token_ids=np.array([[6,0,0,0]]),
                token_state=np.array([[1,0,0,0]]),query_indices=np.array([[1]]),
                history_mask=np.array([[[1,0,0,0]]],dtype=bool),
                chain_ids=np.array([[0,0,-1,-1]]))
    s = dict(x0=data['audit_x0'],time_ids=times[None,:],case=r['case'],dynamic_length=61,
             **{k:data[k][...,:2] for k in ('position_ids','query_indices','token_ids',
                                             'token_state','history_mask')})
    r['state_id'] = state_id(s)
    state = state_from_arrays(data,r,{9},9)
    assert state['real'] == 65
    import pytest
    data['token_ids'][0,0] = 9
    with pytest.raises(ValueError):
        state_from_arrays(data,r,{9},9)


def test_hole_and_selection_data():
    from experiments.scalar_confidence.public import hole
    lines = ['def f():\n','    x = 3\n','    return x\n']
    assert hole('abc',lines) == (1,2)
    from experiments.scalar_confidence.train import group_mean, best_epoch
    assert group_mean(np.array([0.,0.,1.]),['x','x','y']) == .5
    assert best_epoch([.1,.1,.2,.1]) == 0
    assert best_epoch([.2,.1,.1]) == 1


def test_paired_permutations_and_logits():
    from experiments.scalar_confidence.train import batches, evaluate
    from experiments.scalar_confidence.head import Scalar
    a = batches(300,20261216,2)
    b = batches(300,20261216,2)
    assert a.shape == (2,128) and torch.equal(a,b)
    assert len(set(a.flatten().tolist())) == 256 and not torch.equal(a,batches(300,20261217,2))
    x = fake_inputs()
    x['f'] = x['p'].flip(0)
    result = evaluate(Scalar('S_A'),None,x,['a','a','b','c','d'])
    assert result['loss'] > 0 and result['max_p_error'] < 2e-7


def test_no_gradient_to_bank():
    from experiments.scalar_confidence.head import Scalar
    x = fake_inputs()
    bank = torch.randn(24,3584)
    net = Scalar('S_E')
    a = net(x,bank)
    torch.nn.BCEWithLogitsLoss()(a,x['p'].flip(0)).backward()
    assert bank.grad is None and net.mlp[-1].weight.grad.abs().sum()>0


def test_select_on_common_and_matching():
    from experiments.scalar_confidence.train import rank_candidates, calibrate
    results = {k:dict(loss=l,disagreements=d,wall_ns=w,parameters=p) for k,l,d,w,p in [
               ('S_C',.2,3,2,999),('S_A',.2,3,2,1),('S_E',.2,3,1,1000),('S_B',.3,0,0,0)]}
    assert rank_candidates(results,list(results)) == 'S_E'
    assert rank_candidates(results,['S_A','S_C']) == 'S_A'
    rows = [dict(role='calibration',p=.8,q=.9),dict(role='calibration',p=.99,q=.8),
            dict(role='selection',p=.9,q=.97)]
    lock = calibrate(rows,[.909,.8,.9])
    assert lock['p']['threshold'] == .99 and lock['q']['threshold'] == .9
    assert lock['n'] == 2 and lock['target'] == 1


def test_graph_scorer():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from experiments.scalar_confidence.head import Scalar, Scorer, VARIANTS
    bank = torch.randn(31,3584,device='cuda',dtype=torch.bfloat16)
    for name in VARIANTS:
        net = Scalar(name).cuda()
        torch.nn.init.normal_(net.mlp[-1].weight)
        scorer = Scorer(net,bank,torch.tensor([28],device='cuda'))
        for slot in (1,2,3,1,2,3):
            z = torch.randn(1,1,31,device='cuda')
            s = dict(old_logits=z,base_candidate=slot,position_ids=torch.arange(4,device='cuda')[None],
                     token_ids=torch.randint(10,(1,4),device='cuda'),old_hidden=torch.randn(1,4,3584,device='cuda'),
                     query_indices=torch.tensor([[slot]],device='cuda'),
                     history_mask=torch.arange(4,device='cuda').view(1,1,-1)<slot)
            order = z[0,0].argsort(descending=True)
            assert abs(scorer(s,order)-scorer.eager(s,order)) < 2e-6


def test_rotation_and_paired_time():
    from experiments.scalar_confidence.timing import names_for
    from experiments.scalar_confidence.stats import wall_difference
    names = ['s','B_9','M128','A_9','K2_9']
    for i in range(6):
        orders = [names_for('s',i,r) for r in range(5)]
        assert all(sorted(v)==sorted(names) for v in zip(*orders))
    result = wall_difference(np.array([[1.,1.,1.],[2.,2.,2.]]),np.array([[2.,2.,2.],[4.,4.,4.]]))
    assert result['mean_batch_delta_s']==-3 and result['ci_s']==[-4.,-2.]


def test_first_difference_ignores_score_only_changes():
    from experiments.scalar_confidence.analyze import first_action
    def trace(v):
        return [dict(round=i,selected=[3,4],events=[dict(key=[42,i],position=4,raw=5,final=5,slot=1,
                     committed=x>=.9,mode='fixed_score',candidate_probability=x)])
                for i,x in enumerate(v)]
    assert first_action(trace([.96,.8]),trace([.91,.78])) is None
    change = first_action(trace([.96,.85]),trace([.91,.91]))
    assert change['round']==1 and change['slot']==1 and change['direction']=='extra_defer'


def test_same_number_identities():
    from experiments.scalar_confidence.analyze import equal_count, same_state
    rows = [dict(group=g,f=f,p=p,q=p,M128=p,history=1,students={'s':s},losses={'s':1.})
            for g,f,p,s in [('a',.8,.99,.1),('b',.91,.7,.905),('c',.1,.1,.2)]]
    result = equal_count(rows,'s')
    assert result['p']['swaps']==1 and result['p']['only_method']==[0]
    stats = same_state(rows)['all']['p']
    assert stats['wrong_accept']==1 and stats['wrong_defer']==1 and stats['n']==3


def test_independent_bootstrap():
    from experiments.scalar_confidence.verify import weights
    a = weights(3)
    assert a.shape==(10000,3) and (a.sum(1)==3).all()
    first = np.random.default_rng(20261215).integers(3,size=3)
    assert np.array_equal(a[0],np.bincount(first,minlength=3))


def test_readback_existing_anchors():
    from experiments.scalar_confidence.common import refs, LAST, read_jsonl
    from experiments.scalar_confidence.analyze import totals, first_action
    groups,_ = refs()
    b = totals(groups['B_9'])
    m = totals(groups['M128'])
    assert m['passed']==b['passed']==955 and (m['forward_count'],b['forward_count'])==(6050,6036)
    assert abs(m['Q_pct']-86.204)<.001 and m['Q_pct']==b['Q_pct']
    old = {r['task_id']:r['trace'] for r in read_jsonl(LAST/'b_actions.jsonl.gz')}
    changed = [r['task_id'] for r in read_jsonl(LAST/'local_actions.jsonl.gz')
               if first_action(r['trace'],old[r['task_id']])]
    assert 0 < len(changed) <= 31


def test_progress_redirect(tmp_path,monkeypatch):
    import json
    from experiments.scalar_confidence import common
    monkeypatch.setattr(common,'LOCAL',tmp_path)
    common.progress('smoke',done=0)
    assert json.loads((tmp_path/'progress.json').read_text())['done']==0


def test_same_prefix_teacher_is_state_matched():
    from experiments.scalar_confidence.focus import same_prefix
    def t(commit,score):
        return dict(selected=[6,7],events=[dict(slot=0,raw=4,final=4,committed=True),
             dict(slot=1,key=[42],position=7,raw=5,final=5,committed=commit,
                  visible_slots=[0],mode='fixed_score',candidate_probability=score)],
             submitted=[[6,4]]+([[7,5]] if commit else []),expand=[],delete=[],dynamic_length=64)
    ev = dict(round=1,slot=1,key=[42],candidate=5,target=7)
    history = [t(True,.94),t(False,.6)]
    assert same_prefix(history,[t(True,.97),t(True,.98)],ev)==.98
    assert same_prefix(history,[t(False,.80),t(True,.98)],ev) is None
    assert same_prefix(history,[t(True,.98)],ev) is None


def test_focus_uses_deployed_action_at_matched_cutoff(tmp_path,monkeypatch):
    from experiments.scalar_confidence import focus
    monkeypatch.setattr(focus,'OUT',tmp_path)
    records = [dict(config='Q_match',delta_pass=-1,delta_R=0,full_teacher_same_state=None,
                    first=dict(state_id=k,score=.80,direction='extra_accept')) for k in ('a','b')]
    summary = focus.report(records,{'a':.6,'b':.96})
    assert [v['error'] for v in records]==['wrong_accept','agree']
    assert summary['Q_match']['regress']['error']=={'wrong_accept':1,'agree':1}


def test_server_readback_respects_source_groups_and_scalar_cutoff():
    from experiments.scalar_confidence.verify_server import source_loss, score_difference
    import pytest
    assert source_loss([0., 0., 1.], ['a', 'a', 'b']) == .5
    p = torch.tensor([.90], dtype=torch.float32)
    assert score_difference(p, [float(p[0])]) == (0, 0)
    # A small numerical difference can still change a Python scalar decision.
    with pytest.raises(AssertionError):
        score_difference(p, [.90])
