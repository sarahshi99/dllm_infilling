"""Selection and matching only see OpenCoder states."""
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from .common import LOCAL, OUT, progress, atomic_json
from .data import save, read
from .head import Scalar, Scorer, FEATURES, SEEDS, VARIANTS


def match(scores, target_count):
    values,counts = np.unique(np.asarray(scores,dtype=np.float64),return_counts=True)
    accepted = counts[::-1].cumsum()[::-1]
    return float(min(zip(values,accepted),
                     key=lambda x:(abs(x[1]-target_count),abs(x[0]-.9),-x[0]))[0])


def subset(name):
    if name == 'S_A':
        return []
    options = ['S_A']
    if name in ('S_C','S_D','S_E'):
        options.append('S_B')
    if name in ('S_C','S_E'):
        options.extend(['S_C0','S_C1'])
    if name == 'S_C1':
        options.append('S_C0')
    if name in ('S_D','S_E'):
        options.extend([name+'0',name+'1'])
    return options


def group_mean(values,groups):
    _,ix = np.unique(groups,return_inverse=True)
    return float((np.bincount(ix,weights=values)/np.bincount(ix)).mean())


def best_epoch(losses):
    return int(np.argmin(losses))


def batches(n,seed,epoch):
    order = torch.randperm(n,generator=torch.Generator().manual_seed(seed*10+epoch))
    return order[:n//128*128].view(-1,128)


def select(x,idx,device=None):
    return {k:v[idx].to(device=device) for k,v in x.items()}


def model_input(data):
    return {k:data[k] for k in FEATURES}


@torch.no_grad()
def predict(net,bank,x):
    net.eval()
    return torch.cat([net({k:v[start:start+256] for k,v in model_input(x).items()},bank)
                      for start in range(0,len(x['p']),256)])


def evaluate(net,bank,x,groups):
    a = predict(net,bank,x)
    losses = F.binary_cross_entropy_with_logits(a,x['f'],reduction='none').cpu().numpy()
    s = a.sigmoid()
    assert np.isfinite(losses).all()
    return dict(loss=group_mean(losses,groups),loss_event=float(losses.mean()),
                max_p_error=float((s-x['p']).abs().max()),
                disagreements=int(((s.double()>=.9)!=(x['f'].double()>=.9)).sum()))


def training_sets(rows,data,device):
    result = {}
    for role in ('train','selection'):
        ix = [i for i,r in enumerate(rows) if r['role']==role]
        result[role] = select(data,torch.tensor(ix),device)
        if role == 'selection':
            result['groups'] = [rows[i]['group'] for i in ix]
    return result


def initialize(name,seed,device):
    torch.manual_seed(seed)
    net = Scalar(name).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
    assert {id(p) for p in net.parameters()} == {id(p) for g in opt.param_groups for p in g['params']}
    return net,opt


def step(net,opt,x,bank):
    net.train()
    opt.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(net(model_input(x),bank),x['f'])
    loss.backward()
    opt.step()
    return loss.detach()


def frozen(engine):
    return all(not p.requires_grad and p.grad is None for m in (engine.model,engine.head)
               for p in m.parameters()) and not engine.model.training and not engine.head.training


def smoke(engine,sets,bank,special,example):
    assert frozen(engine)
    x = select(sets['train'],slice(0,32))
    assert set(model_input(x)) == set(FEATURES)
    checks = {}
    state = {k:v.to(bank.device) if torch.is_tensor(v) else v for k,v in example.items()}
    for name in VARIANTS:
        net,opt = initialize(name,SEEDS[0],bank.device)
        with torch.no_grad():
            maximum = float((net(model_input(x),bank).sigmoid()-x['p']).abs().max())
            assert maximum < 2e-7
        scorer = Scorer(net,bank,special)
        reference = float(state['old_logits'][0,0].softmax(0)[state['base_candidate']])
        score = scorer(state,state['order'])
        assert abs(score-reference) < 2e-7 and (score>=.9) == (reference>=.9)
        checks[name] = dict(zero_max=maximum,online=score,raw=reference)
    # A temporary S_C fit; no state, optimizer or random generator reused by formal fits.
    net,opt = initialize('S_C',SEEDS[0],bank.device)
    before = float(step(net,opt,x,bank))
    for _ in range(199):
        step(net,opt,x,bank)
    with torch.no_grad():
        after = float(F.binary_cross_entropy_with_logits(net(model_input(x),bank),x['f']))
    assert after < before and frozen(engine)
    atomic_json(OUT/'smoke.json',dict(zero=checks,overfit_initial=before,overfit_final=after,
                loss='BCEWithLogits(logit(p)+d,f)',features=FEATURES,frozen_no_grad=True,
                logit_protection='clamp p in float64 to [1e-12,1-1e-12], logit then FP32',
                reset=True))


def key(name,seed):
    return f'{name}_{seed}'


def path(name,seed):
    return LOCAL/'weights'/key(name,seed)


def load_net(name,seed,device):
    folder = path(name,seed)
    curve = json.loads((folder/'curve.json').read_text())
    net = Scalar(name).to(device)
    net.load_state_dict(read(folder/f"epoch-{curve['best']}.pt")['model'])
    return net.eval()


def fit(name,seed,sets,bank):
    folder = path(name,seed)
    train,valid,groups = sets['train'],sets['selection'],sets['groups']
    net,opt = initialize(name,seed,bank.device)
    curve = []
    for epoch in range(6):
        checkpoint = folder/f'epoch-{epoch}.pt'
        if checkpoint.exists():
            record = read(checkpoint)
            net.load_state_dict(record['model'])
            opt.load_state_dict(record['optimizer'])
            curve.append(record['metrics'])
            continue
        losses = []
        if epoch:
            for idx in batches(len(train['p']),seed,epoch).to(bank.device).unbind():
                losses.append(step(net,opt,select(train,idx),bank))
        metrics = dict(epoch=epoch,updates=len(losses),train_loss=float(torch.stack(losses).mean()) if losses else None,
                       **evaluate(net,bank,valid,groups))
        if not epoch:
            assert metrics['max_p_error'] < 2e-7
        save(checkpoint,dict(metrics=metrics,model=net.state_dict(),optimizer=opt.state_dict()))
        curve.append(metrics)
        progress('fit',name=name,seed=seed,epoch=epoch,validation=metrics['loss'])
    best = best_epoch([v['loss'] for v in curve])
    info = dict(name=name,seed=seed,curve=curve,best=best,no_gain=(best==0),
                parameters=sum(p.numel() for p in net.parameters()),batches_per_epoch=len(train['p'])//128,
                tail_omitted_per_epoch=len(train['p'])%128)
    atomic_json(folder/'curve.json',info)
    atomic_json(OUT/'curves'/f'{key(name,seed)}.json',info)
    return info


def rank_candidates(results,names):
    return min(names,key=lambda name:tuple(results[name][k] for k in
                                          ('loss','disagreements','wall_ns','parameters')))


def calibrate(rows,scores):
    ix = [i for i,r in enumerate(rows) if r['role']=='calibration']
    target = sum(float(scores[i]) >= .90 for i in ix)
    locked = dict(n=len(ix),target=target,target_rate=target/len(ix),
                  groups=len({rows[i].get('group') for i in ix}))
    for field in ('p','q'):
        v = [rows[i][field] for i in ix]
        threshold = match(v,target)
        n = sum(s >= threshold for s in v)
        locked[field] = dict(threshold=threshold,accepted=n,rate=n/len(ix),gap=n-target)
    return locked


@torch.inference_mode()
def check_online(scorer,examples,predictions):
    records = []
    for index,state in examples:
        s = {k:v.to(scorer.bank.device) if torch.is_tensor(v) else v for k,v in state.items()}
        order = s.pop('order')
        eager = scorer.eager(s,order)
        online = scorer(s,order)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        again = scorer(s,order)
        accept = again >= .90
        elapsed = time.perf_counter_ns()-start
        offline = float(predictions[index])
        assert online == again and abs(eager-online) < 2e-6 and abs(offline-online) < 2e-5
        assert (eager>=.90) == accept == (offline>=.90)
        records.append(dict(index=index,offline=offline,online=online,eager=eager,accept=accept,ns=elapsed))
    return records


def screen(name,sets,bank,special,shared,examples):
    dest = OUT/'screen'/f'{name}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    curve = fit(name,SEEDS[0],sets,bank)
    net = load_net(name,SEEDS[0],bank.device)
    rows,x = shared
    assert all(r['role']=='selection' for r in rows)
    metrics = evaluate(net,bank,x,[r['group'] for r in rows])
    predictions = predict(net,bank,x).sigmoid().cpu().tolist()
    checks = check_online(Scorer(net,bank,special),examples,predictions)
    info = dict(name=name,seed=SEEDS[0],best=curve['best'],parameters=curve['parameters'],
                wall_ns=sum(r['ns'] for r in checks),timed=len(checks),events=len(rows),
                online_max_error=max(abs(r['offline']-r['online']) for r in checks),**metrics)
    atomic_json(dest.with_name(name+'_checks.json'),checks)
    atomic_json(dest,info)
    return info


def choose(sets,bank,special,rows,values,examples):
    from experiments.context_foundation.common import utc
    dest = OUT/'selection.json'
    if dest.exists():
        return json.loads(dest.read_text())
    # The common cases are collected selection-first. Keep calibration out of all ranking.
    ix = [i for i,r in enumerate(rows) if r['role']=='selection']
    assert ix == list(range(len(ix))) and max(i for i,_ in examples) < len(ix)
    x = select(values,torch.tensor(ix),bank.device)
    x['f'] = torch.tensor([rows[i]['f'] for i in ix],device=bank.device)
    shared = (rows[:len(ix)],x)
    results = {}
    def include(name):
        results[name] = screen(name,sets,bank,special,shared,examples)
    for name in VARIANTS:
        include(name)
    winner = rank_candidates(results,VARIANTS)
    if winner in ('S_D','S_E'):
        for k in ('0','1'):
            include(winner+k)
    options = subset(winner) if winner != 'S_A' else list(VARIANTS[1:])
    control = rank_candidates(results,options)
    info = dict(at=utc(),winner=winner,control=control,eligible=options,
                simplest='p' if winner=='S_A' else control,screen=results,
                seeds=list(SEEDS),primary=SEEDS[0],criterion='source-mean soft BCE on selection B_9 states',
                selection_groups=len(set(r['group'] for r in shared[0])),n=len(ix))
    atomic_json(dest,info)
    progress('chosen',winner=winner,control=control)
    return info


def entries(choice):
    return ([(name,SEEDS[0]) for name in choice['screen']] +
            [(choice[k],seed) for seed in SEEDS[1:] for k in ('winner','control')])


def formal(choice):
    pairs = [(choice[role],seed) for seed in SEEDS for role in ('winner','control')]
    if ('S_C',SEEDS[0]) not in pairs:
        pairs.append(('S_C',SEEDS[0]))
    return pairs


def predictions(choice,bank,special,rows,features,policy,examples):
    from .common import write_gzip
    x = {k:v.to(bank.device) for k,v in features.items()}
    f = torch.tensor([r['f'] for r in rows],device=bank.device)
    copies = [dict(r,students={},losses={}) for r in rows]
    checks = {}
    for name,seed in entries(choice):
        label = key(name,seed)
        net = load_net(name,seed,bank.device)
        a = predict(net,bank,x)
        scores = a.sigmoid().cpu().tolist()
        losses = F.binary_cross_entropy_with_logits(a,f,reduction='none').cpu().tolist()
        if examples:
            checks[label] = check_online(Scorer(net,bank,special),examples,scores)
        for r,v,loss in zip(copies,scores,losses):
            r['students'][label] = v
            r['losses'][label] = loss
    if checks:
        atomic_json(OUT/'online_checks.json',checks)
    write_gzip(OUT/f'{policy}_predictions.jsonl.gz',copies)
    return copies
