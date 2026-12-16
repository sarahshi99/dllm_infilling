"""Ordered, resumable sequence from the technical audit through autonomous decoding."""
import gc
import json
import torch
from .common import (A,B,OUT,LOCAL,atomic_json,read_jsonl,write_gzip,quality,progress,utc)
from .data import prepare
from .head import SEEDS, Scorer
from .public import heldout,collect
from .replay import replay
from .teacher import read_state
from .train import (key, choose, training_sets, fit, formal, predictions, frozen,
                    load_net, calibrate, smoke)


def scorer(engine,name,seed):
    bank = engine.model.get_input_embeddings().weight.detach()
    special = torch.tensor(sorted(engine.special),device=bank.device)
    return Scorer(load_net(name,seed,bank.device),bank,special)


@torch.inference_mode()
def replay_students(engine,choice):
    records = list(read_jsonl(OUT/'teacher_228.jsonl'))
    scorers = {key(name,seed):scorer(engine,name,seed) for name,seed in formal(choice)}
    for e in records:
        state = read_state(e,engine.device)
        for label,fn in scorers.items():
            value = fn(state,state['order'])
            check = fn.eager(state,state['order'])
            assert abs(value-check)<2e-6 and (value>=.9)==(check>=.9)
            e[label] = value
    results,pairs = replay(records,list(scorers))
    write_gzip(OUT/'student_228.jsonl.gz',records)
    write_gzip(OUT/'student_pairs.jsonl.gz',pairs)
    atomic_json(OUT/'student_intervention.json',results)


def learn(engine):
    bank = engine.model.get_input_embeddings().weight.detach()
    assert bank.shape[1] == 3584 and bank.dtype == torch.bfloat16 and frozen(engine)
    special = torch.tensor(sorted(engine.special),device=bank.device)
    rows,data = prepare(engine)
    sets = training_sets(rows,data,engine.device)
    del rows,data
    cases = heldout(engine)
    common,features,examples = collect(engine,cases,'q',special,'common')
    if not (OUT/'smoke.json').exists():
        smoke(engine,sets,bank,special,examples[0][1])
    choice = choose(sets,bank,special,common,features,examples)
    for seed in SEEDS[1:]:
        for role in ('winner','control'):
            fit(choice[role],seed,sets,bank)
    assert frozen(engine)
    del sets
    rows = predictions(choice,bank,special,common,features,'common',examples)
    primary = key(choice['winner'],SEEDS[0])
    scores = [r['students'][primary] for r in rows]
    cal = calibrate(rows,scores)
    dest = OUT/'calibration.json'
    if dest.exists():
        prior = json.loads(dest.read_text())
        assert all(prior[k] == v for k,v in cal.items())
    else:
        atomic_json(dest,dict(cal,at=utc(),primary=primary))
    progress('calibration_locked',**cal)
    del rows,common,features,examples
    fn = scorer(engine,choice['winner'],SEEDS[0])
    own,features,_ = collect(engine,cases,fn,special,'own')
    results = predictions(choice,bank,special,own,features,'own',[])
    delta = max(abs(r['action_score']-r['students'][primary]) for r in results)
    assert delta < 2e-5 and all(r['accept']==(r['students'][primary]>=.9) for r in results)
    atomic_json(OUT/'self_score_check.json',dict(max_abs=delta,actions_equal=len(results)))
    replay_students(engine,choice)
    assert frozen(engine)
    return choice,cal


def run_student(engine,cases,controls,db,commit):
    assert json.loads((OUT/'decision.json').read_text())['decision']=='TRAIN'
    dest = OUT/'generation_plan.json'
    if not dest.exists():
        choice,cal = learn(engine)
        # Only locked OpenCoder choices flow to the HumanEval runner.
        targets = {key(n,s):dict(name=n,seed=s,cutoff=.9) for n,s in formal(choice)}
        for label,field,ref in [('P_match','p',A),('Q_match','q',B)]:
            cutoff = cal[field]['threshold']
            targets[label] = dict(name=field,cutoff=cutoff,reuse=ref if cutoff == .9 else None)
        atomic_json(dest,dict(at=utc(),primary=key(choice['winner'],SEEDS[0]),targets=targets))
        gc.collect()
        torch.cuda.empty_cache()
    plan = json.loads(dest.read_text())
    for label,spec in plan['targets'].items():
        if spec.get('reuse'):
            continue
        name = spec['name']
        route = scorer(engine,name,spec['seed']) if 'seed' in spec else name
        progress('independent',label=label,cutoff=spec['cutoff'])
        quality(engine,cases,controls,db,commit,label,route,spec['cutoff'])
        del route
    assert frozen(engine)
    progress('student_quality_complete',configs=len(plan['targets']))
