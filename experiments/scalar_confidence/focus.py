"""Post-timing readback of the exact B state at the first action discrepancy.

No trajectory is generated here. The diagnostic nfe is reported separately from
any autonomous generation, and a student never consumes a diagnostic feature.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
import sys
import torch
from experiments.context_foundation.adapter import history_mask,distribution,inverse_cdf,uniform
from experiments.fixed_candidate import candidate_timing_quality as archive
from experiments.fixed_candidate.candidate_timing_forks import checked_snapshot
from experiments.threshold_eval.common import gpu_observation
from experiments.local_score import run as previous
from .common import OUT,LOCAL,LAST,B,F,atomic_json,read_jsonl,write_gzip,fixed,utc
from .run import available
from .teacher import ARCHIVE,identify
from .decoder import Engine


def same_prefix(base,teacher,e):
    step,slot = e['round'],e['slot']
    if len(teacher)<=step:
        return None
    for left,right in zip(base[:step],teacher[:step]):
        if any(left[k]!=right[k] for k in ('submitted','expand','delete','dynamic_length')):
            return None
    left,right = base[step],teacher[step]
    if left['selected']!=right['selected']:
        return None
    def prefix(t):
        return [(v['slot'],v['final'],v.get('committed')) for v in t['events'] if v['slot']<slot]
    if prefix(left)!=prefix(right):
        return None
    action = next(v for v in right['events'] if v['slot']==slot)
    assert action['key']==e['key'] and action['raw']==e['candidate']
    assert action['position']==e['target'] and action['mode']=='fixed_score'
    return action['candidate_probability']


def focus_events():
    plan = json.loads((OUT/'generation_plan.json').read_text())
    base = {r['task_id']:r['trace'] for r in read_jsonl(LAST/'b_actions.jsonl.gz')}
    teacher = {r['task_id']:r['trace'] for r in read_jsonl(OUT/'actions_Teacher.jsonl.gz')}
    pool = {r['state_id']:r for r in read_jsonl(archive.OUT/'candidate_pool.jsonl.gz')}
    events,records = {},[]
    for name in [F,*plan['targets']]:
        if name!=F and plan['targets'][name].get('reuse'):
            continue
        for r in read_jsonl(OUT/f'divergence_{name}.jsonl.gz'):
            if not r['focus']:
                continue
            t = r['task_id']
            sid = r['first']['state_id']
            e = pool[sid]
            assert e['case']==t and all(e[k]==r['first'][k] for k in
                ('slot','key','chain_prefix','candidate','target','round','p','q'))
            events[sid]=e
            prior = same_prefix(base[t],teacher[t],e)
            if name==F:
                assert r['first']['score']==prior
            records.append(dict(config=name,full_teacher_same_state=prior,**r))
    return events,records


def restore(engine,case,e):
    archive.LOCAL = ARCHIVE.parent
    snap = checked_snapshot(e)
    device = engine.device
    pos,chains,selected,tokens,states,x = [snap[k].to(device) for k in
                                          ('pos','chains','selected','tokens','states','x')]
    q = torch.tensor([[e['slot']]],device=device)
    hm = history_mask(pos,chains,selected,states,q)
    hm &= torch.arange(pos.shape[1],device=device)[None,None,:] > snap['memory_floor']
    real = len(case['prefix_ids'])+snap['dynamic']+len(case['suffix_ids'])
    active = torch.arange(x.shape[1],device=device)[None,:]<real
    times = (active.long().cumsum(1)-1).masked_fill(~active,1)
    assert x[0,e['target']]==engine.tokenizer.mask_id and e['target']<real<=x.shape[1]
    s = dict(x0=x,attention=active[:,None,:,None]&active[:,None,None,:],time_ids=times,
        expand_masked=(real==x.shape[1] or snap['expansion_budget']==0),old_hidden=snap['old_hidden'].to(device),
        position_ids=pos,chain_ids=chains,selected_mask=selected,query_indices=q,token_ids=tokens,
        token_state=states,history_mask=hm,case=e['case'],round_index=e['round'],key=e['key'],
        base_candidate=e['candidate'],old_logits=snap['old_all'][:,e['slot']:e['slot']+1].to(device))
    y = int(inverse_cdf(distribution(s['old_logits'][0,0]),uniform(e['key'])))
    assert y==e['candidate']
    identity = identify(s,engine.score(s,'q',None))
    assert all(e[k]==v for k,v in identity.items())
    return s


@torch.inference_mode()
def check_states(engine,cases,events):
    dest = LOCAL/'focus_scores.json'
    values = json.loads(dest.read_text()) if dest.exists() else {}
    start = engine.nfe
    for sid,e in events.items():
        if sid in values:
            continue
        s = restore(engine,cases[e['case']],e)
        nfe = engine.nfe
        v = engine.teacher(s)
        assert engine.nfe==nfe+1 and 0<=v<=1
        values[sid]=v
        atomic_json(dest,values)
    assert values.keys()==events.keys()
    return values,engine.nfe-start


def report(records,values):
    for r in records:
        e = r['first']
        score = values[e['state_id']]
        if r['full_teacher_same_state'] is not None:
            assert score==r['full_teacher_same_state']
        r['f']=score
        # At the first divergence the direction encodes the deployed action,
        # including the locked, lower thresholds of P_match and Q_match.
        accepted = e['direction']=='extra_accept'
        r['error']='agree' if accepted==(score>=.9) else (
            'wrong_accept' if accepted else 'wrong_defer')
    write_gzip(OUT/'focus.jsonl.gz',records)
    result = {}
    for name in sorted(set(r['config'] for r in records)):
        group = [r for r in records if r['config']==name]
        result[name]={}
        for label,items in [('rescue',[r for r in group if r['delta_pass']>0]),
                            ('regress',[r for r in group if r['delta_pass']<0]),
                            ('slow',[r for r in group if r['delta_R']>=3])]:
            result[name][label] = dict(n=len(items),extra_accept=sum(
                r['first']['direction']=='extra_accept' for r in items),
                error=Counter(r['error'] for r in items),delta_R=sum(r['delta_R'] for r in items))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summarize',action='store_true',help='Reuse the exported diagnostic scores on CPU')
    args = parser.parse_args()
    assert (OUT/'timing_window.json').exists() and (OUT/'verification.json').exists()
    events,records = focus_events()
    if args.summarize:
        env = json.loads((OUT/'focus_summary.json').read_text())
        values = {}
        for r in read_jsonl(OUT/'focus.jsonl.gz'):
            assert values.setdefault(r['first']['state_id'],r['f'])==r['f']
        assert values.keys()==events.keys() and len(records)==env['records']
        env['summaries'] = report(records,values)
        atomic_json(OUT/'focus_summary.json',env)
        print('summarized',len(records),'records from',len(values),'stored teacher scores')
        return
    if (OUT/'focus_summary.json').exists():
        return
    dest = LOCAL/f'focus-{os.getpid()}'
    dest.mkdir(exist_ok=True)
    previous.LOCAL,previous.OUT = LOCAL,OUT
    initial = available()
    ref,cases = previous.load(dest)
    ref.hook.remove()
    fixed.OUT,fixed.LOCAL = OUT,LOCAL
    engine = Engine(ref.model,ref.tokenizer,ref.head,ref.special)
    engine.head.eval().requires_grad_(False)
    try:
        values,nfe = check_states(engine,cases,events)
        stats = report(records,values)
        env = json.loads((dest/'environment.json').read_text())
        env.update(command=sys.orig_argv,initial=initial,finished=utc(),final=gpu_observation(),
                   new_diagnostic_forwards=nfe,total_unique_states=len(values),records=len(records),
                   verified_same_prefix=sum(r['full_teacher_same_state'] is not None for r in records),
                   summaries=stats)
        atomic_json(OUT/'focus_summary.json',env)
        print('matched first decisions',len(values),'paired records',len(records),'new calls',nfe)
    finally:
        engine.hook.remove()


if __name__=='__main__':
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
