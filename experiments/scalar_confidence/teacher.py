"""Real six-case smoke, B restoration, paired single action and autonomous teacher."""
import json
from pathlib import Path
import torch
from experiments.context_foundation.adapter import distribution, inverse_cdf, uniform, sample_key
from experiments.context_foundation.common import write_jsonl
from experiments.fixed_candidate.finish import timing_differences
from experiments.local_score.capture import pack
from .common import (OUT, LOCAL, LAST, A, B, F, PILOT, PANEL, PROTOCOL, generate, inputs,
                     atomic_json, read_jsonl, write_gzip, quality, progress, utc)
from .decoder import raw_score
from .replay import panel, replay
from .stats import decision, paired

ARCHIVE = (Path.home()/'.codex/worktrees/dreamon-candidate-timing-quality-20261208-v1'/
           'dllm_infilling/analysis_outputs/dreamon_candidate_timing_quality_20261208_v1/local/snapshots')


def identify(s, q):
    slot = int(s['query_indices'][0,0])
    visible = s['history_mask'][0,0].nonzero().flatten().tolist()
    prefix = [[i,int(s['position_ids'][0,i]),int(s['token_ids'][0,i])] for i in visible]
    target = int(s['position_ids'][0,slot])
    case,step = s['case'],s['round_index']
    assert s['key'] == sample_key(case,step,target)
    assert all(i < slot and pos < target and int(s['token_state'][0,i]) == 1 and
               s['chain_ids'][0,i] == s['chain_ids'][0,slot] for i,pos,_ in prefix)
    return dict(case=case,round=step,slot=slot,chain=int(s['chain_ids'][0,slot]),key=s['key'],
                target=target,chain_prefix=prefix,prior_count=len(visible),candidate=s['base_candidate'],
                p=raw_score(s),q=q,b_accept=q >= .9,state_id=f'B_9:{case}:{step}:{slot}:{target}')


def verify_snapshot(s, event):
    base,hole = event['case'].split('/')[-2:]
    path = ARCHIVE/base/f"{hole}_{event['round']}_{event['slot']}.pt"
    if not path.exists():
        return 'recaptured'
    snap = torch.load(path,map_location='cpu',weights_only=True)
    for k,v in event.items():
        if k not in ('panel','layer'):
            assert json.dumps(snap[k]) == json.dumps(v), (k,event['state_id'])
    for k,field in [('x','x0'),('pos','position_ids'),('old_hidden','old_hidden'),
                    ('states','token_state'),('chains','chain_ids'),('tokens','token_ids'),
                    ('old_all','selected_old_logits'),('selected','selected_mask')]:
        assert torch.equal(snap[k],s[field].cpu()),(k,event['state_id'])
    assert snap['dynamic'] == s['dynamic_length']
    assert (len(snap['x'][0]) == int(s['attention'][0,0,0].sum()) or
            snap['expansion_budget'] == 0) == s['expand_masked']
    return 'snapshot+recapture'


def manual(engine,s,v):
    x = s['x0'].clone()
    hidden = s['old_hidden'].clone()
    saved = engine._hidden
    candidate = int(inverse_cdf(distribution(s['old_logits'][0,0]),uniform(s['key'])))
    assert candidate == s['base_candidate'] and candidate not in engine.special
    slot = int(s['query_indices'][0,0])
    target = int(s['position_ids'][0,slot])
    assert x[0,target] == engine.tokenizer.mask_id
    for i in s['history_mask'][0,0].nonzero().flatten().tolist():
        pos = int(s['position_ids'][0,i])
        assert i < slot and s['chain_ids'][0,i] == s['chain_ids'][0,slot]
        assert int(s['token_ids'][0,i]) not in engine.special
        x[0,pos] = s['token_ids'][0,i]
    assert int((x != s['x0']).sum()) == int(s['history_mask'].sum())
    logits,_ = engine.forward(x,s['attention'],s['time_ids'])
    z = engine.action_mask(logits[0,max(target-1,0)].float(),s['expand_masked'])
    assert float(z.softmax(0)[candidate]) == v
    engine._hidden = saved
    assert torch.equal(hidden,s['old_hidden'])


def capture(engine,cases,controls,pool,db,commit,manifest):
    targets = {r['state_id']:r for r in manifest}
    (LOCAL/'inputs').mkdir(exist_ok=True)
    (LOCAL/'states').mkdir(exist_ok=True)
    historical = {r['task_id']:r['trace'] for r in read_jsonl(LAST/'b_actions.jsonl.gz')}
    order = PILOT + [t for t in PROTOCOL['cases'] if t not in PILOT]
    for i,tid in enumerate(order,1):
        if not db.has('natural',B,tid):
            events, packed, smoke = [],[],[]
            if tid in PILOT:
                raw = generate(engine,cases[tid],'pilot_p',commit,'p')
                assert not timing_differences(raw,controls[A][tid])
                assert raw['head_calls'] == raw['J'] == 0

            def observe(s, ranking, q):
                e = identify(s,q)
                expected = pool[tid][len(events)]
                for k,v in e.items():
                    assert v == expected[k],(e['state_id'],k,v,expected[k])
                if tid in PANEL:
                    packed.append(pack(s,ranking))
                if e['state_id'] in targets:
                    e['source'] = verify_snapshot(s,targets[e['state_id']])
                    keep = pack(s,ranking)
                    keep.update({k:s[k].to('cpu',copy=True) for k in ('x0','time_ids','attention')})
                    keep.update(expand_masked=s['expand_masked'])
                    torch.save(keep,LOCAL/'states'/(e['state_id'].replace('/','_')+'.pt'))
                if tid in PILOT:
                    before = s['x0'].clone()
                    hidden = s['old_hidden'].clone()
                    old_hook = engine._hidden
                    f = engine.teacher(s)
                    assert torch.equal(before,s['x0']) and torch.equal(hidden,s['old_hidden'])
                    assert engine._hidden is old_hook
                    manual(engine,s,f)
                    smoke.append(dict(e,fresh=f))
                events.append(e)

            r = generate(engine,cases[tid],B,commit,'q',observe=observe)
            assert not timing_differences(r,controls[B][tid]),tid
            assert json.loads(json.dumps(r['action_trace'])) == historical[tid],tid
            assert r['scores'] == r['head_calls'] == len(events) == len(pool.get(tid,[]))
            assert r['J'] == 2*len(smoke)
            if tid in PANEL:
                torch.save(packed,inputs(tid))
            if tid in PILOT:
                smoke_row = dict(task_id=tid,config=B,checks=smoke,raw_R=raw['forward_count'],
                    B_R=r['forward_count'],diagnostic_forwards=r['J'],p_restored=True,q_restored=True)
                if not db.has('smoke',B,tid):
                    db.put('smoke',smoke_row)
            db.put('natural',dict(task_id=tid,config=B,events=events,R=r['forward_count'],
                                  passed=controls[B][tid]['passed'],scores=r['scores'],accepts=r['accepts']))
        if i <= 6 or i % 25 == 0 or i == len(order):
            progress('restore_B',case=tid,done=i,total=len(order))
        if i == 6:
            smoke = db.rows('smoke')
            assert len(smoke) == 6 and sum(len(r['checks']) for r in smoke) > 0
            atomic_json(OUT/'pilot.json',smoke)
    rows = db.rows('natural')
    all_events = [e for r in rows for e in r['events']]
    totals = {k:sum(r[k] for r in rows) for k in ('passed','R','scores','accepts')}
    totals.update(defers=totals['scores']-totals['accepts'],cases=len(rows),
                  snapshots=sum(e.get('source') == 'snapshot+recapture' for e in all_events),
                  checked_states=sum('source' in e for e in all_events),
                  panel_R=sum(r['R'] for r in rows if r['task_id'] in PANEL),
                  panel_calls=sum(r['scores'] for r in rows if r['task_id'] in PANEL))
    assert [totals[k] for k in ('passed','R','scores','accepts','defers','cases',
        'checked_states','panel_R','panel_calls')] == [955,6036,6769,3996,2773,1033,228,1395,1281]
    write_gzip(OUT/'restored.jsonl.gz',rows)
    atomic_json(OUT/'restoration.json',totals)
    progress('restored',**totals)


def read_state(e,device):
    path = LOCAL/'states'/(e['state_id'].replace('/','_')+'.pt')
    s = torch.load(path,map_location=device,weights_only=True)
    s.update(key=e['key'],round_index=e['round'],case=e['case'])
    return s


@torch.inference_mode()
def intervention(engine,manifest,db):
    for e in manifest:
        sid = e['state_id']
        if not db.has('intervention',F,sid):
            s = read_state(e,engine.device)
            assert all(e[k] == v for k,v in identify(s,engine.score(s,'q',None)).items())
            nfe = engine.nfe
            f = engine.teacher(s)
            assert engine.nfe == nfe+1 and 0 <= f <= 1
            db.put('intervention',dict(task_id=sid,config=F,fresh=f))
    values = {r['task_id']:r['fresh'] for r in db.rows('intervention')}
    rows = [dict(e,fresh=values[e['state_id']]) for e in manifest]
    write_jsonl(OUT/'teacher_228.jsonl',rows)
    result,pairs = replay(rows,('p','q','fresh'))
    assert all(v['changes'] == 0 for v in result['q'].values())
    p = result['p']['main']
    assert (p['changes'],p['sum_R'],p['wins'],p['losses']) == (25,28,0,0)
    write_gzip(OUT/'teacher_pairs.jsonl.gz',pairs)
    atomic_json(OUT/'intervention.json',result)
    progress('intervention',**result['fresh']['main'])
    return result['fresh']['main']


def run_teacher(engine,cases,controls,pool,db,commit):
    manifest = panel()
    capture(engine,cases,controls,pool,db,commit,manifest)
    main = intervention(engine,manifest,db)
    full = quality(engine,cases,controls,db,commit,F,'f')
    comparisons = {name:paired(full,controls[name]) for name in (A,B,'M128')}
    choice = decision([comparisons[k]['ci'] for k in (A,B)],main)
    totals = {k:sum(r[k] for r in full.values()) for k in
              ('passed','forward_count','J','total_nfe','scores','accepts','head_calls')}
    assert totals['J'] == totals['scores'] and totals['head_calls'] == 0
    atomic_json(OUT/'decision.json', dict(at=utc(),decision=choice,comparisons=comparisons,
                intervention=main,teacher=totals,verified=True,execution_commit=commit))
    progress(choice,**totals)
