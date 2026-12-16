"""Balanced adjacent measurements. Never concatenate partial timing sessions."""
import json
import os
import time
import torch
from experiments.local_score.timing import rotate,read_inputs
from experiments.fixed_candidate.finish import timing_differences
from experiments.threshold_eval.common import gpu_observation
from .common import (PANEL,PILOT,OUT,LAST,A,B,K2,atomic_json,generate,inputs,portable,
                     progress,read_jsonl,utc,write_gzip)
from .student import scorer
from .head import SEEDS


def names_for(primary,index,rep):
    return rotate([primary,B,'M128',A,K2],index,rep)


def observe(methods,i,rep):
    return dict(part=methods,index=i,rep=rep,**gpu_observation())


@torch.inference_mode()
def modules(engine,fn,primary,pool,observations,folder):
    routes = {B:'q','M128':'M128',primary:fn}
    ref = {r['state_id']:r['M128']['score'] for r in read_jsonl(LAST/'events.jsonl.gz')}
    records = []
    def measure(name,state,order):
        route = routes[name]
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        value = engine.score(state,route,order)
        accepted = value >= .9
        dt = time.perf_counter_ns()-start
        return dt,value,accepted

    # All real state shapes and the CUDA graphs are warmed before measurement.
    warmed,expected = set(),{}
    for t in PANEL:
        states = read_inputs(inputs(t))
        assert len(states)==len(pool.get(t,[]))
        for (s,rank),e in zip(states,pool.get(t,[])):
            order = rank[0]
            shape = s['history_mask'].numel()
            if shape not in warmed:
                for _ in range(5):
                    for name in routes:
                        measure(name,s,order)
                warmed.add(shape)
            expected[e['state_id']] = {B:e['q'],'M128':ref[e['state_id']],primary:fn.eager(s,order)}
    assert len(expected)==1281
    calls = engine.call_count()
    for rep in range(5):
        for i,t in enumerate(PANEL):
            if i%40==0:
                observations.append(observe('score',i,rep))
            states = read_inputs(inputs(t))
            for j,((s,rank),e) in enumerate(zip(states,pool.get(t,[]))):
                order = rotate(list(routes),i+j,rep)
                values = {k:measure(k,s,rank[0]) for k in order}
                for name,(_,v,action) in values.items():
                    want = expected[e['state_id']][name]
                    assert abs(v-want)<2e-6 and action == (want>=.9),(name,e['state_id'],v,want)
                records.append(dict(task_id=t,rep=rep,state_id=e['state_id'],order=order,
                                    ns={k:v[0] for k,v in values.items()},
                                    scores={k:v[1] for k,v in values.items()}))
        progress('module_timing',repetition=rep+1,calls=len(records))
    assert engine.call_count()-calls == len(records) == 1281*5
    write_gzip(folder/'scoring.jsonl.gz',records)


def size(module):
    return dict(parameters=sum(p.numel() for p in module.parameters()),
                bytes=sum(p.numel()*p.element_size() for p in module.parameters()),
                buffers=sum(p.numel()*p.element_size() for p in module.buffers()))


def benchmark(engine,cases,controls,pool,session,commit):
    plan = json.loads((OUT/'generation_plan.json').read_text())
    primary = plan['primary']
    controls[primary] = portable(primary)
    fn = scorer(engine,plan['targets'][primary]['name'],SEEDS[0])
    routes = {primary:fn,B:'q',A:'p',K2:'p','M128':'M128'}
    info = dict(primary=primary,started=utc(),pid=os.getpid(),execution_commit=commit,
                session=session.name,initial=gpu_observation(),model=size(engine.model),
                old_head=size(engine.head.head),student=size(fn.net),embedding_shared=True,
                configurations=list(routes),repetitions=5,cases=len(PANEL))
    atomic_json(session/'start.json',info)
    observations = []
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    modules(engine,fn,primary,pool,observations,session)
    info.update(graph_shapes=sorted(fn.graphs),allocated_before_warm=before,
                allocated_after_warm=torch.cuda.memory_allocated(),
                module_peak_bytes=torch.cuda.max_memory_allocated(),
                graph_input_bytes=sum(sum(t.numel()*t.element_size() for t in static.values())+
                                      y.element_size() for _,static,y,_ in fn.graphs.values()))

    def one(name,t):
        row = generate(engine,cases[t],name,commit,routes[name],trace=False,timestamps=True)
        expected = controls[name][t]
        assert not timing_differences(row,expected),(name,t,timing_differences(row,expected))
        assert row['scores']==expected['scores'] and row['J']==0
        assert row['head_calls']==(row['scores'] if name==B else 0)
        return {k:row[k] for k in ('generation_sec','started_unix_ns','ended_unix_ns',
            'forward_count','J','head_calls','local_calls','scores','accepts','expand_count','delete_count')}

    for i,t in enumerate(PILOT):
        for name in names_for(primary,i,0):
            one(name,t)
    info['generation_started'] = utc()
    records = []
    torch.cuda.reset_peak_memory_stats()
    with (session/'generation.jsonl').open('w') as out:
        for rep in range(5):
            for i,t in enumerate(PANEL):
                if i%20==0:
                    observations.append(observe('generation',i,rep))
                order = names_for(primary,i,rep)
                batch = {name:one(name,t) for name in order}
                record = dict(task_id=t,index=i,rep=rep,order=order,measurements=batch)
                records.append(record)
                print(json.dumps(record),file=out,flush=True)
                if (i+1)%25==0 or i+1==len(PANEL):
                    progress('generation_timing',repetition=rep+1,done=i+1,total=len(PANEL))
            subset = records[-len(PANEL):]
            assert sum(r['measurements'][B]['scores'] for r in subset)==1281
            assert sum(r['measurements'][B]['forward_count'] for r in subset)==1395
    observations.append(observe('end',len(PANEL),4))
    info.update(finished=utc(),final=gpu_observation(),generation_peak_bytes=torch.cuda.max_memory_allocated(),
                generation_reserved_bytes=torch.cuda.max_memory_reserved(),batches=len(records))
    assert len(records)==820
    write_gzip(session/'timing.jsonl.gz',records)
    write_gzip(session/'load.jsonl.gz',observations)
    for f in ('timing.jsonl.gz','scoring.jsonl.gz','load.jsonl.gz'):
        (OUT/f).write_bytes((session/f).read_bytes())
    atomic_json(OUT/'timing_window.json',info)
