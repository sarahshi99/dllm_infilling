"""Evaluate the locked single-line student under the official multi-line case keys."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.context_foundation.common import REPO, SNAPSHOT, PREPARED, read_jsonl, atomic_json, utc
from experiments.fixed_candidate.candidate_timing_quality import write_gzip
from experiments.k4_batch_common import population, ROOT, EVALUATOR

OUT = REPO/'analysis_outputs/dreamon_scalar_multiline_20261217_v1'
LOCAL = OUT/'local'
OLD = REPO/'analysis_outputs/dreamon_scalar_confidence_20261216_v1'
WEIGHTS = Path('/home/shx/.codex/worktrees/dreamon-scalar-confidence-20261216-v1/dllm_infilling')/OLD.relative_to(REPO)/'local/weights/S_D_20261216'
HISTORY = 'cf33d33ae9557f2f4327e7e28160aa2c593dff1b:analysis_outputs/dreamon_multiline_threshold_20261111_v1/'
BASELINES = {'global_k1_nohead_off':'K1', 'global_k2_nohead_090':'K2_9',
             'global_k4_nohead_090':'A_9', 'global_k4_trained_090':'C_9'}
targets = ['S_D', 'B_9', 'M128']


def length(tid):
    first, last = tid.split('/')[-1].split('_')
    return int(last[1:]) - int(first[1:]) + 1


def bucket(n):
    return '1' if n == 1 else '2-3' if n <= 3 else '4-7' if n <= 7 else '8+'


def rotate(i, rep):
    j = (i+rep) % len(targets)
    return targets[j:]+targets[:j]


def lookup(index, tid, output):
    return index.get((tid,output))


def original_file(name):
    return subprocess.check_output(['git','show',HISTORY+name],cwd=REPO)


def training_source():
    import sqlite3
    from transformers import AutoTokenizer
    from .split import H1
    from experiments.dreamon_singleline_adapter import ensure_modeling_rope_utils_available
    ensure_modeling_rope_utils_available()
    tok = AutoTokenizer.from_pretrained(SNAPSHOT, trust_remote_code=True, local_files_only=True)
    # Join retained scalar samples back to the H1 queue, not just the aspirational spec.
    bank = {r['state_id']:r for r in read_jsonl(OLD/'bank_keys.jsonl.gz') if 'excluded' not in r}
    spans = Counter()
    with sqlite3.connect(f'file:{H1}/queue.sqlite?mode=ro&immutable=1',uri=True) as db:
        for value, in db.execute("SELECT value FROM rows NOT INDEXED WHERE kind='state'"):
            r = json.loads(value)
            if r['state_id'] not in bank:
                continue
            item = bank.pop(r['state_id'])
            assert all(r[k]==item[k] for k in ('group','arm','split','shard','offset','sampling_key'))
            assert r['span']=='single' and r['hole_end_line']-r['hole_start_line']==1
            spans[item['role']] += 1
    assert not bank and spans == json.loads((OLD/'bank.json').read_text())['states']
    # Distinguish the older KL/full bank. Reconstruct its line counts only for
    # records contributing training transitions. Each middle ends in a newline.
    legacy = PREPARED.parent.parent/'transition_bank.sqlite'
    with sqlite3.connect(f'file:{legacy}?mode=ro&immutable=1',uri=True) as db:
        used = dict(db.execute("SELECT record_id,count(*) FROM samples WHERE split='train' GROUP BY record_id"))
    counts, samples = Counter(), Counter()
    with gzip.open(PREPARED,'rt') as f:
        for line in f:
            if '"external_test"' in line:
                continue
            r = json.loads(line)
            if r['record_id'] in used:
                assert r['split']=='train'
                text = tok.decode(r['middle_ids'], clean_up_tokenization_spaces=False)
                assert text.endswith('\n')
                key = 'single' if text.count('\n')==1 else 'crossline'
                counts[key]+=1
                samples[key]+=used.pop(r['record_id'])
    assert not used
    return dict(scalar_single=spans,scalar_crossline=0,old_KL_train_records=counts,
                old_KL_train_transitions=samples)


def prepare():
    LOCAL.mkdir(parents=True, exist_ok=True)
    spec = json.loads(original_file('run_spec.json'))
    single = json.loads((REPO/'analysis_outputs/dreamon_fixed_candidate_20261201_v1/protocol.json').read_text())
    for k in ('model','snapshot','head','head_dtype','model_dtype','head_lambda','protocol','seed','sampler'):
        assert spec[k]==single[k], k
    rev = subprocess.check_output(['git','rev-parse','HEAD'],cwd=EVALUATOR,text=True).strip()
    assert rev.startswith('88062ff')
    cases = population('multi-line')
    assert cases==list(read_jsonl(ROOT/'multi-line_contexts.jsonl.gz'))
    assert sorted(r['task_id'] for r in cases)==spec['cases']
    for tid,meta in spec['case_metadata'].items():
        assert length(tid)==meta['hole_span_lines'] and bucket(length(tid))==meta['span_bucket']
    panel = spec['timing_cases']
    assert len(panel)==len({t.split('/')[2] for t in panel})==164 and sum(length(t)>1 for t in panel)==127
    choice = json.loads((OLD/'selection.json').read_text())
    curve = json.loads((WEIGHTS/'curve.json').read_text())
    assert (choice['winner'],choice['primary'],curve['best'])==('S_D',20261216,4)
    assert curve==json.loads((OLD/'curves/S_D_20261216.json').read_text())
    assert (WEIGHTS/'epoch-4.pt').is_file()
    audit = training_source()
    print(audit,flush=True)
    controls = {k:[] for k in BASELINES.values()}
    for line in gzip.decompress(original_file('per_case.jsonl.gz')).splitlines():
        r = json.loads(line)
        if r['config'] not in BASELINES:
            continue
        name = BASELINES[r['config']]
        assert r['official_evaluation']['task_id']==r['task_id'] and r['passed']==r['official_evaluation']['passed']
        assert r['seed']==42 and r['order']=='global' and r['threshold']==(None if name=='K1' else .9)
        assert r['hole_span_lines']==length(r['task_id'])
        row = {k:r[k] for k in ('task_id','base_task_id','passed','official_evaluation','output','completion_token_ids',
               'normal_submissions_histogram','forward_count','expand_count','delete_count','head_calls','stop_reason','execution_commit')}
        controls[name].append(dict(row,config=name,J=0))
    for name,rows in controls.items():
        assert sorted(r['task_id'] for r in rows)==spec['cases']
        write_gzip(OUT/f'{name}.jsonl.gz',rows)
    summary = {k:dict(passed=sum(v['passed'] for v in g),R=sum(v['forward_count'] for v in g)) for k,g in controls.items()}
    assert [summary[k]['passed'] for k in BASELINES.values()]==[3418,3399,3391,3403]
    info = dict(at=utc(),history=HISTORY,model=spec['model'],protocol=spec['protocol'],seed=42,
                evaluator=rev,head=spec['head'],student=str(WEIGHTS/'epoch-4.pt'),training=audit,
                panel=panel,smoke=spec['smoke_cases'][::4],controls=summary,
                spans=Counter(bucket(length(t)) for t in spec['cases']))
    atomic_json(OUT/'inputs.json',info)
    print(summary,info['spans'],flush=True)


def report(phase, **values):
    status = dict(at=utc(), pid=os.getpid(), phase=phase, **values)
    atomic_json(LOCAL/'progress.json',status)
    print(json.dumps(status),flush=True)


def wait_gpu():
    from experiments.threshold_eval.common import gpu_observation
    ready = 0
    while True:
        obs = gpu_observation()
        assert len(obs['devices'])==1 and os.environ['CUDA_VISIBLE_DEVICES']=='0', obs
        i, device, _, total, used, _ = map(str.strip, obs['devices'][0].split(','))
        assert i=='0' and device=='GPU-c55d478c-6944-066f-7e9a-8af248e4f6f1'
        free = int(total)-int(used)
        with (LOCAL/'gpu.jsonl').open('a') as f:
            print(json.dumps(obs),file=f)
        # A job replacement can briefly expose enough memory during a handover.
        ready = ready+1 if free >= 20*1024 else 0
        if ready == 3:
            return obs
        report('waiting_for_memory',free_MiB=free,required_MiB=20*1024,consecutive=ready)
        time.sleep(15 if ready else 30)


def load(info):
    import torch
    from experiments.threshold_eval import runner
    from experiments.threshold_eval.common import spec
    from .decoder import Engine
    from .head import Scorer, Scalar

    frozen = spec()
    assert all(info[k]==frozen[k] for k in ('model','protocol','head','seed'))
    runner.SHARED = LOCAL
    ref = runner.load_engine(True)
    ref.hook.remove()
    e = Engine(ref.model,ref.tokenizer,ref.head,ref.special)
    e.head.eval().requires_grad_(False)
    net = Scalar('S_D')
    checkpoint = torch.load(info['student'],weights_only=True,map_location='cpu')
    assert checkpoint['metrics']==json.loads((OLD/'curves/S_D_20261216.json').read_text())['curve'][4]
    net.load_state_dict(checkpoint['model'])
    net.to(e.device).eval().requires_grad_(False)
    student = Scorer(net,e.model.get_input_embeddings().weight.detach(),
                     torch.tensor(sorted(e.special),device=e.device))
    return e, {'S_D':student, 'B_9':'q', 'M128':'M128', 'A_9':'p'}


def panel_timing(info, decode, db):
    from experiments.threshold_eval.common import gpu_observation
    import torch
    if (OUT/'timing.jsonl.gz').exists():
        return
    panel = info['panel']
    refs = {(r['task_id'],r['config']):r for r in db.rows('quality') if r['task_id'] in panel}
    assert len(refs)==164*3
    records, observations = [], []
    for i,t in enumerate(info['smoke']):
        for name in rotate(i,0):
            decode(t,name,False)
    torch.cuda.reset_peak_memory_stats()
    for rep in range(3):
        for i,t in enumerate(panel):
            if i%20==0:
                observations.append(gpu_observation())
                report('timing',rep=rep,done=i)
            order = rotate(i,rep)
            for name in order:
                r = decode(t,name,False)
                ref = refs[t,name]
                for k in ('completion_token_ids','scores','head_calls','accepts','J','forward_count',
                          'delete_count','expand_count','stop_reason','local_calls'):
                    assert r[k]==ref[k], (t,name,k)
                records.append(dict(rep=rep,index=i,pid=os.getpid(),**{k:r[k] for k in (
                    'config','task_id','generation_sec','started_unix_ns','ended_unix_ns',
                    'forward_count','scores','head_calls','J')}))
    observations.append(gpu_observation())
    atomic_json(OUT/'timing_environment.json',dict(pid=os.getpid(),observations=observations,
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
    write_gzip(OUT/'timing.jsonl.gz',records)


def evaluate():
    from experiments.fixed_candidate import run as fixed
    from experiments.threshold_eval.common import gpu_observation
    import random

    info = json.loads((OUT/'inputs.json').read_text())
    if (OUT/'complete.json').exists():
        return report('already_complete')
    fixed.LOCAL, fixed.OUT = LOCAL, OUT
    db = fixed.Store()
    cases = {r['task_id']:r for r in population('multi-line')}
    base = {name:{r['task_id']:r for r in read_jsonl(OUT/f'{name}.jsonl.gz')} for name in BASELINES.values()}
    assert all(rows.keys()==cases.keys() for rows in base.values())
    verdicts = {}
    for name,rows in base.items():
        for tid,r in rows.items():
            key = (tid,r['output'])
            if key in verdicts and verdicts[key][1]['passed']!=r['passed']:
                verdicts[key] = ('conflict',r)
            else:
                verdicts.setdefault(key,(name,r))
    controls = {r['id']:r for r in fixed.configs()}
    commit = fixed.version()
    initial = wait_gpu()
    report('loading',commit=commit)
    engine,routes = load(info)
    atomic_json(LOCAL/f'environment_{os.getpid()}.json',dict(commit=commit,initial=initial,
                argv=sys.orig_argv,at=utc(),gpu=gpu_observation()))
    for case in cases.values():
        case['prefix_ids'] = engine.tokenizer.encode(case['prompt'],add_bos=True,add_eos=False)
        case['suffix_ids'] = engine.tokenizer.encode(case['suffix'],add_bos=False,add_eos=True)
        assert len(case['prefix_ids'])+64+len(case['suffix_ids'])<=2048

    def decode(tid,name,trace):
        cfg = controls.get(name,dict(controls['B_9'],id=name))
        v = fixed.generate(engine,cases[tid],cfg,trace=trace,execution_commit=commit,
                           timestamps=True,route=routes[name])
        assert v['J']==0 and v['total_nfe']==v['forward_count']
        assert v['head_calls']==(v['scores'] if name=='B_9' else 0)
        assert v['local_calls']==(v['scores'] if name=='M128' else 0)
        if trace:
            events = [a for turn in v.pop('action_trace') for a in turn['events']]
            assert all(a['final']==a['raw'] for a in events)
            scored = [a for a in events if a['mode']=='fixed_score']
            assert len(scored)==v['scores'] and sum(a['committed'] for a in scored)==v['accepts']
            assert all(a['committed']==(a['candidate_probability']>=.90) for a in scored)
            v['decisions'] = [[a['key'][3],a['position'],a['slot'],a['raw'],len(a['visible_slots']),
                               a['candidate_probability'],a['committed']] for a in scored]
        return v

    for tid in info['smoke']:
        a = decode(tid,'A_9',True)
        for k in ('forward_count','completion_token_ids','output','expand_count','delete_count'):
            assert a[k]==base['A_9'][tid][k],(tid,k)
    report('smoke_passed',anchors=info['smoke'])
    panel = info['panel']
    rest = sorted(set(cases)-set(panel))
    random.Random(20261217).shuffle(rest)
    order = panel+sorted(rest,key=lambda t:length(t)==1)
    assert len(order)==len(set(order))==5815
    total = Counter()
    for i,tid in enumerate(order):
        for name in rotate(i,0):
            if not db.has('quality',name,tid):
                v = decode(tid,name,True)
                match = lookup(verdicts,tid,v['output'])
                if match and match[0]!='conflict':
                    v.update({k:match[1][k] for k in ('passed','official_evaluation')},source=match[0])
                else:
                    evaluated = db.score(cases[tid],v)
                    v.update(evaluated,source='cache' if evaluated['score_reused'] else 'official')
                assert v['official_evaluation']['task_id']==tid
                db.put('quality',v)
            total[name]+=1
        if i<4 or (i+1)%25==0 or i+1 in (164,4819,5815):
            report('quality',cases=i+1,total=5815,latest=tid)
            with (LOCAL/'gpu.jsonl').open('a') as log:
                print(json.dumps(gpu_observation()),file=log)
        if i+1==len(panel):
            panel_timing(info,decode,db)

    for name in targets:
        rows = [json.loads(p) for p, in db.db.execute(
            "SELECT payload FROM results WHERE kind='quality' AND config=? ORDER BY case_id",(name,))]
        assert sorted(cases)==[r['task_id'] for r in rows]
        write_gzip(OUT/f'decisions_{name}.jsonl.gz',
                   (dict(task_id=r['task_id'],decisions=r.pop('decisions')) for r in rows))
        write_gzip(OUT/f'{name}.jsonl.gz',rows)
    engine.hook.remove()
    db.db.close()
    atomic_json(OUT/'complete.json',dict(at=utc(),counts=total,pid=os.getpid(),commit=commit))
    report('complete',counts=total)


if __name__=='__main__':
    {'prepare':prepare, 'run':evaluate}[sys.argv[1]]()
