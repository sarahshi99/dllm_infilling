"""Real thresholded OpenCoder states. Only the designated policy controls actions."""
from collections import Counter
import json
from pathlib import Path
import torch

from experiments.context_foundation.common import REPO, stable, sha
from experiments.local_score.capture import pack
from .common import LOCAL, OUT, progress, read_jsonl, atomic_json, write_gzip
from .data import read, save
from .head import FEATURES, online

ARROW = (Path.home()/'.cache/huggingface/datasets/OpenCoder-LLM___opc-sft-stage2'/
         'educational_instruct/0.0.0/7d28f40d579edd7c24402d17d0c7639f991e6f8d/opc-sft-stage2-train.arrow')


def hole(rid,lines):
    options = [(i,i+1) for i in range(1,len(lines)-1) if len(lines[i].split()) >= 2]
    return min(options,key=lambda h:stable(['hole',rid,'single',h]))


def cases(tokenizer):
    from datasets import Dataset
    from experiments.dreamon_markov_head_training import _normalize_record,_canonical_json,_sha256_text
    from analysis.prepare_dreamon_markov_training_data import extract_code_block
    from .split import metadata
    validation = [r for r in read_jsonl(OUT/'groups.jsonl.gz') if r['split'] == 'validation']
    validation.sort(key=lambda r:(r['role'] != 'selection',r['problem_group_id']))
    bounds = {r['record_id']:(r['hole_start_line'],r['hole_end_line'])
              for r in metadata() if r['split'] == 'validation'}
    audit = json.loads((REPO/'analysis_outputs/dreamon_context_foundation_20261015_v1/source_audit.json').read_text())
    assert sha(ARROW) == audit['source']['arrow_sha256']
    ds = Dataset.from_file(str(ARROW))
    index = {v:i for i,v in enumerate(ds['seq_id'])}
    for s in validation:
        row = _normalize_record(ds[index[s['source_seq_id']]])
        rid = _sha256_text(_canonical_json({k:row[k] for k in ('instruction','code','entry_point','testcase')}))
        assert rid == s['record_id']
        pre,code,post = extract_code_block(row['output'],row['code'])
        lines = code.strip('\n').splitlines(keepends=True)
        start,end = hole(rid,lines)
        assert (start,end) == bounds[rid]
        prefix = tokenizer.apply_chat_template([{'role':'user','content':row['instruction']}],
                                               add_generation_prompt=True,tokenize=True)
        prefix += tokenizer.encode(pre+''.join(lines[:start]),add_special_tokens=False)
        suffix = tokenizer.encode(''.join(lines[end:])+post+tokenizer.eos_token,add_special_tokens=False)
        assert len(prefix)+64+len(suffix) <= 1024
        yield dict(group=s['problem_group_id'],case=rid+':single',role=s['role'],
                   prefix_ids=prefix,suffix_ids=suffix)


def heldout(engine):
    dest = LOCAL/'opencoder_cases.pt'
    if not dest.exists():
        save(dest,list(cases(engine.tokenizer.tokenizer)))
    rows = read(dest)
    assert len(rows) == len({r['group'] for r in rows}) == 725
    return rows


def capture_case(engine,case,route,special,policy):
    states,records,values = [],[],[]
    selected = case['role'] == 'selection'
    def observe(s,order,v):
        # Snapshot all deployable features before any lookup of a label or a correction.
        x = online(s,order,special)
        y = s['base_candidate']
        h = int(s['history_mask'].sum())
        assert 1 <= h <= 3 and h == int(x['valid'].sum()) and y not in engine.special
        q = v if policy == 'common' else engine.score(s,'q',order)
        m = engine.score(s,'M128',order)
        f = engine.teacher(s)
        recent = None
        if policy == 'common' and selected and h > 1:
            last = s['history_mask'][0,0].nonzero().flatten()[-1]
            mask = torch.zeros_like(s['history_mask'])
            mask[0,0,last] = True
            recent = engine.teacher(dict(s,history_mask=mask))
        slot = int(s['query_indices'][0,0])
        prior = [[i,int(s['position_ids'][0,i]),int(s['token_ids'][0,i])]
                 for i in s['history_mask'][0,0].nonzero().flatten().tolist()]
        records.append(dict(group=case['group'],role=case['role'],case=s['case'],round=s['round_index'],
                            slot=slot,target=s['key'][4],key=s['key'],candidate=y,history=h,chain_prefix=prior,
                            p=float(x['p'][0]),q=q,M128=m,f=f,recent=recent,action_score=v,accept=v>=.9))
        values.append({k:t.cpu() for k,t in x.items()})
        if policy == 'common':
            states.append(pack(s,order))
    row = engine.decode(case['prefix_ids'],case['suffix_ids'],case['case'],'fixed',
                        route=route,observe=observe,record_trace=False)
    assert row['scores'] == row['head_calls'] == len(records)
    assert row['J'] == len(records)+sum(r['recent'] is not None for r in records)
    assert row['accepts'] == sum(r['accept'] for r in records)
    brief = {k:row[k] for k in ('scores','accepts','J','forward_count','expand_count',
                                'delete_count','stop_reason','completion_token_ids')}
    brief.update(group=case['group'],role=case['role'])
    return dict(records=records,features=values,states=states,brief=brief)


def collect(engine,cases,route,special,policy):
    rows,brief,examples,values = [],[],[],[]
    root = LOCAL/policy
    for index,c in enumerate(cases,1):
        dest = root/(c['group']+'.pt')
        if not dest.exists():
            save(dest,capture_case(engine,c,route,special,policy))
        r = read(dest)
        rows.extend(r['records'])
        values.extend(r['features'])
        brief.append(r['brief'])
        if policy == 'common' and c['role'] == 'selection' and len(examples)<128 and r['states']:
            examples.append((len(rows)-len(r['records']),r['states'][0]))
        if index%25 == 0 or index == len(cases):
            progress('opencoder_'+policy,done=index,total=len(cases),states=len(rows))
    write_gzip(OUT/f'{policy}_cases.jsonl.gz',brief)
    tensors = {k:torch.cat([v[k] for v in values],0) for k in FEATURES}
    assert tensors['p'].tolist() == [r['p'] for r in rows]
    assert tensors['ids'][:,0].tolist() == [r['candidate'] for r in rows]
    write_gzip(OUT/f'{policy}_states.jsonl.gz',rows)
    atomic_json(OUT/f'{policy}_coverage.json',dict(groups=Counter(c['role'] for c in brief),
              eligible_groups=Counter(c['role'] for c in brief if c['scores']),
              states=Counter(r['role'] for r in rows),R=sum(c['forward_count'] for c in brief),
              label_forwards=sum(c['J'] for c in brief)))
    return rows,tensors,examples
