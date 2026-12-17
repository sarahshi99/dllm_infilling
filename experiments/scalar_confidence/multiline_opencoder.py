"""Held-out cross-line H1 states. Compare fixed-candidate scores, never decode or train."""
from collections import Counter, defaultdict
import json
import sqlite3

import numpy as np
from safetensors import safe_open
import torch

from experiments.context_foundation.adapter import FrozenHeadAdapter, inverse_cdf, uniform
from experiments.context_foundation.common import HEAD, REPO, SNAPSHOT, atomic_json, read_jsonl
from experiments.dreamon_singleline_adapter import ensure_modeling_rope_utils_available
from experiments.local_score.score import distribution_ranked, local_score
from .data import FIELDS, state_from_arrays
from .head import Scalar, features
from .multiline import OLD, OUT, WEIGHTS, write_gzip
from .split import H1


def sample():
    old = list(read_jsonl(OLD/'groups.jsonl.gz'))
    train = {s['problem_group_id'] for s in old if s['role']=='train'}
    records = {s['record_id'] for s in old if s['role']=='train'}
    source = {s['record_id']:s for s in read_jsonl(H1/'sources.jsonl.gz')}
    ref, buckets = {}, Counter()
    for r in read_jsonl(OLD/'bank_keys.jsonl.gz'):
        key = r['arm'],r['history_length']
        if r['split']=='validation' and 'excluded' not in r and buckets[key]<10:
            ref[r['state_id']] = r
            buckets[key] += 1
    assert len(ref)==60
    shards, counts = defaultdict(list), Counter()
    with sqlite3.connect(f'file:{H1}/queue.sqlite?mode=ro&immutable=1',uri=True) as db:
        for value, in db.execute("SELECT value FROM rows NOT INDEXED WHERE kind='state'"):
            r = json.loads(value)
            if (r['split'],r['K'],r['order'])!=('validation',4,'global'):
                continue
            if r['arm'] not in ('Z4','H4-old') or r['history_length'] not in (1,2,3):
                continue
            if r['span']=='crossline':
                assert r['hole_end_line']-r['hole_start_line']>=2
                counts[r['arm'],r['history_length']] += 1
            elif r['state_id'] not in ref:
                continue
            s = source[r['record_id']]
            assert (s['split'],s['source_seq_id'],s['problem_group_id'])==('validation',r['source_seq_id'],r['group'])
            assert r['group'] not in train and r['record_id'] not in records
            shards[r['shard']].append(r)
    assert len(counts)==6 and set(counts.values())=={625}
    return shards,ref


def probabilities(z):
    # The fused CPU softmax loses small terms in its long vocabulary reduction.
    # Keep FP32, but sum the max-shifted exponentials with torch.sum.
    e = (z.float()-z.amax(-1,keepdim=True)).exp()
    return e/e.sum(-1,keepdim=True)


def normalize_features(feat):
    # The FP32 CPU kernel applies one denominator to all masses in each row.
    # Top eight, candidate and remaining mass partition the vocabulary.
    c = feat['comp']
    norm = c[:,:8].sum(1)+c[:,16]+feat['p']
    feat['p'] /= norm
    c[:,:8] /= norm[:,None]
    c[:,16:] /= norm[:,None]


def metrics(rows):
    f = np.array([r['f'] for r in rows])
    assert np.isfinite(f).all() and len(f)
    result = dict(n=len(rows),groups=len({r['group'] for r in rows}),teacher_accept=int((f>=.9).sum()))
    for name in ('A_9','B_9','M128','S_D'):
        p = np.array([r[name] for r in rows])
        assert ((p>=0)&(p<=1)).all()
        result[name] = dict(mae=float(abs(p-f).mean()),accept=int((p>=.9).sum()),
                            false_accept=int(((p>=.9)&(f<.9)).sum()),
                            false_reject=int(((p<.9)&(f>=.9)).sum()),
                            agree=float(((p>=.9)==(f>=.9)).mean()))
    return result


@torch.inference_mode()
def main():
    ensure_modeling_rope_utils_available()
    from transformers import AutoConfig, AutoTokenizer
    from experiments.train_dreamon_markov_head import make_head
    cfg = AutoConfig.from_pretrained(SNAPSHOT,trust_remote_code=True,local_files_only=True)
    mask = AutoTokenizer.from_pretrained(SNAPSHOT,trust_remote_code=True,local_files_only=True).mask_token_id
    spec = REPO/'analysis_outputs/dreamon_context_foundation_20261015_v1/protocol_schema.json'
    special = set(json.loads(spec.read_text())['special_token_ids'])
    head = make_head(cfg,'cpu').eval().requires_grad_(False)
    head.load_state_dict(torch.load(HEAD,weights_only=False,map_location='cpu')['head'])
    full = FrozenHeadAdapter(head)
    net = Scalar('S_D').eval().requires_grad_(False)
    net.load_state_dict(torch.load(WEIGHTS/'epoch-4.pt',weights_only=True,map_location='cpu')['model'])
    key = 'model.embed_tokens.weight'
    shard = json.loads((SNAPSHOT/'model.safetensors.index.json').read_text())['weight_map'][key]
    with safe_open(SNAPSHOT/shard,framework='pt',device='cpu') as source:
        bank = source.get_tensor(key).bfloat16()
    shards,ref = sample()
    rows,excluded,errors = [],[],[]
    for i,(path,meta) in enumerate(sorted(shards.items())):
        if i%100==0:
            print(i,len(shards),len(rows),len(excluded),flush=True)
        with np.load(H1/path,allow_pickle=False) as z:
            data = {k:z[k] for k in FIELDS}
        offsets = [r['offset'] for r in meta]
        for r in meta:
            state_from_arrays(data,r,special,mask)
        x = {k:torch.as_tensor(data[k][offsets]) for k in FIELDS[:9]}
        old = x['old_logits'][:,0]
        teacher = torch.as_tensor(data['teacher_logits'][offsets,0]).float()
        assert old.isfinite().all() and teacher.isfinite().all()
        deploy,order = distribution_ranked(old)
        y = inverse_cdf(deploy,torch.tensor([uniform(r['sampling_key']) for r in meta],dtype=torch.float64))
        feat = features(old,y,order,x['position_ids'],x['token_ids'],x['history_mask'][:,0],
                        x['query_indices'][:,0],x['old_hidden'],torch.tensor(sorted(special)),letter='D')
        normalize_features(feat)
        torch.testing.assert_close(feat['p'], probabilities(old).gather(1,y[:,None]).flatten(),atol=2e-6,rtol=0)
        student = net(feat,bank).sigmoid()
        delta = full(**x)['delta_logits'][:,0]
        q = probabilities(old+delta).gather(1,y[:,None]).flatten()
        f = probabilities(teacher).gather(1,y[:,None]).flatten()
        for j,r in enumerate(meta):
            row = {k:r[k] for k in ('state_id','group','arm','history_length','shard','offset')}
            row.update(lines=r['hole_end_line']-r['hole_start_line'],candidate=int(y[j]),
                       A_9=float(feat['p'][j]),f=float(f[j]))
            if r['span']=='single':
                orig = ref.pop(r['state_id'])
                assert row['candidate']==orig['candidate']
                errors.append(max(abs(row['A_9']-orig['p']),abs(row['f']-orig['f'])))
                continue
            if row['candidate'] in special:
                excluded.append(row)
                continue
            state = {k:v[j:j+1] for k,v in x.items()}
            state['base_candidate'] = row['candidate']
            row.update(B_9=float(q[j]),M128=local_score(head,state,order[j],128),S_D=float(student[j]))
            rows.append(row)
    assert not ref and len(errors)==60 and max(errors)<2e-5
    assert len(rows)+len(excluded)==3750
    result = dict(raw=3750,excluded_special=len(excluded),training_group_overlap=0,
                  check_single=len(errors),max_abs_check=max(errors),overall=metrics(rows),
                  by_history={h:metrics([r for r in rows if r['history_length']==h]) for h in (1,2,3)},
                  by_arm={arm:metrics([r for r in rows if r['arm']==arm]) for arm in ('Z4','H4-old')})
    write_gzip(OUT/'opencoder_crossline.jsonl.gz',rows)
    write_gzip(OUT/'opencoder_special.jsonl.gz',excluded)
    atomic_json(OUT/'opencoder.json',result)
    print(result['overall'])


if __name__=='__main__':
    main()
