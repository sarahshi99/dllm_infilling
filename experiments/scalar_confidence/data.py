"""Read H1's immutable OpenCoder shards. Reconstruct the original draw, never a redraw from q."""
from collections import Counter, defaultdict
import random
import numpy as np
import torch

from experiments.context_foundation.adapter import chain_ids, inverse_cdf, uniform, sample_key
from experiments.context_foundation.evidence import state_id
from experiments.local_score.score import distribution_ranked
from .common import OUT, LOCAL, atomic_json, read_jsonl, progress, write_gzip
from .head import FEATURES, features
from .split import H1, metadata

FIELDS = ('old_hidden','position_ids','chain_ids','selected_mask','query_indices','old_logits',
          'token_ids','token_state','history_mask','teacher_logits','audit_x0','audit_time_ids')


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)


def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def length(times):
    real = int(times.max())+1
    if not (np.array_equal(times[:real],np.arange(real)) and np.all(times[real:] == 1)):
        raise ValueError('time_ids')
    return real


def state_from_arrays(data,r,special,mask_id):
    i = r['offset']
    a = {k:v[i:i+1] for k,v in data.items()}
    real = length(a['audit_time_ids'][0])
    width = a['audit_x0'].shape[1]
    dynamic = 64-(width-real)
    selected = a['selected_mask'][0]
    k = int(selected.sum())
    q = int(a['query_indices'][0,0])
    if not (0 < q < k <= 4 and selected[:k].all() and 0 < dynamic <= 64):
        raise ValueError('bounds')
    pos = a['position_ids'][0,:k]
    chains = a['chain_ids'][0,:k]
    if (pos.min() < 0 or pos.max() >= real or not (np.diff(pos)>0).all()
            or chains.tolist() != chain_ids(pos.tolist()) or not np.all(a['audit_x0'][0,pos] == mask_id)):
        raise ValueError('positions')
    if r['sampling_key'] != sample_key(r['case'],r['round_index'],pos[q]):
        raise ValueError('key')
    visible = np.flatnonzero(a['history_mask'][0,0])
    have = np.flatnonzero((chains == chains[q]) & (pos < pos[q]))
    if (len(visible) != r['history_length'] or not np.array_equal(visible,have)
            or not np.all(a['token_state'][0,visible] == 1)
            or any(int(v) in special or not 0 <= v < 152064 for v in a['token_ids'][0,visible])):
        raise ValueError('history')
    s = dict(x0=a['audit_x0'],time_ids=a['audit_time_ids'],case=r['case'],dynamic_length=dynamic,
             query_indices=a['query_indices'],expand_masked=r['expand_masked'],real=real)
    for field in ('position_ids','token_ids','token_state','history_mask'):
        s[field] = a[field][...,:k]
    if state_id(s) != r['state_id']:
        raise ValueError('state_id')
    return s


def audit(engine,data,r,s,y,p,f):
    device = engine.device
    a = {k:torch.as_tensor(v,device=device) if isinstance(v,np.ndarray) else v for k,v in s.items()}
    active = torch.arange(a['x0'].shape[1],device=device)[None,:] < a['real']
    a['attention'] = active[:,None,None,:] & active[:,None,:,None]
    q = int(a['query_indices'][0,0])
    target = int(a['position_ids'][0,q])
    i = r['offset']
    raw,h = engine.forward(a['x0'],a['attention'],a['time_ids'])
    z = engine.action_mask(raw[0,max(0,target-1)].float(),a['expand_masked'])
    actual_h = h[0,max(0,target-1)].float()
    fresh = engine.fresh(a)
    errors = {name:float((val-torch.as_tensor(data[name][i,j],device=device)).abs().max())
              for name,j,val in [('old_logits',0,z),('old_hidden',q,actual_h),('teacher_logits',0,fresh)]}
    pred = int(inverse_cdf(distribution_ranked(z)[0],uniform(r['sampling_key'])))
    record = dict(state_id=r['state_id'],split=r['split'],arm=r['arm'],history=r['history_length'],
                  real=a['real'],width=active.numel(),query=q,target=target,expand_masked=r['expand_masked'],
                  y=y,replayed_y=pred,p=p,f=f,fresh_p=float(z.softmax(-1)[y]),
                  fresh_f=float(fresh.softmax(-1)[y]),max_abs=errors)
    if pred != y or max(errors.values()) > 0 or abs(record['fresh_p']-p)>2e-6 or abs(record['fresh_f']-f)>2e-6:
        atomic_json(LOCAL/'audit_failure.json',record)
        raise ValueError(('H1 alignment',record))
    return record


def bucket(r):
    return f"{r['split']}|{r['arm']}|{r['history_length']}"


@torch.inference_mode()
def extract_part(engine, shards, audit_ids, roles):
    special = torch.tensor(sorted(engine.special),device=engine.device)
    details,checks,cache = [],[],defaultdict(list)
    for path,metas in shards:
        with np.load(H1/path,allow_pickle=False) as z:
            data = {k:z[k] for k in FIELDS}
        valid = []
        for r in metas:
            row = dict(state_id=r['state_id'],group=r['group'],role=roles[r['group']],
                       split=r['split'],arm=r['arm'],history_length=r['history_length'],
                       shard=path,offset=r['offset'],sampling_key=r['sampling_key'])
            details.append(row)
            try:
                if not 0 <= r['offset'] < len(data['old_logits']):
                    raise ValueError('offset')
                state = state_from_arrays(data,r,engine.special,engine.tokenizer.mask_id)
                if not all(np.isfinite(data[k][r['offset']]).all()
                           for k in ('old_logits','teacher_logits','old_hidden')):
                    raise ValueError('nonfinite')
            except ValueError as err:
                row['excluded'] = str(err)
            else:
                valid.append((r,state,row))
        if not valid:
            continue
        offsets = [r['offset'] for r,_,_ in valid]
        def field(k):
            return torch.as_tensor(data[k][offsets],device=engine.device)
        old = field('old_logits')[:,0]
        deploy,order = distribution_ranked(old)
        u = torch.tensor([uniform(r['sampling_key']) for r,_,_ in valid],
                         dtype=torch.float64,device=engine.device)
        y = inverse_cdf(deploy,u)
        feat = features(old,y,order,field('position_ids'),field('token_ids'),field('history_mask')[:,0],
                        field('query_indices')[:,0],field('old_hidden'),special)
        teacher = field('teacher_logits')[:,0].float().softmax(-1)
        feat['f'] = teacher.gather(1,y[:,None]).flatten()
        cpu = {k:v.cpu() for k,v in feat.items()}
        for j,(r,s,row) in enumerate(valid):
            token = int(cpu['ids'][j,0])
            row.update(candidate=token,p=float(cpu['p'][j]),f=float(cpu['f'][j]))
            if token in engine.special:
                row['excluded'] = 'special_candidate'
                continue
            if r['state_id'] in audit_ids:
                checks.append(audit(engine,data,r,s,token,row['p'],row['f']))
            for k,v in cpu.items():
                cache[k].append(v[j])
    return dict(details=details,checks=checks,tensors={k:torch.stack(v) for k,v in cache.items()})


def prepare(engine):
    groups = list(read_jsonl(OUT/'groups.jsonl.gz'))
    roles = {r['problem_group_id']:r['role'] for r in groups}
    bypath, strata = defaultdict(list),defaultdict(list)
    raw = list(metadata())
    for r in raw:
        assert (roles[r['group']] == 'train') == (r['split'] == 'train')
        bypath[r['shard']].append(r)
        strata[bucket(r)].append(r)
    rng = random.Random(20261216)
    audit_ids = set()
    for _,rows in sorted(strata.items()):
        # Split, policy, history and action-mask status. Sample before seeing any scores.
        for masked in (False,True):
            items = [r['state_id'] for r in rows if r['expand_masked'] == masked]
            audit_ids.update(rng.sample(sorted(items),min(6,len(items))))
    tensors,details,checks = defaultdict(list),[],[]
    shards = sorted(bypath.items())
    for i in range(0,len(shards),128):
        dest = LOCAL/'bank'/f'part-{i:05d}.pt'
        if not dest.exists():
            save(dest,extract_part(engine,shards[i:i+128],audit_ids,roles))
        part = read(dest)
        details.extend(part['details'])
        checks.extend(part['checks'])
        for k,v in part['tensors'].items():
            tensors[k].append(v)
        if i%512 == 0 or i+128 >= len(shards):
            progress('bank',shards=min(i+128,len(shards)),states=len(details),audits=len(checks))
    accepted = [r for r in details if 'excluded' not in r]
    assert {r['state_id'] for r in checks} == audit_ids & {r['state_id'] for r in accepted}
    assert {f"{r['split']}|{r['arm']}|{r['history']}" for r in checks} == set(strata)
    assert len(details) == len({r['state_id'] for r in details}) == len(raw)
    report = {}
    for key,rows in sorted(strata.items()):
        here = [r for r in details if bucket(r) == key]
        keep = [r for r in here if 'excluded' not in r]
        report[key] = dict(raw=len(rows),raw_groups=len({r['group'] for r in rows}),
            excluded=Counter(r['excluded'] for r in here if 'excluded' in r),
            kept=len(keep),groups=len({r['group'] for r in keep}),
            raw_accept=sum(r['p']>=.9 for r in keep),teacher_accept=sum(r['f']>=.9 for r in keep))
    summary = dict(by_bucket=report,states=Counter(r['role'] for r in accepted),audits=len(checks),
                   groups={k:len({r['group'] for r in accepted if r['role']==k}) for k in set(roles.values())},
                   raw=len(raw),kept=len(accepted),excluded=Counter(r['excluded'] for r in details if 'excluded' in r),
                   protected_p=sum(not 1e-12 < r['p'] < 1-1e-12 for r in accepted))
    atomic_json(OUT/'bank.json',summary)
    write_gzip(OUT/'bank_keys.jsonl.gz',details)
    write_gzip(OUT/'bank_audit.jsonl.gz',checks)
    values = {k:torch.cat(v,0) for k,v in tensors.items()}
    assert set(values) == set(FEATURES)|{'f'}
    assert all(len(v) == len(accepted) and torch.isfinite(v).all() for v in values.values())
    assert all(int(v) == r['history_length'] for v,r in zip(values['valid'].sum(1).tolist(),accepted))
    return accepted,values
