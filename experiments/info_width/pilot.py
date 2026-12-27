"""Per-hole equal-budget mechanism experiment. CPU inference and isolated judging."""
import json
import platform
import random
import sys
import time

import torch

from experiments.context_foundation.adapter import distribution, inverse_cdf, sample_key, uniform
from experiments.context_foundation.common import SNAPSHOT, atomic_json, read_jsonl, utc
from experiments.dreamon_singleline_order_parallel import GLOBAL_CONFIDENCE, select_positions
from experiments.k4_batch_common import population
from . import LOCAL, OUT, OUTPUTS, PRIOR, SEED


def width(arm, remaining, pending, confidence):
    if pending:
        return pending, 0
    if remaining < 4 or arm in 'AC':
        return min(2, remaining), 0
    k = 3 if confidence >= .90 else 1
    return k, 4 - k


@torch.inference_mode()
def decode(predict, prefix, suffix, n, mask, tid, arm):
    start = time.perf_counter()
    x = torch.tensor(prefix + [mask]*n + suffix)
    active = list(range(len(prefix), len(prefix)+n))
    rounds, pending, J, j_sec = [], 0, 0, 0.
    while active:
        logits = predict(x, active)
        deploy = distribution(logits)
        p = deploy.exp()
        confidence = (p * torch.log(p + 1.e-10)).sum(-1)
        top = select_positions(active, confidence.tolist(), requested_k=3, policy=GLOBAL_CONFIDENCE)
        ranks = {pos:i for i,pos in enumerate(active)}
        score = None
        if len(active) >= 4 and not pending and arm in 'BD':
            score = float(logits[[ranks[t] for t in top[1:]]].softmax(-1).amax(-1).amin())
        k, pending = width(arm, len(active), pending, score)
        positions = sorted(top[:k])
        draws, stale = [], []
        for i, pos in enumerate(positions):
            # Each coordinate is filled once. Couple all arms even if the round changes.
            u = uniform(sample_key(tid, 0, pos))
            base = int(inverse_cdf(deploy[ranks[pos]], u))
            token = base
            if i and arm in 'CD':
                t0 = time.perf_counter()
                fresh = predict(x, [pos])[0]
                j_sec += time.perf_counter() - t0
                J += 1
                token = int(inverse_cdf(distribution(fresh), u))
            x[pos] = token
            draws.append(token)
            stale.append(base)
            active.remove(pos)
        rounds.append(dict(positions=positions, tokens=draws, stale=stale, score=score))
    tokens = x[len(prefix):len(prefix)+n].tolist()
    assert not pending and len(rounds) == (n+1)//2 and mask not in tokens
    assert J == (n-len(rounds) if arm in 'CD' else 0)
    return dict(task_id=tid, arm=arm, tokens=tokens, rounds=rounds, O=n, R=len(rounds),
                J=J, j_sec=j_sec, decode_sec=time.perf_counter()-start)


def panel():
    panels = json.loads((PRIOR/'plan.json').read_text())['panels']
    for ds, size in [('single', 16), ('multi', 8)]:
        ids = panels[ds].copy()
        random.Random(SEED).shuffle(ids)
        lengths = {r['task_id']:(r['O'],r['forward_count']) for r in read_jsonl(PRIOR/f'{ds}_K1.jsonl')}
        problems = {r['task_id']:r for r in population(ds+'-line')}
        for tid in ids[:size]:
            n, cost = lengths[tid]
            yield ds, problems[tid], n, cost


def load():
    from transformers import AutoModel, AutoTokenizer
    from experiments.dreamon_singleline_adapter import OfficialHFTokenizerWrapper, ensure_modeling_rope_utils_available
    ensure_modeling_rope_utils_available()
    opts = dict(trust_remote_code=True, local_files_only=True)
    tok = OfficialHFTokenizerWrapper(AutoTokenizer.from_pretrained(SNAPSHOT, **opts))
    model = AutoModel.from_pretrained(SNAPSHOT, torch_dtype=torch.bfloat16, **opts).eval().requires_grad_(False)
    special = json.loads((OUTPUTS/'dreamon_context_foundation_20261015_v1/protocol_schema.json').read_text())['special_token_ids']
    assert {tok.mask_id,tok.eos_id,tok.expand_id} <= set(special)

    def predict(x, targets):
        # DreamOn predicts target t from hidden state t-1. Project only queried rows.
        t = torch.arange(len(x))
        attn = torch.ones(1,1,len(x),len(x),dtype=torch.bool)
        hidden = model.model(x[None], attn, t[None], use_cache=False, return_dict=True).last_hidden_state
        logits = model.lm_head(hidden[0,torch.tensor(targets)-1]).float()
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite model logits')
        logits[:, special] = -torch.inf
        return logits
    return tok, predict, model


def encode(tok, problem):
    return tok.encode(problem['prompt'], add_bos=True), tok.encode(problem['suffix'], add_eos=True)


@torch.inference_mode()
def run(smoke, suite=None):
    items = list(panel())
    tok, predict, model = load()
    _, problem, n, _ = items[0]
    pre, post = encode(tok, problem)
    x = torch.tensor(pre + [tok.mask_id]*n + post)
    positions = list(range(len(pre),len(pre)+n))
    t0 = time.perf_counter()
    logits = predict(x, positions)
    if smoke:
        full = model(x[None], torch.ones(1,1,len(x),len(x),dtype=torch.bool), torch.arange(len(x))[None],
                     use_cache=False, return_dict=True).logits[0,torch.tensor(positions)-1].float()
        valid = torch.isfinite(logits)
        torch.testing.assert_close(logits[valid], full[valid], rtol=0, atol=0)
        print('full projection matched', len(x), 'tokens', time.perf_counter()-t0, flush=True)
        items = items[:1]
    phase = 'smoke' if smoke else 'pilot'
    meta = dict(started=utc(), model=str(SNAPSHOT), torch=torch.__version__, device='cpu',
                threads=torch.get_num_threads(), platform=platform.platform(), python=sys.version,
                cases=[p['task_id'] for d,p,_,_ in items if suite is None or d == suite])
    atomic_json(LOCAL/((suite or phase)+'_environment.json'), meta)
    for i,(ds,problem,n,cost) in enumerate(items):
        if suite is not None and ds != suite:
            continue
        pre, post = encode(tok,problem)
        tid = problem['task_id']
        arms = 'ABCD'
        for arm in arms[i%4:]+arms[:i%4]:
            path = LOCAL/f'{phase}_{i:02}_{arm}.json'
            if path.exists():
                assert json.loads(path.read_text())['task_id'] == tid
                continue
            r = decode(predict,pre,post,n,tok.mask_id,tid,arm)
            r.update(suite=ds, length_R=cost, input_size=len(pre)+n+len(post),
                     output=tok.decode(r['tokens'],skip_special_tokens=True))
            atomic_json(path, r)
            print(utc(), i+1, tid, arm, n, r['R'], r['J'], round(r['decode_sec'],3), flush=True)


def judge():
    from experiments.run_k4_multiline_stage import official_evaluate
    cache = {}
    for i,(_,problem,_,_) in enumerate(panel()):
        for arm in 'ABCD':
            path = LOCAL/f'pilot_{i:02}_{arm}.json'
            if not path.exists():
                continue
            r = json.loads(path.read_text())
            assert r['task_id'] == problem['task_id']
            key = r['task_id'], r['output']
            dest = LOCAL/f'verdict_{i:02}_{arm}.json'
            if dest.exists():
                old = json.loads(dest.read_text())
                assert old['output'] == r['output'] and old['official_evaluation']['task_id'] == key[0]
                cache[key] = old
                continue
            if key not in cache:
                cache[key] = dict(output=r['output'], **official_evaluate(problem,r['output']))
            atomic_json(dest, cache[key])
    print('unique isolated evaluations',len(cache))


def recheck():
    """Run every distinct program again after the model workers have exited."""
    from experiments.run_k4_multiline_stage import official_evaluate
    seen = {}
    records = []
    for i,(_,problem,_,_) in enumerate(panel()):
        for arm in 'ABCD':
            original = json.loads((LOCAL/f'verdict_{i:02}_{arm}.json').read_text())
            key = problem['task_id'], original['output']
            if key not in seen:
                seen[key] = official_evaluate(problem, original['output'])
            new = seen[key]
            records.append(dict(task_id=key[0], arm=arm, original=original['failure_reason'],
                                repeat=new['failure_reason'], same_pass=original['passed']==new['passed']))
    result = dict(unique_programs=len(seen), compared=len(records), at=utc(),
                  changed=sum(not r['same_pass'] for r in records), records=records)
    atomic_json(OUT/'recheck.json', result)
    print('independent recheck', len(seen), 'programs,', result['changed'], 'changed verdicts')


if __name__ == '__main__':
    if sys.argv[1] == 'judge':
        judge()
    elif sys.argv[1] == 'recheck':
        recheck()
    else:
        run(sys.argv[1] == 'smoke', sys.argv[2] if len(sys.argv) > 2 else None)
