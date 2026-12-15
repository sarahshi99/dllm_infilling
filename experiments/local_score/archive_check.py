"""Optional low-memory cross-check on real 2026-12-08 B tensors, isolated from new generation."""
from pathlib import Path
from types import SimpleNamespace
import json

import torch

from experiments.context_foundation.adapter import Engine, FrozenHeadAdapter, history_mask
from experiments.context_foundation.common import sha
from experiments.train_dreamon_markov_head import make_head
from experiments.threshold_eval.common import gpu_observation
from .capture import inspect, pack, verify
from .common import (B, LOCAL, OUT, PANEL, PILOT, POOL, PROTOCOL, atomic_json, compact,
                     history, progress, write_gzip)
from .score import distribution_ranked

SOURCE = Path.home() / '.codex/worktrees/dreamon-candidate-timing-quality-20261208-v1/dllm_infilling' / POOL.relative_to(OUT.parents[1]) / 'local/snapshots'
DEST = LOCAL / 'archive_check'


def load_head():
    ckpt = PROTOCOL['head']
    assert sha(ckpt['path']) == ckpt['sha256']
    config = SimpleNamespace(**json.loads((Path(PROTOCOL['snapshot']) / 'config.json').read_text()))
    h = make_head(config, 'cpu')
    h.load_state_dict(torch.load(ckpt['path'], map_location='cpu', weights_only=False)['head'])
    return FrozenHeadAdapter(h.requires_grad_(False).eval().cuda())


def restore(snapshot):
    x = snapshot
    slot = x['slot']
    q = torch.tensor([[slot]], device='cuda')
    hm = history_mask(x['pos'], x['chains'], x['selected'], x['states'], q)
    hm &= torch.arange(x['pos'].shape[1], device='cuda')[None, None, :] > x['memory_floor']
    return dict(case=x['case'], round_index=x['round'], key=x['key'], base_candidate=x['candidate'],
                query_indices=q, position_ids=x['pos'], token_ids=x['tokens'], token_state=x['states'],
                history_mask=hm, chain_ids=x['chains'], selected_mask=x['selected'],
                old_hidden=x['old_hidden'], old_logits=x['old_all'][:, slot:slot+1])


@torch.inference_mode()
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    controls, historical = history()
    engine = SimpleNamespace(head=load_head())
    rows = []
    order = PILOT + [t for t in PROTOCOL['cases'] if t not in PILOT]
    for i, tid in enumerate(order, 1):
        base, line = tid.split('/')[-2:]
        path = DEST / f'{base}_{line}.json'
        if not path.exists():
            events, inputs = [], []
            for original in historical[tid]:
                snap = SOURCE / base / f"{line}_{original['round']}_{original['slot']}.pt"
                s = restore(torch.load(snap, map_location='cuda', weights_only=False))
                z = s['old_logits'][0, 0]
                _, ranked = distribution_ranked(z)
                d = Engine.correction(engine, s)
                q = float((z+d).softmax(0)[s['base_candidate']])
                events.append(inspect(engine.head.head, s, ranked, d, q, original))
                if tid in PANEL:
                    inputs.append(pack(s, ranked))
            if tid in PANEL:
                torch.save(inputs, DEST / f'{base}.pt')
            atomic_json(path, dict(compact(controls[B][tid]), events=events))
        rows.append(json.loads(path.read_text()))
        if i <= 6 or i % 50 == 0:
            progress('archive_check', done=i, case=tid, gpu=gpu_observation())
    totals, events = verify(rows)
    totals.update(source=str(SOURCE), note='Only scores recomputed. Token sequences and forwards inherited.')
    write_gzip(DEST / 'events.jsonl.gz', events)
    atomic_json(DEST / 'audit.json', totals)
    progress('archive_check_complete', **totals)


@torch.inference_mode()
def measure_archive(session):
    """Extra standby diagnostic. Never used for selection or as part of a generation window."""
    from experiments.context_foundation.common import read_jsonl
    from .common import fixed, utc
    from .timing import scorer_benchmark

    class HeadOnly:
        correction = Engine.correction

    session = session / 'archive'
    session.mkdir()
    engine = HeadOnly()
    engine.head = load_head()
    rows = {t: [] for t in PANEL}
    for r in read_jsonl(DEST / 'events.jsonl.gz'):
        if r['case'] in rows:
            rows[r['case']].append(r)
    meta = dict(start=utc(), gpu=gpu_observation(), torch=torch.__version__, cuda=torch.version.cuda,
                commit=fixed.version(), source=str(SOURCE), scoring_only=True, used_for_selection=False)
    for fused in (False, True):
        scorer_benchmark(engine, rows, lambda t: DEST / (t.split('/')[-2]+'.pt'), session, fused)
    meta.update(end=utc(), final_gpu=gpu_observation())
    for file in ('scoring_plain.jsonl.gz', 'scoring_fused.jsonl.gz', 'gpu_plain.json', 'gpu_fused.json',
                 'components_plain.jsonl.gz', 'components_fused.jsonl.gz'):
        (DEST / file).write_bytes((session / file).read_bytes())
    atomic_json(DEST / 'scoring_environment.json', meta)


if __name__ == '__main__':
    main()
