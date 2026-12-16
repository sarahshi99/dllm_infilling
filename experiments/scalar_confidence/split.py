"""Read immutable H1 membership only. No teacher tensor or test outcomes here."""
from collections import Counter
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess

from experiments.context_foundation.common import REPO, OLD_DATA, read_jsonl, atomic_json, write_jsonl

OUT = Path(os.environ.get('DREAMON_SCALAR_OUT', REPO/'analysis_outputs/dreamon_scalar_confidence_20261216_v1'))
LOCAL = OUT/'local'
H1 = Path('/home/shx/.cache/dllm_infilling/context_h1_training_20261107_v1')


def metadata():
    db = sqlite3.connect(f'file:{H1}/queue.sqlite?mode=ro&immutable=1', uri=True)
    try:
        for value, in db.execute("SELECT value FROM rows NOT INDEXED WHERE kind='state'"):
            r = json.loads(value)
            if (r['K'], r['order'], r['span']) == (4, 'global', 'single') and (
                    r['history_length'] in (1, 2, 3) and r['arm'] in ('Z4', 'H4-old')):
                yield r
    finally:
        db.close()


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    rows = list(metadata())
    source = {r['record_id']: r for r in read_jsonl(H1/'sources.jsonl.gz')}
    excluded = json.loads((OLD_DATA/'humaneval_exclusion_audit.json').read_text())['groups']
    bad_g = {r['problem_group_id'] for r in excluded}
    bad_r = {m for r in excluded for m in r['member_record_ids']}
    selected = {}
    for r in rows:
        s = source[r['record_id']]
        g = s['problem_group_id']
        assert s['split'] in ('train', 'validation') and g not in bad_g and s['record_id'] not in bad_r
        assert g == r['group'] and s['split'] == r['split'] and s['source_seq_id'] == r['source_seq_id']
        assert selected.setdefault(g, s) == s
    remaining = {s['record_id'] for s in selected.values()}
    with subprocess.Popen(['zstd', '-dc', OLD_DATA/'split_manifest.jsonl.zst'],
                          stdout=subprocess.PIPE, text=True) as p:
        for m in map(json.loads, p.stdout):
            rid = m['record_id']
            if rid in remaining:
                assert all(m[k] == source[rid][k] for k in ('split','problem_group_id','source_seq_id'))
                remaining.remove(rid)
        assert p.wait() == 0 and not remaining
    val = sorted(g for g,s in selected.items() if s['split'] == 'validation')
    random.Random(20261216).shuffle(val)
    cal = set(val[(len(val)+1)//2:])
    groups = [dict(s, role='calibration' if g in cal else 'selection' if s['split'] == 'validation'
                   else 'train') for g,s in sorted(selected.items())]
    counts = Counter(r['split'] for r in rows)
    assert counts['train'] <= 37500 and counts['validation'] <= 3750
    summary = dict(seed=20261216, raw_states=counts, groups=Counter(r['role'] for r in groups),
                   group_overlap=0, manifest_membership='verified', excluded_intersection=0)
    path = OUT/'groups.jsonl.gz'
    if path.exists():
        assert groups == list(read_jsonl(path))
    else:
        write_jsonl(path, groups)
    atomic_json(OUT/'split.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
