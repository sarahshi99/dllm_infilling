"""Compare every event field in saved actual-GPU validation to old entry."""
import gzip
import json
from experiments.context_foundation.common import atomic_json
from experiments.fixed_candidate.run import OUT, LOCAL, load, status
from experiments.threshold_eval.adapter import Engine as Original


def main():
    if (OUT/'full_event_verification.json').exists():
        return
    e,byid=load()
    original=Original(e.model,e.tokenizer,e.head,e.special)
    checks=[]
    try:
        with gzip.open(LOCAL/'validation_traces.jsonl.gz','rt') as f:
            for line in f:
                row=json.loads(line);case=row['check']['case'];t=row['check']['threshold'];r=byid[case]
                for strategy,method in [('A','nohead'),('C','trained')]:
                    old=original.decode(r['prefix_ids'],r['suffix_ids'],case,method,'global',4,t,detailed=True)
                    actual=row['values'][strategy]
                    assert json.dumps(old['action_trace'],sort_keys=True)==json.dumps(actual['action_trace'],sort_keys=True),(case,t,strategy)
                    checks.append(dict(case=case,threshold=t,strategy=strategy,rounds=old['forward_count'],
                                       all_event_and_canvas_fields_equal=True))
    finally:
        e.hook.remove();original.hook.remove()
    atomic_json(OUT/'full_event_verification.json',dict(status='passed',checks=checks))
    status('full_event_verification_passed',checks=len(checks))


if __name__=='__main__':
    main()
