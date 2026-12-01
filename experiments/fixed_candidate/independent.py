"""Build a deterministic one-line-per-base MBPP validation population.

Only source code, original executable assertions, and canonical health are used
to construct the population. Model predictions are never used for selection.
"""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import textwrap
from experiments.context_foundation.common import atomic_json
from experiments.fixed_candidate.run import OUT

SOURCE = Path('/home/shx/.cache/dllm_infilling/qwen2.5-coder-33bc6aa/qwencoder-eval/base/eval_cache/evalplus/MbppPlus-v0.1.0.jsonl')


def normalize(code):
    return ast.dump(ast.parse(code),include_attributes=False)


def build():
    from experiments.k4_batch_common import population
    from experiments.run_k4_multiline_stage import official_evaluate
    from experiments.fixed_candidate.run import Store
    from experiments.context_foundation.common import utc
    db = Store()
    source = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    dev = population('single-line')
    dev_code = {normalize(r['prompt']+r['canonical_solution']+r['suffix']) for r in dev}
    # Compare function bodies as well: prompts/docstrings and function names can differ.
    def bodies(code):
        tree = ast.parse(code)
        result = []
        for node in ast.walk(tree):
            if isinstance(node,ast.FunctionDef):
                body = node.body
                if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):
                    body = body[1:]
                result.append(ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False))
        return result
    dev_body = {b for r in dev for b in bodies(r['prompt']+r['canonical_solution']+r['suffix'])}
    rows, excluded, checks = [], [], []
    for s in sorted(source,key=lambda r:int(r['task_id'].split('/')[1])):
        code = s['canonical_solution']
        try:
            tree = ast.parse(code)
            target = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==s['entry_point'])
            if normalize(code) in dev_code or set(bodies(code)) & dev_body:
                excluded.append(dict(task=s['task_id'],reason='exact AST program/function-body overlap with HumanEval'));continue
            candidates = sorted({n.lineno for n in ast.walk(target) if isinstance(n,ast.stmt)
                and n.lineno==n.end_lineno and not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))
                and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))})
            if not candidates:
                excluded.append(dict(task=s['task_id'],reason='no single-physical-line executable statement'));continue
            lines = code.splitlines(keepends=True)
            # One line per base; seeded SHA maps the task identity to a candidate.
            pick = int.from_bytes(hashlib.sha256(('fixed-candidate-mbpp-v1:'+s['task_id']).encode()).digest()[:8],'big')%len(candidates)
            line = candidates[pick]
            assertion = s['assertion'].strip()
            assert assertion
            test = 'def check(candidate):\n'+textwrap.indent(assertion,'    ')+'\n'
            row = dict(task_id=f"SingleLineInfilling/{s['task_id']}/L{line-1}",
                source_task_id=s['task_id'],base_task_id=s['task_id'].split('/')[1],
                prompt=s['prompt']+''.join(lines[:line-1]),suffix=''.join(lines[line:]),
                canonical_solution=lines[line-1],test=test,entry_point=s['entry_point'],
                selected_line_1based=line,eligible_line_count=len(candidates))
            value = db.score(row,dict(output=row['canonical_solution']))
            checks.append(dict(task=s['task_id'],passed=value['passed'],reason=value['failure_reason']))
            if not value['passed']:
                excluded.append(dict(task=s['task_id'],reason='canonical fails original executable assertions',detail=value['failure_reason']));continue
            rows.append(row)
        except (SyntaxError,StopIteration) as exc:
            excluded.append(dict(task=s['task_id'],reason=str(exc)))
    path = OUT/'independent_cases.jsonl.gz'
    with gzip.open(path,'wt') as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    atomic_json(OUT/'independent_population.json',dict(at=utc(),source_path=str(SOURCE),
        source_version='EvalPlus MbppPlus-v0.1.0, original base assertions only; not the EvalPlus plus tests',
        source_url='https://github.com/evalplus/mbppplus_release/releases/tag/v0.1.0',
        upstream_version_note='v0.1.0 legacy 399-task vendor cache; upstream v0.2.0 later reduced to 378; no post-inference filtering or source substitution',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),source_base_tasks=len(source),
        retained_base_tasks=len(rows),infills=len(rows),excluded=excluded,canonical_checks=checks,
        extraction='one single-physical-line AST statement inside entry function per base, SHA task-ID selection',
        overlap_check='full program AST and function-body AST after removing docstrings; shared trivial bodies excluded',
        dev_bases=164,retained_exact_ast_overlap=0,
        project_use_audit='git log --all --grep=mbpp and tracked docs/manifests/protocols: no prior head/threshold selection found; source is vendor Qwen evaluator cache',
        limitations=['AST exact checks do not prove absence of semantic duplicates','pretraining contamination is unknown',
                     'original MBPP assertions are weaker than EvalPlus plus tests','canonical-health exclusions fixed before model inference',
                     'legacy dataset may contain oracle defects beyond canonical-health screening; original assertions only'],
        methods_frozen_before_inference=True))
    print(json.dumps(dict(independent_rows=len(rows),excluded=len(excluded))))


if __name__=='__main__':
    build()
