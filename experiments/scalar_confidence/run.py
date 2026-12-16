"""One experiment worker and model per phase. See launch.sh for the outer lock."""
import fcntl
import json
import os
import platform
import sys
import time
import traceback
import torch
from experiments.threshold_eval.common import gpu_observation
from experiments.local_score import run as previous
from .common import OUT, LOCAL, PROTOCOL, atomic_json, fixed, progress, refs, utc
from .decoder import Engine


def available():
    while True:
        obs = gpu_observation()
        assert len(obs['devices']) == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == '0'
        total,used = map(int,obs['devices'][0].split(',')[3:5])
        with (LOCAL/'allocation.jsonl').open('a') as fp:
            print(json.dumps(obs), file=fp)
        if total-used >= 19*1024:
            return obs
        progress('waiting_for_memory',free_MiB=total-used)
        time.sleep(30)


def run(stage):
    marker = OUT/('decision.json' if stage == 'teacher' else 'timing_window.json')
    if marker.exists():
        return progress('already_complete',stage=stage)
    if stage != 'teacher':
        assert json.loads((OUT/'decision.json').read_text())['decision'] == 'TRAIN'
    session = LOCAL/f'{stage}-{time.time_ns()}-{os.getpid()}'
    session.mkdir()
    commit = fixed.version()
    controls,pool = refs()
    initial = available()
    progress('loading',stage=stage,commit=commit,session=session.name)
    previous.LOCAL, previous.OUT = LOCAL, OUT
    ref,cases = previous.load(session)
    ref.hook.remove()
    engine = Engine(ref.model,ref.tokenizer,ref.head,ref.special)
    del ref
    fixed.OUT, fixed.LOCAL = OUT, LOCAL
    engine.head.eval().requires_grad_(False)
    assert not engine.model.training and not engine.head.head.training
    assert not any(p.requires_grad for m in (engine.model,engine.head) for p in m.parameters())
    env = json.loads((session/'environment.json').read_text())
    env.update(initial=initial,session=session.name,command=sys.orig_argv,platform=platform.platform(),
               model=PROTOCOL['model'],head=PROTOCOL['head'],data_revision=PROTOCOL['data_revision'],
               threads=torch.get_num_threads(),tokenizers_parallelism=os.getenv('TOKENIZERS_PARALLELISM'))
    target = OUT/f'environment_{stage}.json'
    atomic_json(target,env)
    db = fixed.Store()
    try:
        if stage == 'teacher':
            from .teacher import run_teacher
            run_teacher(engine,cases,controls,pool,db,commit)
        else:
            if stage == 'student':
                from .student import run_student
                run_student(engine,cases,controls,db,commit)
            from .timing import benchmark
            benchmark(engine,cases,controls,pool,session,commit)
        progress('complete',stage=stage)
    finally:
        engine.hook.remove()
        db.db.close()
        env.update(finished=utc(),final=gpu_observation(),peak_reserved=torch.cuda.max_memory_reserved(),
                   peak_allocated=torch.cuda.max_memory_allocated())
        atomic_json(session/'environment.json',env)
        atomic_json(target,env)


if __name__ == '__main__':
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'model.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(sys.argv[1])
        except Exception:
            progress('failed',error=traceback.format_exc())
            raise
