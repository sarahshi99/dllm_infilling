#!/usr/bin/env bash
# One supervisor. Join running workers instead of starting duplicate model processes.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${DREAMON_SCALAR_OUT:-$PWD/analysis_outputs/dreamon_scalar_confidence_20261216_v1}"
mkdir -p "$out/local"
exec 8>"$out/local/supervisor.lock"
flock -n 8 || { echo 'already supervised'; exit 0; }
exec >>"$out/local/resume.log" 2>&1
trap 'echo "$?" > "$out/local/resume.exit"' EXIT
date -u
echo "supervisor $$ git $(git rev-parse HEAD)"
export OPENBLAS_NUM_THREADS=1
run_or_join() {
  local stage=$1 session=dreamon_scalar_20261216_$1
  if ! tmux has-session -t "=$session" 2>/dev/null; then
    bash experiments/scalar_confidence/launch.sh "$stage"
  fi
  while tmux has-session -t "=$session" 2>/dev/null; do sleep 5; done
  test "$(cat "$out/local/$stage.exit")" = 0
}
if [ ! -f "$out/split.json" ]; then
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.split
fi
if [ ! -f "$out/decision.json" ] || tmux has-session -t '=dreamon_scalar_20261216_teacher' 2>/dev/null; then
  run_or_join teacher
fi
choice=$(/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['decision'])" "$out/decision.json")
echo "$(date -u) $choice"
if [ "$choice" = TRAIN ]; then
  if [ ! -f "$out/timing_window.json" ]; then
    if ! tmux has-session -t '=dreamon_scalar_20261216_student' 2>/dev/null; then
      (
        flock 9
        while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -lt 2048 ]; do sleep 20; done
        CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m pytest -q tests/threshold_eval/test_scalar_confidence.py tests/threshold_eval/test_fixed_candidate.py tests/threshold_eval/test_local_score.py | tee "$out/local/regression.log"
      ) 9>"$out/local/pipeline.lock"
    fi
    run_or_join student
  fi
else
  test "$choice" = STOP_CURRENT_RECIPE
fi
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.analyze
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -m experiments.scalar_confidence.verify
date -u
