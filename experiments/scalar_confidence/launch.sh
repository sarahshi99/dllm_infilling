#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
case "${1:-}" in teacher|student|timing) stage=$1 ;; *) echo 'choose teacher, student or timing' >&2; exit 2 ;; esac
dir="${DREAMON_SCALAR_OUT:-$PWD/analysis_outputs/dreamon_scalar_confidence_20261216_v1}/local"
mkdir -p "$dir"
name="dreamon_scalar_20261216_$stage"
if [ "${2:-}" != worker ] && tmux has-session -t "=$name" 2>/dev/null; then echo "running $name"; exit 0; fi
export SCALAR_LOG_DIR="$dir"
if [ "${2:-}" != worker ]; then
  tmux new-session -d -s "$name" -c "$PWD" -e "DREAMON_SCALAR_OUT=$(dirname "$dir")" "bash experiments/scalar_confidence/launch.sh $stage worker"
  echo "$name  $dir/$stage.log"
  exit 0
fi
exec >>"$dir/$stage.log" 2>&1
exec 9>"$dir/pipeline.lock"
flock -n 9 || { echo 'another stage owns the experiment lock'; exit 1; }
trap 'echo "$?" > "$dir/$stage.exit"' EXIT
date -u
echo "pid=$$ stage=$stage git=$(git rev-parse HEAD)"
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.scalar_confidence.run "$stage"
