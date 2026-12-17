#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir="$PWD/analysis_outputs/dreamon_scalar_multiline_20261217_v1/local"
mkdir -p "$dir"
session=dreamon_scalar_multiline_20261217
if [[ "${1:-}" != worker ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then echo "running $session"; exit 0; fi
    tmux new-session -d -s "$session" -c "$PWD" 'bash experiments/scalar_confidence/multiline.sh worker'
    echo "$session $dir/run.log"
    exit 0
fi
exec 9>"$dir/launch.lock"
flock -n 9 || exit 1
if [[ -f "$dir/run.exit" ]]; then
    mv "$dir/run.exit" "$dir/run.exit.$(date -u +%Y%m%dT%H%M%SZ)"
fi
exec >>"$dir/run.log" 2>&1
trap 'echo "$?" > "$dir/run.exit"' EXIT
date -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python -u -m experiments.scalar_confidence.multiline run
