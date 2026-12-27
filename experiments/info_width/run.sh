#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir="$PWD/analysis_outputs/dreamon_info_width_20261223_v1/local"
mkdir -p "$dir"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_MODULES_CACHE="$dir/modules" PYTHONDONTWRITEBYTECODE=1
py=/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python
case "$1" in
  smoke) export OMP_NUM_THREADS=48
    exec taskset -c 0-47 "$py" -u -m experiments.info_width.pilot smoke ;;
  pilot) export OMP_NUM_THREADS=48
    taskset -c 0-47 "$py" -u -m experiments.info_width.pilot pilot single >> "$dir/single.log" 2>&1 &
    left=$!
    taskset -c 96-143 "$py" -u -m experiments.info_width.pilot pilot multi >> "$dir/multi.log" 2>&1 &
    right=$!
    rc=0
    wait "$left" || rc=$?
    wait "$right" || rc=$?
    exit "$rc" ;;
  test) exec "$py" -m pytest -q -p no:cacheprovider tests/threshold_eval/test_info_width.py ;;
  judge|recheck) exec "$py" -u -m experiments.info_width.pilot "$1" ;;
  history|report) exec "$py" -u -m experiments.info_width.analysis "$1" ;;
  *) exit 2 ;;
esac
