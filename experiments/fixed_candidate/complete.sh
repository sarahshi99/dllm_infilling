#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_out=analysis_outputs/dreamon_fixed_candidate_20261201_v1
task_python=/home/shx/projects/dllm_infilling/.venvs/dreamon-repro/bin/python
trap 'echo $? > "$task_out/local/complete.exit"' EXIT
while [[ ! -f "$task_out/local/develop.exit" ]]; do
    sleep 20
done
if [[ $(cat "$task_out/local/develop.exit") != 0 ]]; then
    echo 'Development failed; inspect local/develop.log. No dependent experiment started.'
    exit 1
fi
"$task_python" -m experiments.fixed_candidate.verify_actions
"$task_python" -m experiments.fixed_candidate.finish --phase all
"$task_python" -m experiments.fixed_candidate.deliver
