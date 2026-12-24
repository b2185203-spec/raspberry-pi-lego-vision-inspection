#!/usr/bin/env bash
# Arguments: Step 4 lab, accepted Step 3 run, FP32 model, candidate model (optional).
set -euo pipefail
lab=$1
prior=$2
inputs="$lab/run/inputs"
model=$3
name=fp32
reference="$prior/verify_candidate"
if [[ $# == 4 ]]; then
    name=int8
    model=$4
    reference=fp32
    grep -qx 'PASS exact_regression=15/15' fp32.txt
fi
grep -qx 'PASS exact_regression=15/15' "$prior/regression_step1.txt"
cmp "$inputs/images.txt" "$prior/inputs/images.txt"
stat -c '%n %s bytes' "$model"
sha256sum "$model"
taskset -c 0-3 "$lab/run/build/step4/step4_verify" "$model" "$inputs" "$inputs/images.txt" "$name" 3 1 -1 > "$name.log" 2>&1
python3 "$lab/raspberry_pi/benchmarks/acceptance/step4/compare.py" "$reference" "$name" "$inputs/images.txt" "$name.csv" | tee "$name.txt"
