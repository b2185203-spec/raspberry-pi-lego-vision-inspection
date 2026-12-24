#!/usr/bin/env bash
# Run in a new output directory with absolute input paths.
set -euo pipefail
lab=$1
prior=$2
fp32=$3
p3=$4
here=$(dirname "$(realpath "$0")")
inputs="$lab/run/inputs"
for name in fp32 int8; do
    args=("$lab" "$prior" "$fp32")
    if [[ $name == int8 ]]; then args+=("$p3"); fi
    bash "$here/regress.sh" "${args[@]}"
    grep -qx 'PASS exact_regression=15/15' "$name.txt"
done

for name in fp32 int8; do
    model=$fp32
    if [[ $name == int8 ]]; then model=$p3; fi
    echo "START $name $(date -u +%FT%TZ)"
    vcgencmd measure_temp
    vcgencmd get_throttled
    taskset -c 0-3 "$lab/run/build/step4/step4_benchmark" "$model" "$inputs" \
        "$inputs/images.txt" "$name-timing" 3 1 -1 wait 20 > "$name-timing.log" 2>&1
    vcgencmd measure_temp
    vcgencmd get_throttled
    grep 'warmup=20' "$name-timing.log"
    grep 'submitted=300 completed=300 dropped=0' "$name-timing.log"
    echo "DONE $name $(date -u +%FT%TZ)"
done
