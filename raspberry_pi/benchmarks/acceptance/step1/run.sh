#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 && $# != 5 )); then
    echo "Usage: bash $0 ONNXRUNTIME_ROOT MODEL INPUT_REPO NEW_OUTPUT_DIR [FLAT_IMAGE_DIR]" >&2
    exit 2
fi

acceptance=$(cd -- "$(dirname -- "$0")/.." && pwd)
ort=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
input_repo=$(realpath -e -- "$3")
mkdir -- "$4"
out=$(realpath -e -- "$4")
exec > >(tee "$out/runner.log") 2>&1

printf 'Started UTC: '; date -u +%FT%TZ
printf 'Device: '; tr -d '\0' </proc/device-tree/model; printf '\n'
uname -a
sha256sum -- "$model" "$ort/lib/libonnxruntime.so"

input_args=(--repository-root "$input_repo")
if (( $# == 5 )); then
    input_args+=(--flat-input "$5")
fi
python3 "$acceptance/prepare_inputs.py" "${input_args[@]}" --output "$out/inputs"

set -x
cmake -S "$acceptance" -B "$out/build" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_CXX_FLAGS=-fno-omit-frame-pointer -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DONNXRUNTIME_ROOT="$ort"
cmake --build "$out/build" --target step1_benchmark step1_verify acceptance_verify acceptance_verify_instrumented -j2
set +x

inputs=("$model" "$out/inputs" "$out/inputs/images.txt")
"$out/build/acceptance_verify" "${inputs[@]}" "$out/verify_direct"
"$out/build/acceptance_verify_instrumented" "${inputs[@]}" "$out/verify_reference"
"$out/build/step1/step1_verify" "${inputs[@]}" "$out/verify_step1"
{
    diff -qr --exclude=board_corners.csv --exclude=mask.u8 --exclude=tensor.f32 \
        "$out/verify_direct" "$out/verify_step1" || exit 1
    diff -qr "$out/verify_reference" "$out/verify_step1" || exit 1
    echo 'PASS: exact output agreement on 15/15 acceptance images'
} | tee "$out/regression.txt"

temperature() {
    {
        date -u +%FT%TZ
        vcgencmd measure_temp || printf 'measure_temp exit=%s\n' "$?"
        vcgencmd get_throttled || printf 'get_throttled exit=%s\n' "$?"
    } 2>&1 | tee "$out/temperature_$1.txt"
}

benchmark="$out/build/step1/step1_benchmark"
temperature before
if "$benchmark" "${inputs[@]}" "$out/latency" | tee "$out/baseline.txt"; then
    temperature after
else
    temperature after
    exit 1
fi

if [[ -r /proc/sys/kernel/perf_event_paranoid ]]; then
    printf 'perf_event_paranoid=' | tee "$out/perf_status.txt"
    cat /proc/sys/kernel/perf_event_paranoid | tee -a "$out/perf_status.txt"
fi
if perf record -F 99 -g -o "$out/perf.data" -- "$benchmark" "${inputs[@]}" "$out/perf_latency" \
    >"$out/perf_record.txt" 2>&1; then
    if perf report --stdio --no-children --sort symbol -i "$out/perf.data" \
        >"$out/perf_baseline.txt" 2>"$out/perf_report_errors.txt"; then
        awk '/^[[:space:]]*[0-9]+\.[0-9]+%/ {if (++n <= 10) print}' \
            "$out/perf_baseline.txt" | tee "$out/perf_top10.txt"
        if [[ ! -s "$out/perf_top10.txt" ]]; then
            echo 'perf report contained no ranked symbols. Use six-stage results.' | tee -a "$out/perf_status.txt"
        fi
    else
        cat "$out/perf_report_errors.txt"
        echo 'perf report failed. Use six-stage results.' | tee -a "$out/perf_status.txt"
    fi
else
    cat "$out/perf_record.txt"
    echo 'perf record failed. Use six-stage results.' | tee -a "$out/perf_status.txt"
fi
printf 'Finished UTC: '; date -u +%FT%TZ
