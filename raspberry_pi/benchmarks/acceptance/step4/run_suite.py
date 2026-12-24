import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from datetime import datetime, timezone


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def run(command, log=None):
    if log is None:
        subprocess.run(command, check=True)
        return
    with log.open('w', encoding='utf-8') as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)


def device_state():
    return {'utc': utc(), **{
        name: subprocess.run(['vcgencmd', command], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, check=False).stdout.strip()
        for name, command in [('temperature', 'measure_temp'), ('throttled', 'get_throttled')]
    }}


def checksum(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def signal_test(binary, log, sent):
    with subprocess.Popen([binary, '--signal-test'], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        first = process.stdout.readline()
        if 'READY' not in first:
            raise RuntimeError(f'Signal smoke test did not start: {first}')
        process.send_signal(sent)
        try:
            second, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
    log.write_text(first + second, encoding='utf-8')
    if process.returncode != 0 or 'PASS graceful exit and consumer joined' not in second:
        raise RuntimeError(f'Signal smoke test failed: {sent.name}')


def parse_summary(log):
    output = log.read_text(encoding='utf-8')
    number = lambda name: float(re.search(r'(?m)\b' + name + r'=([0-9.]+)', output)[1])
    return dict(submitted=int(number('submitted')), completed=int(number('completed')),
                dropped=int(number('dropped')), elapsed_ms=number('elapsed_ms'), fps=number('fps'),
                p50_ms=number('p50_ms'), p99_ms=number('p99_ms'),
                queue_wait_mean_ms=number('queue_wait_mean_ms'))


def case(context, label, threads, pinned, capacity, mode, rounds):
    root, verifier, benchmark, inputs, prior, compare = context
    prefix = ['taskset', '-c', '0-2'] if pinned else ['taskset', '-c', '0-3']
    cpu = '3' if pinned else '-1'
    case_dir = root / label
    case_dir.mkdir()
    print(f'CASE START {label} {utc()}', flush=True)

    verification = case_dir / 'verify'
    run([*prefix, verifier, *inputs, verification, str(threads), str(capacity), cpu], case_dir / 'verify.log')
    run([sys.executable, compare, prior / 'verify_candidate', verification, inputs[-1],
         case_dir / 'regression_images.csv'], case_dir / 'regression.txt')
    print(f'CASE REGRESSION PASS {label} {utc()}', flush=True)

    before = device_state()
    try:
        run([*prefix, benchmark, *inputs, case_dir / 'timing', str(threads), str(capacity), cpu, mode,
             str(rounds)], case_dir / 'timing.log')
    finally:
        after = device_state()
        (case_dir / 'temperature.json').write_text(json.dumps(dict(before=before, after=after), indent=2))

    results = parse_summary(case_dir / 'timing.log')
    settings = dict(case=label, threads=threads, pinned=pinned, capacity=capacity, mode=mode,
                    temperature_before=before['temperature'], temperature_after=after['temperature'],
                    throttled_before=before['throttled'], throttled_after=after['throttled'])
    results = {**settings, **results}
    expected_consumer = '0,1,2' if pinned else '0,1,2,3'
    expected_producer = '3' if pinned else '0,1,2,3'
    log = (case_dir / 'timing.log').read_text(encoding='utf-8')
    if f'producer_cpus={expected_producer} consumer_cpus={expected_consumer}' not in log:
        raise RuntimeError(f'CPU masks did not match the plan: {label}')
    masks = (case_dir / 'timing/ort_thread_masks.tsv').read_text(encoding='utf-8').splitlines()
    expected_mask = '0-2' if pinned else '0-3'
    if not masks or any(row.rsplit('\t', 1)[-1].strip() != expected_mask for row in masks):
        raise RuntimeError(f'ORT process contained an unexpected CPU mask: {label}')
    if results['completed'] < 300 or results['completed'] + results['dropped'] != results['submitted']:
        raise RuntimeError(f'Invalid counts: {label}')
    if mode == 'wait' and (results['completed'] != 300 or results['dropped'] != 0):
        raise RuntimeError(f'Thread sweep must time all 300 images: {label}')

    with (root / 'summary.csv').open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=results.keys())
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(results)
    print(f"CASE PASS {label} fps={results['fps']:.6f} p50_ms={results['p50_ms']:.6f} "
          f"p99_ms={results['p99_ms']:.6f} completed={results['completed']} dropped={results['dropped']} {utc()}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    for argument in ('ort', 'model', 'images', 'step3_run', 'output'):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    lab = Path(__file__).resolve().parent
    source = lab.parents[2]
    prior = args.step3_run.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir()
    ort = args.ort.resolve(strict=True)
    model = args.model.resolve(strict=True)
    baseline_log = (prior.parent / 'console.log').read_text(encoding='utf-8')
    for path in (model, ort / 'lib/libonnxruntime.so', source / 'input_normalization.hpp'):
        digest = checksum(path)
        if not re.search(r'^' + digest + r'  ', baseline_log, re.M):
            raise RuntimeError(f'Step 3 SHA-256 mismatch: {path}')
    if (prior / 'regression_step1.txt').read_text().splitlines()[-1] != 'PASS exact_regression=15/15':
        raise RuntimeError('Missing accepted Step 3 output')
    print(f'START {utc()}', flush=True)
    run(['uname', '-a'])
    run(['taskset', '-pc', str(os.getpid())])
    acceptance = source / 'benchmarks/acceptance'
    image_dir = root / 'inputs'
    run([sys.executable, acceptance / 'prepare_inputs.py', '--flat-input', args.images,
         '--output', image_dir])
    image_list = image_dir / 'images.txt'
    for filename in ('images.txt', 'image_manifest.csv'):
        if (image_dir / filename).read_text() != (prior / 'inputs' / filename).read_text():
            raise RuntimeError(f'Step 3 acceptance input mismatch: {filename}')

    flags = ['-DCMAKE_BUILD_TYPE=RelWithDebInfo', '-DCMAKE_CXX_FLAGS=-fno-omit-frame-pointer',
             '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', f'-DONNXRUNTIME_ROOT={ort}']
    for directory, build, targets in [(source, root / 'build-production', ['gpio_test']),
                                      (acceptance, root / 'build', ['step4_benchmark', 'step4_verify'])]:
        run(['cmake', '-S', directory, '-B', build, *flags])
        run(['cmake', '--build', build, '--target', *targets, '-j2'])
    benchmark = root / 'build/step4/step4_benchmark'
    verifier = root / 'build/step4/step4_verify'
    run([benchmark, '--queue-test'], root / 'queue_test.txt')
    for sent in (signal.SIGINT, signal.SIGTERM):
        signal_test(benchmark, root / f'{sent.name}.txt', sent)
    print(f'QUEUE AND SIGNAL CHECKS PASS {utc()}', flush=True)

    context = root, verifier, benchmark, [model, image_dir, image_list], prior, lab / 'compare.py'
    matrix = []
    for threads in range(1, 5):
        for pinned in ((False, True) if threads % 2 else (True, False)):
            label = f'threads{threads}_{"bound" if pinned else "unbound"}'
            matrix.append(case(context, label, threads, pinned, 1, 'wait', 20))

    selected = max(matrix, key=lambda row: (row['fps'], -row['p99_ms']))
    (root / 'queue_selection.json').write_text(json.dumps(selected, indent=2))
    for capacity in (1, 2):
        case(context, f'queue{capacity}_drop', selected['threads'], selected['pinned'], capacity, 'drop', 30)
    print(f'COMPLETE {utc()}', flush=True)


if __name__ == '__main__':
    main()
