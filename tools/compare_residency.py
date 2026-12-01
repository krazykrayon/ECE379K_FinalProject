"""Compare staged and resident CUDA stitching with alternating measured runs."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

from benchmark import capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--features', type=int, default=1800)
    parser.add_argument('--levels', type=int, default=6)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--output', type=Path, default=Path('results/residency'))
    args = parser.parse_args()
    if not (2 <= len(args.images) <= 32 and 1 <= args.threads <= 256 and
            16 <= args.features <= 5000 and 1 <= args.levels <= 32 and 1 <= args.runs <= 1000):
        parser.error('Invalid image count, thread count, features, levels or runs')
    executable = str(args.executable.resolve(strict=True))
    images = [str(path.resolve(strict=True)) for path in args.images]
    output = args.output / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        'cpu': capture(['lscpu']), 'gpu': capture(['nvidia-smi']),
        'git': capture(['git', 'rev-parse', 'HEAD']),
        'binary_sha256': hashlib.sha256(Path(executable).read_bytes()).hexdigest(),
        'input_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in images},
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for pattern in ('src/*.cpp', 'gpu/*', 'include/stitch/*.hpp')
                          for p in sorted(Path('.').glob(pattern)) if p.is_file()},
        'threads': args.threads, 'features': args.features, 'levels': args.levels,
        'warmups_per_mode': 1, 'measured_runs_per_mode': args.runs,
        'thread_placement': 'OS scheduling; no explicit affinity', 'commands': []}
    measured = {'staged': [], 'resident': []}
    try:
        for run in range(args.runs + 1):
            order = ('staged', 'resident') if run % 2 == 0 else ('resident', 'staged')
            for mode in order:
                report = output / '{}-{}.json'.format(mode, run)
                command = [executable, 'stitch', str(output / (mode + '.png')), *images,
                           '--backend', 'cuda', '--gpu-resident', str(int(mode == 'resident')),
                           '--threads', str(args.threads), '--features', str(args.features),
                           '--levels', str(args.levels), '--report', str(report)]
                start = time.perf_counter()
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        universal_newlines=True, timeout=600)
                process_ms = (time.perf_counter() - start) * 1000
                metadata['commands'].append({'command': command, 'returncode': result.returncode,
                                             'stdout': result.stdout, 'stderr': result.stderr,
                                             'warmup': run == 0})
                if result.returncode:
                    raise RuntimeError(result.stderr)
                values = json.loads(report.read_text())['timings_ms']
                downstream = values['pipeline'] - sum(values[k] for k in ('features', 'matching', 'homography'))
                if run:
                    measured[mode].append({'pipeline_ms': values['pipeline'],
                                           'downstream_ms': downstream, 'process_ms': process_ms})
                print('{} {}: pipeline {:.3f} ms, downstream {:.3f} ms'.format(
                    mode, 'warmup' if run == 0 else run, values['pipeline'], downstream), flush=True)
        rows = []
        for mode in ('staged', 'resident'):
            row = {'mode': mode, 'runs': args.runs}
            row.update({key: statistics.median(v[key] for v in measured[mode])
                        for key in ('pipeline_ms', 'downstream_ms', 'process_ms')})
            rows.append(row)
        for row in rows:
            row['pipeline_speedup_vs_staged'] = rows[0]['pipeline_ms'] / row['pipeline_ms']
            row['downstream_speedup_vs_staged'] = rows[0]['downstream_ms'] / row['downstream_ms']
            row['process_speedup_vs_staged'] = rows[0]['process_ms'] / row['process_ms']
        with (output / 'summary.csv').open('x', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(output / 'summary.csv')
    finally:
        (output / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
