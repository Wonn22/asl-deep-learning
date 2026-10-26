"""Run the three authorized v2 baselines sequentially; stop on any failure."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ('custom_cnn', 'resnet18', 'mobilenet_v3_small')


def write(path: Path, data: dict):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def preservation():
    """Hash allowed protected metadata/results; stat only the approved images."""
    names = ('summary.json', 'train.csv', 'val.csv', 'class_mapping.json', 'preprocessing.json')
    files = [ROOT / 'data/splits' / bundle / name for bundle in
             ('primary27_seed42', 'primary27_trainval_v2_seed42') for name in names]
    files += [p for p in (ROOT / 'data/splits/primary27_trainval_candidate_v2_01').iterdir() if p.is_file()]
    for model in ('custom_cnn', 'resnet18'):
        directory = ROOT / f'results/model_stage/20261025/{model}_baseline_run01'
        if not directory.is_dir():
            raise FileNotFoundError('Historical run directory missing')
        files += [p for p in directory.rglob('*') if p.is_file()]
    pins = {}
    for path in sorted(files):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        pins[str(path.relative_to(ROOT))] = digest.hexdigest()
    paths = []
    for split in ('train', 'val'):
        with (ROOT / 'data/splits/primary27_trainval_v2_seed42' / f'{split}.csv').open(newline='', encoding='utf-8') as stream:
            paths.extend(row['relative_path'] for row in csv.DictReader(stream))
    if len(paths) != 68850 or len(set(paths)) != 68850:
        raise ValueError('Approved raw-stat pool does not contain exactly 68,850 paths')
    digest = hashlib.sha256()
    for relative in sorted(paths):
        info = (ROOT / 'archive' / relative).lstat()
        digest.update(f'{relative}:{info.st_size}:{info.st_mtime_ns}:{info.st_ino}\n'.encode())
    return dict(protected_artifact_sha256=pins, approved_image_count=len(paths), raw_stat_sha256=digest.hexdigest())


def execute(output_root: Path):
    output_root = output_root.absolute()
    # The controller may create only a new run directly under model_stage/date.
    expected_parent = ROOT / 'results/model_stage/20261026'
    if output_root.parent.resolve() != expected_parent.resolve():
        raise ValueError('Output must be a new dedicated run under results/model_stage/20261026')
    output_root.mkdir(parents=True, exist_ok=False)
    status_path = output_root / 'queue_status.json'
    state = dict(status='running', controller_pid=os.getpid(), current_model=None, child_pid=None,
                 created_at_utc=datetime.now(timezone.utc).isoformat(), models=list(ORDER), completed=[],
                 test_partition_access='not_used', automatic_retry=False, automatic_tuning=False,
                 controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 runner_sha256=hashlib.sha256((ROOT / 'src/training/trainval_v2.py').read_bytes()).hexdigest())
    def source_pins():
        return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT / 'src').rglob('*.py'))}
    state['source_sha256'] = source_pins()
    write(status_path, state)
    child = None
    try:
        before = preservation()
        write(output_root / 'preservation_before.json', before)
        for model in ORDER:
            if source_pins() != state['source_sha256']:
                raise ValueError('Source changed during the queue; refusing mixed-protocol next model')
            output = output_root / model
            command = [sys.executable, '-B', '-m', 'src.training.trainval_v2', '--model', model,
                       '--dataset-root', str(ROOT / 'archive'), '--bundle', str(ROOT / 'data/splits/primary27_trainval_v2_seed42'),
                       '--output', str(output)]
            state.update(current_model=model, command=command)
            write(status_path, state)
            with (output_root / (model + '.log')).open('x', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                state['child_pid'] = child.pid
                write(status_path, state)
                code = child.wait()
            child = None
            if code != 0:
                raise RuntimeError(f'{model} failed with exit code {code}; queue stopped, no automatic retry')
            report = json.loads((output / 'run_report.json').read_text(encoding='utf-8'))
            if report['status'] not in {'early_stopped', 'completed_max_epochs'} or report['checkpoint_verification']['passed'] is not True:
                raise RuntimeError('Model ended without verified terminal artifacts; queue stopped')
            after = preservation()
            write(output_root / f'preservation_after_{model}.json', dict(unchanged=after == before, **after))
            if after != before:
                raise RuntimeError('Protected metadata/results/raw stats changed; queue stopped')
            state['completed'].append(dict(model=model, status=report['status'], epochs=report['epochs_completed'],
                                           best_epoch=report['best_epoch'], validation=report['best_validation'],
                                           actual_training_duration_seconds=report['actual_training_duration_seconds'],
                                           report=str(output / 'run_report.json')))
            state['child_pid'] = None
            write(status_path, state)
        state.update(status='completed', current_model=None, finished_at_utc=datetime.now(timezone.utc).isoformat())
        write(status_path, state)
        write(output_root / 'baseline_summary.json', dict(state, metric_interpretation='validation_not_final_test'))
        return state
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error), finished_at_utc=datetime.now(timezone.utc).isoformat())
        write(status_path, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(execute(args.output_root), indent=2), flush=True)


if __name__ == '__main__':
    main()
