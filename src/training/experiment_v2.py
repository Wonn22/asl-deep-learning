"""One-variable experiments against the v2 Custom CNN baseline (validation only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import FunctionType

from src.training import trainval_v2 as v2
from src.models.model_zoo import build_architecture

BASELINE_RUN = v2.ROOT / 'results/model_stage/20261026/trainval_v2_baselines_run01/custom_cnn'
THIS_SOURCE = 'src/training/experiment_v2.py'
EXPERIMENTS = {
    'e1': dict(
        model_id='custom_cnn',
        overrides=dict(learning_rate=0.0003),
        reason='Baseline validation loss rises after the selected epoch 6 while training loss falls.',
        decision_rule='Descriptively compare best validation loss and validation accuracy at the '
                      'selected epoch. Mixed directions are mixed signals; one seed is indicative only.',
    ),
    'e2': dict(
        model_id='custom_cnn',
        overrides=dict(augmentation='disabled'),
        reason='Measure the contribution of training augmentation to validation performance.',
        decision_rule='Compare validation loss and accuracy at the selected epoch. '
                      'Training metrics use different input augmentation policies.',
    ),
    'e3': dict(
        model_id='custom_cnn',
        overrides=dict(dropout=0.5),
        reason='Measure whether stronger dropout reduces overfitting on the fixed split.',
        decision_rule='Compare validation loss and accuracy at the selected epoch '
                      'and inspect the training and validation curves.',
    ),
}

def experiment_config(experiment: str) -> dict:
    spec = EXPERIMENTS[experiment]
    return dict(v2.configuration(spec['model_id']), **spec['overrides'], experiment_id=experiment)


def verify_single_variable(experiment: str, baseline_run: Path = BASELINE_RUN) -> dict:
    """Return {key: [baseline, experiment]}; raise unless only the declared override differs."""
    baseline = json.loads((baseline_run / 'config.json').read_text(encoding='utf-8'))
    config = experiment_config(experiment)
    if experiment == 'e3' and 'dropout' not in baseline:
        baseline['dropout'] = build_architecture(config['model_id']).model.dropout.p
    changed = {k: [baseline.get(k), config.get(k)] for k in sorted(set(baseline) | set(config))
               if k != 'experiment_id' and (k not in baseline or k not in config or baseline[k] != config[k])}
    if set(changed) != set(EXPERIMENTS[experiment]['overrides']) or len(changed) != 1:
        raise ValueError(f'Experiment must change exactly one baseline setting, found {changed}')
    provenance = json.loads((baseline_run / 'provenance.json').read_text(encoding='utf-8'))
    hashes = provenance['source_sha256']
    if set(hashes) != set(v2.SOURCES):
        raise ValueError('Baseline source inventory differs from the v2 runner')
    drift = [name for name in v2.SOURCES if v2.artifacts._sha256(v2.ROOT / name) != hashes[name]]
    if drift:
        raise ValueError(f'Training source differs from the baseline run: {drift}')
    return changed


def _with_globals(function, namespace):
    return FunctionType(function.__code__, namespace, function.__name__,
                        function.__defaults__, function.__closure__)


def _with_e3_dropout(builder):
    spec = EXPERIMENTS['e3']

    def build(model_id, *args, **kwargs):
        if model_id != spec['model_id']:
            raise ValueError('E3 dropout is defined only for Custom CNN')
        handle = builder(model_id, *args, **kwargs)
        handle.model.dropout.p = spec['overrides']['dropout']
        return handle

    return build


def load_e3_checkpoint(path, map_location='cpu'):
    """Load E3 with its registered dropout and the usual fingerprint validation."""
    namespace = dict(v2.load_checkpoint.__globals__, build_architecture=_with_e3_dropout(build_architecture))
    handle, metadata = _with_globals(v2.load_checkpoint, namespace)(path, map_location)
    config = metadata['training_config']
    if config.get('experiment_id') != 'e3' or config.get('dropout') != handle.model.dropout.p:
        raise ValueError('Checkpoint does not declare the E3 dropout')
    return handle, metadata


def run(experiment: str, output: Path, dataset_root: Path, resume: bool = False) -> dict:
    spec = EXPERIMENTS[experiment]
    changed = verify_single_variable(experiment)
    v2.check_ancestry(output.absolute())
    output = output.resolve(strict=False)
    baseline = BASELINE_RUN.resolve(strict=True)
    if output == baseline or output.is_relative_to(baseline) or baseline.is_relative_to(output):
        raise ValueError('Output overlaps the baseline run or its ancestors')
    provenance = json.loads((baseline / 'provenance.json').read_text(encoding='utf-8'))
    device = v2.select_device('auto')
    versions = dict(python=v2.platform.python_version(), torch=str(v2.torch.__version__),
                    torchvision=str(v2.torchvision.__version__), numpy=v2.np.__version__,
                    pillow=__import__('PIL').__version__, matplotlib=v2.artifacts.matplotlib.__version__)
    if (device.type != 'cuda' or provenance['device'] != str(device)
            or provenance['gpu'] != v2.torch.cuda.get_device_name(device)
            or provenance['versions'] != versions):
        raise ValueError('Experiment requires the same CUDA device and dependency versions as the baseline')

    record = dict(experiment_id=experiment, changed=changed, reason=spec['reason'],
                  decision_rule=spec['decision_rule'], baseline_run=str(BASELINE_RUN),
                  argv=[sys.executable, '-B', '-m', 'src.training.experiment_v2',
                        '--experiment', experiment, '--dataset-root', str(dataset_root.resolve()),
                        '--output', str(output)],
                  note='Training config records the effective experimental settings. Shared provenance '
                       'describes the pinned bundle and baseline runner.')

    if resume:
        marker = json.loads((output / 'preflight_report.json').read_text(encoding='utf-8')).get('experiment')
        if marker is None or marker['experiment_id'] != experiment or marker['changed'] != changed:
            raise ValueError('Resume target is not this experiment')

    def build_loaders(*args, **kwargs):
        loaders = v2.build_train_val_loaders(*args, **kwargs)
        verified = loaders.verified
        if (verified.summary_sha256 != provenance['bundle_summary_sha256']
                or verified.artifact_sha256 != provenance['artifact_sha256']):
            raise ValueError('Experiment train/validation bundle differs from the baseline')
        if spec['overrides'].get('augmentation') == 'disabled':
            loaders.train.dataset.is_train = False
        return loaders

    # Keep the historical runner bytes and its module globals intact.
    isolated = dict(v2.run.__globals__)
    check_model = v2.preflight
    if experiment == 'e3':
        isolated.update(build_model=_with_e3_dropout(v2.build_model), load_checkpoint=load_e3_checkpoint)
        isolated['reconcile_best'] = _with_globals(v2.reconcile_best, isolated)
        check_model = _with_globals(v2.preflight, isolated)

    def preflight(*args):
        return dict(check_model(*args), experiment=record)

    isolated.update(configuration=lambda model_id: experiment_config(experiment), preflight=preflight,
                    build_train_val_loaders=build_loaders, SOURCES=(*v2.SOURCES, THIS_SOURCE))
    runner = _with_globals(v2.run, isolated)
    return runner(spec['model_id'], dataset_root, v2.ROOT / v2.BUNDLE, output, resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=EXPERIMENTS, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dataset-root', type=Path, default=Path('archive'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check', action='store_true', help='verify the single changed variable, then exit')
    args = parser.parse_args()
    if args.check:
        print(json.dumps(verify_single_variable(args.experiment)))
        return
    if args.output is None:
        parser.error('--output is required unless --check is given')
    report = run(args.experiment, args.output, args.dataset_root, args.resume)
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
