"""Shared full-partition v2 baselines; original dedicated v1 runners stay intact."""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Import sets cuBLAS configuration before torch initialization and supplies the
# existing atomic artifact/RNG/history primitives, without executing its run().
from src.training import resnet18_baseline as artifacts
import numpy as np
import torch
import torchvision
from torchvision import models

from src.data.inspect_dataset import check_ancestry
from src.data.trainval import build_train_val_loaders
from src.models.model_zoo import MODEL_SPECS, build_model, model_metadata
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.engine import select_device, train_epoch, validate_epoch

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = 'data/splits/primary27_trainval_v2_seed42'
APPROVED_SUMMARY_SHA256 = '9b1187030d8360938479045567a5550bc45711bfe0ea1ac10b144075805b35ac'
COMMON = dict(seed=42, optimizer='AdamW', learning_rate=0.001, weight_decay=0.0001,
              learning_rate_schedule=None, batch_size=32, max_epochs=30, num_workers=0,
              loss='cross_entropy', early_stopping=dict(monitor='validation_loss', patience=5,
              min_delta=0.0, improvement='strict_less_than'), split_bundle=BUNDLE,
              trainable_layers='all_from_epoch_1', augmentation='locked_train_only',
              test_partition_access='not_used')
PARAMETERS = dict(custom_cnn=81803, resnet18=11190363, mobilenet_v3_small=1545531)
SOURCES = (*artifacts.SOURCE_PATHS, 'src/data/inspect_dataset.py', 'src/training/trainval_v2.py')
TERMINAL = {'early_stopped', 'completed_max_epochs'}


def configuration(model_id: str) -> dict:
    spec = MODEL_SPECS[model_id]
    return dict(copy.deepcopy(COMMON), model_id=model_id, initialization=spec.initialization,
                weights_enum=spec.weights_enum, stage='all_layers')


def weights_provenance(model_id: str) -> dict | None:
    name = MODEL_SPECS[model_id].weights_enum
    if name is None:
        return None
    enum, member = name.split('.')
    weights = getattr(getattr(models, enum), member)
    path = Path(torch.hub.get_dir()) / 'checkpoints' / weights.url.rsplit('/', 1)[-1]
    digest = artifacts._sha256(path)
    if not digest.startswith(path.stem.rsplit('-', 1)[-1]):
        raise ValueError('Pretrained cache digest does not match its official filename')
    return dict(enum=name, url=weights.url, cache_path=str(path), sha256=digest, size_bytes=path.stat().st_size)


def preflight(model_id, loaders, device, config) -> dict:
    handle = build_model(model_id, seed=config['seed'], load_pretrained=model_id != 'custom_cnn')
    model = handle.model.to(device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if (handle.spec.model_id != model_id or handle.effective_initialization != config['initialization']
            or handle.parameter_count != PARAMETERS[model_id] or count != handle.parameter_count):
        raise RuntimeError('Model identity/initialization/trainability differs from protocol')
    batch, labels = next(iter(loaders.val))
    model.eval()
    with torch.inference_mode():
        before = model(batch.to(device)).cpu()
    if before.shape != (len(labels), 27) or not torch.isfinite(before).all():
        raise RuntimeError('Preflight logits are not finite [B,27]')
    with tempfile.TemporaryDirectory(prefix='asl_v2_preflight_') as scratch:
        path = Path(scratch) / 'roundtrip.pt'
        save_checkpoint(path, handle, model, config, loaders.verified.class_mapping,
                        loaders.verified.preprocessing, {'scope': 'bounded_preflight_only'}, 0,
                        {'loss': float(torch.nn.functional.cross_entropy(before, labels)), 'accuracy': float((before.argmax(1) == labels).float().mean())})
        restored, _ = load_checkpoint(path, map_location=device)
        restored.model.eval()
        with torch.inference_mode():
            after = restored.model(batch.to(device)).cpu()
        if not torch.equal(before, after):
            raise RuntimeError('Checkpoint roundtrip changed logits')
        del restored
    loaders.train.dataset.set_epoch(0)
    inputs, targets = next(iter(loaders.train))
    model.train()
    logits = model(inputs.to(device))
    loss = torch.nn.functional.cross_entropy(logits, targets.to(device))
    if logits.shape != (len(targets), 27) or not torch.isfinite(loss):
        raise RuntimeError('Preflight train output/loss invalid')
    loss.backward()
    stem = next(m for m in model.modules() if isinstance(m, torch.nn.Conv2d))
    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    if head.out_features != 27 or any(m.weight.grad is None or not torch.isfinite(m.weight.grad).all()
                                   or not m.weight.grad.abs().sum().item() for m in (stem, head)):
        raise RuntimeError('Gradient did not reach stem and 27-class head')
    result = dict(status='passed', architecture=model_metadata(handle), trainable_parameters=count,
                  validation_logits_shape=list(before.shape), train_logits_shape=list(logits.shape),
                  checkpoint_reload_exact=True, gradient_reached_stem_and_head=True,
                  weights=weights_provenance(model_id), smoke_weights_reused=False)
    del model, handle, loss, logits
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def selected_state(history: list[dict], config: dict) -> tuple:
    best, best_epoch, count = None, None, 0
    if len(history) > config['max_epochs']:
        raise ValueError('History exceeds epoch budget')
    for epoch, row in enumerate(history, 1):
        if row['epoch'] != epoch or any(not math.isfinite(float(m[k])) for m in (row['train'], row['validation']) for k in ('loss', 'accuracy')):
            raise ValueError('History has invalid epoch or metric')
        improved = best is None or row['validation']['loss'] < best - config['early_stopping']['min_delta']
        if improved:
            best, best_epoch, count = row['validation']['loss'], epoch, 0
        else:
            count += 1
        if row['improved_validation_loss'] != improved or row['epochs_without_improvement'] != count:
            raise ValueError('History early-stopping selection is inconsistent')
        if count >= config['early_stopping']['patience'] and epoch < len(history):
            raise ValueError('History continued beyond early stopping')
    return best, best_epoch, count


def estimate(history, config):
    if len(history) < 2:
        return None
    first = history[:2]
    times = [r['epoch_seconds'] for r in first]
    remaining = config['max_epochs'] - 2
    return dict(remaining_epochs_at_estimate=remaining,
                first_two_train_seconds=[r['train_seconds'] for r in first],
                first_two_validation_seconds=[r['validation_seconds'] for r in first],
                remaining_seconds_range=[min(times) * remaining, max(times) * remaining],
                uncertainty='Two actual epochs; warmup, storage, load and early stopping change duration.')


def save_latest(output, handle, optimizer, loaders, state, config, provenance, rng=None):
    artifacts._atomic_torch_save(output / 'latest_resumable.pt', dict(
        schema_version=1, config=config, provenance=provenance,
        model_state_dict={k: v.detach().cpu() for k, v in handle.model.state_dict().items()},
        optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=None,
        rng_state=artifacts._rng_state(loaders.train) if rng is None else rng, stage='all_layers', **state))


def reconcile_best(output, handle, loaders, state, config, provenance, device):
    path = output / 'best_validation.pt'
    if state['epoch'] == 0:
        if path.exists():
            raise ValueError('Unexpected best artifact for epoch zero')
        return
    stale = not path.is_file()
    if not stale:
        loaded, metadata = load_checkpoint(path, map_location='cpu')
        if loaded.spec.model_id != config['model_id']:
            raise ValueError('Best model identity mismatch')
        if metadata['training_config'] != config or metadata['class_mapping'] != loaders.verified.class_mapping or metadata['preprocessing'] != loaders.verified.preprocessing:
            raise ValueError('Best checkpoint configuration/mapping/preprocessing mismatch')
        stale = metadata['epoch'] != state['best_epoch'] or metadata['validation']['loss'] != state['best_validation_loss']
    if stale:
        if state['best_epoch'] != state['epoch']:
            raise ValueError('Historical best missing/stale and cannot be reconstructed from latest')
        save_checkpoint(path, handle, handle.model, config, loaders.verified.class_mapping,
                        loaders.verified.preprocessing, provenance, state['best_epoch'],
                        state['history'][-1]['validation'], overwrite=path.exists())


def run(model_id: str, dataset_root: Path, bundle: Path, output: Path, resume: bool = False) -> dict:
    config = configuration(model_id)
    for path in (dataset_root.absolute(), bundle.absolute(), output.absolute()):
        check_ancestry(path)
    raw, bundle, output = dataset_root.resolve(strict=True), bundle.resolve(strict=True), output.resolve(strict=False)
    if bundle != (ROOT / BUNDLE).resolve(strict=True):
        raise ValueError('This runner requires the separately approved v2 bundle')
    protected = (raw, bundle, ROOT / 'data/splits/primary27_seed42', ROOT / 'data/splits/primary27_trainval_candidate_v2_01', ROOT / 'results/model_stage/20261025')
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Output overlaps protected data or historical runs')
    if resume:
        if not (output / 'latest_resumable.pt').is_file():
            raise FileNotFoundError('Resume needs an epoch-boundary checkpoint')
    elif output.exists():
        raise FileExistsError('Refusing to overwrite a run')
    loaders = build_train_val_loaders(raw, bundle, batch_size=config['batch_size'], num_workers=config['num_workers'], seed=config['seed'])
    summary = json.loads((bundle / 'summary.json').read_text(encoding='utf-8'))
    if (loaders.verified.summary_sha256 != APPROVED_SUMMARY_SHA256
            or summary.get('approval_status') != 'approved_for_trainval_baselines_with_documented_limitations'
            or (len(loaders.verified.train_rows), len(loaders.verified.val_rows)) != (56152, 12698)):
        raise ValueError('Bundle lacks the approved v2 membership/decision')
    if loaders.train.persistent_workers or loaders.train.batch_size != 32:
        raise ValueError('Loader differs from approved epoch/augmentation setup')
    device = select_device('auto')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    artifacts._seed_everything(config['seed'])
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        try:
            check = preflight(model_id, loaders, device, config)
            artifacts._json_write(output / 'preflight_report.json', check)
        except BaseException as error:
            artifacts._json_write(output / 'interruption.json', dict(status='preflight_failed', error=repr(error), test_partition_access='not_used'))
            raise
    # Preflight tensors never become the experiment starting checkpoint.
    handle = build_model(model_id, seed=config['seed'], load_pretrained=model_id != 'custom_cnn')
    handle.model.to(device)
    if any(not p.requires_grad for p in handle.model.parameters()) or handle.parameter_count != PARAMETERS[model_id]:
        raise RuntimeError('Fresh experiment model trainability/parameter count differs from preflight')
    optimizer = torch.optim.AdamW(handle.model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    versions = dict(python=platform.python_version(), torch=str(torch.__version__), torchvision=str(torchvision.__version__), numpy=np.__version__, pillow=__import__('PIL').__version__, matplotlib=artifacts.matplotlib.__version__)
    identity = dict(source_sha256={n: artifacts._sha256(ROOT / n) for n in SOURCES},
                    bundle_summary_sha256=loaders.verified.summary_sha256,
                    artifact_sha256=loaders.verified.artifact_sha256,
                    weights=weights_provenance(model_id), versions=versions,
                    device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    if resume:
        latest = torch.load(output / 'latest_resumable.pt', map_location='cpu', weights_only=True)
        provenance = json.loads((output / 'provenance.json').read_text(encoding='utf-8'))
        if latest.get('schema_version') != 1 or latest['config'] != config or latest['provenance'] != provenance or any(provenance[k] != v for k, v in identity.items()):
            raise ValueError('Resume config/source/data/weights/dependency/hardware identity drift')
        if json.loads((output / 'preflight_report.json').read_text())['status'] != 'passed':
            raise ValueError('Original preflight did not pass')
        state = {k: latest[k] for k in ('epoch', 'history', 'best_epoch', 'best_validation_loss', 'epochs_without_improvement', 'status')}
        if len(state['history']) != state['epoch'] or selected_state(state['history'], config) != (state['best_validation_loss'], state['best_epoch'], state['epochs_without_improvement']):
            raise ValueError('Latest history and early-stopping state disagree')
        handle.model.load_state_dict(latest['model_state_dict'], strict=True)
        optimizer.load_state_dict(latest['optimizer_state_dict'])
        reconcile_best(output, handle, loaders, state, config, provenance, device)
        if state['epochs_without_improvement'] >= config['early_stopping']['patience']:
            state['status'] = 'early_stopped'
        elif state['epoch'] >= config['max_epochs']:
            state['status'] = 'completed_max_epochs'
        elif state['status'] != 'running':
            raise ValueError('Unexpected nonterminal latest status')
        artifacts._write_history(output, state['history'])
        artifacts._restore_rng(latest['rng_state'], loaders.train)
    else:
        loaders.train.generator.manual_seed(config['seed'])
        provenance = dict(identity, run_id=str(uuid.uuid4()), created_at_utc=datetime.now(timezone.utc).isoformat(),
                          run_kind='approved_shared_optimization_v2_baseline', architecture=model_metadata(handle),
                          trainable_parameter_count=sum(p.numel() for p in handle.model.parameters() if p.requires_grad),
                          trainable_layers=[n for n, p in handle.model.named_parameters() if p.requires_grad],
                          preprocessing=loaders.verified.preprocessing, class_mapping=loaders.verified.class_mapping,
                          train_rows=56152, validation_rows=12698, split_bundle=str(bundle),
                          hardware=dict(platform=platform.platform(), cpu=platform.processor(),
                          gpu_memory_bytes=torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None),
                          determinism=dict(cudnn_benchmark=False, cudnn_deterministic=True, algorithms='warn_only'),
                          git_commit=artifacts._git_value('rev-parse', 'HEAD'), git_status=artifacts._git_value('status', '--short'),
                          command=f'{sys.executable} -B -m src.training.trainval_v2 --model {model_id} --dataset-root {raw} --bundle {bundle} --output {output}',
                          comparison_interpretation='scratch CNN versus ImageNet transfer learning under shared optimization; not architecture isolation or optimal tuning', test_partition_access='not_used')
        artifacts._json_write(output / 'config.json', config)
        artifacts._json_write(output / 'provenance.json', provenance)
        state = dict(epoch=0, history=[], best_epoch=None, best_validation_loss=None, epochs_without_improvement=0, status='running')
        save_latest(output, handle, optimizer, loaders, state, config, provenance)
    committed = copy.deepcopy(state)
    started = time.monotonic()
    try:
        if state['status'] not in TERMINAL:
            for epoch in range(state['epoch'] + 1, config['max_epochs'] + 1):
                print(json.dumps(dict(model=model_id, phase='epoch_started', epoch=epoch)), flush=True)
                loaders.train.dataset.set_epoch(epoch - 1)
                clock = time.monotonic()
                train = train_epoch(handle.model, loaders.train, optimizer, device)
                train_seconds = time.monotonic() - clock
                clock = time.monotonic()
                validation = validate_epoch(handle.model, loaders.val, device)
                val_seconds = time.monotonic() - clock
                end_epoch_rng = artifacts._rng_state(loaders.train)
                if any(not math.isfinite(float(m[k])) for m in (train, validation) for k in ('loss', 'accuracy')):
                    raise FloatingPointError('Non-finite epoch metric')
                improved = state['best_validation_loss'] is None or validation['loss'] < state['best_validation_loss'] - config['early_stopping']['min_delta']
                counter = 0 if improved else state['epochs_without_improvement'] + 1
                row = dict(epoch=epoch, train=train, validation=validation, train_seconds=train_seconds,
                           validation_seconds=val_seconds, epoch_seconds=train_seconds + val_seconds,
                           improved_validation_loss=improved, epochs_without_improvement=counter)
                state = dict(epoch=epoch, history=state['history'] + [row],
                             best_epoch=epoch if improved else state['best_epoch'],
                             best_validation_loss=validation['loss'] if improved else state['best_validation_loss'],
                             epochs_without_improvement=counter,
                             status='early_stopped' if counter >= config['early_stopping']['patience'] else 'completed_max_epochs' if epoch >= config['max_epochs'] else 'running')
                save_latest(output, handle, optimizer, loaders, state, config, provenance, end_epoch_rng)
                committed = copy.deepcopy(state)
                if improved:
                    save_checkpoint(output / 'best_validation.pt', handle, handle.model, config,
                                    loaders.verified.class_mapping, loaders.verified.preprocessing,
                                    provenance, epoch, validation, overwrite=(output / 'best_validation.pt').exists())
                artifacts._write_history(output, state['history'])
                artifacts._json_write(output / 'run_report.json', dict(state, runtime_estimate_after_epoch_2=estimate(state['history'], config), test_partition_access='not_used'))
                print(json.dumps(row), flush=True)
                if epoch == 2:
                    print('RUNTIME_ESTIMATE_AFTER_EPOCH_2 ' + json.dumps(estimate(state['history'], config)), flush=True)
                # Bookkeeping must not shift dropout/shuffle RNG relative to resume.
                artifacts._restore_rng(end_epoch_rng, loaders.train)
                if state['status'] in TERMINAL:
                    break
        restored, metadata = load_checkpoint(output / 'best_validation.pt', map_location=device)
        batch, labels = next(iter(loaders.val))
        restored.model.eval()
        with torch.inference_mode():
            logits = restored.model(batch.to(device))
        verified = (restored.spec.model_id == model_id and metadata['epoch'] == state['best_epoch']
                    and metadata['validation']['loss'] == state['best_validation_loss']
                    and metadata['class_mapping'] == loaders.verified.class_mapping
                    and metadata['preprocessing'] == loaders.verified.preprocessing
                    and metadata['training_config'] == config
                    and logits.shape == (len(labels), 27) and bool(torch.isfinite(logits).all()))
        if not verified:
            raise RuntimeError('Final best checkpoint identity/selection/output verification failed')
        report = dict(state, best_validation=metadata['validation'], checkpoint_verification=dict(passed=True, logits_shape=list(logits.shape)),
                      runtime_estimate_after_epoch_2=estimate(state['history'], config),
                      actual_training_duration_seconds=sum(r['epoch_seconds'] for r in state['history']),
                      duration_definition='sum of completed epoch training+validation durations; invocation_seconds also includes checkpoint/report/final verification time for this invocation',
                      invocation_seconds=time.monotonic() - started, epochs_completed=state['epoch'],
                      artifacts={n: str(output / n) for n in ('best_validation.pt', 'latest_resumable.pt', 'metrics.json', 'metrics.csv', 'training_curves.png', 'config.json', 'provenance.json', 'preflight_report.json')},
                      metric_interpretation='validation_not_final_test', test_partition_access='not_used')
        artifacts._json_write(output / 'run_report.json', report)
        return report
    except BaseException as error:
        artifacts._json_write(output / 'interruption.json', dict(status='interrupted', error=repr(error),
                              last_committed_epoch=committed['epoch'], latest_preserved=True,
                              invocation_seconds=time.monotonic() - started, test_partition_access='not_used'))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_SPECS, required=True)
    parser.add_argument('--dataset-root', type=Path, default=Path('archive'))
    parser.add_argument('--bundle', type=Path, default=Path(BUNDLE))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    report = run(args.model, args.dataset_root, args.bundle, args.output, args.resume)
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
