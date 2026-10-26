from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_model_stage import make_bundle
from src.data.trainval import build_train_val_loaders
from src.training import trainval_v2 as v2
from src.training import run_v2_baselines as queue


class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw, self.bundle = make_bundle(self.root)
        path = self.bundle / 'summary.json'
        summary = json.loads(path.read_text())
        summary['approval_status'] = 'approved_for_trainval_baselines_with_documented_limitations'
        path.write_text(json.dumps(summary))
        self.loaders = build_train_val_loaders(self.raw, self.bundle, batch_size=32, num_workers=0, seed=42)
        self.loaders = dataclasses.replace(self.loaders, verified=dataclasses.replace(
            self.loaders.verified, train_rows=[{}] * 56152, val_rows=[{}] * 12698))
        (self.root / 'source.py').write_text('initial')
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for name, value in [('ROOT', self.root), ('BUNDLE', 'bundle'),
                            ('APPROVED_SUMMARY_SHA256', hashlib.sha256(path.read_bytes()).hexdigest()),
                            ('SOURCES', ('source.py',))]:
            self.stack.enter_context(patch.object(v2, name, value))
        self.stack.enter_context(patch.object(v2, 'select_device', return_value=torch.device('cpu')))
        self.stack.enter_context(patch.object(v2, 'build_train_val_loaders', return_value=self.loaders))
        self.stack.enter_context(patch.object(v2, 'preflight', return_value={'status': 'passed'}))
        self.stack.enter_context(patch.object(v2, 'validate_epoch', return_value={'loss': 1.0, 'accuracy': 0.5}))
        # Bookkeeping intentionally consumes RNG; it must not affect resumed training.
        def history(output, rows):
            random.random()
            np.random.rand()
            torch.rand(1)
            v2.artifacts._json_write(output / 'metrics.json', rows)
        self.stack.enter_context(patch.object(v2.artifacts, '_write_history', side_effect=history))

    def train(self, model, loader, optimizer, device, crash=False):
        with torch.no_grad():
            next(model.parameters()).add_((random.random() + float(np.random.rand())
                                         + torch.rand(1).item()
                                         + torch.rand(1, generator=loader.generator).item()) * 1e-5)
        if crash and loader.dataset.epoch == 2:
            raise RuntimeError('mid-epoch crash')
        return {'loss': 1.1, 'accuracy': 0.4}

    def run_model(self, path, resume=False, crash=False):
        with patch.object(v2, 'train_epoch', side_effect=lambda *a: self.train(*a, crash=crash)):
            return v2.run('custom_cnn', self.raw, self.bundle, path, resume=resume)

    def test_shared_configuration_and_initialization_are_explicit(self):
        for model in v2.PARAMETERS:
            config = v2.configuration(model)
            self.assertEqual((config['learning_rate'], config['weight_decay'], config['batch_size']), (0.001, 0.0001, 32))
            self.assertEqual(config['early_stopping']['patience'], 5)
            self.assertEqual(config['early_stopping']['min_delta'], 0)
            self.assertIsNone(config['learning_rate_schedule'])
            self.assertEqual(config['initialization'], 'random' if model == 'custom_cnn' else 'imagenet1k_v1')

    def test_mid_epoch_failure_preserves_latest_and_resume_matches_clean(self):
        clean, interrupted = self.root / 'clean', self.root / 'interrupted'
        clean_report = self.run_model(clean)
        with self.assertRaisesRegex(RuntimeError, 'mid-epoch'):
            self.run_model(interrupted, crash=True)
        latest = torch.load(interrupted / 'latest_resumable.pt', weights_only=True)
        self.assertEqual(latest['epoch'], 2)
        report = self.run_model(interrupted, resume=True)
        self.assertEqual(report['epoch'], 6)
        self.assertEqual(report['best_epoch'], 1)
        self.assertEqual(report['status'], 'early_stopped')
        a = torch.load(clean / 'latest_resumable.pt', weights_only=True)
        b = torch.load(interrupted / 'latest_resumable.pt', weights_only=True)
        for key in a['model_state_dict']:
            self.assertTrue(torch.equal(a['model_state_dict'][key], b['model_state_dict'][key]), key)
        self.assertEqual(clean_report['best_validation'], report['best_validation'])
        self.assertTrue(report['checkpoint_verification']['passed'])

    def test_terminal_resume_never_trains_an_extra_epoch(self):
        output = self.root / 'terminal'
        self.run_model(output)
        with patch.object(v2, 'train_epoch', side_effect=AssertionError('extra epoch')):
            report = v2.run('custom_cnn', self.raw, self.bundle, output, resume=True)
        self.assertEqual(report['epoch'], 6)

    def test_latest_first_crash_window_reconstructs_missing_current_best(self):
        output = self.root / 'window'
        with patch.object(v2, 'save_checkpoint', side_effect=RuntimeError('best write failure')):
            with self.assertRaisesRegex(RuntimeError, 'best write'):
                self.run_model(output)
        self.assertEqual(torch.load(output / 'latest_resumable.pt', weights_only=True)['epoch'], 1)
        self.assertFalse((output / 'best_validation.pt').exists())
        report = self.run_model(output, resume=True)
        self.assertTrue(report['checkpoint_verification']['passed'])

    def test_missing_historical_best_and_source_drift_are_rejected(self):
        output = self.root / 'missing'
        self.run_model(output)
        (output / 'best_validation.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'Historical best'):
            self.run_model(output, resume=True)
        (self.root / 'source.py').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'identity drift'):
            self.run_model(output, resume=True)

    def test_summary_pin_and_existing_output_are_enforced(self):
        with patch.object(v2, 'APPROVED_SUMMARY_SHA256', 'f' * 64):
            with self.assertRaisesRegex(ValueError, 'approved v2'):
                self.run_model(self.root / 'bad')
        existing = self.root / 'existing'
        existing.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_model(existing)

    def test_history_selection_inconsistency_is_rejected(self):
        output = self.root / 'history'
        self.run_model(output)
        latest = torch.load(output / 'latest_resumable.pt', weights_only=True)
        latest['epochs_without_improvement'] = 0
        torch.save(latest, output / 'latest_resumable.pt')
        with self.assertRaisesRegex(ValueError, 'state disagree'):
            self.run_model(output, resume=True)

    def queue_fixture(self):
        script = self.root / 'src/training/trainval_v2.py'
        script.parent.mkdir(parents=True)
        script.write_text('synthetic controller fixture, not training')
        return self.root / 'results/model_stage/20261026/queue'

    def test_queue_stops_on_first_failure(self):
        output = self.queue_fixture()
        with patch.object(queue, 'ROOT', self.root), patch.object(queue, 'preservation', return_value={'synthetic': True}), patch.object(queue.subprocess, 'Popen') as process:
            process.return_value.pid = 123
            process.return_value.wait.return_value = 1
            with self.assertRaisesRegex(RuntimeError, 'queue stopped'):
                queue.execute(output)
            self.assertEqual(process.call_count, 1)
        self.assertEqual(json.loads((output / 'queue_status.json').read_text())['status'], 'failed')

    def test_preservation_failure_is_reported_before_any_child_starts(self):
        output = self.queue_fixture()
        with patch.object(queue, 'ROOT', self.root), patch.object(queue, 'preservation', side_effect=OSError('source unreadable')), patch.object(queue.subprocess, 'Popen') as process:
            with self.assertRaises(OSError):
                queue.execute(output)
            process.assert_not_called()
        self.assertEqual(json.loads((output / 'queue_status.json').read_text())['status'], 'failed')

    def test_queue_proceeds_sequentially_only_after_verified_success(self):
        output = self.queue_fixture()
        events = []
        def start(command, **kwargs):
            model = command[command.index('--model') + 1]
            destination = Path(command[-1])
            events.append(('start', model))
            class Process:
                pid = 123
                def wait(self):
                    destination.mkdir()
                    (destination / 'run_report.json').write_text(json.dumps(dict(
                        status='early_stopped', checkpoint_verification={'passed': True}, epochs_completed=6,
                        best_epoch=1, best_validation={'loss': 1.0, 'accuracy': 0.5}, actual_training_duration_seconds=0)))
                    events.append(('done', model))
                    return 0
            return Process()
        with patch.object(queue, 'ROOT', self.root), patch.object(queue, 'preservation', return_value={'synthetic': True}), patch.object(queue.subprocess, 'Popen', side_effect=start):
            report = queue.execute(output)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(events, [event for model in queue.ORDER for event in [('start', model), ('done', model)]])


if __name__ == '__main__':
    unittest.main()
