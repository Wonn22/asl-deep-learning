from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_model_stage import make_bundle
from src.data.prepare_trainval_candidate import (
    allocate_candidate, prepare, propose_components, validate_candidate, verify_candidate_bundle,
)
from src.data.trainval import verify_train_val_bundle


class CandidateTests(unittest.TestCase):
    def test_pair_scan_matches_brute_force_and_preserves_multilabel_legacy_groups(self):
        rows = [dict(relative_path=str(i), effective_label=label,
                     group_id='legacy' if i in (0, 4) else str(i),
                     split='train' if i % 2 else 'val')
                for i, label in enumerate(['A'] * 4 + ['B'] * 4)]
        hashes = np.array([0, 1, 3, 255, 0, 2, 7, 255], dtype=np.uint64)
        tiny = np.repeat(np.array([0, 2, 4, 90, 100, 102, 110, 190], dtype=np.uint8)[:, None], 1024, axis=1)
        groups, forest, stats = propose_components(rows, hashes, tiny, 2, 5, 2)
        self.assertEqual(groups['0'], groups['4'])
        for label in ('A', 'B'):
            indices = [i for i, row in enumerate(rows) if row['effective_label'] == label]
            matches = [(i, j) for i, j in itertools.combinations(indices, 2)
                       if (int(hashes[i]) ^ int(hashes[j])).bit_count() <= 2
                       and np.abs(tiny[i].astype(int) - tiny[j].astype(int)).mean() <= 5]
            self.assertEqual(stats[label]['hamming_evaluated'], 6)
            self.assertEqual(stats[label]['matching_pairs'], len(matches))
            for i, j in matches:
                self.assertEqual(groups[str(i)], groups[str(j)])
        self.assertEqual(len(forest), len(rows) - len(set(groups.values())))

    def _integration(self, threshold, expected):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, bundle = make_bundle(root)
            before = {p: p.read_bytes() for p in bundle.iterdir()}
            before.update({p: p.read_bytes() for p in raw.rglob('*.jpg')})
            original_open = Path.open
            def guarded(path, *args, **kwargs):
                if path.name in {'test.csv', 'split_manifest.csv', 'cleaning_manifest.csv'}:
                    raise AssertionError('Forbidden partition artifact accessed')
                return original_open(path, *args, **kwargs)
            output = root / 'candidate'
            with patch.object(Path, 'open', guarded):
                result = prepare(raw, bundle, output, workers=2, mae=threshold)
                self.assertEqual(result['status'], expected)
                self.assertEqual(result['counts']['source_pool'], 54)
                self.assertEqual(result['counts']['eligible_same_class_pairs'], 27)
                self.assertTrue(verify_candidate_bundle(output)['exact_pool_preserved'])
                with self.assertRaises(ValueError):
                    verify_train_val_bundle(output)
                with self.assertRaises(FileExistsError):
                    prepare(raw, bundle, output)
                for protected in (raw, bundle, raw.parent):
                    with self.assertRaises(ValueError):
                        prepare(raw, bundle, protected)
                # A malicious hash map must be rejected before it can open test.csv.
                summary_path = output / 'summary.json'
                summary = json.loads(summary_path.read_text())
                summary['output_artifact_sha256']['test.csv'] = 'f' * 64
                summary_path.write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, 'permitted file set'):
                    verify_candidate_bundle(output)
                del summary['output_artifact_sha256']['test.csv']
                summary['ready_for_training'] = True
                summary_path.write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, 'unapproved'):
                    verify_candidate_bundle(output)
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)

    def test_blocked_candidate_is_retained_without_splitting_near_components(self):
        self._integration(8, 'candidate_blocked')

    def test_feasible_candidate_still_cannot_pass_production_training_gate(self):
        self._integration(0, 'candidate_review_required')

    def test_large_component_is_not_itself_an_infeasibility_proof(self):
        # 500 samples can go to train, leaving a smaller component for validation.
        rows = [dict(relative_path=str(i), effective_label='A', split='train' if i < 500 else 'val')
                for i in range(510)]
        groups = {str(i): 'large' if i < 500 else 'small' for i in range(510)}
        train, val, _, diagnostics = allocate_candidate(rows, groups, 42)
        self.assertEqual(len(train), 500)
        self.assertEqual(len(val), 10)
        self.assertNotIn('A', diagnostics['single_component_classes'])

    def test_changed_image_fails_without_modifying_source_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, bundle = make_bundle(root)
            next(raw.rglob('*.jpg')).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                prepare(raw, bundle, root / 'candidate', workers=1)
            summary = json.loads((root / 'candidate/summary.json').read_text())
            self.assertEqual(summary['status'], 'candidate_failed')
            self.assertFalse(summary['ready_for_training'])

    def test_membership_validator_rejects_metadata_changes_and_split_witnesses(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, bundle = make_bundle(Path(temporary))
            verified = verify_train_val_bundle(bundle)
            train, val = verified.train_rows, verified.val_rows
            source = train + val
            changed = [dict(row) for row in train]
            changed[0]['effective_label'] = 'B'
            with self.assertRaisesRegex(ValueError, 'changed source metadata'):
                validate_candidate(source, changed, val, [])
            with self.assertRaisesRegex(ValueError, 'exact unique source pool'):
                validate_candidate(source, train + train[:1], val, [])
            with self.assertRaisesRegex(ValueError, 'forest witness'):
                validate_candidate(source, train, val, [{'path_a': train[0]['relative_path'], 'path_b': val[0]['relative_path']}])


if __name__ == '__main__':
    unittest.main()
