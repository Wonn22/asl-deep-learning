from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_model_stage import make_bundle
from src.data.audit_trainval_similarity import audit, select_pairs
from src.data.trainval import FORBIDDEN_PARTITION_ARTIFACTS, verify_train_val_bundle


class TrainValSimilarityTests(unittest.TestCase):
    def test_reports_candidates_without_accessing_test_or_changing_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, bundle = make_bundle(root)
            originals = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                         for directory in (raw, bundle) for path in directory.rglob("*") if path.is_file()}
            opened = []
            original_open = Path.open
            def guarded_open(path, *args, **kwargs):
                self.assertNotIn(path.name, FORBIDDEN_PARTITION_ARTIFACTS)
                opened.append(path.name)
                return original_open(path, *args, **kwargs)
            with patch.object(Path, "open", guarded_open):
                report = audit(raw, bundle, root / "report", samples_per_class=1, neighbors=1)
            self.assertEqual(report["counts"]["pairs_compared"], 27)
            self.assertEqual(report["counts"]["matching_pairs"], 27)
            self.assertEqual(report["status"], "review_required")
            self.assertFalse(report["independence_certified"])
            self.assertEqual(report["test_partition_access"], "not_used")
            self.assertTrue((root / "report" / report["candidate_file"]).is_file())
            self.assertEqual(json.loads((root / "report" / "summary.json").read_text())["counts"], report["counts"])
            for path, expected in originals.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
            self.assertNotIn("test.csv", opened)

    def test_select_pairs_is_deterministic_and_extra_paths_must_be_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle = make_bundle(Path(temp))
            verified = verify_train_val_bundle(bundle)
            one = select_pairs(verified.train_rows, verified.val_rows, 5, 6)
            two = select_pairs(list(reversed(verified.train_rows)), list(reversed(verified.val_rows)), 5, 6)
            self.assertEqual(one, two)
            extra = verified.val_rows[0]["relative_path"]
            targets, _ = select_pairs(verified.train_rows, verified.val_rows, 1, 1, (extra, extra))
            self.assertEqual(len(targets), 27)
            with self.assertRaisesRegex(ValueError, "not a verified validation member"):
                select_pairs(verified.train_rows, verified.val_rows, 1, 1,
                             (verified.train_rows[0]["relative_path"],))

    def test_refuses_overwrite_and_protected_output_before_image_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, bundle = make_bundle(root)
            output = root / "existing"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("keep")
            with patch("src.data.audit_trainval_similarity.inspect_file") as image_reader:
                with self.assertRaises(FileExistsError):
                    audit(raw, bundle, output)
                with self.assertRaisesRegex(ValueError, "separate"):
                    audit(raw, bundle, raw / "audit")
                with self.assertRaisesRegex(ValueError, "separate"):
                    audit(raw, bundle, bundle / "audit")
                image_reader.assert_not_called()
            self.assertEqual(marker.read_text(), "keep")

    def test_source_mutation_fails_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, bundle = make_bundle(root)
            verified = verify_train_val_bundle(bundle)
            path = raw / verified.val_rows[0]["relative_path"]
            path.write_bytes(b"changed fixture image")
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                audit(raw, bundle, root / "report")
            self.assertFalse((root / "report").exists())

    def test_sampling_and_threshold_validation(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            select_pairs([], [], 0, 1)
        row = {"relative_path": "A/no_number.jpg", "effective_label": "A", "class_id": 0}
        with self.assertRaisesRegex(ValueError, "numeric suffix"):
            select_pairs([row], [row], 1, 1)
        with self.assertRaisesRegex(ValueError, "threshold"):
            audit(Path("."), Path("."), Path("unused"), mae_threshold=float("nan"))


if __name__ == "__main__":
    unittest.main()
