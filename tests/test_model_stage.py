from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from src.data.inspect_dataset import inspect_file
from src.data.prepare_dataset import DEFAULT_PREPROCESSING_CONFIG, EXCLUDED_MOTION_CLASSES, PRIMARY_CLASSES, PRIMARY_CLASS_TO_ID
from src.data.trainval import FORBIDDEN_PARTITION_ARTIFACTS, build_train_val_loaders, verify_train_val_bundle
from src.models.model_zoo import MODEL_SPECS, architecture_fingerprint, build_architecture, build_model
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.engine import TrainingConfig, fit, train_epoch, validate_epoch


def make_bundle(root: Path) -> tuple[Path, Path]:
    raw = root / "raw"
    bundle = root / "bundle"
    bundle.mkdir()
    (raw / "train").mkdir(parents=True)
    mapping = {
        "classes": [{"source_label": label, "class_id": idx, "display_name": label} for idx, label in enumerate(PRIMARY_CLASSES)],
        "label_to_id": PRIMARY_CLASS_TO_ID,
        "id_to_label": {str(idx): label for idx, label in enumerate(PRIMARY_CLASSES)},
        "excluded_classes": [
            {"label": label, "reason": "motion_dependent_sign_excluded_from_static_primary"}
            for label in EXCLUDED_MOTION_CLASSES
        ],
    }
    (bundle / "class_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    (bundle / "preprocessing.json").write_text(json.dumps(DEFAULT_PREPROCESSING_CONFIG), encoding="utf-8")
    fields = ["relative_path", "split", "class_id", "effective_label", "source_label", "group_id", "byte_sha256", "pixel_sha256"]
    hashes = {}
    for split in ("train", "val"):
        path = bundle / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for idx, label in enumerate(PRIMARY_CLASSES):
                relative = f"asl_alphabet_train/asl_alphabet_train/{label}/{split}_{0 if split == 'train' else 1}.jpg"
                image_path = raw / relative
                image_path.parent.mkdir(parents=True, exist_ok=True)
                offset = 0 if split == "train" else 8
                Image.new("RGB", (16, 16), (idx * 7 % 240 + offset, idx * 3 % 240 + offset, idx * 11 % 240 + offset)).save(image_path, format="JPEG")
                inspected, _ = inspect_file(raw, (idx, relative, image_path.lstat()))
                writer.writerow({
                    "relative_path": relative,
                    "split": split,
                    "class_id": idx,
                    "effective_label": label,
                    "source_label": label,
                    "group_id": hashlib.sha256(f"{split}:{label}".encode()).hexdigest(),
                    "byte_sha256": inspected.byte_sha256,
                    "pixel_sha256": inspected.pixel_sha256,
                })
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ("class_mapping.json", "preprocessing.json"):
        hashes[name] = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
    summary = {
        "status": "complete",
        "ready": True,
        "ready_for_training": True,
        "counts": {"train_samples": len(PRIMARY_CLASSES), "val_samples": len(PRIMARY_CLASSES)},
        "output_artifact_sha256": {**hashes, "test.csv": "f" * 64, "split_manifest.csv": "f" * 64, "cleaning_manifest.csv": "f" * 64},
    }
    (bundle / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return raw, bundle


class ModelStageTests(unittest.TestCase):
    def _rewrite_split(self, bundle, split, mutate):
        path = bundle / f"{split}.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        mutate(rows)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        summary_path = bundle / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["output_artifact_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

    def test_reader_rejects_duplicate_paths_even_when_summary_is_repinned(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle = make_bundle(Path(temp))
            self._rewrite_split(bundle, "train", lambda rows: rows.append(dict(rows[0])))
            with self.assertRaisesRegex(ValueError, "Duplicate relative path"):
                verify_train_val_bundle(bundle)

    def test_reader_rejects_invalid_pixel_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle = make_bundle(Path(temp))
            self._rewrite_split(bundle, "val", lambda rows: rows[0].update(pixel_sha256="invalid"))
            with self.assertRaisesRegex(ValueError, "pixel SHA-256"):
                verify_train_val_bundle(bundle)

    def test_reader_rejects_cross_split_content_overlap_despite_distinct_groups(self):
        for key, message in (("byte_sha256", "byte hashes"), ("pixel_sha256", "pixel hashes")):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temp:
                _, bundle = make_bundle(Path(temp))
                verified = verify_train_val_bundle(bundle)
                self._rewrite_split(bundle, "val", lambda rows: rows[0].update({key: verified.train_rows[0][key]}))
                with self.assertRaisesRegex(ValueError, message):
                    verify_train_val_bundle(bundle)

    def test_reader_checks_optional_per_class_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle = make_bundle(Path(temp))
            path = bundle / "summary.json"
            summary = json.loads(path.read_text(encoding="utf-8"))
            summary["class_distribution"] = {"actuals": {"train": {label: 1 for label in PRIMARY_CLASSES}}}
            summary["class_distribution"]["actuals"]["train"]["A"] = 2
            path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "per-class counts"):
                verify_train_val_bundle(bundle)

    def test_train_val_reader_requires_no_test_bearing_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            raw, bundle = make_bundle(Path(temp))
            verified = verify_train_val_bundle(bundle)
            self.assertEqual(len(verified.train_rows), 27)
            self.assertEqual(len(verified.val_rows), 27)
            self.assertTrue(all(not (bundle / name).exists() for name in FORBIDDEN_PARTITION_ARTIFACTS))
            loaders = build_train_val_loaders(raw, bundle, batch_size=2)
            train_images, train_labels = next(iter(loaders.train))
            val_images, val_labels = next(iter(loaders.val))
            self.assertEqual(tuple(train_images.shape), (2, 3, 224, 224))
            self.assertEqual(tuple(val_images.shape), (2, 3, 224, 224))
            self.assertEqual(train_labels.dtype, torch.int64)
            self.assertGreaterEqual(int(val_labels.min()), 0)
            self.assertLess(int(val_labels.max()), 27)

    def test_train_val_reader_rejects_supplied_test_path(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle = make_bundle(Path(temp))
            train_csv = bundle / "train.csv"
            with train_csv.open("r", newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            rows[0]["relative_path"] = "asl_alphabet_train/asl_alphabet_test/A_test.jpg"
            with train_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            summary_path = bundle / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["output_artifact_sha256"]["train.csv"] = hashlib.sha256(train_csv.read_bytes()).hexdigest()
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "supplied test set"):
                verify_train_val_bundle(bundle)

    def test_model_registry_output_and_initialization_contract(self):
        self.assertEqual(MODEL_SPECS["custom_cnn"].initialization, "random")
        architecture_only = build_architecture("resnet18")
        self.assertEqual(architecture_only.effective_initialization, "architecture_only")
        custom = build_model("custom_cnn", seed=42)
        original_fingerprint = architecture_fingerprint(custom.model, custom.spec)
        custom.model.dropout.p = 0.5
        self.assertNotEqual(original_fingerprint, architecture_fingerprint(custom.model, custom.spec))
        for model_id in MODEL_SPECS:
            handle = build_model(model_id, seed=42, load_pretrained=(model_id != "custom_cnn"))
            handle.model.eval()
            with torch.inference_mode():
                logits = handle.model(torch.zeros(2, 3, 224, 224))
            self.assertEqual(tuple(logits.shape), (2, 27))
            self.assertEqual(handle.effective_initialization, "random" if model_id == "custom_cnn" else "imagenet1k_v1")

    def test_engine_and_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, bundle = make_bundle(root)
            loaders = build_train_val_loaders(raw, bundle, batch_size=2)
            handle = build_model("custom_cnn", seed=42)
            optimizer = torch.optim.AdamW(handle.model.parameters(), lr=0.001)
            train_result = train_epoch(handle.model, loaders.train, optimizer, "cpu")
            val_result = validate_epoch(handle.model, loaders.val, "cpu")
            self.assertEqual(train_result["samples"], 27)
            self.assertEqual(val_result["samples"], 27)
            fit_checkpoint = root / "fit_checkpoint.pt"
            improving = [{"loss": 2.0, "accuracy": 0.1, "samples": 27}, {"loss": 1.0, "accuracy": 0.2, "samples": 27}]
            with patch("src.training.engine.validate_epoch", side_effect=improving):
                history = fit(
                    handle, loaders.train, loaders.val,
                    TrainingConfig(epochs=2, batch_size=2, device="cpu"),
                    fit_checkpoint, loaders.verified.class_mapping, loaders.verified.preprocessing,
                    {"run_kind": "synthetic_fit_test", "split_scope": "train_validation_only"},
                )
            self.assertEqual(len(history), 2)
            self.assertTrue(fit_checkpoint.is_file())
            _, fit_metadata = load_checkpoint(fit_checkpoint)
            self.assertEqual(fit_metadata["epoch"], 2)
            batch, _ = next(iter(loaders.val))
            handle.model.eval()
            with torch.inference_mode():
                before = handle.model(batch)
            checkpoint = root / "checkpoint.pt"
            mapping = loaders.verified.class_mapping
            preprocessing = loaders.verified.preprocessing
            metadata = save_checkpoint(
                checkpoint, handle, handle.model, TrainingConfig().__dict__, mapping, preprocessing,
                {"run_kind": "synthetic_test", "split_scope": "train_validation_only"},
                epoch=1, validation=val_result,
            )
            restored, restored_metadata = load_checkpoint(checkpoint)
            restored.model.eval()
            with torch.inference_mode():
                after = restored.model(batch)
            self.assertTrue(torch.equal(before, after))
            self.assertEqual(metadata["class_mapping_sha256"], restored_metadata["class_mapping_sha256"])
            self.assertEqual(restored_metadata["model"]["model_id"], "custom_cnn")
            torch.manual_seed(9123)
            rng_before_load = torch.random.get_rng_state().clone()
            load_checkpoint(checkpoint)
            self.assertTrue(torch.equal(rng_before_load, torch.random.get_rng_state()))
            with self.assertRaises(FileExistsError):
                save_checkpoint(
                    checkpoint, handle, handle.model, TrainingConfig().__dict__, mapping,
                    preprocessing, {"run_kind": "synthetic_test"}, epoch=2, validation=val_result,
                )
            replacement = save_checkpoint(
                checkpoint, handle, handle.model, TrainingConfig().__dict__, mapping,
                preprocessing, {"run_kind": "synthetic_test"}, epoch=2, validation=val_result, overwrite=True,
            )
            self.assertEqual(replacement["epoch"], 2)
            damaged = root / "damaged.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["metadata"]["class_mapping"]["label_to_id"]["A"] = 99
            torch.save(payload, damaged)
            with self.assertRaisesRegex(ValueError, "mapping hash"):
                load_checkpoint(damaged)
            damaged_init = root / "damaged_init.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["metadata"]["initialization"]["policy"] = "imagenet1k_v1"
            torch.save(payload, damaged_init)
            with self.assertRaisesRegex(ValueError, "initialization policy"):
                load_checkpoint(damaged_init)
            damaged_map_direction = root / "damaged_map_direction.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["metadata"]["class_mapping"]["id_to_label"]["0"] = "B"
            mapping_json = json.dumps(payload["metadata"]["class_mapping"], sort_keys=True, separators=(",", ":"))
            payload["metadata"]["class_mapping_sha256"] = hashlib.sha256(mapping_json.encode()).hexdigest()
            torch.save(payload, damaged_map_direction)
            with self.assertRaisesRegex(ValueError, "canonical primary-27 mapping"):
                load_checkpoint(damaged_map_direction)
            damaged_preprocessing = root / "damaged_preprocessing.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["metadata"]["preprocessing"]["normalization"]["mean"][0] += 0.01
            preprocessing_json = json.dumps(payload["metadata"]["preprocessing"], sort_keys=True, separators=(",", ":"))
            payload["metadata"]["preprocessing_sha256"] = hashlib.sha256(preprocessing_json.encode()).hexdigest()
            torch.save(payload, damaged_preprocessing)
            with self.assertRaisesRegex(ValueError, "locked shared pipeline"):
                load_checkpoint(damaged_preprocessing)


if __name__ == "__main__":
    unittest.main()
