from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision

from src.data.trainval import build_train_val_loaders
from src.data.inspect_dataset import check_ancestry
from src.models.model_zoo import MODEL_SPECS, build_model
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.engine import TrainingConfig, select_device, train_epoch, validate_epoch


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_smoke(dataset_root: Path, bundle_dir: Path, output_dir: Path, batch_size: int = 2) -> dict:
    raw_root = dataset_root.resolve(strict=True)
    bundle_root = bundle_dir.resolve(strict=True)
    output_dir = output_dir.absolute()
    check_ancestry(output_dir)
    output_resolved = output_dir.resolve(strict=False)
    for name, protected in (("dataset", raw_root), ("bundle", bundle_root)):
        if output_resolved == protected or output_resolved.is_relative_to(protected) or protected.is_relative_to(output_resolved):
            raise ValueError(f"Smoke output must be separate from the raw {name} and bundle: {output_resolved}")
    output_resolved.mkdir(parents=True, exist_ok=False)
    output_dir = output_resolved
    loaders = build_train_val_loaders(dataset_root, bundle_dir, batch_size=batch_size, seed=42)
    train_batch = next(iter(loaders.train))
    val_batch = next(iter(loaders.val))
    device = select_device("auto")
    if train_batch[0].shape[0] != batch_size or val_batch[0].shape[0] != batch_size:
        raise RuntimeError("Smoke fixture did not provide full requested batches")
    report = {
        "run_id": str(uuid.uuid4()),
        "run_kind": "bounded_smoke",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "train_validation_only",
        "metric_interpretation": "diagnostic_only_not_model_evaluation",
        "test_partition_access": "not_used",
        "device": str(device),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "git_commit": _git_commit(),
        "source_sha256": _source_hashes(),
        "bundle_summary_sha256": loaders.verified.summary_sha256,
        "train_csv_sha256": loaders.verified.artifact_sha256["train.csv"],
        "val_csv_sha256": loaders.verified.artifact_sha256["val.csv"],
        "models": [],
        "overfit_sanity": "not_run",
        "full_experiment": "not_run",
    }
    config = TrainingConfig(epochs=1, learning_rate=0.001, weight_decay=0.0001, optimizer="AdamW", seed=42, device=str(device), batch_size=batch_size)
    for model_id in MODEL_SPECS:
        handle = build_model(model_id, seed=42, load_pretrained=True)
        model = handle.model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        before = next(model.parameters()).detach().clone()
        train_metrics = train_epoch(model, [train_batch], optimizer, device)
        if train_metrics["logits_shape"] != [batch_size, 27]:
            raise RuntimeError(f"Invalid logits for {model_id}: {train_metrics['logits_shape']}")
        changed = not torch.equal(before, next(model.parameters()).detach())
        if not changed:
            raise RuntimeError(f"Optimizer did not update parameters for {model_id}")
        val_metrics = validate_epoch(model, [val_batch], device)
        val_images, _ = (x.to(device) for x in val_batch)
        with torch.inference_mode():
            prediction_before = model(val_images).detach().cpu()
        checkpoint = output_dir / f"{model_id}.pt"
        provenance = {
            "run_id": report["run_id"],
            "run_kind": "bounded_smoke",
            "created_at_utc": report["created_at_utc"],
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "torchvision_version": torchvision.__version__,
            "device": str(device),
            "bundle_summary_sha256": loaders.verified.summary_sha256,
            "train_csv_sha256": loaders.verified.artifact_sha256["train.csv"],
            "val_csv_sha256": loaders.verified.artifact_sha256["val.csv"],
            "test_partition_access": "not_used",
            "source_sha256": report["source_sha256"],
        }
        save_checkpoint(checkpoint, handle, model, config.__dict__, loaders.verified.class_mapping, loaders.verified.preprocessing, provenance, epoch=1, validation=val_metrics)
        restored, metadata = load_checkpoint(checkpoint, map_location=device)
        restored.model.eval()
        with torch.inference_mode():
            prediction_after = restored.model(val_images).detach().cpu()
        if not torch.equal(prediction_before, prediction_after):
            raise RuntimeError(f"Checkpoint reload changed predictions for {model_id}")
        train_metrics = {
            **train_metrics,
            "batch_shape": list(train_batch[0].shape),
            "labels_min": int(train_batch[1].min()),
            "labels_max": int(train_batch[1].max()),
        }
        report["models"].append({
            "model_id": model_id,
            "initialization": handle.effective_initialization,
            "parameter_count": handle.parameter_count,
            "forward_shape": train_metrics["logits_shape"],
            "backward": "passed",
            "optimizer_parameter_update": changed,
            "train_batch": train_metrics,
            "validation_smoke": val_metrics,
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": _hash(checkpoint),
            "checkpoint_metadata_model_id": metadata["model"]["model_id"],
            "reload_prediction_exact": True,
        })
        del model, handle, restored, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report_path = output_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_hashes() -> dict[str, str]:
    project = Path(__file__).resolve().parents[2]
    paths = (
        "src/data/trainval.py",
        "src/data/pipeline.py",
        "src/data/prepare_dataset.py",
        "src/models/model_zoo.py",
        "src/training/engine.py",
        "src/training/checkpoint.py",
        "src/training/smoke.py",
    )
    return {name: _hash(project / name) for name in paths}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.dataset_root, args.bundle, args.output, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
