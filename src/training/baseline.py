from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

from src.data.inspect_dataset import check_ancestry
from src.data.trainval import build_train_val_loaders
from src.models.model_zoo import build_model, model_metadata
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.engine import select_device, train_epoch, validate_epoch


CONFIG = {
    "model_id": "custom_cnn",
    "initialization": "random_from_scratch",
    "seed": 42,
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "learning_rate_schedule": None,
    "batch_size": 32,
    "max_epochs": 30,
    "early_stopping": {"monitor": "validation_loss", "patience": 5, "min_delta": 0.0, "improvement": "strict_less_than"},
    "num_workers": 0,
    "augmentation": "locked stochastic train-only; deterministic validation",
    "preprocessing": "locked bundle preprocessing, RGB 224x224 bilinear antialias, ImageNet normalization",
    "split_bundle": "data/splits/primary27_seed42",
    "test_partition_access": "not_used",
}


def _json_write(path: Path, value: dict | list) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _atomic_torch_save(path: Path, payload: dict) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        with open(temp_name, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_hashes(root: Path) -> dict[str, str]:
    paths = (
        "src/training/baseline.py",
        "src/training/engine.py",
        "src/training/checkpoint.py",
        "src/models/model_zoo.py",
        "src/data/trainval.py",
        "src/data/pipeline.py",
        "src/data/prepare_dataset.py",
    )
    return {name: _hash(root / name) for name in paths}


def _rng_state(train_loader) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "train_loader_generator": train_loader.generator.get_state(),
    }


def _restore_rng(state: dict, train_loader) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available():
            raise RuntimeError("Cannot resume CUDA RNG state because CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    train_loader.generator.set_state(state["train_loader_generator"])


def _write_history(output_dir: Path, history: list[dict]) -> None:
    _json_write(output_dir / "metrics.json", history)
    columns = ["epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy", "train_seconds", "validation_seconds", "epoch_seconds"]
    csv_temp = output_dir / ".metrics.csv.tmp"
    with csv_temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in history:
            writer.writerow({
                "epoch": row["epoch"], "train_loss": row["train"]["loss"], "train_accuracy": row["train"]["accuracy"],
                "validation_loss": row["validation"]["loss"], "validation_accuracy": row["validation"]["accuracy"],
                "train_seconds": row["train_seconds"], "validation_seconds": row["validation_seconds"], "epoch_seconds": row["epoch_seconds"],
            })
    os.replace(csv_temp, output_dir / "metrics.csv")
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train"]["loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["validation"]["loss"] for row in history], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].plot(epochs, [row["train"]["accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["validation"]["accuracy"] for row in history], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Fraction correct", ylim=(0, 1))
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.tight_layout()
    curve_temp = output_dir / ".training_curves.tmp.png"
    figure.savefig(curve_temp, dpi=150, format="png")
    plt.close(figure)
    os.replace(curve_temp, output_dir / "training_curves.png")


def _save_latest(output_dir: Path, model, optimizer, train_loader, state: dict) -> None:
    _atomic_torch_save(output_dir / "latest_resumable.pt", {
        "schema_version": 1,
        "config": CONFIG,
        "model_state_dict": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None,
        "epoch": state["epoch"],
        "best_validation_loss": state["best_validation_loss"],
        "best_epoch": state["best_epoch"],
        "epochs_without_improvement": state["epochs_without_improvement"],
        "history": state["history"],
        "rng_state": _rng_state(train_loader),
        "resolved_device": state["resolved_device"],
        "status": state["status"],
    })


def _runtime_estimate(history: list[dict]) -> dict | None:
    if len(history) < 2:
        return None
    observed = [row["epoch_seconds"] for row in history[:2]]
    remaining = max(0, CONFIG["max_epochs"] - 2)
    return {
        "remaining_epochs_at_estimate": remaining,
        "remaining_seconds_range": [min(observed) * remaining, max(observed) * remaining],
        "observed_first_two_epoch_seconds": observed,
        "first_two_train_seconds": [row["train_seconds"] for row in history[:2]],
        "first_two_validation_seconds": [row["validation_seconds"] for row in history[:2]],
        "note": "Range scales the faster/slower of the first two actual epochs; warmup, storage, and early stopping add uncertainty.",
    }


def run(dataset_root: Path, bundle_dir: Path, output_dir: Path, resume: bool = False) -> dict:
    root = Path(__file__).resolve().parents[2]
    raw_root = dataset_root.resolve(strict=True)
    bundle_root = bundle_dir.resolve(strict=True)
    expected_bundle = (root / CONFIG["split_bundle"]).resolve(strict=True)
    if bundle_root != expected_bundle:
        raise ValueError(f"This approved run is locked to split bundle {expected_bundle}")
    output_dir = output_dir.absolute()
    check_ancestry(output_dir)
    output_resolved = output_dir.resolve(strict=False)
    for label, protected in (("dataset", raw_root), ("bundle", bundle_root)):
        if output_resolved == protected or output_resolved.is_relative_to(protected) or protected.is_relative_to(output_resolved):
            raise ValueError(f"Output must be separate from the raw {label} and split bundle")
    if resume:
        if not output_resolved.is_dir() or not (output_resolved / "latest_resumable.pt").is_file():
            raise FileNotFoundError("--resume requires an existing run folder with latest_resumable.pt")
    else:
        output_resolved.mkdir(parents=True, exist_ok=False)
    output_dir = output_resolved

    run_id = str(uuid.uuid4()) if not resume else None
    created = datetime.now(timezone.utc).isoformat()
    loaders = build_train_val_loaders(dataset_root, bundle_dir, batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"], seed=CONFIG["seed"])
    device = select_device("auto")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    handle = build_model("custom_cnn", seed=CONFIG["seed"], load_pretrained=False)
    model = handle.model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    provenance = {
        "run_kind": "approved_custom_cnn_baseline",
        "scope": "full_locked_train_validation_partitions",
        "metric_interpretation": "validation_metrics_are_not_test_results",
        "test_partition_access": "not_used",
        "validation_use": "checkpoint_selection_and_early_stopping_only",
        "created_at_utc": created,
        "run_id": run_id,
        "git_commit": _git_value("rev-parse", "HEAD"),
        "git_status_before_run": _git_value("status", "--short", "--branch"),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "pillow_version": __import__("PIL").__version__,
        "matplotlib_version": matplotlib.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_properties": ({"total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                            "compute_capability": list(torch.cuda.get_device_capability(device))} if device.type == "cuda" else None),
        "architecture": model_metadata(handle),
        "train_rows": len(loaders.verified.train_rows),
        "validation_rows": len(loaders.verified.val_rows),
        "class_mapping": loaders.verified.class_mapping,
        "preprocessing": loaders.verified.preprocessing,
        "split_bundle": str(bundle_root),
        "bundle_summary_sha256": loaders.verified.summary_sha256,
        "train_csv_sha256": loaders.verified.artifact_sha256["train.csv"],
        "val_csv_sha256": loaders.verified.artifact_sha256["val.csv"],
        "source_sha256": _source_hashes(root),
        "command": f"{sys.executable} -B -m src.training.baseline --dataset-root {dataset_root} --bundle {bundle_dir} --output {output_dir}",
        "resume_command": f"{sys.executable} -B -m src.training.baseline --dataset-root {dataset_root} --bundle {bundle_dir} --output {output_dir} --resume",
    }
    if resume:
        latest = torch.load(output_dir / "latest_resumable.pt", map_location="cpu", weights_only=False)
        if latest.get("schema_version") != 1 or latest.get("config") != CONFIG:
            raise ValueError("Latest checkpoint schema/config is incompatible with this runner")
        if latest.get("resolved_device") != str(device):
            raise ValueError("Resume device differs from the original run; refusing an inexact resume")

        provenance_path = output_dir / "provenance.json"
        if not provenance_path.is_file():
            raise FileNotFoundError("Run provenance is missing; refusing resume")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

        current_sources = _source_hashes(root)
        saved_sources = provenance.get("source_sha256")
        if saved_sources != current_sources:
            raise ValueError(
                "Source code hash mismatch on resume. Refusing to run with modified sources without explicit migration."
            )
        if provenance.get("bundle_summary_sha256") != loaders.verified.summary_sha256:
            raise ValueError("Bundle summary SHA256 mismatch on resume")
        if provenance.get("train_csv_sha256") != loaders.verified.artifact_sha256.get("train.csv"):
            raise ValueError("Train CSV SHA256 mismatch on resume")
        if provenance.get("val_csv_sha256") != loaders.verified.artifact_sha256.get("val.csv"):
            raise ValueError("Val CSV SHA256 mismatch on resume")
        if provenance.get("split_bundle") and Path(provenance["split_bundle"]).resolve() != bundle_root:
            raise ValueError("Split bundle mismatch on resume")

        provenance.setdefault("source_sha256_at_initialization", saved_sources)
        resumed_at = datetime.now(timezone.utc).isoformat()
        provenance.setdefault("resume_events", []).append({
            "at_utc": resumed_at,
            "from_epoch": latest.get("epoch"),
            "reason": "resumed from the last completed-epoch snapshot after the prior invocation stopped",
        })

        model.load_state_dict(latest["model_state_dict"], strict=True)
        optimizer.load_state_dict(latest["optimizer_state_dict"])
        history = latest.get("history", [])
        state = {
            "epoch": latest["epoch"],
            "best_validation_loss": latest.get("best_validation_loss"),
            "best_epoch": latest.get("best_epoch"),
            "epochs_without_improvement": latest.get("epochs_without_improvement", 0),
            "history": history,
            "resolved_device": str(device),
            "status": latest.get("status", "running"),
        }

        expected_best_epoch = None
        expected_best_loss = None
        expected_best_record = None
        if [record.get("epoch") for record in history] != list(range(1, int(state["epoch"]) + 1)):
            raise ValueError("Latest checkpoint history does not match its completed epoch")
        for record in history:
            rec_loss = float(record["validation"]["loss"])
            if not math.isfinite(rec_loss):
                raise ValueError("Latest checkpoint history contains a non-finite validation loss")
            if expected_best_loss is None or rec_loss < expected_best_loss:
                expected_best_loss = rec_loss
                expected_best_epoch = int(record["epoch"])
                expected_best_record = record

        if history and (state["best_epoch"] != expected_best_epoch
                        or state["best_validation_loss"] != expected_best_loss
                        or state["epochs_without_improvement"] != state["epoch"] - expected_best_epoch):
            raise ValueError("Latest checkpoint selection state disagrees with its committed history")

        best_path = output_dir / "best_validation.pt"
        best_exists = best_path.is_file()
        rebuild_best = not best_exists and state["epoch"] > 0
        if best_exists:
            _, best_metadata = load_checkpoint(best_path, map_location="cpu")
            if best_metadata["model"]["model_id"] != CONFIG["model_id"]:
                raise ValueError("Best checkpoint model identity differs from the dedicated CNN runner")
            artifact_epoch = int(best_metadata["epoch"])
            artifact_loss = float(best_metadata["validation"]["loss"])
            if artifact_epoch > state["epoch"]:
                raise ValueError("Best checkpoint is ahead of the latest committed epoch; refusing an ambiguous resume")
            rebuild_best = state["epoch"] > 0 and (
                artifact_epoch != expected_best_epoch or artifact_loss != expected_best_loss
            )
            if rebuild_best and expected_best_epoch != state["epoch"]:
                raise RuntimeError(
                    f"Best checkpoint at {best_path} is stale (epoch {artifact_epoch}, loss {artifact_loss}) "
                    f"relative to expected best epoch {expected_best_epoch} (loss {expected_best_loss}), "
                    f"and cannot be safely reconstructed from latest epoch {state['epoch']}"
                )
        elif rebuild_best and expected_best_epoch != state["epoch"]:
            raise FileNotFoundError(
                f"Best checkpoint is missing and cannot be reconstructed from latest epoch {state['epoch']} "
                f"(expected best epoch {expected_best_epoch})"
            )

        if rebuild_best:
            save_checkpoint(
                best_path, handle, model, CONFIG,
                loaders.verified.class_mapping, loaders.verified.preprocessing,
                provenance, epoch=state["epoch"],
                validation=expected_best_record["validation"], overwrite=best_exists,
            )

        if state["epochs_without_improvement"] >= CONFIG["early_stopping"]["patience"]:
            state["status"] = "early_stopped"
        elif state["epoch"] >= CONFIG["max_epochs"]:
            state["status"] = "completed_max_epochs"

        _json_write(provenance_path, provenance)
        _write_history(output_dir, history)
        estimated = _runtime_estimate(history)

        # Restore RNG after reconciliation and artifact writes.
        _restore_rng(latest["rng_state"], loaders.train)
    else:
        history = []
        state = {
            "epoch": 0, "best_validation_loss": None, "best_epoch": None,
            "epochs_without_improvement": 0, "history": history,
            "resolved_device": str(device), "status": "running",
        }
        _json_write(output_dir / "config.json", CONFIG)
        _json_write(output_dir / "provenance.json", provenance)
        _save_latest(output_dir, model, optimizer, loaders.train, state)
        estimated = None

    started_run = time.monotonic()
    try:
        start_epoch = state["epoch"] + 1
        if state["status"] in ("early_stopped", "completed_max_epochs"):
            start_epoch = CONFIG["max_epochs"] + 1
        for epoch in range(start_epoch, CONFIG["max_epochs"] + 1):
            loaders.train.dataset.set_epoch(epoch - 1)
            epoch_started = time.monotonic()
            train_started = time.monotonic()
            train_metrics = train_epoch(model, loaders.train, optimizer, device)
            train_seconds = time.monotonic() - train_started
            val_started = time.monotonic()
            val_metrics = validate_epoch(model, loaders.val, device)
            validation_seconds = time.monotonic() - val_started
            epoch_seconds = time.monotonic() - epoch_started
            improved = state["best_validation_loss"] is None or val_metrics["loss"] < state["best_validation_loss"]
            if improved:
                state["best_validation_loss"] = val_metrics["loss"]
                state["best_epoch"] = epoch
                state["epochs_without_improvement"] = 0
            else:
                state["epochs_without_improvement"] += 1
            record = {
                "epoch": epoch, "train": train_metrics, "validation": val_metrics,
                "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                "epoch_seconds": epoch_seconds, "improved_validation_loss": improved,
                "epochs_without_improvement": state["epochs_without_improvement"],
            }
            history.append(record)

            if state["epochs_without_improvement"] >= CONFIG["early_stopping"]["patience"]:
                state["status"] = "early_stopped"
            elif epoch >= CONFIG["max_epochs"]:
                state["status"] = "completed_max_epochs"
            else:
                state["status"] = "running"

            state.update({"epoch": epoch, "history": history})
            # Save latest first so an interrupted best write can be recovered from it.
            _save_latest(output_dir, model, optimizer, loaders.train, state)
            if improved:
                save_checkpoint(
                    output_dir / "best_validation.pt", handle, model, CONFIG,
                    loaders.verified.class_mapping, loaders.verified.preprocessing,
                    provenance, epoch=epoch, validation=val_metrics,
                    overwrite=(output_dir / "best_validation.pt").exists(),
                )
            _write_history(output_dir, history)
            if epoch == 2:
                estimated = _runtime_estimate(history)
                print(f"RUNTIME_ESTIMATE_AFTER_EPOCH_2 {json.dumps(estimated)}", flush=True)
            print(json.dumps({
                "epoch": epoch, "train": train_metrics, "validation": val_metrics,
                "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                "best_epoch": state["best_epoch"], "best_validation_loss": state["best_validation_loss"],
                "epochs_without_improvement": state["epochs_without_improvement"],
            }), flush=True)
            report = {
                "status": state["status"], "epochs_completed": epoch, "best_epoch": state["best_epoch"],
                "best_validation_loss": state["best_validation_loss"], "runtime_estimate_after_epoch_2": estimated,
                "actual_elapsed_seconds": time.monotonic() - started_run,
                "early_stopping_patience": CONFIG["early_stopping"]["patience"], "history": history,
            }
            _json_write(output_dir / "run_report.json", report)
            if state["status"] in ("early_stopped", "completed_max_epochs"):
                break
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        _json_write(output_dir / "run_report.json", {
            "status": "interrupted", "last_committed_epoch": state["epoch"],
            "note": "Partial-epoch state discarded; latest_resumable.pt remains the last completed-epoch snapshot.",
        })
        raise
    except Exception as exc:
        state["status"] = "interrupted_after_error"
        _json_write(output_dir / "run_report.json", {
            "status": state["status"], "error": repr(exc),
            "epochs_completed": state["epoch"], "best_epoch": state["best_epoch"],
            "best_validation_loss": state["best_validation_loss"], "runtime_estimate_after_epoch_2": estimated,
            "completed_epoch_seconds": sum(row["epoch_seconds"] for row in history),
            "actual_elapsed_seconds_this_invocation": time.monotonic() - started_run, "history": history,
            "latest_snapshot_preserved": True,
        })
        raise

    duration = sum(row["epoch_seconds"] for row in history)
    if not (output_dir / "best_validation.pt").is_file():
        raise RuntimeError("Training ended without a best-validation checkpoint")
    best_handle, best_metadata = load_checkpoint(output_dir / "best_validation.pt", map_location="cpu")
    val_batch, _ = next(iter(loaders.val))
    best_handle.model.eval()
    with torch.inference_mode():
        logits = best_handle.model(val_batch)
    verification = {
        "checkpoint_loaded": True,
        "model_id": best_metadata["model"]["model_id"],
        "architecture_fingerprint_matches": best_metadata["model"]["architecture_fingerprint"] == model_metadata(handle)["architecture_fingerprint"],
        "class_mapping_matches_locked_bundle": best_metadata["class_mapping"] == loaders.verified.class_mapping,
        "preprocessing_matches_locked_bundle": best_metadata["preprocessing"] == loaders.verified.preprocessing,
        "best_epoch_matches_selected_state": int(best_metadata["epoch"]) == state["best_epoch"],
        "best_loss_matches_selected_state": float(best_metadata["validation"]["loss"]) == float(state["best_validation_loss"]),
        "validation_batch_shape": list(val_batch.shape),
        "logits_shape": list(logits.shape),
        "logits_finite": bool(torch.isfinite(logits).all()),
    }
    if (verification["model_id"] != "custom_cnn"
            or not verification["architecture_fingerprint_matches"]
            or not verification["class_mapping_matches_locked_bundle"]
            or not verification["preprocessing_matches_locked_bundle"]
            or not verification["best_epoch_matches_selected_state"]
            or not verification["best_loss_matches_selected_state"]
            or logits.ndim != 2
            or logits.shape[0] != val_batch.shape[0]
            or logits.shape[1] != 27
            or not verification["logits_finite"]):
        raise RuntimeError(f"Best-checkpoint validation failed: {verification}")

    final_report = {
        "run_id": provenance.get("run_id"), "status": state["status"], "run_kind": "approved_custom_cnn_baseline",
        "scope": "full_locked_train_validation_partitions", "test_partition_access": "not_used",
        "validation_metrics_are_not_test_results": True, "epochs_completed": state["epoch"],
        "max_epochs": CONFIG["max_epochs"], "best_epoch": state["best_epoch"],
        "best_validation_loss": best_metadata["validation"]["loss"],
        "best_validation_accuracy": best_metadata["validation"]["accuracy"],
        "actual_training_duration_seconds": duration,
        "actual_run_wall_clock_seconds_since_creation": max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(provenance["created_at_utc"])).total_seconds()),
        "runtime_estimate_after_epoch_2": estimated,
        "verification": verification,
        "artifacts": {name: str(output_dir / name) for name in (
            "best_validation.pt", "latest_resumable.pt", "metrics.csv", "metrics.json", "training_curves.png",
            "config.json", "provenance.json", "run_report.json")},
        "history": history,
    }
    _json_write(output_dir / "run_report.json", final_report)
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the approved full-partition Custom CNN baseline")
    parser.add_argument("--dataset-root", type=Path, default=Path("archive"))
    parser.add_argument("--bundle", type=Path, default=Path("data/splits/primary27_seed42"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = run(args.dataset_root, args.bundle, args.output, resume=args.resume)
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
