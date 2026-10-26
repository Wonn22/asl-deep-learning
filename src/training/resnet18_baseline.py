from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
# cuBLAS reads this setting during CUDA initialization; set it before importing
# torch so deterministic-algorithm mode can cover CUDA matrix multiplications.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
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
    "schema_version": 1,
    "model_id": "resnet18",
    "initialization": "imagenet1k_v1",
    "weights_enum": "ResNet18_Weights.IMAGENET1K_V1",
    "classifier_head": "random_linear_512_to_27",
    "trainable_layers": "all_from_epoch_1",
    "seed": 42,
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "learning_rate_schedule": None,
    "batch_size": 32,
    "max_epochs": 30,
    "early_stopping": {
        "monitor": "validation_loss",
        "patience": 5,
        "min_delta": 0.0,
        "improvement": "strict_less_than",
    },
    "num_workers": 0,
    "augmentation": "locked stochastic train-only; deterministic validation",
    "loss": "cross_entropy",
    "preprocessing": "locked bundle preprocessing, RGB 224x224 bilinear antialias, ImageNet normalization",
    "split_bundle": "data/splits/primary27_seed42",
    "test_partition_access": "not_used",
    "comparison_interpretation": "from_scratch_custom_cnn_vs_pretrained_resnet18_under_shared_optimization; not_architecture_isolated_or_optimal_configuration",
}

SOURCE_PATHS = (
    "src/training/resnet18_baseline.py",
    "src/training/engine.py",
    "src/training/checkpoint.py",
    "src/models/model_zoo.py",
    "src/data/trainval.py",
    "src/data/pipeline.py",
    "src/data/prepare_dataset.py",
)


def _json_write(path: Path, value: dict | list) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes(root: Path) -> dict[str, str]:
    return {name: _sha256(root / name) for name in SOURCE_PATHS}


def _git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state(train_loader) -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "train_loader_generator": train_loader.generator.get_state(),
    }


def _restore_rng(state: dict, train_loader) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state["bit_generator"],
        numpy_state["keys"].cpu().numpy().astype(np.uint32),
        int(numpy_state["position"]),
        int(numpy_state["has_gauss"]),
        float(numpy_state["cached_gaussian"]),
    ))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA RNG state is incompatible with the current device count")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    train_loader.generator.set_state(state["train_loader_generator"])


def _write_history(output_dir: Path, history: list[dict]) -> None:
    _json_write(output_dir / "metrics.json", history)
    columns = [
        "epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy",
        "train_seconds", "validation_seconds", "epoch_seconds", "improved_validation_loss",
        "epochs_without_improvement",
    ]
    fd, temp_name = tempfile.mkstemp(prefix=".metrics.csv.", suffix=".tmp", dir=output_dir)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in history:
                writer.writerow({
                    "epoch": row["epoch"],
                    "train_loss": row["train"]["loss"],
                    "train_accuracy": row["train"]["accuracy"],
                    "validation_loss": row["validation"]["loss"],
                    "validation_accuracy": row["validation"]["accuracy"],
                    "train_seconds": row["train_seconds"],
                    "validation_seconds": row["validation_seconds"],
                    "epoch_seconds": row["epoch_seconds"],
                    "improved_validation_loss": row["improved_validation_loss"],
                    "epochs_without_improvement": row["epochs_without_improvement"],
                })
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, output_dir / "metrics.csv")
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise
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
    fd, temp_name = tempfile.mkstemp(prefix=".training_curves.", suffix=".png", dir=output_dir)
    os.close(fd)
    try:
        figure.savefig(temp_name, dpi=150, format="png")
        with open(temp_name, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_name, output_dir / "training_curves.png")
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise
    finally:
        plt.close(figure)


def _weight_provenance() -> dict:
    from torchvision.models import ResNet18_Weights

    weights = ResNet18_Weights.IMAGENET1K_V1
    cache_path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    if not cache_path.is_file():
        raise FileNotFoundError(f"Official pretrained weight file is missing after model initialization: {cache_path}")
    digest = _sha256(cache_path)
    expected_prefix = cache_path.stem.rsplit("-", 1)[-1]
    if not digest.startswith(expected_prefix):
        raise ValueError("Cached pretrained ResNet18 weights do not match the torchvision filename hash")
    return {
        "enum": "ResNet18_Weights.IMAGENET1K_V1",
        "url": weights.url,
        "cache_path": str(cache_path.resolve()),
        "sha256": digest,
        "size_bytes": cache_path.stat().st_size,
    }


def _run_preflight(handle, loaders, device: torch.device) -> dict:
    model = handle.model.to(device)
    metadata = model_metadata(handle)
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if handle.spec.model_id != "resnet18" or handle.effective_initialization != "imagenet1k_v1":
        raise RuntimeError("Preflight model identity or pretrained initialization is incorrect")
    if handle.spec.weights_enum != CONFIG["weights_enum"] or handle.parameter_count != 11_190_363:
        raise RuntimeError("Preflight architecture or pretrained weights enum differs from the approved ResNet18")
    if trainable_count != handle.parameter_count or any(not parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Preflight found frozen ResNet18 parameters")
    if not isinstance(model.fc, torch.nn.Linear) or model.fc.in_features != 512 or model.fc.out_features != 27:
        raise RuntimeError("ResNet18 classifier is not the expected 512-to-27 random head")

    val_batch, val_labels = next(iter(loaders.val))
    model.eval()
    with torch.inference_mode():
        logits_before = model(val_batch.to(device)).detach().cpu()
        val_loss = float(torch.nn.functional.cross_entropy(logits_before, val_labels))
        val_accuracy = float((logits_before.argmax(1) == val_labels).float().mean())
    if logits_before.shape != (len(val_labels), 27) or not torch.isfinite(logits_before).all():
        raise RuntimeError("Preflight validation forward did not produce finite [B,27] logits")

    with tempfile.TemporaryDirectory(prefix="asl_resnet18_checkpoint_preflight_") as scratch:
        test_checkpoint = Path(scratch) / "roundtrip.pt"
        save_checkpoint(
            test_checkpoint, handle, model, CONFIG, loaders.verified.class_mapping,
            loaders.verified.preprocessing,
            {"run_kind": "bounded_preflight_only", "test_partition_access": "not_used"},
            epoch=0,
            validation={"loss": val_loss, "accuracy": val_accuracy, "scope": "one_validation_batch_preflight_only"},
        )
        restored, _ = load_checkpoint(test_checkpoint, map_location=device)
        restored.model.eval()
        with torch.inference_mode():
            logits_after = restored.model(val_batch.to(device)).detach().cpu()
        if not torch.equal(logits_before, logits_after):
            raise RuntimeError("Preflight checkpoint reload changed validation logits")

    loaders.train.dataset.set_epoch(0)
    train_batch, train_labels = next(iter(loaders.train))
    model.train()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    train_logits = model(train_batch.to(device))
    loss = torch.nn.functional.cross_entropy(train_logits, train_labels.to(device, dtype=torch.long))
    loss.backward()
    if not torch.isfinite(loss):
        raise RuntimeError("Preflight training loss is not finite")
    if model.conv1.weight.grad is None or model.conv1.weight.grad.abs().sum().item() == 0:
        raise RuntimeError("Preflight did not propagate gradients into the ResNet18 stem")
    if model.fc.weight.grad is None or model.fc.weight.grad.abs().sum().item() == 0:
        raise RuntimeError("Preflight did not propagate gradients into the classifier head")
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    result = {
        "status": "passed",
        "model_id": handle.spec.model_id,
        "effective_initialization": handle.effective_initialization,
        "weights_enum": handle.spec.weights_enum,
        "architecture_fingerprint": metadata["architecture_fingerprint"],
        "parameter_count": handle.parameter_count,
        "trainable_parameter_count": trainable_count,
        "trainable_layers": sorted({name.split(".", 1)[0] for name, parameter in model.named_parameters() if parameter.requires_grad}),
        "classifier": {"in_features": model.fc.in_features, "out_features": model.fc.out_features, "initialization": "random"},
        "validation_batch_shape": list(val_batch.shape),
        "validation_logits_shape": list(logits_before.shape),
        "validation_logits_finite": bool(torch.isfinite(logits_before).all()),
        "checkpoint_reload_exact": True,
        "train_batch_shape": list(train_batch.shape),
        "train_logits_shape": list(train_logits.shape),
        "train_loss_finite": bool(torch.isfinite(loss)),
        "gradient_reached_stem": True,
        "gradient_reached_head": True,
        "optimizer_step_performed": False,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "gpu_total_bytes": int(torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else None,
        "test_partition_access": "not_used",
    }
    model.zero_grad(set_to_none=True)
    return result


def _save_latest(output_dir: Path, model, optimizer, train_loader, state: dict, run_id: str, rng_state: dict) -> None:
    _atomic_torch_save(output_dir / "latest_resumable.pt", {
        "schema_version": 1,
        "config": CONFIG,
        "run_id": run_id,
        "model_state_dict": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None,
        "epoch": state["epoch"],
        "best_validation_loss": state["best_validation_loss"],
        "best_epoch": state["best_epoch"],
        "epochs_without_improvement": state["epochs_without_improvement"],
        "history": state["history"],
        "rng_state": rng_state,
        "resolved_device": state["resolved_device"],
        "status": state["status"],
    })


def _runtime_estimate(history: list[dict], current_epoch: int) -> dict | None:
    if len(history) < 2:
        return None
    first_two = history[:2]
    observed = [row["epoch_seconds"] for row in first_two]
    # This is a forecast made at epoch 2; preserve its horizon in every later
    # live/final report instead of shrinking it as training advances.
    remaining = max(0, CONFIG["max_epochs"] - 2)
    return {
        "basis": "single actual run; first two completed epochs",
        "remaining_epochs_at_estimate": remaining,
        "remaining_seconds_range": [round(min(observed) * remaining, 3), round(max(observed) * remaining, 3)],
        "first_two_train_seconds": [row["train_seconds"] for row in first_two],
        "first_two_validation_seconds": [row["validation_seconds"] for row in first_two],
        "first_two_epoch_seconds": observed,
        "uncertainty_note": "Ballpark scales the faster and slower of two epochs; decode variation, warm-up, system load, and early stopping change total time.",
    }


def _provenance(root: Path, dataset_root: Path, bundle_root: Path, loaders, handle, weights: dict, device: torch.device, command: str) -> dict:
    gpu_properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    return {
        "run_kind": "approved_resnet18_baseline",
        "scope": "full_locked_train_validation_partitions",
        "metric_interpretation": "validation_metrics_are_not_test_results",
        "test_partition_access": "not_used",
        "validation_use": "checkpoint_selection_and_early_stopping_only",
        "comparison_interpretation": CONFIG["comparison_interpretation"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": str(uuid.uuid4()),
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
        "gpu_properties": ({
            "total_memory_bytes": int(gpu_properties.total_memory),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
        } if gpu_properties else None),
        "determinism": {
            "seed": CONFIG["seed"],
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "deterministic_algorithms": "enabled_warn_only",
        },
        "architecture": model_metadata(handle),
        "parameter_count": handle.parameter_count,
        "trainable_parameter_count": sum(parameter.numel() for parameter in handle.model.parameters() if parameter.requires_grad),
        "trainable_layers": sorted({name.split(".", 1)[0] for name, parameter in handle.model.named_parameters() if parameter.requires_grad}),
        "weights": weights,
        "train_rows": len(loaders.verified.train_rows),
        "validation_rows": len(loaders.verified.val_rows),
        "class_mapping": loaders.verified.class_mapping,
        "preprocessing": loaders.verified.preprocessing,
        "split_bundle": str(bundle_root),
        "dataset_root": str(dataset_root),
        "bundle_summary_sha256": loaders.verified.summary_sha256,
        "train_csv_sha256": loaders.verified.artifact_sha256["train.csv"],
        "val_csv_sha256": loaders.verified.artifact_sha256["val.csv"],
        "source_sha256": _source_hashes(root),
        "command": command,
        "resume_command": f"{command} --resume",
    }


def run(dataset_root: Path, bundle_dir: Path, output_dir: Path, resume: bool = False) -> dict:
    root = Path(__file__).resolve().parents[2]
    raw_root = dataset_root.resolve(strict=True)
    bundle_root = bundle_dir.resolve(strict=True)
    expected_bundle = (root / CONFIG["split_bundle"]).resolve(strict=True)
    if bundle_root != expected_bundle:
        raise ValueError(f"This approved run is locked to split bundle {expected_bundle}")
    output_resolved = output_dir.absolute().resolve(strict=False)
    check_ancestry(output_resolved)
    for label, protected in (("dataset", raw_root), ("bundle", bundle_root)):
        if output_resolved == protected or output_resolved.is_relative_to(protected) or protected.is_relative_to(output_resolved):
            raise ValueError(f"Output must be separate from the raw {label} and split bundle")
    if resume:
        if not output_resolved.is_dir() or not (output_resolved / "latest_resumable.pt").is_file():
            raise FileNotFoundError("--resume requires an existing run directory with latest_resumable.pt")
    elif output_resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing ResNet18 run directory: {output_resolved}")

    loaders = build_train_val_loaders(
        dataset_root, bundle_dir, batch_size=CONFIG["batch_size"],
        num_workers=CONFIG["num_workers"], seed=CONFIG["seed"],
    )
    device = select_device("auto")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    _seed_everything(CONFIG["seed"])

    if resume:
        if not (output_resolved / "preflight_report.json").is_file():
            raise FileNotFoundError("Resume requires the original successful preflight report")
        preflight = json.loads((output_resolved / "preflight_report.json").read_text(encoding="utf-8"))
        if preflight.get("status") != "passed":
            raise ValueError("Original ResNet18 preflight did not pass")
    else:
        first_handle = build_model("resnet18", seed=CONFIG["seed"], load_pretrained=True)
        preflight = _run_preflight(first_handle, loaders, device)
        preflight["weights"] = _weight_provenance()
        del first_handle
        if device.type == "cuda":
            torch.cuda.empty_cache()

    handle = build_model("resnet18", seed=CONFIG["seed"], load_pretrained=True)
    for parameter in handle.model.parameters():
        parameter.requires_grad_(True)
    if handle.effective_initialization != "imagenet1k_v1" or any(not p.requires_grad for p in handle.model.parameters()):
        raise RuntimeError("Fresh experiment model does not match the approved pretrained all-layer setup")
    model = handle.model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    weights = _weight_provenance()
    run_id: str
    provenance_path = output_resolved / "provenance.json"
    config_path = output_resolved / "config.json"

    if resume:
        latest = torch.load(output_resolved / "latest_resumable.pt", map_location="cpu", weights_only=True)
        if latest.get("schema_version") != 1 or latest.get("config") != CONFIG:
            raise ValueError("Latest checkpoint schema/config is incompatible with this ResNet18 runner")
        if latest.get("resolved_device") != str(device):
            raise ValueError("Resume device differs from the original run")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        current_sources = _source_hashes(root)
        if provenance.get("source_sha256") != current_sources:
            raise ValueError("Source code changed since the run started; refusing mixed-provenance resume")
        if provenance.get("bundle_summary_sha256") != loaders.verified.summary_sha256 or provenance.get("train_csv_sha256") != loaders.verified.artifact_sha256["train.csv"] or provenance.get("val_csv_sha256") != loaders.verified.artifact_sha256["val.csv"]:
            raise ValueError("Locked train/validation bundle changed since the run started")
        if provenance.get("weights") != weights:
            raise ValueError("Pretrained ResNet18 weight identity changed since the run started")
        model.load_state_dict(latest["model_state_dict"], strict=True)
        optimizer.load_state_dict(latest["optimizer_state_dict"])
        history = latest["history"]
        state = {
            "epoch": int(latest["epoch"]),
            "best_validation_loss": latest["best_validation_loss"],
            "best_epoch": latest["best_epoch"],
            "epochs_without_improvement": int(latest["epochs_without_improvement"]),
            "history": history,
            "status": latest["status"],
            "resolved_device": str(device),
        }
        run_id = str(latest["run_id"])
        best_path = output_resolved / "best_validation.pt"
        if best_path.is_file():
            _, best_metadata = load_checkpoint(best_path, map_location="cpu")
            if int(best_metadata["epoch"]) > state["epoch"]:
                raise ValueError("Best checkpoint is ahead of the last completed epoch")
            if int(best_metadata["epoch"]) != state["best_epoch"]:
                if state["best_epoch"] != state["epoch"]:
                    raise ValueError("Best checkpoint and latest checkpoint disagree")
                best_row = next((row for row in history if row["epoch"] == state["epoch"]), None)
                if best_row is None or not best_row["improved_validation_loss"]:
                    raise ValueError("Cannot reconstruct the best checkpoint from latest snapshot")
                save_checkpoint(best_path, handle, model, CONFIG, loaders.verified.class_mapping,
                                loaders.verified.preprocessing, provenance, epoch=state["epoch"],
                                validation=best_row["validation"], overwrite=True)
            elif float(best_metadata["validation"]["loss"]) != float(state["best_validation_loss"]):
                raise ValueError("Best checkpoint loss differs from the latest committed early-stopping state")
        elif state["epoch"] > 0 and state["best_epoch"] == state["epoch"]:
            best_row = next((row for row in history if row["epoch"] == state["epoch"]), None)
            if best_row is None or not best_row["improved_validation_loss"]:
                raise ValueError("Latest snapshot cannot reconstruct its missing best checkpoint")
            save_checkpoint(best_path, handle, model, CONFIG, loaders.verified.class_mapping,
                            loaders.verified.preprocessing, provenance, epoch=state["epoch"],
                            validation=best_row["validation"], overwrite=False)
        elif state["epoch"] > 0:
            raise FileNotFoundError("Best validation checkpoint is missing and cannot be reconstructed")
        provenance.setdefault("resume_events", []).append({
            "at_utc": datetime.now(timezone.utc).isoformat(),
            "from_completed_epoch": state["epoch"],
            "reason": "resumed from the last atomic completed-epoch checkpoint",
        })
        _json_write(provenance_path, provenance)
        _write_history(output_resolved, history)
        _restore_rng(latest["rng_state"], loaders.train)
    else:
        output_resolved.mkdir(parents=True, exist_ok=False)
        loaders.train.generator.manual_seed(CONFIG["seed"])
        provenance = _provenance(
            root, raw_root, bundle_root, loaders, handle, weights, device,
            f"{sys.executable} -B -m src.training.resnet18_baseline --dataset-root {dataset_root} --bundle {bundle_dir} --output {output_resolved}",
        )
        run_id = provenance["run_id"]
        _json_write(config_path, CONFIG)
        _json_write(provenance_path, provenance)
        _json_write(output_resolved / "preflight_report.json", preflight)
        state = {
            "epoch": 0,
            "best_validation_loss": None,
            "best_epoch": None,
            "epochs_without_improvement": 0,
            "history": [],
            "status": "running",
            "resolved_device": str(device),
        }
        history = state["history"]
        _save_latest(output_resolved, model, optimizer, loaders.train, state, run_id, _rng_state(loaders.train))

    started_invocation = time.monotonic()
    committed_state = dict(state, history=list(state["history"]))
    estimate = _runtime_estimate(history, state["epoch"])
    try:
        if state["status"] not in {"early_stopped", "completed_max_epochs"}:
            for epoch in range(state["epoch"] + 1, CONFIG["max_epochs"] + 1):
                loaders.train.dataset.set_epoch(epoch - 1)
                epoch_started = time.monotonic()
                train_started = time.monotonic()
                train_metrics = train_epoch(model, loaders.train, optimizer, device)
                train_seconds = time.monotonic() - train_started
                val_started = time.monotonic()
                val_metrics = validate_epoch(model, loaders.val, device)
                validation_seconds = time.monotonic() - val_started
                epoch_seconds = time.monotonic() - epoch_started
                if not all(math.isfinite(float(metrics["loss"])) and math.isfinite(float(metrics["accuracy"])) for metrics in (train_metrics, val_metrics)):
                    raise FloatingPointError(f"Non-finite metrics at epoch {epoch}")
                improved = state["best_validation_loss"] is None or val_metrics["loss"] < state["best_validation_loss"] - CONFIG["early_stopping"]["min_delta"]
                if improved:
                    best_loss = float(val_metrics["loss"])
                    best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    best_loss = state["best_validation_loss"]
                    best_epoch = state["best_epoch"]
                    epochs_without_improvement = state["epochs_without_improvement"] + 1
                record = {
                    "epoch": epoch,
                    "train": train_metrics,
                    "validation": val_metrics,
                    "train_seconds": train_seconds,
                    "validation_seconds": validation_seconds,
                    "epoch_seconds": epoch_seconds,
                    "improved_validation_loss": improved,
                    "epochs_without_improvement": epochs_without_improvement,
                }
                history.append(record)
                next_status = "running"
                if epochs_without_improvement >= CONFIG["early_stopping"]["patience"]:
                    next_status = "early_stopped"
                elif epoch >= CONFIG["max_epochs"]:
                    next_status = "completed_max_epochs"
                state = {
                    "epoch": epoch,
                    "best_validation_loss": best_loss,
                    "best_epoch": best_epoch,
                    "epochs_without_improvement": epochs_without_improvement,
                    "history": history,
                    "status": next_status,
                    "resolved_device": str(device),
                }
                end_epoch_rng = _rng_state(loaders.train)
                _save_latest(output_resolved, model, optimizer, loaders.train, state, run_id, end_epoch_rng)
                committed_state = dict(state, history=list(history))
                if improved:
                    save_checkpoint(
                        output_resolved / "best_validation.pt", handle, model, CONFIG,
                        loaders.verified.class_mapping, loaders.verified.preprocessing,
                        provenance, epoch=epoch, validation=val_metrics,
                        overwrite=(output_resolved / "best_validation.pt").exists(),
                    )
                _write_history(output_resolved, history)
                estimate = _runtime_estimate(history, epoch)
                if epoch == 2:
                    print(f"RUNTIME_ESTIMATE_AFTER_EPOCH_2 {json.dumps(estimate)}", flush=True)
                print(json.dumps({
                    "epoch": epoch,
                    "train": train_metrics,
                    "validation": val_metrics,
                    "train_seconds": train_seconds,
                    "validation_seconds": validation_seconds,
                    "epoch_seconds": epoch_seconds,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_loss,
                    "epochs_without_improvement": epochs_without_improvement,
                    "status": next_status,
                }), flush=True)
                _json_write(output_resolved / "run_report.json", {
                    "run_id": run_id,
                    "status": next_status,
                    "epochs_completed": epoch,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_loss,
                    "runtime_estimate_after_epoch_2": estimate,
                    "actual_elapsed_seconds_this_invocation": time.monotonic() - started_invocation,
                    "completed_epoch_seconds": sum(row["epoch_seconds"] for row in history),
                    "history": history,
                    "test_partition_access": "not_used",
                })
                if next_status in {"early_stopped", "completed_max_epochs"}:
                    break
    except KeyboardInterrupt:
        _json_write(output_resolved / "interruption.json", {
            "status": "interrupted",
            "last_committed_epoch": committed_state["epoch"],
            "note": "Partial-epoch tensors were discarded; latest_resumable.pt remains the last completed-epoch snapshot.",
        })
        raise
    except Exception as exc:
        _json_write(output_resolved / "interruption.json", {
            "status": "interrupted_after_error",
            "error": repr(exc),
            "last_committed_epoch": committed_state["epoch"],
            "note": "latest_resumable.pt was not overwritten with partial-epoch state.",
        })
        raise

    if state["epoch"] >= CONFIG["max_epochs"] and state["status"] == "running":
        state["status"] = "completed_max_epochs"
    _write_history(output_resolved, history)
    latest_path = output_resolved / "latest_resumable.pt"
    latest_verified = torch.load(latest_path, map_location="cpu", weights_only=True)
    required_rng_keys = {"python", "numpy", "torch_cpu", "torch_cuda", "train_loader_generator"}
    if (latest_verified["epoch"] != state["epoch"] or latest_verified["status"] != state["status"]
            or latest_verified["history"][-1]["epoch"] != state["epoch"]
            or not latest_verified["optimizer_state_dict"]
            or not required_rng_keys.issubset(latest_verified["rng_state"])):
        raise RuntimeError("Latest resumable checkpoint failed its state/optimizer/RNG verification")
    best_path = output_resolved / "best_validation.pt"
    if not best_path.is_file():
        raise RuntimeError("Run ended without a best validation checkpoint")
    best_handle, best_metadata = load_checkpoint(best_path, map_location="cpu")
    if (int(best_metadata["epoch"]) != int(state["best_epoch"])
            or float(best_metadata["validation"]["loss"]) != float(state["best_validation_loss"])):
        raise RuntimeError("Best validation checkpoint metadata does not match the run's selected best epoch/loss")
    val_batch, _ = next(iter(loaders.val))
    best_handle.model.eval()
    with torch.inference_mode():
        logits = best_handle.model(val_batch)
    verification = {
        "checkpoint_loaded": True,
        "model_id": best_metadata["model"]["model_id"],
        "initialization": best_metadata["initialization"]["effective"],
        "weights_enum": best_metadata["initialization"]["weights_enum"],
        "class_mapping_matches_locked_bundle": best_metadata["class_mapping"] == loaders.verified.class_mapping,
        "preprocessing_matches_locked_bundle": best_metadata["preprocessing"] == loaders.verified.preprocessing,
        "architecture_fingerprint_matches": best_metadata["model"]["architecture_fingerprint"] == model_metadata(handle)["architecture_fingerprint"],
        "validation_batch_shape": list(val_batch.shape),
        "logits_shape": list(logits.shape),
        "logits_finite": bool(torch.isfinite(logits).all()),
    }
    if (verification["model_id"] != "resnet18" or verification["initialization"] != "imagenet1k_v1"
            or verification["weights_enum"] != CONFIG["weights_enum"]
            or not verification["class_mapping_matches_locked_bundle"]
            or not verification["preprocessing_matches_locked_bundle"]
            or not verification["architecture_fingerprint_matches"]
            or logits.ndim != 2 or logits.shape[1] != 27 or not verification["logits_finite"]):
        raise RuntimeError(f"Best checkpoint verification failed: {verification}")
    interruption_path = output_resolved / "interruption.json"
    if interruption_path.is_file():
        interruption = json.loads(interruption_path.read_text(encoding="utf-8"))
        interruption.update({
            "status": "recovered_and_completed",
            "recovered_at_utc": datetime.now(timezone.utc).isoformat(),
            "recovered_through_epoch": state["epoch"],
            "note": "The interrupted attempt resumed from its last completed-epoch checkpoint and reached the recorded terminal status.",
        })
        _json_write(interruption_path, interruption)
    duration = sum(row["epoch_seconds"] for row in history)
    created_at = datetime.fromisoformat(provenance["created_at_utc"])
    final_report = {
        "run_id": run_id,
        "run_kind": "approved_resnet18_baseline",
        "status": state["status"],
        "stopping_reason": state["status"],
        "scope": "full_locked_train_validation_partitions",
        "test_partition_access": "not_used",
        "validation_metrics_are_not_test_results": True,
        "comparison_interpretation": CONFIG["comparison_interpretation"],
        "epochs_completed": state["epoch"],
        "max_epochs": CONFIG["max_epochs"],
        "best_epoch": state["best_epoch"],
        "best_validation_loss": best_metadata["validation"]["loss"],
        "best_validation_accuracy": best_metadata["validation"]["accuracy"],
        "actual_training_duration_seconds": duration,
        "actual_train_seconds": sum(row["train_seconds"] for row in history),
        "actual_validation_seconds": sum(row["validation_seconds"] for row in history),
        "actual_wall_clock_seconds_since_run_created": max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds()),
        "runtime_estimate_after_epoch_2": estimate,
        "verification": verification,
        "latest_checkpoint_verification": {
            "loaded_with_weights_only": True,
            "epoch_matches_final_state": True,
            "status_matches_final_state": True,
            "optimizer_state_present": True,
            "rng_states_present": sorted(required_rng_keys),
        },
        "preflight": preflight,
        "artifacts": {name: str(output_resolved / name) for name in (
            "best_validation.pt", "latest_resumable.pt", "metrics.csv", "metrics.json",
            "training_curves.png", "config.json", "provenance.json", "preflight_report.json",
            "run_report.json", "interruption.json",
        ) if (output_resolved / name).exists() or name != "interruption.json"},
        "history": history,
    }
    _json_write(output_resolved / "run_report.json", final_report)
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the approved full-partition ResNet18 baseline")
    parser.add_argument("--dataset-root", type=Path, default=Path("archive"))
    parser.add_argument("--bundle", type=Path, default=Path("data/splits/primary27_seed42"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = run(args.dataset_root, args.bundle, args.output, resume=args.resume)
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
