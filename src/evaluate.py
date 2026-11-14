"""Evaluate validation-selected v2 checkpoints on the unchanged legacy holdout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.inspect_dataset import check_ancestry
from src.data.prepare_dataset import validate_safe_relative_path
from src.data.pipeline import ASLDataset
from src.data.trainval import verify_train_val_bundle
from src.training.checkpoint import load_checkpoint
from src.training.engine import select_device

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/model_stage/20261026/trainval_v2_baselines_run01"
BUNDLE = ROOT / "data/splits/primary27_trainval_v2_seed42"
LEGACY = ROOT / "data/splits/primary27_seed42"
MODELS = ("custom_cnn", "resnet18", "mobilenet_v3_small")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def classification_metrics(matrix: np.ndarray, labels: list[str]) -> dict:
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()
    precision = np.divide(correct, predicted, out=np.zeros(len(labels)), where=predicted > 0)
    recall = np.divide(correct, support, out=np.zeros(len(labels)), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(labels)), where=precision + recall > 0)
    return {
        "samples": int(matrix.sum()), "correct": int(correct.sum()),
        "accuracy": float(correct.sum() / matrix.sum()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "zero_division": 0,
        "macro_label_scope": f"all {len(labels)} locked classes, including zero predictions",
        "per_class": [
            {"class_id": i, "label": label, "precision": float(precision[i]),
             "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(labels)
        ],
    }


def freeze_models(output: Path) -> tuple[dict, object]:
    verified = verify_train_val_bundle(BUNDLE)
    summary = read_json(BUNDLE / "summary.json")
    original = read_json(LEGACY / "summary.json")
    pins = {}
    for name, expected in summary["source_original_pins"].items():
        path = LEGACY / name
        if sha256(path) != expected:
            raise ValueError(f"Original split lineage pin mismatch: {name}")
        pins[str(path)] = expected
    for name in ("summary.json", "train.csv", "val.csv", "class_mapping.json", "preprocessing.json"):
        path = BUNDLE / name
        pins[str(path)] = sha256(path)
    models = {}
    for model_id in MODELS:
        folder = RUNS / model_id
        config, report, provenance = [read_json(folder / name) for name in
                                      ("config.json", "run_report.json", "provenance.json")]
        handle, metadata = load_checkpoint(folder / "best_validation.pt")
        history = report["history"]
        best = min(history, key=lambda row: row["validation"]["loss"])
        checks = {
            "terminal_run": report["status"] in ("early_stopped", "completed_max_epochs", "completed"),
            "complete_history": [r["epoch"] for r in history] == list(range(1, report["epochs_completed"] + 1)),
            "model_identity": metadata["model"]["model_id"] == model_id == config["model_id"],
            "configuration": metadata["training_config"] == config,
            "mapping": metadata["class_mapping"] == verified.class_mapping,
            "preprocessing": metadata["preprocessing"] == verified.preprocessing,
            "selected_epoch": metadata["epoch"] == best["epoch"] == report["best_epoch"],
            "selected_loss": metadata["validation"]["loss"] == best["validation"]["loss"] == report["best_validation_loss"],
            "recorded_reload": report["checkpoint_verification"]["passed"] is True,
            "provenance": metadata["run_provenance"] == provenance,
            "split_pin": provenance["bundle_summary_sha256"] == verified.summary_sha256,
            "artifact_pins": all(provenance["artifact_sha256"][k] == v for k, v in verified.artifact_sha256.items()),
        }
        handle.model.eval()
        with torch.inference_mode():
            logits = handle.model(torch.zeros(1, 3, 224, 224))
        checks["reload_forward"] = tuple(logits.shape) == (1, 27) and bool(torch.isfinite(logits).all())
        if not all(checks.values()):
            raise ValueError(f"Freeze evidence missing/inconsistent for {model_id}: {checks}")
        # These files implement inference; runner-only edits do not alter frozen weights.
        for source in ("src/data/pipeline.py", "src/data/inspect_dataset.py", "src/data/prepare_dataset.py",
                       "src/models/model_zoo.py", "src/training/checkpoint.py"):
            if sha256(ROOT / source) != provenance["source_sha256"][source]:
                raise ValueError(f"Inference source changed since training: {source}")
        for name in ("best_validation.pt", "config.json", "provenance.json", "metrics.json", "run_report.json"):
            pins[str(folder / name)] = sha256(folder / name)
        models[model_id] = {
            "checkpoint": str(folder / "best_validation.pt"),
            "checkpoint_sha256": pins[str(folder / "best_validation.pt")],
            "config": config, "configuration_path": str(folder / "config.json"),
            "configuration_sha256": pins[str(folder / "config.json")],
            "validation_epoch": metadata["epoch"], "validation": metadata["validation"],
            "run_id": provenance["run_id"], "checks": checks,
            "training_source_sha256": provenance["source_sha256"],
        }
        del handle, logits
    frozen = {
        "status": "models_frozen_before_test_predictions", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "User request in this session authorizes freeze checks and one held-out evaluation of all three selected checkpoints.",
        "selection": "lowest validation loss; strict improvement; no test-based reselection or tuning",
        "models": models, "class_mapping": verified.class_mapping, "preprocessing": verified.preprocessing,
        "training_bundle": str(BUNDLE), "training_bundle_sha256": verified.summary_sha256,
        "test_manifest": str(LEGACY / "test.csv"),
        "test_manifest_sha256": original["output_artifact_sha256"]["test.csv"],
        "test_source_bundle": str(LEGACY), "test_source_summary_sha256": sha256(LEGACY / "summary.json"),
        "batch_size": 32, "shuffle": False, "augmentation": False, "model_mode": "eval",
        "predicted_class_rule": "argmax raw logits; no thresholds or test-time augmentation",
        "metric_policy": "27 fixed labels; zero division = 0; macro is unweighted mean across labels",
        "limitations": ["V2 similarity remediation covered train+validation only; near-similarity to this holdout is unaudited.",
                         "Signer/session independence is not certified; supplied Kaggle test images are not used.",
                         "Different initialization policies confound architecture-only comparisons."],
        "protected_sha256": pins, "evaluation_source_sha256": sha256(Path(__file__)),
        "command": [sys.executable, "-B", "-m", "src.evaluate", "--output", str(output)],
    }
    write_json(output / "freeze_manifest.json", frozen)
    return frozen, verified


def verify_holdout(frozen: dict, verified, output: Path) -> list[dict]:
    path = Path(frozen["test_manifest"])
    if sha256(path) != frozen["test_manifest_sha256"]:
        raise ValueError("Held-out test manifest does not match the original locked pin")
    records = read_csv(path)
    labels = frozen["class_mapping"]["label_to_id"]
    for row in records:
        validate_safe_relative_path(row["relative_path"])
        if (row["split"] != "test" or row["relative_path"].split("/")[0] != "asl_alphabet_train"
                or "asl_alphabet_test" in row["relative_path"] or "supplied_test" in row["relative_path"]
                or labels.get(row["effective_label"]) != int(row["class_id"])):
            raise ValueError("Invalid held-out row or class mapping")
        if any(not re.fullmatch(r"[0-9a-f]{64}", row[key]) for key in ("byte_sha256", "pixel_sha256", "group_id")):
            raise ValueError("Invalid held-out identity hash")
    expected = read_json(LEGACY / "summary.json")["counts"]["test_samples"]
    if len(records) != expected or len({r["relative_path"] for r in records}) != expected:
        raise ValueError("Held-out count mismatch or duplicate path")
    counts = {label: sum(r["effective_label"] == label for r in records) for label in labels}
    if any(count != 450 for count in counts.values()):
        raise ValueError("Held-out class counts differ from locked 450/class")
    active = verified.train_rows + verified.val_rows
    original = read_csv(LEGACY / "train.csv") + read_csv(LEGACY / "val.csv")
    if {r["relative_path"] for r in active} != {r["relative_path"] for r in original}:
        raise ValueError("V2 pool differs from original train+validation membership")
    overlaps = {key: len({r[key] for r in records} & {r[key] for r in active})
                for key in ("relative_path", "byte_sha256", "pixel_sha256")}
    overlaps["legacy_group_id"] = len({r["group_id"] for r in records} & {r["group_id"] for r in original})
    if any(overlaps.values()):
        raise ValueError(f"Held-out leakage in exact identities: {overlaps}")
    (output / "test_manifest.csv").write_bytes(path.read_bytes())
    write_json(output / "class_mapping.json", frozen["class_mapping"])
    write_json(output / "preprocessing.json", frozen["preprocessing"])
    write_json(output / "preflight_report.json", {
        "status": "passed", "models_ready_to_freeze": True, "samples": expected,
        "class_counts": counts, "exact_identity_overlaps": overlaps,
        "test_manifest_sha256": frozen["test_manifest_sha256"],
        "test_images_read_at_gate": False, "near_similarity_audit": "not_performed; limitation disclosed",
    })
    return records


def evaluate_model(model_id: str, frozen: dict, records: list[dict], loader, device, output: Path) -> dict:
    info = frozen["models"][model_id]
    checkpoint = Path(info["checkpoint"])
    if sha256(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after freeze")
    handle, metadata = load_checkpoint(checkpoint, map_location=device)
    model = handle.model.eval()
    labels = [frozen["class_mapping"]["id_to_label"][str(i)] for i in range(27)]
    matrix = np.zeros((27, 27), dtype=np.int64)
    predictions = []
    started = time.monotonic()
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            if tuple(logits.shape) != (len(targets), 27) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Test logits must be finite [B,27]")
            confidence, predicted = logits.softmax(1).max(1)
            for truth, pred, probability in zip(targets.tolist(), predicted.cpu().tolist(), confidence.cpu().tolist()):
                index = len(predictions)
                row = records[index]
                if truth != int(row["class_id"]):
                    raise RuntimeError("Test loader order differs from frozen manifest")
                matrix[truth, pred] += 1
                predictions.append({"row_index": index, "relative_path": row["relative_path"],
                                    "byte_sha256": row["byte_sha256"], "true_class_id": truth,
                                    "true_label": labels[truth], "predicted_class_id": pred,
                                    "predicted_label": labels[pred], "confidence": probability})
            if len(predictions) % 2048 == 0:
                print(json.dumps({"model": model_id, "samples_completed": len(predictions), "samples_total": len(records)}), flush=True)
    elapsed = time.monotonic() - started
    if len(predictions) != len(records) or sha256(checkpoint) != info["checkpoint_sha256"]:
        raise RuntimeError("Incomplete evaluation or changed checkpoint")
    folder = output / model_id
    folder.mkdir()
    write_csv(folder / "predictions.csv", list(predictions[0]), predictions)
    metrics = classification_metrics(matrix, labels)
    write_csv(folder / "per_class.csv", list(metrics["per_class"][0]), metrics["per_class"])
    write_json(folder / "per_class.json", metrics["per_class"])
    write_csv(folder / "confusion_matrix.csv", ["true_label"] + labels,
              [{"true_label": label, **dict(zip(labels, map(int, matrix[i])))} for i, label in enumerate(labels)])
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(matrix, cmap="Blues")
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=6,
                color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(xticks=range(27), yticks=range(27), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted label", ylabel="True label", title=f"{model_id}: frozen legacy holdout")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    result = {"model": model_id, "metrics": metrics, "evaluation_seconds": elapsed,
              "checkpoint": info, "test_manifest_sha256": frozen["test_manifest_sha256"],
              "freeze_manifest": str(output / "freeze_manifest.json"),
              "class_mapping": str(output / "class_mapping.json"), "preprocessing": str(output / "preprocessing.json"),
              "test_manifest": str(output / "test_manifest.csv"),
              "selection_after_test": "none; original validation-selected checkpoint retained",
              "test_feedback_used_for_changes": False, "limitations": frozen["limitations"]}
    write_json(folder / "metrics.json", result)
    print(json.dumps({"model": model_id, **{k: v for k, v in metrics.items() if k != "per_class"}}), flush=True)
    del model, handle
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run(output: Path) -> None:
    output = output.absolute()
    check_ancestry(output)
    output = output.resolve()
    for protected in (ROOT / "archive", ROOT / "data", RUNS):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Evaluation output overlaps protected data/training artifacts")
    output.mkdir(parents=True, exist_ok=False)
    try:
        torch.set_num_threads(4)
        frozen, verified = freeze_models(output)
        records = verify_holdout(frozen, verified, output)
        device = select_device("auto")
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        loader = DataLoader(ASLDataset(ROOT / "archive", records, is_train=False, seed=42,
                                       config=frozen["preprocessing"]), batch_size=32, shuffle=False, num_workers=0)
        versions = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
                    "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "cudnn_deterministic": True, "cudnn_benchmark": False}
        write_json(output / "environment.json", versions)
        results = [evaluate_model(mid, frozen, records, loader, device, output) for mid in MODELS]
        changed = [p for p, digest in frozen["protected_sha256"].items() if sha256(Path(p)) != digest]
        if sha256(Path(frozen["test_manifest"])) != frozen["test_manifest_sha256"] or changed:
            raise RuntimeError(f"Frozen input preservation failed: {changed}")
        rows = [{"model": r["model"], **{k: r["metrics"][k] for k in
                 ("samples", "correct", "accuracy", "macro_precision", "macro_recall", "macro_f1")}} for r in results]
        write_csv(output / "comparison.csv", list(rows[0]), rows)
        write_json(output / "evaluation_report.json", {"status": "completed", "results": rows,
                   "frozen_inputs_unchanged": True, "test_manifest_sha256": frozen["test_manifest_sha256"],
                   "finished_at_utc": datetime.now(timezone.utc).isoformat(), "environment": versions,
                   "limitations": frozen["limitations"], "tuning_or_reselection": False,
                   "deployment_recommendations": "not_performed"})
    except (Exception, KeyboardInterrupt) as exc:
        write_json(output / "failure_report.json", {"status": "stopped", "error": repr(exc),
                   "completed_model_directories": [mid for mid in MODELS if (output / mid / "metrics.json").is_file()]})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
