from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from src.data.prepare_dataset import (
    DEFAULT_PREPROCESSING_CONFIG,
    EXCLUDED_MOTION_CLASSES,
    PRIMARY_CLASSES,
    PRIMARY_CLASS_TO_ID,
    validate_preprocessing_config,
)
from src.models.model_zoo import MODEL_SPECS, ModelHandle, architecture_fingerprint, build_architecture, model_metadata

CHECKPOINT_SCHEMA_VERSION = 1


def _canonical_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _canonical_class_mapping() -> dict:
    return {
        "classes": [
            {"source_label": label, "class_id": idx, "display_name": label}
            for idx, label in enumerate(PRIMARY_CLASSES)
        ],
        "label_to_id": PRIMARY_CLASS_TO_ID,
        "id_to_label": {str(idx): label for idx, label in enumerate(PRIMARY_CLASSES)},
        "excluded_classes": [
            {"label": label, "reason": "motion_dependent_sign_excluded_from_static_primary"}
            for label in EXCLUDED_MOTION_CLASSES
        ],
    }


def save_checkpoint(
    path: Path | str,
    handle: ModelHandle,
    model: nn.Module,
    config: dict,
    class_mapping: dict,
    preprocessing: dict,
    provenance: dict,
    epoch: int,
    validation: dict,
    overwrite: bool = False,
) -> dict:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite checkpoint: {target}")
    metadata = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": model_metadata(handle),
        "initialization": {
            "policy": handle.spec.initialization,
            "effective": handle.effective_initialization,
            "weights_enum": handle.spec.weights_enum,
            "torchvision_head": "random",
        },
        "class_mapping": class_mapping,
        "class_mapping_sha256": _canonical_hash(class_mapping),
        "preprocessing": preprocessing,
        "preprocessing_sha256": _canonical_hash(preprocessing),
        "training_config": config,
        "run_provenance": provenance,
        "epoch": int(epoch),
        "validation": validation,
    }
    if class_mapping != _canonical_class_mapping():
        raise ValueError("Checkpoint class mapping must be the canonical reversible primary-27 mapping")
    if validate_preprocessing_config(preprocessing) != DEFAULT_PREPROCESSING_CONFIG:
        raise ValueError("Checkpoint preprocessing must match the locked shared pipeline")
    json.dumps(metadata, sort_keys=True, allow_nan=False)
    payload = {"metadata": metadata, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        with open(temp_name, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise
    return metadata


def load_checkpoint(path: Path | str, map_location: str | torch.device = "cpu") -> tuple[ModelHandle, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported or malformed checkpoint metadata")
    model_data = metadata.get("model", {})
    model_id = model_data.get("model_id")
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown checkpoint model_id: {model_id}")
    spec = MODEL_SPECS[model_id]
    if model_data.get("num_classes") != len(PRIMARY_CLASSES):
        raise ValueError("Checkpoint does not contain the primary 27-class model")
    initialization = metadata.get("initialization", {})
    if initialization.get("policy") != spec.initialization or model_data.get("initialization_policy") != spec.initialization:
        raise ValueError("Checkpoint initialization policy differs from the registered model policy")
    expected_effective = "random" if spec.initialization == "random" else "imagenet1k_v1"
    if initialization.get("effective") != expected_effective or model_data.get("effective_initialization") != expected_effective:
        raise ValueError("Checkpoint effective initialization is inconsistent")
    if initialization.get("weights_enum") != spec.weights_enum or model_data.get("weights_enum") != spec.weights_enum:
        raise ValueError("Checkpoint pretrained weights enum does not match model identity")
    if initialization.get("torchvision_head") != "random" or model_data.get("classifier_head_initialization") != "random":
        raise ValueError("Classifier head initialization metadata is invalid")
    mapping = metadata.get("class_mapping")
    preprocessing = metadata.get("preprocessing")
    if not isinstance(mapping, dict) or _canonical_hash(mapping) != metadata.get("class_mapping_sha256"):
        raise ValueError("Checkpoint class mapping hash is invalid")
    if mapping != _canonical_class_mapping():
        raise ValueError("Checkpoint class mapping differs from the canonical primary-27 mapping")
    if not isinstance(preprocessing, dict) or _canonical_hash(preprocessing) != metadata.get("preprocessing_sha256"):
        raise ValueError("Checkpoint preprocessing hash is invalid")
    if validate_preprocessing_config(preprocessing) != DEFAULT_PREPROCESSING_CONFIG:
        raise ValueError("Checkpoint preprocessing differs from the locked shared pipeline")
    handle = build_architecture(model_id)
    if model_data.get("architecture_fingerprint") != architecture_fingerprint(handle.model, spec):
        raise ValueError("Checkpoint architecture module graph differs from the registered model")
    handle.model.load_state_dict(payload["state_dict"], strict=True)
    handle.effective_initialization = expected_effective
    handle.model.to(map_location)
    return handle, metadata
