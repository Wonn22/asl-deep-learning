from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn
from torchvision import models

from src.data.prepare_dataset import PRIMARY_CLASSES

Initialization = Literal["random", "imagenet1k_v1"]


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    initialization: Initialization
    weights_enum: str | None
    architecture: str

    @property
    def fingerprint(self) -> str:
        payload = {
            **asdict(self),
            "num_classes": len(PRIMARY_CLASSES),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class ModelHandle:
    model: nn.Module
    spec: ModelSpec
    effective_initialization: str
    parameter_count: int


def architecture_fingerprint(model: nn.Module, spec: ModelSpec) -> str:
    descriptors = []
    for name, module in model.named_modules():
        attrs = {}
        for key, value in vars(module).items():
            if key.startswith("_") or key == "training":
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                attrs[key] = value
            elif isinstance(value, (tuple, list)) and all(isinstance(v, (str, int, float, bool)) or v is None for v in value):
                attrs[key] = list(value)
        descriptors.append({
            "name": name,
            "type": f"{type(module).__module__}.{type(module).__qualname__}",
            "attributes": attrs,
            "parameters": {key: list(param.shape) for key, param in module.named_parameters(recurse=False)},
            "buffers": {key: list(buffer.shape) for key, buffer in module.named_buffers(recurse=False)},
        })
    payload = {"spec": spec.fingerprint, "module_graph": descriptors}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


MODEL_SPECS = {
    "custom_cnn": ModelSpec("custom_cnn", "custom_cnn", "random", None, "custom_cnn_v1_channels_16_32_64_96"),
    "resnet18": ModelSpec("resnet18", "resnet18", "imagenet1k_v1", "ResNet18_Weights.IMAGENET1K_V1", "torchvision_resnet18_v1"),
    "mobilenet_v3_small": ModelSpec("mobilenet_v3_small", "mobilenet_v3_small", "imagenet1k_v1", "MobileNet_V3_Small_Weights.IMAGENET1K_V1", "torchvision_mobilenet_v3_small_v1"),
}


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 27) -> None:
        super().__init__()
        widths = (16, 32, 64, 96)
        blocks: list[nn.Module] = []
        in_channels = 3
        for width in widths:
            blocks.extend((
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            in_channels = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.2)
        self.head = nn.Linear(widths[-1], num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.features(inputs)).flatten(1)
        return self.head(self.dropout(features))


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _construct_model(model_id: str, load_pretrained: bool) -> tuple[nn.Module, str]:
    spec = MODEL_SPECS[model_id]
    if model_id == "custom_cnn":
        return CustomCNN(len(PRIMARY_CLASSES)), "random"
    if model_id == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if load_pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(PRIMARY_CLASSES))
    else:
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if load_pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        final = model.classifier[-1]
        model.classifier[-1] = nn.Linear(final.in_features, len(PRIMARY_CLASSES))
    return model, "imagenet1k_v1" if weights is not None else "random"


def build_architecture(model_id: str) -> ModelHandle:
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown model_id {model_id!r}; expected one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[model_id]
    with torch.random.fork_rng(devices=[]):
        model, _ = _construct_model(model_id, load_pretrained=False)
    effective = "architecture_only"
    head = model.head if model_id == "custom_cnn" else model.fc if model_id == "resnet18" else model.classifier[-1]
    if head.out_features != len(PRIMARY_CLASSES):
        raise RuntimeError(f"{model_id} head must emit {len(PRIMARY_CLASSES)} logits")
    return ModelHandle(model, spec, effective, sum(p.numel() for p in model.parameters()))


def build_model(model_id: str, seed: int = 42, load_pretrained: bool = True) -> ModelHandle:
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown model_id {model_id!r}; expected one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[model_id]
    if spec.initialization == "imagenet1k_v1" and not load_pretrained:
        raise ValueError(f"{model_id} requires approved ImageNet initialization")
    _seed(seed)
    model, effective = _construct_model(model_id, load_pretrained=load_pretrained)

    head = model.head if model_id == "custom_cnn" else model.fc if model_id == "resnet18" else model.classifier[-1]
    if head.out_features != len(PRIMARY_CLASSES):
        raise RuntimeError(f"{model_id} head must emit {len(PRIMARY_CLASSES)} logits")
    return ModelHandle(model, spec, effective, sum(p.numel() for p in model.parameters()))


def model_metadata(handle: ModelHandle) -> dict:
    return {
        "model_id": handle.spec.model_id,
        "family": handle.spec.family,
        "architecture": handle.spec.architecture,
        "architecture_fingerprint": architecture_fingerprint(handle.model, handle.spec),
        "num_classes": len(PRIMARY_CLASSES),
        "parameter_count": handle.parameter_count,
        "initialization_policy": handle.spec.initialization,
        "effective_initialization": handle.effective_initialization,
        "weights_enum": handle.spec.weights_enum,
        "classifier_head_initialization": "random",
    }
