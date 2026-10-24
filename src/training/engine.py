from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.model_zoo import ModelHandle
from src.training.checkpoint import save_checkpoint


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "AdamW"
    seed: int = 42
    device: str = "auto"
    batch_size: int = 32

    def validate(self) -> None:
        if self.epochs < 1 or self.learning_rate <= 0 or self.weight_decay < 0 or self.batch_size < 1:
            raise ValueError("Invalid training configuration")
        if self.optimizer not in {"Adam", "AdamW"}:
            raise ValueError("optimizer must be Adam or AdamW")


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _epoch(model: nn.Module, loader: Iterable, criterion: nn.Module, device: torch.device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            if logits.ndim != 2 or logits.shape[1] != 27:
                raise RuntimeError(f"Expected [B,27] logits, got {tuple(logits.shape)}")
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * labels.shape[0]
        total_correct += int((logits.detach().argmax(1) == labels).sum())
        total += labels.shape[0]
    if not total:
        raise ValueError("Cannot run an epoch over an empty loader")
    return {"loss": total_loss / total, "accuracy": total_correct / total, "samples": total, "logits_shape": list(logits.shape)}


def train_epoch(model: nn.Module, loader: DataLoader, optimizer, device: torch.device | str) -> dict:
    return _epoch(model, loader, nn.CrossEntropyLoss(), torch.device(device), optimizer)


@torch.inference_mode()
def validate_epoch(model: nn.Module, loader: DataLoader, device: torch.device | str) -> dict:
    return _epoch(model, loader, nn.CrossEntropyLoss(), torch.device(device))


def fit(
    handle: ModelHandle,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    checkpoint_path: Path | str,
    class_mapping: dict,
    preprocessing: dict,
    provenance: dict,
) -> list[dict]:
    config.validate()
    random.seed(config.seed)
    np.random.seed(config.seed % (2**32))
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = select_device(config.device)
    model = handle.model.to(device)
    optimizer_type = torch.optim.Adam if config.optimizer == "Adam" else torch.optim.AdamW
    optimizer = optimizer_type(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history = []
    best_loss = float("inf")
    checkpoint_saved = False
    for epoch in range(config.epochs):
        dataset = getattr(train_loader, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        started = time.monotonic()
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        val_metrics = validate_epoch(model, val_loader, device)
        record = {"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics, "elapsed_seconds": time.monotonic() - started}
        history.append(record)
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            save_checkpoint(
                checkpoint_path, handle, model, asdict(config), class_mapping,
                preprocessing, provenance, epoch=epoch + 1, validation=val_metrics,
                overwrite=checkpoint_saved,
            )
            checkpoint_saved = True
    return history
