from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.training.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
MODEL_IDS = ("custom_cnn", "resnet18", "mobilenet_v3_small")


@dataclass
class Prediction:
    probabilities: torch.Tensor
    label: str
    confidence: float
    latency_ms: float


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but this PyTorch runtime has no available CUDA device")
    return torch.device(requested)


def make_preprocessor(config_path: Path | str | None = None):
    path = Path(config_path) if config_path else ROOT / "models" / "preprocessing.json"
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    resize = config["resize"]
    norm = config["normalization"]
    if config["color_mode"] != "RGB" or norm["scale"] != "0..1":
        raise ValueError("Unsupported frozen preprocessing configuration")
    if resize["interpolation"] != "bilinear" or not resize["antialias"]:
        raise ValueError("Expected frozen bilinear antialiased preprocessing")
    return transforms.Compose([
        transforms.Resize((resize["height"], resize["width"]), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm["mean"], std=norm["std"]),
    ])


class FrozenClassifier:
    def __init__(self, model_id: str, device: str = "auto"):
        if model_id not in MODEL_IDS:
            raise ValueError(f"Unknown model id: {model_id}")
        self.model_id = model_id
        self.device = select_device(device)
        manifest = json.loads((ROOT / "models" / "MANIFEST.json").read_text(encoding="utf-8-sig"))
        entry = manifest["models"][model_id]
        self.path = ROOT / entry["file"]
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"Frozen checkpoint SHA-256 mismatch for {self.path.name}: expected {entry['sha256']}, got {digest}")
        self.sha256 = digest
        self.handle, self.metadata = load_checkpoint(self.path, map_location=self.device)
        self.model = self.handle.model.to(self.device).eval()
        mapping = json.loads((ROOT / "models" / "class_mapping.json").read_text(encoding="utf-8-sig"))
        self.class_names = [row["display_name"] for row in sorted(mapping["classes"], key=lambda row: row["class_id"])]
        self.preprocess = make_preprocessor()
        warmup = torch.zeros((1, 3, 224, 224), device=self.device)
        with torch.inference_mode():
            self.model(warmup)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def preprocess_rgb(self, image: np.ndarray) -> torch.Tensor:
        """Convert an HxWx3 RGB uint8 image to a normalized 1x3x224x224 tensor."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an HxWx3 RGB image")
        pil_image = Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8), mode="RGB")
        return self.preprocess(pil_image).unsqueeze(0)

    def predict(self, rgb_image: np.ndarray) -> Prediction:
        tensor = self.preprocess_rgb(rgb_image).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        index = int(probabilities.argmax().item())
        return Prediction(probabilities.detach().cpu(), self.class_names[index], float(probabilities[index].item()), latency_ms)
