"""Export the landmark MLP and reference letter photos for the browser app in web/.

Writes web/model/landmark_mlp.json (BatchNorm folded into the linear layers),
web/model/parity.json (Python reference outputs the JS code is tested against) and
web/assets/letters/<L>.jpg (one ASL-HG photo per static letter).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.v3.common import CLASS_NAMES
from src.v3.external_data import list_asl_hg, locate_asl_hg, signer_of
from src.v3.landmarks import landmark_features, load_mlp

ROOT = Path(__file__).resolve().parents[2]
LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"
PARITY_ASPECT = 16 / 9
PARITY_SAMPLES = 12


def fold_layers(state: dict[str, torch.Tensor], hidden_count: int) -> list[dict]:
    """Turn [Linear, BatchNorm]*n + Linear into plain affine layers (ReLU between all but the last)."""
    layers = []
    for i in range(hidden_count):
        lin, bn = 4 * i, 4 * i + 1
        weight, bias = state[f"net.{lin}.weight"].double(), state[f"net.{lin}.bias"].double()
        scale = state[f"net.{bn}.weight"].double() / torch.sqrt(state[f"net.{bn}.running_var"].double() + 1e-5)
        shift = state[f"net.{bn}.bias"].double() - state[f"net.{bn}.running_mean"].double() * scale
        layers.append({"w": weight * scale[:, None], "b": bias * scale + shift})
    last = 4 * hidden_count
    layers.append({"w": state[f"net.{last}.weight"].double(), "b": state[f"net.{last}.bias"].double()})
    return layers


def rounded(tensor: torch.Tensor) -> list:
    return json.loads(json.dumps(np.round(tensor.numpy(), 7).tolist()))


def export_model(checkpoint: Path, cache: Path, out_dir: Path) -> None:
    model, payload = load_mlp(checkpoint)
    cfg = payload["config"]
    layers = fold_layers(payload["state_dict"], len(cfg["hidden"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    document = {"schema": "landmark_mlp_web_v1", "class_names": payload["class_names"],
                "with_distances": bool(cfg["with_distances"]),
                "layers": [{"w": rounded(layer["w"]), "b": rounded(layer["b"])} for layer in layers]}
    (out_dir / "landmark_mlp.json").write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")

    data = np.load(cache)
    usable = np.flatnonzero(data["detected"])
    rng = np.random.default_rng(0)
    picks = rng.choice(usable, PARITY_SAMPLES, replace=False)
    cases = []
    for n, index in enumerate(picks):
        landmarks, hand = data["landmarks"][index], n % 2
        features = landmark_features(landmarks, hand, PARITY_ASPECT, cfg["with_distances"])
        with torch.inference_mode():
            probabilities = torch.softmax(model(torch.from_numpy(features)[None]), dim=1)[0]
        cases.append({"landmarks": np.round(landmarks, 6).tolist(), "left": hand == 1, "aspect": PARITY_ASPECT,
                      "features": np.round(features, 6).tolist(),
                      "probabilities": np.round(probabilities.numpy(), 6).tolist()})
    (out_dir / "parity.json").write_text(json.dumps({"class_names": payload["class_names"], "cases": cases},
                                                    separators=(",", ":")), encoding="utf-8")
    print(f"model + {len(cases)} parity cases -> {out_dir}")


def export_letters(data_root: Path, signer: str, out_dir: Path, size: int) -> None:
    from PIL import Image
    root = locate_asl_hg(data_root, data_root / "results" / "v3" / "external")
    if root is None:
        raise SystemExit("ASL-HG not found under archive/external/asl_hg")
    items, _ = list_asl_hg(root)
    chosen: dict[str, str] = {}
    for path, class_id in items:
        letter = CLASS_NAMES[class_id]
        if signer_of(path) == signer and letter in LETTERS and letter not in chosen:
            chosen[letter] = path
    missing = sorted(set(LETTERS) - set(chosen))
    if missing:
        raise SystemExit(f"signer {signer} has no photo for: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for letter, path in chosen.items():
        image = Image.open(path).convert("RGB")
        image.thumbnail((size, size))
        image.save(out_dir / f"{letter}.jpg", quality=85, optimize=True)
    print(f"{len(chosen)} letter photos ({signer}) -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "landmark_mlp.pt")
    parser.add_argument("--cache", type=Path, default=ROOT / "results" / "v3" / "cache" / "asl_hg.npz")
    parser.add_argument("--web", type=Path, default=ROOT / "web")
    parser.add_argument("--signer", default="P9")
    parser.add_argument("--size", type=int, default=420)
    parser.add_argument("--skip-letters", action="store_true")
    args = parser.parse_args()
    export_model(args.checkpoint, args.cache, args.web / "model")
    if not args.skip_letters:
        export_letters(ROOT, args.signer, args.web / "assets" / "letters", args.size)


if __name__ == "__main__":
    main()
