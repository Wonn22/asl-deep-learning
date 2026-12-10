from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.v3.build_cache import load_cache
from src.v3.build_external_cache import external_cache_path
from src.v3.common import CLASS_NAMES, DEFAULT_DATA_ROOT, NOTHING_ID, cache_path, v3_dir
from src.v3.external_data import signer_of
from src.v3.landmarks import LandmarkMLP, augment_landmarks, feature_dim, landmark_features, load_mlp, save_mlp

MLP_CLASSES = [c for i, c in enumerate(CLASS_NAMES) if i != NOTHING_ID]
_TO_MLP = {CLASS_NAMES.index(c): i for i, c in enumerate(MLP_CLASSES)}


def hand_subset(cache: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = cache["detected"] & (cache["label"] != NOTHING_ID)
    labels = np.array([_TO_MLP[int(c)] for c in cache["label"][keep]], np.int64)
    return cache["landmarks"][keep], cache["handedness"][keep], labels


def external_subset(cache: dict, signers: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mine = np.array([signer_of(p) in signers for p in cache["relative_path"]])
    keep = cache["detected"] & mine
    labels = np.array([_TO_MLP[int(c)] for c in cache["label"][keep]], np.int64)
    return cache["landmarks"][keep], cache["handedness"][keep], labels


def concat(*parts):
    return tuple(np.concatenate(cols) for cols in zip(*parts))


def evaluate(model: LandmarkMLP, part, with_distances: bool) -> dict:
    lm, hand, y = part
    with torch.inference_mode():
        pred = model(torch.from_numpy(landmark_features(lm, hand, with_distances=with_distances))).argmax(1).numpy()
    per_class = {c: float((pred[y == i] == i).mean()) for i, c in enumerate(MLP_CLASSES) if (y == i).any()}
    return {"n": int(len(y)), "acc": float((pred == y).mean()), "per_class": per_class}


def train_variant(train, val, with_distances: bool, args, device) -> tuple[LandmarkMLP, list[dict]]:
    (tr_lm, tr_hand, tr_y), (va_lm, va_hand, va_y) = train, val
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = LandmarkMLP(feature_dim(with_distances), len(MLP_CLASSES), tuple(args.hidden), args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    crit = nn.CrossEntropyLoss()
    va_x = torch.from_numpy(landmark_features(va_lm, va_hand, with_distances=with_distances)).to(device)
    va_t = torch.from_numpy(va_y).to(device)
    tr_t = torch.from_numpy(tr_y).to(device)
    history, best, best_state, bad = [], float("inf"), None, 0
    for epoch in range(args.epochs):
        tr_x = torch.from_numpy(landmark_features(augment_landmarks(tr_lm, rng, roll_deg=args.roll_deg), tr_hand, with_distances=with_distances)).to(device)
        model.train()
        perm = torch.randperm(len(tr_t), device=device)
        total = 0.0
        for start in range(0, len(perm) - args.batch_size + 1, args.batch_size):
            b = perm[start:start + args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(tr_x[b]), tr_t[b])
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        model.eval()
        with torch.inference_mode():
            logits = model(va_x)
            va_loss = float(crit(logits, va_t))
            va_acc = float((logits.argmax(1) == va_t).float().mean())
        sched.step(va_loss)
        history.append({"epoch": epoch + 1, "train_loss": total / len(perm), "val_loss": va_loss, "val_acc": va_acc})
        if va_loss < best:
            best, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), history


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the landmark MLP; picks plain vs distance features by validation loss.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--external-train", nargs="*", default=[], help="ASL-HG signers added to training, e.g. P1 P2")
    parser.add_argument("--external-val", nargs="*", default=[], help="ASL-HG signers added to validation")
    parser.add_argument("--external-test", nargs="*", default=[], help="ASL-HG signers held out and reported per signer")
    parser.add_argument("--roll-deg", type=float, default=20.0, help="Max random in-plane rotation of the hand during training")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    overlap = set(args.external_train) & set(args.external_val) | set(args.external_test) & (
        set(args.external_train) | set(args.external_val))
    if overlap:
        parser.error(f"signer in more than one role: {sorted(overlap)}")

    data_root = args.data_root.resolve()
    out_dir = args.out_dir or v3_dir(data_root) / "landmark_mlp"
    train, val = (hand_subset(load_cache(cache_path(data_root, s))) for s in ("train", "val"))
    ext = load_cache(external_cache_path(data_root)) if (args.external_train or args.external_val or args.external_test) else None
    if args.external_train:
        train = concat(train, external_subset(ext, set(args.external_train)))
    if args.external_val:
        val = concat(val, external_subset(ext, set(args.external_val)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"train {len(train[2])} val {len(val[2])} classes {len(MLP_CLASSES)} device {device}")

    results = {}
    for with_distances in (False, True):
        started = time.time()
        model, history = train_variant(train, val, with_distances, args, device)
        best = min(history, key=lambda r: r["val_loss"])
        results[with_distances] = (model, history, best)
        print(f"with_distances={with_distances}: {len(history)} epochs, best epoch {best['epoch']} "
              f"val_loss {best['val_loss']:.4f} val_acc {best['val_acc']:.4f} ({time.time() - started:.0f}s)")

    winner = min(results, key=lambda k: results[k][2]["val_loss"])
    config = {"external_train": args.external_train, "external_val": args.external_val,
              "external_test": args.external_test, "with_distances": winner, "hidden": list(args.hidden), "dropout": args.dropout, "lr": args.lr,
              "weight_decay": args.weight_decay, "batch_size": args.batch_size, "seed": args.seed,
              "augmentation": {"roll_deg": args.roll_deg, "tilt_deg": 10, "scale": 0.10, "jitter_of_palm": 0.01},
              "selection": "validation loss only"}
    model, history, best = results[winner]
    save_mlp(out_dir / "landmark_mlp.pt", model.cpu(), MLP_CLASSES, config, best)
    (out_dir / "history.json").write_text(json.dumps({str(k): v[1] for k, v in results.items()}, indent=1))
    print(f"selected with_distances={winner}; saved {out_dir / 'landmark_mlp.pt'}")
    if args.external_test:
        report_heldout(model, ext, args.external_test, winner, out_dir, v3_dir(data_root) / "landmark_mlp" / "landmark_mlp.pt")


def report_heldout(model, ext, signers: list[str], with_distances: bool, out_dir: Path, baseline_path: Path) -> None:
    """Accuracy on signers never used for training or model selection, next to the Kaggle-only MLP when present."""
    models = {"new": (model, with_distances)}
    if baseline_path.exists() and baseline_path.resolve() != (out_dir / "landmark_mlp.pt").resolve():
        old, payload = load_mlp(baseline_path)
        models["kaggle_only"] = (old, payload["config"]["with_distances"])
    report = {}
    for name, (net, dist) in models.items():
        report[name] = {"all": evaluate(net, external_subset(ext, set(signers)), dist),
                        **{s: evaluate(net, external_subset(ext, {s}), dist) for s in signers}}
        print(f"held-out {signers} [{name}]: " + " ".join(f"{k}={v['acc']:.3f}(n={v['n']})" for k, v in report[name].items()))
    (out_dir / "heldout.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
