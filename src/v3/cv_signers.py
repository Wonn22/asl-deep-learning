from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.v3.build_cache import load_cache
from src.v3.build_external_cache import external_cache_path
from src.v3.common import cache_path, v3_dir
from src.v3.train_mlp import build_parser, concat, evaluate, external_subset, hand_subset, train_variant

SIGNERS = [f"P{i}" for i in range(1, 11)]
FOLDS = [(SIGNERS[i], SIGNERS[i + 1], SIGNERS[(i + 2) % 10]) for i in range(0, 10, 2)]


def main() -> None:
    parser = build_parser()
    parser.add_argument("--rolls", type=float, nargs="+", default=[20.0, 45.0], help="roll_deg settings to compare")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    out_dir = v3_dir(data_root) / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_train, base_val = (hand_subset(load_cache(cache_path(data_root, s))) for s in ("train", "val"))
    ext = load_cache(external_cache_path(data_root))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for roll in args.rolls:
        args.roll_deg = roll
        folds = []
        for test_a, test_b, val_signer in FOLDS:
            held = {test_a, test_b}
            train_signers = set(SIGNERS) - held - {val_signer}
            train = concat(base_train, external_subset(ext, train_signers))
            val = concat(base_val, external_subset(ext, {val_signer}))
            model, history = train_variant(train, val, True, args, device)
            model = model.cpu()
            row = {"test": sorted(held), "val": val_signer,
                   "pooled": evaluate(model, external_subset(ext, held), True),
                   **{s: evaluate(model, external_subset(ext, {s}), True) for s in sorted(held)}}
            folds.append(row)
            print(f"roll {roll:g} test {sorted(held)}: " + " ".join(f"{s}={row[s]['acc']:.3f}" for s in sorted(held)), flush=True)
        per_signer = {s: f[s]["acc"] for f in folds for s in f["test"]}
        summary = {"roll_deg": roll, "mean_signer_acc": float(np.mean(list(per_signer.values()))),
                   "min_signer_acc": min(per_signer.values()), "per_signer": per_signer, "folds": folds}
        (out_dir / f"cv_roll{roll:g}.json").write_text(json.dumps(summary, indent=1))
        print(f"roll {roll:g}: mean over 10 signers {summary['mean_signer_acc']:.3f}, worst {summary['min_signer_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
