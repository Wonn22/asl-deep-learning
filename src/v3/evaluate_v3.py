from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.v3.build_cache import load_cache
from src.v3.common import CLASS_NAMES, DEFAULT_DATA_ROOT, LETTER_IDS, cache_path, read_split, v3_dir
from src.v3.detect_pool import detect_many
from src.v3.metrics import summarize, top_pairs
from src.v3.external_data import list_asl_hg, locate_asl_hg, signer_of
from src.v3.hand_detect import HandResult
from src.v3.perturb import STRESS_NAMES

STAT_FIELDS = ("n", "n_scored", "detection_rate", "detection_rate_hand_classes", "false_detection_rate_nothing",
               "acc_detected", "acc_end_to_end")


class Report:
    def __init__(self):
        self.metrics, self.per_class, self.confusions = [], [], defaultdict(Counter)
        self.json: dict = {}

    def add(self, stage: str, condition: str, name: str, result: dict) -> None:
        self.metrics.append({"stage": stage, "condition": condition, "predictor": name, **result["stats"]})
        for cls, row in result["per_class"].items():
            self.per_class.append({"stage": stage, "condition": condition, "predictor": name, "class": cls, **row})
        self.confusions[(stage, name)].update(result["confusions"])
        self.json.setdefault(stage, {}).setdefault(condition, {})[name] = {
            **result["stats"], "top_confusions": top_pairs(result["confusions"])}

    def write(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _csv(out_dir / "metrics.csv", self.metrics, ["stage", "condition", "predictor", *STAT_FIELDS])
        _csv(out_dir / "per_class.csv", self.per_class,
             ["stage", "condition", "predictor", "class", "n", "detection_rate", "acc_detected"])
        pairs = [{"stage": s, "predictor": p, "pair": f"{t}->{q}", "count": c}
                 for (s, p), counter in self.confusions.items() for (t, q), c in counter.most_common(15)]
        _csv(out_dir / "top_confusions.csv", pairs, ["stage", "predictor", "pair", "count"])
        self.json["top_confusions_aggregated"] = {
            f"{s}/{p}": top_pairs(c, 15) for (s, p), c in self.confusions.items()}
        (out_dir / "eval_summary.json").write_text(json.dumps(self.json, indent=1))


def _csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def holdout(report, args, crop, lm, device, data_root, out_dir):
    from src.v3.eval_core import run_predictors
    cache = load_cache(cache_path(data_root, "test"))
    if args.limit:
        cache = {k: v[::max(1, len(v) // args.limit)] for k, v in cache.items()}
    hands = [HandResult(cache["landmarks"][i], int(cache["handedness"][i]), tuple(int(v) for v in cache["bbox"][i]))
             if cache["detected"][i] else None for i in range(len(cache["label"]))]
    tasks = [(str(data_root / "archive" / p), "clean") for p in cache["relative_path"]]
    probs = run_predictors(crop, lm, tasks, hands, device, args.loader_workers)
    for name, p in probs.items():
        report.add("holdout", "clean", name, summarize(p, cache["label"].astype(int)))


def stress_sample(data_root: Path, per_class: int) -> list[dict]:
    by_cls = defaultdict(list)
    for row in read_split(data_root, "test"):
        by_cls[row["effective_label"]].append(row)
    rng = np.random.default_rng(0)
    sample = []
    for label, items in sorted(by_cls.items()):
        sample += [items[i] for i in rng.choice(len(items), size=min(per_class, len(items)), replace=False)]
    return sample


def stress(report, args, crop, lm, device, data_root, out_dir):
    from src.v3.eval_core import run_predictors
    sample = stress_sample(data_root, args.per_class)
    truth = np.array([CLASS_NAMES.index(r["effective_label"]) for r in sample])
    paths = [str(data_root / "archive" / r["relative_path"]) for r in sample]
    model_path = data_root / "models" / "mediapipe" / "hand_landmarker.task"
    for perturb in STRESS_NAMES:
        tasks = [(p, perturb) for p in paths]
        hands = detect_many(tasks, model_path, args.workers)
        for name, p in run_predictors(crop, lm, tasks, hands, device, args.loader_workers).items():
            report.add("stress", perturb, name, summarize(p, truth))
        print(f"stress {perturb} done", flush=True)


def external(report, args, crop, lm, device, data_root, out_dir):
    from src.v3.eval_core import run_predictors
    root = locate_asl_hg(data_root, v3_dir(data_root) / "external")
    if root is None:
        print("ASL-HG not found under archive/external/asl_hg; skipping stage (c). Rerun with --stages external once present.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    items, unmatched = list_asl_hg(root)
    print(f"ASL-HG: {len(items)} images matched to the 24 shared letters; unmatched top-level entries: {dict(unmatched.most_common(12))}")
    if not items:
        print("No labels could be inferred from the folder layout; stage (c) skipped. Adjust src/v3/external_data.py:_letter_for.")
        return
    truth = np.array([c for _, c in items])
    tasks = [(p, "limit_side") for p, _ in items]
    hands = detect_many(tasks, data_root / "models" / "mediapipe" / "hand_landmarker.task", args.workers)
    signers = np.array([signer_of(p) for p, _ in items])
    per_signer = []
    for name, p in run_predictors(crop, lm, tasks, hands, device, args.loader_workers).items():
        report.add("asl_hg", "letters24", name, summarize(p, truth, restrict_ids=LETTER_IDS))
        for signer in sorted(set(signers), key=lambda s: (len(s), s)):
            m = signers == signer
            st = summarize(p[m], truth[m], restrict_ids=LETTER_IDS)["stats"]
            per_signer.append({"predictor": name, "signer": signer, **{k: st[k] for k in ("n", "detection_rate", "acc_detected", "acc_end_to_end")}})
    _csv(out_dir / "asl_hg_per_signer.csv", per_signer, ["predictor", "signer", "n", "detection_rate", "acc_detected", "acc_end_to_end"])
    report.json["asl_hg_per_signer"] = per_signer


def captures(report, args, crop, lm, device, data_root, out_dir):
    from src.v3.eval_core import run_predictors
    frames = sorted((data_root / "captures").glob("*/frame.jpg"))
    if not frames:
        print("No captures found; skipping stage (d).")
        return
    tasks = [(str(f), "clean") for f in frames]
    hands = detect_many(tasks, data_root / "models" / "mediapipe" / "hand_landmarker.task", args.workers)
    probs = run_predictors(crop, lm, tasks, hands, device, args.loader_workers)
    names = list(probs)
    rows = []
    for i, frame in enumerate(frames):
        info = json.loads((frame.parent / "info.json").read_text(encoding="utf-8-sig"))
        row = {"capture": frame.parent.name, "detected": hands[i] is not None,
               "handedness": "" if hands[i] is None else {0: "Right", 1: "Left"}.get(hands[i].handedness, "?"),
               "app_logged": f"{info['model_id']}:{info['top3_raw'][0]['class_name']}@pad{info['pad']}" if info.get("top3_raw") else ""}
        for n in names:
            p = probs[n][i]
            row[n] = "" if np.isnan(p[0]) else f"{CLASS_NAMES[int(p.argmax())]} ({p.max():.2f})"
        rows.append(row)
    _csv(out_dir / "captures.csv", rows, ["capture", "detected", "handedness", "app_logged", *names])
    det = [i for i in range(len(frames)) if hands[i] is not None]
    top = {n: [int(probs[n][i].argmax()) for i in det] for n in names}
    agree = {f"{a} vs {b}": float(np.mean(np.array(top[a]) == np.array(top[b]))) if det else None for a, b in combinations(names, 2)}
    summary = {"frames": len(frames), "detected": len(det),
               "all_predictors_agree": float(np.mean([len({top[n][k] for n in names}) == 1 for k in range(len(det))])) if det else None,
               "pairwise_agreement": agree}
    report.json["captures"] = summary
    print(json.dumps({k: v for k, v in summary.items() if k != "pairwise_agreement"}))


def print_tables(report: Report) -> None:
    for stage in ("holdout", "stress", "asl_hg"):
        rows = [m for m in report.metrics if m["stage"] == stage]
        if not rows:
            continue
        print(f"\n== {stage}: acc_detected / end-to-end / detection rate ==")
        for cond in dict.fromkeys(r["condition"] for r in rows):
            for r in (r for r in rows if r["condition"] == cond):
                acc = "n/a" if r["acc_detected"] is None else f"{r['acc_detected']:.3f}"
                print(f"{cond:12s} {r['predictor']:22s} acc_det {acc}  e2e {r['acc_end_to_end']:.3f}  det {r['detection_rate']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare frozen v2 models with the v3 models under the live crop pipeline.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--stages", nargs="+", default=["holdout", "stress", "external", "captures"],
                        choices=["holdout", "stress", "external", "captures"])
    parser.add_argument("--workers", type=int, default=10, help="Detection pool size (light processes)")
    parser.add_argument("--loader-workers", type=int, default=6, help="Crop DataLoader workers (each imports torch)")
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Debug only: subsample the holdout stage to ~N images")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_dir = args.out_dir or v3_dir(data_root) / "eval"
    if len(args.stages) < 4:
        out_dir = out_dir / "_".join(args.stages)
    import torch
    from src.v3.predictors import build_predictors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop, lm = build_predictors(data_root, device, v3_dir(data_root))
    print("predictors:", [p.name for p in [*crop, *lm]])
    report = Report()
    stages = {"holdout": holdout, "stress": stress, "external": external}
    for stage in args.stages:
        if stage == "captures":
            out_dir.mkdir(parents=True, exist_ok=True)
            captures(report, args, crop, lm, device, data_root, out_dir)
        else:
            stages[stage](report, args, crop, lm, device, data_root, out_dir)
    report.write(out_dir)
    print_tables(report)
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
