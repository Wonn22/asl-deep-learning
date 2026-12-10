from __future__ import annotations

from collections import Counter

import numpy as np

from src.v3.common import CLASS_NAMES, NOTHING_ID


def summarize(probs: np.ndarray, truth: np.ndarray, restrict_ids: tuple[int, ...] | None = None) -> dict:
    """Metrics for one predictor on one condition; undetected hands count as the app's 'no hand' (= nothing)."""
    detected = ~np.isnan(probs[:, 0])
    pred = np.full(len(truth), NOTHING_ID)
    scores = probs[detected]
    if restrict_ids is not None:
        pred[detected] = np.asarray(restrict_ids)[scores[:, list(restrict_ids)].argmax(1)]
    else:
        pred[detected] = scores.argmax(1)
    hand_cls = truth != NOTHING_ID
    scored = detected & hand_cls
    stats = {
        "n": int(len(truth)),
        "detection_rate": float(detected.mean()),
        "detection_rate_hand_classes": float(detected[hand_cls].mean()) if hand_cls.any() else None,
        "false_detection_rate_nothing": float(detected[~hand_cls].mean()) if (~hand_cls).any() else None,
        "n_scored": int(scored.sum()),
        "acc_detected": float((pred[scored] == truth[scored]).mean()) if scored.any() else None,
        "acc_end_to_end": float((pred == truth).mean()),
    }
    per_class = {}
    for c in np.unique(truth):
        m = truth == c
        det = m & detected
        per_class[CLASS_NAMES[c]] = {
            "n": int(m.sum()), "detection_rate": float(detected[m].mean()),
            "acc_detected": float((pred[det] == c).mean()) if det.any() else None}
    confusions = Counter((CLASS_NAMES[t], CLASS_NAMES[p]) for t, p in zip(truth[scored], pred[scored]) if t != p)
    return {"stats": stats, "per_class": per_class, "confusions": confusions, "pred": pred}


def top_pairs(confusions: Counter, k: int = 10) -> list[list]:
    return [[f"{t}->{p}", c] for (t, p), c in confusions.most_common(k)]
