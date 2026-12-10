from __future__ import annotations
from collections import deque
import numpy as np


class ProbabilitySmoother:
    def __init__(self, window: int = 5, threshold: float = 0.60):
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.window = window
        self.threshold = threshold
        self._values = deque(maxlen=window)

    def reset(self):
        self._values.clear()

    def update(self, probabilities):
        value = np.asarray(probabilities, dtype=np.float64)
        if value.ndim != 1 or value.size == 0 or not np.isfinite(value).all():
            raise ValueError("probabilities must be a finite, non-empty vector")
        self._values.append(value.copy())
        average = np.mean(np.stack(self._values), axis=0)
        index = int(np.argmax(average))
        confidence = float(average[index])
        return {"probabilities": average, "index": index, "confidence": confidence,
                "status": "Hand detected" if confidence >= self.threshold else "Uncertain",
                "label_visible": confidence >= self.threshold}
