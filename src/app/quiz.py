"""Pure state and utility logic for the static ASL letter quiz."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import random

LETTERS = tuple("ABCDEFGHIKLMNOPQRSTUVWXY")
CONFUSION_GROUPS = (frozenset("MN"), frozenset("ASET"), frozenset("PQ"),
                    frozenset("UVR"), frozenset("GH"), frozenset("KV"))
HINTS = {
    "M": "M = jempol di bawah 3 jari", "N": "N = jempol di bawah 2 jari",
    "P": "P = seperti K, menunjuk ke bawah", "Q": "Q = seperti G, menunjuk ke bawah",
    "G": "G = telunjuk & jempol menyamping", "H": "H = telunjuk & tengah menyamping",
    "A": "A = kepalan, jempol di sisi telunjuk", "S": "S = kepalan, jempol melintang di depan",
    "E": "E = ujung jari menekuk ke telapak, jempol di depan",
    "T": "T = jempol menyelip di antara telunjuk dan tengah",
    "U": "U = telunjuk & tengah rapat dan tegak", "V": "V = telunjuk & tengah terbuka",
    "R": "R = telunjuk menyilang di depan tengah", "K": "K = telunjuk tegak, jempol di antara jari",
}
GENERIC_HINT = "Coba cocokkan posisi jari dengan bentuk huruf ASL."
MAX_DT = 0.25


def hint_for(letter):
    return HINTS.get(str(letter).upper(), GENERIC_HINT)


def validate_letters(letters, class_names):
    """Normalize a comma string or iterable and reject letters absent from model."""
    values = letters.split(",") if isinstance(letters, str) else list(letters)
    normalized = [str(value).strip().upper() for value in values if str(value).strip()]
    if not normalized:
        raise ValueError("quiz letters must not be empty")
    invalid = sorted(set(normalized) - set(class_names))
    if invalid:
        raise ValueError("letters not present in model classes: " + ", ".join(invalid))
    return normalized


def generate_questions(letters=LETTERS, count=10, seed=None):
    if count < 1:
        raise ValueError("count must be >= 1")
    letters = list(letters)
    if not letters:
        raise ValueError("letters must not be empty")
    rng = random.Random(seed)
    if count <= len(letters):
        return rng.sample(letters, count)
    result = []
    while len(result) < count:
        options = [letter for letter in letters if not result or letter != result[-1]]
        result.append(rng.choice(options or letters))
    return result


def _in_same_group(left, right):
    return any(left in group and right in group for group in CONFUSION_GROUPS)


@dataclass
class QuestionState:
    target: str
    threshold: float = 0.60
    hold_seconds: float = 0.8
    time_limit: float = 8.0
    difficulty: str = "normal"
    lenient_min: float = 0.30
    decay_factor: float = 2.0
    state: str = "WAITING_HAND"
    progress: float = 0.0
    elapsed: float = 0.0
    time_to_correct_s: float | None = None
    most_detected: str | None = None
    histogram: Counter = field(default_factory=Counter)

    def __post_init__(self):
        if self.hold_seconds <= 0 or self.time_limit <= 0 or self.decay_factor <= 0:
            raise ValueError("hold, time limit, and decay factor must be positive")
        if self.difficulty not in ("normal", "lenient"):
            raise ValueError("difficulty must be normal or lenient")

    def criterion_met(self, probabilities, class_names):
        values = list(map(float, probabilities))
        if len(values) != len(class_names):
            raise ValueError("probabilities and class_names must have equal length")
        target_index = class_names.index(self.target)
        order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        target_p = values[target_index]
        if order[0] == target_index and target_p >= self.threshold:
            return True
        return (self.difficulty == "lenient" and len(order) > 1 and
                target_index in order[:2] and _in_same_group(self.target, class_names[order[0]]) and
                target_p >= self.lenient_min)

    def update(self, dt, has_hand, probabilities=None, class_names=()):
        """Advance by real seconds; return current state. Correct/result states lock."""
        dt = min(MAX_DT, max(0.0, float(dt)))
        if self.state in ("CORRECT", "WRONG", "SKIPPED"):
            return self.state
        if self.state == "WAITING_HAND":
            if not has_hand:
                return self.state
            self.state = "ASSESSING"
        self.elapsed += dt
        met = False
        if has_hand and probabilities is not None:
            index = max(range(len(probabilities)), key=lambda i: probabilities[i])
            detected = class_names[index]
            self.histogram[detected] += 1
            met = self.criterion_met(probabilities, class_names)
        if met:
            self.progress = min(1.0, self.progress + dt / self.hold_seconds)
        else:
            self.progress = max(0.0, self.progress - dt / (self.hold_seconds * self.decay_factor))
        if self.progress >= 1.0:
            self.state = "CORRECT"
            self.time_to_correct_s = self.elapsed
        elif self.elapsed >= self.time_limit:
            self.state = "WRONG"
            self.most_detected = self._most_detected()
        return self.state

    def _most_detected(self):
        candidates = [(label, count) for label, count in self.histogram.items() if label != self.target]
        return max(candidates, key=lambda item: (item[1], item[0]))[0] if candidates else None

    def skip(self):
        if self.state not in ("CORRECT", "WRONG", "SKIPPED"):
            self.state = "SKIPPED"
            self.most_detected = self._most_detected()
        return self.state


class QuizSession:
    """Pure bookkeeping for one or more rounds of quiz questions."""

    def __init__(self, letters, count, seed=None, *, threshold=0.60, hold_seconds=0.8,
                 time_limit=8.0, difficulty="normal", lenient_min=0.30):
        self.letters = list(letters)
        self.count = int(count)
        self.seed = seed
        self.threshold = threshold
        self.hold_seconds = hold_seconds
        self.time_limit = time_limit
        self.difficulty = difficulty
        self.lenient_min = lenient_min
        self.round = 1
        self.questions = generate_questions(self.letters, self.count, seed)
        self.index = 0
        self.score = 0
        self.results = []
        self.question = self._new_question()

    def _new_question(self):
        return QuestionState(self.questions[self.index], self.threshold, self.hold_seconds,
                             self.time_limit, self.difficulty, self.lenient_min)

    def record(self, result=None):
        """Record the current question once; return its row, or None if already recorded."""
        if any(row["question_index"] == self.index + 1 and row["round"] == self.round
               for row in self.results):
            return None
        result = result or self.question.state.lower()
        row = {"round": self.round, "question_index": self.index + 1,
               "target": self.question.target, "result": result,
               "time_to_correct_s": self.question.time_to_correct_s,
               "most_detected": self.question.most_detected}
        self.results.append(row)
        if result == "correct":
            self.score += 1
        return row

    def advance(self):
        if self.index + 1 >= len(self.questions):
            return False
        self.index += 1
        self.question = self._new_question()
        return True

    def restart(self):
        self.round += 1
        self.questions = generate_questions(self.letters, self.count,
                                            None if self.seed is None else self.seed + self.round - 1)
        self.index = 0
        self.score = 0
        self.results = []
        self.question = self._new_question()
