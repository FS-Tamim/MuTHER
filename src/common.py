from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "HoTexD_split.csv"
OUTPUTS = ROOT / "outputs"
FINE_LABELS = ["O", "HS", "T", "D", "S"]
THRESHOLD_GRID = np.linspace(0.1, 0.9, 17)


def weighted_metrics(y_true, y_pred):
    """Weighted precision, recall, their geometric mean and F1, plus accuracy."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    return [p, r, np.sqrt(p * r), f1, accuracy_score(y_true, y_pred)]


def tune_thresholds(y_true, probs):
    """Threshold with the best F1 for each label."""
    scores = [[f1_score(y, p >= t, zero_division=0) for t in THRESHOLD_GRID]
              for y, p in zip(y_true.T, probs.T)]
    return THRESHOLD_GRID[np.argmax(scores, axis=1)]
