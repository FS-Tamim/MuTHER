"""Evaluate MuTHER as one shared weighted ensemble for both tasks with five-fold cross-validation."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_ensembles import BOOTSTRAP_SAMPLES, COLUMNS, resampled_f1
from common import OUTPUTS, tune_thresholds, weighted_metrics

MODELS = ["DB", "MB", "BBV", "BB", "XR", "XRL", "BBL"]
MUTHER = ("BB", "XRL", "BBL")
METRICS = ["P", "R", "G", "F1", "Acc"]


def decide(y_val, probs, task):
    columns = COLUMNS[task]
    thresholds = 0.5 if task == "CG" else tune_thresholds(y_val[:, columns], probs["val"][:, columns])
    return {s: (p[:, columns] >= thresholds).astype(int) for s, p in probs.items()}


def load_fold(folder, seed=42):
    y = {s: np.load(folder / f"labels_{s}.npy").astype(int) for s in ("val", "test")}
    probs = {}
    for model in MODELS:
        probs[model] = {}
        for s in ("val", "test"):
            path, = folder.glob(f"MuTHER_{model}_lr*_seed{seed}_{s}.npy")
            probs[model][s] = np.load(path)
    return y, probs


def fold_predictions(y, probs):
    """Test predictions of every single model and every shared weighted ensemble."""
    weights = {}
    for model in MODELS:
        weights[model] = np.mean([
            weighted_metrics(y["val"][:, COLUMNS[t]], decide(y["val"], probs[model], t)["val"])[3]
            for t in COLUMNS])
    predictions = {}
    for size in range(1, len(MODELS) + 1):
        for members in itertools.combinations(MODELS, size):
            total = sum(weights[m] for m in members)
            mixed = {s: sum(weights[m] * probs[m][s] for m in members) / total
                     for s in ("val", "test")}
            for task in COLUMNS:
                predictions[members, task] = decide(y["val"], mixed, task)["test"]
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tuned" / "cross_validation_seed42")
    out = parser.parse_args().out
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    folds = [load_fold(f / "predictions") for f in sorted(out.glob("fold_*"))]
    truth = [y["test"] for y, _ in folds]
    predictions = [fold_predictions(y, probs) for y, probs in folds]
    y = np.concatenate(truth)
    pooled = {key: np.concatenate([p[key] for p in predictions]) for key in predictions[0]}

    rows = []
    for (members, task), labels in pooled.items():
        by_fold = [weighted_metrics(t[:, COLUMNS[task]], p[members, task])[3]
                   for t, p in zip(truth, predictions)]
        rows.append([task, "+".join(members), members == MUTHER,
                     *weighted_metrics(y[:, COLUMNS[task]], labels),
                     np.mean(by_fold), np.std(by_fold, ddof=1), *by_fold])
    columns = ["task", "models", "MuTHER"] + METRICS + ["F1_mean_folds", "F1_std_folds"]
    columns += [f"F1_fold{k}" for k in range(1, len(folds) + 1)]
    results = pd.DataFrame(rows, columns=columns).sort_values(["task", "F1"], ascending=[True, False])
    results.round(4).to_csv(tables / "shared_ensembles.csv", index=False)

    rng = np.random.default_rng(0)
    batches = [np.stack([np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
                         for _ in range(BOOTSTRAP_SAMPLES // 10)]).astype(np.uint8)
               for _ in range(10)]
    rows = []
    for task, model in itertools.product(COLUMNS, MODELS):
        t = y[:, COLUMNS[task]]
        ours, theirs = pooled[MUTHER, task], pooled[(model,), task]
        samples = np.concatenate([
            resampled_f1(t, ours, counts) - resampled_f1(t, theirs, counts)
            for counts in (batch.astype(np.float32) for batch in batches)])
        low, high = np.percentile(samples, [2.5, 97.5])
        rows.append([task, model, weighted_metrics(t, ours)[3] - weighted_metrics(t, theirs)[3],
                     low, high, (samples <= 0).mean()])
    comparison = pd.DataFrame(rows, columns=[
        "task", "compared_with", "F1_diff", "CI95_low", "CI95_high", "p_value_one_sided"])
    comparison.round(4).to_csv(tables / "significance.csv", index=False)
    print(len(y), "texts,", len(folds), "folds")
    print(results.groupby("task").head(6).round(4).to_string(index=False))
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
