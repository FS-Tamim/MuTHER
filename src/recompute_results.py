"""Recompute the reported results from the dataset, the folds and the saved predictions."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, FINE_LABELS, OUTPUTS, THRESHOLD_GRID

MEMBERS = {"MB": "MB", "BBBase": "BBV", "BB": "BB", "BBL": "BBL", "XRL": "XRL"}
MUTHER = ("BB", "BBL", "XRL")
LABELS = ["H"] + FINE_LABELS
TASKS = {"CG": [0], "FG": [1, 2, 3, 4, 5]}


def counts(y, p):
    return np.array([(y & p).sum(0), (~y & p).sum(0), (y & ~p).sum(0)], float)


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def label_f1(y, p):
    tp, fp, fn = counts(y, p)
    return ratio(2 * tp, 2 * tp + fp + fn)


def weighted(y, p):
    """Support-weighted P, R, G and F1; a single column is scored on both of its classes."""
    if y.shape[1] == 1:
        y, p = np.hstack([y, ~y]), np.hstack([p, ~p])
    tp, fp, fn = counts(y, p)
    share = y.sum(0) / y.sum()
    precision, recall = share @ ratio(tp, tp + fp), share @ ratio(tp, tp + fn)
    return precision, recall, np.sqrt(precision * recall), share @ ratio(2 * tp, 2 * tp + fp + fn)


def cutoffs(y, probs):
    grid = np.array([label_f1(y, probs >= t) for t in THRESHOLD_GRID])
    return np.r_[0.5, THRESHOLD_GRID[grid[:, 1:].argmax(0)]]


def read_fold(folder, frame, split, members=MEMBERS, seed=42):
    """Labels come from the dataset, and are compared with those stored beside the predictions."""
    fold = {}
    for part in ("val", "test"):
        ids = pd.read_csv(folder / f"ids_{part}.csv")["id"]
        assert set(ids) == set(split.index[split == part])
        truth = frame.loc[ids, LABELS].to_numpy() == 1
        assert np.array_equal(truth, np.load(folder / f"labels_{part}.npy") == 1)
        probs = {}
        for name, key in members.items():
            path, = folder.glob(f"MuTHER_{key}_lr*_seed{seed}_{part}.npy")
            probs[name] = np.load(path).astype(float)
        fold[part] = {"ids": ids.to_numpy(), "y": truth, "probs": probs}
    val = fold["val"]
    fold["weights"] = {}
    for name, probs in val["probs"].items():
        predicted = probs >= cutoffs(val["y"], probs)
        fold["weights"][name] = np.mean([weighted(val["y"][:, c], predicted[:, c])[3] for c in TASKS.values()])
    return fold


def read_folds(data, root, members=MEMBERS, fold_seed=42, training_seed=42):
    frame = pd.read_csv(data).set_index("id")
    assignment = pd.read_csv(data.parent / f"HoTexD_folds_seed{fold_seed}.csv", index_col="id")
    return [read_fold(root / f"fold_{k}" / "predictions", frame, assignment[f"fold_{k}"], members, training_seed)
            for k in range(1, 6)]


def ensemble(folds, names, use_weights=True, tuned=True):
    predicted = []
    for fold in folds:
        w = [fold["weights"][n] if use_weights else 1 for n in names]
        val, test = (np.average([fold[s]["probs"][n] for n in names], axis=0, weights=w) for s in ("val", "test"))
        predicted.append(test >= (cutoffs(fold["val"]["y"], val) if tuned else 0.5))
    return np.concatenate(predicted)


def model_scores(folds, root, truth):
    rows = []
    for size in range(1, len(MEMBERS) + 1):
        for names in combinations(MEMBERS, size):
            kinds = {"Transformer": False} if size == 1 else {"W-ensemble": True, "A-ensemble": False}
            for family, use_weights in kinds.items():
                p = ensemble(folds, names, use_weights)
                rows += [(t, family, "+".join(names), *weighted(truth[:, c], p[:, c])) for t, c in TASKS.items()]
    for path in sorted((root / "fold_1" / "predictions" / "baselines").glob("*.npy")):
        parts = [np.load(root / f"fold_{k}" / "predictions" / "baselines" / path.name) for k in range(1, 6)]
        p = np.concatenate(parts) == 1
        task, features, model = path.stem.split("_", 2)
        family = "DL" if features in ("fasttext", "glove", "learned") else "ML"
        rows.append((task, family, f"{model} {features}",
                     *weighted(truth[:, TASKS[task]], p.reshape(len(truth), -1))))
    return pd.DataFrame(rows, columns=["task", "family", "model", "P", "R", "G", "F1"])


def by_cardinality(y, p):
    scores, outcomes = [], []
    size = y.sum(1)
    missing, extra, found = (y & ~p).sum(1), (~y & p).sum(1), (y & p).sum(1)
    kinds = {"Exact match": (missing == 0) & (extra == 0),
             "One label missing": (missing == 1) & (extra == 0) & (found > 0),
             "Two or more missing": (missing > 1) & (extra == 0) & (found > 0),
             "Extra label only": (missing == 0) & (extra > 0),
             "Missing and extra": (missing > 0) & (extra > 0) & (found > 0),
             "No correct label": found == 0}
    for k in range(1, size.max() + 1):
        rows = size == k
        precision, recall, _, f1 = weighted(y[rows], p[rows])
        scores.append((k, rows.sum(), *(100 * np.array([precision, recall, f1, kinds["Exact match"][rows].mean(),
                                                       (y[rows] != p[rows]).mean()]))))
        shares = [100 * kind[rows].mean() for kind in kinds.values()]
        assert abs(sum(shares) - 100) < 1e-9
        outcomes.append((k, rows.sum(), *shares))
    return (pd.DataFrame(scores, columns=["labels", "texts", "P", "R", "F1", "exact_match", "hamming_loss"]),
            pd.DataFrame(outcomes, columns=["labels", "texts", *kinds]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUTS / "tuned" / "cross_validation_seed42")
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tuned" / "tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.data).set_index("id")
    assignment = pd.read_csv(args.data.parent / "HoTexD_folds_seed42.csv", index_col="id")
    folds = read_folds(args.data, args.root)
    ids = np.concatenate([f["test"]["ids"] for f in folds])
    assert sorted(ids) == sorted(frame.index)
    truth = np.concatenate([f["test"]["y"] for f in folds])

    model_scores(folds, args.root, truth).round(4).to_csv(args.out / "all_model_scores.csv", index=False)

    predicted = ensemble(folds, MUTHER, True)
    tp, fp, fn = counts(truth, predicted).astype(int)
    pd.DataFrame({"label": LABELS, "true_negative": len(truth) - tp - fp - fn, "false_positive": fp,
                  "false_negative": fn, "true_positive": tp}).to_csv(args.out / "confusion_matrices.csv", index=False)

    y, p = truth[:, 1:], predicted[:, 1:]
    wrong = (y.T.astype(int) @ (p & ~y).astype(int))
    pd.DataFrame(wrong, index=FINE_LABELS, columns=FINE_LABELS).to_csv(args.out / "label_confusions.csv",
                                                                       index_label="true_label")
    scores, outcomes = by_cardinality(y, p)
    scores.round(2).to_csv(args.out / "scores_by_label_count.csv", index=False)
    outcomes.round(2).to_csv(args.out / "outcomes_by_label_count.csv", index=False)

    classes = pd.DataFrame({"H": frame["H"], "NH": 1 - frame["H"], **frame[FINE_LABELS], "all": 1})
    sizes = {part: sum(classes[assignment[f"fold_{k}"].reindex(classes.index) == part].sum()
                       for k in range(1, 6)) / 5 for part in ("train", "val", "test")}
    pd.DataFrame({"overall": classes.sum(), **sizes}).round(1).to_csv(args.out / "class_distribution.csv",
                                                                      index_label="class")

    hostile = frame[frame["H"] == 1]
    hostile[FINE_LABELS].sum(axis=1).value_counts().sort_index().rename_axis("labels").rename("texts").to_csv(
        args.out / "label_count_distribution.csv")

    words = frame["text"].str.split()
    rows = []
    for name, part in {"H": words[frame["H"] == 1], "NH": words[frame["H"] == 0],
                       **{x: words[frame[x] == 1] for x in FINE_LABELS}}.items():
        length = part.str.len()
        rows.append((name, len(part), length.sum(), part.explode().nunique(), length.max(), length.mean(),
                     frame.loc[part.index, "text"].str.len().mean()))
    pd.DataFrame(rows, columns=["class", "texts", "words", "unique_words", "longest", "mean_words",
                                "mean_characters"]).round(2).to_csv(args.out / "text_statistics.csv", index=False)


if __name__ == "__main__":
    main()
