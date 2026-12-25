"""Choose one ensemble for both tasks on the validation data of the five folds."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, OUTPUTS
from recompute_results import MEMBERS, TASKS, cutoffs, read_folds, weighted

CANDIDATES = {"DB": "DB", **MEMBERS, "XR": "XR"}
PARTS = 5
REPEATS = 2


def scores(y, predicted):
    return np.array([weighted(y[:, c], predicted[:, c])[3] for c in TASKS.values()])


def classify(y, probs, systems, fit, rest):
    """Set weights and thresholds on the texts in fit, and classify the texts in rest."""
    weights = {name: scores(y[fit], p[fit] >= cutoffs(y[fit], p[fit])).mean() for name, p in probs.items()}
    predicted = []
    for names in systems:
        mixed = np.average([probs[n] for n in names], axis=0, weights=[weights[n] for n in names])
        predicted.append(mixed[rest] >= cutoffs(y[fit], mixed[fit]))
    return np.array(predicted)


def held_out(y, probs, systems, seed):
    """Classify every fifth of the validation texts with settings from the other four."""
    predicted = np.zeros((len(systems), *y.shape), bool)
    for part in np.array_split(np.random.default_rng(seed).permutation(len(y)), PARTS):
        fit = np.setdiff1d(np.arange(len(y)), part)
        predicted[:, part] = classify(y, probs, systems, fit, part)
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUTS / "tuned" / "cross_validation_seed42")
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tuned" / "tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    systems = [names for size in range(1, len(CANDIDATES) + 1) for names in combinations(CANDIDATES, size)]
    validation = [fold["val"] for fold in read_folds(args.data, args.root, CANDIDATES)]
    truth = np.concatenate([v["y"] for v in validation])

    everything = [np.arange(len(v["y"])) for v in validation]
    fitted = np.concatenate([classify(v["y"], v["probs"], systems, rows, rows)
                             for v, rows in zip(validation, everything)], axis=1)
    repeats = [np.concatenate([held_out(v["y"], v["probs"], systems, seed) for v in validation], axis=1)
               for seed in range(REPEATS)]

    table = pd.DataFrame({"models": ["+".join(names) for names in systems], "members": [len(n) for n in systems]})
    table[["CG", "FG"]] = [scores(truth, p) for p in fitted]
    table[["CG_held_out", "FG_held_out"]] = np.mean([[scores(truth, p) for p in r] for r in repeats], axis=0)
    single = table["members"] == 1
    for suffix in ("", "_held_out"):
        columns = ["CG" + suffix, "FG" + suffix]
        table["smaller_gain" + suffix] = (table[columns] - table.loc[single, columns].max()).min(axis=1)
    table = table.sort_values(["smaller_gain", "models"], ascending=[False, True])
    table.round(4).to_csv(args.out / "validation_selection.csv", index=False)
    print(table[table["members"] > 1].head(5).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
