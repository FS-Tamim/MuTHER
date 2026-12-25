"""Compare MuTHER with single models, other ensembles, its own variants and a second set of folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_ensembles import BOOTSTRAP_SAMPLES, COLUMNS, resampled_f1
from common import DATA, OUTPUTS, weighted_metrics
from recompute_results import MEMBERS, MUTHER, ensemble, read_folds

BATCHES = 10
REPEATED_SEEDS = (43, 44)


def add_repeated_model(folds, repeats, name):
    for fold, repeat in zip(folds, repeats):
        fold["weights"][name] = repeat["weights"]["BB"]
        for part in ("val", "test"):
            fold[part]["probs"][name] = repeat[part]["probs"]["BB"]


def compare(folds, systems):
    """Pooled scores, the spread over folds, and MuTHER minus the system with a paired bootstrap interval."""
    truth = np.concatenate([fold["test"]["y"] for fold in folds]).astype(int)
    ends = np.cumsum([len(fold["test"]["y"]) for fold in folds])[:-1]
    predicted = {name: ensemble(folds, *settings).astype(int) for name, settings in systems.items()}
    gains = {(name, task): [] for name in systems for task in COLUMNS}
    rng = np.random.default_rng(0)
    for _ in range(BATCHES):
        draws = np.stack([np.bincount(rng.integers(0, len(truth), len(truth)), minlength=len(truth))
                          for _ in range(BOOTSTRAP_SAMPLES // BATCHES)]).astype(np.float32)
        for task, c in COLUMNS.items():
            f1 = {name: resampled_f1(truth[:, c], p[:, c], draws) for name, p in predicted.items()}
            for name in systems:
                gains[name, task].append(f1["MuTHER"] - f1[name])
    rows = []
    for name, p in predicted.items():
        for task, c in COLUMNS.items():
            result = weighted_metrics(truth[:, c], p[:, c])
            by_fold = [weighted_metrics(y, q)[3]
                       for y, q in zip(np.split(truth[:, c], ends), np.split(p[:, c], ends))]
            comparison = [np.nan] * 4
            if name != "MuTHER":
                gain = np.concatenate(gains[name, task])
                ours = weighted_metrics(truth[:, c], predicted["MuTHER"][:, c])[3]
                comparison = [ours - result[3], *np.percentile(gain, [2.5, 97.5]), (gain <= 0).mean()]
            rows.append([name, task, *result, np.mean(by_fold), np.std(by_fold, ddof=1), *comparison])
    return pd.DataFrame(rows, columns=["system", "task", "P", "R", "G", "F1", "Acc", "F1_mean_folds", "F1_std_folds",
                                       "difference", "CI95_low", "CI95_high", "p_one_sided"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tuned")
    args = parser.parse_args()

    root = args.out / "cross_validation_seed42"
    folds = read_folds(args.data, root, {**MEMBERS, "DB": "DB", "XR": "XR"})
    for seed in REPEATED_SEEDS:
        add_repeated_model(folds, read_folds(args.data, root, {"BB": "BB"}, training_seed=seed), f"BB seed {seed}")
    systems = {"MuTHER": (MUTHER,), **{name: ((name,),) for name in MEMBERS},
               "BB with three training seeds": (("BB", "BB seed 43", "BB seed 44"),),
               "MB+DB+BB+XR": (("MB", "DB", "BB", "XR"),),
               "MuTHER without weighting": (MUTHER, False),
               "MuTHER without threshold tuning": (MUTHER, True, False),
               **{f"MuTHER without {name}": (tuple(m for m in MUTHER if m != name),) for name in MUTHER},
               "all five models": (tuple(MEMBERS),)}
    first = compare(folds, systems)
    first.round(4).to_csv(args.out / "tables" / "comparisons.csv", index=False)

    members = {name: name for name in MUTHER}
    folds = read_folds(args.data, args.out / "cross_validation_seed43", members, 43, 43)
    second = compare(folds, {"MuTHER": (MUTHER,), **{name: ((name,),) for name in MUTHER}})
    second.round(4).to_csv(args.out / "tables" / "comparisons_second_folds.csv", index=False)
    print(first.round(4).to_string(index=False))
    print(second.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
