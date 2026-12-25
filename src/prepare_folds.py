"""Create stratified five-fold train/validation/test assignments for HoTexD."""
import argparse
import re

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit

from common import DATA, FINE_LABELS

N_FOLDS = 5
LABELS = ["H"] + FINE_LABELS
URL = re.compile(r"https?://\S+|www\.\S+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F1E0-\U0001F1FF]+")


def clean(text):
    text = EMOJI.sub(" ", URL.sub(" ", str(text)))
    return re.sub(r"\s+", " ", text).strip()


def assign_folds(df, seed):
    # Texts that are identical after cleaning share a group so they never cross splits.
    group = df.groupby(df["text"].map(clean)).ngroup()
    y = df[LABELS].groupby(group).max().values
    folds = pd.DataFrame({"id": df["id"]})
    outer = MultilabelStratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (rest, test) in enumerate(outer.split(y, y), start=1):
        inner = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=1 / 8, random_state=seed)
        _, val = next(inner.split(y[rest], y[rest]))
        split = np.full(len(y), "train", dtype=object)
        split[test] = "test"
        split[rest[val]] = "val"
        folds[f"fold_{k}"] = split[group.values]
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    seed = parser.parse_args().seed
    folds = assign_folds(pd.read_csv(DATA), seed)
    folds.to_csv(DATA.with_name(f"HoTexD_folds_seed{seed}.csv"), index=False)
    print(folds.drop(columns="id").apply(pd.Series.value_counts))


if __name__ == "__main__":
    main()
