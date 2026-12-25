"""Create the stratified 80/10/10 split of HoTexD."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["H", "O", "HS", "T", "D", "S"]
SPLITS = ["train", "test", "val"]
SEED = 42


def load_raw(path):
    df = pd.read_csv(path)
    df.columns = ["id", "text"] + LABELS
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""].copy()
    df[LABELS] = df[LABELS].astype(int)
    df["text"] = df["text"].str.replace("\xa0", " ").str.strip()
    return df


def assign_splits(df):
    # Duplicate texts share a group so they never cross splits.
    group = df.groupby("text").ngroup()
    labels = df[LABELS].groupby(group).max()
    y = labels.values

    outer = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
    rest, test = next(outer.split(y, y))
    inner = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=1 / 9, random_state=SEED)
    train, val = next(inner.split(y[rest], y[rest]))

    split = np.empty(len(labels), dtype=object)
    split[test] = "test"
    split[rest[train]] = "train"
    split[rest[val]] = "val"

    df = df.copy()
    df["split"] = split[group.values]
    df["n_fg"] = df[LABELS[1:]].sum(axis=1)
    return df


def class_distribution(df):
    masks = {"H": df["H"] == 1, "NH": df["H"] == 0}
    masks.update({label: df[label] == 1 for label in LABELS[1:]})
    rows = [
        [name, mask.sum()] + [(mask & (df["split"] == s)).sum() for s in SPLITS]
        for name, mask in masks.items()
    ]
    return pd.DataFrame(rows, columns=["Class", "Overall", "Train", "Test", "Val"])


def label_cardinality(df):
    hostile = df[df["H"] == 1]
    return pd.crosstab(hostile["n_fg"], hostile["split"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="raw HoTexD CSV: id, text, H, O, HS, T, D, S")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "outputs" / "tables")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    df = assign_splits(load_raw(args.source))
    df.to_csv(args.data_dir / "HoTexD_split.csv", index=False)

    distribution = class_distribution(df)
    distribution.to_csv(args.tables_dir / "class_distribution.csv", index=False)
    cardinality = label_cardinality(df)
    cardinality.to_csv(args.tables_dir / "label_cardinality.csv")

    print(distribution.to_string(index=False))
    print(cardinality)


if __name__ == "__main__":
    main()
