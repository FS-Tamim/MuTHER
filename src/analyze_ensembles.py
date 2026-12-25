"""Build the MuTHER ensembles, select them on validation data and analyse test performance."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from common import FINE_LABELS, OUTPUTS, tune_thresholds, weighted_metrics

COLUMNS = {"CG": 0, "FG": slice(1, 6)}
TASK_NAMES = {"CG": "coarse", "FG": "fine"}
CLASS_NAMES = {"CG": ["NH", "H"], "FG": FINE_LABELS}
METRICS = ["P", "R", "G", "F1", "Acc"]
SEEDS = [42, 43, 44]
MAIN_SEED = 42
THRESHOLD = 0.5
BOOTSTRAP_SAMPLES = 10000


def score(y, labels, task):
    return weighted_metrics(y[:, COLUMNS[task]], labels)


def class_scores(y, labels, task):
    return precision_recall_fscore_support(y[:, COLUMNS[task]], labels, zero_division=0)


def resampled_f1(y, labels, counts):
    """Weighted F1 for each bootstrap sample, given how often each text was drawn."""
    if y.ndim == 1:
        y, labels = (np.stack([1 - v, v], axis=1) for v in (y, labels))
    hits, support, predicted = (counts @ v for v in (y * labels, y, labels))
    f1 = 2 * hits / np.maximum(support + predicted, 1)
    return (f1 * support).sum(axis=1) / support.sum(axis=1)


class Analysis:
    def __init__(self, out, tuned=True):
        self.out = out
        self.tuned = tuned
        self.decisions = {}
        self.tables = out / "tables"
        self.figures = out / "figures"
        for folder in (self.tables, self.figures):
            folder.mkdir(parents=True, exist_ok=True)
        self.settings = json.loads((out / "logs" / "MuTHER_selected_settings.json").read_text())
        self.models = list(self.settings)
        self.y = {s: np.load(out / "predictions" / f"labels_{s}.npy") for s in ("val", "test")}
        self.preds = {seed: self.load_seed(seed) for seed in SEEDS if self.has_seed(seed)}
        print("seeds available:", list(self.preds))

    def path(self, model, seed, split):
        tag = f"MuTHER_{model}_{self.settings[model]}_seed{seed}"
        return self.out / "predictions" / f"{tag}_{split}.npy"

    def has_seed(self, seed):
        return all(self.path(m, seed, "test").exists() for m in self.models)

    def load_seed(self, seed):
        return {m: {s: np.load(self.path(m, seed, s)) for s in ("val", "test")}
                for m in self.models}

    def save(self, table, name, decimals=4):
        table.round(decimals).to_csv(self.tables / f"{name}.csv", index=False)

    def save_figure(self, name):
        plt.tight_layout()
        plt.savefig(self.figures / f"{name}.png", dpi=300)
        plt.close()

    def decide(self, probs, task):
        """Binary predictions, with fine-grained thresholds tuned on validation data."""
        probs = {s: p[:, COLUMNS[task]] for s, p in probs.items()}
        thresholds = THRESHOLD
        if self.tuned and task == "FG":
            thresholds = tune_thresholds(self.y["val"][:, COLUMNS[task]], probs["val"])
        return {s: (p >= thresholds).astype(int) for s, p in probs.items()}

    def transformer(self, seed, model, task):
        key = seed, model, task
        if key not in self.decisions:
            self.decisions[key] = self.decide(self.preds[seed][model], task)
        return self.decisions[key]

    def ensemble(self, seed, members, task, weighted=True):
        weights = [score(self.y["val"], self.transformer(seed, m, task)["val"], task)[3]
                   if weighted else 1.0 for m in members]
        probs = {s: sum(w * self.preds[seed][m][s] for w, m in zip(weights, members)) / sum(weights)
                 for s in ("val", "test")}
        return self.decide(probs, task)

    def muther(self, seed, task):
        return self.ensemble(seed, self.selected[task], task)["test"]

    def evaluate(self):
        subsets = [s for size in range(2, len(self.models) + 1)
                   for s in itertools.combinations(self.models, size)]
        single, ensembles = [], []
        for seed, task in itertools.product(self.preds, COLUMNS):
            for m in self.models:
                p = self.transformer(seed, m, task)
                single.append([seed, task, m, score(self.y["val"], p["val"], task)[3],
                               *score(self.y["test"], p["test"], task)])
            for members, kind in itertools.product(subsets, "WA"):
                p = self.ensemble(seed, members, task, kind == "W")
                ensembles.append([seed, task, "+".join(members), kind,
                                  score(self.y["val"], p["val"], task)[3],
                                  *score(self.y["test"], p["test"], task)])
        self.single = pd.DataFrame(single, columns=["seed", "task", "model", "val_F1"] + METRICS)
        self.ensembles = pd.DataFrame(
            ensembles, columns=["seed", "task", "subset", "type", "val_F1"] + METRICS)

    def select(self):
        self.selected = {}
        for task in COLUMNS:
            e = self.ensembles[(self.ensembles["task"] == task) & (self.ensembles["type"] == "W")]
            if not self.tuned:
                e = e[e["seed"] == MAIN_SEED]
            best = e.groupby("subset", sort=False)["val_F1"].mean().idxmax()
            self.selected[task] = best.split("+")
        names = {task: "+".join(members) for task, members in self.selected.items()}
        (self.out / "logs" / "MuTHER_selected_subsets.json").write_text(json.dumps(names, indent=1))
        print("selected on validation:", names)

    def main_ensembles(self, task, kind):
        e = self.ensembles
        return e[(e["seed"] == MAIN_SEED) & (e["task"] == task) & (e["type"] == kind)]

    def model_tables(self):
        spread = self.single.groupby(["task", "model"])["F1"].agg(
            F1_mean_seeds="mean", F1_std_seeds="std").reset_index()
        main = self.single[self.single["seed"] == MAIN_SEED].drop(columns="seed")
        self.save(main.merge(spread, on=["task", "model"]), "transformer_results")

        for task in COLUMNS:
            sides = [
                self.main_ensembles(task, kind).drop(columns=["seed", "task", "type"])
                .set_index("subset").add_prefix(f"{kind}_").reset_index()
                for kind in "WA"
            ]
            self.save(sides[0].merge(sides[1], on="subset"), f"ensembles_{TASK_NAMES[task]}")

    def headline(self):
        rows = []
        for task, members in self.selected.items():
            scores = [score(self.y["test"], self.muther(seed, task), task) for seed in self.preds]
            f1, accuracy = [s[3] for s in scores], [s[4] for s in scores]
            rows.append([task, "+".join(members), np.mean(f1), np.std(f1), *f1,
                         np.mean(accuracy), np.std(accuracy)])
        columns = ["task", "subset", "F1_mean", "F1_std"] + [f"F1_seed{s}" for s in self.preds]
        columns += ["Acc_mean", "Acc_std"]
        table = pd.DataFrame(rows, columns=columns)
        self.save(table, "muther_results")
        print(table.round(4).to_string(index=False))

    def bootstrap(self):
        """Paired bootstrap of MuTHER against the best single model on validation."""
        rng = np.random.default_rng(0)
        y = self.y["test"]
        rows = []
        for seed, task in itertools.product(self.preds, COLUMNS):
            s = self.single[(self.single["seed"] == seed) & (self.single["task"] == task)]
            baseline = s.sort_values("val_F1", ascending=False).iloc[0]["model"]
            ours, theirs = self.muther(seed, task), self.transformer(seed, baseline, task)["test"]

            counts = np.stack([np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
                               for _ in range(BOOTSTRAP_SAMPLES)]).astype(np.float32)
            truth = y[:, COLUMNS[task]]
            samples = resampled_f1(truth, ours, counts) - resampled_f1(truth, theirs, counts)
            difference = score(y, ours, task)[3] - score(y, theirs, task)[3]
            low, high = np.percentile(samples, [2.5, 97.5])
            rows.append([seed, task, "+".join(self.selected[task]), baseline,
                         difference, low, high, (samples <= 0).mean()])
        self.save(pd.DataFrame(rows, columns=[
            "seed", "task", "MuTHER_subset", "best_single", "F1_diff",
            "CI95_low", "CI95_high", "p_value_one_sided"]), "bootstrap_significance")

    def ablation(self):
        variants = {
            "MuTHER": (self.selected, True),
            "MuTHER w/o F": (self.selected, False),
            "MuTHER w/o R": (dict.fromkeys(COLUMNS, self.models), True),
        }
        y = self.y["test"]
        rows = []
        for name, (members, weighted) in variants.items():
            labels = {t: self.ensemble(MAIN_SEED, members[t], t, weighted)["test"] for t in COLUMNS}
            coarse, fine = (class_scores(y, labels[t], t)[2] for t in COLUMNS)
            rows.append([name, *coarse[::-1], *fine, *(score(y, labels[t], t)[3] for t in COLUMNS)])
        self.save(pd.DataFrame(rows, columns=[
            "Variant", "Hostile", "Non-Hostile", "Offensive", "Hate Speech", "Threat",
            "Defamation", "Sarcasm", "CG-WF1", "FG-WF1"]), "ablation")

    def per_class(self):
        rows = []
        for model, task in itertools.product(self.models + ["MuTHER"], COLUMNS):
            labels = (self.muther(MAIN_SEED, task) if model == "MuTHER"
                      else self.transformer(MAIN_SEED, model, task)["test"])
            by_class = list(zip(CLASS_NAMES[task], *class_scores(self.y["test"], labels, task)))
            if task == "CG":
                by_class.reverse()
            rows += [[model, task, *values] for values in by_class]
        self.save(pd.DataFrame(rows, columns=["model", "task", "class", "P", "R", "F1", "support"]),
                  "per_class_results")

    def cardinality(self):
        """Fine-grained performance and error types by number of true labels."""
        y = self.y["test"]
        true = y[:, COLUMNS["FG"]]
        pred = self.muther(MAIN_SEED, "FG")
        hostile = y[:, 0] == 1
        counts = true.sum(axis=1)
        performance, errors = [], []
        for k in np.unique(counts[hostile]):
            mask = hostile & (counts == k)
            t, p = true[mask], pred[mask]
            precision, recall, _, f1, exact = weighted_metrics(t, p)
            performance.append([k, len(t), *(100 * v for v in (
                precision, recall, f1, exact, (t != p).mean()))])
            missing = ((t == 1) & (p == 0)).sum(axis=1)
            extra = ((t == 0) & (p == 1)).sum(axis=1)
            shared = ((t == 1) & (p == 1)).sum(axis=1)
            errors.append([k, len(t), *(100 * v.mean() for v in (
                (missing == 0) & (extra == 0),
                (shared > 0) & (missing == 1) & (extra == 0),
                (shared > 0) & (missing >= 2) & (extra == 0),
                (missing == 0) & (extra > 0),
                (shared > 0) & (missing > 0) & (extra > 0),
                shared == 0))])

        performance = pd.DataFrame(performance, columns=[
            "n_labels", "n_test", "Precision", "Recall", "F1", "ExactMatch", "HammingLoss"]).round(4)
        self.save(performance, "label_cardinality_performance")
        performance.plot(x="n_labels", y=["Precision", "Recall", "F1"], marker="o", figsize=(6, 4))
        plt.xticks(performance["n_labels"])
        plt.xlabel("Number of ground-truth labels")
        plt.ylabel("Performance (%)")
        plt.grid(alpha=0.3)
        self.save_figure("performance_vs_label_cardinality")

        errors = pd.DataFrame(errors, columns=[
            "n_labels", "n", "Exact match", "One label missing", "Two or more missing",
            "Extra label predicted", "Missing and extra labels", "Completely incorrect"])
        self.save(errors, "error_composition", decimals=2)
        errors.drop(columns="n").plot(x="n_labels", kind="bar", stacked=True, rot=0, figsize=(8, 4))
        plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        plt.xlabel("Number of ground-truth labels")
        plt.ylabel("Percentage (%)")
        self.save_figure("error_composition")

        mismatch = (true == 1).T.astype(int) @ ((pred == 1) & (true == 0)).astype(int)
        pd.DataFrame(mismatch, index=FINE_LABELS, columns=FINE_LABELS).to_csv(
            self.tables / "label_mismatch.csv")
        self.plot_mismatch(mismatch)

    def plot_mismatch(self, mismatch):
        ticks = range(len(FINE_LABELS))
        plt.figure(figsize=(5, 4))
        plt.imshow(mismatch, cmap="Reds")
        plt.colorbar(label="Mismatch count")
        for i, j in itertools.product(ticks, ticks):
            plt.text(j, i, "-" if i == j else mismatch[i, j], ha="center", va="center")
        plt.xticks(ticks, FINE_LABELS)
        plt.yticks(ticks, FINE_LABELS)
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        self.save_figure("label_mismatch")

    def best_models(self):
        rows = []
        for task in COLUMNS:
            s = self.single[(self.single["seed"] == MAIN_SEED) & (self.single["task"] == task)]
            best = s.sort_values("val_F1").iloc[-1]
            rows.append([task, "Transformer", best["model"], best["F1"], best["Acc"]])
            for kind in "AW":
                e = self.main_ensembles(task, kind)
                best = (e[e["subset"] == "+".join(self.selected[task])].iloc[0] if kind == "W"
                        else e.sort_values("val_F1").iloc[-1])
                rows.append([task, f"{kind}-ensemble", best["subset"], best["F1"], best["Acc"]])
        table = pd.DataFrame(rows, columns=["task", "family", "model", "F1", "Acc"])
        table["ErrorRate_%"] = (1 - table["F1"]) * 100
        self.save(table, "best_models")

        for task, group in table.groupby("task"):
            plt.figure(figsize=(5, 3.5))
            plt.bar(group["family"] + "\n" + group["model"], group["F1"], color="#5b8fd9")
            for i, value in enumerate(group["F1"]):
                plt.text(i, value / 2, f"{value:.4f}", ha="center", rotation=90, color="white")
            plt.ylabel("Weighted F1")
            plt.xticks(fontsize=7)
            self.save_figure(f"best_models_{TASK_NAMES[task]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tuned")
    parser.add_argument("--fixed-threshold", action="store_true",
                        help="use 0.5 for every label and select ensembles on the main seed")
    args = parser.parse_args()
    analysis = Analysis(args.out, tuned=not args.fixed_threshold)
    analysis.evaluate()
    analysis.select()
    analysis.model_tables()
    analysis.headline()
    analysis.bootstrap()
    analysis.ablation()
    analysis.per_class()
    analysis.cardinality()
    analysis.best_models()


if __name__ == "__main__":
    main()
