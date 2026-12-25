"""TF-IDF and neural baselines on the cross-validation folds, with thresholds tuned on validation data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import DATA, FINE_LABELS, OUTPUTS, tune_thresholds


def load_fold(data, seed, fold):
    df = pd.read_csv(data)
    folds = pd.read_csv(data.with_name(f"HoTexD_folds_seed{seed}.csv")).set_index("id")
    df["split"] = df["id"].map(folds[fold])
    return df


def save(out, name, frame, predicted):
    predicted = np.asarray(predicted).astype(np.int8).reshape(len(frame), -1)
    np.save(out / f"{name}.npy", predicted)
    print(out.name, name, flush=True)


def scores(model, x):
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)


def tune_scores(y_true, values):
    """Cut-off with the best F1 for each label, on scores of any scale."""
    cuts = []
    for y, v in zip(y_true.T, values.T):
        grid = np.unique(np.quantile(v, np.linspace(0.02, 0.98, 97)))
        cuts.append(grid[np.argmax([f1_score(y, v >= t, zero_division=0) for t in grid])])
    return np.array(cuts)


def run_classical(df, out):
    from train_ml_baselines import (NGRAMS, clean, coarse_models, fine_models,
                                    label_powerset, vectorize)
    df["clean"] = df["text"].map(clean)
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    held_out = pd.concat([val, test])
    for features, ngram_range in NGRAMS.items():
        x_train, x_held = vectorize(train, held_out, ngram_range, 20000)
        x_test = x_held[len(val):]
        for name, model in coarse_models().items():
            save(out, f"CG_{features}_{name}", test, model.fit(x_train, train["H"]).predict(x_test))
    x_train, x_held = vectorize(train, held_out, (1, 1), 10000)
    x_val, x_test = x_held[:len(val)], x_held[len(val):]
    y_train, y_val = train[FINE_LABELS].values, val[FINE_LABELS].values
    for name, model in fine_models().items():
        model.fit(x_train, y_train)
        cuts = tune_scores(y_val, scores(model, x_val))
        save(out, f"FG_TF-IDF_{name}", test, scores(model, x_test) >= cuts)
    save(out, "FG_TF-IDF_LPSVM", test, label_powerset(x_train, y_train, x_test))


def run_neural(df, out):
    import torch
    import train_neural_baselines as nb
    torch.manual_seed(nb.SEED)
    np.random.seed(nb.SEED)
    torch.set_num_threads(2)
    df["tokens"] = df["text"].map(nb.tokenize)
    splits = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    sentences = splits["train"]["tokens"].tolist()
    vectors = {"learned": None, "fasttext": nb.train_fasttext(sentences), "glove": nb.load_glove()}
    if vectors["glove"] is None:
        raise SystemExit("GloVe vectors unavailable")
    for task, config in nb.TASKS.items():
        vocab = nb.build_vocab(sentences, config["vocab_size"])
        x = {s: torch.tensor([nb.to_ids(t, vocab, config["length"]) for t in frame["tokens"]])
             for s, frame in splits.items()}
        y = {s: torch.tensor(frame[config["labels"]].values, dtype=torch.float32)
             for s, frame in splits.items()}
        for kind in nb.EMBEDDINGS:
            matrix = nb.embedding_matrix(vocab, vectors[kind])
            for name, architecture in nb.ARCHITECTURES.items():
                model = architecture(matrix, len(config["labels"]))
                nb.fit(model, x, y)
                cuts = 0.5
                if task == "FG":
                    cuts = tune_thresholds(y["val"].numpy().astype(int), nb.predict(model, x["val"]))
                save(out, f"{task}_{kind}_{name}", splits["test"], nb.predict(model, x["test"]) >= cuts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["classical", "neural"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    root = OUTPUTS / "tuned" / f"cross_validation_seed{args.seed}"
    for k in args.folds:
        out = root / f"fold_{k}" / "predictions" / "baselines"
        out.mkdir(parents=True, exist_ok=True)
        df = load_fold(args.data, args.seed, f"fold_{k}")
        {"classical": run_classical, "neural": run_neural}[args.family](df, out)


if __name__ == "__main__":
    main()
