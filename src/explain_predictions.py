"""Word-level SHAP and LIME explanations of the MuTHER ensemble on held-out texts."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import train_transformers as tt

try:
    import shap
    from lime.lime_text import LimeTextExplainer
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shap", "lime"], check=True)
    import shap
    from lime.lime_text import LimeTextExplainer

MEMBERS = {"BB": 15, "BBL": 8, "XRL": 8}
MIN_WORDS, MAX_WORDS = 3, 40
RANDOM_DRAWS = 5
MAX_DELETED = 3


class Ensemble:
    """Weighted mean of the member probabilities, with one decision threshold per label."""

    def __init__(self, folders, weights, thresholds, normalize):
        self.weights = np.array([weights[key] for key in folders])
        self.weights /= self.weights.sum()
        self.thresholds = thresholds
        self.members = []
        for key, folder in folders.items():
            model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32)
            self.members.append((AutoTokenizer.from_pretrained(folder), model.to(tt.DEVICE).eval(),
                                 tt.text_normalizer(key, normalize)))

    @torch.no_grad()
    def predict(self, texts, batch_size=256):
        unique = sorted(set(texts), key=len)
        total = np.zeros((len(unique), len(tt.LABELS)))
        for weight, (tokenizer, model, normalize) in zip(self.weights, self.members):
            inputs = [normalize(t) for t in unique] if normalize else unique
            for i in range(0, len(inputs), batch_size):
                batch = tokenizer(inputs[i:i + batch_size], truncation=True, padding=True,
                                  max_length=tt.MAX_LENGTH, return_tensors="pt").to(tt.DEVICE)
                with tt.autocast():
                    logits = model(input_ids=batch["input_ids"],
                                   attention_mask=batch["attention_mask"]).logits
                total[i:i + batch_size] += weight * torch.sigmoid(logits.float()).cpu().numpy()
        row = {t: i for i, t in enumerate(unique)}
        return total[[row[t] for t in texts]]


def keep_words(words, masks):
    return [" ".join(w for w, m in zip(words, mask) if m) for mask in np.asarray(masks) > 0.5]


def shap_values(predict, words, samples):
    """Kernel SHAP, where an absent word is deleted from the text."""
    n = len(words)
    explainer = shap.KernelExplainer(lambda masks: predict(keep_words(words, masks)),
                                     np.zeros((1, n)))
    values = explainer.shap_values(np.ones((1, n)), nsamples=2 * n + samples, l1_reg=0, silent=True)
    return np.asarray(values).reshape(n, len(tt.LABELS)), np.asarray(explainer.expected_value)


def lime_values(predict, words, samples, seed):
    explainer = LimeTextExplainer(class_names=tt.LABELS, split_expression=r"\s+", bow=False,
                                  mask_string="", random_state=seed)
    result = explainer.explain_instance(
        " ".join(words), lambda texts: predict([" ".join(t.split()) for t in texts]),
        labels=range(len(tt.LABELS)), num_features=len(words), num_samples=samples)
    values = np.zeros((len(words), len(tt.LABELS)))
    for j in range(len(tt.LABELS)):
        for position, weight in result.as_map()[j]:
            values[position, j] = weight
    return values


def deletion_test(predict, words, probs, active, scores, rng):
    """Drop in each predicted label's probability after deleting the highest-ranked words."""
    n = len(words)
    masks, keys = [], []
    for k in range(1, MAX_DELETED + 1):
        for j in active:
            for method, values in scores.items():
                masks.append(~np.isin(np.arange(n), np.argsort(-values[:, j], kind="stable")[:k]))
                keys.append((method, j, k))
            for _ in range(RANDOM_DRAWS):
                masks.append(~np.isin(np.arange(n), rng.choice(n, k, replace=False)))
                keys.append(("random", j, k))
    if not masks:
        return []
    after = predict(keep_words(words, masks))
    return [(method, tt.LABELS[j], k, probs[j] - p[j]) for (method, j, k), p in zip(keys, after)]


def ensemble_settings(predictions, members, y_val):
    """Validation weights and thresholds, computed as in the cross-validation."""
    val = {}
    for key in members:
        path, = predictions.glob(f"MuTHER_{key}_*_val.npy")
        val[key] = np.load(path)
    weights = {key: float(np.mean(tt.evaluate(y_val, probs, True))) for key, probs in val.items()}
    mixed = sum(weights[k] * val[k] for k in val) / sum(weights.values())
    return weights, tt.tune_thresholds(y_val, mixed)


def train_members(args, splits, normalize):
    folders = {}
    for key, epochs in args.members.items():
        folders[key] = args.out / "models" / f"MuTHER_{key}"
        if (folders[key] / "training_info.json").exists():
            continue
        folders[key].mkdir(parents=True, exist_ok=True)
        args.epochs = epochs
        tt.run(key, *tt.SELECTED[key], args.seed, splits, args.out, args,
               tt.text_normalizer(key, normalize), folders[key])
    return folders


def explain(ensemble, frame, args):
    texts = frame["text"].tolist()
    probs = ensemble.predict(texts)
    predicted = probs >= ensemble.thresholds
    truth = frame[tt.LABELS].values
    print("test F1", f1_score(truth[:, 0], predicted[:, 0], average="weighted"),
          f1_score(truth[:, 1:], predicted[:, 1:], average="weighted", zero_division=0), flush=True)

    lengths = frame["text"].str.split().str.len()
    eligible = np.flatnonzero(lengths.between(MIN_WORDS, MAX_WORDS))
    rng = np.random.default_rng(args.seed)
    chosen = rng.permutation(eligible)[:args.texts]
    print(len(eligible), "eligible texts,", len(chosen), "explained", flush=True)

    word_rows, text_rows, deletion_rows = [], [], []
    start = time.time()
    for done, i in enumerate(chosen, start=1):
        words = texts[i].split()
        scores = {}
        scores["shap"], base = shap_values(ensemble.predict, words, args.samples)
        if done <= args.lime_texts:
            scores["lime"] = lime_values(ensemble.predict, words, args.samples, args.seed)
            for row in deletion_test(ensemble.predict, words, probs[i],
                                     np.flatnonzero(predicted[i]), scores, rng):
                deletion_rows.append((frame["id"][i], *row))
        for position, word in enumerate(words):
            for method, values in scores.items():
                word_rows.append((frame["id"][i], position, word, method, *values[position]))
        text_rows.append((frame["id"][i], texts[i], *truth[i], *probs[i], *predicted[i].astype(int), *base))
        if done % 25 == 0 or done == len(chosen):
            print(done, "texts", f"{time.time() - start:.0f}s", flush=True)
            save(args.out / "explanations", word_rows, text_rows, deletion_rows)


def save(out, word_rows, text_rows, deletion_rows):
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(word_rows, columns=["id", "position", "word", "method", *tt.LABELS]).to_csv(
        out / "word_attributions.csv", index=False)
    columns = [f"{name}_{label}" for name in ("true", "prob", "pred", "base") for label in tt.LABELS]
    pd.DataFrame(text_rows, columns=["id", "text", *columns]).to_csv(out / "texts.csv", index=False)
    pd.DataFrame(deletion_rows, columns=["id", "method", "label", "deleted", "drop"]).to_csv(
        out / "deletion_test.csv", index=False)


def main():
    data, out = tt.default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--out", type=Path, default=out / "explainability")
    parser.add_argument("--fold", default="fold_1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--texts", type=int, default=600, help="test texts explained with SHAP")
    parser.add_argument("--lime-texts", type=int, default=200,
                        help="how many of them are also explained with LIME")
    parser.add_argument("--samples", type=int, default=512, help="perturbed texts per explanation")
    args = parser.parse_args()
    args.members, args.fixed_threshold = MEMBERS, False

    normalize = tt.load_normalizer()
    folds = pd.read_csv(args.data.with_name(f"HoTexD_folds_seed{args.seed}.csv"))
    splits = tt.load_splits(args.data, folds, args.fold)
    tt.prepare_output(args.out, splits)
    folders = train_members(args, splits, normalize)
    weights, thresholds = ensemble_settings(args.out / "predictions", args.members,
                                            splits["val"][tt.LABELS].values)
    tt.write_json({"weights": weights, "thresholds": dict(zip(tt.LABELS, thresholds.tolist()))},
                  args.out / "ensemble.json")
    explain(Ensemble(folders, weights, thresholds, normalize), splits["test"], args)


if __name__ == "__main__":
    main()
