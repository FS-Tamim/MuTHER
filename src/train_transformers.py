"""Fine-tune transformer models for multi-label hostility detection on HoTexD."""
import argparse
import itertools
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

LABELS = ["H", "O", "HS", "T", "D", "S"]
MODELS = {
    "DB": "distilbert-base-multilingual-cased",
    "MB": "bert-base-multilingual-cased",
    "BBBase": "sagorsarker/bangla-bert-base",
    "BB": "csebuetnlp/banglabert",
    "XR": "xlm-roberta-base",
    "BBV": "sagorsarker/bangla-bert-base",
    "KBV": "Kowsher/bangla-bert",
    "XRL": "xlm-roberta-large",
    "BBL": "csebuetnlp/banglabert_large",
}
MAIN_MODELS = ["DB", "MB", "BBBase", "BB", "XR"]
# These checkpoints have no tokenizer settings, and the defaults remove Bengali vowel signs.
KEEP_VOWELS = {"BBV", "KBV"}
BANGLABERT = {"BB", "BBL"}
LEARNING_RATES = [3e-5, 5e-5, 8e-5]
LOSSES = ["plain", "balanced"]
EPOCHS = 15
SELECTED = {"DB": (3e-5, "plain"), "MB": (3e-5, "plain"), "BBBase": (3e-5, "plain"),
            "BB": (5e-5, "plain"), "XR": (3e-5, "balanced"),
            "BBV": (3e-5, "plain"), "KBV": (3e-5, "plain"),
            "XRL": (2e-5, "plain"), "BBL": (1e-5, "plain")}
LARGE_MODEL_RATES = {"XRL": [1e-5, 2e-5], "BBL": [1e-5, 2e-5]}
SEARCH_SEED = 42
EXTRA_SEEDS = [43, 44]
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 128
MAX_LENGTH = 128
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
THRESHOLD = 0.5
THRESHOLD_GRID = np.linspace(0.1, 0.9, 17)

KAGGLE_INPUT = Path("/kaggle/input")
ON_KAGGLE = KAGGLE_INPUT.exists()
NORMALIZER_URL = "git+https://github.com/csebuetnlp/normalizer"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

URL = re.compile(r"https?://\S+|www\.\S+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F1E0-\U0001F1FF]+")


def default_paths():
    if ON_KAGGLE:
        data = next(KAGGLE_INPUT.rglob("HoTexD_split.csv"), None)
        return data, Path("/kaggle/working/outputs")
    root = Path(__file__).resolve().parents[1]
    return root / "data" / "HoTexD_split.csv", root / "outputs" / "tuned"


def load_normalizer():
    try:
        from normalizer import normalize
    except ImportError:
        if not ON_KAGGLE:
            raise
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", NORMALIZER_URL], check=True)
        from normalizer import normalize
    return normalize


def text_normalizer(key, banglabert_normalize):
    if key in BANGLABERT:
        return banglabert_normalize
    return partial(unicodedata.normalize, "NFC") if key in KEEP_VOWELS else None


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=1))


def clean(text):
    text = EMOJI.sub(" ", URL.sub(" ", str(text)))
    return re.sub(r"\s+", " ", text).strip()


def load_splits(path, folds=None, fold=None):
    df = pd.read_csv(path)
    if fold is not None:
        df["split"] = df["id"].map(folds.set_index("id")[fold])
    df["text"] = df["text"].map(clean)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}


def encode(tokenizer, frame, normalize=None):
    texts = frame["text"].tolist()
    if normalize is not None:
        texts = [normalize(t) for t in texts]
    encoded = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
    labels = frame[LABELS].values.astype("float32")
    return [
        {"input_ids": ids, "attention_mask": mask, "labels": y}
        for ids, mask, y in zip(encoded["input_ids"], encoded["attention_mask"], labels)
    ]


def make_collator(tokenizer):
    pad = DataCollatorWithPadding(tokenizer)

    def collate(batch):
        inputs = pad([{k: v for k, v in item.items() if k != "labels"} for item in batch])
        inputs["labels"] = torch.tensor(np.stack([item["labels"] for item in batch]))
        return inputs

    return collate


def autocast():
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda")


@torch.no_grad()
def predict(model, loader):
    model.eval()
    outputs = []
    for batch in loader:
        inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != "labels"}
        with autocast():
            logits = model(**inputs).logits
        outputs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(outputs)


def tune_thresholds(y_true, probs):
    """Best F1 threshold for each fine-grained label; the coarse label keeps the default."""
    thresholds = np.full(len(LABELS), THRESHOLD)
    for j in range(1, len(LABELS)):
        scores = [f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0) for t in THRESHOLD_GRID]
        thresholds[j] = THRESHOLD_GRID[int(np.argmax(scores))]
    return thresholds


def evaluate(y_true, probs, tuned):
    thresholds = tune_thresholds(y_true, probs) if tuned else THRESHOLD
    y_pred = (probs >= thresholds).astype(int)
    coarse = f1_score(y_true[:, 0], y_pred[:, 0], average="weighted", zero_division=0)
    fine = f1_score(y_true[:, 1:], y_pred[:, 1:], average="weighted", zero_division=0)
    return float(coarse), float(fine)


def positive_weights(frame, loss):
    """Square-root inverse frequency weights for the fine-grained labels."""
    weights = np.ones(len(LABELS))
    if loss == "balanced":
        rate = frame[LABELS[1:]].values.mean(axis=0)
        weights[1:] = np.sqrt((1 - rate) / rate)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def train_epoch(model, loader, optimizer, scheduler, scaler, criterion):
    model.train()
    total = 0.0
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        labels = batch.pop("labels")
        with autocast():
            loss = criterion(model(**batch).logits, labels)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item()
    return total / len(loader)


def setting_name(lr, loss):
    return f"lr{lr:g}" + ("_balanced" if loss == "balanced" else "")


def run(key, lr, loss_name, seed, splits, out, args, normalize=None, checkpoint_dir=None):
    tag = f"MuTHER_{key}_{setting_name(lr, loss_name)}_seed{seed}"
    set_seed(seed)
    options = {"do_lower_case": True, "strip_accents": False} if key in KEEP_VOWELS else {}
    tokenizer = AutoTokenizer.from_pretrained(MODELS[key], **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODELS[key], num_labels=len(LABELS), problem_type="multi_label_classification",
        dtype=torch.float32)
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    model.to(DEVICE)

    collate = make_collator(tokenizer)
    loaders = {
        name: DataLoader(encode(tokenizer, frame, normalize),
                         batch_size=BATCH_SIZE if name == "train" else EVAL_BATCH_SIZE,
                         shuffle=name == "train", collate_fn=collate)
        for name, frame in splits.items()
    }
    y_val = splits["val"][LABELS].values
    steps = args.epochs * len(loaders["train"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=positive_weights(splits["train"], loss_name))

    best_score, best_epoch, best_state = -1.0, 0, None
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, scheduler, scaler,
                           criterion)
        coarse, fine = evaluate(y_val, predict(model, loaders["val"]), not args.fixed_threshold)
        score = (coarse + fine) / 2
        history.append({"epoch": epoch, "train_loss": loss, "val_cg_wf1": coarse,
                        "val_fg_wf1": fine, "val_score": score})
        print(tag, history[-1], f"{time.time() - start:.0f}s", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    for name in ("val", "test"):
        np.save(out / "predictions" / f"{tag}_{name}.npy", predict(model, loaders[name]))
    info = {"model": key, "hf_name": MODELS[key], "lr": lr, "loss": loss_name, "seed": seed,
            "best_epoch": best_epoch, "val_score": best_score,
            "minutes": (time.time() - start) / 60, "epochs": history}
    write_json(info, out / "logs" / f"{tag}.json")

    if checkpoint_dir is not None:
        model.half().save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        write_json(info, checkpoint_dir / "training_info.json")
    del model, optimizer
    torch.cuda.empty_cache()
    return info


def train_model(key, splits, out, args, normalize=None):
    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        for lr, loss in itertools.product(args.learning_rates, args.losses):
            checkpoint = Path(tmp) / setting_name(lr, loss)
            checkpoint.mkdir()
            info = run(key, lr, loss, SEARCH_SEED, splits, out, args, normalize, checkpoint)
            results[lr, loss] = info["val_score"]
        best = max(results, key=results.get)
        final = out / "models" / f"MuTHER_{key}_finetuned_HoTexD"
        shutil.rmtree(final, ignore_errors=True)
        shutil.move(Path(tmp) / setting_name(*best), final)
    for seed in EXTRA_SEEDS:
        run(key, *best, seed, splits, out, args, normalize)
    return setting_name(*best)


def prepare_output(out, splits):
    for name in ("predictions", "models", "logs"):
        (out / name).mkdir(parents=True, exist_ok=True)
    for name in ("val", "test"):
        np.save(out / "predictions" / f"labels_{name}.npy", splits[name][LABELS].values)
        splits[name][["id"]].to_csv(out / "predictions" / f"ids_{name}.csv", index=False)


def search_rate(key, splits, out, args, normalize):
    """Choose the learning rate of a large model on one fold's validation data."""
    scores = {lr: run(key, lr, "plain", args.seed, splits, out, args, normalize)["val_score"]
              for lr in LARGE_MODEL_RATES[key]}
    best = max(scores, key=scores.get)
    for lr in set(scores) - {best}:
        for path in (out / "predictions").glob(f"MuTHER_{key}_lr{lr:g}_*"):
            path.unlink()
    return best, "plain"


def cross_validate(args, normalize):
    """Train each model with its selected settings on every fold."""
    folds = pd.read_csv(args.data.with_name(f"HoTexD_folds_seed{args.seed}.csv"))
    selected = dict(SELECTED)
    if args.search_rates:
        selected = {k: v for k, v in selected.items() if k not in LARGE_MODEL_RATES}
    for fold in folds.columns[1:]:
        splits = load_splits(args.data, folds, fold)
        out = args.out / f"cross_validation_seed{args.seed}" / fold
        prepare_output(out, splits)
        for key in args.models:
            clean_text = text_normalizer(key, normalize)
            if key in selected:
                for seed in args.training_seeds or [args.seed]:
                    run(key, *selected[key], seed, splits, out, args, clean_text)
            else:
                selected[key] = search_rate(key, splits, out, args, clean_text)


def main():
    data, out = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--out", type=Path, default=out)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MAIN_MODELS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=LEARNING_RATES)
    parser.add_argument("--losses", nargs="+", choices=LOSSES, default=LOSSES)
    parser.add_argument("--fixed-threshold", action="store_true",
                        help="use 0.5 for every label when choosing epochs and settings")
    parser.add_argument("--cross-validate", action="store_true",
                        help="train the selected settings on five folds")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED,
                        help="fold assignment and training seed for cross-validation")
    parser.add_argument("--training-seeds", nargs="+", type=int,
                        help="train once per seed on the same folds")
    parser.add_argument("--search-rates", action="store_true",
                        help="choose the learning rate of the large models on the first fold")
    args = parser.parse_args()

    normalize = load_normalizer() if BANGLABERT & set(args.models) else None
    if args.cross_validate:
        cross_validate(args, normalize)
        return

    splits = load_splits(args.data)
    print({name: len(frame) for name, frame in splits.items()}, DEVICE)
    prepare_output(args.out, splits)

    selected = {}
    for key in args.models:
        selected[key] = train_model(key, splits, args.out, args,
                                    text_normalizer(key, normalize))
        write_json(selected, args.out / "logs" / "MuTHER_selected_settings.json")
    print("Selected settings:", selected)


if __name__ == "__main__":
    main()
