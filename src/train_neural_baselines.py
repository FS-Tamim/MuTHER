"""CNN, BiLSTM and CNN+BiLSTM baselines with learned, FastText and GloVe embeddings."""
import argparse
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn

FINE_LABELS = ["O", "HS", "T", "D", "S"]
TASKS = {
    "CG": {"vocab_size": 35000, "length": 70, "labels": ["H"]},
    "FG": {"vocab_size": 16000, "length": 50, "labels": FINE_LABELS},
}
EMBEDDINGS = {
    "learned": "Keras embedding",
    "fasttext": "FastText embedding",
    "glove": "GloVe embedding",
}
GLOVE_REPOS = ["sagorsarker/bangla-glove-vectors", "sagorsarker/bangla_glove"]
DIM = 100
SEED = 42
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PAD, OOV = 0, 1

KAGGLE_INPUT = Path("/kaggle/input")
ON_KAGGLE = KAGGLE_INPUT.exists()


def default_paths():
    if ON_KAGGLE:
        return next(KAGGLE_INPUT.rglob("HoTexD_split.csv"), None), Path("/kaggle/working/outputs")
    root = Path(__file__).resolve().parents[1]
    return root / "data" / "HoTexD_split.csv", root / "outputs"


def tokenize(text):
    return re.sub(r"[^\u0980-\u09FF\s]", " ", str(text)).split()


def train_fasttext(sentences):
    try:
        from gensim.models import FastText
    except ImportError:
        if not ON_KAGGLE:
            raise
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gensim"], check=True)
        from gensim.models import FastText
    return FastText(sentences=sentences, vector_size=DIM, window=5, min_count=1,
                    sg=1, epochs=10, seed=SEED).wv


def read_glove(path):
    if str(path).endswith(".zip"):
        archive = zipfile.ZipFile(path)
        name = next(n for n in archive.namelist() if n.endswith(".txt"))
        stream = archive.open(name)
    else:
        stream = open(path, "rb")
    vectors = {}
    with stream:
        for line in stream:
            parts = line.decode("utf-8", "ignore").rstrip().split(" ")
            if len(parts) == DIM + 1:
                vectors[parts[0]] = np.asarray(parts[1:], dtype="float32")
    return vectors


def load_glove():
    from huggingface_hub import hf_hub_download, list_repo_files
    for repo in GLOVE_REPOS:
        try:
            files = sorted(f for f in list_repo_files(repo)
                           if f"{DIM}d" in f and f.endswith((".txt", ".zip")))
            if files:
                return read_glove(hf_hub_download(repo, files[0]))
        except Exception as error:
            print(f"Could not load GloVe from {repo}: {error}")
    return None


def build_vocab(sentences, size):
    counts = Counter(word for sentence in sentences for word in sentence)
    return {word: i + 2 for i, (word, _) in enumerate(counts.most_common(size - 2))}


def to_ids(tokens, vocab, length):
    ids = [vocab.get(word, OOV) for word in tokens][:length]
    return ids + [PAD] * (length - len(ids))


def embedding_matrix(vocab, vectors=None):
    matrix = np.random.normal(0, 0.1, (len(vocab) + 2, DIM)).astype("float32")
    matrix[PAD] = 0
    if vectors is not None:
        for word, i in vocab.items():
            if word in vectors:
                matrix[i] = vectors[word]
    return matrix


def embedding_layer(matrix):
    return nn.Embedding.from_pretrained(torch.tensor(matrix), freeze=False, padding_idx=PAD)


class CNN(nn.Module):
    def __init__(self, matrix, n_outputs):
        super().__init__()
        self.embedding = embedding_layer(matrix)
        self.conv3 = nn.Conv1d(DIM, 64, 3)
        self.conv4 = nn.Conv1d(DIM, 64, 4)
        self.dropout = nn.Dropout(0.4)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4),
                                  nn.Linear(64, n_outputs))

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        pooled = [torch.relu(conv(x)).amax(2) for conv in (self.conv3, self.conv4)]
        return self.head(self.dropout(torch.cat(pooled, 1)))


class BiLSTM(nn.Module):
    def __init__(self, matrix, n_outputs):
        super().__init__()
        self.embedding = embedding_layer(matrix)
        self.lstm = nn.LSTM(DIM, 32, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.4),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.4),
                                  nn.Linear(32, n_outputs))

    def forward(self, x):
        hidden, _ = self.lstm(self.embedding(x))
        return self.head(hidden.amax(1))


class CNNBiLSTM(nn.Module):
    def __init__(self, matrix, n_outputs):
        super().__init__()
        self.embedding = embedding_layer(matrix)
        self.cnn = nn.Sequential(nn.Conv1d(DIM, 128, 5), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(128, 128, 5), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        self.lstm = nn.LSTM(DIM, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.4),
                                  nn.Linear(64, n_outputs))

    def forward(self, x):
        x = self.embedding(x)
        convolved = self.cnn(x.transpose(1, 2)).squeeze(2)
        hidden, _ = self.lstm(x)
        return self.head(torch.cat([convolved, hidden.amax(1)], 1))


ARCHITECTURES = {"CNN (C)": CNN, "BiLSTM (B)": BiLSTM, "C+B": CNNBiLSTM}


def fit(model, x, y):
    optimizer = torch.optim.Adam(model.parameters(), LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(x["train"]))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            criterion(model(x["train"][batch]), y["train"][batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x["val"]), y["val"]).item()
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale == PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()


@torch.no_grad()
def predict(model, x):
    return torch.sigmoid(model(x)).numpy()


def weighted_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    return [p, r, np.sqrt(p * r), f1, accuracy_score(y_true, y_pred)]


def main():
    data, out = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--out", type=Path, default=out)
    args = parser.parse_args()
    for name in ("predictions", "tables"):
        (args.out / name).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)

    df = pd.read_csv(args.data)
    df["tokens"] = df["text"].map(tokenize)
    splits = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    sentences = splits["train"]["tokens"].tolist()
    vectors = {"learned": None, "fasttext": train_fasttext(sentences), "glove": load_glove()}

    rows = []
    for task, config in TASKS.items():
        vocab = build_vocab(sentences, config["vocab_size"])
        x = {s: torch.tensor([to_ids(t, vocab, config["length"]) for t in frame["tokens"]])
             for s, frame in splits.items()}
        y = {s: torch.tensor(frame[config["labels"]].values, dtype=torch.float32)
             for s, frame in splits.items()}
        for kind, embedding in EMBEDDINGS.items():
            if kind == "glove" and vectors[kind] is None:
                print("GloVe vectors unavailable, skipping")
                continue
            matrix = embedding_matrix(vocab, vectors[kind])
            for name, architecture in ARCHITECTURES.items():
                model = architecture(matrix, len(config["labels"]))
                fit(model, x, y)
                probs = {s: predict(model, x[s]) for s in ("val", "test")}
                tag = f"MuTHER_DL_{task}_{kind}_{architecture.__name__}"
                for s, p in probs.items():
                    np.save(args.out / "predictions" / f"{tag}_{s}.npy", p)
                scores = weighted_metrics(y["test"].numpy().astype(int),
                                          (probs["test"] >= 0.5).astype(int))
                rows.append([embedding, name, task] + scores)
                print(rows[-1], flush=True)

    columns = ["Embedding", "Method", "Task", "P", "R", "G", "F1", "Acc"]
    table = pd.DataFrame(rows, columns=columns).round(4)
    table.to_csv(args.out / "tables" / "neural_baselines.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
