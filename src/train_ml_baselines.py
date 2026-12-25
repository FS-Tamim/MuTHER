"""TF-IDF machine-learning baselines for coarse- and fine-grained hostility detection."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import DATA, FINE_LABELS, OUTPUTS, weighted_metrics

NGRAMS = {"Unigram": (1, 1), "Bigram": (1, 2), "Trigram": (1, 3)}
METRICS = ["P", "R", "G", "F1", "Acc"]


def clean(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", str(text))
    text = re.sub(r"[^\u0980-\u09FF\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def vectorize(train, test, ngram_range, max_features):
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                                 ngram_range=ngram_range, max_features=max_features)
    return vectorizer.fit_transform(train["clean"]), vectorizer.transform(test["clean"])


def coarse_models():
    return {
        "LR": LogisticRegression(solver="newton-cg", C=0.08, random_state=123),
        "DT": DecisionTreeClassifier(criterion="entropy", random_state=0),
        "RF": RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0),
        "NB": MultinomialNB(alpha=0.05),
        "SVM": SVC(kernel="rbf", random_state=0),
        "KNN": KNeighborsClassifier(),
        "AB": AdaBoostClassifier(n_estimators=100, random_state=0),
    }


def fine_models():
    return {
        "LR (OVR)": OneVsRestClassifier(LogisticRegression(C=1.0, solver="liblinear", max_iter=100)),
        "SVM (OVR)": OneVsRestClassifier(SVC(C=1.0, kernel="rbf", gamma="scale")),
        "NB (OVR)": OneVsRestClassifier(MultinomialNB(alpha=1.0, fit_prior=True)),
        "BRSVM": OneVsRestClassifier(SVC(C=1.0, kernel="linear")),
    }


def label_powerset(x_train, y_train, x_test):
    combinations = ["".join(map(str, row)) for row in y_train]
    model = SVC(C=1.0, kernel="poly", gamma="auto").fit(x_train, combinations)
    return np.array([[int(c) for c in combo] for combo in model.predict(x_test)])


def run_coarse(train, test):
    rows = []
    for features, ngram_range in NGRAMS.items():
        x_train, x_test = vectorize(train, test, ngram_range, 20000)
        for name, model in coarse_models().items():
            predicted = model.fit(x_train, train["H"]).predict(x_test)
            rows.append([features, name] + weighted_metrics(test["H"], predicted))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows, columns=["Features", "Method"] + METRICS).round(4)


def run_fine(train, test):
    x_train, x_test = vectorize(train, test, (1, 1), 10000)
    y_train, y_test = train[FINE_LABELS].values, test[FINE_LABELS].values
    rows = []
    for name, model in fine_models().items():
        predicted = model.fit(x_train, y_train).predict(x_test)
        rows.append([name] + weighted_metrics(y_test, predicted))
        print(rows[-1], flush=True)
    rows.append(["LPSVM"] + weighted_metrics(y_test, label_powerset(x_train, y_train, x_test)))
    print(rows[-1], flush=True)
    return pd.DataFrame(rows, columns=["Method"] + METRICS).round(4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df["clean"] = df["text"].map(clean)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    run_coarse(train, test).to_csv(tables / "ml_baselines_coarse.csv", index=False)
    run_fine(train, test).to_csv(tables / "ml_baselines_fine.csv", index=False)


if __name__ == "__main__":
    main()
