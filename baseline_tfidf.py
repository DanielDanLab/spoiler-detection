"""
Task 2.3 — TF-IDF + Logistic Regression Baseline
Trains and evaluates a TF-IDF + LogReg baseline on all 3 datasets.
No GPU required. Run from inside spoiler-detection/ directory.

Usage:
    python baseline_tfidf.py
"""

import csv
import gzip
import json
import time
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


# ── Data loaders ──────────────────────────────────────────────────────────

def load_tvtropes_movies(split):
    fmap = {"train": "data/tvtropes_movie-train.balanced.csv",
            "val":   "data/tvtropes_movie-dev1.balanced.csv",
            "test":  "data/tvtropes_movie-test.balanced.csv"}
    texts, labels = [], []
    with open(fmap[split], newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            texts.append(row[0])
            labels.append(1 if row[1] == "True" else 0)
    return texts, labels


def load_tvtropes_books(split):
    fmap = {"train": "data/tvtropes_books-train.json.gz",
            "val":   "data/tvtropes_books-val.json.gz",
            "test":  "data/tvtropes_books-test.json.gz"}
    texts, labels = [], []
    with gzip.open(fmap[split], "rt") as f:
        for line in f:
            obj = json.loads(line)
            for spoiler_flag, sentence, *_ in obj["sentences"]:
                texts.append(sentence)
                labels.append(1 if spoiler_flag else 0)
    return texts, labels


def load_goodreads(split):
    fmap = {"train": "data/goodreads_balanced-train.json.gz",
            "val":   "data/goodreads_balanced-val.json.gz",
            "test":  "data/goodreads_balanced-test.json.gz"}
    texts, labels = [], []
    with gzip.open(fmap[split], "rt") as f:
        for line in f:
            obj = json.loads(line)
            for label, sentence in obj["review_sentences"]:
                texts.append(sentence)
                labels.append(int(label))
    return texts, labels


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(name, y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  AUC:       {auc:.4f}")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  TP: {tp}  FP: {fp}  TN: {tn}  FN: {fn}")
    print(f"{'='*60}")

    return {"dataset": name, "auc": auc, "pr_auc": pr_auc, "acc": acc,
            "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


# ── Main ──────────────────────────────────────────────────────────────────

def run_baseline(dataset_name, loader_fn):
    print(f"\n>>> Loading {dataset_name} ...")
    t0 = time.time()

    train_texts, train_labels = loader_fn("train")
    test_texts, test_labels = loader_fn("test")
    print(f"    Train: {len(train_texts)} samples  |  Test: {len(test_texts)} samples")
    print(f"    Train pos rate: {sum(train_labels)/len(train_labels):.3f}")
    print(f"    Loaded in {time.time()-t0:.1f}s")

    print(f"    Fitting TF-IDF ...")
    t1 = time.time()
    tfidf = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        strip_accents="unicode",
    )
    X_train = tfidf.fit_transform(train_texts)
    X_test = tfidf.transform(test_texts)
    print(f"    TF-IDF done in {time.time()-t1:.1f}s  |  Features: {X_train.shape[1]}")

    print(f"    Training Logistic Regression ...")
    t2 = time.time()
    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="saga",
        class_weight="balanced",
        random_state=44,
        n_jobs=-1,
    )
    clf.fit(X_train, train_labels)
    print(f"    LR done in {time.time()-t2:.1f}s")

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    return evaluate(dataset_name, test_labels, y_pred, y_prob)


if __name__ == "__main__":
    all_results = []

    all_results.append(run_baseline("TV Tropes Movies", load_tvtropes_movies))
    all_results.append(run_baseline("TV Tropes Books", load_tvtropes_books))
    all_results.append(run_baseline("Goodreads", load_goodreads))

    print("\n\n" + "="*70)
    print("  SUMMARY — TF-IDF + Logistic Regression Baselines")
    print("="*70)
    print(f"  {'Dataset':<25} {'AUC':>8} {'PR-AUC':>8} {'Acc':>8} {'F1':>8} {'Prec':>8} {'Recall':>8}")
    print("-"*70)
    for r in all_results:
        print(f"  {r['dataset']:<25} {r['auc']:>8.4f} {r['pr_auc']:>8.4f} {r['acc']:>8.4f} {r['f1']:>8.4f} {r['precision']:>8.4f} {r['recall']:>8.4f}")
    print("="*70)
