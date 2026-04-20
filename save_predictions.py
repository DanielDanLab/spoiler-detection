"""
Task 3.2 — Step 1: Save per-sample predictions for statistical significance tests.
Loads each checkpoint, runs inference on the test set, saves predictions as .npy files.

Usage (from spoiler-detection/ directory):
    python save_predictions.py

This will create a predictions/ folder with .npy files for each model.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import warnings
warnings.simplefilter("ignore")

import csv
import gzip
import json
import time
from argparse import Namespace

import numpy as np
import tensorflow as tf
import transformers

from spoiler_detection.models import SequenceModel
from spoiler_detection.datasets import (
    TvTropesMovieSingleDataset,
    TvTropesBookSingleDataset,
    GoodreadsSingleDataset,
    GoodreadsSingleGenreAppendedDataset,
)

tf.random.set_seed(44)
np.random.seed(44)

os.makedirs("predictions", exist_ok=True)

# ── Model configs ──────────────────────────────────────────────────────

CONFIGS = [
    {
        "name": "bert_movies",
        "checkpoint": "checkpoint_bert_movies.h5",
        "dataset_cls": TvTropesMovieSingleDataset,
        "model_type": "bert-base-uncased",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "albert_movies",
        "checkpoint": "checkpoint_albert_movies.h5",
        "dataset_cls": TvTropesMovieSingleDataset,
        "model_type": "albert-base-v2",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "electra_movies",
        "checkpoint": "checkpoint_electra_movies.h5",
        "dataset_cls": TvTropesMovieSingleDataset,
        "model_type": "google/electra-base-discriminator",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "roberta_movies",
        "checkpoint": "checkpoint_roberta_movies.h5",
        "dataset_cls": TvTropesMovieSingleDataset,
        "model_type": "roberta-base",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "roberta_books",
        "checkpoint": "checkpoint_roberta_books.h5",
        "dataset_cls": TvTropesBookSingleDataset,
        "model_type": "roberta-base",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "electra_books",
        "checkpoint": "checkpoint_electra_books.h5",
        "dataset_cls": TvTropesBookSingleDataset,
        "model_type": "google/electra-base-discriminator",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "roberta_goodreads",
        "checkpoint": "checkpoint_roberta_goodreads.h5",
        "dataset_cls": GoodreadsSingleDataset,
        "model_type": "roberta-base",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "bert_goodreads",
        "checkpoint": "checkpoint_bert_goodreads.h5",
        "dataset_cls": GoodreadsSingleDataset,
        "model_type": "bert-base-uncased",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "bert_goodreads_genre",
        "checkpoint": "checkpoint_bert_goodreads_genre.h5",
        "dataset_cls": GoodreadsSingleGenreAppendedDataset,
        "model_type": "bert-base-uncased",
        "max_length": 96,
        "use_genres": 0,
    },
    {
        "name": "bert_goodreads_genrevotes",
        "checkpoint": "checkpoint_bert_goodreads_genrevotes.h5",
        "dataset_cls": GoodreadsSingleDataset,
        "model_type": "bert-base-uncased",
        "max_length": 96,
        "use_genres": 1,
    },
]


def run_predictions(cfg):
    name = cfg["name"]
    pred_file = f"predictions/{name}_probs.npy"
    label_file = f"predictions/{name}_labels.npy"

    if os.path.exists(pred_file) and os.path.exists(label_file):
        print(f"  [SKIP] {name} — predictions already exist")
        return

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    hparams = Namespace(
        model_type=cfg["model_type"],
        max_length=cfg["max_length"],
        dropout=0.1,
        max_sentences=5,
        use_genres=cfg["use_genres"],
    )

    t0 = time.time()
    dataset_obj = cfg["dataset_cls"](hparams=hparams)
    test_ds_raw, _ = dataset_obj.get_dataset("test")
    test_ds = test_ds_raw.batch(32).prefetch(tf.data.AUTOTUNE)

    # Collect ground truth labels
    print("  Collecting labels...")
    all_labels = []
    for batch in test_ds_raw.batch(1024):
        all_labels.append(batch[1].numpy())
    y_true = np.concatenate(all_labels)
    print(f"  Test samples: {len(y_true)}")

    # Build model
    print("  Building model...")
    model = SequenceModel(hparams=hparams, output_bias=0)
    for sample_batch in test_ds.take(1):
        model(sample_batch[0], training=False)
        break

    # Load weights
    print(f"  Loading {cfg['checkpoint']}...")
    model.load_weights(cfg["checkpoint"], by_name=True)

    # Predict
    print("  Running predictions...")
    y_probs = model.predict(test_ds, verbose=1).flatten()

    # Save
    np.save(pred_file, y_probs)
    np.save(label_file, y_true)
    print(f"  Saved to {pred_file} ({len(y_probs)} predictions)")
    print(f"  Done in {time.time()-t0:.1f}s")

    # Clear memory
    del model
    tf.keras.backend.clear_session()


# ── TF-IDF baseline predictions ──────────────────────────────────────

def run_tfidf_predictions():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    datasets = {
        "tfidf_movies": {
            "train_file": "data/tvtropes_movie-train.balanced.csv",
            "test_file": "data/tvtropes_movie-test.balanced.csv",
            "loader": "movies",
        },
        "tfidf_books": {
            "train_file": "data/tvtropes_books-train.json.gz",
            "test_file": "data/tvtropes_books-test.json.gz",
            "loader": "books",
        },
        "tfidf_goodreads": {
            "train_file": "data/goodreads_balanced-train.json.gz",
            "test_file": "data/goodreads_balanced-test.json.gz",
            "loader": "goodreads",
        },
    }

    def load_movies_csv(path):
        texts, labels = [], []
        with open(path) as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                texts.append(row[0])
                labels.append(1 if row[1] == "True" else 0)
        return texts, labels

    def load_books_json(path):
        texts, labels = [], []
        with gzip.open(path, "rt") as f:
            for line in f:
                obj = json.loads(line)
                for spoiler_flag, sentence, *_ in obj["sentences"]:
                    texts.append(sentence)
                    labels.append(1 if spoiler_flag else 0)
        return texts, labels

    def load_goodreads_json(path):
        texts, labels = [], []
        with gzip.open(path, "rt") as f:
            for line in f:
                obj = json.loads(line)
                for label, sentence in obj["review_sentences"]:
                    texts.append(sentence)
                    labels.append(int(label))
        return texts, labels

    loaders = {
        "movies": load_movies_csv,
        "books": load_books_json,
        "goodreads": load_goodreads_json,
    }

    for name, cfg in datasets.items():
        pred_file = f"predictions/{name}_probs.npy"
        label_file = f"predictions/{name}_labels.npy"

        if os.path.exists(pred_file) and os.path.exists(label_file):
            print(f"  [SKIP] {name} — predictions already exist")
            continue

        print(f"\n{'='*60}")
        print(f"  TF-IDF: {name}")
        print(f"{'='*60}")

        loader = loaders[cfg["loader"]]
        t0 = time.time()

        print("  Loading train data...")
        train_texts, train_labels = loader(cfg["train_file"])
        print(f"  Train: {len(train_texts)} samples")

        print("  Loading test data...")
        test_texts, test_labels = loader(cfg["test_file"])
        print(f"  Test: {len(test_texts)} samples")

        print("  Fitting TF-IDF...")
        tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                                sublinear_tf=True, min_df=3, strip_accents="unicode")
        X_train = tfidf.fit_transform(train_texts)
        X_test = tfidf.transform(test_texts)

        print("  Training LogReg...")
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="saga",
                                 class_weight="balanced", random_state=44, n_jobs=-1)
        clf.fit(X_train, train_labels)

        y_probs = clf.predict_proba(X_test)[:, 1]
        y_true = np.array(test_labels)

        np.save(pred_file, y_probs)
        np.save(label_file, y_true)
        print(f"  Saved to {pred_file} ({len(y_probs)} predictions)")
        print(f"  Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    print("="*60)
    print("  Saving TF-IDF baseline predictions")
    print("="*60)
    run_tfidf_predictions()

    print("\n\n" + "="*60)
    print("  Saving transformer model predictions")
    print("="*60)
    for cfg in CONFIGS:
        run_predictions(cfg)

    print("\n\nAll predictions saved to predictions/ directory.")
    print("Now run: python statistical_tests.py")
