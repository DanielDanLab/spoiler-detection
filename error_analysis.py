"""
Task 4.1 — Error Analysis
Analyzes prediction errors across models and datasets.
Requires predictions saved by save_predictions.py.

Usage (from spoiler-detection/ directory):
    python error_analysis.py
"""

import csv
import gzip
import json
import os
import warnings
warnings.simplefilter("ignore")

import numpy as np
from collections import Counter

np.random.seed(44)

PRED_DIR = "predictions"
OUTPUT_FILE = "error_analysis_results.txt"
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def load_preds(name):
    probs = np.load(os.path.join(PRED_DIR, f"{name}_probs.npy"))
    labels = np.load(os.path.join(PRED_DIR, f"{name}_labels.npy"))
    return probs, labels


# ── Text loaders ──────────────────────────────────────────────────────

def load_movies_text():
    texts, labels = [], []
    with open("data/tvtropes_movie-test.balanced.csv") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            texts.append(row[0])
            labels.append(1 if row[1] == "True" else 0)
    return texts, np.array(labels)


def load_books_text():
    texts, labels = [], []
    with gzip.open("data/tvtropes_books-test.json.gz", "rt") as f:
        for line in f:
            obj = json.loads(line)
            for spoiler_flag, sentence, *_ in obj["sentences"]:
                texts.append(sentence)
                labels.append(1 if spoiler_flag else 0)
    return texts, np.array(labels)


def load_goodreads_text():
    texts, labels = [], []
    with gzip.open("data/goodreads_balanced-test.json.gz", "rt") as f:
        for line in f:
            obj = json.loads(line)
            for label, sentence in obj["review_sentences"]:
                texts.append(sentence)
                labels.append(int(label))
    return texts, np.array(labels)


# ── Analysis functions ────────────────────────────────────────────────

def analyze_errors(name, texts, labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    n = len(labels)

    tp_mask = (preds == 1) & (labels == 1)
    fp_mask = (preds == 1) & (labels == 0)
    tn_mask = (preds == 0) & (labels == 0)
    fn_mask = (preds == 0) & (labels == 1)

    tp, fp, tn, fn = tp_mask.sum(), fp_mask.sum(), tn_mask.sum(), fn_mask.sum()

    out(f"\n{'#'*80}")
    out(f"# ERROR ANALYSIS: {name}")
    out(f"{'#'*80}")
    out(f"\n  Total samples: {n}")
    out(f"  Class distribution: {(labels==1).sum()} spoiler ({(labels==1).mean()*100:.1f}%) / {(labels==0).sum()} non-spoiler ({(labels==0).mean()*100:.1f}%)")
    out(f"  TP: {tp}  FP: {fp}  TN: {tn}  FN: {fn}")
    out(f"  Error rate: {(fp+fn)/n*100:.1f}%")

    # ── 1. Confidence distribution ──
    out(f"\n  --- Prediction Confidence Distribution ---")
    bins = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
            (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    out(f"  {'Bin':<12} {'Count':>8} {'% of total':>10} {'Spoiler %':>10}")
    out(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*10}")
    for lo, hi in bins:
        mask = (probs >= lo) & (probs < hi)
        cnt = mask.sum()
        if cnt == 0:
            continue
        spoiler_pct = labels[mask].mean() * 100
        out(f"  [{lo:.1f}-{hi:.1f})   {cnt:>8} {cnt/n*100:>9.1f}% {spoiler_pct:>9.1f}%")

    # ── 2. Sentence length analysis ──
    out(f"\n  --- Error Rate by Sentence Length ---")
    lengths = np.array([len(t.split()) for t in texts])
    length_bins = [(1, 5), (6, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, 9999)]
    out(f"  {'Length':<15} {'Count':>8} {'Error %':>8} {'FP':>8} {'FN':>8} {'Spoiler %':>10}")
    out(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    for lo, hi in length_bins:
        mask = (lengths >= lo) & (lengths <= hi)
        if mask.sum() == 0:
            continue
        cnt = mask.sum()
        errs = (fp_mask & mask).sum() + (fn_mask & mask).sum()
        fps = (fp_mask & mask).sum()
        fns = (fn_mask & mask).sum()
        sp_pct = labels[mask].mean() * 100
        label = f"{lo}-{hi}" if hi < 9999 else f"{lo}+"
        out(f"  {label:<15} {cnt:>8} {errs/cnt*100:>7.1f}% {fps:>8} {fns:>8} {sp_pct:>9.1f}%")

    # ── 3. High-confidence errors ──
    out(f"\n  --- High-Confidence False Positives (predicted spoiler, actually not) ---")
    fp_indices = np.where(fp_mask)[0]
    if len(fp_indices) > 0:
        fp_sorted = fp_indices[np.argsort(-probs[fp_indices])]
        for i, idx in enumerate(fp_sorted[:10]):
            text = texts[idx][:120]
            out(f"  {i+1}. [conf={probs[idx]:.4f}] \"{text}...\"" if len(texts[idx]) > 120 else f"  {i+1}. [conf={probs[idx]:.4f}] \"{text}\"")
    else:
        out(f"  (no false positives)")

    out(f"\n  --- High-Confidence False Negatives (predicted non-spoiler, actually spoiler) ---")
    fn_indices = np.where(fn_mask)[0]
    if len(fn_indices) > 0:
        fn_sorted = fn_indices[np.argsort(probs[fn_indices])]
        for i, idx in enumerate(fn_sorted[:10]):
            text = texts[idx][:120]
            out(f"  {i+1}. [conf={probs[idx]:.4f}] \"{text}...\"" if len(texts[idx]) > 120 else f"  {i+1}. [conf={probs[idx]:.4f}] \"{text}\"")
    else:
        out(f"  (no false negatives)")

    # ── 4. Common words in errors ──
    out(f"\n  --- Most Frequent Words in False Positives (top 20) ---")
    if len(fp_indices) > 0:
        fp_words = Counter()
        for idx in fp_indices:
            fp_words.update(texts[idx].lower().split())
        # Remove stopwords
        stops = {"the","a","an","is","are","was","were","be","been","being","have","has","had",
                 "do","does","did","will","would","could","should","may","might","shall",
                 "can","need","dare","to","of","in","for","on","with","at","by","from",
                 "as","into","through","during","before","after","above","below","between",
                 "out","off","over","under","again","further","then","once","here","there",
                 "when","where","why","how","all","both","each","few","more","most","other",
                 "some","such","no","not","only","own","same","so","than","too","very",
                 "and","but","or","nor","if","that","this","it","its","i","he","she","they",
                 "we","you","me","him","her","us","them","my","his","our","your","their",
                 "what","which","who","whom","whose","up","about","just","also","like","one",
                 "even","get","got","much","many","well","still","really","because"}
        top_fp = [(w, c) for w, c in fp_words.most_common(50) if w not in stops][:20]
        out(f"  " + ", ".join([f"{w}({c})" for w, c in top_fp]))
    else:
        out(f"  (no false positives)")

    out(f"\n  --- Most Frequent Words in False Negatives (top 20) ---")
    if len(fn_indices) > 0:
        fn_words = Counter()
        for idx in fn_indices:
            fn_words.update(texts[idx].lower().split())
        top_fn = [(w, c) for w, c in fn_words.most_common(50) if w not in stops][:20]
        out(f"  " + ", ".join([f"{w}({c})" for w, c in top_fn]))
    else:
        out(f"  (no false negatives)")

    # ── 5. Borderline predictions ──
    out(f"\n  --- Borderline Predictions (0.45 < prob < 0.55) ---")
    borderline = (probs > 0.45) & (probs < 0.55)
    bl_count = borderline.sum()
    if bl_count > 0:
        bl_correct = ((preds == labels) & borderline).sum()
        out(f"  {bl_count} samples ({bl_count/n*100:.1f}% of test set) in the borderline zone")
        out(f"  Accuracy in borderline zone: {bl_correct/bl_count*100:.1f}%")
        out(f"  Spoiler rate in borderline zone: {labels[borderline].mean()*100:.1f}%")
    else:
        out(f"  No predictions in the borderline zone (model is very confident)")

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def cross_model_agreement(dataset_name, model_names, model_labels, texts, labels):
    """Analyze where models agree and disagree."""
    out(f"\n{'#'*80}")
    out(f"# CROSS-MODEL AGREEMENT: {dataset_name}")
    out(f"{'#'*80}")

    all_preds = {}
    for mname, mlabel in zip(model_names, model_labels):
        pf = os.path.join(PRED_DIR, f"{mname}_probs.npy")
        if not os.path.exists(pf):
            continue
        probs = np.load(pf)
        all_preds[mlabel] = (probs >= 0.5).astype(int)

    if len(all_preds) < 2:
        out("  Not enough models for agreement analysis.")
        return

    names = list(all_preds.keys())
    pred_matrix = np.column_stack([all_preds[n] for n in names])
    n = len(labels)

    # How many models agree on each sample
    agree_positive = pred_matrix.sum(axis=1)  # how many models predict positive
    n_models = len(names)

    out(f"\n  --- Agreement Distribution (out of {n_models} models) ---")
    out(f"  {'Models predicting spoiler':>30} {'Count':>8} {'% of total':>10} {'Actual spoiler %':>18}")
    out(f"  {'-'*30} {'-'*8} {'-'*10} {'-'*18}")
    for k in range(n_models + 1):
        mask = (agree_positive == k)
        if mask.sum() == 0:
            continue
        cnt = mask.sum()
        sp_pct = labels[mask].mean() * 100
        out(f"  {k}/{n_models} models                   {cnt:>8} {cnt/n*100:>9.1f}% {sp_pct:>17.1f}%")

    # Unanimous correct vs unanimous wrong
    all_positive = (agree_positive == n_models)
    all_negative = (agree_positive == 0)
    unanimous = all_positive | all_negative

    out(f"\n  Unanimous agreement: {unanimous.sum()} samples ({unanimous.sum()/n*100:.1f}%)")
    if all_positive.sum() > 0:
        unan_pos_correct = (all_positive & (labels == 1)).sum()
        out(f"  All predict spoiler: {all_positive.sum()} (correct: {unan_pos_correct}, wrong: {all_positive.sum()-unan_pos_correct})")
    if all_negative.sum() > 0:
        unan_neg_correct = (all_negative & (labels == 0)).sum()
        out(f"  All predict non-spoiler: {all_negative.sum()} (correct: {unan_neg_correct}, wrong: {all_negative.sum()-unan_neg_correct})")

    # Hardest samples: all models wrong
    all_wrong = np.all(pred_matrix != labels[:, None], axis=1)
    out(f"\n  All models wrong: {all_wrong.sum()} samples")
    if all_wrong.sum() > 0:
        wrong_indices = np.where(all_wrong)[0]
        np.random.shuffle(wrong_indices)
        out(f"  Sample universally misclassified sentences:")
        for i, idx in enumerate(wrong_indices[:8]):
            label_str = "SPOILER" if labels[idx] == 1 else "NON-SPOILER"
            text = texts[idx][:120]
            suffix = "..." if len(texts[idx]) > 120 else ""
            out(f"  {i+1}. [{label_str}] \"{text}{suffix}\"")


# ── Main ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out("="*80)
    out("  ERROR ANALYSIS — Spoiler Detection Models")
    out("="*80)

    # ── TV Tropes Movies ──
    texts_mov, labels_mov = load_movies_text()

    for mname, mlabel in [("bert_movies", "BERT — Movies"),
                          ("tfidf_movies", "TF-IDF+LogReg — Movies")]:
        pf = os.path.join(PRED_DIR, f"{mname}_probs.npy")
        if os.path.exists(pf):
            probs = np.load(pf)
            analyze_errors(mlabel, texts_mov, labels_mov, probs)

    cross_model_agreement(
        "TV Tropes Movies",
        ["bert_movies", "albert_movies", "electra_movies", "roberta_movies", "tfidf_movies"],
        ["BERT", "ALBERT", "ELECTRA", "RoBERTa", "TF-IDF"],
        texts_mov, labels_mov
    )

    # ── TV Tropes Books ──
    out("\n\nLoading TV Tropes Books text...")
    texts_books, labels_books = load_books_text()

    for mname, mlabel in [("electra_books", "ELECTRA — Books"),
                          ("tfidf_books", "TF-IDF+LogReg — Books")]:
        pf = os.path.join(PRED_DIR, f"{mname}_probs.npy")
        if os.path.exists(pf):
            probs = np.load(pf)
            analyze_errors(mlabel, texts_books, labels_books, probs)

    cross_model_agreement(
        "TV Tropes Books",
        ["roberta_books", "electra_books", "tfidf_books"],
        ["RoBERTa", "ELECTRA", "TF-IDF"],
        texts_books, labels_books
    )

    # ── Goodreads (sample for speed) ──
    out("\n\nLoading Goodreads text (this may take a moment)...")
    texts_gr, labels_gr = load_goodreads_text()

    for mname, mlabel in [("bert_goodreads", "BERT — Goodreads (single)"),
                          ("bert_goodreads_genre", "BERT — Goodreads (genre)"),
                          ("tfidf_goodreads", "TF-IDF+LogReg — Goodreads")]:
        pf = os.path.join(PRED_DIR, f"{mname}_probs.npy")
        if os.path.exists(pf):
            probs = np.load(pf)
            analyze_errors(mlabel, texts_gr, labels_gr, probs)

    cross_model_agreement(
        "Goodreads",
        ["bert_goodreads", "bert_goodreads_genre", "bert_goodreads_genrevotes",
         "roberta_goodreads", "tfidf_goodreads"],
        ["BERT(single)", "BERT(genre)", "BERT(votes)", "RoBERTa", "TF-IDF"],
        texts_gr, labels_gr
    )

    # Save
    with open(OUTPUT_FILE, "w") as f:
        f.write("\n".join(LINES))
    out(f"\n\nResults saved to {OUTPUT_FILE}")
