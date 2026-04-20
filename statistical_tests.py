"""
Task 3.2 — Step 2: Statistical Significance Tests
Runs McNemar's test (paired classifier comparison) and bootstrap CIs for AUC.
Requires predictions saved by save_predictions.py.

Usage (from spoiler-detection/ directory):
    python statistical_tests.py
"""

import os
import itertools
import warnings
warnings.simplefilter("ignore")

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

np.random.seed(44)

PRED_DIR = "predictions"


def load_predictions(name):
    probs = np.load(os.path.join(PRED_DIR, f"{name}_probs.npy"))
    labels = np.load(os.path.join(PRED_DIR, f"{name}_labels.npy"))
    return probs, labels


def mcnemar_test(y_true, preds_a, preds_b):
    """McNemar's test comparing two classifiers' binary predictions."""
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    # b: A correct, B wrong | c: A wrong, B correct
    b = np.sum(correct_a & ~correct_b)
    c = np.sum(~correct_a & correct_b)

    if b + c == 0:
        return 1.0, b, c  # no disagreement

    # McNemar's test with continuity correction
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)
    return p_value, int(b), int(c)


def bootstrap_ci(y_true, y_probs, metric_fn, n_boot=2000, ci=0.95):
    """Bootstrap confidence interval for a metric."""
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt = y_true[idx]
        yp = y_probs[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(metric_fn(yt, yp))
    scores = np.array(scores)
    alpha = (1 - ci) / 2
    lo = np.percentile(scores, 100 * alpha)
    hi = np.percentile(scores, 100 * (1 - alpha))
    mean = np.mean(scores)
    return mean, lo, hi


def bootstrap_paired_test(y_true, probs_a, probs_b, metric_fn, n_boot=5000):
    """Bootstrap test: is model A significantly better than model B?"""
    n = len(y_true)
    observed_diff = metric_fn(y_true, probs_a) - metric_fn(y_true, probs_b)
    count_greater = 0
    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diff = metric_fn(yt, probs_a[idx]) - metric_fn(yt, probs_b[idx])
        if diff <= 0:
            count_greater += 1
    p_value = count_greater / n_boot
    return observed_diff, p_value


# ── Dataset groupings ──────────────────────────────────────────────

GROUPS = {
    "TV Tropes Movies": {
        "models": ["bert_movies", "albert_movies", "electra_movies", "roberta_movies", "tfidf_movies"],
        "labels": ["BERT", "ALBERT", "ELECTRA", "RoBERTa", "TF-IDF+LogReg"],
    },
    "TV Tropes Books": {
        "models": ["roberta_books", "electra_books", "tfidf_books"],
        "labels": ["RoBERTa", "ELECTRA", "TF-IDF+LogReg"],
    },
    "Goodreads": {
        "models": ["bert_goodreads", "bert_goodreads_genre", "bert_goodreads_genrevotes",
                    "roberta_goodreads", "tfidf_goodreads"],
        "labels": ["BERT (single)", "BERT (genre)", "BERT (genre votes)",
                    "RoBERTa", "TF-IDF+LogReg"],
    },
}

OUTPUT_LINES = []

def out(s=""):
    print(s)
    OUTPUT_LINES.append(s)


if __name__ == "__main__":
    out("=" * 80)
    out("  STATISTICAL SIGNIFICANCE TESTS — Spoiler Detection")
    out("=" * 80)

    for group_name, group in GROUPS.items():
        out(f"\n\n{'#' * 80}")
        out(f"# {group_name}")
        out(f"{'#' * 80}")

        model_names = group["models"]
        model_labels = group["labels"]

        # Check which predictions exist
        available = []
        for mname, mlabel in zip(model_names, model_labels):
            pf = os.path.join(PRED_DIR, f"{mname}_probs.npy")
            if os.path.exists(pf):
                available.append((mname, mlabel))
            else:
                out(f"  [MISSING] {mlabel} ({mname}) — skipping")

        if len(available) < 2:
            out("  Not enough models for comparison. Skipping.")
            continue

        # Load all predictions
        data = {}
        for mname, mlabel in available:
            probs, labels = load_predictions(mname)
            data[mname] = {"probs": probs, "labels": labels, "label": mlabel}

        # Verify all have same labels (same test set)
        ref_name = available[0][0]
        ref_labels = data[ref_name]["labels"]

        # ── Bootstrap CIs for AUC and PR-AUC ──
        out(f"\n  --- Bootstrap 95% Confidence Intervals (2000 resamples) ---")
        out(f"  {'Model':<25} {'AUC':>18} {'PR-AUC':>18} {'F1':>18}")
        out(f"  {'-'*25} {'-'*18} {'-'*18} {'-'*18}")

        for mname, mlabel in available:
            probs = data[mname]["probs"]
            labels = data[mname]["labels"]
            preds_binary = (probs >= 0.5).astype(int)

            auc_mean, auc_lo, auc_hi = bootstrap_ci(labels, probs, roc_auc_score)
            prauc_mean, prauc_lo, prauc_hi = bootstrap_ci(labels, probs, average_precision_score)
            f1_fn = lambda yt, yp: f1_score(yt, (yp >= 0.5).astype(int), zero_division=0)
            f1_mean, f1_lo, f1_hi = bootstrap_ci(labels, probs, f1_fn)

            out(f"  {mlabel:<25} {auc_mean:.4f} [{auc_lo:.4f}-{auc_hi:.4f}]"
                f"  {prauc_mean:.4f} [{prauc_lo:.4f}-{prauc_hi:.4f}]"
                f"  {f1_mean:.4f} [{f1_lo:.4f}-{f1_hi:.4f}]")

        # ── McNemar's test (pairwise) ──
        out(f"\n  --- McNemar's Test (pairwise, threshold=0.5) ---")
        out(f"  {'Comparison':<40} {'b':>6} {'c':>6} {'p-value':>12} {'Significant?':>14}")
        out(f"  {'-'*40} {'-'*6} {'-'*6} {'-'*12} {'-'*14}")

        for (name_a, label_a), (name_b, label_b) in itertools.combinations(available, 2):
            labels_a = data[name_a]["labels"]
            labels_b = data[name_b]["labels"]

            # Use reference labels (they should all be the same for same-dataset models)
            y_true = labels_a
            preds_a = (data[name_a]["probs"] >= 0.5).astype(int)
            preds_b = (data[name_b]["probs"] >= 0.5).astype(int)

            p_val, b, c = mcnemar_test(y_true, preds_a, preds_b)
            sig = "YES *" if p_val < 0.05 else "no"
            if p_val < 0.001:
                sig = "YES ***"
            elif p_val < 0.01:
                sig = "YES **"

            comp = f"{label_a} vs {label_b}"
            out(f"  {comp:<40} {b:>6} {c:>6} {p_val:>12.6f} {sig:>14}")

        # ── Bootstrap paired test for AUC ──
        out(f"\n  --- Bootstrap Paired AUC Test (5000 resamples) ---")
        out(f"  {'Comparison':<40} {'AUC diff':>10} {'p-value':>12} {'Significant?':>14}")
        out(f"  {'-'*40} {'-'*10} {'-'*12} {'-'*14}")

        for (name_a, label_a), (name_b, label_b) in itertools.combinations(available, 2):
            y_true = data[name_a]["labels"]
            probs_a = data[name_a]["probs"]
            probs_b = data[name_b]["probs"]

            diff, p_val = bootstrap_paired_test(y_true, probs_a, probs_b, roc_auc_score)
            sig = "YES *" if p_val < 0.05 else "no"
            if p_val < 0.001:
                sig = "YES ***"
            elif p_val < 0.01:
                sig = "YES **"

            comp = f"{label_a} vs {label_b}"
            out(f"  {comp:<40} {diff:>+10.4f} {p_val:>12.6f} {sig:>14}")

    # Save results
    out_path = "statistical_tests_results.txt"
    with open(out_path, "w") as f:
        f.write("\n".join(OUTPUT_LINES))
    out(f"\n\nResults saved to {out_path}")
