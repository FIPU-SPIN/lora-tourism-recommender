"""Tables 8, 9 and 11 from the labels of the three annotators.

Run in the main folder:  python annotations/label_tables.py
The one missing label (question 2710, Llama 3.2 3B (LoRA), annotator 1) is counted as 1, as in the paper."""
import csv, os
import numpy as np

LABELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_labels.csv")
CATEGORIES = np.array([-1, 0, 1])
REPLICATES, SEED = 20000, 42

data = {}
for r in csv.DictReader(open(LABELS, encoding="utf-8", newline="")):
    data.setdefault(r["configuration"], []).append([int(r[f"annotator_{i}"] or 1) for i in (1, 2, 3)])
data = {c: np.array(x) for c, x in data.items()}


def kappa(p_observed, p):
    chance = (p ** 2).sum(-1)
    return (p_observed - chance) / (1 - chance)


def agreement(x):
    counts = (x[:, :, None] == CATEGORIES).sum(1)          # queries x categories
    n_queries, n = x.shape
    observed = ((counts ** 2).sum(1) - n) / (n * (n - 1))  # agreement for each query
    p = counts.sum(0) / x.size
    p_bar = observed.mean()
    # bootstrap over the queries for the confidence interval of kappa
    w = np.random.default_rng(SEED).multinomial(n_queries, np.full(n_queries, 1 / n_queries), REPLICATES)
    low, high = np.percentile(kappa(w @ observed / n_queries, w @ counts / x.size), [2.5, 97.5])
    # Gwet's AC1
    chance = (p * (1 - p)).sum() / (len(p) - 1)
    ac1 = (p_bar - chance) / (1 - chance)
    # Krippendorff's alpha for ordinal data
    pairs = (counts.T @ counts - np.diag(counts.sum(0))) / (n - 1)
    total = counts.sum(0)
    middle = np.cumsum(total) - total / 2
    distance = (middle[:, None] - middle[None, :]) ** 2
    expected = (np.outer(total, total) - np.diag(total)) / (total.sum() - 1)
    alpha = 1 - (pairs * distance).sum() / (expected * distance).sum()
    return kappa(p_bar, p), low, high, p_bar, (p ** 2).sum(), ac1, alpha


print("Table 8: configuration | kappa | 95% CI | observed agreement | chance agreement | AC1 | alpha")
for c, x in data.items():
    k, low, high, p_bar, p_e, ac1, alpha = agreement(x)
    print(f"{c} | {k:.3f} | {low:.3f}--{high:.3f} | {p_bar:.3f} | {p_e:.3f} | {ac1:.3f} | {alpha:.3f}")

print("\nTable 9: configuration | label 1 | label 0 | label -1 (number of ratings, percent)")
for c, x in data.items():
    print(c, *(f"{(x == v).sum()} ({100 * (x == v).mean():.1f})" for v in (1, 0, -1)), sep=" | ")

print("\nTable 11: configuration | annotator 1 | annotator 2 | annotator 3 (percent of label 1)")
for c, x in data.items():
    print(c, *(f"{v:.1f}" for v in 100 * (x == 1).mean(0)), sep=" | ")
