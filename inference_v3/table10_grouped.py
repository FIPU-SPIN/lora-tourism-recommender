"""Table 10 on the June annotations: paired by query (as published) and grouped by question text.

By query: bootstrap over the 1521 queries. Grouped: bootstrap over the different question texts, so all
queries with the same text are drawn together. The second test on majority labels is McNemar's exact test by
query, and a sign-flip test that flips all queries with the same text together when grouped. Holm for nine tests."""
import argparse, collections, csv, math, re, sys
import numpy as np, openpyxl
csv.field_size_limit(10**9); sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--book", required=True); ap.add_argument("--reps", type=int, default=20000); a = ap.parse_args()
SH = {"8B ZS": "base_Llama-3_1-8B-Instruct", "8B LoRA": "lora-llama3.1", "8B IA3": "IA3-llama3.1", "3B ZS": "base_Llama-3_2-3B-Instruct", "3B LoRA": "lora-llama3.2", "3B IA3": "IA3-llama3.2"}
PAIRS = [("8B LoRA", "8B ZS"), ("8B IA3", "8B ZS"), ("3B LoRA", "3B ZS"), ("3B IA3", "3B ZS"), ("8B LoRA", "8B IA3"), ("3B LoRA", "3B IA3"), ("8B ZS", "3B ZS"), ("8B LoRA", "3B LoRA"), ("8B IA3", "3B IA3")]
PUB = ["3.1 [-0.1, 6.3] 0.112 0.082", "18.1 [15.3, 20.8] <0.001 <0.001", "-1.9 [-5.0, 1.3] 0.256 0.755", "19.3 [16.3, 22.2] <0.001 <0.001", "-14.9 [-17.4, -12.6] <0.001 <0.001", "-21.1 [-23.8, -18.4] <0.001 <0.001", "4.1 [1.8, 6.3] 0.004 <0.001", "9.1 [6.3, 11.8] <0.001 <0.001", "2.8 [0.8, 4.9] 0.018 0.062"]
rows = list(csv.DictReader(open(a.split, encoding="utf-8", newline=""))); order = [r["User_ID"] for r in rows]; Q = {r["User_ID"]: r["User_Input"].strip() for r in rows}; assert len(Q) == 1521
# The final workbook holds only labels, so row k belongs to question k of the test split (checked with the copied-record shares in the paper).
wb = openpyxl.load_workbook(a.book, read_only=True, data_only=True); L = {}
for c, s in SH.items():
    it = wb[s].iter_rows(values_only=True); h = list(next(it)); an = [j for j, x in enumerate(h) if x and "ovori" in str(x)]; R = [r for r in it if any(r[j] is not None for j in an)]
    assert len(an) == 3 and len(R) == 1521, (c, len(an), len(R)); L[c] = np.array([[int(float(r[j])) for j in an] for r in R]); assert np.isin(L[c], (-1, 0, 1)).all()
share = {c: (x == 1).mean(1) for c, x in L.items()}; major = {c: ((x == 1).sum(1) >= 2).astype(int) for c, x in L.items()}
texts = [Q[q] for q in order]; u = {t: k for k, t in enumerate(dict.fromkeys(texts))}; g = np.array([u[t] for t in texts]); size = np.bincount(g).astype(float); G = len(size)
print(f"queries {len(order)}, different question texts {G}, texts used once {(size == 1).sum()}, largest groups {sorted(size.astype(int), reverse=True)[:8]}; different texts ignoring case and punctuation {len({re.sub(r'[^a-z0-9]+', ' ', t.lower()).strip() for t in texts})}")
D = np.array([share[x] - share[y] for x, y in PAIRS]); M = np.array([major[x] - major[y] for x, y in PAIRS])
def boot(V, w, seed):
    rng = np.random.default_rng(seed); n = len(w); out = []
    for _ in range(a.reps // 500):
        k = rng.multinomial(n, np.full(n, 1 / n), 500).astype(float); out.append((k @ V.T) / (k @ w)[:, None])
    return 100 * np.concatenate(out)
def holm(p):
    o = np.argsort(p); r = np.empty(len(p)); m = 0
    for k, i in enumerate(o): m = max(m, min(1, (len(p) - k) * p[i])); r[i] = m
    return r
pboot = lambda b: np.minimum(1, 2 * np.minimum((b <= 0).mean(0), (b >= 0).mean(0)))
def mcnemar(m):
    b, c = int((m == 1).sum()), int((m == -1).sum()); n = b + c
    lg = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2) for k in range(min(b, c) + 1)]; return min(1.0, 2 * sum(math.exp(x) for x in lg))
b1 = boot(D, np.ones(len(order)), 42); Dg = np.stack([np.bincount(g, d, G) for d in D]); b2 = boot(Dg, size, 42); Mg = np.stack([np.bincount(g, m, G) for m in M])
rng = np.random.default_rng(43); s = rng.integers(0, 2, (a.reps, G)) * 2.0 - 1; flip = s @ Mg.T; obs = Mg.sum(1)
p1, p2 = holm(pboot(b1)), holm(pboot(b2)); q1 = holm(np.array([mcnemar(m) for m in M])); q2 = holm((1 + (np.abs(flip) >= np.abs(obs) - 1e-9).sum(0)) / (a.reps + 1))
f = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
sig = lambda p, q: ("yes" if p < .05 else "no") + "/" + ("yes" if q < .05 else "no")
print("\ncomparison | published | by query | grouped by question text | significant (bootstrap/majority test): by query, grouped")
for i, (x, y) in enumerate(PAIRS):
    d = 100 * D[i].mean(); c1, c2 = np.percentile(b1[:, i], [2.5, 97.5]), np.percentile(b2[:, i], [2.5, 97.5])
    print(f"{x} - {y} | {PUB[i]} | {d:.1f} [{c1[0]:.1f}, {c1[1]:.1f}] {f(p1[i])} {f(q1[i])} | {d:.1f} [{c2[0]:.1f}, {c2[1]:.1f}] {f(p2[i])} {f(q2[i])} | {sig(p1[i], q1[i])}, {sig(p2[i], q2[i])} | interval width x{(c2[1] - c2[0]) / (c1[1] - c1[0]):.2f}")
