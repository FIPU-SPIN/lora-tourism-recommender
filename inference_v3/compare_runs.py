"""June and v3 results side by side, and 95% intervals for adapter minus own zero-shot.
Reads the output folders of table_checks.py v2.0. Intervals: percentile bootstrap, paired by query and, second, grouped by question text."""
import argparse, csv, json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); csv.field_size_limit(10**9)
ap = argparse.ArgumentParser(); ap.add_argument("--old", required=True); ap.add_argument("--new"); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=20000); a = ap.parse_args()
Q = {r["User_ID"]: r["User_Input"].strip() for r in csv.DictReader(open(a.split, encoding="utf-8", newline=""))}; ids = list(Q)
u = {t: k for k, t in enumerate(dict.fromkeys(Q.values()))}; g = np.array([u[Q[q]] for q in ids]); G = len(u)
M = {"Copied (%)": ("copied", None), "Reached limit (%)": ("reached", None), "Unfinished (%)": ("unfinished", None), "At least one (%)": ("either", None), "Words": ("words", None), "POIs named": ("pois", None),
     "No POI named (%)": ("none", None), "Named POIs in given records (%)": ("share", "has"), "Named POIs without violation (%)": ("no_violation", "pois")}
KEY = ["copied", "reached", "unfinished", "either", "words", "pois", "no_poi", "named_in_given", "named_no_violation"]
RUN = {"June": a.old, **({"New": a.new} if a.new else {})}; T, V = {}, {}
for n, d in RUN.items():
    T[n] = json.load(open(os.path.join(d, "tables.json"), encoding="utf-8")); assert T[n]["script_version"] == "2.0"; V[n] = {}
    for r in csv.DictReader(open(os.path.join(d, "per_response.csv"), encoding="utf-8", newline="")):
        b = lambda k: float(r[k] == "True"); p = float(r["pois"])
        V[n].setdefault(r["configuration"], {})[r["question_id"]] = dict(copied=b("copied"), reached=b("reached"), unfinished=b("unfinished"), either=max(b("copied"), b("unfinished")), words=float(r["words"]), pois=p, none=float(p == 0),
                                                                         has=float(p > 0), share=float(r["in_given"]) / p if p else 0.0, no_violation=float(r["no_violation"]))
    assert all(set(x) == set(ids) for x in V[n].values()) and len(V[n]) == 6
C = list(V["June"]); val = lambda n, c, k: T[n]["responses"][c][k] * (100 / 1521 if k in KEY[:4] else 1)
out = []; w = out.append
if a.new:
    w("## Old and new values, checks v2.0\n"); w("| Configuration | " + " | ".join(M) + " |"); w("|---" * (len(M) + 1) + "|")
    for c in C: w(f"| {c} | " + " | ".join(f"{val('June', c, k):.1f} -> {val('New', c, k):.1f}" for k in KEY) + " |")
w("\n## Adapter minus own zero-shot, difference with 95% interval\n")
rng = np.random.default_rng(42); W = {"q": rng.multinomial(1521, np.full(1521, 1 / 1521), a.reps).astype(np.float32), "g": np.random.default_rng(42).multinomial(G, np.full(G, 1 / G), a.reps).astype(np.float32)}
for n in RUN:
    w(f"### {n} responses\n"); w("| Comparison | Measure | Difference | Paired by query | Grouped by question text |"); w("|---|---|---|---|---|")
    for m in ("llama3.1-8b", "llama3.2-3b"):
        for ad in ("lora", "ia3"):
            for name, (num, den) in M.items():
                f = 100 if "%" in name else 1; X = []
                for c in (f"{m}_{ad}", f"{m}_zero-shot"):
                    x = np.array([V[n][c][q][num] for q in ids]); y = np.array([V[n][c][q][den] for q in ids]) if den else np.ones(1521); X.append((x, y))
                est = f * (X[0][0].sum() / X[0][1].sum() - X[1][0].sum() / X[1][1].sum()); ci = []
                for k in ("q", "g"):
                    r = [(W[k] @ (v if k == "q" else np.bincount(g, v, G)).astype(np.float32) for v in xy) for xy in X]; (p1, d1), (p2, d2) = (tuple(z) for z in r)
                    lo, hi = np.percentile(f * (p1 / d1 - p2 / d2), [2.5, 97.5]); ci.append(f"{lo:.1f} to {hi:.1f}" if name != "POIs named" else f"{lo:.2f} to {hi:.2f}")
                i = KEY[list(M).index(name)]; assert abs(est - (val(n, f"{m}_{ad}", i) - val(n, f"{m}_zero-shot", i))) < 1e-6, (name, est)
                w(f"| {m} {ad} - zero-shot | {name} | {est:+.{2 if name == 'POIs named' else 1}f} | {ci[0]} | {ci[1]} |")
    w("")
w("## Retrieved records\n"); w("| Run | Records | Queries with a term | Query term | Liked tag | No violation | Strict: satisfied of records with rating and price | Rating missing | Price missing | Price not applicable |"); w("|---" * 10 + "|")
for n in RUN:
    for k, t in T[n]["table7"].items():
        s = T[n]["table7_strict"].get(k); w(f"| {n} | {k} | {t['queries_with_term']:.0f} | {t['query_term']:.1f} | {t['liked_tag']:.1f} | {t['no_violation']:.1f} | " + (" | ".join(f"{s[x]:.1f}" for x in ("satisfied_of_known", "rating_missing", "price_missing", "price_not_applicable")) if s else "- | - | - | -") + " |")
open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); print("\n".join(out))
