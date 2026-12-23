"""Intervals for Table 7: adapter records minus zero-shot records, June run. Uses the functions of the frozen table_checks.py v2.0.
In the v3 run all configurations of a question have the same records, so these differences are zero by design."""
import collections, csv, json, os, sys
import numpy as np, table_checks as T
assert T.VERSION == "2.0"; csv.field_size_limit(10**9)
kb = T.KB("chunks.npy"); prof = T.profiles("split_3_non_matching.csv"); ids = list(prof)
R = {r["User_ID"]: kb.records(r["Relevant_Information"]) for r in csv.DictReader(open("Final_results/" + T.JUNE["llama3.1-8b_zero-shot"][0], encoding="utf-8", newline=""))}
S = {q: kb.records(u["records"]) for q, u in prof.items()}; V3 = {r["question_id"]: r["record_ids"] for r in map(json.loads, open("results_inference_v3/shared_retrieval_top10.jsonl", encoding="utf-8"))}
u = {t: k for k, t in enumerate(dict.fromkeys(prof[q]["query"].strip() for q in ids))}; g = np.array([u[prof[q]["query"].strip()] for q in ids]); G = len(u)
def rows(rec):
    out = collections.defaultdict(list)
    for q in ids:
        p = prof[q]; t = {x for x, r in kb.term_re.items() if r.search(p["query"])}; P = [kb.poi[i] for i in rec[q]]; k = [x for x in P if x["rating"] is not None and x["price"] is not None]
        for n, a, b in (("Query term", bool(t) and any((x["tags"] | {x["type"]}) & t for x in P), bool(t)), ("Liked tag", any(x["tags"] & p["likes"] for x in P), 1), ("No violation", any(not T.violates(x, p) for x in P), 1),
                        ("Strict: satisfied, of records with rating and price", sum(not T.violates(x, p) for x in k), len(k))): out[n].append((float(a), float(b)))
    return {n: np.array(v) for n, v in out.items()}
W = {"q": np.random.default_rng(42).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 20000).astype(np.float32), "g": np.random.default_rng(42).multinomial(G, np.full(G, 1 / G), 20000).astype(np.float32)}
A = {"zero-shot (mpnet, 5)": rows(R), "adapters (nomic, 10)": rows(S), "first 5 of nomic": rows({q: r[:5] for q, r in S.items()}), "v3": rows(V3)}
print("| Comparison | Measure | Difference | Paired by query | Grouped by question text |\n|---|---|---|---|---|")
for x, y in (("adapters (nomic, 10)", "zero-shot (mpnet, 5)"), ("first 5 of nomic", "zero-shot (mpnet, 5)"), ("v3", "zero-shot (mpnet, 5)"), ("v3", "adapters (nomic, 10)")):
    for n in A[x]:
        f = lambda z: 100 * z[..., 0] / z[..., 1]; c = []
        for k in ("q", "g"):
            z = [W[k] @ (v if k == "q" else np.stack([np.bincount(g, v[:, i], G) for i in (0, 1)], 1)).astype(np.float32) for v in (A[x][n], A[y][n])]; c.append("%.1f to %.1f" % tuple(np.percentile(f(z[0]) - f(z[1]), [2.5, 97.5])))
        print(f"| {x} - {y} | {n} | {f(A[x][n].sum(0)) - f(A[y][n].sum(0)):+.1f} | {c[0]} | {c[1]} |")
print("\nquestions with other records or another order than in June:", sum(S[q] != V3[q] for q in ids), "| another set of records:", sum(set(S[q]) != set(V3[q]) for q in ids))
