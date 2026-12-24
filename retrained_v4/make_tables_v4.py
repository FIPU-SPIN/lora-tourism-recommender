"""Original, additional and retrained run side by side (measures of Tables 12 to 15) and 95% intervals grouped by question text.
Reads the output folders of table_checks.py v2.0. Same bootstrap as compare_runs.py: 20,000 repetitions, seed 42, percentile
interval, all queries with the same question text are drawn together. --published checks the first two runs against the paper."""
import argparse, csv, json, os, re, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); csv.field_size_limit(10**9)
ap = argparse.ArgumentParser()
for x in ("june", "v3", "v4", "split", "out"): ap.add_argument("--" + x, required=True)
ap.add_argument("--published", help="LaTeX file of the paper, only read"); a = ap.parse_args()
Q = {r["User_ID"]: r["User_Input"].strip() for r in csv.DictReader(open(a.split, encoding="utf-8", newline=""))}; ids = list(Q); N = len(ids); assert N == 1521
u = {t: k for k, t in enumerate(dict.fromkeys(Q.values()))}; g = np.array([u[Q[q]] for q in ids]); G = len(u); assert G == 430
W = np.random.default_rng(42).multinomial(G, np.full(G, 1 / G), 20000).astype(np.float32)
MODELS = {"llama3.1-8b": "Llama 3.1 8B", "llama3.2-3b": "Llama 3.2 3B"}; KIND = {"zero-shot": "zero-shot", "lora": "LoRA", "ia3": "IA3"}
name = lambda c: f"{MODELS[c.split('_')[0]]} ({KIND[c.split('_')[1]]})"; C = [f"{m}_{k}" for m in MODELS for k in KIND]
T, V = {}, {}
for n, d in (("Original", a.june), ("Additional", a.v3), ("Retrained", a.v4)):
    T[n] = json.load(open(os.path.join(d, "tables.json"), encoding="utf-8")); assert T[n]["script_version"] == "2.0"; V[n] = {}
    for r in csv.DictReader(open(os.path.join(d, "per_response.csv"), encoding="utf-8", newline="")):
        b = lambda k: float(r[k] == "True"); p = float(r["pois"])
        V[n].setdefault(r["configuration"], {})[r["question_id"]] = dict(copied=b("copied"), reached=b("reached"), unfinished=b("unfinished"), either=max(b("copied"), b("unfinished")), words=float(r["words"]),
            pois=p, none=float(p == 0), has=float(p > 0), share=float(r["in_given"]) / p if p else 0.0, ok=float(r["no_violation"]))
    assert set(V[n]) == set(C) and all(set(x) == set(ids) for x in V[n].values())
assert all(V["Retrained"][c] == V["Additional"][c] for c in C if "zero" in c), "zero-shot answers must be those of the additional run"
R = {n: T[n]["responses"] for n in T}; cnt = lambda n, c, k: f"{R[n][c][k]} ({100 * R[n][c][k] / N:.1f})"
out = []; w = out.append
def table(title, cols, cell):
    w(f"### {title}\n"); w("| Configuration | Run | " + " | ".join(cols) + " |"); w("|---" * (len(cols) + 2) + "|")
    for c in C:
        for n in (("Original", "Additional") if "zero" in c else ("Original", "Additional", "Retrained")):
            w(f"| {name(c)} | {n + (' (reused)' if 'zero' in c and n == 'Additional' else '')} | " + " | ".join(cell(n, c)) + " |")
    w("")
table("Measures of Table 12: responses out of 1521, share in percent in brackets", ["Limit of new tokens", "Copied POI records", "Reached token limit", "Unfinished", "At least one"],
      lambda n, c: [str(R[n][c]["limit"])] + [cnt(n, c, k) for k in ("copied", "reached", "unfinished", "either")])
table("Measures of Table 13: content of the responses", ["Words", "POIs named", "No POI named (%)", "Named POIs in the given records (%)", "Named POIs without violation (%)"],
      lambda n, c: [f"{R[n][c]['words']:.0f}"] + [f"{R[n][c][k]:.1f}" for k in ("pois", "no_poi", "named_in_given", "named_no_violation")])
w("### Measures of Table 14: additional and retrained run (same records, prompts and limit of 1024 new tokens)\n")
H = ["Copied POI records", "Reached token limit", "Unfinished", "No POI named (%)", "Named POIs in the given records (%)", "Named POIs without violation (%)"]
w("| Configuration | Run | " + " | ".join(H) + " |"); w("|---" * 8 + "|")
for c in C:
    for n in (("Additional",) if "zero" in c else ("Additional", "Retrained")): w(f"| {name(c)} | {n} | " + " | ".join([cnt(n, c, k) for k in ("copied", "reached", "unfinished")] + [f"{R[n][c][k]:.1f}" for k in ("no_poi", "named_in_given", "named_no_violation")]) + " |")
w("")
M = {"Copied POI records": ("copied", None), "Unfinished": ("unfinished", None), "No POI named": ("none", None), "Named POIs in the given records": ("share", "has"), "Named POIs without violation": ("ok", "pois")}
X = {"Reached token limit": ("reached", None), "At least one (copied or unfinished)": ("either", None), "Words (number)": ("words", None), "POIs named (number)": ("pois", None)}
def diff(n1, c1, n2, c2, nd, f=100):
    r = []
    for n, c in ((n1, c1), (n2, c2)):
        x = np.array([V[n][c][q][nd[0]] for q in ids]); y = np.array([V[n][c][q][nd[1]] for q in ids]) if nd[1] else np.ones(N)
        r.append((x.sum() / y.sum(), (W @ np.bincount(g, x, G).astype(np.float32)) / (W @ np.bincount(g, y, G).astype(np.float32))))
    lo, hi = np.percentile(f * (r[0][1] - r[1][1]), [2.5, 97.5]); return f * (r[0][0] - r[1][0]), lo, hi
z = lambda v, d=1: f"{v:.{d}f}".replace("-0.0", "0.0") if abs(v) < .05 and d == 1 else f"{v:.{d}f}"
def cells(t, d=1): return f"{z(t[0], d)} | {z(t[1], d)} to {z(t[2], d)}"
A = [c for c in C if "zero" not in c]; zs = lambda c: c.split("_")[0] + "_zero-shot"
w("### (a) Measures of Table 15: each adapter minus the same model without an adapter, percentage points, 95% interval grouped by question text\n")
w("In the original run the inputs and settings also differed. In the additional and retrained run only the adapter differs.\n")
w("| Configuration | Measure | Original | 95% CI | Additional | 95% CI | Retrained | 95% CI |"); w("|---" * 8 + "|"); mine = []; res = {"a": {}, "b": {}}
for c in A:
    for m, nd in M.items():
        t = [diff(n, c, n, zs(c), nd) for n in T]; res["a"][f"{c}|{m}"] = t; mine.append([cells(x) for x in t[:2]]); w(f"| {name(c)} | {m} | " + " | ".join(cells(x) for x in t) + " |")
w("\n### (b) Retrained adapter minus old adapter, identical inputs (retrained minus additional run), 95% interval grouped by question text\n")
w("| Configuration | Measure | Old adapter | Retrained adapter | Difference (pp) | 95% CI |"); w("|---" * 6 + "|")
def level(n, c, nd, f=100): return f * sum(V[n][c][q][nd[0]] for q in ids) / (sum(V[n][c][q][nd[1]] for q in ids) if nd[1] else N)
for c in A:
    for m, nd in M.items():
        t = diff("Retrained", c, "Additional", c, nd); res["b"][f"{c}|{m}"] = t; w(f"| {name(c)} | {m} | {level('Additional', c, nd):.1f} | {level('Retrained', c, nd):.1f} | {cells(t)} |")
w("\n### (c) Retrained LoRA minus retrained IA3, same model, identical inputs, 95% interval grouped by question text\n")
w("The first five measures are those of Table 15, the last four the other measures of Tables 12 and 13. Differences are in percentage points, or in numbers where stated.\n")
w("| Model | Measure | Retrained IA3 | Retrained LoRA | Difference | 95% CI |"); w("|---" * 6 + "|"); res["c"] = {}
for m in MODELS:
    for k, nd in {**M, **X}.items():
        f, d = (1, 2 if "POI" in k else 1) if "number" in k else (100, 1); t = diff("Retrained", m + "_lora", "Retrained", m + "_ia3", nd, f); res["c"][f"{m}|{k}"] = t
        w(f"| {MODELS[m]} | {k} | {level('Retrained', m + '_ia3', nd, f):.{d}f} | {level('Retrained', m + '_lora', nd, f):.{d}f} | {cells(t, d)} |")
w("\n### The other measures of Tables 12 and 13 for the retrained adapters, 95% interval grouped by question text\n")
w("| Configuration | Measure | Minus zero-shot | 95% CI | Minus old adapter | 95% CI |"); w("|---" * 6 + "|")
for c in A:
    for m, nd in X.items():
        f, d = (1, 2 if "POI" in m else 1) if "number" in m else (100, 1); w(f"| {name(c)} | {m} | {cells(diff('Retrained', c, 'Retrained', zs(c), nd, f), d)} | {cells(diff('Retrained', c, 'Additional', c, nd, f), d)} |")
w("\nThe intervals are not adjusted for multiple comparisons.")
open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); json.dump(res, open(a.out.rsplit(".", 1)[0] + ".json", "w"), indent=1)
if a.published:
    t = open(a.published, encoding="utf-8").read(); t = re.sub(r"\\textcolor\{red\}\{([^{}]*)\}", r"\1", t)
    def tab(label): i = t.index(r"\label{" + label + "}"); return [[x.strip() for x in l.rstrip("\\").split("&")] for l in t[t.index(r"\midrule", i):t.index(r"\bottomrule", i)].replace("\\midrule", "").strip().splitlines() if "&" in l]
    bad = 0
    def same(label, i, got, want):
        global bad
        if got != want: bad += 1; print("DIFFERENT", label, i, got, want)
    for i, (c, p) in enumerate(zip(C, tab("tab:outputs"), strict=True)): same("12", c, [cnt("Original", c, k) for k in ("copied", "reached", "unfinished", "either")], p[1:])
    for c, p in zip(C, tab("tab:content"), strict=True): same("13", c, [f"{R['Original'][c]['words']:.0f}"] + [f"{R['Original'][c][k]:.1f}" for k in ("pois", "no_poi", "named_in_given", "named_no_violation")], p[1:])
    for c, p in zip(C, tab("tab:rerun"), strict=True): same("14", c, [cnt("Additional", c, k) for k in ("copied", "reached", "unfinished")] + [f"{R['Additional'][c][k]:.1f}" for k in ("no_poi", "named_in_given", "named_no_violation")], p[1:])
    for i, (x, p) in enumerate(zip(mine, tab("tab:rerun_diff"), strict=True)): same("15", i, x, [f"{p[2]} | {p[3]}", f"{p[4]} | {p[5]}"])
    print("Values of Tables 12 to 15 in the paper reproduced:", "ALL" if not bad else f"{bad} rows differ")
print("written", a.out)
