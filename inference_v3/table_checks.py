"""Automatic checks for Tables 7, 11 and 12, following Section 3.10 of the paper.

The original scripts were not available. RULES lists every rule, including those the paper leaves open.
Ratings below the minimum rating count as violations, as Section 3.10 states. The same file, with the
same rules for all configurations, is used for the June responses and for the v3 responses.
Version 2.0 is frozen: it was fixed on the June responses before it was run on any v3 response.
"""
import argparse, ast, collections, csv, json, os, random, re, sys, unicodedata
import numpy as np
from tokenizers import Tokenizer

VERSION = "2.0"
RULES = [
    ("R1", "both", "Tags stored as one string are parsed (split at ';' and ',') and count like all other tags. Missing tags count as no tags."),
    ("R2", "both", "A violation is a rating below the minimum rating, a price above the price preference (low < medium < high) or a disliked tag. A missing rating or price is not a violation. The venue file must contain ratings."),
    ("R3", "both", "Likes and dislikes are compared with the tags of a POI only, not with its type or seating fields."),
    ("R4", "T7", "Query terms: a tag or type found in the query as a whole word, ignoring case; '_' also matches a space or hyphen; no plurals or word stems."),
    ("R5", "T7", "A record matches the query if one of its tags or its type equals one of these terms."),
    ("R6", "T7", "Random reference: 5 different POIs per query; mean of 200 repetitions, seed 42 (the paper gives no seed or number of repetitions)."),
    ("R7", "T11", "Field names of a copied record must be in double quotes (also escaped quotes); spaces before the colon are allowed."),
    ("R8", "T11", "Limit reached: the saved response text, tokenized with the default Llama 3 tokenizer call, has at least as many tokens as the limit. This call adds one begin-of-text token."),
    ("R9", "T11", "Trailing markdown symbols are * _ ` # ~ and spaces. Sentence punctuation is . ! ? and the ellipsis; a colon or comma does not count."),
    ("R10", "T11", "A short list item is a last line that starts with -, *, a bullet or a number and has at most 8 words."),
    ("R11", "T12", "Words are separated by white space."),
    ("R12", "T12", "POI names are searched as whole words, ignoring capital letters but not accents. Names with fewer than 4 characters are left out. A name inside a longer name counts too, and so does text inside copied records."),
    ("R13", "T12", "Each name counts once per response. If a name belongs to two POIs, it counts as given if one of them was given, and as a violation if one of them violates a constraint."),
    ("R14", "T12", "Named POIs in the given records: share per response, then the mean over the responses that name a POI. Named POIs without violation: share of all named POIs of a configuration together."),
]
PRICE = {"low": 0, "medium": 1, "high": 2}
COPIED = re.compile(r'\{\s*\\?"type\\?"\s*:\s*[^{}]*?\\?"properties\\?"\s*:|\\?"(?:reviews|opening_hours|addr:street|outdoor_seating)\\?"\s*:')
LISTITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
csv.field_size_limit(10**9)

class KB:
    def __init__(s, path):
        s.text = [str(c) for c in np.load(path, allow_pickle=True)]
        s.poi = []
        for t in s.text:
            j = json.loads(t); p = j["properties"]; g = p.get("tags")
            g = re.split(r"[;,]", g) if isinstance(g, str) else (g or [])
            s.poi.append(dict(name=p["name"], type=j["type"], tags={x.strip() for x in g if x.strip()}, rating=p.get("rating"), price=p.get("price"), has_price_field="price" in p))
        if not any(p["rating"] is not None for p in s.poi): sys.exit(f"{path} contains no ratings. Use the original venue data.")
        s.pos = {t: i for i, t in reversed(list(enumerate(s.text)))}
        s.names = collections.defaultdict(list)
        for i, p in enumerate(s.poi):
            n = p["name"].strip().lower()
            if len(n) >= 4: s.names[n].append(i)
        s.name_re = {n: re.compile(r"(?<!\w)" + re.escape(n) + r"(?!\w)") for n in s.names}
        terms = {t for p in s.poi for t in p["tags"] | {p["type"]}}
        s.term_re = {t: re.compile(r"(?<!\w)" + "[ _-]".join(map(re.escape, t.split("_"))) + r"(?!\w)", re.I) for t in terms}
    def records(s, block):
        out = []
        for l in block.split("\n"):
            l = re.sub(r"^(?:•|\d+\.)\s+", "", l)
            if l.strip(): out.append(s.pos[l])
        return out

def profiles(split):
    P = {}
    for r in csv.DictReader(open(split, encoding="utf-8", newline="")):
        P[r["User_ID"]] = dict(query=r["User_Input"], likes=set(ast.literal_eval(r["User_Likes"] or "[]")), dislikes=set(ast.literal_eval(r["User_Dislikes"] or "[]")),
                               price=r["User_Price_Preference"], rating=float(r["User_Min_Rating"]), records=r["Relevant_Information"])
    return P

def violates(poi, u):
    return bool((poi["rating"] is not None and poi["rating"] < u["rating"]) or
                (poi["price"] in PRICE and u["price"] in PRICE and PRICE[poi["price"]] > PRICE[u["price"]]) or (poi["tags"] & u["dislikes"]))

# ---------- Table 7 ----------
def table7(kb, prof, recs):
    hit = like = clean = n_term = 0; terms_of = {}
    for q, ids in recs.items():
        u = prof[q]
        if u["query"] not in terms_of: terms_of[u["query"]] = {t for t, r in kb.term_re.items() if r.search(u["query"])}
        T, R = terms_of[u["query"]], [kb.poi[i] for i in ids]
        if T:
            n_term += 1; hit += any((p["tags"] | {p["type"]}) & T for p in R)
        like += any(p["tags"] & u["likes"] for p in R); clean += any(not violates(p, u) for p in R)
    n = len(recs)
    return dict(queries=n, queries_with_term=n_term, query_term=100 * hit / n_term, liked_tag=100 * like / n, no_violation=100 * clean / n)

def strict7(kb, prof, recs):
    """Additional stricter measure, not part of the original Table 7. price_not_applicable: the POI type has no price field (all POIs that do not serve food)."""
    c = collections.Counter(); any_ok = 0
    for q, ids in recs.items():
        ok = False
        for i in ids:
            p, u = kb.poi[i], prof[q]; known = p["rating"] is not None and p["price"] is not None
            c["records"] += 1; c["no_rating"] += p["rating"] is None; c["no_price_field"] += not p["has_price_field"]; c["no_price"] += p["has_price_field"] and p["price"] is None
            v = violates(p, u); c["known"] += known; c["known_ok"] += known and not v; c["known_bad"] += known and v
            c["missing_bad"] += (not known) and v; c["missing_unclear"] += (not known) and not v
            ok |= known and not v
        any_ok += ok
    n = c["records"]; pc = lambda x: 100 * x / n
    return dict(satisfied_of_known=100 * c["known_ok"] / max(c["known"], 1), all_records_known_satisfied=pc(c["known_ok"]), all_records_known_violated=pc(c["known_bad"]),
                missing_value_but_violated=pc(c["missing_bad"]), missing_value_unclear=pc(c["missing_unclear"]), rating_missing=pc(c["no_rating"]), price_missing=pc(c["no_price"]), price_not_applicable=pc(c["no_price_field"]),
                queries_with_a_known_satisfying_record=100 * any_ok / len(recs))

# ---------- Tables 11 and 12 ----------
def ends_ok(text):
    t = text.rstrip().rstrip("*_`#~ \t\n")
    if not t: return False
    c = t[-1]
    if c in ".!?…)]}\"'”’»": return True
    if unicodedata.category(c) in ("So", "Sk") or c in "\ufe0f\u200d": return True
    last = text.strip().split("\n")[-1]
    return bool(LISTITEM.match(last)) and len(LISTITEM.sub("", last).split()) <= 8

def per_response(kb, u, given, text, tokens, limit):
    copied = bool(COPIED.search(text)); reached = tokens >= limit; unfinished = reached or not ends_ok(text); low = text.lower()
    names = [n for n in kb.names if n in low and kb.name_re[n].search(low)]
    in_given = sum(any(i in given for i in kb.names[n]) for n in names); ok = sum(not any(violates(kb.poi[i], u) for i in kb.names[n]) for n in names)
    return dict(tokens=tokens, copied=copied, reached=reached, unfinished=unfinished, words=len(text.split()), pois=len(names), in_given=in_given, no_violation=ok, names="|".join(sorted(names)))

def summary(R):
    n = len(R); s = lambda k: sum(r[k] for r in R); p = max(s("pois"), 1)
    return dict(responses=n, copied=s("copied"), reached=s("reached"), unfinished=s("unfinished"), either=sum(r["copied"] or r["unfinished"] for r in R),
                words=s("words") / n, pois=s("pois") / n, no_poi=100 * sum(r["pois"] == 0 for r in R) / n, named_in_given=100 * sum(r["in_given"] / r["pois"] for r in R if r["pois"]) / max(sum(r["pois"] > 0 for r in R), 1), named_no_violation=100 * s("no_violation") / p)

JUNE = {"llama3.1-8b_zero-shot": ("base_eval_results_meta-llama_Meta-Llama-3_1-8B-Instruct_20260606_121612.csv", 300), "llama3.1-8b_lora": ("adapter_eval_rows_lora-llama3.1_20260608_064007.csv", 220),
        "llama3.1-8b_ia3": ("adapter_eval_rows_ia3-llama3.1_20260630_182904.csv", 220), "llama3.2-3b_zero-shot": ("base_eval_results_meta-llama_Llama-3_2-3B-Instruct_20260606_175106.csv", 300),
        "llama3.2-3b_lora": ("adapter_eval_rows_lora-llama3.2_20260608_064007.csv", 220), "llama3.2-3b_ia3": ("adapter_eval_rows_ia3-llama3.2_20260630_182904.csv", 220)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="folder with chunks.npy, split_3_non_matching.csv and Final_results")
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--v3-dir", help="v3 responses; without it the June responses are checked"); ap.add_argument("--v3-retrieval"); ap.add_argument("--v3-limit", type=int, default=1024)
    a = ap.parse_args(); kb = KB(os.path.join(a.project, "chunks.npy")); prof = profiles(os.path.join(a.project, "split_3_non_matching.csv"))
    t = json.load(open(a.tokenizer, encoding="utf-8")); t["truncation"] = t["padding"] = None  # the saved adapter tokenizer keeps the 512-token cut from training
    tok = Tokenizer.from_str(json.dumps(t)); assert tok.truncation is None and tok.padding is None
    res = {"script_version": VERSION, "table7": {}, "table7_strict": {}, "responses": {}}; stored = {q: kb.records(u["records"]) for q, u in prof.items()}; D = {}
    if a.v3_dir:
        new = {r["question_id"]: r["record_ids"] for r in map(json.loads, open(a.v3_retrieval, encoding="utf-8"))}; sets = {"v3_top10": new}
        for c in JUNE:
            R = [json.loads(l) for l in open(os.path.join(a.v3_dir, f"responses_{c}.jsonl"), encoding="utf-8")]
            D[c] = ([(r["question_id"], r["response"]) for r in R], new, a.v3_limit)
    else:
        zs = None
        for c, (f, lim) in JUNE.items():
            R = list(csv.DictReader(open(os.path.join(a.project, "Final_results", f), encoding="utf-8", newline=""))); b = "LLM_Response" in R[0]
            g = {r["User_ID"]: kb.records(r["Relevant_Information"]) for r in R} if b else stored
            if b: assert zs in (None, g), "the two zero-shot runs got different records"; zs = g
            D[c] = ([(r["User_ID" if b else "user_id"], r["LLM_Response" if b else "generated_response"]) for r in R], g, lim)
        sets = {"zero-shot (mpnet, 5)": zs, "first 5 of nomic": {q: r[:5] for q, r in stored.items()}, "adapters (nomic, 10)": stored}
    for k, r in sets.items(): res["table7"][k] = {**table7(kb, prof, r), "different_pois": len({i for x in r.values() for i in x}), "most_frequent_poi": collections.Counter(i for x in r.values() for i in x).most_common(1)[0][1]}; res["table7_strict"][k] = strict7(kb, prof, r)
    rng = random.Random(42); X = [table7(kb, prof, {q: rng.sample(range(len(kb.poi)), 5) for q in prof}) for _ in range(200)]
    res["table7"]["random (5)"] = {k: float(np.mean([x[k] for x in X])) for k in X[0]}; res["table7"]["random (5)"]["range_of_single_draws"] = {k: [min(x[k] for x in X), max(x[k] for x in X)] for k in ("query_term", "liked_tag", "no_violation")}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "per_response.csv"), "w", encoding="utf-8", newline="") as f:
        w = None
        for c, (R, g, lim) in D.items():
            n = [len(e.ids) for e in tok.encode_batch([t for _, t in R], add_special_tokens=True)]
            rows = [per_response(kb, prof[q], set(g[q]), t, k, lim) for (q, t), k in zip(R, n)]; res["responses"][c] = {**summary(rows), "limit": lim}
            for (q, _), r in zip(R, rows):
                r = {"configuration": c, "question_id": q, **r}
                if w is None: w = csv.DictWriter(f, r); w.writeheader()
                w.writerow(r)
    json.dump(res, open(os.path.join(a.out, "tables.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=None, ensure_ascii=False))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
