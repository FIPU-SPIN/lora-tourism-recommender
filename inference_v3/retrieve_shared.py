"""Shared retrieval for inference run v3.

Embeds every test question with nomic-embed-text through Ollama (raw question text,
no task prefix, because the index was built on raw chunk text), searches the existing
FAISS index and stores the top 10 records once. All six configurations read this file.
The formatting is identical to format_retrieved_chunks() in rerank_search.py.
"""
import argparse, csv, hashlib, json, os, platform, time
import numpy as np, faiss, ollama

csv.field_size_limit(10**9)
sha = lambda b: hashlib.sha256(b).hexdigest()
ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--model", default="nomic-embed-text:latest")
ap.add_argument("--top-k", type=int, default=10)
a = ap.parse_args()
P = lambda f: os.path.join(a.project, f)
out = os.path.join(a.out_dir, "shared_retrieval_top10.jsonl")
if os.path.exists(out):
    raise SystemExit(f"{out} already exists; refusing to overwrite")
os.makedirs(a.out_dir, exist_ok=True)

index = faiss.read_index(P("faiss_index.bin"))
chunks = [str(c) for c in np.load(P("chunks.npy"), allow_pickle=True)]
assert index.ntotal == len(chunks) == 321 and index.d == 768
assert index.metric_type == faiss.METRIC_INNER_PRODUCT
V = index.reconstruct_n(0, index.ntotal)
assert np.allclose(np.linalg.norm(V, axis=1), 1, atol=1e-4), "index vectors are not unit length"

def embed(texts):
    E = []
    for i in range(0, len(texts), 32):
        E += ollama.embed(model=a.model, input=texts[i:i + 32])["embeddings"]
    return np.asarray(E, dtype=np.float32)

# the index must be reproduced by the same model on raw chunk text
C = embed(chunks)
cos = (C * V).sum(1) / np.linalg.norm(C, axis=1)
print("index check: cosine(re-embedded chunk, stored vector) min=%.6f mean=%.6f" % (cos.min(), cos.mean()))

rows = list(csv.DictReader(open(P("split_3_non_matching.csv"), encoding="utf-8", newline="")))
qs = sorted({r["User_Input"] for r in rows})
Q = embed(qs)
print("query vector norms: min=%.6f max=%.6f" % (np.linalg.norm(Q, axis=1).min(), np.linalg.norm(Q, axis=1).max()))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
S, I = index.search(Q, a.top_k)
hit = {q: (I[i].tolist(), S[i].tolist()) for i, q in enumerate(qs)}

same = same_set = 0
diff = []
with open(out + ".tmp", "w", encoding="utf-8", newline="\n") as f:
    for n, r in enumerate(rows):
        ids, sc = hit[r["User_Input"]]
        block = "\n".join(f"{k}. {chunks[j]}" for k, j in enumerate(ids, 1))
        old = r["Relevant_Information"]
        same += block == old
        if block != old:
            s = sorted(chunks[j] for j in ids) == sorted(l.split(". ", 1)[1] for l in old.split("\n"))
            same_set += s
            diff.append((r["User_ID"], r["User_Input"], s))
        f.write(json.dumps({"row": n, "question_id": r["User_ID"], "question": r["User_Input"],
                            "record_ids": ids, "scores": [round(x, 6) for x in sc],
                            "record_texts": [chunks[j] for j in ids]}, ensure_ascii=False) + "\n")
os.replace(out + ".tmp", out)
meta = {"embedding_model": a.model, "ollama_server": os.environ.get("OLLAMA_HOST"),
        "model_digest": next((m.digest for m in ollama.list().models if m.model == a.model), "NOT FOUND"),
        "prefix": "none (raw text, as in the index)", "normalization": "L2, unit length (as in the index)",
        "index": "faiss_index.bin (IndexFlatIP, 321 x 768)", "top_k": a.top_k, "rows": len(rows),
        "unique_questions": len(qs), "sha256": {k: sha(open(p, "rb").read()) for k, p in
        {"faiss_index.bin": P("faiss_index.bin"), "chunks.npy": P("chunks.npy"),
         "split_3_non_matching.csv": P("split_3_non_matching.csv"), "shared_retrieval_top10.jsonl": out}.items()},
        "index_check_min_cosine": float(cos.min()), "identical_to_stored_records": same,
        "same_records_other_order": same_set, "different_records": len(diff) - same_set,
        "faiss": faiss.__version__, "numpy": np.__version__, "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(meta, open(os.path.join(a.out_dir, "shared_retrieval_meta.json"), "w", encoding="utf-8"), indent=2)
print(json.dumps(meta, indent=1))
print("rows that differ from the stored records:", len(diff), "| distinct questions:", len({d[1] for d in diff}))
for d in list({d[1]: d for d in diff}.values())[:12]: print("  ", d)
