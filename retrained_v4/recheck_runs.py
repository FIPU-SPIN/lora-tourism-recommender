"""Second, separate check of the four retrained answer files against the last run (independent of same_inputs.py). Read only."""
import collections, hashlib, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(os.path.dirname(H), "inference_v3/results_inference_v3/full")
rows = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]; ok = True
runs = {r["configuration"]: r for r in rows(f"{H}/results/runs.jsonl")}; old_runs = {}
for r in rows(f"{V}/runs.jsonl"): old_runs[r["configuration"]] = r
assert len(runs) == 4 and len(rows(f"{H}/results/runs.jsonl")) == 4
def test(name, x):
    global ok; ok &= bool(x); print("  PASS " if x else "  FAIL ", name)
for m, s in (("llama3.1-8b", "llama3.1"), ("llama3.2-3b", "llama3.2")):
    for k in ("lora", "ia3"):
        c = f"{m}_{k}"; print(c); new, old = rows(f"{H}/results/responses_{c}.jsonl"), rows(f"{V}/responses_{c}.jsonl"); O = {r["question_id"]: r for r in old}
        ids = [r["question_id"] for r in new]
        test("1521 lines, 1521 different question ids, same ids as last run", len(ids) == len(set(ids)) == len(old) == 1521 and set(ids) == set(O))
        test("no empty answer", not [r for r in new if not r["response"].strip()])
        test("same record ids, prompt and chat prompt for every question", all(r[f] == O[r["question_id"]][f] for r in new for f in ("record_ids", "prompt_sha256", "rendered_prompt_sha256", "prompt_tokens")))
        a, b = (json.load(open(f"{d}/settings_{c}.json")) for d in (f"{H}/results", V)); d = sorted(x for x in a.keys() | b.keys() if a.get(x) != b.get(x))
        test(f"settings differ only in {d}", d == ["adapter", "adapter_sha256"])
        done = open(f"{H}/adapters/{k}-{s}/DONE").read().split()[0]; f = hashlib.sha256(open(f"{H}/adapters/{k}-{s}/adapter_model.safetensors", "rb").read()).hexdigest()
        test(f"adapter sha256: settings = DONE = file ({done[:12]})", a["adapter_sha256"] == done == f)
        test(f"differs from the old adapter ({b['adapter_sha256'][:12]})", a["adapter_sha256"] != b["adapter_sha256"])
        x, y = runs[c], old_runs[c]; test("same inference script, versions, GPU type and end tokens", all(x[z] == y[z] for z in ("script_sha256", "versions", "gpu", "eos_token_ids")))
        lim = [r["question_id"] for r in new if r["output_tokens"] >= 1024]; test("hit_limit field agrees with the token count", lim == [r["question_id"] for r in new if r["hit_limit"]])
        print("   reached 1024 tokens:", len(lim), lim, "| last run:", sum(r["output_tokens"] >= 1024 for r in old), "| finish:", dict(collections.Counter(r.get("finish_reason", "?") for r in new)))
print("RESULT:", "ALL PASSED" if ok else "FAILED"); sys.exit(not ok)
