"""Checks a folder of v3 responses: completeness, identical inputs, limits, adapter effect, time estimate."""
import argparse, collections, glob, itertools, json, os, statistics as st, sys
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--shared-dir", required=True); ap.add_argument("--ids-file")
ap.add_argument("--total", type=int, default=1521); ap.add_argument("--examples", type=int, default=0)
a = ap.parse_args()
C = [f"{m}_{k}" for m in ("llama3.1-8b", "llama3.2-3b") for k in ("zero-shot", "lora", "ia3")]
P = {p["question_id"]: p for p in map(json.loads, open(os.path.join(a.shared_dir, "shared_prompts.jsonl"), encoding="utf-8"))}
ids = json.load(open(a.ids_file)) if a.ids_file else list(P)
R, bad = {}, []
def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok: bad.append(name)
for c in C:
    f = os.path.join(a.dir, f"responses_{c}.jsonl")
    L = [json.loads(l) for l in open(f, encoding="utf-8")] if os.path.exists(f) else []
    n = collections.Counter(r["question_id"] for r in L)
    check(f"{c}: {len(L)} responses, none missing or duplicated", set(n) == set(ids) and max(n.values(), default=0) == 1 and all(r["configuration"] == c for r in L))
    R[c] = {r["question_id"]: r for r in L}
have = [q for q in ids if all(q in R[c] for c in C)]
check("record ids identical in all six and equal to the shared file", all(R[c][q]["record_ids"] == P[q]["record_ids"] for c in C for q in R[c]))
check("prompt hash identical in all six and equal to the shared file", all(R[c][q]["prompt_sha256"] == P[q]["prompt_sha256"] for c in C for q in R[c]))
for m in ("llama3.1-8b", "llama3.2-3b"):
    T = [R[f"{m}_{k}"] for k in ("zero-shot", "lora", "ia3")]
    check(f"{m}: full chat prompt and its length identical in all three", all(len({(t[q]["rendered_prompt_sha256"], t[q]["prompt_tokens"]) for t in T}) == 1 for q in have))
check("no prompt truncated", not any(r["prompt_truncated"] for c in C for r in R[c].values()))
check("no empty response", all(r["response"] for c in C for r in R[c].values()))
S = {c: json.load(open(os.path.join(a.dir, f"settings_{c}.json"))) for c in C if os.path.exists(os.path.join(a.dir, f"settings_{c}.json"))}
own = {"configuration", "base_model", "base_model_revision", "adapter", "adapter_sha256"}
check("all other settings identical in all six", len(S) == 6 and len({json.dumps({k: v for k, v in s.items() if k not in own}, sort_keys=True) for s in S.values()}) == 1)
print("\nconfiguration            n  prompt tok max  output tok mean/max  hit limit  = zero-shot  s/response  est. GPU h for all")
tot = 0
for c in C:
    L = list(R[c].values())
    if not L: continue
    z = R[c.rsplit("_", 1)[0] + "_zero-shot"]
    same = sum(r["response"] == z[q]["response"] for q, r in R[c].items() if q in z) if "zero" not in c else "-"
    h = st.mean(r["seconds"] for r in L) * a.total / 3600; tot += h
    print(f"{c:24}{len(L):3}  {max(r['prompt_tokens'] for r in L):14}  {st.mean(r['output_tokens'] for r in L):13.0f}/{max(r['output_tokens'] for r in L):<5}  {sum(r['hit_limit'] for r in L):9}  {same!s:>11}  {st.mean(r['seconds'] for r in L):10.1f}  {h:8.1f}")
    if "zero" not in c: check(f"{c}: adapter changes the output", isinstance(same, int) and same < len(L))
print(f"estimated total: {tot:.1f} GPU hours for {a.total} questions x 6")
f = os.path.join(a.dir, "runs.jsonl")
for i in map(json.loads, open(f)) if os.path.exists(f) else []: print(i["configuration"], i["gpu"], i.get("adapter_check"), "load s", i["load_seconds"], "peak GiB", i["peak_gpu_gib"])
for c in C if a.examples else []:
    for q in have[:a.examples]: print(f"\n### {c} | question {q}: {P[q]['user_prompt'].split('User question: ')[1].splitlines()[0]}\n[{R[c][q]['output_tokens']} tokens, {R[c][q]['finish_reason']}]\n{R[c][q]['response']}")
print("\nRESULT:", "ALL CHECKS PASSED" if not bad else f"{len(bad)} FAILED: {bad}")
sys.exit(bool(bad))
