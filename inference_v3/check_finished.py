"""Independent check of finished v3 configurations against the shared files and 3B zero-shot. Reads only; recomputes instead of trusting stored flags.
Usage: check_finished.py <configuration> [<configuration> ...]"""
import collections, hashlib, json, re, sys
from transformers import AutoTokenizer
D = "results_inference_v3/"; CONF = sys.argv[1:]; REF = "llama3.2-3b_zero-shot"
load = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()
src = open("run_inference_v3.py", encoding="utf-8").read()
DATE = re.search(r'DATE_STRING = "([^"]+)"', src).group(1)
MODEL = {k: re.search(n + r' = \("([^"]+)", "([^"]+)"\)', src).groups() for k, n in (("llama3.1-8b", "L31"), ("llama3.2-3b", "L32"))}
P = {p["question_id"]: p for p in load(D + "shared_prompts.jsonl")}; S = {s["question_id"]: s for s in load(D + "shared_retrieval_top10.jsonl")}
q = list(S); ref = {r["question_id"]: r for r in load(f"{D}full/responses_{REF}.jsonl")}; approved = json.load(open(f"{D}test20/settings_{REF}.json")); own = {"configuration", "base_model", "base_model_revision", "adapter", "adapter_sha256"}
runs = load(D + "full/runs.jsonl"); ok_all = True
for c in CONF:
    L = load(f"{D}full/responses_{c}.jsonl"); R = {r["question_id"]: r for r in L}; m = c.split("_")[0]; mid, rev = MODEL[m]; res = {}
    res["1 1521 unique question ids, none missing or unknown"] = len(L) == len(R) == 1521 and set(R) == set(S)
    res["1 no empty response"] = all(r["response"].strip() for r in L)
    t = collections.defaultdict(list)
    for r in L: t[r["response"].strip()].append(r["question_id"])
    g = [v for v in t.values() if len(v) > 1]
    res["2 record ids and order = shared retrieval"] = all(R[i]["record_ids"] == S[i]["record_ids"] for i in q)
    res["2 prompt text = shared prompt = " + REF] = all(R[i]["prompt_sha256"] == P[i]["prompt_sha256"] == ref[i]["prompt_sha256"] for i in q)
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True)
    text = [tok.apply_chat_template([{"role": "system", "content": P[i]["system_prompt"]}, {"role": "user", "content": P[i]["user_prompt"]}], add_generation_prompt=True, tokenize=False, date_string=DATE) for i in q]
    n = [len(x) for x in tok(text, add_special_tokens=False, truncation=False)["input_ids"]]
    res["3 no truncated prompt (rebuilt full prompt: same hash and token count)"] = all(sha(x) == R[i]["rendered_prompt_sha256"] and k == R[i]["prompt_tokens"] for x, k, i in zip(text, n, q))
    s = json.load(open(f"{D}full/settings_{c}.json")); run = [x for x in runs if x["configuration"] == c]
    res["5 settings = approved (4-bit NF4, bfloat16, greedy, 1024)"] = {k: v for k, v in s.items() if k not in own} == {k: v for k, v in approved.items() if k not in own} and (s["base_model"], s["base_model_revision"]) == (mid, rev) and s["max_new_tokens"] == 1024
    res["5 same script as the approved test"] = {x["script_sha256"] for x in run} == {sha(src)} == {x["script_sha256"] for x in load(D + "test20/runs.jsonl")}
    print("\n" + c)
    for k, v in res.items(): print("  PASS " if v else "  FAIL ", k); ok_all &= v
    lim = [r["question_id"] for r in L if r["hit_limit"]]
    print(f"  4 at 1024 tokens: {len(lim)} {lim[:60]}; longest {max(r['output_tokens'] for r in L)}, mean {sum(r['output_tokens'] for r in L) / len(L):.1f}; longest prompt {max(n)}")
    print(f"  identical text: {len(g)} groups, {sum(map(len, g))} responses, same question and records in {sum(len({(S[i]['question'], tuple(S[i]['record_ids'])) for i in v}) == 1 for v in g)} groups; runs {len(run)}, peak GPU GiB {[x['peak_gpu_gib'] for x in run]}")
print("\nRESULT:", "ALL PASSED" if ok_all else "SOMETHING FAILED")
