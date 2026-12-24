"""Step 1: checks before submitting. No GPU. Exit code 1 if anything fails."""
import json, os, statistics as st, sys
import numpy as np
from transformers import AutoTokenizer
import examples as E

P = lambda f: os.path.join(E.PROJECT, f)
rows = {k: E.read_rows(k) for k in E.FILES}
test = [json.loads(l) for l in open(P("results_inference_v3/shared_prompts.jsonl"), encoding="utf-8")]
import csv
test_rows = {r["User_ID"]: r for r in csv.DictReader(open(P("split_3_non_matching.csv"), encoding="utf-8", newline=""))}
retr = {r["question_id"]: r for r in map(json.loads, open(P("results_inference_v3/shared_retrieval_top10.jsonl"), encoding="utf-8"))}
src = open(P("run_inference_v3.py"), encoding="utf-8").read()
ok = True
def res(name, good, extra=""):
    global ok; ok &= bool(good); print(("PASS  " if good else "FAIL  ") + name + (f": {extra}" if extra else ""), flush=True)

ids = {k: {r["User_ID"] for r in v} for k, v in rows.items()}; T = {t["question_id"] for t in test}
res("test ids = 1521 ids of split_3", len(T) == 1521 and T == set(test_rows))
res("no test question id in training or validation", not T & (ids["train"] | ids["validation"]), f"shared ids {len(T & (ids['train'] | ids['validation']))}; training/validation shared {len(ids['train'] & ids['validation'])}")
q = {k: {r["User_Input"].strip().lower() for r in v} for k, v in rows.items()}; tq = [r["User_Input"].strip().lower() for r in test_rows.values()]; seen = q["train"] | q["validation"]
print(f"NOTE  same question text (other user profile) also in training/validation: {len(set(tq) & seen)} of {len(set(tq))} test texts, {sum(x in seen for x in tq)} of 1521 test rows")
chunks = {str(c) for c in np.load(P("chunks.npy"), allow_pickle=True)}
rec = {k: [E.stored_records(r) for r in v] for k, v in rows.items()}
res("every row has 10 stored records, all in the record list", all(len(x) == 10 and set(x) <= chunks for v in rec.values() for x in v))
print(f"NOTE  rows with a record text that appears twice: {sum(len(set(x)) < 10 for v in rec.values() for x in v)} (the record list itself contains one record twice)")
res("record block is unchanged by reading and numbering it again", all("\n".join(f"{i}. {t}" for i, t in enumerate(x, 1)) == r["Relevant_Information"] for k in rows for x, r in zip(rec[k], rows[k])))
res("reference answers are not empty and have no outer spaces", all(r["LLM_Response"] and r["LLM_Response"] == r["LLM_Response"].strip() for v in rows.values() for r in v))
res("same functions rebuild all 1521 test prompts exactly", all(E.SYSTEM_PROMPT == t["system_prompt"] and E.user_prompt(test_rows[t["question_id"]], retr[t["question_id"]]["record_texts"]) == t["user_prompt"] for t in test))
res("fixed date and model revisions = run_inference_v3.py", f'DATE_STRING = "{E.DATE_STRING}"' in src and all(f'("{m}", "{v}")' in src for m, v, _ in E.MODELS.values()))
ref = {m: {r["question_id"]: r for r in map(json.loads, open(P(f"results_inference_v3/full/responses_{m}_zero-shot.jsonl"), encoding="utf-8"))} for m in E.MODELS}
import hashlib
for m, (mid, rev, _) in E.MODELS.items():
    print(f"\n== {m} ({mid} @ {rev[:8]})")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True); eot = tok.convert_tokens_to_ids(E.END_OF_TURN)
    # the chat-template call used here gives the hashes recorded by the last inference run
    bad = 0
    for t in test:
        x = tok.apply_chat_template([{"role": "system", "content": t["system_prompt"]}, {"role": "user", "content": t["user_prompt"]}], add_generation_prompt=True, tokenize=False, date_string=E.DATE_STRING)
        r = ref[m][t["question_id"]]; bad += hashlib.sha256(x.encode()).hexdigest() != r["rendered_prompt_sha256"]
    res("chat template gives the prompts recorded in the last run", bad == 0, f"{1521 - bad} of 1521")
    enc = {k: [E.encode(tok, r) for r in v] for k, v in rows.items()}
    for k in rows:
        n = [len(e["input_ids"]) for e in enc[k]]; a = [sum(x != -100 for x in e["labels"]) for e in enc[k]]
        res(f"{k}: 0 truncated", max(n) < E.MAX_LENGTH, f"tokens mean {st.mean(n):.0f}, maximum {max(n)}, limit {E.MAX_LENGTH}; answer mean {st.mean(a):.0f}, maximum {max(a)}")
        print(f"      share of examples over the old limit of 512 tokens: {sum(x > 512 for x in n) / len(n):.1%}")
        joint = sum(tok(tok.apply_chat_template(E.messages(r) + [{"role": "assistant", "content": r["LLM_Response"]}], tokenize=False, date_string=E.DATE_STRING), add_special_tokens=False)["input_ids"] == e["input_ids"] for r, e in zip(rows[k], enc[k]))
        res(f"{k}: tokens = tokens of the complete chat template", joint == len(rows[k]), f"{joint} of {len(rows[k])}")
        good = sum(tok.decode([x for x in e["labels"] if x != -100], clean_up_tokenization_spaces=False) == r["LLM_Response"] + E.END_OF_TURN and e["labels"][-1] == eot and (e["labels"].count(eot) == 1) for r, e in zip(rows[k], enc[k]))
        res(f"{k}: loss tokens decode to exactly the answer + {E.END_OF_TURN}", good == len(rows[k]), f"{good} of {len(rows[k])}")
    for i in (0, 1304, 2608):
        e, r = enc["train"][i], rows["train"][i]; d = tok.decode([x for x in e["labels"] if x != -100], clean_up_tokenization_spaces=False)
        print(f"  example question {r['User_ID']}: {len(e['input_ids'])} tokens, {sum(x != -100 for x in e['labels'])} in the loss, exact {d == r['LLM_Response'] + E.END_OF_TURN}\n    last prompt tokens (no loss): {tok.decode([t for t, y in zip(e['input_ids'], e['labels']) if y == -100][-6:])!r}\n    loss starts: {d[:110]!r}\n    loss ends:   {d[-90:]!r}")
print("\nRESULT:", "ALL PASSED" if ok else "SOMETHING FAILED"); sys.exit(not ok)
