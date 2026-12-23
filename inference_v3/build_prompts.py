"""Builds the one prompt file that all six configurations read (inference run v3).

System prompt and user template are copied from eval_adapters_non_matching.py at commit
4e12a9f (template the adapters got at test time). The records come from
shared_retrieval_top10.jsonl, as the numbered list "1. {json}\n2. {json}...".
"""
import argparse, ast, csv, hashlib, json, os

csv.field_size_limit(10**9)
SYSTEM_PROMPT = (
    "You are an intelligent tourism assistant. You recommend personalized activities to tourists based on:\n"
    "1. The user's interests and preferences (as defined in their profile).\n"
    "2. Their current intent or question (described in the user input).\n"
    "3. Relevant local information retrieved via semantic search (provided as bullet points).\n"
    "Your response should be personalized, context-aware, and practical.\n"
    "If there are strong user preferences, make sure to respect them.\n"
    "Respond in a friendly and informative tone. Your output should be a short and clear activity recommendation, "
    "followed by a brief explanation if needed."
)
sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()

def listish(v):
    v = (v or "").strip()
    return [str(x) for x in ast.literal_eval(v)] if v else []

def user_prompt(r, texts):
    likes, dislikes = listish(r["User_Likes"]), listish(r["User_Dislikes"])
    summary = (f"Name: {r['User_Name']}\nTravel style: {r['User_Travel_Style']}\nPersona: {r['User_Persona']}\n"
               f"Likes: {', '.join(likes) or 'none specified'}\nDislikes: {', '.join(dislikes) or 'none specified'}\n"
               f"Price preference: {r['User_Price_Preference']}\nMinimum rating: {r['User_Min_Rating']}")
    block = "\n".join(f"{k}. {t}" for k, t in enumerate(texts, 1)).strip()
    return f"User profile:\n{summary}\n\nUser question: {r['User_Input']}\n\nRetrieved local information:\n{block}"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    out = os.path.join(a.dir, "shared_prompts.jsonl")
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists; refusing to overwrite")
    rows = list(csv.DictReader(open(a.split, encoding="utf-8", newline="")))
    ret = [json.loads(l) for l in open(os.path.join(a.dir, "shared_retrieval_top10.jsonl"), encoding="utf-8")]
    assert len(rows) == len(ret) == len({r["question_id"] for r in ret}) == 1521
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r, s in zip(rows, ret):
            assert r["User_ID"] == s["question_id"] and len(set(s["record_ids"])) == 10
            u = user_prompt(r, s["record_texts"])
            f.write(json.dumps({"question_id": s["question_id"], "record_ids": s["record_ids"], "system_prompt": SYSTEM_PROMPT,
                                "user_prompt": u, "prompt_sha256": sha(SYSTEM_PROMPT + "\n\n" + u)}, ensure_ascii=False) + "\n")
    ids = [ret[i]["question_id"] for i in range(0, 1521, 76)][:20]
    json.dump(ids, open(os.path.join(a.dir, "test20_question_ids.json"), "w"))
    print("prompts written:", len(ret), "| test ids:", ids)
