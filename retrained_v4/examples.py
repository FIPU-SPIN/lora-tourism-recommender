"""Training and validation examples for the retrained adapters (v4).

System text, user template and record format come from build_prompts.py, the file that built the
test prompts. The chat template is applied exactly as in run_inference_v3.py (same tokenizer
revision, same fixed date). Only the reference answer and the end-of-turn token count in the loss.
"""
import csv, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(1, PROJECT)
from build_prompts import SYSTEM_PROMPT, user_prompt

csv.field_size_limit(10**9)
MODELS = {"llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", "llama3.1"),
          "llama3.2-3b": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95", "llama3.2")}
DATE_STRING = "26 Jul 2024"  # same fixed date as run_inference_v3.py
END_OF_TURN = "<|eot_id|>"
MAX_LENGTH = 16384           # safety limit; an example that reaches it stops the job, nothing is ever cut
FILES = {"train": ("split_1_both1_2609.csv", 2609), "validation": ("split_2_both1_870.csv", 870)}

def read_rows(name):
    path, n = FILES[name]
    rows = list(csv.DictReader(open(os.path.join(PROJECT, path), encoding="utf-8", newline="")))
    assert len(rows) == len({r["User_ID"] for r in rows}) == n, (path, len(rows))
    return rows

def stored_records(row):
    """The 10 stored records, without their numbers."""
    texts = []
    for k, line in enumerate(row["Relevant_Information"].split("\n"), 1):
        m = re.match(r"(\d+)\. (.*)$", line, re.S)
        assert m and int(m.group(1)) == k, f"question {row['User_ID']}: unexpected record line {k}"
        texts.append(m.group(2))
    assert len(texts) == 10, f"question {row['User_ID']}: {len(texts)} records"
    return texts

def messages(row):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(row, stored_records(row))}]

def prompt_text(tok, row):
    return tok.apply_chat_template(messages(row), add_generation_prompt=True, tokenize=False, date_string=DATE_STRING)

def encode(tok, row):
    """Prompt tokens exactly as at test time, then the answer and the end-of-turn token."""
    p = tok(prompt_text(tok, row), add_special_tokens=False, truncation=False)["input_ids"]
    a = tok(row["LLM_Response"] + END_OF_TURN, add_special_tokens=False, truncation=False)["input_ids"]
    assert len(p) + len(a) < MAX_LENGTH, f"question {row['User_ID']}: {len(p) + len(a)} tokens"
    return {"input_ids": p + a, "attention_mask": [1] * (len(p) + len(a)), "labels": [-100] * len(p) + a}
