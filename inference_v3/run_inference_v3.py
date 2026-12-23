"""Inference run v3: one configuration, shared prompts, identical settings, resumable.

Used for zero-shot, LoRA and IA3 alike. The only difference between configurations is the
base model and whether an adapter is loaded. Existing responses are kept; a restart
continues with the missing questions and refuses to continue if any setting changed.
"""
import argparse, hashlib, json, os, platform, socket, sys, time
import torch, transformers, peft, bitsandbytes, accelerate
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

L31 = ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")
L32 = ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95")
CONFIGS = {
    "llama3.1-8b_zero-shot": (L31, None), "llama3.1-8b_lora": (L31, "lora-llama3.1"), "llama3.1-8b_ia3": (L31, "ia3-llama3.1"),
    "llama3.2-3b_zero-shot": (L32, None), "llama3.2-3b_lora": (L32, "lora-llama3.2"), "llama3.2-3b_ia3": (L32, "ia3-llama3.2"),
}
MAX_NEW_TOKENS = 1024
DATE_STRING = "26 Jul 2024"  # fixed: the Llama 3.2 template would otherwise insert the day of the run

def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def load_done(path):
    """Reads finished responses; cuts off an incomplete last line left by a killed job."""
    done, good = set(), 0
    if os.path.exists(path):
        with open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                q = json.loads(line)["question_id"]
                assert q not in done, f"duplicate response for {q}"
                done.add(q); good += len(line)
        if good != os.path.getsize(path):
            with open(path, "r+b") as f:
                f.truncate(good)
    return done

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--shared-dir", default="results_inference_v3")
    ap.add_argument("--adapters-dir", default="adapters_results/ollama/adapters")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ids-file")
    ap.add_argument("--stop-after-minutes", type=float)
    a = ap.parse_args()
    t_start = time.time()
    (model_id, revision), adapter = CONFIGS[a.config]
    adapter_dir = os.path.join(a.adapters_dir, adapter) if adapter else None
    prompts_file = os.path.join(a.shared_dir, "shared_prompts.jsonl")
    prompts = [json.loads(l) for l in open(prompts_file, encoding="utf-8")]
    if a.ids_file:
        want = set(json.load(open(a.ids_file)))
        prompts = [p for p in prompts if p["question_id"] in want]
        assert len(prompts) == len(want)

    settings = {
        "configuration": a.config, "base_model": model_id, "base_model_revision": revision, "adapter": adapter_dir,
        "adapter_sha256": file_sha(os.path.join(adapter_dir, "adapter_model.safetensors")) if adapter else None,
        "prompts_sha256": file_sha(prompts_file), "backend": "transformers generate()", "quantization": "4-bit NF4, double quantization",
        "compute_dtype": "bfloat16", "non_quantized_layers_dtype": "bfloat16", "autocast": "bfloat16", "attention": "sdpa",
        "decoding": "greedy (do_sample=False, num_beams=1)", "seed": "not used (greedy)", "max_new_tokens": MAX_NEW_TOKENS,
        "batch_size": 1, "chat_template_date": DATE_STRING,
    }
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"responses_{a.config}.jsonl")
    sfile = os.path.join(a.out_dir, f"settings_{a.config}.json")
    if os.path.exists(sfile):
        old = json.load(open(sfile))
        if old != settings:
            sys.exit(f"Settings differ from the earlier run in {sfile}: { {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v} }")
    else:
        json.dump(settings, open(sfile, "w"), indent=2)
    done = load_done(out)
    todo = [p for p in prompts if p["question_id"] not in done]
    print(f"[{a.config}] {len(prompts)} questions, {len(done)} already done, {len(todo)} to do", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, quantization_config=bnb, dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    ctx = model.config.max_position_embeddings
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    def encode(p):
        msgs = [{"role": "system", "content": p["system_prompt"]}, {"role": "user", "content": p["user_prompt"]}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, date_string=DATE_STRING)
        enc = tok(text, return_tensors="pt", add_special_tokens=False, truncation=False)
        assert p["user_prompt"].strip() in text, "prompt changed by the chat template"
        assert enc["input_ids"].shape[-1] + MAX_NEW_TOKENS <= ctx, "prompt does not fit into the context"
        return text, enc.to(0)

    info = {"configuration": a.config, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "job": os.environ.get("PBS_JOBID"),
            "gpu": torch.cuda.get_device_name(0), "script_sha256": file_sha(os.path.abspath(__file__)), "context_limit": ctx, "eos_token_ids": sorted(eos),
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
                         "peft": peft.__version__, "bitsandbytes": bitsandbytes.__version__, "accelerate": accelerate.__version__}}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if adapter:  # the adapter must change the model's output
            enc = encode(prompts[0])[1]
            on = model(**enc).logits[0, -1].float()
            with model.disable_adapter():
                off = model(**enc).logits[0, -1].float()
            info["adapter_check"] = {"active_adapters": list(model.active_adapters), "max_abs_logit_change": float((on - off).abs().max())}
            assert info["adapter_check"]["max_abs_logit_change"] > 0, "adapter has no effect"
        info["load_seconds"] = round(time.time() - t_start, 1)
        print(json.dumps(info), flush=True)
        n = 0
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            for p in todo:
                if a.stop_after_minutes and time.time() - t_start > a.stop_after_minutes * 60:
                    print("time budget reached; restart to continue", flush=True); break
                text, enc = encode(p)
                n_in = enc["input_ids"].shape[-1]
                t = time.time()
                ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1, temperature=None, top_p=None,
                                     pad_token_id=tok.eos_token_id)[0][n_in:].tolist()
                stopped = ids[-1] in eos
                f.write(json.dumps({
                    "configuration": a.config, "question_id": p["question_id"], "record_ids": p["record_ids"], "prompt_sha256": p["prompt_sha256"],
                    "rendered_prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "response": tok.decode(ids, skip_special_tokens=True).strip(),
                    "prompt_tokens": n_in, "output_tokens": len(ids) - stopped, "hit_limit": not stopped and len(ids) >= MAX_NEW_TOKENS,
                    "finish_reason": "stop" if stopped else "length", "prompt_truncated": False, "seconds": round(time.time() - t, 2)}, ensure_ascii=False) + "\n")
                f.flush(); os.fsync(f.fileno())
                n += 1
                if n % 25 == 0 or n == len(todo):
                    print(f"[{a.config}] {len(done) + n}/{len(prompts)}  {(time.time() - t_start) / 60:.1f} min", flush=True)
    info.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), new_responses=n, peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    with open(os.path.join(a.out_dir, "runs.jsonl"), "a") as f:
        f.write(json.dumps(info) + "\n")

if __name__ == "__main__":
    main()
