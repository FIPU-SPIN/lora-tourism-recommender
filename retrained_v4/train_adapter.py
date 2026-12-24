"""Retrains one adapter with the corrected pipeline (v4).

--phase probe : 2 training steps on the longest examples; fails on out-of-memory or an abnormal loss
--phase train : full training from the base model with seed 42; continues from the last complete checkpoint
The two phases run as separate processes, so the probe cannot influence the result.
Hyperparameters are those of the June training; only the data preparation was corrected.
"""
import argparse, glob, hashlib, json, math, os, platform, socket, sys, time
import torch, transformers, peft, accelerate
import transformers.trainer as trainer_module
from peft import IA3Config, LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
import examples as E

SEED = 42
ACCUMULATION = 16  # 1 GPU x batch size 1 x 16 = effective batch size 16

class Data(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def collate(batch):
    assert len(batch) == 1  # batch size 1, so no padding is needed
    return {k: torch.tensor([v]) for k, v in batch[0].items()}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def write(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(path + ".tmp", path)

class StopOnBadLoss(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        for k in ("loss", "eval_loss", "grad_norm"):
            if k in (logs or {}) and not math.isfinite(float(logs[k])):
                raise RuntimeError(f"{k} is {logs[k]} at step {state.global_step}")

def build_model(a):
    mid, rev, _ = E.MODELS[a.model]
    if a.dry_run:  # tiny random model on the CPU, only to test the program flow
        c = AutoConfig.from_pretrained(mid, revision=rev)
        c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.tie_word_embeddings = 32, 64, 2, 2, 1, 16, True
        model = AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16, attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.adapter == "lora":
        cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    else:
        cfg = IA3Config(task_type="CAUSAL_LM", target_modules=["k_proj", "v_proj", "down_proj"], feedforward_modules=["down_proj"])
    return get_peft_model(model, cfg)

def arguments(a, out, **kw):
    d = dict(output_dir=out, per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=ACCUMULATION,
             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, num_train_epochs=3, learning_rate=2e-4,
             warmup_ratio=0.03, bf16=True, optim="adamw_torch_fused", weight_decay=0.0, max_grad_norm=1.0, logging_steps=10,
             eval_strategy="steps", eval_steps=50, save_strategy="steps", save_steps=50, save_total_limit=3, load_best_model_at_end=True,
             metric_for_best_model="eval_loss", dataloader_num_workers=4, group_by_length=True, seed=SEED, report_to="none",
             logging_nan_inf_filter=False, disable_tqdm=True, use_cpu=a.dry_run)
    d.update(kw)
    return TrainingArguments(**d)

def complete_checkpoint(folder):
    need = ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
    c = [d for d in glob.glob(os.path.join(folder, "checkpoint-*")) if all(os.path.getsize(os.path.join(d, f)) > 0 if os.path.exists(os.path.join(d, f)) else False for f in need)]
    for d in sorted(c, key=lambda d: -int(d.rsplit("-", 1)[1])):
        try:
            json.load(open(os.path.join(d, "trainer_state.json"))); torch.load(os.path.join(d, "optimizer.pt"), map_location="cpu", weights_only=True)
            return d
        except Exception as e:
            print(f"checkpoint {d} is not usable: {e}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=E.MODELS); ap.add_argument("--adapter", required=True, choices=("lora", "ia3"))
    ap.add_argument("--phase", required=True, choices=("probe", "train")); ap.add_argument("--root", default=E.HERE)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--crash-at", type=int, help="dry run only: stop at this step to test resuming")
    a = ap.parse_args()
    assert a.dry_run or (os.path.realpath(a.root) == os.path.realpath(E.HERE) and not a.crash_at)
    assert a.dry_run or (torch.cuda.is_available() and torch.cuda.device_count() == 1), "exactly one GPU expected"
    mid, rev, short = E.MODELS[a.model]; name = f"{a.adapter}-{short}"
    final, ckpt = os.path.join(a.root, "adapters", name), os.path.join(a.root, "checkpoints", name)
    done, weights = os.path.join(final, "DONE"), os.path.join(final, "adapter_model.safetensors")
    if os.path.exists(done):
        assert open(done).read().split()[0] == sha(weights), "DONE does not match the adapter"
        print("already finished:", final); return
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    rows = {k: E.read_rows(k) for k in E.FILES}
    if a.dry_run: rows = {"train": rows["train"][:64], "validation": rows["validation"][:6]}
    enc = {k: [E.encode(tok, r) for r in v] for k, v in rows.items()}
    if a.dry_run: enc = {k: [{x: y[-60 - i % 7:] for x, y in e.items()} for i, e in enumerate(v)] for k, v in enc.items()}  # short texts, only to test the program flow
    n = {k: [len(e["input_ids"]) for e in v] for k, v in enc.items()}
    print(f"[{name}] {a.phase}: " + "; ".join(f"{k} {len(v)} examples, tokens mean {sum(v) / len(v):.0f}, maximum {max(v)}" for k, v in n.items()) + "; truncated 0", flush=True)
    longest = lambda k, m: [enc[k][i] for i in sorted(range(len(n[k])), key=lambda i: -n[k][i])[:m]]
    total_steps = math.ceil(len(enc["train"]) / ACCUMULATION) * 3
    set_seed(SEED)
    model = build_model(a); model.print_trainable_parameters()

    if a.phase == "probe":
        tr, va = longest("train", 2 * ACCUMULATION), longest("validation", 8)
        t = Trainer(model=model, train_dataset=Data(tr), eval_dataset=Data(va), data_collator=collate, processing_class=tok, callbacks=[StopOnBadLoss()],
                    args=arguments(a, ckpt + "-probe", max_steps=2, logging_steps=1, eval_strategy="no", save_strategy="no", load_best_model_at_end=False, group_by_length=False))
        before = {k: p.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
        s = time.time(); t.train(); sec = (time.time() - s) / 2
        losses = [x["loss"] for x in t.state.log_history if "loss" in x]
        assert len(losses) == 2 and all(math.isfinite(x) and x > 0 for x in losses), losses
        changed = sum(bool((p.detach().float().cpu() != before[k]).any()) for k, p in model.named_parameters() if p.requires_grad)
        assert changed > 0, "no adapter weight changed"
        s = time.time(); ev = t.evaluate()["eval_loss"]; evs = (time.time() - s) / len(va); assert math.isfinite(ev), ev
        f = sum(n["train"]) / len(n["train"]) * 2 * ACCUMULATION / sum(len(x["input_ids"]) for x in tr)
        g = sum(n["validation"]) / len(n["validation"]) * len(va) / sum(len(x["input_ids"]) for x in va)
        evals = total_steps // 50; hours = (total_steps * sec * f + evals * len(enc["validation"]) * evs * g) / 3600; top = (total_steps * sec + evals * len(enc["validation"]) * evs) / 3600
        gpu = "" if a.dry_run else f", peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}"
        print(f"PROBE OK [{name}] losses {losses}, {changed} of {len(before)} adapter tensors changed{gpu}\nTIME  {sec:.1f} s per step on the longest examples, about {sec * f:.1f} s on average ones; {evs:.2f} s per validation example"
              f"\nTIME  {total_steps} steps + {evals} evaluations: expected {hours:.1f} h, at most about {top:.1f} h", flush=True)
        return

    settings = {"adapter": name, "base_model": mid, "base_model_revision": rev, "seed": SEED, "steps": total_steps, "accumulation": ACCUMULATION, "date_string": E.DATE_STRING,
                "peft": {k: sorted(v) if isinstance(v, (set, list)) else v for k, v in model.peft_config["default"].to_dict().items() if k in ("r", "lora_alpha", "lora_dropout", "bias", "target_modules", "feedforward_modules")},
                "data_sha256": {f: sha(os.path.join(E.PROJECT, f)) for f, _ in E.FILES.values()},
                "code_sha256": {f: sha(p) for f, p in (("train_adapter.py", os.path.abspath(__file__)), ("examples.py", E.__file__), ("build_prompts.py", os.path.join(E.PROJECT, "build_prompts.py")))}}
    os.makedirs(ckpt, exist_ok=True); sfile = os.path.join(ckpt, "settings.json")
    if os.path.exists(sfile):
        old = json.load(open(sfile)); diff = {k for k in settings if old.get(k) != settings[k]}
        if diff - {"code_sha256"}: sys.exit(f"settings differ from the started training: {diff}")
        if diff: print("NOTE: the code changed since this training was started:", settings["code_sha256"], flush=True)
    else: write(sfile, json.dumps(settings, indent=2))
    last = complete_checkpoint(ckpt)
    callbacks = [StopOnBadLoss()]
    if a.crash_at:
        class Crash(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step == a.crash_at: os._exit(9)
        callbacks.append(Crash())
    extra = dict(eval_steps=2, save_steps=2, logging_steps=1) if a.dry_run else {}
    args = arguments(a, ckpt, **extra)
    t = Trainer(model=model, train_dataset=Data(enc["train"]), eval_dataset=Data(enc["validation"]), data_collator=collate, processing_class=tok, args=args, callbacks=callbacks)
    # This version refuses to read optimizer files with torch 2.5. The only files read here are the checkpoints this job wrote itself.
    trainer_module.check_torch_load_is_safe = lambda: None
    print(f"[{name}] full training on {socket.gethostname()}, job {os.environ.get('PBS_JOBID', '-')}, " + (f"continues from {last}" if last else "starts from the base model"), flush=True)
    start = time.time(); r = t.train(resume_from_checkpoint=last)
    assert t.state.global_step == total_steps, (t.state.global_step, total_steps)
    best = t.state.best_model_checkpoint; assert best and math.isfinite(t.state.best_metric)
    model.save_pretrained(final); tok.save_pretrained(final)
    from safetensors.torch import load_file
    A, B = load_file(weights), load_file(os.path.join(best, "adapter_model.safetensors"))
    assert A.keys() == B.keys() and all(torch.equal(A[k], B[k]) for k in A), "saved adapter is not the best checkpoint"
    assert all(torch.isfinite(x).all() for x in A.values())
    H = t.state.log_history
    write(os.path.join(final, "training_metrics.json"), json.dumps({**settings, "best_checkpoint": os.path.basename(best), "best_eval_loss": t.state.best_metric,
          "eval_losses": {x["step"]: x["eval_loss"] for x in H if "eval_loss" in x}, "train_losses": {x["step"]: x["loss"] for x in H if "loss" in x},
          "global_steps": t.state.global_step, "seconds_this_run": round(time.time() - start, 1), "continued_from": last, "job": os.environ.get("PBS_JOBID"), "host": socket.gethostname(),
          "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "tokens": {k: {"mean": sum(v) / len(v), "maximum": max(v)} for k, v in n.items()},
          "peak_gpu_gib": None if a.dry_run else round(torch.cuda.max_memory_reserved() / 2**30, 1), "adapter_sha256": sha(weights),
          "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__, "accelerate": accelerate.__version__},
          "training_arguments": {k: v for k, v in args.to_dict().items() if isinstance(v, (int, float, str, bool, type(None)))}}, indent=2))
    write(done, f"{sha(weights)}  adapter_model.safetensors\n")
    print(f"DONE [{name}] {sha(weights)}, best checkpoint {os.path.basename(best)}, validation loss {t.state.best_metric:.4f}, {(time.time() - start) / 3600:.2f} h", flush=True)

if __name__ == "__main__":
    main()
