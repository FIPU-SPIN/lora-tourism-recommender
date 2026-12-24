"""Runs before the model is loaded in an inference job. Exit code 1 unless the new adapter is complete and really new."""
import argparse, glob, hashlib, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True, help="for example lora-llama3.1"); ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--old", default="adapters_results/ollama/adapters"); ap.add_argument("--settings", help="after the run: settings file that must contain the same sha256")
a = ap.parse_args()
OLD = {"ia3-llama3.1": "c0797004e5b46b4e34a70761aa07ce8b188863f4b83ae70f7b3b1fb7e228181a", "ia3-llama3.2": "eed7a4386c8db191d201fe523432d4e61787704450053e26a5151752b0e51b87",
       "lora-llama3.1": "65351c31ca3533eb32aa4d4a11fa9e43534ec49af000ebef97add51ebd34da23", "lora-llama3.2": "0b6d28cb47958cd88fd99fd2059b9b3cfc35972e4676873d8c57d01c194c0b6d"}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
d = os.path.realpath(os.path.join(a.root, "adapters", a.adapter)); w = os.path.join(d, "adapter_model.safetensors"); done = os.path.join(d, "DONE")
def stop(m): print("ADAPTER CHECK FAILED:", m, flush=True); sys.exit(1)
if a.adapter not in OLD: stop(f"unknown adapter {a.adapter}")
if not d.startswith(os.path.realpath(a.root) + os.sep) or "retrained_v4" not in d.split(os.sep): stop(f"{d} is not in retrained_v4")
if not os.path.exists(done): stop(f"{done} is missing")
if not os.path.exists(w): stop(f"{w} is missing")
want, have = open(done).read().split()[0], sha(w)
if want != have: stop(f"sha256 {have} does not match DONE {want}")
old = set(OLD.values()) | {sha(p) for p in glob.glob(os.path.join(a.old, "*", "adapter_model.safetensors"))}
if have in old: stop("this is an old adapter")
if a.settings:
    s = json.load(open(a.settings))
    if s["adapter_sha256"] != have or os.path.realpath(s["adapter"]) != d: stop(f"{a.settings} names another adapter")
print(f"ADAPTER CHECK OK: {w} sha256 {have}; differs from {len(old)} old adapters", flush=True)
