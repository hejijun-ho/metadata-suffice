"""E3: sparse code flips on top of mu, on the cells where mu alone fails (E2), allocated across layers by rule.

    python scripts/make_jobs_e3.py            (writes queue/e3_q3.jsonl)

Cells: Qwen3-1.7B {viggo, gsm8k} 2-bit g128 (mu-only ~72-75% / 9%, LoRA ~87% / 33%, references E0b2 / E0b).
Budgets: 0.01%, 0.1%, 1% of all linear weights (4 bytes per flip in the patch).
Arms (msuff/flips.py): uniform, random, grad, probe_meta, probe_err; plus the 'top' ablation at 0.1%.
mu at the tuned lr 1e-1, full training, seed 1 (matches E0b2_*_mu_s1). The 0.1% budget runs first.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MODEL, BITS, GS, SEED = "q3-1.7b", 2, 128, 1
TASKS = ("viggo", "gsm8k")
BUDGETS = ("1e-3", "1e-4", "1e-2")
ARMS = ("uniform", "random", "grad", "probe_meta", "probe_err")
jobs = []


def add(task, frac, arm):
    probe = f"probes/E2probe_{MODEL}_{task}_w{BITS}g{GS}.json"
    jobs.append(dict(
        id=f"E3_{MODEL}_{task}_w{BITS}g{GS}_{arm}_f{frac}_s{SEED}", script="train.py",
        args=[str(a) for a in ["--model", MODEL, "--task", task, "--bits", BITS, "--gs", GS, "--method", "mu",
                               "--seed", SEED, "--lr", "1e-1", "--flip_frac", frac, "--flip_alloc", arm,
                               "--flip_curv", "diag" if arm == "top" else "kfac", "--flip_layers", probe]],
        after=[], needs=[probe]))


for frac in BUDGETS:
    for task in TASKS:
        for arm in ARMS:
            add(task, frac, arm)
        if frac == "1e-3":
            add(task, frac, "top")

path = os.path.join(common.QUEUE, "e3_q3.jsonl")
os.makedirs(common.QUEUE, exist_ok=True)
with open(path, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{path}: {len(jobs)} jobs")
