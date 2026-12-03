"""E3m: native-format prescription by mixed precision (msuff/mixprec.py).

    python scripts/make_jobs_e3m.py            (writes queue/e3m_q3.jsonl)

Cells: Qwen3-1.7B {viggo, gsm8k} 2-bit g128, where mu-only fails (E0b2 mu s1: 75.0 / 11.1; LoRA r64 ~86 / ~21).
A budget of linears (2 / 5 / 10 / 25% of linear weights) is re-quantized at 3-bit g64 (where mu suffices, E0),
then mu trains on every linear (lr 1e-1, seed 1, the E0b2 / E3 reference). Arms:
    probe_err   the E2 probe's damage map (err per weight); probe_meta picks the same linears here, so it is left out
    random      random linears at the same budget, mix seeds 0 and 1 at 5 / 10%
Controls: the probe 10% mixed model without training (method none), and mu lr 3e-2 at probe 10%.
ViGGO first (one worker, <=16 GB on lab5090-0).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MODEL, SEED = "q3-1.7b", 1
jobs = []


def add(task, frac, alloc, mseed=0, method="mu", lr="1e-1"):
    probe = f"probes/E2probe_{MODEL}_{task}_w2g128.json"
    arm = alloc if alloc != "random" else f"random{mseed}"
    tag = "" if method == "mu" and lr == "1e-1" else (f"_{method}" if method != "mu" else f"_lr{lr}")
    jobs.append(dict(
        id=f"E3m_{MODEL}_{task}_w2g128_{arm}_m{frac}_w3g64{tag}_s{SEED}", script="train.py",
        args=[str(a) for a in ["--model", MODEL, "--task", task, "--bits", 2, "--gs", 128, "--method", method,
                               "--seed", SEED, "--lr", lr, "--mix_frac", frac, "--mix_alloc", alloc,
                               "--mix_to", "3,64", "--mix_seed", mseed, "--mix_layers", probe]],
        after=[], needs=[probe]))


for task in ("viggo", "gsm8k"):
    for frac in ("0.05", "0.1"):
        add(task, frac, "probe_err")
        add(task, frac, "random", 0)
    add(task, "0.02", "probe_err")
    add(task, "0.25", "probe_err")
    add(task, "0.25", "random", 0)
    add(task, "0.05", "random", 1)
    add(task, "0.1", "random", 1)
    add(task, "0.02", "random", 0)
    add(task, "0.1", "probe_err", method="none")
    add(task, "0.1", "probe_err", lr="3e-2")

path = os.path.join(common.QUEUE, "e3m_q3.jsonl")
os.makedirs(common.QUEUE, exist_ok=True)
with open(path, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{path}: {len(jobs)} jobs")
