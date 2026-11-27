"""Write the E0 + E1 job queues (one queue per model family = per host).

    python scripts/make_jobs.py --family qwen3  > (writes queue/q3.jsonl)
    python scripts/make_jobs.py --family qwen25 > (writes queue/q25.jsonl)

Order inside a queue = priority: prep -> quantize -> untrained baselines + probe -> E0 prior-protocol replication
-> (qwen3 only) dev-combo LR sweep -> select_lr -> E0 fair comparison -> E1 base-vs-instruct / 8-bit / FP16.

E0  (RQ1 premise; plan §05)  models {instruct} x tasks {viggo, gsm8k} x bits {3, 4} x seeds {0, 1, 2}
    mugrid : mu-only exactly as in the reproduction (mu in grid steps, Adam 1e-3 constant, val-selected)
    mu     : mu-only, bit-independent unit (ref4), tuned lr, cosine
    peqa   : scale-only (PEQA), tuned lr
    lora   : GPTQ + 16-bit LoRA r64 (runtime reference), tuned lr
E1  (H1)  base models x bits {3, 4, 8, 16} x {mu, lora}  (+ mugrid at 3/4) ; instruct x bits {8, 16} x {mu, lora}
LR sweep: dev combo = Qwen3-1.7B ViGGO 3/4-bit, seed 0; one lr per method chosen by mean best val CE.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--family", required=True, choices=["qwen3", "qwen25"])
ap.add_argument("--name", default=None)
A = ap.parse_args()

FAM = {"qwen3": ("q3-1.7b", "q3-1.7b-base"), "qwen25": ("q25-1.5b", "q25-1.5b-base")}[A.family]
INST, BASE = FAM
SEEDS = (0, 1, 2)
TASKS = ("viggo", "gsm8k")
SWEEP = {"mu": ["3e-4", "1e-3", "3e-3", "1e-2"], "peqa": ["1e-4", "3e-4", "1e-3", "3e-3"],
         "lora": ["5e-5", "1e-4", "2e-4", "5e-4"]}
LR_FILE = "runs/_lr_choice.json"
jobs = []


def add(id_, script="train.py", args=(), after=(), needs=()):
    jobs.append(dict(id=id_, script=script, args=[str(a) for a in args], after=list(after), needs=list(needs)))
    return id_


prep = add(f"prep_{A.family}", "prep.py", ["--models", INST, BASE, "--tasks", *TASKS, "--c4"])
quant = {}
for m in FAM:
    for b in (4, 3, 8):
        quant[(m, b)] = add(f"quant_{m}_w{b}", "quantize.py", ["--model", m, "--bits", b], after=[prep])


def qdep(m, b):
    return [quant[(m, b)]] if b < 16 else [prep]


def train(id_, m, t, b, method, seed, lr, extra=()):
    needs = [LR_FILE] if lr == "auto" else []
    return add(id_, "train.py", ["--model", m, "--task", t, "--bits", b, "--method", method, "--seed", seed,
                                 "--lr", lr, *extra], after=qdep(m, b), needs=needs)


# untrained quantized models: accuracy, failure categories, prior probe (E2 raw material)
for m in FAM:
    for t in TASKS:
        for b in (4, 3, 8, 16):
            train(f"base_{m}_{t}_w{b}", m, t, b, "none", 0, "0")

MUGRID = ["--unit", "grid", "--sched", "constant", "--warmup", "0"]
# E0 replication of the reproduction protocol (no tuning needed -> runs first)
for t in TASKS:
    for b in (4, 3):
        for s in SEEDS:
            train(f"E0_{INST}_{t}_w{b}_mugrid_s{s}", INST, t, b, "mu", s, "1e-3", MUGRID)

# LR sweep on the dev combo (qwen3 host only); the qwen25 host waits for the copied _lr_choice.json
if A.family == "qwen3":
    sw = []
    for meth, lrs in SWEEP.items():
        for lr in lrs:
            for b in (4, 3):
                sw.append(train(f"E0sweep_{meth}_lr{lr}_w{b}", INST, "viggo", b, meth, 0, lr,
                                ["--eval", "best"]))
    add("select_lr", "select_lr.py", ["--sweep", "E0sweep"], after=sw)

for meth in ("mu", "peqa", "lora"):
    for t in TASKS:
        for b in (4, 3):
            for s in SEEDS:
                train(f"E0_{INST}_{t}_w{b}_{meth}_s{s}", INST, t, b, meth, s, "auto")

# E1: base vs instruct, and less damage (8-bit, FP16)
for t in TASKS:
    for b in (4, 3):
        for s in SEEDS:
            train(f"E1_{BASE}_{t}_w{b}_mugrid_s{s}", BASE, t, b, "mu", s, "1e-3", MUGRID)
for meth in ("mu", "lora"):
    for t in TASKS:
        for s in SEEDS:
            for b in (4, 3, 8, 16):
                train(f"E1_{BASE}_{t}_w{b}_{meth}_s{s}", BASE, t, b, meth, s, "auto")
            for b in (8, 16):
                train(f"E1_{INST}_{t}_w{b}_{meth}_s{s}", INST, t, b, meth, s, "auto")

name = A.name or {"qwen3": "q3", "qwen25": "q25"}[A.family]
os.makedirs(common.QUEUE, exist_ok=True)
path = os.path.join(common.QUEUE, name + ".jsonl")
old = {j["id"] for j in common.read_jsonl(path)}
with open(path, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{path}: {len(jobs)} jobs ({len(set(j['id'] for j in jobs) - old)} new)")
