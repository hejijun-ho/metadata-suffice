"""E0b: push quantization damage up until metadata-only (mu) breaks against LoRA.

    python scripts/make_jobs_e0b.py --family qwen3   (writes queue/e0b_q3.jsonl)
    python scripts/make_jobs_e0b.py --family qwen25  (writes queue/e0b_q25.jsonl)

Instruct models only (E1 showed base == instruct in content), tasks {viggo, gsm8k}, seeds {0, 1, 2}.
Configs (bits, group): (2, 64), (2, 128), (3, 128), (4, 128)  -- g64 at 3/4 bits is E0.
Methods: mu (ref4 unit, lr auto = 1e-2) and lora (r64, lr auto = 2e-4).
LR check: viggo 2-bit g64 seed 0 at lr x{1/3, 3} for both methods, so a 2-bit failure cannot be an lr artefact.
Run ids carry the group: E0b_<model>_<task>_w<bits>g<gs>_<method>_s<seed>.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--family", required=True, choices=["qwen3", "qwen25"])
A = ap.parse_args()

INST = {"qwen3": "q3-1.7b", "qwen25": "q25-1.5b"}[A.family]
PREP = {"qwen3": "prep_qwen3", "qwen25": "prep_qwen25"}[A.family]   # already DONE on every host
CFGS = [(2, 64), (2, 128), (3, 128), (4, 128)]
TASKS = ("viggo", "gsm8k")
SEEDS = (0, 1, 2)
LR_FILE = "runs/_lr_choice.json"
LR_CHECK = {"mu": ["3e-3", "3e-2"], "lora": ["7e-5", "6e-4"]}
jobs = []


def add(id_, script, args, after=(), needs=()):
    jobs.append(dict(id=id_, script=script, args=[str(a) for a in args], after=list(after), needs=list(needs)))
    return id_


quant = {c: add(f"quant_{INST}_w{c[0]}g{c[1]}", "quantize.py", ["--model", INST, "--bits", c[0], "--gs", c[1]],
                after=[PREP]) for c in CFGS}


def train(id_, t, c, method, seed, lr, extra=()):
    return add(id_, "train.py", ["--model", INST, "--task", t, "--bits", c[0], "--gs", c[1], "--method", method,
                                 "--seed", seed, "--lr", lr, *extra],
               after=[quant[c]], needs=[LR_FILE] if lr == "auto" else [])


tag = lambda c: f"w{c[0]}g{c[1]}"  # noqa: E731
for c in CFGS:                                     # untrained: damage baseline + prior probe (E2 material)
    for t in TASKS:
        train(f"base_{INST}_{t}_{tag(c)}", t, c, "none", 0, "0")
for c in CFGS:                                     # 2-bit first: that is where a boundary is most likely
    for t in TASKS:
        for meth in ("mu", "lora"):
            for s in SEEDS:
                train(f"E0b_{INST}_{t}_{tag(c)}_{meth}_s{s}", t, c, meth, s, "auto")
for meth, lrs in LR_CHECK.items():
    for lr in lrs:
        train(f"E0blr_{INST}_viggo_w2g64_{meth}_lr{lr}", "viggo", (2, 64), meth, 0, lr)

path = os.path.join(common.QUEUE, f"e0b_{'q3' if A.family == 'qwen3' else 'q25'}.jsonl")
os.makedirs(common.QUEUE, exist_ok=True)
with open(path, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{path}: {len(jobs)} jobs")
