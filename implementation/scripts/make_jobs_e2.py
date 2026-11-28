"""E2 (predictability): can a pre-training probe predict the μ − LoRA gap?

    python scripts/make_jobs_e2.py --model q3-1.7b --queue e2_q3      # writes queue/<queue>.jsonl

The target is gap = acc(μ, tuned lr) − acc(LoRA r64) on the full test set, best checkpoint, for each
(model, task, bits, group).

Dev models (q3-1.7b, q25-1.5b):
- Configs already run (E0/E0b/E1): 2/64, 2/128, 3/64, 3/128, 4/64, 4/128, 8/64.
- New configs, to fill in intermediate damage: 2/32, 2/256, 3/256.
  Each gets a μ lr selection (seed 0, lr ∈ {1e-2, 3e-2, 1e-1}, picked by best val CE), μ seeds 1–2 at the chosen lr, and LoRA seeds 0–2.

Held-out models (q3-4b, q25-3b; --heldout):
- Configs: 2/64, 2/128, 2/256, 3/128, 3/256, 4/128.
- Each gets a μ lr selection, μ seed 1 at the chosen lr, and LoRA seeds 0–1.
- The predictor is fitted on the dev models only and then tested here.

Every config of every model also gets a probe job (scripts/probe.py) for both tasks.

Run ids:
- E2_<model>_<task>_w<b>g<gs>_mu_lr<lr>: μ seed 0 at each swept lr.
- E2_<model>_<task>_w<b>g<gs>_mu_s<seed>: μ at the selected lr.
- E2_<model>_<task>_w<b>g<gs>_lora_s<seed>.
- E2probe_<model>_<task>_w<b>g<gs>.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(common.MODELS))
ap.add_argument("--queue", required=True)
ap.add_argument("--heldout", action="store_true")
ap.add_argument("--eval_bs", default=None)
ap.add_argument("--probe_bs", default="8")
A = ap.parse_args()

m = A.model
PREP = {"qwen3": "prep_qwen3", "qwen25": "prep_qwen25"}[common.MODELS[m]["family"]]
DONE_CFGS = [(2, 64), (2, 128), (3, 64), (3, 128), (4, 64), (4, 128), (8, 64)]
NEW_CFGS = [(2, 32), (2, 256), (3, 256)]
HELD_CFGS = [(2, 64), (2, 128), (2, 256), (3, 128), (3, 256), (4, 128)]
TASKS = ("viggo", "gsm8k")
MU_LRS = ("1e-2", "3e-2", "1e-1")
train_cfgs = HELD_CFGS if A.heldout else NEW_CFGS
probe_cfgs = HELD_CFGS if A.heldout else DONE_CFGS + NEW_CFGS
mu_seeds, lora_seeds = ((1,), (0, 1)) if A.heldout else ((1, 2), (0, 1, 2))
extra = ["--eval_bs", A.eval_bs] if A.eval_bs else []
jobs = []


def add(id_, script, args, after=()):
    jobs.append(dict(id=id_, script=script, args=[str(a) for a in args], after=list(after), needs=[]))
    return id_


tag = lambda c: f"w{c[0]}g{c[1]}"  # noqa: E731
if A.heldout:                            # new model: download it (data + C4 are already there, prep is idempotent)
    PREP = add(f"prep_{m}", "prep.py", ["--models", m, "--tasks", *TASKS, "--c4"])
quant = {c: add(f"quant_{m}_{tag(c)}", "quantize.py", ["--model", m, "--bits", c[0], "--gs", c[1]], after=[PREP])
         for c in sorted(set(train_cfgs) | set(probe_cfgs))}

# probes first: cheap, and they make the analysis possible while training is still running
for c in probe_cfgs:
    for t in TASKS:
        add(f"E2probe_{m}_{t}_{tag(c)}", "probe.py",
            ["--model", m, "--task", t, "--bits", c[0], "--gs", c[1], "--bs", A.probe_bs], after=[quant[c], PREP])


def train(id_, t, c, method, seed, lr, after=()):
    return add(id_, "train.py", ["--model", m, "--task", t, "--bits", c[0], "--gs", c[1], "--method", method,
                                 "--seed", seed, "--lr", lr, *extra], after=[quant[c], *after])


for c in train_cfgs:                     # most damaged first: 2-bit, then 3-bit
    for t in TASKS:
        base = f"E2_{m}_{t}_{tag(c)}"
        sweep = [train(f"{base}_mu_lr{lr}", t, c, "mu", 0, lr) for lr in MU_LRS]
        for s in lora_seeds:
            train(f"{base}_lora_s{s}", t, c, "lora", s, "2e-4")
        for s in mu_seeds:
            train(f"{base}_mu_s{s}", t, c, "mu", s, f"from:{base}_mu_lr", after=sweep)

path = os.path.join(common.QUEUE, A.queue + ".jsonl")
os.makedirs(common.QUEUE, exist_ok=True)
with open(path, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{path}: {len(jobs)} jobs ({sum(j['script'] == 'train.py' for j in jobs)} train, "
      f"{sum(j['script'] == 'probe.py' for j in jobs)} probe)")
