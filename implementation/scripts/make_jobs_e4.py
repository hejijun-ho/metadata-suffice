"""E3b + E4: a real 1% code-flip budget, and accuracy vs patch bytes.

    python scripts/make_jobs_e4.py            (writes queue/e4_q3.jsonl)

E3b: in E3 the 1% budget was split into 9 rounds of 0.11% each and backtracking cut every round to 1/16, so only
~0.06% landed. Here 1% is split into 60 rounds (5%-93.5% of training, ~0.017% each, the size that E3 accepted
whole), with fewer scoring / check batches to keep the overhead near 1x. Arms uniform, grad, probe_meta on the two
failing cells (Qwen3-1.7B ViGGO / GSM8K 2-bit g128), plus code-only flips (mu frozen at lr 0) on ViGGO.

E4 (accuracy vs patch bytes), Qwen3-1.7B ViGGO, one failing cell (2-bit g128) and one passing cell (3-bit g64,
the dev combo). Existing points: mu, LoRA r64 (both cells), PEQA (3-bit). New points:
    LoRA r in {1, 4, 16} (alpha = 2r, lr in {2e-4, 6e-4})        2.2 / 8.7 / 35 MB vs mu 22 MB (g128) / 44 MB (g64)
    PEQA (gamma) and mu+gamma at 2-bit (lr in {1e-2, 3e-2, 1e-1}); mu+gamma at 3-bit (lr 1e-2, the E0 mu/PEQA lr)
Seed 1 everywhere (the E0b2 mu reference seed); lr picked later by val CE among the sweep runs.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MODEL, SEED = "q3-1.7b", 1
ROUNDS = ",".join(f"{0.05 + 0.015 * i:.3f}" for i in range(60))
jobs = []


def add(id_, task, bits, gs, method, lr, extra=(), needs=()):
    jobs.append(dict(id=id_, script="train.py",
                     args=[str(a) for a in ["--model", MODEL, "--task", task, "--bits", bits, "--gs", gs,
                                            "--method", method, "--seed", SEED, "--lr", lr, *extra]],
                     after=[], needs=list(needs)))


# ---- E3b: 1% in 60 rounds
for task in ("viggo", "gsm8k"):
    probe = f"probes/E2probe_{MODEL}_{task}_w2g128.json"
    for arm in ("uniform", "probe_meta", "grad"):
        add(f"E3b_{MODEL}_{task}_w2g128_{arm}_f1e-2_s{SEED}", task, 2, 128, "mu", "1e-1",
            ["--flip_frac", "1e-2", "--flip_alloc", arm, "--flip_rounds", ROUNDS, "--flip_batches", 4,
             "--flip_check", 2, "--flip_curv", "kfac", "--flip_layers", probe], [probe])
add(f"E3b_{MODEL}_viggo_w2g128_codeonly_f1e-2_s{SEED}", "viggo", 2, 128, "mu", "0",
    ["--flip_frac", "1e-2", "--flip_alloc", "uniform", "--flip_rounds", ROUNDS, "--flip_batches", 4,
     "--flip_check", 2, "--flip_curv", "kfac"])

# ---- E4: bytes curve on ViGGO
for bits, gs, tag in ((2, 128, "w2g128"), (3, 64, "w3")):
    for r in (1, 4, 16):
        for lr in ("2e-4", "6e-4"):
            add(f"E4_{MODEL}_viggo_{tag}_lora_r{r}_lr{lr}_s{SEED}", "viggo", bits, gs, "lora", lr,
                ["--lora_r", r, "--lora_alpha", 2 * r])
for method in ("peqa", "mu_peqa"):
    for lr in ("1e-2", "3e-2", "1e-1"):
        add(f"E4_{MODEL}_viggo_w2g128_{method}_lr{lr}_s{SEED}", "viggo", 2, 128, method, lr)
add(f"E4_{MODEL}_viggo_w3_mu_peqa_lr1e-2_s{SEED}", "viggo", 3, 64, "mu_peqa", "1e-2")

path = os.path.join(common.QUEUE, "e4_q3.jsonl")
os.makedirs(common.QUEUE, exist_ok=True)
with open(path, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(f"{path}: {len(jobs)} jobs")
