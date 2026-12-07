"""E3m2: replicate the E3m finding (random >= probe; mixed 25% ~ uniform 2-bit g64) over seeds and models.

    python scripts/make_jobs_e3m2.py     (writes queue/e3m2_lab.jsonl and queue/e3m2_n5.jsonl)

Budget fixed at 25% of linear weights -> 3-bit g64 (avg 2.56 bits/weight, vs 2.5 for uniform 2-bit g64, whose
mu-only results already exist in E2 with 2-3 seeds). Per (model, task), 2-bit g128 base:
    probe_err  training seeds 1, 2         (the allocation is deterministic; only training noise)
    random     mix seeds 0, 1, 2, training seed 1
Qwen3-1.7B already has probe s1 and random0 s1 (E3m), so only the missing ones are added.
mu lr = the E2 choice for the 2-bit g128 cell (e2_cells.csv mu_lr).
Hosts: ViGGO of the 1.5-1.7B models on lab5090-0 (one job, <=16 GB); everything else on nano5.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MU_LR = {("q3-1.7b", "viggo"): "1e-1", ("q3-1.7b", "gsm8k"): "1e-1", ("q25-1.5b", "viggo"): "1e-1",
         ("q25-1.5b", "gsm8k"): "1e-1", ("q25-3b", "viggo"): "3e-2", ("q25-3b", "gsm8k"): "1e-1"}
DONE_E3M = {("q3-1.7b", "probe_err", 0, 1), ("q3-1.7b", "random", 0, 1)}
lab, n5 = [], []


def job(model, task, alloc, mseed, seed):
    probe = f"probes/E2probe_{model}_{task}_w2g128.json"
    arm = alloc if alloc != "random" else f"random{mseed}"
    return dict(id=f"E3m_{model}_{task}_w2g128_{arm}_m0.25_w3g64_s{seed}", script="train.py",
                args=[str(a) for a in ["--model", model, "--task", task, "--bits", 2, "--gs", 128, "--method", "mu",
                                       "--seed", seed, "--lr", MU_LR[model, task], "--mix_frac", "0.25",
                                       "--mix_alloc", alloc, "--mix_to", "3,64", "--mix_seed", mseed,
                                       "--mix_layers", probe]],
                after=[], needs=[probe])


for model in ("q3-1.7b", "q25-1.5b", "q25-3b"):
    for task in ("viggo", "gsm8k"):
        for alloc, mseed, seed in (("probe_err", 0, 1), ("random", 0, 1), ("probe_err", 0, 2),
                                   ("random", 1, 1), ("random", 2, 1)):
            if (model, alloc, mseed, seed) in DONE_E3M:
                continue
            (lab if task == "viggo" and model != "q25-3b" else n5).append(job(model, task, alloc, mseed, seed))

os.makedirs(common.QUEUE, exist_ok=True)
for name, js in (("e3m2_lab", lab), ("e3m2_n5", n5)):
    with open(os.path.join(common.QUEUE, name + ".jsonl"), "w") as f:
        for j in js:
            f.write(json.dumps(j) + "\n")
    print(f"{name}: {len(js)} jobs")
