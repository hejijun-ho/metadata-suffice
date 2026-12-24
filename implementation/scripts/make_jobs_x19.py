"""X19: the fair per-task baseline for task-calibrated GPTQ + mu (X17f).

X17f stores one task-calibrated GPTQ base per task and trains mu on it. Once a whole base per task is stored anyway, the
traditional route is also available: fine-tune in fp16 (LoRA r64, merged), then quantize with the same task-calibrated
act-order GPTQ. R0 ran that route only with C4 calibration and plain g64 (ViGGO 2-bit 0.0, 3-bit 76.9).
Source: the R0 fp16 LoRA run (Qwen3-1.7B, ViGGO, r64, lr 2e-4, seed 1). Re-quantization variants:
    g64h + ViGGO calibration    (same base recipe as X17f)
    g64h + C4 calibration       (control: act-order alone)
at 2 and 3 bits, group 64.  Compare: X17f mu on the ViGGO-calibrated g64h base (2-bit 90.1), X7 mu on g64h (87.1).
3-bit mu was never run on g64h bases, so X19m adds mu (lr 1e-2, the E0 3-bit lr) on w3g64 g64h with C4 and ViGGO
calibration.

    python scripts/make_jobs_x19.py     (writes queue/x19.jsonl)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MODEL, TASK, GS = "q3-1.7b", "viggo", 64
SRC = f"R0_{MODEL}_{TASK}_srcfp16_lora64_s1"
jobs = []
for b in (2, 3):
    for cal in ("viggo", "c4"):
        jobs.append(dict(id=f"X19_{MODEL}_{TASK}_rq_fp16_to_w{b}g{GS}_g64h_cal{cal}_s1", script="requant.py",
                         args=["--src", SRC, "--bits", str(b), "--gs", str(GS), "--grouping", "g64h", "--calib", cal,
                               "--eval_bs", "16"], after=[], needs=[]))

QTAG = "g64h_calviggo"
qdep = []
if not os.path.exists(os.path.join(common.QUANT, MODEL, f"w3g{GS}_{QTAG}", "qstate.safetensors")):
    qdep = [f"quant_{MODEL}_w3g{GS}_{QTAG}"]
    jobs.append(dict(id=f"quant_{MODEL}_w3g{GS}_{QTAG}", script="quantize.py",
                     args=["--model", MODEL, "--bits", "3", "--gs", str(GS), "--grouping", "g64h", "--calib", TASK],
                     after=[], needs=[]))
for tag in ("g64h", QTAG):
    jobs.append(dict(id=f"X19m_{MODEL}_{TASK}_w3g{GS}_{tag}_mu_s1", script="train.py",
                     args=["--model", MODEL, "--task", TASK, "--bits", "3", "--gs", str(GS), "--seed", "1",
                           "--method", "mu", "--lr", "1e-2", "--qtag", tag, "--eval", "best", "--save_patch"],
                     after=qdep if tag == QTAG else [], needs=[]))

if __name__ == "__main__":
    p = os.path.join(common.QUEUE, "x19.jsonl")
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(p, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} jobs -> {p}")
