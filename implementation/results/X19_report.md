# X19 — fair per-task baseline for task-calibrated GPTQ + μ (2026-12-25)

Question: X17f stores one task-calibrated GPTQ base per task and trains μ on it. Once a whole base per task is stored
anyway, the traditional route is available too: fine-tune in fp16, merge, then quantize with the same task-calibrated
GPTQ. Is μ still better?

Setup: Qwen3-1.7B, ViGGO, group 64, act-order (g64h), seed 1. Traditional = the R0 fp16 LoRA run (r64, lr 2e-4,
1 epoch), merged, then GPTQ (`scripts/requant.py --grouping g64h --calib viggo|c4`). μ = `train.py --method mu`
on the quantized base (2-bit: X17f / X7, lr 1e-1; 3-bit: X19m, lr 1e-2 as E0). Scripts: `scripts/make_jobs_x19.py`.

## ViGGO accuracy (%)

| route | calibration | 2-bit | 3-bit |
|---|---|---|---|
| fp16 LoRA → merge → GPTQ | C4 | 0.0 | 84.6 |
| fp16 LoRA → merge → GPTQ | **ViGGO** | 14.6 | 93.5 |
| μ on the quantized base | C4 | 87.1 (X7) | 93.4 |
| μ on the quantized base | **ViGGO** | **90.1** (X17f) | **93.9** |

Paired exact McNemar (wins / losses):
- 2-bit, μ vs traditional, both ViGGO-calibrated: 822 / 4, p ≈ 1e-238.
- 3-bit, μ vs traditional, both ViGGO-calibrated: 34 / 30, p = 0.71 (tie).
- 3-bit μ, ViGGO vs C4 calibration: 39 / 33, p = 0.56 (no gain at 3-bit).
- 3-bit traditional, ViGGO vs C4 calibration: 110 / 13, p ≈ 3e-20.

## Findings
1. **At 2 bits the traditional route fails even with the same task-calibrated base** (14.6 vs μ 90.1). The outputs
   keep the format but get attributes / functions wrong (wrong_attr 57%, wrong_fn 28%): GPTQ rounds most of the
   fine-tuning away. Storing a task-calibrated base per task is therefore justified at 2 bits only together with μ.
2. **At 3 bits task calibration rescues the traditional route** (84.6 → 93.5) and it ties μ (93.9, p = 0.71).
   μ itself gains nothing from task calibration at 3 bits. At 3 bits the shared C4 base + 44 MB μ patch is the better
   deal: same accuracy, no per-task base.
3. Together with X18: task calibration pays off where the base quantization is poor (2-bit); μ is what makes that
   base usable.

Caveats: one model, one task, one seed. The traditional route uses LoRA r64, not full fine-tuning.
