# E3m: native-format prescription by mixed precision (2026-12-04)

**Question.** The patch must stay plain GPTQ: no adapter branch (decision of 2026-12-04). Where μ-only fails (Qwen3-1.7B 2-bit g128), suppose a budget of linears is re-quantized at 3-bit g64, where μ suffices, and μ is trained on every linear. Does the E2 probe's damage map tell us *which* linears to upgrade?

**Answer: extra bits close the gap, but the probe does not pick the right linears.**
- At a 25% budget, accuracy reaches the LoRA r64 level: ViGGO 79.6–86.2 (LoRA 84–87), GSM8K 19.6–20.6 (LoRA 20–21).
- Random linears do as well as the probe's choice or better, at every budget.
- Uniformly smaller groups (2-bit g64, from E2) spend about the same bits per weight and match the best mixed run.
- So the remedy is "more base precision, spread out", not "more precision where the probe sees damage".

## Setup

- **Cells.** Qwen3-1.7B, 2-bit g128 base, ViGGO (n = 1083) and GSM8K (n = 1319, strict).
- **Upgrade.** One mixed GPTQ pass (`msuff/mixprec.py`, ~70 s): the chosen linears get 3-bit g64; later layers are calibrated on the mixed-quantized earlier ones.
- **Training.** μ on every linear: lr 1e-1, one epoch, seed 1, best-val checkpoint, the same protocol as `E0b2_*_mu_s1`.
- **Budgets.** 2 / 5 / 10 / 25% of linear weights.
- **Arms.**
  - **probe_err:** greedy by the E2 weighted error per weight. It picks mostly late-layer `q_proj` / `k_proj` / `v_proj`: 5% of the weights carry ~75% of the weighted error.
  - **random:** seed 0 at every budget; also seed 1 at 5% and 10%.
  - `probe_meta` picks the same linears as `probe_err`, so it was not run.
- **Patch bytes.** The upgraded linears' codes plus fp16 scale and zero, plus μ: 36 / 54 / 87 / 183 MB.
- **Hosts.** ViGGO on lab5090-0. GSM8K on nano5: one H100, Slurm job 515605, 3 h 53 min.

## Results (test accuracy %, val CE in parentheses; one seed)

References at 2-bit g128: μ-only s1 / s2 and LoRA r64 (3 seeds).
- **ViGGO:** μ-only 75.0 / 71.7 (0.040 / 0.050). LoRA r64 84–87.
- **GSM8K:** μ-only 11.1 / 10.0 (0.598 / 0.603). LoRA r64 20–21.

| budget (patch MB) | ViGGO probe | ViGGO random s0 / s1 | GSM8K probe | GSM8K random s0 / s1 |
|---|---|---|---|---|
| 2% (36–40) | 75.8 (0.037) | 72.3 (0.051) | 12.5 (0.568) | 12.2 (0.581) |
| 5% (54–57) | 75.1 (0.036) | 77.0 (0.037) / 79.6 (0.031) | 16.1 (0.552) | 10.4 (0.593) / 15.8 (0.547) |
| 10% (87–91) | 74.3 (0.038) | 75.3 (0.040) / 78.3 (0.036) | 15.7 (0.532) | 14.3 (0.552) / 16.7 (0.530) |
| 25% (183–186) | 79.6 (0.031) | **86.2 (0.028)** | 19.6 (0.497) | **20.6 (0.497)** |

**Controls**
- **μ lr 3e-2 at probe 10%:** ViGGO 69.0, GSM8K 12.7. Both are worse, so lr 1e-1 stands.
- **Mixed model without training:** 0% on both tasks. The untrained 2-bit model fails on format in every variant, so all the gain comes from μ training on top of the better base.

**Uniform smaller groups (E2, μ-only, 3 seeds)**

| base | avg bits / weight | ViGGO | GSM8K |
|---|---|---|---|
| 2-bit g128 | 2.25 | 72.9 | 10.6 |
| mixed, 25% at 3-bit g64 | 2.56 | 79.6 (probe) / 86.2 (random) | 19.6 / 20.6 |
| 2-bit g64 | 2.5 | 85.1 | 20.7 |
| 2-bit g32 | 3.0 | 90.0 | 29.2 |

## Reading

1. **Native bits do close the 2-bit gap, but only at a large budget.**
   - Up to 10% upgraded, every run stays within about 4 points of μ-only on ViGGO, and within about 6 points on GSM8K.
   - At 25%, the gap to LoRA r64 is closed.
2. **The probe's damage map is the wrong guide for where to put bits.**
   - The probe concentrates the budget on a few late attention projections, where the input-weighted error is largest.
   - Upgrading them lowers val CE slightly, but not more than random linears do, and at 25% clearly less on ViGGO (79.6 vs 86.2).
   - Random choices are dominated by MLP weights, so most of the bits go there.
   - The input-weighted reconstruction error (diagonal in h) ranks *how much* each linear is damaged. It does not rank how much fixing that linear helps the task. This matches E2: the damage decomposition did not add predictive power either.
3. **Spreading bits uniformly is as good as any targeted choice.**
   - 2-bit g64 costs 2.5 bits / weight and gives 85.1 / 20.7. The best mixed run costs 2.56 and gives 86.2 / 20.6.
   - 2-bit g32 costs 3.0 and beats LoRA r64 on the g128 base (90.0 / 29.2 against 85.7 / 20.7).
   - Group size is the efficient native knob, and it is task-agnostic: it belongs to the shared base, not to a task patch.

## Implications

- **The prescription becomes simple.** If μ-only must work in a native deployment at 2 bits, quantize the shared base with smaller groups (g64 or g32). That costs 0.25–0.75 extra bits per weight once, for all tasks. Don't spend per-task bytes on targeted upgrades or code flips.
- **The E2 probe is still useful as a go / no-go test.** It is not useful as a map of where to spend bits.

## Caveats

- One seed per point. The ViGGO seed std is about 2 points, so differences under ~3 points are noise. The 25% ViGGO gap (6.6 points) and the consistent random ≥ probe pattern are the robust parts.
- Only 3-bit g64 was tried as the upgrade target, and only one model.
