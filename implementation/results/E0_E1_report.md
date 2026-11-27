# E0 / E1 results (2026-11-26)

Models: Qwen3-1.7B, Qwen2.5-1.5B (instruct and base). GPTQ asym, group 64. 1 epoch, bs 8, 3 seeds, best-val checkpoint
(the last checkpoint differs by <1 pt except 4-bit mugrid). Full test sets: ViGGO 1083, GSM8K 1319.
Raw data: `runs.csv`; tables: `summary.md`.

Methods:
- **mugrid**: μ-only in grid units, lr 1e-3 constant (the LoTA-QAF setting).
- **mu**: μ-only in bit-independent ref4 units, lr 1e-2 cosine.
- **peqa**: scale γ, lr 1e-2.
- **lora**: r64, lr 2e-4.

The lrs for mu/peqa/lora were picked on Qwen3 ViGGO seed 0 (mean best val CE over 3 and 4 bits).

Metric: **acc_extract**, the first complete answer, is the primary metric here. The base models never emit `<|im_end|>`
(no_stop = 97–100% for every base run, 0–0.3% for instruct), because none of the methods touches lm_head / embeddings.
Strict acc is therefore 0 for base models, while their content is correct. For instruct models acc = acc_extract.

## E0 — instruct, 3 vs 4 bit (acc %, mean ± std over 3 seeds)

| model | task | bits | mugrid | mu | peqa | lora |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | ViGGO | 3 | 87.3±3.6 | 93.9±0.6 | 94.7±0.8 | 94.6±0.2 |
| | | 4 | 85.4±0.9 | 94.0±0.6 | 94.6±1.1 | 94.9±0.7 |
| | GSM8K | 3 | 49.2±1.2 | 51.9±1.0 | 50.8±1.3 | 53.6±0.9 |
| | | 4 | 61.1±0.8 | 60.3±0.6 | 55.3±1.4 | 62.1±1.6 |
| Qwen2.5-1.5B | ViGGO | 3 | 84.1±2.8 | 93.3±0.7 | 93.3±0.9 | 93.5±0.2 |
| | | 4 | 80.9±5.1 | 93.2±0.5 | 94.5±0.6 | 94.1±0.8 |
| | GSM8K | 3 | 40.4±2.0 | 43.3±0.5 | 39.8±1.1 | 43.3±0.5 |
| | | 4 | 47.7±0.9 | 49.1±0.4 | 42.5±1.3 | 49.1±0.8 |

1. **The 4-bit < 3-bit anomaly reproduces only weakly, and only in the original setting.** mugrid on ViGGO: 4-bit is
   1.9 pts (Qwen3) and 3.2 pts (Qwen2.5) below 3-bit, with large seed variance. That is far from the reported 50.4 vs 87.
   The extra errors are mostly wrong_attr; there is no collapse to `inform`. mugrid also sits 6–13 pts below every tuned method on ViGGO.
2. **With a bit-independent unit and tuned lr, the anomaly disappears.** On ViGGO, 3- and 4-bit are equal. On GSM8K, 4-bit is
   +6–8 pts over 3-bit. This agrees with the corrected H1: lighter quantization is at least as good.
3. **Metadata-only (mu) suffices in every E0/E1 setting tested.** The gap to LoRA is 0 to −1.8 pts in all 32 cells and −2.5 at worst
   (Qwen2.5-base GSM8K 4-bit). The 3-bit gap is no larger than the 4-bit gap. With a 2-pt threshold, no failure regime has been found yet.
4. PEQA trails mu on GSM8K by 1–7 pts. Its lr was selected on ViGGO, so this is likely an lr-transfer issue, not a method limit.

## E1 — base vs instruct, 3/4/8/16 bit (acc_extract %, best ckpt)

| model | task | method | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (inst) | GSM8K | mu / lora | 51.9 / 53.6 | 60.3 / 62.1 | 63.0 / 64.5 | 63.1 / 64.6 |
| Qwen3-1.7B-Base | GSM8K | mu / lora | 55.3 / 55.3 | 62.1 / 63.7 | 64.6 / 65.8 | 64.8 / 66.2 |
| Qwen2.5-1.5B (inst) | GSM8K | mu / lora | 43.3 / 43.3 | 49.1 / 49.1 | 49.6 / 50.0 | 49.6 / 50.1 |
| Qwen2.5-1.5B (base) | GSM8K | mu / lora | 48.4 / 49.1 | 53.2 / 55.7 | 55.8 / 58.1 | 56.3 / 58.3 |
| Qwen3-1.7B (inst) | ViGGO | mu / lora | 93.9 / 94.6 | 94.0 / 94.9 | 94.1 / 95.4 | 93.6 / 95.4 |
| Qwen3-1.7B-Base | ViGGO | mu / lora | 93.6 / 94.7 | 94.7 / 95.1 | 94.8 / 95.8 | 94.6 / 95.3 |
| Qwen2.5-1.5B (inst) | ViGGO | mu / lora | 93.3 / 93.5 | 93.2 / 94.1 | 93.4 / 94.8 | 93.4 / 94.2 |
| Qwen2.5-1.5B (base) | ViGGO | mu / lora | 93.9 / 94.2 | 94.4 / 95.7 | 94.5 / 95.2 | 94.5 / 95.1 |

5. **Base ≥ instruct in content.** On GSM8K, base beats instruct by 2–7 pts, the instruct model's chat prior apparently
   competing with the GSM8K answer format. On ViGGO they are equal within 1 pt. The prior-retention story is not supported
   in content; the only base-model deficit is the missing stop token, which needs the lm_head / embedding row of `<|im_end|>`.
6. **Bits:** GSM8K improves steeply from 3 to 4 bits (+5–8), less from 4 to 8 (+1–3), and not at all from 8 to 16.
   ViGGO is flat from 3 to 16 bits.
7. Untrained baselines: strict acc is 0 everywhere. GSM8K loose acc (last number) for Qwen3 instruct is 15.0 / 67.9 / 75.7 / 74.1
   at w3/4/8/16. 3-bit is where quantization damage is largest.

## E0b — 2-bit and group 128, instruct (acc %, best ckpt) — *interim: Qwen2.5 tuned-lr reruns still running*

### At the default lr (μ 1e-2, LoRA 2e-4), mean over 3 seeds: LoRA / μ / gap

| setting | Qwen3 ViGGO | Qwen3 GSM8K | Qwen2.5 ViGGO | Qwen2.5 GSM8K |
|---|---|---|---|---|
| 2-bit g64 | 88.4 / 67.2 / −21.2 | 25.8 / 9.7 / −16.0 | 88.9 / 50.7 / −38.2 | 19.9 / 9.2 / −10.7 |
| 2-bit g128 | 85.7 / 42.9 / −42.8 | 20.7 / 2.7 / −18.0 | 84.8 / 29.2 / −55.6 | 15.7 / 4.5 / −11.1 |
| 3-bit g128 | gap −2.0 | gap −3.6 | gap −0.6 | gap −0.5 |
| 4-bit g128 | gap −1.6 | gap −1.2 | gap −1.4 | gap −0.8 |

### The 2-bit μ lr was too low

The LR check (ViGGO 2-bit g64, seed 0) showed that μ improves steeply with lr, while LoRA's lr is already near-optimal
(ViGGO acc 84–89 over the range 7e-5 to 6e-4). I swept μ lr ∈ {3e-3, 1e-2, 3e-2, 1e-1, 3e-1} at seed 0 and selected by best val CE:

| model | ViGGO g64 | ViGGO g128 | GSM8K g64 | GSM8K g128 |
|---|---|---|---|---|
| Qwen3 | 1e-1 | 1e-1 | 1e-1 | 1e-1 |
| Qwen2.5 | 3e-2 | 1e-1 | 3e-2 (≈ 1e-1) | 1e-1 |

At 3e-1, μ diverges or degrades in every cell, so the optimum is interior. In grid units, 2-bit steps are 5× larger than
ref4 steps, so the larger optimal lr at 2-bit fits the same story as the mugrid anomaly: the effective step size depends on the bit width.

### Qwen3 at the tuned lr (μ lr 1e-1, 3 seeds)

| setting | LoRA | μ (lr 1e-2) | **μ (lr 1e-1)** | **gap** |
|---|---|---|---|---|
| ViGGO 2-bit g64 | 88.4 | 67.2 | 85.1 ± 1.3 | **−3.3** |
| ViGGO 2-bit g128 | 85.7 | 42.9 | 72.9 ± 1.8 | **−12.8** |
| GSM8K 2-bit g64 | 25.8 | 9.7 | 20.8 ± 0.8 | **−5.0** |
| GSM8K 2-bit g128 | 20.7 | 2.7 | 10.6 ± 0.6 | **−10.1** |

8. **The 2-bit boundary is real but was overestimated by about 3×.** Tuning the lr closes most of the gap at g64, which
   ends at 3–5 pts. At g128 the gap stays at 10–13 pts. 3- and 4-bit g128 stay within about 2 pts (−3.6 worst, at the default lr).
   So μ-only stops sufficing at 2 bits, and the failure grows with the group size. That gives RQ1 its first boundary.
9. The extra μ errors at 2 bits are mostly `wrong_attr` (24–53% of the outputs at the default lr, vs 8–11% for LoRA).
   The output format is learned; the content is not.
10. Untrained val CE separates the regimes cleanly: about 5 at 3/4/8/16 bits vs 13–14 at 2 bits on ViGGO, and 2.5 vs
    7.7–9.0 on GSM8K. That makes it a candidate pre-training probe for RQ1.

## Scoring fixes applied before these numbers (`msuff/data.py: extract_first`)

- GSM8K: cut right after the number following the first `####`. Base models continue on the same line (`#### 18<garbage>`).
- ViGGO: scan to the matching `)`, because values contain parens (`esrb[M (for Mature)]`).
- All 604 eval files were rescored with `scripts/rescore.py`. Strict `acc` is unchanged by both fixes.

## Implications for the next stages

- For RQ1 to have a boundary to predict, we need harder conditions. E0/E1 never break metadata-only.
  Candidates: 2-bit, group 128/256, a harder or more out-of-prior task, and a smaller patch-budget regime.
  Of these, 2-bit and large groups are the cheapest to add, reusing the same pipeline.
- The base-model stop-token issue suggests a tiny native-format add-on: train only the `<|im_end|>` lm_head row, or add
  an EOS-from-format stop rule at deployment. Its patch cost is small and it is worth reporting.
- Before E2/E3, re-select the PEQA lr on GSM8K, or report PEQA as ViGGO-tuned only.
