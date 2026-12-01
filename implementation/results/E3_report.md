# E3: sparse code flips on the failing cells (2026-12-01)

**Question (plan E3, H3).** On settings where metadata-only (μ) fails, does a small code-flip budget close the gap to
GPTQ+LoRA? Does a prior-guided (probe) allocation of that budget across layers beat uniform, random and
gradient-only allocation?

**Plan's expected result.** Prior-guided flips within 0.1% recover most of the gap and beat the other allocations.

**Answer so far: no on both counts.**
- Up to the ~0.1% of weights that could be applied, flips do not move μ at all under full training. Val CE and test
  accuracy stay inside the μ-only seed range on both cells, for every allocation and budget.
- Allocation does not matter, even though the rules put the flips in very different layers.
- A true 1% budget is still running (E3b, below).

## Setup

- **Cells.** Qwen3-1.7B, 2-bit g128, ViGGO and GSM8K: the two failing dev cells from E0b/E2.
  - μ at the tuned lr 1e-1. The lr 3e-1 check diverged, so 1e-1 is the optimum (E2_report §4).
  - One epoch, batch 8. Seed 1, the same data order as the μ reference `E0b2_*_mu_s1`.
- **Flips** (`msuff/flips.py`): one code step q ± 1 against the gradient, at most once per weight.
  - Applied in 9 rounds at 10–50% of training.
  - Each round is backtracked on held-out train batches: keep the largest ρ ∈ {1, ¼, 1/16, 1/64, 1/256} of the round that lowers the loss, otherwise revert.
  - μ keeps training throughout. The best checkpoint is taken only after the last round.
- **Arms.** They differ only in the per-layer quota of each round; positions inside a layer are random.
  - **uniform**: ∝ weight count.
  - **random**: ∝ weight count × a fixed random factor per layer.
  - **grad**: ∝ Σ|G|·s.
  - **probe_meta**: ∝ the E2 probe's offset-irreducible damage.
  - **probe_err**: ∝ the probe's total damage.
  - **top** (ablation): global top-K by the predicted per-flip decrease |G|s − ½Fs², with F the per-token diagonal empirical Fisher.
- **Budgets.** 0.01%, 0.1% and 1% of the 1.41 B linear weights. Patch cost is 4 bytes per flip, against 22 MB of μ.

### Why positions are random (development, 80-step runs)

Ranking flips by gradient ("top") fails, and the failure is structural.
- Each top-ranked flip is beneficial on its own, but the top candidates are the most sensitive weights, often on outlier-activation input columns. Applied together they interact far beyond any diagonal model.
- Two fixes did not change this:
  - **Curvature scale.** G and F must come from the same summed token loss; with the mean loss, F is ~N tokens too small.
  - **Diversity caps** per row and column.
- Even with both fixes, applying all ~40k positive-benefit candidates of a round raised the held-out loss from 5.1 to 8.5. Only ~150–200 flips per round (ρ = 1/256) survive backtracking.
- Random positions moved against the gradient are individually small and nearly independent, so together they act like a sparse sign-gradient step. Rounds of 157k are accepted whole, and the 80-step val CE drops 0.596 → 0.552–0.579.

## Results (full training, seed 1)

Test accuracy (%), with val CE in parentheses. "applied" is the fraction of weights actually flipped.

**ViGGO** (n = 1083)
- μ-only s1 / s2: **75.0 / 71.7** (0.040 / 0.050)
- LoRA r64 s0–s2: **87.0 / 85.7 / 84.3**

| budget | uniform | random | grad | probe_meta | probe_err | top |
|---|---|---|---|---|---|---|
| 0.01% (applied 0.010%) | 75.3 (0.042) | 76.9 (0.040) | 74.7 (0.042) | 73.9 (0.041) | 75.3 (0.042) | |
| 0.1% (applied 0.025–0.083%) | 75.2 (0.038) | 72.9 (0.039) | 73.9 (0.040) | 73.3 (0.045) | 73.6 (0.044) | 72.0 (0.043), 1.5k flips |
| 1% (applied 0.052–0.063%) | 74.0 (0.043) | 75.9 (0.039) | 74.2 (0.043) | 74.6 (0.041) | 75.4 (0.043) | |

**GSM8K** (n = 1319, strict)
- μ-only s1 / s2: **11.1 / 10.0** (0.598 / 0.603)
- LoRA r64 s0–s2: **20.8 / 20.0 / 21.3**

| budget | uniform | random | grad | probe_meta | probe_err | top |
|---|---|---|---|---|---|---|
| 0.01% (applied 0.010%) | 10.4 (0.598) | 10.5 (0.598) | 9.2 (0.600) | 10.2 (0.598) | 9.9 (0.598) | |
| 0.1% (applied 0.050–0.100%) | 10.2 (0.600) | 10.5 (0.601) | 11.1 (0.598) | 10.8 (0.601) | 10.2 (0.602) | 9.8 (0.599), 2.0k flips |
| 1% (applied 0.057–0.063%) | 10.2 (0.599) | 9.7 (0.600) | 8.6 (0.600) | 10.9 (0.602) | 10.0 (0.599) | |

### What the results show

- **No arm leaves the μ-only seed range.**
  - ViGGO: all 16 E3 runs fall in 72.0–76.9, against μ-only 71.7–75.0. The gap to LoRA (~12 pts) is untouched.
  - GSM8K: all runs fall in 8.6–11.1, against μ-only 10.0–11.1. The gap to LoRA (~10 pts) is untouched.
  - Val CE does not move either: ViGGO 0.038–0.045 against μ 0.040–0.050; GSM8K 0.598–0.602 against μ 0.598–0.603.
- **Allocation is irrelevant here, but not because the rules agree.** At 0.1% they send flips to very different places:

| arm | where the flips went |
|---|---|
| uniform | 75% to MLP |
| grad | 63% to MLP, concentrated in the first layers' down/up projections |
| probe_meta | 44% to `q_proj` and 17% to `k_proj`, concentrated in layers 24–26 |
| probe_err | like probe_meta, plus layer 27's `down_proj` |

  The outcome is the same either way: under full training, the flips that can be applied have no measurable effect wherever they go.
- **The 80-step gain was a speed-up, not added capacity.** In the short dev runs, flips lowered val CE by 6–7%, acting as extra sign-gradient steps while μ was still far from converged. Over a full epoch μ reaches the same point without them.
- **Large budgets cannot be applied in a few big rounds.** The 1% arm's rounds of 1.57 M flips were all cut to ρ = 1/16, so only ~0.06% landed. The 0.1% rounds (157k) were usually accepted whole or at ¼. The concentrated rules (grad, probe_*) were cut more often, because their flips are denser in the layers they favour.

## E3b: a true 1% budget (running, queue `e4_q3` on lab5090-0)

1% is split into 60 rounds of ~0.017% (the size E3 accepted whole) between 5% and 93.5% of training:
- uniform, probe_meta and grad on both cells;
- plus code-only flips (μ frozen at lr 0) on ViGGO, the GradCodeS-like point for E4.

## Status against the plan

H3 as stated ("prior-guided flips within 0.1% recover most of the gap") is **not supported**. Per the decision tree, the
paper becomes "phenomenon + prediction" (E0–E2), with E3 as a negative prescription result. E4 then asks what *does*
close the gap per byte: low-rank LoRA, scale (PEQA) or μ+scale metadata, in queue `e4_q3`.
