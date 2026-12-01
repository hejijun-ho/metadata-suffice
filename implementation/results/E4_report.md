# E4: accuracy vs patch bytes (2026-12-02)

**Question (plan E4, H4/C4).** For a fixed patch size in bytes, which way of adapting a GPTQ model is most accurate?
- Patch bytes are the task-specific bytes stored next to a shared quantized base.
- Methods compared: metadata-only (μ, PEQA scale γ, or both), μ plus sparse code flips, and GPTQ+LoRA at several ranks.

**Answer: LoRA is the most byte-efficient by a wide margin.**
- At 2 bits, LoRA r1 is 10× smaller than μ (2.2 MB vs 22 MB) and 9 points more accurate. It also beats every metadata or flip variant at any size we tried.
- At 3 bits, where μ suffices, LoRA r1 matches μ at 1/20 of the bytes.
- Metadata-only methods keep one advantage: the deployed model stays in native GPTQ format with no extra runtime branch. On bytes they lose.

![E4](figures/E4_acc_vs_bytes.png)

`scripts/plot_e4.py` regenerates the figure and the table below.

## Setup

- **Model and task.** Qwen3-1.7B, ViGGO (n = 1083 test).
- **Cells.**
  - 2-bit g128: the failing cell from E0b/E2/E3.
  - 3-bit g64: the dev combo, where μ suffices (E0).
- **Protocol.** One epoch, batch 8, best-val checkpoint, as in E0. Three seeds per point, except μ at 2-bit (2 seeds: the seed-0 run used the untuned lr) and μ+γ at 3-bit (1 seed).
- **Patch bytes.**
  - fp16 metadata: one value per (row, group) per trained plane. That gives 22 MB at g128 and 44 MB at g64 for one plane, double for μ+γ.
  - fp16 LoRA A and B on every linear layer: 2.2 MB per rank-1 unit.
  - 4 bytes per code flip.
- **lr selection.** Each new point's lr was chosen by val CE on seed 1, and seeds 0/2 were run at that lr.

| point | lr grid | picked |
|---|---|---|
| LoRA r1 | {2e-4, 6e-4, 2e-3, 6e-3} | 2e-3 (6e-3 is worse at both cells) |
| LoRA r4, r16 | {2e-4, 6e-4, 2e-3} | 2-bit: 2e-3 / 6e-4; 3-bit: 6e-4 / 6e-4 |
| LoRA r64 | the E0 choice 2e-4 | kept; 6e-4 was also checked and is not better on val CE (2-bit 0.0250 vs 0.0208 for seed 1; 3-bit 0.0096 vs a 3-seed mean of 0.0080) |
| PEQA, μ+γ at 2-bit | {1e-2, 3e-2, 1e-1} | 3e-2 |
| μ at 2-bit | E0b2 | 1e-1 (3e-1 diverges, E2 §4) |
| μ, PEQA at 3-bit | E0 | 1e-2 |

## Results (test accuracy %, mean ± std over seeds)

| method | 2-bit g128: bytes | 2-bit g128: acc | 3-bit g64: bytes | 3-bit g64: acc |
|---|---|---|---|---|
| μ (zero-point offset) | 22.0 MB | 73.3 ± 2.4 | 44.0 MB | 93.9 ± 0.6 |
| PEQA (scale γ) | 22.0 MB | 76.4 ± 0.6 | 44.0 MB | 94.7 ± 0.8 |
| μ + γ | 44.0 MB | 78.5 ± 0.7 | 88.1 MB | 94.6 (1 seed) |
| μ + flips, 0.1% (E3, all 6 arms) | ~24.5 MB | 73.5 ± 1.0 | – | – |
| μ + flips, 1% in 60 rounds (E3b, 3 arms) | ~34.3 MB | 72.4 ± 0.3 | – | – |
| LoRA r1 | 2.2 MB | **82.4 ± 0.9** | 2.2 MB | **94.3 ± 0.4** |
| LoRA r4 | 8.7 MB | 82.7 ± 0.6 | 8.7 MB | 94.2 ± 0.3 |
| LoRA r16 | 34.9 MB | 84.4 ± 2.1 | 34.9 MB | 94.0 ± 0.7 |
| LoRA r64 | 139.5 MB | 85.7 ± 1.3 | 139.5 MB | 94.6 ± 0.2 |

## Reading

1. **The 2-bit gap is not about patch size.** At every patch size we measured, LoRA is ahead.
   - LoRA r1 at 2.2 MB is 9.1 points above μ at 22 MB.
   - It is 3.9 points above μ+γ at 44 MB, the best metadata point.
   - More metadata helps (μ → PEQA → μ+γ: 73 → 76 → 79) but stays below even rank-1 LoRA.
   - Spending bytes on code flips buys nothing (E3).
2. **What a byte buys differs by method.** Per-group metadata and code flips act inside the quantization structure:
   - μ and γ affect only the per-(row, group) affine map;
   - a flip moves one weight by one grid step.

   A rank-1 LoRA instead adds a dense direction across the whole weight matrix. At 2 bits, the damage the task needs repaired is apparently such a direction, and per-group affine parameters cannot express it.
3. **Where μ suffices (3 bits), everything ties.** All methods fall within 0.8 points (93.9–94.7), and the cheapest point is LoRA r1. So even in the regime where metadata suffices for accuracy, it is not the smallest patch.
4. **What remains for metadata-only is deployment, not bytes.**
   - μ and γ fold into the native GPTQ zero-point and scale: same kernels, same memory layout, no extra matmul, and patches swap by overwriting a few tensors.
   - LoRA needs a runtime branch, because it cannot be merged into 2/3-bit codes without re-quantizing.
   - Whether that runtime cost matters is E6 (switching latency and logit equality after export), not yet run.

## Implications for the paper

- **H4 as stated is not supported.** It said metadata (± flips) gives the best accuracy per patch byte. Low-rank LoRA dominates the accuracy-vs-bytes curve at 2 bits and ties it at 3 bits, while being 10–20× smaller.
- **The defensible contribution is E0–E2:** when metadata-only adaptation suffices (≥3 bits, or 2 bits at g32), and how well a pre-training probe predicts the gap.
- **E3/E4 are negative results.**
  - Sparse code flips do not rescue the failing cells.
  - On bytes, the native-format methods are strictly worse than a rank-1 LoRA.
  - The only remaining argument for metadata-only is the runtime-format one (E6).

## Caveats

- One model and one task for E4 (Qwen3-1.7B ViGGO). The plan's E4 also lists GradCodeS-like code-only training and LoTA.
  - Code-only flips (E3b, μ frozen) reach 0% at 2-bit.
  - LoTA was not run (see `lota-qaf` notes in E0).
- LoRA ranks use alpha = 2r. Rank 1's picked lr 2e-3 is interior: the grid top, 6e-3, was clearly worse on both cells (51.6% / 89.9%).
- PEQA at 2-bit picked 3e-2, interior to {1e-2, 1e-1}.
