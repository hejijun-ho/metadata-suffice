# Progress log

Newest first. Results tables live in `results/E0_E1_report.md` (write-up) and `results/summary.md` (auto-generated).
Per-run records (config, summary, eval, val-CE curve) are in `results/runs/<host>/<run id>/`.
Job definitions are kept per host in `queues/<host>/*.jsonl`.

## 2026-12-04 (later): E3m done: bits help, but the probe does not pick where

- `e3m_q3` 24/24 done. ViGGO ran on lab5090-0. GSM8K ran on nano5 (new host: Slurm, one H100, job 515605, 3 h 53 min, `scripts/slurm_worker.sh`, `jobq --drain`). Write-up: `results/E3m_report.md`.
- **Upgrading 25% of linear weights to 3-bit g64 and training μ reaches the LoRA r64 level.** ViGGO 79.6 (probe) / 86.2 (random); GSM8K 19.6 / 20.6.
- **At 2–10%, every run stays close to μ-only.**
- **Random linears match or beat the probe's choice at every budget.** The probe puts the bits on late `q_proj` / `k_proj`; random choices put most of them on MLP weights.
- **Uniformly smaller groups match the best mixed run.** E2 μ at 2-bit g64 (2.5 bits/weight) gives 85.1 / 20.7. So the efficient native knob is a finer-grouped shared base, not a targeted per-task upgrade.

## 2026-12-04: direction decided, E3m (native mixed precision) started

- **Decision (with the user): keep the native-format constraint.** The patch must deploy as plain GPTQ with no adapter branch, so LoRA stays a reference, not a remedy. The open question becomes: where μ fails, where should extra *bits* go so that μ suffices again?
- **Why mixed precision.** The E2 damage map is very concentrated. At Qwen3-1.7B 2-bit g128, 5% of linear weights carry ~75% of the weighted error (10% carry ~87%), mostly late-layer `q_proj` / `k_proj` / `v_proj` (layers 24–26). ViGGO and GSM8K probes pick almost the same linears, and `probe_meta` picks the same set as `probe_err`.
- **E3m** (`msuff/mixprec.py`, `scripts/make_jobs_e3m.py`):
  - Re-quantize a budget of linears (2 / 5 / 10 / 25% of weights) at 3-bit g64 in one mixed GPTQ pass, then train μ on every linear.
  - The patch counts the new codes, fp16 scale and zero of the upgraded linears, plus μ.
  - Arms: `probe_err` against `random` (2 seeds at 5 / 10%). Controls: no training, and μ lr 3e-2.
  - Queue `e3m_q3`, 24 jobs, lab5090-0, one worker.
- **Smoke test** (probe 5%): 21 linears upgraded, GPTQ in 67 s. Untrained val CE 12.48 against 14.41 for pure 2-bit g128. Patch 54 MB (31 MB upgrade + 23 MB μ). Peak 6.5 GB.

## 2026-12-02: E3b and E4 complete

- Queue `e4_q3` finished, 52/52 with no failures.
- **E3b** (a true 1% budget, 60 rounds): 0.2–0.4% applied, and slightly worse than μ-only.
  - ViGGO 72.1–72.7; GSM8K 9.2–9.9, val CE 0.612–0.618 against 0.598.
  - Code-only flips reach 0%.
  - E3 is a negative result (`results/E3_report.md`).
- **E4** (accuracy vs patch bytes, ViGGO, 3 seeds per point): `results/E4_report.md`, figure `results/figures/E4_acc_vs_bytes.png`.
  - **2-bit g128:** LoRA r1 (2.2 MB) 82.4 against μ (22 MB) 73.3, PEQA 76.4 and μ+γ (44 MB) 78.5.
  - **3-bit g64:** every method falls within 93.9–94.7, and LoRA r1 at 2.2 MB matches μ at 44 MB.
  - Low-rank LoRA dominates on bytes. Metadata-only's only advantage left is the native runtime format (E6).
- Raw runs and logs: Release `runs-2026-12-02`.

## 2026-12-01 (afternoon): E3 grid done, negative result; E3b + E4 queued

- `e3_q3` finished, 32/32 with no failures. Write-up: `results/E3_report.md`.
- **Under full training, code flips do not move μ on the failing cells.** This holds for every allocation (uniform, random, grad, probe_meta, probe_err, top) and every budget.
  - ViGGO 2-bit g128: 72.0–76.9 against μ-only 71.7–75.0 and LoRA 84–87.
  - GSM8K: 8.6–11.1 against μ-only 10.0–11.1 and LoRA 20–21.
- The probe allocations differ sharply from uniform and grad (late-layer `q_proj` / `k_proj` against MLP), yet give the same outcome. H3 is not supported.
- The 1% budget was cut by backtracking to ~0.06% applied. Queue `e4_q3` (26 jobs, lab5090-0) therefore starts with **E3b**: 1% split into 60 rounds, arms uniform / probe_meta / grad on both cells, plus code-only flips.
- **E4** (accuracy vs patch bytes, ViGGO 2-bit g128 and 3-bit g64) follows in the same queue: LoRA r ∈ {1, 4, 16}, PEQA and μ+γ, each with an lr sweep.

## 2026-12-01: lr check done, E3 started

- **μ lr 3e-1 check.** All 15 2-bit cells that chose the grid-top lr 1e-1 now have a 3e-1 run: 6 in E0b, 9 in queue `e2_lrchk`.
  - 3e-1 diverges in every one: best val CE 0.83–4.98 against 0.02–0.65 at 1e-1, test acc 0–2%.
  - So the 2-bit gaps stand; `E2_report.md` §4 is updated.
- **E3 code flips** (`msuff/flips.py`, `train.py --flip_*`): flips of ±1 code step against the gradient, in 9 rounds at 10–50% of training, each round backtracked on held-out train batches.
  - **Dev runs:** Qwen3-1.7B ViGGO 2-bit g128, 80 steps, 0.1% budget; μ-only val CE 0.596.
  - **Gradient-ranked selection fails.** Top flips by |G|s − ½Fs² land on the most sensitive weights and interact far beyond the diagonal model. Applying all of them raised held-out loss 5.1 → 8.5, even after the fixes below, and only ~150–200 per round survive backtracking.
  - **Bugs fixed along the way:**
    - `F` must be built from the same summed loss as `G`; with the mean loss it is ~N tokens too small.
    - Diversity caps per row and column.
  - **Random positions moved against the gradient work:** ~0.5–0.8 M flips accepted, val CE 0.552–0.579 for every allocation.
  - So E3 arms differ only in the **per-layer allocation**: uniform, random, grad (∝ Σ|G|s), probe_meta and probe_err, with positions random inside a layer. Gradient top-K is kept as the ablation arm `top`.
- **Grid** `queues/lab5090-0/e3_q3.jsonl` (32 jobs, one at a time on lab5090-0, ≤16 GB, sharing the GPU with another session):
  - Cells: Qwen3-1.7B ViGGO and GSM8K, 2-bit g128.
  - Budgets: 0.01%, 0.1%, 1%.
  - 5 arms at every budget, plus `top` at 0.1%.
  - μ at lr 1e-1, seed 1, matching `E0b2_*_mu_s1`.
- `export_runs.py` now also keeps `flips.json`.

## 2026-11-30: E2 complete

- Queue `e2h_q3-4b_c` on lab5090-0 finished, 29/29 with no failures. All 64 E2 cells now have both a probe and a gap. `results/E2_report.md` is updated with the final numbers.
- Qwen3-4B passes at 3 bits for every group size (g128 −0.4 / +1.1, g256 −0.6 / +1.3) and at 4-bit g128 (−0.4 / +1.9). The candidate held-out boundary cells all pass, so held-out still has no boundary cell. "bits = 2" stays at 1.00 held-out, as does `kl`; `dmg` drops to 0.88 from 2 false alarms on Qwen3-4B g256.
- The false alarms come from one layer: Qwen3-4B `layers.6.mlp.down_proj` at g256 carries 57% of the weighted error at 3 bits, all of it a per-group constant (meta_irr 0). `meta_dmg` is unaffected. This is relevant for E3 allocation.
- Held-out regression with all 24 cells: `ce_q` ρ 0.82, MAE 3.0; Qwen3-4B alone recovers to ρ 0.81 (was 0.39 at n=7).
- Raw runs and logs: Release [`runs-2026-11-30`](https://github.com/hejijun-ho/metadata-suffice/releases/tag/runs-2026-11-30).

## 2026-11-30: E2 resumed on lab5090-0

- Resumed on lab5090-0 only; lab4090 and lab5090-1 stay free. All 25 remaining Qwen3-4B held-out jobs moved to `queues/lab5090-0/e2h_q3-4b_c.jsonl`:
  - From lab5090-1: ViGGO w3g256 (LoRA s0/s1, μ s1), GSM8K w3g256 and both w4g128 blocks (21 jobs).
  - From lab4090: GSM8K w3g128 (μ lr1e-1, LoRA s0/s1, μ s1; 4 jobs).
  - Plus prep and 3 quant jobs. The Qwen3-4B snapshot is the same revision on all hosts.
- The 5 finished μ lr-sweep runs those blocks depend on were copied over as records only, marked with `NOTE` "copied from <host>". `--lr from:` can then select without rerunning them, and `analyze_e2.py` counts each copied run only at its origin.
- The moved jobs were removed from the lab5090-1 and lab4090 queue files, so a restart there cannot run them twice.
- 2 workers, gated at 17 GB of free GPU memory, since 4B training takes 12–16 GB.

## 2026-11-29 (evening): paused, conclusions written

- **All E2 GPU work stopped** to free lab5090-1 for another experiment. lab4090, lab5090-0 and lab5090-2 were already in use by others.
  - The in-flight job was killed and requeued.
  - Remaining: 21 Qwen3-4B jobs on lab5090-1 (`e2h_q3-4b`) and 4 on lab4090 (`e2h_q3-4b_b`). Resume steps are in `results/E2_report.md` §5.
- **Conclusions written up in `results/E2_report.md`.** Data: 59 cells, with the dev models complete, Qwen2.5-3B complete and Qwen3-4B at 7/12.
  - RQ1: μ fails at 2 bits unless g = 32, and marginally at 3-bit g ≥ 128 on the small models.
  - RQ2: probes rank cells well within a model. Across models, `ce_q` is best (held-out ρ 0.84, MAE 3.1). The offset-vs-low-rank decomposition adds nothing over total damage.
  - For the "does μ suffice" decision, held-out accuracy is 1.00 for `kl` and 0.95 for `dmg`. But "bits = 2" also scores 1.00, because the held-out set has no boundary cells yet.
- Raw generations and logs published as Release [`runs-2026-11-29`](https://github.com/hejijun-ho/metadata-suffice/releases/tag/runs-2026-11-29), one tarball per host, including lab5090-1's logs.
- `analyze_e2.py` gained a decision-rule section that compares probes with bit-width baselines.
- Caveat found while writing: 15/28 2-bit cells selected μ lr 1e-1, the top of the E2 grid. A 3e-1 check is still needed for g256 and the held-out models.

## 2026-11-29 (afternoon): Qwen2.5-3B held-out complete

- The `e2h_q25-3b` queue on lab5090-0 finished (91/91), giving 12 held-out cells. Analysis now covers 51 cells.
- **Held-out test**, fitted on the dev models only (Qwen2.5-3B, n=12):
  - `ce_q`: Spearman ρ +0.92, MAE 2.7 pts.
  - Weight-damage probes: ρ +0.79, MAE 4.5 pts.
  - KL: ρ +0.74, MAE 4.3 pts.
- The task-level CE of the quantized model is the best single predictor so far. The weight-space probes (including meta−lora) rank well but are no better than plain total damage.
- lab5090-0 and lab5090-2 are now in use for homework runs until about 19:00. My idle workers on lab5090-0 were stopped, and nothing of mine runs there.

## 2026-11-29 (later): E2 second pass, first held-out test

- **35 cells** with a gap and a probe:
  - 18 Qwen3-1.7B and 9 Qwen2.5-1.5B (dev).
  - 8 Qwen2.5-3B (held-out, 2 seeds each).
  - Including the new 2-bit g32/g256 configs.
- **Group size dominates at 2 bits.** g32 almost closes the gap and g256 widens it:
  - Qwen2.5-1.5B ViGGO: −1.2 / −13.4 / −21.5 / −29.1 at g32 / 64 / 128 / 256.
  - Qwen3-1.7B ViGGO: −3.2 / −3.3 / −12.8 / −16.9.
  - Qwen3 GSM8K: −3.1 / −5.0 / −10.1 / −10.2.
- **Held-out test** (fit gap ≈ a + b·log(probe) per task on both dev models, then predict Qwen2.5-3B):
  - Weight-damage probes (dmg / meta_dmg / lora_dmg / meta−lora): Spearman ρ +0.81, MAE about 5 pts.
  - Task-level CE of the quantized model (`ce_q`): ρ +0.93, MAE 3.7 pts.
  - So the ranking of configs transfers to an unseen model, but the absolute gap is off by about 5 pts.
- **Absolute damage levels are model-specific.** Qwen2.5-3B 2-bit has dmg 0.11–0.15, against 0.37–0.43 for Qwen3-1.7B, yet a larger gap (ViGGO g256 −23.0 vs −16.9).
- The damage probes are still nearly collinear with one another. meta_irr and lora_irr (the damage fractions, not levels) are clearly worse predictors. So far the probes measure *how much* damage there is, not *what kind*.
- **Fixes:**
  - `evaluate.prior_probe` also ran out of memory on GSM8K on lab2. It now applies the LM head in chunks; a re-run on lab4090 reproduced the earlier probe.json to 5 digits.
  - Qwen3-4B probes and training ran out of memory on lab5090-1 with three workers on one 32 GB card. That host now runs one 4B worker plus the 1.7B queue.
  - lab4090 (free again) took the 4B 3/4-bit blocks and the failed 2-bit probes (`queues/lab4090/e2h_q3-4b_b.jsonl`).
- `analyze_e2.py` ignores the abandoned lab5090-1 `E0b2_q25-*` copies; the E0b2R reruns are the valid ones.
- lab4090 was handed back to the homework runs again, for an open-ended time.
  - Before it stopped it finished the 6 Qwen3-4B 2-bit probes and the ViGGO w3g128 block.
  - Its 24 unstarted w3g256 and w4g128 jobs went back to lab5090-1's `e2h_q3-4b` queue.
  - The half-done GSM8K w3g128 block (4 jobs) stays queued on lab4090.

## 2026-11-29: first E2 probe analysis

- lab4090's E2 workers were paused for about 2.5 h so the GPU could be used for another course's homework, then restarted. No job was lost.
- lab4090 was then given up again, for about 11 h of homework runs.
  - Its 20 Qwen3-1.7B probes were all done. The remaining 48 training jobs (none finished yet) plus the quant and prep jobs moved to lab5090-1 as `queues/lab5090-1/e2_q3m.jsonl`, with 1 worker.
  - lab5090-1 had rebooted again (third time). Its `e2h_q3-4b` queue was unlocked and restarted with 2 workers, gated at 10 GB of free GPU memory.
- **Probe OOM on lab2 (12 GB):** the 8 Qwen2.5 GSM8K probes ran out of memory on the full-vocab fp32 logits of the long GSM8K responses.
  - Fix: `probe.py` now applies the LM head in chunks of 512 response tokens. The numbers are the same, only the memory use changes.
  - The 8 probes were requeued.
- **First analysis** (`scripts/analyze_e2.py` → `results/E2_analysis.md`, `results/e2_cells.csv`). It covers the 21 dev cells that already have a gap and a probe; the Qwen2.5 GSM8K probes and the new g32/g256 cells are still running.
  - Within each model, every weight-damage probe ranks the gaps well:
    - Qwen3: Spearman ρ ≈ −0.75 to −0.81 for dmg, meta_dmg and lora_dmg.
    - GSM8K across both models: −0.82.
    - Qwen2.5 ViGGO: −0.36. Its 3/4/8-bit gaps are all within 1.5 pts (seed noise), so only the two 2-bit cells carry signal there.
  - The relationship has a threshold, not a slope. The gap stays within about 2 pts up to dmg ≈ 0.1 (3-bit), then opens up at 2 bits (dmg 0.25–0.41).
  - **Absolute levels do not transfer across models.** Qwen2.5 ViGGO 2/64 has lower damage than Qwen3 ViGGO 2/64 (dmg 0.25 vs 0.37) but a far larger gap (−13.4 vs −3.3). Fitting on one model and testing on the other keeps the ranking (ρ +0.36 / +0.75) but has an MAE of about 5 pts.
  - Task-level ΔCE is a weak predictor (ρ −0.38): at 3/4 bits it is noisy and sometimes negative. The prior probe has no consistent sign.
  - The separate probes are not yet distinguishable from one another (dmg, meta_dmg, lora_dmg and meta−lora are nearly collinear across these cells). The new g32/g256 configs and the held-out models are what can separate them.
- `layers.json` (per-linear damage map, ~64 KB) is now exported with each probe record, as E3 input.

## 2026-11-28 (later): pivot and E2 launched

**Pivot**, following the plan's decision tree under "E1: no → the failure has another cause → retitle to that factor, keep the pipeline".
- E0 and E1 did not support prior retention (H1). Base ≥ instruct, and 8/16-bit do not fail.
- E0b found the real failure regime: quantization damage, meaning 2 bits and larger groups.
- RQ1–RQ3 keep their structure, with damage in place of prior retention:
  - RQ1: when does metadata-only fail? Under heavy damage.
  - RQ2: can a pre-training damage probe predict the μ − LoRA gap?
  - RQ3: place code flips where the probe says the damage is that metadata cannot fix.

**E2 design** (`scripts/make_jobs_e2.py`, `scripts/probe.py`)
- Target: gap = acc(μ, tuned lr) − acc(LoRA r64), per (model, task, bits, group).
- Probes, forward-only, on task val data:
  - Task-level: CE of the quantized model, ΔCE vs bf16, and KL(bf16‖quant) on the response tokens.
  - First-token prior probe.
  - Weight-space damage weighted by the task's input second moments: total relative damage `dmg`; the part a
    per-group offset (= μ) cannot remove, `meta_dmg`; and the part a rank-64 correction (= LoRA) cannot remove, `lora_dmg`.
  - Main hypothesis: gap ∝ −(meta_dmg − lora_dmg).
  - A per-linear damage map (`layers.json`) is saved as the E3 allocation input.
- Dev models (Qwen3-1.7B, Qwen2.5-1.5B):
  - Configs already run: 2/64, 2/128, 3/64, 3/128, 4/64, 4/128, 8/64.
  - New configs: 2/32, 2/256, 3/256. For each, μ lr is selected per cell from {1e-2, 3e-2, 1e-1} by best val CE (`--lr from:<prefix>`), then μ seeds 1–2 and LoRA seeds 0–2.
- Held-out models (Qwen3-4B, Qwen2.5-3B):
  - Configs: 2/64, 2/128, 2/256, 3/128, 3/256, 4/128.
  - μ lr selection, then μ seed 1 and LoRA seeds 0–1.
  - The predictor is fitted on the dev models only.
- Placement:

  | host | queue | jobs | workers |
  |---|---|---|---|
  | lab4090 | `e2_q3` | 78 | 2 |
  | lab2 | `e2_q25` | 78 | 1 |
  | lab5090-1 | `e2h_q3-4b` | 91 | 2 |
  | lab5090-0 | `e2h_q25-3b` | 91 | 2 |

  lab5090-0's workers wait until another user's vLLM job frees the GPU.
- Smoke tests on lab2:
  - The probe takes about 40 s and 4.9 GB for a 1.5B model.
  - `--lr from:` picked 3e-2 for Qwen2.5 ViGGO w2g64, the same lr as the manual selection.
- Code change: a dense (bf16) QLinear with nothing trainable now uses its weight directly instead of caching a second copy, so the probe can hold the bf16 and quantized models together. The numerics are unchanged.

## 2026-11-28

- **E0b final.** The Qwen2.5 2-bit μ 3-seed reruns finished.
  - Final 2-bit gaps (μ − LoRA, tuned lr): Qwen3 −3.3 / −12.8 on ViGGO g64 / g128 and −5.0 / −10.1 on GSM8K g64 / g128.
    Qwen2.5 −13.4 / −21.5 on ViGGO and −5.3 / −6.7 on GSM8K.
  - μ-only fails at 2 bits (3/4 bits stay within about 2 pts), and the failure is worse at g128. Details are in `results/E0_E1_report.md` §E0b.
- The Qwen2.5 reruns ran on these hosts:
  - lab2 runs g64 at lr 3e-2 (`queues/lab2/e0b2R_lab2.jsonl`).
  - lab4090 runs g128 at lr 1e-1 (`queues/lab4090/e0b2R_lab4090.jsonl`).
- **Why they moved:**
  - lab5090-1 went offline twice (2026-11-27 and 2026-11-28), so its first copy of these reruns (`e0b2_lab5090-1`) was abandoned.
  - lab5090-0 is busy with another user's vLLM job, which holds about 32 GB.
- **Quant consistency check:** I re-quantized on lab2 (GPTQ is seeded) and ran a LoRA control (ViGGO 2-bit g64, seed 0). It scored 90.6, against 88.4–89.3 on the original lab5090-1 quant. That is within seed noise, so the LoRA references stay valid.
- The repository went public: <https://github.com/hejijun-ho/metadata-suffice>.
- Raw generations and training logs were published as Release [`runs-2026-11-28`](https://github.com/hejijun-ho/metadata-suffice/releases/tag/runs-2026-11-28), one tarball per host.

## 2026-11-27

- **2-bit μ lr sweep** at seed 0, lr ∈ {3e-3, 1e-2, 3e-2, 1e-1, 3e-1}, selected by best val CE:
  - Qwen3: 1e-1 in all four (task, group) cells.
  - Qwen2.5: 3e-2 for g64, 1e-1 for g128.
  - 3e-1 diverges or degrades everywhere, so the optimum lies inside the range searched.
- **Qwen3 2-bit μ 3-seed reruns** at lr 1e-1 are done (`E0b2_q3-1.7b_*`).
- **E0b** finished: 128 runs across 2-bit g64/g128 and 3/4-bit g128, with μ and LoRA at 3 seeds each. At the default μ lr (1e-2), 2-bit looked like a large μ failure (−11 to −56 pts). The LR check showed μ was under-trained there, which prompted the sweep above.

## 2026-11-26

- E0 (3 vs 4 bit, mugrid / mu / peqa / lora) and E1 (base vs instruct, 3/4/8/16 bit) are done.
- Scoring fixes went into `extract_first`, and all eval files were rescored.
- Outcome: μ-only is within 2 pts of LoRA in every cell. The write-up is `results/E0_E1_report.md`.

## 2026-11-24 – 25

- Standalone GPTQ, two-plane QLinear and training/eval pipeline written, with CPU tests.
- Lab hosts set up, with jobs run in conda env `msuff` inside tmux.
- lab5090-0 and lab5090-1 hard-rebooted during the first GPTQ runs.
