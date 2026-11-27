# Progress log

Newest first. Results tables live in `results/E0_E1_report.md` (write-up) and `results/summary.md` (auto-generated).
Per-run records (config, summary, eval, val-CE curve) are in `results/runs/<host>/<run id>/`.
Job definitions are kept per host in `queues/<host>/*.jsonl`.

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
