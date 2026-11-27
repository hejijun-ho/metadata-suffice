# When Does Metadata Suffice? — implementation

Implementation of the research plan `project_plan/研究計畫_When-Does-Metadata-Suffice.pdf`.
This is a standalone PyTorch + transformers rewrite. The old LoTA-QAF stack (torch 2.6 cu124 with a pinned
GPTQModel) does not run on the RTX 5090 (sm_120), so nothing from it is imported. Only the task prompts and
scoring rules are carried over (the ViGGO prompt, and the original metrics for ViGGO and GSM8K strict).

## Layout

```
implementation/
├── msuff/
│   ├── common.py     paths ($MSUFF_ROOT, default ~/msuff), model registry, IO
│   ├── data.py       splits, ONE prompt format for train+eval, scoring, failure taxonomy
│   ├── gptq.py       GPTQ (asym, group 64, C4 128×2048), packed checkpoint, ref4 unit
│   ├── qlinear.py    two-plane quantized linear: codes q | metadata (s, z) + mu / gamma / LoRA
│   ├── model.py      HF model -> QLinear swap, trainable-state save/load, patch bytes
│   └── evaluate.py   greedy test-set eval, val CE, first-token prior probe
├── scripts/
│   ├── prep.py  quantize.py  train.py  select_lr.py  make_jobs.py  summarize.py
│   └── jobq.py       resumable job queue (tmux workers, mkdir locks, deps)
├── tests/test_core.py  CPU tests (custom backward == autograd, native export exact, GPTQ < RTN)
├── launch.sh         sync / workers / status / pull for the lab machines
└── results/          pulled run records + summary tables (no weights)
```

## Key definitions

* **Code plane**: `q` (uint8 codes, frozen in E0–E2). **Metadata plane**: per-(output, 64-group) `s`, `z`.
* `W = s(1+γ)(q − z) + unit·μ`. μ-only = zero-point offset (native: fp16 zero `z' = z − unit·μ/s'`);
  PEQA = γ only (native: `s' = s(1+γ)`). The deployed model stays in GPTQ layout with no extra hook.
* `unit = grid` (μ in grid steps of the current bit-width) reproduces the LoTA-QAF setup.
  `unit = ref4` uses a bit-width-independent unit, the 4-bit step of the original fp group.
  This matters for H1: under `grid`, the same Adam lr moves 3-bit weights about 2.1× further than 4-bit
  weights, so "3-bit beats 4-bit" could just be an effective-lr artefact. E0 runs both.
* Prompt: chat template with a single user turn and no system message, `enable_thinking=False` (Qwen3).
  Loss on the response + `<|im_end|>` only. Evaluation uses exactly the same prompt.
* Failure taxonomy per test item: `correct / wrong_fn / wrong_attr / prior_revert / format_error` (ViGGO).
  GSM8K uses `correct / wrong_answer / prior_revert / format_error`, plus a loose (last-number) metric.
  Raw outputs are kept in `preds_*.jsonl`.
* Protocol for every method: batch 8, 1 epoch, val CE every 50 steps on 256 held-out examples. Both the
  **last** and the **best-val** checkpoints are evaluated on the full test set.

## Experiments queued (E0 + E1)

See the docstring of `scripts/make_jobs.py`. There is one queue per model family:
Both queues currently run on lab4090 (`--queue q3 q25`, q3 first). lab5090-0/1 hard-rebooted during GPTQ on 2026-11-24 and are on hold.
The LR sweep runs on the dev combo (Qwen3-1.7B ViGGO 3/4-bit). `select_lr` writes `runs/_lr_choice.json`.
The q25 queue's tuned jobs wait for that file, which is copied over from lab5090-1:

```bash
scp lab5090-1:msuff/runs/_lr_choice.json /tmp/lr.json && scp /tmp/lr.json lab5090-0:msuff/runs/_lr_choice.json
```

## Usage

```bash
./launch.sh sync lab5090-1                 # push code
./launch.sh workers lab5090-1 q3 3         # tmux session "msuff", windows w0..w2, conda env "msuff"
./launch.sh status lab5090-1 q3
./launch.sh pull lab5090-1 && python3 scripts/summarize.py --runs results/runs_lab5090-* --out results
```
On a host: `tmux attach -t msuff`; logs are in `~/msuff/logs/<job>.log`; touching `~/msuff/queue/STOP` makes
idle workers exit.
