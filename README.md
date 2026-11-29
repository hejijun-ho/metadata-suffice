# When Does Metadata Suffice?

Research code, experiment records and progress reports for the research plan
[`project_plan/研究計畫_When-Does-Metadata-Suffice.pdf`](project_plan/研究計畫_When-Does-Metadata-Suffice.pdf).

| path | contents |
|---|---|
| [`implementation/`](implementation/) | GPTQ + two-plane quantized fine-tuning (μ / PEQA / LoRA), job queue, scripts ([README](implementation/README.md)) |
| [`implementation/PROGRESS.md`](implementation/PROGRESS.md) | dated training-progress log |
| [`implementation/results/E2_report.md`](implementation/results/E2_report.md) | **current conclusions** (E0–E2: when μ-only fails, can probes predict it) |
| [`implementation/results/E2_analysis.md`](implementation/results/E2_analysis.md), `e2_cells.csv` | E2 probe-vs-gap tables (auto-generated) |
| [`implementation/results/E0_E1_report.md`](implementation/results/E0_E1_report.md) | results write-up (E0, E1, E0b) |
| [`implementation/results/summary.md`](implementation/results/summary.md), `runs.csv` | auto-generated tables over all runs |
| `implementation/results/runs/<host>/<run>/` | per-run config, summary, eval and val-CE curve (no generations, no weights) |
| `implementation/queues/<host>/` | the job definitions that were run on each lab machine |

Raw generations (`preds_*.jsonl`) and training logs are not in git history. They are attached to
[GitHub Releases](https://github.com/hejijun-ho/metadata-suffice/releases) as one `runs_<host>.tar.gz` per lab machine.
Each tarball contains `runs/` and `logs/`, with home paths replaced by `~`.
