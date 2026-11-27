# When Does Metadata Suffice?

Research code, experiment records and progress reports for the research plan *When Does Metadata Suffice?*

| path | contents |
|---|---|
| [`implementation/`](implementation/) | GPTQ + two-plane quantized fine-tuning (μ / PEQA / LoRA), job queue, scripts ([README](implementation/README.md)) |
| [`implementation/PROGRESS.md`](implementation/PROGRESS.md) | dated training-progress log |
| [`implementation/results/E0_E1_report.md`](implementation/results/E0_E1_report.md) | results write-up (E0, E1, E0b) |
| [`implementation/results/summary.md`](implementation/results/summary.md), `runs.csv` | auto-generated tables over all runs |
| `implementation/results/runs/<host>/<run>/` | per-run config, summary, eval and val-CE curve (no generations, no weights) |
| `implementation/queues/<host>/` | the job definitions that were run on each lab machine |

Large files (raw generations, weights) are not in git history; they are attached to GitHub Releases.
