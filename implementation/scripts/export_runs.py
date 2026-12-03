"""Copy the small per-run records of pulled run dirs into the git-tracked tree results/runs/<host>/<id>/.

    python scripts/export_runs.py                 # all results/runs_<host>/ -> results/runs/<host>/

Kept: config.json, summary.json, eval_*.json, metrics.jsonl, probe.json, *lr_choice.json, NOTE, DONE/FAILED markers.
Dropped: preds_*.jsonl (about 1 GB in total; raw generations stay on the lab machines and in results/runs_<host>/)
and weights. Absolute home paths in the records are replaced by $MSUFF_ROOT.
"""
import glob
import os
import re
import shutil

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "results")
KEEP = re.compile(r"^(config\.json|summary\.json|eval_\w+\.json|metrics\.jsonl|probe\.json|layers\.json|flips\.json|_?lr_choice\.json|NOTE|DONE|FAILED)$")
HOME = re.compile(r"/(?:home|work)/[^/\"\s]+/msuff")

n = 0
for src in sorted(glob.glob(os.path.join(SRC, "runs_*"))):
    host = os.path.basename(src)[len("runs_"):]
    for d in sorted(glob.glob(os.path.join(src, "*"))):
        if not os.path.isdir(d):
            if KEEP.match(os.path.basename(d)):
                os.makedirs(os.path.join(SRC, "runs", host), exist_ok=True)
                shutil.copy(d, os.path.join(SRC, "runs", host, os.path.basename(d)))
            continue
        out = os.path.join(SRC, "runs", host, os.path.basename(d))
        for f in os.listdir(d):
            if not KEEP.match(f):
                continue
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(d, f), errors="ignore") as fi:
                txt = HOME.sub("$MSUFF_ROOT", fi.read())
            with open(os.path.join(out, f), "w") as fo:
                fo.write(txt)
        n += 1
print(f"exported {n} run dirs to results/runs/")
