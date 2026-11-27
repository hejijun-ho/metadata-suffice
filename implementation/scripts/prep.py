"""Download task data, models and the C4 calibration shard.
    python scripts/prep.py --models q3-1.7b q3-1.7b-base --tasks viggo gsm8k [--out RUN_DIR]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=[])
ap.add_argument("--tasks", nargs="*", default=list(common.TASKS))
ap.add_argument("--c4", action="store_true")
ap.add_argument("--out", default=None)
A = ap.parse_args()

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

from msuff import data as D  # noqa: E402

for t in A.tasks:
    paths = D.prepare(t)
    print(t, {k: len(D.load_split(t, k)) for k in paths})
for m in A.models:
    for repo in {common.MODELS[m]["hf"], common.MODELS[m]["tok"]}:
        p = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
        print(m, repo, p)
if A.c4:
    print(hf_hub_download("allenai/c4", "en/c4-train.00001-of-01024.json.gz", repo_type="dataset"))
if A.out:
    os.makedirs(A.out, exist_ok=True)
    open(os.path.join(A.out, "DONE"), "w").close()
