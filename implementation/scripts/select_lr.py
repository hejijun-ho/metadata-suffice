"""Pick one learning rate per method from the dev-combo sweep (by held-out val CE only, never test).

    python scripts/select_lr.py --sweep E0sweep --out RUN_DIR

Reads runs/<sweep>_* (config.json + summary.json), groups by method (or --key_by method+unit),
averages best_val_ce over the swept bit-widths, picks the argmin and writes runs/_lr_choice.json."""
import argparse
import collections
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402
from msuff.common import dump_json, load_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", required=True, help="run-id prefix of the sweep jobs")
ap.add_argument("--out", default=None)
A = ap.parse_args()

table = collections.defaultdict(lambda: collections.defaultdict(list))
for d in sorted(glob.glob(os.path.join(common.RUNS, A.sweep + "_*"))):
    c, s = load_json(os.path.join(d, "config.json")), load_json(os.path.join(d, "summary.json"))
    if not c or not s or not os.path.exists(os.path.join(d, "DONE")):
        continue
    table[c["method"]][c["lr_resolved"]].append(s["best_val_ce"])
choice = {}
for m, by_lr in table.items():
    means = {lr: sum(v) / len(v) for lr, v in by_lr.items()}
    lr = min(means, key=means.get)
    choice[m] = dict(lr=lr, val_ce=means[lr], all={str(k): v for k, v in sorted(means.items())},
                     n={str(k): len(v) for k, v in by_lr.items()})
    print(m, choice[m])
dump_json(choice, os.path.join(common.RUNS, "_lr_choice.json"))
if A.out:
    os.makedirs(A.out, exist_ok=True)
    dump_json(choice, os.path.join(A.out, "lr_choice.json"))
    open(os.path.join(A.out, "DONE"), "w").close()
