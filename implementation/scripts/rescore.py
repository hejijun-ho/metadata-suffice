"""Re-score saved predictions with the current msuff/data.py rules (no GPU, no regeneration).

    python scripts/rescore.py [RUNS_DIR ...]

For every runs/<id>/preds_<ckpt>.jsonl, recomputes the per-item fields and rewrites eval_<ckpt>.json,
keeping its step / val_ce / ckpt / eval_time_s. Safe to run while jobs are in progress (skips runs without DONE)."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, data as D  # noqa: E402
from msuff.evaluate import aggregate  # noqa: E402

dirs = sys.argv[1:] or [common.RUNS]
n = 0
for rd in dirs:
    for d in sorted(glob.glob(os.path.join(rd, "*"))):
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        task = (common.load_json(os.path.join(d, "config.json")) or {}).get("task")
        for pp in glob.glob(os.path.join(d, "preds_*.jsonl")):
            ck = os.path.basename(pp)[len("preds_"):-len(".jsonl")]
            ep = os.path.join(d, f"eval_{ck}.json")
            old = common.load_json(ep)
            if old is None or task is None:
                continue
            recs = []
            for r in common.read_jsonl(pp):
                r.update(D.score(task, r["pred"], r["label"]))
                recs.append(r)
            with open(pp + ".tmp", "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            os.replace(pp + ".tmp", pp)
            new = dict(old, **aggregate(task, recs))
            common.dump_json(new, ep)
            n += 1
print(f"rescored {n} eval files")
