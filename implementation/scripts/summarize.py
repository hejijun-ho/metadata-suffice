"""Aggregate run directories into results/runs.csv and results/summary.md (mean ± std over seeds).

    python scripts/summarize.py [--runs DIR ...] [--out results/]
Works on any copy of runs/ (lab machine or the rsynced local results/runs_<host>)."""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402
from msuff.common import load_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=[common.RUNS])
ap.add_argument("--out", default=os.path.join(common.CODE, "results"))
A = ap.parse_args()

import pandas as pd  # noqa: E402

rows = []
for rdir in A.runs:
    for d in sorted(glob.glob(os.path.join(rdir, "*"))):
        c = load_json(os.path.join(d, "config.json"))
        if not c or not os.path.exists(os.path.join(d, "DONE")):
            continue
        s = load_json(os.path.join(d, "summary.json"), {})
        base = dict(id=os.path.basename(d), model=c["model"], kind=c.get("kind"), task=c["task"], bits=c["bits"], gs=c.get("gs", 64),
                    method=c["method"] + ("grid" if c.get("unit") == "grid" and c["method"] == "mu" else ""),
                    lr=c.get("lr_resolved"), seed=c["seed"], best_step=s.get("best_step"),
                    best_val_ce=s.get("best_val_ce"), last_val_ce=s.get("last_val_ce"),
                    train_time_s=s.get("train_time_s"), patch_bytes=s.get("patch_bytes"))
        p = load_json(os.path.join(d, "probe.json"))
        if p:
            base.update({f"probe_{k}": v for k, v in p.items() if not isinstance(v, dict)})
        for ck in ("base", "last", "best"):
            e = load_json(os.path.join(d, f"eval_{ck}.json"))
            if e:
                r = dict(base, ckpt=ck, acc=100 * e["acc"], acc_loose=100 * e.get("acc_loose", e["acc"]),
                         acc_extract=100 * e.get("acc_extract", e["acc"]), no_stop=100 * e.get("no_stop", 0.0),
                         **{f"cat_{k}": 100 * v for k, v in e["cats"].items()})
                rows.append(r)
if not rows:
    sys.exit("no finished runs")
df = pd.DataFrame(rows)
os.makedirs(A.out, exist_ok=True)
df.to_csv(os.path.join(A.out, "runs.csv"), index=False)


def fmt(g):
    m, sd, n = g.mean(), g.std(), g.count()
    return f"{m:.1f}" if n == 1 else f"{m:.1f}±{sd:.1f} (n={n})"


lines = ["# Results (accuracy %, mean ± std over seeds)\n"]
for exp, sel in [("E0 (instruct)", df.kind == "instruct"), ("E1 (base)", df.kind == "base")]:
    sub = df[sel & df.id.str.match(r"^(E0_|E0b_|E1_|base_)")]
    if sub.empty:
        continue
    for ck in ("best", "last", "base"):
        t = sub[sub.ckpt == ck]
        if t.empty:
            continue
        piv = t.groupby(["model", "task", "bits", "gs", "method"]).acc.apply(fmt).unstack("method")
        lines += [f"\n## {exp} — {ck} checkpoint\n", piv.to_markdown(), ""]
        if exp.startswith("E1"):   # base models often miss the stop token: report first-answer accuracy too
            piv = t.groupby(["model", "task", "bits", "gs", "method"]).acc_extract.apply(fmt).unstack("method")
            lines += [f"\n## {exp} — {ck} checkpoint, acc_extract (first complete answer)\n", piv.to_markdown(), ""]
    if "cat_prior_revert" in sub.columns:
        t = sub[sub.ckpt.isin(["best", "base"])].fillna({"cat_prior_revert": 0.0})
        rev = t.groupby(["model", "task", "bits", "gs", "method"])["cat_prior_revert"].mean()
        lines += [f"\n### {exp} — prior_revert rate (%), best checkpoint\n",
                  rev.unstack("method").round(1).to_markdown(), ""]
sw = df[df.id.str.startswith("E0sweep")]
if not sw.empty:
    lines += ["\n## LR sweep (Qwen3-1.7B ViGGO, seed 0)\n",
              sw.pivot_table(index=["method", "lr"], columns="bits", values=["best_val_ce", "acc"]).round(4).to_markdown()]
with open(os.path.join(A.out, "summary.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
