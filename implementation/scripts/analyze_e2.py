"""E2 analysis: do pre-training probes predict the μ − LoRA gap?

    python scripts/analyze_e2.py            # reads results/runs/<host>/*, writes results/E2_analysis.md + results/e2_cells.csv

A cell is (model, task, bits, gs). Its gap is mean acc(μ) − mean acc(LoRA) at the best checkpoint, in points.

μ runs use the tuned lr:
- At 2 bits: the per-cell selected lr, i.e. the tuned reruns (E0b2 / E0b2R / E2 *_mu_s*) plus the seed-0 sweep run at
  that same lr (E0blr / E0blrL2 / E2 *_mu_lr*).
- Elsewhere: the default lr ("auto" = 1e-2) from E0 / E0b / E1.

LoRA runs are r64 at lr 2e-4 (lr "auto" or "2e-4") from E0 / E0b / E1 / E2. Sweep-only runs (E0sweep, the E0blr LoRA lr
probes) are ignored. Only instruct models with probes enter.

Correlations:
- Spearman ρ (rank) between each probe and the gap, over all cells and within each model.
- A leave-one-model-out check: fit gap ~ log(probe) on one dev model, report the rank correlation and MAE on the other.
"""
import collections
import csv
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs")
PROBES = ["dmg", "meta_dmg", "lora_dmg", "meta_minus_lora", "meta_irr", "lora_irr", "dce", "kl", "ce_q",
          "prior_gap", "prior_ce"]
TRAIN_PREFIX = {"E0", "E0b", "E0b2", "E0b2R", "E1", "E2"}
SWEEP_PREFIX = {"E0blr", "E0blrL2"}


def load():
    runs, probes = [], {}
    for cp in glob.glob(os.path.join(RUNS, "*", "*", "config.json")):
        d = os.path.dirname(cp)
        rid = os.path.basename(d)
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        note = os.path.join(d, "NOTE")
        if os.path.exists(note) and open(note).read().startswith("copied from"):
            continue                                     # record copied to another host for --lr from:; counted at its origin
        cfg = json.load(open(cp))
        key = (cfg["model"], cfg["task"], int(cfg["bits"]), int(cfg["gs"]))
        pre = rid.split("_")[0]
        if pre == "E2probe":
            probes[key] = json.load(open(os.path.join(d, "probe.json")))
            continue
        ev = os.path.join(d, "eval_best.json")
        if not os.path.exists(ev):
            continue
        sm = json.load(open(os.path.join(d, "summary.json")))
        runs.append(dict(id=rid, pre=pre, key=key, method=cfg["method"], lr=str(cfg["lr"]),
                         lr_res=float(sm.get("lr", 0) or 0), seed=int(cfg["seed"]),
                         acc=100 * json.load(open(ev))["acc"], val=sm.get("best_val_ce")))
    return runs, probes


def cells(runs):
    by = collections.defaultdict(list)
    for r in runs:
        by[r["key"]].append(r)
    out = {}
    for key, rs in by.items():
        lora = [r for r in rs if r["method"] == "lora" and r["pre"] in TRAIN_PREFIX and r["lr"] in ("auto", "2e-4")]
        tuned = [r for r in rs if r["method"] == "mu" and (r["pre"] in ("E0b2", "E0b2R") or
                                                         (r["pre"] == "E2" and "_mu_s" in r["id"]))]
        if any(r["pre"] == "E0b2R" for r in tuned):    # E0b2 copies on lab5090-1 were abandoned (host down) and redone as E0b2R
            tuned = [r for r in tuned if r["pre"] == "E0b2R"]
        if tuned:
            lr = tuned[0]["lr_res"]
            sweep0 = [r for r in rs if r["method"] == "mu" and r["seed"] == 0 and abs(r["lr_res"] - lr) < 1e-9 and
                      (r["pre"] in SWEEP_PREFIX or (r["pre"] == "E2" and "_mu_lr" in r["id"]))]
            mu = tuned + ([] if any(r["seed"] == 0 for r in tuned) else sweep0[:1])
        elif key[2] == 2:
            continue                                     # 2-bit without a tuned lr: the default lr under-trains μ
        else:
            mu = [r for r in rs if r["method"] == "mu" and r["pre"] in TRAIN_PREFIX and r["lr"] == "auto"]
            lr = mu[0]["lr_res"] if mu else None
        if not mu or not lora:
            continue
        seeds = sorted({r["seed"] for r in mu})
        if len(seeds) != len(mu):
            sys.exit(f"duplicate μ seeds in {key}: {[r['id'] for r in mu]}")
        m_mu = sum(r["acc"] for r in mu) / len(mu)
        m_lo = sum(r["acc"] for r in lora) / len(lora)
        out[key] = dict(mu=m_mu, lora=m_lo, gap=m_mu - m_lo, n_mu=len(mu), n_lora=len(lora), mu_lr=lr)
    return out


def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sab / (sa * sb) if sa and sb else float("nan")


def spearman(a, b):
    return pearson(rank(a), rank(b))


def fit(x, y):                                           # least squares y = a + b x
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x)
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sxx if sxx else 0.0
    return my - b * mx, b


def tx(v):                                               # log for the scale-free damage probes
    return math.log(max(v, 1e-12))


def main():
    runs, probes = load()
    gaps = cells(runs)
    rows = []
    for key in sorted(set(gaps) & set(probes)):
        rows.append(dict(model=key[0], task=key[1], bits=key[2], gs=key[3], **gaps[key],
                         **{p: probes[key][p] for p in PROBES}))
    missing = sorted(k for k in probes if k not in gaps)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "e2_cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    L = ["# E2: probe vs gap (auto-generated by scripts/analyze_e2.py)", "",
         f"{len(rows)} cells with both a gap and a probe. Probes without a gap yet: {len(missing)}.", "",
         "## Spearman ρ(probe, gap)", "",
         "A negative ρ means more damage → μ falls further behind LoRA. Within-task columns control for the task "
         "difference in accuracy scale.", ""]
    groups = [("all", lambda r: True)]
    for m in sorted({r["model"] for r in rows}):
        groups.append((m, lambda r, m=m: r["model"] == m))
    for t in sorted({r["task"] for r in rows}):
        groups.append((t, lambda r, t=t: r["task"] == t))
    L.append("| probe | " + " | ".join(f"{g} (n={sum(map(f, rows))})" for g, f in groups) + " |")
    L.append("|---" * (len(groups) + 1) + "|")
    for p in PROBES:
        cellsx = []
        for g, f in groups:
            sub = [r for r in rows if f(r)]
            cellsx.append(f"{spearman([r[p] for r in sub], [r['gap'] for r in sub]):+.2f}" if len(sub) >= 4 else "–")
        L.append(f"| {p} | " + " | ".join(cellsx) + " |")

    L += ["", "## Cross-model transfer (fit on one dev model, test on the other)", "",
          "gap ≈ a + b·log(probe), fitted per task on the source model. Columns: test-side Spearman ρ and MAE (pts).", "",
          "| probe | " + " | ".join(f"{s}→{t}" for s, t in [("q3-1.7b", "q25-1.5b"), ("q25-1.5b", "q3-1.7b")]) + " |",
          "|---|---|---|"]
    for p in PROBES:
        if p.startswith("prior"):
            continue
        outs = []
        for src, dst in [("q3-1.7b", "q25-1.5b"), ("q25-1.5b", "q3-1.7b")]:
            pred, true = [], []
            for t in ("viggo", "gsm8k"):
                a = [r for r in rows if r["model"] == src and r["task"] == t]
                b = [r for r in rows if r["model"] == dst and r["task"] == t]
                if len(a) < 3 or not b:
                    continue
                c0, c1 = fit([tx(r[p]) for r in a], [r["gap"] for r in a])
                pred += [c0 + c1 * tx(r[p]) for r in b]
                true += [r["gap"] for r in b]
            outs.append(f"ρ {spearman(pred, true):+.2f}, MAE {sum(abs(x - y) for x, y in zip(pred, true)) / len(true):.1f}"
                        if len(true) >= 4 else "–")
        L.append(f"| {p} | " + " | ".join(outs) + " |")

    DEV = ("q3-1.7b", "q25-1.5b")
    held = sorted({r["model"] for r in rows} - set(DEV))
    if held:
        L += ["", "## Held-out test (fit on both dev models, per task; predict held-out models)", "",
              "gap ≈ a + b·log(probe). This is the plan's E2 test: nothing from the held-out models is used in the fit.", "",
              "| probe | " + " | ".join(f"{m}" for m in held) + " | all held-out |", "|---" * (len(held) + 2) + "|"]
        for p in PROBES:
            if p.startswith("prior"):
                continue
            outs, P, T = [], [], []
            for m in held + [None]:
                pred, true = [], []
                for t in ("viggo", "gsm8k"):
                    a = [r for r in rows if r["model"] in DEV and r["task"] == t]
                    b = [r for r in rows if r["model"] not in DEV and (m is None or r["model"] == m) and r["task"] == t]
                    if len(a) < 3 or not b:
                        continue
                    c0, c1 = fit([tx(r[p]) for r in a], [r["gap"] for r in a])
                    pred += [c0 + c1 * tx(r[p]) for r in b]
                    true += [r["gap"] for r in b]
                outs.append(f"ρ {spearman(pred, true):+.2f}, MAE {sum(abs(x - y) for x, y in zip(pred, true)) / len(true):.1f}"
                            f" (n={len(true)})" if len(true) >= 4 else "–")
            L.append(f"| {p} | " + " | ".join(outs) + " |")

    if held:
        L += ["", "## Decision rule: does μ suffice (gap ≥ −2)?", "",
              "One threshold per probe, chosen on the dev models only (best dev accuracy; same threshold for both "
              "tasks), then applied to the held-out models. \"fail\" = gap < −2.", "",
              "| probe | threshold | dev acc | held-out acc | held-out misses (fail predicted as ok) | false alarms |",
              "|---|---|---|---|---|---|"]
        dev = [r for r in rows if r["model"] in DEV]
        ho = [r for r in rows if r["model"] not in DEV]
        for p in ["dmg", "meta_dmg", "lora_dmg", "meta_minus_lora", "dce", "kl"]:
            best = None
            for th in sorted({r[p] for r in dev}):
                acc = sum((r[p] >= th) == (r["gap"] < -2) for r in dev) / len(dev)
                if best is None or acc > best[1]:
                    best = (th, acc)
            th = best[0]
            hacc = sum((r[p] >= th) == (r["gap"] < -2) for r in ho) / len(ho)
            miss = [r for r in ho if r[p] < th and r["gap"] < -2]
            fa = [r for r in ho if r[p] >= th and r["gap"] >= -2]
            name = lambda r: f"{r['model']} {r['task']} w{r['bits']}g{r['gs']} ({r['gap']:+.1f})"  # noqa: E731
            L.append(f"| {p} | {th:.4g} | {best[1]:.2f} | {hacc:.2f} (n={len(ho)}) | "
                     f"{', '.join(map(name, miss)) or '–'} | {', '.join(map(name, fa)) or '–'} |")
        for label, rule in [("baseline: bits = 2", lambda r: r["bits"] == 2),
                            ("baseline: bits = 2 and gs ≥ 64", lambda r: r["bits"] == 2 and r["gs"] >= 64)]:
            dacc = sum(rule(r) == (r["gap"] < -2) for r in dev) / len(dev)
            hacc = sum(rule(r) == (r["gap"] < -2) for r in ho) / len(ho)
            miss = [r for r in ho if not rule(r) and r["gap"] < -2]
            fa = [r for r in ho if rule(r) and r["gap"] >= -2]
            L.append(f"| {label} | – | {dacc:.2f} | {hacc:.2f} (n={len(ho)}) | "
                     f"{', '.join(map(name, miss)) or '–'} | {', '.join(map(name, fa)) or '–'} |")

    L += ["", "## Cells", "",
          "| model | task | w | g | μ | LoRA | gap | n μ/LoRA | dmg | meta_dmg | lora_dmg | meta−lora | dce | kl |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["model"], r["task"], r["gap"])):
        L.append(f"| {r['model']} | {r['task']} | {r['bits']} | {r['gs']} | {r['mu']:.1f} | {r['lora']:.1f} | "
                 f"{r['gap']:+.1f} | {r['n_mu']}/{r['n_lora']} | {r['dmg']:.4f} | {r['meta_dmg']:.4f} | "
                 f"{r['lora_dmg']:.4f} | {r['meta_minus_lora']:+.4f} | {r['dce']:.3f} | {r['kl']:.3f} |")
    if missing:
        L += ["", "Probes waiting for training: " + ", ".join(f"{m} {t} w{b}g{g}" for m, t, b, g in missing)]
    open(os.path.join(ROOT, "results", "E2_analysis.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
