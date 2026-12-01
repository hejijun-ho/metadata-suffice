"""E4 figure: ViGGO accuracy vs task-patch bytes (Qwen3-1.7B), from the pulled run dirs results/runs_<host>/.

    python scripts/plot_e4.py         (writes results/figures/E4_acc_vs_bytes.png and prints the points)

lr per point = the val-CE choice of the E4 sweep (seed 1); seeds 0/2 rerun at that lr. LoRA r64 and the 3-bit mu /
PEQA points are the E0 / E0b runs (their own tuned lr). The mu+flips points pool all E3 / E3b arms (one seed each).
"""
import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
P = "q3-1.7b_viggo_"


def get(pat):
    out = []
    for d in sorted(set(glob.glob(os.path.join(RES, "runs_*", pat)))):
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        a = json.load(open(os.path.join(d, "eval_best.json")))["acc"] * 100
        out.append((a, s["patch_bytes"] / 1e6))
    return out


CELLS = {
    "2-bit g128 (μ fails)": dict(
        lora=[(f"r{r}", f"E4_{P}w2g128_lora_r{r}_lr{lr}_s*") for r, lr in ((1, "2e-3"), (4, "2e-3"), (16, "6e-4"))]
        + [("r64", f"E0b_{P}w2g128_lora_s*")],
        meta=[("μ", f"E0b2_{P}w2g128_mu_s[12]"), ("PEQA", f"E4_{P}w2g128_peqa_lr3e-2_s*"),
              ("μ+γ", f"E4_{P}w2g128_mu_peqa_lr3e-2_s*")],
        flips=[("μ+flips 0.1%", f"E3_{P}w2g128_*_f1e-3_s1"), ("μ+flips 1%", f"E3b_{P}w2g128_[gpu]*_f1e-2_s1")]),
    "3-bit g64 (μ suffices)": dict(
        lora=[(f"r{r}", f"E4_{P}w3_lora_r{r}_lr{lr}_s*") for r, lr in ((1, "2e-3"), (4, "6e-4"), (16, "6e-4"))]
        + [("r64", f"E0_{P}w3_lora_s*")],
        meta=[("μ", f"E0_{P}w3_mu_s*"), ("PEQA", f"E0_{P}w3_peqa_s*"), ("μ+γ", f"E4_{P}w3_mu_peqa_lr1e-2_s*")],
        flips=[]),
}
COLOR = {"lora": "#2a78d6", "meta": "#eb6834", "flips": "#1baf7a"}
LABEL = {"lora": "GPTQ+LoRA, rank r (needs a runtime branch)",
         "meta": "metadata-only: μ, scale (PEQA), both (native GPTQ)",
         "flips": "μ + code flips, all E3/E3b arms (native GPTQ)"}
OFF = {"μ": (-10, -4, "right"), "PEQA": (8, -4, "left"), "μ+γ": (8, -4, "left"), "μ+flips 0.1%": (8, 4, "left"),
       "μ+flips 1%": (8, -12, "left"), "r1": (6, 6, "left"), "r4": (6, 6, "left"), "r16": (6, 6, "left"),
       "r64": (-8, 8, "right")}
OFF3 = {"μ": (8, -10, "left"), "r16": (-8, 8, "right")}

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (title, g) in zip(axs, CELLS.items()):
    print(title)
    for kind in ("lora", "meta", "flips"):
        pts = []
        for name, pat in g[kind]:
            rs = get(pat)
            if rs:
                a = [r[0] for r in rs]
                pts.append((st.mean(r[1] for r in rs), st.mean(a), st.stdev(a) if len(a) > 1 else 0.0, name, len(a)))
        if not pts:
            continue
        xs, ys, es = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
        if kind == "lora":
            ax.plot(xs, ys, "-", color=COLOR[kind], lw=2, zorder=2)
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=8, color=COLOR[kind], ecolor=COLOR[kind], elinewidth=1.5, capsize=3,
                    mec="white", mew=2, label=LABEL[kind] if ax is axs[0] else None, zorder=3)
        for x, y, e, n, k in pts:
            dx, dy, ha = (OFF3 if title.startswith("3") else {}).get(n, OFF[n])
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9, color="#333")
            print(f"  {kind:6s} {n:13s} {x:7.1f} MB  {y:5.1f} ± {e:.1f}  (n={k})")
    ax.set_xscale("log")
    ax.set_xlim(1.4, 250)
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("task patch size (MB, log scale)")
    ax.grid(True, color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("ViGGO test accuracy (%)")
fig.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=3)
fig.suptitle("E4: accuracy vs patch bytes, Qwen3-1.7B ViGGO (mean ± std; note the different y-ranges)",
             fontsize=12, x=0.01, ha="left", y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.88))
os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
fig.savefig(os.path.join(RES, "figures", "E4_acc_vs_bytes.png"), dpi=150)
