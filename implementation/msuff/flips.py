"""E3: sparse code flips on the code plane, allocated across layers by different rules.

A flip moves one integer code by one step, q -> q +/- 1 (never past [0, 2^bits - 1]), always against the gradient
(d = -sign G, G = dL/dW of the SUMMED token loss over a few training batches); each weight flips at most once.
Each round's flips are backtracked: apply the first rho of every layer's candidates, keep the largest rho in RHOS
that lowers the loss on held-out train batches, otherwise revert. A round may use less than its budget.

The arms differ only in how a round's budget K is split across layers (the question E3 asks); inside a layer the
positions are random valid ones:

    uniform     quota proportional to the layer's weight count
    random      quota proportional to weight count x a fixed random Exp(1) factor per layer (random allocation)
    grad        quota proportional to the layer's first-order gain sum_ij |G_ij| s_ij  ("gradient-only")
    probe_meta  quota proportional to the probe's offset-irreducible damage meta_res (E2 layers.json)
    probe_err   quota proportional to the probe's total weighted damage err (E2 layers.json)
    top         ablation: global top-K by the predicted per-flip decrease |G| s - 0.5 F s^2 (F = per-token
                diagonal empirical Fisher sum_t g_ti^2 x_tj^2, or its K-FAC factorisation), with caps on flips
                per input column / output row

Why random positions (Qwen3-1.7B ViGGO 2-bit g128, 80-step dev runs, 2026-11-30/12-01): ranked ('top') flips fail.
The top candidates are the most sensitive weights (largest |G| s, often on outlier-activation columns); each is
fine alone, but together they interact far beyond the diagonal model. Even after fixing the curvature scale
(G and F must come from the same summed loss; with the mean loss F is ~N tokens too small) and adding the caps,
applying all ~40k positive-benefit flips raised the held-out loss 5.1 -> 8.5, and only ~150-200 per round (rho
1/256) were accepted. Random positions moved against the gradient are individually small and nearly
independent, so they act like a sparse sign-gradient step: ~156k per round were accepted and val CE fell
0.596 -> 0.559. Only the probe_* rules use information from before training.
"""
import json
import math

import torch

from .qlinear import _expand

ALLOCS = ("top", "uniform", "random", "grad", "probe_meta", "probe_err")
RHOS = (1.0, 0.25, 1 / 16, 1 / 64, 1 / 256)


def start_scoring(qls, curv="diag"):
    for m in qls:
        m.fd = torch.zeros(m.out_features, m.in_features, device=m.q.device, dtype=torch.bfloat16) if curv == "diag" else None
        m.gw = torch.zeros(m.out_features, m.in_features, device=m.q.device, dtype=torch.float32)
        m.ax = torch.zeros(m.in_features, device=m.q.device, dtype=torch.float32)
        m.bg = torch.zeros(m.out_features, device=m.q.device, dtype=torch.float32)
        m.nt = 0
        if getattr(m, "flipped", None) is None:
            m.flipped = torch.zeros(m.out_features, m.in_features, device=m.q.device, dtype=torch.bool)


def _cap(t, c, dim):
    """Zero all but the c largest entries of t along dim (in place)."""
    if c >= t.shape[dim]:
        return
    thr = torch.topk(t, c, dim=dim).values.amin(dim=dim, keepdim=True)
    t.mul_(t >= thr)


def _score_inplace(m, frac, top):
    """Direction d = -sign(G) and the valid mask; returns (d, valid, first-order gain sum |G| s over valid).
    For top=True also turns m.gw into the capped benefit (0 where invalid); otherwise m.gw is left as |G| s."""
    d = (-torch.sign(m.gw)).to(torch.int8)
    nq = m.q.to(torch.int16) + d
    valid = (d != 0) & (nq >= 0) & (nq <= m.maxq) & ~m.flipped
    del nq
    s = _expand(m.scale, m.gs)
    m.gw.abs_().mul_(s).mul_(valid)
    gain = float(m.gw.sum())
    if top:
        s.square_().mul_(m.fd if m.fd is not None else m.bg[:, None] * (m.ax[None, :] / max(m.nt, 1))).mul_(0.5)
        m.gw.sub_(s).clamp_(min=0).mul_(valid)
        # diversity caps: flips sharing an input column (same x_j) or an output row add up coherently
        _cap(m.gw, max(1, math.ceil(4 * frac * m.out_features)), 0)
        _cap(m.gw, max(1, math.ceil(4 * frac * m.in_features)), 1)
    del s
    return d, valid, gain


def _quotas_prop(qls, K, w):
    w = torch.tensor([float(x) for x in w], dtype=torch.float64).clamp_min(0)
    w = w / w.sum()
    return [int(round(K * float(x))) for x in w]


def _top_threshold(qls, K):
    """Benefit threshold tau with about K benefits above it, across all layers (bisection in log space)."""
    hi = max(float(m.gw.max()) for m in qls)
    if hi <= 0:
        return [0] * len(qls)
    lo_l, hi_l = math.log(hi) - 40.0, math.log(hi)
    for _ in range(50):
        mid = math.exp((lo_l + hi_l) / 2)
        if sum(int((m.gw > mid).sum()) for m in qls) > K:
            lo_l = (lo_l + hi_l) / 2
        else:
            hi_l = (lo_l + hi_l) / 2
    tau = math.exp(hi_l)
    return [int((m.gw > tau).sum()) for m in qls]


_RANDOM_W = {}


def _random_weights(qls, seed):
    """Fixed random per-layer multipliers (Exp(1)) for the 'random' allocation; same for every round of a run."""
    if seed not in _RANDOM_W:
        g = torch.Generator().manual_seed(10007 + seed)
        _RANDOM_W[seed] = {m.name: float(torch.empty(1).exponential_(generator=g)) for m in qls}
    return _RANDOM_W[seed]


@torch.no_grad()
def select_round(qls, K, alloc, layer_info=None, gen=None, seed=0):
    """Score and allocate up to K flips. Returns {layer: (flat indices in priority order, directions)}."""
    top = alloc == "top"
    n_w = sum(m.out_features * m.in_features for m in qls)
    dirs, valids, gains = {}, {}, {}
    for m in qls:
        dirs[m.name], valids[m.name], gains[m.name] = _score_inplace(m, K / n_w, top)
    size = [m.out_features * m.in_features for m in qls]
    if top:
        quota = _top_threshold(qls, K)
    elif alloc == "uniform":
        quota = _quotas_prop(qls, K, size)
    elif alloc == "random":
        rw = _random_weights(qls, seed)
        quota = _quotas_prop(qls, K, [n * rw[m.name] for n, m in zip(size, qls)])
    elif alloc == "grad":
        quota = _quotas_prop(qls, K, [gains[m.name] for m in qls])
    elif alloc in ("probe_meta", "probe_err"):
        key = "meta_res" if alloc == "probe_meta" else "err"
        quota = _quotas_prop(qls, K, [layer_info[m.name][key] for m in qls])
    else:
        raise ValueError(alloc)
    cand = {}
    for m, k in zip(qls, quota):
        if not top:      # random valid positions inside the layer (direction still -sign G)
            m.gw.copy_(torch.rand(m.gw.shape, device=m.gw.device, generator=gen) * valids[m.name])
        k = min(k, int((m.gw > 0).sum()))
        if k > 0:
            _, idx = torch.topk(m.gw.view(-1), k, sorted=True)
            cand[m.name] = (idx, dirs[m.name].view(-1)[idx].clone())
        m.gw = m.ax = m.bg = m.fd = None
    del dirs, valids
    torch.cuda.empty_cache()
    return cand


@torch.no_grad()
def apply(qls, cand, rho, sign=1):
    """Apply (sign=+1) or undo (sign=-1) the top rho fraction of every layer's candidates. Returns per-layer counts."""
    done = {}
    for m in qls:
        if m.name not in cand:
            continue
        idx, d = cand[m.name]
        n = int(round(rho * idx.numel()))
        if n == 0:
            continue
        i, dd = idx[:n], d[:n].to(torch.int16) * sign
        qf = m.q.view(-1)
        qf[i] = (qf[i].to(torch.int16) + dd).to(torch.uint8)
        m.flipped.view(-1)[i] = sign > 0
        m._cache = None
        done[m.name] = n
    return done


def load_layer_info(path):
    return {r["name"]: r for r in json.load(open(path))}
