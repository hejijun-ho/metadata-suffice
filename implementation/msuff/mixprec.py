"""E3m: native-format prescription. Re-quantize a few linears at higher precision, then train mu everywhere.

Where mu-only fails (2-bit g128), the task patch may also replace the codes and metadata of a few linears with a
finer GPTQ quantization (e.g. 3-bit g64, where mu suffices). The deployed model is still plain GPTQ: each linear
has its own (bits, group size), which per-layer formats already allow, and there is no extra runtime branch.

Patch bytes of an upgraded linear = its new codes (bits / 8 per weight) + fp16 scale and fp16 zero per group.
mu adds 2 bytes per (row, group) on every linear (model.patch_stats).

Allocation rules: which linears to upgrade, up to a budget given as a fraction of all linear weights.
    probe_err   greedy by E2 weighted error per weight (err / n): the damage the upgrade removes, per byte
    probe_meta  greedy by offset-irreducible error per weight (meta_res / n): the part mu cannot fix
    random      random order (seeded)
Linears are added in order until the upgraded weights reach the budget (the last one may overshoot).
"""
import hashlib
import json
import os
import random

from .gptq import LINEAR_NAMES

ALLOCS = ("probe_err", "probe_meta", "random")


def linear_sizes(model_key):
    """{name: out*in} for every decoder linear, from the HF config (no weights loaded)."""
    from transformers import AutoConfig

    from . import common
    c = AutoConfig.from_pretrained(common.MODELS[model_key]["hf"])
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    h, i = c.hidden_size, c.intermediate_size
    shape = dict(q_proj=(c.num_attention_heads * hd, h), k_proj=(c.num_key_value_heads * hd, h),
                 v_proj=(c.num_key_value_heads * hd, h), o_proj=(h, c.num_attention_heads * hd),
                 gate_proj=(i, h), up_proj=(i, h), down_proj=(h, i))
    pn = dict(q_proj="self_attn", k_proj="self_attn", v_proj="self_attn", o_proj="self_attn",
              gate_proj="mlp", up_proj="mlp", down_proj="mlp")
    return {f"model.layers.{l}.{pn[k]}.{k}": shape[k][0] * shape[k][1]
            for l in range(c.num_hidden_layers) for k in LINEAR_NAMES}


def plan(sizes, frac, alloc, layers=None, seed=0):
    """-> (sorted list of upgraded linear names, upgraded weight fraction)."""
    assert alloc in ALLOCS, alloc
    names = sorted(sizes)
    if alloc == "random":
        random.Random(1000 + seed).shuffle(names)
    else:
        key = "err" if alloc == "probe_err" else "meta_res"
        info = {r["name"]: r for r in layers}
        names.sort(key=lambda n: -info[n][key] / sizes[n])
    tot, budget, used, out = sum(sizes.values()), frac * sum(sizes.values()), 0, []
    for n in names:
        if used >= budget:
            break
        out.append(n)
        used += sizes[n]
    return sorted(out), used / tot


def tag(names, to_bits, to_gs):
    h = hashlib.md5(json.dumps(sorted(names)).encode()).hexdigest()[:10]
    return f"mix-w{to_bits}g{to_gs}-{h}"


def load_layers(path):
    from . import common
    p = path if os.path.isabs(path) else os.path.join(common.ROOT, path)
    with open(p) as f:
        return json.load(f)


def upgrade_bytes(model):
    """Patch bytes for the replaced linears: codes + fp16 scale + fp16 zero per group."""
    from .model import qlinears
    b = 0
    for m in qlinears(model):
        if getattr(m, "upgraded", False):
            n = m.out_features * m.in_features
            b += n * m.bits // 8 + 4 * m.out_features * (m.in_features // m.gs)
    return b
