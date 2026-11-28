"""E2: pre-training probes of quantization damage for one (model, bits, group, task). Forward passes only.

    python scripts/probe.py --out RUN_DIR --model q3-1.7b --task viggo --bits 2 --gs 128

Writes RUN_DIR/probe.json (aggregates), RUN_DIR/layers.json (per-linear damage map, E3 input) and DONE.

Probes (all computed before any training, on task data only, never on the test split):

1. Task-level CE/KL, on the response tokens of N val examples, teacher-forced:
   - ce_q: CE of the quantized model.
   - ce_fp: CE of the bf16 model.
   - dce = ce_q - ce_fp.
   - kl: mean KL(p_fp || p_q).
2. First-token prior probe (evaluate.prior_probe) of the quantized model.
3. Weight-space damage, weighted by the task's input second moments.
   - Let h_j = E[x_j^2] for each linear, from the bf16 model on the same task sequences (prompt + response).
   - Let E = W_fp - W_q. Output error ~ sum_ij h_j E_ij^2 (diagonal approximation of tr(E H E^T)).
   - dmg      = err / out_energy, where out_energy = sum_ij h_j W_ij^2.
   - meta_res = the error left after the best per-(row, group) constant offset. This is exactly what μ can express:
     the weighted group mean of E.
   - lora_res = the error left after the best rank-r correction of E diag(sqrt h). This is what LoRA r can express.
   - Fractions: meta_irr = meta_res / err and lora_irr = lora_res / err.
   - Absolute forms: meta_dmg = meta_res / out_energy and lora_dmg = lora_res / out_energy.
   - The hypothesis is that μ falls behind LoRA in proportion to meta_dmg - lora_dmg: damage that LoRA can fix and μ cannot.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402
from msuff.common import dump_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True, choices=list(common.MODELS))
ap.add_argument("--task", required=True, choices=common.TASKS)
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--n", type=int, default=256, help="val examples (seed 0 subsample = the training val set)")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--chunk", type=int, default=512, help="response tokens per lm_head chunk (memory only, same result)")
A = ap.parse_args()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from msuff import data as D  # noqa: E402
from msuff import evaluate as E  # noqa: E402
from msuff import model as M  # noqa: E402


def log(*a):
    print(*a, flush=True)


@torch.no_grad()
def main():
    t0 = time.time()
    torch.manual_seed(0)
    tok = M.load_tokenizer(A.model)
    rows = D.subsample(D.load_split(A.task, "val"), A.n, seed=0)
    batches = E.make_batches(tok, A.task, rows, A.bs)

    fp = M.build(A.model, 16, A.gs, method="none")
    fp.eval()
    qm = M.build(A.model, A.bits, A.gs, method="none")
    qm.eval()
    log(f"[probe] models loaded ({time.time() - t0:.0f}s), mem {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    # ---- input second moments h_j for every linear of the bf16 model (non-pad tokens only)
    h, cnt, cur = {}, {}, {}

    def mk(name):
        def hook(m, inp, out):
            x = inp[0].float()
            msk = cur["mask"].unsqueeze(-1).float()
            s = (x * x * msk).sum(dim=(0, 1))
            h[name] = h.get(name, 0) + s
            cnt[name] = cnt.get(name, 0) + float(msk.sum())
        return hook

    hooks = [m.register_forward_hook(mk(m.name)) for m in M.qlinears(fp)]
    ce_q = ce_fp = kl = 0.0
    ntok = 0
    for b in batches:
        b = {k: v.cuda() for k, v in b.items()}
        cur["mask"] = b["attention_mask"]
        lab = b["labels"][:, 1:]
        msk = lab != -100
        tgt = lab[msk]
        hf = fp.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).last_hidden_state[:, :-1][msk]
        hq = qm.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).last_hidden_state[:, :-1][msk]
        for i in range(0, tgt.numel(), A.chunk):   # [N, 152k] fp32 logits do not fit on a 12 GB card for GSM8K
            lpf = F.log_softmax(fp.lm_head(hf[i:i + A.chunk]).float(), -1)
            lpq = F.log_softmax(qm.lm_head(hq[i:i + A.chunk]).float(), -1)
            t = tgt[i:i + A.chunk]
            ce_fp += float(F.nll_loss(lpf, t, reduction="sum"))
            ce_q += float(F.nll_loss(lpq, t, reduction="sum"))
            kl += float((lpf.exp() * (lpf - lpq)).sum())
            del lpf, lpq
        ntok += int(tgt.numel())
        del hf, hq
    for hk in hooks:
        hk.remove()
    task = dict(ce_q=ce_q / ntok, ce_fp=ce_fp / ntok, dce=(ce_q - ce_fp) / ntok, kl=kl / ntok, ntok=ntok)
    log(f"[probe] task {task}")

    prior = E.prior_probe(qm, tok, A.task, D.subsample(D.load_split(A.task, "val"), 512, seed=1))
    prior.pop("first_tokens", None)

    # ---- weight-space damage per linear
    qmods = {m.name: m for m in M.qlinears(qm)}
    layers = []
    tot = dict(err=0.0, out=0.0, meta_res=0.0, lora_res=0.0)
    for m in M.qlinears(fp):
        q = qmods[m.name]
        hj = (h[m.name] / max(cnt[m.name], 1.0)).float()                  # [in]
        W = m.w0.float()
        Wq = q.base_weight()
        Ed = W - Wq
        out_e = float((W * W * hj).sum())
        err = float((Ed * Ed * hj).sum())
        G = Ed.shape[1] // A.gs
        Eg = Ed.view(Ed.shape[0], G, A.gs)
        hg = hj.view(G, A.gs)
        c = (Eg * hg).sum(-1, keepdim=True) / hg.sum(-1, keepdim=True).clamp_min(1e-12)   # weighted group mean
        meta_res = float((((Eg - c) ** 2) * hg).sum())
        sv = torch.linalg.svdvals(Ed * hj.sqrt())                          # weighted error spectrum
        lora_res = float((sv[A.rank:] ** 2).sum())
        rec = dict(name=m.name, layer=int(m.name.split(".")[2]), kind=m.name.split(".")[-1], out=out_e, err=err,
                   meta_res=meta_res, lora_res=lora_res, dmg=err / max(out_e, 1e-30),
                   meta_irr=meta_res / max(err, 1e-30), lora_irr=lora_res / max(err, 1e-30))
        layers.append(rec)
        for k in tot:
            tot[k] += rec["out" if k == "out" else k]
        del W, Wq, Ed, Eg
    agg = dict(dmg=tot["err"] / tot["out"], meta_dmg=tot["meta_res"] / tot["out"], lora_dmg=tot["lora_res"] / tot["out"],
               meta_irr=tot["meta_res"] / max(tot["err"], 1e-30), lora_irr=tot["lora_res"] / max(tot["err"], 1e-30))
    agg["meta_minus_lora"] = agg["meta_dmg"] - agg["lora_dmg"]
    res = dict(model=A.model, task=A.task, bits=A.bits, gs=A.gs, n=A.n, rank=A.rank, **task, **agg,
               **{f"prior_{k}": v for k, v in prior.items()}, wall_s=time.time() - t0)
    os.makedirs(A.out, exist_ok=True)
    dump_json(res, os.path.join(A.out, "probe.json"))
    dump_json(layers, os.path.join(A.out, "layers.json"))
    dump_json(dict(vars(A), host=os.uname().nodename), os.path.join(A.out, "config.json"))
    open(os.path.join(A.out, "DONE"), "w").close()
    log(f"[probe] {res}")


if __name__ == "__main__":
    main()
