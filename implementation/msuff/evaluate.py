"""Generation evaluation (greedy, 0-shot, full test set), validation CE and the first-token prior probe."""
import collections
import json
import time

import torch
import torch.nn.functional as F

from . import data as D


@torch.no_grad()
def generate_eval(model, tok, task, rows, bs=64, preds_path=None, log=print):
    model.eval()
    tok.padding_side = "left"
    stops = D.stop_ids(tok)
    prompts = [D.prompt_text(tok, task, r["inp"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -len(prompts[i]))      # length-bucketed batches
    preds = [None] * len(rows)
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=D.MAX_NEW_TOKENS[task], do_sample=False, num_beams=1,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
                             eos_token_id=stops, use_cache=True)
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, g in zip(idx, gen):
            preds[i] = g.strip()
    recs = [dict(inp=r["inp"], label=r["label"], pred=p, **D.score(task, p, r["label"])) for r, p in zip(rows, preds)]
    if preds_path:
        with open(preds_path, "w") as f:
            for x in recs:
                f.write(json.dumps(x) + "\n")
    res = dict(aggregate(task, recs), eval_time_s=time.time() - t0)
    log(f"[eval] {task} n={res['n']} acc={res['acc']:.4f} extract={res['acc_extract']:.4f} no_stop={res['no_stop']:.3f}"
        + (f" loose={res['acc_loose']:.4f}" if task == "gsm8k" else "")
        + f" cats={ {k: round(v, 3) for k, v in res['cats'].items()} } ({res['eval_time_s']:.0f}s)")
    return res


def aggregate(task, recs):
    """Accuracy summary from scored prediction records (also used by scripts/rescore.py).
    acc         original metric on the full output (primary, comparable with LoTA-QAF / HALO)
    acc_extract first complete answer only (insensitive to a missing stop token)
    no_stop     fraction whose answer was complete but generation continued past it"""
    n = len(recs)
    cats = collections.Counter(r["cat"] for r in recs)
    res = dict(task=task, n=n, acc=sum(r["correct"] for r in recs) / n,
               acc_extract=sum(r["correct_extract"] for r in recs) / n,
               no_stop=sum(r["no_stop"] for r in recs) / n,
               cats={k: v / n for k, v in cats.items()})
    if task == "gsm8k":
        res["acc_loose"] = sum(r["loose"] for r in recs) / n
    return res


def response_logits(model, b):
    """Logits only where the next token is supervised (labels != -100), as fp32 [N, V], plus the targets [N].
    Avoids materialising [B, L, V] logits (152k vocab: several GB per batch)."""
    h = model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).last_hidden_state
    lab = b["labels"][:, 1:]
    msk = lab != -100
    return model.lm_head(h[:, :-1][msk]).float(), lab[msk], msk


def make_batches(tok, task, rows, bs):
    exs = [D.encode_example(tok, task, r) for r in rows]
    return [D.collate(exs[i:i + bs], tok.pad_token_id) for i in range(0, len(exs), bs)]


@torch.no_grad()
def val_ce(model, batches):
    model.eval()
    tot = n = 0.0
    for b in batches:
        b = {k: v.to(model.device) for k, v in b.items()}
        lg, tgt, _ = response_logits(model, b)
        tot += float(F.cross_entropy(lg, tgt, reduction="sum"))
        n += int(tgt.numel())
        del lg
    return tot / max(n, 1)


@torch.no_grad()
def prior_probe(model, tok, task, rows, bs=16):
    """Pre-training probe (forward only) on task inputs. For the first response token:
       lp_target    mean log p(target first token)
       hit_target   fraction where argmax == target first token
       lp_argmax    mean log p(argmax token)                       (confidence of the model's own prior)
       gap          mean [log p(argmax) - log p(target)]           (prior-vs-task conflict, 0 when they agree)
    and over the whole response: ce (teacher-forced CE), plus the distribution of decoded argmax first tokens."""
    model.eval()
    tot = collections.defaultdict(float)
    first = collections.Counter()
    n = ntok = 0
    for i in range(0, len(rows), bs):
        exs = [D.encode_example(tok, task, r) for r in rows[i:i + bs]]
        b = {k: v.to(model.device) for k, v in D.collate(exs, tok.pad_token_id).items()}
        # hidden states only at supervised positions; the LM head runs in chunks ([N, 152k] fp32 is GBs on GSM8K)
        hs = model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).last_hidden_state
        lab = b["labels"][:, 1:]
        msk = lab != -100
        hs, tgt = hs[:, :-1][msk], lab[msk]
        for c in range(0, tgt.numel(), 512):
            tot["ce_sum"] += float(F.cross_entropy(model.lm_head(hs[c:c + 512]).float(), tgt[c:c + 512], reduction="sum"))
        ntok += int(tgt.numel())
        # row of each example's first response position inside the flattened [N, d] states
        starts = torch.cumsum(msk.sum(1), 0) - msk.sum(1)
        lg = model.lm_head(hs[starts]).float()
        for j, e in enumerate(exs):
            pl = e["prompt_len"]
            lp = F.log_softmax(lg[j], -1)
            t = e["input_ids"][pl]
            a = int(lp.argmax())
            tot["lp_target"] += float(lp[t])
            tot["lp_argmax"] += float(lp[a])
            tot["hit_target"] += float(a == t)
            first[tok.decode([a])] += 1
            n += 1
    return dict(n=n, lp_target=tot["lp_target"] / n, lp_argmax=tot["lp_argmax"] / n,
                hit_target=tot["hit_target"] / n, gap=(tot["lp_argmax"] - tot["lp_target"]) / n,
                ce=tot["ce_sum"] / max(ntok, 1), first_tokens=dict(first.most_common(10)))
