"""Train one task patch on a quantized model and evaluate it.

    python scripts/train.py --out RUN_DIR --model q3-1.7b --task viggo --bits 4 --method mu --lr 1e-3 --seed 0

method: none (evaluate the quantized model; also writes the prior probe) | mu | peqa | mu_peqa | lora
Protocol (same for every method): batch 8, 1 epoch over the train split, held-out val CE every --val_every
steps (never the test set). Both the LAST and the BEST-VAL checkpoints are evaluated on the full test set.
`--lr auto` reads the learning rate chosen by scripts/select_lr.py (runs/_lr_choice.json, keyed by method).
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402  (sets HF_HOME)
from msuff.common import append_jsonl, dump_json, load_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True, choices=list(common.MODELS))
ap.add_argument("--task", required=True, choices=common.TASKS)
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--method", default="mu", choices=["none", "mu", "peqa", "mu_peqa", "lora"])
ap.add_argument("--unit", default="ref4", choices=["ref4", "grid"])
ap.add_argument("--lr", default="1e-3")
ap.add_argument("--lr_key", default=None, help="key in _lr_choice.json (default: method)")
ap.add_argument("--sched", default="cosine", choices=["cosine", "constant"])
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--val_every", type=int, default=50)
ap.add_argument("--val_n", type=int, default=256)
ap.add_argument("--eval_n", type=int, default=-1, help=">0: subsample the test set (smoke tests only)")
ap.add_argument("--eval_bs", type=int, default=32)
ap.add_argument("--eval", default="best,last")
ap.add_argument("--probe_n", type=int, default=512)
ap.add_argument("--lora_r", type=int, default=64)
ap.add_argument("--lora_alpha", type=int, default=128)
ap.add_argument("--save_patch", action="store_true", help="save the best trainable state (fp16)")
ap.add_argument("--train_n", type=int, default=-1, help=">0: only the first N training examples (smoke)")
A = ap.parse_args()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

from msuff import data as D  # noqa: E402
from msuff import evaluate as E  # noqa: E402
from msuff import model as M  # noqa: E402

OUT = os.path.abspath(A.out)
os.makedirs(OUT, exist_ok=True)
METRICS = os.path.join(OUT, "metrics.jsonl")
if os.path.exists(METRICS):
    os.remove(METRICS)


def log(*a):
    print(*a, flush=True)


def resolve_lr():
    if A.lr.startswith("from:"):          # pick the lr of the DONE run with the lowest best val CE among runs/<prefix>*
        import glob
        best = None
        for d in glob.glob(os.path.join(common.RUNS, A.lr[5:] + "*")):
            s = load_json(os.path.join(d, "summary.json"))
            if s and os.path.exists(os.path.join(d, "DONE")) and (best is None or s["best_val_ce"] < best[0]):
                best = (s["best_val_ce"], float(s["lr"]), os.path.basename(d))
        if best is None:
            raise SystemExit(f"lr={A.lr}: no finished run matches")
        log(f"[lr] {A.lr} -> {best[1]} (from {best[2]}, best val CE {best[0]:.4f})")
        return best[1]
    if A.lr != "auto":
        return float(A.lr)
    ch = load_json(os.path.join(common.RUNS, "_lr_choice.json"))
    if ch is None:
        raise SystemExit("lr=auto but runs/_lr_choice.json does not exist yet")
    return float(ch[A.lr_key or A.method]["lr"])


def main():
    t_start = time.time()
    torch.manual_seed(A.seed)
    lr = resolve_lr() if A.method != "none" else 0.0
    cfg = dict(vars(A), lr_resolved=lr, host=os.uname().nodename, model_hf=common.MODELS[A.model]["hf"],
               kind=common.MODELS[A.model]["kind"], family=common.MODELS[A.model]["family"])
    dump_json(cfg, os.path.join(OUT, "config.json"))
    log(f"[cfg] {cfg}")

    tok = M.load_tokenizer(A.model)
    model = M.build(A.model, A.bits, A.gs, method=A.method, unit=A.unit, lora_r=A.lora_r, lora_alpha=A.lora_alpha)
    model.generation_config.pad_token_id = tok.pad_token_id
    log(f"[model] built in {time.time() - t_start:.0f}s, mem {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    val_rows = D.subsample(D.load_split(A.task, "val"), A.val_n, seed=0)
    test_rows = D.load_split(A.task, "test")
    if A.eval_n > 0:
        test_rows = D.subsample(test_rows, A.eval_n, seed=0)
    vbatches = E.make_batches(tok, A.task, val_rows, 16)

    if A.method == "none":
        probe = E.prior_probe(model, tok, A.task, D.subsample(D.load_split(A.task, "val"), A.probe_n, seed=1))
        probe["val_ce"] = E.val_ce(model, vbatches)
        dump_json(probe, os.path.join(OUT, "probe.json"))
        log(f"[probe] {probe}")
        res = E.generate_eval(model, tok, A.task, test_rows, A.eval_bs, os.path.join(OUT, "preds_base.jsonl"), log)
        dump_json(dict(res, ckpt="base", step=0, val_ce=probe["val_ce"]), os.path.join(OUT, "eval_base.json"))
        dump_json(dict(wall_s=time.time() - t_start), os.path.join(OUT, "summary.json"))
        open(os.path.join(OUT, "DONE"), "w").close()
        return

    # ---------------------------------------------------------------- training
    train_rows = D.load_split(A.task, "train")
    if A.train_n > 0:
        train_rows = train_rows[:A.train_n]
    exs = [D.encode_example(tok, A.task, r) for r in train_rows]
    steps_per_epoch = len(exs) // A.bs
    total = A.max_steps if A.max_steps > 0 else int(math.ceil(A.epochs * steps_per_epoch))
    params = [p for m in M.qlinears(model) for p in m.trainable()]
    n_par = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    warm = max(1, int(A.warmup * total))

    def lr_at(step):  # step: 1-based
        if step <= warm:
            return lr * step / warm
        if A.sched == "constant":
            return lr
        return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log(f"[train] {len(exs)} examples, {total} steps (bs {A.bs}), {n_par / 1e6:.2f}M trainable params, lr {lr}")
    g = torch.Generator().manual_seed(A.seed)
    order, pos = torch.randperm(len(exs), generator=g).tolist(), 0
    v0 = E.val_ce(model, vbatches)
    best = dict(val_ce=v0, step=0, state=M.trainable_state(model))
    append_jsonl(dict(step=0, val_ce=v0), METRICS)
    log(f"[val] step 0 val_ce={v0:.4f}")
    model.train()
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, total + 1):
        if pos + A.bs > len(order):
            order, pos = torch.randperm(len(exs), generator=g).tolist(), 0
        b = D.collate([exs[j] for j in order[pos:pos + A.bs]], tok.pad_token_id)
        pos += A.bs
        b = {k: v.cuda() for k, v in b.items()}
        logits, tgt, _ = E.response_logits(model, b)
        loss = torch.nn.functional.cross_entropy(logits, tgt)
        del logits
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if A.method == "lora":
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run_loss += float(loss)
        if step % 10 == 0 or step == 1:
            rec = dict(step=step, loss=run_loss / (1 if step == 1 else 10), lr=lr_at(step), wall=time.time() - t0,
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            run_loss = 0.0
            append_jsonl(rec, METRICS)
            if step % 50 == 0 or step == 1:
                log(f"[train] {rec}")
        if step % A.val_every == 0 or step == total:
            v = E.val_ce(model, vbatches)
            model.train()
            append_jsonl(dict(step=step, val_ce=v), METRICS)
            if v < best["val_ce"]:
                best = dict(val_ce=v, step=step, state=M.trainable_state(model))
            log(f"[val] step {step} val_ce={v:.4f} (best {best['val_ce']:.4f} @ {best['step']})")
    train_time = time.time() - t0
    last_val = v
    model.gradient_checkpointing_disable()
    del opt
    torch.cuda.empty_cache()

    summary = dict(steps=total, train_time_s=train_time, n_trainable=n_par, lr=lr, best_step=best["step"],
                   best_val_ce=best["val_ce"], last_val_ce=last_val, val_ce_0=v0,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, **M.patch_stats(model, A.method))
    evals = [c.strip() for c in A.eval.split(",") if c.strip()]
    if "last" in evals:
        r = E.generate_eval(model, tok, A.task, test_rows, A.eval_bs, os.path.join(OUT, "preds_last.jsonl"), log)
        dump_json(dict(r, ckpt="last", step=total, val_ce=last_val), os.path.join(OUT, "eval_last.json"))
    if "best" in evals:
        if best["step"] == total and "last" in evals:      # identical checkpoint: reuse
            r = load_json(os.path.join(OUT, "eval_last.json"))
            os.system(f"cp {OUT}/preds_last.jsonl {OUT}/preds_best.jsonl")
        else:
            M.load_trainable_state(model, best["state"])
            r = E.generate_eval(model, tok, A.task, test_rows, A.eval_bs, os.path.join(OUT, "preds_best.jsonl"), log)
        dump_json(dict(r, ckpt="best", step=best["step"], val_ce=best["val_ce"]), os.path.join(OUT, "eval_best.json"))
    if A.save_patch:
        from safetensors.torch import save_file
        save_file({k: v.half().contiguous() for k, v in best["state"].items()}, os.path.join(OUT, "patch_best.safetensors"))
    summary["wall_s"] = time.time() - t_start
    dump_json(summary, os.path.join(OUT, "summary.json"))
    open(os.path.join(OUT, "DONE"), "w").close()
    log(f"[done] {summary}")


if __name__ == "__main__":
    main()
