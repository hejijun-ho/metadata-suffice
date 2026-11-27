"""Tasks: splits, ONE prompt format shared by training and evaluation, scoring and failure taxonomy.

Prompt protocol (fixes the train/eval mismatch of the LoTA-QAF reproduction):
    prompt   = chat_template([{"role": "user", "content": user_text}], add_generation_prompt=True,
                             enable_thinking=False)        # Qwen3: ends with "<think>\n\n</think>\n\n"
    response = target text + <|im_end|>                    # the only supervised tokens
No system message in either training or evaluation (Qwen2.5 inserts its default system prompt in both).
"""
import os
import random
import re

from . import common
from .common import DATA, read_jsonl

VIGGO_PROMPT = "".join([
    "Given a target sentence construct the underlying meaning representation of the input sentence as a single function with attributes and attribute values. ",
    "This function should describe the target string accurately and the function must be one of the following ['inform', 'request', 'give_opinion', 'confirm', 'verify_attribute', 'suggest', 'request_explanation', 'recommend', 'request_attribute']. ",
    "The attributes must be one of the following: ['name', 'exp_release_date', 'release_year', 'developer', 'esrb', 'rating', 'genres', 'player_perspective', 'has_multiplayer', 'platforms', 'available_on_steam', 'has_linux_release', 'has_mac_release', 'specifier']",
    "\n\n### Target sentence:\n{target}",
])

MAX_NEW_TOKENS = {"viggo": 160, "gsm8k": 400}
SOURCE_MAX, TARGET_MAX = 1024, 256


# ----------------------------------------------------------------------------------------- splits
def _write_jsonl(rows, path):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def prepare(task):
    """Download a task once and store train / val / test as jsonl rows {"inp", "label"}.
    viggo: official GEM/viggo train / validation / test.
    gsm8k: openai/gsm8k main; val = seeded (42) 5% hold-out of train (test untouched)."""
    from datasets import load_dataset
    out = {s: os.path.join(DATA, f"{task}_{s}.jsonl") for s in ("train", "val", "test")}
    if all(os.path.exists(p) for p in out.values()):
        return out
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main")
        sp = ds["train"].train_test_split(test_size=0.05, seed=42)
        parts = {"train": sp["train"], "val": sp["test"], "test": ds["test"]}
        conv = lambda e: {"inp": e["question"], "label": e["answer"]}
    elif task == "viggo":
        try:
            ds = load_dataset("GEM/viggo", trust_remote_code=True)
        except Exception:  # script-less fallback: the hub's auto-converted parquet branch
            ds = load_dataset("GEM/viggo", revision="refs/convert/parquet")
        parts = {"train": ds["train"], "val": ds["validation"], "test": ds["test"]}
        conv = lambda e: {"inp": e["target"], "label": e["meaning_representation"]}
    else:
        raise ValueError(task)
    for s, d in parts.items():
        _write_jsonl([conv(e) for e in d], out[s])
    return out


def load_split(task, split):
    rows = read_jsonl(os.path.join(DATA, f"{task}_{split}.jsonl"))
    if not rows:
        prepare(task)
        rows = read_jsonl(os.path.join(DATA, f"{task}_{split}.jsonl"))
    return rows


# ----------------------------------------------------------------------------------------- prompts
def user_text(task, inp):
    return VIGGO_PROMPT.format(target=inp) if task == "viggo" else inp


def prompt_text(tok, task, inp):
    u = user_text(task, inp)
    ids = tok(u, add_special_tokens=False).input_ids
    if len(ids) > SOURCE_MAX:
        u = tok.decode(ids[:SOURCE_MAX])
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def end_id(tok):
    return tok.convert_tokens_to_ids("<|im_end|>")


def stop_ids(tok):
    ids = {end_id(tok), tok.convert_tokens_to_ids("<|endoftext|>")}
    return sorted(i for i in ids if i is not None and i >= 0)


def encode_example(tok, task, ex):
    p = tok(prompt_text(tok, task, ex["inp"]), add_special_tokens=False).input_ids
    r = tok(ex["label"].strip(), add_special_tokens=False).input_ids[:TARGET_MAX] + [end_id(tok)]
    return {"input_ids": p + r, "labels": [-100] * len(p) + r, "prompt_len": len(p)}


def collate(batch, pad_id):
    import torch
    L = max(len(b["input_ids"]) for b in batch)
    L = (L + 7) // 8 * 8
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


# ----------------------------------------------------------------------------------------- scoring
_FN_RE = re.compile(r"^\s*([a-z_]+)\s*\((.*)\)\s*$", re.S)
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_CHAT_RE = re.compile(r"[A-Za-z']+[ ,]+[A-Za-z']+[ ,]+[A-Za-z']+")


def _viggo_attrs(s, fn):
    return sorted(p.strip() for p in s.replace(fn, "", 1).strip().strip("()").split(","))


def viggo_correct(pred, label):
    """Original LoTA-QAF / HALO metric (exact function name + identical attribute multiset)."""
    pred, label = pred.strip(), label.strip()
    pf, lf = pred.split("(")[0], label.split("(")[0]
    if pf != lf:
        return False
    a, b = _viggo_attrs(pred, lf), _viggo_attrs(label, lf)
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def gsm8k_gold(label):
    return label.split("####")[-1].strip().replace(",", "")


def gsm8k_strict(pred, label):
    """Original metric: text after the last '####' must equal the gold answer string."""
    return pred.strip().split("####")[-1].strip() == label.strip().split("####")[-1].strip()


def gsm8k_loose(pred, label):
    """Format-insensitive: the last number in the output equals the gold number."""
    nums = _NUM_RE.findall(pred.replace("$", ""))
    if not nums:
        return False
    try:
        return abs(float(nums[-1].replace(",", "").rstrip(".")) - float(gsm8k_gold(label))) < 1e-6
    except ValueError:
        return False


def classify(task, pred, label):
    """Return (correct, category). Categories:
    viggo : correct | wrong_fn | wrong_attr | prior_revert (free-form natural language) | format_error
    gsm8k : correct | wrong_answer (has ####) | prior_revert (no ####, chat / markdown / \\boxed style)
            | format_error (no ####, otherwise)
    'prior_revert' marks outputs that look like the original instruct model's own behaviour instead of
    the fine-tuned task format. The raw prediction is always stored so the taxonomy can be re-applied."""
    p = pred.strip()
    if task == "viggo":
        if viggo_correct(p, label):
            return True, "correct"
        m = _FN_RE.match(p)
        if m:
            return False, "wrong_fn" if m.group(1) != label.strip().split("(")[0] else "wrong_attr"
        return False, "prior_revert" if _CHAT_RE.search(p.split("(")[0]) else "format_error"
    ok = gsm8k_strict(p, label)
    if ok:
        return True, "correct"
    if "####" in p:
        return False, "wrong_answer"
    if re.search(r"\\boxed|\*\*|\\\(|\\\[|^#+ |\n- ", p, re.M):
        return False, "prior_revert"
    return False, "format_error"


_FIRST_FN_RE = re.compile(r"^\s*[a-z_]+\s*\(")


_FIRST_ANS_RE = re.compile(r"####[ \t]*-?\$?\d[\d,]*(?:\.\d+)?")


def extract_first(task, pred):
    """The first complete answer in the output, or None. Used to separate 'did not emit the stop token'
    (content right, trailing garbage) from real content / format failures.
    viggo: the first `fn(...)`; gsm8k: everything up to the end of the number after the first '####'."""
    p = pred.strip()
    if task == "viggo":
        m = _FIRST_FN_RE.match(p)        # `fn(`, then scan to the matching ')': values may hold parens (esrb[M (for Mature)])
        if not m:
            return None
        depth = 0
        for k in range(m.end() - 1, len(p)):
            depth += {"(": 1, ")": -1}.get(p[k], 0)
            if depth == 0:
                return p[:k + 1].strip()
        return None
    # the first '#### <number>', cut right after the number: a base model that never learned the stop token
    # continues on the same line ("#### 18<garbage>"), so cutting at the newline is not enough
    m = _FIRST_ANS_RE.search(p)
    return p[:m.end()] if m else None


def score(task, pred, label):
    ok, cat = classify(task, pred, label)
    out = {"correct": ok, "cat": cat}
    ex = extract_first(task, pred)
    out["no_stop"] = ex is not None and ex != pred.strip()        # answer complete, then kept generating
    out["correct_extract"] = ok or (ex is not None and classify(task, ex, label)[0])
    if task == "gsm8k":
        out["loose"] = gsm8k_loose(pred, label)
    return out


def subsample(rows, n, seed=0):
    if n is None or n <= 0 or n >= len(rows):
        return rows
    r = random.Random(seed)
    return [rows[i] for i in sorted(r.sample(range(len(rows)), n))]
