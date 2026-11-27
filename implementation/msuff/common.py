"""Paths, model registry and small IO helpers shared by every script.

All state lives under $MSUFF_ROOT (default ~/msuff on the lab machines):
    hf/        HF hub cache (models, datasets, C4 calibration shard)
    data/      task splits as jsonl (train / val / test)
    quant/     quantized checkpoints  quant/<model>/w<bits>g<gs>/{qstate.safetensors, meta.json}
    runs/      one directory per job  (config.json, metrics.jsonl, eval_*.json, preds_*.jsonl, DONE)
    queue/     job queues (jsonl) + locks
    logs/      job logs
"""
import json
import os

ROOT = os.path.abspath(os.path.expanduser(os.environ.get("MSUFF_ROOT", "~/msuff")))
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA = os.path.join(ROOT, "data")
QUANT = os.path.join(ROOT, "quant")
RUNS = os.path.join(ROOT, "runs")
QUEUE = os.path.join(ROOT, "queue")
LOGS = os.path.join(ROOT, "logs")

# Every model uses its family's *instruct* tokenizer / chat template, so base and instruct models see
# exactly the same token sequences (only the weights differ).
MODELS = {
    "q3-1.7b":       dict(hf="Qwen/Qwen3-1.7B",            tok="Qwen/Qwen3-1.7B",            family="qwen3", kind="instruct"),
    "q3-1.7b-base":  dict(hf="Qwen/Qwen3-1.7B-Base",       tok="Qwen/Qwen3-1.7B",            family="qwen3", kind="base"),
    "q25-1.5b":      dict(hf="Qwen/Qwen2.5-1.5B-Instruct", tok="Qwen/Qwen2.5-1.5B-Instruct", family="qwen25", kind="instruct"),
    "q25-1.5b-base": dict(hf="Qwen/Qwen2.5-1.5B",          tok="Qwen/Qwen2.5-1.5B-Instruct", family="qwen25", kind="base"),
    # E5 (generalisation) — registered, not used by the first queues
    "q25-3b":        dict(hf="Qwen/Qwen2.5-3B-Instruct",   tok="Qwen/Qwen2.5-3B-Instruct",   family="qwen25", kind="instruct"),
    "q25-3b-base":   dict(hf="Qwen/Qwen2.5-3B",            tok="Qwen/Qwen2.5-3B-Instruct",   family="qwen25", kind="base"),
    "q3-4b":         dict(hf="Qwen/Qwen3-4B",              tok="Qwen/Qwen3-4B",              family="qwen3", kind="instruct"),
    "q3-4b-base":    dict(hf="Qwen/Qwen3-4B-Base",         tok="Qwen/Qwen3-4B",              family="qwen3", kind="base"),
}

TASKS = ("viggo", "gsm8k")


def quant_dir(model, bits, group_size=64):
    return os.path.join(QUANT, model, f"w{bits}g{group_size}")


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def append_jsonl(obj, path):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
