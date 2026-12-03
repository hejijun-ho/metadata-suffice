"""Tiny resumable job queue (one jsonl file per queue, any number of workers per GPU).

    python scripts/jobq.py worker --queue E0 [--queue E1 ...]   # run in tmux; one process per slot
    python scripts/jobq.py status --queue E0
    python scripts/jobq.py unlock --queue E0                     # drop locks of dead jobs (FAILED/killed)

Job line: {"id": ..., "script": "train.py", "args": [...], "after": [ids], "needs": [paths under MSUFF_ROOT]}
A job runs as `python scripts/<script> --out runs/<id> <args>`; it is done when runs/<id>/DONE exists.
Claiming is an atomic mkdir of queue/locks/<id>. Jobs are taken in file order once their deps are DONE.
The queue file is re-read every poll, so jobs can be appended while workers run.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

LOCKS = os.path.join(common.QUEUE, "locks")
MIN_FREE_GB = float(os.environ.get("MSUFF_MIN_FREE_GB", "11"))   # don't start a job unless this much GPU memory is free
MAX_OOM_RETRIES = 5


def gpu_free_gb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                                       "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]], text=True)
        return float(out.strip().splitlines()[0]) / 1024
    except Exception:
        return 1e9


def jobs_of(qs):
    out = []
    for q in qs:
        out += common.read_jsonl(os.path.join(common.QUEUE, q + ".jsonl"))
    return out


def state(j):
    rd = os.path.join(common.RUNS, j["id"])
    if os.path.exists(os.path.join(rd, "DONE")):
        return "done"
    if os.path.exists(os.path.join(rd, "FAILED")):
        return "failed"
    if os.path.exists(os.path.join(LOCKS, j["id"])):
        return "running"
    return "pending"


def ready(j, st):
    # deps outside this queue (e.g. jobs moved between hosts) count as done when runs/<id>/DONE exists
    return all((st[a] if a in st else state({"id": a})) == "done" for a in j.get("after", [])) and \
        all(os.path.exists(os.path.join(common.ROOT, p)) for p in j.get("needs", []))


def worker(qs, slot, drain=False):
    os.makedirs(LOCKS, exist_ok=True)
    os.makedirs(common.LOGS, exist_ok=True)
    host = socket.gethostname()
    print(f"[worker {host}/{slot}] queues={qs}", flush=True)
    while True:
        if gpu_free_gb() < MIN_FREE_GB:          # GPU shared with other users / the other slot: wait
            time.sleep(30 + 7 * int(slot) if str(slot).isdigit() else 30)
            continue
        jobs = jobs_of(qs)
        st = {j["id"]: state(j) for j in jobs}
        picked = None
        for j in jobs:
            if st[j["id"]] == "pending" and ready(j, st):
                try:
                    os.mkdir(os.path.join(LOCKS, j["id"]))
                except FileExistsError:
                    continue
                picked = j
                break
        if picked is None:
            if drain and not any(v == "pending" for v in st.values()):
                print("[worker] --drain: nothing left to start, exiting", flush=True)
                return
            if os.path.exists(os.path.join(common.QUEUE, "STOP")):
                print("[worker] STOP file found, exiting", flush=True)
                return
            time.sleep(60)
            continue
        j = picked
        rd = os.path.join(common.RUNS, j["id"])
        os.makedirs(rd, exist_ok=True)
        with open(os.path.join(LOCKS, j["id"], "owner"), "w") as f:
            f.write(f"{host} slot{slot} pid{os.getpid()} {time.ctime()}\n")
        cmd = [sys.executable, os.path.join(common.CODE, "scripts", j.get("script", "train.py")), "--out", rd] + \
            [str(a) for a in j.get("args", [])]
        logp = os.path.join(common.LOGS, j["id"] + ".log")
        print(f"[worker {slot}] {time.strftime('%H:%M:%S')} start {j['id']}", flush=True)
        t0 = time.time()
        with open(logp, "w") as lf:
            lf.write(" ".join(cmd) + "\n")
            lf.flush()
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=common.CODE)
        if rc != 0 or not os.path.exists(os.path.join(rd, "DONE")):
            oom = "OutOfMemoryError" in open(logp, errors="ignore").read()
            ocount = os.path.join(rd, "oom_retries")
            n = int(open(ocount).read()) if os.path.exists(ocount) else 0
            if oom and n < MAX_OOM_RETRIES:          # transient (shared GPU): put it back in the queue
                with open(ocount, "w") as f:
                    f.write(str(n + 1))
                os.rename(logp, f"{logp}.oom{n + 1}")
                subprocess.call(["rm", "-rf", os.path.join(LOCKS, j["id"])])
                print(f"[worker {slot}] OOM -> requeued {j['id']} (retry {n + 1})", flush=True)
                time.sleep(120)
                continue
            with open(os.path.join(rd, "FAILED"), "w") as f:
                f.write(f"rc={rc}\n")
        print(f"[worker {slot}] {time.strftime('%H:%M:%S')} end {j['id']} rc={rc} ({time.time() - t0:.0f}s)", flush=True)


def status(qs):
    jobs = jobs_of(qs)
    st = {j["id"]: state(j) for j in jobs}
    from collections import Counter
    print(Counter(st.values()))
    for j in jobs:
        s = st[j["id"]]
        if s in ("running", "failed"):
            print(f"  {s:8s} {j['id']}")


def unlock(qs):
    for j in jobs_of(qs):
        s = state(j)
        lk = os.path.join(LOCKS, j["id"])
        rd = os.path.join(common.RUNS, j["id"])
        if s == "failed" or (s == "running" and os.path.exists(os.path.join(lk, "owner"))
                             and not _alive(open(os.path.join(lk, "owner")).read())):
            subprocess.call(["rm", "-rf", lk, os.path.join(rd, "FAILED")])
            print("unlocked", j["id"])


def _alive(owner):
    try:
        host, _, pid = owner.split()[:3]
        if host != socket.gethostname():
            return True
        os.kill(int(pid[3:]), 0)
        return True
    except (OSError, ValueError):
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["worker", "status", "unlock"])
    ap.add_argument("--queue", nargs="+", required=True)
    ap.add_argument("--slot", default="0")
    ap.add_argument("--drain", action="store_true", help="exit once no pending job is left (batch schedulers)")
    A = ap.parse_args()
    {"worker": lambda: worker(A.queue, A.slot, A.drain), "status": lambda: status(A.queue), "unlock": lambda: unlock(A.queue)}[A.cmd]()
