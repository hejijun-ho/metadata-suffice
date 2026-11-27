#!/usr/bin/env bash
# Run from the Mac (this folder).  Code is rsynced to <host>:~/msuff/code; state lives in <host>:~/msuff.
#
#   ./launch.sh sync    <host>                       # push code
#   ./launch.sh workers <host> <queue> <n_slots>     # start n tmux windows "w<i>" in session msuff (conda env msuff)
#   ./launch.sh status  <host> <queue>
#   ./launch.sh pull    <host>                       # rsync runs/ (no weights) -> results/runs_<host>
set -euo pipefail
cd "$(dirname "$0")"
cmd=$1; host=$2
ACT='source ~/miniconda3/etc/profile.d/conda.sh && conda activate msuff && export MSUFF_ROOT=~/msuff && cd ~/msuff/code'
case "$cmd" in
  sync)
    rsync -az --delete --exclude results --exclude .git --exclude queues --exclude '__pycache__' --exclude '.DS_Store' ./ "$host:msuff/code/" ;;
  workers)
    q=$3; n=$4
    ssh "$host" "tmux has-session -t msuff 2>/dev/null || tmux new-session -d -s msuff -n main"
    for i in $(seq 0 $((n - 1))); do
      ssh "$host" "tmux new-window -t msuff -n w$i \"bash -lc '$ACT && python scripts/jobq.py worker --queue $q --slot $i 2>&1 | tee -a ~/msuff/logs/worker_$q_$i.log'\""
    done
    ssh "$host" "tmux list-windows -t msuff" ;;
  status)
    ssh "$host" "bash -lc '$ACT && python scripts/jobq.py status --queue $3'" ;;
  pull)
    mkdir -p "results/runs_$host"
    rsync -az --exclude '*.safetensors' "$host:msuff/runs/" "results/runs_$host/"
    python3 scripts/rescore.py "results/runs_$host"   # host copies predate the extract_first fix
    python3 scripts/export_runs.py ;;                  # refresh the git-tracked copy results/runs/<host>/
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
