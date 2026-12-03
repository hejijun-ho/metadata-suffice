#!/bin/bash
#SBATCH -J msuff_e3m
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH -o /work/%u/msuff/logs/slurm_%j.out
# One jobq worker on one GPU; exits as soon as the queue has nothing left to start (--drain).
# Submit: sbatch -A <project account> scripts/slurm_worker.sh <queue> [<queue> ...]
module load miniconda3/24.11.1 >/dev/null 2>&1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate msuff
export MSUFF_ROOT=/work/$USER/msuff HF_HUB_OFFLINE=1 MSUFF_MIN_FREE_GB=14
cd $MSUFF_ROOT/code
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/jobq.py worker --queue "$@" --slot 0 --drain
