#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=budget-test
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# usage: sbatch budget_test.sbatch NAME=CKPT:MODE ...
set -euo pipefail
export PYTHONUNBUFFERED=1
cd /scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python budget_test.py "$@"
