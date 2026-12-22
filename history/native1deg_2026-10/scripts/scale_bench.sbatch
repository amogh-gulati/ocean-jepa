#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --job-name=scale-bench
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python /scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/scripts/scale_bench.py
