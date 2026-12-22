#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# usage: sbatch --job-name=NAME train.sbatch CONFIG [--resume|--smoke-test]
set -euo pipefail
export PYTHONUNBUFFERED=1
cd /scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python train.py --config "$@"
