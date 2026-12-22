#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --job-name=v2s-prepare
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/prepare.py
