#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --job-name=n1-prepare
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python /scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/scripts/prepare.py
