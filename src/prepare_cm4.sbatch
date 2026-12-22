#!/bin/bash
#SBATCH --account=torch_pr_347_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
set -euo pipefail
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I prepare_cm4.py
