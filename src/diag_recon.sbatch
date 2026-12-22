#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-15: decoder-vs-latent diagnostic (diag_recon.py), one GPU. Pool given on the sbatch command line.
set -euo pipefail
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I diag_recon.py
