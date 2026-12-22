#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# VJ stage 1: masked pretraining on ocean states (no forcing), 1 GPU. usage: sbatch --job-name=vj1-s15 pretrain_vj.sbatch VJ1_s15
# Resumes from results/<NAME>/last.pt when it exists.
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1
if [ -f $C/results/$N/last.pt ]; then
  $PY/python pretrain_mask.py --config $C/configs/$N.json --resume
else
  $PY/python pretrain_mask.py --config $C/configs/$N.json
fi
