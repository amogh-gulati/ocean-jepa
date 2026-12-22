#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# VJ stage 2: forcing-conditioned predictor + readout on the frozen stage-1 encoder, 2 RTX 6000 (as PJ8L).
# usage: sbatch --job-name=vj2-s15 train_vj2.sbatch VJ2_s15     Resumes from results/<NAME>/last.pt when it exists.
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JEPA_WORKERS=3
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1
if [ -f $C/results/$N/last.pt ]; then
  $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json --resume
else
  $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json
fi
