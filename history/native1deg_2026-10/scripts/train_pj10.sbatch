#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --partition=rtx6000_courant,h200_courant,h200_public
#SBATCH --qos=gpu48
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# PJ10 family on 2 GPUs (data parallel); peak 63-68 GB per GPU, so no L40S. usage: sbatch --job-name=pj10-s15 train_pj10.sbatch PJ10_s15
# Runs a 2-batch smoke test first on a fresh start; resumes from results/<NAME>/last.pt when it exists.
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
  $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json --smoke-test 2>&1 | grep -E "SMOKE|Error|Traceback|error" | cut -c1-700
  $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json
fi
