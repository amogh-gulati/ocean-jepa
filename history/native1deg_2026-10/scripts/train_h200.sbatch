#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=h200
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=n1-h200
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# Two seeds side by side, 2 GPUs each (data parallel). usage: sbatch train_rtx.sbatch [--resume]
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
if [ "${1:-}" != "--resume" ]; then
  CUDA_VISIBLE_DEVICES=0 $PY/python train.py --config $C/configs/N1_s15.json --smoke-test > $C/logs/smoke-$SLURM_JOB_ID.out 2>&1
  grep -E "SMOKE|Error" $C/logs/smoke-$SLURM_JOB_ID.out | cut -c1-400
fi
CUDA_VISIBLE_DEVICES=0,1 $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/N1_s15.json "$@" > $C/logs/N1_s15-$SLURM_JOB_ID.out 2>&1 &
sleep 30
CUDA_VISIBLE_DEVICES=2,3 $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/N1_s16.json "$@" > $C/logs/N1_s16-$SLURM_JOB_ID.out 2>&1 &
wait
