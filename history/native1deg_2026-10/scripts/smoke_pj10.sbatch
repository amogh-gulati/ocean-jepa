#!/bin/bash
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# 2-GPU, 2-batch smoke test of PJ10 arms (account/partition given on the command line)
set -uo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18; cd $C/scripts
nvidia-smi --query-gpu=name,memory.total --format=csv
for N in "$@"; do
  echo "== $N"; /scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json --smoke-test 2>&1 | grep -E "SMOKE|Error|Traceback|error|File " | cut -c1-900
done
