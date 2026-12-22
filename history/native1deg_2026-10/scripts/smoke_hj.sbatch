#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --job-name=hj-smoke
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# Smoke test of HJ1 (scale hierarchy) and of the unchanged PJ8L path after the trainer edit.
set -uo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JEPA_WORKERS=3
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
hostname
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
for N in HJ1_s15 PJ8L_s15; do
  echo "== $N"
  $PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json --smoke-test 2>&1 | grep -E "SMOKE|Error|Traceback|error|File|line" | cut -c1-1100
done
rm -rf $C/results/HJ1_s15_smoke
echo SMOKE_DONE
