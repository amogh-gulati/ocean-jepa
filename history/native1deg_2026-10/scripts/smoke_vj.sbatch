#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --job-name=vj-smoke
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# Smoke test of both VJ stages with throwaway results (VJTEST1_s15, VJTEST2_s15_smoke).
set -uo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JEPA_WORKERS=3
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
rm -rf $C/results/VJTEST1_s15 $C/results/VJTEST2_s15_smoke
CUDA_VISIBLE_DEVICES=0 $PY/python pretrain_mask.py --config $C/configs/VJ1_s15.json --smoke-test
CUDA_VISIBLE_DEVICES=0 $PY/python pretrain_mask.py --config $C/configs/VJTEST1_s15.json
$PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/VJTEST2_s15.json --smoke-test 2>&1 | grep -E "SMOKE|TRAIN|Error|Traceback|error|File|line" | cut -c1-900
echo SMOKE_DONE
