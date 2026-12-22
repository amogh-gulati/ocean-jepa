#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# One seed on 2 RTX 6000 (lab share) (data parallel). usage: sbatch --job-name=n1-s15 train_l40s.sbatch N1_s15 [--resume]
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
cd $C/scripts
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1; shift
if [ "${1:-}" != "--resume" ] && [ -z "${NOSMOKE:-}" ]; then   # NOSMOKE=1: the 1-GPU smoke test (full batch on one GPU) can exceed GPU memory
  CUDA_VISIBLE_DEVICES=0 $PY/python train.py --config $C/configs/$N.json --smoke-test 2>&1 | grep -E "SMOKE|Error|Traceback" | cut -c1-600
fi
$PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json "$@"
