#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16 token-latent LeWM/SADL JEPA (train_token.py), one GPU; then 96-yr stability and 2014-22 scoring.
# usage: sbatch train_token.sbatch NAME [--smoke-test|--resume]
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1; shift; cd $C/scripts; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
# 2026-12-16: resume automatically if a checkpoint exists (requeue-safe)
R=""; [ -f $C/results/$N/last.pt ] && [ "${1:-}" != "--smoke-test" ] && [ "${1:-}" != "--resume" ] && R="--resume"
$PY/python train_token.py --config $C/configs/$N.json $R "$@"
[ "${1:-}" = "--smoke-test" ] && exit 0
$PY/python long_stability.py 2 $N=token:$C/results/$N/best.pt
$PY/python eval_v2split.py $N=token:$C/results/$N/best.pt
echo "TOKEN DONE $N $(date -Is)"
