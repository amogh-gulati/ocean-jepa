#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16 TOKVJ: stage 1 pretraining, then stage 2 (train_token.py with frozen pretrained encoder), stability, eval.
# usage: sbatch pretrain_token_vj.sbatch NAME [--smoke-test]
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1; shift; cd $C/scripts; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "${1:-}" = "--smoke-test" ]; then $PY/python pretrain_token_vj.py --config $C/configs/$N.json --smoke-test; exit 0; fi
[ -f $C/results/${N}_pretrain/pretrain_complete.json ] || $PY/python pretrain_token_vj.py --config $C/configs/$N.json
R=""; [ -f $C/results/$N/last.pt ] && R="--resume"
$PY/python train_token.py --config $C/configs/$N.json $R
$PY/python long_stability.py 2 $N=token:$C/results/$N/best.pt
$PY/python eval_v2split.py $N=token:$C/results/$N/best.pt
echo "TOKVJ DONE $N $(date -Is)"
