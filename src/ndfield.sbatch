#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16: field-aware normalized-delta readout on a frozen JEPA (train_ndfield.py), then 2014-22 v2-matched scoring
# (eval_v2split.py) and the 96-yr stability run (long_stability.py, 2 cycles). Pool on the sbatch command line.
# usage: sbatch ndfield.sbatch NAME JEPA_RUN [train_ndfield args]
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1; J=$2; shift 2
cd $C/scripts; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY/python train_ndfield.py --jepa $C/results/$J/best.pt --out $C/results/$N "$@"
$PY/python long_stability.py 2 $N=$C/results/$J/best.pt+ndfield:$C/results/$N
$PY/python eval_v2split.py $N=$C/results/$J/best.pt+ndfield:$C/results/$N
echo "NDFIELD DONE $N $(date -Is)"
