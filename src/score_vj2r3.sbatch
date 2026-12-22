#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --partition=rtx6000_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# score a base JEPA (plain readout, no sampling decoder): 8-yr + short forecasts, +1 W/m2 added-heat test, paper metrics, heat by layer. usage: score_vj2r3.sbatch NAME [EXTRA names for the added-heat test]
set -uo pipefail; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; cd $C/scripts; N=$1; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python
[ -f $C/results/$N/training_complete.json ] || { echo "NOT FINISHED TRAINING $N"; exit 1; }
$PY eval_v2split.py $N=$C/results/$N/best.pt; echo "EVAL DONE $N $(date)"
$PY added_heat_test.py "$@"; echo "ADDED HEAT DONE $(date)"
cd $C; flock results/.paper_metrics.lock $PY scripts/paper_metrics.py $N 2>&1 | tail -1 | cut -c1-200
$PY scripts/heat_by_layer.py $N; python3 scripts/show_paper_metrics.py v2paper VJ2_s15 J2R3_s15 $N; echo "SCORED $N $(date)"
