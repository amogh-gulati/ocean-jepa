#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s|h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# (courant L40S|H200 copy of flowdec_train.sbatch) v2-split campaign (2026-12-08): train-only lead-aware flow decoder (JEPA-3 style) on a frozen JEPA run.
# After training it scores JEPA+flow on 2014-22 with eval_v2split.py (flow mode).
# usage: sbatch flowdec_train.sbatch NAME JEPA_RUN
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
# twins (same --job-name on several pools): first to start takes results/.locks/<job name>, cancels the rest
L=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/.locks/$SLURM_JOB_NAME; mkdir -p $(dirname $L)
if ! mkdir $L 2>/dev/null; then h=$(cat $L/job 2>/dev/null || true); if [ -n "$h" ] && squeue -h -j "$h" -t R,CG | grep -q .; then echo "twin $h running; exit"; exit 3; fi; fi
echo $SLURM_JOB_ID > $L/job
tw=$(squeue -h -u $USER -n "$SLURM_JOB_NAME" -t PD -o %i | grep -v "^$SLURM_JOB_ID$" || true); [ -n "$tw" ] && scancel $tw || true
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY/python train_flowdec.py --jepa /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$2/best.pt --out /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$1 --rollout-lead 73 --streams 16 ${FLOWARGS:-}
# 2014-22 v2-matched scoring of JEPA + this flow decoder (8 members short, 1 member long; see eval_v2split.py)
$PY/python eval_v2split.py $1=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$2/best.pt+/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$1 --members 8
echo "FLOW EVAL DONE $1 $(date)"
