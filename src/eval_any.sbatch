#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s|h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# (courant L40S|H200 copy of eval_run.sbatch) v2-matched evaluation (eval_v2split.py) of this campaign's run NAME (results/NAME/best.pt). usage: sbatch eval_run.sbatch NAME
set -euo pipefail
# twins (same --job-name on several pools): first to start takes results/.locks/<job name>, cancels the rest
L=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/.locks/$SLURM_JOB_NAME; mkdir -p $(dirname $L)
if ! mkdir $L 2>/dev/null; then h=$(cat $L/job 2>/dev/null || true); if [ -n "$h" ] && squeue -h -j "$h" -t R,CG | grep -q .; then echo "twin $h running; exit"; exit 3; fi; fi
echo $SLURM_JOB_ID > $L/job
tw=$(squeue -h -u $USER -n "$SLURM_JOB_NAME" -t PD -o %i | grep -v "^$SLURM_JOB_ID$" || true); [ -n "$tw" ] && scancel $tw || true
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/eval_v2split.py $1=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$1/best.pt
echo "EVAL DONE $1 $(date)"
