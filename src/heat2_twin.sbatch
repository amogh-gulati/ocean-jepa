#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-17: twins of heat2.sbatch on several pools (same --job-name): the first to start takes results/.locks/<job name> and cancels the pending rest.
set -euo pipefail
L=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/.locks/$SLURM_JOB_NAME; mkdir -p $(dirname $L)
if ! mkdir $L 2>/dev/null; then h=$(cat $L/job 2>/dev/null || true); if [ -n "$h" ] && squeue -h -j "$h" -t R,CG | grep -q .; then echo "twin $h running; exit"; exit 3; fi; fi
echo $SLURM_JOB_ID > $L/job
tw=$(squeue -h -u $USER -n "$SLURM_JOB_NAME" -t PD -o %i | grep -v "^$SLURM_JOB_ID$" || true); [ -n "$tw" ] && scancel $tw || true
bash /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/heat2.sbatch "$@"
