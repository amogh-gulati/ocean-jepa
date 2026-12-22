#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# v2-matched evaluation (eval_v2split.py) of this campaign's run NAME (results/NAME/best.pt). usage: sbatch eval_run.sbatch NAME
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/eval_v2split.py $1=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$1/best.pt
echo "EVAL DONE $1 $(date)"
