#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=v2s-eval-old
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# Scores the 1990s-holdout campaign's models (2014-22 held out for them too, but trained on 2129 frames) with
# eval_v2split.py, using THAT campaign's cache/normalization (PYTHONPATH -> its scripts, so evaluate.CACHE is its cache).
set -euo pipefail
# NB: the runner copy lives in oldsplit_runner/ so that sys.path[0] does not shadow the old campaign evaluate.py. Keep it in sync: cp ../eval_v2split.py oldsplit_runner/
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONPATH=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/scripts EVAL_OUT=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/eval_v2split_oldsplit_models
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/oldsplit_runner/eval_v2split.py \
  PJ8L=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/results/PJ8L_s15/best.pt VJ2=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/results/VJ2_s15/best.pt PJ4=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/results/PJ4_s15/best.pt HJ1=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/results/HJ1_s15/best.pt
echo "EVAL DONE $(date)"
