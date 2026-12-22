#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=14:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# short forecasts (28 starts, 8 members) of a sampling-decoder run. Writes to results/eval_v2split_short/NAME so the 8-yr summary is not overwritten. usage: flow_short.sbatch NAME SPEC
set -euo pipefail; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; export EVAL_OUT=$C/results/eval_v2split_short; cd $C/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python eval_v2split.py $1=$2 --parts short --members 8; echo "SHORT DONE $1"
