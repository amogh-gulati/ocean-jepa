#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# v2-split campaign (2026-12-08): train-only lead-aware flow decoder (JEPA-3 style) on a frozen JEPA run.
# eval_flowdec.py / evaluate.py are still 1990s-specific, so scoring on 2014-22 is a separate step.
# usage: sbatch flowdec_train.sbatch NAME JEPA_RUN
set -euo pipefail
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY/python train_flowdec.py --jepa /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$2/best.pt --out /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$1 --rollout-lead 73 --streams 16
