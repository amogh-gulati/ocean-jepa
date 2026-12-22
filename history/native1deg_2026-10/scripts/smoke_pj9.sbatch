#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python train.py --config $C/configs/PJ9_smokecfg.json --smoke-test 2>&1 | grep -vE "Warning|warn" | cut -c1-900
