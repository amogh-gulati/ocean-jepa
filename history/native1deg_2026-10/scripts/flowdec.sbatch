#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --job-name=flowdec
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# usage: sbatch flowdec.sbatch NAME JEPA_RUN [train_flowdec args, e.g. --rollout-lead 73]   (trains the flow decoder on JEPA_RUN/best.pt, then scores NAME on the 1990s)
C=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18
cd $C/scripts
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY/python train_flowdec.py --jepa $C/results/$2/best.pt --out $C/results/$1 "${@:3}" && \
$PY/python eval_flowdec.py $1 $C/results/$2/best.pt $C/results/$1
