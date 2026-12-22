#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16 multi-GPU version (train_flowdec_ddp.py, one task, torchrun over the GPUs of the job).
# 24.5M flow decoder as J1FLW512_s15 (same settings); scores the 8-yr run first (needed by paper_metrics.py), then everything.  usage: flow_fast.sbatch NAME JEPA_RUN
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; cd $C/scripts; hostname
N=$(nvidia-smi -L | wc -l); echo "GPUS $N"
$PY -m torch.distributed.run --standalone --nproc_per_node=$N train_flowdec_ddp.py --jepa $C/results/$2/best.pt --out $C/results/$1 --rollout-lead 73 --streams 16 --steps 24000 --width 512 --blocks 4
$PY eval_v2split.py $1=$C/results/$2/best.pt+$C/results/$1 --parts long; echo "LONG DONE $1 $(date -Is)"
$PY eval_v2split.py $1=$C/results/$2/best.pt+$C/results/$1 --members 8; echo "FLOW EVAL DONE $1 $(date -Is)"
