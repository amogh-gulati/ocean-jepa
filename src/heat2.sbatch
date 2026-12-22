#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16 night. heat2.sbatch paint NAME JEPA_RUN [train_ndpaint2 args]   |   heat2.sbatch flow NAME JEPA_RUN HEAT_RUN STEPS LEAD     (8-yr scoring only)
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; cd $C/scripts; hostname
G=$(nvidia-smi -L | wc -l); M=$1; N=$2; J=$C/results/$3/best.pt
if [ $M = paint ]; then shift 3
  $PY -m torch.distributed.run --standalone --nproc_per_node=$G train_ndpaint2.py --jepa $J --out $C/results/$N "$@"
  case " $* " in *" --smoke "*) exit 0;; esac
  S=$J+ndfield:$C/results/$N
else
  B=$J+ndfield:$C/results/$4
  $PY -m torch.distributed.run --standalone --nproc_per_node=$G train_flowdec_heat.py --jepa $B --out $C/results/$N --rollout-lead $6 --streams 16 --steps $5 --width 512 --blocks 4
  S=$B+flow:$C/results/$N
fi
$PY eval_v2split.py $N=$S --parts long; echo "LONG DONE $N $(date -Is)"
