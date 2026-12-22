#!/bin/bash
# v2-split campaign: follow-ups after a training run N finishes (called by train_any.sbatch at the END of the run, so
# edits here apply to already-queued training jobs). Each follow-up is a twin pair: courant L40S|H200 and RTX lab pool;
# eval_any/flowdec_any take a lock per job name and cancel the other twin.
# usage: followups.sh N [FLOW_NAME]
set -euo pipefail
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; cd $C/scripts
N=$1; FLOW=${2:-}
RTX1="--account=torch_pr_347_lzanna --gres=gpu:rtx6000:1 --constraint="
en=v2s-eval-${N%_s*}-${N##*_}
E="$(sbatch --parsable --job-name=$en eval_any.sbatch $N) $(sbatch --parsable --job-name=$en $RTX1 eval_any.sbatch $N)"
echo "$(date -Is) $N -> eval $E" | tee -a $C/logs/twin_starts.txt
if [ -n "$FLOW" ]; then
  fn=v2s-${FLOW%_s*}
  F="$(sbatch --parsable --job-name=$fn flowdec_any.sbatch $FLOW $N) $(sbatch --parsable --job-name=$fn $RTX1 flowdec_any.sbatch $FLOW $N)"
  echo "$(date -Is) $N -> flowdec $FLOW $F" | tee -a $C/logs/twin_starts.txt
fi
# 2026-12-15: 96-year stability (long_stability.py, 2 cycles of the 1975-2022 forcing from truth at 1975-01-13), RTX pool,
# for the base run and, if given, nothing else (the latent rollout is the same with a flow decoder).
LS="$(sbatch --parsable --job-name=v2s-long-${N%_s*} --account=torch_pr_347_lzanna --partition=rtx6000_lzanna --gres=gpu:rtx6000:1 --constraint= --time=02:00:00 long_stability.sbatch 2 $N=$C/results/$N/best.pt)"
echo "$(date -Is) $N -> long_stability $LS" | tee -a $C/logs/twin_starts.txt
