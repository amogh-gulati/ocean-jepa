#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# v2-split campaign (2026-12-08). One training run, 2 GPUs, data parallel, submitted as several "twins" on
# different pools (account/gres/constraint given on the sbatch command line). All twins share --job-name.
# The first twin to start takes results/.locks/NAME; once it passes BATCH 1 25 (fits in memory) it cancels its
# pending twins. A twin that starts while the holder is still warming up waits; if the holder dies, it takes over.
# On success the holder
# submits its own v2-matched eval (eval_any.sbatch) and, if FLOW=<flow run name>, a flow decoder
# (flowdec_any.sbatch). A twin that finds a live lock holder exits 3 without touching results.
# usage: sbatch --job-name=v2s-J1 --account=... --gres=gpu:...:2 [--constraint=...] \
#          --export=ALL,NOSMOKE=1,FLOW=J1FL_s15 train_any.sbatch J1_s15
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1; shift
cd $C/scripts
mkdir -p $C/results/.locks
L=$C/results/.locks/$N
# Lock: $L/job = holder job id; $L/ok exists once the holder passed BATCH 1 25 (i.e. it fits in memory).
while ! mkdir $L 2>/dev/null; do
  holder=$(cat $L/job 2>/dev/null || true)
  if [ -n "$holder" ] && squeue -h -j "$holder" -t R,CG 2>/dev/null | grep -q .; then
    if [ -f $L/ok ]; then echo "LOCK $N held by healthy job $holder; exiting"; exit 3; fi
    echo "LOCK $N held by $holder (not yet past BATCH 1 25); waiting"; sleep 60; continue
  fi
  echo "LOCK $N stale (holder '$holder' not running); taking over"; rm -rf $L
done
echo $SLURM_JOB_ID > $L/job
LOG=$C/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out
( for i in $(seq 1 240); do
    if grep -q "^BATCH 1 25 " $LOG 2>/dev/null; then
      touch $L/ok
      twins=$(squeue -h -u $USER -n "$SLURM_JOB_NAME" -t PD -o %i | grep -v "^$SLURM_JOB_ID$" || true)
      [ -n "$twins" ] && scancel $twins
      echo "$(date -Is) OK $N job $SLURM_JOB_ID $(hostname) passed BATCH 1 25; cancelled pending twins [${twins//$'\n'/ }]" >> $C/logs/twin_starts.txt
      exit 0
    fi; sleep 30; done ) &
echo "$(date -Is) START $N job $SLURM_JOB_ID on $(hostname)" >> $C/logs/twin_starts.txt
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "${1:-}" != "--resume" ] && [ -z "${NOSMOKE:-}" ]; then
  CUDA_VISIBLE_DEVICES=0 $PY/python train.py --config $C/configs/$N.json --smoke-test 2>&1 | grep -E "SMOKE|Error|Traceback" | cut -c1-600
fi
$PY/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json "$@"
echo "TRAIN DONE $N $(date -Is)"
[ -f $C/results/$N/best.pt ] || { echo "no best.pt; no follow-ups"; exit 1; }
bash $C/scripts/followups.sh $N "${FLOW:-}"     # read at run time, so it can be fixed while this job is queued
