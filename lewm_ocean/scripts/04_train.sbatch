#!/usr/bin/env bash
#SBATCH --job-name=jepa-train
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Full training run with automatic resume (safe to resubmit or requeue).
# Usage: sbatch 04_train.sbatch <preset.yaml> <run name> [seed] [extra --key value ...]
#   e.g. sbatch 04_train.sbatch pure_jepa_om4/pj4.yaml PJ4_v2609_s15 15
# Costs ~2 GPU-hours per wall hour. Check the profile (03) first.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
if [ $# -lt 2 ]; then echo "usage: sbatch 04_train.sbatch <preset.yaml> <run name> [seed] [--key value ...]"; exit 2; fi
PRESET="$1"; NAME="$2"; SEED="${3:-15}"; shift $(( $# >= 3 ? 3 : $# ))
RUN="$RUNS_DIR/$NAME"
if [ -f "$RUN/training_complete.json" ]; then echo "$NAME already complete"; exit 0; fi
RESUME=false
# The trainer refuses a fresh start when last.pt exists and fails --resume without it.
[ -f "$RUN/last.pt" ] && RESUME=true
echo "run=$NAME seed=$SEED resume=$RESUME commit=$(git rev-parse HEAD) host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
torchrun --standalone --nproc_per_node 2 -m samudra.jepa train "$PRESET" \
  --data.data_location "$DATA_DIR/OM4.zarr" --data.cache_dir "$CACHE_DIR" \
  --output_dir "$RUNS_DIR" --name "$NAME" --seed "$SEED" --resume "$RESUME" "$@"
echo "Finished: $(ls "$RUN")"
