#!/usr/bin/env bash
#SBATCH --job-name=rmse-vs-time
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Main comparison plot (DEC-010): per-field RMSE vs time, free run 2014-10-20 -> 2022-12-24, any number of models.
# Usage: sbatch 06_rmse_vs_time.sbatch <out-name> NAME=CHECKPOINT [NAME=CHECKPOINT ...]
#   e.g. sbatch 06_rmse_vs_time.sbatch amogh PJ4=/scratch/ks8413/cv-ocean/checkpoints/PJ4_s15_best.pt \
#                                            PJ8L=/scratch/ks8413/cv-ocean/checkpoints/PJ8L_s15_best.pt
# Writes rmse_vs_time.png / .csv / .json to $RUNS_DIR/rmse/<out-name>/. Cost not yet measured (~600 steps per model).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
if [ $# -lt 2 ]; then echo "usage: sbatch 06_rmse_vs_time.sbatch <out-name> NAME=CKPT ..."; exit 2; fi
OUT="$RUNS_DIR/rmse/$1"; shift
ARGS=(); for m in "$@"; do ARGS+=(--model "$m"); done
python "$SLURM_SUBMIT_DIR/rmse_vs_time.py" --data_location "$DATA_DIR/OM4.zarr" --cache_dir "$CACHE_DIR" \
  --out_dir "$OUT" "${ARGS[@]}"
ls -la "$OUT"
