#!/usr/bin/env bash
#SBATCH --job-name=jepa-eval
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Scorecard (1990s holdout + 2014-22 +1 W/m2 heat response), ~1 min per checkpoint per the PR README.
# Usage: sbatch 05_evaluate.sbatch <out-name> '<json dict name->checkpoint>'
#   e.g. sbatch 05_evaluate.sbatch amogh_ckpts \
#        '{"PJ1":"/scratch/<you>/cv-ocean/checkpoints/PJ1_s15_best.pt","PJ4":"/scratch/<you>/cv-ocean/checkpoints/PJ4_s15_best.pt"}'
# Caveat: Amogh's checkpoints were trained on the v2025-11 store; scoring them on the v2026-09 cache is close
# but not identical to his recorded numbers.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
OUT="$RUNS_DIR/scorecards/$1.json"
python -m samudra.jepa evaluate pure_jepa_om4/scorecard.yaml \
  --data.data_location "$DATA_DIR/OM4.zarr" --data.cache_dir "$CACHE_DIR" \
  --checkpoints "$2" --output "$OUT"
echo "Scorecard: $OUT"
