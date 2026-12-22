#!/usr/bin/env bash
#SBATCH --job-name=jepa-prepare
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Builds the ~36 GB anomaly cache with TRAINING-ONLY statistics (samudra jepa prepare). CPU only.
# Note: the PR README says v2026-09 stores have not been run through `prepare` before; this is the first time.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
python -m samudra.jepa prepare pure_jepa_om4/pj4.yaml \
  --data.data_location "$DATA_DIR/OM4.zarr" \
  --data.cache_dir "$CACHE_DIR"
du -sh "$CACHE_DIR"
echo "Cache done. Next: sbatch 03_profile_gpu.sbatch"
