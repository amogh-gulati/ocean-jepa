#!/usr/bin/env bash
#SBATCH --job-name=readout-probe
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Frozen-encoder readout probe (readout_probe.py): retrain only the decoder on frozen latents of true
# frames and score reconstruction. Tells whether a model's encoder kept the ocean state.
# Usage: CODE_REPO=.../Samudra-lewm sbatch 09_readout_probe.sbatch <out-name> NAME=CKPT [NAME=CKPT ...]
# ~20-40 min on 1x A100 for two models (estimate).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
if [ $# -lt 2 ]; then echo "usage: sbatch 09_readout_probe.sbatch <out-name> NAME=CKPT ..."; exit 2; fi
OUT="$RUNS_DIR/probes/$1.json"; shift
ARGS=(); for m in "$@"; do ARGS+=(--model "$m"); done
PYTHONPATH="$SLURM_SUBMIT_DIR:$PYTHONPATH" python "$SLURM_SUBMIT_DIR/readout_probe.py" \
  --data_location "$DATA_DIR/OM4.zarr" --cache_dir "$CACHE_DIR" --out "$OUT" "${ARGS[@]}"
grep -h PROBE "/scratch/$USER/cv-ocean/logs/readout-probe-$SLURM_JOB_ID.out" || true
