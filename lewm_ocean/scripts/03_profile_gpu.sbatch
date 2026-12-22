#!/usr/bin/env bash
#SBATCH --job-name=jepa-profile
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# ~0.5-1 GPU-hour. One short epoch of PJ4 on 2x A100 40 GB to measure speed and peak memory
# before committing ~10 GPU-hours to a full run. Usage: sbatch 03_profile_gpu.sbatch [preset] [batches]
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
PRESET="${1:-pure_jepa_om4/pj4.yaml}"
BATCHES="${2:-30}"
NAME="PROFILE_$(basename "$PRESET" .yaml)_${SLURM_JOB_ID}"
SMI="$LOG_DIR/$NAME.gpu.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 5 > "$SMI" &
SMI_PID=$!
start=$(date +%s)
torchrun --standalone --nproc_per_node 2 -m samudra.jepa train "$PRESET" \
  --data.data_location "$DATA_DIR/OM4.zarr" --data.cache_dir "$CACHE_DIR" \
  --output_dir "$RUNS_DIR/profile" --name "$NAME" --epochs 1 --batches_per_epoch "$BATCHES"
end=$(date +%s)
kill "$SMI_PID" || true
python - "$SMI" "$((end-start))" "$BATCHES" <<'PY'
import csv, sys
path, secs, batches = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = list(csv.reader(open(path)))[1:]
mem = [int(r[3].split()[0]) for r in rows if len(r) > 3]
util = [int(r[2].split()[0]) for r in rows if len(r) > 2]
print(f"wall {secs/60:.1f} min for {batches} batches + selection run (includes startup)")
print(f"peak GPU memory {max(mem)/1024:.1f} GiB of 40 (any GPU); mean util {sum(util)/max(len(util),1):.0f}%")
print(f"rough full-run estimate (250 batches x 20 epochs): {secs/batches*250*20/3600*2:.1f} GPU-hours (upper bound; startup and selection included)")
PY
echo "Paste the three lines above to Claude to update the compute plan."
