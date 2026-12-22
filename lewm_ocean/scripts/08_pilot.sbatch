#!/usr/bin/env bash
#SBATCH --job-name=jepa-pilot
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Short ablation pilot: the full 20-epoch schedule (so epoch N is comparable with full runs at epoch N),
# stopped automatically after STOP_EPOCHS epochs (default 3). ~1 h wall, ~2 GPU-hours.
# Usage: CODE_REPO=... sbatch 08_pilot.sbatch <preset.yaml> <run name> [--key value ...]
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
activate_env
if [ $# -lt 2 ]; then echo "usage: sbatch 08_pilot.sbatch <preset.yaml> <run name> [--key value ...]"; exit 2; fi
PRESET="$1"; NAME="$2"; shift 2
STOP="${STOP_EPOCHS:-3}"
RUN="$RUNS_DIR/pilots/$NAME"
[ -e "$RUN" ] && { echo "$RUN exists; choose a new name"; exit 1; }
echo "pilot=$NAME stop_after=$STOP commit=$(git rev-parse HEAD) overrides: $*"
torchrun --standalone --nproc_per_node 2 -m samudra.jepa train "$PRESET" \
  --data.data_location "$DATA_DIR/OM4.zarr" --data.cache_dir "$CACHE_DIR" \
  --output_dir "$RUNS_DIR/pilots" --name "$NAME" --seed 15 "$@" &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
  sleep 30
  if [ -f "$RUN/history.csv" ] && [ "$(($(wc -l < "$RUN/history.csv") - 1))" -ge "$STOP" ]; then
    echo "reached $STOP epochs; stopping"; kill "$PID"; wait "$PID" || true; break
  fi
done
wait "$PID" 2>/dev/null || true
echo "RESULT $NAME"
python - "$RUN/history.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    print(f"epoch {r['epoch']}: selection {float(r['selection']):.2f} readout {float(r['readout']):.2f} "
          f"latent {float(r['latent']):.2f} latent_std {float(r['latent_std']):.3f} sigreg {float(r.get('sigreg') or 0):.2f}")
PY
