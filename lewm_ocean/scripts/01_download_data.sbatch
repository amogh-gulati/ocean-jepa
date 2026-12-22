#!/usr/bin/env bash
#SBATCH --job-name=om4-download
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/cv-ocean/logs/%x-%j.out
# Copies the public OM4 v2026-09 1-degree UNFILTERED release (~92 GB) to /scratch. CPU only.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.env"
mkdir -p "$DATA_DIR"

if ! command -v rclone >/dev/null 2>&1; then
  echo "Fetching a user-local rclone binary"
  tmp=$(mktemp -d -p "$TOOLS_DIR")
  curl -fsSL -o "$tmp/rclone.zip" https://downloads.rclone.org/rclone-current-linux-amd64.zip
  unzip -q "$tmp/rclone.zip" -d "$tmp"
  cp "$tmp"/rclone-*-linux-amd64/rclone "$TOOLS_DIR/bin/"
fi
rclone config create nyu-osn-public s3 provider=Other anonymous=true endpoint=https://nyu1.osn.mghpcc.org/ >/dev/null
# --ignore-existing makes a re-run resume where it stopped.
rclone copy --progress --stats 60s --stats-one-line --transfers 32 --checkers 32 --ignore-existing \
  "nyu-osn-public:$DATA_URL_PREFIX" "$DATA_DIR"
# Fallback if rclone is blocked: (activate env first) python scripts/clone_data.py "$DATA_DIR" --local_cluster
du -sh "$DATA_DIR"/*
ls "$DATA_DIR"
echo "Download done. Next: sbatch 02_prepare_cache.sbatch"
