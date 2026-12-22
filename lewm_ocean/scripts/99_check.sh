#!/usr/bin/env bash
# Quick status: disk space, data/cache presence, recent jobs. Run anywhere on the cluster.
source "$(dirname "$0")/config.env"
echo "== space";  df -h "$SCRATCH_ROOT" 2>/dev/null | tail -1; (command -v myquota >/dev/null && myquota) || true
for d in "$DATA_DIR" "$CACHE_DIR" "$CKPT_DIR" "$RUNS_DIR"; do printf '%-60s ' "$d"; du -sh "$d" 2>/dev/null | cut -f1 || echo missing; done
echo "== jobs"; squeue -u "$USER" 2>/dev/null; sacct -u "$USER" -S today --format=JobID,JobName,Partition,State,Elapsed,AllocTRES%40 2>/dev/null | tail -15
