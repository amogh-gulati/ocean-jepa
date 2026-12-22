#!/bin/bash
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 MALLOC_TOP_PAD_=268435456 KMP_BLOCKTIME=0
for pr in b6:J1 b6:J2 b6:VJ2 b8:J1 b8:J2 b8:VJ2 b8:RAND a5:J1 a5:J2 a5:VJ2 a5:J2R3 b7:J1 b7:J2 b7:VJ2; do p=${pr%%:*}; r=${pr##*:}
  [ -f results/debug/e_${p}_$r.json ] || /scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I -B -W ignore scripts/debug/e_latent_diag.py $p $r || echo "FAILED $pr"; done
echo "E all complete $(date)"
