#!/bin/bash
# debug-agent CPU chain, one step at a time; every step is skipped if its output exists, so it can be restarted as is.
# usage: setsid nohup scripts/debug/run_chain.sh > logs/dbg-chain_<date>.log 2>&1 &
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
# glibc returns big tensors to the kernel on every free; keeping them cuts a CPU rollout step from 6.0 to ~1 s
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 MALLOC_TOP_PAD_=268435456 KMP_BLOCKTIME=0
PY="/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I -W ignore"; D=results/debug
for r in J1 J2 VJ2 J2R3; do
  [ -f $D/latcache/${r}_pred.npy ] || $PY scripts/debug/make_latcache.py $r || { echo "FAILED latcache $r"; exit 1; }
  [ -f $D/a1a2_$r.json ] || $PY scripts/debug/a1a2_error_by_scale.py $r || { echo "FAILED a1a2 $r"; exit 1; }
  [ -f $D/a3_$r.json ] || $PY scripts/debug/a3_heat_probes.py $r || { echo "FAILED a3 $r"; exit 1; }
  echo "CHAIN $r complete $(date)"
done
[ -f $D/a3_RAND.json ] || $PY scripts/debug/a3_heat_probes.py RAND || { echo "FAILED a3 RAND"; exit 1; }
echo "CHAIN all complete $(date)"
