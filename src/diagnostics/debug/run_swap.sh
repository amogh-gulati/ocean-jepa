#!/bin/bash
# forcing-swap and +1 W/m2 tests; starts when run_chain.sh has printed "CHAIN all complete". Restartable (skips existing outputs).
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 MALLOC_TOP_PAD_=268435456 KMP_BLOCKTIME=0
PY="/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I -B -W ignore"; OLD=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18
until grep -q "CHAIN all complete" logs/dbg-chain_2026-12-16.log; do grep -q FAILED logs/dbg-chain_2026-12-16.log && { echo "FAILED: main chain stopped"; exit 1; }; sleep 30; done
for r in J1 J2 J2R3 VJ2 J1b J2b; do [ -f results/debug/swap_$r.json ] || $PY scripts/debug/c_forcing_swap.py $r=$r || echo "FAILED swap $r"; done
for r in PJ10 PJ10H; do [ -f results/debug/swap_$r.json ] || DBG_CACHE=$OLD/cache $PY scripts/debug/c_forcing_swap.py $r=$OLD/results/${r}_s15/best.pt || echo "FAILED swap $r"; done
echo "SWAP all complete $(date)"
