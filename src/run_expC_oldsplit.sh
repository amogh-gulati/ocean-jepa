#!/bin/bash
# 2026-12-09: Experiment C (phase vs amplitude latent sensitivity) on old-split PJ8L, VJ2, PJ4, each with a
# re-initialised-weights control. CPU, 16 frames, about 8 min per encoder.
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; O=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python
export PYTHONPATH=$O/scripts OMP_NUM_THREADS=14 PYTHONUNBUFFERED=1 EXPC_RANDOM=1 EXPC_OUT=$C/results/expC_oldsplit
cd /
for m in PJ8L VJ2 PJ4; do $PY $C/scripts/oldsplit_runner/expC.py $m=$O/results/${m}_s15/best.pt 2>&1 | grep -v -i warn > $C/logs/expC_oldsplit_$m.log; echo "DONE $m $(date -Is)"; done
