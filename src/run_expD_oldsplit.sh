#!/bin/bash
# Experiment D on the old-split JEPAs (CPU; run inside the hold-cpu allocation). Normal forcing, then a 9-degree smoothed-forcing control.
set -u
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/scripts
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python
export PYTHONPATH=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/scripts OMP_NUM_THREADS=14 PYTHONUNBUFFERED=1
for m in PJ8L VJ2 PJ4; do EXPD_OUT=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/expD_oldsplit $PY /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/oldsplit_runner/expD.py $m=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/results/${m}_s15/best.pt 2>&1 | grep -v -i warn > /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/expD_oldsplit_$m.log; echo "DONE $m $(date -Is)"; done
for m in PJ8L VJ2; do EXPD_FSMOOTH=0:9,1:9,2:9 EXPD_OUT=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/expD_oldsplit $PY /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/oldsplit_runner/expD.py ${m}_fsmooth9=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18/results/${m}_s15/best.pt 2>&1 | grep -v -i warn > /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/expD_oldsplit_${m}_fsmooth9.log; echo "DONE ${m}_fsmooth9 $(date -Is)"; done
