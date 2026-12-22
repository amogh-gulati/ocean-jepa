#!/bin/bash
# 2026-12-09: rerun Experiment D on the old-split PJ8L and VJ2 with the latent-drift rows added (separate output dir,
# results/expD_oldsplit/ is left as it was). Same seed/cases/probe recipe, so the stat_/hp_ numbers should reproduce.
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; O=/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18
PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python
export PYTHONPATH=$O/scripts OMP_NUM_THREADS=14 PYTHONUNBUFFERED=1 EXPD_DEVICE=cpu
for m in VJ2 PJ8L; do EXPD_OUT=$C/results/expD_oldsplit_drift $PY $C/scripts/oldsplit_runner/expD.py $m=$O/results/${m}_s15/best.pt 2>&1 | grep -v -i warn > $C/logs/expD_drift_$m.log; echo "DONE $m $(date -Is)"; done
