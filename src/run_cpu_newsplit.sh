#!/bin/bash
# 2026-12-09: CPU analyses on the NEW-split models (scripts/ copies, new cache): stats, Experiment D (+fsmooth9), Experiment C.
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python
export OMP_NUM_THREADS=14 PYTHONUNBUFFERED=1 EXPD_DEVICE=cpu
cd $C/scripts
$PY -I stats_v2split.py 2>&1 | grep -v -i warn > $C/logs/stats_newsplit.log; echo "DONE stats $(date -Is)"
for m in J2_s15 VJ2_s15; do EXPD_OUT=$C/results/expD $PY expD.py $m=$C/results/$m/best.pt 2>&1 | grep -v -i warn > $C/logs/expD_$m.log; echo "DONE expD $m $(date -Is)"; done
for m in J2_s15 VJ2_s15; do EXPD_FSMOOTH=0:9,1:9,2:9 EXPD_OUT=$C/results/expD $PY expD.py ${m}_fsmooth9=$C/results/$m/best.pt 2>&1 | grep -v -i warn > $C/logs/expD_${m}_fsmooth9.log; echo "DONE expD ${m}_fsmooth9 $(date -Is)"; done
EXPC_OUT=$C/results/expC $PY expC.py J2_s15=$C/results/J2_s15/best.pt VJ2_s15=$C/results/VJ2_s15/best.pt 2>&1 | grep -v -i warn > $C/logs/expC_newsplit.log; echo "DONE expC $(date -Is)"
$PY -I collect_results.py > /dev/null; echo "ALL DONE $(date -Is)"
