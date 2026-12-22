#!/bin/bash
# 2026-12-09: Experiment D (+fsmooth9) and C on J1_s15 (new split). CPU.
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python
export OMP_NUM_THREADS=14 PYTHONUNBUFFERED=1 EXPD_DEVICE=cpu; cd $C/scripts
EXPD_OUT=$C/results/expD $PY expD.py J1_s15=$C/results/J1_s15/best.pt 2>&1 | grep -v -i warn > $C/logs/expD_J1_s15.log; echo "DONE expD J1 $(date -Is)"
EXPD_FSMOOTH=0:9,1:9,2:9 EXPD_OUT=$C/results/expD $PY expD.py J1_s15_fsmooth9=$C/results/J1_s15/best.pt 2>&1 | grep -v -i warn > $C/logs/expD_J1_s15_fsmooth9.log; echo "DONE expD J1 fsmooth $(date -Is)"
EXPC_OUT=$C/results/expC $PY expC.py J1_s15=$C/results/J1_s15/best.pt 2>&1 | grep -v -i warn > $C/logs/expC_J1.log; echo "DONE expC J1 $(date -Is)"
$PY -I collect_results.py > /dev/null; echo "ALL DONE $(date -Is)"
