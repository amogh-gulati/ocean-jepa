#!/bin/bash
# wait for NAME's 8-yr anchors, then score it. usage: after_heat2.sh NAME LOG
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; cd $C; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; N=$1; L=$2; export OMP_NUM_THREADS=3
while ! grep -q "^$N LONG" $L 2>/dev/null; do grep -H "Traceback\|CANCELLED" $L 2>/dev/null && { tail -5 $L; exit 1; }; sleep 20; done; echo "$N 8-yr run done $(date)"; grep "^$N LONG" $L | cut -c1-700
$PY scripts/paper_metrics.py $N 2>&1 | tail -1 & $PY scripts/check_paper_definitions.py $N 2>&1 | grep own & $PY scripts/figures_authors_data.py $N 2>&1 | tail -1 & $PY scripts/figures_gifs_data.py $N 2>&1 | tail -1 | cut -c1-60 & $PY scripts/v2paper_heat_trend.py $N 2>&1 | tail -1 & $PY scripts/check_hotspots.py $N 2>&1 | grep var_ | cut -c1-260 & wait
python3 scripts/show_paper_metrics.py v2paper J2R3FLW512_s15 VJ2FLW512D_s15 $N; echo "SCORED $N $(date)"
