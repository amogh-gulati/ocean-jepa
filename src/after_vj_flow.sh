#!/bin/bash
# 2026-12-16: wait for VJ2FLW512D_s15's 8-yr run, then score it and draw the round-3 GIFs and figures.  usage: after_vj_flow.sh JOBID
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; cd $C; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; N=VJ2FLW512D_s15; L=logs/v2s-VJ2FLW512D-$1.out; export OMP_NUM_THREADS=3
while ! grep -q "LONG DONE" $L; do grep -H Traceback $L && exit 1; st=$(sacct -j $1 -X -n -P -o state); [[ $st =~ RUNNING|PENDING|REQUEUED ]] || { echo "job $st"; exit 1; }; sleep 20; done
echo "8-yr run done $(date)"
$PY scripts/paper_metrics.py $N 2>&1 | tail -1 & $PY scripts/check_paper_definitions.py $N 2>&1 | grep own & $PY scripts/figures_authors_data.py $N 2>&1 | tail -1 & $PY scripts/figures_gifs_data.py $N 2>&1 | tail -1 | cut -c1-60 & $PY scripts/v2paper_heat_trend.py $N 2>&1 | tail -1 & $PY scripts/check_hotspots.py $N 2>&1 | grep var_ | cut -c1-260 > logs/hotspots_$N.txt & wait
ln -sf ../../figures_authors_r2/cache/gif_$N.npz figures_authors_r3/cache/
$PY scripts/figures_gifs_plot_r3.py 2>&1 | grep -v Warn & $PY scripts/figures_authors_plot_r3.py 2>&1 | grep -v Warn & wait
python3 scripts/show_paper_metrics.py v2paper VJ2_s15 J2R3FLW512_s15 $N; $PY scripts/check_hotspots.py $N 2>&1 | grep var_ | cut -c1-260; echo "ALL DONE $(date)"
