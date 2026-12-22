#!/bin/bash
# 2026-12-16: when HEAT2FLW512_VJ2_s15's 8-yr run lands: score it, draw figures_authors_r4, build talk/JEPA_ocean_talk_v2.pptx
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; cd $C; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; N=HEAT2FLW512_VJ2_s15
bash scripts/after_heat2.sh $N logs/v2s-HEAT2-VJ2-26858348.out || exit 1
export OMP_NUM_THREADS=8 VJ=$N; $PY scripts/heat_by_layer.py $N 2>&1 | tail -1; $PY scripts/warm_map_match.py $N 2>&1 | tail -1
$PY scripts/figures_authors_plot_r4.py > logs/figs_r4.log 2>&1 & $PY scripts/figures_gifs_plot_r4.py > logs/gifs_r4.log 2>&1 & wait; grep -h Error logs/figs_r4.log logs/gifs_r4.log
find talk/media_v2 -type f ! -name cover.png -delete; /scratch/ag11542/cache_dir/tmp/claude-4666770/s/550093393063/scratchpad/deck/v/bin/python talk/build_deck_v2.py; echo "DECK BUILT $(date)"
