# plot data and scores for a new baseline. usage: dn_stats.sh NAME ...
set -e; cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; export OMP_NUM_THREADS=4
$PY figures_authors_data.py "$@"; $PY grid_data.py "$@"; $PY figures_bias_data.py "$@"
for n in "$@"; do flock ../results/.paper_metrics.lock $PY paper_metrics.py $n; done; $PY heat_by_layer.py "$@"; echo "STATS DONE $*"
