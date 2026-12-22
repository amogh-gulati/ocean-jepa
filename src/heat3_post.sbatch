#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-17 night: scores for a new heat painter + its sampling decoder. usage: heat3_post.sbatch stats|eval|full PAINT FLOW
set -uo pipefail; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts
if [ $1 = stats ]; then $PY closure_share.py $2=VJ2_s15; bash dn_stats.sh $3
else LOOP=$1 $PY century_loop.py $3=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/VJ2_s15/best.pt+ndfield:/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$2+flow:/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/$3; fi
echo "POST DONE $1 $2 $3 $(date -Is)"
