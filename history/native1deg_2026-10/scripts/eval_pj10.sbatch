#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --partition=l40s_courant,rtx6000_courant,h200_courant,l40s_public,h200_public
#SBATCH --qos=gpu48
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ag11542/ocean/replay_buffer/jepa_native1deg_2026-10-18/logs/%x-%j.out
# After training: 1990s scorecard, 2014-22 control / +1 W/m2 / x1.1 heat response, 12-step heat gain, 96-yr stability.
# usage: sbatch --job-name=pj10-eval eval_pj10.sbatch PJ10_s15      (scorecard.json / long_stability.json writes are serialized by flock)
set -uo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
R=/scratch/ag11542/ocean/replay_buffer; C=$R/jepa_native1deg_2026-10-18; PY=$R/Samudra/.venv/bin/python
N=$1; CK=$C/results/$N/best.pt
cd $C/scripts
flock $C/results/.eval.lock $PY evaluate.py $N=$CK || echo "FAILED scorecard"
(cd $R/heat_response_2026-10-20/scripts && $PY jepa_response.py $N && $PY heat_gain.py $N) || echo "FAILED heat response"
flock $C/results/.eval.lock $PY long_stability.py 2 $N=$CK || echo "FAILED long stability"
echo EVAL_DONE $N
