#!/bin/bash
#SBATCH --account=torch_pr_347_courant
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# Samudra 2, the authors published 1-deg checkpoint: 8-yr run (to verify against the authors' rollout v2paper), then the 28 short forecasts. Commands as refs_regen/*.sbatch.
set -euo pipefail; unset PYTHONPATH DATA_PATH; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
R=/scratch/ag11542/ocean/replay_buffer; O=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/samudra2_paper_ckpt; K=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/data_samudra2_paper/ckpt/ema_ckpt.pt; D=/scratch/ag11542/ocean/ocean_data_1_deg_new
cd $R/feb_baseline/Samudra
.venv/bin/python scripts/rollout_100yr/rollout_repeat_forcing.py --config $R/ar4_vs_v2_e70_eval_2026-10-08/scripts/eval2014_cuda.yaml --ckpt_path $K --data_root $D --output_dir $O/eval2014 --no_forcing_repeat --ohc_cp 3850 --ohc_rho 1025 --years 9 --pred_pentads 598 --forcing_start 2014-10-10 --forcing_end 2022-12-25 --flush_every_model_steps 73 --band_convention partition --skip_reference; echo "LONG PAPER DONE"
mkdir -p $O/short/v2
.venv/bin/python $O/scripts/run_forecasts.py --config $R/short_horizon_eval_2026-10-01/eval.yaml --ckpt_path $K --data_root $D --output_dir $O/short/v2 --years 48 --pred_pentads 3501 --no_forcing_repeat --forcing_start 1975-01-03 --forcing_end 2022-12-30 --skip_reference --ohc_cp 3850 --ohc_rho 1025 --band_convention v1_cumulative; echo "SHORT PAPER DONE"
