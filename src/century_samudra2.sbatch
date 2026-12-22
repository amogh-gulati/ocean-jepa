#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --partition=rtx6000_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --job-name=v2s-S2century
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
set -euo pipefail; unset PYTHONPATH DATA_PATH; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /scratch/ag11542/ocean/replay_buffer/feb_baseline/Samudra; K=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/data_samudra2_paper/ckpt/ema_ckpt.pt; D=/scratch/ag11542/ocean/ocean_data_1_deg_new; O=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/samudra2_paper_ckpt
A="--config /scratch/ag11542/ocean/replay_buffer/ar4_vs_v2_e70_eval_2026-10-08/scripts/eval2014_cuda.yaml --ckpt_path $K --data_root $D --ohc_cp 3850 --ohc_rho 1025 --band_convention partition --skip_reference"
S2T0=0 S2OUT=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/century/S2PAPER.npz .venv/bin/python /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/century_samudra2.py $A --output_dir $O/century --years 100 --forcing_start 1975-01-03 --forcing_end 2022-12-30 --initialization_start 1975-01-03 --flush_every_model_steps 365
echo S2CENTURY DONE
