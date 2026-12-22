#!/bin/bash
#SBATCH --account=torch_pr_347_lzanna
#SBATCH --partition=rtx6000_lzanna
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --job-name=v2s-evalloop-S
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 100 yr with ONLY the 2014-10-10..2022-12-24 forcing repeated, start from OM4 2014-10-10. Samudra 2 (authors' checkpoint), with the 50 C guard.
set -uo pipefail; unset PYTHONPATH DATA_PATH; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
D=/scratch/ag11542/ocean/ocean_data_1_deg_new; O=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/century_eval; W="--forcing_start 2014-10-10 --forcing_end 2022-12-25 --initialization_start 2014-10-10 --years 100 --ohc_cp 3850 --ohc_rho 1025 --band_convention partition --skip_reference"
cd /scratch/ag11542/ocean/replay_buffer/feb_baseline/Samudra
S2T0=2903 S2OUT=$O/S2PAPER.npz .venv/bin/python /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/scripts/century_samudra2.py --config /scratch/ag11542/ocean/replay_buffer/ar4_vs_v2_e70_eval_2026-10-08/scripts/eval2014_cuda.yaml --ckpt_path /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/data_samudra2_paper/ckpt/ema_ckpt.pt --data_root $D --output_dir $O/S2PAPER_run $W --flush_every_model_steps 365 || echo "S2 stopped"
echo "S2 EVALLOOP DONE"
