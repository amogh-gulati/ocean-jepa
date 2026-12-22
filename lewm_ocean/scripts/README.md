# Cloud Bursting run kit (JEPA Ocean, Panic! at the Pixel)

Status (2026-12-01): written and logic-tested in a cloud sandbox with fake `torchrun`/`nvidia-smi`;
every command-line flag was parsed against the real config classes of PR #1047 head `2e43e6a`.
**Not yet run on Cloud Bursting.** Expect small fixes on first contact (module names, internet access, quota).

Everything big lives in `/scratch/<NetID>/cv-ocean/` on the cluster. Nothing goes to iCloud.
Never use the Torch cluster for compute (course rule).

## One-time: copy this folder to the cluster
Upload this folder's files to `/scratch/<NetID>/cv-ocean/scripts/` (OOD Files app, Scratch > cv-ocean > New Directory `scripts` > Upload).
Nothing goes in the home folder: tools, caches and Python builds all live under `cv-ocean/` too.
Always `cd /scratch/$USER/cv-ocean/scripts` before `sbatch`, because the scripts find `config.env` through the submit directory.

## Run order

| step | command | where | cost |
| --- | --- | --- | --- |
| 0 | `srun --account=csci_ga_2271-2026fa --partition=n2c48m24 --time=01:00:00 --pty bash` then `cd /scratch/$USER/cv-ocean/scripts && bash 00_setup_env.sh` | CPU | 0 GPU-h |
| 1 | `sbatch 01_download_data.sbatch` (~92 GB, re-run resumes) | CPU | 0 GPU-h |
| 2 | `sbatch 02_prepare_cache.sbatch` (~36 GB cache, training-only statistics) | CPU | 0 GPU-h |
| 3 | `sbatch 05_evaluate.sbatch amogh '{"PJ1":".../PJ1_s15_best.pt","PJ4":"...","PJ8L":"...","PJ9R":"..."}'` | 1×A100 | ~0.1 GPU-h |
| 3b | `sbatch 06_rmse_vs_time.sbatch amogh PJ1=.../PJ1_s15_best.pt PJ4=... PJ8L=... PJ9R=...` (main plot: field RMSE vs time 2014–22) | 1×A100 | not measured yet |
| 4 | `sbatch 03_profile_gpu.sbatch` (30 batches of PJ4) | 2×A100 | ~0.5–1 GPU-h |
| 5 | `sbatch 04_train.sbatch pure_jepa_om4/pj4.yaml PJ4_v2609_s15 15` | 2×A100 | estimate after step 4 (~10–15 GPU-h, unprofiled) |

Steps 0–3 are cheap. Step 5 is the first expensive job: send the step-4 output to Claude first.
Check anytime with `bash 99_check.sh`; job logs are in `/scratch/<NetID>/cv-ocean/logs/`.

Copy Amogh's `*_s15_best.pt` files into `/scratch/<NetID>/cv-ocean/checkpoints/` before step 3.
His checkpoints were trained on the v2025-11 data; scores on our v2026-09 cache will be close to, not equal to, his recorded numbers. That gap is itself useful (it measures the data-version effect).

## What each file does
- `config.env`: every path, partition and the pinned commit. Edit only this file.
- `00_setup_env.sh`: clones Samudra, checks out `2e43e6a`, builds a Python 3.12 venv with `uv`, installs the package.
- `01_download_data.sbatch`: `rclone` copy of the public `v2026-09/om4_onedeg` (unfiltered 1°) store from NYU OSN.
- `02_prepare_cache.sbatch`: `samudra jepa prepare` builds the anomaly cache.
- `03_profile_gpu.sbatch`: short PJ4 run, prints wall time, peak GPU memory and a GPU-hour estimate.
- `04_train.sbatch`: full run, `#SBATCH --requeue`; resumes from `last.pt` automatically, skips if `training_complete.json` exists. 8 h limit per job; just resubmit the same command to continue.
- `05_evaluate.sbatch`: the PR scorecard (1990s holdout + 2014–22 +1 W/m² heat response).
- `06_rmse_vs_time.sbatch` + `rmse_vs_time.py`: free run 2014-10 → 2022, per-field area/volume-weighted RMSE vs time for every model plus a climatology reference line; PNG + CSV + JSON. Tested on fake data only.
- `99_check.sh`: disk, data/cache sizes, your jobs today.

## Known unknowns
- Whether compute nodes have internet (needed for `uv`, `git clone`, `rclone`). If not, run 00 and 01 from the login/OOD shell.
- `/scratch` quota: need ~92 GB data + ~36 GB cache + checkpoints (~150 GB total).
- The 2014–2022 forecast-skill scorecard versus Samudra 2 does not exist in the PR yet; that is our next code task.
- Idle rule: nodes stop after 20 min of low GPU use, so never leave a GPU job waiting on downloads.

## LeWM-Ocean (added 2026-12-02)
New files: `07_setup_lewm.sh`, `lewm-ocean.patch`. Upload both to `/scratch/$USER/cv-ocean/scripts/` (with the updated `config.env`).
1. `cd /scratch/$USER/cv-ocean/scripts && bash 07_setup_lewm.sh` (no GPU, seconds). Makes `code/Samudra-lewm` as a separate checkout; `code/Samudra` (PJ jobs) is not touched.
2. Only after approval: `CODE_REPO=/scratch/$USER/cv-ocean/code/Samudra-lewm sbatch 03_profile_gpu.sbatch pure_jepa_om4/lewm4.yaml 30`
