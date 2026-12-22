# LeWM-Ocean handoff for Amogh (Kanishka's experiments, Dec 1–10, 2026)

Everything needed to write up the LeWM / SIGReg part of the report and to rerun it.
All numbers are **observed, seed 15, single seed**. Nothing here is estimated unless it says so.

## 1. The result in four lines

1. Vanilla LeWM inside your PR #1047 pipeline (LEWM4) loses to PJ4 on every measure (2014–22 SST RMSE 0.663 vs 0.492; climatology 0.733).
2. Leave-one-out pilots and a no-regularizer control show the cause is **adding SIGReg**: PJ4 with no regularizer scores 8.05 at epoch 3 (PJ4 7.59), PJ4 + SIGReg 0.1 scores 10.99, PJ4 + SIGReg 0.01 scores 14.26.
3. Latents stay healthy under SIGReg (std 0.82–0.85, no collapse) while physics gets worse: PJ4SIG is no better than climatology on any variable over 2014–22.
4. Decoder test: a fresh decoder on the frozen LEWM4 encoder still gives 0.365 °C SST error vs 0.199 for PJ4, so the encoder lost information.

Hypothesis (not tested): SIGReg's isotropic-Gaussian target fights the anisotropic, multiscale structure of ocean variability.

## 2. Code (`code/`)

- Base: m2lines/Samudra PR #1047 at `2e43e6a7e3704c002b1dd797622956edafd3d991`.
- `0001-…patch`: LeWM-Ocean. Adds `loss.sigreg` (Epps–Pulley SIGReg ported from le-wm), `target: online` (no EMA teacher), `model.projector_hidden` / `model.pred_projector`, the `lewm4.yaml` preset, and tests. All defaults are off, so PJ presets behave exactly as before.
- `0002-…patch`: computes SIGReg in fp32 under bf16 autocast.
- `lewm-ocean-full.diff`: the same two patches as one diff, for reading.

Apply:
```
git fetch origin pull/1047/head && git checkout 2e43e6a
git checkout -b experiment/lewm-ocean
git am code/0001-*.patch code/0002-*.patch
```
Checked on Dec 22: both patches apply cleanly to 2e43e6a. On the cluster they were applied with `git am` (commits 567018e and 084f862); a fresh `git am` gives different hashes but identical code. **The branch is not on GitHub**; it exists only on the cluster and as these patches.

PJ4SIG, PJ4SIG01, PJ4NOREG and the pilots need **no extra code**: they are config overrides on these two patches (table below).

## 3. Runs (`results/runs.json` has the same list)

All on NYU HPC Cloud Bursting, 2× A100 40GB, batch 4, OM4 v2026-09 (1°), seed 15. Folders are under `/scratch/ks8413/cv-ocean/runs/`.

| Run | Config and overrides | Job | Result |
|---|---|---|---|
| PJ4_v2609_s15 | `pj4.yaml` (PR as is) | 53115 | best selection 4.99 (ep 19); SST 0.492 |
| LEWM4_v2609_s15 | `lewm4.yaml` | 54325 | 13.94 (ep 19); SST 0.663 |
| PJ4SIG_v2609_s15 | `pj4.yaml --loss.sigreg 0.1 --loss.vicreg_variance 0 --loss.vicreg_covariance 0` | 62540 | 10.99 (best ep 3), 21.0 at ep 7, 15.1 at ep 20; SST 0.727 |
| PJ4SIG01_v2609_s15 | as PJ4SIG with `--loss.sigreg 0.01` | 66272 | 14.26 (ep 3), 14.66 (ep 4); cancelled ~ep 5 |
| L_EMA (pilot) | `lewm4.yaml --target teacher` | 55548–51 | 19.6 at ep 3 |
| L_VICREG (pilot) | `lewm4.yaml --loss.sigreg 0 --loss.vicreg_variance 1 --loss.vicreg_covariance 0.1` | 55548–51 | 15.8, collapsed (std 0.01) |
| L_NOPROJ (pilot) | `lewm4.yaml --model.projector_hidden null --model.pred_projector false` | 55548–51 | 18.8 |
| P_NOLN (pilot) | `pj4.yaml --model.latent_norm false` | 55548–51 | 10.4 |
| PJ4NOREG (pilot) | `pj4.yaml --loss.vicreg_variance 0 --loss.vicreg_covariance 0 --loss.sigreg 0` | 67184 | 10.20 / 8.53 / 8.05 (ep 1–3), std 0.52→0.42 |
| Decoder test | `09_readout_probe.sbatch` | 55552 | SST: PJ4 0.218/0.190/0.199, LEWM4 0.395/0.342/0.365 (as trained / more training / fresh) |

Selection score = error on Oct 2013–Oct 2014, lower is better. Pilots stop after epoch 3. The exact mapping of jobs 55548–55551 to the four pilots is in the cluster `logs/` folder.

Rerun a full run (from `/scratch/<you>/cv-ocean/scripts`):
```
CODE_REPO=$SCRATCH_ROOT/code/Samudra-lewm sbatch --time=12:00:00 04_train.sbatch pure_jepa_om4/pj4.yaml PJ4SIG_v2609_s15 15 --loss.sigreg 0.1 --loss.vicreg_variance 0 --loss.vicreg_covariance 0
```
Pilot: `sbatch 08_pilot.sbatch <yaml> <name> <overrides>`. Score: `05_evaluate.sbatch` (PR scorecard) and `06_rmse_vs_time.sbatch <out> NAME=path/best.pt ...`.

## 4. Results files (`results/`)

| File | What |
|---|---|
| `rmse_2014_2022.json` | Mean RMSE, Oct 2014–Dec 2022 free run, 7 variables, climatology / PJ4 / LEWM4 / PJ4SIG (job 66340) |
| `scorecard.json` | PR #1047 scorecard for the best checkpoints (jobs 54209, 54627, 66261) |
| `epoch3.json` | Epoch-3 selection and latent std for all nine variants |
| `curves.json` | Selection and latent std by epoch: PJ4SIG (20), PJ4SIG01 (3–4), PJ4NOREG (1–3) |
| `probe.json` | Decoder test numbers |
| `runs.json` | The run list above |

On the cluster: scorecards in `runs/scorecards/`, RMSE-vs-time CSV/JSON/PNG in `runs/rmse/{amogh,pj4_compare,lewm4_vs_pj4,pj4sig_compare}/`, logs in `logs/`, checkpoints `runs/<run>/best.pt`.

## 5. Scripts (`scripts/`)

Cloud Bursting job scripts used for every run. `config.env` holds all paths (everything under `/scratch/$USER/cv-ocean`). `07_setup_lewm.sh` makes the LeWM worktree and applies the patches. `rmse_vs_time.py` and `readout_probe.py` are our evaluation helpers. `README.md` there explains the order.

## 6. Slides (`slides/`)

`Team25_PanicAtThePixel_3slides_CourseTemplate.pptx` (last edited Dec 10) and `JEPA_Ocean_Dec10_NYU_Final.pptx`.

## 7. Limits to state in the report

- One seed for every run; PJ4NOREG and the other pilots are 3 epochs only.
- PJ4SIG01 and PJ4NOREG have no scorecard or 2014–22 RMSE.
- 1° OM4 only; no claims about resolved mesoscale eddies.
- Our PJ4 retrain is slightly worse than your checkpoint (2014–22 SST 0.492 vs 0.476, temperature 0.207 vs 0.197; salinity and currents the same). LeWM is compared against our retrain.

## 8. Access

Amogh needs read access to `/scratch/ks8413/cv-ocean` to open checkpoints and logs; Kanishka sets that on the cluster.
