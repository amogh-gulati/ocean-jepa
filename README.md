# Predicting the Ocean in Latent Space: a JEPA world model for global ocean emulation

Computer Vision, Fall 2026: final project (**Agent Track**, research project).

The report is in `paper/main.pdf`, with LaTeX source in `paper/`. Appendix A of the report is the Agent Log.

## What this is
This project trains a JEPA ocean emulator at native 1° on Samudra 2's data split (OM4; train 1975–2013, test Oct 2014–Dec 2022):
- an encoder maps each 5-day, 77-channel ocean state to a latent;
- a forcing-conditioned predictor rolls that latent forward;
- training is against an EMA teacher's latent;
- a flow-matching decoder samples the small scales.

It is compared with Samudra 2 (the authors' rollout), on 8-year runs and 100-year stability tests.

## Layout
| Path | Contents |
|---|---|
| `src/model.py`, `src/train.py` | JEPA model and training (latent loss, replay buffer, added-heat and initial-heat losses, residual-T/S and state-plus-change options) |
| `src/train_flowdec*.py`, `src/flow.py` | flow-matching sampling decoder |
| `src/pretrain_mask.py` | V-JEPA-style masked pretraining |
| `src/prepare*.py`, `src/flux_tables.py` | data cache from the OM4 / Samudra 2 zarr stores |
| `src/eval_*.py`, `src/paper_metrics.py`, `src/stats_v2split.py` | Samudra 2 paper metrics |
| `src/century_*.py`, `src/long_stability.py` | 100-year runs |
| `src/heat_*.py`, `src/diagnostics/` | heat-uptake, placement, forcing-swap and latent-retention probes |
| `src/figures/` | all figures |
| `configs/` | one JSON per run (`J2R3_s15` = the JEPA in the report; `VJ2*` = V-JEPA; `J2R3IHD_s15` = state-plus-change) |
| `docs/EXPERIMENT_LOG_*.md` | timestamped, append-only log written during the runs (every Slurm job id) |
| `lewm_ocean/` | SIGReg / LeWM ablation in the public Samudra codebase (PR #1047): patches, Cloud Bursting job scripts, results JSON (report Sec. 7) |
| `history/` | the earlier October 2026 campaign, plus a dated folder listing (`PROVENANCE.md`) |

## Running
- Training: `sbatch src/train_any.sbatch <config name>`, which runs `src/train.py --config configs/<name>.json`.
- Sampling decoder: `src/flowdec_any.sbatch`.
- Evaluation: `src/eval_v2split.py`.

Paths to the data cache are cluster-specific (NYU HPC `/scratch`); see `src/train.py` (`CACHE`). Checkpoints and data are not included.

## Dates
The work ran from October to December 2026 in unversioned folders on the cluster. This repository was created on 2026-12-21 and committed in stages. `docs/` and `history/PROVENANCE.md` give the dated record.
