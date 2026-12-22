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
| `lewm_ocean/` | SIGReg / LeWM ablation in the public Samudra codebase (PR #1047): patches, Cloud Bursting job scripts, results JSON (report Sec. 6) |
| `history/` | the earlier October 2026 campaign, plus a dated folder listing (`PROVENANCE.md`) |

## Running
- Training: `sbatch src/train_any.sbatch <config name>`, which runs `src/train.py --config configs/<name>.json`.
- Sampling decoder: `src/flowdec_any.sbatch`.
- Evaluation: `src/eval_v2split.py`.

Paths to the data cache are cluster-specific (NYU HPC `/scratch`); see `src/train.py` (`CACHE`). Checkpoints and data are not included.

## Dated results pages
> **If a link below does not open**, its page may still be private. Please let us know at ag11542@nyu.edu or ks8413@nyu.edu and we will make it public.

The agent built these results pages while the work happened, and each was updated as new results came in. The date is when the page was last updated, so the work it shows is from that date or earlier. Together they trace how the recipe was found and fixed: replay buffer, pure latent JEPA, heat losses, sampling decoder, then the final comparison on Samudra 2's split.

| Last updated | Page | Note |
|---|---|---|
| 2026-10-13 | [Replay buffer training for Samudra: setup and evaluation (doc)](https://claude.ai/artifact/4GMynj5VwgRQY3VR7egsHu) | replay-buffer training, the starting point inherited by the JEPA |
| 2026-10-15 | [JEPA RL Report](https://claude.ai/artifact/KbXVVFtTyzLQW5WGb6XJRL) | early JEPA campaigns |
| 2026-10-19 | [JEPA Ocean Viva Guide](https://claude.ai/artifact/XszS6AgFjvQthYdy3mmcnb) | explainer of the first JEPA design |
| 2026-10-19 | [From JEPA to N1](https://claude.ai/artifact/SwkfbCKJobF4FJ1qY3qtnp) | move to the native-1° model |
| 2026-10-19 | [N1 vs Samudra v2](https://claude.ai/artifact/TDiaz1kXE4enHsp6DaQj9m) | first native-1° comparison |
| 2026-10-19 | [Six Models vs Samudra v2](https://claude.ai/artifact/3B457NTfZ5ELQtLofLVX5k) |  |
| 2026-10-20 | [Pure JEPA Tracker](https://claude.ai/artifact/9DejfeN6qisLENUSsWTLzJ) | run tracker for the pure (latent-only) JEPA |
| 2026-10-20 | [Pure JEPA vs Samudra v2](https://claude.ai/artifact/Pb1RMucoDBGVNUYXVL6hut) |  |
| 2026-10-21 | [PJ9 Heat Terms](https://claude.ai/artifact/1HVE5EpHRKcwpQ1MEcQL6R) | first heat losses |
| 2026-10-21 | [Replay & first-out models: 90-day skill](https://claude.ai/artifact/8JCgsaBBcmec2aoW7bkT6w) |  |
| 2026-10-21 | [First-Out BPTT from Scratch](https://claude.ai/artifact/Y9tfkSdZaghoYg2sd93Esr) |  |
| 2026-10-21 | [Replay AR4 Patch Masking](https://claude.ai/artifact/FYDXEqWhgoz8FvCMaUC37s) |  |
| 2026-10-21 | [First-Out Fine-Tuned from v2](https://claude.ai/artifact/Xqi9U4gpWUtt1mXe2yvbEr) |  |
| 2026-10-21 | [JEPA Replay Lead Caps](https://claude.ai/artifact/49RJG2WAX76zbzaLQz8YoT) | how far the replay buffer may run |
| 2026-10-22 | [Pure JEPA Rollout and Replay](https://claude.ai/artifact/KQC37UA2hmxwq8GVA9ntbn) |  |
| 2026-10-22 | [Replay in the 6-Month JEPA](https://claude.ai/artifact/JvgmSSUM98LYjA952Q1iQ2) |  |
| 2026-10-22 | [Replay Buffer Figures](https://claude.ai/artifact/UL8TJ18n6chAFnziif2nmy) |  |
| 2026-10-26 | [JEPA Replay Buffer](https://claude.ai/artifact/Lf4XmrkaSbdRCG7DARBdWV) |  |
| 2026-10-26 | [PJ9R Heat Response](https://claude.ai/artifact/WFjLcNeGwwFfYptLeCjuGF) | origin of the added-heat loss used in the final JEPA |
| 2026-10-26 | [Flux-Form Ocean Heat](https://claude.ai/artifact/HVWiRr8ZWqbXSrg9ACnKwb) |  |
| 2026-10-28 | [Replay Buffer 26 Oct](https://claude.ai/artifact/6D72bX4ZyBD2ELWpdRaJam) |  |
| 2026-10-29 | [Replay Process](https://claude.ai/artifact/TrSvjZCkimqk1T3JVKiVy4) |  |
| 2026-10-29 | [Predictable Ocean Split](https://claude.ai/artifact/73YrtnVdpMsSNYC7UUHVm1) |  |
| 2026-10-29 | [FO8 and FO8R Evals](https://claude.ai/artifact/5XBeREDTsASRnvyFCe7pRN) |  |
| 2026-10-30 | [Pure JEPA at 1°](https://claude.ai/artifact/RV1kXx9Wu3WUbUySWzdRiZ) |  |
| 2026-10-30 | [Replay Buffer 26 Oct (v2)](https://claude.ai/artifact/PZFRcmSbshJHdMRtRrTNdw) |  |
| 2026-10-30 | [Replay Against Observations](https://claude.ai/artifact/UWPrwbWohF9uatsQpnwk1X) |  |
| 2026-10-30 | [Replay Buffer vs OM4](https://claude.ai/artifact/XdiRSPBLRhKitsKkNPaKVV) |  |
| 2026-10-30 | [Replay+AR4 vs v2 Spectra](https://claude.ai/artifact/MY456u3wnmYhPSUK6pahsd) |  |
| 2026-10-30 | [samudra.viz: v2 vs Replay](https://claude.ai/artifact/LuC4atZM8EZuvus2VpPLoh) |  |
| 2026-11-02 | [First-Out From Scratch](https://claude.ai/artifact/M8zv9QLoMJsBsAMeAJonBP) |  |
| 2026-11-02 | [Samudra Heat Corrector](https://claude.ai/artifact/BjziJGaeQxvSUmhus5gSEu) |  |
| 2026-11-02 | [FO8 vs Samudra v2](https://claude.ai/artifact/71R45GekCivYS4fs1dLZSU) |  |
| 2026-11-03 | [Depth-Band Map Error 1975–2022](https://claude.ai/artifact/8n3zcZCk4h5zRxLxthmFKc) |  |
| 2026-11-03 | [Replay + AR4 vs v2 Figure Sets](https://claude.ai/artifact/UWtgCtC2tbx2Bf5Ha4riyJ) |  |
| 2026-11-03 | [Samudra weight-space ocean gallery (already public)](https://claude.ai/artifact/CSnPr54xxtannh6SF6BgZi) |  |
| 2026-11-11 | [panic! at the pixel: agent plan (doc)](https://claude.ai/artifact/5QRp7KbwYJbaqTZq6buARF) | course-project plan |
| 2026-11-12 | [CM4 Century Map Error](https://claude.ai/artifact/NP4JAhpG89fQFuUE212NBG) | first century-scale tests |
| 2026-11-19 | [Increment Heads and Replay](https://claude.ai/artifact/61rZLHvxeTsqtdDJNTUFDH) |  |
| 2026-11-19 | [Replay and Increment Heads Talk (already public)](https://claude.ai/artifact/7RrWVYsii5pkr8dyiZdCVe) |  |
| 2026-11-19 | [SG + flow against Samudra](https://claude.ai/artifact/UvwmnmWqVw3pfk6Lj6dNhF) | first flow-matching sampling decoder |
| 2026-11-19 | [PJ8L against Samudra](https://claude.ai/artifact/8Z5qWWAovrr77JdUeoPCvv) |  |
| 2026-12-08 | [JEPA visual evals 2014–2022](https://claude.ai/artifact/PnjJLoC5W8ZExNcj9XuNpe) | start of the final campaign on Samudra 2's split |
| 2026-12-09 | [JEPA ocean emulators vs Samudra v2](https://claude.ai/artifact/Qf3fRncKWm3utbrkKeNcvm) |  |
| 2026-12-10 | [JEPA architecture and losses](https://claude.ai/artifact/Cw31ZwZctb1v35ECr5ZV5h) |  |
| 2026-12-10 | [Banding check and animations](https://claude.ai/artifact/CUSBz3oQZwtff5W7VRFk8b) |  |
| 2026-12-11 | [Panic! at the Pixel (course slides)](https://claude.ai/artifact/8pmdS6kwbBWnf18YqwC8jo) |  |
| 2026-12-17 | [JEPA ocean study guide](https://claude.ai/artifact/MdjvAuBocfjzEsjvHf4NFg) |  |

## Dates
The work ran from October to December 2026 in unversioned folders on the cluster. This repository was created on 2026-12-21 and committed in stages. `docs/` and `history/PROVENANCE.md` give the dated record.
