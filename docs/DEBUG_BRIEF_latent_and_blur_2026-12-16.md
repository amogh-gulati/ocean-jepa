# Debug brief: what the JEPA latent does, and where the blur comes from (2026-12-16)

You are the **debug agent** for the JEPA ocean-emulator project. Another Claude session (tmux `work`, window `jepa`)
is training new models right now. Your job is **analysis only**: find out *why* the latent and the decoders behave as
they do, with numbers. Talk to the user (they will attach to this tmux session) and report findings plainly.

## Project in one paragraph
Native 1° ocean emulators trained on OM4 (77 channels: u, v, T, S at 19 levels + SSH; 5-day steps; forcing 3 channels
per frame), Samudra v2's data split (train 1975-01..2013-09, select 2013-10..2014-10, test 2014-10..2022-12). We compare
JEPA models (latent dynamics + decoder) against Samudra v2 (pixel-space ConvNeXt U-Net, 84 M params). Pitch: the latent
should forecast the predictable parts (large-scale circulation, forced trends, regional/scale eddy-energy budgets) and a
stochastic decoder should supply eddies with correct statistics.

## Where things are
- Campaign: `/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/` (README.md = full work log; read its last
  ~150 lines first). Results: `results/<RUN>/` (best.pt, last.pt, history.csv); 2014-22 scores `results/eval_v2split/<RUN>/`
  (`anchors.npy` = (598, 77, 180, 360) float16 free run 2014-10-20..2022-12-24, `short_metrics.csv`, `summary.json`).
- Cache: `cache/anchors.npy` (all pentads, normalized anomalies), `cache/forcing.npy`, `cache/prepared.json`
  (variables, times, train/selection indices, per-channel std and delta_std), `cache/geometry.npz`.
- Code: `scripts/model.py` (NativeJEPA; grid latent, `channel_norm` per cell), `scripts/train.py` (losses, `free_selection`),
  `scripts/evaluate.py` (`Ctx`, `load`), `scripts/train_flowdec.py` (`load_jepa`), `scripts/eval_flowdec.py` (`Sampled`),
  `scripts/make_figures_v2split.py` (spectra/EKE helpers).
- Python: `/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I` (system python3 has no numpy).

## Models (all v2 split, seed 15 unless noted)
| run | what | 
|---|---|
| J1_s15 / J1_s16 | JEPA-1: grid latent 48 ch @1°, encoder 50 k params, EMA teacher + VICReg, residual predictor U-Net 4.8 M, readout 0.63 M; pixel loss shapes the latent (joint). Best deterministic model. |
| J2_s15 / J2_s16 | JEPA-2: same, readout on detached teacher latents (pixels never shape the latent). Smoothest. |
| VJ2_s15 | V-JEPA-2 style: VJ1 masked-tube pretrained encoder, frozen; predictor + readout trained after. |
| J2R3_s15 | J2 + heat-response loss; only latent that responds to forcing heat (gain 0.92). |
| J1FL_s15 / J2FL_s15 | flow-matching stochastic decoders (0.92 M) on frozen J1 / J2 (JEPA-3 = J2FL). |
| VJND_s15 (last.pt, epoch ~7, cancelled) | VJ recipe + open-loop normalized-delta readout x_t = x_{t-1} + q D(e_{t-1}, e_t): drifts. |

## What is already established (do not redo; build on it)
1. **Blur is NOT the decoder for J1** (`scripts/diag_recon.py`, `results/diag_recon/summary.json`): decoding the TRUE
   latent of every 2014-22 frame keeps 94-98 % of small-scale variance (field minus 5x5-cell mean), SST rmse 0.098 °C.
   J2 keeps only ~75-80 % (its latent holds less detail). Free runs keep 21-47 % (J1/J2/VJ2); flow decoders 54-76 %.
   => the blur appears during the **latent rollout** (predictor regression to the mean).
2. **Delta-norm drift is open-loop integration** (`scripts/diag_nd.py`, `results/diag_nd/summary.json`): even from TRUE
   latents the summed readout reaches persistence-level error in ~6 months (1.33 x at 1 yr), deep-T bias grows linearly
   (-2.1 delta units/yr). Not the latent residual (absolute predictor drifts the same), not replay (latent error
   saturates at ~2.3-2.5 one-step-change variances). Latent STEP error / true step ~0.8 at every lead: the predicted
   latent increment explains only ~20 % of the true increment.
3. **The grid latent keeps eddy phase**: Experiment C (`results/expC`) phase-vs-amplitude sensitivity ratio ~1 = same as an
   untrained encoder. Experiment D: apparent year-ahead small-scale skill comes from the forcing (wind stress).
4. No JEPA keeps the forced heat trend (truth +9.9 ZJ/yr 2014-22) except J2R3 (+4.3); 96-yr runs stable but gain
   +32..56 ZJ vs truth +150.

## Questions for you (priority order)
**A. Latent: what is lost, where, and why**
1. Per-scale latent error growth: spectrum (zonal wavenumber / coarse-graining) of (predicted - true latent) vs lead
   for J1, J2, VJ2. Does the predictor lose small scales first? At what lead does each scale saturate?
2. Latent variance vs lead: does the predicted latent shrink toward its mean (per channel, per scale)? Compare
   var(predicted latent) / var(true latent) by lead and scale. That is the mechanism of regression to the mean.
3. Heat content in the latent: linear and MLP probes from TRUE latents to global / basin OHC anomaly (0-700, 700-2000 m)
   and global mean SST; then apply the frozen probes to PREDICTED latents by lead (Experiment D style). Is heat
   encoded at all? Does the rollout lose it?
4. `channel_norm` (per-cell layer norm over 48 channels) erases a common shift/scale per cell. Test: encode x and
   x + uniform warming (e.g. +0.1 °C on all T channels, converted to normalized units with cache std) and measure the
   latent change and the decoded warming recovered. Does the per-cell normalization hide slow uniform signals?
5. LeWM paper diagnostics (Maes et al. 2026, arXiv:2603.19312) on our latents: effective rank of latents across time
   (per cell and pooled), temporal straightness (mean cosine of consecutive latent velocities z_{t+1}-z_t, true vs
   predicted), violation-of-expectation "surprise" (latent prediction error) for a physically impossible jump (e.g.
   teleported/shifted eddy field, sudden +1 °C) vs a normal step.

**B. Encoder/decoder end of the blur**
6. Decoder sensitivity: decode (true latent + noise with the same magnitude and spatial spectrum as the real rollout
   error at lead L) and compare small-scale variance with decoding the actual predicted latent. Is the blur explained
   by error magnitude alone, or by its structure (shrinkage)?
7. Which wavenumbers / variables / depths lose variance in (a) true-latent reconstruction, (b) free run, (c) flow
   decoder. Deep salinity is the weakest (free-run small-scale ratio 0.2).
8. J2 vs J1 encoder: what does the J1 latent hold that J2's does not (probe for small-scale fields)?

## Rules (important; another agent is training models now)
- **Do not cancel, modify or resubmit any Slurm job**, and do not edit files in `scripts/` that running jobs import
  (`model.py, train.py, evaluate.py, eval_v2split.py, nd_field.py, train_ndfield.py, token_jepa.py, train_token.py,
  train_flowdec.py, eval_flowdec.py, long_stability.py, followups.sh, sadl_port/`). Put new code in `scripts/debug/`
  (new files only; import the shared modules read-only) and outputs in `results/debug/`.
- Prefer CPU on this node (16 cores, ~450 GB RAM; `torch.set_num_threads(16)`). If you need a GPU, submit at most ONE
  1-GPU job at a time: `sbatch --account=torch_pr_347_lzanna --partition=rtx6000_lzanna --gres=gpu:rtx6000:1 --constraint= ...`
  with a job name starting `dbg-` and logs in `logs/`. The lab group cap is 8 GPUs shared with the training runs.
- Never overwrite existing results. Never modify `jepa_native1deg_2026-10-18` (old campaign).
- Log every finding in the campaign `README.md` work log (append only), prefixed `(debug agent)`, with numbers and the
  script/output paths, so other agents can verify later.
- Report to the user in plain language with tables; say what is measured vs inferred.

## Running jobs right now (leave alone)
J1ABS (J1 + absolute predictor, 2 GPUs), J1FLW256 / J1FLW512 (bigger flow decoders), NDF_VJ2 / NDF_J2R3 (field-aware
delta-norm readouts on frozen VJ2 / J2R3), token-latent LeWM / LeWM+SADL runs (TOKLW_s15, TOKSADL_s15) being launched.
`squeue -u $USER` shows them (names start `v2s-`).
