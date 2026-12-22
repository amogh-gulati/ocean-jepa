# Heat/salt ledger for the pure JEPA — design draft (2026-10-20, Claude)

## Problem

A conservative N1 changes grid thetao/so only through face fluxes plus surface fluxes, so total heat follows the
forcing exactly. A pure JEPA carries only the latent; fields are re-decoded from the latent every step, so there is no
persistent grid heat content for a budget to act on (model.py: `conservation = cfg and not pure`). Adding the heat
budget as a loss through the frozen decoder (PJ5/PJ6, weight 1.0) collapsed the latent (temporal std 0.54 -> 0.2) and
ruined the model.

## Idea

Carry a small conserved **ledger** next to the latent and make the readout agree with it. The field dynamics stay in
the latent; the ledger is low-dimensional physical bookkeeping, updated by an exact budget.

* **Boxes.** 19 levels x J soft latitude bands. Bands are a partition of unity w_j(lat) (piecewise-linear hats, nodes
  e.g. every 30 deg), so sum_j H_kj is exactly the level total and the global total is exactly conserved.
  H_kj = sum_cells w_j * vol * rho * cp * T_anom (ZJ); same for salt (psu * 1e15 m3). 2 x 19 x J numbers (J = 7: 266).
* **Update (per 5-day step).**
  `H(t+1) = H(t) + surface(t) + D(transport)` where
  - surface: hfds anomaly of the two pentads spanned + the global uptake term, into level 0, split by w_j. This is
    exactly what N1's flux_delta adds, so the total follows N1's budget by construction. Salt: learned surface flux
    with exactly zero global sum (as N1's salt_delta).
  - transport: antisymmetric fluxes between neighbouring boxes (vertical k<->k+1 within each band, meridional j<->j+1
    at each level), predicted by a small head from **detached**, band-pooled latent features plus the ledger itself.
    D() is the divergence on the box graph, so transports conserve exactly.
* **Readout projection.** After decoding (and after flow sampling, if any), shift thetao per level by
  dT_k(lat) = sum_j c_kj w_j(lat), with c_k solving the J x J system M c_k = H_k - H_k(decoded),
  M_ij = sum_cells w_i w_j vol rho cp. Smooth in latitude, no steps at band edges, exact box contents. Same for so.
  The flow's zero-mean samples are compatible (projection is applied last).
* **Training.** Transport head trained on the ledger trajectory against the true box contents over rollouts
  (loss in ledger space only, never through the decoder; latent detached so the JEPA representation is untouched).

## Ladder

1. **L0 (done 2026-10-20, eval-only, `scripts/budget_test.py`, results/budget_test.json).** Total heat only, one
   constant shift per step. Bookkeeping check: N1 stays within 0.1 ZJ of the budget over 8 yr. PJ4 / PJ3 drift up to
   33 / 40 ZJ from it. Pinning the total sets the 1990s heat trend to -1.70 (N1's value; raw PJ4 -2.89, PJ3 -5.29) but
   changes SST skill by <0.002 C (8-yr map 0.150 -> 0.150, 1-yr SST 0.331 -> 0.330): 33 ZJ is ~0.03 K over 0-650 m.
   Placement: upper-only shift 3.73 -> 3.11 (PJ4), 5.98 -> 5.47 (PJ3); all-depth shift worse (3.89 / 6.46). So the
   global drift is a bookkeeping error, not the source of the SST/climate error; the remaining heat error is
   placement (mid-depth -2.3 ZJ/yr vs truth -0.4), which only the per-box transports of L1 can address.
2. **L1 (post-hoc, hours).** Frozen PJ4 / PJ8: train only the transport head on detached latents of the model's own
   free runs (like the lead-aware flow), then score with the projection. Expected heat trend = N1's -1.71 exactly;
   placement depends on the transport head (N1NJ reached 0.71 with grid fluxes).
3. **L2 (joint).** Feed the ledger to the predictor as extra inputs so the latent knows the heat state; still no
   gradient from the ledger into the representation except through the predictor input.

## Separate issue: the -1.71 vs -1.08 trend

Every conservative model gives exactly -1.71 ZJ/yr in the 1990s because the total is set by hfds plus a 73-phase
global uptake term fit on the training years (flux_tables.py). That term cannot know the 1990s' uptake; refitting on
more years (N1X) moved it to -1.58. A ledger inherits this. Options: fit the uptake term with a slow trend, or let the
ledger learn a small global source from forcing (breaks exact conservation; keep it optional).

## Open choices for the user

* Ledger resolution (3 hard bands to match the scorecard, or 7 soft bands).
* Whether L1 is enough (post-hoc, keeps the JEPA frozen) or L2 is wanted.
* Whether the uptake term should stay the training climatology (exactly conservative) or get a trend.
