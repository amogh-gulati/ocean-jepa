"""Training-only tables for the native 1-degree flux-form heat and salt updates (model.NativeJEPA).

Same definitions as the 4-deg SG (jepa_middle_holdout_2026-10-15/scripts/flux_tables.py with flux_anomaly_limits,
no limiter, no diffusion) on 1-deg cells instead of 4x4 sums. The global seasonal residual (heat change not carried
by HFDS, 73 phases) is refit here on THIS split's training pairs only; the 4-deg tables' residual was fit on
1975-2013 including the 2000-2010 holdout.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RHO, CP = 1025., 3850.
ROOT = Path('/scratch/ag11542/ocean/replay_buffer')
GEOMETRY = ROOT/'om4_heat_flux_next_step_2026-10-12/tables/geometry.npz'
BUDGET_TABLE = ROOT/'replay_ar4_heat_distribution_2026-10-13/heat_memory/budget/truth_heat_budget_dense.csv'


def faces(cd):
    """Anomaly limits: each face's scale is the typical one-step anomaly change of the SMALLER adjacent cell."""
    sx = np.minimum(cd, np.roll(cd, -1, -1))
    sy = np.zeros_like(cd); sy[:, :-1] = np.minimum(cd[:, :-1], cd[:, 1:])
    sz = np.zeros_like(cd); sz[:-1] = np.minimum(cd[:-1], cd[1:])
    return np.stack((sx, sy, sz))


def openings(wet):
    ox = wet & np.roll(wet, -1, -1)
    oy = np.zeros_like(wet); oy[:, :-1] = wet[:, :-1] & wet[:, 1:]
    oz = np.zeros_like(wet); oz[:-1] = wet[:-1] & wet[1:]
    return np.stack((ox, oy, oz)).astype(np.float64)


def seasonal_residual(meta, geo):
    train = set(meta['train_indices'])
    lookup = {t: i for i, t in enumerate(meta['times'])}
    table = pd.read_csv(BUDGET_TABLE)
    i = table.time.str[:10].map(lookup); j = table.previous_time.str[:10].map(lookup)
    fit = table[i.isin(train) & j.isin(train) & (i == j+1)].copy()
    pairs = sum(1 for t in train if t-1 in train)
    assert len(fit) == pairs, (len(fit), pairs)
    fit['phase'] = [int(geo['phase'][lookup[d]]) for d in fit.time.str[:10]]
    residual = fit.groupby('phase').residual_left_W_m2.mean().reindex(range(73)).to_numpy()
    assert np.isfinite(residual).all()
    return residual, len(fit)


def build_tables(meta, cache):
    names, geo, canon = meta['variables'], np.load(Path(cache)/'geometry.npz'), np.load(GEOMETRY)
    area, masks, dz = canon['area'].astype(np.float64), canon['masks'].astype(np.float64), canon['thickness'].astype(np.float64)
    assert np.array_equal(canon['masks'].astype(np.float32), geo['mask'][38:57])
    vol = area[None]*masks*dz[:, None, None]                                     # (19,180,360) m3
    wet = vol > 0
    clim = np.load(Path(cache)/'climatology.npy', mmap_mode='r')
    stat = lambda v, key: np.array([meta['stats'][f'{v}_{k}'][key] for k in range(19)])
    # heat (ZJ)
    std, dstd = stat('thetao', 'std'), stat('thetao', 'delta_std')
    cap = RHO*CP*vol*std[:, None, None]*1e-21
    warea = area*masks[0]
    hc = np.load(Path(cache)/'hfds_climatology.npy', mmap_mode='r')
    hclim = np.nan_to_num(np.asarray(hc, dtype=np.float64))*(warea > 0)
    ch = np.stack([np.nan_to_num(np.asarray(clim[38+k], dtype=np.float64))*vol[k][None]*RHO*CP*1e-21 for k in range(19)], 1)
    residual, rows = seasonal_residual(meta, geo)
    # salt (psu m3 1e-12)
    sstd, sdstd = stat('so', 'std'), stat('so', 'delta_std')
    scap = vol*sstd[:, None, None]*1e-12
    scd = scap*sdstd[:, None, None]
    return dict(flux_capacity=cap, flux_scale=faces(cap*dstd[:, None, None]), flux_open=openings(wet), flux_area=warea,
                flux_hfds_clim=hclim, flux_residual=residual, flux_clim_heat=ch, flux_hfds_std=np.array(meta['stats']['hfds']['std']),
                flux_std=std, salt_capacity=scap, salt_scale=faces(scd), salt_surface_scale=scd[0]*wet[0], salt_std=sstd), rows
