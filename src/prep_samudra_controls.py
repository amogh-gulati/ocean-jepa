"""Samudra replay controls (2026-12-09, Claude): 2014-10-20 .. 2022-12-24 free runs -> the JEPA anchor layout,
exactly as jepa_visual_evals_2026-12-08/scripts/prep_v2.py does for v2 (relative to the OLD native cache, which
stats_v2split.py maps back to physical units before re-expressing on this campaign's climatology).

Sources (all trained on the v2 split, train 1975-01..2013-09; see replay_normdelta_2026-11-11/README.md):
  replay+AR4    refs_regen/outputs_cuda/eval2014/ar4                (published replay recipe, raw e70 weights)
  NDR70 / NDR1Y round26 figure_data/<m>_bnrecal_ema_standard/outputs_cuda/eval2014/candidate
                (normalized-delta heads + replay, lead cap 70 d / 1 yr; EMA, BN-recalibrated)
  NDNR          same, normalized-delta, NO replay (our effort)        -> isolates the replay effect
writes ../results/samudra_controls/<name>/anchors.npy (598, 77, 180, 360) float16.
usage: prep_samudra_controls.py [name ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

N1 = Path('/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18')
OUT = Path(__file__).resolve().parents[1]/'results/samudra_controls'
RB = Path('/scratch/ag11542/ocean/replay_buffer')
FD = RB/'round26_mixed_advance_2026-10-16/figure_data'
SRC = {'replay+AR4': RB/'replay_normdelta_2026-11-11/refs_regen/outputs_cuda/eval2014/ar4/predictions.zarr',
       'NDR70': FD/'NDR70_bnrecal_ema_standard/outputs_cuda/eval2014/candidate/predictions.zarr',
       'NDR1Y': FD/'NDR1Y_bnrecal_ema_standard/outputs_cuda/eval2014/candidate/predictions.zarr',
       'NDNR': FD/'NDNR_bnrecal_ema_standard/outputs_cuda/eval2014/candidate/predictions.zarr'}

meta = json.loads((N1/'cache/prepared.json').read_text()); geo = np.load(N1/'cache/geometry.npz')
names = meta['variables']; times = meta['times']; t0 = times.index('2014-10-20'); ids = np.arange(t0, t0+598)
clim = np.load(N1/'cache/climatology.npy', mmap_mode='r'); phase = geo['phase'][ids]

for name in (sys.argv[1:] or list(SRC)):
    src = SRC[name]; out_dir = OUT/name; out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir/'anchors.npy').exists(): print(name, 'exists; skip'); continue
    ds = xr.open_zarr(src, chunks=None)
    assert [str(t)[:10] for t in ds.time.values] == times[t0:t0+598], name
    assert np.allclose(ds.lat.values, geo['lat'], atol=1e-3) and np.allclose(ds.lon.values, geo['lon'], atol=1e-3)
    out = np.lib.format.open_memmap(out_dir/'anchors.tmp.npy', mode='w+', dtype=np.float16, shape=(598, 77, 180, 360))
    for c, n in enumerate(names):
        x = ds[n].values.astype(np.float32)
        a = (x - np.asarray(clim[c], dtype=np.float32)[phase]) / meta['stats'][n]['std']
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) * geo['mask'][c]
        out[:, c] = np.clip(a, -6e4, 6e4).astype(np.float16)
    out.flush(); del out
    (out_dir/'anchors.tmp.npy').rename(out_dir/'anchors.npy')
    (out_dir/'source.json').write_text(json.dumps({'predictions': str(src)}, indent=1))
    print(name, 'DONE', flush=True)
