"""Stripe score (zonally coherent row-to-row structure over 30-degree segments, model / OM4) by depth:
(a) on the log10 band-variance maps of make_depth_band_variance.py, (b) on the instantaneous T and S fields of every
level over the last 73 pentads (2021-10 to 2022-12). ~1 = OM4-like; >1.5 = banding visible by eye."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures_v2split as m
TAB = m.C/'results/visual_v2split/depth_band_variance'
out = {'band_maps': {}, 'levels': {}}
for kind in ('salinity', 'temperature'):
    z = np.load(TAB/f'{kind}_depth_maps.npz'); ref = np.log10(z['source_0'])
    out['band_maps'][kind] = {k: [round(m.stripe_ratio(np.log10(z[f'source_{i}'][b])[None], ref[b][None]), 2) for b in range(3)]
                              for i, k in enumerate(m.MODELS)}
for kind, first in (('salinity', m.SSS), ('temperature', m.SST)):
    out['levels'][kind] = {}
    for lev in range(19):
        c = first+lev; ref = m.chan('OM4', c)[-73:]
        out['levels'][kind][lev] = {k: round(m.stripe_ratio(m.chan(k, c)[-73:], ref), 2) for k in m.MODELS[1:]}
        print(kind, lev, out['levels'][kind][lev], flush=True)
    m.STORES.clear()
(TAB/'stripe_by_depth.json').write_text(json.dumps(out, indent=1))
