"""Per-level skill of the 2014-22 free runs: area-weighted RMSE vs OM4 averaged over the last 2 years (146 pentads),
and std of detrended anomalies over the whole run, model / OM4, for T and S at all 19 levels."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures_v2split as m
out = {}
for kind, base in (('T', m.SST), ('S', m.SSS)):
    out[kind] = {}
    for lev in range(19):
        c = base+lev; w = np.cos(np.deg2rad(m.lat))[:, None]*(m.mask[c] > 0)
        t = m.chan('OM4', c, nan=False); st = np.sqrt((m.detrend(t)**2).mean(0))
        row = {}
        for k in m.MODELS[1:]:
            x = m.chan(k, c, nan=False)
            rm = np.sqrt((((x[-146:]-t[-146:])**2)*w).sum((1, 2))/w.sum()).mean()
            sx = np.sqrt((m.detrend(x)**2).mean(0))
            row[k] = dict(rmse=round(float(rm), 4), std_ratio=round(float((sx*w).sum()/(st*w).sum()), 3))
        out[kind][lev] = row; print(kind, lev, {k: v['rmse'] for k, v in row.items()}, flush=True)
    m.STORES.clear()
p = m.C/'results/visual_v2split/depth_band_variance/depth_profile.json'; p.write_text(json.dumps(out, indent=1)); print(p)
