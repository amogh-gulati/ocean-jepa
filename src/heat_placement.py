"""2026-12-19 (Claude): where does each model put its 2014-22 upper-ocean (0-700 m) heat gain? From figures_authors_r2/cache/gif_NAME.npz
trend_0-700 (W/m2 per cell). Area-weighted: global mean, pattern corr with OM4, rms error vs OM4, and the error of the 'spread evenly'
baselines (OM4's total spread evenly; the model's own total spread evenly). Latitude bands S of 35S / 35S-35N / N of 35N, as ZJ/yr.
out: results/heat_placement.json"""
import json, numpy as np
from pathlib import Path
C = Path(__file__).resolve().parents[1]; D = C/'figures_authors_r2/cache'
names = ['OM4', 'v2paper', 'J2R3FLW512_s15', 'VJ2FLW512D_s15', 'HEAT2FLW512_VJ2_s15', 'NDFF_J2R3_s15', 'NDF_VJ2_s15', 'J2R3IH_s15', 'J2R3RESIH_s15', 'J2R3IHD_s15', 'J2R3IHW_s15']
lat = np.arange(-89.5, 90, 1.); area = np.cos(np.deg2rad(lat))[:, None]*np.ones((1, 360))
t = np.load(D/'gif_OM4.npz')['trend_0-700'].astype('f8'); w = area*np.isfinite(t)*(t != 0); t = np.nan_to_num(t)
A = (np.pi/180*6.371e6)**2; S = 365.25*86400/1e21          # W/m2 * cos-lat cells -> ZJ/yr
mean = lambda z: (z*w).sum()/w.sum(); rms = lambda z: np.sqrt((z**2*w).sum()/w.sum())
corr = lambda z: ((z-mean(z))*(t-mean(t))*w).sum()/np.sqrt(((z-mean(z))**2*w).sum()*((t-mean(t))**2*w).sum())
bands = {'S of 35S': lat < -35, '35S-35N': abs(lat) <= 35, 'N of 35N': lat > 35}
res = {}
for n in names:
    p = D/f'gif_{n}.npz'
    if not p.exists(): continue
    z = np.nan_to_num(np.load(p)['trend_0-700'].astype('f8'))
    r = dict(total_ZJyr=float((z*w).sum()*A*S), corr=float(corr(z)), rms_err=float(rms(z-t)), err_om4_total_even=float(rms(mean(t)-t)), err_own_total_even=float(rms(mean(z)-t)),
             bands_ZJyr={k: float((z*w)[b].sum()*A*S) for k, b in bands.items()})
    res[n] = r
    print(f"{n:22s} total {r['total_ZJyr']:6.2f}  corr {r['corr']:.2f}  err {r['rms_err']:.2f}  even(OM4 total) {r['err_om4_total_even']:.2f}  even(own total) {r['err_own_total_even']:.2f}  bands", {k: round(v, 2) for k, v in r['bands_ZJyr'].items()})
(C/'results/heat_placement.json').write_text(json.dumps(res, indent=1))
