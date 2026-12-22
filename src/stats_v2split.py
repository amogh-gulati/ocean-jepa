"""Statistical-fidelity diagnostics (plan section 6) of 2014-10-20 .. 2022-12-24 free runs (598 pentads), CPU only.

Every run's saved anchors are mapped to physical fields with ITS OWN cache (climatology + std). They are then expressed
as anomalies from ONE common reference, this campaign's 1975-2013 training climatology, so v2, the old-split JEPAs and
the new runs are compared on equal terms. Truth = OM4 from this campaign's cache. Surface fields only (uo_0, vo_0,
thetao_0, zos). At 1 degree these are resolved-scale variability statistics, not mesoscale eddies.

Metrics (model / truth ratios unless noted; anomalies linearly detrended per cell, as in jepa_visual_evals make_figures.var):
  var_ratio_{sst,zos,eke}     area-weighted mean std (SST, zos) or EKE = 0.5(u'^2+v'^2), model / OM4
  eke_ratio_<region>          regional mean EKE, model / OM4
  eke_map_corr                pattern correlation of log10 EKE maps with OM4 (ocean cells, 60S-60N)
  ke_pow_lt5deg_<box>         surface-KE zonal-wavenumber power at wavelengths < 5 deg, model / OM4 (make_figures.spectra)
  ke_pow_5to20deg_<box>       same for wavelengths of 5-20 deg
  stripe_{sst,zos,u,v}        zonally coherent row-to-row variance of the (not detrended) anomalies, model / OM4, last 73
                              pentads (stripe_score.py); >>1 = stripes
  acf{1,6}_vel                lag-1 (5 d) and lag-6 (30 d) autocorrelation of surface-velocity anomalies, area mean 60S-60N
                              (absolute value; OM4 listed as its own row)
  eke_ts_corr_<region>        correlation of the 30-day-smoothed regional EKE time series with OM4's (absolute)
usage: stats_v2split.py [NAME=ANCHORS.npy@CACHE_DIR ...]   (default: everything found, see RUNS below)
out:   ../results/stats_v2split.json, ../results/stats_v2split.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import detrend as sp_detrend

C = Path(__file__).resolve().parents[1]
N1 = Path('/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18')
VIS = Path('/scratch/ag11542/ocean/jepa/campaigns/jepa_visual_evals_2026-12-08')
NT = 598
U, V, SST, ZOS = 0, 19, 38, 76


def load_cache(d):
    d = Path(d); meta = json.loads((d/'prepared.json').read_text()); geo = np.load(d/'geometry.npz')
    std = np.array([meta['stats'][n]['std'] for n in meta['variables']], dtype='f4')
    t0 = meta['times'].index('2014-10-20'); assert meta['times'][t0+NT-1] == '2022-12-24'
    return dict(meta=meta, geo=geo, std=std, clim=np.load(d/'climatology.npy', mmap_mode='r'), t0=t0, phase=geo['phase'][t0:t0+NT])


REF = load_cache(C/'cache')
geo = REF['geo']; mask = geo['mask']; lat, lon = geo['lat'], geo['lon']; PH = REF['phase']
OLD = None


def runs_default():
    out = {'OM4': ('truth', REF)}
    global OLD
    OLD = load_cache(N1/'cache')
    assert (OLD['phase'] == PH).all() and (OLD['geo']['mask'] == mask).all()
    out['v2'] = (VIS/'data/v2_anchors.npy', OLD)                                     # prep_v2.py: relative to the old cache
    for d in sorted((C/'results/eval_v2split_oldsplit_models').glob('*/anchors.npy')):
        out[f'{d.parent.name} (old split)'] = (d, OLD)
    for d in sorted((C/'results/eval_v2split').glob('*/anchors.npy')):
        out[d.parent.name] = (d, REF)
    for d in sorted((C/'results/samudra_controls').glob('*/anchors.npy')):   # 2026-12-09: Samudra replay controls (prep_samudra_controls.py)
        out[f'Samudra {d.parent.name}'] = (d, OLD)
    q = C/'results/samudra_controls_paper/v2paper/anchors.npy'             # 2026-12-16: the Samudra 2 authors' own 1-deg paper rollout (EMA weights)
    if q.exists():
        out['v2paper'] = (q, REF)
    return out


def field(src, cache, c):
    """(598, 180, 360) float32 anomaly of channel c from the REF climatology, land = 0."""
    if isinstance(src, str) and src == 'truth':
        a = np.load(C/'cache/anchors.npy', mmap_mode='r')[REF['t0']:REF['t0']+NT, c]
        return np.asarray(a, dtype=np.float32)*REF['std'][c]*mask[c]
    a = np.asarray(np.load(src, mmap_mode='r')[:, c], dtype=np.float32)
    phys = np.asarray(cache['clim'][c], dtype=np.float32)[PH]+a*cache['std'][c]
    return (phys-np.asarray(REF['clim'][c], dtype=np.float32)[PH])*mask[c]


def detrend(x):
    t = np.arange(len(x), dtype=np.float32); t -= t.mean()
    m = x.mean(0); s = np.tensordot(t, x-m, axes=(0, 0))/(t*t).sum()
    return x-m-t[:, None, None]*s


def wbox(c, box=None, band60=False):
    w = np.cos(np.deg2rad(lat))[:, None]*mask[c]
    if box is not None:
        lo0, lo1, la0, la1 = box
        lo = lon % 360
        inlon = ((lo >= lo0) & (lo <= lo1)) if lo0 <= lo1 else ((lo >= lo0) | (lo <= lo1))
        w = w*((lat[:, None] >= la0) & (lat[:, None] <= la1) & inlon[None])
    if band60: w = w*(np.abs(lat) <= 60)[:, None]
    return w


REGIONS = {'gulf_stream': (280, 320, 30, 45), 'kuroshio': (140, 180, 28, 42), 'southern_ocean': (0, 360, -60, -45),
           'agulhas': (15, 45, -45, -35), 'eq_pacific': (190, 260, -5, 5)}
BOXES = {'north_pacific': (160, 220, 25, 45), 'southern_ocean': (180, 260, -60, -45), 'eq_pacific': (190, 260, -5, 5)}


def zonal_spectrum(x, c, box):
    lo0, lo1, la0, la1 = box
    jj = np.flatnonzero((lat >= la0) & (lat <= la1)); ii = np.flatnonzero(((lon % 360) >= lo0) & ((lon % 360) <= lo1))
    jj = np.array([j for j in jj if mask[c][j, ii].all()]); assert len(jj) >= 3, (box, len(jj))
    y = sp_detrend(x[:, jj][:, :, ii].astype(np.float64), axis=-1)*np.hanning(len(ii))
    p = (np.abs(np.fft.rfft(y, axis=-1))**2).mean((0, 1))
    return np.fft.rfftfreq(len(ii), 1.0)[1:], p[1:]/len(ii)


def stripe(x, ok):
    dy = (x[:, 2:]-2*x[:, 1:-1]+x[:, :-2])*ok
    seg = dy.reshape(dy.shape[0], dy.shape[1], 12, 30).sum(-1); cnt = ok.reshape(ok.shape[0], 12, 30).sum(-1); m = cnt >= 20
    return float(((seg[:, m]/cnt[m])**2).mean())


def acf(x, lag, w):
    a, b = x[:-lag], x[lag:]
    num = (a*b).mean(0); den = np.sqrt((a*a).mean(0)*(b*b).mean(0))+1e-20
    return float(((num/den)*w).sum()/w.sum())


def smooth(ts, k=6):
    return np.convolve(ts, np.ones(k)/k, mode='valid')


def stats(src, cache):
    raw = {k: field(src, cache, c) for k, c in (('u', U), ('v', V), ('sst', SST), ('zos', ZOS))}
    sel = slice(NT-73, NT)
    out = {'_stripe': {k: x[sel].copy() for k, x in raw.items()}}    # stripes on raw anomalies, as stripe_score.py
    u, v, s, z = (detrend(raw.pop(k)) for k in ('u', 'v', 'sst', 'zos'))
    e_t = 0.5*(u*u+v*v)                                       # (598, H, W) instantaneous EKE
    e = e_t.mean(0)
    out['_maps'] = dict(sst=np.sqrt((s*s).mean(0)), zos=np.sqrt((z*z).mean(0)), eke=e)
    out['_eke_ts'] = {r: (e_t*wbox(U, b)).sum((1, 2))/wbox(U, b).sum() for r, b in REGIONS.items()}
    out['_spec'] = {k: zonal_spectrum(u, U, b)[1]*.5+zonal_spectrum(v, V, b)[1]*.5 for k, b in BOXES.items()}
    out['_freq'] = {k: zonal_spectrum(u, U, b)[0] for k, b in BOXES.items()}
    w60 = wbox(U, band60=True)
    out['acf1_vel'] = 0.5*(acf(u, 1, w60)+acf(v, 1, w60)); out['acf6_vel'] = 0.5*(acf(u, 6, w60)+acf(v, 6, w60))
    return out


def main():
    runs = runs_default()
    if len(sys.argv) > 1:
        keep = {'OM4': runs['OM4'], 'v2': runs['v2']}
        for a in sys.argv[1:]:
            n, rest = a.split('=', 1); p, cd = rest.split('@', 1); keep[n] = (Path(p), load_cache(cd))
        runs = keep
    T = stats(*runs['OM4'])
    ocean_ok = (np.abs(T['_stripe']['sst']).sum(0) > 0)
    okrow = (ocean_ok[2:] & ocean_ok[1:-1] & ocean_ok[:-2])
    tref = {k: stripe(x, okrow) for k, x in T['_stripe'].items()}
    res = {}
    for name, (src, cache) in runs.items():
        print('run', name, flush=True)
        S = T if name == 'OM4' else stats(src, cache)
        r = {}
        for key, c in (('sst', SST), ('zos', ZOS), ('eke', U)):
            w = wbox(c); r[f'var_ratio_{key}'] = float((S['_maps'][key]*w).sum()/(T['_maps'][key]*w).sum())
        for reg, b in REGIONS.items():
            w = wbox(U, b); r[f'eke_ratio_{reg}'] = float((S['_maps']['eke']*w).sum()/(T['_maps']['eke']*w).sum())
            r[f'eke_ts_corr_{reg}'] = float(np.corrcoef(smooth(S['_eke_ts'][reg]), smooth(T['_eke_ts'][reg]))[0, 1])
        m = (wbox(U, band60=True) > 0) & (T['_maps']['eke'] > 0) & (S['_maps']['eke'] > 0)
        r['eke_map_corr'] = float(np.corrcoef(np.log10(S['_maps']['eke'][m]), np.log10(T['_maps']['eke'][m]))[0, 1])
        for k in BOXES:
            f = T['_freq'][k]
            r[f'ke_pow_lt5deg_{k}'] = float(S['_spec'][k][f > 0.2].sum()/T['_spec'][k][f > 0.2].sum())
            b = (f > 0.05) & (f <= 0.2); r[f'ke_pow_5to20deg_{k}'] = float(S['_spec'][k][b].sum()/T['_spec'][k][b].sum())
        for k, x in S['_stripe'].items(): r[f'stripe_{k}'] = stripe(x, okrow)/tref[k]
        r['acf1_vel'], r['acf6_vel'] = S['acf1_vel'], S['acf6_vel']
        res[name] = r
        print(name, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
    (C/'results/stats_v2split.json').write_text(json.dumps(res, indent=1))
    cols = ['var_ratio_sst', 'var_ratio_zos', 'var_ratio_eke', 'eke_ratio_gulf_stream', 'eke_ratio_kuroshio', 'eke_ratio_southern_ocean',
            'eke_map_corr', 'ke_pow_lt5deg_north_pacific', 'ke_pow_5to20deg_north_pacific', 'stripe_sst', 'stripe_zos', 'acf6_vel', 'eke_ts_corr_eq_pacific']
    md = ['| run | '+' | '.join(c.replace('_', ' ') for c in cols)+' |', '|---'*(len(cols)+1)+'|']
    md += ['| '+n+' | '+' | '.join(f'{r[c]:.2f}' for c in cols)+' |' for n, r in res.items()]
    (C/'results/stats_v2split.md').write_text('\n'.join(md)+'\n'); print('\n'.join(md))


if __name__ == '__main__':
    main()
