"""v2-split copy (2026-12-09, Claude) of jepa_visual_evals_2026-12-08/scripts/make_figures.py: same figures and code, models
OM4, Samudra v2, Samudra normalized-delta + replay 70 d (NDR70), JEPA-1 (J1), JEPA-1 + flow decoder (J1FL), JEPA-2 (J2), JEPA-3 (J2FL).
New-split anchors are re-expressed as anomalies of the OLD native cache climatology (the reference the original page uses),
via physical units: (clim_new[phase] + a*std_new - clim_old[phase]) / std_old. Flow-decoder runs are ONE sampled member (seed 0).
Outputs: ../results/visual_v2split/{figures,data}. No tier2 step (recorded results exist only for the old-split models).

Original docstring: Visual evals, 2014-10-20 .. 2022-12-24 free runs (598 pentads): OM4 truth, Samudra v2, and the pure JEPAs PJ8L / VJ2 / HJ1.

Inputs: ../data/{PJ8L,VJ2,HJ1}_anchors.npy (dump_jepa.py), ../data/v2_anchors.npy (prep_v2.py), truth from the
native-1deg cache. All fields are anomalies from the 1975-2013 training climatology (anchor * std), on the 1-degree grid.
Outputs: ../figures/*.webp and ../figures/metrics.json. Second-tier figures read recorded results only
(heat_response_2026-10-20/results/*.csv, jepa_native1deg_2026-10-18/results/long_stability.json).

usage: make_figures.py [step ...]   steps: snap var spectra bias heat enso tier2  (default: all)
"""
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from PIL import Image
from scipy.signal import detrend as sp_detrend

N1 = Path('/scratch/ag11542/ocean/jepa/campaigns/jepa_native1deg_2026-10-18')
C = Path(__file__).resolve().parents[1]
DATA, FIG = C/'results/visual_v2split/data', C/'results/visual_v2split/figures'
HR = Path('/scratch/ag11542/ocean/replay_buffer/heat_response_2026-10-20/results')

meta = json.loads((N1/'cache/prepared.json').read_text()); geo = np.load(N1/'cache/geometry.npz')
names = meta['variables']; std = np.array([meta['stats'][n]['std'] for n in names], dtype='f4')
mask = geo['mask']; lat, lon = geo['lat'], geo['lon']; dz = geo['dz'].astype('f8')
times = meta['times']; T0 = times.index('2014-10-20'); NT = 598
dates = pd.to_datetime(times[T0:T0+NT]); years = 2014 + (dates.dayofyear.values-1)/365.25 + (dates.year.values-2014)
phase = geo['phase'][T0:T0+NT]
U, V, SST, SSS, ZOS = 0, 19, 38, 57, 76
RHO, CP, RE = 1025.0, 3850.0, 6.371e6
dlat = np.gradient(np.deg2rad(lat)); area = (RE**2*np.cos(np.deg2rad(lat))*dlat)[:, None]*np.deg2rad(1.0)*np.ones((1, 360))   # m2

MODELS = ['OM4', 'v2', 'NDR70', 'J1', 'J1FL', 'J2', 'J2FL']
LABEL = {'OM4': 'OM4 (truth)', 'v2': 'Samudra v2', 'NDR70': 'Samudra + replay (ND-R70)', 'J1': 'JEPA-1 (joint)', 'J1FL': 'JEPA-1 + flow decoder',
         'J2': 'JEPA-2', 'J2FL': 'JEPA-3 (JEPA-2 + flow decoder)'}
COL = {'OM4': '#191919', 'v2': '#257de0', 'NDR70': '#7c5cd6', 'J1': '#f47230', 'J1FL': '#f47230', 'J2': '#00a383', 'J2FL': '#00a383'}
LS = {'OM4': '-', 'v2': '-', 'NDR70': '-', 'J1': '-', 'J1FL': '--', 'J2': '-', 'J2FL': '--'}
SRC = {'v2': (DATA/'v2_anchors.npy', 'old'), 'NDR70': (C/'results/samudra_controls/NDR70/anchors.npy', 'old'),
       **{k: (C/f'results/eval_v2split/{k}_s15/anchors.npy', 'new') for k in ('J1', 'J1FL', 'J2', 'J2FL')}}
LW = {'OM4': 2.2}
INK, INK2, GRID, LAND = '#191919', '#666666', '#e4e4e4', '#cfcfcf'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                     'legend.frameon': False})
METRICS = {}


CLIM_OLD = np.load(N1/'cache/climatology.npy', mmap_mode='r')
_mn = json.loads((C/'cache/prepared.json').read_text()); _gn = np.load(C/'cache/geometry.npz')
assert (_gn['mask'] == mask).all() and (_gn['phase'][_mn['times'].index('2014-10-20'):][:NT] == phase).all()
STD_NEW = np.array([_mn['stats'][n]['std'] for n in names], dtype='f4'); CLIM_NEW = np.load(C/'cache/climatology.npy', mmap_mode='r')


class NewSplit:
    """anchors of this campaign's cache, served as anomalies of the old cache (normalised by the old std)."""
    def __init__(self, path):
        self.a = np.load(path, mmap_mode='r'); assert self.a.shape == (NT, 77, 180, 360), self.a.shape

    def __getitem__(self, key):
        t, c = key
        ti = np.arange(NT)[t]; ci = np.arange(77)[c]; scalar = np.ndim(ci) == 0; ci = np.atleast_1d(ci); ph = phase[ti]
        raw = np.asarray(self.a[t, c], 'f4')
        if scalar: raw = raw[:, None]
        cn = np.stack([np.asarray(CLIM_NEW[k], 'f4')[ph] for k in ci], 1); co = np.stack([np.asarray(CLIM_OLD[k], 'f4')[ph] for k in ci], 1)
        out = (cn + raw*STD_NEW[ci, None, None] - co)/std[ci, None, None]
        return out[:, 0] if scalar else out


def store(name):
    if name == 'OM4':
        return np.load(N1/'cache/anchors.npy', mmap_mode='r')[T0:T0+NT]
    p, ref = SRC[name]
    return np.load(p, mmap_mode='r') if ref == 'old' else NewSplit(p)


STORES = {}


def chan(name, c, nan=True):
    """(598, 180, 360) float32 physical anomaly of channel c; land = NaN (or 0 with nan=False)."""
    if name not in STORES: STORES[name] = store(name)
    x = np.asarray(STORES[name][:, c], dtype=np.float32)*std[c]
    return np.where(mask[c] > 0, x, np.nan) if nan else x*mask[c]


def detrend(x):
    t = np.arange(len(x), dtype=np.float32); t -= t.mean()
    m = x.mean(0); s = np.tensordot(t, x-m, axes=(0, 0))/(t*t).sum()
    return x-m-t[:, None, None]*s


def slope(x):
    """per-pentad OLS slope along axis 0"""
    t = np.arange(len(x), dtype=np.float64); t -= t.mean()
    return np.tensordot(t, x-x.mean(0), axes=(0, 0))/(t*t).sum()


def wmean(x, c=SST, box=None):
    w = np.cos(np.deg2rad(lat))[:, None]*mask[c]
    if box is not None:
        lo0, lo1, la0, la1 = box
        w = w*((lat[:, None] >= la0) & (lat[:, None] <= la1) & (lon[None] >= lo0) & (lon[None] <= lo1))
    return np.nansum(np.nan_to_num(x)*w, axis=(-2, -1))/w.sum()


def save(fig, name):
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=140); plt.close(fig); buf.seek(0)
    Image.open(buf).convert('RGB').save(FIG/f'{name}.webp', 'WEBP', quality=88, method=6); print('wrote', name, flush=True)


def roll(x): return np.roll(x, -20, axis=-1)          # maps run 20.5E .. 380.5E so the Pacific is unbroken


def mapax(ax, x, cmap, norm, title, region=None):
    cm = plt.get_cmap(cmap).copy(); cm.set_bad(LAND)
    im = ax.imshow(np.ma.masked_invalid(roll(x)), origin='lower', extent=[20, 380, lat[0]-.5, lat[-1]+.5], cmap=cm, norm=norm,
                   aspect='auto', interpolation='nearest')
    lo0, lo1, la0, la1 = region or (20, 380, -78, 88)
    ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, loc='left')
    return im


def grid(name, panels, suptitle, ncols=3, region=None, size=(4.6, 2.75)):
    """panels: list of (title, array, cmap, norm, unit). A colourbar sits under every panel."""
    nrows = -(-len(panels)//ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(size[0]*ncols, size[1]*nrows+0.5), constrained_layout=True, squeeze=False)
    for ax in axs.flat[len(panels):]: ax.axis('off')
    for ax, (ttl, arr, cmap, norm, unit) in zip(axs.flat, panels):
        im = mapax(ax, arr, cmap, norm, ttl, region)
        cb = fig.colorbar(im, ax=ax, location='bottom', pad=0.02, shrink=0.72, aspect=34, extend='both')
        cb.set_label(unit, fontsize=8.5); cb.ax.tick_params(labelsize=8); cb.outline.set_visible(False)
    fig.suptitle(suptitle, x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, name)


def lineax(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc='left'); ax.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)


def line(ax, x, y, m, label=None, **kw):
    ax.plot(x, y, color=COL[m], ls=LS.get(m, '-'), lw=LW.get(m, 1.7), label=label or LABEL.get(m, m), zorder=3 if m == 'OM4' else 2, **kw)


# ------------------------------------------------------------------ 1. late-rollout snapshots
def snap():
    j = NT-37; d = str(dates[j].date())                                       # mid-2022, year 8 of the free run
    for c, key, lim, unit, what in [(SST, 'sst', 3.0, '°C', 'Sea-surface temperature anomaly'), (ZOS, 'zos', 0.3, 'm', 'Sea-level anomaly')]:
        panels = [(LABEL[m], chan(m, c)[j], 'RdBu_r', TwoSlopeNorm(0, -lim, lim), unit) for m in MODELS]
        grid(f'snapshot_{key}', panels, f'{what} on {d}, after {years[j]-years[0]:.1f} years of free running')
    clim = np.load(N1/'cache/climatology.npy', mmap_mode='r')
    cu, cv = np.asarray(clim[U, phase[j]], 'f4'), np.asarray(clim[V, phase[j]], 'f4')
    regions = [('North Atlantic', (278, 352, 22, 62)), ('Kuroshio and its extension', (118, 192, 18, 52))]
    fig, axs = plt.subplots(2, len(MODELS), figsize=(3.4*len(MODELS), 6.0), constrained_layout=True)
    for r, (rn, reg) in enumerate(regions):
        for k, m in enumerate(MODELS):
            sp = np.hypot(cu+chan(m, U)[j], cv+chan(m, V)[j])
            im = mapax(axs[r, k], sp, 'Blues', Normalize(0, 0.8), f'{LABEL[m]}' if r == 0 else '', reg)
            if k == 0: axs[r, k].set_ylabel(rn, fontsize=10.5, color=INK, fontweight='bold')
    cb = fig.colorbar(im, ax=axs, location='bottom', shrink=0.3, aspect=40, pad=0.02, extend='max'); cb.set_label('surface current speed, m/s'); cb.outline.set_visible(False)
    fig.suptitle(f'Surface current speed on {d}', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, 'snapshot_speed')
    METRICS['snapshot_date'] = d


# ------------------------------------------------------------------ 2. variability maps
def var():
    out = {}
    w = np.cos(np.deg2rad(lat))[:, None]
    fields = {}
    for m in MODELS:
        s = np.sqrt((detrend(chan(m, SST, nan=False))**2).mean(0)); z = np.sqrt((detrend(chan(m, ZOS, nan=False))**2).mean(0))
        e = 0.5*((detrend(chan(m, U, nan=False))**2).mean(0)+(detrend(chan(m, V, nan=False))**2).mean(0))
        fields[m] = dict(sst=np.where(mask[SST] > 0, s, np.nan), zos=np.where(mask[ZOS] > 0, z, np.nan), eke=np.where(mask[U] > 0, e, np.nan))
    np.savez(DATA/'variability.npz', **{f'{m}_{k}': v for m, d in fields.items() for k, v in d.items()})
    spec = [('sst', 'Sea-surface temperature variability', 'standard deviation, °C', Normalize(0, 1.5), SST),
            ('zos', 'Sea-level variability', 'standard deviation, m', Normalize(0, 0.15), ZOS),
            ('eke', 'Surface eddy kinetic energy', 'm²/s²', Normalize(0, 0.03), U)]
    for key, what, unit, norm, c in spec:
        tr = fields['OM4'][key]; panels = [(LABEL['OM4'], tr, 'Blues', norm, unit)]
        floor = np.nanpercentile(tr, 20)
        for m in MODELS[1:]:
            ratio = np.log2(np.maximum(fields[m][key], 1e-12)/np.maximum(tr, 1e-12)); ratio[tr < floor] = np.nan
            wm = w*mask[c]; g = float(np.nansum(fields[m][key]*wm)/np.nansum(tr*wm))
            out.setdefault(m, {})[key] = g
            panels.append((f'{LABEL[m]}: {g:.2f} of OM4 overall', ratio, 'RdBu_r', TwoSlopeNorm(0, -3, 3), 'log₂(model / OM4); −1 is half, −2 a quarter'))
        grid(f'variability_{key}', panels, f'{what}, 2014–2022 (anomalies, linear trend removed). Quietest fifth of the ocean left grey in the ratio maps.')
    METRICS['variability_ratio'] = out


# ------------------------------------------------------------------ 2b. temperature / salinity variability maps (2026-12-10)
# Raw standard-deviation maps, every model on the OM4 colour scale, so grid imprint or banding shows as texture. The last panel
# is the stripe score of scripts/stripe_score.py (zonally coherent latitude 2nd difference over 30° ocean segments,
# model ÷ OM4, last 73 pentads of the free run); ~1 is truth-like, above ~1.5 is visible banding.
def stripe_ratio(x, ref):
    ok = np.isfinite(ref[0]); ok = ok[2:] & ok[1:-1] & ok[:-2]
    def s(a):
        a = np.nan_to_num(a)
        dy = (a[:, 2:]-2*a[:, 1:-1]+a[:, :-2])*ok
        seg = dy.reshape(dy.shape[0], dy.shape[1], 12, 30).sum(-1); cnt = ok.reshape(ok.shape[0], 12, 30).sum(-1); m = cnt >= 20
        return float(((seg[:, m]/cnt[m])**2).mean())
    return s(x)/s(ref)


def var_ts():
    from matplotlib.colors import LogNorm
    out = METRICS.setdefault('ts_variability', {})
    w = np.cos(np.deg2rad(lat))[:, None]; zoom = {}
    for base, key, what, unit in [(SST, 'temp', 'Temperature', '°C'), (SSS, 'salt', 'Salinity', 'psu')]:
        for k in (0, 7):
            c = base+k; dep = f'{DEPTH[k]:.0f} m'
            sd, sc = {}, {}
            ref_last = chan('OM4', c)[-73:]
            for m in MODELS:
                x = chan(m, c)
                sd[m] = np.sqrt((detrend(np.nan_to_num(x))**2).mean(0)); sd[m][mask[c] == 0] = np.nan
                sc[m] = stripe_ratio(x[-73:], ref_last); del x
            tr = sd['OM4']; lo, hi = np.nanpercentile(tr, [2, 99.5]); norm = LogNorm(max(lo, 1e-4), hi)
            wm = w*mask[c]
            ratio = {m: float(np.nansum(sd[m]*wm)/np.nansum(tr*wm)) for m in MODELS}
            out[f'{key}_{k}'] = dict(depth_m=float(DEPTH[k]), std_ratio=ratio, stripe=sc)
            fig, axs = plt.subplots(2, 4, figsize=(4.6*4, 2.75*2+0.9), constrained_layout=True)
            for ax, m in zip(axs.flat, MODELS):
                ttl = LABEL[m] if m == 'OM4' else f'{LABEL[m]}: {ratio[m]:.2f} of OM4'
                im = mapax(ax, sd[m], 'viridis', norm, ttl)
            cb = fig.colorbar(im, ax=axs, location='bottom', shrink=0.4, aspect=50, pad=0.02, extend='both')
            cb.set_label(f'standard deviation of detrended anomalies, {unit} (log scale)'); cb.outline.set_visible(False)
            ax = axs.flat[7]; names = MODELS[1:]; vals = [sc[m] for m in names]
            ax.barh(range(len(names)), vals, color=[COL[m] for m in names], alpha=0.85)
            for i, (m, v) in enumerate(zip(names, vals)):
                ax.text(v, i, f' {v:.2f}  {LABEL[m]}', va='center', fontsize=8.5, zorder=4, bbox=dict(facecolor='white', edgecolor='none', pad=0.3))
                if m.endswith('FL'): ax.patches[i].set_hatch('//')
            ax.set_yticks([]); ax.invert_yaxis(); ax.spines['left'].set_visible(False)
            ax.axvline(1, color=INK, lw=1, zorder=1); ax.axvline(1.5, color='#c0392b', lw=1, ls='--', zorder=1)
            ax.set_xlim(0, max(3.2, max(vals)*2.0)); ax.set_xlabel('stripe score, model ÷ OM4 (dashed: visible banding)')
            ax.set_title('Zonal banding in the last year', loc='left'); ax.grid(True, axis='x', color=GRID); ax.set_axisbelow(True)
            fig.suptitle(f'{what} variability at {dep}, 2014–2022 (anomalies from the seasonal cycle, linear trend removed)',
                         x=0.01, ha='left', fontsize=12.5, fontweight='bold')
            save(fig, f'variability_{key}_{k:02d}')
            if k == 7: zoom[key] = (sd, norm, unit, what)
    # North Pacific close-up at 250 m, where Samudra's zonal streaks are clearest
    reg = (120, 245, 5, 62)
    fig, axs = plt.subplots(2, len(MODELS), figsize=(3.3*len(MODELS), 6.4), constrained_layout=True)
    for r, key in enumerate(('temp', 'salt')):
        sd, norm, unit, what = zoom[key]
        for j, m in enumerate(MODELS):
            im = mapax(axs[r, j], sd[m], 'viridis', norm, LABEL[m] if r == 0 else '', reg)
            if j == 0: axs[r, j].set_ylabel(f'{what}, 250 m', fontsize=10.5, color=INK, fontweight='bold')
        cb = fig.colorbar(im, ax=axs[r, :], location='right', shrink=0.9, aspect=18, pad=0.01, extend='both')
        cb.set_label(f'std, {unit}', fontsize=9); cb.outline.set_visible(False)
    fig.suptitle('North Pacific at 250 m: standard deviation of detrended anomalies, 2014–2022', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, 'variability_zoom_npac_250m')


# ------------------------------------------------------------------ 3. spectra
BOXES = [('North Pacific, 25–45°N, 160°E–140°W', (160, 220, 25, 45)), ('Southern Ocean, 60–45°S, 180–100°W', (180, 260, -60, -45)),
         ('Equatorial Pacific, 5°S–5°N, 170–100°W', (190, 260, -5, 5))]


def zonal_spectrum(x, c, box):
    lo0, lo1, la0, la1 = box
    jj = np.flatnonzero((lat >= la0) & (lat <= la1)); ii = np.flatnonzero((lon >= lo0) & (lon <= lo1))
    jj = np.array([j for j in jj if mask[c][j, ii].all()]); assert len(jj) >= 3, (box, len(jj))
    y = sp_detrend(x[:, jj][:, :, ii].astype(np.float64), axis=-1)*np.hanning(len(ii))
    p = (np.abs(np.fft.rfft(y, axis=-1))**2).mean((0, 1))
    return np.fft.rfftfreq(len(ii), 1.0)[1:], p[1:]/len(ii)                                  # cycles per degree of longitude


def spectra():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)
    keep = {}
    for m in MODELS:
        u, v, z = chan(m, U, nan=False), chan(m, V, nan=False), chan(m, ZOS, nan=False)
        for k, (bn, box) in enumerate(BOXES):
            f, pu = zonal_spectrum(u, U, box); _, pv = zonal_spectrum(v, V, box); _, pz = zonal_spectrum(z, ZOS, box)
            line(axs[0, k], f, 0.5*(pu+pv), m); line(axs[1, k], f, pz, m)
            keep[(m, k)] = (f, 0.5*(pu+pv), pz)
    for k, (bn, _) in enumerate(BOXES):
        for r, what in enumerate(['Surface kinetic energy', 'Sea level']):
            ax = axs[r, k]; ax.set_xscale('log'); ax.set_yscale('log')
            lineax(ax, bn if r == 0 else '', 'zonal wavelength, degrees of longitude' if r == 1 else None, f'{what.lower()} power (arbitrary units)' if k == 0 else None)
            ticks = [40, 20, 10, 5, 3, 2]; ax.set_xticks([1/t for t in ticks]); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
    axs[0, 0].legend(loc='lower left', fontsize=9)
    fig.suptitle('Zonal wavenumber spectra of surface anomalies, averaged over 2014–2022. Short wavelengths are on the right.', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, 'spectra_wavenumber')
    sm = {}
    for m in MODELS[1:]:                                                                      # power kept at wavelengths under 5 degrees
        sm[m] = {BOXES[k][0].split(',')[0]: float(keep[(m, k)][1][keep[(m, k)][0] > 0.2].sum()/keep[('OM4', k)][1][keep[('OM4', k)][0] > 0.2].sum()) for k in range(3)}
    METRICS['ke_power_under_5deg_ratio'] = sm
    # temporal spectra: per-cell periodograms averaged over 60S-60N
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    band = (np.abs(lat) <= 60)[:, None]; f = np.fft.rfftfreq(NT, 5/365.25)[1:]; win = np.hanning(NT)[:, None, None]
    for m in MODELS:
        for k, (cs, what) in enumerate([((SST,), 'Sea-surface temperature'), ((ZOS,), 'Sea level'), ((U, V), 'Surface velocity')]):
            p = 0
            for c in cs:
                x = detrend(chan(m, c, nan=False))*win; w = np.cos(np.deg2rad(lat))[:, None]*mask[c]*band
                p = p+((np.abs(np.fft.rfft(x, axis=0))**2)[1:]*w).sum((1, 2))/w.sum()
            line(axs[k], 1/f, p, m)
            axs[k].set_xscale('log'); axs[k].set_yscale('log'); lineax(axs[k], what, 'period, years', 'power (arbitrary units)' if k == 0 else None)
            ticks = [(8, '8'), (4, '4'), (2, '2'), (1, '1'), (0.5, '½'), (0.25, '¼'), (30/365.25, '30 d'), (10/365.25, '10 d')]
            axs[k].set_xticks([t for t, _ in ticks]); axs[k].set_xticklabels([s for _, s in ticks]); axs[k].minorticks_off(); axs[k].invert_xaxis()
    axs[0].legend(loc='lower left', fontsize=9)
    fig.suptitle('Frequency spectra of surface anomalies: cell-by-cell periodograms averaged over 60°S–60°N. Fast variability is on the right.', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, 'spectra_frequency')


# ------------------------------------------------------------------ depth pass shared by bias and heat
def depth_pass(m):
    f = DATA/f'depth_{m}.npz'
    if f.exists(): return dict(np.load(f))
    if m not in STORES: STORES[m] = store(m)
    A = STORES[m]; mt = mask[38:57]; ms = mask[57:76]
    H = np.zeros((NT, 19)); up = np.zeros((NT, 180, 360), 'f4'); zT = np.zeros((19, 180)); zS = np.zeros((19, 180)); mT = np.zeros((19, 180, 360)); mS = np.zeros((180, 360))
    wu = (mt[:10]*dz[:10, None, None]); wu = wu/np.maximum(wu.sum(0), 1e-9)
    for a in range(0, NT, 60):
        th = np.asarray(A[a:a+60, 38:57], 'f4')*std[38:57, None, None]*mt; so = np.asarray(A[a:a+60, 57:76], 'f4')*std[57:76, None, None]*ms
        H[a:a+60] = (th*area).sum((2, 3))*dz*RHO*CP/1e21
        up[a:a+60] = (th[:, :10]*wu).sum(1)
        zT += (th.sum(3)/np.maximum(mt.sum(2), 1)).sum(0); zS += (so.sum(3)/np.maximum(ms.sum(2), 1)).sum(0)
        mT += th.sum(0); mS += so[:, 0].sum(0)
    out = dict(H=H, up=up, zT=zT/NT, zS=zS/NT, mSST=(mT[0]/NT).astype('f4'), mSSS=(mS/NT).astype('f4'))
    np.savez(f, **out); print('depth pass', m, flush=True)
    return out


DEPTH = np.cumsum(dz)-dz/2


def bias():
    D = {m: depth_pass(m) for m in MODELS}
    out = {}
    for key, c, lim, unit, what in [('mSST', SST, 1.5, '°C', 'Sea-surface temperature'), ('mSSS', SSS, 0.6, 'psu', 'Sea-surface salinity')]:
        panels = []
        for m in MODELS[1:]:
            b = np.where(mask[c] > 0, D[m][key]-D['OM4'][key], np.nan); mae = float(wmean(np.abs(b), c))
            out.setdefault(m, {})[key] = mae
            panels.append((f'{LABEL[m]}: mean |bias| {mae:.3f} {unit}', b, 'RdBu_r', TwoSlopeNorm(0, -lim, lim), f'model − OM4, {unit}'))
        grid(f'bias_{key[1:].lower()}', panels, f'{what}: 2014–2022 mean bias against OM4', ncols=2, size=(6.2, 3.5))
    for key, lim, unit, what, off in [('zT', 0.4, '°C', 'temperature', 38), ('zS', 0.08, 'psu', 'salinity', 57)]:
        fig, axs = plt.subplots(2, 3, figsize=(16, 8.0), constrained_layout=True, sharey=True); axs = axs.ravel()
        wz = np.cos(np.deg2rad(lat))[None]*(mask[off:off+19].sum(2) > 0)*dz[:, None]
        for ax, m in zip(axs, MODELS[1:]):
            b = D[m][key]-D['OM4'][key]; b = np.where(mask[off:off+19].sum(2) > 0, b, np.nan)
            mae = float(np.nansum(np.abs(b)*wz)/wz.sum()); out[m][key] = mae
            cm = plt.get_cmap('RdBu_r').copy(); cm.set_bad(LAND)
            im = ax.pcolormesh(lat, np.arange(19), np.ma.masked_invalid(b), cmap=cm, norm=TwoSlopeNorm(0, -lim, lim), shading='nearest')
            ax.set_ylim(18.5, -0.5); ax.set_xlim(-78, 88); lineax(ax, f'{LABEL[m]}: mean |bias| {mae:.3f} {unit}', 'latitude'); ax.grid(False)
            ax.set_yticks(range(0, 19, 2)); ax.set_yticklabels([f'{DEPTH[k]:.0f}' for k in range(0, 19, 2)])
        axs[0].set_ylabel('depth of model level, m'); axs[3].set_ylabel('depth of model level, m')
        cb = fig.colorbar(im, ax=axs, location='right', shrink=0.85, aspect=28, pad=0.01, extend='both'); cb.set_label(f'model − OM4, {unit}'); cb.outline.set_visible(False)
        fig.suptitle(f'Zonal-mean {what} bias by depth, 2014–2022 mean', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
        save(fig, f'bias_section_{what}')
    METRICS['bias'] = out


def heat():
    D = {m: depth_pass(m) for m in MODELS}
    bands = [('0–650 m', slice(0, 10)), ('650–2100 m', slice(10, 14)), ('below 2100 m', slice(14, 19)), ('full depth', slice(0, 19))]
    out = {}
    fig, axs = plt.subplots(2, 2, figsize=(16, 10.5), constrained_layout=True)
    for ax, (bn, sl) in zip(axs.ravel(), bands):
        for m in MODELS:
            h = D[m]['H'][:, sl].sum(1); tr = float(slope(h)*73); out.setdefault(m, {})[bn] = tr
            line(ax, years, h-D['OM4']['H'][0, sl].sum(), m, label=f'{LABEL[m]}: {tr:+.1f} ZJ/yr')
        lineax(ax, f'Heat content, {bn}', None, 'ZJ, relative to OM4 at the start' if bn == '0–650 m' else None); ax.legend(fontsize=8.5, loc='best', ncol=1, framealpha=0.85, frameon=True, edgecolor='none')
    fig.suptitle('Global ocean heat content anomaly, 2014–2022 free runs. Legends give the linear trend.', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, 'heat_series')
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    for m in MODELS:
        line(ax, slope(D[m]['H'])*73, np.arange(19), m, marker='o', ms=3.5)
    ax.set_ylim(18.5, -0.5); ax.set_yticks(range(0, 19, 2)); ax.set_yticklabels([f'{DEPTH[k]:.0f}' for k in range(0, 19, 2)]); ax.axvline(0, color='#999999', lw=0.8)
    lineax(ax, 'Where the heat trend sits: trend of each model level', 'heat content trend of the level, ZJ per year', 'depth of model level, m'); ax.legend(fontsize=9)
    save(fig, 'heat_by_level')
    panels = []
    ttr = slope(D['OM4']['up'])*730
    for m in MODELS:
        tr = np.where(mask[38] > 0, slope(D[m]['up'])*730, np.nan)
        ttl = LABEL[m] if m == 'OM4' else f"{LABEL[m]}: pattern correlation {float(np.corrcoef(np.nan_to_num(tr)[mask[38] > 0], ttr[mask[38] > 0])[0, 1]):.2f}"
        if m != 'OM4': out[m]['upper_trend_pattern_corr'] = float(np.corrcoef(np.nan_to_num(tr)[mask[38] > 0], ttr[mask[38] > 0])[0, 1])
        panels.append((ttl, tr, 'RdBu_r', TwoSlopeNorm(0, -1.5, 1.5), '°C per decade'))
    grid('heat_trend_map', panels, 'Trend of 0–650 m mean temperature, 2014–2022')
    METRICS['heat_trend_ZJ_per_yr'] = out


# ------------------------------------------------------------------ 6. ENSO
def enso():
    out = {}
    S = {m: chan(m, SST) for m in MODELS}
    n34 = {m: wmean(S[m], SST, (190, 240, -5, 5)) for m in MODELS}
    fig, ax = plt.subplots(figsize=(13, 5.2), constrained_layout=True)
    for m in MODELS:
        r = float(np.corrcoef(n34[m], n34['OM4'])[0, 1]); out[m] = dict(corr=r, std=float(n34[m].std()))
        line(ax, years, n34[m], m, label=LABEL[m] if m == 'OM4' else f'{LABEL[m]}: r = {r:.2f}, std {n34[m].std():.2f} °C')
    ax.axhline(0, color='#999999', lw=0.8); lineax(ax, f"Niño 3.4 sea-surface temperature anomaly (5°S–5°N, 170–120°W). OM4 std {n34['OM4'].std():.2f} °C", None, '°C'); ax.legend(fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    save(fig, 'enso_nino34')
    jj = np.flatnonzero(np.abs(lat) <= 5); ii = np.flatnonzero((lon >= 125) & (lon <= 280))
    fig, axs = plt.subplots(1, len(MODELS), figsize=(2.75*len(MODELS), 6.2), constrained_layout=True, sharey=True)
    for ax, m in zip(axs, MODELS):
        h = np.nanmean(S[m][:, jj][:, :, ii], axis=1)
        im = ax.pcolormesh(lon[ii], years, h, cmap='RdBu_r', norm=TwoSlopeNorm(0, -3, 3), shading='nearest')
        lineax(ax, LABEL[m], 'longitude, °E'); ax.grid(False); ax.set_ylim(years[-1], years[0])
    cb = fig.colorbar(im, ax=axs, location='right', shrink=0.85, aspect=30, pad=0.01, extend='both'); cb.set_label('SST anomaly, °C'); cb.outline.set_visible(False)
    fig.suptitle('Equatorial Pacific sea-surface temperature anomaly, 5°S–5°N mean, by longitude and time', x=0.01, ha='left', fontsize=12.5, fontweight='bold')
    save(fig, 'enso_hovmoller')
    METRICS['nino34'] = out


# ------------------------------------------------------------------ second tier: recorded results only
def tier2():
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    out = {}
    for m in ['PJ8L', 'VJ2', 'HJ1', 'PJ9R']:
        c = pd.read_csv(HR/f'{m}_s15_control.csv'); p = pd.read_csv(HR/f'{m}_s15_plus1.csv')
        d = (p.ohc_total_ZJ-c.ohc_total_ZJ).values; out[m] = dict(retained_ZJ=float(d[-1]), put_in_ZJ=float(p.expected_ZJ.values[-1]))
        nm = dict(LABEL, PJ9R='PJ9R (trained with a response loss)')[m]
        line(ax, p.sim_year.values, d, m, label=f'{nm}: {d[-1]:+.1f} ZJ ({100*d[-1]/p.expected_ZJ.values[-1]:.0f}%)')
    ax.plot(p.sim_year.values, p.expected_ZJ.values, color='#999999', lw=1.2, ls=(0, (4, 3)), label=f'heat put in: {p.expected_ZJ.values[-1]:.1f} ZJ')
    lineax(ax, 'Extra heat held after adding +1 W/m² to the surface heat flux', 'years into the 2014–2022 run', 'perturbed minus control heat content, ZJ'); ax.legend(fontsize=9, loc='upper left')
    save(fig, 'tier2_heat_response'); METRICS['heat_response'] = out
    L = json.loads((N1/'results/long_stability.json').read_text())
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True); out = {}
    for m in ['PJ8L', 'VJ2', 'HJ1']:
        rows = L[f'{m}_s15']['years']; y = np.array([r['year'] for r in rows]); e = np.array([r['sst_map_mae_C'] for r in rows])
        cl = np.array([r['climatology_sst_map_mae_C'] for r in rows]); out[m] = dict(after_year_30=float(e[y > 30].mean()), climatology=float(cl[y > 30].mean()))
        line(ax, y, e, m, label=f'{LABEL[m]}: {e[y > 30].mean():.3f} °C after year 30')
    ax.plot(y, cl, color='#999999', lw=1.2, ls=(0, (4, 3)), label=f'climatology forecast: {cl[y > 30].mean():.3f} °C after year 30')
    lineax(ax, 'Century-length free run: yearly sea-surface temperature map error', 'year of the run (1975–2022 forcing, cycled)', 'mean absolute error of the yearly-mean map, °C'); ax.legend(fontsize=9)
    save(fig, 'tier2_century'); METRICS['century'] = out


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    steps = sys.argv[1:] or ['snap', 'var', 'spectra', 'bias', 'heat', 'enso']
    mp = FIG/'metrics.json'
    if mp.exists(): METRICS.update(json.loads(mp.read_text()))
    for s in steps:
        globals()[s](); mp.write_text(json.dumps(METRICS, indent=1))
    print('FIGURES DONE', steps, flush=True)
