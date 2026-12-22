"""Field animations for the v2-split free runs (adapted from fo8_vs_v2_2026-11-02/scripts/field_gif.py).
Top: OM4 field and model - OM4 for Samudra v2, Samudra + replay (ND-R70), JEPA-1, JEPA-1 + flow, JEPA-2, JEPA-3
(5-day fields, no averaging; flow rows are one sample). Bottom: area-weighted RMSE map error over time (thin: every
frame; bold: 1-year running mean) with a cursor.
FIELD: sst (level 0) | theta_0_700m | salt_0_700m (thickness-weighted mean of levels 0-9, 0-650 m, over wet levels).
Usage: field_gif_v2split.py FIELD STRIDE. Writes results/visual_v2split/anim/<FIELD>.{gif,webp}, _poster.webp, _last.png."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures_v2split as m

field, stride = sys.argv[1], int(sys.argv[2])
SEL = sys.argv[3].split(',') if len(sys.argv) > 3 else None
TAG = '_' + '_'.join(SEL) if SEL else ''
OUT = m.C/'results/visual_v2split/anim'; OUT.mkdir(exist_ok=True)
MOD = SEL or ['v2', 'NDR70', 'J1', 'J1FL', 'J2', 'J2FL']
LAB = {'v2': 'Samudra v2', 'NDR70': 'Samudra + replay', 'J1': 'JEPA-1', 'J1FL': 'JEPA-1 + flow decoder', 'J2': 'JEPA-2', 'J2FL': 'JEPA-3'}
base = m.SSS if field.startswith('salt') else m.SST
levels = [0] if field == 'sst' else list(range(10))
DZ = np.array([5, 10, 15, 20, 30, 50, 70, 100, 150, 200], 'f4')
wet0 = m.mask[base] > 0


def field_of(name):
    """(598,180,360) anomaly field (relative to the shared climatology) for `name`."""
    num = np.zeros((m.NT, 180, 360), 'f4'); den = np.zeros((180, 360), 'f4')
    for k in levels:
        c = base+k; w = (m.mask[c] > 0)*DZ[k]
        num += m.chan(name, c, nan=False)*w; den += w
    m.STORES.pop(name, None)
    return np.where(den > 0, num/np.where(den > 0, den, 1), np.nan).astype('f4')


truth_anom = field_of('OM4')
area = np.cos(np.deg2rad(m.lat))[:, None]*wet0
err, diff = {}, {}
frames = list(range(0, m.NT, stride)); frames += [m.NT-1] if frames[-1] != m.NT-1 else []
for k in MOD:
    print('load', k, flush=True)
    d = field_of(k)-truth_anom
    err[k] = np.sqrt(np.nansum(np.nan_to_num(d)**2*area, (1, 2))/area.sum())
    diff[k] = d[frames]
# full OM4 field for the first panel, from the raw OM4 zarr
o = xr.open_zarr('/scratch/ag11542/ocean/ocean_data_1_deg_new/OM4.zarr')
okeys = {str(t)[:10]: i for i, t in enumerate(o.time.values)}
dates = list(m.dates.strftime('%Y-%m-%d')); oi = [okeys[dates[i]] for i in frames]
var = 'so' if field.startswith('salt') else 'thetao'
num = 0; den = 0
for k in levels:
    w = (m.mask[base+k] > 0)*DZ[k]; num = num+np.nan_to_num(o[f'{var}_{k}'].isel(time=oi).values)*w; den = den+w
truth = np.where(den > 0, num/np.where(den > 0, den, 1), np.nan)

EMAX = {'sst': 3., 'salt_0_700m': .3, 'theta_0_700m': 1.5}[field]
FULL = {'sst': (-2, 31), 'theta_0_700m': (-2, 25), 'salt_0_700m': (33, 37)}[field]
NAME = {'sst': ('SST', '°C'), 'theta_0_700m': ('θ 0–700 m', '°C'), 'salt_0_700m': ('S 0–700 m', 'psu')}[field]
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
SMALL = len(MOD) <= 2
fig = plt.figure(figsize=(16, 8.4) if SMALL else (16, 10.2), dpi=80)
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=.32, wspace=.06, left=.05, right=.98, top=.86, bottom=.08) if SMALL else fig.add_gridspec(3, 4, height_ratios=[1, 1, .95], hspace=.3, wspace=.05, left=.04, right=.985, top=.88, bottom=.06)
ext = (0, 360, -90, 90)
cfull = plt.get_cmap('inferno' if var == 'thetao' else 'viridis').copy(); cfull.set_bad('#bbbbbb')
cerr = plt.get_cmap('RdBu_r' if var == 'thetao' else 'BrBG').copy(); cerr.set_bad('#bbbbbb')
ims = []
slots = [(0, 0), (0, 1), (0, 2)] if SMALL else [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]
for j, (r, c) in enumerate(slots):
    ax = fig.add_subplot(gs[r, c])
    if j == 0:
        im = ax.imshow(np.zeros((180, 360)), origin='lower', extent=ext, cmap=cfull, vmin=FULL[0], vmax=FULL[1], aspect='auto', interpolation='nearest')
        ax.set_title(f'OM4 {NAME[0]} ({NAME[1]})', fontsize=12.5)
        fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.07, pad=.03).ax.tick_params(labelsize=9.5)
    else:
        im = ax.imshow(np.zeros((180, 360)), origin='lower', extent=ext, cmap=cerr, vmin=-EMAX, vmax=EMAX, aspect='auto', interpolation='nearest')
        ax.set_title(f'{LAB[MOD[j-1]]} − OM4', fontsize=12.5, color=m.COL[MOD[j-1]])
        if SMALL:
            fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.07, pad=.03, extend='both').ax.tick_params(labelsize=9.5)
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ims.append(im)
cax = None if SMALL else fig.add_subplot(gs[1, 3])
if not SMALL:
    cax.axis('off')
if not SMALL:
    cb = fig.colorbar(ims[1], ax=cax, orientation='horizontal', fraction=.5, pad=0, extend='both', aspect=14)
    cb.set_label(f'model − OM4 ({NAME[1]})'); cax.text(.5, .95, 'Flow-decoder panels show one\nsampled member, not a mean.', ha='center', va='top', transform=cax.transAxes, fontsize=10.5, color='#555')
ax = fig.add_subplot(gs[1, :] if SMALL else gs[2, :]); dts = pd.to_datetime(dates)
for k in MOD:
    ls = '--' if k.endswith('FL') else '-'
    ax.plot(dts, err[k], color=m.COL[k], lw=.5, alpha=.3)
    ax.plot(dts, pd.Series(err[k]).rolling(73, center=True, min_periods=73).mean(), color=m.COL[k], lw=2.2, ls=ls, label=LAB[k])
ax.set_ylabel(f'{NAME[0]} map error ({NAME[1]})'); ax.grid(alpha=.25); ax.legend(loc='upper left', frameon=False, ncol=6, fontsize=10.5)
ax.set_ylim(0, np.nanpercentile(np.concatenate(list(err.values())), 99.5)*1.15)
cur = ax.axvline(dts[0], color='#222', lw=1.3)
dots = {k: ax.plot([], [], 'o', color=m.COL[k], ms=7, mec='white', mew=1.3, zorder=5)[0] for k in MOD}
sup = fig.suptitle('', fontsize=15, y=.975)
fig.text(.5, .925, f'Started from OM4 on {dates[0]}, run freely under OM4 forcing (v2 split, test period). Every 5-day output, no time averaging. Thin: each frame; bold: 1-year running mean.' + (' Flow decoder: one sampled member.' if SMALL and any(k.endswith('FL') for k in MOD) else ''),
         ha='center', fontsize=11, color='#444')
t0 = dts[0]; imgs = []; fmt = '.3f' if var == 'so' else '.2f'
for n, i in enumerate(frames):
    ims[0].set_data(np.where(wet0, truth[n], np.nan))
    for im, k in zip(ims[1:], MOD):
        im.set_data(diff[k][n])
    d = dts[i]; cur.set_xdata([d, d])
    for k in MOD:
        dots[k].set_data([d], [err[k][i]])
    sup.set_text(f'{NAME[0]}, {dates[i]}  ·  {(d-t0).days/365.25:.1f} years into the run  ·  map error: ' + ', '.join(f'{LAB[k]} {err[k][i]:{fmt}}' for k in MOD) + f' {NAME[1]}')
    fig.canvas.draw()
    imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
fig.savefig(OUT/f'{field}{TAG}_last.png', dpi=110)
imgs[0].save(OUT/f'{field}{TAG}.webp', save_all=True, append_images=imgs[1:], duration=100, loop=0, quality=70, method=4)
imgs[-1].save(OUT/f'{field}{TAG}_poster.webp', quality=85)
small = [im.resize((im.width*3//4, im.height*3//4), Image.LANCZOS).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in imgs]
small[0].save(OUT/f'{field}{TAG}.gif', save_all=True, append_images=small[1:], duration=100, loop=0, optimize=True)
np.savez(OUT/f'{field}{TAG}_map_error.npz', dates=np.array(dates), **err)
print('frames', len(imgs), {p.name: f'{p.stat().st_size/1e6:.1f} MB' for p in sorted(OUT.glob(f'{field}{TAG}*'))}, flush=True)
