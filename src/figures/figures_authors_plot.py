"""Figures that mirror the Samudra 2 paper, from figures_authors/cache/*.npz (figures_authors_data.py). 2026-12-16.
Colour limits of the variance maps are the paper's own (Figs 5 and 7). -> figures_authors/*.png"""
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md, cmocean, cartopy.crs as ccrs
from matplotlib.colors import LogNorm
from pathlib import Path
C = Path(__file__).resolve().parents[1]; D = C/'figures_authors'
geo = np.load(C/'cache/geometry.npz'); lat, lon = np.asarray(geo['lat']).ravel(), np.asarray(geo['lon']).ravel(); area = np.asarray(geo['area'], 'f8'); mask = geo['mask']
M = [('OM4', 'OM4 (truth)', '#191919'), ('v2paper', 'Samudra 2 (authors’ run)', '#f47230'), ('NDFF_J2R3_s15', 'JEPA + delta decoder', '#257de0'), ('J1FLW512_s15', 'JEPA + sampling decoder', '#00b894')]
d = {k: np.load(D/f'cache/{k}.npz') for k, _, _ in M}; T = d['OM4']['times'].astype('datetime64[D]'); B = ['0-700', '700-2000', '2000+']; BN = ['Upper, 0–700 m', 'Intermediate, 700–2,000 m', 'Deep, below 2,000 m']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'text.color': '#191919', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .7, 'axes.axisbelow': True, 'savefig.dpi': 170})
NOTE = '\nTest period Oct 2014 – Dec 2022, one free 8-year run per model, 1°. Delta decoder sits on JEPA J2R3, sampling decoder on JEPA J1.'
tt = np.arange(len(T))-np.arange(len(T)).mean(); det = lambda y: y-y.mean()-tt*(tt@(y-y.mean()))/(tt@tt); r2 = lambda a, m: 1-((a-m)**2).sum()/((a-a.mean())**2).sum()
def corr(a, b, w): w = w/w.sum(); a = a-(a*w).sum(); b = b-(b*w).sum(); return (a*b*w).sum()/np.sqrt((a*a*w).sum()*(b*b*w).sum())
wet = {'0-700': mask[38] > 0, '700-2000': d['OM4']['var_T_700-2000'] > 0, '2000+': d['OM4']['var_T_2000+'] > 0}
def head(f, title, sub, y=.985):
    H = f.get_figheight(); f.text(.012, 1-.15/H, title, fontsize=17, fontweight='bold', va='top'); f.text(.012, 1-.55/H, sub, fontsize=10.5, color='#666666', va='top')
def legend(f, y, ms=M): f.legend([plt.Line2D([], [], color=c, lw=2.4) for _, _, c in ms], [n for _, n, _ in ms], loc='upper left', bbox_to_anchor=(.008, 1-1.0/f.get_figheight()), ncol=4, frameon=False, fontsize=11)
def mp(f, gs, z, w, cm, **k):
    ax = f.add_subplot(gs, projection=ccrs.Robinson(central_longitude=200)); ax.set_global(); ax.set_facecolor('#d9d9d9'); ax.spines['geo'].set_visible(False)
    h = ax.pcolormesh(lon, lat, np.where(w, z, np.nan), transform=ccrs.PlateCarree(), cmap=cm, rasterized=True, **k); return ax, h
def maps(name, key, title, sub, lims, cm, unit, log=False):
    f = plt.figure(figsize=(15, 11.6)); g = f.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, .07], left=.075, right=.99, top=.885, bottom=.06, hspace=.16, wspace=.03)
    for r, (k, n, _) in enumerate(M):
        for c, b in enumerate(B):
            t, z = d['OM4'][f'{key}_{b}'], d[k][f'{key}_{b}']; kw = dict(norm=LogNorm(*lims[c])) if log else dict(vmin=lims[c][0], vmax=lims[c][1]); ax, h = mp(f, g[r, c], z, wet[b], cm, **kw)
            if r == 0: ax.set_title(BN[c], fontsize=12.5, fontweight='bold', pad=8)
            else: ax.text(.5, -.03, f'pattern match {corr(z.astype("f8"), t.astype("f8"), area*wet[b]):.2f}', transform=ax.transAxes, ha='center', va='top', fontsize=11)
            if c == 0: ax.text(-.04, .5, n.replace(' (', '\n(').replace(' + ', ' +\n'), transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=12, fontweight='bold')
            if r == 3: cb = f.colorbar(h, cax=f.add_subplot(g[4, c].subgridspec(1, 3, width_ratios=[.15, .7, .15])[1]), orientation='horizontal', extend='both' if log else 'max'); cb.set_label(unit, fontsize=10.5); cb.outline.set_visible(False); log or cb.set_ticks(np.linspace(*lims[c], 3))
    head(f, title, sub); f.savefig(D/name, facecolor='w'); plt.close(f)
maps('1_temperature_variability.png', 'var_T', 'Where the temperature varies: both JEPA models match OM4 better than Samudra 2 at every depth', 'Variance over time of layer-mean temperature, each series minus its own seasonal cycle. Same layout and colour limits as Fig. 5 of the paper. '+NOTE, [(0, 1.6), (0, .06), (0, .004)], cmocean.cm.amp, 'Variance (°C²)')
maps('2_eddy_energy_variability.png', 'var_KE', 'Where the kinetic energy varies: both JEPA models lead in the upper 2,000 m', 'Variance over time of layer-mean kinetic energy, log colours, as in Fig. 7 of the paper. '+NOTE, [tuple(np.nanpercentile(d['OM4'][f'var_KE_{b}'][wet[b]], [5, 99.5])) for b in B], cmocean.cm.dense, 'Variance ((m²/s²)²)', True)
maps('3_salinity_variability.png', 'var_S', 'Where the salinity varies: the sampling decoder matches OM4 best at every depth', 'Variance over time of layer-mean salinity, each series minus its own seasonal cycle, as in Fig. 6 of the paper. The delta decoder trails Samudra 2 slightly above 2,000 m. '+NOTE, [(0, .05), (0, .001), (0, 3e-5)], cmocean.cm.amp, 'Variance (psu²)')
# time series
for v, name, title, unit in (('T', '4_temperature_series.png', 'Global temperature: Samudra 2 jitters below 700 m, the JEPA models stay much smoother', '°C'), ('S', '5_salinity_series.png', 'Global salinity: the same jitter, and JEPA is closer to OM4 at every depth', 'psu')):
    f, ax = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True); f.subplots_adjust(left=.075, right=.985, top=.805, bottom=.05, hspace=.34)
    for a, b, n in zip(ax, B, BN):
        t = det(d['OM4'][f'ser_{v}_{b}']); s = []
        for k, nm, c in M:
            y = det(d[k][f'ser_{v}_{b}']); a.plot(T, y, color=c, lw=2.2 if k == 'OM4' else 1.6, zorder=3 if k == 'OM4' else 2)
            if k != 'OM4': s.append(f'{nm} {r2(t, y):.2f}'.replace('-', '−'))
        a.set_title(n, loc='left', fontsize=12.5, fontweight='bold', pad=22); a.text(0, 1.03, 'R² with OM4:  '+'     '.join(s), transform=a.transAxes, fontsize=10.5, color='#444444'); a.set_ylabel(unit); a.ticklabel_format(axis='y', style='plain', useOffset=False); a.margins(x=.005)
    ax[-1].xaxis.set_major_locator(md.YearLocator()); ax[-1].xaxis.set_major_formatter(md.DateFormatter('%Y')); head(f, title, 'Global mean with its linear trend removed and seasons kept, as in Figs. 10 and 18 of the paper. '+NOTE); legend(f, .935); f.savefig(D/name, facecolor='w'); plt.close(f)
# nino
f, ax = plt.subplots(figsize=(14, 6.3)); f.subplots_adjust(left=.06, right=.985, top=.725, bottom=.08); t = d['OM4']['nino']; X = T[15:15+len(t)]; s = []
for k, nm, c in M:
    ax.plot(X, d[k]['nino'], color=c, lw=2.6 if k == 'OM4' else 1.8, zorder=3 if k == 'OM4' else 2)
    if k != 'OM4': s.append(f'{nm} {r2(t, d[k]["nino"]):.2f}')
ax.axhline(0, color='#c2c2c2', lw=1); ax.set_ylabel('°C'); ax.margins(x=.005); ax.text(0, 1.03, 'R² with OM4:  '+'     '.join(s)+'     (paper reports 0.93 for Samudra 2)', transform=ax.transAxes, fontsize=10.5, color='#444444')
head(f, 'El Niño: both JEPA models follow OM4 more closely than Samudra 2', 'Niño 3.4 surface temperature anomaly, 150-day mean, as in Fig. 4a of the paper. '+NOTE); legend(f, .875); f.savefig(D/'6_nino34.png', facecolor='w'); plt.close(f)
# spectra
for q, name, title, sub in (('ske', '7_eddy_spectra.png', 'Surface kinetic energy by scale: Samudra 2 loses the most small-scale energy', 'Surface velocity spectra'), ('sst', '8_sst_spectra.png', 'Surface temperature by scale: the sampling decoder stays closest in most regions', 'Surface temperature spectra')):
    f, ax = plt.subplots(2, 3, figsize=(14, 8.6)); f.subplots_adjust(left=.065, right=.985, top=.8, bottom=.075, hspace=.38, wspace=.2)
    for a, r in zip(ax.ravel(), ('Gulf Stream', 'Kuroshio', 'Agulhas', 'Malvinas', 'Nino 3.4', 'Tropical Pacific')):
        for k, _, c in M: x = d[k][f'k_{r}']; a.loglog(1/x, x*d[k][f'{q}_{r}'], color=c, lw=2.6 if k == 'OM4' else 1.9, zorder=3 if k == 'OM4' else 2)
        a.invert_xaxis(); a.set_title(r.replace('Nino', 'Niño'), loc='left', fontsize=12.5, fontweight='bold'); tk = [z for z in (40, 20, 10, 5, 3, 2) if a.get_xlim()[1] <= z <= a.get_xlim()[0]]; a.set_xticks(tk, [f'{z}°' for z in tk]); a.minorticks_off()
    for a in ax[1]: a.set_xlabel('Wavelength')
    for a in ax[:, 0]: a.set_ylabel('k × power')
    head(f, title, f'{sub}, averaged over all snapshots; regions and method follow Fig. 9 of the paper. '+NOTE); legend(f, .915); f.savefig(D/name, facecolor='w'); plt.close(f)
# snapshot
f = plt.figure(figsize=(15, 11.6)); g = f.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, .07], left=.075, right=.99, top=.885, bottom=.06, hspace=.16, wspace=.03); lev = [int(np.argmin(abs(z-0))) for z in ()]
for r, (k, n, _) in enumerate(M):
    for c, (lim, dn) in enumerate(((1, '2.5 m'), (.3, f'{d["OM4"]["depths"][1]:.0f} m'), (.06, f'{d["OM4"]["depths"][2]:.0f} m'))):
        t, z = d['OM4'][f'snap{c}'].astype('f8'), d[k][f'snap{c}'].astype('f8'); w = t != 0; ax, h = mp(f, g[r, c], z, w, cmocean.cm.balance, vmin=-lim, vmax=lim)
        if r == 0: ax.set_title(dn, fontsize=12.5, fontweight='bold', pad=8)
        else: ax.text(.5, -.03, f'match {corr(z, t, area*w):.2f}, error {np.sqrt(((z-t)**2*area*w).sum()/(area*w).sum()):.3f} °C', transform=ax.transAxes, ha='center', va='top', fontsize=11)
        if c == 0: ax.text(-.04, .5, n.replace(' (', '\n(').replace(' + ', ' +\n'), transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=12, fontweight='bold')
        if r == 3: cb = f.colorbar(h, cax=f.add_subplot(g[4, c].subgridspec(1, 3, width_ratios=[.15, .7, .15])[1]), orientation='horizontal', extend='both'); cb.set_ticks([-lim, 0, lim]); cb.set_label('Temperature anomaly (°C)', fontsize=10.5); cb.outline.set_visible(False)
head(f, 'After eight years of free running, both JEPA models are closer to OM4 at all three depths', '30 September 2022, anomaly from the 1975–2013 seasonal cycle, as in Fig. 8 of the paper. '+NOTE); f.savefig(D/'9_anomaly_snapshot.png', facecolor='w'); plt.close(f)
# scorecard
J = json.loads((C/'results/paper_metrics_own_climatology.json').read_text()); a64 = lambda k, x: d[k][x].astype('f8'); SH = ['0–700 m', '700–2,000 m', 'below 2,000 m']; V = [('T', 'Temperature'), ('S', 'Salinity'), ('KE', 'Kinetic energy')]; KS = [k for k, _, _ in M[1:]]
pc = {(v, b, k): corr(a64(k, f'var_{v}_{b}'), a64('OM4', f'var_{v}_{b}'), area*wet[b]) for v, _ in V for b in B for k in KS}; ra = {(v, b, k): (a64(k, f'var_{v}_{b}')*area*wet[b]).sum()/(a64('OM4', f'var_{v}_{b}')*area*wet[b]).sum() for v, _ in V for b in B for k in KS}
nr = {k: np.sqrt(((d[k]['nino']-d['OM4']['nino'])**2).mean()) for k in KS}; er = {(v, i, k): J[k]['own'][f'{v}_detr'][i]/J['v2paper']['own'][f'{v}_detr'][i] for v in 'TS' for i in range(3) for k in KS}
P = [('Match with OM4', 'Higher is better, 1 is perfect', [('El Niño index, R²', [r2(d['OM4']['nino'], d[k]['nino']) for k in KS]), ('Global temperature 0–700 m, R²', [r2(det(d['OM4']['ser_T_0-700']), det(d[k]['ser_T_0-700'])) for k in KS])]+[(f'{n} map, {s}', [pc[v, b, k] for k in KS]) for v, n in V for b, s in zip(B, SH)], (.3, 1.02), None),
     ('Error, with Samudra 2 set to 1', 'Lower is better', [('El Niño index', [nr[k]/nr['v2paper'] for k in KS])]+[(f'{n}, {s}', [er[v, i, k] for k in KS]) for v, n in V[:2] for i, s in enumerate(SH)], (.2, 1.1), None),
     ('Variability strength vs OM4', 'Closest to the line at 1 is best', [(f'{n}, {s}', [ra[v, b, k] for k in KS]) for v, n in V for b, s in zip(B, SH)], (0, 2.4), 1)]
f, ax = plt.subplots(1, 3, figsize=(17, 8.2)); f.subplots_adjust(left=.168, right=.985, top=.75, bottom=.07, wspace=.86)
for a, (n, s, rows, xl, ref) in zip(ax, P):
    for i, (_, v) in enumerate(rows):
        a.axhspan(i-.42, i+.42, color='#f5f5f5', zorder=0)
        for x, (_, _, c), mk, dy in zip(v, M[1:], 'oDs', (-.2, 0, .2)): a.plot(x, i+dy, mk, color=c, ms=8.5, mec='w', mew=1, zorder=3)
    a.set_yticks(range(len(rows)), [q[0] for q in rows]); a.tick_params(axis='y', length=0, labelcolor='#191919'); a.set_ylim(len(rows)-.4, -.6); a.set_xlim(*xl); a.grid(axis='y', visible=False); a.spines['left'].set_visible(False); a.set_title(n, loc='left', fontsize=13, fontweight='bold', pad=24); a.text(0, 1.018, s, transform=a.transAxes, color='#666666', fontsize=10.5)
    if ref: a.axvline(ref, color='#191919', lw=1.6, zorder=2)
    print(n, *[(q, [round(float(z), 3) for z in v]) for q, v in rows], sep='\n  ')
f.legend([plt.Line2D([], [], color=c, marker=m, ls='', ms=10) for (_, _, c), m in zip(M[1:], 'oDs')], [q for _, q, _ in M[1:]], loc='upper left', bbox_to_anchor=(.008, 1-1./8.2), ncol=3, frameon=False, fontsize=11.5)
head(f, 'Scorecard on the Samudra 2 paper’s own tests', 'Maps compare the variance over time in every ocean cell. Errors are per-cell, detrended, over ocean only. '+NOTE); f.savefig(D/'0_scorecard.png', facecolor='w'); plt.close(f)
print('FIGURES', sorted(p.name for p in D.glob('*.png')))
