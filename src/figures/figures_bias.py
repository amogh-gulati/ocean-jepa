"""Difference-from-OM4 maps without an OM4 row (2026-12-17), same runs as figures_authors_plot_r4.py -> figures_authors_r4/14-19. Bias = model minus OM4; variability = model / OM4 on a log scale."""
from pathlib import Path
src = Path(__file__).with_name('figures_authors_plot_r4.py').read_text(); __file__ = str(Path(__file__).with_name('figures_authors_plot_r4.py'))
exec(compile(src[:src.index("\nmaps('1_")], 'r4_setup', 'exec'))
from matplotlib.colors import LogNorm as LN
ME = MM[1:]; av = {k: np.load(D.parent/f'figures_authors/cache/mean_{k}.npz') for k, _, _ in MM}; e = {k: np.load(D/f'cache/gif_{k}.npz') for k, _, _ in MM}; cm = cmocean.cm.balance
def grid(name, title, sub, cols, get, w, lims, lab, stat, log=False):
    n = len(ME); H = 2.03+2.39*n; f = plt.figure(figsize=(15, H)); g = f.add_gridspec(n+1, 3, height_ratios=[1]*n+[.07], left=.075, right=.99, top=1-1.33/H, bottom=.7/H, hspace=.16, wspace=.03)
    for r, (k, nm, _) in enumerate(ME):
        for c in range(3):
            z = get(k, c); kw = dict(norm=LN(1/lims[c], lims[c])) if log else dict(vmin=-lims[c], vmax=lims[c]); ax, h = mp(f, g[r, c], z, w(c), cm, **kw); s = stat(k, c, z); print(name[:2], k, cols[c], s)
            ax.text(.5, -.03, s, transform=ax.transAxes, ha='center', va='top', fontsize=11)
            if r == 0: ax.set_title(cols[c], fontsize=12.5, fontweight='bold', pad=8)
            if c == 0: ax.text(-.04, .5, nm.replace(' (', '\n(').replace(' + ', ' +\n'), transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=12, fontweight='bold')
            if r == n-1:
                cb = f.colorbar(h, cax=f.add_subplot(g[n, c].subgridspec(1, 3, width_ratios=[.15, .7, .15])[1]), orientation='horizontal', extend='both'); cb.outline.set_visible(False); cb.set_label(lab, fontsize=10.5)
                if log: cb.ax.minorticks_off(); cb.set_ticks([1/lims[c], 1/3, 1, 3, lims[c]]); cb.set_ticklabels([f'1/{lims[c]}', '1/3', 'same', '3×', f'{lims[c]}×'])
                else: cb.set_ticks([-lims[c], 0, lims[c]])
    head(f, title, sub+NOTE); f.savefig(D/name, facecolor='w'); plt.close(f)
def err(z, w, u, p): a = area*w; z = z.astype('f8'); m = round(float((z*a).sum()/a.sum()), p); return f'typical error {np.sqrt((z**2*a).sum()/a.sum()):.{p}f}, mean '+(f'{m:+.{p}f}' if m else f'{0:.{p}f}').replace('-', '−')+f' {u}'
dn = ['2.5 m'] + [f'{d["OM4"]["depths"][i]:.0f} m' for i in (1, 2)]; ws = lambda c: d['OM4'][f'snap{c}'] != 0; wb = lambda c: wet[B[c]]
grid('14_bias_after_eight_years.png', 'After eight years: temperature error on one day', 'Model minus OM4 on 30 September 2022. Red is too warm, blue too cold. Includes eddies, which no model can place.', dn, lambda k, c: d[k][f'snap{c}']-d['OM4'][f'snap{c}'], ws, (2, .6, .12), 'Model minus OM4 (°C)', lambda k, c, z: err(z, ws(c), '°C', 3))
for tag, what, i in (('y8', 'the last year', 15), ('m8', 'all eight years', 16)):
    grid(f'{i}_bias_T_{tag}.png', f'Temperature bias, mean over {what}', 'Model minus OM4. Red is too warm, blue too cold.', BN, lambda k, c: av[k][f'{tag}_T_{B[c]}']-av['OM4'][f'{tag}_T_{B[c]}'], wb, (1, .3, .06), 'Model minus OM4 (°C)', lambda k, c, z: err(z, wb(c), '°C', 3 if c < 2 else 4))
    grid(f'{i}_bias_S_{tag}.png', f'Salinity bias, mean over {what}', 'Model minus OM4. Red is too salty, blue too fresh.', BN, lambda k, c: av[k][f'{tag}_S_{B[c]}']-av['OM4'][f'{tag}_S_{B[c]}'], wb, (.2, .04, .006), 'Model minus OM4 (psu)', lambda k, c, z: err(z, wb(c), 'psu', 4))
for i, v, what in ((17, 'T', 'temperature'), (18, 'S', 'salinity'), (19, 'KE', 'kinetic energy')):
    def st(k, c, z): a = (area*wb(c)*np.ones_like(z)); q = np.abs(np.log(np.maximum(z, 1e-12))) < np.log(2); return f'{100*(a*q).sum()/a.sum():.0f}% of the ocean within 2× of OM4'
    grid(f'{i}_ratio_{v}.png', f'Variability of {what}, compared with OM4', 'Model variance divided by OM4 variance. Red is too variable, blue too calm, white matches.', BN, lambda k, c: np.where(wb(c), d[k][f'var_{v}_{B[c]}']/np.maximum(d['OM4'][f'var_{v}_{B[c]}'], 1e-30), 1), wb, (10, 10, 10), 'Model / OM4', st, log=True)
w = wet['0-700']; f = plt.figure(figsize=(15, 4.9)); g = f.add_gridspec(2, 3, height_ratios=[1, .07], left=.01, right=.99, top=.7, bottom=.15, hspace=.22, wspace=.03)
for c, (k, n, _) in enumerate(ME): z = e[k]['trend_0-700']-e['OM4']['trend_0-700']; ax, h = mp(f, g[0, c], z, w, cm, vmin=-10, vmax=10); ax.set_title(n, fontsize=12.5, fontweight='bold', pad=6); s = err(z, w, 'W/m²', 2); print('20', k, s); ax.text(.5, -.03, s, transform=ax.transAxes, ha='center', va='top', fontsize=11)
cb = f.colorbar(h, cax=f.add_subplot(g[1, 1]), orientation='horizontal', extend='both'); cb.set_label('Heat gain, model minus OM4 (W/m²)', fontsize=10.5); cb.set_ticks([-10, -5, 0, 5, 10]); cb.outline.set_visible(False)
head(f, 'Error in where the upper ocean warmed', 'Trend of heat content above 700 m, model minus OM4. Red gains too much heat, blue too little.'+NOTE); f.savefig(D/'20_bias_warming.png', facecolor='w'); plt.close(f)
