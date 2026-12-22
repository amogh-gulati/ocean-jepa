"""Temperature and salinity variance maps in the replay_buffer/figure_sets style (cmocean thermal, log scale, coastlines), for the models in the talk.
Same cached variances as figures_authors_plot_r4.py: all five-day means Oct 2014 - Dec 2022, each run minus its own seasonal cycle. Colour limits: OM4's 2nd-98th percentile per depth, shared by all rows."""
from pathlib import Path
src = Path(__file__).with_name('figures_authors_plot_r4.py').read_text(); __file__ = str(Path(__file__).with_name('figures_authors_plot_r4.py'))
exec(compile(src[:src.index("\nmaps('1_")], 'r4_setup', 'exec'))
import cartopy.feature as cf
from matplotlib.patches import PathPatch
CM = cmocean.cm.thermal.copy()
def mp(f, gs, z, w, cm, **k):
    ax = f.add_subplot(gs, projection=ccrs.Robinson(central_longitude=200)); ax.set_global(); ax.set_facecolor('w'); ax.spines['geo'].set_linewidth(.7)
    h = ax.pcolormesh(lon, lat, np.where(w & (z > 0), z, np.nan), transform=ccrs.PlateCarree(), cmap=cm, rasterized=True, **k)
    ax.add_feature(cf.LAND, facecolor='#d2d2d2', zorder=2); ax.coastlines(linewidth=.45, zorder=3); return ax, h
def lims(key): return [tuple(np.percentile(d['OM4'][f'{key}_{b}'][wet[b] & (d['OM4'][f'{key}_{b}'] > 0)], [2, 98])) for b in B]
for name, key, what, unit in (('12_temperature_variance_dark.png', 'var_T', 'temperature', 'Variance (°C²), log scale'), ('13_salinity_variance_dark.png', 'var_S', 'salinity', 'Variance (psu²), log scale')):
    L = lims(key); print(name, L)
    maps(name, key, f'{what.capitalize()} variability over eight years', f'Variance over time of layer-mean {what}, each run minus its own seasonal cycle. White ocean is shallower than the layer.'+NOTE, L, CM, unit, log=True)
    for k, n, _ in MM[1:]: print(n, [round(float(corr(d[k][f'{key}_{b}'].astype('f8'), d['OM4'][f'{key}_{b}'].astype('f8'), area*wet[b])), 3) for b in B], 'typical (median) / OM4', [round(float(np.median(d[k][f'{key}_{b}'][wet[b]])/np.median(d['OM4'][f'{key}_{b}'][wet[b]])), 2) for b in B])
