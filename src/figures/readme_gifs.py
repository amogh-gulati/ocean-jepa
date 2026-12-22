"""README animations: OM4 (truth), JEPA + sampling decoder, Samudra 2 (authors' rollout). One free run from Oct 2014, every 5-day map.
usage: readme_gifs.py CACHE_DIR GEOMETRY_NPZ OUT_DIR gulf|nino     (CACHE_DIR holds gif_NAME.npz from figures_gifs_data.py)"""
import sys, io, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from PIL import Image; from pathlib import Path
D, G, O, which = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
RUNS = [('OM4', 'OM4 (truth)'), ('J2R3FLW512_s15', 'JEPA (ours)'), ('v2paper', 'Samudra 2')]; BG = '#0d1117'
wet = G['mask'][0] > 0; lat = np.arange(180)-89.5; lon = np.arange(360)+.5                       # 1-degree cell centres, south to north, 0-360 E
cfg = dict(gulf=dict(v='spd', box=(280, 330, 25, 50), fr=range(525, 598), cm='magma', lim=(0, .7), size=(10.4, 2.75), lab='surface current speed (m/s)', ms=110),
           nino=dict(v='sst', box=(120, 290, -30, 30), fr=range(0, 598, 6), cm='RdBu_r', lim=(-3, 3), size=(10.4, 2.05), lab='surface temperature anomaly (°C)', ms=110))[which]
x0, x1, y0, y1 = cfg['box']; Y = (lat > y0) & (lat < y1); X = (lon > x0) & (lon < x1); w = wet[np.ix_(Y, X)]
F = {}; 
for n, _ in RUNS:
    z = np.load(D/f'gif_{n}.npz'); a = z[cfg['v']][:, Y][:, :, X].astype('f4'); a[:, ~w] = np.nan; F[n] = a; times = [str(t)[:10] for t in z['times']]
plt.rcParams.update({'text.color': '#e6edf3', 'font.size': 11}); cm = plt.get_cmap(cfg['cm']).copy(); cm.set_bad('#30363d'); frames = []
fig, ax = plt.subplots(1, 3, figsize=cfg['size'], dpi=96, facecolor=BG); fig.subplots_adjust(left=.008, right=.992, top=.80, bottom=.20, wspace=.03)
im = []
for i, (n, t) in enumerate(RUNS):
    im.append(ax[i].imshow(F[n][0], origin='lower', extent=(x0, x1, y0, y1), aspect='auto', cmap=cm, vmin=cfg['lim'][0], vmax=cfg['lim'][1], interpolation='nearest')); ax[i].set_title(t, fontsize=12, color='#e6edf3', pad=4); ax[i].axis('off')
cax = fig.add_axes([.40, .125, .22, .04]); cb = fig.colorbar(im[0], cax=cax, orientation='horizontal'); cb.outline.set_visible(False); cax.tick_params(colors='#9da7b3', labelsize=8, length=0, pad=2)
fig.text(.99, .06, cfg['lab'], ha='right', fontsize=9, color='#9da7b3'); stamp = fig.text(.01, .06, '', fontsize=10)
for k in cfg['fr']:
    for i, (n, _) in enumerate(RUNS): im[i].set_data(F[n][k])
    stamp.set_text(f'{times[k]}   {(k+1)*5/365.25:.1f} years since the last look at the truth'); b = io.BytesIO(); fig.savefig(b, facecolor=BG); frames.append(Image.open(b).convert('RGB'))
pal = Image.fromarray(np.concatenate([np.asarray(frames[j]) for j in (0, len(frames)//2, -1)])).quantize(255, dither=0)
P = [f.quantize(palette=pal, dither=0) for f in frames]; P[0].save(O/f'{which}.gif', save_all=True, append_images=P[1:], duration=cfg['ms'], loop=0, optimize=True)
frames[-1].save(sys.argv[5]) if len(sys.argv) > 5 else None; print(which, len(frames), frames[0].size, round((O/f'{which}.gif').stat().st_size/1e6, 2), 'MB')
