"""GIFs (all models side by side, one shared colour scale, native 1-degree cells) from figures_authors_r2/cache/gif_*.npz. 2026-12-16 -> figures_authors_r4/*.gif (same 24.5M sampling decoder on both bases; env VJ = the V-JEPA run)
usage: figures_gifs_plot.py [sst speed deep zoom]"""
import os, sys, numpy as np, matplotlib, cmocean, cartopy.crs as ccrs; from pathlib import Path; from PIL import Image, ImageDraw, ImageFont; from datetime import date
C = Path(__file__).resolve().parents[1]; D = C/'figures_authors_r4'; geo = np.load(C/'cache/geometry.npz'); mask = geo['mask']; lat, lon = np.asarray(geo['lat']).ravel(), np.asarray(geo['lon']).ravel()
M = [('OM4', 'OM4 (truth)'), ('v2paper', 'Samudra 2 (authors’ run)'), ('J2R3FLW512_s15', 'JEPA'), (os.environ.get('VJ', 'HEAT2FLW512_VJ2_s15'), os.environ.get('VJN', 'V-JEPA + heat painting'))]
M = [m for m in M if m[0] != 'none']   # VJ=none: without V-JEPA
d = {k: np.load(D/f'cache/gif_{k}.npz') for k, _ in M}; T = d['OM4']['times'].astype(str); PH = (np.array([date.fromisoformat(t).timetuple().tm_yday for t in T])-1)//5; PH = np.minimum(PH, 72)
FP = Path(matplotlib.get_data_path())/'fonts/ttf'; fnt = lambda z, b=False: ImageFont.truetype(str(FP/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')), z); NL = 25; G = 16   # palette: 0..G-1 greys (0 white), G land, then NL colours
def palette(cm): return np.concatenate([np.stack([np.linspace(255, 25, G)]*3, 1), [[168]*3], cm((np.arange(NL)+.5)/NL)[:, :3]*255]).round().astype('u1')
def q(z, lo, hi): return (np.clip((z-lo)/(hi-lo)*NL, 0, NL-1)).astype('u1')+G+1
class Canvas:
    def __init__(s, w, h): s.a = np.zeros((h, w), 'u1')
    def text(s, xy, t, f, g=1., anchor='la'):
        im = Image.new('L', s.a.shape[::-1], 0); ImageDraw.Draw(im).text(xy, t, 255, font=f, anchor=anchor); z = np.rint(np.asarray(im)/255*g*(G-1)).astype('u1'); s.a = np.where(z > 0, z, s.a)
def robinson(w):
    P = ccrs.Robinson(central_longitude=200); (x0, x1), (y0, y1) = P.x_limits, P.y_limits; h = round(w*(y1-y0)/(x1-x0)); X, Y = np.meshgrid(np.linspace(x0, x1, w), np.linspace(y1, y0, h)); L = ccrs.PlateCarree().transform_points(P, X, Y); lo, la = L[..., 0], L[..., 1]
    ok = np.isfinite(lo) & np.isfinite(la); B = P.transform_points(ccrs.PlateCarree(), np.where(ok, lo, 0), np.where(ok, la, 0)); ok &= np.hypot(B[..., 0]-X, B[..., 1]-Y) < 3*(x1-x0)/w; ok &= np.abs(la) <= 90
    return np.searchsorted((lat[1:]+lat[:-1])/2, np.where(ok, la, 0)), np.floor(np.where(ok, lo, 0) % 360).astype(int) % 360, ok
def bar(c, x, y, w, lo, hi, unit, ticks):
    c.a[y:y+18, x:x+w] = (np.arange(w)*NL//w).astype('u1')+G+1
    for t in ticks: c.text((x+(t-lo)/(hi-lo)*w, y+25), f'{t:g}'.replace('-', '−'), fnt(15), .8, 'ma')
    c.text((x+w/2, y+50), unit, fnt(15), .8, 'ma')
def save(name, frames, pal, ms):
    im = [Image.fromarray(f, 'P') for f in frames]; [i.putpalette(pal.ravel().tolist()) for i in im]; im[0].save(D/name, save_all=True, append_images=im[1:], duration=ms, loop=0, optimize=False, disposal=1)
    Image.fromarray(pal[frames[len(frames)//2]]).save(D/f'cache/{name[:-4]}_mid.png'); print(name, len(frames), frames[0].shape, round((D/name).stat().st_size/1e6, 1), 'MB', flush=True)
def globe(name, title, sub, get, wet, lo, hi, cm, unit, ticks, fr, ms, W=600):
    iy, ix, ok = robinson(W); H = iy.shape[0]; px, py, X0, Y0 = W+18, H+42, 14, 84; c = Canvas(X0*2+2*px+(330 if len(M) == 4 else -18), Y0+2*py+4); c.text((X0, 10), title, fnt(25, True)); c.text((X0, 47), sub, fnt(15), .65); pos = []
    for n, (k, nm) in enumerate(M): x, y = X0+(n % 2)*px, Y0+(n//2)*py; c.text((x+W/2, y), nm, fnt(17, True), 1, 'ma'); pos.append((x, y+26))
    x, y, W3 = (X0+2*px, Y0+py-170, 330) if len(M) == 4 else (X0+px+100, Y0+py, W-200); bar(c, x+20, y+170, W3-40, lo, hi, unit, ticks); w2 = wet[iy, ix] & ok; F = [get(k) for k, _ in M]; out = []
    for t in fr:
        g = Canvas(1, 1); g.a = c.a.copy(); g.text((x+W3/2, y+85), date.fromisoformat(T[t]).strftime('%-d %B %Y'), fnt(26, True), 1, 'ma')
        for f, (a, b) in zip(F, pos): z = np.where(w2, q(f[t][iy, ix], lo, hi), G); s = g.a[b:b+H, a:a+W]; s[ok] = z[ok]
        out.append(g.a)
    save(name, out, palette(cm), ms)
want = sys.argv[1:] or ['sst', 'speed', 'deep', 'zoom']; Y22 = [i for i, t in enumerate(T) if t[:4] == '2022']; cyc = lambda x: x-np.stack([x[PH == p].mean(0) if (PH == p).any() else 0*x[0] for p in range(73)])[PH]
if 'sst' in want: globe('gif1_sst_anomaly.gif', 'Sea surface temperature anomaly, eight years of free running', 'Difference from the 1975–2013 seasonal cycle, one frame a month. All models start on the same date and see the same winds and heat flux.', lambda k: d[k]['sst'].astype('f4'), mask[38] > 0, -2, 2, cmocean.cm.balance, '°C', (-2, -1, 0, 1, 2), range(0, 598, 6), 140)
if 'speed' in want: globe('gif2_surface_speed.gif', 'Surface current speed in year eight', 'Every five days through 2022, with no ocean data fed in since October 2014, only winds and heat flux.', lambda k: d[k]['spd'].astype('f4'), mask[0] > 0, 0, .5, cmocean.cm.ice, 'm/s', (0, .1, .2, .3, .4, .5), Y22, 110)
if 'deep' in want: globe('gif3_deep_salinity.gif', 'Deep salinity, below 2,000 m: OM4 barely moves, Samudra 2 flickers everywhere', 'Layer mean, each run minus its own 2014–22 seasonal cycle, every five days through 2022.', lambda k: cyc(d[k]['S_deep']), np.abs(d['OM4']['S_deep']).max(0) > 0, -.01, .01, cmocean.cm.balance, 'psu', (-.01, -.005, 0, .005, .01), Y22, 110)
if 'zoom' in want:
    R = [('Gulf Stream', 280, 25), ('Kuroshio', 125, 20), ('Agulhas', 10, -50)]; NX, NY, S = 50, 25, 5; px, py, X0, Y0 = NX*S+12, NY*S+10, 130, 112; lo, hi = 0, .6; c = Canvas(X0+len(M)*px+6, Y0+3*py+78); c.text((14, 10), 'Three strong currents in year eight: surface speed', fnt(25, True)); c.text((14, 47), 'Every five days through 2022. Each square is one 1° cell.', fnt(15), .65)
    for n, (_, nm) in enumerate(M): a, b = (nm.split(' (') + [''])[:2] if '(' in nm else (nm.split(' + ')+[''])[:2]; c.text((X0+n*px+NX*S/2, 72), a if '(' in nm or not b else a+' +', fnt(15, True), 1, 'ma'); c.text((X0+n*px+NX*S/2, 91), ('('+b) if '(' in nm else b, fnt(15, True), 1, 'ma')
    for r, (nm, _, _) in enumerate(R): c.text((14, Y0+r*py+NY*S/2), nm, fnt(15, True), 1, 'lm')
    bar(c, int(X0+(len(M)-1.5)*px), Y0+3*py+4, int(1.5*px)-30, lo, hi, 'm/s', (0, .2, .4, .6)); F = [d[k]['spd'].astype('f4') for k, _ in M]; w = mask[0] > 0; out = []
    for t in Y22:
        g = Canvas(1, 1); g.a = c.a.copy(); g.text((X0, Y0+3*py+18), date.fromisoformat(T[t]).strftime('%-d %B %Y'), fnt(28, True))
        for n, f in enumerate(F):
            for r, (_, x0, y0) in enumerate(R): i, j = np.arange(y0+90, y0+90+NY)[::-1], np.arange(x0, x0+NX) % 360; z = np.where(w[np.ix_(i, j)], q(f[t][np.ix_(i, j)], lo, hi), G); g.a[Y0+r*py:Y0+r*py+NY*S, X0+n*px:X0+n*px+NX*S] = z.repeat(S, 0).repeat(S, 1)
        out.append(g.a)
    save('gif4_currents_zoom.gif', out, palette(cmocean.cm.ice), 110)
