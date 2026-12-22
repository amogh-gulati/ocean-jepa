"""Five-day jitter by spatial scale (2026-12-17). Each five-day anomaly map is split with a land-aware Gaussian filter into large (> ~20 deg), middle (~5-20 deg) and small (< ~5 deg) scales.
Jitter = area-weighted RMS of the second time difference x[t+1]-2x[t]+x[t-1] (removes trends and seasons), reported as model / OM4. Also the same for the global mean.
usage: jitter_scales.py -> results/jitter_scales.json"""
import sys; sys.argv = sys.argv[:1]
import json, numpy as np, paper_metrics as P; from scipy.ndimage import gaussian_filter; from multiprocessing import Pool
s = P.s; R = s.runs_default(); NAMES = ['OM4', 'v2paper', 'J2R3_s15', 'J2R3FLW512_s15', 'HEAT2FLW512_VJ2_s15']; NAMES = [n for n in NAMES if n in R]
CH = {'SST': 38, 'SSS': 57, 'T 300 m': 38+int(np.argmin(abs(P.top+P.nom/2-300)))}
def sm(x, m, sig):   # land-aware smoothing, periodic in longitude; sig in grid cells (1 deg)
    k = dict(sigma=(0, sig, sig), mode=('nearest', 'nearest', 'wrap'), truncate=3.0); return gaussian_filter(x*m, **k)/np.maximum(gaussian_filter(np.broadcast_to(m, x.shape).astype('f4'), **k), 1e-3)
def work(a):
    n, ch = a; c = CH[ch]; m = (s.mask[c] > 0).astype('f4'); x = s.field(*R[n], c).astype('f4')*m; w = (P.area*m)[None]
    L = sm(x, m, 8.0)*m; M = sm(x, m, 2.0)*m; B = {'large': L, 'middle': M-L, 'small': x-M, 'all': x}
    d2 = lambda y: y[2:]-2*y[1:-1]+y[:-2]; o = {k: float(np.sqrt((d2(v)**2*w).sum()/(w.sum()*(len(v)-2)))) for k, v in B.items()}
    g = (x*w).sum((1, 2))/w.sum(); o['global mean'] = float(np.std(d2(g))); o['spread'] = {k: float(np.sqrt(((v-v.mean(0))**2*w).sum()/(w.sum()*len(v)))) for k, v in B.items()}; return n, ch, o
if __name__ == '__main__':
    with Pool(8) as p: r = list(p.imap_unordered(work, [(n, ch) for ch in CH for n in NAMES]))
    J = {}; [J.setdefault(ch, {}).__setitem__(n, o) for n, ch, o in r]; (P.C/'results/jitter_scales.json').write_text(json.dumps(J, indent=1))
    for ch in CH:
        print(f'== {ch}: five-day jitter relative to OM4 (1 = same as OM4)')
        print(f'{"":22s}' + ''.join(f'{k:>13s}' for k in ('large >20°', 'middle 5-20°', 'small <5°', 'all', 'global mean')))
        for n in NAMES[1:]: print(f'{n:22s}' + ''.join(f'{J[ch][n][k]/J[ch]["OM4"][k]:13.2f}' for k in ('large', 'middle', 'small', 'all', 'global mean')))
        print(f'{"spread (std) / OM4":22s}', {n: [round(J[ch][n]['spread'][k]/J[ch]['OM4']['spread'][k], 2) for k in ('large', 'middle', 'small')] for n in NAMES[1:]})
