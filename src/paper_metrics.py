"""Samudra 2 paper long-rollout diagnostics at 1 degree for all saved 2014-22 runs (2026-12-16). Definitions: paper App. A.4-A.6.
Anomalies from the 1975-2013 pentad climatology. Depth layers 0-700 / 700-2000 / 2000+ m (fractional overlap). Per run:
 r2seas_*       the same with OM4's seasonal cycle added back to both series
 r2_T, r2_S     R2 of the linearly detrended global-mean series per layer (paper: v2 T 0.87 / -1.60 / -16.14)
 var_T/S/KE     area-weighted correlation, RMSE and total ratio of temporal-variance maps of the layer mean; rmse_T/S = mean per-cell detrended RMSE; direct = not detrended
 nino           Nino 3.4 (150-day mean) R2, RMSE (paper: v2 0.93, 0.222)
 noise          high-frequency variance (series minus 6-step mean) of the layer-mean T, model / OM4 (imprinting makes this large)
 imprint        mean |pattern correlation| of T' with u' at ~3100 m (OM4 itself is listed), and end-of-run T' correlation with OM4 there
 spec           SST and surface-KE power at wavelengths < 5 deg, model / OM4, mean of the paper's 4 western-boundary boxes (snapshot spectra, 2-D Hann)
usage: paper_metrics.py [NAME ...] -> results/paper_metrics.json"""
import sys, json, numpy as np
from pathlib import Path
from multiprocessing import Pool
C = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(C/'scripts')); want = sys.argv[1:]; sys.argv = sys.argv[:1]
import stats_v2split as s
geo, NT = s.geo, s.NT; area = np.asarray(geo['area'], dtype='f8'); lat, lon = np.asarray(geo['lat']).ravel(), np.asarray(geo['lon']).ravel() % 360
dz = np.asarray(geo['dz'], dtype='f8'); dz = dz if dz.ndim == 3 else np.broadcast_to(dz.reshape(19, 1, 1), (19, 180, 360)); nom = dz.reshape(19, -1).max(1); top = np.r_[0, np.cumsum(nom)[:-1]]
B = {'0-700': (0, 700), '700-2000': (700, 2000), '2000+': (2000, 9999)}
WT = {b: np.stack([s.mask[38+k]*dz[k]*max(0, min(top[k]+nom[k], hi)-max(top[k], lo))/nom[k] for k in range(19)]) for b, (lo, hi) in B.items()}
box = lambda a, b, c, d: ((lon >= a) & (lon <= b), (lat >= c) & (lat <= d))
REG = {'gulf': box(300, 320, 25, 45), 'kuro': box(150, 170, 25, 45), 'agul': box(40, 60, -50, -30), 'malv': box(311, 331, -51, -31), 'nino34': box(190, 240, -5, 5), 'tpac': box(130, 290, -30, 30)}
tt = np.arange(NT)-np.arange(NT).mean(); det = lambda x: x-x.mean(0)-tt.reshape(-1, *[1]*(x.ndim-1))*np.tensordot(tt, x, 1)/(tt@tt)
CL = {v: {b: np.array([(np.asarray(s.REF['clim'][c0:c0+19, p], dtype='f8')*WT[b]*area).sum()/(WT[b]*area).sum() for p in range(73)])[s.PH.astype(int)] for b in B} for v, c0 in (('T', 38), ('S', 57))}
K31 = int(np.argmin(np.abs(top+nom/2-3100)))
def run(a):
    name, (src, cache) = a; F = lambda c: s.field(src, cache, c); o = {}
    for v, c0 in (('T', 38), ('S', 57)):
        M = {b: np.zeros((NT, 180, 360), 'f4') for b in B}
        for k in range(19):
            x = F(c0+k)
            for b in B:
                if WT[b][k].any(): M[b] += (x*WT[b][k]).astype('f4')
        for b in B: M[b] /= np.maximum(WT[b].sum(0), 1e-9).astype('f4')
        o[v] = {b: (M[b]*(WT[b].sum(0)*area)).sum((1, 2), dtype='f8')/(WT[b].sum(0)*area).sum() for b in B}; o[v+'map'] = M
    KE = {b: np.zeros((NT, 180, 360), 'f4') for b in B}
    for k in range(19):
        e = .5*(F(k)**2+F(19+k)**2)
        for b in B:
            if WT[b][k].any(): KE[b] += (e*WT[b][k]).astype('f4')
    o['KEvar'] = {b: (KE[b]/np.maximum(WT[b].sum(0), 1e-9)).var(0) for b in B}
    sst, u, v = F(38), F(0), F(19); i, j = REG['nino34']; w = (area*s.mask[38])[np.ix_(j, i)]
    n = (sst[:, j][:, :, i]*w).sum((1, 2))/w.sum(); o['nino'] = np.convolve(n, np.ones(30)/30, 'valid')
    sp = {}
    for r in ('gulf', 'kuro', 'agul', 'malv'):
        i, j = REG[r]
        def psd(x):
            q = x[:, j][:, :, i]; H, W = q.shape[1:]; y, z = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij'); A = np.stack((y.ravel(), z.ravel(), np.ones(H*W)), 1)
            f = q.reshape(NT, -1); f = (f-(A@(np.linalg.pinv(A)@f.T)).T).reshape(q.shape)*np.outer(np.hanning(H), np.hanning(W)); p = (np.abs(np.fft.fft2(f))**2).mean(0)
            k = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None]); return float(p[k > .2].sum())
        sp[r] = (psd(sst), psd(u)+psd(v))
    o['spec'] = sp; t31, u31 = F(38+K31), F(K31); w = area*s.mask[38+K31]; w = w/w.sum()
    def pc(a, b): a = a-(a*w).sum(); b = b-(b*w).sum(); return (a*b*w).sum()/np.sqrt((a*a*w).sum()*(b*b*w).sum()+1e-30)
    o['imp'] = float(np.mean([abs(pc(t31[q], u31[q])) for q in range(0, NT, 12)])); o['t31'] = t31[-18:].mean(0); o['pc'] = None
    return name, o
RUNS = {}
def run_name(n): return run((n, RUNS[n]))
def score(o, t):
    r = {}; dd = lambda x: det(np.asarray(x, 'f8'))
    for v in 'TS':
        for b in B:
            a, m = dd(t[v][b]), dd(o[v][b]); r[f'r2_{v}_{b}'] = 1-((a-m)**2).sum()/(a**2).sum(); sa, sm = dd(t[v][b]+CL[v][b]), dd(o[v][b]+CL[v][b]); r[f'r2seas_{v}_{b}'] = 1-((sa-sm)**2).sum()/(sa**2).sum()
            hf = lambda x: (x-np.convolve(x, np.ones(6)/6, 'same'))[6:-6].var()
            if v == 'T': r[f'noise_{b}'] = hf(m)/hf(a)
            w = (WT[b].sum(0) > 0)*area; X, Y = o[v+'map'][b], t[v+'map'][b]; vx, vy = X.var(0, dtype='f8'), Y.var(0, dtype='f8')
            for R, sel in {'glob': None, **REG}.items():
                W = w if sel is None else w*np.outer(sel[1], sel[0]); W = W/W.sum(); cx, cy = vx-(vx*W).sum(), vy-(vy*W).sum()
                r[f'varcorr_{v}_{b}_{R}'] = (cx*cy*W).sum()/np.sqrt((cx**2*W).sum()*(cy**2*W).sum()); r[f'varrmse_{v}_{b}_{R}'] = np.sqrt(((vx-vy)**2*W).sum()); r[f'varratio_{v}_{b}_{R}'] = (vx*W).sum()/(vy*W).sum()
            E = (X-Y).astype('f4'); W = w/w.sum(); r[f'direct_{v}_{b}'] = (np.sqrt((E**2).mean(0))*W).sum(); r[f'detrmse_{v}_{b}'] = (np.sqrt((det(E)**2).mean(0))*W).sum()
    for b in B:
        W = (WT[b].sum(0) > 0)*area; W = W/W.sum(); a, c = o['KEvar'][b], t['KEvar'][b]; ca, cc = a-(a*W).sum(), c-(c*W).sum(); r[f'varcorr_KE_{b}'] = (ca*cc*W).sum()/np.sqrt((ca**2*W).sum()*(cc**2*W).sum()); r[f'varratio_KE_{b}'] = (a*W).sum()/(c*W).sum()
    a, m = t['nino'], o['nino']; r['nino_r2'] = 1-((a-m)**2).sum()/((a-a.mean())**2).sum(); r['nino_rmse'] = np.sqrt(((a-m)**2).mean())
    for q, l in ((0, 'SST'), (1, 'KE')): r[f'spec_{l}_lt5deg'] = np.mean([o['spec'][k][q]/t['spec'][k][q] for k in t['spec']])
    w = area*s.mask[38+K31]; w = w/w.sum(); x, y = o['t31'], t['t31']; x, y = x-(x*w).sum(), y-(y*w).sum(); r['deepT3100_corr'] = (x*y*w).sum()/np.sqrt((x*x*w).sum()*(y*y*w).sum()); r['imprint_TU'] = o['imp']
    return {k: float(v) for k, v in r.items()}
if __name__ == '__main__':
    R = s.runs_default(); names = want or ['v2']; miss = [n for n in names if n not in R]; print('missing', miss, '| available', list(R) if miss else len(R), flush=True)
    out = C/'results/paper_metrics.json'; res = json.loads(out.read_text()) if out.exists() else {}; t = run(('OM4', R['OM4']))[1]; print('OM4 imprint', round(t['imp'], 3), 'levels', np.round(top+nom/2), flush=True)
    todo = [n for n in names if n not in miss]; RUNS.update(R)                     # global, inherited by the forked workers
    with Pool(min(4, len(todo))) as P:
        for n, o in P.imap_unordered(run_name, todo):
            res[n] = score(o, t); out.write_text(json.dumps(res, indent=1)); print('DONE', n, flush=True)
