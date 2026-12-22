"""Which deseasonalization reproduces the published Samudra 2 (1 deg) table? (2026-12-16)
ref  = both series minus the 1975-2013 OM4 climatology (paper_metrics.py); own = each series minus ITS OWN 73-phase climatology over the test run.
Prints 3 layers (0-700/700-2000/2000+ m) per metric; published values: results of the paper's temporal-variance table and text."""
import sys, json, numpy as np; from multiprocessing import Pool
names = sys.argv[1:]; sys.argv = sys.argv[:1]
import paper_metrics as P; s = P.s; R = s.runs_default(); B = list(P.B); PH = s.PH.astype(int)
def own(x):
    c = np.stack([x[PH == p].mean(0) for p in range(73)]); return x-c[PH]
def load(n):
    src, cache = R[n]; o = {}
    for v, c0 in (('T', 38), ('S', 57)):
        M = {b: np.zeros((P.NT, 180, 360), 'f4') for b in B}
        for k in range(19):
            x = s.field(src, cache, c0+k)
            for b in B:
                if P.WT[b][k].any(): M[b] += (x*P.WT[b][k]).astype('f4')
        for b in B: M[b] /= np.maximum(P.WT[b].sum(0), 1e-9).astype('f4')
        o[v] = M
    return o
T = None
def work(n):
    o = load(n); r = {}
    for v in 'TS':
        for b in B:
            W2 = P.WT[b].sum(0); w = (W2 > 0)*P.area; w = w/w.sum(); vw = W2*P.area/(W2*P.area).sum()
            for mode in ('ref', 'own'):
                X, Y = (o[v][b], T[v][b]) if mode == 'ref' else (own(o[v][b]), own(T[v][b]))
                a, m = P.det((Y*vw).sum((1, 2), dtype='f8')), P.det((X*vw).sum((1, 2), dtype='f8')); q = r.setdefault(mode, {}); put = lambda k, z: q.setdefault(f'{v}_{k}', []).append(float(z))
                put('r2', 1-((a-m)**2).sum()/(a**2).sum())
                E = X-Y; put('direct', (np.sqrt((E**2).mean(0))*w).sum()); put('detr', (np.sqrt((P.det(E)**2).mean(0))*w).sum())
                vx, vy = X.var(0, dtype='f8'), Y.var(0, dtype='f8'); cx, cy = vx-(vx*w).sum(), vy-(vy*w).sum(); put('varcorr', (cx*cy*w).sum()/np.sqrt((cx**2*w).sum()*(cy**2*w).sum())); put('varrmse', np.sqrt(((vx-vy)**2*w).sum()))
    return n, r
if __name__ == '__main__':
    T = load('OM4'); out = P.C/'results/paper_metrics_own_climatology.json'; res = json.loads(out.read_text()) if out.exists() else {}
    with Pool(min(4, len(names))) as p:
        for n, r in p.imap_unordered(work, names):
            res[n] = r
            for mode in r: print(n, mode, {k: [float(f'{z:.3g}') for z in v] for k, v in r[mode].items()}, flush=True)
    out.write_text(json.dumps(res, indent=1))
