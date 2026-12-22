"""Map errors (area-weighted RMSE of five-day maps vs OM4) by period, for the models in the new comparison (2026-12-17). usage: rmse_compare.py NAME ..."""
import sys; names = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, paper_metrics as P; from multiprocessing import Pool; s = P.s; R = s.runs_default(); NT = P.NT
Q = {'SST': [38], 'SSS': [57], 'SSH': [76], 'T0-700': [38+k for k in range(19) if P.WT['0-700'][k].any()], 'T700-2000': [38+k for k in range(19) if P.WT['700-2000'][k].any()], 'S0-700': [57+k for k in range(19) if P.WT['0-700'][k].any()], 'uv surf': [0, 19]}
PER = {'first 90 d': slice(0, 18), 'year 1': slice(0, 73), 'year 8': slice(NT-73, NT), 'all': slice(0, NT)}
def work(n):
    o = {}
    for q, cs in Q.items():
        num = np.zeros(NT); den = 0.
        for c in cs: w = P.area*(s.mask[c] > 0); e = s.field(*R[n], c)-s.field(*R['OM4'], c) if 'OM4' in R else s.field(*R[n], c)-s.truth(c); num += (e.astype('f8')**2*w).sum((1, 2)); den += w.sum()
        o[q] = {p: float(np.sqrt(num[sl].mean()/den)) for p, sl in PER.items()}
    return n, o
if __name__ == '__main__':
    with Pool(6) as p: r = dict(p.imap_unordered(work, names))
    for q in Q: print(q, {p: ' '.join(f'{r[n][q][p]:.4f}' for n in names) for p in PER})
    print('order', names)
