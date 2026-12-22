"""Does counting land as zero error, with a smooth own seasonal cycle, give the published RMSEs of the authors' own 1-deg rollout? (2026-12-16)"""
import sys, numpy as np; sys.argv = sys.argv[:1]
import check_paper_definitions as c; P = c.P; X, Y = c.load('v2paper')['T'], c.load('OM4')['T']; t = np.arange(P.NT)*2*np.pi/73
H = lambda n: np.stack([np.ones(P.NT)]+[f(k*t) for k in range(1, n+1) for f in (np.sin, np.cos)], 1).astype('f4')
def har(x, n): A = H(n); q = np.linalg.pinv(A); return x-np.tensordot(A, np.tensordot(q, x, 1), 1).astype('f4')
for b in c.B:
    wet = (P.WT[b].sum(0) > 0); w = wet*P.area; f = w.sum()/P.area.sum()
    for nm, fn in (('phase', c.own), ('harm2', lambda x: har(x, 2)), ('harm1', lambda x: har(x, 1))):
        E = fn(X[b])-fn(Y[b]); d, r = [(np.sqrt((e**2).mean(0))*w).sum()/w.sum() for e in (E, P.det(E))]; print(b, nm, f'ocean share {f:.3f} | ocean only: direct {d:.4g} detr {r:.4g} | land as zero: direct {d*f:.4g} detr {r*f:.4g}', flush=True)
