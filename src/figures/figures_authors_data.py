"""Data for the figures that mirror the Samudra 2 paper (Figs 4-10, 18) from saved 2014-22 runs (2026-12-16). usage: figures_authors_data.py NAME ...
-> figures_authors/cache/NAME.npz. T/S variance: each run minus its OWN 73-phase climatology (the paper's Table 1 wording); KE: variance of the layer mean of
0.5(u^2+v^2) with full velocities (paper Eq. 13); series keep the seasonal cycle and are linearly detrended at plotting; spectra: mean of snapshot spectra, plane removed, 2-D Hann."""
import sys, numpy as np; from multiprocessing import Pool
names = sys.argv[1:]; sys.argv = sys.argv[:1]
import paper_metrics as P; s = P.s; R = s.runs_default(); B = list(P.B); PH = s.PH.astype(int); NT = P.NT
T0 = s.REF['t0']; times = s.REF['meta']['times'][T0:T0+NT]; IS = times.index('2022-09-30'); Z = P.top+P.nom/2
KL = [int(np.argmin(abs(Z-d))) for d in (2.5, 700, 2000)]
REG = {'Gulf Stream': P.box(300, 320, 25, 45), 'Kuroshio': P.box(150, 170, 25, 45), 'Agulhas': P.box(40, 60, -50, -30), 'Malvinas': P.box(311, 331, -51, -31), 'Nino 3.4': P.box(190, 240, -5, 5), 'Tropical Pacific': P.box(130, 290, -30, 30)}
own = lambda x: x-np.stack([x[PH == p].mean(0) for p in range(73)])[PH]
def iso(q):
    H, W = q.shape[1:]; y, z = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij'); A = np.stack((y.ravel(), z.ravel(), np.ones(H*W)), 1)
    f = q.reshape(NT, -1); f = (f-(A@(np.linalg.pinv(A)@f.T)).T).reshape(q.shape); win = np.outer(np.hanning(H), np.hanning(W)); p = (np.abs(np.fft.fft2(f*win, norm='forward'))**2).mean(0)/(win**2).mean()
    k = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None]); n = min(H, W)//4 if min(H, W) >= 20 else 5; e = np.linspace(0, .5, n+1); i = np.digitize(k.ravel(), e)-1
    return .5*(e[1:]+e[:-1]), np.array([p.ravel()[i == j].mean() if (i == j).any() else np.nan for j in range(n)])
def work(n):
    src, cache = R[n]; F = lambda c: s.field(src, cache, c); C = lambda c: np.asarray(s.REF['clim'][c], dtype='f4')[PH]*s.mask[c]; o = {}
    for v, c0 in (('T', 38), ('S', 57)):
        M = {b: np.zeros((NT, 180, 360), 'f4') for b in B}
        for k in range(19):
            x = F(c0+k)
            if v == 'T' and k in KL: o[f'snap{KL.index(k)}'] = x[IS]
            for b in B:
                if P.WT[b][k].any(): M[b] += (x*P.WT[b][k]).astype('f4')
        for b in B:
            W = P.WT[b].sum(0); m = M[b]/np.maximum(W, 1e-9).astype('f4'); o[f'ser_{v}_{b}'] = (m*(W*P.area)).sum((1, 2), dtype='f8')/(W*P.area).sum()+P.CL[v][b]; o[f'var_{v}_{b}'] = own(m).var(0, dtype='f8').astype('f4')
    KE = {b: np.zeros((NT, 180, 360), 'f4') for b in B}
    for k in range(19):
        e = .5*((F(k)+C(k))**2+(F(19+k)+C(19+k))**2)
        for b in B:
            if P.WT[b][k].any(): KE[b] += (e*P.WT[b][k]).astype('f4')
    for b in B: o[f'var_KE_{b}'] = (KE[b]/np.maximum(P.WT[b].sum(0), 1e-9)).var(0, dtype='f8').astype('f4')
    sst, u, v = F(38), F(0), F(19); i, j = P.REG['nino34']; w = (P.area*s.mask[38])[np.ix_(j, i)]; o['nino'] = np.convolve((sst[:, j][:, :, i]*w).sum((1, 2))/w.sum(), np.ones(30)/30, 'valid')
    for r, (i, j) in REG.items(): k, a = iso(u[:, j][:, :, i]); _, b = iso(v[:, j][:, :, i]); o[f'k_{r}'], o[f'ske_{r}'] = k, .5*(a+b); o[f'sst_{r}'] = iso(sst[:, j][:, :, i])[1]
    np.savez(P.C/f'figures_authors/cache/{n}.npz', times=np.array(times), depths=Z[KL], **o); return n
if __name__ == '__main__':
    with Pool(min(5, len(names))) as p:
        for n in p.imap_unordered(work, names): print('DONE', n, flush=True)
