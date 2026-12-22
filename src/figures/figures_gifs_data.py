"""Fields for the GIFs and new maps (2026-12-16): per run -> figures_authors_r2/cache/gif_NAME.npz. usage: figures_gifs_data.py NAME ...
sst: SST anomaly (K) every 5 d; spd: surface speed (m/s, full velocities); s_deep/t_deep: layer-mean anomaly below 2000 m; maps of detrended RMSE per cell, and the 2014-22 trend of 0-700 m and 0-2000 m heat (W/m2)."""
import sys, numpy as np; from multiprocessing import Pool
names = sys.argv[1:]; sys.argv = sys.argv[:1]
import paper_metrics as P; s = P.s; R = s.runs_default(); PH = s.PH.astype(int); NT = P.NT; OUT = P.C/'figures_authors_r2/cache'
T0 = s.REF['t0']; times = s.REF['meta']['times'][T0:T0+NT]; tt = (np.arange(NT)-np.arange(NT).mean()).astype('f4')
det = lambda x: x-x.mean(0)-tt[:, None, None]*(np.tensordot(tt, x-x.mean(0), (0, 0))/(tt@tt))
def layer(n, c0, b):
    W = P.WT[b].sum(0); m = np.zeros((NT, 180, 360), 'f4')
    for k in range(19):
        if P.WT[b][k].any(): m += (s.field(*R[n], c0+k)*P.WT[b][k]).astype('f4')
    return m/np.maximum(W, 1e-9).astype('f4')
def work(n):
    F = lambda c: s.field(*R[n], c); C = lambda c: np.asarray(s.REF['clim'][c], dtype='f4')[PH]*s.mask[c]; o = {}
    o['sst'] = F(38).astype('f2'); o['spd'] = np.hypot(F(0)+C(0), F(19)+C(19)).astype('f2')
    for v, c0 in (('T', 38), ('S', 57)):
        for b in P.B:
            m = layer(n, c0, b)
            if b == '2000+': o[f'{v}_deep'] = m
            if n != 'OM4': o[f'rmse_{v}_{b}'] = np.sqrt((det(m-layer('OM4', c0, b))**2).mean(0))
            if v == 'T': o[f'trend_{b}'] = (np.tensordot(tt, m, (0, 0))/(tt@tt)*1025*3850*P.WT[b].sum(0)/(5*86400)).astype('f4')
    np.savez(OUT/f'gif_{n}.npz', times=np.array(times), **o); return n, {k: v.shape for k, v in o.items()}
if __name__ == '__main__':
    with Pool(4) as p:
        for r in p.imap_unordered(work, names): print('DONE', r, flush=True)
