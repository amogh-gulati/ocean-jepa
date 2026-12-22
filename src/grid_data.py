"""Area mean of every channel (anomaly, physical units) for the 8-yr runs (2026-12-17) -> results/century/eight_NAME.npz. usage: grid_data.py NAME ..."""
import sys; names = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, paper_metrics as P; from multiprocessing import Pool; s = P.s; R = s.runs_default()
lat = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None]
def work(n):
    M = np.zeros((P.NT, 77))
    for c in range(77): w = (s.mask[c] > 0)*lat; M[:, c] = (s.field(*R[n], c)*w).sum((1, 2), dtype='f8')/w.sum()
    np.savez(P.C/f'results/century/eight_{n}.npz', M=M); return n
if __name__ == '__main__':
    with Pool(5) as p: [print('DONE', n, flush=True) for n in p.imap_unordered(work, names)]
