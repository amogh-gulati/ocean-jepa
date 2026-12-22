"""Time-mean layer T and S per run for bias maps (2026-12-17) -> figures_authors/cache/mean_NAME.npz: m8_ (all 598 pentads), y8_ (last 73). usage: figures_bias_data.py NAME ..."""
import sys; names = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np; from multiprocessing import Pool; from figures_gifs_data import layer, P
def work(n):
    o = {}
    for v, c0 in (('T', 38), ('S', 57)):
        for b in P.B: m = layer(n, c0, b); o[f'm8_{v}_{b}'] = m.mean(0, dtype='f8').astype('f4'); o[f'y8_{v}_{b}'] = m[-73:].mean(0, dtype='f8').astype('f4')
    np.savez(P.C/f'figures_authors/cache/mean_{n}.npz', **o); return n
if __name__ == '__main__':
    with Pool(4) as p:
        for r in p.imap_unordered(work, names): print('DONE', r, flush=True)
