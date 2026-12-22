"""Hottest / coldest cell of the JEPA century (same run as century_run.py, seed and start), in deg C over all 19 levels, plus OM4's own (2026-12-17). usage: century_extremes.py NAME=CKPT ... -> results/century/extremes_NAME.npz"""
import sys, numpy as np, torch
from evaluate import Ctx, load, SST, C, CACHE, dev
@torch.no_grad()
def run(ctx, model, N=7300):
    base = np.arange(2, len(ctx.times)); seq = np.concatenate([base]*(N//len(base)+1))[:N]; s = model.initialize(ctx.A(0)[None], ctx.A(1)[None]); T = slice(38, 57); m = ctx.mask[T] > 0; R = []; st = ctx.std[T][:, None, None]
    cl = torch.tensor(np.asarray(np.load(CACHE/'climatology.npy', mmap_mode='r')[T], 'f4'), device=dev); ph = np.asarray(ctx.phase).astype(int); ex = lambda a, t: [float(v) for x in [(a[T]*st+cl[:, ph[t]])] for v in (x[m].max(), x[m].min(), x[0][m[0]].max(), x[0][m[0]].min())]
    for j, t in enumerate(seq):
        t = int(t); tp, tq = (int(seq[j-2]) if j >= 2 else t-2), (int(seq[j-1]) if j >= 1 else t-1)
        with torch.autocast('cuda', dtype=torch.bfloat16): s = model.advance(s, ctx.Fo(tp)[None], ctx.Fo(tq)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
        R.append([ex(s[1][0].float(), t), ex(ctx.A(t), t)])
        if (j+1) % 730 == 0: q = np.array(R[-730:]); print('YEAR', (j+1)//73, 'model hottest/coldest %.1f %.1f' % (q[:, 0, 0].max(), q[:, 0, 1].min()), 'OM4 %.1f %.1f' % (q[:, 1, 0].max(), q[:, 1, 1].min()), flush=True)
    return np.array(R)
ctx = Ctx()
for x in sys.argv[1:]:
    n, ck = x.split('=', 1); m, _ = load(ck); torch.manual_seed(0); np.savez(C/f'results/century/extremes_{n}.npz', ex=run(ctx, m)); print('DONE', n, flush=True)
