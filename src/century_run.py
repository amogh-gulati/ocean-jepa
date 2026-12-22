"""100-yr free runs with a value every five days (2026-12-17). Start 1975-01-13 from truth, 1975-2022 forcing looped, no resets. usage: century_run.py NAME=CKPT ... -> results/century/NAME.npz
Global values only; the sampling decoder cannot change them and never feeds back, so it is not run."""
import sys, time, numpy as np, torch
from evaluate import Ctx, load, DEPTH, SST, C, dev
@torch.no_grad()
def run(ctx, model, N=7300):
    base = np.arange(2, len(ctx.times)); seq = np.concatenate([base]*(N//len(base)+1))[:N]; s = model.initialize(ctx.A(0)[None], ctx.A(1)[None]); w = ctx.w1[SST]; w = w/w.sum(); sd = float(ctx.std[SST]); m = ctx.mask[SST] > 0; sm, tm = [], []; R = []; a = b = 0.; maps = {}
    A = (ctx.mask > 0).float()*torch.cos(torch.deg2rad(torch.linspace(-89.5, 89.5, 180, device=dev)))[None, :, None]; A = A/A.sum((1, 2), keepdim=True).clamp_min(1e-9); st = ctx.std.reshape(-1)
    f = lambda p: torch.cat([(p*A).sum((1, 2))*st, p.mul(ctx.mask).abs().max()[None]]).cpu().numpy()   # area mean of every channel (anomaly, physical units), largest |anomaly| in std
    for j, t in enumerate(seq):
        t = int(t); tp, tq = (int(seq[j-2]) if j >= 2 else t-2), (int(seq[j-1]) if j >= 1 else t-1)
        with torch.autocast('cuda', dtype=torch.bfloat16): s = model.advance(s, ctx.Fo(tp)[None], ctx.Fo(tq)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
        p = s[1][0].float(); tr = ctx.A(t)
        if not torch.isfinite(p).all(): print('NONFINITE at step', j+1, flush=True); break
        R.append(np.stack([f(p), f(tr)])); a = a+p[SST]; b = b+tr[SST]
        if (j+1) % 73 == 0:
            y = (j+1)//73; sm.append(float(((a-b).abs()/73*sd)[m].mean())); tm.append(float((b.abs()/73*sd)[m].mean()))
            if y in (1, 25, 50, 75, 100): maps[f'sst_{y}'] = (a/73*sd).cpu().numpy(); maps[f'tsst_{y}'] = (b/73*sd).cpu().numpy()
            if y % 10 == 0 or y == 1: print('YEAR', y, str(ctx.times[t])[:10], 'SST map error %.3f, climatology %.3f' % (sm[-1], tm[-1]), 'sst %.3f truth %.3f' % (R[-1][0, SST], R[-1][1, SST]), 'zos %.4f' % R[-1][0, 76], 'max %.1f' % max(r[0, 77] for r in R[-73:]), flush=True)
            a = b = 0.
    return dict(series=np.array(R), sst_map_err=np.array(sm), clim_err=np.array(tm), times=np.array([str(ctx.times[int(t)])[:10] for t in seq[:len(R)]]), **maps)
if __name__ == '__main__':
    ctx = Ctx(); (C/'results/century').mkdir(exist_ok=True)
    for x in sys.argv[1:]:
        n, ck = x.split('=', 1); m, _ = load(ck); torch.manual_seed(0); t0 = time.time(); r = run(ctx, m); np.savez(C/f'results/century/{n}.npz', **r); print('DONE', n, len(r['series'])/73, 'yr', round(time.time()-t0), 's', flush=True)
