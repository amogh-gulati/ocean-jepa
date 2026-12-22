"""100 years with ONLY the test-period forcing repeated (2026-12-17): start from OM4 at 2014-10-10/15, forcing 2014-10-10 .. 2022-12-24 (600 pentads) looped, no resets.
Records per five days: area mean of all 77 channels (anomaly, physical units) for model and truth, hottest / coldest cell (deg C, all levels) for both; yearly SST map error.
usage: century_loop.py NAME=CKPT ... -> results/century_eval/NAME.npz"""
import sys, numpy as np, torch
from evaluate import Ctx, load, SST, C, CACHE, dev
@torch.no_grad()
def run(ctx, model, N=7300):
    import os
    if os.environ.get('LOOP', 'eval') == 'full': t0, L = 0, len(ctx.times)                       # 1975-01-03 .. 2022-12-29 repeated (as century_run.py and the Samudra tool)
    else: t0, L = list(ctx.times).index('2014-10-10'), 600; assert str(ctx.times[t0+599])[:10] == '2022-12-24'   # test period only
    base = np.arange(t0, t0+L); seq = np.concatenate([base]*(N//L+2))[2:N+2]
    s = model.initialize(ctx.A(t0)[None], ctx.A(t0+1)[None]); T = slice(38, 57); m = ctx.mask[T] > 0; st = ctx.std[T][:, None, None]; ph = np.asarray(ctx.phase).astype(int)
    cl = torch.tensor(np.asarray(np.load(CACHE/'climatology.npy', mmap_mode='r')[T], 'f4'), device=dev)
    A = (ctx.mask > 0).float()*torch.cos(torch.deg2rad(torch.linspace(-89.5, 89.5, 180, device=dev)))[None, :, None]; A = A/A.sum((1, 2), keepdim=True).clamp_min(1e-9); sd = ctx.std.reshape(-1); ms = ctx.mask[SST] > 0
    f = lambda p, t: np.concatenate([((p*A).sum((1, 2))*sd).cpu().numpy(), [float(v) for x in [(p[T]*st+cl[:, ph[t]])] for v in (x[m].max(), x[m].min())]])
    R = []; a = b = 0.; sm = []; UV = []; lat = np.asarray(ctx.geo['lat']).ravel(); lon = np.asarray(ctx.geo['lon']).ravel()
    BX = [np.ix_(np.where((lat >= y0) & (lat <= y1))[0][:20], np.where((lon >= x0) & (lon <= x1))[0][:20]) for x0, x1, y0, y1 in ((300, 320, 25, 45), (150, 170, 25, 45), (40, 60, -50, -30))]   # Gulf Stream, Kuroshio, Agulhas (20x20)
    for j, t in enumerate(seq):
        t = int(t); tp, tq = (int(seq[j-2]) if j >= 2 else t0), (int(seq[j-1]) if j >= 1 else t0+1)
        with torch.autocast('cuda', dtype=torch.bfloat16): s = model.advance(s, ctx.Fo(tp)[None], ctx.Fo(tq)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
        p = s[1][0].float(); tr = ctx.A(t)
        if not torch.isfinite(p).all(): print('NONFINITE at step', j+1, flush=True); break
        R.append(np.stack([f(p, t), f(tr, t)])); a = a+p[SST]; b = b+tr[SST]
        UV.append(torch.stack([torch.stack([q[c][bx] for bx in BX]) for q in (p, tr) for c in (0, 19)]).half().cpu().numpy())
        if (j+1) % 73 == 0:
            sm.append(float(((a-b).abs()/73*float(ctx.std[SST]))[ms].mean())); a = b = 0.
            if (j+1) % 730 == 0: q = np.array(R[-730:]); print('YEAR', (j+1)//73, 'SST map err %.3f' % sm[-1], 'hottest/coldest %.1f %.1f' % (q[:, 0, 77].max(), q[:, 0, 78].min()), 'OM4 %.1f %.1f' % (q[:, 1, 77].max(), q[:, 1, 78].min()), flush=True)
    return dict(series=np.array(R), sst_map_err=np.array(sm), uv_boxes=np.array(UV),   # (steps, [model u, model v, truth u, truth v], 3 boxes, 20, 20), std units
                times=np.array([str(ctx.times[int(t)])[:10] for t in seq[:len(R)]]))
def loadany(ck):   # CKPT, or CKPT+FLOWDIR (sampling decoder, as eval_v2split.py), or CKPT+ndfield:DIR(+flow:DIR)
    flowdir = None
    if '+flow:' in ck: ck, flowdir = ck.split('+flow:')
    elif '+' in ck and '+ndfield:' not in ck: ck, flowdir = ck.split('+', 1)
    if not flowdir: return load(ck)[0]
    from train_flowdec import load_jepa; from eval_flowdec import Sampled, FlowGenerator
    if '+ndfield:' in ck:
        jepa, _ = load(ck); jepa.readout_increment = True
        for q in ('weight', 'geography'):
            if not hasattr(jepa, q): setattr(jepa, q, getattr(jepa.jepa, q))
    else: jepa = load_jepa(ck, dev)[0]
    fd = torch.load(f'{flowdir}/flowdec.pt', map_location='cpu', weights_only=False); gen = FlowGenerator(fd['latent_channels'], width=fd['width'], blocks=fd.get('blocks', 2)); gen.load_state_dict(fd['state_dict'])
    print('sampling decoder', flowdir, 'lead_aware', fd.get('lead_aware', False), flush=True); return Sampled(jepa, gen.to(dev).eval(), fd.get('lead_aware', False))
if __name__ == '__main__':
    import os; OD = 'century_eval' if os.environ.get('LOOP', 'eval') != 'full' else 'century_full'; ctx = Ctx(); (C/f'results/{OD}').mkdir(exist_ok=True)
    for x in sys.argv[1:]:
        n, ck = x.split('=', 1); m = loadany(ck); torch.manual_seed(0); r = run(ctx, m); np.savez(C/f'results/{OD}/{n}.npz', **r); print('DONE', n, len(r['series'])/73, 'yr', flush=True)
