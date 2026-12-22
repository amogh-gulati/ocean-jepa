"""Experiment D (plan section 5): is statistical information kept in the predicted LATENT beyond the phase-predictability
horizon, even when the deterministic decoder does not express it?

1. Probes on ground-truth latents only. z = teacher(x) for N_FIT training frames (cache train_indices; never the
   2014-22 test period). Two probe families, both reading the 1-degree latent map:
     linear     1x1 conv (per-pixel linear map of the latent channels)
     nonlinear  3-layer 3x3 conv net (width 64, GELU), receptive field 7 degrees
   Targets, at the surface AND at 250 m (velocity anomalies from the training climatology, physical m/s, ocean only):
     stat  sqrt of the 9x9-degree box-mean EKE, EKE = 0.5(u'^2+v'^2). Phase-independent: a local energy level.
     hp_u, hp_v   u' - box5(u'): the part of the velocity under about 5 degrees. Phase-dependent.
   The probes are then FROZEN.
2. Rollouts from the 28 quarterly v2 short-forecast starts (2015-2021, same initial frames as eval_v2split.py). At leads
   1, 2, 6, 12, 18, 36, 72 steps (5 .. 360 d), from the same targets, compute:
     probe(z_pred)                 statistics read out of the predicted latent
     probe(teacher(x_true))        the same probe on the true latent at that time (upper bound)
     decoded(z_pred)               statistics computed from the model's own decoded fields
     persistence (truth at init) and climatology (training seasonal mean of the target) baselines
   Metrics, area-weighted over ocean cells within 60S-60N:
     stat_corr      pattern correlation with the true stat map
     stat_acorr     the same after removing the training seasonal-climatology stat map (anomaly correlation)
     stat_ratio     mean predicted EKE / mean true EKE (energy kept: <1 = too quiet)
     hp_acc         anomaly correlation of (hp_u, hp_v) with truth over the EXTRATROPICS 10-60 deg (phase skill; 0 = none).
                    At 1 degree the <5-degree equatorial currents are wind-forced and stay predictable at any lead (smoke
                    test: decoded hp_acc about 0.65 at 360 d over 60S-60N, against persistence about 0 by 60 d), so they are
                    reported separately as hp_acc_eq / hp_nrmse_eq / hp_ratio_eq.
     hp_nrmse       RMSE / rms(true hp);  hp_ratio  predicted / true hp variance;  stat_acorr_ex  stat_acorr over 10-60 deg
Forcing-leak control: EXPD_FSMOOTH="c:k,..." box-smooths forcing channel c (0 tauuo, 1 tauvo, 2 hfds) over k x k degrees
during the rollout. If phase skill at long leads collapses, the forcing (OM4's own fluxes) carried the ocean's
small-scale state.
usage: expD.py NAME=CKPT [...]   env: EXPD_DEVICE (default cuda if available), EXPD_FIT (frames, default 360),
       EXPD_STEPS (probe training steps, default 1500), EXPD_CASES (default 28)
out:   ../results/expD/<NAME>/{metrics.csv, summary.json, probes.pt}   (EXPD_OUT overrides ../results/expD)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import evaluate as ev

dev = ev.dev = os.environ.get('EXPD_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
OUT = Path(os.environ.get('EXPD_OUT', ev.C/'results/expD'))
V2_SHORT = Path('/scratch/ag11542/ocean/replay_buffer/replay_normdelta_2026-11-11/refs_regen/short/v2')
CASES = [f'{y:04d}-{m:02d}' for y in range(2015, 2022) for m in (1, 4, 7, 10)][:int(os.environ.get('EXPD_CASES', 28))]
LEADS = [1, 2, 6, 12, 18, 36, 72]
N_FIT = int(os.environ.get('EXPD_FIT', 360)); STEPS = int(os.environ.get('EXPD_STEPS', 1500))
U, V = 0, 19
LEVELS = {'surf': 0, '250m': 7}      # surface (wind-driven Ekman drift is forced, so predictable) and 250 m (below the Ekman layer)
NT = 3*len(LEVELS)
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 8)))


def box(x, k):
    """masked k x k box mean (zonally periodic) of (b, c, h, w) with mask m (h, w) applied by the caller"""
    p = k//2
    return F.avg_pool2d(F.pad(x, (p, p, 0, 0), mode='circular'), k, stride=1, padding=(p, 0), count_include_pad=False)


class Targets:
    """anchors (b, 77, h, w) -> (b, 3*len(LEVELS), h, w): per level stat, hp_u, hp_v (physical m/s, ocean only).
    Each level uses its own ocean mask; metrics use the surface mask (W) times the level mask."""
    def __init__(self, ctx):
        self.lv = []
        for k in LEVELS.values():
            m = (ctx.mask[U+k] > 0).float()[None, None]
            self.lv.append((U+k, V+k, float(ctx.std[U+k]), float(ctx.std[V+k]), m, box(m, 9).clamp_min(1e-6), box(m, 5).clamp_min(1e-6)))
        self.m = self.lv[0][4]

    def __call__(self, a):
        out = []
        for cu, cv, su, sv, m, mb9, mb5 in self.lv:
            u = a[:, cu:cu+1].float()*su*m; v = a[:, cv:cv+1].float()*sv*m
            stat = (box(0.5*(u*u+v*v), 9)/mb9).clamp_min(0).sqrt()
            out += [stat*m, (u-box(u, 5)/mb5)*m, (v-box(v, 5)/mb5)*m]
        return torch.cat(out, 1)


def probe(kind, cin):
    if kind == 'linear':
        return nn.Conv2d(cin, NT, 1)
    w = 64
    return nn.Sequential(nn.Conv2d(cin, w, 3, padding=1, padding_mode='circular'), nn.GELU(),
                         nn.Conv2d(w, w, 3, padding=1, padding_mode='circular'), nn.GELU(),
                         nn.Conv2d(w, w, 3, padding=1, padding_mode='circular'), nn.GELU(), nn.Conv2d(w, NT, 1))


def main():
    ctx = ev.Ctx(); times = [str(t) for t in ctx.times]; tix = {t: i for i, t in enumerate(times)}
    fs = os.environ.get('EXPD_FSMOOTH', '')            # e.g. "2:9" = hfds box-smoothed over 9x9 deg; "0:9,1:9" = wind stress
    if fs:
        spec = [tuple(int(v) for v in x.split(':')) for x in fs.split(',')]
        Fo_raw = ctx.Fo
        def Fo_smooth(t):
            f = Fo_raw(t).clone()
            for c, k in spec: f[c] = box(f[c][None, None], k)[0, 0]
            return f
        ctx.Fo = Fo_smooth
        print('FORCING SMOOTHED (rollout only; probes are fit on true latents):', spec, flush=True)
    tg = Targets(ctx)
    lat = torch.tensor(ctx.geo['lat'], device=dev, dtype=torch.float32)
    W = (torch.cos(torch.deg2rad(lat))[:, None]*(lat.abs() <= 60)[:, None].float()*tg.m[0, 0])   # (h, w) metric weights (surface ocean)
    wsum = W.sum()
    WX = W*(lat.abs() >= 10)[:, None].float()          # extratropics 10-60: phase metrics (equatorial currents at 1 deg are wind-forced, not eddy phase)
    WE = W*(lat.abs() < 10)[:, None].float()
    train_idx = np.asarray(ctx.meta['train_indices'])
    rng = np.random.default_rng(0); fit_ids = np.sort(rng.choice(train_idx, N_FIT, replace=False))
    test_ids = set(range(tix['2014-10-10'], len(times)))
    assert not set(fit_ids.tolist()) & test_ids

    for arg in sys.argv[1:]:
        name, ck = arg.split('=', 1); out = OUT/name; out.mkdir(parents=True, exist_ok=True); t_start = time.monotonic()
        model, epoch = ev.load(ck); model.requires_grad_(False)
        print(name, 'epoch', epoch, 'device', dev, flush=True)
        with torch.no_grad():
            Z, Y = [], []
            for i in fit_ids:
                x = ctx.A(int(i))[None]; Z.append(model.teacher(x).float().cpu()); Y.append(tg(x).cpu())
            Z = torch.cat(Z); Y = torch.cat(Y)
        cz = Z.shape[1]; print(name, 'latent', tuple(Z.shape[1:]), 'fit frames', len(fit_ids), flush=True)
        # seasonal climatology of the stat target (4 seasons by calendar phase, from the fit frames)
        seas = np.asarray(ctx.phase)[fit_ids]//19
        stat_clim = torch.stack([Y[torch.as_tensor(seas == s)][:, 0::3].mean(0) for s in range(4)]).to(dev)   # (4, levels, h, w)
        zs = Z.std((0, 2, 3), keepdim=True).clamp_min(1e-6); zm = Z.mean((0, 2, 3), keepdim=True)
        ys = Y.std((0, 2, 3), keepdim=True).clamp_min(1e-8)
        probes = {}
        for kind in ('linear', 'nonlinear'):
            torch.manual_seed(0); net = probe(kind, cz).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3 if kind == 'linear' else 1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
            wl = (W > 0).float()
            for step in range(STEPS):
                b = torch.as_tensor(rng.choice(len(Z), 4, replace=False))
                z = ((Z[b]-zm)/zs).to(dev); y = (Y[b]/ys).to(dev)
                loss = (((net(z)-y)**2)*wl).sum()/(wl.sum()*4*NT)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                if (step+1) % 500 == 0: print(name, kind, 'step', step+1, 'loss', round(float(loss), 4), flush=True)
            probes[kind] = net.eval()
        torch.save(dict(state={k: p.state_dict() for k, p in probes.items()}, zm=zm, zs=zs, ys=ys, fit_ids=fit_ids), out/'probes.pt')
        zm, zs, ys = zm.to(dev), zs.to(dev), ys.to(dev)

        def read(z):
            z = (z.float()-zm)/zs
            return {k: p(z)*ys for k, p in probes.items()}

        def corr_w(a, b, w_):
            am = (a*w_).sum()/w_.sum(); bm = (b*w_).sum()/w_.sum()
            return float((((a-am)*(b-bm))*w_).sum()/(((((a-am)**2)*w_).sum()*(((b-bm)**2)*w_).sum()).sqrt()+1e-20))

        def score(pred, true, s):
            """pred/true (1, NT, h, w); s = season index. Keys are <metric>_<level>."""
            r = {}
            for j, (lvn, (_, _, _, _, m, _, _)) in enumerate(zip(LEVELS, tg.lv)):
                Wl, WXl, WEl = W*m[0, 0], WX*m[0, 0], WE*m[0, 0]
                ps, ts = pred[0, 3*j], true[0, 3*j]; sc = stat_clim[s, j]
                r[f'stat_corr_{lvn}'] = corr_w(ps, ts, Wl); r[f'stat_acorr_{lvn}'] = corr_w(ps-sc, ts-sc, Wl)
                r[f'stat_acorr_ex_{lvn}'] = corr_w(ps-sc, ts-sc, WXl)
                r[f'stat_ratio_{lvn}'] = float(((ps**2)*Wl).sum()/((ts**2)*Wl).sum())
                ph, th = pred[0, 3*j+1:3*j+3], true[0, 3*j+1:3*j+3]
                for tag, w_ in (('', WXl), ('_eq', WEl)):
                    r[f'hp_acc{tag}_{lvn}'] = float(((ph*th)*w_).sum()/((((ph**2)*w_).sum()*((th**2)*w_).sum()).sqrt()+1e-20))
                    r[f'hp_nrmse{tag}_{lvn}'] = float(((((ph-th)**2)*w_).sum()/((th**2)*w_).sum()).sqrt())
                    r[f'hp_ratio{tag}_{lvn}'] = float(((ph**2)*w_).sum()/((th**2)*w_).sum())
            return r

        rows = []
        with torch.no_grad():
            for case in CASES:
                md = json.loads((V2_SHORT/case/'metadata.json').read_text())
                i0, i1 = tix[md['target_times'][0][:10]], tix[md['target_times'][1][:10]]
                state = model.initialize(ctx.A(i0)[None], ctx.A(i1)[None]); init = tg(ctx.A(i1)[None])
                for k in range(1, max(LEADS)+1):
                    t = i1+k
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                        state = model.advance(state, ctx.Fo(t-2)[None], ctx.Fo(t-1)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
                    if k not in LEADS: continue
                    x = ctx.A(t)[None]; true = tg(x); s = int(ctx.phase[t])//19
                    zp = state[3]; zt = model.teacher(x)
                    rp, rt = read(zp), read(zt)
                    src = {'probe_linear(z_pred)': rp['linear'], 'probe_nonlinear(z_pred)': rp['nonlinear'],
                           'probe_linear(z_true)': rt['linear'], 'probe_nonlinear(z_true)': rt['nonlinear'],
                           'decoded(z_pred)': tg(state[1].float()), 'persistence': init,
                           'climatology': torch.cat([torch.cat((stat_clim[s, j][None, None], torch.zeros_like(true[:, 3*j+1:3*j+3])), 1) for j in range(len(LEVELS))], 1)}
                    for sname, p in src.items():
                        rows.append(dict(model=name, case=case, lead_days=5*k, source=sname, **score(p, true, s)))
                    # latent drift (added 2026-12-09): probes were fit on teacher latents only, so a probe reading of z_pred is
                    # only meaningful while z_pred stays in the teacher-latent distribution. In probe-normalised units:
                    #   lat_std_ratio = spatial-channel std of z_pred / that of z_true   (1 = same spread)
                    #   lat_rel_err   = |z_pred - z_true| / |z_true - zm|                (0 = perfect, ~1.4 = unrelated draw)
                    #   lat_out_frac  = fraction of z_pred entries beyond 4 sigma of the fit distribution
                    np_, nt_ = (zp.float()-zm)/zs, (zt.float()-zm)/zs
                    rows.append(dict(model=name, case=case, lead_days=5*k, source='latent_drift',
                                     lat_std_ratio=float(np_.std()/nt_.std()), lat_rel_err=float((np_-nt_).norm()/nt_.norm()),
                                     lat_out_frac=float((np_.abs() > 4).float().mean())))
                print(name, case, round(time.monotonic()-t_start), 's', flush=True)
        df = pd.DataFrame(rows); df.to_csv(out/'metrics.csv', index=False)
        summ = df.groupby(['source', 'lead_days'])[[c for c in df.columns if c.startswith(('stat_', 'hp_', 'lat_'))]].mean()
        (out/'summary.json').write_text(json.dumps(dict(name=name, checkpoint=ck, epoch=epoch, fit_frames=len(fit_ids), probe_steps=STEPS,
                                                        cases=len(CASES), seconds=time.monotonic()-t_start,
                                                        table={f'{a}|{b}': v for (a, b), v in summ.to_dict('index').items()}), indent=1))
        show = [f'{m}_{l}' for l in LEVELS for m in ('stat_acorr', 'stat_ratio', 'hp_acc', 'hp_ratio')]
        print(summ[show].round(3).to_string(), flush=True)
        del model


if __name__ == '__main__':
    main()
