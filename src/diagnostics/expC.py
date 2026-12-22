"""Experiment C (plan §5C): counterfactual latent sensitivity to Fourier PHASE vs AMPLITUDE perturbations of velocity.

Added 2026-12-09 (Claude). Encoder forward passes only (target encoder = model.teacher); runs on CPU.

For each of N_FRAMES test-period states (2015-2021, never trained on by either split) x REGIONS x BANDS x STRENGTHS:
  * take the 32x32 (deg) patch of all 38 velocity channels (uo, vo at 19 levels; normalised units)
  * rfft2 of the patch; inside the wavelength band only:
      phase:      F -> F * exp(i*phi),  phi ~ U(-a*pi, a*pi) per wavenumber   (amplitudes kept exactly)
      amplitude:  F -> F * (1 + g),     g ~ N(0, 1) per wavenumber            (phase kept), then rescaled so that the
                  input-space perturbation norm EQUALS the phase perturbation's norm
    the SAME phi / g is used for every channel (u and v, all depths) so cross-component and vertical structure is
    kept; irfft2 keeps the field real. The perturbation (x' - x) is Hann-tapered and ocean-masked, identically for
    both kinds, before it is added back (taper is applied before the norm matching).
  * natural control: the same band of the same patch replaced by the band from the same calendar pentad one to
    three years later (a physically consistent, naturally decorrelated state), also tapered/masked.
Response: dz = teacher(x') - teacher(x) in units of the latent's per-channel std (from 64 training frames).
  gain      = |dz| / |dx|                (dx in normalised input units)
  R         = gain_phase / gain_amp      (< 1: the encoder is less sensitive to phase than to amplitude)
  local     = fraction of |dz|^2 inside the (patch + 8 deg) box (sanity check that the response is local)
Controls: the same architecture with RE-INITIALISED weights ('<name>@random'): what R an untrained encoder gives.

usage: expC.py NAME=CKPT [...]    env: EXPC_DEVICE (default cpu), EXPC_FRAMES (16), EXPC_OUT (../results/expC),
                                       EXPC_RANDOM=1 (also run the re-initialised control for each NAME)
Set PYTHONPATH to the scripts dir whose evaluate.py/cache match the checkpoint (old split: oldsplit runner).
out: <EXPC_OUT>/<NAME>/{rows.csv, summary.json}
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate as ev

dev = ev.dev = os.environ.get('EXPC_DEVICE', 'cpu')
OUT = Path(os.environ.get('EXPC_OUT', Path(__file__).resolve().parent.parent/'results/expC'))
N_FRAMES = int(os.environ.get('EXPC_FRAMES', 16))
VEL = slice(0, 38)                # uo 0..18, vo 19..37
P = 32                            # patch size (deg = grid cells at 1 deg)
REGIONS = {'gulf_stream': (300, 38), 'kuroshio': (155, 36), 'southern_ocean': (220, -52), 'agulhas': (25, -40),
           'eq_pacific': (230, 0)}   # (lon E, lat) patch centres
BANDS = {'lt5deg': (5.0, 0.0), '5to10deg': (10.0, 5.0), '10to20deg': (20.0, 10.0)}   # wavelength (max, min) deg
STRENGTHS = [0.25, 0.5, 1.0]
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 8)))


def band_mask(lo_wl, hi_wl):
    ky = torch.fft.fftfreq(P)[:, None]; kx = torch.fft.rfftfreq(P)[None, :]
    k = (kx**2+ky**2).sqrt()                    # cycles per cell = cycles per deg
    wl = 1/k.clamp_min(1e-9)
    return ((wl <= lo_wl) & (wl > hi_wl) & (k > 0)).float()


def main():
    ctx = ev.Ctx(); times = [str(t) for t in ctx.times]; tix = {t: i for i, t in enumerate(times)}
    lat = np.asarray(ctx.geo['lat']); lon = np.asarray(ctx.geo['lon']) % 360
    H, Wd = len(lat), len(lon)
    win = torch.outer(torch.hann_window(P, periodic=False), torch.hann_window(P, periodic=False))
    ocean = (ctx.mask[VEL] > 0).float().cpu()  # (38, H, W)
    start = tix['2015-01-04'] if '2015-01-04' in tix else min(i for t, i in tix.items() if t >= '2015-01-01')
    stop = min(i for t, i in tix.items() if t >= '2021-01-01')
    frames = np.linspace(start, stop, N_FRAMES).round().astype(int)
    train_idx = np.asarray(ctx.meta['train_indices'])
    assert not set(frames.tolist()) & set(train_idx.tolist())
    rng0 = np.random.default_rng(0); norm_ids = np.sort(rng0.choice(train_idx, 64, replace=False))
    masks = {b: band_mask(*v) for b, v in BANDS.items()}

    def patch_index(lon0, lat0):
        i0 = int(np.abs(lat-lat0).argmin())-P//2; j0 = int(np.abs(lon-lon0).argmin())-P//2
        i0 = max(0, min(H-P, i0)); cols = [(j0+j) % Wd for j in range(P)]
        return i0, cols

    specs = []
    for arg in sys.argv[1:]:
        name, ck = arg.split('=', 1); specs.append((name, ck, False))
        if os.environ.get('EXPC_RANDOM') == '1': specs.append((name+'@random', ck, True))

    for name, ck, rand in specs:
        t0 = time.monotonic(); out = OUT/name; out.mkdir(parents=True, exist_ok=True)
        model, epoch = ev.load(ck); model.requires_grad_(False)
        enc = model.teacher
        if rand:
            enc = copy.deepcopy(enc); torch.manual_seed(0)
            n = 0
            for m in enc.modules():
                if hasattr(m, 'reset_parameters'): m.reset_parameters(); n += 1
            print(name, 're-initialised modules', n, flush=True)
        with torch.no_grad():
            Z = torch.cat([enc(ctx.A(int(i))[None]).float().cpu() for i in norm_ids])
        zs = Z.std((0, 2, 3), keepdim=True).clamp_min(1e-6)
        rows = []
        with torch.no_grad():
            for fi, t in enumerate(frames):
                x = ctx.A(int(t))[None].float().cpu()
                z0 = enc(x.to(dev)).float().cpu()
                g = torch.Generator().manual_seed(1000+fi)
                for reg, (lo0, la0) in REGIONS.items():
                    i0, cols = patch_index(lo0, la0)
                    f = x[0, VEL][:, i0:i0+P][:, :, cols]                       # (38, P, P)
                    om = ocean[:, i0:i0+P][:, :, cols]
                    if om.mean() < 0.4: continue
                    Fq = torch.fft.rfft2(f)
                    other = int(t)+73*(1+fi % 3)                                # same pentad 1-3 yr later
                    other = other if other < len(times) else int(t)-73*(1+fi % 3)
                    Fo = torch.fft.rfft2(ctx.A(other)[None].float().cpu()[0, VEL][:, i0:i0+P][:, :, cols])
                    for bname, bm in masks.items():
                        cands, meta = [], []

                        def add(delta, kind, a):
                            d = delta*win*om
                            xp = x.clone(); xp[0, :38, i0:i0+P, cols] += d
                            cands.append(xp); meta.append((kind, a, float(d.norm())))
                        for a in STRENGTHS:
                            phi = (torch.rand(bm.shape, generator=g)*2-1)*a*np.pi
                            dp = torch.fft.irfft2(Fq*(torch.exp(1j*phi)*bm+(1-bm)), s=(P, P))-f
                            gg = torch.randn(bm.shape, generator=g)
                            da = torch.fft.irfft2(Fq*((1+gg)*bm+(1-bm)), s=(P, P))-f
                            npn = float((dp*win*om).norm()); nan_ = float((da*win*om).norm())
                            add(dp, 'phase', a); add(da*npn/max(nan_, 1e-12), 'amplitude', a)
                        add(torch.fft.irfft2((Fo-Fq)*bm, s=(P, P)), 'natural', 1.0)
                        zb = torch.cat([enc(c.to(dev)).float().cpu() for c in cands])
                        dz = (zb-z0)/zs
                        bi0, bi1 = max(0, i0-8), min(H, i0+P+8)
                        bc = [(cols[0]-8+j) % Wd for j in range(P+16)]
                        for (kind, a, dn), d in zip(meta, dz):
                            tot = float(d.square().sum()); loc = float(d[:, bi0:bi1][:, :, bc].square().sum())
                            rows.append(dict(model=name, frame=times[int(t)], region=reg, band=bname, kind=kind, strength=a,
                                             dx=dn, dz=tot**0.5, gain=tot**0.5/max(dn, 1e-12), local=loc/max(tot, 1e-30)))
                print(name, 'frame', fi+1, '/', len(frames), round(time.monotonic()-t0), 's', flush=True)
        df = pd.DataFrame(rows); df.to_csv(out/'rows.csv', index=False)
        piv = df[df.kind != 'natural'].pivot_table(index=['frame', 'region', 'band', 'strength'], columns='kind', values='gain')
        piv['R'] = piv['phase']/piv['amplitude']
        logR = np.log(piv['R'])
        by_band = logR.groupby(level='band').agg(['mean', 'std', 'count'])
        summ = dict(name=name, checkpoint=ck, epoch=epoch, random_init=rand, frames=len(frames), seconds=time.monotonic()-t0,
                    R_geomean_all=float(np.exp(logR.mean())),
                    R_geomean_by_band={b: float(np.exp(r['mean'])) for b, r in by_band.iterrows()},
                    R_ci95_by_band={b: [float(np.exp(r['mean']-1.96*r['std']/np.sqrt(r['count']))),
                                        float(np.exp(r['mean']+1.96*r['std']/np.sqrt(r['count'])))] for b, r in by_band.iterrows()},
                    R_geomean_by_strength={str(k): float(np.exp(v)) for k, v in logR.groupby(level='strength').mean().items()},
                    R_geomean_by_region={k: float(np.exp(v)) for k, v in logR.groupby(level='region').mean().items()},
                    gain_by_kind_band=df.groupby(['kind', 'band'])['gain'].median().unstack().to_dict(),
                    local_median=float(df['local'].median()))
        (out/'summary.json').write_text(json.dumps(summ, indent=1))
        print(json.dumps({k: v for k, v in summ.items() if k.startswith(('R_', 'local'))}, indent=1), flush=True)
        del model


if __name__ == '__main__':
    main()
