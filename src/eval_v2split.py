"""Samudra-v2-matched evaluation of native 1-degree JEPAs on the v2 test period (v2-split campaign, 2026-12-08).

Two parts, both against the existing Samudra v2 (published epoch-70) references, with identical initial dates:

short  The 28 quarterly forecasts 2015-01 .. 2021-10 of short_horizon_eval_2026-10-01/scripts/run_forecasts.py. The
       initial frames and target dates are read from refs_regen/short/v2/<case>/metadata.json. Metrics use the same
       definitions: sst_rmse = sqrt(sum((p-t)^2 w)/sum w) on thetao_0, and velocity_rmse on (uo_0, vo_0), with
       w = mask(uo_0) * cell area (DepthBands.surf_area_w). Truth is raw OM4.zarr. Leads 5..360 d (v2 reference: 5..90 d).
       Climatology and persistence baselines are computed alongside.
long   The 2014-10-20 .. 2022-12-24 free run (598 pentads) from the true frames 2014-10-10 and 2014-10-15, the same
       window as refs_regen/outputs_cuda/eval2014/v2 (rollout_repeat_forcing.py). Every pentad gets
       DepthBands.compute (OHC and mean T/S by band, zos mean, surface KE, ocean min/max) -> long_scalar_diagnostics.csv,
       comparable column by column with v2's scalar_diagnostics.csv and reference_diagnostics.csv. The anchors
       (598, 77, 180, 360) float16 are saved for the figure/EKE/spectra/stripe scripts.

DepthBands is taken verbatim from feb_baseline/Samudra/scripts/rollout_100yr/rollout_repeat_forcing.py (by AST, so it
is byte-identical code), with rho 1025 and cp 3850 as the v2 rollouts (--ohc_rho 1025 --ohc_cp 3850), the
'partition' band convention (as eval2014), and v2's own geometry (refs_regen/short/v2/geometry.npz: mask, area in m^2,
thickness).

Flow (JEPA-3) runs: NAME=JEPA_CKPT+FLOWDIR. The latent rollout is the frozen JEPA's; the fields are its deterministic readout
plus one flow sample per member (eval_flowdec.Sampled: AR(1) noise memory, lead-aware). short: --members M members
(default 8) in one batch from the same initial frames (seed 0). Per case and lead it records the member-mean RMSE, the
RMSE of the ensemble mean, the deterministic readout RMSE (should equal the plain JEPA run), the ensemble spread, and the
fair CRPS of SST (area-weighted). long: ONE sampled member (seed 0); its anchors are saved, so EKE/spectra are computed
from a member, never from an ensemble mean.

usage: eval_v2split.py NAME=CKPT[+FLOWDIR] [NAME=CKPT ...] [--parts short,long] [--members 8]
out:   ../results/eval_v2split/<NAME>/{short_metrics.csv, long_scalar_diagnostics.csv, anchors.npy, summary.json}
"""
import argparse
import ast
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate as ev

R = Path('/scratch/ag11542/ocean/replay_buffer')
SAMUDRA_SRC = R/'feb_baseline/Samudra/scripts/rollout_100yr/rollout_repeat_forcing.py'
V2_SHORT = R/'replay_normdelta_2026-11-11/refs_regen/short/v2'
V2_LONG = R/'replay_normdelta_2026-11-11/refs_regen/outputs_cuda/eval2014/v2'
OUT = Path(os.environ.get('EVAL_OUT', ev.C/'results/eval_v2split'))   # EVAL_OUT: e.g. scoring old-campaign models elsewhere
CASES = [f'{y:04d}-{m:02d}' for y in range(2015, 2022) for m in (1, 4, 7, 10)]
SHORT_STEPS = 72
dev = ev.dev = os.environ.get('EVAL_DEVICE', 'cuda')      # EVAL_DEVICE=cpu only for smoke tests
if os.environ.get('EVAL_SMOKE'):                           # pipeline test: 1 case, 2 steps (numbers meaningless)
    CASES, SHORT_STEPS = CASES[:1], 2


def depth_bands_class():
    src = SAMUDRA_SRC.read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'DepthBands')
    ns = dict(np=np, torch=torch, CP_SW=3850., RHO_0=1025.)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SAMUDRA_SRC), 'exec'), ns)
    return ns['DepthBands']


class Phys:
    """anchors (77,180,360) -> physical fields with land = 0, via this campaign's cache climatology and std."""
    def __init__(self, ctx):
        self.clim = np.load(ev.CACHE/'climatology.npy', mmap_mode='r')
        self.mask = ctx.mask > 0
        self.cache = {}
        self.std = ctx.std[:, None, None]

    def __call__(self, a, phase):
        p = int(phase)
        if p not in self.cache:
            if len(self.cache) > 80: self.cache.clear()
            self.cache[p] = torch.tensor(np.asarray(self.clim[:, p], dtype=np.float32), device=dev)
        return torch.where(self.mask, self.cache[p]+a.float()*self.std, 0.)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+'); ap.add_argument('--parts', default='short,long')
    ap.add_argument('--members', type=int, default=8)
    args = ap.parse_args(); parts = args.parts.split(',')
    ctx = ev.Ctx(); names = ctx.meta['variables']; times = [str(t) for t in ctx.times]
    tix = {t: i for i, t in enumerate(times)}
    geo2 = np.load(V2_SHORT/'geometry.npz')
    assert np.allclose(geo2['latitude'], ctx.geo['lat'], atol=1e-4) and np.allclose(geo2['longitude'], ctx.geo['lon'], atol=1e-4)
    v2names = json.loads((V2_SHORT/'metadata.json').read_text())['variables']
    order = [v2names.index(n) for n in names]
    mask2 = torch.tensor(geo2['mask'][order], device=dev)
    mism = int((mask2 != (ctx.mask > 0)).sum()); print('mask cells differing from v2 geometry:', mism, flush=True)
    area = torch.tensor(geo2['area'], device=dev, dtype=torch.float32)
    bands = depth_bands_class()(names, geo2['thickness'], mask2, area, cp=3850., rho=1025., convention='partition')
    w = bands.surf_area_w; den = w.sum()
    U, V, T = names.index('uo_0'), names.index('vo_0'), names.index('thetao_0')
    phys = Phys(ctx)
    sidx = ctx.geo['source_indices']

    def raw(t, ch):
        return torch.tensor(np.nan_to_num(np.asarray(ctx.root[names[ch]][int(sidx[t])], dtype=np.float32)), device=dev)*mask2[ch]

    def rmse(p, g):
        return (float(((((p[0]-g[0])**2)*w).sum()/den).sqrt()), float(((((p[1]-g[1])**2+(p[2]-g[2])**2)*w).sum()/den).sqrt()))

    def wmean(x):            # area-weighted mean over the surface ocean of a (H, W) field
        return float((x*w).sum()/den)

    def fair_crps(ens, y):   # ens (M, H, W), y (H, W): mean|X-y| - sum_ij|Xi-Xj| / (2 M (M-1))
        m = ens.shape[0]; xs = torch.sort(ens, 0).values
        k = torch.arange(m, device=ens.device, dtype=ens.dtype).view(-1, 1, 1)
        pair = 2*((2*k-m+1)*xs).sum(0)                       # = sum_{i,j} |xi - xj|
        return wmean((ens-y).abs().mean(0)-pair/(2*m*(m-1)))

    for arg in args.runs:
        name, ck = arg.split('=', 1)
        flowdir = None
        if '+flow:' in ck: ck, flowdir = ck.split('+flow:')          # 2026-12-16 night: sampling decoder on a heat decoder: CKPT+ndfield:DIR+flow:DIR
        elif '+' in ck and '+ndfield:' not in ck: ck, flowdir = ck.split('+', 1)
        out = OUT/name; out.mkdir(parents=True, exist_ok=True)
        t_start = time.monotonic()
        if flowdir:
            from train_flowdec import load_jepa
            from eval_flowdec import Sampled, FlowGenerator
            if '+ndfield:' in ck:
                jepa, epoch = ev.load(ck); jepa.readout_increment = True
                for q_ in ('weight', 'geography'):
                    if not hasattr(jepa, q_): setattr(jepa, q_, getattr(jepa.jepa, q_))
            else: jepa, _, _, jck = load_jepa(ck, dev); epoch = jck['epoch']
            fd = torch.load(f'{flowdir}/flowdec.pt', map_location='cpu', weights_only=False)
            gen = FlowGenerator(fd['latent_channels'], width=fd['width'], blocks=fd.get('blocks', 2)); gen.load_state_dict(fd['state_dict']); gen = gen.to(dev).eval()
            model = Sampled(jepa, gen, fd.get('lead_aware', False))
        else:
            model, epoch = ev.load(ck)
        M = args.members if flowdir else 1
        summary = dict(name=name, checkpoint=ck, flowdec=flowdir, members_short=M, epoch=epoch, mask_cells_differing_from_v2=mism,
                       parameters=sum(q.numel() for q in model.parameters()))
        with torch.no_grad():
            if 'short' in parts:
                rows = []
                for case in CASES:
                    md = json.loads((V2_SHORT/case/'metadata.json').read_text())
                    d0, d1 = md['target_times'][0][:10], md['target_times'][1][:10]
                    i0, i1 = tix[d0], tix[d1]; assert i1 == i0+1
                    torch.manual_seed(0)
                    rep = lambda x: x[None].expand(M, *x.shape).contiguous()
                    state = model.initialize(rep(ctx.A(i0)), rep(ctx.A(i1)))
                    init = [raw(i1, c) for c in (T, U, V)]
                    for k in range(1, SHORT_STEPS+1):
                        t = i1+k
                        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                            state = model.advance(state, rep(ctx.Fo(t-2)), rep(ctx.Fo(t-1)), torch.full((M,), float(ctx.phase[t]), device=dev), rep(ctx.Fo(t)))
                        g = [raw(t, c) for c in (T, U, V)]
                        P = torch.stack([phys(state[1][m], ctx.phase[t])[[T, U, V]] for m in range(M)])   # (M, 3, H, W); fills phys.cache[phase]
                        assert torch.isfinite(P).all(), (name, case, k)
                        cl = [torch.where(mask2[c], phys.cache[int(ctx.phase[t])][c], 0.) for c in (T, U, V)]   # training climatology
                        sc, vc = rmse(cl, g); sp, vp = rmse(init, g)
                        sm = [rmse(P[m], g) for m in range(M)]
                        s, v = float(np.mean([x[0] for x in sm])), float(np.mean([x[1] for x in sm]))   # member-mean RMSE (= the plain score when M == 1)
                        row = dict(model=name, case=case, lead_days=5*k, target_time=times[t], sst_rmse=s, velocity_rmse=v,
                                   clim_sst_rmse=sc, clim_velocity_rmse=vc, persist_sst_rmse=sp, persist_velocity_rmse=vp)
                        if flowdir:
                            em = P.mean(0); es, ev_ = rmse(em, g)
                            det = phys(model.mu[0], ctx.phase[t])[[T, U, V]]; ds, dv = rmse(det, g)
                            var = P.var(0, unbiased=True) if M > 1 else torch.zeros_like(em)
                            row.update(ensmean_sst_rmse=es, ensmean_velocity_rmse=ev_, det_sst_rmse=ds, det_velocity_rmse=dv,
                                       spread_sst=wmean(var[0])**.5, spread_velocity=(wmean(var[1]+var[2]))**.5,
                                       crps_sst=fair_crps(P[:, 0], g[0]) if M > 1 else float('nan'))
                        rows.append(row)
                df = pd.DataFrame(rows); df.to_csv(out/'short_metrics.csv', index=False)
                v2 = pd.read_csv(V2_SHORT/'quick_metrics.csv'); v2 = v2[v2.case.isin(CASES)]
                mj = df.groupby('lead_days')[['sst_rmse', 'velocity_rmse', 'clim_sst_rmse', 'persist_sst_rmse']].mean()
                mv = v2.groupby('lead_days')[['sst_rmse', 'velocity_rmse']].mean()
                summary['short'] = {int(L): dict(jepa_sst=float(mj.loc[L, 'sst_rmse']), jepa_vel=float(mj.loc[L, 'velocity_rmse']),
                                                 clim_sst=float(mj.loc[L, 'clim_sst_rmse']), persist_sst=float(mj.loc[L, 'persist_sst_rmse']),
                                                 **({'v2_sst': float(mv.loc[L, 'sst_rmse']), 'v2_vel': float(mv.loc[L, 'velocity_rmse'])} if L in mv.index else {}))
                                    for L in (5, 10, 30, 60, 90, 180, 360) if L in mj.index}
                if flowdir:
                    mf = df.groupby('lead_days').mean(numeric_only=True)
                    for L in summary['short']:
                        r = mf.loc[L]
                        summary['short'][L].update(ensmean_sst=float(r.ensmean_sst_rmse), ensmean_vel=float(r.ensmean_velocity_rmse),
                                                   det_sst=float(r.det_sst_rmse), det_vel=float(r.det_velocity_rmse), crps_sst=float(r.crps_sst),
                                                   spread_skill_sst=float(np.sqrt((M+1)/M)*np.sqrt((df[df.lead_days == L].spread_sst**2).mean())/np.sqrt((df[df.lead_days == L].ensmean_sst_rmse**2).mean())))
                print(name, 'SHORT', json.dumps(summary['short']), flush=True)
            if 'long' in parts:
                t0 = tix['2014-10-20']; ids = np.arange(t0, t0+598)
                assert times[ids[-1]] == '2022-12-24' and times[t0-2:t0] == ['2014-10-10', '2014-10-15']
                assert not set(ids.tolist()) & set(ctx.meta['train_indices']) and not set(ids.tolist()) & set(ctx.meta['selection_indices'])
                anchors = np.lib.format.open_memmap(out/'anchors.tmp.npy', mode='w+', dtype=np.float16, shape=(598, 77, 180, 360))
                torch.manual_seed(0)
                state = model.initialize(ctx.A(t0-2)[None], ctx.A(t0-1)[None]); rows = []
                for j, t in enumerate(ids):
                    t = int(t)
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        state = model.advance(state, ctx.Fo(t-2)[None], ctx.Fo(t-1)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
                    a = state[1][0].float(); nonfinite = int((~torch.isfinite(a)).sum())
                    anchors[j] = a.clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
                    rows.append(dict(pentad_index=j+2, time=times[t], nonfinite_count=nonfinite, **bands.compute(phys(torch.nan_to_num(a), ctx.phase[t]))))
                anchors.flush(); del anchors; (out/'anchors.tmp.npy').rename(out/'anchors.npy')
                df = pd.DataFrame(rows); df.to_csv(out/'long_scalar_diagnostics.csv', index=False)
                ref = pd.read_csv(V2_LONG/'reference_diagnostics.csv'); v2 = pd.read_csv(V2_LONG/'scalar_diagnostics.csv')
                ref = ref[ref.pentad_index >= 2].reset_index(drop=True)          # reference also lists the 2 initial frames
                for d in (ref, v2):
                    assert len(d) == len(df) and [str(x)[:10] for x in d.time] == list(df.time), 'v2 / reference dates differ'
                yrs = np.arange(len(df))*5/365.25
                def slope(x): return float(np.polyfit(yrs[:len(x)], np.asarray(x, dtype=np.float64)/1e21, 1)[0])
                summary['long'] = {k: dict(jepa=slope(df[k]), v2=slope(v2[k]) if k in v2 else None, truth=slope(ref[k]) if k in ref else None)
                                   for k in ('ohc_total_J', 'ohc_0_700m_J', 'ohc_700_2000m_J', 'ohc_2000m_plus_J')}
                summary['long']['units'] = 'ZJ/yr linear trend over the 598 pentads'
                summary['long']['nonfinite_total'] = int(df.nonfinite_count.sum())
                summary['long']['final_surface_ke'] = dict(jepa=float(df.surface_ke_m2s2.iloc[-1]), v2=float(v2.surface_ke_m2s2.iloc[-1]), truth=float(ref.surface_ke_m2s2.iloc[-1]) if 'surface_ke_m2s2' in ref else None)
                print(name, 'LONG', json.dumps(summary['long']), flush=True)
        summary['seconds'] = time.monotonic()-t_start
        (out/'summary.json').write_text(json.dumps(summary, indent=2))
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
    import sys                                             # 2026-12-16 night: results/NAME/then.sh (if any) continues in the same GPU allocation, once
    for n_ in [x.split('=', 1)[0] for x in sys.argv[1:] if '=' in x and not x.startswith('--')]:
        t_ = ev.C/'results'/n_/'then.sh'
        if t_.exists():
            t_.rename(t_.with_name('then_started.sh')); print('CONTINUE', n_, flush=True); os.execv('/bin/bash', ['bash', str(t_.with_name('then_started.sh'))])
