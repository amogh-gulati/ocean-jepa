"""Held-out 1990-1997 scorecard for native 1-degree models, matched to the 4-deg SG scorecard definitions.

usage: evaluate.py NAME=CKPT ...   -> results/scorecard.json (merged by name)

  * 8-yr SST mean-map MAE [C]: 1-deg, unweighted over wet cells, 582 frames from 1990-01-13, truth = raw OM4 thetao_0
    (scorecard_mh.py), plus per-year maps;
  * short lead from Samudra's 28 quarterly starts (1990-01 .. 1996-10) at 40/90/180/360 d: 4-deg RMSE (wet-area
    pooled 4x4 blocks, block-weighted, anchor units -> SST in C) for SST, SSH, upper uv, all 77, and the 1-deg
    area-weighted SST RMSE [C];
  * within-year local variance ratios (model / truth, 7 full years) per group and region, both on 4x4-pooled means
    (the 4-deg scorecard's definition) and at 1 deg;
  * heat placement: OLS trends [ZJ/yr] of heat anomaly by depth band and latitude band (heat_placement.py), the total
    with the fixed climatology (scorecard heat_trend), and the same for salt (psu 1e15 m3 / yr);
  * stability: largest |SST error| of any cell over the run [C].
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import NativeJEPA, geometry, TH, SO   # noqa: E402
import train   # noqa: E402

C = train.C; CACHE = train.CACHE
SAM_SHORT = Path('/scratch/ag11542/ocean/replay_buffer/jepa_vs_v2_scorecard_2026-10-15/results/samudra_mh/short')
CASES = [f'{y:04d}-{m:02d}' for y in range(1990, 1997) for m in (1, 4, 7, 10)]
LEADS = (40, 90, 180, 360)
SST = 38
BOXES = dict(gulf_stream=((30, 45), (-80, -40)), kuroshio=((28, 42), (130, 170)), equator=((-5, 5), (-180, 180)))
BANDS = dict(south_90_30S=(-90, -30), tropics_30S_30N=(-30, 30), north_30_90N=(30, 90))
DEPTH = dict(upper_0_650m=range(0, 10), mid_650_2000m=range(10, 14), deep_2000m_plus=range(14, 19))
R_EARTH, RHO, CP = 6.371e6, 1025., 3850.
dev = 'cuda'


def groups(names):
    g = dict(uv_upper=[], uv_deep=[], t_upper=[], t_deep=[], s_all=[], zos=[], sst=[SST])
    for i, n in enumerate(names):
        v, _, k = n.partition('_')
        if n == 'zos': g['zos'].append(i)
        elif v in ('uo', 'vo'): g['uv_upper' if int(k) < 7 else 'uv_deep'].append(i)
        elif v == 'thetao': g['t_upper' if int(k) < 7 else 't_deep'].append(i)
        else: g['s_all'].append(i)
    return g


def trend(series, times):
    d = [datetime.date.fromisoformat(t) for t in times]
    return float(np.polyfit(np.array([(u-d[0]).days for u in d])/365.25, series, 1)[0])


class Ctx:
    def __init__(self):
        self.meta = json.loads((CACHE/'prepared.json').read_text()); self.geo = np.load(CACHE/'geometry.npz')
        self.cfg = json.loads((C/'configs/baseline.json').read_text())
        self.times = np.array(self.meta['times'])
        self.a = np.load(CACHE/'anchors.npy', mmap_mode='r'); self.f = np.load(CACHE/'forcing.npy', mmap_mode='r')
        self.phase = self.geo['phase']
        names = self.meta['variables']
        self.std = torch.tensor([self.meta['stats'][n]['std'] for n in names], device=dev)
        self.mask = torch.tensor(self.geo['mask'], device=dev); self.area = torch.tensor(self.geo['area'], device=dev)
        self.w1 = self.mask*self.area                                                      # (77,180,360)
        self.w4 = F.avg_pool2d(self.w1[None], 4)[0]*16                                    # (77,45,90) block wet area
        clim = np.load(CACHE/'climatology.npy', mmap_mode='r')
        self.clim_sst = torch.tensor(clim[SST].astype(np.float32), device=dev)
        lat = np.deg2rad(self.geo['lat'])
        cell = (R_EARTH**2*np.deg2rad(1.)**2*np.cos(lat))[:, None]*np.ones((1, 360))
        self.vol = torch.tensor(np.stack([cell*self.geo['mask'][38+j]*self.geo['dz'][j] for j in range(19)]), device=dev, dtype=torch.float64)   # (19,180,360) m3; so shares the masks
        self.clim_heat = np.array([sum(float((clim[38+j, p].astype(np.float64)*self.vol[j].cpu().numpy()).sum()) for j in range(19)) for p in range(73)])
        self.lat1 = torch.tensor(self.geo['lat'], device=dev); lon = (torch.tensor(self.geo['lon'], device=dev)+180) % 360-180
        self.box1 = {k: (((self.lat1 >= a) & (self.lat1 <= b))[:, None] & ((lon >= c) & (lon <= d))[None]).float() for k, ((a, b), (c, d)) in BOXES.items()}
        lat4 = self.lat1.reshape(45, 4).mean(1)                                           # same as scorecard masks_for
        lon4 = (torch.tensor(self.geo['lon'], device=dev).reshape(90, 4).mean(1)+180) % 360-180
        self.box4 = {k: (((lat4 >= a) & (lat4 <= b))[:, None] & ((lon4 >= c) & (lon4 <= d))[None]).float() for k, ((a, b), (c, d)) in BOXES.items()}
        self.G = groups(names)
        self.root = zarr.open(str(Path(self.cfg['data_root'])/'OM4.zarr'), 'r')

    def A(self, t):
        return torch.tensor(np.asarray(self.a[t], dtype=np.float32), device=dev)

    def Fo(self, t):
        return torch.tensor(np.asarray(self.f[t], dtype=np.float32), device=dev)

    def pool4(self, x):
        """wet-area weighted 4x4 block means of (..., 77, 180, 360) anchors"""
        return F.avg_pool2d(x*self.w1, 4)*16/self.w4.clamp_min(1e-12)

    def truth_sst(self, t):
        x = np.asarray(self.root['thetao_0'][int(self.geo['source_indices'][t])], dtype=np.float64)
        return np.where(self.geo['mask'][SST] > 0, np.nan_to_num(x), 0)

    def content(self, a):
        """(19,) heat ZJ and (19,) salt psu*1e15 m3 anomaly per level, plus per band/depth, of (77,180,360) anchors."""
        h = a[TH].double()*self.std[TH, None, None].double()*self.vol*RHO*CP*1e-21
        s = a[SO].double()*self.std[SO, None, None].double()*self.vol*1e-15
        return h, s


def load(ck):
    if ck.startswith('token:'):                 # 2026-12-16: token-latent LeWM/SADL JEPA (token_jepa.py)
        from token_jepa import load as tk_load
        return tk_load(ck, dev)
    if '+ndfield:' in ck:                      # 2026-12-16: frozen JEPA + field-aware normalized-delta readout (nd_field.py)
        from nd_field import load as nd_load
        return nd_load(ck, dev)
    d = torch.load(ck, map_location=dev, weights_only=False)
    ctx_meta = json.loads((CACHE/'prepared.json').read_text())
    m = NativeJEPA(d['config'], *geometry(ctx_meta, np.load(CACHE/'geometry.npz'))).to(dev)
    m.load_state_dict(d['state_dict']); m.eval()
    return m, d['epoch']


def ratios(P, T, w, G, boxes):
    out = {}
    for r, msk in dict(globe=torch.ones_like(w[0]), **boxes).items():
        for g, ch in G.items():
            vp, vt = P[:, ch].var(0, unbiased=False), T[:, ch].var(0, unbiased=False)
            ww = (w*msk)[ch]
            out[f'{r}/{g}'] = float((vp*ww).sum()/(vt*ww).sum().clamp_min(1e-12))
    return out


@torch.no_grad()
def long_run(ctx, model):
    ids = np.flatnonzero((ctx.times >= ctx.cfg['evaluation_start']) & (ctx.times <= ctx.cfg['evaluation_end']))
    assert len(ids) == 582 and ctx.times[ids[0]] == '1990-01-13'
    t0 = int(ids[0])
    state = model.initialize(ctx.A(t0-2)[None], ctx.A(t0-1)[None])
    sum_p = torch.zeros(180, 360, device=dev, dtype=torch.float64); sum_t = np.zeros((180, 360))
    ysum_p, ysum_t, yearly = torch.zeros_like(sum_p), np.zeros((180, 360)), []
    P1, T1, years = [], [], []
    lev_h, lev_s, lev_ht, lev_st, tot = [], [], [], [], []
    worst, where, hot = 0., None, torch.zeros(19, 180, 360, dtype=torch.bool, device=dev)
    wet = ctx.geo['mask'][SST] > 0
    band = {b: ((ctx.lat1 >= a) & (ctx.lat1 < c)).double()[:, None] for b, (a, c) in BANDS.items()}
    def split(x):                                                             # (19,180,360) -> (19,) and band (19,)
        return x.sum((-2, -1)), {b: (x*m).sum((-2, -1)) for b, m in band.items()}
    for j, t in enumerate(ids):
        t = int(t)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = model.advance(state, ctx.Fo(t-2)[None], ctx.Fo(t-1)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
        p = state[1][0].float(); tr = ctx.A(t)
        sst = (ctx.clim_sst[int(ctx.phase[t])]+p[SST]*ctx.std[SST])*ctx.mask[SST]
        ts = ctx.truth_sst(t)
        sum_p += sst.double(); sum_t += ts; ysum_p += sst.double(); ysum_t += ts
        err = (p[TH]-tr[TH]).abs()*ctx.mask[TH]*ctx.std[TH, None, None]                  # (19,180,360) K, all levels
        hot |= err > 5
        e0 = float(err.max())
        if e0 > worst:
            k, iy, ix = np.unravel_index(int(err.argmax()), err.shape)
            worst, where = e0, dict(level=int(k), lat=float(ctx.geo['lat'][iy]), lon=float(ctx.geo['lon'][ix]), date=str(ctx.times[t]),
                                    pred_anom_K=float(p[38+k, iy, ix]*ctx.std[38+k]), truth_anom_K=float(tr[38+k, iy, ix]*ctx.std[38+k]),
                                    sst_error_K=float(((p[SST]-tr[SST]).abs()*ctx.mask[SST]).max()*ctx.std[SST]))
        h, s = ctx.content(p); ht, st = ctx.content(tr)
        lev_h.append(split(h)); lev_s.append(split(s)); lev_ht.append(split(ht)); lev_st.append(split(st))
        tot.append(float(h.sum())+ctx.clim_heat[int(ctx.phase[t])]*RHO*CP*1e-21)
        P1.append(p); T1.append(tr)
        if len(P1) == 73:
            P, T = torch.stack(P1), torch.stack(T1)
            years.append(dict(pooled4=ratios(ctx.pool4(P), ctx.pool4(T), ctx.w4, ctx.G, ctx.box4),
                              native1=ratios(P, T, ctx.w1, ctx.G, ctx.box1)))
            yearly.append(float(np.abs((ysum_p/73).cpu().numpy()-ysum_t/73)[wet].mean()))
            ysum_p.zero_(); ysum_t[:] = 0; P1, T1 = [], []
    n = len(ids)
    mae = float(np.abs((sum_p/n).cpu().numpy()-sum_t/n)[wet].mean())
    tl = list(ctx.times[ids])

    def placement(series):
        lev = torch.stack([x[0] for x in series]).cpu().numpy()                # (N,19)
        out = dict(level_trend=[trend(lev[:, k], tl) for k in range(19)], total=trend(lev.sum(1), tl))
        for dname, ks in DEPTH.items():
            out[dname] = trend(lev[:, list(ks)].sum(1), tl)
            for b in BANDS:
                bl = torch.stack([x[1][b] for x in series]).cpu().numpy()
                out[f'{b}/{dname}'] = trend(bl[:, list(ks)].sum(1), tl)
        return out
    heat, heat_t, salt, salt_t = placement(lev_h), placement(lev_ht), placement(lev_s), placement(lev_st)
    perr = lambda m, t: float(sum(abs(m[d]-t[d]) for d in DEPTH))
    hotmap = hot.any(0).cpu().numpy()                                          # cells with any level ever > 5 K error
    lat = ctx.geo['lat']; iy = np.nonzero(hotmap)[0]
    hot_regions = dict(arctic_gt66N=int((lat[iy] > 66).sum()), south_lt_60S=int((lat[iy] < -60).sum()),
                       mid_lat=int(((abs(lat[iy]) >= 20) & (lat[iy] <= 66) & (lat[iy] >= -60)).sum()), tropics=int((abs(lat[iy]) < 20).sum()),
                       shallow_lt_100m=int((ctx.geo['mask'][38+7][hotmap] == 0).sum()), total=int(hotmap.sum()))
    np.save(C/'results'/f'hotmap_{getattr(model, "_eval_name", "x")}.npy', hotmap)
    return dict(sst_mean_map_mae_1deg=mae, yearly_sst_map_mae=yearly, years=years, worst_cell_theta_error_K=worst, worst_cell=where, cells_ever_over_5K_by_level=hot.sum((1, 2)).tolist(), hot_regions=hot_regions,
                heat_trend_ZJ_yr=trend(tot, tl), heat=heat, heat_truth=heat_t, heat_placement_error=perr(heat, heat_t),
                salt=salt, salt_truth=salt_t, salt_placement_error=perr(salt, salt_t))


@torch.no_grad()
def short(ctx, model):
    starts = []
    for c in CASES:
        info = json.loads((SAM_SHORT/c/'done.json').read_text())
        h0, h1 = (t[:10] for t in info['initial_times'])
        t0 = list(ctx.times).index(h1)+1
        assert ctx.times[t0-2] == h0
        starts.append(t0)
    rows = {L: [] for L in LEADS}
    zi, G = ctx.meta['variables'].index('zos'), ctx.G
    for chunk in np.array_split(np.array(starts), 4):
        t0 = chunk
        state = model.initialize(torch.stack([ctx.A(t-2) for t in t0]), torch.stack([ctx.A(t-1) for t in t0]))
        for j in range(max(LEADS)//5):
            t = t0+j
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                state = model.advance(state, torch.stack([ctx.Fo(u-2) for u in t]), torch.stack([ctx.Fo(u-1) for u in t]),
                                      torch.tensor(ctx.phase[t], device=dev, dtype=torch.float32), torch.stack([ctx.Fo(u) for u in t]))
            if 5*(j+1) in LEADS:
                p = state[1].float(); tr = torch.stack([ctx.A(u) for u in t])
                p4, t4 = ctx.pool4(p), ctx.pool4(tr)
                for c in range(len(t)):
                    sq = (p4[c]-t4[c]).square(); w = ctx.w4
                    rm = lambda ch: float(((sq[ch]*w[ch]).sum()/w[ch].sum()).sqrt())
                    e1 = ((p[c, SST]-tr[c, SST])*ctx.std[SST]).square()*ctx.w1[SST]
                    rows[5*(j+1)].append(dict(sst4_c=rm([SST])*float(ctx.std[SST]), zos4=rm([zi]), uv_upper4=rm(G['uv_upper']), all77=rm(list(range(77))),
                                              sst1_c=float((e1.sum()/ctx.w1[SST].sum()).sqrt())))
    return {f'{L}d': {k: float(np.mean([r[k] for r in rows[L]])) for k in rows[L][0]} for L in LEADS}


def main():
    ctx = Ctx()
    path = C/'results/scorecard.json'
    res = json.loads(path.read_text()) if path.exists() else {}
    for arg in sys.argv[1:]:
        name, ck = arg.split('=', 1)
        model, epoch = load(ck); model._eval_name = name
        # stochastic models (noise_channels > 0) are scored as ONE member with a fixed noise seed; no-op otherwise
        torch.manual_seed(0); lr = long_run(ctx, model)
        torch.manual_seed(1); sh = short(ctx, model)
        res[name] = dict(checkpoint=ck, epoch=epoch, short=sh, **lr, stochastic_member_seed=0 if model.noise_channels else None,
                         selection_year_anchor=train.free_selection(model, ctx.meta['selection_indices'], torch.device(dev)))
        x = res[name]
        y8 = x['years'][-1]
        print(name, 'epoch', epoch, '8yr map', round(x['sst_mean_map_mae_1deg'], 3), 'heat trend', round(x['heat_trend_ZJ_yr'], 2),
              'placement', round(x['heat_placement_error'], 2), 'salt', round(x['salt_placement_error'], 3), 'worst', round(x['worst_cell_theta_error_K'], 2), x['worst_cell'], 'cells>5K', x['cells_ever_over_5K_by_level'], x['hot_regions'],
              '\n  short', {k: (round(v['sst4_c'], 3), round(v['sst1_c'], 3)) for k, v in x['short'].items()},
              '\n  yr7 var pooled4', {k: round(y8['pooled4'][k], 2) for k in ('globe/sst', 'globe/uv_upper', 'gulf_stream/uv_upper', 'globe/zos')},
              '\n  yr7 var native1', {k: round(y8['native1'][k], 2) for k in ('globe/sst', 'globe/uv_upper', 'gulf_stream/uv_upper', 'globe/zos')}, flush=True)
        path.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
