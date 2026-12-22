"""Does the JEPA's decoded heat respond to the forcing? Same definition as replay_normdelta_2026-11-11/forcing_swap/analyze.py.
1. SWAP: 5-yr (365-step) runs from OM4 states of Jan 1990 and Jan 2010 under 1990-94 and 2010-14 forcing (all 4 combinations;
   first predicted pentad = first one on/after 13 January). Change = year-5 mean minus first predicted pentad of 0-2000 m heat (ZJ).
   era difference = matched 2010 run - matched 1990 run (OM4, same code, printed alongside; Samudra log value for OM4: 41.7).
   pure forcing effect = same initial state, 2010 minus 1990 forcing.
2. +1 W/m2: 598 steps from 2014-10-20, uniform hfds +1 W/m2 on wet cells minus control: decoded full-depth heat gained / heat
   added, at year 1 and year 8 (means over those years); also the share held below 700 m.
Both eras are training years for the v2-split models, as for Samudra: this is a response test, not a skill test.
usage: c_forcing_swap.py NAME=CKPT_OR_RUN ...  (old-split models: DBG_CACHE=<that campaign's cache>)  out: results/debug/swap_<NAME>.{json,npz}"""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
torch.set_grad_enabled(False)
dz = np.array([5, 10, 15, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1000, 1000.]); bot = dz.cumsum(); top = bot-dz
ov = lambda a, b: torch.tensor(np.clip(np.minimum(bot, b)-np.maximum(top, a), 0, None), dtype=torch.float64)
CELL = torch.tensor(6.371e6**2*np.deg2rad(1.)**2*np.cos(np.deg2rad(geo['lat']))[:, None]*np.ones((1, 360)))
CT = (W77[38:57] > 0).double()*std[38:57, None, None].double()*1025*3850*1e-21*CELL              # ZJ per m per normalized T
DEP = torch.stack([ov(0, 700), ov(0, 2000), ov(0, 1e5)])
def heat(x): return (torch.einsum('bkhw,khw->bk', x[:, 38:57].double(), CT)@DEP.T).numpy()          # (b,3): 0-700, 0-2000, full
first = lambda y: next(i for i, t in enumerate(times) if t >= f'{y}-01-13')
i90, i10 = first(1990), first(2010); N = 365
assert phase[i90] == phase[i10], (times[i90], times[i10])
RUN = [('F1990_S1990', i90, i90), ('F2010_S2010', i10, i10), ('F2010_S1990', i10, i90), ('F1990_S2010', i90, i10)]
fi = np.array([r[1] for r in RUN]); si = np.array([r[2] for r in RUN])
clim90 = None
chg = lambda h: h[-73:].mean(0)-h[0]
om4 = {y: np.concatenate([heat(X(np.arange(i+j, min(i+j+5, i+N)))) for j in range(0, N, 5)]) for y, i in (('1990', i90), ('2010', i10))}
tr8 = np.concatenate([heat(X(np.arange(T_TEST0+j, min(T_TEST0+j+5, T_TEST0+598)))) for j in range(0, 598, 5)])
print('OM4 0-2000 m 5-yr change: 1990', round(chg(om4['1990'])[1], 1), '2010', round(chg(om4['2010'])[1], 1), 'difference', round((chg(om4['2010'])-chg(om4['1990']))[1], 1), flush=True)
for arg in sys.argv[1:]:
    name, ck = arg.split('='); m = load(ck); t0 = time.time()
    st = m.initialize(X(si-2), X(si-1)); H = []
    for k in range(N): st = advance(m, st, fi+k); H.append(heat(st[1]))
    H = np.stack(H, 1)                                                                          # (4 runs, steps, 3)
    c = {r[0]: chg(H[j]) for j, r in enumerate(RUN)}; print(name, 'swap done', round(time.time()-t0), 's', flush=True)
    fstd = float(m.flux_hfds_std); area = float((m.flux_area).sum()); wet = (m.flux_area > 0).float()
    bump = torch.zeros(2, 3, 180, 360); bump[1, 2] = wet/fstd; FB = lambda t: FF([t, t])+bump
    s2 = m.initialize(X([T_TEST0-2]*2), X([T_TEST0-1]*2)); P = []
    for k in range(598):
        t = T_TEST0+k; s2 = m.advance(s2, FB(t-2), FB(t-1), torch.full((2,), float(phase[t])), FB(t)); P.append(heat(s2[1]))
    P = np.stack(P, 1); add = (np.arange(598)+1)*area*5*86400e-21; fr = (P[1]-P[0])/add[:, None]; yr = np.arange(598)*5/365.25
    o = dict(name=name, checkpoint=ck, depth=['0-700', '0-2000', 'full'], om4_change={y: chg(v).tolist() for y, v in om4.items()}, change={k: v.tolist() for k, v in c.items()},
             era_difference=(c['F2010_S2010']-c['F1990_S1990']).tolist(), om4_era_difference=(chg(om4['2010'])-chg(om4['1990'])).tolist(),
             forcing_effect_S1990=(c['F2010_S1990']-c['F1990_S1990']).tolist(), forcing_effect_S2010=(c['F2010_S2010']-c['F1990_S2010']).tolist(),
             matched_drift={y: (c[f'F{y}_S{y}']-chg(om4[y])).tolist() for y in ('1990', '2010')},
             heat_added_zj={'yr1': float(add[:73].mean()), 'yr8': float(add[511:584].mean())}, stored_yr1=fr[:73].mean(0).tolist(), stored_yr8=fr[511:584].mean(0).tolist(),
             trend_2014_22={'model': [float(np.polyfit(yr, P[0][:, j], 1)[0]) for j in range(3)], 'om4': [float(np.polyfit(yr, tr8[:, j], 1)[0]) for j in range(3)]})
    (D/f'swap_{name}.json').write_text(json.dumps(o, indent=1)); np.savez(D/f'swap_{name}.npz', H=H, P=P, om4_1990=om4['1990'], om4_2010=om4['2010'], truth8=tr8, added=add)
    f = lambda v: round(v[1], 1)
    print(name, '0-2000 m: change F90S90', f(o['change']['F1990_S1990']), 'F10S10', f(o['change']['F2010_S2010']), '| era difference', f(o['era_difference']), '| same-state forcing effect', f(o['forcing_effect_S1990']), f(o['forcing_effect_S2010']),
          '| +1 W/m2 stored yr1/yr8 (full)', round(o['stored_yr1'][2], 2), round(o['stored_yr8'][2], 2), '| trend 2014-22', round(o['trend_2014_22']['model'][1], 2), 'OM4', round(o['trend_2014_22']['om4'][1], 2), round(time.time()-t0), 's', flush=True)
