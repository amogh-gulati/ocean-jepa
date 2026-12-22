"""12-quantity line plots in the replay_buffer/figure_sets layout (01_scalar_diagnostics_grid), 2026-12-17 -> figures_authors_r4/21_grid_8yr.png, 22_grid_100yr.png, 23_heat_painting_100yr.png.
Anomalies from the 1975-2013 seasonal cycle plus its annual mean; thick = 1-yr running mean, thin = every five days. OHC change is relative to OM4's first year, rho 1025, cp 3850."""
import sys; sys.argv = sys.argv[:1]
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, paper_metrics as P, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
s = P.s; D = P.C/'results/century'; O = P.C/'figures_authors_r4'; lat = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None]
V = {b: np.array([(P.WT[b][k]*P.area).sum() for k in range(19)], 'f8') for b in P.B}; V['0-2000'] = V['0-700']+V['700-2000']; V['all'] = V['0-2000']+V['2000+']; mk = 5.101e14/P.area.sum()
cl = np.array([(np.asarray(s.REF['clim'][c], 'f8').mean(0)*(s.mask[c] > 0)*lat).sum()/((s.mask[c] > 0)*lat).sum() for c in range(77)])
def q(M, k):
    v, b = k.split()
    if v == 'zos': return M[:, 76]+cl[76]
    if v == 'sst': return M[:, 38]+cl[38]
    c = {'T': 38, 'O': 38, 'S': 57}[v]; w = V[b]; a = M[:, c:c+19]@w
    return a*1025*3850*mk*1e-21 if v == 'O' else a/w.sum()+cl[c:c+19]@w/w.sum()
Q = (('T all', 'Mean temperature (°C)'), ('S all', 'Mean salinity (psu)'), ('T 0-700', 'Temperature, 0–700 m (°C)'), ('T 0-2000', 'Temperature, 0–2,000 m (°C)'), ('T 2000+', 'Temperature, below 2,000 m (°C)'), ('S 0-700', 'Salinity, 0–700 m (psu)'),
     ('S 0-2000', 'Salinity, 0–2,000 m (psu)'), ('S 2000+', 'Salinity, below 2,000 m (psu)'), ('O 0-700', 'Heat change, 0–700 m (ZJ)'), ('O 0-2000', 'Heat change, 0–2,000 m (ZJ)'), ('O 2000+', 'Heat change, below 2,000 m (ZJ)'), ('zos x', 'Mean sea level (m)'))
run = lambda x: np.convolve(x, np.ones(73)/73, 'valid')
def grid(name, title, sub, R, truth, yr0, xl, wrap=None, pick=None):
    f, ax = plt.subplots(2 if pick else 4, 3, figsize=(15, 6.9) if pick else (15, 12.9), sharex=True); f.subplots_adjust(left=.06, right=.985, top=.865 if pick else .85, bottom=.085 if pick else .05, hspace=.25 if pick else .3, wspace=.24)   # pick: six larger panels, no title, for a slide
    for a, (k, t) in zip(ax.ravel(), [z for z in (('sst x', 'Surface temperature (°C)'),)+Q if z[0] in pick] if pick else Q):
        o = q(truth, k); r0 = o[:73].mean() if k[0] == 'O' else 0.
        for M, n, c, lw in R:
            y = q(M, k)-r0; x = yr0+(np.arange(len(y))+1)*5/365; a.plot(x, y, color=c, lw=.5, alpha=.28); m = run(y); xm = x[36:36+len(m)]
            if wrap and n.startswith('OM4'): m, xm = m.copy(), xm.copy(); [m.__setitem__(slice(max(0, w-73), w), np.nan) for w in wrap]
            a.plot(xm, m, color=c, lw=lw, zorder=4 if n.startswith('OM4') else 3)
        a.set_title(t, loc='left', fontsize=12.5, fontweight='bold'); a.grid(color='#e6e6e6', lw=.8); a.spines[['top', 'right']].set_visible(False); a.tick_params(labelsize=10, colors='#555'); a.ticklabel_format(axis='y', useOffset=False)
        if wrap: [a.axvline(yr0+w*5/365, color='#999', lw=.9, ls=':') for w in wrap]
    for a in ax[-1]: a.set_xlabel(xl, fontsize=11)
    if not pick: f.text(.012, .985, title, fontsize=19, fontweight='bold', va='top'); f.text(.012, .953, sub, fontsize=11.5, color='#555', va='top', linespacing=1.35)
    f.legend([plt.Line2D([], [], color=c, lw=3) for _, _, c, _ in R], [n for _, n, _, _ in R], loc='upper left', bbox_to_anchor=(.006, .995 if pick else .914), ncol=4, frameon=False, fontsize=15 if pick else 12); f.savefig(O/name, dpi=170, facecolor='w'); plt.close(f)
e = {k: np.load(D/f'eight_{k}.npz')['M'] for k in ('OM4', 'v2paper', 'J2R3FLW512_s15', 'VJ2FLW512D_s15', 'HEAT2FLW512_VJ2_s15')}; tr = lambda x: np.polyfit(np.arange(len(x))*5/365.25, x, 1)[0]
for k in e: print('8yr', k, {b: round(float(tr(q(e[k], 'O '+b))), 2) for b in ('0-700', '0-2000', '2000+', 'all')})
BK, OR, GR, PU = '#191919', '#f47230', '#00b894', '#8b5cd6'
grid('21_grid_8yr.png', 'Eight years: heat uptake is still not solved', 'Global means, October 2014 to December 2022, seasonal cycle removed. Thick lines are one-year running means, thin lines every five days.\nBoth JEPAs use the big sampling decoder. V-JEPA is shown without heat painting, which sets the heat total by rule.',
     [(e['OM4'], 'OM4 (truth)', BK, 2.8), (e['v2paper'], 'Samudra 2 (authors’ run)', OR, 2.2), (e['J2R3FLW512_s15'], 'JEPA', GR, 2.2), (e['VJ2FLW512D_s15'], 'V-JEPA', PU, 2.2)], e['OM4'], 0, 'Years since October 2014')
grid('21_slide_8yr.png', 'Eight years: heat uptake is still not solved', 'Global means, October 2014 to December 2022, seasonal cycle removed. Thick lines are one-year running means, thin lines every five days.\nBoth JEPAs use the big sampling decoder. V-JEPA is shown without heat painting, which sets the heat total by rule.',
     [(e['OM4'], 'OM4 (truth)', BK, 2.8), (e['v2paper'], 'Samudra 2 (authors’ run)', OR, 2.2), (e['J2R3FLW512_s15'], 'JEPA', GR, 2.2), (e['VJ2FLW512D_s15'], 'V-JEPA', PU, 2.2)], e['OM4'], 0, 'Years since October 2014', pick=('T 0-700', 'S 0-700', 'O 0-700', 'O 0-2000', 'O 2000+', 'zos x'))
c = {k: np.load(D/f'{k}.npz') for k in ('J2R3_s15', 'VJ2_s15', 'HEAT2_VJ2_s15')}; S = {k: c[k]['series'][:, 0, :77] for k in c}; T = c['J2R3_s15']['series'][:, 1, :77]; W = [3502, 7004]
z = np.load(D/'S2PAPER.npz'); ph = np.asarray(s.REF['geo']['phase']).astype(int); n = len(z['phys']); w = (s.mask > 0)*lat; w = w/np.maximum(w.sum((1, 2), keepdims=True), 1e-9)
cm = np.stack([(np.asarray(s.REF['clim'][c], 'f8')*w[c]).sum((1, 2)) for c in range(77)], 1); S2 = z['phys']-cm[ph[(np.arange(n)+2) % len(ph)]]   # tool's prediction i is pentad i+2 of the repeated record
print('S2 steps', n, 'finite', np.isfinite(S2).all(), 'first-year SST anomaly S2/OM4', S2[:73, 38].mean().round(3), T[:73, 38].mean().round(3))
d0 = np.asarray(s.REF['clim'][38], 'f8').mean(0); om = (s.mask[38] > 0)
for y in (1, 25, 50, 75, 100):
    if y <= len(z['sst_year']): print('  SST map error yr', y, 'S2', round(float(np.abs(z['sst_year'][y-1]-d0-c['J2R3_s15'][f'tsst_{y}'])[om].mean()), 3), 'JEPA', round(float(c['J2R3_s15']['sst_map_err'][y-1]), 3), 'climate', round(float(c['J2R3_s15']['clim_err'][y-1]), 3))
for k, M in (('S2', S2), ('JEPA', S['J2R3_s15']), ('OM4', T)): print('  ', k, 'by decade: SST', [round(float(M[i*730:(i+1)*730, 38].mean()), 2) for i in range(10)], 'heat', [round(float(q(M, 'O all')[i*730:(i+1)*730].mean()-q(T, 'O all')[:73].mean())) for i in range(10)])
RR = [(T, 'OM4 (truth, repeated)', BK, 2.2), (S2, 'Samudra 2 (authors’ model, our run)', OR, 2.2), (S['J2R3_s15'], 'JEPA', GR, 2.2)]
TT = ('100 years: Samudra 2 and JEPA both stay stable', 'Global means, free run from January 1975 with no corrections, seasonal cycle removed. The 1975–2022 winds and heat flux are repeated; dotted lines\nmark each restart, where OM4 jumps back to 1975 but the models carry on.')
grid('22_grid_100yr.png', *TT, RR, T, 0, 'Model year', W)
grid('22_slide_100yr.png', *TT, RR, T, 0, 'Model year', W, pick=('sst x', 'S 0-700', 'O 0-700', 'O 0-2000', 'O 2000+', 'zos x'))
f, ax = plt.subplots(1, 3, figsize=(15, 5.2)); f.subplots_adjust(left=.055, right=.985, top=.7, bottom=.13, wspace=.22); x = (np.arange(7300)+1)*5/365; C3 = (('J2R3_s15', 'JEPA', GR), ('VJ2_s15', 'V-JEPA', PU), ('HEAT2_VJ2_s15', 'V-JEPA + heat painting', '#c5341a'))
sst = lambda M: M[:, 38]; om = run(sst(T)); [om.__setitem__(slice(max(0, w-73), w), np.nan) for w in W]; ax[0].plot(x[36:36+len(om)], om, color=BK, lw=2); ax[2].plot(x[36:36+len(om)], [np.nan]*len(om))
hm = run(q(T, 'O all')-q(T, 'O all')[:73].mean()); [hm.__setitem__(slice(max(0, w-73), w), np.nan) for w in W]; ax[1].plot(x[36:36+len(hm)], hm, color=BK, lw=2)
for k, n, col in C3: ax[0].plot(x[36:36+len(om)], run(sst(S[k])), color=col, lw=2.2); ax[1].plot(x[36:36+len(om)], run(q(S[k], 'O all')-q(T, 'O all')[:73].mean()), color=col, lw=2.2); ax[2].plot(np.arange(1, 101), c[k]['sst_map_err'], color=col, lw=2.2)
ax[2].plot(np.arange(1, 101), c['J2R3_s15']['clim_err'], color='#888', lw=1.6, ls='--')
for a, t in zip(ax, ('Surface temperature anomaly (°C)', 'Total heat change (ZJ)', 'Surface temperature map error (°C)')): a.set_title(t, loc='left', fontsize=12.5, fontweight='bold'); a.grid(color='#e6e6e6'); a.spines[['top', 'right']].set_visible(False); a.set_xlabel('Model year'); [a.axvline(w*5/365, color='#999', lw=.9, ls=':') for w in W]
T1 = f.text(.012, .975, 'With heat painting, the surface drifts 2.6 °C too warm in 100 years', fontsize=19, fontweight='bold', va='top'); T2 = f.text(.012, .885, 'Free run from January 1975, 1975–2022 forcing repeated (restarts dotted). One-year running means; map error is one value a year.', fontsize=11.5, color='#555', va='top')
f.legend([plt.Line2D([], [], color=z, lw=3, ls=l) for z, l in ((BK, '-'), (GR, '-'), (PU, '-'), ('#c5341a', '-'), ('#888', '--'))], ['OM4 (truth, repeated)', 'JEPA', 'V-JEPA', 'V-JEPA + heat painting', 'Error of the average climate'], loc='upper left', bbox_to_anchor=(.006, .845), ncol=5, frameon=False, fontsize=11.5); f.savefig(O/'23_heat_painting_100yr.png', dpi=170, facecolor='w'); T1.remove(); T2.remove(); f.savefig(O/'23_slide_heat_painting_100yr.png', dpi=170, facecolor='w', bbox_inches='tight')
for k in S:
    y = sst(S[k]); h = q(S[k], 'O all'); print('100yr', k, 'SST anomaly by decade', [round(float(y[i*730:(i+1)*730].mean()), 2) for i in range(10)], 'map err yr 1/25/50/75/100', [round(float(c[k]['sst_map_err'][i-1]), 3) for i in (1, 25, 50, 75, 100)], 'heat last decade', round(float(h[-730:].mean()-h[:73].mean())), 'zos last', round(float(S[k][-730:, 76].mean()), 4), 'max std', round(float(c[k]['series'][:, 0, 77].max()), 1), 'S drift last decade', round(float((q(S[k], 'S all')[-730:].mean()-q(T, 'S all').mean())), 5))
print('OM4', [round(float(sst(T)[i*730:(i+1)*730].mean()), 2) for i in range(10)], 'clim err', [round(float(c['J2R3_s15']['clim_err'][i-1]), 3) for i in (1, 25, 50, 75, 100)])
