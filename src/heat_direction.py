"""2026-12-18: is each model's upper-ocean (0-700 m) heat content going UP and DOWN in the same years as OM4? Free runs started from OM4.
full: 1975-2022 forcing from 1975-01 (results/century*, first 47 years, i.e. one pass, mostly training years); eval: 2014-10..2022-12 from OM4 2014-10 (first 8 years, unseen).
Heat from area means per level (cos-lat weights, wet cells) x wet area x thickness inside 0-700 m x rho cp (1025 x 3850). Annual means of 73 pentads; year-to-year change."""
import sys, csv, json, numpy as np; from pathlib import Path
C = Path(__file__).resolve().parents[1]; R = C/'results'; g = np.load(C/'cache/geometry.npz'); sys.path.insert(0, str(C/'scripts'))
area = np.asarray(g['area'], 'f8'); dz = np.asarray(g['dz'], 'f8'); dz = dz if dz.ndim == 3 else np.broadcast_to(dz.reshape(19, 1, 1), (19, 180, 360)); nom = dz.reshape(19, -1).max(1); top = np.r_[0, np.cumsum(nom)[:-1]]
W = np.array([(g['mask'][38+k] > 0).astype('f8').__mul__(area).sum()*max(0, min(top[k]+nom[k], 700)-top[k]) for k in range(19)])*1025*3850*(np.pi/180*6.371e6)**2/1e21   # area is cos(lat) per 1x1 deg cell (max 1)   # ZJ per deg C of level-mean anomaly
H = lambda P: P[:, 38:57] @ W
yr = lambda h, n: np.array([h[i*73:(i+1)*73].mean() for i in range(n)])
def load(loop):
    J = lambda n: np.load(R/f'century_{loop}/{n}.npz')['series']
    if loop == 'full': base, n = R/'century', 47
    else: base, n = R/'century_eval', 8
    out = {'OM4': H(J('J2R3FLW512_s15')[:, 1]), 'JEPA': H(J('J2R3FLW512_s15')[:, 0]), 'V-JEPA': H(J('VJ2FLW512D_s15')[:, 0])}
    for k, f in (('Samudra 2', 'S2PAPER')): out[k] = H(np.load(base/f'{f}.npz')['phys'])
    return {k: yr(v, min(n, len(v)//73)) for k, v in out.items()}, n
res = {}
for loop in ('full', 'eval'):
    Y, n = load(loop); d0 = np.diff(Y['OM4']); cool = d0 < 0; years = (np.arange(1, n)+(1975 if loop == 'full' else 2014))
    print(f'\n== {loop}: {n} years; OM4 cools in {cool.sum()} of {len(d0)} year-to-year steps:', list(years[cool]) if loop == 'full' else '')
    for k, v in Y.items():
        if k == 'OM4': continue
        d = np.diff(v); m = min(len(d), len(d0)); a, b = d[:m], d0[:m]; c = cool[:m]
        r = dict(n=int(m), corr=float(np.corrcoef(a, b)[0, 1]), same_sign=float((np.sign(a) == np.sign(b)).mean()), cools_when_OM4_cools=float((a[c] < 0).mean()) if c.any() else None, trend_model=float(np.polyfit(np.arange(m+1), v[:m+1], 1)[0]), trend_OM4=float(np.polyfit(np.arange(m+1), Y['OM4'][:m+1], 1)[0]))
        res[f'{loop}:{k}'] = r; print(f"{k:24s} steps {m:2d} corr of yearly changes {r['corr']:+.2f}  same direction {100*r['same_sign']:3.0f}%  cools when OM4 cools {('%3.0f%%' % (100*r['cools_when_OM4_cools'])) if r['cools_when_OM4_cools'] is not None else '  -'}  trend {r['trend_model']:+.1f} vs OM4 {r['trend_OM4']:+.1f} ZJ/yr")
    if loop == 'full':
        i = list(years).index(1991); print('Pinatubo, change 1990->1991 / 1991->1992 / 1992->1993 (ZJ):', {k: [round(float(x), 1) for x in np.diff(v)[i:i+3]] for k, v in Y.items() if len(v) > i+2})
json.dump(res, open(R/'heat_direction.json', 'w'), indent=1)
# figure: annual upper-ocean heat, free runs from OM4 in Jan 1975, first pass of the forcing; OM4 cooling years shaded
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Y, n = load('full'); x = np.arange(1975, 1975+n); col = {'OM4': '#191919', 'Samudra 2': '#f47230', 'JEPA': '#00a37f', 'V-JEPA': '#8a5cd6'}
f, ax = plt.subplots(figsize=(13, 6.6)); f.subplots_adjust(left=.07, right=.99, top=.74, bottom=.09)
d0 = np.diff(Y['OM4'])
for j in np.where(d0 < 0)[0]: ax.axvspan(x[j], x[j+1], color='#9ecae1', alpha=.35, lw=0)
for k in ['Samudra 2', 'V-JEPA', 'JEPA', 'OM4']:
    v = Y[k]; ax.plot(x[:len(v)], v-v[0], color=col[k], lw=3 if k in ('OM4', 'JEPA') else 1.8, zorder=5 if k in ('OM4', 'JEPA') else 3, label=k if k == 'OM4' else f"{k} (same direction {100*res['full:'+k]['same_sign']:.0f}%)")
ax.set_ylabel('Upper-ocean (0–700 m) heat change since 1975 (ZJ)'); ax.grid(color='#e7e7e7', lw=.7); ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(1975, 1975+n-1)
ax.annotate('Pinatubo', (1992, (Y['OM4']-Y['OM4'][0])[17]), xytext=(1986.5, 95), fontsize=11, color='#444', arrowprops=dict(arrowstyle='-', color='#888'))
f.text(.012, .975, 'JEPA cools in every year that OM4 cools', fontsize=18, fontweight='bold', va='top')
f.text(.012, .91, 'Free runs from OM4 in January 1975 with the 1975–2021 forcing (mostly training years). Yearly means; blue bands = years OM4’s upper ocean lost heat.\nPercent = share of years whose heat change has the same sign as OM4’s. JEPA and V-JEPA use their sampling decoders.', fontsize=11, color='#555', va='top', linespacing=1.35)
ax.legend(loc='upper left', frameon=False, fontsize=10.5); f.savefig(C/'figures_authors_r5/38_heat_direction.png', dpi=160, facecolor='w'); print('saved')
